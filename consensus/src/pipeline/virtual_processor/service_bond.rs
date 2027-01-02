use super::VirtualStateProcessor;
use crate::model::stores::krx_rates::KrxRatesStoreReader;
use crate::model::stores::reward_grids::RewardGridsStoreReader;
use crate::model::stores::tier_reserve::TierReserveStoreReader;
use crate::processes::service_commit;
use crate::model::stores::{
    acceptance_data::AcceptanceDataStoreReader, block_transactions::BlockTransactionsStoreReader, daa::DaaStoreReader,
    ghostdag::GhostdagStoreReader, headers::HeaderStoreReader, pruning::PruningStoreReader,
    selected_chain::SelectedChainStoreReader, utxo_diffs::UtxoDiffsStoreReader,
};
use keryx_addresses::{Address, Prefix, Version};
use keryx_consensus_core::collateral::{
    RequestAwait, escrow_miner_key, is_valid_escrow_pubkey, miner_key, private_cohort_seed, sealable_private_cohort,
    verify_responder_signature, weighted_pairs, EscrowClaim,
    FoldOutcome, PrivateCohortSeed, RewardEntry, ServiceLedger,
    ProductionIndexSnapshot, ServiceLedgerSnapshot,
    ServiceMiss, ServicePenalty, ServiceProvider, ServiceProvidersSnapshot, ServiceReward, ServiceStrikesSnapshot, StrikeEntry,
    MAX_SERVICE_PROVIDERS_WINDOW_DAA, SERVICE_ELIGIBILITY_WINDOW_DAA, SERVICE_ELIGIBILITY_WINDOW_DAA_V2,
    AwaitedKey, KeyCommitmentBytes, KeyReleaseEvent, KeyReleaseUse, PromptPartEvent, RequestKeyInfo, RequestPrompt, TraceInputs, TraceOpeningEvent, TraceResponseEvent, verify_opening_signature, strike_key,
};
use keryx_consensus_core::reward_grid::RewardGrids;
use keryx_consensus_core::config::params::{H19_TIER_COUNT, Lineup, POM_TIERS_H6, POM_TIERS_H14, lineup_tier_replaced, service_tiers, trace_rules};
use keryx_consensus_core::tx::{ScriptPublicKey, Transaction, TransactionOutpoint, TransactionOutput};
use keryx_consensus_core::utxo::utxo_collection::UtxoCollection;
use keryx_consensus_core::ChainPath;
use keryx_consensus_core::blockhash::BlockHashExtensions;
use keryx_core::{error, info, warn};
use keryx_hashes::Hash;
use keryx_inference::private::PRIVATE_TAG_LEN;
use keryx_inference::key_release::{KeyCommitment, ReleaseContext};
use keryx_inference::{AiKeyRelease, AiRequestPart, AiRequestPayload, AiResponsePayload, PrivateRequestEnvelope, PrivateResponseEnvelope, part_hash};
use keryx_txscript::{pay_to_address_script, script_class::ScriptClass};

const _: () = assert!(keryx_consensus_core::collateral::PRIVATE_COHORT_TARGET == keryx_inference::private::MAX_PRIVATE_RECIPIENTS);


/// The escrow pubkey locked by a CSV escrow script, if the script is one.
fn csv_escrow_pubkey(script: &[u8]) -> Option<[u8; 32]> {
    if !ScriptClass::is_csv_pay_to_pubkey(script) {
        return None;
    }
    let seq_len = script[0] as usize;
    script[seq_len + 3..seq_len + 35].try_into().ok()
}

/// For each `(payout script, escrow key)` of the paid blues of a coinbase, in order, the output
/// locking its escrow. `paid_first` requires the payout of the same blue right before it: a blue
/// whose escrow cut burned has neither output.
fn pair_escrow_outputs(outputs: &[TransactionOutput], blues: &[(ScriptPublicKey, [u8; 32])], paid_first: bool) -> Vec<Option<usize>> {
    let mut cursor = 0usize;
    blues
        .iter()
        .map(|(payout, key)| {
            let found = (cursor..outputs.len()).find(|&i| {
                outputs[i].value > 0
                    && csv_escrow_pubkey(outputs[i].script_public_key.script()) == Some(*key)
                    && (!paid_first || i > 0 && outputs[i - 1].script_public_key == *payout)
            })?;
            cursor = found + 1;
            Some(found)
        })
        .collect()
}

/// The authenticated responder key of a V2 response: its escrow pubkey, iff the schnorr
/// signature over the v1 payload bytes verifies. `None` for v1 or a bad signature.
fn verified_responder(resp: &AiResponsePayload) -> Option<Hash> {
    let r = resp.responder.as_ref()?;
    verify_responder_signature(&r.escrow_pubkey, &r.signature, &resp.signed_bytes()).then(|| escrow_miner_key(&r.escrow_pubkey))
}

/// Retained per-chain-block ledger snapshots; reorgs deeper than this fall back to a horizon refold.
const SERVICE_SNAPSHOT_CAP: usize = 4_096;

/// One strike-affecting event awaiting finality: a miss (burns, strike record, possibly a
/// suspension), a served-response streak reset, or an identity's first sighting — all persisted
/// so the refold baseline and the standing clock carry them.
enum ServiceEvent {
    Miss(ServiceMiss),
    /// (identity, preserved last-strike daa — keeps the rate-limit armed across a serve).
    Reset(Hash, u64),
    Sighting(Hash),
    /// An inference-reward win (H8 routing): minted by the coinbase of the chain block whose
    /// selected parent finalizes it.
    Reward(ServiceReward),
}

/// RAM mirror of the persisted standing state: first sightings and the full strike history per
/// identity, in event order. Standing is evaluated at a lagged anchor (`pov − STANDING_LAG`), so
/// every row the evaluation reads is finality-flushed on every node long before any POV that
/// reads it — the answer is a pure function of reorg-immune data, identical live, on catch-up
/// and on refold. Also the flush's idempotency source: a row already mirrored is never
/// re-persisted nor re-committed.
#[derive(Default)]
pub(super) struct StandingIndex {
    first_seen: std::collections::HashMap<Hash, u64>,
    /// (event daa, count, last_daa) per identity, ascending by daa (flush order). `last_daa` is
    /// mirrored so a served reset (`last_daa` zero or strictly older than the row daa) stays
    /// distinguishable from an executed suspension (`last_daa` equal to its own row daa) — both
    /// carry a zero count, but only the second is a strike.
    history: std::collections::HashMap<Hash, Vec<(u64, u32, u64)>>,
}

impl StandingIndex {
    /// Records a sighting; false if the identity was already sighted.
    fn record_sighting(&mut self, id: Hash, daa: u64) -> bool {
        match self.first_seen.entry(id) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(daa);
                true
            }
            std::collections::hash_map::Entry::Occupied(_) => false,
        }
    }

    /// Records a strike-log row; false if that (identity, daa) row is already mirrored.
    fn record_strike(&mut self, id: Hash, daa: u64, count: u32, last_daa: u64) -> bool {
        let rows = self.history.entry(id).or_default();
        if rows.iter().rev().any(|(d, _, _)| *d == daa) {
            return false;
        }
        rows.push((daa, count, last_daa));
        rows.sort_unstable_by_key(|(d, _, _)| *d);
        true
    }

    /// Strikes an identity has taken over the whole retained log, suspensions included. Display
    /// only: the live counter resets on a served response and on an executed suspension, so it
    /// cannot answer "how often has this miner failed". Derived from the mirror, so no extra
    /// state and no disk read.
    fn lifetime_strikes(&self) -> Vec<(Hash, u32)> {
        self.history
            .iter()
            .filter_map(|(id, rows)| {
                let n = rows.iter().filter(|(daa, count, last)| *count > 0 || (*last > 0 && *last == *daa)).count() as u32;
                (n > 0).then_some((*id, n))
            })
            .collect()
    }

    /// Whether the identity is in standing at `pov`: sighted at or before the anchor `lag` behind.
    /// Before `service_bond_v2_activation` (`v2` false) a non-zero strike count as of that
    /// anchor also revokes standing; at and after it, standing is probation-only — strikes
    /// already carry their own penalty and no longer demote the reward rate.
    fn standing(&self, id: &Hash, pov: u64, lag: u64, v2: bool) -> bool {
        let anchor = pov.saturating_sub(lag);
        if self.first_seen.get(id).is_none_or(|&f| f > anchor) {
            return false;
        }
        if v2 {
            return true;
        }
        match self.history.get(id) {
            None => true,
            Some(rows) => {
                let at = rows.partition_point(|(d, _, _)| *d <= anchor);
                at == 0 || rows[at - 1].1 == 0
            }
        }
    }
}

/// Everything needed to reverse one folded chain block's vault mutations. All fields are pure
/// functions of the chain, so entries stay valid across refolds.
struct VaultUndo {
    added: Vec<(Hash, EscrowClaim)>,
    misses: Vec<ServiceMiss>,
    expired: Vec<(Hash, EscrowClaim)>,
}

/// RAM-only service-ledger state folded along the committed selected chain.
#[derive(Default)]
pub(super) struct ServiceLedgerSync {
    ledger: ServiceLedger,
    /// Light (vault-less) ledger state as of each folded chain-block index. The vault itself is
    /// restored through `undo` — cloning a full burnable window per chain block does not scale.
    snapshots: std::collections::BTreeMap<u64, keryx_consensus_core::collateral::LightSnapshot>,
    /// Per-block vault undo entries, keyed like `snapshots`.
    undo: std::collections::BTreeMap<u64, VaultUndo>,
    /// Chain index the ledger is folded up to.
    tip: Option<u64>,
    /// Events awaiting finality depth, in chain order as (chain index, daa, event). Truncated on
    /// reorg like the chain itself; entries deeper than finality are written to the stores.
    queue: std::collections::VecDeque<(u64, u64, ServiceEvent)>,
    /// Highest event daa already persisted to the stores.
    deep_cursor_daa: u64,
    /// Miss daa keyed by `(miner, request_hash, strike count)`, kept across refolds so a miss is
    /// logged once. The count is part of the key: a request hash repeats whenever an identical
    /// payload is resubmitted, and its later strike must still be logged.
    logged: std::collections::HashMap<(Hash, [u8; 32], u32), u64>,
}

/// `KERYX_SERVICE_REPAIR_DAA`, parsed once per call.
pub(super) fn service_repair_daa() -> Option<u64> {
    std::env::var("KERYX_SERVICE_REPAIR_DAA").ok().and_then(|v| v.trim().parse().ok())
}

/// Logs the misses of one fold that have not been logged yet.
fn log_new_service_misses(
    logged: &mut std::collections::HashMap<(Hash, [u8; 32], u32), u64>,
    daa: u64,
    misses: &[ServiceMiss],
) {
    for miss in misses.iter() {
        if logged.insert((miss.miner, miss.request_hash, miss.consecutive_misses), daa).is_some() {
            continue;
        }
        let burned_total: u64 = miss.burned.iter().map(|c| c.value).sum();
        info!(
            "service-bond: miss #{} by miner {} on request {}{} → {:?}, {} claims / {} sompi (awaiting finality)",
            miss.consecutive_misses,
            miss.miner,
            hex::encode(miss.request_hash),
            if miss.opening_missing { " (opening missing)" } else { "" },
            miss.penalty,
            miss.burned.len(),
            burned_total
        );
    }
}

/// At most one empty-cohort line per 10 s, whatever the caller.
fn log_empty_cohort(seed: Hash, tier: u8, reason: &str) {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(last) >= 10 && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        warn!("service-bond: empty cohort for tier {} at seed {}: {}", tier, seed, reason);
    }
}

impl VirtualStateProcessor {
    /// `(identity, proven tier, delegated escrow key)` of each paid mergeset blue of chain block
    /// `hash` — the same blue set the coinbase rewards. The identity is [`miner_key`] of the
    /// blue's payout SPK; the escrow key is the hot key it delegated to (cert enforced by block
    /// validity past the gate). The tier is read from the blue's committed `header.pom_tier` (bound
    /// to `proof.tier` in live validation), NOT `pom_tier_store`: the header is committed and
    /// retained deeper than block bodies, so a freshly synced node derives identical cohorts,
    /// whereas the tier store cannot be populated for proofless historical bodies. Blues without an
    /// escrow announcement are skipped.
    pub(super) fn service_producers_of_chain_block(&self, hash: Hash) -> Vec<(Hash, u8, Hash)> {
        let ghostdag_data = self.ghostdag_store.get_data(hash).unwrap();
        let non_daa = self.daa_excluded_store.get_mergeset_non_daa(hash).unwrap();
        let daa = self.headers_store.get_daa_score(hash).unwrap();
        let h19 = self.h19_activation.is_active(daa);
        let lineup = self.lineup_at(daa);
        ghostdag_data
            .mergeset_blues
            .iter()
            .filter(|b| !non_daa.contains(b))
            .filter_map(|b| {
                let header = self.headers_store.get_header(*b).unwrap();
                let tier = header.pom_tier;
                if h19 && !self.h19_activation.is_active(header.daa_score) && lineup_tier_replaced(tier, Lineup::H18, Lineup::H19) {
                    return None;
                }
                if matches!(lineup, Lineup::Published(_)) && lineup_tier_replaced(tier, self.lineup_at(header.daa_score), lineup) {
                    return None;
                }
                let txs = self.block_transactions_store.get(*b).unwrap();
                let coinbase = self.coinbase_manager.deserialize_coinbase_payload(&txs[0].payload).unwrap();
                let pubkey = crate::processes::coinbase::parse_escrow_pubkey_from_extra_data(coinbase.miner_data.extra_data)?;
                Some((miner_key(&coinbase.miner_data.script_public_key), tier, escrow_miner_key(&pubkey)))
            })
            .collect()
    }

    /// Eligible responsible miners for a `target_tier` request, seen from committed chain block
    /// `seed`: the distinct miner keys with at least one proven `target_tier` blue merged by a
    /// chain block whose daa_score lies in `(seed.daa − window_daa, seed.daa]`, floored at `seed`'s
    /// committed pruning point. A pure function of the chain, so every node derives the identical
    /// set. Empty if `seed` is not a committed chain block.
    #[allow(dead_code)] // consumed by the coming penalty/RPC layer; exercised by tests today
    pub(crate) fn service_eligible_miners_windowed(&self, seed: Hash, target_tier: u8, window_daa: u64) -> Vec<(Hash, Hash)> {
        let (own_pp, sc) = self.retained_pruning_point_and_chain();
        self.service_eligible_miners_in(&*sc, seed, target_tier, window_daa, own_pp)
    }

    fn service_eligible_miners_in(
        &self,
        sc: &impl SelectedChainStoreReader,
        seed: Hash,
        target_tier: u8,
        window_daa: u64,
        own_pp: Hash,
    ) -> Vec<(Hash, Hash)> {
        self.service_weighted_miners_in(sc, seed, target_tier, window_daa, own_pp).into_iter().map(|(id, escrow, _)| (id, escrow)).collect()
    }

    /// [`Self::service_eligible_miners_in`] with the number of blocks each pair produced.
    pub(super) fn service_weighted_miners_in(
        &self,
        sc: &impl SelectedChainStoreReader,
        seed: Hash,
        target_tier: u8,
        window_daa: u64,
        own_pp: Hash,
    ) -> Vec<(Hash, Hash, u64)> {
        let Ok(seed_idx) = sc.get_by_hash(seed) else {
            log_empty_cohort(seed, target_tier, "seed is not on the retained selected chain");
            return vec![];
        };
        let seed_header = self.headers_store.get_header(seed).unwrap();
        let mut daa_bound = seed_header.daa_score.saturating_sub(window_daa);
        // A tier whose model changes at the H14 gate only counts blocks proven with the new model.
        if self.private_inference_activation.is_active(seed_header.daa_score)
            && POM_TIERS_H6.get(target_tier as usize).map(|t| t.model_id)
                != POM_TIERS_H14.get(target_tier as usize).map(|t| t.model_id)
        {
            daa_bound = daa_bound.max(self.private_inference_activation.daa_score().saturating_sub(1));
        }
        if self.h18_activation.is_active(seed_header.daa_score) && lineup_tier_replaced(target_tier, Lineup::H14, Lineup::H18) {
            daa_bound = daa_bound.max(self.h18_activation.daa_score().saturating_sub(1));
        }
        if self.h19_activation.is_active(seed_header.daa_score) && lineup_tier_replaced(target_tier, Lineup::H18, Lineup::H19) {
            daa_bound = daa_bound.max(self.h19_activation.daa_score().saturating_sub(1));
        }
        if let Some(from) = self.live_models.get().and_then(|m| m.served_from(target_tier, seed_header.daa_score)) {
            daa_bound = daa_bound.max(from.saturating_sub(1));
        }
        // A window crossing below retained history only happens while re-validating blocks near
        // the local pruning point (fresh IBD / restart catch-up). Past the ledger gate the part
        // below the pruning point is read from the imported snapshot; before it the audit arms
        // empty rather than with a cohort no local search can reproduce.
        // The floor may be a snapshot-only index (daa known, no block hash): that is not retained history.
        let floor = self.window_floor_in_retention(sc, seed_header.pruning_point, own_pp, daa_bound).filter(|&idx| sc.get_by_index(idx).is_ok());
        let (pruning_idx, below) = match floor {
            Some(idx) => (idx, false),
            None if self.service_ledger_activation.is_active(seed_header.daa_score) => match sc.get_by_hash(own_pp) {
                Ok(idx) => (idx, true),
                Err(_) => {
                    log_empty_cohort(seed, target_tier, "pruning point is not on the retained selected chain");
                    return vec![];
                }
            },
            None => {
                log_empty_cohort(seed, target_tier, "window reaches below retained history before the ledger gate");
                return vec![];
            }
        };
        let bottom = self.chain_index_at_or_below_daa(sc, daa_bound, seed_idx, pruning_idx).max(pruning_idx);
        let mut recent = Vec::new();
        if below {
            let pp_daa = self.headers_store.get_daa_score(own_pp).unwrap();
            recent.extend(
                self.service_imported_producers
                    .read()
                    .iter()
                    .filter(|(daa, _, _, _)| *daa > daa_bound && *daa <= pp_daa)
                    .map(|(_, id, tier, escrow)| (*id, *tier, *escrow)),
            );
        }
        for i in (bottom + 1)..=seed_idx {
            recent.extend(self.service_producers_of_chain_block(sc.get_by_index(i).unwrap()));
        }
        let mut set = weighted_pairs(&recent, target_tier);
        if self.h19_activation.is_active(seed_header.daa_score) {
            set.retain(|(_, escrow, _)| is_valid_escrow_pubkey(&escrow.as_bytes()));
        }
        if set.is_empty() {
            if recent.is_empty() {
                log_empty_cohort(seed, target_tier, "no bonded producer in the window");
            } else {
                log_empty_cohort(seed, target_tier, "no bonded producer of this tier in the window");
            }
        }
        set
    }

    #[allow(dead_code)]
    pub(crate) fn service_eligible_miners(&self, seed: Hash, target_tier: u8) -> Vec<(Hash, Hash)> {
        self.service_eligible_miners_windowed(seed, target_tier, SERVICE_ELIGIBILITY_WINDOW_DAA)
    }

    /// Accepted AiRequests `(request_hash, tier)` and AiResponses `(request_hash, verified
    /// responder)` of committed chain block `hash`, across its whole mergeset acceptance data.
    /// Requests for models outside the tier lineup are skipped; a v1 response or an invalid
    /// responder signature yields `None` (a volunteer — never serves the assignment). With
    /// `private` set, a request sealed to named responders also yields its recipient set.
    #[allow(clippy::type_complexity)]
    fn service_events_of_chain_block(&self, hash: Hash, txid_identity: bool, private: bool, lineup: Lineup) -> ServiceEvents {
        let h19 = lineup.from_h19();
        let mut requests = Vec::new();
        let mut request_rewards = Vec::new();
        let mut request_recipients = Vec::new();
        let mut request_prompt_lens = Vec::new();
        let mut control = Vec::new();
        let mut split_prompts = Vec::new();
        let mut prompt_parts = Vec::new();
        let mut prompt_tokens = Vec::new();
        let mut key_requests = Vec::new();
        let mut named = Vec::new();
        let mut key_releases = Vec::new();
        let mut responses = Vec::new();
        let acceptance = self.acceptance_data_store.get(hash).unwrap();
        for mbad in acceptance.iter() {
            let txs = self.block_transactions_store.get(mbad.block_hash).unwrap();
            for entry in mbad.accepted_transactions.iter() {
                let tx = &txs[entry.index_within_block as usize];
                if tx.is_ai_request() {
                    if let Some(req) = AiRequestPayload::deserialize(&tx.payload)
                        && let Some(tier) = service_tiers(private, lineup).iter().position(|t| t.model_id == req.model_id)
                    {
                        // Past the gate a request is identified by its transaction id.
                        let mut request_hash = [0u8; 32];
                        if txid_identity {
                            request_hash.copy_from_slice(&tx.id().as_bytes());
                        } else {
                            let digest = blake2b_simd::blake2b(&tx.payload);
                            request_hash.copy_from_slice(&digest.as_bytes()[..32]);
                        }
                        requests.push((request_hash, tier as u8, req.max_tokens));
                        request_rewards.push((request_hash, req.inference_reward));
                        if h19 && is_paid_by(tx, &self.utxo_diffs_store.get(hash).unwrap().remove, &self.service_control_key) {
                            control.push(request_hash);
                        }
                        request_prompt_lens.push((request_hash, plaintext_prompt_len(&req.prompt)));
                        // Past the private-inference gate the envelope names the responders
                        // obligated for (and paid by) this request. A plaintext request from a
                        // block below the gate, merged past it, folds as a public request.
                        if private
                            && req.is_private()
                            && let Ok(envelope) = PrivateRequestEnvelope::parse(&req.prompt)
                            && let Some(first) = tx.inputs.first()
                        {
                            let mut recipients: Vec<Hash> = envelope.recipient_keys().map(escrow_miner_key).collect();
                            recipients.sort_unstable();
                            recipients.dedup();
                            request_recipients.push((request_hash, private_cohort_seed(&first.previous_outpoint), recipients));
                            if let Some(tokens) = envelope.prompt_tokens {
                                prompt_tokens.push((request_hash, tokens));
                            }
                            if let Some(keyless) = &envelope.keyless {
                                key_requests.push((request_hash, commitment_bytes(&keyless.commitment)));
                                if let Some(escrows) = envelope.named_escrows() {
                                    named.push((request_hash, escrows.iter().map(escrow_miner_key).collect(), mbad.block_hash));
                                }
                            }
                            if let Some(split) = envelope.split {
                                split_prompts.push((request_hash, split.parts));
                            }
                        }
                    }
                } else if tx.is_ai_request_part() {
                    if let Some(release) = AiKeyRelease::deserialize(&tx.payload) {
                        key_releases.push((release, mbad.block_hash));
                    } else if let Some(part) = AiRequestPart::deserialize(&tx.payload) {
                        prompt_parts.push(PromptPartEvent {
                            request_hash: part.request_txid,
                            index: part.index,
                            part_hash: part_hash(&part.data),
                            block: mbad.block_hash,
                        });
                    }
                } else if tx.is_ai_response()
                    && let Some(resp) = AiResponsePayload::deserialize(&tx.payload)
                {
                    responses.push((resp.request_hash, verified_responder(&resp)));
                }
            }
        }
        ServiceEvents { requests, request_rewards, request_recipients, request_prompt_lens, control, split_prompts, prompt_parts, prompt_tokens, key_requests, named, key_releases, responses }
    }

    /// Traced responses with a verified responder, and correctly signed openings, accepted by
    /// chain block `hash`, in acceptance order.
    fn trace_events_of_chain_block(&self, hash: Hash) -> (Vec<TraceResponseEvent>, Vec<TraceOpeningEvent>) {
        use keryx_verifiable_inference::opening::{SignedPayload, is_audit_body};
        let mut responses = Vec::new();
        let mut openings = Vec::new();
        let acceptance = self.acceptance_data_store.get(hash).unwrap();
        for mbad in acceptance.iter() {
            let txs = self.block_transactions_store.get(mbad.block_hash).unwrap();
            for entry in mbad.accepted_transactions.iter() {
                let tx = &txs[entry.index_within_block as usize];
                if tx.is_ai_response() {
                    let Some(resp) = AiResponsePayload::deserialize(&tx.payload) else { continue };
                    let (Some(trace), Some(r), Some(responder)) = (resp.trace, resp.responder.as_ref(), verified_responder(&resp)) else {
                        continue;
                    };
                    let mut response_txid = [0u8; 32];
                    response_txid.copy_from_slice(&tx.id().as_bytes());
                    responses.push(TraceResponseEvent {
                        response_txid,
                        request_hash: resp.request_hash,
                        responder,
                        escrow_pubkey: r.escrow_pubkey,
                        trace_root: trace.trace_root,
                        n_prompt: trace.n_prompt,
                        n_pos: trace.n_pos,
                        answer_len: resp.private_body.as_deref().map_or(0, plaintext_answer_len),
                        stage: trace.stage,
                        tokens: trace.tokens_root.is_some(),
                        tokens_root: trace.tokens_root,
                    });
                } else if tx.is_ai_opening() {
                    let Some(signed) = SignedPayload::split(&tx.payload) else { continue };
                    if !verify_opening_signature(&signed.escrow_pubkey, &signed.signature, signed.body) {
                        continue;
                    }
                    let Some(response_txid) = signed.body.get(1..33).and_then(|b| <[u8; 32]>::try_from(b).ok()) else { continue };
                    if !is_audit_body(signed.body) {
                        continue;
                    }
                    openings.push(TraceOpeningEvent { response_txid, escrow_pubkey: signed.escrow_pubkey, body: signed.body.to_vec() });
                }
            }
        }
        (responses, openings)
    }

    /// `(identity, coinbase payout script)` of the chain block's producers — the reward-mint
    /// resolution input, from the same walk as [`Self::service_producers_of_chain_block`].
    fn service_producer_spks_of_chain_block(&self, hash: Hash) -> Vec<(Hash, ScriptPublicKey)> {
        let ghostdag_data = self.ghostdag_store.get_data(hash).unwrap();
        let non_daa = self.daa_excluded_store.get_mergeset_non_daa(hash).unwrap();
        ghostdag_data
            .mergeset_blues
            .iter()
            .filter(|b| !non_daa.contains(b))
            .filter_map(|b| {
                let txs = self.block_transactions_store.get(*b).unwrap();
                let coinbase = self.coinbase_manager.deserialize_coinbase_payload(&txs[0].payload).unwrap();
                crate::processes::coinbase::parse_escrow_pubkey_from_extra_data(coinbase.miner_data.extra_data)?;
                Some((miner_key(&coinbase.miner_data.script_public_key), coinbase.miner_data.script_public_key))
            })
            .collect()
    }

    /// The current service-ledger escrow claims of `miner` — future RPC surface, test-read today.
    #[allow(dead_code)]
    pub(crate) fn service_vault_claims(&self, miner: &Hash) -> Vec<EscrowClaim> {
        self.service_ledger.lock().ledger.vault_claims(miner)
    }

    /// Point-in-time service-bond enforcement state: live strikes, suspensions and the misses
    /// still awaiting finality.
    pub(crate) fn service_strikes_snapshot(&self, virtual_daa_score: u64) -> ServiceStrikesSnapshot {
        let mut snapshot = ServiceStrikesSnapshot { virtual_daa_score, ..Default::default() };
        {
            let sync = self.service_ledger.lock();
            snapshot.strikes = sync.ledger.strike_entries();
            snapshot.pending_burns = sync
                .queue
                .iter()
                .filter_map(|(_, daa, event)| match event {
                    ServiceEvent::Miss(miss) => Some((
                        miss.miner,
                        *daa,
                        miss.consecutive_misses,
                        miss.burned.len() as u32,
                        miss.burned.iter().map(|c| c.value).sum(),
                        miss.request_hash,
                    )),
                    ServiceEvent::Reset(..) | ServiceEvent::Sighting(_) | ServiceEvent::Reward(_) => None,
                })
                .collect();
        }
        snapshot.lifetime_strikes = self.service_standing.read().lifetime_strikes();
        snapshot.lifetime_strikes.sort_unstable();
        // Only the suspensions in force at this POV: the map keeps every record ever flushed, so
        // that re-validating an old POV reaches the verdict a live node reached. Reporting it raw
        // leaves expired suspensions on display long after production resumed.
        let every_window = self.suspension_pov_activation.is_active(virtual_daa_score);
        snapshot.suspended = self
            .service_suspended
            .read()
            .iter()
            .filter_map(|(m, deadlines)| {
                let considered = if every_window { &deadlines[..] } else { &deadlines[deadlines.len().saturating_sub(1)..] };
                considered.iter().rev().find(|&&until| suspension_covers(until, self.service_suspension_daa, virtual_daa_score)).map(|&until| (*m, until))
            })
            .collect();
        snapshot.suspended.sort_unstable();
        snapshot
    }

    /// The private-inference recipients of a pending request (see
    /// [`ServiceLedger::private_recipients`]), as raw escrow pubkeys.
    pub(crate) fn awaited_opening_key(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        self.service_ledger.lock().ledger.awaited_opening_key(response_txid)
    }

    pub(crate) fn awaited_opening_seed(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        self.service_ledger.lock().ledger.awaited_opening_seed(response_txid)
    }

    pub(crate) fn awaited_response_deadline(&self, request_hash: &[u8; 32], escrow_pubkey: &[u8; 32]) -> Option<u64> {
        self.service_ledger.lock().ledger.awaited_response_deadline(request_hash, escrow_pubkey)
    }

    /// Await status of each known request of `request_hashes` for the identity of
    /// `escrow_pubkey`, under one ledger lock; `None` while the rule is not active.
    pub(crate) fn awaited_requests(
        &self,
        escrow_pubkey: &[u8; 32],
        request_hashes: &[[u8; 32]],
        virtual_daa_score: u64,
    ) -> Option<Vec<([u8; 32], RequestAwait)>> {
        if !self.trace_sanction_activation.is_active(virtual_daa_score) {
            return None;
        }
        let sync = self.service_ledger.lock();
        Some(request_hashes.iter().filter_map(|rh| Some((*rh, sync.ledger.request_await_status(rh, escrow_pubkey)?))).collect())
    }

    pub(crate) fn awaited_response_deadlines(&self, keys: &[([u8; 32], [u8; 32])]) -> Vec<Option<u64>> {
        let sync = self.service_ledger.lock();
        keys.iter().map(|(rh, e)| sync.ledger.awaited_response_deadline(rh, e)).collect()
    }

    pub(crate) fn awaited_opening_deadline(&self, response_txid: &[u8; 32]) -> Option<u64> {
        self.service_ledger.lock().ledger.awaited_opening_deadline(response_txid)
    }

    pub(crate) fn awaited_attention_path(&self, response_txid: &[u8; 32]) -> Option<Vec<u64>> {
        self.service_ledger.lock().ledger.awaited_attention_path(response_txid)
    }

    /// Pieces an audit of `tier` accepted at `at` needs.
    fn required_pieces_at(&self, tier: u8, at: u64) -> u8 {
        let rules = trace_rules(
            tier,
            self.trace_prefix_activation.is_active(at),
            self.trace_audit_activation.is_active(at),
            self.trace_chain_activation.is_active(at),
            self.attention_activation.is_active(at),
            self.lineup_at(at),
        );
        keryx_consensus_core::collateral::required_pieces(rules.as_ref())
    }

    pub(crate) fn awaited_opening_pieces(&self, response_txid: &[u8; 32]) -> Option<u8> {
        self.service_ledger.lock().ledger.awaited_opening_pieces(response_txid, |t, at| self.required_pieces_at(t, at))
    }

    pub(crate) fn awaited_openings(&self, response_txids: &[[u8; 32]]) -> Vec<keryx_consensus_core::collateral::AwaitedOpening> {
        let sync = self.service_ledger.lock();
        let ledger = &sync.ledger;
        response_txids
            .iter()
            .filter_map(|txid| {
                Some(keryx_consensus_core::collateral::AwaitedOpening {
                    response_txid: *txid,
                    escrow_pubkey: ledger.awaited_opening_key(txid)?,
                    seed: ledger.awaited_opening_seed(txid)?,
                    deadline_daa: ledger.awaited_opening_deadline(txid)?,
                    accepted_daa: ledger.awaited_opening_accepted_daa(txid)?,
                    pieces: ledger.awaited_opening_pieces(txid, |t, at| self.required_pieces_at(t, at)).unwrap_or(0),
                    attention_path: ledger.awaited_attention_path(txid).unwrap_or_default(),
                })
            })
            .collect()
    }

    /// Whether the opening `tx` proves a piece its response still owes, from the key, seed and
    /// attention path the audit awaits (the signature is a validity rule, checked elsewhere).
    pub(crate) fn opening_awaited(&self, tx: &keryx_consensus_core::tx::Transaction) -> bool {
        use keryx_consensus_core::collateral::{chain_part_bits, opening_body_piece, sel_part_bits, trace_seed};
        use keryx_verifiable_inference::opening::{SignedPayload, attn_path, seed_block};
        let Some(s) = SignedPayload::split(&tx.payload) else { return false };
        let Some(txid) = s.body.get(1..33).and_then(|b| <[u8; 32]>::try_from(b).ok()) else { return false };
        let sync = self.service_ledger.lock();
        let ledger = &sync.ledger;
        ledger.awaited_opening_key(&txid) == Some(s.escrow_pubkey)
            && seed_block(s.body).is_none_or(|b| ledger.awaited_opening_seed(&txid) == Some(trace_seed(&Hash::from_bytes(b), &txid)))
            && attn_path(s.body).is_none_or(|p| ledger.awaited_attention_path(&txid) == Some(p))
            && ledger.awaited_opening_pieces(&txid, |t, at| self.required_pieces_at(t, at)).is_some_and(|m| m & opening_body_piece(s.body) != 0)
            && chain_part_bits(s.body).is_none_or(|b| ledger.awaited_trace_parts(&txid).is_some_and(|have| have & b == 0))
            && sel_part_bits(s.body).is_none_or(|b| ledger.awaited_sel_parts(&txid).is_some_and(|have| have & b == 0))
    }

    pub(crate) fn ai_response_admission(&self, request_hash: &[u8; 32], escrow_pubkey: Option<&[u8; 32]>, virtual_daa_score: u64) -> Option<bool> {
        if !self.trace_sanction_activation.is_active(virtual_daa_score) {
            return None;
        }
        Some(escrow_pubkey.is_some_and(|e| self.service_ledger.lock().ledger.response_admissible(request_hash, e)))
    }

    pub(crate) fn ai_request_is_drawn(&self, request_hash: &[u8; 32]) -> bool {
        self.service_ledger.lock().ledger.request_is_drawn(request_hash)
    }

    pub(crate) fn prompt_part_awaited(&self, request_hash: &[u8; 32], index: u8, part_hash: &[u8; 32]) -> Option<bool> {
        self.service_ledger.lock().ledger.prompt_part_awaited(request_hash, index, part_hash)
    }

    /// What the key release `payload` is worth to the ledger, its proof aside.
    pub(crate) fn key_release_use(&self, payload: &[u8]) -> Option<KeyReleaseUse> {
        let (context, escrows) = AiKeyRelease::peek(payload)?;
        let escrows: Vec<Hash> = escrows.into_iter().map(Hash::from_bytes).collect();
        let sync = self.service_ledger.lock();
        if sync.ledger.key_release_awaited(&context.request_txid, context.round, &escrows)? {
            Some(KeyReleaseUse::Awaited)
        } else {
            (sync.ledger.next_key_round(&context.request_txid) == Some(context.round)).then_some(KeyReleaseUse::Early)
        }
    }

    /// Whether a key release holds the key its pending request commits to.
    pub(super) fn key_release_opens(&self, payload: &[u8]) -> bool {
        let Some(release) = AiKeyRelease::deserialize(payload) else { return false };
        let commitment = self.service_ledger.lock().ledger.key_commitment(&release.context.request_txid);
        commitment.is_some_and(|c| release_valid(&c, &release))
    }

    pub(crate) fn awaited_key(&self, request_hash: &[u8; 32]) -> Option<AwaitedKey> {
        self.service_ledger.lock().ledger.awaited_key(request_hash)
    }

    /// Whether the request part `tx` is one the ledger still misses.
    pub(crate) fn request_part_awaited(&self, tx: &Transaction) -> bool {
        if AiKeyRelease::is_release(&tx.payload) {
            return self.key_release_use(&tx.payload) == Some(KeyReleaseUse::Awaited);
        }
        AiRequestPart::deserialize(&tx.payload)
            .is_some_and(|p| self.prompt_part_awaited(&p.request_txid, p.index, &part_hash(&p.data)) == Some(true))
    }

    /// The key of a pending keyless request, its last release read back from the block that carried it.
    pub(crate) fn request_key(&self, request_hash: &[u8; 32]) -> Option<RequestKeyInfo> {
        let (awaited, released) = {
            let sync = self.service_ledger.lock();
            sync.ledger.key_commitment(request_hash)?;
            (sync.ledger.awaited_key(request_hash), sync.ledger.key_release_block(request_hash))
        };
        let release = released.and_then(|(round, block)| {
            let txs = self.block_transactions_store.get(block).ok()?;
            let wanted = ReleaseContext { request_txid: *request_hash, round };
            let tx = txs
                .iter()
                .filter(|tx| tx.is_ai_request_part() && AiKeyRelease::peek(&tx.payload).is_some_and(|(context, _)| context == wanted))
                .find(|tx| self.key_release_opens(&tx.payload))?;
            Some((round, tx.payload.clone()))
        });
        let (released_round, release) = release.unwrap_or_default();
        Some(RequestKeyInfo { awaited, released_round, release })
    }

    /// The sealed prompt of a pending request sent in parts, read back from the blocks that
    /// carried them; empty while one is missing.
    pub(crate) fn request_prompt(&self, request_hash: &[u8; 32]) -> Option<RequestPrompt> {
        let blocks = self.service_ledger.lock().ledger.prompt_part_blocks(request_hash)?;
        let parts_total = blocks.len() as u32;
        let parts_accepted = blocks.iter().flatten().count() as u32;
        let mut prompt = RequestPrompt { parts_total, parts_accepted, sealed: Vec::new() };
        if parts_accepted < parts_total {
            return Some(prompt);
        }
        for (index, block) in blocks.into_iter().flatten().enumerate() {
            let txs = self.block_transactions_store.get(block).ok()?;
            let part = txs
                .iter()
                .filter(|tx| tx.is_ai_request_part())
                .filter_map(|tx| AiRequestPart::deserialize(&tx.payload))
                .find(|p| p.request_txid == *request_hash && p.index as usize == index)?;
            prompt.sealed.extend_from_slice(&part.data);
        }
        Some(prompt)
    }

    pub(crate) fn private_request_recipients(&self, request_hash: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        let sync = self.service_ledger.lock();
        sync.ledger.private_recipients(request_hash).map(|keys| keys.iter().map(|k| k.as_bytes()).collect())
    }

    /// The eligibility window a cohort arms with at `virtual_daa_score`.
    fn eligibility_window_at(&self, virtual_daa_score: u64) -> u64 {
        if self.service_bond_v2_activation.is_active(virtual_daa_score) {
            SERVICE_ELIGIBILITY_WINDOW_DAA_V2
        } else {
            SERVICE_ELIGIBILITY_WINDOW_DAA
        }
    }

    /// The service-eligible responders of every tier at the chain tip: the identities that proved a
    /// block of the tier inside the eligibility window, each with the escrow key it announces —
    /// the keys a private request is sealed to. `window_daa` widens the window (bounded by
    /// `MAX_SERVICE_PROVIDERS_WINDOW_DAA`, never below the eligibility window) so a requester can
    /// also cover miners that return before the request arms. Sorted by (tier, identity, escrow key).
    pub(crate) fn service_providers_snapshot(&self, virtual_daa_score: u64, window_daa: Option<u64>) -> ServiceProvidersSnapshot {
        let eligibility = self.eligibility_window_at(virtual_daa_score);
        let window = window_daa.map_or(eligibility, |w| w.clamp(eligibility, MAX_SERVICE_PROVIDERS_WINDOW_DAA.max(eligibility)));
        let mut providers = Vec::new();
        // One chain snapshot for every tier: the sink is read from the chain itself, under the
        // same lock, never from a virtual state published ahead of the chain index.
        let (own_pp, sc) = self.retained_pruning_point_and_chain();
        let Ok((_, sink)) = sc.get_tip() else {
            return ServiceProvidersSnapshot { virtual_daa_score, providers };
        };
        for (tier, model) in service_tiers(
            self.private_inference_activation.is_active(virtual_daa_score),
            self.lineup_at(virtual_daa_score),
        )
        .iter()
        .enumerate()
        {
            for (identity, escrow, blocks) in self.service_weighted_miners_in(&*sc, sink, tier as u8, window, own_pp) {
                if !is_valid_escrow_pubkey(&escrow.as_bytes()) {
                    continue;
                }
                providers.push(ServiceProvider { tier: tier as u8, model_id: model.model_id, identity, escrow_pubkey: escrow.as_bytes(), blocks });
            }
        }
        providers.sort_by_key(|x| (x.tier, x.identity, x.escrow_pubkey));
        ServiceProvidersSnapshot { virtual_daa_score, providers }
    }

    /// The escrow keys a private AiRequest for `model_id` seeded with `seed` must be sealed to at
    /// the chain tip: the target cohort of the cohort its tier would arm with now. `None` before
    /// the private-inference activation or for a model outside the tier set. Not a consensus rule.
    pub(crate) fn private_cohort_escrows(
        &self,
        virtual_daa_score: u64,
        model_id: &[u8; 32],
        seed: &PrivateCohortSeed,
    ) -> Option<Vec<[u8; 32]>> {
        if !self.private_inference_activation.is_active(virtual_daa_score) {
            return None;
        }
        let tier =
            service_tiers(true, self.lineup_at(virtual_daa_score)).iter().position(|t| t.model_id == *model_id)? as u8;
        let (own_pp, sc) = self.retained_pruning_point_and_chain();
        let sink = sc.get_tip().ok()?.1;
        let cohort: Vec<Hash> = self
            .service_eligible_miners_in(&*sc, sink, tier, self.eligibility_window_at(virtual_daa_score), own_pp)
            .into_iter()
            .map(|(_, escrow)| escrow)
            .collect();
        Some(sealable_private_cohort(seed, &cohort).into_iter().map(|k| k.as_bytes()).collect())
    }

    /// Escrow claims created by committed chain block `hash`'s coinbase, keyed by producing miner:
    /// for each paid mergeset blue, the CSV escrow output locking the escrow key that blue's own
    /// coinbase announces. Standard miners (escrow burned at emission) contribute none.
    fn service_escrows_of_chain_block(&self, hash: Hash) -> Vec<(Hash, EscrowClaim)> {
        let daa = self.headers_store.get_daa_score(hash).unwrap();
        let ghostdag_data = self.ghostdag_store.get_data(hash).unwrap();
        let non_daa = self.daa_excluded_store.get_mergeset_non_daa(hash).unwrap();
        let txs = self.block_transactions_store.get(hash).unwrap();
        let coinbase = &txs[0];
        let coinbase_id = coinbase.id();
        let mut blues = Vec::new();
        // Walk the coinbase outputs in lockstep with the paid blues, matching each blue to the CSV
        // output locking its own announced escrow key. Keying on that key rather than on the
        // position after the miner payout keeps the pairing exact when the payout output is absent
        // (a suspended producer's burned cut emits none). The cursor keeps two blues of the same
        // miner in chain order.
        for blue in ghostdag_data.mergeset_blues.iter().filter(|b| !non_daa.contains(b)) {
            let blue_txs = self.block_transactions_store.get(*blue).unwrap();
            let blue_coinbase = self.coinbase_manager.deserialize_coinbase_payload(&blue_txs[0].payload).unwrap();
            if blue_coinbase.subsidy == 0 {
                continue;
            }
            let Some(pubkey) = crate::processes::coinbase::parse_escrow_pubkey_from_extra_data(blue_coinbase.miner_data.extra_data)
            else {
                continue;
            };
            blues.push((blue_coinbase.miner_data.script_public_key, pubkey));
        }
        let paired = pair_escrow_outputs(&coinbase.outputs, &blues, self.h19_activation.is_active(daa));
        blues
            .iter()
            .zip(paired)
            .filter_map(|((payout, _), index)| {
                let index = index?;
                let claim = EscrowClaim {
                    outpoint: TransactionOutpoint::new(coinbase_id, index as u32),
                    value: coinbase.outputs[index].value,
                    daa,
                };
                Some((miner_key(payout), claim))
            })
            .collect()
    }

    /// Folds one committed chain block into `ledger` and returns its outcome. No-op before
    /// `pom_v3_activation` (a per-block property, so the fold is canonical across nodes and IBD).
    /// `warmup` folds a block whose strike events are already persisted: request/vault memory only,
    /// burned claims dropped through the burn set. Events only become enforceable once
    /// finality-deep (see `advance_service_ledger`).
    fn fold_service_chain_block(
        &self,
        ledger: &mut ServiceLedger,
        sc: &impl SelectedChainStoreReader,
        hash: Hash,
        own_pp: Hash,
        live: bool,
        warmup: bool,
    ) -> (FoldOutcome, Vec<(Hash, EscrowClaim)>) {
        let daa = self.headers_store.get_daa_score(hash).unwrap();
        if !self.pom_v3_activation.is_active(daa) {
            return (FoldOutcome::default(), Vec::new());
        }
        ledger.set_window_v2_activation(self.service_bond_v2_activation.daa_score());
        ledger.set_reward_routing_activation(self.reward_routing_activation.daa_score());
        ledger.set_h18_activation(self.h18_activation.daa_score());
        ledger.set_h19_activation(self.h19_activation.daa_score());
        ledger.set_models(self.live_models.get());
        ledger.set_burnable_window(self.service_burnable_window_daa);
        ledger.set_strike_interval(self.service_strike_interval_daa);
        let ServiceEvents { requests, request_rewards, request_recipients, request_prompt_lens, control, split_prompts, prompt_parts, prompt_tokens, key_requests, named, key_releases, responses } = self
            .service_events_of_chain_block(
                hash,
                self.reward_routing_activation.is_active(daa),
                self.private_inference_activation.is_active(daa),
                self.lineup_at(daa),
            );
        let producers =
            if self.reward_routing_activation.is_active(daa) { self.service_producer_spks_of_chain_block(hash) } else { Vec::new() };
        // Claims whose outpoint is already in the (reorg-immune) burn store are dead on arrival:
        // live claims never are, and the frontier-daa refold must not resurrect a claim whose
        // burning miss is rate-limit-absorbed by the baseline.
        let escrows: Vec<(Hash, EscrowClaim)> = {
            let burned = self.service_burned.read();
            self.service_escrows_of_chain_block(hash).into_iter().filter(|(_, c)| !burned.contains_key(&c.outpoint)).collect()
        };
        if live && !requests.is_empty() {
            for (rh, tier, max_tokens) in requests.iter() {
                info!(
                    "service-bond: request {} accepted at daa {}, tier {}, max_tokens {}",
                    hex::encode(rh),
                    daa,
                    tier,
                    max_tokens
                );
            }
        }
        let eligibility_window = if self.service_bond_v2_activation.is_active(daa) {
            SERVICE_ELIGIBILITY_WINDOW_DAA_V2
        } else {
            SERVICE_ELIGIBILITY_WINDOW_DAA
        };
        let cohort = |tier: u8| {
            let set = self.service_eligible_miners_in(sc, hash, tier, eligibility_window, own_pp);
            // Only the live fold logs: a refold replays the same armings.
            if live {
                info!("service-bond: audit armed at daa {}, tier {}, cohort {}", daa, tier, set.len());
            }
            set
        };
        let drawable = |tier: u8| {
            let set = self.service_weighted_miners_in(sc, hash, tier, eligibility_window, own_pp);
            if live {
                info!("service-bond: draw at daa {}, tier {}, eligible {}", daa, tier, set.len());
            }
            set
        };
        if self.verifiable_inference_activation.is_active(daa) {
            let (trace_responses, trace_openings) = self.trace_events_of_chain_block(hash);
            let h14 = self.private_inference_activation.is_active(daa);
            let prefix_at = |at: u64| self.trace_prefix_activation.is_active(at);
            let audit_at = |at: u64| self.trace_audit_activation.is_active(at);
            let chain_at = |at: u64| self.trace_chain_activation.is_active(at);
            let attn_at = |at: u64| self.attention_activation.is_active(at);
            let tier = |t: u8, at: u64| {
                if h14 {
                    let lineup = self.lineup_at(at);
                    trace_rules(t, prefix_at(at), audit_at(at), chain_at(at), attn_at(at), lineup)
                        .map(|rules| rules.with_h19(self.h19_activation.is_active(at)).with_slot_links(self.trace_slot_activation.is_active(at)).with_ignition(t, lineup, self.ignition_activation.is_active(at)))
                } else {
                    None
                }
            };
            let release_events: Vec<KeyReleaseEvent> = key_releases.iter().map(|(release, block)| release_event(release, *block)).collect();
            let traces = TraceInputs {
                chain_hash: hash,
                responses: &trace_responses,
                openings: &trace_openings,
                tier: &tier,
                prompt_lens: &request_prompt_lens,
                shape: self.trace_shape_activation.is_active(daa) || prefix_at(daa) || chain_at(daa),
                sanction: self.trace_sanction_activation.is_active(daa),
                context: self.trace_context_activation.is_active(daa),
                draw: self.reward_draw_activation.is_active(daa),
                window_v3: self.service_window_v3_activation.is_active(daa),
                dedup: self.trace_dedup_activation.is_active(daa),
                seed_bind: self.trace_seed_bind_activation.is_active(daa),
                untraced_silence: self.untraced_response_activation.is_active(daa),
                own_shape: self.answer_shape_window_activation.is_active(daa),
                one_miss: self.one_miss_per_request_activation.is_active(daa),
                uniform_strikes: self.uniform_strike_activation.is_active(daa),
                audit_queue: self.audit_queue_activation.is_active(daa),
                service_draw: self.h19_activation.is_active(daa).then_some(&drawable as &dyn Fn(u8) -> Vec<(Hash, Hash, u64)>),
                control: &control,
                split_prompts: &split_prompts,
                prompt_parts: &prompt_parts,
                prompt_tokens: &prompt_tokens,
                key_requests: &key_requests,
                named: &named,
                key_releases: &release_events,
                key_release_valid: &|commitment, i| release_valid(commitment, &key_releases[i].0),
            };
            if warmup {
                let burned = self.service_burned.read();
                ledger.on_chain_block_warmup_with_traces(
                    daa,
                    &requests,
                    &request_rewards,
                    &request_recipients,
                    &responses,
                    &escrows,
                    &producers,
                    &traces,
                    &|op| burned.contains_key(op),
                    cohort,
                );
                return (FoldOutcome::default(), escrows);
            }
            let outcome = ledger.on_chain_block_with_traces(
                daa,
                &requests,
                &request_rewards,
                &request_recipients,
                &responses,
                &escrows,
                &producers,
                &traces,
                |id| self.service_standing_at(id, daa),
                cohort,
            );
            if live {
                for (rh, miner) in outcome.late.iter() {
                    info!("service-bond: answer of miner {} on request {} past its deadline", miner, hex::encode(rh));
                }
                for (rh, miner) in outcome.excused.iter() {
                    info!(
                        "service-bond: silence of miner {} on request {} excused (prompt may exceed the tier context floor, or price below the guaranteed one)",
                        miner,
                        hex::encode(rh)
                    );
                }
                for v in outcome.verdicts.iter() {
                    match v.cause {
                        None => info!(
                            "service-bond: opening of response {} by miner {} accepted (request {})",
                            hex::encode(v.response_txid),
                            v.responder,
                            hex::encode(v.request_hash)
                        ),
                        Some(cause) => info!(
                            "service-bond: opening of response {} by miner {} rejected: {} (request {})",
                            hex::encode(v.response_txid),
                            v.responder,
                            cause,
                            hex::encode(v.request_hash)
                        ),
                    }
                }
            }
            return (outcome, escrows);
        }
        if warmup {
            let burned = self.service_burned.read();
            ledger.on_chain_block_warmup_with_recipients(
                daa,
                &requests,
                &request_rewards,
                &request_recipients,
                &responses,
                &escrows,
                &producers,
                &|op| burned.contains_key(op),
                cohort,
            );
            (FoldOutcome::default(), escrows)
        } else {
            let outcome = ledger.on_chain_block_with_recipients(
                daa,
                &requests,
                &request_rewards,
                &request_recipients,
                &responses,
                &escrows,
                &producers,
                |id| self.service_standing_at(id, daa),
                cohort,
            );
            (outcome, escrows)
        }
    }

    /// Whether `identity` is in standing at `pov_daa` — sighted at the lagged anchor, and
    /// strike-free there too before the v2 gate. Pure function of finality-flushed rows plus
    /// the POV daa; identical on every node at every POV.
    pub(super) fn service_standing_at(&self, identity: &Hash, pov_daa: u64) -> bool {
        self.service_standing.read().standing(identity, pov_daa, self.service_standing_lag_daa, self.service_bond_v2_activation.is_active(pov_daa))
    }

    /// Highest chain index whose daa is at or below `bound_daa`, searched down to `floor_idx`
    /// only. The ratio-reward variant floors its search at `hi_idx - ratio_reward_window_daa`,
    /// which silently truncates a service-ledger refold to a window six times too short.
    fn service_chain_index_at_or_below_daa(
        &self,
        sc: &impl SelectedChainStoreReader,
        bound_daa: u64,
        hi_idx: u64,
        floor_idx: u64,
    ) -> u64 {
        let daa_at = |i: u64| self.headers_store.get_daa_score(sc.get_by_index(i).unwrap()).unwrap();
        let (mut lo, mut hi) = (floor_idx, hi_idx);
        if lo >= hi || daa_at(lo) > bound_daa {
            return lo;
        }
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if daa_at(mid) <= bound_daa { lo = mid } else { hi = mid - 1 }
        }
        lo
    }

    /// The newest held sample snapshot at chain index `<= to` whose daa is at or below
    /// `frontier` (any held sample when `None`). A sample at or below the pruning point is
    /// always sealed, so it qualifies whatever the frontier.
    pub(super) fn refold_sample(&self, sc: &impl SelectedChainStoreReader, to: u64, frontier: Option<u64>) -> Option<(u64, Hash)> {
        let pp_daa = self
            .pruning_point_store
            .read()
            .pruning_point()
            .ok()
            .and_then(|pp| self.headers_store.get_daa_score(pp).ok())
            .unwrap_or(0);
        self.service_ledger_hashes
            .read()
            .keys()
            .filter_map(|h| sc.get_by_hash(*h).ok().filter(|idx| *idx <= to).map(|idx| (idx, *h)))
            .filter(|(_, h)| {
                frontier.is_none_or(|f| self.headers_store.get_daa_score(*h).is_ok_and(|d| d <= f.max(pp_daa)))
            })
            .max()
    }

    /// Rebuilds the ledger up to chain index `to` by folding the committed chain from an empty
    /// state — the cold-start and deep-reorg path. The strike baseline is reloaded from the
    /// store (the exact state at the persisted frontier `cursor_daa`), blocks at or below the
    /// frontier warm up request/vault memory only (their strike events already live in the
    /// baseline, their burns in the burn set), and blocks above it fold normally and re-queue
    /// their events.
    fn refold_service_ledger(
        &self,
        sc: &impl SelectedChainStoreReader,
        to: u64,
        pruning_point: Hash,
        cursor_daa: u64,
        queue: &mut std::collections::VecDeque<(u64, u64, ServiceEvent)>,
        logged: &mut std::collections::HashMap<(Hash, [u8; 32], u32), u64>,
    ) -> ServiceLedger {
        let mut ledger = ServiceLedger::default();
        let Ok(to_hash) = sc.get_by_index(to) else {
            return ledger;
        };
        let to_daa = self.headers_store.get_daa_score(to_hash).unwrap();
        let strike_base = std::sync::Arc::new(self.load_strike_base());
        let first_seen_base: std::sync::Arc<std::collections::BTreeMap<Hash, u64>> =
            std::sync::Arc::new(self.service_standing.read().first_seen.iter().map(|(k, v)| (*k, *v)).collect());
        ledger.set_base(strike_base.clone());
        ledger.set_first_seen_base(first_seen_base.clone());
        // One burnable window below the persisted frontier keeps every pending request and vault
        // claim readable at the frontier warm. A frontier of zero (nothing persisted yet) falls
        // back to the finality anchor: everything above it is re-derived.
        let start = if cursor_daa > 0 { cursor_daa } else { to_daa.saturating_sub(self.finality_depth) };
        let daa_bound = start.saturating_sub(self.service_burnable_window_daa);
        let pruning_idx = sc.get_by_hash(pruning_point).expect("the pruning point is on the retained selected chain");
        let mut bottom = self.service_chain_index_at_or_below_daa(sc, daa_bound, to, pruning_idx);
        // The event queue is not persisted: the restored sample must not sit above the persisted
        // frontier, and the persisted strike and sighting records supersede the snapshot's.
        let frontier = (cursor_daa > 0).then_some(cursor_daa);
        let mut snapshot_restored = false;
        if let Some((sample_idx, sample_hash)) = self.refold_sample(sc, to, frontier) {
            let restored = self
                .service_ledger_snapshot_store
                .get(sample_hash)
                .ok()
                .flatten()
                .and_then(|bytes| ServiceLedgerSnapshot::from_bytes(&bytes).ok());
            if let Some(snapshot) = restored {
                ledger.restore_snapshot(&snapshot);
                if frontier.is_some() {
                    ledger.set_persisted_baselines(strike_base.clone(), first_seen_base.clone());
                    // The daa of the frontier is folded again unless its strike is persisted.
                    let struck_at_frontier = |miner: &Hash| {
                        std::iter::once(*miner)
                            .chain((0..H19_TIER_COUNT as u8).map(|tier| strike_key(miner, tier)))
                            .any(|id| strike_base.get(&id).is_some_and(|e| e.last_daa == cursor_daa))
                    };
                    let burned = self.service_burned.read();
                    ledger.drop_burned_claims(|miner, outpoint| {
                        burned.get(outpoint).is_some_and(|daa| *daa < cursor_daa || (*daa == cursor_daa && struck_at_frontier(miner)))
                    });
                }
                bottom = sample_idx;
                snapshot_restored = true;
                info!("service-bond: refold from the snapshot at chain index {} (daa {})", sample_idx, self.headers_store.get_daa_score(sample_hash).unwrap());
            }
        }
        if !snapshot_restored && bottom == pruning_idx && pruning_idx > 0 {
            let bottom_daa = self.headers_store.get_daa_score(sc.get_by_index(bottom).unwrap()).unwrap();
            if bottom_daa > daa_bound {
                error!(
                    "service-bond: no ledger snapshot at or below the frontier and the pruning point (daa {}) is above the warm-up bound ({}) — service state below it is lost, resync required",
                    bottom_daa, daa_bound
                );
            }
        }
        for i in (bottom + 1)..=to {
            let hash = sc.get_by_index(i).unwrap();
            let daa = self.headers_store.get_daa_score(hash).unwrap();
            // Strictly below the frontier: fully persisted. AT the frontier: re-derived and
            // re-queued — a crash may have flushed that daa partially, and the flush itself is
            // idempotent (already-mirrored rows are skipped).
            let warmup = daa < cursor_daa;
            let (outcome, _added) = self.fold_service_chain_block(&mut ledger, sc, hash, pruning_point, false, warmup);
            log_new_service_misses(logged, daa, &outcome.misses);
            if !warmup && self.is_pruning_sample_block(hash) && !self.service_ledger_hashes.read().contains_key(&hash) {
                let mut snapshot = ledger.snapshot();
                snapshot.recent_producers = self.recent_producers_below(sc, i, daa, pruning_point);
                snapshot.tier_reserve = self.tier_reserve_at_sample(hash);
                snapshot.krx_rates = self.krx_rates_at_sample(hash);
                snapshot.reward_grids = self.reward_grids_at_sample(hash);
                snapshot.models = snapshot.reward_grids.and_then(|g| self.model_schedule(g.models));
                let bytes = snapshot.to_bytes();
                let snapshot_hash = ServiceLedgerSnapshot::hash_of_bytes(&bytes);
                self.service_ledger_hashes.write().insert(hash, snapshot_hash);
                self.service_ledger_snapshot_store.set(hash, bytes).unwrap();
                info!("service-bond: sample snapshot rebuilt at {} (chain index {}, daa {}): {}", hash, i, daa, snapshot_hash);
            }
            if daa >= cursor_daa {
                // Sightings first: a partially flushed daa must never persist a claim's burn
                // before its identity's sighting.
                for miner in outcome.sightings {
                    queue.push_back((i, daa, ServiceEvent::Sighting(miner)));
                }
                for miss in outcome.misses {
                    queue.push_back((i, daa, ServiceEvent::Miss(miss)));
                }
                for (miner, preserved) in outcome.resets {
                    queue.push_back((i, daa, ServiceEvent::Reset(miner, preserved)));
                }
                for reward in outcome.rewards {
                    queue.push_back((i, daa, ServiceEvent::Reward(reward)));
                }
            }
        }
        ledger
    }

    /// The refold baseline: the last log record per miner. The log iterates in event order
    /// (daa-BE-prefixed keys), so a plain insert keeps the latest.
    fn load_strike_base(&self) -> std::collections::BTreeMap<Hash, StrikeEntry> {
        let mut base = std::collections::BTreeMap::new();
        for entry in self.service_strike_store.iterator() {
            let (key, record) = entry.unwrap();
            let (_, miner) = crate::model::stores::service_strike::StrikeLogKey::parse(&key);
            base.insert(miner, record);
        }
        base
    }

    /// Advances the service ledger along the committed `chain_path` — called from `resolve_virtual`
    /// right after the virtual state is committed, so the selected-chain store reflects the new
    /// chain. Reorgs restore the snapshot at the common ancestor; a cold start or a reorg deeper
    /// than the retained snapshots refolds the horizon.
    pub(super) fn advance_service_ledger(&self, chain_path: &ChainPath, _pruning_point: Hash) {
        let (pruning_point, sc) = self.retained_pruning_point_and_chain();
        let (tip_idx, tip_hash) = sc.get_tip().unwrap();
        if !self.pom_v3_activation.is_active(self.headers_store.get_daa_score(tip_hash).unwrap()) {
            return;
        }
        let tip_daa = self.headers_store.get_daa_score(tip_hash).unwrap();
        let common = tip_idx - chain_path.added.len() as u64;
        let mut sync = self.service_ledger.lock();
        // A reorg (or restore) drops queued misses above the common ancestor with the chain.
        sync.queue.retain(|(idx, _, _)| *idx <= common);
        if sync.tip != Some(common) {
            // A reorg walks the vault back through the per-block undo log and restores the rest
            // from the light snapshot; anything deeper (or a cold start) refolds.
            let undoable = sync.tip.is_some_and(|tip| {
                common <= tip && sync.snapshots.contains_key(&common) && ((common + 1)..=tip).all(|i| sync.undo.contains_key(&i))
            });
            if undoable {
                let tip = sync.tip.unwrap();
                for i in ((common + 1)..=tip).rev() {
                    let VaultUndo { added, misses, expired } = sync.undo.get(&i).unwrap();
                    let (added, misses, expired) = (added.clone(), misses.clone(), expired.clone());
                    sync.ledger.undo_vault(&added, &misses, &expired);
                }
                let snap = sync.snapshots.get(&common).unwrap().clone();
                sync.ledger.restore_light(&snap);
            } else {
                let cursor = sync.deep_cursor_daa;
                let mut queue = std::mem::take(&mut sync.queue);
                queue.clear();
                let mut logged = std::mem::take(&mut sync.logged);
                let ledger = self.refold_service_ledger(&*sc, common, pruning_point, cursor, &mut queue, &mut logged);
                sync.queue = queue;
                sync.logged = logged;
                sync.ledger = ledger;
            }
        }
        sync.snapshots.split_off(&(common + 1));
        sync.undo.split_off(&(common + 1));
        for removed in chain_path.removed.iter() {
            if self.service_ledger_hashes.write().remove(removed).is_some() {
                self.service_ledger_snapshot_store.delete(*removed).unwrap();
            }
            if self.production_index_hashes.write().remove(removed).is_some() {
                self.production_index_snapshot_store.delete(*removed).unwrap();
            }
        }
        let mut sampled = false;
        for (k, h) in chain_path.added.iter().enumerate() {
            let idx = common + 1 + k as u64;
            let daa = self.headers_store.get_daa_score(*h).unwrap();
            // Blocks at or below the persisted event frontier carry events the stores already
            // hold (transferred sealed state, or this node's own earlier flush): folding them
            // live would re-derive strikes on top of a baseline that already counts them, so the
            // escalation runs away and burns vaults the network never burned. Mirrors the cold
            // refold's own warmup rule.
            let warmup = daa < sync.deep_cursor_daa;
            let (outcome, added) = self.fold_service_chain_block(&mut sync.ledger, &*sc, *h, pruning_point, true, warmup);
            log_new_service_misses(&mut sync.logged, daa, &outcome.misses);
            sync.undo.insert(idx, VaultUndo { added, misses: outcome.misses.clone(), expired: outcome.expired });
            for miner in outcome.sightings {
                sync.queue.push_back((idx, daa, ServiceEvent::Sighting(miner)));
            }
            for miss in outcome.misses {
                sync.queue.push_back((idx, daa, ServiceEvent::Miss(miss)));
            }
            for (miner, preserved) in outcome.resets {
                sync.queue.push_back((idx, daa, ServiceEvent::Reset(miner, preserved)));
            }
            for reward in outcome.rewards {
                sync.queue.push_back((idx, daa, ServiceEvent::Reward(reward)));
            }
            let snapshot = sync.ledger.light_snapshot();
            sync.snapshots.insert(idx, snapshot);
            if self.is_pruning_sample_block(*h) {
                let mut snapshot = sync.ledger.snapshot();
                snapshot.recent_producers = self.recent_producers_below(&*sc, idx, daa, pruning_point);
                snapshot.tier_reserve = self.tier_reserve_at_sample(*h);
                snapshot.krx_rates = self.krx_rates_at_sample(*h);
                snapshot.reward_grids = self.reward_grids_at_sample(*h);
                snapshot.models = snapshot.reward_grids.and_then(|g| self.model_schedule(g.models));
                let bytes = snapshot.to_bytes();
                self.service_ledger_hashes.write().insert(*h, ServiceLedgerSnapshot::hash_of_bytes(&bytes));
                self.service_ledger_snapshot_store.set(*h, bytes).unwrap();
                if let Some(production) = self.build_production_snapshot(&*sc, *h, idx, daa, pruning_point) {
                    let pbytes = production.to_bytes();
                    self.production_index_hashes.write().insert(*h, (ProductionIndexSnapshot::hash_of_bytes(&pbytes), production.relative_hash()));
                    self.production_index_snapshot_store.set(*h, pbytes).unwrap();
                }
                sampled = true;
            }
        }
        if sampled {
            self.gc_service_ledger_snapshots(pruning_point);
        }
        while sync.snapshots.len() > SERVICE_SNAPSHOT_CAP {
            sync.snapshots.pop_first();
        }
        while sync.undo.len() > SERVICE_SNAPSHOT_CAP {
            sync.undo.pop_first();
        }
        sync.tip = Some(tip_idx);
        // Bound the logged set by the deepest span a refold can revisit (the finality anchor
        // plus the warmup horizon).
        let logged_span = self.finality_depth + self.service_burnable_window_daa;
        sync.logged.retain(|_, daa| *daa + logged_span > tip_daa);
        // Events now deeper than finality are reorg-immune on every acceptable POV: persist the
        // burned outpoints, the strike records and the suspensions, in chain order, and advance
        // the sealed commitment (one seal per flushed event daa — all events of a daa qualify
        // together, so a daa is never split across flushes).
        let mut sealing_daa: Option<u64> = None;
        while sync.queue.front().is_some_and(|(_, daa, _)| daa + self.finality_depth <= tip_daa) {
            let (_, daa, event) = sync.queue.pop_front().unwrap();
            if sealing_daa.is_some_and(|d| d != daa) {
                self.service_commit_index.seal(sealing_daa.unwrap());
            }
            sealing_daa = Some(daa);
            match event {
                ServiceEvent::Sighting(miner) => {
                    if self.service_standing.write().record_sighting(miner, daa) {
                        self.service_first_seen_store.set(miner, daa).unwrap();
                        self.service_commit_index.add_row(&service_commit::first_seen_row_bytes(miner, daa));
                    }
                }
                ServiceEvent::Reset(miner, preserved) => {
                    if self.service_standing.write().record_strike(miner, daa, 0, preserved) {
                        self.service_strike_store.set(daa, miner, StrikeEntry { count: 0, last_daa: preserved }).unwrap();
                        self.service_commit_index.add_row(&service_commit::strike_row_bytes(daa, miner, 0, preserved));
                    }
                }
                ServiceEvent::Miss(miss) => {
                    for claim in miss.burned.iter() {
                        if self.service_burned.write().insert(claim.outpoint, daa).is_some() {
                            continue;
                        }
                        let key =
                            crate::model::stores::ai_slash::OutpointKey::new(claim.outpoint.transaction_id, claim.outpoint.index);
                        self.service_burn_store.set(key, daa).unwrap();
                        self.service_commit_index.add_row(&service_commit::burn_row_bytes(
                            claim.outpoint.transaction_id,
                            claim.outpoint.index,
                            daa,
                        ));
                    }
                    if !miss.burned.is_empty() {
                        info!(
                            "service-bond: burn FINAL for miner {} — {} claims, miss daa {}",
                            miss.miner,
                            miss.burned.len(),
                            daa
                        );
                    }
                    // Mirror the fold: an executed suspension logs as `{0, daa}` — the streak
                    // restarts, the daa keeps the rate-limit armed and re-derives the deadline.
                    let record = if miss.penalty == ServicePenalty::Suspend {
                        StrikeEntry { count: 0, last_daa: daa }
                    } else {
                        StrikeEntry { count: miss.consecutive_misses, last_daa: daa }
                    };
                    if self.service_standing.write().record_strike(miss.strike_id, daa, record.count, record.last_daa) {
                        self.service_strike_store.set(daa, miss.strike_id, record).unwrap();
                        self.service_commit_index.add_row(&service_commit::strike_row_bytes(daa, miss.strike_id, record.count, record.last_daa));
                    }
                    // A third strike, now reorg-immune, suspends the miner's production. The
                    // deadline is derived from the miss's own daa (deterministic), and the full
                    // window bites from finalization:
                    // [daa + finality, daa + finality + service_suspension_daa].
                    if miss.penalty == ServicePenalty::Suspend {
                        let until = daa + self.finality_depth + self.service_suspension_daa;
                        record_suspension(&mut self.service_suspended.write(), miss.strike_id, until);
                        info!("service-bond: SUSPENSION FINAL for miner {} until daa {} (miss daa {})", miss.miner, until, daa);
                    }
                }
                ServiceEvent::Reward(reward) => {
                    if self.service_rewarded.write().insert(reward.request_hash) {
                        self.service_reward_store
                            .set(
                                crate::model::stores::service_reward::RewardKey(reward.request_hash),
                                RewardEntry { winner: reward.winner, amount: reward.amount, daa, spk: reward.spk.clone() },
                            )
                            .unwrap();
                        self.service_commit_index.add_row(&service_commit::reward_row_bytes(
                            reward.request_hash,
                            reward.winner,
                            reward.amount,
                            daa,
                            reward.spk.as_ref(),
                        ));
                        self.service_reward_recent.write().entry(daa).or_default().push((
                            reward.request_hash,
                            reward.amount,
                            reward.spk.clone(),
                        ));
                        info!(
                            "service-bond: reward FINAL for request {} → miner {} ({} sompi{})",
                            hex::encode(reward.request_hash),
                            reward.winner,
                            reward.amount,
                            if reward.spk.is_some() { "" } else { ", no payout script — burned" }
                        );
                    }
                }
            }
            sync.deep_cursor_daa = sync.deep_cursor_daa.max(daa);
        }
        if let Some(daa) = sealing_daa {
            self.service_commit_index.seal(daa);
        }
    }

    /// Producers of the chain blocks with daa in `(daa − SERVICE_ELIGIBILITY_WINDOW_DAA, daa]`
    /// ending at chain index `idx`, chain order. At and below the pruning point the entries are
    /// read from the imported snapshot.
    pub(super) fn recent_producers_below(
        &self,
        sc: &impl SelectedChainStoreReader,
        idx: u64,
        daa: u64,
        pruning_point: Hash,
    ) -> Vec<(u64, Hash, u8, Hash)> {
        let bound = daa.saturating_sub(SERVICE_ELIGIBILITY_WINDOW_DAA);
        let pruning_idx = sc.get_by_hash(pruning_point).ok();
        let mut out = Vec::new();
        let mut i = idx;
        let mut at_pruning_point = false;
        loop {
            if pruning_idx == Some(i) {
                at_pruning_point = true;
                break;
            }
            let Ok(h) = sc.get_by_index(i) else { break };
            let block_daa = self.headers_store.get_daa_score(h).unwrap();
            if block_daa <= bound {
                break;
            }
            for (id, tier, escrow) in self.service_producers_of_chain_block(h) {
                out.push((block_daa, id, tier, escrow));
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        out.reverse();
        if at_pruning_point {
            let pp_daa = self.headers_store.get_daa_score(pruning_point).unwrap();
            let below: Vec<_> = self
                .service_imported_producers
                .read()
                .iter()
                .filter(|(d, _, _, _)| *d > bound && *d <= pp_daa)
                .cloned()
                .collect();
            out.splice(0..0, below);
        }
        out
    }

    /// Whether `hash` opens a new finality epoch on its selected chain — the blocks a pruning
    /// point can be chosen among.
    pub(super) fn is_pruning_sample_block(&self, hash: Hash) -> bool {
        let Ok(sp) = self.ghostdag_store.get_selected_parent(hash) else { return false };
        if sp.is_origin() {
            return false;
        }
        let blue = self.headers_store.get_blue_score(hash).unwrap();
        let sp_blue = self.headers_store.get_blue_score(sp).unwrap();
        sp_blue / self.finality_depth < blue / self.finality_depth
    }

    /// Drops sample snapshots more than one finality depth below the pruning point.
    fn gc_service_ledger_snapshots(&self, pruning_point: Hash) {
        let floor = self.headers_store.get_blue_score(pruning_point).unwrap().saturating_sub(self.finality_depth);
        let samples: Vec<Hash> = self.service_ledger_hashes.read().keys().copied().collect();
        for sample in samples {
            let stale = match self.headers_store.get_blue_score(sample) {
                Ok(blue) => blue < floor,
                Err(_) => true,
            };
            if stale {
                self.service_ledger_hashes.write().remove(&sample);
                self.service_ledger_snapshot_store.delete(sample).unwrap();
            }
        }
        let samples: Vec<Hash> = self.production_index_hashes.read().keys().copied().collect();
        for sample in samples {
            let stale = match self.headers_store.get_blue_score(sample) {
                Ok(blue) => blue < floor,
                Err(_) => true,
            };
            if stale {
                self.production_index_hashes.write().remove(&sample);
                self.production_index_snapshot_store.delete(sample).unwrap();
            }
        }
    }

    /// Canonical production-index snapshot at chain block `sample` (index `sample_idx`, daa
    /// `sample_daa`): the per-SPK cumulative baselines at the daa-window bottom plus the sparse
    /// entries above it. `None` when the window bottom sits below retained history.
    pub(super) fn build_production_snapshot(
        &self,
        sc: &impl crate::model::stores::selected_chain::SelectedChainStoreReader,
        sample: Hash,
        sample_idx: u64,
        sample_daa: u64,
        own_pp: Hash,
    ) -> Option<ProductionIndexSnapshot> {
        let daa_bound = sample_daa.saturating_sub(self.ratio_reward_window_daa);
        let header_pp = self.headers_store.get_header(sample).unwrap().pruning_point;
        let pruning_idx = self.window_floor_in_retention(sc, header_pp, own_pp, daa_bound)?;
        let bottom = self.chain_index_at_or_below_daa(sc, daa_bound, sample_idx, pruning_idx);
        let mut groups = self.windowed_production_prefix_store.dump_window(bottom, sample_idx).unwrap();
        groups.sort_by(|a, b| (a.0.version(), a.0.script()).cmp(&(b.0.version(), b.0.script())));
        let mut snap = ProductionIndexSnapshot {
            bottom_index: bottom,
            sample_index: sample_idx,
            floors: Vec::with_capacity(groups.len()),
            entries: Vec::with_capacity(groups.len()),
            window_daa: (bottom..=sample_idx).map(|i| self.chain_index_daa(sc, i)).collect(),
        };
        for (spk, base, points) in groups {
            snap.floors.push((spk.clone(), base));
            snap.entries.push((spk, points));
        }
        Some(snap)
    }

    /// Canonical hash of the persisted production-index snapshot at `sample`, if this node holds
    /// it. Genesis carries the empty index.
    pub(super) fn production_index_hash_at(&self, sample: Hash) -> Option<Hash> {
        if sample == self.genesis.hash {
            return Some(ProductionIndexSnapshot::default().hash());
        }
        self.production_index_hashes.read().get(&sample).map(|(stored, _)| *stored)
    }

    /// Window-relative hash of the production-index snapshot at `sample` (`service_commitment_v4`).
    pub(super) fn production_index_relative_hash_at(&self, sample: Hash) -> Option<Hash> {
        if sample == self.genesis.hash {
            return Some(ProductionIndexSnapshot::default().relative_hash());
        }
        self.production_index_hashes.read().get(&sample).map(|(_, relative)| *relative)
    }

    /// DAA score of the oldest sample whose production-index hash this node holds.
    pub(super) fn production_index_floor_daa(&self) -> u64 {
        self.production_index_hashes.read().keys().filter_map(|s| self.headers_store.get_daa_score(*s).ok()).min().unwrap_or(u64::MAX)
    }

    /// Rebuilds, in the current encoding, every persisted v1 snapshot whose window is still
    /// retained; the others are dropped.
    fn upgrade_legacy_production_snapshots(&self, own_pp: Option<Hash>, legacy: Vec<Hash>) {
        if legacy.is_empty() {
            return;
        }
        let sc = self.selected_chain_store.read();
        let mut upgraded = 0usize;
        let mut dropped = 0usize;
        for sample in legacy {
            let rebuilt = own_pp.filter(|_| !self.in_production_catchup_window()).and_then(|own_pp| {
                let idx = sc.get_by_hash(sample).ok()?;
                let daa = self.headers_store.get_daa_score(sample).unwrap();
                let daa_bound = daa.saturating_sub(self.ratio_reward_window_daa);
                let header_pp = self.headers_store.get_header(sample).unwrap().pruning_point;
                let floor = self.window_floor_in_retention(&*sc, header_pp, own_pp, daa_bound)?;
                let bottom = self.chain_index_at_or_below_daa(&*sc, daa_bound, idx, floor);
                if sc.get_by_index(bottom).is_err() || self.chain_index_daa(&*sc, bottom) > daa_bound {
                    return None;
                }
                self.build_production_snapshot(&*sc, sample, idx, daa, own_pp)
            });
            match rebuilt {
                Some(snapshot) => {
                    let bytes = snapshot.to_bytes();
                    self.production_index_hashes.write().insert(sample, (ProductionIndexSnapshot::hash_of_bytes(&bytes), snapshot.relative_hash()));
                    self.production_index_snapshot_store.set(sample, bytes).unwrap();
                    upgraded += 1;
                }
                None => {
                    self.production_index_snapshot_store.delete(sample).unwrap();
                    dropped += 1;
                }
            }
        }
        info!("ratio: {} production snapshot(s) rebuilt with the window daa table, {} dropped", upgraded, dropped);
    }

    /// Installs an imported production-index snapshot taken at chain block `sample` (the new
    /// pruning point): persists it and restores the prefix store from it, replacing any partial
    /// content, so ratio verification is exact from the first validated block.
    pub(crate) fn install_production_index_snapshot(
        &self,
        sample: Hash,
        bytes: Vec<u8>,
        snapshot: ProductionIndexSnapshot,
    ) -> keryx_consensus_core::errors::consensus::ConsensusResult<()> {
        use crate::model::stores::selected_chain::SelectedChainStore;
        use keryx_consensus_core::errors::consensus::ConsensusError;
        if !snapshot.has_window_table() {
            return Err(ConsensusError::General("production snapshot carries no window table"));
        }
        let mut sc = self.selected_chain_store.write();
        let local_idx = sc.get_by_hash(sample).map_err(|_| ConsensusError::General("snapshot sample is not a chain block"))?;
        let groups: Vec<_> = snapshot
            .floors
            .iter()
            .zip(snapshot.entries.iter())
            .map(|((spk, base), (_, points))| (spk.clone(), *base, points.clone()))
            .collect();
        let mut rebase_error = None;
        self.windowed_production_prefix_store
            .replace_with_window(&groups, |batch| {
                if local_idx != snapshot.sample_index
                    && let Err(e) = sc.rebase_lone_pruning_point(batch, sample, snapshot.sample_index)
                {
                    rebase_error = Some(e);
                    return;
                }
                self.production_window_store.install(batch, snapshot.bottom_index, snapshot.sample_index, &snapshot.window_daa).unwrap();
                self.production_index_seed_store.write().remove_batch(batch).unwrap();
            })
            .unwrap();
        if rebase_error.is_some() {
            return Err(ConsensusError::General("production snapshot numbering does not match the local chain"));
        }
        drop(sc);
        self.production_index_hashes.write().insert(sample, (ProductionIndexSnapshot::hash_of_bytes(&bytes), snapshot.relative_hash()));
        self.production_index_snapshot_store.set(sample, bytes).unwrap();
        info!(
            "ratio: production index restored from the snapshot at {} ({} producers, chain index {}); coinbase verification is exact from here",
            sample,
            snapshot.entries.len(),
            snapshot.sample_index
        );
        Ok(())
    }

    /// Drops the folded ledger state once the selected chain restarts at `pruning_point`; the next
    /// advance folds from the stores as after a restart.
    pub(crate) fn reset_service_ledger_to_pruning_point(&self, pruning_point: Hash) {
        let pp_daa = self.headers_store.get_daa_score(pruning_point).unwrap_or(0);
        let mut sync = self.service_ledger.lock();
        let deep_cursor_daa = sync.deep_cursor_daa.max(pp_daa);
        *sync = ServiceLedgerSync::default();
        sync.deep_cursor_daa = deep_cursor_daa;
    }

    /// Installs an imported ledger snapshot taken at chain block `sample` (the new pruning
    /// point): persists it and restarts the fold from it, so every event above `sample` is
    /// re-derived locally.
    pub(crate) fn install_service_ledger_snapshot(
        &self,
        sample: Hash,
        bytes: Vec<u8>,
        snapshot: ServiceLedgerSnapshot,
    ) -> keryx_consensus_core::errors::consensus::ConsensusResult<()> {
        let sample_idx = self
            .selected_chain_store
            .read()
            .get_by_hash(sample)
            .map_err(|_| keryx_consensus_core::errors::consensus::ConsensusError::General("snapshot sample is not a chain block"))?;
        let sample_daa = self.headers_store.get_daa_score(sample).unwrap();
        if self.h18_activation.is_active(sample_daa) != snapshot.tier_reserve.is_some() {
            return Err(keryx_consensus_core::errors::consensus::ConsensusError::General(
                "ledger snapshot tier reserve does not match the gate at its sample",
            ));
        }
        if self.h19_activation.is_active(sample_daa) != snapshot.krx_rates.is_some() {
            return Err(keryx_consensus_core::errors::consensus::ConsensusError::General(
                "ledger snapshot KRX rates do not match the gate at its sample",
            ));
        }
        if self.ignition_activation.is_active(sample_daa) != snapshot.reward_grids.is_some() {
            return Err(keryx_consensus_core::errors::consensus::ConsensusError::General(
                "ledger snapshot reward grids do not match the gate at its sample",
            ));
        }
        if let Some(reserve) = snapshot.tier_reserve {
            self.tier_reserve_store.set(sample, reserve).unwrap();
        }
        if let Some(rates) = snapshot.krx_rates.clone() {
            self.krx_rates_store.set(sample, rates).unwrap();
        }
        if let Some(grids) = snapshot.reward_grids {
            if let Some(models) = snapshot.models {
                self.model_schedules_store.set(models).unwrap();
            }
            self.reward_grids_store.set(sample, grids).unwrap();
            self.follow_models(grids.models);
        }
        self.service_ledger_hashes.write().insert(sample, ServiceLedgerSnapshot::hash_of_bytes(&bytes));
        self.service_ledger_snapshot_store.set(sample, bytes).unwrap();
        *self.service_imported_producers.write() = snapshot.recent_producers.clone();
        let mut sync = self.service_ledger.lock();
        let mut ledger = ServiceLedger::default();
        ledger.restore_snapshot(&snapshot);
        sync.ledger = ledger;
        sync.snapshots.clear();
        sync.undo.clear();
        sync.queue.clear();
        sync.logged.clear();
        sync.tip = Some(sample_idx);
        sync.deep_cursor_daa = sync.deep_cursor_daa.max(sample_daa);
        info!("service-bond: ledger restored from the snapshot at {} (daa {})", sample, sample_daa);
        Ok(())
    }

    /// Canonical hash of the persisted ledger snapshot at `sample`, if this node holds it.
    /// Genesis carries the empty ledger.
    pub(super) fn service_ledger_hash_at(&self, sample: Hash) -> Option<Hash> {
        if sample == self.genesis.hash {
            return Some(ServiceLedgerSnapshot::default().hash());
        }
        self.service_ledger_hashes.read().get(&sample).copied()
    }

    /// DAA score of the oldest sample whose ledger hash this node holds.
    pub(super) fn service_ledger_floor_daa(&self) -> u64 {
        self.service_ledger_hashes.read().keys().filter_map(|s| self.headers_store.get_daa_score(*s).ok()).min().unwrap_or(0)
    }

    /// One-shot repair (`KERYX_SERVICE_REPAIR_DAA`): drops every persisted service record and
    /// sample ledger snapshot above `daa`, so the boot refold restarts from the sample kept at
    /// `daa` and re-derives the rest from the chain.
    fn truncate_service_stores_above(&self, daa: u64) {
        let burns = self.service_burn_store.delete_above(daa).unwrap();
        let strikes = self.service_strike_store.delete_above(daa).unwrap();
        let sightings = self.service_first_seen_store.delete_above(daa).unwrap();
        let rewards = self.service_reward_store.delete_above(daa).unwrap();
        let mut snapshots = 0;
        for (sample, _) in self.service_ledger_snapshot_store.entries() {
            if self.headers_store.get_daa_score(sample).is_ok_and(|d| d > daa) {
                self.service_ledger_snapshot_store.delete(sample).unwrap();
                snapshots += 1;
            }
        }
        warn!(
            "service-bond: REPAIR above daa {} — dropped {} burns, {} strikes, {} sightings, {} rewards, {} sample snapshots; remove KERYX_SERVICE_REPAIR_DAA after this run",
            daa, burns, strikes, sightings, rewards, snapshots
        );
    }

    /// Boot-time load of the persisted burned outpoints into the RAM set consulted by transaction
    /// validation, of the suspensions (re-derived from the strike log) into the RAM map consulted
    /// by block validation, and of the deep cursor — the persisted event frontier bounding the
    /// cold-start refold.
    pub(crate) fn load_service_burned(&self) {
        let repair_daa = service_repair_daa();
        if let Some(daa) = repair_daa {
            self.truncate_service_stores_above(daa);
        }
        let mut rows: Vec<(u64, Vec<u8>)> = Vec::new();
        let mut set = self.service_burned.write();
        let mut cursor = 0u64;
        for entry in self.service_burn_store.iterator() {
            let (key, daa) = entry.unwrap();
            let tx_id_bytes: [u8; 32] = key[..32].try_into().unwrap();
            let index = u32::from_le_bytes(key[32..36].try_into().unwrap());
            set.insert(TransactionOutpoint::new(tx_id_bytes.into(), index), daa);
            rows.push((daa, service_commit::burn_row_bytes(tx_id_bytes.into(), index, daa).to_vec()));
            cursor = cursor.max(daa);
        }
        drop(set);
        let mut standing = self.service_standing.write();
        *standing = StandingIndex::default();
        let mut suspended = self.service_suspended.write();
        for entry in self.service_strike_store.iterator() {
            let (key, record) = entry.unwrap();
            let (event_daa, miner) = crate::model::stores::service_strike::StrikeLogKey::parse(&key);
            cursor = cursor.max(event_daa);
            rows.push((event_daa, service_commit::strike_row_bytes(event_daa, miner, record.count, record.last_daa).to_vec()));
            standing.record_strike(miner, event_daa, record.count, record.last_daa);
            // An executed suspension logs `{0, daa}` with `last_daa` equal to its own event daa;
            // a served reset carries a strictly older (or zero) preserved daa.
            if record.count == 0 && record.last_daa == event_daa {
                record_suspension(&mut suspended, miner, record.last_daa + self.finality_depth + self.service_suspension_daa);
            }
        }
        drop(suspended);
        for entry in self.service_first_seen_store.iterator() {
            let (key, daa) = entry.unwrap();
            let miner: [u8; 32] = key[..32].try_into().unwrap();
            standing.record_sighting(Hash::from_bytes(miner), daa);
            rows.push((daa, service_commit::first_seen_row_bytes(Hash::from_bytes(miner), daa).to_vec()));
            cursor = cursor.max(daa);
        }
        drop(standing);
        {
            let mut rewarded = self.service_rewarded.write();
            let mut recent = self.service_reward_recent.write();
            rewarded.clear();
            recent.clear();
            for entry in self.service_reward_store.iterator() {
                let (key, record) = entry.unwrap();
                let request_hash: [u8; 32] = key[..32].try_into().unwrap();
                rewarded.insert(request_hash);
                recent.entry(record.daa).or_default().push((request_hash, record.amount, record.spk.clone()));
                rows.push((
                    record.daa,
                    service_commit::reward_row_bytes(request_hash, record.winner, record.amount, record.daa, record.spk.as_ref()),
                ));
                cursor = cursor.max(record.daa);
            }
        }
        self.service_commit_index.rebuild(rows);
        let own_pp = self.pruning_point_store.read().pruning_point().ok();
        let pp_daa = own_pp.and_then(|pp| self.headers_store.get_daa_score(pp).ok()).unwrap_or(0);
        // Everything at or below the pruning point is sealed, so the frontier is never below it
        // even when the last persisted event is older. A repair restarts the fold at the sample
        // kept at `repair_daa` instead: everything above it was just dropped and is re-derived.
        self.service_ledger.lock().deep_cursor_daa = match repair_daa {
            Some(daa) => cursor.max(daa),
            None => cursor.max(pp_daa),
        };
        let mut phashes = self.production_index_hashes.write();
        phashes.clear();
        let mut legacy = Vec::new();
        for (sample, bytes) in self.production_index_snapshot_store.entries() {
            match ProductionIndexSnapshot::from_bytes(&bytes) {
                Ok(snapshot) if snapshot.has_window_table() => {
                    phashes.insert(sample, (ProductionIndexSnapshot::hash_of_bytes(&bytes), snapshot.relative_hash()));
                }
                _ => legacy.push(sample),
            }
        }
        drop(phashes);
        self.upgrade_legacy_production_snapshots(own_pp, legacy);
        let mut hashes = self.service_ledger_hashes.write();
        hashes.clear();
        for (sample, bytes) in self.service_ledger_snapshot_store.entries() {
            hashes.insert(sample, ServiceLedgerSnapshot::hash_of_bytes(&bytes));
            if Some(sample) == own_pp
                && let Ok(snapshot) = ServiceLedgerSnapshot::from_bytes(&bytes)
            {
                *self.service_imported_producers.write() = snapshot.recent_producers;
            }
        }
    }

    /// Highest daa (exclusive) a virtual resolution may reach without a queued service event
    /// crossing finality inside it, from a sink at `sink_daa`. `None` before the ledger is live.
    pub(super) fn virtual_batch_daa_cutoff(&self, sink_daa: u64) -> Option<u64> {
        if !self.pom_v3_activation.is_active(sink_daa) {
            return None;
        }
        let span_cap = sink_daa.saturating_add((self.finality_depth / 8).max(1));
        let frontier = self.service_ledger.lock().queue.front().map(|(_, daa, _)| daa.saturating_add(self.finality_depth));
        Some(frontier.map_or(span_cap, |f| f.min(span_cap)))
    }

    /// Tier reserve state after pruning sample `hash`, required once the reserve rule applies there.
    fn tier_reserve_at_sample(&self, hash: Hash) -> Option<keryx_consensus_core::coinbase::TierReserve> {
        if !self.h18_activation.is_active(self.headers_store.get_daa_score(hash).unwrap()) {
            return None;
        }
        Some(self.tier_reserve_store.get(hash).unwrap_or_else(|e| panic!("tier reserve of pruning sample {hash} is missing ({e})")))
    }

    /// KRX rates after pruning sample `hash`, required from H19.
    fn krx_rates_at_sample(&self, hash: Hash) -> Option<keryx_consensus_core::krx_rate::KrxRates> {
        if !self.h19_activation.is_active(self.headers_store.get_daa_score(hash).unwrap()) {
            return None;
        }
        Some(self.krx_rates_store.get(hash).unwrap_or_else(|e| panic!("KRX rates of pruning sample {hash} are missing ({e})")))
    }

    /// Reward grids after pruning sample `hash`, required from Ignition.
    fn reward_grids_at_sample(&self, hash: Hash) -> Option<keryx_consensus_core::reward_grid::RewardGrids> {
        if !self.ignition_activation.is_active(self.headers_store.get_daa_score(hash).unwrap()) {
            return None;
        }
        Some(self.reward_grids_store.get(hash).unwrap_or_else(|e| panic!("reward grids of pruning sample {hash} are missing ({e})")))
    }

    /// Coinbase mint expectation for a block whose selected parent is `sp`: the reward wins
    /// finalized exactly by `sp`'s fold — event daa in `(parent(sp).daa − finality, sp.daa −
    /// finality]` — in `(daa, request hash)` order. Wins with no payout script stay burned.
    /// `parent(sp)` is `sp`'s own selected parent: the committed selected chain is not consulted,
    /// so the expectation is the same on every chain candidate and from every node's point of view.
    /// From Ignition (`grids` before the block), the wins over the limit of a block go to the next
    /// ones: returns the mints and the last win settled.
    #[allow(clippy::type_complexity)]
    pub(super) fn service_reward_mints_for(&self, sp: Hash, grids: Option<&RewardGrids>) -> (Vec<(ScriptPublicKey, u64)>, Option<(u64, [u8; 32])>) {
        let minted = grids.and_then(|g| g.minted);
        let sp_daa = self.headers_store.get_daa_score(sp).unwrap();
        if !self.reward_routing_activation.is_active(sp_daa) {
            return (Vec::new(), minted);
        }
        let parent_daa = self
            .ghostdag_store
            .get_selected_parent(sp)
            .ok()
            .filter(|parent| !parent.is_origin())
            .and_then(|parent| self.headers_store.get_daa_score(parent).ok())
            .unwrap_or(0);
        let lo = parent_daa.saturating_sub(self.finality_depth);
        let hi = sp_daa.saturating_sub(self.finality_depth);
        // Everything up to `lo` is settled before the first mint under Ignition.
        let after = minted.unwrap_or((lo, [0xff; 32]));
        if hi <= lo && minted.is_none() {
            return (Vec::new(), None);
        }
        let recent = self.service_reward_recent.read();
        let mut wins: Vec<((u64, [u8; 32]), u64, ScriptPublicKey)> = Vec::new();
        for (&daa, entries) in recent.range(after.0.min(hi)..=hi) {
            let mut at_daa: Vec<_> = entries
                .iter()
                .filter(|(rh, _, _)| (daa, *rh) > after)
                .filter_map(|(rh, amount, spk)| spk.clone().map(|s| ((daa, *rh), *amount, s)))
                .collect();
            at_daa.sort_unstable_by_key(|(key, _, _)| *key);
            wins.extend(at_daa);
            if wins.len() > keryx_consensus_core::collateral::MAX_REWARD_MINTS_PER_BLOCK {
                break;
            }
        }
        let over = wins.len() > keryx_consensus_core::collateral::MAX_REWARD_MINTS_PER_BLOCK;
        wins.truncate(keryx_consensus_core::collateral::MAX_REWARD_MINTS_PER_BLOCK);
        let last = if over { wins.last().unwrap().0 } else { after.max((hi, [0xff; 32])) };
        (wins.into_iter().map(|(_, amount, spk)| (spk, amount)).collect(), grids.map(|_| last))
    }

    /// Whether the ledger has folded the committed selected-chain tip (always true before it folds);
    /// false while the ledger is busy.
    pub(super) fn service_ledger_folded_tip(&self) -> bool {
        let (idx, hash) = self.selected_chain_store.read().get_tip().unwrap();
        if !self.pom_v3_activation.is_active(self.headers_store.get_daa_score(hash).unwrap()) {
            return true;
        }
        self.service_ledger.try_lock().is_some_and(|l| l.tip == Some(idx))
    }

    /// Whether `producer` is suspended at `daa_score`; `every_window` false reads only the latest
    /// recorded deadline.
    pub(super) fn is_producer_suspended(&self, producer: &Hash, daa_score: u64, every_window: bool) -> bool {
        let suspended = self.service_suspended.read();
        let Some(deadlines) = suspended.get(producer) else { return false };
        if every_window {
            deadlines.iter().any(|&until| suspension_covers(until, self.service_suspension_daa, daa_score))
        } else {
            deadlines.last().is_some_and(|&until| suspension_covers(until, self.service_suspension_daa, daa_score))
        }
    }
}

/// Whether the suspension of `length` daa ending at `until` is in force at `daa_score`.
fn suspension_covers(until: u64, length: u64, daa_score: u64) -> bool {
    until.saturating_sub(length) <= daa_score && daa_score < until
}

/// Adds a suspension deadline for `miner`, keeping the deadlines ascending and unique.
fn record_suspension(suspended: &mut std::collections::HashMap<Hash, Vec<u64>>, miner: Hash, until: u64) {
    let deadlines = suspended.entry(miner).or_default();
    if let Err(at) = deadlines.binary_search(&until) {
        deadlines.insert(at, until);
    }
}

/// The service-ledger inputs of one chain block.
struct ServiceEvents {
    requests: Vec<([u8; 32], u8, u32)>,
    request_rewards: Vec<([u8; 32], u64)>,
    request_recipients: Vec<([u8; 32], PrivateCohortSeed, Vec<Hash>)>,
    request_prompt_lens: Vec<([u8; 32], u32)>,
    control: Vec<[u8; 32]>,
    split_prompts: Vec<([u8; 32], Vec<[u8; 32]>)>,
    prompt_parts: Vec<PromptPartEvent>,
    prompt_tokens: Vec<([u8; 32], u32)>,
    key_requests: Vec<([u8; 32], KeyCommitmentBytes)>,
    named: Vec<([u8; 32], Vec<Hash>, Hash)>,
    key_releases: Vec<(AiKeyRelease, Hash)>,
    responses: Vec<([u8; 32], Option<Hash>)>,
}

fn commitment_bytes(commitment: &KeyCommitment) -> KeyCommitmentBytes {
    let mut bytes = [0u8; 66];
    bytes[..33].copy_from_slice(&commitment.ephemeral.serialize());
    bytes[33..].copy_from_slice(&commitment.commitment.serialize());
    bytes
}

fn release_event(release: &AiKeyRelease, block: Hash) -> KeyReleaseEvent {
    KeyReleaseEvent {
        request_hash: release.context.request_txid,
        round: release.context.round,
        escrows: release.release.escrows().map(escrow_miner_key).collect(),
        block,
    }
}

fn release_valid(commitment: &KeyCommitmentBytes, release: &AiKeyRelease) -> bool {
    KeyCommitment::parse(commitment).is_ok_and(|c| release.release.verify(&c, &release.context).is_ok())
}

/// Whether `tx` spends an output of the P2PK address of `key`, among the `spent` outputs of its
/// accepting chain block.
fn is_paid_by(tx: &Transaction, spent: &UtxoCollection, key: &Hash) -> bool {
    let script = pay_to_address_script(&Address::new(Prefix::Mainnet, Version::PubKey, key.as_bytes().as_slice()));
    tx.inputs.iter().any(|input| spent.get(&input.previous_outpoint).is_some_and(|entry| entry.script_public_key == script))
}

/// Plaintext length of a request prompt: the sealed length without the envelope, else the bytes.
pub(super) fn plaintext_prompt_len(prompt: &[u8]) -> u32 {
    match PrivateRequestEnvelope::parse(prompt) {
        Ok(envelope) => envelope.sealed_len().saturating_sub(PRIVATE_TAG_LEN) as u32,
        Err(_) => prompt.len().min(u32::MAX as usize) as u32,
    }
}

/// Plaintext length of a sealed answer body.
fn plaintext_answer_len(body: &[u8]) -> u32 {
    match PrivateResponseEnvelope::parse(body) {
        Ok(envelope) => envelope.ciphertext.len().saturating_sub(PRIVATE_TAG_LEN) as u32,
        Err(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keryx_consensus_core::collateral::RESPONDER_SIG_DOMAIN;
    use keryx_inference::AiResponder;

    #[test]
    fn a_request_is_a_control_request_when_the_control_address_pays() {
        use keryx_consensus_core::subnets::SUBNETWORK_ID_AI_REQUEST;
        use keryx_consensus_core::tx::{TransactionInput, UtxoEntry};

        let (key, other) = (Hash::from_bytes([0x21; 32]), Hash::from_bytes([0x22; 32]));
        let outpoint = |index| TransactionOutpoint::new(Hash::from_bytes([9; 32]), index);
        let entry = |version, key: &Hash| {
            let script = pay_to_address_script(&Address::new(Prefix::Mainnet, version, key.as_bytes().as_slice()));
            UtxoEntry::new(1, script, 0, false, None)
        };
        let spent = UtxoCollection::from_iter([
            (outpoint(0), entry(Version::PubKey, &key)),
            (outpoint(1), entry(Version::PubKey, &other)),
            (outpoint(2), entry(Version::ScriptHash, &key)),
        ]);
        let paid_by_control = |inputs: &[u32]| {
            let inputs = inputs.iter().map(|i| TransactionInput::new(outpoint(*i), vec![], 0, 1)).collect();
            is_paid_by(&Transaction::new(0, inputs, vec![], 0, SUBNETWORK_ID_AI_REQUEST, 0, vec![]), &spent, &key)
        };
        assert!(paid_by_control(&[0]));
        assert!(paid_by_control(&[1, 0]));
        assert!(!paid_by_control(&[1]));
        assert!(!paid_by_control(&[2]), "a script address of the same bytes");
        assert!(!paid_by_control(&[3]), "not spent by this chain block");
    }

    fn signed_response(seckey: &[u8; 32], tamper: bool) -> AiResponsePayload {
        let keypair = secp256k1::Keypair::from_seckey_slice(secp256k1::SECP256K1, seckey).unwrap();
        let mut resp = AiResponsePayload::new([7u8; 32], 900_000, [0x12u8; 34], 128);
        let mut hasher = blake2b_simd::Params::new().hash_length(32).to_state();
        hasher.update(RESPONDER_SIG_DOMAIN);
        hasher.update(&resp.signed_bytes());
        let msg = secp256k1::Message::from_digest_slice(hasher.finalize().as_bytes()).unwrap();
        let sig = keypair.sign_schnorr(msg);
        let (xonly, _) = keypair.x_only_public_key();
        resp.responder = Some(AiResponder { escrow_pubkey: xonly.serialize(), signature: *sig.as_ref() });
        if tamper {
            resp.response_length += 1;
        }
        resp
    }

    #[test]
    fn standing_ignores_strikes_post_v2() {
        use keryx_consensus_core::collateral::SERVICE_STANDING_LAG_DAA;

        let a = Hash::from_bytes([1u8; 32]);
        let mut idx = StandingIndex::default();
        idx.record_sighting(a, 0);
        idx.record_strike(a, 100, 1, 100);
        let pov = SERVICE_STANDING_LAG_DAA + 200;

        // Pre-gate a strike at the anchor revokes standing; at the gate it no longer does.
        assert!(!idx.standing(&a, pov, SERVICE_STANDING_LAG_DAA, false));
        assert!(idx.standing(&a, pov, SERVICE_STANDING_LAG_DAA, true));

        // The sighting probation is era-independent: a young identity has no standing either way.
        let b = Hash::from_bytes([2u8; 32]);
        idx.record_sighting(b, pov - 10);
        assert!(!idx.standing(&b, pov, SERVICE_STANDING_LAG_DAA, false));
        assert!(!idx.standing(&b, pov, SERVICE_STANDING_LAG_DAA, true));

        // A served reset (count 0) at the anchor restores standing in both eras.
        idx.record_strike(a, 150, 0, 100);
        assert!(idx.standing(&a, pov, SERVICE_STANDING_LAG_DAA, false));
        assert!(idx.standing(&a, pov, SERVICE_STANDING_LAG_DAA, true));

        // The probation lasts exactly the lag.
        let seen = pov - 10;
        assert!(!idx.standing(&b, seen + 8_999, 9_000, true));
        assert!(idx.standing(&b, seen + 9_000, 9_000, true));
    }

    #[test]
    fn responder_signature_gates_the_identity() {
        let seckey = [0xC1u8; 32];
        let good = signed_response(&seckey, false);
        let expected = escrow_miner_key(&good.responder.as_ref().unwrap().escrow_pubkey);
        assert_eq!(verified_responder(&good), Some(expected));

        // v1 payload → no identity
        let v1 = AiResponsePayload::new([7u8; 32], 900_000, [0x12u8; 34], 128);
        assert_eq!(verified_responder(&v1), None);

        // signature over different bytes → rejected
        let tampered = signed_response(&seckey, true);
        assert_eq!(verified_responder(&tampered), None);

        // stolen signature under someone else's pubkey → rejected
        let mut stolen = signed_response(&seckey, false);
        stolen.responder.as_mut().unwrap().escrow_pubkey = [0x55u8; 32];
        assert_eq!(verified_responder(&stolen), None);
    }

    /// Two producers sharing an escrow key: when the escrow of the first one burned, the second keeps
    /// the claim on his own output.
    #[test]
    fn a_burned_escrow_is_not_paired_with_the_next_one() {
        let csv = |key: u8| {
            let mut s = vec![3u8, 1, 2, 3, keryx_txscript::opcodes::codes::OpCheckSequenceVerify, keryx_txscript::opcodes::codes::OpData32];
            s.extend_from_slice(&[key; 32]);
            s.push(keryx_txscript::opcodes::codes::OpCheckSig);
            ScriptPublicKey::from_vec(0, s)
        };
        let payout = |b: u8| ScriptPublicKey::from_vec(0, vec![b]);
        let out = |spk: ScriptPublicKey| TransactionOutput::new(5, spk);
        let (x, y, k) = (payout(0xaa), payout(0xbb), [0x11u8; 32]);
        let blues = [(x.clone(), k), (y.clone(), k)];

        let paid = [out(x.clone()), out(csv(0x11)), out(payout(0xee)), out(y.clone()), out(csv(0x11))];
        assert_eq!(pair_escrow_outputs(&paid, &blues, true), [Some(1), Some(4)]);
        assert_eq!(pair_escrow_outputs(&paid, &blues, false), [Some(1), Some(4)]);
        // x suspended: only y's outputs are left.
        let burned = [out(y.clone()), out(csv(0x11)), out(payout(0xee))];
        assert_eq!(pair_escrow_outputs(&burned, &blues, true), [None, Some(1)]);
        assert_eq!(pair_escrow_outputs(&burned, &blues, false), [Some(1), None]);
        // y suspended, then both.
        assert_eq!(pair_escrow_outputs(&[out(x.clone()), out(csv(0x11)), out(payout(0xee))], &blues, true), [Some(1), None]);
        assert_eq!(pair_escrow_outputs(&[out(payout(0xee))], &blues, true), [None, None]);
        // One producer on two tiers, the first block suspended: his one output is claimed once.
        assert_eq!(pair_escrow_outputs(&[out(x.clone()), out(csv(0x11))], &[(x.clone(), k), (x, k)], true), [Some(1), None]);
    }

    #[test]
    fn csv_escrow_pubkey_extracts_the_locked_key() {
        // <seq_len=3> <3 seq bytes> OP_CSV OpData32 <key 32> OP_CHECKSIG
        let mut script = vec![3u8, 0xAA, 0xBB, 0xCC];
        script.push(keryx_txscript::opcodes::codes::OpCheckSequenceVerify);
        script.push(keryx_txscript::opcodes::codes::OpData32);
        script.extend_from_slice(&[0x11u8; 32]);
        script.push(keryx_txscript::opcodes::codes::OpCheckSig);
        assert_eq!(csv_escrow_pubkey(&script), Some([0x11u8; 32]));
        assert_eq!(csv_escrow_pubkey(&[0u8; 10]), None);
    }
}

#[cfg(test)]
impl VirtualStateProcessor {
    /// Queues a test suspension of `miner` at the committed tip. Returns its daa.
    pub(super) fn queue_test_suspension(&self, miner: Hash) -> u64 {
        let (idx, hash) = self.selected_chain_store.read().get_tip().unwrap();
        let daa = self.headers_store.get_daa_score(hash).unwrap();
        let miss = ServiceMiss {
            request_hash: [0; 32],
            miner,
            strike_id: miner,
            consecutive_misses: 3,
            penalty: ServicePenalty::Suspend,
            burned: Vec::new(),
            opening_missing: true,
        };
        self.service_ledger.lock().queue.push_back((idx, daa, ServiceEvent::Miss(miss)));
        daa
    }

    /// Moves the ledger's folded tip back by one chain block, as between commit and fold.
    pub(super) fn rewind_test_ledger_tip(&self) {
        let mut sync = self.service_ledger.lock();
        sync.tip = sync.tip.map(|t| t - 1);
    }
}
