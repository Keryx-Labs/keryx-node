use super::{VirtualStateProcessor, bounds::SeqCommitBounds};
use crate::model::stores::krx_rates::KrxRatesStoreReader;
use crate::model::stores::reward_grids::RewardGridsStoreReader;
use crate::model::stores::tier_reserve::TierReserveStoreReader;
use crate::processes::coinbase::tier_reserve_bounds;
use keryx_consensus_core::coinbase::TierReserve;
use crate::{
    errors::{
        BlockProcessResult,
        RuleError::{
            AiRequestEscrowBelowInferenceReward, AiRequestFeeBelowInferenceReward,
            AiRequestInferenceRewardBelowMinimum, AiRequestInvalidEscrowScript,
            AiRequestMissingEscrowOutput, AiRequestPriorityFeeBelowMinimum,
            AiRequestDecisionMaxTokens, AiRequestMaxTokensExceeded, AiResponseModelCapMissing, AiResponseV2BeforeActivation, BadAcceptedIDMerkleRoot,
            BadCoinbaseTransaction, BadServiceStateCommitment, BadUTXOCommitment, InvalidTransactionsInUtxoContext, MissingProductionIndexSnapshot, MissingServiceLedgerSnapshot,
            UnknownHeaderPruningPoint, WrongHeaderPruningPoint, WrongSelectedParentOrder,
        },
    },
    model::stores::{
        block_transactions::BlockTransactionsStoreReader,
        daa::DaaStoreReader,
        ghostdag::{CompactGhostdagData, GhostdagData, GhostdagStoreReader},
        headers::HeaderStoreReader,
    },
    processes::{
        pruning::PruningPointReply,
        transaction_validator::{
            errors::{TxResult, TxRuleError},
            tx_validation_in_utxo_context::TxValidationFlags,
        },
    },
};
use crate::model::stores::address_amount::AddressAmountStoreReader;
use crate::model::stores::age_buckets::{AgeBuckets, AgeBucketsStoreReader};
use crate::model::stores::maturation_queue::{DbMaturationQueueStore, MaturationEntry};
use crate::model::stores::ai_slash::{AiResponseRecord, AiResponseStore, AiResponseStoreReader};
use crate::model::stores::pom_tier::PomTierStoreReader;
use crate::model::stores::pruning::PruningStoreReader;
use crate::model::stores::selected_chain::{DbSelectedChainStore, SelectedChainStoreReader};
use crate::model::stores::windowed_production_prefix::WindowedProductionPrefixStoreReader;
use keryx_consensus_core::coin_age::eff_balance_from_buckets;
use keryx_consensus_core::krx_rate::{KrxRates, decode_publication};
use keryx_consensus_core::reward_grid::{Publication, RewardGrids};
use keryx_consensus_core::model_schedule::{ModelSchedule, PublishedModel};
use keryx_consensus_core::config::params::{Lineup, INFERENCE_REWARD_MINIMUMS_H18, inference_price_h19, inference_price_ignition, KRX_RATE_INITIAL, INFERENCE_REWARD_MINIMUMS_V2_H4, INFERENCE_REWARD_MINIMUMS_V2_H6, INFERENCE_REWARD_MINIMUMS_FLAT, TIER_REWARD_BPS_DIVISOR, ratio_reward_bps, ratio_reward_bps_v2, ratio_reward_bps_v3, ratio_reward_bps_h19, RATIO_REWARD_BPS_V3, ratio_on_probation, ratio_probation_production, RATIO_PROBATION_FLOOR_BLOCKS, RATIO_PROBATION_SLICES, tier_reward_bps};
use keryx_database::prelude::StoreResultExt;
use keryx_consensus_core::{
    BlockHashMap, BlockHashSet, ChainPath, HashMapCustomHasher,
    acceptance_data::{AcceptedTxEntry, MergesetBlockAcceptanceData},
    api::args::TransactionValidationArgs,
    coinbase::*,
    hashing,
    header::Header,
    muhash::MuHashExtensions,
    tx::{
        MutableTransaction, PopulatedTransaction, ScriptPublicKey, Transaction, TransactionId, TransactionOutpoint,
        ValidatedTransaction, VerifiableTransaction,
    },
    utxo::{
        utxo_diff::UtxoDiff,
        utxo_view::{UtxoView, UtxoViewComposition},
    },
};
use keryx_core::{debug, info, trace, warn};
use keryx_hashes::Hash;
use keryx_consensus_core::collateral::model_max_tokens_cap;
use keryx_inference::{AiRequestPayload, AiResponsePayload, INFERENCE_REWARD_TOKEN_STEP, parse_ai_caps};
use keryx_muhash::MuHash;
use keryx_txscript::script_class::ScriptClass;
use keryx_utils::refs::Refs;

use crate::model::services::seq_commit_accessor::SeqCommitAccessor;
use rayon::prelude::*;
use smallvec::{SmallVec, smallvec};
use std::{
    iter::once,
    ops::Deref,
    sync::atomic::{AtomicBool, Ordering},
};

/// One-shot guard for the H4 banner below. Unlike the other hardfork banners — which match the
/// activation DAA score exactly — H4 fires on the FIRST block seen at or after the gate. A chain
/// block's `daa_score` advances by its mergeset's DAA-added count, so at 10 BPS it routinely
/// SKIPS the exact activation value and an equality-matched banner never prints. Logging only, so
/// a process-global guard is fine: it has no bearing on consensus.
static COIN_AGE_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H5_3_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H5_4_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H6_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H10_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H11_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H12_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H13_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H14_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H15_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H16_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H17_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H18_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H7_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);
static H8_BANNER_LOGGED: AtomicBool = AtomicBool::new(false);

/// Whether a hardfork banner should print for the block crossing `activation`. Latching alone is
/// not enough: IBD re-validates the historical crossing block, and a network whose gate is active
/// from genesis (`daa_score() == 0`, e.g. H4 on the testnet) keeps every young chain inside the
/// lag window — both re-printed the banner on every sync. A banner announces a LIVE crossing:
/// the gate must be a real fork (score > 0), the block must sit inside the lag window past it,
/// and its timestamp must be recent wall-clock (a replayed historical crossing is old news).
fn banner_should_fire(activation: keryx_consensus_core::config::params::ForkActivation, header: &Header) -> bool {
    /// Max wall-clock age (ms) of a crossing block for its banner to count as live.
    const BANNER_LIVE_WINDOW_MS: u64 = 3_600_000;
    activation.is_active(header.daa_score)
        && activation.daa_score() > 0
        && header.daa_score < activation.daa_score() + BANNER_MAX_LAG
        && keryx_core::time::unix_now().saturating_sub(header.timestamp) < BANNER_LIVE_WINDOW_MS
}

/// Max DAA a block may sit past the H4 gate and still trigger the activation banner. The gate uses
/// an at-or-after match (an exact-equality banner would be skipped at 10 BPS), which alone is true
/// forever after the fork — so a node that boots already synced far beyond a gate re-prints its banner
/// on every restart, its first validated chain block always being "at or after" the long-passed
/// gate. Bounding to gate + this window keeps the print to the actual crossing (live, or during IBD
/// where the first post-gate chain block sits a handful of DAA past the gate) and stays silent once
/// the chain has moved on. ~1 day at 10 BPS — orders of magnitude above any crossing lag.
const BANNER_MAX_LAG: u64 = 864_000;

/// Pre-resolved production-window context of a single validated block (its selected parent
/// `m_sp`), shared by every rewarded blue of that block — see [`VirtualStateProcessor::production_window_ctx`].
pub(super) enum ProductionWindowCtx {
    /// `m_sp` is a committed selected-chain block: window = `(bottom, m_idx]` on the prefix index.
    OnChain { m_idx: u64, bottom: u64 },
    /// `m_sp` is on a side chain (mid-reorg / catch-up resolve batch): committed part `(lo, common]`
    /// on the prefix index + the side-chain production above `lo`, pre-aggregated per SPK.
    SideChain { common: u64, lo: u64, side_by_spk: std::collections::HashMap<ScriptPublicKey, u64> },
}

/// Per-lane activity and miner payload data extracted from a mergeset.
pub(super) struct MergesetSeqData {
    /// Per-lane activity leaves: lane_id → [activity_leaf hashes].
    /// BTreeMap gives sorted iteration over lanes.
    pub lane_activities: std::collections::BTreeMap<[u8; 20], Vec<Hash>>,
    /// One payload leaf hash per merged block, in mergeset order.
    pub miner_payload_leaves: Vec<Hash>,
}

/// A resolved lane update ready for SMT processing.
pub(super) struct ResolvedLaneUpdate {
    pub lane_key: keryx_smt_store::LaneKey,
    pub new_tip: Hash,
    /// True if this lane had no active canonical version (new or reactivated).
    pub is_new: bool,
}

/// Selected-parent state the current block inherits when building its seq_commit.
pub(super) struct ParentBlockSeqState {
    /// `accepted_id_merkle_root` of the selected parent.
    pub seq_commit: Hash,
    pub blue_score: u64,
    pub lanes_root: Hash,
    pub active_lanes_count: u64,
}

/// A context for processing the UTXO state of a block with respect to its selected parent.
/// Note this can also be the virtual block.
pub(super) struct UtxoProcessingContext<'a> {
    pub ghostdag_data: Refs<'a, GhostdagData>,
    pub multiset_hash: MuHash,
    pub mergeset_diff: UtxoDiff,
    pub accepted_tx_ids: Vec<TransactionId>,
    pub accepted_tx_versions: Vec<u16>,
    pub mergeset_acceptance_data: Vec<MergesetBlockAcceptanceData>,
    pub mergeset_rewards: BlockHashMap<BlockRewardData>,
    pub pruning_sample_from_pov: Option<Hash>,
    /// Tier reserve after this chain block, under the reserve rule.
    pub tier_reserve_after: Option<TierReserve>,
    /// KRX rates published up to this block, from H19.
    pub krx_rates_after: Option<KrxRates>,
    /// Reward grids published up to this block, from Ignition.
    pub reward_grids_after: Option<RewardGrids>,
}

impl<'a> UtxoProcessingContext<'a> {
    pub fn new(ghostdag_data: Refs<'a, GhostdagData>, selected_parent_multiset_hash: MuHash) -> Self {
        let mergeset_size = ghostdag_data.mergeset_size();
        Self {
            ghostdag_data,
            multiset_hash: selected_parent_multiset_hash,
            mergeset_diff: UtxoDiff::default(),
            accepted_tx_ids: Vec::with_capacity(1), // We expect at least the selected parent coinbase tx
            accepted_tx_versions: Vec::with_capacity(1), // We expect at least the selected parent coinbase tx

            mergeset_rewards: BlockHashMap::with_capacity(mergeset_size),
            mergeset_acceptance_data: Vec::with_capacity(mergeset_size),
            pruning_sample_from_pov: Default::default(),
            tier_reserve_after: None,
            krx_rates_after: None,
            reward_grids_after: None,
        }
    }

    pub fn selected_parent(&self) -> Hash {
        self.ghostdag_data.selected_parent
    }
}

/// Whether `entries` hold an output of the address of `key`.
pub(super) fn is_paid_by_key(entries: &[keryx_consensus_core::tx::UtxoEntry], key: &Hash) -> bool {
    use keryx_addresses::{Address, Prefix, Version};
    let script = keryx_txscript::pay_to_address_script(&Address::new(Prefix::Mainnet, Version::PubKey, key.as_bytes().as_slice()));
    entries.iter().any(|e| e.script_public_key == script)
}

impl VirtualStateProcessor {
    /// Calculates UTXO state and transaction acceptance data relative to the selected parent state
    pub(super) fn calculate_utxo_state<V: UtxoView + Sync>(
        &self,
        ctx: &mut UtxoProcessingContext,
        selected_parent_utxo_view: &V,
        pov_daa_score: u64,
    ) {
        let selected_parent_transactions = self.block_transactions_store.get(ctx.selected_parent()).unwrap();
        let validated_coinbase = ValidatedTransaction::new_coinbase(&selected_parent_transactions[0]);

        // Coin-age era flag (holder-reward v3), derived from the POV block's own daa score —
        // same gating discipline as every other fork so IBD re-validation stays canonical.
        let coin_age_active = self.coin_age_activation.is_active(pov_daa_score);

        ctx.mergeset_diff.add_transaction(&validated_coinbase, pov_daa_score, coin_age_active).unwrap();
        ctx.multiset_hash.add_transaction(&validated_coinbase, pov_daa_score, self.coin_age_activation);
        let validated_coinbase_id = validated_coinbase.id();
        ctx.accepted_tx_ids.push(validated_coinbase_id);
        ctx.accepted_tx_versions.push(validated_coinbase.version());

        let mut krx_rates = self.krx_rates_before(ctx.selected_parent(), pov_daa_score);
        let price = self.ai_request_price_at(pov_daa_score, krx_rates.as_ref());
        let mut reward_grids = self.reward_grids_before(ctx.selected_parent(), pov_daa_score);

        for (i, (merged_block, txs)) in once((ctx.selected_parent(), selected_parent_transactions))
            .chain(
                ctx.ghostdag_data
                    .consensus_ordered_mergeset_without_selected_parent(self.ghostdag_store.deref())
                    .map(|b| (b, self.block_transactions_store.get(b).unwrap())),
            )
            .enumerate()
        {
            // Create a composed UTXO view from the selected parent UTXO view + the mergeset UTXO diff
            let composed_view = selected_parent_utxo_view.compose(&ctx.mergeset_diff);

            // The first block in the mergeset is always the selected parent
            let is_selected_parent = i == 0;

            // No need to fully validate selected parent transactions: they were already fully validated when
            // the selected parent passed verify_expected_utxo_state, using its own DAA score for both POV and
            // block DAA score, and its selected parent as the seqcommit context.
            //
            // Here we only replay them while building the child's UTXO state. The child's POV DAA score is
            // safe for non-script checks because maturity and sequence-lock checks are monotonic. Seqcommit
            // context is not monotonic (the threshold can be crossed), but it is only used by script checks,
            // which we skip for selected-parent transactions.
            let validation_flags = if is_selected_parent { TxValidationFlags::SkipScriptChecks } else { TxValidationFlags::Full };
            let merged_daa_score = self.headers_store.get_daa_score(merged_block).unwrap();
            // The requests of the selected parent were checked with it, as a chain block.
            let check_requests = !is_selected_parent && self.h19_activation.is_active(merged_daa_score);
            let (validated_transactions, inner_multiset) = self.validate_transactions_with_muhash_in_parallel(
                &txs,
                &composed_view,
                pov_daa_score,
                merged_daa_score,
                validation_flags,
                ctx.selected_parent(),
                |tx| !check_requests || self.merged_request_accepted(tx, pov_daa_score, price),
            );

            ctx.multiset_hash.combine(&inner_multiset);

            let mut block_fee = 0u64;
            for (validated_tx, _) in validated_transactions.iter() {
                ctx.mergeset_diff.add_transaction(validated_tx, pov_daa_score, coin_age_active).unwrap();
                ctx.accepted_tx_ids.push(validated_tx.id());
                ctx.accepted_tx_versions.push(validated_tx.version());
                block_fee += validated_tx.calculated_fee;
                if let Some(rates) = krx_rates.as_mut()
                    && validated_tx.tx.is_krx_rate()
                    && let Some(rate) = decode_publication(&validated_tx.tx.payload)
                    && is_paid_by_key(&validated_tx.entries, &self.krx_rate_key)
                {
                    rates.record(pov_daa_score, rate);
                }
                if let Some(grids) = reward_grids.as_mut()
                    && validated_tx.tx.is_reward_grid()
                    && let Some(publication) = Publication::decode(&validated_tx.tx.payload)
                    && is_paid_by_key(&validated_tx.entries, &self.reward_grid.key)
                {
                    grids.record(pov_daa_score, &self.reward_grid, publication);
                }
                if let Some(grids) = reward_grids.as_mut()
                    && validated_tx.tx.is_reward_grid()
                    && is_paid_by_key(&validated_tx.entries, &self.reward_grid.key)
                    && let Some(model) = PublishedModel::decode(&validated_tx.tx.payload)
                    && let Some(next) = ModelSchedule::record(self.model_schedule(grids.models), pov_daa_score, &self.reward_grid, &model)
                {
                    self.model_schedules_store.set(next).unwrap();
                    grids.models = next.hash();
                }
            }

            ctx.mergeset_acceptance_data.push(MergesetBlockAcceptanceData {
                block_hash: merged_block,
                // For the selected parent, we prepend the coinbase tx
                accepted_transactions: is_selected_parent
                    .then_some(AcceptedTxEntry { transaction_id: validated_coinbase_id, index_within_block: 0 })
                    .into_iter()
                    .chain(
                        validated_transactions
                            .into_iter()
                            .map(|(tx, tx_idx)| AcceptedTxEntry { transaction_id: tx.id(), index_within_block: tx_idx }),
                    )
                    .collect(),
            });

            let coinbase_data = self.coinbase_manager.deserialize_coinbase_payload(&txs[0].payload).unwrap();
            let escrow_spk =
                self.coinbase_manager.parse_escrow_from_extra_data(coinbase_data.miner_data.extra_data, pov_daa_score);
            ctx.mergeset_rewards.insert(
                merged_block,
                BlockRewardData::new_with_escrow(
                    coinbase_data.subsidy,
                    block_fee,
                    coinbase_data.miner_data.script_public_key,
                    escrow_spk,
                ),
            );

            // OPoI Phase 3 A3: register AiResponse txs and process AiChallenge txs.
            // Called after parallel validation so write lock does not overlap with
            // the read lock taken in validate_transaction_in_utxo_context.
            let coinbase_tx_id = txs[0].id();
            self.process_ai_txs_for_slash(&txs, pov_daa_score, coinbase_tx_id);
        }
        ctx.krx_rates_after = krx_rates;
        ctx.reward_grids_after = reward_grids;
    }

    /// Whether a transaction of a merged block meets the rules a chain block checks on its own
    /// AiRequests; any other transaction does.
    fn merged_request_accepted(&self, tx: &ValidatedTransaction, pov_daa_score: u64, price: RequestPrice) -> bool {
        if !tx.tx.is_ai_request() {
            return true;
        }
        let Some(req) = AiRequestPayload::deserialize(&tx.tx.payload) else { return false };
        let lineup = self.lineup_at(pov_daa_score);
        let decision = keryx_consensus_core::config::params::is_decision_model(&req.model_id, lineup);
        req.max_tokens <= model_max_tokens_cap(&req.model_id, lineup)
            && (req.max_tokens == 0 || !decision)
            && tx.calculated_fee >= req.priority_fee
            && check_ai_request_tx_payload_rules(tx.tx, self.ai_reward_minimums(pov_daa_score), price, self.reward_routing_activation.is_active(pov_daa_score)).is_ok()
    }

    /// KRX rates a block at `daa_score` starts from: its selected parent's, `None` before H19. A
    /// selected parent below the gate starts them empty.
    pub(super) fn krx_rates_before(&self, selected_parent: Hash, daa_score: u64) -> Option<KrxRates> {
        if !self.h19_activation.is_active(daa_score) {
            return None;
        }
        if selected_parent == self.genesis.hash
            || !self.h19_activation.is_active(self.headers_store.get_daa_score(selected_parent).unwrap())
        {
            return Some(KrxRates::default());
        }
        match self.krx_rates_store.get(selected_parent) {
            Ok(rates) => Some(rates),
            Err(e) => panic!("KRX rates of chain block {selected_parent} are missing ({e}): resync this node from scratch"),
        }
    }

    /// Reward grids a block at `daa_score` starts from: its selected parent's, `None` before
    /// Ignition. A selected parent below the gate starts them empty.
    pub(super) fn reward_grids_before(&self, selected_parent: Hash, daa_score: u64) -> Option<RewardGrids> {
        if !self.ignition_activation.is_active(daa_score) {
            return None;
        }
        if selected_parent == self.genesis.hash
            || !self.ignition_activation.is_active(self.headers_store.get_daa_score(selected_parent).unwrap())
        {
            return Some(RewardGrids::default());
        }
        match self.reward_grids_store.get(selected_parent) {
            Ok(grids) => Some(grids),
            Err(e) => panic!("reward grids of chain block {selected_parent} are missing ({e}): resync this node from scratch"),
        }
    }

    /// Verify that the current block fully respects its own UTXO view. We define a block as
    /// UTXO valid if all the following conditions hold:
    ///     1. The block header includes the expected `utxo_commitment`.
    ///     2. The block header includes the expected `accepted_id_merkle_root`.
    ///     3. The block header includes the expected `pruning_point`.
    ///     4. The block coinbase transaction rewards the mergeset blocks correctly.
    ///     5. All non-coinbase block transactions are valid against its own UTXO view.
    pub(super) fn verify_expected_utxo_state<V: UtxoView + Sync>(
        &self,
        ctx: &mut UtxoProcessingContext,
        selected_parent_utxo_view: &V,
        header: &Header,
        // Diff from the committed virtual to this block's selected parent (for ratio-reward balances).
        sp_diff: &UtxoDiff,
    ) -> BlockProcessResult<Option<keryx_smt_store::processor::SmtBuild>> {
        // Verify header UTXO commitment
        let expected_commitment = ctx.multiset_hash.finalize();
        if expected_commitment != header.utxo_commitment {
            return Err(BadUTXOCommitment(header.hash, header.utxo_commitment, expected_commitment));
        }
        trace!("correct commitment: {}, {}", header.hash, expected_commitment);

        let (expected_accepted_id_merkle_root, smt_build) = if self.toccata_activation.is_active(header.daa_score) {
            // KIP-21: compute seq_commit from SMT lane processing
            let (hash, build) = self.recompute_seq_commit(ctx, header)?;
            (hash, Some(build))
        } else {
            (self.calc_accepted_id_merkle_root(ctx.accepted_tx_ids.iter().copied(), ctx.selected_parent()), None)
        };

        // Verify header accepted_id_merkle_root
        if expected_accepted_id_merkle_root != header.accepted_id_merkle_root {
            return Err(BadAcceptedIDMerkleRoot(header.hash, header.accepted_id_merkle_root, expected_accepted_id_merkle_root));
        }

        let txs = self.block_transactions_store.get(header.hash).unwrap();

        // Verify coinbase transaction. The two diffs (committed-virtual → selected parent, then
        // selected parent → this block via its mergeset) let the ratio-reward bracket be evaluated at
        // this block's own view from the virtual-anchored balance index.
        //
        // Skipped while `trust_coinbase()` holds (archival node, `KERYX_TRUST_COINBASE` operator
        // opt-in, or still inside our own fast-sync production-index catch-up window — see its doc):
        // the `utxo_commitment` verified above already pins this block's resulting UTXO set to the
        // canonical chain, so the block's coinbase outputs are trusted without re-deriving the ratio
        // bracket — which such a node cannot yet reproduce for the post-fork canonical chain.
        // Coinbase ratio/tier verification. Enforcement requires the relaunch-frontier gate
        // (`ratio_verification_activation`, so non-revalidatable pre-relaunch history is trusted — its
        // `utxo_commitment`, checked above, pins the state) AND the node not being in a trust window
        // (archival / `KERYX_TRUST_COINBASE` / fast-sync catch-up). With the gate set to `never()`,
        // enforcement is OFF (observe-only) network-wide — the relaunch runs while we confirm the
        // prefix-sum makes all nodes agree, then enforcement is switched on by setting the gate DAA.
        //
        // When not enforcing, the expected coinbase is only computed under `KERYX_RATIO_DEBUG`
        // (cross-node comparison logs). The ratio balances fold `sp_diff`, which grows with the
        // distance from the committed virtual — computing it per block turns a long re-validation
        // walk quadratic, so a trusted transition must not pay for a comparison it discards.
        let enforce = self.ratio_verification_activation.is_active(header.daa_score) && !self.trust_coinbase_at(header.daa_score);
        let mergeset_non_daa = self.daa_excluded_store.get_mergeset_non_daa(header.hash).unwrap();
        // The reserve after every chain block, trusted or not, is read off its actual coinbase: a
        // verified coinbase equals the expected one, so this is the rule's own fold, and a trusted one
        // carries the chain's value within the range the rule allows for any holder ratio.
        let tier_reserve = self.tier_reserve_before(ctx.selected_parent(), header.daa_score);
        let reward_grids = self.reward_grids_before(ctx.selected_parent(), header.daa_score);
        let (reward_mints, minted) = self.service_reward_mints_for(ctx.selected_parent(), reward_grids.as_ref());
        if let Some(grids) = ctx.reward_grids_after.as_mut() {
            grids.minted = minted;
        }
        if let Some(before) = tier_reserve {
            let tier_bps_by_block = self.tier_bps_by_block(&ctx.ghostdag_data, &mergeset_non_daa, header.daa_score, reward_grids.as_ref());
            let suspended_blues = self.suspended_blues(&ctx.ghostdag_data, &mergeset_non_daa, header.daa_score);
            let rewarded = self.coinbase_manager.tier_reserve_entries(
                &ctx.ghostdag_data,
                &ctx.mergeset_rewards,
                &mergeset_non_daa,
                &tier_bps_by_block,
                &suspended_blues,
            );
            let rule = self.coinbase_manager.tier_reserve_rule(header.daa_score);
            let lowest_ratio = reward_grids.as_ref().map_or(RATIO_REWARD_BPS_V3[0], |g| g.holder(header.daa_score).bps[0]);
            let bounds = tier_reserve_bounds(rule, before, &rewarded, lowest_ratio);
            let implied = self.coinbase_manager.tier_reserve_implied(
                before.reserve,
                &txs[0],
                &ctx.ghostdag_data,
                &ctx.mergeset_rewards,
                &mergeset_non_daa,
                &reward_mints,
            );
            match implied {
                Some(reserve) if (bounds.min..=bounds.max).contains(&reserve) => {
                    ctx.tier_reserve_after = Some(TierReserve { reserve, ask_average: bounds.ask_average })
                }
                _ => return Err(BadCoinbaseTransaction),
            }
            if rule.keeps_ratio_shortfall {
                let overflow = self.coinbase_manager.tier_reserve_overflow(
                    &txs[0],
                    &ctx.ghostdag_data,
                    &ctx.mergeset_rewards,
                    &mergeset_non_daa,
                    &suspended_blues,
                    &reward_mints,
                );
                if !overflow.is_some_and(|burned| burned == 0 || rule.cap.is_some_and(|cap| implied == Some(cap))) {
                    return Err(BadCoinbaseTransaction);
                }
            }
        }
        if enforce || std::env::var("KERYX_RATIO_DEBUG").is_ok() {
            self.verify_coinbase_transaction(
                &txs[0],
                header.daa_score,
                &ctx.ghostdag_data,
                &ctx.mergeset_rewards,
                &mergeset_non_daa,
                &[sp_diff, &ctx.mergeset_diff],
                tier_reserve,
                reward_grids.as_ref(),
                &reward_mints,
                enforce,
            )?;
        }

        // Verify the header pruning point. It must precede every read keyed on it.
        let reply = self.verify_header_pruning_point(header, ctx.ghostdag_data.to_compact())?;
        ctx.pruning_sample_from_pov = Some(reply.pruning_sample);

        // Sealed service-state commitment: the header must commit the canonical service state
        // at its own pruning point. This runs in chain order (the local flush frontier is at
        // least finality-deep past the pruning point), and is skipped in the same trust windows
        // as the coinbase check — a node that cannot yet reproduce the fold trusts the
        // utxo-commitment-pinned chain instead.
        if keryx_consensus_core::pom::service_commit_active(header.daa_score)
            && !self.trust_coinbase_at(header.daa_score)
            && let Some(expected) = self.expected_service_state_hash(header)?
            && header.service_state_hash != expected
        {
            return Err(BadServiceStateCommitment(header.hash, header.service_state_hash, expected));
        }

        // SALT v2 hardfork: log once at the exact activation DAA score.
        if header.daa_score == self.pow_salt_v2_activation.daa_score() {
            info!(
                "=== SALT v2 HARDFORK ACTIVATED at DAA {} — KeryxHash domain salt switched to v2, pre-v1.2.2 miners now rejected ===",
                header.daa_score
            );
        }

        // SALT v4 hardfork (chain relaunch on stock difficulty): log once at activation.
        if header.daa_score == self.pow_salt_v4_activation.daa_score() {
            info!(
                "=== SALT v4 HARDFORK ACTIVATED at DAA {} — KeryxHash salt switched to v4, stock difficulty (no reset); chain relaunched off the abandoned SALT-v3 spiral, older binaries now rejected ===",
                header.daa_score
            );
        }

        // H3 hardfork (PoM block-level): log once at the exact activation DAA score.
        if header.daa_score == self.pom_level_activation.daa_score() {
            info!("════════════════ KERYX HARDFORK H3 · DAA {} ════════════════", header.daa_score);
            info!("  Header        — pomFinalState committed in the block hash; header-only PoW checks restored");
            info!("  Block levels  — real levels back (bounded pruning proof, from-scratch IBD)");
            info!("  PoM salt      — walk + pow folds now salted; pre-H3 binaries rejected");
            info!("  Ratio v2      — production counted per paid blue over a DAA-sized 24h window");
            info!("  Coinbase cap  — output limit aligned with the OPoI builder (3*(K+1)+4)");
            info!("═══════════════════════════════════════════════════════════════");
        }

        // Bundled hardfork (OPoI v2 + PoM + holder-reward share one mainnet activation DAA). Emit a
        // single consolidated banner listing whichever of the three activate exactly at this block's
        // DAA score. The gates are independent fields, so on a network that staggers them the banner
        // still fires correctly at each distinct activation DAA; `never()` (= u64::MAX) never matches.
        {
            let mut lines: Vec<&str> = Vec::new();
            if header.daa_score == self.pom_activation.daa_score() {
                lines.push("  PoM           — Proof-of-Model mining live; kHeavyHash retired (1 GPU = 1 tier); non-PoM miners rejected");
            }
            if header.daa_score == self.opoi_v2_activation.daa_score() {
                lines.push("  OPoI v2       — uncensored model lineup now enforced");
            }
            if header.daa_score == self.ratio_reward_activation.daa_score() {
                lines.push("  Holder-reward — miner cut weighted by KRX holdings; the shortfall is burned");
            }
            if !lines.is_empty() {
                info!("════════════════ KERYX HARDFORK · DAA {} ════════════════", header.daa_score);
                for line in lines {
                    info!("{line}");
                }
                info!("═══════════════════════════════════════════════════════════════");
            }
        }

        // H4 hardfork (coin-age holder-reward v3): fire on the FIRST block at or after the gate,
        // not on an exact DAA match — a chain block's daa_score advances by its mergeset's DAA-added
        // count and routinely skips the exact activation value at 10 BPS. Bounded to a window past
        // the gate (BANNER_MAX_LAG) so a node booting already synced far beyond H4 no longer
        // re-prints it on every restart. `compare_exchange` keeps it to one print per process (the
        // first post-gate block within the window, whether reached live or during IBD).
        if banner_should_fire(self.coin_age_activation, header)
            && COIN_AGE_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            // Header carries the GATE score (the fork's identity, always exact), not this block's —
            // a node restarting long after the fork also prints this once, and `header.daa_score`
            // would then read as if H4 had just fired. The observed block goes in the footer.
            info!("════════════════ KERYX HARDFORK H4 · DAA {} ════════════════", self.coin_age_activation.daa_score());
            info!("  Holder-reward — ratio numerator is now the coin-age effective balance, not the balance snapshot");
            info!("  Coin age      — FIFO carry-over anchors per output; age resets on transfer, survives consolidation");
            info!("  Maturity      — a coin ramps linearly to full weight over W = {} DAA", self.coin_age_maturity_w);
            info!("  UTXO muhash   — per-coin effective_daa now committed in the multiset");
            info!("  Rotation      — moving a pot to a fresh address no longer buys the top bracket");
            info!("  Bracket table — floor 50% (was 40%), ramp to 100% now spans 90 days (was 30)");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // H5.3 relaunch banner. Same latching shape as H4 — fires on the first block at or AFTER
        // the gate, never on strict equality: the DAA score is a cumulative count and routinely
        // skips the exact activation value at 10 BPS, so an equality test would leave the banner
        // silent and its absence would read as "the fork did not activate".
        if banner_should_fire(self.difficulty_reset_activation_h5_3, header)
            && H5_3_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H5.3 · DAA {} ════════════════", self.difficulty_reset_activation_h5_3.daa_score());
            info!("  Relaunch      — chain restarted at the last score preceding the coin-age divergence incident");
            info!("  Difficulty    — reset window open: blocks build at genesis bits until the DAA re-converges");
            info!("  Separation    — the abandoned branch carries the inherited bits and is rejected from here on");
            info!("  Miners        — unchanged: no walk-seed rotation, existing rigs keep mining");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // H5.4 relaunch banner. Same latching shape as H4/H5.3 — fires on the first block at or
        // AFTER the gate, never on strict equality (the DAA score routinely skips the exact
        // activation value at 10 BPS).
        if banner_should_fire(self.difficulty_reset_activation_h5_4, header)
            && H5_4_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H5.4 · DAA {} ════════════════", self.difficulty_reset_activation_h5_4.daa_score());
            info!("  Relaunch      — chain restarted from the pre-incident base after the PoM proof-transport wedge");
            info!("  Difficulty    — reset window open: blocks build at genesis bits until the DAA re-converges");
            info!("  Separation    — un-upgraded nodes expect the inherited (decayed) bits and are cut off from here on");
            info!("  Miners        — unchanged: no walk-seed rotation, existing rigs keep mining");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // H10 banner. Same latching shape as the others.
        if banner_should_fire(self.h10_activation, header)
            && H10_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H10 · DAA {} ════════════════", self.h10_activation.daa_score());
            info!("  PoM seed      — new walk-seed derivation from this block on; proof format unchanged");
            info!("  Miners        — MANDATORY update: blocks mined with the v4 seed are rejected from here on");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // H11 banner. Same latching shape as the others.
        if banner_should_fire(self.service_ledger_activation, header)
            && H11_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H11 · DAA {} ════════════════", self.service_ledger_activation.daa_score());
            info!("  Service ledger — canonical snapshot at each pruning sample, committed in `serviceStateHash`");
            info!("  Sync          — a fresh node imports the snapshot with the pruning point (protocol v12), no handoff band");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }
        if banner_should_fire(self.production_index_activation, header)
            && H12_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H12 · DAA {} ════════════════", self.production_index_activation.daa_score());
            info!("  Ratio index   — production prefix snapshot at each pruning sample, committed in `serviceStateHash`");
            info!("  Sync          — a fresh node imports the index with the pruning point (protocol v13); ratio verification exact from the first block");
        }
        if banner_should_fire(self.exact_verification_activation, header)
            && H13_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H13 · DAA {} ════════════════", self.exact_verification_activation.daa_score());
            info!("  Verification  — coinbase and `serviceStateHash` enforced by every node; the chain was trusted before the gate");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        if banner_should_fire(self.private_inference_activation, header)
            && H14_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H14 · DAA {} ════════════════", self.private_inference_activation.daa_score());
            info!("  Privacy       — every AiRequest is sealed to the whole cohort of its tier; plaintext requests are rejected");
            info!("  Answers       — sealed answers travel inline on-chain; miners no longer need IPFS");
            info!("  Requests      — prompts up to 64 KiB (compressed)");
            info!("  Pricing       — fixed inference reward per model (0.5 KRX for tier 0, +0.5 KRX per tier), no token surcharge");
            info!("  Models        — tier 3: Qwen3.8-27B replaces Qwen3.6-27B");
            info!("  IBD           — recent blocks received during sync must carry a verified possession proof");
            info!("  Seed          — new PoM walk seed: miners must run the H14 release");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        if banner_should_fire(self.verifiable_inference_activation, header)
            && H15_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H15 · DAA {} ════════════════", self.verifiable_inference_activation.daa_score());
            info!("  ▶ VERIFIABLE INFERENCE — every AI answer is now proven on-chain");
            info!("    Trace         — every AiResponse commits the trace of its inference; untraced answers are not credited");
            info!("    Audit         — every traced response is audited: the responder opens the drawn points in an opening transaction");
            info!("    Trace chain   — openings are chained layer to layer, from the request-bound prompt prefix to the generated tokens");
            info!("    Attention     — openings also prove the attention of a drawn layer over the whole context");
            info!("    Sanctions     — a missing or failed opening is struck");
            info!("    Answers       — sealed answer bodies capped at {} KiB", keryx_inference::ai_payload::MAX_AI_RESPONSE_PRIVATE_BODY_LEN_H15 / 1024);
            info!("    Service       — answer deadlines follow the measured work of each request and the queue of each miner");
            info!("    Context       — a silent miner is not struck on a prompt beyond its tier context unless another proved it fit");
            info!("    Reward        — the inference reward is drawn among the miners credited on the request");
            info!("  ▶ PROOF-OF-MODEL v5 — mining a tier now takes the card that can serve it");
            info!("    Context pad   — the walk also covers a per-tier context buffer: minimum card 8/12/16/24/32 GB for tiers 0-4");
            info!("  ▶ HOLDER REWARD — new bracket table");
            info!("    Brackets      — 5% with nothing held, 80% at 80 days of production held, 100% at 120 days");
            info!("  ▶ MANDATORY UPDATE — miners must run the H15 release");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        if banner_should_fire(self.uniform_strike_activation, header)
            && H16_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H16 · DAA {} ════════════════", self.uniform_strike_activation.daa_score());
            info!("  ▶ SERVICE RULES — one ladder, the same verdict on every node");
            info!("    Strikes       — every miss follows the same ladder, at most one strike per hour per miner");
            info!("    Requests      — a request strikes a miner at most once");
            info!("    Suspensions   — applied identically on every node");
            info!("    Untraced      — an untraced answer on an audited tier does not serve its request");
            info!("    Audit queue   — a new audit pushes back the open audits of the same escrow key");
            info!("  ▶ PROOF-OF-MODEL — more VRAM headroom for the desktop on minimum cards");
            info!("  ▶ MANDATORY UPDATE — node v1.6.7 or newer, miner 0.6.0 or newer");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        if banner_should_fire(self.ratio_probation_activation, header)
            && H17_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H17 · DAA {} ════════════════", self.ratio_probation_activation.daa_score());
            info!("  ▶ HOLDER REWARD — the bracket of an address that resumes production follows its recent production");
            info!("  ▶ MANDATORY UPDATE — node v1.6.8 or newer");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        if banner_should_fire(self.h18_activation, header)
            && H18_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H18 · DAA {} ════════════════", self.h18_activation.daa_score());
            info!("  ▶ NEW LINEUP — eight tiers");
            info!("    Tier 0 (8 GB)    — Kev-4B");
            info!("    Tier 1 (12 GB)   — Qwen3.5-9B Q8_0");
            info!("    Tier 2 (16 GB)   — Gemma-4-26B-A4B");
            info!("    Tier 3 (24 GB)   — Inkling-2-Mini");
            info!("    Tier 4 (32 GB)   — Qwen3.8-27B TURBO");
            info!("    Tier 5 (96 GB)   — GLM-5.3-Flash");
            info!("    Tier 6 (141 GB)  — DeepSeek-V4.1-Flash");
            info!("  ▶ TIER RESERVE — the tier reward that lower tiers do not earn funds the bonus of tiers 5 and 6");
            info!("  ▶ MANDATORY UPDATE — node v1.6.9 or newer");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // H6 banner. Same latching shape as the others — fires once, on the first block at or
        // after the gate, only for a live crossing (see `banner_should_fire`).
        if banner_should_fire(self.pom_v3_activation, header)
            && H6_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H6 · DAA {} ════════════════", self.pom_v3_activation.daa_score());
            info!("  PoM v3        — matrix-walk possession proof; new model lineup (Qwen3.5-9B tier 0)");
            info!("  Escrow        — MANDATORY: blocks without `/escrow:` + a valid `/esig:` delegation cert are invalid");
            info!("  Identity      — strikes, suspensions and standing follow the payout address, not the hot escrow key");
            info!("  Sealed state  — burns/strikes/sightings committed in headers, downloaded and verified at IBD");
            info!("  Standing      — fresh identities mine at the floor tier rate for the probation window");
            info!("  Service-bond  — silent cohort members escalate: burn → slash-all → suspension; serving resets");
            info!("  Escrow lock   — CSV extended to ~22h; ~10h of claims stay burnable");
            info!("  Difficulty    — reset window open at the gate");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // H7 banner. Same latching shape as the others — fires once, on the first block at or
        // after the gate, only for a live crossing (see `banner_should_fire`).
        if banner_should_fire(self.service_bond_v2_activation, header)
            && H7_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H7 · DAA {} ════════════════", self.service_bond_v2_activation.daa_score());
            info!("  Service bond  — v2: the audit stops striking miners for losing a race");
            info!("  Window        — every cohort member gets a {} DAA base (~5 min) to see and serve a request", keryx_consensus_core::collateral::SERVICE_WINDOW_BASE_DAA_V2);
            info!("  Cohort        — eligibility tightens to {} DAA past the last proven tier block", keryx_consensus_core::collateral::SERVICE_ELIGIBILITY_WINDOW_DAA_V2);
            info!("  First miss    — uniform {}-claim burn; a young identity no longer loses its whole vault", keryx_consensus_core::collateral::STRIKE_1_BURN_CLAIMS);
            info!("  Standing      — probation-only: a strike keeps its burn but no longer demotes the reward rate");
            info!("  Rate-limit    — a served response no longer disarms the one-strike-per-interval limit");
            info!("  Miners        — unchanged: no model or walk changes, existing rigs keep mining");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        if banner_should_fire(self.reward_routing_activation, header)
            && H8_BANNER_LOGGED.compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed).is_ok()
        {
            info!("════════════════ KERYX HARDFORK H8 · DAA {} ════════════════", self.reward_routing_activation.daa_score());
            info!("  Inference     — the reward goes to the FIRST miner whose response is accepted, not a client-designated key");
            info!("  Requests      — lock their reward in a keyless vault output; no answer within the horizon = burned");
            info!("  Coinbase      — mints finalized rewards to the winner's payout address (up to {} per block)", keryx_consensus_core::collateral::MAX_REWARD_MINTS_PER_BLOCK);
            info!("  Miners        — unchanged: no model or walk changes, existing rigs keep mining");
            info!("  (first block seen at/after the gate: daa {})", header.daa_score);
            info!("═══════════════════════════════════════════════════════════════");
        }

        // Signed (v2) AiResponse payloads only become valid at the service-bond gate; before it
        // this keeps the fixed 78-byte rule every deployed node enforces. The gate also brings
        // the max_tokens cap on AiRequests.
        if !self.pom_v3_activation.is_active(header.daa_score) {
            for tx in txs.iter().skip(1) {
                if tx.is_ai_response() && tx.payload.len() != keryx_inference::AI_RESPONSE_PAYLOAD_LEN {
                    return Err(AiResponseV2BeforeActivation(tx.id()));
                }
            }
        } else {
            let lineup = self.lineup_at(header.daa_score);
            for tx in txs.iter().skip(1) {
                if tx.is_ai_request()
                    && let Some(req) = AiRequestPayload::deserialize(&tx.payload)
                {
                    let cap = model_max_tokens_cap(&req.model_id, lineup);
                    if req.max_tokens > cap {
                        return Err(AiRequestMaxTokensExceeded(tx.id(), req.max_tokens, cap));
                    }
                }
            }
        }
        if self.h18_activation.is_active(header.daa_score) {
            let lineup = self.lineup_at(header.daa_score);
            for tx in txs.iter().skip(1) {
                if tx.is_ai_request()
                    && let Some(req) = AiRequestPayload::deserialize(&tx.payload)
                    && req.max_tokens != 0
                    && keryx_consensus_core::config::params::is_decision_model(&req.model_id, lineup)
                {
                    return Err(AiRequestDecisionMaxTokens(tx.id(), req.max_tokens));
                }
            }
        }

        // OPoI Phase 3 hardfork: enforce model capability declarations after activation.
        if self.model_cap_enforcement_activation.is_active(header.daa_score) {
            if header.daa_score == self.model_cap_enforcement_activation.daa_score() {
                info!(
                    "=== OPoI HARDFORK ACTIVATED at DAA {} — UTXO escrow + model cap enforcement now live ===",
                    header.daa_score
                );
            }
            self.check_ai_response_model_caps(&txs)?;

            // Fast-fail: every AiRequest rule the transaction alone decides (reward and fee
            // floors, escrow output structure) is checked HERE rather than after the parallel
            // UTXO validation below — only `calculated_fee >= priority_fee` genuinely needs the
            // UTXO result. A single malformed or underpaid AiRequest poisons every block that
            // includes it, and each one otherwise costs a full UTXO pass to reach a verdict the
            // transaction already determines. Scheduling only: the rules, and the resulting
            // disqualification, are unchanged, so patched and unpatched nodes agree and no gate
            // is needed. (The complementary fix is upstream — keeping such a tx out of the
            // mempool so honest miners never include it and lose their block.)
            check_ai_request_payload_rules_all(&txs, self.ai_reward_minimums(header.daa_score), self.ai_request_price(header.daa_score, ctx.selected_parent()), self.reward_routing_activation.is_active(header.daa_score))?;
        }

        // Verify the first parent is the selected parent
        //
        // Purpose: Enables seqcommit opcode verification for syncees. By enforcing this rule,
        // a node can trustlessly verify the selected chain segment below the pruning point
        // (PP) simply by walking back through first-parents, avoiding a full GHOSTDAG
        // computation over the historical DAG.
        //
        // Design Note: This is enforced as a chain-qualification rule rather than
        // header-validity. This maintains compatibility with protocols like DAGKNIGHT,
        // which may not compute selected parents for every block, while still securing
        // the pruning point (which is a qualified chain block by definition).
        if self.toccata_activation.is_active(header.daa_score) {
            let selected_parent = ctx.ghostdag_data.selected_parent;
            let first_parent = header.direct_parents()[0];
            if first_parent != selected_parent {
                return Err(WrongSelectedParentOrder(header.hash, selected_parent, first_parent));
            }
        }

        // Final chain qualification condition: verify all transactions are valid in context.
        //
        // We verify this chain block's transactions in the same way they were built and checked by
        // build_block_template -> validate_block_template_transaction: use the block DAA score as the
        // POV DAA score, and use the selected parent as the seqcommit context. Later, calculate_utxo_state
        // relies on this check when replaying this block as a selected parent.
        let current_utxo_view = selected_parent_utxo_view.compose(&ctx.mergeset_diff);
        let validated_transactions = self.validate_transactions_in_parallel(
            &txs,
            &current_utxo_view,
            header.daa_score,
            header.daa_score,
            TxValidationFlags::Full,
            ctx.selected_parent(),
        );
        if validated_transactions.len() < txs.len() - 1 {
            // Some non-coinbase transactions are invalid
            return Err(InvalidTransactionsInUtxoContext(txs.len() - 1 - validated_transactions.len(), txs.len() - 1));
        }

        // Enforce AiRequest inference_reward minimums and fee coverage after activation.
        if self.model_cap_enforcement_activation.is_active(header.daa_score) {
            check_ai_request_inference_rewards(&txs, &validated_transactions, self.ai_reward_minimums(header.daa_score), self.ai_request_price(header.daa_score, ctx.selected_parent()), self.reward_routing_activation.is_active(header.daa_score))?;
        }

        Ok(smt_build)
    }

    /// The `AiRequest` reward-minimum table in force at `daa_score`. DAA-gated so IBD re-validates
    /// historical blocks against the lineup of their own era: H4 swaps to the candle-free floors
    /// (new model_ids, so the H2 table matches nothing post-H4), H2 adds Qwen3-1.7B and 70B-Q2, and
    /// OPoI v2 introduced the uncensored lineup. Resolved in one place so the pre-UTXO fast path,
    /// the full block check and mempool admission cannot read different tables for the same score.
    pub(super) fn ai_reward_minimums(&self, daa_score: u64) -> &[([u8; 32], u64)] {
        if self.h18_activation.is_active(daa_score) {
            INFERENCE_REWARD_MINIMUMS_H18
        } else if self.private_inference_activation.is_active(daa_score) {
            INFERENCE_REWARD_MINIMUMS_FLAT
        } else if self.pom_v3_activation.is_active(daa_score) {
            INFERENCE_REWARD_MINIMUMS_V2_H6
        } else if self.coin_age_activation.is_active(daa_score) {
            INFERENCE_REWARD_MINIMUMS_V2_H4
        } else if self.inference_min_h2_activation.is_active(daa_score) {
            self.inference_reward_minimums_v2_h2
        } else if self.opoi_v2_activation.is_active(daa_score) {
            self.inference_reward_minimums_v2
        } else {
            self.inference_reward_minimums
        }
    }

    /// How the `inference_reward` and `priority_fee` floors of a request follow it in a block at
    /// `daa_score` over `selected_parent`.
    pub(super) fn ai_request_price(&self, daa_score: u64, selected_parent: Hash) -> RequestPrice {
        self.ai_request_price_at(daa_score, self.krx_rates_before(selected_parent, daa_score).as_ref())
    }

    /// [`Self::ai_request_price`], or `None` while the KRX rates of `selected_parent` are not known yet.
    pub(super) fn ai_request_price_if_known(&self, daa_score: u64, selected_parent: Hash) -> Option<RequestPrice> {
        let pending = self.h19_activation.is_active(daa_score)
            && selected_parent != self.genesis.hash
            && self.h19_activation.is_active(self.headers_store.get_daa_score(selected_parent).unwrap())
            && self.krx_rates_store.get(selected_parent).is_err();
        (!pending).then(|| self.ai_request_price(daa_score, selected_parent))
    }

    fn ai_request_price_at(&self, daa_score: u64, rates: Option<&KrxRates>) -> RequestPrice {
        if let Some(rates) = rates {
            let rate = rates.accepted(daa_score, KRX_RATE_INITIAL);
            if self.ignition_activation.is_active(daa_score) { RequestPrice::InFull(rate, self.lineup_at(daa_score)) } else { RequestPrice::AtRate(rate) }
        } else if self.private_inference_activation.is_active(daa_score) {
            RequestPrice::PerStep(0)
        } else {
            RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP)
        }
    }

    fn verify_header_pruning_point(
        &self,
        header: &Header,
        ghostdag_data: CompactGhostdagData,
    ) -> BlockProcessResult<PruningPointReply> {
        let reply = self.pruning_point_manager.expected_header_pruning_point(ghostdag_data);
        if reply.pruning_point != header.pruning_point {
            return Err(WrongHeaderPruningPoint(reply.pruning_point, header.pruning_point));
        }
        Ok(reply)
    }

    fn verify_coinbase_transaction(
        &self,
        coinbase: &Transaction,
        daa_score: u64,
        ghostdag_data: &GhostdagData,
        mergeset_rewards: &BlockHashMap<BlockRewardData>,
        mergeset_non_daa: &BlockHashSet,
        // Diffs from the committed virtual to this block's own view, for ratio-reward balances.
        view_diffs: &[&UtxoDiff],
        // Tier reserve before this block, under the reserve rule.
        tier_reserve: Option<TierReserve>,
        // Reward grids before this block, from Ignition.
        reward_grids: Option<&RewardGrids>,
        reward_mints: &[(ScriptPublicKey, u64)],
        // When false (observe-only): compute the expected coinbase and LOG any mismatch, but do NOT
        // reject the block. Lets the network run while we confirm the producer and validators compute
        // the identical coinbase (logs comparable across nodes) before enforcement is switched on.
        enforce: bool,
    ) -> BlockProcessResult<()> {
        // Extract only miner data from the provided coinbase
        let miner_data = self.coinbase_manager.deserialize_coinbase_payload(&coinbase.payload).unwrap().miner_data;
        let tier_bps_by_block = self.tier_bps_by_block(ghostdag_data, mergeset_non_daa, daa_score, reward_grids);
        let ratio_bps_by_block = self.ratio_bps_by_block(ghostdag_data, mergeset_non_daa, mergeset_rewards, daa_score, view_diffs, reward_grids);
        let suspended_blues = self.suspended_blues(ghostdag_data, mergeset_non_daa, daa_score);
        let expected_coinbase = self
            .coinbase_manager
            .expected_coinbase_transaction(
                daa_score,
                miner_data,
                ghostdag_data,
                mergeset_rewards,
                mergeset_non_daa,
                &tier_bps_by_block,
                &ratio_bps_by_block,
                tier_reserve,
                &suspended_blues,
                reward_mints,
            )
            .unwrap()
            .tx;
        if hashing::tx::hash(coinbase) != hashing::tx::hash(&expected_coinbase) {
            // Diagnostic: pinpoint why the coinbase differs (tier vs ratio vs amounts). Logged at WARN
            // only when it causes a real rejection (`enforce`); in observe-only it would fire for every
            // trusted transition/history block, so it stays at DEBUG to avoid spamming normal logs.
            let detail = format!(
                "COINBASE MISMATCH enforce={} daa={} tier_bps={:?} ratio_bps={:?} actual_outs={:?} expected_outs={:?}",
                enforce,
                daa_score,
                tier_bps_by_block,
                ratio_bps_by_block,
                coinbase.outputs.iter().map(|o| o.value).collect::<Vec<_>>(),
                expected_coinbase.outputs.iter().map(|o| o.value).collect::<Vec<_>>(),
            );
            if enforce {
                warn!("{}", detail);
                return Err(BadCoinbaseTransaction);
            }
            // Observe-only: block is accepted; keep the comparison at debug level.
            debug!("{}", detail);
            Ok(())
        } else {
            Ok(())
        }
    }

    /// Tier-reward map consumed by `expected_coinbase_transaction`: for each rewarded blue, the
    /// subsidy multiplier (bps) of its cryptographically-proven PoM tier (persisted at body commit
    /// in `pom_tier_store`). Both the validator and the template builder derive it identically from
    /// the same store, so the coinbase they produce agrees deterministically. Returns an empty map
    /// before `pom_activation` (⇒ every miner cut paid in full, no penalty, no burn). A blue with no
    /// stored tier (cannot happen for a valid post-fork block — `check_pom_proof` requires the proof)
    /// is simply left out, falling back to the full cut on the coinbase side.
    /// Blue block hashes whose producer is under a finality-deep service-bond suspension as of this
    /// block — their miner cut is burned by `expected_coinbase_transaction`. Derived from the
    /// reorg-immune suspended set (populated in-order during virtual resolution, finality-deep), so
    /// every H6 node computes the identical set at this block's view. Empty pre-H6.
    pub(super) fn suspended_blues(
        &self,
        ghostdag_data: &GhostdagData,
        mergeset_non_daa: &BlockHashSet,
        pov_daa_score: u64,
    ) -> BlockHashSet {
        let mut set = BlockHashSet::new();
        if !self.pom_v3_activation.is_active(pov_daa_score) || self.service_suspended.read().is_empty() {
            return set;
        }
        let at_parent = self.suspension_pov_activation.is_active(pov_daa_score);
        let judged_at = if at_parent { self.headers_store.get_daa_score(ghostdag_data.selected_parent).unwrap() } else { pov_daa_score };
        for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
            let txs = self.block_transactions_store.get(*blue).unwrap();
            let coinbase = self.coinbase_manager.deserialize_coinbase_payload(&txs[0].payload).unwrap();
            // Identity is the payout SPK key: rotating the hot escrow key does not shed a
            // suspension.
            let identity = keryx_consensus_core::collateral::miner_key(&coinbase.miner_data.script_public_key);
            // A suspension from the per-tier strike rule covers the blocks of its tier only.
            let tier_key = keryx_consensus_core::collateral::strike_key(&identity, self.headers_store.get_header(*blue).unwrap().pom_tier);
            if self.is_producer_suspended(&identity, judged_at, at_parent) || self.is_producer_suspended(&tier_key, judged_at, at_parent) {
                set.insert(*blue);
            }
        }
        set
    }

    /// The service-state commitment `header` must carry. `None` when it commits to a pruning
    /// point older than every ledger snapshot this node holds: the snapshot cannot be re-derived
    /// locally, so the check is skipped for that header.
    pub(super) fn expected_service_state_hash(&self, header: &Header) -> BlockProcessResult<Option<Hash>> {
        let pp_daa = self.headers_store.get_daa_score(header.pruning_point).map_err(|_| UnknownHeaderPruningPoint(header.pruning_point))?;
        let rows = self.service_commit_index.commitment_at(pp_daa);
        if !self.service_ledger_activation.is_active(header.daa_score) {
            return Ok(Some(rows));
        }
        let ledger = match self.service_ledger_hash_at(header.pruning_point) {
            Some(ledger) => ledger,
            None if pp_daa < self.service_ledger_floor_daa() => return Ok(None),
            None => return Err(MissingServiceLedgerSnapshot(header.pruning_point)),
        };
        if !self.production_index_activation.is_active(header.daa_score) {
            return Ok(Some(keryx_consensus_core::collateral::service_commitment_v2(rows, ledger)));
        }
        let v4 = self.exact_verification_activation.is_active(header.daa_score);
        let production = if v4 {
            self.production_index_relative_hash_at(header.pruning_point)
        } else {
            self.production_index_hash_at(header.pruning_point)
        };
        match production {
            Some(production) if v4 => Ok(Some(keryx_consensus_core::collateral::service_commitment_v4(rows, ledger, production))),
            Some(production) => Ok(Some(keryx_consensus_core::collateral::service_commitment_v3(rows, ledger, production))),
            None if pp_daa < self.production_index_floor_daa() => Ok(None),
            None => Err(MissingProductionIndexSnapshot(header.pruning_point)),
        }
    }

    /// Tier reserve a block at `daa_score` starts from: its selected parent's, `None` before the
    /// reserve rule. A selected parent below the gate starts the reserve at zero.
    pub(super) fn tier_reserve_before(&self, selected_parent: Hash, daa_score: u64) -> Option<TierReserve> {
        if !self.h18_activation.is_active(daa_score) {
            return None;
        }
        if selected_parent == self.genesis.hash
            || !self.h18_activation.is_active(self.headers_store.get_daa_score(selected_parent).unwrap())
        {
            return Some(TierReserve::default());
        }
        match self.tier_reserve_store.get(selected_parent) {
            Ok(reserve) => Some(reserve),
            Err(e) => panic!("tier reserve of chain block {selected_parent} is missing ({e}): resync this node from scratch"),
        }
    }

    pub(super) fn tier_bps_by_block(
        &self,
        ghostdag_data: &GhostdagData,
        mergeset_non_daa: &BlockHashSet,
        pov_daa_score: u64,
        reward_grids: Option<&RewardGrids>,
    ) -> BlockHashMap<u64> {
        let mut map = BlockHashMap::new();
        if !self.pom_activation.is_active(pov_daa_score) {
            return map;
        }
        // Reward schedule gated per block by daa_score (5-tier H6 once pom_v3 is live, else 5-tier H2,
        // else legacy 4-tier), keyed on this block's own daa_score to match `pom_tiers` under IBD.
        // A blue from before the H19 gate keeps the H18 schedule its tier number belongs to.
        // From Ignition the published grid in force at this block replaces the H19 schedule.
        let published = reward_grids.map(|g| g.tiers(pov_daa_score).0);
        let schedule_of = |blue_daa_score: u64| {
            if let Some(grid) = published.as_ref().filter(|_| self.h19_activation.is_active(blue_daa_score)) {
                return grid.as_slice();
            }
            tier_reward_bps(
                self.very_light_activation.is_active(pov_daa_score),
                self.pom_v3_activation.is_active(pov_daa_score),
                self.h18_activation.is_active(pov_daa_score),
                self.h19_activation.is_active(pov_daa_score) && self.h19_activation.is_active(blue_daa_score),
            )
        };
        // H6: the tier bonus is gated on standing — an identity in probation earns the floor
        // rate whatever tier it proves, so rotating identities forfeits the bonus for the whole
        // probation. Before service_bond_v2 a strike as of the lagged anchor also demotes.
        let standing_gate = self.pom_v3_activation.is_active(pov_daa_score);
        for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
            // At/after H6 the tier is committed in the header (bound to the proof by body
            // validation), so bodies synced without their proof still resolve it.
            let header = self.headers_store.get_header(*blue).unwrap();
            let tier = if self.pom_v3_activation.is_active(header.daa_score) {
                Some(header.pom_tier)
            } else {
                self.pom_tier_store.get(*blue).optional().unwrap()
            };
            let Some(tier) = tier else { continue };
            let schedule = schedule_of(header.daa_score);
            let mut bps = schedule.get(tier as usize).copied().unwrap_or(TIER_REWARD_BPS_DIVISOR);
            if standing_gate {
                let txs = self.block_transactions_store.get(*blue).unwrap();
                let coinbase = self.coinbase_manager.deserialize_coinbase_payload(&txs[0].payload).unwrap();
                let identity = keryx_consensus_core::collateral::miner_key(&coinbase.miner_data.script_public_key);
                if !self.service_standing_at(&identity, pov_daa_score) {
                    bps = if published.is_some() { bps.min(schedule[0]) } else { schedule[0] };
                }
            }
            map.insert(*blue, bps);
        }
        map
    }

    /// Ratio-reward map consumed by `expected_coinbase_transaction`: for each rewarded blue, the
    /// holder-ratio bracket multiplier (bps), computed **inline at this (rewarding) block's view**
    /// from the consensus balance + production indexes — NOT read from any per-block store.
    ///
    /// Why inline (Stage 2b option B): a per-block stored bracket would have to be written for every
    /// blue, but blues are only UTXO-committed when they sit on the selected chain. A side-blue's
    /// stored value would be missing — or, worse, non-deterministically present after a reorg
    /// (whether a block was ever a transient chain candidate depends on each node's processing
    /// order) — which diverges the expected coinbase across nodes → consensus split. Computing the
    /// bracket inline from each rewarding block's own (intrinsic, reorg-stable) view removes the
    /// store entirely and covers every blue identically on all nodes.
    ///
    /// `view_diffs` are the UTXO diffs from the node's committed virtual to THIS block's view (empty
    /// on the build path, where the rewarding block is virtual itself). Per blue, the balance at
    /// this view = the virtual-anchored balance index corrected by those diffs, restricted to the
    /// blue's payout SPK (taken from `mergeset_rewards`, already derived for the coinbase). Returns
    /// an empty map before `ratio_reward_activation` (⇒ full miner cut, no penalty). Compounds with
    /// `tier_bps_by_block` in the coinbase manager.
    pub(super) fn ratio_bps_by_block(
        &self,
        ghostdag_data: &GhostdagData,
        mergeset_non_daa: &BlockHashSet,
        mergeset_rewards: &BlockHashMap<BlockRewardData>,
        pov_daa_score: u64,
        view_diffs: &[&UtxoDiff],
        reward_grids: Option<&RewardGrids>,
    ) -> BlockHashMap<u64> {
        let mut map = BlockHashMap::new();
        if !self.ratio_reward_activation.is_active(pov_daa_score) {
            return map;
        }
        // Windowed production is read from the gold-standard prefix-sum index, evaluated at THIS
        // block's selected-parent window (Case A/B inside `windowed_production_for_block`). It is a pure
        // function of the chain — no path-dependent running sum, no slide arithmetic, no saturating
        // clamp — so every node computes the identical denominator. Floor at one block's base miner cut
        // so a newcomer with no recent production divides by one block. The balance numerator keeps its
        // own committed-index + `view_diffs` correction (that index is exact and not the divergence source).
        let prod_floor = self.coinbase_manager.base_miner_cut(pov_daa_score).max(1);
        // Coin-age era (v3): the numerator switches from the instantaneous balance to the
        // per-coin-capped effective balance — rotation-resistant (a fresh address's coins carry
        // age 0 and contribute nothing until they ripen over W).
        let coin_age_active = self.coin_age_activation.is_active(pov_daa_score);
        let w = self.ratio_reward_window;
        // Window context depends only on the block's selected parent — resolve it ONCE and share it
        // across every rewarded blue (it embeds the full side-chain aggregation in the Case B shape).
        let probation_active = self.ratio_probation_activation.is_active(pov_daa_score);
        let (window_ctx, probation_ctx) = self.production_window_ctxs(ghostdag_data.selected_parent, w, probation_active);
        let production_floor =
            if probation_active { prod_floor.saturating_mul(RATIO_PROBATION_FLOOR_BLOCKS) } else { prod_floor };
        let holder_grid = reward_grids.map(|g| g.holder(pov_daa_score));
        let ratio_debug = std::env::var("KERYX_RATIO_DEBUG").is_ok();
        let mut debug_prod: BlockHashMap<(u64, bool)> = BlockHashMap::new();
        for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
            // Payout SPK = the blue's own miner cut, already resolved into the reward data.
            if let Some(reward) = mergeset_rewards.get(blue) {
                let spk = &reward.script_public_key;
                let balance = if coin_age_active {
                    self.eff_balance_for_spk(spk, pov_daa_score, view_diffs)
                } else {
                    let base = self.address_balance_store.get(spk).unwrap() as i128;
                    let delta: i128 = view_diffs.iter().map(|d| balance_delta_for_spk(d, spk)).sum();
                    (base + delta).max(0) as u64
                };
                let mut production = self.windowed_production_with_ctx(spk, &window_ctx);
                let mut on_probation = false;
                if let Some((oldest, latest)) = &probation_ctx {
                    let oldest = self.windowed_production_with_ctx(spk, oldest);
                    let latest = self.windowed_production_with_ctx(spk, latest);
                    on_probation = ratio_on_probation(oldest, latest, prod_floor);
                    production = ratio_probation_production(production, oldest, latest, prod_floor);
                }
                let production = production.max(production_floor);
                if ratio_debug {
                    debug_prod.insert(*blue, (production, on_probation));
                }
                // Recalibrated bracket table ships bundled with H4 (one hardfork, one gate).
                let bps = if let Some(grid) = &holder_grid {
                    grid.bps_of(balance, production)
                } else if self.h19_activation.is_active(pov_daa_score) {
                    ratio_reward_bps_h19(balance, production)
                } else if self.ratio_reward_v3_activation.is_active(pov_daa_score) {
                    ratio_reward_bps_v3(balance, production)
                } else if self.coin_age_activation.is_active(pov_daa_score) {
                    ratio_reward_bps_v2(balance, production)
                } else {
                    ratio_reward_bps(balance, production)
                };
                map.insert(*blue, bps);
            }
        }

        // Targeted diagnostic (env KERYX_RATIO_DEBUG=1): dump the exact ratio inputs per rewarded blue
        // — selected-parent chain index, balance (numerator), windowed production from the prefix index
        // (O(log), cheap), the floor, and the resulting bracket. Run on the producer (build) and the
        // validator (verify) and diff the two lines to localize a cross-node disagreement: differing
        // `sp_idx` ⇒ chain/index mismatch; differing `balance` ⇒ numerator; differing `prod_prefix` with
        // same `sp_idx` ⇒ window/prefix mismatch. NOTE: deliberately NO O(W) direct-sum recompute here —
        // it runs on the build path per template and an 864k-block scan stalls template production (~40s),
        // starving the miner. The prefix value is the cross-node comparison we need.
        if ratio_debug {
            let sc = self.selected_chain_store.read();
            if let Ok(sp_idx) = sc.get_by_hash(ghostdag_data.selected_parent) {
                for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
                    if let Some(reward) = mergeset_rewards.get(blue) {
                        let spk = &reward.script_public_key;
                        // Resolve `balance` exactly as the numerator above does — at/after
                        // `coin_age_activation` that is the coin-age effective balance, NOT the
                        // instantaneous snapshot. Recomputing the snapshot here would print a value
                        // the bracket never saw, so a post-H4 cross-node diff on this line would
                        // compare the wrong quantity and hide the real disagreement.
                        let balance = if coin_age_active {
                            self.eff_balance_for_spk(spk, pov_daa_score, view_diffs)
                        } else {
                            let base = self.address_balance_store.get(spk).unwrap() as i128;
                            let delta: i128 = view_diffs.iter().map(|d| balance_delta_for_spk(d, spk)).sum();
                            (base + delta).max(0) as u64
                        };
                        let prefix = self.windowed_production_with_ctx(spk, &window_ctx);
                        // Also emit the producer's script-public-key (version + script hex) so an
                        // external tailer can key `prod_prefix`/`balance` by address without a
                        // separate blue->coinbase lookup. Appended last to keep existing parsers valid.
                        let spk_hex: String = spk.script().iter().map(|b| format!("{:02x}", b)).collect();
                        let (prod_eff, probation) = debug_prod.get(blue).copied().unwrap_or((prefix.max(production_floor), false));
                        debug!(
                            "RATIO-DEBUG daa={} blue={} sp_idx={} balance={} prod_prefix={} floor={} ratio_bps={} spk_ver={} spk={} prod_eff={} probation={}",
                            pov_daa_score, blue, sp_idx, balance, prefix, production_floor,
                            map.get(blue).copied().unwrap_or(0), spk.version(), spk_hex, prod_eff, probation as u8
                        );
                    }
                }
            }
        }

        // Optional self-check (env KERYX_RATIO_SELFCHECK=1): verify BOTH the legacy maintained index
        // (store + correction) AND the new gold-standard prefix-sum index equal the DIRECT window
        // recompute for each rewarded blue. This is the equivalence oracle that proves the prefix index
        // before it becomes the consensus value. O(W) per call — enable only briefly (e.g. a relaunch).
        if std::env::var("KERYX_RATIO_SELFCHECK").is_ok() {
            let w = self.ratio_reward_window;
            // Prefix-index value per rewarded blue, computed FIRST so each `windowed_production_for_block`
            // takes and releases the selected-chain read lock before we hold it below (no nested re-lock).
            let mut prefix_vals: std::collections::HashMap<Hash, u64> = std::collections::HashMap::new();
            for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
                if let Some(reward) = mergeset_rewards.get(blue) {
                    let v = self.windowed_production_for_block(&reward.script_public_key, ghostdag_data.selected_parent, w);
                    prefix_vals.insert(*blue, v.max(prod_floor));
                }
            }
            let (own_pp, sc) = self.retained_pruning_point_and_chain();
            if let Ok(sp_idx) = sc.get_by_hash(ghostdag_data.selected_parent) {
                // Era-aware window bottom (exclusive), mirroring `production_window_ctx`:
                // legacy = last `w` chain blocks; H3 = daa-sized window found by binary search.
                let sp_header = self.headers_store.get_header(ghostdag_data.selected_parent).unwrap();
                let bottom = if self.pom_level_activation.is_active(sp_header.daa_score) {
                    let daa_bound = sp_header.daa_score.saturating_sub(self.ratio_reward_window_daa);
                    let pruning_idx = self.reward_window_floor(&*sc, sp_header.pruning_point, own_pp, daa_bound);
                    self.chain_index_at_or_below_daa(&*sc, daa_bound, sp_idx, pruning_idx)
                } else {
                    sp_idx.saturating_sub(w)
                };
                let lo = (bottom + 1).max(1);
                let mut direct: std::collections::HashMap<ScriptPublicKey, u64> = std::collections::HashMap::new();
                for i in lo..=sp_idx {
                    if let Ok(h) = sc.get_by_index(i) {
                        for (spk, cut) in self.block_productions(h) {
                            *direct.entry(spk).or_default() += cut;
                        }
                    }
                }
                for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
                    if let Some(reward) = mergeset_rewards.get(blue) {
                        let spk = &reward.script_public_key;
                        let truth = direct.get(spk).copied().unwrap_or(0).max(prod_floor);
                        let prefix = prefix_vals.get(blue).copied().unwrap_or(prod_floor);
                        if prefix != truth {
                            warn!(
                                "RATIO-SELFCHECK MISMATCH (prefix) daa={} blue={} prefix_prod={} direct_prod={} drift={}",
                                pov_daa_score, blue, prefix, truth, prefix as i128 - truth as i128
                            );
                        }
                    }
                }
            }
        }
        map
    }

    /// Reads selected-chain block `hash`'s production contribution: its producer payout SPK (the
    /// `miner_data` SPK in its own coinbase) and the base (un-scaled) miner cut of one block subsidy
    /// at its DAA score. `None` if that base cut is 0 (tail emission edge) ⇒ no contribution. This is
    /// the per-block unit summed by the windowed-production index (one number per chain block,
    /// attributed to its producer — deliberately not the per-output paid amount, see `base_miner_cut`).
    pub(super) fn block_production(&self, hash: Hash) -> Option<(ScriptPublicKey, u64)> {
        let cut = self.coinbase_manager.base_miner_cut(self.headers_store.get_daa_score(hash).unwrap());
        if cut == 0 {
            return None;
        }
        let txs = self.block_transactions_store.get(hash).unwrap();
        let spk = self.coinbase_manager.deserialize_coinbase_payload(&txs[0].payload).unwrap().miner_data.script_public_key;
        Some((spk, cut))
    }

    /// Production contributions attributed at chain block `hash`'s index in the prefix-sum index,
    /// era-aware. The era is gated by the CHAIN BLOCK's own daa_score — a pure per-block property,
    /// so the index remains a pure, IBD-re-derivable function of the chain across the fork:
    /// - pre-`pom_level_activation` (legacy): one entry — the chain block's own producer. Only
    ///   selected-chain producers accumulated production, undercounting badly-peered miners whose
    ///   blocks are merged as blues (~1.7× connectivity bias).
    /// - at/after `pom_level_activation` (H3): one entry per PAID mergeset blue of the chain block
    ///   (non-DAA blues excluded — the exact set the coinbase pays and `ratio_bps_by_block`
    ///   iterates), each = (blue's own coinbase SPK, `base_miner_cut(blue.daa_score)`). Production
    ///   becomes the exact mirror of payment: every blue is merged by exactly one chain block, so
    ///   every paid block is counted exactly once, connectivity-bias-free.
    pub(super) fn block_productions(&self, hash: Hash) -> Vec<(ScriptPublicKey, u64)> {
        let daa_score = self.headers_store.get_daa_score(hash).unwrap();
        if self.pom_level_activation.is_active(daa_score) {
            let ghostdag_data = self.ghostdag_store.get_data(hash).unwrap();
            let non_daa = self.daa_excluded_store.get_mergeset_non_daa(hash).unwrap();
            // Base cut only: the reserve bonus of a tier above the divisor is not production.
            ghostdag_data.mergeset_blues.iter().filter(|b| !non_daa.contains(b)).filter_map(|b| self.block_production(*b)).collect()
        } else {
            self.block_production(hash).into_iter().collect()
        }
    }

    /// Memoized [`block_productions`]. A chain block's contribution list (its era, its mergeset,
    /// the blues' coinbase SPKs and base cuts) is immutable per hash — reorgs never change it — so
    /// entries are safe to keep indefinitely; the cache is only cleared to bound memory.
    /// This is what breaks the quadratic RocksDB-read blowup of side-chain (Case B) windowed
    /// production during catch-up: block k of a resolve batch re-reads the same k−1 mergesets
    /// block k−1 just read.
    pub(super) fn block_productions_cached(&self, hash: Hash) -> std::sync::Arc<Vec<(ScriptPublicKey, u64)>> {
        if let Some(v) = self.block_production_cache.read().get(&hash) {
            return v.clone();
        }
        let v = std::sync::Arc::new(self.block_productions(hash));
        let mut cache = self.block_production_cache.write();
        if cache.len() >= 200_000 {
            cache.clear();
        }
        cache.insert(hash, v.clone());
        v
    }

    /// Gold-standard prefix-sum maintenance — advances the production index along `chain_path`, kept in
    /// lockstep with the selected chain (called from `commit_virtual_state` in the SAME batch as the
    /// selected-chain `apply_changes`, BEFORE it runs, so `sc` still reflects the pre-change chain).
    /// Ungated/passive: maintained from genesis so it is exact for from-genesis nodes; only read once
    /// `ratio_reward_activation` fires. Translates the selected-chain `chain_path` into the
    /// `(common, removals, additions)` the prefix store extends with. EXACT and path-independent: the store
    /// seeds each addition from `cumulative_at(spk, common)` — a reverse seek that naturally ignores
    /// the about-to-be-removed entries (they sit at index > `common`) — and re-derives cumulatives, so
    /// there is no slide arithmetic and no saturating clamp that could silently drift.
    ///
    /// Index assignment mirrors the selected-chain store: `common = from_tip − |removed|`; a removed
    /// block `removed[j]` sat at index `from_tip − j` (removed is tip→split order); an added block
    /// `added[k]` lands at `common + 1 + k` (added is split→tip order). Producers with a zero base cut
    /// (`block_production == None`, tail-emission edge) contribute no entry — identical to the legacy
    /// fold skipping them, and correct since a zero cut never changes a cumulative.
    pub(super) fn advance_production_prefix(
        &self,
        batch: &mut rocksdb::WriteBatch,
        chain_path: &ChainPath,
        sc: &impl SelectedChainStoreReader,
    ) {
        let from_tip = sc.get_tip().unwrap().0;
        let common = from_tip - chain_path.removed.len() as u64;
        // Era-aware (H3): a chain block contributes one entry per paid mergeset blue, so several
        // (spk, index[, cut]) tuples can share an index. Deletion of duplicate keys is idempotent;
        // on the addition side `extend`'s per-SPK running accumulator chains same-key puts, so the
        // last write carries the summed cumulative — no pre-aggregation needed.
        let removals: Vec<(ScriptPublicKey, u64)> = chain_path
            .removed
            .iter()
            .enumerate()
            .flat_map(|(j, h)| {
                self.block_productions_cached(*h).iter().map(|(spk, _)| (spk.clone(), from_tip - j as u64)).collect::<Vec<_>>()
            })
            .collect();
        let additions: Vec<(ScriptPublicKey, u64, u64)> = chain_path
            .added
            .iter()
            .enumerate()
            .flat_map(|(k, h)| {
                self.block_productions_cached(*h)
                    .iter()
                    .map(|(spk, cut)| (spk.clone(), common + 1 + k as u64, *cut))
                    .collect::<Vec<_>>()
            })
            .collect();
        self.windowed_production_prefix_store.extend(batch, common, &removals, &additions).unwrap();
    }

    /// Windowed production for `spk` as seen by the block whose selected parent is `m_sp`, read from
    /// the gold-standard prefix-sum index, with the window FLOORED at `m_sp`'s committed pruning point
    /// (option C). The window is `(max(idx(m_sp) − W, idx(pruning_point)), idx(m_sp)]` — the last `W`
    /// chain-blocks, but never reaching below the pruning point.
    ///
    /// Why the floor: a pruned node only retains the selected chain back to the pruning point, and
    /// across the pre-relaunch (high-DAG-width) history that is FEWER than `W` chain-blocks — so it
    /// physically cannot reproduce an un-clamped `W`-window (it computes a truncated, larger ratio than
    /// an archival node). Clamping BOTH archival and pruned nodes to the same consensus pruning point
    /// makes them sum production over the identical block set `(pruning_point, m_sp]`, hence identical
    /// values. The pruning point is read from `m_sp`'s HEADER (a consensus value every validator
    /// shares), not the node's local pruning state (which lags during sync). Absolute chain indices may
    /// differ across nodes (archival from genesis vs pruned re-based), but the cumulative DIFFERENCE
    /// over the same block range is offset-independent, so the result agrees.
    ///
    /// **Case A** — `m_sp` on the committed chain: `cum(idx) − cum(floor)`.
    /// **Case B** — `m_sp` off-chain (mid-reorg): committed-prefix part `(floor, common]` + the
    /// side-chain `added` blocks above the floor, summed directly.
    ///
    /// The window resolution depends only on `m_sp`, so it is split out into
    /// [`production_window_ctx`], computed ONCE per validated block; the per-SPK query is
    /// [`windowed_production_with_ctx`]. Keeping them fused per SPK (the previous shape) walked
    /// the full committed-tip→`m_sp` chain path and re-read every side-chain coinbase for EVERY
    /// rewarded blue of EVERY block of a catch-up resolve batch — quadratic in batch length, and
    /// the measured cause of an IBD catch-up crawling at ~4 UTXO-validated blocks/s.
    pub(super) fn windowed_production_for_block(&self, spk: &ScriptPublicKey, m_sp: Hash, w: u64) -> u64 {
        let ctx = self.production_window_ctx(m_sp, w);
        self.windowed_production_with_ctx(spk, &ctx)
    }

    /// Resolves the production-window context of the block whose selected parent is `m_sp` —
    /// everything of `windowed_production_for_block` that does not depend on the queried SPK.
    /// Case B pre-aggregates the side-chain production into a per-SPK map (one pass over the
    /// chain path, mergesets served by `block_productions_cached`), so per-blue queries are O(1)
    /// map lookups + two prefix-store reads.
    ///
    /// Window sizing is era-gated on `m_sp`'s daa_score (a header value — identical for the
    /// producer and every validator):
    /// - pre-`pom_level_activation`: the last `w` SELECTED-CHAIN blocks (legacy; ~4.6 real days
    ///   at mainnet mergeset width, drifting with it);
    /// - at/after: the chain blocks whose daa_score lies in `(m_sp.daa − ratio_reward_window_daa,
    ///   m_sp.daa]` — a FIXED 24h regardless of DAG width. The bottom index is found by binary
    ///   search (daa is strictly increasing along the selected chain: every chain block adds at
    ///   least itself to the DAA count).
    ///
    /// Both eras keep the pruning-point clamp (option C, see `windowed_production_for_block`).
    pub(super) fn production_window_ctx(&self, m_sp: Hash, w: u64) -> ProductionWindowCtx {
        self.production_window_ctxs(m_sp, w, false).0
    }

    /// [`Self::production_window_ctx`] plus, when `slices` is set and the window is daa-sized, the
    /// contexts of its oldest and latest `1 / RATIO_PROBATION_SLICES` daa slices, resolved under the
    /// same lock, floor and chain path.
    pub(super) fn production_window_ctxs(
        &self,
        m_sp: Hash,
        w: u64,
        slices: bool,
    ) -> (ProductionWindowCtx, Option<(ProductionWindowCtx, ProductionWindowCtx)>) {
        let (own_pp, sc) = self.retained_pruning_point_and_chain();
        let m_sp_header = self.headers_store.get_header(m_sp).unwrap();
        let h3 = self.pom_level_activation.is_active(m_sp_header.daa_score);
        // H3 window bottom in daa units — entries strictly above this daa are inside the window.
        let daa_bound = m_sp_header.daa_score.saturating_sub(self.ratio_reward_window_daa);
        let pruning_idx = self.reward_window_floor(&*sc, m_sp_header.pruning_point, own_pp, daa_bound);
        let slices = slices && h3;
        let slice_daa = self.ratio_reward_window_daa / RATIO_PROBATION_SLICES;
        let oldest_hi_daa = daa_bound + slice_daa;
        let latest_lo_daa = m_sp_header.daa_score.saturating_sub(slice_daa);
        if let Ok(m_idx) = sc.get_by_hash(m_sp) {
            // Case A: m_sp is a committed chain block.
            let bottom = if h3 {
                self.chain_index_at_or_below_daa(&*sc, daa_bound, m_idx, pruning_idx)
            } else {
                m_idx.saturating_sub(w)
            }
            .max(pruning_idx);
            let slice_ctxs = slices.then(|| {
                let oldest_top = self.chain_index_at_or_below_daa(&*sc, oldest_hi_daa, m_idx, pruning_idx).max(bottom);
                let latest_bottom = self.chain_index_at_or_below_daa(&*sc, latest_lo_daa, m_idx, pruning_idx).max(bottom);
                (
                    ProductionWindowCtx::OnChain { m_idx: oldest_top, bottom },
                    ProductionWindowCtx::OnChain { m_idx, bottom: latest_bottom },
                )
            });
            return (ProductionWindowCtx::OnChain { m_idx, bottom }, slice_ctxs);
        }
        // Case B: m_sp is on a side chain. Reconstruct its window = committed-prefix part + side delta.
        let (committed_tip_index, committed_tip) = sc.get_tip().unwrap();
        let chain_path = self.dag_traversal_manager.calculate_chain_path(committed_tip, m_sp, None);
        let common = committed_tip_index - chain_path.removed.len() as u64;
        let m = common + chain_path.added.len() as u64; // m_sp's index along its OWN selected chain
        // Window bottom over the COMMITTED part, floored at the pruning point. In the H3 era the
        // committed part of the window is bounded by daa (searched up to `common`); side-chain
        // added blocks are filtered by their own daa below instead of by index.
        let lo = if h3 { self.chain_index_at_or_below_daa(&*sc, daa_bound, common, pruning_idx) } else { m.saturating_sub(w) }
            .max(pruning_idx);
        // Side part: added[k] sits at index common+1+k; include those inside the window
        // (legacy: index > lo; H3: the block's own daa above the daa bound).
        let mut side_by_spk: std::collections::HashMap<ScriptPublicKey, u64> = std::collections::HashMap::new();
        let mut side_oldest: std::collections::HashMap<ScriptPublicKey, u64> = std::collections::HashMap::new();
        let mut side_latest: std::collections::HashMap<ScriptPublicKey, u64> = std::collections::HashMap::new();
        for (k, h) in chain_path.added.iter().enumerate() {
            let daa = h3.then(|| self.headers_store.get_daa_score(*h).unwrap());
            let in_window = match daa {
                Some(daa) => daa > daa_bound,
                None => common + 1 + k as u64 > lo,
            };
            if in_window {
                let in_oldest = slices && daa.is_some_and(|d| d <= oldest_hi_daa);
                let in_latest = slices && daa.is_some_and(|d| d > latest_lo_daa);
                for (s, cut) in self.block_productions_cached(*h).iter() {
                    *side_by_spk.entry(s.clone()).or_default() += cut;
                    if in_oldest {
                        *side_oldest.entry(s.clone()).or_default() += cut;
                    }
                    if in_latest {
                        *side_latest.entry(s.clone()).or_default() += cut;
                    }
                }
            }
        }
        let slice_ctxs = slices.then(|| {
            let oldest_top = self.chain_index_at_or_below_daa(&*sc, oldest_hi_daa, common, pruning_idx).max(lo);
            let latest_lo = self.chain_index_at_or_below_daa(&*sc, latest_lo_daa, common, pruning_idx).max(lo);
            (
                ProductionWindowCtx::SideChain { common: oldest_top, lo, side_by_spk: side_oldest },
                ProductionWindowCtx::SideChain { common, lo: latest_lo, side_by_spk: side_latest },
            )
        });
        (ProductionWindowCtx::SideChain { common, lo, side_by_spk }, slice_ctxs)
    }

    /// Largest selected-chain index in `[search floor, hi_idx]` whose block's daa_score is
    /// ≤ `bound_daa` — the exclusive window bottom for a daa-sized production window. Binary
    /// search, valid because daa_score is strictly increasing along the selected chain. The search
    /// floor is `max(hi_idx − ratio_reward_window_daa, floor_idx)`: the chain gains at most one
    /// index per daa point, so the bottom can never sit more than `ratio_reward_window_daa`
    /// indices below `hi_idx`; `floor_idx` (the pruning clamp) keeps every probe inside retained,
    /// consensus-shared history. If even the floor's daa exceeds the bound (window truncated by
    /// pruning), the floor itself is returned — the caller clamps to it anyway.
    /// Chain-index floor for the daa-window searches (reward and service-bond): the header's
    /// committed pruning point when it is still on the retained selected chain, else the local
    /// retention boundary. A node
    /// prunes ahead of the blocks it re-validates during a restart catch-up, so their header
    /// pruning points can fall below retention; the substitute floor is consensus-neutral
    /// because the window bottom always sits above any retained floor (window < pruning depth).
    /// If even the boundary's daa exceeds `daa_bound`, the window bottom itself was pruned and
    /// no local computation can match the network — fail loud instead of diverging.
    pub(super) fn reward_window_floor(
        &self,
        sc: &impl SelectedChainStoreReader,
        header_pp: Hash,
        own_pp: Hash,
        daa_bound: u64,
    ) -> u64 {
        self.window_floor_in_retention(sc, header_pp, own_pp, daa_bound).unwrap_or_else(|| {
            if self.trust_coinbase() {
                return sc.get_by_hash(own_pp).expect("the pruning point is on the retained selected chain");
            }
            panic!("the validation window reaches below the pruned horizon; local history cannot revalidate it — resync from a fresh datadir")
        })
    }

    /// The pruning point together with a selected-chain read guard that contains it. The two
    /// stores are read in the pruner's lock order and re-read until they agree.
    pub(super) fn retained_pruning_point_and_chain(&self) -> (Hash, parking_lot::RwLockReadGuard<'_, DbSelectedChainStore>) {
        for _ in 0..10_000 {
            let own_pp = self.pruning_point_store.read().pruning_point().unwrap();
            let sc = self.selected_chain_store.read();
            if sc.get_by_hash(own_pp).is_ok() {
                return (own_pp, sc);
            }
            drop(sc);
            std::thread::yield_now();
        }
        panic!("the pruning point never appeared on the retained selected chain");
    }

    /// Fallible form of [`Self::reward_window_floor`]: `None` when the window bottom itself sits
    /// below retained history, so no local floor can reproduce the network's search.
    pub(super) fn window_floor_in_retention(
        &self,
        sc: &impl SelectedChainStoreReader,
        header_pp: Hash,
        own_pp: Hash,
        daa_bound: u64,
    ) -> Option<u64> {
        if let Some(imported) = self.imported_window_at(sc, own_pp)
            && self.production_window_store.daa_at(imported.bottom_index).is_some_and(|daa| daa <= daa_bound)
        {
            return Some(imported.bottom_index);
        }
        match sc.get_by_hash(header_pp) {
            Ok(idx) => Some(idx),
            Err(_) => (self.headers_store.get_daa_score(own_pp).unwrap() <= daa_bound).then(|| sc.get_by_hash(own_pp).unwrap()),
        }
    }

    /// The imported production window while `own_pp` is still its sample.
    pub(super) fn imported_window_at(
        &self,
        sc: &impl SelectedChainStoreReader,
        own_pp: Hash,
    ) -> Option<crate::model::stores::production_window::ImportedProductionWindow> {
        let imported = self.production_window_store.imported()?;
        (sc.get_by_hash(own_pp).ok() == Some(imported.sample_index)).then_some(imported)
    }

    /// daa score of selected-chain `index`: from the chain, else from the imported window table.
    pub(super) fn chain_index_daa(&self, sc: &impl SelectedChainStoreReader, index: u64) -> u64 {
        match sc.get_by_index(index) {
            Ok(hash) => self.headers_store.get_daa_score(hash).unwrap(),
            Err(_) => self
                .production_window_store
                .daa_at(index)
                .unwrap_or_else(|| panic!("selected-chain index {index} is neither retained nor covered by the imported production window")),
        }
    }

    pub(super) fn chain_index_at_or_below_daa(
        &self,
        sc: &impl SelectedChainStoreReader,
        bound_daa: u64,
        hi_idx: u64,
        floor_idx: u64,
    ) -> u64 {
        let daa_at = |i: u64| self.chain_index_daa(sc, i);
        let mut lo = hi_idx.saturating_sub(self.ratio_reward_window_daa).max(floor_idx);
        let mut hi = hi_idx;
        if lo >= hi || daa_at(lo) > bound_daa {
            return lo;
        }
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if daa_at(mid) <= bound_daa { lo = mid } else { hi = mid - 1 }
        }
        lo
    }

    /// Windowed production of `spk` under a pre-resolved [`ProductionWindowCtx`]. Byte-identical
    /// result to the previous fused computation: Case A/B formulas unchanged, only hoisted.
    pub(super) fn windowed_production_with_ctx(&self, spk: &ScriptPublicKey, ctx: &ProductionWindowCtx) -> u64 {
        match ctx {
            ProductionWindowCtx::OnChain { m_idx, bottom } => {
                let hi = self.windowed_production_prefix_store.cumulative_at(spk, *m_idx).unwrap();
                let lo_cum = self.windowed_production_prefix_store.cumulative_at(spk, *bottom).unwrap();
                hi.saturating_sub(lo_cum)
            }
            ProductionWindowCtx::SideChain { common, lo, side_by_spk } => {
                // Shared part: committed-chain indices (lo, common] (empty when the whole window is side-chain).
                let shared = if lo < common {
                    let hi = self.windowed_production_prefix_store.cumulative_at(spk, *common).unwrap();
                    let bottom = self.windowed_production_prefix_store.cumulative_at(spk, *lo).unwrap();
                    hi.saturating_sub(bottom)
                } else {
                    0
                };
                shared + side_by_spk.get(spk).copied().unwrap_or(0)
            }
        }
    }


    /// Ratio-reward (Stage 2b) — advances the balance index by `diff`, keeping it in lockstep with
    /// the virtual UTXO set (called from `commit_virtual_state` with the same `accumulated_diff`, in
    /// the same batch). Folds the diff into one net delta per payout SPK, then read-modify-writes
    /// each touched address once; a balance returning to 0 deletes its entry (via `set_batch`).
    pub(super) fn apply_balance_diff(&self, batch: &mut rocksdb::WriteBatch, diff: &UtxoDiff) {
        let mut deltas: std::collections::HashMap<ScriptPublicKey, i128> = std::collections::HashMap::new();
        for entry in diff.add.values() {
            *deltas.entry(entry.script_public_key.clone()).or_default() += entry.amount as i128;
        }
        for entry in diff.remove.values() {
            *deltas.entry(entry.script_public_key.clone()).or_default() -= entry.amount as i128;
        }
        deltas.retain(|_, d| *d != 0);
        if deltas.is_empty() {
            return;
        }
        let spks: Vec<ScriptPublicKey> = deltas.keys().cloned().collect();
        let (balances, hits, misses) = self.address_balance_store.get_many(&spks).unwrap();
        self.counters.address_balance_cache_hits.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
        self.counters.address_balance_cache_misses.fetch_add(misses, std::sync::atomic::Ordering::Relaxed);
        for (spk, balance) in spks.iter().zip(balances) {
            let delta = deltas[spk];
            let new_balance = (balance as i128 + delta).max(0) as u64;
            self.address_balance_store.set_batch(batch, spk, new_balance).unwrap();
        }
    }

    /// Coin-age (holder-reward v3) — advances the bucket index by `diff`, in lockstep with the
    /// virtual UTXO set (same batch as `apply_balance_diff`). Each entry is classified at the new
    /// virtual score: MATURE (`effective_daa <= d − W`) contributes its face value to `b_mat`,
    /// IMMATURE contributes `(amount, amount·effective_daa)` to `(b_imm, a_imm)`. Deltas are
    /// folded per SPK first, then each touched address is read-modify-written once; all-zero
    /// aggregates delete their entry. Maintained ungated (passive aggregate, same discipline as
    /// the balance index); nothing reads it before `coin_age_activation`, and the startup rebuild
    /// re-derives it exactly from the UTXO set — which also re-classifies any coin that matured
    /// in place until the maturation-queue promotions land.
    pub(super) fn apply_age_diff(&self, batch: &mut rocksdb::WriteBatch, diff: &UtxoDiff, pov_daa_score: u64) {
        // (b_mat delta, b_imm delta, a_imm delta) per SPK. i128 accommodates sompi × DAA products.
        let mut deltas: std::collections::HashMap<ScriptPublicKey, (i128, i128, i128)> = std::collections::HashMap::new();
        let mature_bound = pov_daa_score.saturating_sub(self.coin_age_maturity_w);
        // ORDER MATTERS for the maturation queue: removes MUST be processed before adds. A tx
        // re-accepted by a different chain block during a shallow reorg puts the SAME outpoint in
        // diff.remove AND diff.add with the SAME inherited `effective_daa` (only `block_daa_score`
        // differs, so the pair survives diff algebra) — same queue key on both sides. With adds
        // first, the remove's delete lands after the add's insert in the batch and silently kills
        // the re-added coin's maturation entry: the coin then sits in `b_imm` forever (its
        // promotion never fires), which is exactly the network-wide coin-age drift signature.
        // Removes-first makes the add's insert land last, so the surviving coin keeps its entry.
        // The bucket deltas are order-independent (accumulated in the map, applied once below).
        for (outpoint, entry) in diff.remove.iter() {
            let d = deltas.entry(entry.script_public_key.clone()).or_default();
            if entry.effective_daa <= mature_bound {
                d.0 -= entry.amount as i128;
                // Spent while mature: drop its retained promotion too. A spent coin can never
                // need a demotion (a reorg re-introducing it re-adds it through `diff.add`,
                // which re-classifies and re-enqueues it), while a lingering entry gets demoted
                // by later score drops against a coin that no longer exists, corrupting the
                // buckets. Invariant (matching the startup reseed): every queued entry's coin
                // exists in the virtual UTXO set.
                self.maturation_queue_store.delete_batch(batch, entry.effective_daa + self.coin_age_maturity_w, outpoint).unwrap();
            } else {
                d.1 -= entry.amount as i128;
                d.2 -= (entry.amount as i128) * (entry.effective_daa as i128);
                // Spent while immature: drop its pending promotion.
                self.maturation_queue_store.delete_batch(batch, entry.effective_daa + self.coin_age_maturity_w, outpoint).unwrap();
            }
        }
        for (outpoint, entry) in diff.add.iter() {
            let d = deltas.entry(entry.script_public_key.clone()).or_default();
            if entry.effective_daa <= mature_bound {
                d.0 += entry.amount as i128;
                // Inserted already mature (inherited anchor — consolidation keeps its age): enqueue
                // it anyway, in the RETAINED role (due is in the past, so forward sweeps skip it).
                // Without an entry the coin is invisible to the demotion sweep: a virtual re-anchor
                // crossing its maturity boundary desyncs the store from the `d − W` classification,
                // and a spend inside that window then drains the WRONG bucket (silently, on any
                // address whose immature mass covers the amount).
                let queued = MaturationEntry {
                    script_public_key: entry.script_public_key.clone(),
                    amount: entry.amount,
                    anchor: entry.effective_daa,
                };
                self.maturation_queue_store.insert_batch(batch, entry.effective_daa + self.coin_age_maturity_w, outpoint, queued).unwrap();
            } else {
                d.1 += entry.amount as i128;
                d.2 += (entry.amount as i128) * (entry.effective_daa as i128);
                // Immature coin: enqueue at its maturity score so the sweep promotes it in time.
                let queued = MaturationEntry {
                    script_public_key: entry.script_public_key.clone(),
                    amount: entry.amount,
                    anchor: entry.effective_daa,
                };
                self.maturation_queue_store.insert_batch(batch, entry.effective_daa + self.coin_age_maturity_w, outpoint, queued).unwrap();
            }
        }
        deltas.retain(|_, d| *d != (0, 0, 0));
        if deltas.is_empty() {
            return;
        }
        let spks: Vec<ScriptPublicKey> = deltas.keys().cloned().collect();
        let (buckets, hits, misses) = self.age_buckets_store.get_many(&spks).unwrap();
        self.counters.age_buckets_cache_hits.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
        self.counters.age_buckets_cache_misses.fetch_add(misses, std::sync::atomic::Ordering::Relaxed);
        for (spk, b) in spks.iter().zip(buckets) {
            let (dm, div, dia) = deltas[spk];
            let (nm, ni, na) = (b.b_mat as i128 + dm, b.b_imm as i128 + div, b.a_imm as i128 + dia);
            if nm < 0 || ni < 0 || na < 0 {
                warn!(
                    "coin-age: bucket underflow while applying a diff (b_mat {} {:+}, b_imm {} {:+}, a_imm {} {:+}) — clamping to 0; the index is inconsistent and will be re-derived at next startup",
                    b.b_mat, dm, b.b_imm, div, b.a_imm, dia
                );
            }
            let next = AgeBuckets { b_mat: nm.max(0) as u64, b_imm: ni.max(0) as u64, a_imm: na.max(0) as u128 };
            self.age_buckets_store.set_batch(batch, spk, next).unwrap();
        }
    }

    /// Coin-age maturation sweep — the time-driven bucket transition. Promotes every queued coin
    /// whose maturity score (`anchor + W`) fell at/below the NEW virtual score: `b_imm/a_imm →
    /// b_mat`, queue entry deleted, watermark advanced. Runs BEFORE `apply_age_diff` in the same
    /// commit so a coin that is both due and spent is first promoted, then removed as mature —
    /// mirroring the remove-path classification (which sees it at/below `d − W`).
    ///
    /// When the virtual score moves BELOW the watermark (side-chain re-anchor — routine during
    /// IBD catch-up, where virtual commits alternate between the syncer chain and the local
    /// near-tip sink), the promotions in `(new, watermark]` are unwound in place by demoting
    /// their retained queue entries — the write-path mirror of the read-path demotion in
    /// `eff_balance_for_spk`, with the same spent-after-maturing guard (`diff` here plays the
    /// role of `view_diffs`: a spend at score ≥ due > new score cannot be in the new virtual's
    /// past, so the reorg diff re-adds such a coin and `apply_age_diff` re-classifies it).
    ///
    /// Returns `true` only when the drop exceeds `coin_age_retention` — the retained promotions
    /// needed to unwind were pruned (never in practice: retention = finality depth) — and the
    /// caller must run a full `rebuild_age_buckets_index` after the commit instead.
    pub(super) fn sweep_maturation_queue(&self, batch: &mut rocksdb::WriteBatch, new_daa_score: u64, diff: &UtxoDiff) -> bool {
        let watermark = self.maturation_queue_store.get_watermark().unwrap().unwrap_or(new_daa_score);

        if new_daa_score < watermark {
            if watermark - new_daa_score > self.coin_age_retention {
                return true;
            }

            // Fold all demotions by SPK first. The old implementation performed one
            // age-bucket read/modify/write per queued coin; during IBD re-anchors this
            // can serialize a large maturation range on the virtual-processor thread.
            let mut demotions: std::collections::HashMap<ScriptPublicKey, (u64, u128)> =
                std::collections::HashMap::new();

            for (raw, due) in self.maturation_queue_store.due_range(new_daa_score, watermark) {
                // Pure re-add (spent-after-maturing restore) — skip, `apply_age_diff` re-adds the
                // coin on the immature side. In add AND remove (same outpoint re-anchored with a
                // different `effective_daa`) — demote: the remove folds on the immature side and
                // must land on the demoted value.
                let outpoint = DbMaturationQueueStore::outpoint_of(&raw);
                if diff.add.contains_key(&outpoint) && !diff.remove.contains_key(&outpoint) {
                    continue;
                }

                debug!("coin-age sweep: demote {} anchor {} spk {}", due.amount, due.anchor, hex::encode(due.script_public_key.script()));
                let d = demotions.entry(due.script_public_key.clone()).or_default();
                d.0 = d.0.saturating_add(due.amount);
                d.1 = d.1.saturating_add((due.amount as u128).saturating_mul(due.anchor as u128));
            }

            if !demotions.is_empty() {
                let spks: Vec<ScriptPublicKey> = demotions.keys().cloned().collect();
                let (buckets, hits, misses) = self.age_buckets_store.get_many(&spks).unwrap();
                self.counters.age_buckets_cache_hits.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
                self.counters.age_buckets_cache_misses.fetch_add(misses, std::sync::atomic::Ordering::Relaxed);

                for (spk, b) in spks.iter().zip(buckets) {
                    let (amount, weighted_anchor) = demotions[spk];

                    if b.b_mat < amount {
                        warn!(
                            "coin-age sweep: demotion underflows b_mat ({} < {}) — clamping; queue entries with no backing coin (ghost)",
                            b.b_mat, amount
                        );
                    }

                    let next = AgeBuckets {
                        b_mat: b.b_mat.saturating_sub(amount),
                        b_imm: b.b_imm.saturating_add(amount),
                        a_imm: b.a_imm.saturating_add(weighted_anchor),
                    };
                    self.age_buckets_store.set_batch(batch, spk, next).unwrap();
                }
            }

            self.maturation_queue_store.set_watermark_batch(batch, new_daa_score).unwrap();
            return false;
        }

        // Fold all promotions by SPK, then read/modify/write each age bucket once.
        let mut promotions: std::collections::HashMap<ScriptPublicKey, (u64, u128)> =
            std::collections::HashMap::new();

        for (_, due) in self.maturation_queue_store.due_range(watermark, new_daa_score) {
            debug!("coin-age sweep: promote {} anchor {} spk {}", due.amount, due.anchor, hex::encode(due.script_public_key.script()));
            let d = promotions.entry(due.script_public_key.clone()).or_default();
            d.0 = d.0.saturating_add(due.amount);
            d.1 = d.1.saturating_add((due.amount as u128).saturating_mul(due.anchor as u128));

            // NOTE: the promoted entry is NOT deleted — it is retained for `coin_age_retention`
            // scores so the read path can DEMOTE when a POV falls below the watermark (side
            // chains, see `eff_balance_for_spk`). Retention pruning below reclaims it.
        }

        if !promotions.is_empty() {
            let spks: Vec<ScriptPublicKey> = promotions.keys().cloned().collect();
            let (buckets, hits, misses) = self.age_buckets_store.get_many(&spks).unwrap();
            self.counters.age_buckets_cache_hits.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
            self.counters.age_buckets_cache_misses.fetch_add(misses, std::sync::atomic::Ordering::Relaxed);

            for (spk, b) in spks.iter().zip(buckets) {
                let (amount, weighted_anchor) = promotions[spk];

                if b.b_imm < amount || b.a_imm < weighted_anchor {
                    warn!(
                        "coin-age sweep: promotion underflows the immature bucket (b_imm {} < {} or a_imm {} < {}) — clamping; queue entries with no backing coin (ghost)",
                        b.b_imm,
                        amount,
                        b.a_imm,
                        weighted_anchor
                    );
                }

                let next = AgeBuckets {
                    b_mat: b.b_mat.saturating_add(amount),
                    b_imm: b.b_imm.saturating_sub(amount),
                    a_imm: b.a_imm.saturating_sub(weighted_anchor),
                };
                self.age_buckets_store.set_batch(batch, spk, next).unwrap();
            }
        }

        self.maturation_queue_store.prune_below(batch, new_daa_score.saturating_sub(self.coin_age_retention)).unwrap();
        self.maturation_queue_store.set_watermark_batch(batch, new_daa_score).unwrap();
        false
    }

    /// Coin-age numerator (holder-reward v3): the per-coin-capped effective balance of `spk` at
    /// the POV block's view — the consensus replacement for the raw balance at/after
    /// `coin_age_activation`. Cross-node determinism requires reconciling two node-local anchors
    /// onto the POV's:
    ///
    /// 1. **Split reconciliation** — the committed buckets are split at the node-local WATERMARK,
    ///    not at the POV score. Retained queue entries bridge the gap: maturities in
    ///    `(watermark, pov]` are promotions the POV already sees (add to `b_mat`), maturities in
    ///    `(pov, watermark]` are promotions the POV does NOT yet see (demote back). A demotion
    ///    entry whose outpoint is re-added by `view_diffs` is skipped — the coin is absent from
    ///    the committed store (spent after maturing), and the content correction below re-adds it
    ///    on the right side of the POV split.
    /// 2. **Content correction** — `view_diffs` (committed virtual → POV view) entries are folded
    ///    at the POV split (`effective_daa <= pov − W`), mirroring `balance_delta_for_spk`.
    ///
    /// Both adjustments are bounded: the split scan by `|pov − watermark|` (mergeset depth in
    /// practice, capped by the retention horizon), the content fold by the diff size.
    pub(super) fn eff_balance_for_spk(&self, spk: &ScriptPublicKey, pov_daa_score: u64, view_diffs: &[&UtxoDiff]) -> u64 {
        let b = self.age_buckets_store.get(spk).unwrap();
        let (mut mat, mut imm_v, mut imm_a) = (b.b_mat as i128, b.b_imm as i128, b.a_imm as i128);
        let watermark = self.maturation_queue_store.get_watermark().unwrap().unwrap_or(pov_daa_score);
        if pov_daa_score >= watermark {
            // Promotions the POV sees but the committed split does not yet.
            for (_, e) in self.maturation_queue_store.due_range(watermark, pov_daa_score) {
                if &e.script_public_key == spk {
                    mat += e.amount as i128;
                    imm_v -= e.amount as i128;
                    imm_a -= (e.amount as i128) * (e.anchor as i128);
                }
            }
        } else {
            // Promotions the committed split holds but the POV does not see yet: demote, unless
            // the coin is absent from the committed store (re-added by the view diffs).
            for (raw, e) in self.maturation_queue_store.due_range(pov_daa_score, watermark) {
                if &e.script_public_key == spk {
                    let outpoint = DbMaturationQueueStore::outpoint_of(&raw);
                    // Mirror of the write-path guard in `sweep_maturation_queue`: skip ONLY the
                    // pure re-add (spent-after-maturing restore). A coin both re-added and
                    // removed (re-anchored with a different `effective_daa`) MUST be demoted so
                    // the content correction's remove folds on the demoted value — skipping it
                    // here leaves it mature while the remove folds immature, shifting the
                    // numerator by the coin's amount for any POV below the (node-local)
                    // watermark: a cross-node divergence.
                    if view_diffs.iter().any(|d| d.add.contains_key(&outpoint))
                        && !view_diffs.iter().any(|d| d.remove.contains_key(&outpoint))
                    {
                        continue;
                    }
                    mat -= e.amount as i128;
                    imm_v += e.amount as i128;
                    imm_a += (e.amount as i128) * (e.anchor as i128);
                }
            }
        }
        // Content correction at the POV split.
        let mature_bound = pov_daa_score.saturating_sub(self.coin_age_maturity_w);
        for diff in view_diffs {
            let (dm, div, dia) = age_delta_for_spk(diff, spk, mature_bound);
            mat += dm;
            imm_v += div;
            imm_a += dia;
        }
        eff_balance_from_buckets(mat.max(0) as u64, imm_v.max(0) as u64, imm_a.max(0) as u128, pov_daa_score, self.coin_age_maturity_w)
    }

    fn check_ai_response_model_caps(&self, txs: &[Transaction]) -> BlockProcessResult<()> {
        check_ai_response_model_caps(txs)
    }

    /// Validates transactions against the provided `utxo_view` and returns a vector with all transactions
    /// which passed the validation along with their original index within the containing block
    pub(crate) fn validate_transactions_in_parallel<'a, V: UtxoView + Sync>(
        &self,
        txs: &'a Vec<Transaction>,
        utxo_view: &V,
        pov_daa_score: u64,
        block_daa_score: u64,
        flags: TxValidationFlags,
        selected_parent: Hash,
    ) -> Vec<(ValidatedTransaction<'a>, u32)> {
        self.thread_pool.install(|| {
            txs
                .par_iter() // We can do this in parallel without complications since block body validation already ensured
                            // that all txs within each block are independent
                .enumerate()
                .skip(1) // Skip the coinbase tx.
                .filter_map(|(i, tx)| self.validate_transaction_in_utxo_context(tx, &utxo_view, pov_daa_score,block_daa_score, flags, selected_parent).ok().map(|vtx| (vtx, i as u32)))
                .collect()
        })
    }

    /// Same as validate_transactions_in_parallel except during the iteration this will also
    /// calculate the muhash in parallel for valid transactions
    pub(crate) fn validate_transactions_with_muhash_in_parallel<'a, V: UtxoView + Sync>(
        &self,
        txs: &'a Vec<Transaction>,
        utxo_view: &V,
        pov_daa_score: u64,
        block_daa_score: u64,
        flags: TxValidationFlags,
        selected_parent: Hash,
        accepted: impl Fn(&ValidatedTransaction) -> bool + Sync,
    ) -> (SmallVec<[(ValidatedTransaction<'a>, u32); 2]>, MuHash) {
        self.thread_pool.install(|| {
            txs
                .par_iter() // We can do this in parallel without complications since block body validation already ensured
                            // that all txs within each block are independent
                .enumerate()
                .skip(1) // Skip the coinbase tx.
                .filter_map(|(i, tx)| self.validate_transaction_in_utxo_context(tx, &utxo_view, pov_daa_score, block_daa_score, flags, selected_parent).ok().filter(&accepted).map(|vtx| {
                    let mh = MuHash::from_transaction(&vtx, pov_daa_score, self.coin_age_activation);
                    (smallvec![(vtx, i as u32)], mh)
                }
                ))
                .reduce(
                    || (smallvec![], MuHash::new()),
                    |mut a, mut b| {
                        a.0.append(&mut b.0);
                        a.1.combine(&b.1);
                        a
                    },
                )
        })
    }

    /// If any of `outpoints` is a burned escrow outpoint, returns the full burned set formatted as
    /// space-separated `txid:index`. A claiming miner reads this to slash exactly the burned members
    /// and re-batch the rest instead of bisecting to find them. `None` when none are burned.
    /// Burned outpoints among `outpoints` that a POV at `pov_daa_score` must already see.
    ///
    /// A burn enters the set once the sink reaches `event daa + finality`, and the flush runs after
    /// that sink's own blocks are validated — so a live node first applies it strictly above that
    /// score. The set itself carries no such bound, and a
    /// node holding rows above the blocks it is replaying (fresh sync, restart catch-up) would
    /// otherwise reject claims the network accepted before the burn existed.
    fn burned_outpoints_msg<'b>(
        &self,
        outpoints: impl Iterator<Item = &'b TransactionOutpoint>,
        pov_daa_score: u64,
    ) -> Option<String> {
        let guard = self.service_burned.read();
        let mut msg = String::new();
        for o in outpoints {
            if guard.get(o).is_some_and(|&burn_daa| burn_daa.saturating_add(self.finality_depth) < pov_daa_score) {
                if !msg.is_empty() {
                    msg.push(' ');
                }
                msg.push_str(&format!("{}:{}", o.transaction_id, o.index));
            }
        }
        (!msg.is_empty()).then_some(msg)
    }

    /// Attempts to populate the transaction with UTXO entries and performs all utxo-related tx validations
    pub(super) fn validate_transaction_in_utxo_context<'a>(
        &self,
        transaction: &'a Transaction,
        utxo_view: &impl UtxoView,
        pov_daa_score: u64,
        block_daa_score: u64,
        flags: TxValidationFlags,
        selected_parent: Hash,
    ) -> TxResult<ValidatedTransaction<'a>> {
        // OPoI slashing removed (v1.2.3): the slashed-escrow enforcement was non-deterministic
        // under a multi-challenger flood — the recorded challenger_spk is last-writer-wins, so
        // different nodes accepted/rejected the same escrow spend differently, producing diverging
        // UTXO commitments and fragmenting consensus. On top of that the verifiable commitment was
        // lost in the result->ipfs_cid migration, so every honest AiResponse was slashable by anyone.
        // Escrows are therefore always spendable now; no slashed-escrow check is performed.

        // Service-bond (H6): a finality-deep miss burns the miner's escrow claims — spending one is
        // invalid forever. The set only ever contains reorg-immune entries, so every POV reaches the
        // same verdict. Report the full burned set (not the first), so a claiming miner slashes
        // exactly those and re-batches the rest. A burned outpoint is still present in the view
        // (burn is an overlay, not a deletion), so this never masks a genuine missing-input.
        if let Some(msg) = self.burned_outpoints_msg(transaction.inputs.iter().map(|i| &i.previous_outpoint), pov_daa_score) {
            info!("Rejecting transaction {} at daa {}: spend of burned escrow {}", transaction.id(), pov_daa_score, msg);
            return Err(TxRuleError::SpendOfBurnedEscrow(msg));
        }
        let mut entries = Vec::with_capacity(transaction.inputs.len());
        for input in transaction.inputs.iter() {
            if let Some(mut entry) = utxo_view.get(&input.previous_outpoint) {
                if let Some(anchor) = historical_anchor_override(&input.previous_outpoint)
                    && entry.effective_daa != anchor
                {
                    info!("Historical anchor override applied for {}", input.previous_outpoint);
                    entry.effective_daa = anchor;
                }
                entries.push(entry);
            } else {
                // Missing at least one input. For perf considerations, we report once a single miss is detected and avoid collecting all possible misses.
                return Err(TxRuleError::MissingTxOutpoints);
            }
        }

        let populated_tx = PopulatedTransaction::new(transaction, entries);

        let seq_commit_accessor = if self.toccata_activation.is_active(pov_daa_score) {
            Some(SeqCommitAccessor::new(
                selected_parent,
                &self.reachability_service,
                &self.headers_store,
                self.toccata_activation,
                self.finality_depth,
            ))
        } else {
            None
        };
        let res = self.transaction_validator.validate_populated_transaction_and_get_fee(
            &populated_tx,
            pov_daa_score,
            block_daa_score,
            flags,
            None,
            seq_commit_accessor.as_ref().map(|v| v as _),
        );
        match res {
            Ok(calculated_fee) => Ok(ValidatedTransaction::new(populated_tx, calculated_fee)),
            Err(tx_rule_error) => {
                // TODO (relaxed): aggregate by error types and log through the monitor (in order to not flood the logs)
                info!("Rejecting transaction {} due to transaction rule error: {}", transaction.id(), tx_rule_error);
                Err(tx_rule_error)
            }
        }
    }

    /// Populates the mempool transaction with maximally found UTXO entry data
    pub(crate) fn populate_mempool_transaction_in_utxo_context(
        &self,
        mutable_tx: &mut MutableTransaction,
        utxo_view: &impl UtxoView,
    ) -> TxResult<()> {
        let mut has_missing_outpoints = false;
        for i in 0..mutable_tx.tx.inputs.len() {
            if mutable_tx.entries[i].is_some() {
                // We prefer a previously populated entry if such exists
                continue;
            }
            if let Some(entry) = utxo_view.get(&mutable_tx.tx.inputs[i].previous_outpoint) {
                mutable_tx.entries[i] = Some(entry);
            } else {
                // We attempt to fill as much as possible UTXO entries, hence we do not break in this case but rather continue looping
                has_missing_outpoints = true;
            }
        }
        if has_missing_outpoints {
            return Err(TxRuleError::MissingTxOutpoints);
        }
        Ok(())
    }

    /// Populates the mempool transaction with maximally found UTXO entry data and proceeds to validation if all found
    pub(super) fn validate_mempool_transaction_in_utxo_context(
        &self,
        mutable_tx: &mut MutableTransaction,
        utxo_view: &impl UtxoView,
        pov_daa_score: u64,
        args: &TransactionValidationArgs,
        selected_parent: Hash,
    ) -> TxResult<()> {
        self.populate_mempool_transaction_in_utxo_context(mutable_tx, utxo_view)?;
        if let Some(msg) = self.burned_outpoints_msg(mutable_tx.tx.inputs.iter().map(|i| &i.previous_outpoint), pov_daa_score) {
            return Err(TxRuleError::SpendOfBurnedEscrow(msg));
        }

        // Calc the contextual storage mass
        let contextual_mass = self
            .transaction_validator
            .contextual_masses(&mutable_tx.as_verifiable(), pov_daa_score)
            .ok_or(TxRuleError::MassIncomputable)?;

        // Set the inner mass field
        mutable_tx.tx.set_storage_mass(contextual_mass.storage_mass);

        // At this point we know all UTXO entries are populated, so we can safely pass the tx as verifiable
        let mass_and_feerate_threshold = args.feerate_threshold.map(|threshold| {
            let mass = keryx_consensus_core::mass::Mass::new(mutable_tx.calculated_non_contextual_masses.unwrap(), contextual_mass);
            (mass.normalized_max(&self.mempool_mass_cofactors.get(pov_daa_score)), threshold)
        });

        let seq_commit_accessor = if self.toccata_activation.is_active(pov_daa_score) {
            Some(SeqCommitAccessor::new(
                selected_parent,
                &self.reachability_service,
                &self.headers_store,
                self.toccata_activation,
                self.finality_depth,
            ))
        } else {
            None
        };

        let calculated_fee = self.transaction_validator.validate_populated_transaction_and_get_fee(
            &mutable_tx.as_verifiable(),
            pov_daa_score,
            pov_daa_score,
            TxValidationFlags::SkipMassCheck, // we can skip the mass check since we just set it
            mass_and_feerate_threshold,
            seq_commit_accessor.as_ref().map(|v| v as _),
        )?;
        mutable_tx.calculated_fee = Some(calculated_fee);
        Ok(())
    }

    /// Scans a block's transactions for AiResponse and AiChallenge txs and updates the slash state.
    ///
    /// Called sequentially AFTER `validate_transactions_with_muhash_in_parallel` so there is no
    /// lock contention with the read lock in `validate_transaction_in_utxo_context`.
    fn process_ai_txs_for_slash(&self, txs: &[Transaction], pov_daa_score: u64, coinbase_tx_id: TransactionId) {
        // Register confirmed AiResponse txs.
        for tx in txs.iter().skip(1) {
            if tx.is_ai_response() {
                let hash = blake2b_simd::blake2b(&tx.payload);
                let mut response_hash_bytes = [0u8; 32];
                response_hash_bytes.copy_from_slice(&hash.as_bytes()[..32]);
                let response_hash = Hash::from_bytes(response_hash_bytes);

                // Extract request_hash and claimed_commitment for Phase 3 C fraud verification.
                // Commitment = sha2-256 digest embedded in the IPFS multihash (bytes [2..34]).
                let (request_hash, claimed_commitment) =
                    if let Some(resp) = AiResponsePayload::deserialize(&tx.payload) {
                        let commitment: [u8; 32] = resp.response_ipfs_cid[2..34].try_into().unwrap();
                        (resp.request_hash, commitment)
                    } else {
                        ([0u8; 32], [0u8; 32])
                    };

                let record = AiResponseRecord {
                    inclusion_blue_score: pov_daa_score,
                    coinbase_tx_id,
                    request_hash,
                    claimed_commitment,
                };
                // Log only the first registration of a given response_hash. The same
                // AiResponse is re-included in many block bodies across the DAG, so an
                // unconditional log spams INFO once per body. The .set() itself stays
                // unconditional (last-writer-wins): the record's inclusion_blue_score and
                // coinbase_tx_id are consensus-critical and must keep their original
                // semantics — only the logging is gated, so this is consensus-neutral.
                let already_known = self.ai_response_store.has(response_hash).unwrap_or(false);
                if let Err(e) = self.ai_response_store.set(response_hash, record) {
                    warn!("inference: failed to register AiResponse in DB: {}", e);
                } else if !already_known {
                    info!("inference: registered AiResponse response_hash={}", hex::encode(response_hash_bytes));
                }
            }
        }

        // OPoI slashing removed (v1.2.3): AiChallenge txs are no longer processed. The fraud-proof
        // slash was non-deterministic (last-writer-wins challenger_spk under a multi-challenger
        // flood) and slashed honest AiResponses (commitment lost in the result->ipfs_cid migration),
        // which fragmented consensus. No slash is recorded and verify_fraud_proof is never run.
        // AiResponses are still registered above for record-keeping only (no longer consensus-read).
    }

    // =========================================================================
    // KIP-21: Sequencing commitment — shared helpers
    // =========================================================================

    /// Collect per-lane activity leaves and miner payload leaves from the mergeset.
    pub(super) fn collect_mergeset_seq_data(&self, ctx: &UtxoProcessingContext) -> MergesetSeqData {
        use keryx_seq_commit::hashing::{activity_leaf, miner_payload_leaf};
        use keryx_seq_commit::types::MinerPayloadLeafInput;

        let mut lane_activities: std::collections::BTreeMap<[u8; 20], Vec<Hash>> = std::collections::BTreeMap::new();
        let mut miner_payload_leaves = Vec::new();
        let mut global_merge_idx: u32 = 0;

        for block_acceptance in ctx.mergeset_acceptance_data.iter() {
            let merged_block = block_acceptance.block_hash;
            let merged_header = self.headers_store.get_header(merged_block).unwrap();
            let block_txs = self.block_transactions_store.get(merged_block).unwrap();

            let coinbase_payload = &block_txs[0].payload;
            let mpl = miner_payload_leaf(MinerPayloadLeafInput {
                block_hash: &merged_block,
                blue_work_be_bytes: &merged_header.blue_work.to_be_bytes(),
                payload: coinbase_payload,
            });
            miner_payload_leaves.push(mpl);

            for accepted_tx in block_acceptance.accepted_transactions.iter() {
                let tx = &block_txs[accepted_tx.index_within_block as usize];
                let lane_id: [u8; 20] = *tx.subnetwork_id.as_bytes();
                let al = activity_leaf(&accepted_tx.transaction_id, tx.version, global_merge_idx);
                lane_activities.entry(lane_id).or_default().push(al);
                global_merge_idx += 1;
            }
        }

        MergesetSeqData { lane_activities, miner_payload_leaves }
    }

    /// Resolve lane activities into concrete lane updates: look up existing tips
    /// from DB at the current block's POV, compute new tips via `lane_tip_next`.
    pub(super) fn resolve_lane_updates(
        &self,
        data: &MergesetSeqData,
        context_hash: &Hash,
        current_blue_score: u64,
        parent_blue_score: u64,
        selected_parent: Hash,
        parent_seq_commit: Hash,
    ) -> Vec<ResolvedLaneUpdate> {
        use keryx_seq_commit::hashing::{activity_digest_lane, lane_key, lane_tip_next};
        use keryx_seq_commit::types::LaneTipInput;
        let mut updates = Vec::with_capacity(data.lane_activities.len());
        let bounds = SeqCommitBounds::new(parent_blue_score, current_blue_score, self.finality_depth);
        let read_bounds = bounds.selected_parent_read_bounds(); // -> [current - F, parent]

        for (lane_id, activity_leaves) in &data.lane_activities {
            let lk = lane_key(lane_id);
            let ad = activity_digest_lane(activity_leaves.iter().copied());

            // Look up an existing canonical lane tip in [current - F, parent]:
            // the current block supplies the lower cutoff, while target=parent filters
            // anticone entries at (parent, current] at the seek level.
            let existing = self.smt_stores.get_lane(lk, read_bounds, |bh| self.is_smt_canonical(bh, selected_parent));
            // A lane at the window boundary (bs = current - F - 1) is invisible here
            // even though it was active in the parent's window. This is correct: from
            // the current block's POV the lane expired, so a re-touch is a re-activation
            // anchored on parent_seq_commit. The matching expire in `expire_stale_lanes`
            // and this is_new=true cancel in the active_lanes_count arithmetic.
            let is_new = existing.is_none();
            let parent_ref = existing.map(|v| *v.data()).unwrap_or(parent_seq_commit);

            let new_tip = lane_tip_next(&LaneTipInput { parent_ref: &parent_ref, lane_key: &lk, activity_digest: &ad, context_hash });

            updates.push(ResolvedLaneUpdate { lane_key: lk, new_tip, is_new });
        }

        updates
    }

    /// Build the SMT from lane updates + expirations, compute the final seq_commit hash.
    ///
    /// Works with an immutable view of DB state. Returns the commit hash and an `SmtBuild`
    /// containing the diff (updated branches, lane versions, score index) for later persistence.
    ///
    /// `inactivity_shortcut` is folded into `activity_root` next to the active-lanes root.
    pub(super) fn build_seq_commit(
        &self,
        parent: &ParentBlockSeqState,
        context_hash: Hash,
        current_blue_score: u64,
        lane_updates: &[ResolvedLaneUpdate],
        miner_payload_leaves: Vec<Hash>,
        selected_parent: Hash,
        inactivity_shortcut_block: Hash,
        inactivity_shortcut: Hash,
    ) -> (Hash, keryx_smt_store::processor::SmtBuild) {
        use keryx_seq_commit::hashing::{activity_root_hash, miner_payload_root, seq_commit, seq_state_root};
        use keryx_seq_commit::types::{SeqCommitInput, SeqState};
        use keryx_smt_store::processor::SmtProcessor;

        let bounds = SeqCommitBounds::new(parent.blue_score, current_blue_score, self.finality_depth);
        // 1. Create processor starting from the parent's lanes root
        let mut proc =
            SmtProcessor::new(&self.smt_stores, current_blue_score, bounds.selected_parent_read_bounds(), parent.lanes_root);

        // 2. Expire stale lanes (scans [parent-F, current-F) for lanes with no newer version)
        let expired_count = self.expire_stale_lanes(&mut proc, bounds, selected_parent);

        // 3. Apply lane updates.
        // A lane at the boundary (bs = current-F-1) gets both expired (step 2) and re-added
        // here as is_new=true. This is not wasteful: BlockLaneChanges uses a BTreeMap keyed
        // by lane_key, so update_lane overwrites the expire_lane entry: the walk sees only
        // the final leaf. The two count operations cancel: expired+1, new+1 net zero.
        let mut new_lane_count = 0;
        for lu in lane_updates {
            if lu.is_new {
                new_lane_count += 1;
            }
            proc.update_lane(lu.lane_key, lu.new_tip);
        }

        // 4. Build SMT (skips entirely when no pending leaves: no expirations, no touches)
        let mut build = proc.build(|bh| self.is_smt_canonical(bh, selected_parent)).unwrap();

        // 5. Compute final hash: activity_root -> state_root -> seq_commit.
        let payload_root = miner_payload_root(miner_payload_leaves.into_iter());
        let pd = keryx_seq_commit::hashing::payload_and_context_digest(&context_hash, &payload_root);
        let activity_root = activity_root_hash(&inactivity_shortcut, &build.root);
        let state_root = seq_state_root(&SeqState { activity_root: &activity_root, payload_and_ctx_digest: &pd });
        let commit = seq_commit(&SeqCommitInput { parent_seq_commit: &parent.seq_commit, state_root: &state_root });

        // 6. Store metadata on the build for persistence
        build.payload_and_ctx_digest = pd;
        build.active_lanes_count = parent.active_lanes_count + new_lane_count - expired_count;
        build.inactivity_shortcut_block = inactivity_shortcut_block;

        (commit, build)
    }

    /// KIP-21: Recompute the seq_commit for a chain block from its mergeset acceptance
    /// data and SMT state. The caller compares the result against the header to verify
    /// correctness. Returns the SmtBuild to flush so subsequent blocks can read updated state.
    fn recompute_seq_commit(
        &self,
        ctx: &UtxoProcessingContext,
        header: &Header,
    ) -> BlockProcessResult<(Hash, keryx_smt_store::processor::SmtBuild)> {
        use keryx_seq_commit::hashing::mergeset_context_hash;
        use keryx_seq_commit::types::MergesetContext;

        let selected_parent = ctx.selected_parent();
        let parent_header = self.headers_store.get_header(selected_parent).unwrap();
        let current_blue_score = ctx.ghostdag_data.blue_score;

        let inactivity_shortcut_block = self.compute_inactivity_shortcut_block(&ctx.ghostdag_data);
        let context_hash = mergeset_context_hash(&MergesetContext {
            timestamp: parent_header.timestamp,
            daa_score: header.daa_score,
            blue_score: current_blue_score,
        });
        let inactivity_shortcut = self.inactivity_shortcut(inactivity_shortcut_block);

        let parent_seq_commit = parent_header.accepted_id_merkle_root;
        let data = self.collect_mergeset_seq_data(ctx);
        let lane_updates = self.resolve_lane_updates(
            &data,
            &context_hash,
            current_blue_score,
            parent_header.blue_score,
            selected_parent,
            parent_seq_commit,
        );
        let (parent_lanes_root, parent_active_lanes) = self.get_parent_lanes_root_and_count(selected_parent, parent_header.blue_score);
        let parent_state = ParentBlockSeqState {
            seq_commit: parent_seq_commit,
            blue_score: parent_header.blue_score,
            lanes_root: parent_lanes_root,
            active_lanes_count: parent_active_lanes,
        };

        let (hash, build) = self.build_seq_commit(
            &parent_state,
            context_hash,
            current_blue_score,
            &lane_updates,
            data.miner_payload_leaves,
            selected_parent,
            inactivity_shortcut_block,
            inactivity_shortcut,
        );

        Ok((hash, build))
    }

    /// Calculates the accepted_id_merkle_root based on the current DAA score and the accepted tx ids
    /// refer KIP-15 for more details
    pub(super) fn calc_accepted_id_merkle_root(
        &self,
        accepted_tx_digests: impl ExactSizeIterator<Item = Hash>,
        selected_parent: Hash,
    ) -> Hash {
        keryx_merkle::merkle_hash(
            self.headers_store.get_header(selected_parent).unwrap().accepted_id_merkle_root,
            keryx_merkle::calc_merkle_root(accepted_tx_digests),
        )
    }
}

/// Age anchors the canonical chain committed for specific historical spends, where clean
/// re-derivation computes a different value. Applied at input population so re-validation of the
/// canonical chain reproduces the committed state byte-for-byte. Keyed by outpoint; every listed
/// coin is long spent, so the table is inert outside historical validation.
const HISTORICAL_ANCHOR_OVERRIDES: &[(Hash, u32, u64)] = &[(
    // aeb4e536e444210419a3bf2fae8e582816ad36339be0f429c0eaac611e3bcab3:1 — spent at DAA 74807554
    // committing anchor 74780462; re-derivation yields 74780464.
    Hash::from_bytes([
        0xae, 0xb4, 0xe5, 0x36, 0xe4, 0x44, 0x21, 0x04, 0x19, 0xa3, 0xbf, 0x2f, 0xae, 0x8e, 0x58, 0x28, 0x16, 0xad, 0x36, 0x33,
        0x9b, 0xe0, 0xf4, 0x29, 0xc0, 0xea, 0xac, 0x61, 0x1e, 0x3b, 0xca, 0xb3,
    ]),
    1,
    74780462,
)];

fn historical_anchor_override(outpoint: &TransactionOutpoint) -> Option<u64> {
    HISTORICAL_ANCHOR_OVERRIDES
        .iter()
        .find(|(txid, index, _)| outpoint.transaction_id == *txid && outpoint.index == *index)
        .map(|&(_, _, anchor)| anchor)
}

/// How the floors of a request follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RequestPrice {
    /// The base of its model plus this surcharge per 64 requested tokens, and a flat fee.
    PerStep(u64),
    /// By its model, the tokens and size of its sealed prompt and the answer it asks for, at this
    /// KRX rate, from `h19_activation`.
    AtRate(u64),
    /// Like `AtRate`, the whole price going to the responder, from `ignition_activation`.
    InFull(u64, Lineup),
}

/// Bytes of the sealed prompt, the envelope around it not counted, and the tokens it announces
/// (0 = none).
fn sealed_prompt_size(prompt: &[u8]) -> (usize, u32) {
    let announced = keryx_inference::PrivateRequestEnvelope::parse(prompt).ok().and_then(|e| e.prompt_tokens).unwrap_or(0);
    (super::service_bond::plaintext_prompt_len(prompt) as usize, announced)
}

/// The `AiRequest` rules that need nothing but the transaction itself: the per-model
/// `inference_reward` floor (`base[model] + ceil(max_tokens / 64) * TOKEN_STEP`) and the
/// `priority_fee` floor. Defined once and called from both the pre-UTXO fast path
/// (`check_ai_request_payload_rules_all`) and the full post-UTXO check, so the two cannot drift
/// apart and reach different verdicts for the same block.
fn check_ai_request_payload_rules(
    tx: &Transaction,
    req: &AiRequestPayload,
    minimums: &[([u8; 32], u64)],
    price: RequestPrice,
) -> BlockProcessResult<()> {
    let sized = match price {
        RequestPrice::AtRate(rate) | RequestPrice::InFull(rate, _) => {
            let (sealed_len, prompt_tokens) = sealed_prompt_size(&req.prompt);
            match price {
                RequestPrice::InFull(_, lineup) => {
                    inference_price_ignition(&req.model_id, sealed_len, prompt_tokens, req.max_tokens, rate, lineup)
                }
                _ => inference_price_h19(&req.model_id, sealed_len, prompt_tokens, req.max_tokens, rate),
            }
        }
        RequestPrice::PerStep(_) => None,
    };
    let reward_min = match (sized, price) {
        (Some((reward, _)), _) => Some(reward),
        (None, RequestPrice::PerStep(step)) => minimums
            .iter()
            .find(|(id, _)| *id == req.model_id)
            .map(|(_, base)| base + (req.max_tokens as u64).div_ceil(64) * step),
        // A known model without a price left the lineup.
        (None, RequestPrice::InFull(..)) => Some(u64::MAX),
        (None, RequestPrice::AtRate(_)) => minimums.iter().any(|(id, _)| *id == req.model_id).then_some(u64::MAX),
    };
    if let Some(effective_min) = reward_min {
        if req.inference_reward < effective_min {
            return Err(AiRequestInferenceRewardBelowMinimum(tx.id(), req.inference_reward, effective_min, hex::encode(req.model_id)));
        }
    }
    let fee_min = sized.map_or(keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE, |(_, fee)| fee);
    if req.priority_fee < fee_min {
        return Err(AiRequestPriorityFeeBelowMinimum(tx.id(), req.priority_fee, fee_min));
    }
    Ok(())
}

/// Structural validation of the escrow output — `outputs[1]` present, a CSV P2PK script, and worth
/// at least `inference_reward`. Reads only the transaction's own outputs, so it needs no UTXO
/// context either; shared by the same two call sites as [`check_ai_request_payload_rules`].
fn check_ai_request_escrow_output(tx: &Transaction, req: &AiRequestPayload, routed: bool) -> BlockProcessResult<()> {
    if tx.outputs.len() < 2 {
        return Err(AiRequestMissingEscrowOutput(tx.id()));
    }
    let escrow_out = &tx.outputs[1];
    if routed {
        // H8 routing: the reward locks in the canonical keyless vault; the coinbase mints it
        // to the first accepted responder.
        if escrow_out.script_public_key.version() != 0
            || escrow_out.script_public_key.script() != &keryx_inference::INFERENCE_VAULT_SCRIPT[..]
        {
            return Err(AiRequestInvalidEscrowScript(tx.id()));
        }
    } else if !ScriptClass::is_csv_pay_to_pubkey(escrow_out.script_public_key.script()) {
        return Err(AiRequestInvalidEscrowScript(tx.id()));
    }
    if escrow_out.value < req.inference_reward {
        return Err(AiRequestEscrowBelowInferenceReward(tx.id(), escrow_out.value, req.inference_reward));
    }
    Ok(())
}

/// Every `AiRequest` rule that the transaction alone decides, run BEFORE the parallel UTXO
/// validation: a block whose only defect is a malformed or underpaid `AiRequest` is rejected
/// without first paying for the full UTXO pass. Only `calculated_fee >= priority_fee` genuinely
/// needs the UTXO result and stays behind.
///
/// Scheduling, not a rule change: every rule here is enforced identically by
/// `check_ai_request_inference_rewards` afterwards, so a patched and an unpatched node disqualify
/// exactly the same blocks and no gate is needed. A block violating both a payload rule and the
/// fee rule now reports the payload error instead of the fee one — same disqualification, only the
/// logged reason differs.
fn check_ai_request_payload_rules_all(
    txs: &[Transaction],
    minimums: &[([u8; 32], u64)],
    price: RequestPrice,
    routed: bool,
) -> BlockProcessResult<()> {
    for tx in txs.iter().skip(1) {
        check_ai_request_tx_payload_rules(tx, minimums, price, routed)?;
    }
    Ok(())
}

/// Same rules for a SINGLE transaction, with no block around it — the entry point used by mempool
/// admission (`validate_mempool_transaction_impl`) so a transaction that would poison every block
/// including it never reaches a template. A non-`AiRequest` transaction passes untouched.
pub(super) fn check_ai_request_tx_payload_rules(
    tx: &Transaction,
    minimums: &[([u8; 32], u64)],
    price: RequestPrice,
    routed: bool,
) -> BlockProcessResult<()> {
    if !tx.is_ai_request() {
        return Ok(());
    }
    if let Some(req) = AiRequestPayload::deserialize(&tx.payload) {
        check_ai_request_payload_rules(tx, &req, minimums, price)?;
        check_ai_request_escrow_output(tx, &req, routed)?;
    }
    Ok(())
}

/// Rejects the block if any AiRequest tx violates inference_reward/priority_fee/escrow rules:
/// - inference_reward below the per-model minimum
/// - priority_fee below MIN_AI_REQUEST_PRIORITY_FEE
/// - UTXO fee < priority_fee (inference_reward now goes to output[1] escrow, not fee)
/// - output[1] missing, not a CSV P2PK script, or value < inference_reward
///
/// All of these except the UTXO-fee one are also enforced earlier by
/// `check_ai_request_payload_rules_all`; they stay here so this remains the single authoritative
/// check, and so the original error precedence within a transaction is preserved.
fn check_ai_request_inference_rewards(
    txs: &[Transaction],
    validated: &[(keryx_consensus_core::tx::ValidatedTransaction<'_>, u32)],
    minimums: &[([u8; 32], u64)],
    price: RequestPrice,
    routed: bool,
) -> BlockProcessResult<()> {
    let fee_map: std::collections::HashMap<TransactionId, u64> =
        validated.iter().map(|(vt, _)| (vt.id(), vt.calculated_fee)).collect();

    for tx in txs.iter().skip(1) {
        if !tx.is_ai_request() {
            continue;
        }
        if let Some(req) = AiRequestPayload::deserialize(&tx.payload) {
            // inference_reward and priority_fee minimums (shared with the pre-UTXO fast path).
            check_ai_request_payload_rules(tx, &req, minimums, price)?;
            // The one rule that genuinely needs UTXO validation: the fee covers priority_fee
            // (inference_reward itself goes to the output[1] escrow, not to the fee).
            if let Some(&calculated_fee) = fee_map.get(&tx.id())
                && calculated_fee < req.priority_fee
            {
                return Err(AiRequestFeeBelowInferenceReward(tx.id(), calculated_fee, req.priority_fee));
            }
            // Escrow output[1] structure (shared with the pre-UTXO fast path).
            check_ai_request_escrow_output(tx, &req, routed)?;
        }
    }
    Ok(())
}

/// Rejects the block if any `AiResponse` tx uses a model_id not declared in the coinbase
/// `/ai:cap:` field.  Only runs after `model_cap_enforcement_activation`.
///
/// Strategy: build a map `blake2b(AiRequest_payload)[0..32] → model_id` from the
/// AiRequest txs in this block (miners include the requests they answer), then for
/// each AiResponse check its `request_hash` against that map.  If the AiRequest lives
/// in an earlier block the response is skipped — cross-block enforcement is Phase 4.
/// If the miner declared no caps at all (not yet upgraded), enforcement is also skipped.
/// Ratio-reward (Stage 2b) — net amount (`added − removed`) attributable to `spk` within a UTXO
/// diff. Used to translate the virtual-anchored balance index to a rewarding block's own view in
/// `ratio_bps_by_block`. `i128` carries the signed intermediate; the caller floors the corrected
/// balance at 0.
/// Coin-age view-diff correction for one SPK: (b_mat, b_imm, a_imm) deltas with every entry
/// classified at the POV split (`effective_daa <= mature_bound`). The bucket-space mirror of
/// `balance_delta_for_spk`.
fn age_delta_for_spk(diff: &UtxoDiff, spk: &ScriptPublicKey, mature_bound: u64) -> (i128, i128, i128) {
    let (mut dm, mut div, mut dia) = (0i128, 0i128, 0i128);
    let mut fold = |entry: &keryx_consensus_core::tx::UtxoEntry, sign: i128| {
        if entry.effective_daa <= mature_bound {
            dm += sign * entry.amount as i128;
        } else {
            div += sign * entry.amount as i128;
            dia += sign * (entry.amount as i128) * (entry.effective_daa as i128);
        }
    };
    for entry in diff.add.values().filter(|e| &e.script_public_key == spk) {
        fold(entry, 1);
    }
    for entry in diff.remove.values().filter(|e| &e.script_public_key == spk) {
        fold(entry, -1);
    }
    (dm, div, dia)
}

fn balance_delta_for_spk(diff: &UtxoDiff, spk: &ScriptPublicKey) -> i128 {
    let added: i128 = diff.add.values().filter(|e| &e.script_public_key == spk).map(|e| e.amount as i128).sum();
    let removed: i128 = diff.remove.values().filter(|e| &e.script_public_key == spk).map(|e| e.amount as i128).sum();
    added - removed
}

fn check_ai_response_model_caps(txs: &[Transaction]) -> BlockProcessResult<()> {
    let declared_caps = parse_ai_caps(&txs[0].payload);
    if declared_caps.is_empty() {
        return Ok(());
    }

    // blake2b(AiRequest_payload)[0..32] → model_id
    let mut request_model_map: std::collections::HashMap<[u8; 32], [u8; 32]> =
        std::collections::HashMap::new();
    for tx in txs.iter().skip(1) {
        if tx.is_ai_request()
            && let Some(req) = AiRequestPayload::deserialize(&tx.payload)
        {
            let digest = blake2b_simd::blake2b(&tx.payload);
            let mut key = [0u8; 32];
            key.copy_from_slice(&digest.as_bytes()[..32]);
            request_model_map.insert(key, req.model_id);
        }
    }

    for tx in txs.iter().skip(1) {
        if !tx.is_ai_response() {
            continue;
        }
        if let Some(resp) = AiResponsePayload::deserialize(&tx.payload)
            && let Some(&model_id) = request_model_map.get(&resp.request_hash)
            && !declared_caps.contains(&model_id)
        {
            return Err(AiResponseModelCapMissing(tx.id(), hex::encode(model_id)));
        }
        // request not in same block → AiRequest came from an earlier block → skip
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use itertools::Itertools;
    use keryx_consensus_core::subnets;
    use keryx_consensus_core::tx::TransactionOutput;
    use keryx_txscript::opcodes;

    use super::*;

    // ── helpers ───────────────────────────────────────────────────────────────

    fn make_coinbase_with_caps(model_ids: &[[u8; 32]]) -> Transaction {
        let mut payload = vec![0u8; 53];
        let caps_str = model_ids.iter().map(hex::encode).collect::<Vec<_>>().join(",");
        let extra = format!("0.2.8/2025-01-01/00000000deadbeef/ai:v1:aabbccdd11223344/ai:cap:{}", caps_str);
        payload.extend_from_slice(extra.as_bytes());
        Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_COINBASE, 0, payload)
    }

    fn make_coinbase_no_caps() -> Transaction {
        let mut payload = vec![0u8; 53];
        payload.extend_from_slice(b"0.2.8/2025-01-01/00000000deadbeef/ai:v1:aabbccdd11223344");
        Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_COINBASE, 0, payload)
    }

    fn dummy_cid() -> [u8; 34] {
        let mut cid = [0u8; 34];
        cid[0] = 0x12;
        cid[1] = 0x20;
        cid
    }

    fn make_ai_request(model_id: [u8; 32]) -> Transaction {
        let req = AiRequestPayload::new(model_id, 100, 1_000_000, 30_000_000, b"test prompt".to_vec());
        Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize())
    }

    fn make_ai_response_for(request_tx: &Transaction) -> Transaction {
        let digest = blake2b_simd::blake2b(&request_tx.payload);
        let mut request_hash = [0u8; 32];
        request_hash.copy_from_slice(&digest.as_bytes()[..32]);
        let resp = AiResponsePayload::new(request_hash, 1000, dummy_cid(), 128);
        Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize())
    }

    fn make_ai_response_orphan(request_hash: [u8; 32]) -> Transaction {
        let resp = AiResponsePayload::new(request_hash, 1000, dummy_cid(), 128);
        Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_AI_RESPONSE, 0, resp.serialize())
    }

    // ── check_ai_response_model_caps ─────────────────────────────────────────

    #[test]
    fn no_caps_declared_skips_enforcement() {
        let model_id = [0xAAu8; 32];
        let req = make_ai_request(model_id);
        let resp = make_ai_response_for(&req);
        let txs = vec![make_coinbase_no_caps(), req, resp];
        assert!(check_ai_response_model_caps(&txs).is_ok());
    }

    #[test]
    fn declared_model_is_accepted() {
        let model_id = [0x11u8; 32];
        let req = make_ai_request(model_id);
        let resp = make_ai_response_for(&req);
        let txs = vec![make_coinbase_with_caps(&[model_id]), req, resp];
        assert!(check_ai_response_model_caps(&txs).is_ok());
    }

    #[test]
    fn undeclared_model_is_rejected() {
        let declared = [0x22u8; 32];
        let used = [0x33u8; 32];
        let req = make_ai_request(used);
        let resp = make_ai_response_for(&req);
        let txs = vec![make_coinbase_with_caps(&[declared]), req, resp];
        assert!(matches!(check_ai_response_model_caps(&txs), Err(AiResponseModelCapMissing(_, _))));
    }

    #[test]
    fn response_for_request_from_earlier_block_is_skipped() {
        let model_id = [0x44u8; 32];
        let orphan_hash = [0xFFu8; 32];
        let resp = make_ai_response_orphan(orphan_hash);
        let txs = vec![make_coinbase_with_caps(&[model_id]), resp];
        assert!(check_ai_response_model_caps(&txs).is_ok());
    }

    #[test]
    fn multiple_responses_one_undeclared_is_rejected() {
        let declared = [0x55u8; 32];
        let undeclared = [0x66u8; 32];
        let req_ok = make_ai_request(declared);
        let req_bad = make_ai_request(undeclared);
        let resp_ok = make_ai_response_for(&req_ok);
        let resp_bad = make_ai_response_for(&req_bad);
        let txs = vec![make_coinbase_with_caps(&[declared]), req_ok, req_bad, resp_ok, resp_bad];
        assert!(matches!(check_ai_response_model_caps(&txs), Err(AiResponseModelCapMissing(_, _))));
    }

    // ── check_ai_request_payload_rules_all (pre-UTXO fast path) ──────────────

    /// `<seq_len> <seq bytes> OP_CSV OP_DATA_32 <32-byte key> OP_CHECKSIG` — the shape
    /// `ScriptClass::is_csv_pay_to_pubkey` accepts (`crypto/txscript/src/script_class.rs`).
    fn csv_p2pk_script() -> ScriptPublicKey {
        let mut s = vec![3u8, 0x60, 0x8c, 0x00]; // seq_len = 3, then the sequence bytes
        s.push(opcodes::codes::OpCheckSequenceVerify);
        s.push(opcodes::codes::OpData32);
        s.extend_from_slice(&[0xABu8; 32]);
        s.push(opcodes::codes::OpCheckSig);
        ScriptPublicKey::new(0, s.into())
    }

    /// `max_tokens` here is 100 ⇒ ceil(100/64) = 2 surcharge steps on top of the base. The tx
    /// carries a well-formed escrow `outputs[1]` funded at `inference_reward`, so the only thing
    /// under test is the reward floor.
    fn ai_request_with_reward(model_id: [u8; 32], inference_reward: u64) -> Transaction {
        let req = AiRequestPayload::new(model_id, 100, inference_reward, 30_000_000, b"test prompt".to_vec());
        let outputs = vec![
            TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into())),
            TransactionOutput::new(inference_reward, csv_p2pk_script()),
        ];
        Transaction::new(0, vec![], outputs, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize())
    }

    fn vault_script() -> ScriptPublicKey {
        ScriptPublicKey::new(0, keryx_inference::INFERENCE_VAULT_SCRIPT.to_vec().into())
    }

    /// Same shape as [`ai_request_with_reward`], with `outputs[1]` under the caller's script and
    /// value — the two things the H8 routing branch decides on.
    fn ai_request_with_escrow(model_id: [u8; 32], inference_reward: u64, value: u64, script: ScriptPublicKey) -> Transaction {
        let req = AiRequestPayload::new(model_id, 100, inference_reward, 30_000_000, b"test prompt".to_vec());
        let outputs =
            vec![TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into())), TransactionOutput::new(value, script)];
        Transaction::new(0, vec![], outputs, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize())
    }

    /// Reward high enough to clear the effective minimum for `max_tokens = 100`.
    fn routed_reward(base: u64) -> u64 {
        base + 2 * INFERENCE_REWARD_TOKEN_STEP
    }

    #[test]
    fn vault_escrow_is_accepted_past_the_routing_gate() {
        let model_id = [0x77u8; 32];
        let base = 400_000_000u64;
        let reward = routed_reward(base);
        let txs = vec![make_coinbase_no_caps(), ai_request_with_escrow(model_id, reward, reward, vault_script())];
        assert!(check_ai_request_payload_rules_all(&txs, &[(model_id, base)], RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), true).is_ok());
    }

    /// The cutover is sharp in both directions: a client that keeps naming a miner past the gate
    /// is refused, exactly as a client locking the vault before it.
    #[test]
    fn csv_escrow_is_rejected_past_the_routing_gate() {
        let model_id = [0x77u8; 32];
        let base = 400_000_000u64;
        let reward = routed_reward(base);
        let txs = vec![make_coinbase_no_caps(), ai_request_with_escrow(model_id, reward, reward, csv_p2pk_script())];
        assert!(matches!(
            check_ai_request_payload_rules_all(&txs, &[(model_id, base)], RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), true),
            Err(AiRequestInvalidEscrowScript(_))
        ));
    }

    #[test]
    fn vault_escrow_is_rejected_before_the_routing_gate() {
        let model_id = [0x77u8; 32];
        let base = 400_000_000u64;
        let reward = routed_reward(base);
        let txs = vec![make_coinbase_no_caps(), ai_request_with_escrow(model_id, reward, reward, vault_script())];
        assert!(matches!(
            check_ai_request_payload_rules_all(&txs, &[(model_id, base)], RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestInvalidEscrowScript(_))
        ));
    }

    /// The vault is matched on script *and* version: the coinbase mint reads the canonical form
    /// only, so a look-alike at another version must not lock a reward.
    #[test]
    fn vault_escrow_at_a_nonzero_script_version_is_rejected() {
        let model_id = [0x77u8; 32];
        let base = 400_000_000u64;
        let reward = routed_reward(base);
        let odd_version = ScriptPublicKey::new(1, keryx_inference::INFERENCE_VAULT_SCRIPT.to_vec().into());
        let txs = vec![make_coinbase_no_caps(), ai_request_with_escrow(model_id, reward, reward, odd_version)];
        assert!(matches!(
            check_ai_request_payload_rules_all(&txs, &[(model_id, base)], RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), true),
            Err(AiRequestInvalidEscrowScript(_))
        ));
    }

    /// The mint pays `inference_reward`, so a vault holding less than that would mint coins the
    /// request never locked.
    #[test]
    fn underfunded_vault_is_rejected_past_the_routing_gate() {
        let model_id = [0x77u8; 32];
        let base = 400_000_000u64;
        let reward = routed_reward(base);
        let txs = vec![make_coinbase_no_caps(), ai_request_with_escrow(model_id, reward, reward - 1, vault_script())];
        assert!(matches!(
            check_ai_request_payload_rules_all(&txs, &[(model_id, base)], RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), true),
            Err(AiRequestEscrowBelowInferenceReward(_, _, _))
        ));
    }

    #[test]
    fn missing_escrow_output_is_rejected_past_the_routing_gate() {
        let model_id = [0x77u8; 32];
        let base = 400_000_000u64;
        let req = AiRequestPayload::new(model_id, 100, routed_reward(base), 30_000_000, b"test prompt".to_vec());
        let outputs = vec![TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into()))];
        let tx = Transaction::new(0, vec![], outputs, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize());
        assert!(matches!(
            check_ai_request_payload_rules_all(&[make_coinbase_no_caps(), tx], &[(model_id, base)], RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), true),
            Err(AiRequestMissingEscrowOutput(_))
        ));
    }

    #[test]
    fn reward_at_the_effective_minimum_is_accepted() {
        let model_id = [0x55u8; 32];
        let base = 400_000_000u64;
        let minimums = [(model_id, base)];
        let effective_min = base + 2 * INFERENCE_REWARD_TOKEN_STEP;
        let txs = vec![make_coinbase_no_caps(), ai_request_with_reward(model_id, effective_min)];
        assert!(check_ai_request_payload_rules_all(&txs, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false).is_ok());
    }

    #[test]
    fn reward_one_sompi_below_the_effective_minimum_is_rejected() {
        let model_id = [0x55u8; 32];
        let base = 400_000_000u64;
        let minimums = [(model_id, base)];
        let effective_min = base + 2 * INFERENCE_REWARD_TOKEN_STEP;
        let txs = vec![make_coinbase_no_caps(), ai_request_with_reward(model_id, effective_min - 1)];
        assert!(matches!(
            check_ai_request_payload_rules_all(&txs, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))
        ));
    }

    /// The token surcharge is the part a sender is most likely to omit — paying only the base
    /// must still be rejected (the on-chain case of 2026-07-30: 400M paid, 420M required).
    #[test]
    fn base_reward_without_the_token_surcharge_is_rejected() {
        let model_id = [0x55u8; 32];
        let base = 400_000_000u64;
        let minimums = [(model_id, base)];
        let txs = vec![make_coinbase_no_caps(), ai_request_with_reward(model_id, base)];
        assert!(matches!(
            check_ai_request_payload_rules_all(&txs, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))
        ));
    }

    /// A model absent from the table has no floor to enforce — the era's own gating decides which
    /// table is in force, and an unknown model_id must not be rejected by this rule.
    #[test]
    fn unknown_model_id_has_no_minimum() {
        let minimums = [([0x55u8; 32], 400_000_000u64)];
        let txs = vec![make_coinbase_no_caps(), ai_request_with_reward([0x66u8; 32], 1)];
        assert!(check_ai_request_payload_rules_all(&txs, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false).is_ok());
    }

    #[test]
    fn from_h19_a_request_is_priced_by_its_tokens_its_size_and_its_answer() {
        use keryx_consensus_core::config::params::{GEMMA_4_26B_A4B_SMALL_MODEL_ID, INFERENCE_REWARD_MINIMUMS_H18, INKLING_2_MINI_MODEL_ID, QWEN3_8_27B_MODEL_ID};
        use keryx_inference::{escrow_pubkey_of, seal_request, seal_request_h19};
        let keys: Vec<[u8; 32]> = (1..=20u8).map(|b| escrow_pubkey_of(&[b; 32]).unwrap()).collect();
        let vault = ScriptPublicKey::new(0, keryx_inference::INFERENCE_VAULT_SCRIPT.to_vec().into());
        let check_sized = |model, max_tokens, reward, fee, (len, tokens): (usize, u32), recipients: usize, price| {
            let prompt = vec![b'p'; len];
            let payload = match tokens {
                0 => seal_request(model, max_tokens, reward, fee, &prompt, &keys[..recipients]).unwrap().0,
                t => seal_request_h19(model, max_tokens, reward, fee, &prompt, t, &keys[..recipients]).unwrap().0,
            };
            let payload = payload.serialize();
            let outputs = vec![TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into())), TransactionOutput::new(reward, vault.clone())];
            let tx = Transaction::new(0, vec![], outputs, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, payload);
            check_ai_request_tx_payload_rules(&tx, INFERENCE_REWARD_MINIMUMS_H18, price, true)
        };
        let check_answer = |model, max_tokens, reward, fee, len: usize, recipients, price| check_sized(model, max_tokens, reward, fee, (len, len as u32), recipients, price);
        let check = |model, reward, fee, len, recipients, price| check_answer(model, 0, reward, fee, len, recipients, price);
        const RATE: u64 = keryx_consensus_core::krx_rate::RATE_UNITS_PER_USD / 100;
        let by_size = RequestPrice::AtRate(RATE);
        let (reward, fee) = inference_price_h19(&GEMMA_4_26B_A4B_SMALL_MODEL_ID, 50_000, 50_000, 0, RATE).unwrap();
        assert_eq!((reward, fee), (4_500_000, 500_000));
        let (long_reward, long_fee) = inference_price_h19(&GEMMA_4_26B_A4B_SMALL_MODEL_ID, 50_000, 50_000, 10_000, RATE).unwrap();
        assert_eq!((long_reward, long_fee), (9_900_000, 1_100_000));
        assert!(check_answer(GEMMA_4_26B_A4B_SMALL_MODEL_ID, 10_000, long_reward, long_fee, 50_000, 1, by_size).is_ok());
        assert!(matches!(
            check_answer(GEMMA_4_26B_A4B_SMALL_MODEL_ID, 10_001, long_reward, long_fee, 50_000, 1, by_size),
            Err(AiRequestInferenceRewardBelowMinimum(..))
        ));
        let size = |len, tokens| check_sized(GEMMA_4_26B_A4B_SMALL_MODEL_ID, 0, reward, fee, (len, tokens), 1, by_size);
        assert!(size(20_000, 50_000).is_ok());
        assert!(matches!(size(20_000, 50_001), Err(AiRequestInferenceRewardBelowMinimum(..))), "a short sealed prompt pays for its tokens");
        assert!(matches!(size(20_000, 0), Err(AiRequestInferenceRewardBelowMinimum(..))), "no announcement");
        for recipients in [1, 20] {
            assert!(check(GEMMA_4_26B_A4B_SMALL_MODEL_ID, reward, fee, 50_000, recipients, by_size).is_ok(), "the envelope is not charged");
        }
        assert!(matches!(check(GEMMA_4_26B_A4B_SMALL_MODEL_ID, reward - 1, fee, 50_000, 1, by_size), Err(AiRequestInferenceRewardBelowMinimum(..))));
        assert!(matches!(check(GEMMA_4_26B_A4B_SMALL_MODEL_ID, reward, fee - 1, 50_000, 1, by_size), Err(AiRequestPriorityFeeBelowMinimum(..))));
        assert!(check(INKLING_2_MINI_MODEL_ID, reward, fee, 50_000, 1, RequestPrice::PerStep(0)).is_err(), "before the gate");
        // The whole price is the reward from Ignition, with the flat network fee.
        let in_full = RequestPrice::InFull(RATE, Lineup::H19);
        let ignition = |reward, fee| check(GEMMA_4_26B_A4B_SMALL_MODEL_ID, reward, fee, 50_000, 1, in_full);
        assert!(ignition(5_000_000, 300_000).is_ok());
        assert!(matches!(ignition(4_999_999, 500_001), Err(AiRequestInferenceRewardBelowMinimum(..))));
        assert!(matches!(ignition(5_000_000, 299_999), Err(AiRequestPriorityFeeBelowMinimum(..))));
        assert!(check(GEMMA_4_26B_A4B_SMALL_MODEL_ID, 5_000_000, 300_000, 50_000, 1, by_size).is_err(), "the fee of the previous rule");
        assert!(check(INKLING_2_MINI_MODEL_ID, 1 << 50, 1 << 30, 10, 1, in_full).is_err(), "a retired model is refused");
        for retired in [QWEN3_8_27B_MODEL_ID, INKLING_2_MINI_MODEL_ID] {
            assert!(check(retired, 1 << 50, 1 << 30, 10, 1, by_size).is_err(), "a retired model is refused");
        }
    }

    /// Rule moved forward on nectopower's review: a below-minimum `priority_fee` needs no UTXO
    /// context either, so switching which field is invalidated must not restore the slow path.
    #[test]
    fn priority_fee_below_minimum_is_rejected_early() {
        let model_id = [0x55u8; 32];
        let minimums = [(model_id, 400_000_000u64)];
        let reward = 400_000_000 + 2 * INFERENCE_REWARD_TOKEN_STEP;
        let req = AiRequestPayload::new(model_id, 100, reward, keryx_inference::MIN_AI_REQUEST_PRIORITY_FEE - 1, b"p".to_vec());
        let outputs =
            vec![TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into())), TransactionOutput::new(reward, csv_p2pk_script())];
        let tx = Transaction::new(0, vec![], outputs, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize());
        assert!(matches!(
            check_ai_request_payload_rules_all(&[make_coinbase_no_caps(), tx], &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestPriorityFeeBelowMinimum(_, _, _))
        ));
    }

    /// Same reasoning for the escrow output: it lives in the transaction, so an underfunded or
    /// missing escrow is decided before the UTXO pass, not after.
    #[test]
    fn underfunded_and_missing_escrow_are_rejected_early() {
        let model_id = [0x55u8; 32];
        let minimums = [(model_id, 400_000_000u64)];
        let reward = 400_000_000 + 2 * INFERENCE_REWARD_TOKEN_STEP;
        let req = AiRequestPayload::new(model_id, 100, reward, 30_000_000, b"p".to_vec());

        let underfunded = vec![
            TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into())),
            TransactionOutput::new(reward - 1, csv_p2pk_script()),
        ];
        let tx = Transaction::new(0, vec![], underfunded, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize());
        assert!(matches!(
            check_ai_request_payload_rules_all(&[make_coinbase_no_caps(), tx], &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestEscrowBelowInferenceReward(_, _, _))
        ));

        let tx = Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, req.serialize());
        assert!(matches!(
            check_ai_request_payload_rules_all(&[make_coinbase_no_caps(), tx], &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestMissingEscrowOutput(_))
        ));
    }

    /// Mempool admission uses the single-transaction entry point, with no block around it. The
    /// real case of 2026-07-30: 400 000 000 sompi paid where 420 000 000 was required, a request
    /// that poisoned every block including it. A non-AiRequest transaction must pass untouched.
    #[test]
    fn single_tx_entry_point_rejects_the_underpaid_request_and_passes_others() {
        let model_id = [0x55u8; 32];
        let minimums = [(model_id, 400_000_000u64)];
        let underpaid = ai_request_with_reward(model_id, 400_000_000);
        assert!(matches!(
            check_ai_request_tx_payload_rules(&underpaid, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))
        ));

        let ok = ai_request_with_reward(model_id, 400_000_000 + 2 * INFERENCE_REWARD_TOKEN_STEP);
        assert!(check_ai_request_tx_payload_rules(&ok, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false).is_ok());

        // A plain transaction carries no AiRequest payload and is none of this rule's business.
        let plain = Transaction::new(0, vec![], vec![], 0, subnets::SUBNETWORK_ID_NATIVE, 0, vec![]);
        assert!(check_ai_request_tx_payload_rules(&plain, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false).is_ok());
    }

    /// The fast path and the full check must reach the same verdict — that equivalence is the
    /// reason running the rule earlier needs no gate.
    #[test]
    fn fast_path_matches_the_full_check_verdict() {
        let model_id = [0x55u8; 32];
        let base = 400_000_000u64;
        let minimums = [(model_id, base)];
        let bad = ai_request_with_reward(model_id, base);
        let txs = vec![make_coinbase_no_caps(), bad];
        let fast = check_ai_request_payload_rules_all(&txs, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false);
        let full = check_ai_request_inference_rewards(&txs, &[], &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false);
        assert!(matches!(fast, Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))));
        assert!(matches!(full, Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))));
    }

    /// Flat price era: a fixed floor per model and no per-token surcharge, so a request at the
    /// 4,096-token cap pays the same as a short one; below the floor it is still rejected.
    #[test]
    fn flat_price_ignores_the_token_cap_and_keeps_the_floor() {
        const FLOOR: u64 = 50_000_000;
        let model_id = [0x55u8; 32];
        let minimums = [(model_id, FLOOR)];
        let capped = AiRequestPayload::new(model_id, 4_096, FLOOR, 30_000_000, b"p".to_vec());
        let outputs = vec![
            TransactionOutput::new(1, ScriptPublicKey::new(0, vec![].into())),
            TransactionOutput::new(FLOOR, csv_p2pk_script()),
        ];
        let tx = Transaction::new(0, vec![], outputs, 0, subnets::SUBNETWORK_ID_AI_REQUEST, 0, capped.serialize());
        assert!(check_ai_request_tx_payload_rules(&tx, &minimums, RequestPrice::PerStep(0), false).is_ok());
        assert!(matches!(
            check_ai_request_tx_payload_rules(&tx, &minimums, RequestPrice::PerStep(INFERENCE_REWARD_TOKEN_STEP), false),
            Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))
        ));
        let under = ai_request_with_reward(model_id, FLOOR - 1);
        assert!(matches!(
            check_ai_request_tx_payload_rules(&under, &minimums, RequestPrice::PerStep(0), false),
            Err(AiRequestInferenceRewardBelowMinimum(_, _, _, _))
        ));
    }

    #[test]
    fn test_rayon_reduce_retains_order() {
        // this is an independent test to replicate the behavior of
        // validate_txs_in_parallel and validate_txs_with_muhash_in_parallel
        // and assert that the order of data is retained when doing par_iter
        let data: Vec<u16> = (1..=1000).collect();

        let collected: Vec<u16> = data
            .par_iter()
            .filter_map(|a| {
                let chance: f64 = rand::random();
                if chance < 0.05 {
                    return None;
                }
                Some(*a)
            })
            .collect();

        println!("collected len: {}", collected.len());

        collected.iter().tuple_windows().for_each(|(prev, curr)| {
            // Data was originally sorted, so we check if they remain sorted after filtering
            assert!(prev < curr, "expected {} < {} if original sort was preserved", prev, curr);
        });

        let reduced: SmallVec<[u16; 2]> = data
            .par_iter()
            .filter_map(|a: &u16| {
                let chance: f64 = rand::random();
                if chance < 0.05 {
                    return None;
                }
                Some(smallvec![*a])
            })
            .reduce(
                || smallvec![],
                |mut arr, mut curr_data| {
                    arr.append(&mut curr_data);
                    arr
                },
            );

        println!("reduced len: {}", reduced.len());

        reduced.iter().tuple_windows().for_each(|(prev, curr)| {
            // Data was originally sorted, so we check if they remain sorted after filtering
            assert!(prev < curr, "expected {} < {} if original sort was preserved", prev, curr);
        });
    }
}

