use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    sync::Arc,
};

use super::BlockBodyProcessor;
use crate::errors::{BlockProcessResult, RuleError};
use crate::model::stores::headers::HeaderStoreReader;
use crate::model::stores::pom_proof::PomProofStoreReader;
use crate::processes::{
    coinbase::coinbase_outputs_limit,
    private_inference::{PrivateEraViolation, check_private_inference_era_in},
    verifiable_inference::{VerifiableEraViolation, check_verifiable_inference_era},
    transaction_validator::errors::TxRuleError,
};
use keryx_consensus_core::{
    block::Block,
    config::params::{POM_OPENINGS, POM_WALK_STEPS, pom_tiers},
    errors::consensus::{ConsensusError, ConsensusResult},
    hashing::header::hash_override_nonce_time,
    mass::{ContextualMasses, Mass, NonContextualMasses},
    merkle::calc_hash_merkle_root,
    pom::{
        PomProof, pom_block_seed, pom_block_seed_h3, pom_block_seed_h5_1, pom_block_seed_h5_2, pom_block_seed_v4, pom_block_seed_h10, pom_block_seed_h14, pom_pow_value,
        pom_pow_value_h3, verify_pom_proof, verify_pom_proof_v2,
    },
    pom_v3::verify_pom_proof_v3_container,
    pom_v4::verify_pom_proof_v4_container,
    pom_v5::{v5_pad_seed, verify_pom_proof_v5_container},
    subnets::SubnetworkId,
    tx::TransactionOutpoint,
};
use keryx_consensus_core::config::params::ForkActivation;
use keryx_database::prelude::StoreError;
use keryx_hashes::Hash;
use keryx_math::Uint256;
use rocksdb::WriteBatch;

impl BlockBodyProcessor {
    pub fn validate_body_in_isolation(self: &Arc<Self>, block: &Block, skip_pom_proof: bool) -> BlockProcessResult<Mass> {
        Self::check_has_transactions(block)?;
        Self::check_hash_merkle_root(block)?;
        Self::check_only_one_coinbase(block)?;
        self.check_coinbase_outputs_count(block)?;
        self.check_transactions_in_isolation(block)?;
        self.check_private_inference_era(block)?;
        self.check_verifiable_inference_era(block)?;
        let mass = self.check_block_mass(block)?;
        self.check_duplicate_transactions(block)?;
        self.check_block_double_spends(block)?;
        self.check_no_chained_transactions(block)?;
        self.check_opoi_tag(block)?;
        self.check_escrow_delegation(block)?;
        // `skip_pom_proof` is set only for IBD body sync (proof not carried; legacy blocks have none).
        // Relay/submit/orphan paths leave it false, keeping the real-time possession check enforced.
        if !skip_pom_proof {
            self.check_block_task(block)?;
            self.check_pom_proof(block)?;
        }
        Ok(mass)
    }

    /// Seed block of the task window of `header`, along its selected-parent chain.
    fn task_window_seed(&self, header: &keryx_consensus_core::header::Header) -> Option<Hash> {
        use crate::model::stores::ghostdag::GhostdagStoreReader;
        use keryx_verifiable_inference::block_task::{window, window_seed, window_start};
        let start = window_start(window(header.daa_score)?);
        let mut cur = Some(self.ghostdag_store.get_selected_parent(header.hash).ok()?);
        let chain = std::iter::from_fn(|| {
            let h = cur?;
            let daa = self.headers_store.get_daa_score(h).ok()?;
            cur = (h != self.genesis.hash).then(|| self.ghostdag_store.get_selected_parent(h).ok()).flatten();
            Some((h.as_bytes(), daa))
        });
        window_seed(start, chain).map(Hash::from_bytes)
    }

    pub(super) fn check_block_task(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        use keryx_verifiable_inference::{
            block_task::verify_block_task,
            opening::{Opening, seed_block},
            verify::Fail,
        };
        let header = &block.header;
        if self.skip_opoi {
            return Ok(());
        }
        if !self.block_task_activation.is_active(header.daa_score) {
            return match block.pom_proof.as_ref().and_then(|p| p.task.as_ref()) {
                Some(_) => Err(RuleError::BadBlockTask(Fail::Shape)),
                None => Ok(()),
            };
        }
        let proof = block.pom_proof.as_ref().ok_or(RuleError::PomProofMissing)?;
        let bytes = proof.task.as_ref().ok_or(RuleError::BlockTaskMissing)?;
        if bytes.len() > keryx_consensus_core::pom::BLOCK_TASK_MAX_LEN {
            return Err(RuleError::BadBlockTask(Fail::Shape));
        }
        if seed_block(bytes).is_some() {
            return Err(RuleError::BadBlockTask(Fail::Shape));
        }
        let opening = Opening::decode(bytes).ok_or(RuleError::BadBlockTask(Fail::Shape))?;
        let rules = keryx_consensus_core::config::params::trace_rules(
            proof.tier,
            true,
            false,
            true,
            false,
            self.lineup_at(block.header.daa_score),
        )
            .ok_or(RuleError::BadBlockTask(Fail::Manifest))?;
        let (Some(chain), Some(prefix)) = (rules.chain.as_ref(), rules.prefix.as_ref()) else {
            return Err(RuleError::BadBlockTask(Fail::Manifest));
        };
        let seed = self.task_window_seed(header).ok_or(RuleError::BlockTaskMissing)?;
        verify_block_task(&rules.ctx, chain, prefix, &header.task_root.as_bytes(), &seed.as_bytes(), &header.hash.as_bytes(), &opening)
            .map_err(RuleError::BadBlockTask)
    }

    /// Tier lineup of a block at `daa_score`.
    fn lineup_at(&self, daa_score: u64) -> keryx_consensus_core::config::params::Lineup {
        keryx_consensus_core::config::params::Lineup::with_models(self.h18_activation, self.h19_activation, self.live_models.get(), daa_score)
    }

    fn check_has_transactions(block: &Block) -> BlockProcessResult<()> {
        // We expect the outer flow to not queue blocks with no transactions for body validation,
        // but we still check it in case the outer flow changes.
        if block.transactions.is_empty() {
            return Err(RuleError::NoTransactions);
        }
        Ok(())
    }

    fn check_hash_merkle_root(block: &Block) -> BlockProcessResult<()> {
        let calculated = calc_hash_merkle_root(block.transactions.iter());
        if calculated != block.header.hash_merkle_root {
            return Err(RuleError::BadMerkleRoot(block.header.hash_merkle_root, calculated));
        }
        Ok(())
    }

    fn check_only_one_coinbase(block: &Block) -> BlockProcessResult<()> {
        if !block.transactions[0].is_coinbase() {
            return Err(RuleError::FirstTxNotCoinbase);
        }

        if let Some(i) = block.transactions[1..].iter().position(|tx| tx.is_coinbase()) {
            return Err(RuleError::MultipleCoinbases(i));
        }

        Ok(())
    }

    /// Era-exact coinbase output-count bound (see `coinbase_outputs_limit`). Lives here rather
    /// than in `validate_tx_in_isolation` because it is activation-dependent and needs the
    /// header's daa_score — tx-in-isolation checks must stay context-free (mempool/BBT reuse
    /// them). The tx-level check keeps the H3 structural max as an absolute upper bound.
    fn check_coinbase_outputs_count(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let coinbase = &block.transactions[0];
        let limit = coinbase_outputs_limit(
            self.ghostdag_k as u64,
            self.pom_level_activation.is_active(block.header.daa_score),
            self.reward_routing_activation.is_active(block.header.daa_score),
        );
        if coinbase.outputs.len() as u64 > limit {
            return Err(RuleError::TxInIsolationValidationFailed(
                coinbase.id(),
                TxRuleError::CoinbaseTooManyOutputs(coinbase.outputs.len(), limit),
            ));
        }
        Ok(())
    }

    fn check_transactions_in_isolation(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        for tx in block.transactions.iter() {
            if let Err(e) = self.transaction_validator.validate_tx_in_isolation(tx) {
                return Err(RuleError::TxInIsolationValidationFailed(tx.id(), e));
            }
        }
        Ok(())
    }

    /// AI transactions must match the verifiable-inference era of the block, trusted blocks included,
    /// and a block carries at most one opening once the gate is active.
    fn check_verifiable_inference_era(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let mut openings = 0usize;
        for tx in block.transactions.iter().skip(1) {
            if let Err(v) = check_verifiable_inference_era(tx, block.header.daa_score, self.verifiable_inference_activation, self.trace_chain_activation, self.trace_seed_bind_activation, self.attention_activation, self.h18_activation) {
                return Err(match v {
                    VerifiableEraViolation::OpeningBeforeActivation => RuleError::AiOpeningBeforeActivation(tx.id()),
                    VerifiableEraViolation::TraceBeforeActivation => RuleError::AiTraceBeforeActivation(tx.id()),
                    VerifiableEraViolation::ResponseWithoutTrace => RuleError::AiResponseWithoutTrace(tx.id()),
                    VerifiableEraViolation::MalformedOpening => RuleError::AiOpeningMalformed(tx.id()),
                    VerifiableEraViolation::Form => RuleError::AiTxForm(tx.id()),
                    VerifiableEraViolation::BodyTooLongBeforeChain(len) => RuleError::AiResponseBodyTooLong(tx.id(), len),
                });
            }
            openings += tx.is_ai_opening() as usize;
        }
        if openings > 1 {
            return Err(RuleError::TooManyAiOpenings(openings));
        }
        Ok(())
    }

    /// AI transactions must match the private-inference era of the block, trusted blocks included.
    /// A block carries at most one request part.
    fn check_private_inference_era(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let mut parts = 0usize;
        for tx in block.transactions.iter().skip(1) {
            if tx.is_reward_grid() && !self.ignition_activation.is_active(block.header.daa_score) {
                return Err(RuleError::RewardGridBeforeActivation(tx.id()));
            }
            if let Err(v) = check_private_inference_era_in(tx, block.header.daa_score, self.private_inference_activation, self.h19_activation, self.key_release_activation, self.lineup_at(block.header.daa_score)) {
                return Err(match v {
                    PrivateEraViolation::RequestTooLongBeforeActivation(len) | PrivateEraViolation::RequestTooLongBeforeH19(len) => RuleError::AiRequestTooLongBeforeActivation(tx.id(), len),
                    PrivateEraViolation::ResponseBodyBeforeActivation(_) => RuleError::AiResponseBodyBeforeActivation(tx.id()),
                    PrivateEraViolation::ResponseBodyTooLongBeforeH19(len) => RuleError::AiResponseBodyTooLong(tx.id(), len),
                    PrivateEraViolation::RequestNotPrivate(e) => RuleError::AiRequestNotPrivate(tx.id(), e),
                    PrivateEraViolation::ResponseWithoutBody => RuleError::AiResponseWithoutPrivateBody(tx.id()),
                    PrivateEraViolation::RateBeforeH19 => RuleError::KrxRateBeforeActivation(tx.id()),
                    PrivateEraViolation::BadRequestPart(e) => RuleError::BadAiRequestPart(tx.id(), e.to_string()),
                });
            }
            parts += tx.is_ai_request_part() as usize;
        }
        if parts > 1 {
            return Err(RuleError::TooManyAiRequestParts(parts));
        }
        Ok(())
    }

    fn check_block_mass(self: &Arc<Self>, block: &Block) -> BlockProcessResult<Mass> {
        let block_mass_limits = self.block_mass_limits.get(block.header.daa_score);
        let mut total_compute_mass: u64 = 0;
        let mut total_transient_mass: u64 = 0;
        let mut total_storage_mass: u64 = 0;
        let mut lanes = HashMap::<SubnetworkId, u64>::new();
        for tx in block.transactions.iter() {
            // Calculate the non-contextual masses
            let NonContextualMasses { compute_mass, transient_mass } = self.mass_calculator.calc_non_contextual_masses(tx);

            // Read the storage mass commitment. This value cannot be computed here w/o UTXO context
            // so we use the commitment. Later on, when the transaction is verified in context, we use
            // the context to calculate the expected storage mass and verify it matches this commitment
            let storage_mass_commitment = tx.storage_mass();

            // Sum over the various masses separately
            total_compute_mass = total_compute_mass.saturating_add(compute_mass);
            total_transient_mass = total_transient_mass.saturating_add(transient_mass);
            total_storage_mass = total_storage_mass.saturating_add(storage_mass_commitment);

            // Verify each dimension against its own limit
            if total_compute_mass > block_mass_limits.compute {
                return Err(RuleError::ExceedsComputeMassLimit(total_compute_mass, block_mass_limits.compute));
            }
            if total_transient_mass > block_mass_limits.transient {
                return Err(RuleError::ExceedsTransientMassLimit(total_transient_mass, block_mass_limits.transient));
            }
            if total_storage_mass > block_mass_limits.storage {
                return Err(RuleError::ExceedsStorageMassLimit(total_storage_mass, block_mass_limits.storage));
            }

            // Pre-Toccata valid blocks contain only native non-coinbase txs with zero gas,
            // so applying these lane/gas limits unconditionally is harmless before activation.
            if !tx.is_coinbase() {
                let occupied_lanes = lanes.len();
                let gas = match lanes.entry(tx.subnetwork_id) {
                    Entry::Occupied(mut entry) => {
                        let gas = entry.get_mut();
                        *gas = gas.saturating_add(tx.gas);
                        *gas
                    }
                    Entry::Vacant(entry) => {
                        if occupied_lanes >= self.block_lane_limits.lanes_per_block {
                            return Err(RuleError::ExceedsLanesPerBlockLimit(
                                occupied_lanes + 1,
                                self.block_lane_limits.lanes_per_block,
                            ));
                        }
                        *entry.insert(tx.gas)
                    }
                };
                if gas > self.block_lane_limits.gas_per_lane {
                    return Err(RuleError::ExceedsGasPerLaneLimit(tx.subnetwork_id, gas, self.block_lane_limits.gas_per_lane));
                }
            }
        }
        Ok(Mass::new(NonContextualMasses::new(total_compute_mass, total_transient_mass), ContextualMasses::new(total_storage_mass)))
    }

    fn check_block_double_spends(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let mut existing = HashSet::new();
        for input in block.transactions.iter().flat_map(|tx| &tx.inputs) {
            if !existing.insert(input.previous_outpoint) {
                return Err(RuleError::DoubleSpendInSameBlock(input.previous_outpoint));
            }
        }
        Ok(())
    }

    fn check_no_chained_transactions(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let mut block_created_outpoints = HashSet::new();
        for tx in block.transactions.iter() {
            for index in 0..tx.outputs.len() {
                block_created_outpoints.insert(TransactionOutpoint { transaction_id: tx.id(), index: index as u32 });
            }
        }

        for input in block.transactions.iter().flat_map(|tx| &tx.inputs) {
            if block_created_outpoints.contains(&input.previous_outpoint) {
                return Err(RuleError::ChainedTransaction(input.previous_outpoint));
            }
        }
        Ok(())
    }

    /// H6: every block must announce an escrow key AND a valid delegation cert — a schnorr
    /// signature by the payout key over the escrow key. There is no opt-out: a coinbase without
    /// both is invalid past the gate. From H19 the escrow key is also a valid public key. Skipped
    /// alongside PoW (simnet / tests).
    fn check_escrow_delegation(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        if self.skip_opoi || !self.pom_v3_activation.is_active(block.header.daa_score) {
            return Ok(());
        }
        let coinbase = self.coinbase_manager.deserialize_coinbase_payload(&block.transactions[0].payload).map_err(RuleError::BadCoinbasePayload)?;
        let extra_data = coinbase.miner_data.extra_data;
        let (Some(escrow_pubkey), Some(esig)) = (
            keryx_consensus_core::collateral::parse_escrow_pubkey(extra_data),
            keryx_consensus_core::collateral::parse_escrow_esig(extra_data),
        ) else {
            return Err(RuleError::MissingEscrowDelegation);
        };
        check_escrow_key(&escrow_pubkey, block.header.daa_score, self.h19_activation)?;
        let spk = &coinbase.miner_data.script_public_key;
        if !self.coinbase_manager.verify_escrow_delegation_cached(spk.version(), spk.script(), &escrow_pubkey, &esig) {
            return Err(RuleError::BadEscrowDelegation);
        }
        Ok(())
    }

    fn check_opoi_tag(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        if self.skip_opoi {
            return Ok(());
        }
        let coinbase_payload = &block.transactions[0].payload;
        self.coinbase_manager
            .validate_opoi_tag(coinbase_payload)
            .map_err(RuleError::BadCoinbasePayload)
    }

    /// Proof-of-Model possession check (build order §5c). At/after `pom_activation` every
    /// block must carry a valid `PomProof` proving the producer held the declared tier's
    /// weight blob in VRAM while mining. 100% deterministic (no ε) — see `pom::verify_pom_proof`.
    /// Genesis bypasses body validation entirely, so no exemption is needed here.
    /// Verifies `proof` against the stored header of `hash` and persists it when the proof store
    /// has none. Self-healing entry point for blocks persisted "naked" by the proof-skipping IBD
    /// path. Safe to feed from any peer: the header pins the walk seed and (H3+) `pom_final_state`,
    /// so a proof passing `check_pom_proof` here is exactly the proof the block was mined with.
    pub fn adopt_pom_proof(self: &Arc<Self>, hash: Hash, proof: PomProof) -> ConsensusResult<bool> {
        if self.pom_proof_store.has(hash).unwrap_or(false) {
            return Ok(false);
        }
        let header = match self.headers_store.get_header(hash) {
            Ok(header) => header,
            Err(_) => return Err(ConsensusError::HeaderNotFound(hash)),
        };
        let candidate = Block::from_header_arc(header).with_pom_proof(proof.clone());
        self.check_pom_proof(&candidate)
            .map_err(|e| ConsensusError::GeneralOwned(format!("PoM proof adoption rejected for {}: {}", hash, e)))?;
        self.check_block_task(&candidate)
            .map_err(|e| ConsensusError::GeneralOwned(format!("PoM proof adoption rejected for {}: {}", hash, e)))?;
        let mut batch = WriteBatch::default();
        match self.pom_proof_store.insert_batch(&mut batch, hash, &proof) {
            Ok(()) => {}
            // Raced with a concurrent adopter or the block's own body commit — nothing to do.
            Err(StoreError::HashAlreadyExists(_)) => return Ok(false),
            Err(e) => return Err(ConsensusError::GeneralOwned(format!("PoM proof adoption store error for {}: {}", hash, e))),
        }
        self.db.write(batch).unwrap();
        Ok(true)
    }

    pub(super) fn check_pom_proof(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let header = &block.header;
        // PoM *is* the proof-of-work under `pom_activation`; skipping PoW (simnet / tests) skips
        // its verification too, exactly like the legacy kHeavyHash check. The block's declared
        // `pom_proof.tier` is still persisted at commit, so tier-reward stays testable.
        if self.skip_opoi {
            return Ok(());
        }
        if !self.pom_activation.is_active(header.daa_score) {
            return Ok(());
        }
        let proof = block.pom_proof.as_ref().ok_or(RuleError::PomProofMissing)?;
        // H3: the header commits to the walk's final state (block level + header-only PoW check
        // derive from it) — pin it to the proof so a miner cannot claim a level it did not earn.
        // H3 also salts the pph words feeding both folds (forced update — see POM_H3_PPH_SALT).
        let h3 = self.pom_level_activation.is_active(header.daa_score);
        if h3 && proof.final_state != header.pom_final_state {
            return Err(RuleError::PomFinalStateMismatch(header.pom_final_state, proof.final_state));
        }
        // Tier set is gated per block by DAA: H5 (tier-0 model swap) > H4 (candle-free,
        // coin_age_verification) > H2 (5-tier, very_light) > legacy 4-tier. Chosen from this block's
        // own daa_score so archival/IBD recomputation stays canonical. H4 co-activates with the
        // recompute-from-chunks verifier; H5 rides the same v2 verifier with the non-foldable walk.
        let pom_v3 = self.pom_v3_activation.is_active(header.daa_score);
        let pom_v4 = self.pom_v4_activation.is_active(header.daa_score);
        let tiers = pom_tiers(
            self.lineup_at(header.daa_score),
            self.private_inference_activation.is_active(header.daa_score),
            pom_v3,
            self.h5_activation.is_active(header.daa_score),
            self.coin_age_verification_activation.is_active(header.daa_score),
            self.very_light_activation.is_active(header.daa_score),
        );
        let tier = tiers.get(proof.tier as usize).ok_or(RuleError::PomUnknownTier(proof.tier))?;

        // H6: the header commits the proven tier (`header.pom_tier`) so a freshly synced node can
        // read it for the service-bond cohort fold without the (GC-able) proof. Bind it to the
        // proof here, on the live path, so a canonical block's committed tier is always its true
        // tier — the fold can then trust it on any node.
        if pom_v3 && header.pom_tier != proof.tier {
            return Err(RuleError::PomDeclaredTierMismatch(header.pom_tier, proof.tier));
        }

        // pre_pow_hash commits everything except nonce/time (same as the legacy PoW front-end).
        let pre_pow_hash = hash_override_nonce_time(header, 0, 0).as_bytes();
        // H5.1 (emergency relaunch): the walk seed derives from the v2-salted pph words — blocks
        // mined with the pre-H5.1 seed recompute to a different final_state and fail below. The
        // pow fold (final_hash) keeps the H3 salt so header-only pow/levels are era-stable.
        let h5_1 = self.h5_1_activation.is_active(header.daa_score);
        // H5.2 (chain anchoring): salt v3 for the walk seed at/after the gate — same forced-update
        // mechanism as H5.1, capping every pre-gate fork point of the relaunched chain.
        let h5_2 = self.h5_2_activation.is_active(header.daa_score);
        let h10 = self.h10_activation.is_active(header.daa_score);
        let h14 = self.private_inference_activation.is_active(header.daa_score);
        let seed = if h14 {
            pom_block_seed_h14(&pre_pow_hash, header.timestamp, header.nonce)
        } else if h10 {
            pom_block_seed_h10(&pre_pow_hash, header.timestamp, header.nonce)
        } else if pom_v4 {
            pom_block_seed_v4(&pre_pow_hash, header.timestamp, header.nonce)
        } else if h5_2 {
            pom_block_seed_h5_2(&pre_pow_hash, header.timestamp, header.nonce)
        } else if h5_1 {
            pom_block_seed_h5_1(&pre_pow_hash, header.timestamp, header.nonce)
        } else if h3 {
            pom_block_seed_h3(&pre_pow_hash, header.timestamp, header.nonce)
        } else {
            pom_block_seed(&pre_pow_hash, header.timestamp, header.nonce)
        };
        let target = Uint256::from_compact_target_bits(header.bits).to_le_bytes();
        let final_hash = |s: u64| if h3 { pom_pow_value_h3(s, &pre_pow_hash) } else { pom_pow_value(s, &pre_pow_hash) };

        if self.pom_v5_activation.is_active(header.daa_score) {
            let n_pad = keryx_consensus_core::config::params::pom_v5_pad_tiles(
                proof.tier,
                self.pad_margin_activation.is_active(header.daa_score),
                self.lineup_at(header.daa_score),
            );
            let pad_seed = v5_pad_seed(proof.tier, &tier.model_id, &tier.root);
            return verify_pom_proof_v5_container(seed, proof, tier.chunks, &tier.root, &pad_seed, n_pad, &target, final_hash)
                .map_err(RuleError::BadPomProofV4);
        }
        if pom_v4 {
            return verify_pom_proof_v4_container(seed, proof, tier.chunks, &tier.root, &target, final_hash)
                .map_err(RuleError::BadPomProofV4);
        }

        // H6: `pom_v3` spot-check verifier; `final_state` = fold64(roots[K]).
        if pom_v3 {
            return verify_pom_proof_v3_container(
                &pre_pow_hash,
                header.nonce,
                seed,
                proof,
                tier.chunks,
                &tier.root,
                &target,
                final_hash,
            )
            .map_err(RuleError::BadPomProofV3);
        }

        // H4: recompute-from-chunks verifier (all K transitions re-walked, `final_state` derived).
        if self.coin_age_verification_activation.is_active(header.daa_score) {
            // H5: mix64-chained transition at/after the H5 gate; the frozen v1 fold before.
            let walk_v2 = self.h5_activation.is_active(header.daa_score);
            return verify_pom_proof_v2(seed, proof, tier.chunks, POM_WALK_STEPS, &tier.root, &target, final_hash, walk_v2)
                .map_err(RuleError::BadPomProof);
        }

        verify_pom_proof(
            &pre_pow_hash,
            header.nonce,
            seed,
            proof,
            tier.chunks,
            POM_WALK_STEPS,
            POM_OPENINGS,
            &tier.root,
            &target,
            final_hash,
        )
        .map_err(RuleError::BadPomProof)
    }

    fn check_duplicate_transactions(self: &Arc<Self>, block: &Block) -> BlockProcessResult<()> {
        let mut ids = HashSet::new();
        for tx in block.transactions.iter() {
            if !ids.insert(tx.id()) {
                return Err(RuleError::DuplicateTransactions(tx.id()));
            }
        }

        Ok(())
    }
}

/// From H19 an announced escrow key must be a valid public key.
fn check_escrow_key(escrow_pubkey: &[u8; 32], daa_score: u64, h19_activation: ForkActivation) -> BlockProcessResult<()> {
    if h19_activation.is_active(daa_score) && !keryx_consensus_core::collateral::is_valid_escrow_pubkey(escrow_pubkey) {
        return Err(RuleError::InvalidEscrowKey);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{
        config::{Config, ConfigBuilder},
        consensus::test_consensus::TestConsensus,
        errors::RuleError,
        params::MAINNET_PARAMS,
    };
    use keryx_consensus_core::{
        api::{BlockValidationFutures, ConsensusApi},
        block::MutableBlock,
        constants::TX_VERSION_TOCCATA,
        header::Header,
        merkle::calc_hash_merkle_root,
        subnets::{SUBNETWORK_ID_COINBASE, SUBNETWORK_ID_NATIVE, SubnetworkId},
        tx::{
            ComputeCommit, ScriptPublicKey, Transaction, TransactionId, TransactionInput, TransactionOutpoint, TransactionOutput,
            scriptvec,
        },
    };
    use keryx_core::assert_match;
    use keryx_hashes::Hash;
    use keryx_inference;

    fn lane(index: u8) -> SubnetworkId {
        SubnetworkId::from_namespace([0, 0, 0, index])
    }

    fn toccata_lane_tx(index: u8, lane: SubnetworkId, gas: u64) -> Transaction {
        let input = TransactionInput {
            previous_outpoint: TransactionOutpoint { transaction_id: TransactionId::from_slice(&[index; 32]), index: 0 },
            signature_script: vec![],
            sequence: u64::MAX,
            compute_commit: ComputeCommit::ComputeBudget(0.into()),
        };
        let output = TransactionOutput { value: 1, script_public_key: ScriptPublicKey::new(0, scriptvec!(0u8)), covenant: None };
        Transaction::new(TX_VERSION_TOCCATA, vec![input], vec![output], 0, lane, gas, vec![])
    }

    #[test]
    fn escrow_keys_are_checked_from_h19() {
        let (invalid, valid) = ([0x11u8; 32], [0x22u8; 32]);
        let gate = super::ForkActivation::new(100);
        assert!(super::check_escrow_key(&invalid, 99, gate).is_ok());
        assert!(matches!(super::check_escrow_key(&invalid, 100, gate), Err(super::RuleError::InvalidEscrowKey)));
        assert!(super::check_escrow_key(&valid, 100, gate).is_ok());
        assert!(super::check_escrow_key(&invalid, u64::MAX - 1, super::ForkActivation::never()).is_ok());
    }

    #[test]
    fn validate_body_in_isolation_test() {
        let consensus = TestConsensus::new(&Config::new(MAINNET_PARAMS));
        let wait_handles = consensus.init();

        let body_processor = consensus.block_body_processor();

        // Build coinbase payload: binary header (19 bytes) + valid OPoI extra_data.
        let coinbase_payload: Vec<u8> = {
            let mut p = vec![9u8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]; // blue_score=9, subsidy=0, spk_ver=0, spk_len=0
            p.extend_from_slice(&keryx_inference::gen_opoi_extra_data(0));
            p
        };

        let txs = vec![
            Transaction::new(
                0,
                vec![],
                vec![TransactionOutput {
                    value: 0x12a05f200,
                    script_public_key: ScriptPublicKey::new(
                        0,
                        scriptvec!(
                            0xa9, 0x14, 0xda, 0x17, 0x45, 0xe9, 0xb5, 0x49, 0xbd, 0x0b, 0xfa, 0x1a, 0x56, 0x99, 0x71, 0xc7, 0x7e,
                            0xba, 0x30, 0xcd, 0x5a, 0x4b, 0x87
                        ),
                    ),
                    covenant: None,
                }],
                0,
                SUBNETWORK_ID_COINBASE,
                0,
                coinbase_payload,
            ),
                Transaction::new(
                    0,
                    vec![
                        TransactionInput {
                            previous_outpoint: TransactionOutpoint {
                                transaction_id: TransactionId::from_slice(&[
                                    0x16, 0x5e, 0x38, 0xe8, 0xb3, 0x91, 0x45, 0x95, 0xd9, 0xc6, 0x41, 0xf3, 0xb8, 0xee, 0xc2, 0xf3,
                                    0x46, 0x11, 0x89, 0x6b, 0x82, 0x1a, 0x68, 0x3b, 0x7a, 0x4e, 0xde, 0xfe, 0x2c, 0x00, 0x00, 0x00,
                                ]),
                                index: 0xffffffff,
                            },
                            signature_script: vec![],
                            sequence: u64::MAX,
                            compute_commit: ComputeCommit::SigopCount(0.into()),
                        },
                        TransactionInput {
                            previous_outpoint: TransactionOutpoint {
                                transaction_id: TransactionId::from_slice(&[
                                    0x4b, 0xb0, 0x75, 0x35, 0xdf, 0xd5, 0x8e, 0x0b, 0x3c, 0xd6, 0x4f, 0xd7, 0x15, 0x52, 0x80, 0x87,
                                    0x2a, 0x04, 0x71, 0xbc, 0xf8, 0x30, 0x95, 0x52, 0x6a, 0xce, 0x0e, 0x38, 0xc6, 0x00, 0x00, 0x00,
                                ]),
                                index: 0xffffffff,
                            },
                            signature_script: vec![],
                            sequence: u64::MAX,
                            compute_commit: ComputeCommit::SigopCount(0.into()),
                        },
                    ],
                    vec![],
                    0,
                    SUBNETWORK_ID_NATIVE,
                    0,
                    vec![],
                ),
                Transaction::new(
                    0,
                    vec![TransactionInput {
                        previous_outpoint: TransactionOutpoint {
                            transaction_id: TransactionId::from_slice(&[
                                0x03, 0x2e, 0x38, 0xe9, 0xc0, 0xa8, 0x4c, 0x60, 0x46, 0xd6, 0x87, 0xd1, 0x05, 0x56, 0xdc, 0xac, 0xc4,
                                0x1d, 0x27, 0x5e, 0xc5, 0x5f, 0xc0, 0x07, 0x79, 0xac, 0x88, 0xfd, 0xf3, 0x57, 0xa1, 0x87,
                            ]),
                            index: 0,
                        },
                        signature_script: vec![
                            0x49, // OP_DATA_73
                            0x30, 0x46, 0x02, 0x21, 0x00, 0xc3, 0x52, 0xd3, 0xdd, 0x99, 0x3a, 0x98, 0x1b, 0xeb, 0xa4, 0xa6, 0x3a,
                            0xd1, 0x5c, 0x20, 0x92, 0x75, 0xca, 0x94, 0x70, 0xab, 0xfc, 0xd5, 0x7d, 0xa9, 0x3b, 0x58, 0xe4, 0xeb,
                            0x5d, 0xce, 0x82, 0x02, 0x21, 0x00, 0x84, 0x07, 0x92, 0xbc, 0x1f, 0x45, 0x60, 0x62, 0x81, 0x9f, 0x15,
                            0xd3, 0x3e, 0xe7, 0x05, 0x5c, 0xf7, 0xb5, 0xee, 0x1a, 0xf1, 0xeb, 0xcc, 0x60, 0x28, 0xd9, 0xcd, 0xb1,
                            0xc3, 0xaf, 0x77, 0x48, 0x01, // 73-byte signature
                            0x41, // OP_DATA_65
                            0x04, 0xf4, 0x6d, 0xb5, 0xe9, 0xd6, 0x1a, 0x9d, 0xc2, 0x7b, 0x8d, 0x64, 0xad, 0x23, 0xe7, 0x38, 0x3a,
                            0x4e, 0x6c, 0xa1, 0x64, 0x59, 0x3c, 0x25, 0x27, 0xc0, 0x38, 0xc0, 0x85, 0x7e, 0xb6, 0x7e, 0xe8, 0xe8,
                            0x25, 0xdc, 0xa6, 0x50, 0x46, 0xb8, 0x2c, 0x93, 0x31, 0x58, 0x6c, 0x82, 0xe0, 0xfd, 0x1f, 0x63, 0x3f,
                            0x25, 0xf8, 0x7c, 0x16, 0x1b, 0xc6, 0xf8, 0xa6, 0x30, 0x12, 0x1d, 0xf2, 0xb3, 0xd3, // 65-byte pubkey
                        ],
                        sequence: u64::MAX,
                        compute_commit: ComputeCommit::SigopCount(0.into()),
                    }],
                    vec![
                        TransactionOutput {
                            value: 0x2123e300,
                            script_public_key: ScriptPublicKey::new(
                                0,
                                scriptvec!(
                                    0x76, // OP_DUP
                                    0xa9, // OP_HASH160
                                    0x14, // OP_DATA_20
                                    0xc3, 0x98, 0xef, 0xa9, 0xc3, 0x92, 0xba, 0x60, 0x13, 0xc5, 0xe0, 0x4e, 0xe7, 0x29, 0x75, 0x5e,
                                    0xf7, 0xf5, 0x8b, 0x32, 0x88, // OP_EQUALVERIFY
                                    0xac  // OP_CHECKSIG
                                ),
                            ),
                            covenant: None,
                        },
                        TransactionOutput {
                            value: 0x108e20f00,
                            script_public_key: ScriptPublicKey::new(
                                0,
                                scriptvec!(
                                    0x76, // OP_DUP
                                    0xa9, // OP_HASH160
                                    0x14, // OP_DATA_20
                                    0x94, 0x8c, 0x76, 0x5a, 0x69, 0x14, 0xd4, 0x3f, 0x2a, 0x7a, 0xc1, 0x77, 0xda, 0x2c, 0x2f, 0x6b,
                                    0x52, 0xde, 0x3d, 0x7c, 0x88, // OP_EQUALVERIFY
                                    0xac  // OP_CHECKSIG
                                ),
                            ),
                            covenant: None,
                        },
                    ],
                    0,
                    SUBNETWORK_ID_NATIVE,
                    0,
                    vec![],
                ),
                Transaction::new(
                    0,
                    vec![TransactionInput {
                        previous_outpoint: TransactionOutpoint {
                            transaction_id: TransactionId::from_slice(&[
                                0xc3, 0x3e, 0xbf, 0xf2, 0xa7, 0x09, 0xf1, 0x3d, 0x9f, 0x9a, 0x75, 0x69, 0xab, 0x16, 0xa3, 0x27, 0x86,
                                0xaf, 0x7d, 0x7e, 0x2d, 0xe0, 0x92, 0x65, 0xe4, 0x1c, 0x61, 0xd0, 0x78, 0x29, 0x4e, 0xcf,
                            ]),
                            index: 1,
                        },
                        signature_script: vec![
                            0x47, // OP_DATA_71
                            0x30, 0x44, 0x02, 0x20, 0x03, 0x2d, 0x30, 0xdf, 0x5e, 0xe6, 0xf5, 0x7f, 0xa4, 0x6c, 0xdd, 0xb5, 0xeb,
                            0x8d, 0x0d, 0x9f, 0xe8, 0xde, 0x6b, 0x34, 0x2d, 0x27, 0x94, 0x2a, 0xe9, 0x0a, 0x32, 0x31, 0xe0, 0xba,
                            0x33, 0x3e, 0x02, 0x20, 0x3d, 0xee, 0xe8, 0x06, 0x0f, 0xdc, 0x70, 0x23, 0x0a, 0x7f, 0x5b, 0x4a, 0xd7,
                            0xd7, 0xbc, 0x3e, 0x62, 0x8c, 0xbe, 0x21, 0x9a, 0x88, 0x6b, 0x84, 0x26, 0x9e, 0xae, 0xb8, 0x1e, 0x26,
                            0xb4, 0xfe, 0x01, 0x41, // OP_DATA_65
                            0x04, 0xae, 0x31, 0xc3, 0x1b, 0xf9, 0x12, 0x78, 0xd9, 0x9b, 0x83, 0x77, 0xa3, 0x5b, 0xbc, 0xe5, 0xb2,
                            0x7d, 0x9f, 0xff, 0x15, 0x45, 0x68, 0x39, 0xe9, 0x19, 0x45, 0x3f, 0xc7, 0xb3, 0xf7, 0x21, 0xf0, 0xba,
                            0x40, 0x3f, 0xf9, 0x6c, 0x9d, 0xee, 0xb6, 0x80, 0xe5, 0xfd, 0x34, 0x1c, 0x0f, 0xc3, 0xa7, 0xb9, 0x0d,
                            0xa4, 0x63, 0x1e, 0xe3, 0x95, 0x60, 0x63, 0x9d, 0xb4, 0x62, 0xe9, 0xcb, 0x85, 0x0f, // 65-byte pubkey
                        ],
                        sequence: u64::MAX,
                        compute_commit: ComputeCommit::SigopCount(0.into()),
                    }],
                    vec![
                        TransactionOutput {
                            value: 0xf4240,
                            script_public_key: ScriptPublicKey::new(
                                0,
                                scriptvec!(
                                    0x76, // OP_DUP
                                    0xa9, // OP_HASH160
                                    0x14, // OP_DATA_20
                                    0xb0, 0xdc, 0xbf, 0x97, 0xea, 0xbf, 0x44, 0x04, 0xe3, 0x1d, 0x95, 0x24, 0x77, 0xce, 0x82, 0x2d,
                                    0xad, 0xbe, 0x7e, 0x10, 0x88, // OP_EQUALVERIFY
                                    0xac  // OP_CHECKSIG
                                ),
                            ),
                            covenant: None,
                        },
                        TransactionOutput {
                            value: 0x11d260c0,
                            script_public_key: ScriptPublicKey::new(
                                0,
                                scriptvec!(
                                    0x76, // OP_DUP
                                    0xa9, // OP_HASH160
                                    0x14, // OP_DATA_20
                                    0x6b, 0x12, 0x81, 0xee, 0xc2, 0x5a, 0xb4, 0xe1, 0xe0, 0x79, 0x3f, 0xf4, 0xe0, 0x8a, 0xb1, 0xab,
                                    0xb3, 0x40, 0x9c, 0xd9, 0x88, // OP_EQUALVERIFY
                                    0xac  // OP_CHECKSIG
                                ),
                            ),
                            covenant: None,
                        },
                    ],
                    0,
                    SUBNETWORK_ID_NATIVE,
                    0,
                    vec![],
                ),
                Transaction::new(
                    0,
                    vec![TransactionInput {
                        previous_outpoint: TransactionOutpoint {
                            transaction_id: TransactionId::from_slice(&[
                                0x0b, 0x60, 0x72, 0xb3, 0x86, 0xd4, 0xa7, 0x73, 0x23, 0x52, 0x37, 0xf6, 0x4c, 0x11, 0x26, 0xac, 0x3b,
                                0x24, 0x0c, 0x84, 0xb9, 0x17, 0xa3, 0x90, 0x9b, 0xa1, 0xc4, 0x3d, 0xed, 0x5f, 0x51, 0xf4,
                            ]),
                            index: 0,
                        },
                        signature_script: vec![
                            0x49, // OP_DATA_73
                            0x30, 0x46, 0x02, 0x21, 0x00, 0xbb, 0x1a, 0xd2, 0x6d, 0xf9, 0x30, 0xa5, 0x1c, 0xce, 0x11, 0x0c, 0xf4,
                            0x4f, 0x7a, 0x48, 0xc3, 0xc5, 0x61, 0xfd, 0x97, 0x75, 0x00, 0xb1, 0xae, 0x5d, 0x6b, 0x6f, 0xd1, 0x3d,
                            0x0b, 0x3f, 0x4a, 0x02, 0x21, 0x00, 0xc5, 0xb4, 0x29, 0x51, 0xac, 0xed, 0xff, 0x14, 0xab, 0xba, 0x27,
                            0x36, 0xfd, 0x57, 0x4b, 0xdb, 0x46, 0x5f, 0x3e, 0x6f, 0x8d, 0xa1, 0x2e, 0x2c, 0x53, 0x03, 0x95, 0x4a,
                            0xca, 0x7f, 0x78, 0xf3, 0x01, // 73-byte signature
                            0x41, // OP_DATA_65
                            0x04, 0xa7, 0x13, 0x5b, 0xfe, 0x82, 0x4c, 0x97, 0xec, 0xc0, 0x1e, 0xc7, 0xd7, 0xe3, 0x36, 0x18, 0x5c,
                            0x81, 0xe2, 0xaa, 0x2c, 0x41, 0xab, 0x17, 0x54, 0x07, 0xc0, 0x94, 0x84, 0xce, 0x96, 0x94, 0xb4, 0x49,
                            0x53, 0xfc, 0xb7, 0x51, 0x20, 0x65, 0x64, 0xa9, 0xc2, 0x4d, 0xd0, 0x94, 0xd4, 0x2f, 0xdb, 0xfd, 0xd5,
                            0xaa, 0xd3, 0xe0, 0x63, 0xce, 0x6a, 0xf4, 0xcf, 0xaa, 0xea, 0x4e, 0xa1, 0x4f, 0xbb, // 65-byte pubkey
                        ],
                        sequence: u64::MAX,
                        compute_commit: ComputeCommit::SigopCount(0.into()),
                    }],
                    vec![TransactionOutput {
                        value: 0xf4240,
                        script_public_key: ScriptPublicKey::new(
                            0,
                            scriptvec!(
                                0x76, // OP_DUP
                                0xa9, // OP_HASH160
                                0x14, // OP_DATA_20
                                0x39, 0xaa, 0x3d, 0x56, 0x9e, 0x06, 0xa1, 0xd7, 0x92, 0x6d, 0xc4, 0xbe, 0x11, 0x93, 0xc9, 0x9b, 0xf2,
                                0xeb, 0x9e, 0xe0, 0x88, // OP_EQUALVERIFY
                                0xac  // OP_CHECKSIG
                            ),
                        ),
                        covenant: None,
                    }],
                    0,
                    SUBNETWORK_ID_NATIVE,
                    0,
                    vec![],
                ),
        ];

        let hash_merkle_root = calc_hash_merkle_root(txs.iter());
        let example_block = MutableBlock::new(
            Header::new_finalized(
                0,
                vec![vec![
                    Hash::from_slice(&[
                        0x16, 0x5e, 0x38, 0xe8, 0xb3, 0x91, 0x45, 0x95, 0xd9, 0xc6, 0x41, 0xf3, 0xb8, 0xee, 0xc2, 0xf3, 0x46, 0x11,
                        0x89, 0x6b, 0x82, 0x1a, 0x68, 0x3b, 0x7a, 0x4e, 0xde, 0xfe, 0x2c, 0x00, 0x00, 0x00,
                    ]),
                    Hash::from_slice(&[
                        0x4b, 0xb0, 0x75, 0x35, 0xdf, 0xd5, 0x8e, 0x0b, 0x3c, 0xd6, 0x4f, 0xd7, 0x15, 0x52, 0x80, 0x87, 0x2a, 0x04,
                        0x71, 0xbc, 0xf8, 0x30, 0x95, 0x52, 0x6a, 0xce, 0x0e, 0x38, 0xc6, 0x00, 0x00, 0x00,
                    ]),
                ]]
                .try_into()
                .unwrap(),
                hash_merkle_root,
                Default::default(),
                Default::default(),
                0x17305aa654a,
                0x207fffff,
                1,
                0,
                0.into(),
                9,
                Default::default(),
                0,
                Default::default(),
                0,
                Default::default(),
            ),
            txs,
        );

        body_processor.validate_body_in_isolation(&example_block.clone().to_immutable(), false).unwrap();

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs[1].version += 1;
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::BadMerkleRoot(_, _)));

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs[1].inputs[0].compute_commit = ComputeCommit::SigopCount(255.into());
        txs[1].inputs[1].compute_commit = ComputeCommit::SigopCount(255.into());
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::ExceedsComputeMassLimit(_, _)));

        let mut block = example_block.clone();
        block.transactions =
            vec![block.transactions[0].clone(), toccata_lane_tx(1, lane(1), body_processor.block_lane_limits.gas_per_lane + 1)];
        block.header.hash_merkle_root = calc_hash_merkle_root(block.transactions.iter());
        assert_match!(
            body_processor.validate_body_in_isolation(&block.to_immutable(), false),
            Err(RuleError::ExceedsGasPerLaneLimit(_, _, _))
        );

        let mut block = example_block.clone();
        block.transactions = std::iter::once(block.transactions[0].clone())
            .chain((1..=body_processor.block_lane_limits.lanes_per_block as u8 + 1).map(|i| toccata_lane_tx(i, lane(i), 0)))
            .collect();
        block.header.hash_merkle_root = calc_hash_merkle_root(block.transactions.iter());
        assert_match!(
            body_processor.validate_body_in_isolation(&block.to_immutable(), false),
            Err(RuleError::ExceedsLanesPerBlockLimit(_, _))
        );

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs.push(txs[1].clone());
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::DuplicateTransactions(_)));

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs[1].subnetwork_id = SUBNETWORK_ID_COINBASE;
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::MultipleCoinbases(_)));

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs[2].inputs[0].previous_outpoint = txs[1].inputs[0].previous_outpoint;
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::DoubleSpendInSameBlock(_)));

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs[0].subnetwork_id = SUBNETWORK_ID_NATIVE;
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::FirstTxNotCoinbase));

        let mut block = example_block.clone();
        let txs = &mut block.transactions;
        txs[1].inputs = vec![];
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(
            body_processor.validate_body_in_isolation(&block.to_immutable(), false),
            Err(RuleError::TxInIsolationValidationFailed(_, _))
        );

        let mut block = example_block;
        let txs = &mut block.transactions;
        txs[3].inputs[0].previous_outpoint = TransactionOutpoint { transaction_id: txs[2].id(), index: 0 };
        block.header.hash_merkle_root = calc_hash_merkle_root(txs.iter());
        assert_match!(body_processor.validate_body_in_isolation(&block.to_immutable(), false), Err(RuleError::ChainedTransaction(_)));

        consensus.shutdown(wait_handles);
    }

    #[tokio::test]
    async fn merkle_root_missing_parents_known_invalid_test() {
        let config = ConfigBuilder::new(MAINNET_PARAMS).skip_proof_of_work().build();
        let consensus = TestConsensus::new(&config);
        let wait_handles = consensus.init();

        let mut block = consensus.build_block_with_parents_and_transactions(1.into(), vec![config.genesis.hash], vec![]);
        block.transactions[0].version += 1;

        let BlockValidationFutures { block_task, virtual_state_task } =
            consensus.validate_and_insert_block(block.clone().to_immutable());

        assert_match!(block_task.await, Err(RuleError::BadMerkleRoot(_, _)));
        // Assert that both tasks return the same error
        assert_match!(virtual_state_task.await, Err(RuleError::BadMerkleRoot(_, _)));

        // BadMerkleRoot shouldn't mark the block as known invalid
        assert_match!(
            consensus.validate_and_insert_block(block.to_immutable()).virtual_state_task.await,
            Err(RuleError::BadMerkleRoot(_, _))
        );

        let mut block = consensus.build_block_with_parents_and_transactions(1.into(), vec![config.genesis.hash], vec![]);
        block.header.parents_by_level.set_direct_parents(vec![0.into()]);

        assert_match!(
            consensus.validate_and_insert_block(block.clone().to_immutable()).virtual_state_task.await,
            Err(RuleError::MissingParents(_))
        );

        // MissingParents shouldn't mark the block as known invalid
        assert_match!(
            consensus.validate_and_insert_block(block.to_immutable()).virtual_state_task.await,
            Err(RuleError::MissingParents(_))
        );

        consensus.shutdown(wait_handles);
    }
}
