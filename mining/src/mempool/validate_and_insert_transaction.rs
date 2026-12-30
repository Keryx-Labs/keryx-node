use std::sync::atomic::Ordering;

use crate::mempool::{
    Mempool,
    model::frontier::feerate_key::FeerateTransactionKey,
    errors::{RuleError, RuleResult},
    model::{
        pool::Pool,
        tx::{MempoolTransaction, TransactionPostValidation, TransactionPreValidation, TxRemovalReason},
    },
    tx::{Orphan, Priority, RbfPolicy},
};
use keryx_consensus_core::{
    api::ConsensusApi,
    collateral::{opening_body_piece, private_cohort_seed, trace_seed, verify_opening_signature, verify_responder_signature},
    constants::UNACCEPTED_DAA_SCORE,
    tx::{MutableTransaction, Transaction, TransactionId, TransactionOutpoint, UtxoEntry},
};
use keryx_core::{debug, info};
use keryx_consensus_core::collateral::KeyReleaseUse;
use keryx_inference::{AiChallengePayload, AiKeyRelease, AiRequestPart, AiRequestPayload, AiResponsePayload, PrivateRequestEnvelope, part_hash};
use keryx_verifiable_inference::opening::{SignedPayload, attn_path, seed_block};
use rand::{Rng, seq::SliceRandom};
use std::sync::Arc;

/// Number of awaited openings with the nearest deadlines a template lead is drawn from.
const LEADING_OPENING_SPREAD: usize = 16;

/// Margin below which the nearest opening deadline leads a template without a draw.
const LEADING_OPENING_DUE_DAA: u64 = 100;

/// Awaited responses lead a template with at most the block mass over this divisor.
const LEADING_RESPONSE_MASS_DIVISOR: u64 = 2;

impl Mempool {
    pub(crate) fn pre_validate_and_populate_transaction(
        &self,
        consensus: &dyn ConsensusApi,
        mut transaction: MutableTransaction,
        rbf_policy: RbfPolicy,
    ) -> RuleResult<TransactionPreValidation> {
        let transaction_id = transaction.id();
        if transaction.tx.is_coinbase() {
            return Err(RuleError::RejectCoinbase(transaction_id));
        }
        self.validate_transaction_unacceptance(transaction_id)?;
        self.validate_transaction_not_duplicate(transaction_id)?;
        self.validate_ai_transaction_not_duplicate(&transaction)?;
        // Populate non-contextual masses up front, they will be used in multiple places throughout validation and insertion.
        transaction.calculated_non_contextual_masses = Some(consensus.calculate_transaction_non_contextual_masses(&transaction.tx)?);
        let virtual_daa_score = consensus.get_virtual_daa_score();
        self.validate_transaction_limits_in_isolation(&transaction, virtual_daa_score)?;
        self.validate_transaction_std_in_isolation(&transaction, virtual_daa_score)?;
        self.validate_ai_response_body(consensus, &transaction)?;
        self.validate_ai_response_awaited(consensus, &transaction)?;
        self.validate_ai_opening(consensus, &transaction)?;
        self.validate_ai_request_part(consensus, &transaction)?;
        self.validate_private_request_coverage(consensus, &transaction)?;
        let feerate_threshold = self.get_replace_by_fee_constraint(&transaction, rbf_policy, virtual_daa_score)?;
        self.populate_mempool_entries(&mut transaction)?;
        Ok(TransactionPreValidation { transaction, feerate_threshold })
    }

    pub(crate) fn post_validate_and_insert_transaction(
        &mut self,
        consensus: &dyn ConsensusApi,
        validation_result: RuleResult<()>,
        transaction: MutableTransaction,
        priority: Priority,
        orphan: Orphan,
        rbf_policy: RbfPolicy,
    ) -> RuleResult<TransactionPostValidation> {
        let transaction_id = transaction.id();

        // Check if the transaction was accepted or already added to the mempool.
        // The case may arise since the execution of the manager public functions is no
        // longer atomic and different code paths may accept or insert the same transaction
        // concurrently.
        self.validate_transaction_unacceptance(transaction_id)?;
        self.validate_transaction_not_duplicate(transaction_id)?;

        match validation_result {
            Ok(_) => {}
            Err(RuleError::RejectMissingOutpoint) => {
                if orphan == Orphan::Forbidden {
                    return Err(RuleError::RejectDisallowedOrphan(transaction_id));
                }
                self.validate_replace_by_fee_policy_constraints(&transaction, rbf_policy)?;
                let virtual_daa_score = consensus.get_virtual_daa_score();
                self.orphan_pool.try_add_orphan(virtual_daa_score, transaction, priority)?;
                return Ok(TransactionPostValidation::default());
            }
            Err(err) => {
                return Err(err);
            }
        }

        let virtual_daa_score = consensus.get_virtual_daa_score();

        // Perform mempool in-context validations prior to possible RBF replacements
        self.validate_transaction_limits_in_context(&transaction, virtual_daa_score)?;
        self.validate_transaction_std_in_context(&transaction, priority, virtual_daa_score)?;

        if transaction.tx.is_ai_opening() {
            if let Some(key) = self.awaited_opening_holding_key(consensus, &transaction.tx) {
                return Err(RuleError::RejectDuplicateAiOpening(hex::encode(key.0)));
            }
            if let Some(stale) = ai_opening_key(&transaction.tx.payload).and_then(|key| self.ai_opening_index.get(&key).copied()) {
                self.remove_transaction(&stale, true, TxRemovalReason::Muted, "")?;
            }
        }

        match self.held_release(consensus, &transaction.tx) {
            Some((stale, true)) => {
                self.remove_transaction(&stale, true, TxRemovalReason::Muted, "")?;
            }
            Some(_) => return Err(RuleError::RejectAiRequestPartNotAwaited(transaction_id)),
            None => {}
        }

        // Check double spends and try to remove them if the RBF policy requires it
        let removed_transaction = self.execute_replace_by_fee(&transaction, rbf_policy, virtual_daa_score)?;

        //
        // Note: there exists a case below where `limit_transaction_count` returns an error signaling that
        //       this tx should be rejected due to mempool size limits (rather than evicting others). However,
        //       if this tx happened to be an RBF tx, it might have already caused an eviction in the line
        //       above. We choose to ignore this rare case for now, as it essentially means that even the increased
        //       feerate of the replacement tx is very low relative to the mempool overall.
        //

        // Before adding the transaction, check if there is room in the pool
        let transaction_size = transaction.mempool_estimated_bytes();
        let awaited = self.ai_tx_awaited(consensus, &transaction.tx);
        if self.transaction_pool.len() >= self.config.maximum_transaction_count
            || self.transaction_pool.get_estimated_size() + transaction_size > self.config.mempool_size_limit
        {
            if self.awaited_ai_cache.as_ref().is_none_or(|(at, _)| *at != virtual_daa_score) {
                self.awaited_ai_cache = Some((virtual_daa_score, self.awaited_ai_ids(consensus)));
            }
        }
        let cache = &self.awaited_ai_cache;
        let is_awaited = |mtx: &MempoolTransaction| cache.as_ref().is_some_and(|(_, ids)| ids.contains(&mtx.id()));
        let txs_to_remove =
            self.transaction_pool.limit_transaction_count(&transaction, transaction_size, awaited, is_awaited, virtual_daa_score)?;
        if !txs_to_remove.is_empty() {
            let transaction_pool_len_before = self.transaction_pool.len();
            for x in txs_to_remove.iter() {
                self.remove_transaction(x, true, TxRemovalReason::MakingRoom, format!(" for {}", transaction_id).as_str())?;
                // self.transaction_pool.limit_transaction_count(&transaction) returns the
                // smallest prefix of `ready_transactions` (sorted by ascending fee-rate)
                // that makes enough room for `transaction`, but since each call to `self.remove_transaction`
                // also removes all transactions dependant on `x` we might already have sufficient space, so
                // we constantly check the break condition.
                //
                // Note that self.transaction_pool.len() < self.config.maximum_transaction_count means we have
                // at least one available slot in terms of the count limit
                if self.transaction_pool.len() < self.config.maximum_transaction_count
                    && self.transaction_pool.get_estimated_size().saturating_add(transaction_size) <= self.config.mempool_size_limit
                {
                    break;
                }
            }
            self.counters
                .tx_evicted_counts
                .fetch_add(transaction_pool_len_before.saturating_sub(self.transaction_pool.len()) as u64, Ordering::Relaxed);
        }

        #[allow(
            clippy::arithmetic_side_effects,
            reason = "The assertion intentionally checks both invariants: overflow checks make an unrepresentable sum panic before the comparison, while a representable sum must not exceed the mempool size limit."
        )]
        {
            assert!(
                self.transaction_pool.len() < self.config.maximum_transaction_count
                    && self.transaction_pool.get_estimated_size() + transaction_size <= self.config.mempool_size_limit,
                "Transactions in mempool: {}, max: {}, mempool bytes size: {}, max: {}",
                self.transaction_pool.len().saturating_add(1),
                self.config.maximum_transaction_count,
                self.transaction_pool.get_estimated_size().saturating_add(transaction_size),
                self.config.mempool_size_limit,
            );
        }

        // Add the transaction to the mempool as a MempoolTransaction and return a clone of the embedded Arc<Transaction>
        let accepted_transaction =
            self.transaction_pool.add_transaction(transaction, virtual_daa_score, priority, transaction_size)?.mtx.tx.clone();
        if awaited && let Some((_, ids)) = self.awaited_ai_cache.as_mut().filter(|(at, _)| *at == virtual_daa_score) {
            ids.insert(accepted_transaction.id());
        }

        self.remember_split_request(&accepted_transaction, virtual_daa_score);
        if accepted_transaction.is_ai_request_part() {
            self.ai_request_parts.insert(accepted_transaction.id());
        }
        // Private-inference requests: remember the named responders while the request is here.
        if accepted_transaction.is_ai_request()
            && let Some(req) = AiRequestPayload::deserialize(&accepted_transaction.payload)
            && let Ok(envelope) = PrivateRequestEnvelope::parse(&req.prompt)
        {
            self.ai_private_request_index.insert(accepted_transaction.id().as_bytes(), envelope.recipient_keys().copied().collect());
        }
        // Register in dedup indexes so no duplicate AI txs for the same hash get in.
        if accepted_transaction.is_ai_response()
            && let Some(resp) = AiResponsePayload::deserialize(&accepted_transaction.payload)
        {
            let responder = resp.responder.as_ref().map(|r| r.escrow_pubkey);
            self.ai_response_index.entry(resp.request_hash).or_default().push((responder, accepted_transaction.id()));
        }
        if accepted_transaction.is_ai_challenge()
            && let Some(response_hash) = ai_challenge_response_hash(&accepted_transaction.payload)
        {
            self.ai_challenge_index.insert(response_hash, accepted_transaction.id());
        }
        if accepted_transaction.is_ai_opening()
            && let Some(key) = ai_opening_key(&accepted_transaction.payload)
        {
            self.ai_opening_index.insert(key, accepted_transaction.id());
        }

        Ok(TransactionPostValidation { removed: removed_transaction, accepted: Some(accepted_transaction) })
    }

    /// Validates that the transaction wasn't already accepted into the DAG
    fn validate_transaction_unacceptance(&self, transaction_id: TransactionId) -> RuleResult<()> {
        // Reject if the transaction is registered as an accepted transaction
        match self.accepted_transactions.has(&transaction_id) {
            true => Err(RuleError::RejectAlreadyAccepted(transaction_id)),
            false => Ok(()),
        }
    }

    fn validate_transaction_not_duplicate(&self, transaction_id: TransactionId) -> RuleResult<()> {
        if self.transaction_pool.has(&transaction_id) {
            return Err(RuleError::RejectDuplicate(transaction_id));
        }

        Ok(())
    }

    fn validate_ai_transaction_not_duplicate(&self, transaction: &MutableTransaction) -> RuleResult<()> {
        // One AiResponse per (request, responder), with a per-request cap. A V2 responder
        // signature must verify.
        if transaction.tx.is_ai_response()
            && let Some(resp) = AiResponsePayload::deserialize(&transaction.tx.payload)
        {
            let responder = match resp.responder.as_ref() {
                Some(r) => {
                    if !verify_responder_signature(&r.escrow_pubkey, &r.signature, &resp.signed_bytes()) {
                        return Err(RuleError::RejectAiResponderSignature(hex::encode(resp.request_hash)));
                    }
                    Some(r.escrow_pubkey)
                }
                None => None,
            };
            if let Some(entries) = self.ai_response_index.get(&resp.request_hash) {
                if entries.iter().any(|(key, _)| *key == responder) {
                    return Err(RuleError::RejectDuplicateAiResponse(hex::encode(resp.request_hash)));
                }
                if entries.len() >= MAX_PENDING_AI_RESPONSES_PER_REQUEST {
                    return Err(RuleError::RejectAiResponsesSaturated(hex::encode(resp.request_hash)));
                }
            }
        }
        // One AiChallenge per response: reject if a challenge for the same response_hash is already pending.
        if transaction.tx.is_ai_challenge()
            && let Some(response_hash) = ai_challenge_response_hash(&transaction.tx.payload)
            && self.ai_challenge_index.contains_key(&response_hash)
        {
            return Err(RuleError::RejectDuplicateAiChallenge(hex::encode(response_hash)));
        }

        Ok(())
    }

    fn validate_transaction_std_in_isolation(&self, transaction: &MutableTransaction, virtual_daa_score: u64) -> RuleResult<()> {
        if !self.config.accept_non_standard {
            self.check_transaction_standard_in_isolation(transaction, virtual_daa_score)?;
        }
        Ok(())
    }

    /// Admission policy for inline response bodies (private inference): an AiResponse carrying
    /// one is accepted only from a responder its request was sealed to, while that request is
    /// pending here or in the service ledger, or one the ledger awaits. Policy only — a block
    /// that includes such a response is judged by consensus alone.
    fn validate_ai_response_body(&self, consensus: &dyn ConsensusApi, transaction: &MutableTransaction) -> RuleResult<()> {
        if !transaction.tx.is_ai_response() {
            return Ok(());
        }
        let Some(resp) = AiResponsePayload::deserialize(&transaction.tx.payload) else { return Ok(()) };
        if resp.private_body.is_none() {
            return Ok(());
        }
        let named = resp.responder.as_ref().is_some_and(|r| {
            self.ai_private_request_index
                .get(&resp.request_hash)
                .map(|keys| keys.contains(&r.escrow_pubkey))
                .or_else(|| consensus.private_request_recipients(&resp.request_hash).map(|keys| keys.contains(&r.escrow_pubkey)))
                .unwrap_or(false)
                || consensus.awaited_response_deadline(&resp.request_hash, &r.escrow_pubkey).is_some()
        });
        if !named {
            return Err(RuleError::RejectAiResponseBody(hex::encode(resp.request_hash)));
        }
        Ok(())
    }

    /// Admission policy for responses once the ledger rule is active: from a responder named by
    /// a request still pending here, answering a request a block just carried, or one the ledger
    /// still takes. Policy only.
    fn validate_ai_response_awaited(&self, consensus: &dyn ConsensusApi, transaction: &MutableTransaction) -> RuleResult<()> {
        if !transaction.tx.is_ai_response() {
            return Ok(());
        }
        let Some(resp) = AiResponsePayload::deserialize(&transaction.tx.payload) else { return Ok(()) };
        let escrow = resp.responder.as_ref().map(|r| r.escrow_pubkey);
        if consensus.ai_response_admission(&resp.request_hash, escrow.as_ref()) != Some(false) {
            return Ok(());
        }
        if consensus.ai_request_is_drawn(&resp.request_hash) {
            return Err(RuleError::RejectAiResponseNotAwaited(hex::encode(resp.request_hash)));
        }
        let named_here = escrow.is_some_and(|e| self.ai_private_request_index.get(&resp.request_hash).is_some_and(|keys| keys.contains(&e)));
        let just_mined = self.accepted_transactions.has(&TransactionId::from_bytes(resp.request_hash));
        if !named_here && !just_mined {
            return Err(RuleError::RejectAiResponseNotAwaited(hex::encode(resp.request_hash)));
        }
        Ok(())
    }

    /// Admission policy for openings: signed by the escrow key of a drawn response that still
    /// awaits its opening, naming, if any, the seed block of that draw, proving a piece the
    /// response still owes, and for an attention phase, built for the path the response awaits.
    /// Policy only.
    fn validate_ai_opening(&self, consensus: &dyn ConsensusApi, transaction: &MutableTransaction) -> RuleResult<()> {
        if !transaction.tx.is_ai_opening() {
            return Ok(());
        }
        if self.carried_openings.get(&transaction.id()).is_some_and(|&at| consensus.get_virtual_daa_score() < at + super::CARRIED_OPENING_HOLD_DAA) {
            return Err(RuleError::RejectAlreadyAccepted(transaction.id()));
        }
        let response_txid = ai_opening_response_txid(&transaction.tx.payload);
        let awaited = self.opening_awaited(consensus, &transaction.tx)
            && SignedPayload::split(&transaction.tx.payload).is_some_and(|s| verify_opening_signature(&s.escrow_pubkey, &s.signature, s.body));
        if !awaited {
            return Err(RuleError::RejectAiOpeningNotAwaited(hex::encode(response_txid.unwrap_or_default())));
        }
        if let Some(key) = self.awaited_opening_holding_key(consensus, &transaction.tx) {
            return Err(RuleError::RejectDuplicateAiOpening(hex::encode(key.0)));
        }
        Ok(())
    }

    /// Remembers the part hashes of `tx` when it is a request sent in parts.
    pub(crate) fn remember_split_request(&mut self, tx: &Transaction, daa_score: u64) {
        if tx.is_ai_request()
            && let Some(req) = AiRequestPayload::deserialize(&tx.payload)
            && PrivateRequestEnvelope::is_split(&req.prompt)
            && let Ok(PrivateRequestEnvelope { split: Some(split), .. }) = PrivateRequestEnvelope::parse(&req.prompt)
        {
            self.ai_split_requests.insert(tx.id().as_bytes(), (split.parts, daa_score));
        }
    }

    /// Admission policy for request parts: one the ledger still misses, or one of a request it
    /// does not hold yet that is pending here or was just carried by a block. Policy only.
    fn validate_ai_request_part(&self, consensus: &dyn ConsensusApi, transaction: &MutableTransaction) -> RuleResult<()> {
        if !transaction.tx.is_ai_request_part() {
            return Ok(());
        }
        let id = transaction.id();
        if self.carried_openings.get(&id).is_some_and(|&at| consensus.get_virtual_daa_score() < at + super::CARRIED_OPENING_HOLD_DAA) {
            return Err(RuleError::RejectAlreadyAccepted(id));
        }
        if !self.request_part_wanted(consensus, &transaction.tx) {
            return Err(RuleError::RejectAiRequestPartNotAwaited(id));
        }
        if self.held_release(consensus, &transaction.tx).is_some_and(|(_, replaceable)| !replaceable) {
            return Err(RuleError::RejectAiRequestPartNotAwaited(id));
        }
        Ok(())
    }

    fn request_part_wanted(&self, consensus: &dyn ConsensusApi, tx: &Transaction) -> bool {
        if AiKeyRelease::is_release(&tx.payload) {
            return consensus.key_release_use(&tx.payload).is_some();
        }
        let Some(part) = AiRequestPart::deserialize(&tx.payload) else { return false };
        let hash = part_hash(&part.data);
        consensus.prompt_part_awaited(&part.request_txid, part.index, &hash).unwrap_or_else(|| {
            self.ai_split_requests.get(&part.request_txid).is_some_and(|(parts, _)| parts.get(part.index as usize) == Some(&hash))
        })
    }

    /// The other release of the request and round of `tx` in the mempool, if any, and whether
    /// `tx` takes its place: it is awaited and the held one is not.
    fn held_release(&self, consensus: &dyn ConsensusApi, tx: &Transaction) -> Option<(TransactionId, bool)> {
        if !tx.is_ai_request_part() || !AiKeyRelease::is_release(&tx.payload) {
            return None;
        }
        let held = self
            .ai_request_parts
            .iter()
            .filter(|id| **id != tx.id())
            .filter_map(|id| self.transaction_pool.get(id))
            .find(|other| other.mtx.tx.payload.get(..33) == tx.payload.get(..33))?;
        Some((held.id(), self.ai_tx_awaited(consensus, tx) && !self.ai_tx_awaited(consensus, &held.mtx.tx)))
    }

    /// Request parts in the mempool that are of no use anymore.
    pub(crate) fn collect_stale_request_parts(&self, consensus: &dyn ConsensusApi) -> Vec<TransactionId> {
        self.ai_request_parts
            .iter()
            .filter(|id| self.transaction_pool.get(id).is_none_or(|tx| !self.request_part_wanted(consensus, &tx.mtx.tx)))
            .copied()
            .collect()
    }

    /// The request part to lead a template: the awaited key release due first, else a random part
    /// the ledger misses.
    fn leading_request_part(&self, consensus: &dyn ConsensusApi) -> Option<&MempoolTransaction> {
        let mut parts: Vec<&MempoolTransaction> = self.ai_request_parts.iter().filter_map(|id| self.transaction_pool.get(id)).collect();
        parts.shuffle(&mut rand::thread_rng());
        parts.sort_by_cached_key(|tx| {
            let payload = &tx.mtx.tx.payload;
            AiKeyRelease::is_release(payload)
                .then(|| consensus.get_awaited_key(&payload[..32].try_into().unwrap()))
                .flatten()
                .map_or(u64::MAX, |key| key.deadline_daa)
        });
        parts.into_iter().find(|tx| self.ai_tx_awaited(consensus, &tx.mtx.tx))
    }

    /// Request parts in the mempool the ledger awaits, the first `max` of them.
    pub(crate) fn awaited_request_parts(&self, consensus: &dyn ConsensusApi, max: usize) -> Vec<TransactionId> {
        let mut parts: Vec<&MempoolTransaction> = self.ai_request_parts.iter().filter_map(|id| self.transaction_pool.get(id)).collect();
        parts.sort_by_key(|tx| !AiKeyRelease::is_release(&tx.mtx.tx.payload));
        parts.into_iter().filter(|tx| self.ai_tx_awaited(consensus, &tx.mtx.tx)).map(|tx| tx.id()).take(max).collect()
    }

    /// Key of `tx` when an opening still awaited already holds it in the mempool.
    fn awaited_opening_holding_key(&self, consensus: &dyn ConsensusApi, tx: &Transaction) -> Option<OpeningKey> {
        let key = ai_opening_key(&tx.payload)?;
        let held = self.ai_opening_index.get(&key).filter(|id| **id != tx.id())?;
        let held = self.transaction_pool.get(held)?;
        self.opening_awaited(consensus, &held.mtx.tx).then_some(key)
    }

    /// Transactions to lead a template, with their total mass: awaited responses by deadline
    /// within a share of the block mass, ahead of them an awaited opening that fits beside the
    /// more urgent ones.
    pub(crate) fn leading_transactions(&self, consensus: &dyn ConsensusApi) -> (Vec<Arc<Transaction>>, u64) {
        let cofactors = self.config.mempool_mass_cofactors.after();
        let max_mass = cofactors.reference;
        let entries: Vec<(([u8; 32], [u8; 32]), TransactionId)> = self
            .ai_response_index
            .iter()
            .flat_map(|(request_hash, entries)| entries.iter().filter_map(move |(escrow, id)| Some(((*request_hash, (*escrow)?), *id))))
            .collect();
        let keys: Vec<([u8; 32], [u8; 32])> = entries.iter().map(|(k, _)| *k).collect();
        let mut due: Vec<(u64, TransactionId)> =
            consensus.awaited_response_deadlines(&keys).into_iter().zip(&entries).filter_map(|(d, (_, id))| Some((d?, *id))).collect();
        due.shuffle(&mut rand::thread_rng());
        due.sort_by_key(|(deadline, _)| *deadline);
        let mut responses: Vec<(u64, &MempoolTransaction, u64)> = Vec::new();
        let mut response_mass = 0;
        for (deadline, id) in due {
            let Some(tx) = self.transaction_pool.get(&id).filter(|tx| tx.mtx.tx.inputs.is_empty()) else { continue };
            let tx_mass = FeerateTransactionKey::from_tx(tx, &cofactors).mass;
            if response_mass + tx_mass <= max_mass / LEADING_RESPONSE_MASS_DIVISOR {
                response_mass += tx_mass;
                responses.push((deadline, tx, tx_mass));
            }
        }
        let fits = |opening_mass: u64, deadline: u64| {
            opening_mass + responses.iter().filter(|(d, _, _)| *d < deadline).map(|(_, _, m)| m).sum::<u64>() <= max_mass
        };
        let opening = self
            .leading_openings(consensus)
            .into_iter()
            .map(|(tx, deadline)| (tx, deadline, FeerateTransactionKey::from_tx(tx, &cofactors).mass))
            .find(|(_, deadline, m)| fits(*m, *deadline));
        let mut leads = Vec::new();
        let mut mass = 0;
        if let Some((tx, _, m)) = opening {
            leads.push(tx.mtx.tx.clone());
            mass += m;
        }
        for (_, tx, m) in responses {
            if mass + m <= max_mass {
                leads.push(tx.mtx.tx.clone());
                mass += m;
            }
        }
        if let Some(part) = self.leading_request_part(consensus) {
            let m = FeerateTransactionKey::from_tx(part, &cofactors).mass;
            if mass + m <= max_mass {
                leads.push(part.mtx.tx.clone());
                mass += m;
            }
        }
        (leads, mass)
    }

    /// Awaited openings to lead a template with their deadlines: first the one drawn among the
    /// openings about due (among the nearest deadlines when none is), then the others by deadline.
    fn leading_openings(&self, consensus: &dyn ConsensusApi) -> Vec<(&MempoolTransaction, u64)> {
        let now = consensus.get_virtual_daa_score();
        let mut due: Vec<(u64, TransactionId)> = self
            .ai_opening_index
            .values()
            .filter_map(|id| {
                let tx = self.transaction_pool.get(id).filter(|tx| tx.mtx.tx.inputs.is_empty() && self.opening_awaited(consensus, &tx.mtx.tx))?;
                let txid = ai_opening_response_txid(&tx.mtx.tx.payload)?;
                consensus.awaited_opening_deadline(&txid).filter(|&deadline| deadline >= now).map(|deadline| (deadline, *id))
            })
            .collect();
        due.sort_unstable();
        let soon = now + LEADING_OPENING_DUE_DAA;
        let urgent = due.iter().take_while(|(deadline, _)| *deadline <= soon).count();
        let spread = if urgent > 0 { urgent } else { due.len() }.min(LEADING_OPENING_SPREAD);
        if spread > 1 {
            let pick = rand::thread_rng().gen_range(0..spread);
            due[..=pick].rotate_right(1);
        }
        due.into_iter().filter_map(|(deadline, id)| self.transaction_pool.get(&id).map(|tx| (tx, deadline))).collect()
    }

    /// Whether `tx` is an opening, a response or a request part the consensus awaits.
    fn ai_tx_awaited(&self, consensus: &dyn ConsensusApi, tx: &Transaction) -> bool {
        if tx.is_ai_opening() {
            return self.opening_awaited(consensus, tx);
        }
        if tx.is_ai_request_part() {
            if AiKeyRelease::is_release(&tx.payload) {
                return consensus.key_release_use(&tx.payload) == Some(KeyReleaseUse::Awaited);
            }
            return AiRequestPart::deserialize(&tx.payload)
                .is_some_and(|p| consensus.prompt_part_awaited(&p.request_txid, p.index, &part_hash(&p.data)) == Some(true));
        }
        if !tx.is_ai_response() {
            return false;
        }
        AiResponsePayload::deserialize(&tx.payload)
            .and_then(|r| Some((r.request_hash, r.responder?.escrow_pubkey)))
            .is_some_and(|(rh, escrow)| consensus.awaited_response_deadline(&rh, &escrow).is_some())
    }

    /// Ids of the openings, responses and request parts in the mempool the consensus awaits.
    fn awaited_ai_ids(&self, consensus: &dyn ConsensusApi) -> std::collections::HashSet<TransactionId> {
        let mut ids: std::collections::HashSet<TransactionId> = self
            .ai_opening_index
            .values()
            .filter(|id| self.transaction_pool.get(id).is_some_and(|tx| self.opening_awaited(consensus, &tx.mtx.tx)))
            .copied()
            .collect();
        ids.extend(
            self.ai_request_parts
                .iter()
                .filter(|id| self.transaction_pool.get(id).is_some_and(|tx| self.ai_tx_awaited(consensus, &tx.mtx.tx)))
                .copied(),
        );
        let entries: Vec<(([u8; 32], [u8; 32]), TransactionId)> = self
            .ai_response_index
            .iter()
            .flat_map(|(request_hash, entries)| entries.iter().filter_map(move |(escrow, id)| Some(((*request_hash, (*escrow)?), *id))))
            .collect();
        let keys: Vec<([u8; 32], [u8; 32])> = entries.iter().map(|(k, _)| *k).collect();
        ids.extend(consensus.awaited_response_deadlines(&keys).into_iter().zip(&entries).filter_map(|(d, (_, id))| d.map(|_| *id)));
        ids
    }

    /// Openings in the mempool the consensus no longer awaits.
    pub(crate) fn collect_stale_openings(&self, consensus: &dyn ConsensusApi) -> Vec<TransactionId> {
        self.ai_opening_index
            .values()
            .filter(|id| self.transaction_pool.get(id).is_none_or(|tx| !self.opening_awaited(consensus, &tx.mtx.tx)))
            .copied()
            .collect()
    }

    /// Whether `tx` is an opening the consensus still awaits.
    fn opening_awaited(&self, consensus: &dyn ConsensusApi, tx: &Transaction) -> bool {
        let (Some(s), Some(txid)) = (SignedPayload::split(&tx.payload), ai_opening_response_txid(&tx.payload)) else { return false };
        consensus.awaited_opening_key(&txid) == Some(s.escrow_pubkey)
            && seed_block(s.body).is_none_or(|b| consensus.awaited_opening_seed(&txid) == Some(trace_seed(&keryx_hashes::Hash::from_bytes(b), &txid)))
            && attn_path(s.body).is_none_or(|p| consensus.awaited_attention_path(&txid) == Some(p))
            && consensus.awaited_opening_pieces(&txid).is_some_and(|m| m & opening_body_piece(s.body) != 0)
    }

    /// Admission policy for private requests: the envelope must cover the whole target cohort its
    /// tier would arm with now. Consensus tolerates members that join between sealing and arming; the
    /// mempool admits nothing short of full coverage, and nothing for an empty tier (it would
    /// burn its vault). Malformed requests are left to the consensus rules.
    fn validate_private_request_coverage(&self, consensus: &dyn ConsensusApi, transaction: &MutableTransaction) -> RuleResult<()> {
        if !transaction.tx.is_ai_request() {
            return Ok(());
        }
        let Some(req) = AiRequestPayload::deserialize(&transaction.tx.payload) else { return Ok(()) };
        let Some(first) = transaction.tx.inputs.first() else { return Ok(()) };
        let Some(cohort) = consensus.private_cohort_escrows(&req.model_id, &private_cohort_seed(&first.previous_outpoint)) else {
            return Ok(());
        };
        let Ok(envelope) = PrivateRequestEnvelope::parse(&req.prompt) else { return Ok(()) };
        if cohort.is_empty() {
            return Err(RuleError::RejectPrivateRequestEmptyCohort);
        }
        if envelope.keyless.is_some() {
            return Ok(());
        }
        let missing =
            cohort.iter().filter(|key| envelope.recipients.binary_search_by(|r| r.escrow_pubkey.cmp(key)).is_err()).count();
        if missing > 0 {
            return Err(RuleError::RejectPrivateRequestCoverage(missing, cohort.len()));
        }
        Ok(())
    }

    fn validate_transaction_std_in_context(
        &self,
        transaction: &MutableTransaction,
        priority: Priority,
        virtual_daa_score: u64,
    ) -> RuleResult<()> {
        if !self.config.accept_non_standard {
            self.check_transaction_standard_in_context(transaction, priority, virtual_daa_score)?;
        }
        Ok(())
    }

    /// Returns a list with all successfully unorphaned transactions after some
    /// transaction has been accepted.
    pub(crate) fn get_unorphaned_transactions_after_accepted_transaction(
        &mut self,
        transaction: &Transaction,
    ) -> Vec<MempoolTransaction> {
        let mut unorphaned_transactions = Vec::new();
        let transaction_id = transaction.id();
        let mut outpoint = TransactionOutpoint::new(transaction_id, 0);
        for (i, output) in transaction.outputs.iter().enumerate() {
            outpoint.index = i as u32;
            let mut orphan_id = None;
            if let Some(orphan) = self.orphan_pool.outpoint_orphan_mut(&outpoint) {
                for (i, input) in orphan.mtx.tx.inputs.iter().enumerate() {
                    if input.previous_outpoint == outpoint {
                        if orphan.mtx.entries[i].is_none() {
                            let entry = UtxoEntry::new(
                                output.value,
                                output.script_public_key.clone(),
                                UNACCEPTED_DAA_SCORE,
                                false,
                                output.covenant.map(|x| x.covenant_id),
                            );
                            orphan.mtx.entries[i] = Some(entry);
                            if orphan.mtx.is_verifiable() {
                                orphan_id = Some(orphan.id());
                            }
                        }
                        break;
                    }
                }
            } else {
                continue;
            }
            if let Some(orphan_id) = orphan_id {
                match self.unorphan_transaction(&orphan_id) {
                    Ok(unorphaned_tx) => {
                        unorphaned_transactions.push(unorphaned_tx);
                        debug!("Transaction {0} unorphaned", transaction_id);
                    }
                    Err(RuleError::RejectAlreadyAccepted(transaction_id)) => {
                        debug!("Ignoring already accepted transaction {}", transaction_id);
                    }
                    Err(err) => {
                        // In case of validation error, we log the problem and drop the
                        // erroneous transaction.
                        info!("Failed to unorphan transaction {0} due to rule error: {1}", orphan_id, err.to_string());
                    }
                }
            }
        }

        unorphaned_transactions
    }

    fn unorphan_transaction(&mut self, transaction_id: &TransactionId) -> RuleResult<MempoolTransaction> {
        // Rust rewrite:
        // - Instead of adding the validated transaction to mempool transaction pool,
        //   we return it.
        // - The function is relocated from OrphanPool into Mempool.
        // - The function no longer validates the transaction in mempool (signatures) nor in context.
        //   This job is delegated to a fn called later in the process (Manager::validate_and_insert_unorphaned_transactions).

        // Remove the transaction identified by transaction_id from the orphan pool.
        let mut transactions = self.orphan_pool.remove_orphan(transaction_id, false, TxRemovalReason::Unorphaned, "")?;

        // At this point, `transactions` contains exactly one transaction.
        // The one we just removed from the orphan pool.
        assert_eq!(transactions.len(), 1, "the list returned by remove_orphan is expected to contain exactly one transaction");
        let transaction = transactions.pop().unwrap();
        let rbf_policy = Self::get_orphan_transaction_rbf_policy(transaction.priority);

        self.validate_transaction_unacceptance(transaction.mtx.id())?;
        self.validate_replace_by_fee_policy_constraints(&transaction.mtx, rbf_policy)?;
        Ok(transaction)
    }

    /// Returns the RBF policy to apply to an orphan/unorphaned transaction by inferring it from the transaction priority.
    pub(crate) fn get_orphan_transaction_rbf_policy(priority: Priority) -> RbfPolicy {
        // The RBF policy applied to an orphaned transaction is not recorded in the orphan pool
        // but we can infer it from the priority:
        //
        //  - high means a submitted tx via RPC which forbids RBF
        //  - low means a tx arrived via P2P which allows RBF
        //
        // Note that the RPC submit transaction replacement case, implying a mandatory RBF, forbids orphans
        // so is excluded here.
        match priority {
            Priority::High => RbfPolicy::Forbidden,
            Priority::Low => RbfPolicy::Allowed,
        }
    }
}

/// Distinct pending AiResponses allowed per request — bounds mempool growth while leaving
/// room for every cohort responder.
const MAX_PENDING_AI_RESPONSES_PER_REQUEST: usize = 256;

fn ai_challenge_response_hash(payload: &[u8]) -> Option<[u8; 32]> {
    AiChallengePayload::deserialize(payload).map(|c| c.response_hash)
}

pub(crate) fn ai_opening_response_txid(payload: &[u8]) -> Option<[u8; 32]> {
    SignedPayload::split(payload)?.body.get(1..33)?.try_into().ok()
}

/// Response, proven piece, attention path and trace part bits of an opening.
pub(crate) type OpeningKey = ([u8; 32], u8, Vec<u64>, u8);

/// Key of an opening in the mempool: its response, the piece it proves, its attention path and,
/// for a stage-2 trace part, the parts it proves.
pub(crate) fn ai_opening_key(payload: &[u8]) -> Option<OpeningKey> {
    let body = SignedPayload::split(payload)?.body;
    use keryx_consensus_core::collateral::{chain_part_bits, sel_part_bits};
    let parts = chain_part_bits(body).or_else(|| sel_part_bits(body).map(|b| b << 5)).unwrap_or(0);
    Some((body.get(1..33)?.try_into().ok()?, opening_body_piece(body), attn_path(body).unwrap_or_default(), parts))
}
