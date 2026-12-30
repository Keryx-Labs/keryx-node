#![allow(clippy::arithmetic_side_effects)]
use super::coinbase_mock::CoinbaseManagerMock;
use keryx_consensus_core::{
    api::{
        ConsensusApi,
        args::{TransactionValidationArgs, TransactionValidationBatchArgs},
    },
    block::{BlockTemplate, MutableBlock, TemplateBuildMode, TemplateTransactionSelector, VirtualStateApproxId},
    coinbase::MinerData,
    constants::BLOCK_VERSION,
    errors::{
        block::RuleError,
        coinbase::CoinbaseResult,
        tx::{TxResult, TxRuleError},
    },
    header::{CompressedParents, Header},
    mass::{ContextualMasses, NonContextualMasses, transaction_estimated_serialized_size},
    merkle::calc_hash_merkle_root,
    tx::{MutableTransaction, Transaction, TransactionId, TransactionOutpoint, UtxoEntry},
    utxo::utxo_collection::UtxoCollection,
};
use keryx_core::time::unix_now;
use keryx_hashes::{Hash, ZERO_HASH};

use parking_lot::RwLock;
use std::{collections::HashMap, sync::Arc};

pub(crate) struct ConsensusMock {
    transactions: RwLock<HashMap<TransactionId, Arc<Transaction>>>,
    statuses: RwLock<HashMap<TransactionId, TxResult<()>>>,
    utxos: RwLock<UtxoCollection>,
    private_cohort: RwLock<Option<Vec<[u8; 32]>>>,
    awaited_openings: RwLock<HashMap<[u8; 32], [u8; 32]>>,
    awaited_seeds: RwLock<HashMap<[u8; 32], [u8; 32]>>,
    awaited_paths: RwLock<HashMap<[u8; 32], Vec<u64>>>,
    awaited_pieces: RwLock<HashMap<[u8; 32], u8>>,
    awaited_responses: RwLock<HashMap<([u8; 32], [u8; 32]), u64>>,
    drawn_requests: RwLock<std::collections::HashSet<[u8; 32]>>,
    /// Parts each request held by the ledger still misses.
    missing_parts: RwLock<HashMap<[u8; 32], Vec<u8>>>,
    /// Key release each keyless request awaits, without escrow keys while it is not drawn.
    awaited_keys: RwLock<HashMap<[u8; 32], keryx_consensus_core::collateral::AwaitedKey>>,
    opening_deadlines: RwLock<HashMap<[u8; 32], u64>>,
    private_recipients: RwLock<HashMap<[u8; 32], Vec<[u8; 32]>>>,
    response_rule: RwLock<bool>,
    unarmed_requests: RwLock<std::collections::HashSet<[u8; 32]>>,
    opening_key_queries: std::sync::atomic::AtomicUsize,
    virtual_daa: std::sync::atomic::AtomicU64,
}

impl ConsensusMock {
    pub(crate) fn new() -> Self {
        Self {
            transactions: RwLock::new(HashMap::default()),
            statuses: RwLock::new(HashMap::default()),
            utxos: RwLock::new(HashMap::default()),
            private_cohort: RwLock::new(None),
            awaited_openings: RwLock::new(HashMap::default()),
            awaited_seeds: RwLock::new(HashMap::default()),
            awaited_paths: RwLock::new(HashMap::default()),
            awaited_pieces: RwLock::new(HashMap::default()),
            awaited_responses: RwLock::new(HashMap::default()),
            drawn_requests: RwLock::new(std::collections::HashSet::default()),
            missing_parts: RwLock::new(HashMap::default()),
            awaited_keys: RwLock::new(HashMap::default()),
            opening_deadlines: RwLock::new(HashMap::default()),
            private_recipients: RwLock::new(HashMap::default()),
            response_rule: RwLock::new(false),
            unarmed_requests: RwLock::new(Default::default()),
            opening_key_queries: Default::default(),
            virtual_daa: Default::default(),
        }
    }

    pub(crate) fn set_virtual_daa_score(&self, daa: u64) {
        self.virtual_daa.store(daa, std::sync::atomic::Ordering::Relaxed);
    }

    /// Queries of the awaited opening keys so far.
    pub(crate) fn opening_key_queries(&self) -> usize {
        self.opening_key_queries.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn set_private_cohort(&self, cohort: Option<Vec<[u8; 32]>>) {
        *self.private_cohort.write() = cohort;
    }

    pub(crate) fn await_opening(&self, response_txid: [u8; 32], escrow_pubkey: [u8; 32]) {
        self.awaited_openings.write().insert(response_txid, escrow_pubkey);
    }

    pub(crate) fn set_missing_parts(&self, request_hash: [u8; 32], indexes: Vec<u8>) {
        self.missing_parts.write().insert(request_hash, indexes);
    }

    pub(crate) fn await_key(&self, request_hash: [u8; 32], round: u8, escrows: &[[u8; 32]]) {
        let escrows = escrows.iter().copied().map(Hash::from_bytes).collect();
        let key = keryx_consensus_core::collateral::AwaitedKey { round, escrows, deadline_daa: 700 };
        self.awaited_keys.write().insert(request_hash, key);
    }

    pub(crate) fn set_response_rule(&self, active: bool) {
        *self.response_rule.write() = active;
    }

    pub(crate) fn set_unarmed_request(&self, request_hash: [u8; 32]) {
        self.unarmed_requests.write().insert(request_hash);
    }

    pub(crate) fn set_private_recipients(&self, request_hash: [u8; 32], keys: Vec<[u8; 32]>) {
        self.private_recipients.write().insert(request_hash, keys);
    }

    pub(crate) fn set_opening_deadline(&self, response_txid: [u8; 32], deadline: u64) {
        self.opening_deadlines.write().insert(response_txid, deadline);
    }

    pub(crate) fn await_response(&self, request_hash: [u8; 32], escrow_pubkey: [u8; 32], deadline: u64) {
        self.awaited_responses.write().insert((request_hash, escrow_pubkey), deadline);
    }

    /// Puts `request_hash` in the ledger under the service draw rule.
    pub(crate) fn set_drawn_request(&self, request_hash: [u8; 32]) {
        self.drawn_requests.write().insert(request_hash);
    }

    pub(crate) fn clear_awaited_response(&self, request_hash: [u8; 32], escrow_pubkey: [u8; 32]) {
        self.awaited_responses.write().remove(&(request_hash, escrow_pubkey));
    }

    pub(crate) fn clear_awaited_opening(&self, response_txid: &[u8; 32]) {
        self.awaited_openings.write().remove(response_txid);
    }

    pub(crate) fn await_attention_path(&self, response_txid: [u8; 32], path: Vec<u64>) {
        self.awaited_paths.write().insert(response_txid, path);
    }

    /// Pieces a response still owes; every piece when unset.
    pub(crate) fn await_pieces(&self, response_txid: [u8; 32], pieces: u8) {
        self.awaited_pieces.write().insert(response_txid, pieces);
    }

    pub(crate) fn await_opening_seed(&self, response_txid: [u8; 32], seed: [u8; 32]) {
        self.awaited_seeds.write().insert(response_txid, seed);
    }

    pub(crate) fn set_status(&self, transaction_id: TransactionId, status: TxResult<()>) {
        self.statuses.write().insert(transaction_id, status);
    }

    pub(crate) fn add_transaction(&self, transaction: Transaction, block_daa_score: u64) {
        let transaction = MutableTransaction::from_tx(transaction);
        let mut transactions = self.transactions.write();
        let mut utxos = self.utxos.write();

        // Remove the spent UTXOs
        transaction.tx.inputs.iter().for_each(|x| {
            utxos.remove(&x.previous_outpoint);
        });
        // Create the new UTXOs
        transaction.tx.outputs.iter().enumerate().for_each(|(i, x)| {
            utxos.insert(
                TransactionOutpoint::new(transaction.id(), i as u32),
                UtxoEntry::new(
                    x.value,
                    x.script_public_key.clone(),
                    block_daa_score,
                    transaction.tx.is_coinbase(),
                    x.covenant.map(|y| y.covenant_id),
                ),
            );
        });
        // Register the transaction
        transactions.insert(transaction.id(), transaction.tx);
    }

    pub(crate) fn can_finance_transaction(&self, transaction: &MutableTransaction) -> bool {
        let utxos = self.utxos.read();
        for outpoint in transaction.missing_outpoints() {
            if !utxos.contains_key(&outpoint) {
                return false;
            }
        }
        true
    }
}

impl ConsensusApi for ConsensusMock {
    fn awaited_opening_key(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        self.opening_key_queries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.awaited_openings.read().get(response_txid).copied()
    }

    fn awaited_opening_seed(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        self.awaited_seeds.read().get(response_txid).copied()
    }

    fn ai_response_admission(&self, request_hash: &[u8; 32], escrow_pubkey: Option<&[u8; 32]>) -> Option<bool> {
        (*self.response_rule.read()).then(|| {
            escrow_pubkey.is_some_and(|e| {
                self.unarmed_requests.read().contains(request_hash) || self.awaited_responses.read().contains_key(&(*request_hash, *e))
            })
        })
    }

    fn private_request_recipients(&self, request_hash: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        self.private_recipients.read().get(request_hash).cloned()
    }

    fn prompt_part_awaited(&self, request_hash: &[u8; 32], index: u8, _part_hash: &[u8; 32]) -> Option<bool> {
        self.missing_parts.read().get(request_hash).map(|missing| missing.contains(&index))
    }

    fn key_release_use(&self, payload: &[u8]) -> Option<keryx_consensus_core::collateral::KeyReleaseUse> {
        use keryx_consensus_core::collateral::KeyReleaseUse;
        let (context, escrows) = keryx_inference::AiKeyRelease::peek(payload)?;
        let keys = self.awaited_keys.read();
        let key = keys.get(&context.request_txid).filter(|key| key.round == context.round)?;
        if key.escrows.is_empty() {
            return Some(KeyReleaseUse::Early);
        }
        key.escrows.iter().map(|e| e.as_bytes()).eq(escrows).then_some(KeyReleaseUse::Awaited)
    }

    fn get_awaited_key(&self, request_hash: &[u8; 32]) -> Option<keryx_consensus_core::collateral::AwaitedKey> {
        self.awaited_keys.read().get(request_hash).filter(|key| !key.escrows.is_empty()).cloned()
    }

    fn ai_request_is_drawn(&self, request_hash: &[u8; 32]) -> bool {
        self.drawn_requests.read().contains(request_hash)
    }

    fn awaited_response_deadline(&self, request_hash: &[u8; 32], escrow_pubkey: &[u8; 32]) -> Option<u64> {
        self.awaited_responses.read().get(&(*request_hash, *escrow_pubkey)).copied()
    }

    fn awaited_opening_deadline(&self, response_txid: &[u8; 32]) -> Option<u64> {
        self.awaited_openings.read().contains_key(response_txid).then(|| self.opening_deadlines.read().get(response_txid).copied().unwrap_or(0))
    }

    fn awaited_attention_path(&self, response_txid: &[u8; 32]) -> Option<Vec<u64>> {
        self.awaited_paths.read().get(response_txid).cloned()
    }

    fn awaited_opening_pieces(&self, response_txid: &[u8; 32]) -> Option<u8> {
        self.awaited_openings.read().contains_key(response_txid).then(|| self.awaited_pieces.read().get(response_txid).copied().unwrap_or(7))
    }

    fn private_cohort_escrows(
        &self,
        _model_id: &[u8; 32],
        seed: &keryx_consensus_core::collateral::PrivateCohortSeed,
    ) -> Option<Vec<[u8; 32]>> {
        let cohort: Vec<Hash> = self.private_cohort.read().clone()?.into_iter().map(Hash::from_bytes).collect();
        Some(keryx_consensus_core::collateral::private_target_cohort(seed, &cohort).into_iter().map(|k| k.as_bytes()).collect())
    }

    fn build_block_template(
        &self,
        miner_data: MinerData,
        mut tx_selector: Box<dyn TemplateTransactionSelector>,
        _build_mode: TemplateBuildMode,
    ) -> Result<BlockTemplate, RuleError> {
        let mut txs = tx_selector.select_transactions();
        let coinbase_manager = CoinbaseManagerMock::new();
        let coinbase = coinbase_manager.expected_coinbase_transaction(miner_data.clone());
        txs.insert(0, coinbase.tx);
        let now = unix_now();
        let hash_merkle_root = self.calc_transaction_hash_merkle_root(&txs);
        let header = Header::new_finalized(
            BLOCK_VERSION,
            CompressedParents::default(),
            hash_merkle_root,
            ZERO_HASH,
            ZERO_HASH,
            now,
            123456789u32,
            0,
            0,
            0.into(),
            0,
            ZERO_HASH,
            0,
            ZERO_HASH,
            0,
            Default::default(),
        );
        let mutable_block = MutableBlock::new(header, txs);

        Ok(BlockTemplate::new(mutable_block, miner_data, coinbase.has_red_reward, coinbase.red_reward_output_index, now, 0, ZERO_HASH, vec![]))
    }

    fn validate_mempool_transaction(&self, mutable_tx: &mut MutableTransaction, _: &TransactionValidationArgs) -> TxResult<()> {
        // If a predefined status was registered to simulate an error, return it right away
        if let Some(status) = self.statuses.read().get(&mutable_tx.id())
            && status.is_err()
        {
            return status.clone();
        }
        let utxos = self.utxos.read();
        let mut has_missing_outpoints = false;
        for i in 0..mutable_tx.tx.inputs.len() {
            // Keep existing entries
            if mutable_tx.entries[i].is_some() {
                continue;
            }
            // Try add missing entries
            if let Some(entry) = utxos.get(&mutable_tx.tx.inputs[i].previous_outpoint) {
                mutable_tx.entries[i] = Some(entry.clone());
            } else {
                has_missing_outpoints = true;
            }
        }
        if has_missing_outpoints {
            return Err(TxRuleError::MissingTxOutpoints);
        }
        // At this point we know all UTXO entries are populated, so we can safely calculate the fee
        let total_in: u64 = mutable_tx.entries.iter().map(|x| x.as_ref().unwrap().amount).sum();
        let total_out: u64 = mutable_tx.tx.outputs.iter().map(|x| x.value).sum();
        mutable_tx.tx.set_storage_mass(self.calculate_transaction_contextual_masses(mutable_tx).unwrap().storage_mass);

        if mutable_tx.calculated_fee.is_none() {
            let calculated_fee = total_in - total_out;
            mutable_tx.calculated_fee = Some(calculated_fee);
        }
        Ok(())
    }

    fn validate_mempool_transactions_in_parallel(
        &self,
        transactions: &mut [MutableTransaction],
        _: &TransactionValidationBatchArgs,
    ) -> Vec<TxResult<()>> {
        transactions.iter_mut().map(|x| self.validate_mempool_transaction(x, &Default::default())).collect()
    }

    fn populate_mempool_transactions_in_parallel(&self, transactions: &mut [MutableTransaction]) -> Vec<TxResult<()>> {
        transactions.iter_mut().map(|x| self.validate_mempool_transaction(x, &Default::default())).collect()
    }

    fn calculate_transaction_non_contextual_masses(&self, transaction: &Transaction) -> TxResult<NonContextualMasses> {
        let mass = if transaction.is_coinbase() { 0 } else { transaction_estimated_serialized_size(transaction) };
        Ok(NonContextualMasses::new(mass, mass))
    }

    fn calculate_transaction_contextual_masses(&self, _transaction: &MutableTransaction) -> Option<ContextualMasses> {
        Some(ContextualMasses::new(0))
    }

    fn get_virtual_daa_score(&self) -> u64 {
        self.virtual_daa.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn get_virtual_state_approx_id(&self) -> VirtualStateApproxId {
        VirtualStateApproxId::new(self.get_virtual_daa_score(), 0.into(), ZERO_HASH)
    }

    fn modify_coinbase_payload(&self, payload: Vec<u8>, miner_data: &MinerData) -> CoinbaseResult<Vec<u8>> {
        let coinbase_manager = CoinbaseManagerMock::new();
        Ok(coinbase_manager.modify_coinbase_payload(payload, miner_data))
    }

    fn calc_transaction_hash_merkle_root(&self, txs: &[Transaction]) -> Hash {
        calc_hash_merkle_root(txs.iter())
    }
}
