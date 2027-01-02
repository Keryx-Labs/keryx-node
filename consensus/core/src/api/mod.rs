use futures_util::future::BoxFuture;
use keryx_muhash::MuHash;
use std::sync::Arc;

use crate::{
    BlockHashSet, BlueWorkType, ChainPath,
    acceptance_data::{AcceptanceData, MergedBlockContext, MergesetBlockAcceptanceData},
    api::args::{TransactionValidationArgs, TransactionValidationBatchArgs},
    block::{Block, BlockTemplate, TemplateBuildMode, TemplateTransactionSelector, VirtualStateApproxId},
    blockstatus::BlockStatus,
    coinbase::MinerData,
    collateral::{AwaitedKey, KeyReleaseUse, ServiceProvidersSnapshot, ServiceStrikesSnapshot},
    daa_score_timestamp::DaaScoreTimestamp,
    errors::{
        block::{BlockProcessResult, RuleError},
        coinbase::CoinbaseResult,
        consensus::ConsensusResult,
        pruning::PruningImportResult,
        tx::TxResult,
    },
    header::Header,
    mass::{ContextualMasses, NonContextualMasses},
    pom::PomProof,
    pruning::{PruningPointProof, PruningPointTrustedData, PruningPointsList, PruningProofMetadata},
    trusted::{ExternalGhostdagData, TrustedBlock},
    tx::{
        MutableTransaction, Transaction, TransactionId, TransactionIndexType, TransactionOutpoint, TransactionQueryResult,
        TransactionType, UtxoEntry,
    },
};
use keryx_hashes::Hash;

pub use self::stats::{BlockCount, ConsensusStats};

pub mod args;
pub mod counters;
pub mod stats;

pub type BlockValidationFuture = BoxFuture<'static, BlockProcessResult<BlockStatus>>;

/// A struct returned by consensus for block validation processing calls
pub struct BlockValidationFutures {
    /// A future triggered when block processing is completed (header and body processing)
    pub block_task: BlockValidationFuture,

    /// A future triggered when DAG state which included this block has been processed by the virtual processor
    /// (exceptions are header-only blocks and trusted blocks which have the future completed before virtual
    /// processing along with the `block_task`)
    pub virtual_state_task: BlockValidationFuture,
}

/// A proof is attached to the first lane and every `SMT_PROOF_INTERVAL`-th lane
/// during IBD SMT export. The importer verifies these against `lanes_root`.
///
/// The end-to-end correctness of the import is already guaranteed by the final
/// `computed_root == lanes_root` check in `streaming_import`. Inline proofs
/// only exist so the receiver can abort a misbehaving peer mid-stream before
/// downloading everything, so a sparse stride is enough — one every ~1M lanes
/// bounds wasted bandwidth and eliminates per-lane `prove_lane` cost on the
/// sender
pub const SMT_PROOF_INTERVAL: usize = 1 << 20;

/// A lane to import during IBD SMT sync.
#[derive(Clone, Debug)]
pub struct ImportLane {
    pub lane_key: Hash,
    pub lane_tip: Hash,
    pub blue_score: u64,
    pub proof: Option<keryx_smt::proof::OwnedSmtProof>,
}

pub type ImportLaneBatchIterator<'a> = &'a mut (dyn Iterator<Item = Vec<ImportLane>> + Send);

/// SMT metadata for IBD sync, verified against the pruning point header.
///
/// Wire: `lanes_root || payload_and_ctx_digest || parent_seq_commit` (96 bytes).
/// `inactivity_shortcut_block` is derived by the receiver from chain headers; not transmitted.
#[derive(Clone, Copy, Debug)]
pub struct SmtExportMetadata {
    pub lanes_root: Hash,
    pub payload_and_ctx_digest: Hash,
    pub parent_seq_commit: Hash,
    pub active_lanes_count: u64,
}

#[derive(Clone, Debug)]
pub struct SeqCommitLaneEntry {
    pub tip: Hash,
    pub blue_score: u64,
}

/// Witness for verifying a single lane against the `seq_commit` of a canonical block.
///
/// Given the block's header (which carries `seq_commit` in `accepted_id_merkle_root`),
/// a client can reconstruct the lane's SMT leaf and verify the proof chain:
/// `smt_leaf → compute_root → lanes_root → activity_root → seq_state_root → seq_commit`.
///
/// `lane` is `None` when the lane is absent at this POV;
/// the SMT proof is then a non-inclusion proof.
///
/// `inactivity_shortcut` (KIP-21 activity_root level): the `accepted_id_merkle_root`
/// (= seq_commit) of the anchor block resolved per KIP-21. Folded into
/// `activity_root = H_activity_root(inactivity_shortcut, lanes_root)`.
#[derive(Clone, Debug)]
pub struct SeqCommitLaneProof {
    pub smt_proof: keryx_smt::proof::OwnedSmtProof,
    pub lane: Option<SeqCommitLaneEntry>,
    pub payload_and_ctx_digest: Hash,
    pub parent_seq_commit: Hash,
    pub inactivity_shortcut: Hash,
}

/// Abstracts the consensus external API
#[allow(unused_variables)]
pub trait ConsensusApi: Send + Sync {
    fn build_block_template(
        &self,
        miner_data: MinerData,
        tx_selector: Box<dyn TemplateTransactionSelector>,
        build_mode: TemplateBuildMode,
    ) -> Result<BlockTemplate, RuleError> {
        unimplemented!()
    }

    fn validate_and_insert_block(&self, block: Block) -> BlockValidationFutures {
        unimplemented!()
    }

    /// Like [`validate_and_insert_block`], but for blocks received during IBD: the PoM possession
    /// proof check is skipped (IBD does not carry proofs and legacy blocks have none persisted; the
    /// synced chain is trusted by accumulated work). Defaults to full validation so any implementor
    /// that does not override it stays safe.
    fn validate_and_insert_block_ibd(&self, block: Block) -> BlockValidationFutures {
        self.validate_and_insert_block(block)
    }

    fn validate_and_insert_trusted_block(&self, tb: TrustedBlock) -> BlockValidationFutures {
        unimplemented!()
    }

    /// Populates the mempool transaction with maximally found UTXO entry data and proceeds to full transaction
    /// validation if all are found. If validation is successful, also `transaction.calculated_fee` is expected to be populated.
    fn validate_mempool_transaction(&self, transaction: &mut MutableTransaction, args: &TransactionValidationArgs) -> TxResult<()> {
        unimplemented!()
    }

    /// Populates the mempool transactions with maximally found UTXO entry data and proceeds to full transactions
    /// validation if all are found. If validation is successful, also `transaction.calculated_fee` is expected to be populated.
    fn validate_mempool_transactions_in_parallel(
        &self,
        transactions: &mut [MutableTransaction],
        args: &TransactionValidationBatchArgs,
    ) -> Vec<TxResult<()>> {
        unimplemented!()
    }

    /// Populates the mempool transaction with maximally found UTXO entry data.
    fn populate_mempool_transaction(&self, transaction: &mut MutableTransaction) -> TxResult<()> {
        unimplemented!()
    }

    /// Populates the mempool transactions with maximally found UTXO entry data.
    fn populate_mempool_transactions_in_parallel(&self, transactions: &mut [MutableTransaction]) -> Vec<TxResult<()>> {
        unimplemented!()
    }

    fn calculate_transaction_non_contextual_masses(&self, transaction: &Transaction) -> TxResult<NonContextualMasses> {
        unimplemented!()
    }

    fn calculate_transaction_contextual_masses(&self, transaction: &MutableTransaction) -> Option<ContextualMasses> {
        unimplemented!()
    }

    /// Returns an aggregation of consensus stats. Designed to be a fast call.
    fn get_stats(&self) -> ConsensusStats {
        unimplemented!()
    }

    fn get_virtual_daa_score(&self) -> u64 {
        unimplemented!()
    }

    /// Every finality-flushed service-bond row (canonical commitment byte form) with event daa
    /// at or below `pruning_point`'s daa plus `handoff_daa` — what a fresh node downloads at IBD.
    fn get_service_state_rows(&self, pruning_point: Hash, handoff_daa: u64) -> ConsensusResult<Vec<Vec<u8>>> {
        unimplemented!()
    }

    /// Imports a verified service-state row set (canonical byte forms) into the service stores
    /// and rebuilds the derived RAM state. Rows MUST have been verified against a validated
    /// header's `service_state_hash` by the caller.
    fn import_service_state(&self, rows: Vec<Vec<u8>>) -> ConsensusResult<()> {
        unimplemented!()
    }

    /// The canonical service-ledger snapshot persisted at pruning sample `sample`, if held.
    fn get_service_ledger_snapshot(&self, sample: Hash) -> ConsensusResult<Option<Vec<u8>>> {
        unimplemented!()
    }

    /// Installs a verified ledger snapshot for `sample` (the imported pruning point): persists
    /// it and restarts the live ledger fold from it. Rows MUST have been imported first.
    fn import_service_ledger_snapshot(&self, sample: Hash, bytes: Vec<u8>) -> ConsensusResult<()> {
        unimplemented!()
    }

    /// The canonical production-index snapshot persisted at pruning sample `sample`, if held.
    fn get_production_index_snapshot(&self, sample: Hash) -> ConsensusResult<Option<Vec<u8>>> {
        unimplemented!()
    }

    /// Installs an imported production-index snapshot for `sample` (the imported pruning point):
    /// persists it and restores the ratio prefix index from it.
    fn import_production_index_snapshot(&self, sample: Hash, bytes: Vec<u8>) -> ConsensusResult<()> {
        unimplemented!()
    }

    fn get_service_strikes(&self) -> ServiceStrikesSnapshot {
        unimplemented!()
    }

    /// The service-eligible responders per tier at the current sink: identity and escrow key —
    /// the keys a private-inference request is sealed to. `window_daa` widens the eligibility
    /// window (bounded by `MAX_SERVICE_PROVIDERS_WINDOW_DAA`).
    fn get_service_providers(&self, window_daa: Option<u64>) -> ServiceProvidersSnapshot {
        let _ = window_daa;
        unimplemented!()
    }

    /// The escrow keys a private AiRequest for `model_id` seeded with `seed` must be sealed to at
    /// the current sink; `None` before the private-inference activation or for an unknown model.
    fn private_cohort_escrows(&self, model_id: &[u8; 32], seed: &crate::collateral::PrivateCohortSeed) -> Option<Vec<[u8; 32]>> {
        let _ = (model_id, seed);
        None
    }

    /// The named responders (escrow keys) of a pending private AiRequest; `None` when the
    /// request is unknown, expired or public.
    fn private_request_recipients(&self, request_hash: &[u8; 32]) -> Option<Vec<[u8; 32]>> {
        let _ = request_hash;
        None
    }

    /// Whether the ledger still takes an AiResponse to `request_hash` signed by `escrow_pubkey`:
    /// its request is pending and not armed yet, or armed and still awaiting that responder.
    /// `None` while the rule is not active.
    fn ai_response_admission(&self, request_hash: &[u8; 32], escrow_pubkey: Option<&[u8; 32]>) -> Option<bool> {
        let _ = (request_hash, escrow_pubkey);
        None
    }

    /// The escrow key expected to sign the opening of a drawn response; `None` when no opening
    /// is awaited for it.
    fn awaited_opening_key(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        let _ = response_txid;
        None
    }

    /// The draw seed of a response whose opening is awaited.
    fn awaited_opening_seed(&self, response_txid: &[u8; 32]) -> Option<[u8; 32]> {
        let _ = response_txid;
        None
    }

    /// Whether the ledger holds `request_hash` under the service draw rule.
    fn ai_request_is_drawn(&self, request_hash: &[u8; 32]) -> bool {
        let _ = request_hash;
        false
    }

    /// What the key release `payload` of a request part transaction is worth; `None` when it is
    /// not one the ledger may take.
    fn key_release_use(&self, payload: &[u8]) -> Option<KeyReleaseUse> {
        let _ = payload;
        None
    }

    /// The key release the request `request_hash` awaits, if any.
    fn get_awaited_key(&self, request_hash: &[u8; 32]) -> Option<AwaitedKey> {
        let _ = request_hash;
        None
    }

    /// Whether the ledger still misses the part `index` of `request_hash`, committed to as
    /// `part_hash`; `None` when it does not hold the request.
    fn prompt_part_awaited(&self, request_hash: &[u8; 32], index: u8, part_hash: &[u8; 32]) -> Option<bool> {
        let _ = (request_hash, index, part_hash);
        None
    }

    /// The key of a pending keyless request, as far as it was released.
    fn request_key(&self, request_hash: &[u8; 32]) -> Option<crate::collateral::RequestKeyInfo> {
        let _ = request_hash;
        None
    }

    /// The sealed prompt of a pending request sent in parts.
    fn request_prompt(&self, request_hash: &[u8; 32]) -> Option<crate::collateral::RequestPrompt> {
        let _ = request_hash;
        None
    }

    /// The window end of an armed audit still awaiting a response signed by `escrow_pubkey`.
    fn awaited_response_deadline(&self, request_hash: &[u8; 32], escrow_pubkey: &[u8; 32]) -> Option<u64> {
        let _ = (request_hash, escrow_pubkey);
        None
    }

    /// What each known request expects from the identity of `escrow_pubkey`. `None` while the rule is not active.
    fn awaited_requests(&self, escrow_pubkey: &[u8; 32], request_hashes: &[[u8; 32]]) -> Option<Vec<([u8; 32], crate::collateral::RequestAwait)>> {
        let _ = (escrow_pubkey, request_hashes);
        None
    }

    /// [`Self::awaited_response_deadline`] of each `(request_hash, escrow_pubkey)`.
    fn awaited_response_deadlines(&self, keys: &[([u8; 32], [u8; 32])]) -> Vec<Option<u64>> {
        keys.iter().map(|(rh, e)| self.awaited_response_deadline(rh, e)).collect()
    }

    /// The opening deadline of a response whose opening is awaited.
    fn awaited_opening_deadline(&self, response_txid: &[u8; 32]) -> Option<u64> {
        let _ = response_txid;
        None
    }

    /// The path of the attention phase a response awaits.
    fn awaited_attention_path(&self, response_txid: &[u8; 32]) -> Option<Vec<u64>> {
        let _ = response_txid;
        None
    }

    /// The awaited openings among `response_txids`, read at once.
    fn awaited_openings(&self, response_txids: &[[u8; 32]]) -> Vec<crate::collateral::AwaitedOpening> {
        let _ = response_txids;
        Vec::new()
    }

    /// KRX rate after chain block `hash` (the sink when `None`): the reference rate of its hour and
    /// the highest rate a request may have been priced at, `None` before H19.
    fn krx_rate(&self, hash: Option<Hash>) -> ConsensusResult<(Hash, u64, Option<(u64, u64)>)> {
        let _ = hash;
        Err(crate::errors::consensus::ConsensusError::General("the KRX rate is not available"))
    }

    /// Models published on the chain this consensus follows.
    fn published_models(&self) -> Option<&'static crate::model_schedule::ModelSchedule> {
        None
    }

    /// Reward grids published up to chain block `hash` (the sink when `None`), its hash and DAA score;
    /// `None` before Ignition.
    fn reward_grids(&self, hash: Option<Hash>) -> ConsensusResult<(Hash, u64, Option<crate::reward_grid::RewardGrids>)> {
        let _ = hash;
        Err(crate::errors::consensus::ConsensusError::General("the reward grids are not available"))
    }

    /// The finalized reward wins of `request_hashes`; a request without one is absent.
    fn inference_rewards(&self, request_hashes: &[[u8; 32]]) -> Vec<([u8; 32], crate::collateral::RewardEntry)> {
        let _ = request_hashes;
        Vec::new()
    }

    /// The tier reserve state after chain block `hash` (the sink when `None`): the block, its DAA
    /// score and its reserve, `None` before the reserve rule.
    fn tier_reserve(&self, hash: Option<Hash>) -> ConsensusResult<(Hash, u64, Option<crate::coinbase::TierReserve>)> {
        let _ = hash;
        Err(crate::errors::consensus::ConsensusError::General("tier reserve is not available"))
    }

    /// The pieces a drawn response still owes.
    fn awaited_opening_pieces(&self, response_txid: &[u8; 32]) -> Option<u8> {
        let _ = response_txid;
        None
    }

    fn get_virtual_bits(&self) -> u32 {
        unimplemented!()
    }

    fn get_virtual_past_median_time(&self) -> u64 {
        unimplemented!()
    }

    fn get_virtual_merge_depth_root(&self) -> Option<Hash> {
        unimplemented!()
    }

    /// Returns the `BlueWork` threshold at which blocks with lower or equal blue work are considered
    /// to be un-mergeable by current virtual state.
    /// (Note: in some rare cases when the node is unsynced the function might return zero as the threshold)
    fn get_virtual_merge_depth_blue_work_threshold(&self) -> BlueWorkType {
        unimplemented!()
    }

    fn get_sink(&self) -> Hash {
        unimplemented!()
    }

    fn get_sink_timestamp(&self) -> u64 {
        unimplemented!()
    }

    fn get_sink_blue_score(&self) -> u64 {
        unimplemented!()
    }

    fn get_sink_daa_score_timestamp(&self) -> DaaScoreTimestamp {
        unimplemented!()
    }

    fn get_merged_block_context(&self, hash: Hash) -> ConsensusResult<Option<MergedBlockContext>> {
        unimplemented!()
    }

    fn get_virtual_state_approx_id(&self) -> VirtualStateApproxId {
        unimplemented!()
    }

    /// retention period root refers to the earliest block from which the current node has full header & block data
    fn get_retention_period_root(&self) -> Hash {
        unimplemented!()
    }

    fn estimate_block_count(&self) -> BlockCount {
        unimplemented!()
    }

    /// Gets the virtual chain paths from `low` to the `sink` hash, or until `chain_path_added_limit` is reached
    ///
    /// Note:
    ///     1) `chain_path_added_limit` will populate removed fully, and then the added chain path, up to `chain_path_added_limit` amount of hashes.
    ///     1.1) use `None to impose no limit with optimized backward chain iteration, for better performance in cases where batching is not required.
    fn get_virtual_chain_from_block(&self, low: Hash, chain_path_added_limit: Option<usize>) -> ConsensusResult<ChainPath> {
        unimplemented!()
    }

    fn get_chain_block_samples(&self) -> Vec<DaaScoreTimestamp> {
        unimplemented!()
    }

    /// Returns the fully populated transaction with the given txid which was accepted at the provided accepting_block_daa_score.
    /// The argument `accepting_block_daa_score` is expected to be the DAA score of the accepting chain block of `txid`.
    /// Note: If the transaction vec is None, the function returns all accepted transactions.
    fn get_transactions_by_accepting_daa_score(
        &self,
        accepting_daa_score: u64,
        tx_ids: Option<Vec<TransactionId>>,
        tx_type: TransactionType,
    ) -> ConsensusResult<TransactionQueryResult> {
        unimplemented!()
    }

    fn get_transactions_by_block_acceptance_data(
        &self,
        accepting_block: Hash,
        block_acceptance_data: MergesetBlockAcceptanceData,
        tx_ids: Option<Vec<TransactionId>>,
        tx_type: TransactionType,
    ) -> ConsensusResult<TransactionQueryResult> {
        unimplemented!()
    }

    fn get_transactions_by_accepting_block(
        &self,
        accepting_block: Hash,
        tx_ids: Option<Vec<TransactionId>>,
        tx_type: TransactionType,
    ) -> ConsensusResult<TransactionQueryResult> {
        unimplemented!()
    }

    fn get_virtual_parents(&self) -> BlockHashSet {
        unimplemented!()
    }

    fn get_virtual_parents_len(&self) -> usize {
        unimplemented!()
    }

    fn get_virtual_utxos(
        &self,
        from_outpoint: Option<TransactionOutpoint>,
        chunk_size: usize,
        skip_first: bool,
    ) -> Vec<(TransactionOutpoint, UtxoEntry)> {
        unimplemented!()
    }

    /// Point-lookup of specific outpoints in the virtual UTXO set. Only live
    /// outpoints are returned; a missing outpoint is spent or never existed.
    fn get_utxos_by_outpoints(&self, outpoints: Vec<TransactionOutpoint>) -> Vec<(TransactionOutpoint, UtxoEntry)> {
        unimplemented!()
    }

    fn get_tips(&self) -> Vec<Hash> {
        unimplemented!()
    }

    fn get_tips_len(&self) -> usize {
        unimplemented!()
    }

    fn modify_coinbase_payload(&self, payload: Vec<u8>, miner_data: &MinerData) -> CoinbaseResult<Vec<u8>> {
        unimplemented!()
    }

    fn calc_transaction_hash_merkle_root(&self, txs: &[Transaction]) -> Hash {
        unimplemented!()
    }

    fn validate_pruning_proof(&self, proof: &PruningPointProof, proof_metadata: &PruningProofMetadata) -> PruningImportResult<()> {
        unimplemented!()
    }

    fn apply_pruning_proof(
        &self,
        proof: PruningPointProof,
        trusted_set: &[TrustedBlock],
        header_only_chain_segment: &[Arc<Header>],
    ) -> PruningImportResult<()> {
        unimplemented!()
    }

    fn import_pruning_points(&self, pruning_points: PruningPointsList) -> PruningImportResult<()> {
        unimplemented!()
    }

    fn append_imported_pruning_point_utxos(&self, utxoset_chunk: &[(TransactionOutpoint, UtxoEntry)], current_multiset: &mut MuHash) {
        unimplemented!()
    }

    fn import_pruning_point_utxo_set(&self, new_pruning_point: Hash, imported_utxo_multiset: MuHash) -> PruningImportResult<()> {
        unimplemented!()
    }

    /// Import SMT lane state at the pruning point. Builds the tree from lane
    /// preimages, verifies root matches `lanes_root`, and flushes to DB.
    ///
    /// The iterator yields lane chunks already sized by the wire-level chunker
    /// each element is up to `SMT_CHUNK_SIZE` lanes. The importer does not
    /// re-batch.
    ///
    /// `inactivity_shortcut_block` is resolved by the caller during metadata verification.
    fn import_pruning_point_smt(
        &self,
        _new_pruning_point: Hash,
        _metadata: SmtExportMetadata,
        _inactivity_shortcut_block: Hash,
        _lane_batches: ImportLaneBatchIterator<'_>,
    ) -> PruningImportResult<()> {
        unimplemented!()
    }

    /// Compute SMT metadata for the pruning point (for P2P streaming).
    fn get_pruning_point_smt_metadata(&self, _expected_pruning_point: Hash) -> ConsensusResult<SmtExportMetadata> {
        unimplemented!()
    }

    /// Resolve the `inactivity_shortcut_block` (the block hash anchoring the
    /// `activity_root` shortcut) from the POV of `pov_block`. Uses headers +
    /// reachability only; safe to call at the IBD PP boundary before the SMT
    /// is imported. Callers resolve to the seq_commit Hash themselves (the
    /// block-to-seq_commit fold is just a header read + activation check).
    fn inactivity_shortcut_block_for_pov(&self, _pov_block: Hash) -> ConsensusResult<Hash> {
        unimplemented!()
    }

    /// Open a live canonical-lane stream for the pruning point. The returned
    /// iterator yields every canonical lane once, holds its own owned
    /// pruning-lock guard internally so data stays pinned for its full
    /// lifetime, and can be moved across `spawn_blocking` boundaries.
    ///
    /// Every [`SMT_PROOF_INTERVAL`]-th lane carries an inline SMT proof so the
    /// receiver can abort a misbehaving peer mid-stream. Correctness is still
    /// anchored by the final `lanes_root == computed_root` check in the
    /// importer.
    fn open_pruning_point_smt_lane_stream(
        &self,
        _expected_pruning_point: Hash,
    ) -> ConsensusResult<Box<dyn Iterator<Item = ConsensusResult<ImportLane>> + Send + 'static>> {
        unimplemented!()
    }

    fn is_chain_ancestor_of(&self, low: Hash, high: Hash) -> ConsensusResult<bool> {
        unimplemented!()
    }

    fn get_hashes_between(&self, low: Hash, high: Hash, max_blocks: usize) -> ConsensusResult<(Vec<Hash>, Hash)> {
        unimplemented!()
    }

    fn get_header(&self, hash: Hash) -> ConsensusResult<Arc<Header>> {
        unimplemented!()
    }

    fn get_headers_selected_tip(&self) -> Hash {
        unimplemented!()
    }

    /// Returns the antipast of block `hash` from the POV of `context`, i.e. `antipast(hash) ∩ past(context)`.
    /// Since this might be an expensive operation for deep blocks, we allow the caller to specify a limit
    /// `max_traversal_allowed` on the maximum amount of blocks to traverse for obtaining the answer
    fn get_antipast_from_pov(&self, hash: Hash, context: Hash, max_traversal_allowed: Option<u64>) -> ConsensusResult<Vec<Hash>> {
        unimplemented!()
    }

    /// Returns the anticone of block `hash` from the POV of `virtual`
    fn get_anticone(&self, hash: Hash) -> ConsensusResult<Vec<Hash>> {
        unimplemented!()
    }

    fn get_pruning_point_proof(&self) -> Arc<PruningPointProof> {
        unimplemented!()
    }

    fn create_virtual_selected_chain_block_locator(&self, low: Option<Hash>, high: Option<Hash>) -> ConsensusResult<Vec<Hash>> {
        unimplemented!()
    }

    fn create_block_locator_from_pruning_point(&self, high: Hash, limit: usize) -> ConsensusResult<Vec<Hash>> {
        unimplemented!()
    }

    fn pruning_point_headers(&self) -> Vec<Arc<Header>> {
        unimplemented!()
    }

    fn get_pruning_point_anticone_and_trusted_data(&self) -> ConsensusResult<Arc<PruningPointTrustedData>> {
        unimplemented!()
    }

    fn get_block(&self, hash: Hash) -> ConsensusResult<Block> {
        unimplemented!()
    }

    /// Verifies `proof` against the stored header of `hash` and persists it when the proof store
    /// has none. Returns whether the proof was adopted (`false` when one is already present).
    /// Self-healing entry point for blocks persisted without their possession proof by the
    /// proof-skipping IBD path.
    fn adopt_pom_proof(&self, hash: Hash, proof: PomProof) -> ConsensusResult<bool> {
        unimplemented!()
    }

    fn get_block_transactions(&self, hash: Hash, indices: Option<Vec<TransactionIndexType>>) -> ConsensusResult<Vec<Transaction>> {
        unimplemented!()
    }

    fn get_block_body(&self, hash: Hash) -> ConsensusResult<Arc<Vec<Transaction>>> {
        unimplemented!()
    }

    fn get_block_even_if_header_only(&self, hash: Hash) -> ConsensusResult<Block> {
        unimplemented!()
    }

    fn get_ghostdag_data(&self, hash: Hash) -> ConsensusResult<ExternalGhostdagData> {
        unimplemented!()
    }

    fn get_block_children(&self, hash: Hash) -> Option<Vec<Hash>> {
        unimplemented!()
    }

    fn get_block_parents(&self, hash: Hash) -> Option<Arc<Vec<Hash>>> {
        unimplemented!()
    }

    fn get_block_status(&self, hash: Hash) -> Option<BlockStatus> {
        unimplemented!()
    }

    fn get_block_acceptance_data(&self, hash: Hash) -> ConsensusResult<Arc<AcceptanceData>> {
        unimplemented!()
    }

    /// Returns acceptance data for a set of blocks belonging to the selected parent chain.
    ///
    /// See `self::get_virtual_chain`
    fn get_blocks_acceptance_data(
        &self,
        hashes: &[Hash],
        merged_blocks_limit: Option<usize>,
    ) -> ConsensusResult<Vec<Arc<AcceptanceData>>> {
        unimplemented!()
    }

    fn is_chain_block(&self, hash: Hash) -> ConsensusResult<bool> {
        unimplemented!()
    }

    /// Returns a self-contained witness for verifying the lane `lane_key` against
    /// the `seq_commit` carried in `block_hash`'s header. The block must be a
    /// chain (selected-parent) block at or after the current pruning point;
    /// non-canonical blocks are rejected with [`ConsensusError::BlockNotInSelectedChain`],
    /// too-deep blocks with [`ConsensusError::BlockTooDeep`], and genesis with
    /// [`ConsensusError::BlockIsGenesis`].
    fn get_seq_commit_lane_proof(&self, block_hash: Hash, lane_key: Hash) -> ConsensusResult<SeqCommitLaneProof> {
        unimplemented!()
    }

    fn get_pruning_point_utxos(
        &self,
        expected_pruning_point: Hash,
        from_outpoint: Option<TransactionOutpoint>,
        chunk_size: usize,
        skip_first: bool,
    ) -> ConsensusResult<Vec<(TransactionOutpoint, UtxoEntry)>> {
        unimplemented!()
    }

    fn get_missing_block_body_hashes(&self, high: Hash) -> ConsensusResult<Vec<Hash>> {
        unimplemented!()
    }
    fn get_body_missing_anticone(&self) -> Vec<Hash> {
        unimplemented!()
    }
    fn clear_body_missing_anticone_set(&self) {
        unimplemented!()
    }

    fn pruning_point(&self) -> Hash {
        unimplemented!()
    }

    fn estimate_network_hashes_per_second(&self, start_hash: Option<Hash>, window_size: usize) -> ConsensusResult<u64> {
        unimplemented!()
    }

    fn validate_pruning_points(&self, syncer_virtual_selected_parent: Hash) -> ConsensusResult<()> {
        unimplemented!()
    }

    fn are_pruning_points_violating_finality(&self, pp_list: PruningPointsList) -> bool {
        unimplemented!()
    }

    fn creation_timestamp(&self) -> u64 {
        unimplemented!()
    }

    fn finality_point(&self) -> Hash {
        unimplemented!()
    }

    fn clear_pruning_utxo_set(&self) {
        unimplemented!()
    }

    fn clear_pruning_smt_stores(&self) {
        unimplemented!()
    }

    fn set_pruning_smt_stable_flag(&self, _val: bool) {
        unimplemented!()
    }

    fn is_pruning_smt_stable(&self) -> bool {
        unimplemented!()
    }

    fn set_pruning_utxoset_stable_flag(&self, val: bool) {
        unimplemented!()
    }

    fn is_pruning_utxoset_stable(&self) -> bool {
        unimplemented!()
    }

    fn is_pruning_point_anticone_fully_synced(&self) -> bool {
        unimplemented!()
    }

    fn is_consensus_in_transitional_ibd_state(&self) -> bool {
        unimplemented!()
    }

    fn intrusive_pruning_point_update(&self, new_pruning_point: Hash, syncer_sink: Hash) -> ConsensusResult<()> {
        unimplemented!()
    }

    /// Returns the n most recent pruning points (including the current pruning point)
    fn get_n_last_pruning_points(&self, n: usize) -> Vec<Hash> {
        unimplemented!()
    }
}

pub type DynConsensus = Arc<dyn ConsensusApi>;
