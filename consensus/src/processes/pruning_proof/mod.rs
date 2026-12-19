mod apply;
mod build;
mod validate;

use std::{
    collections::{
        VecDeque,
        hash_map::Entry::{self},
    },
    sync::{Arc, atomic::AtomicBool},
};

use itertools::Itertools;
use parking_lot::{Mutex, RwLock};
use rocksdb::WriteBatch;

use keryx_consensus_core::{
    BlockHashMap, BlockHashSet, BlockLevel, HashMapCustomHasher, KType,
    blockhash::{self, BlockHashExtensions},
    config::params::{ForkActivation, resolve_max_block_level},
    errors::{
        block::RuleError,
        consensus::{ConsensusError, ConsensusResult},
        pruning::{PruningImportError, PruningImportResult},
    },
    header::Header,
    pruning::{PruningPointProof, PruningPointTrustedData},
    trusted::{TrustedGhostdagData, TrustedHeader},
};
use keryx_core::info;
use keryx_database::prelude::StoreResultExt;
use keryx_hashes::Hash;
use keryx_pow::calc_block_level;
use thiserror::Error;

use crate::{
    consensus::{
        services::{DbDagTraversalManager, DbGhostdagManager, DbParentsManager, DbWindowManager},
        storage::ConsensusStorage,
    },
    model::{
        services::{reachability::MTReachabilityService, seq_commit_accessor::seq_commit_within_threshold},
        stores::{
            DB,
            depth::DbDepthStore,
            ghostdag::{DbGhostdagStore, GhostdagStoreReader},
            headers::{DbHeadersStore, HeaderStore, HeaderStoreReader},
            headers_selected_tip::DbHeadersSelectedTipStore,
            past_pruning_points::{DbPastPruningPointsStore, PastPruningPointsStore},
            pruning::{DbPruningStore, PruningStoreReader},
            pruning_meta::PruningMetaStores,
            pruning_samples::{DbPruningSamplesStore, PruningSamplesStore},
            reachability::DbReachabilityStore,
            relations::{DbRelationsStore, RelationsStoreReader},
            selected_chain::DbSelectedChainStore,
            tips::DbTipsStore,
            virtual_state::{VirtualStateStoreReader, VirtualStores},
        },
    },
    processes::window::WindowType,
};

use super::window::WindowManager;

/// Pruning proof manager internal errors
#[derive(Error, Debug)]
enum ProofInternalError {
    #[error("block at depth error: {0}")]
    BlockAtDepth(String),

    #[error("missing headers to build proof: {0}")]
    NotEnoughHeadersToBuildProof(String),
}

/// Pruning proof manager internal result
type ProofInternalResult<T> = std::result::Result<T, ProofInternalError>;

const IMPORT_SCORE_LIMIT: u64 = u64::MAX / 2;

fn validate_header_scores(header: &Header) -> Result<(), PruningImportError> {
    if header.blue_score >= IMPORT_SCORE_LIMIT {
        return Err(PruningImportError::BlueScoreTooLarge(header.hash, header.blue_score, IMPORT_SCORE_LIMIT));
    }
    if header.daa_score >= IMPORT_SCORE_LIMIT {
        return Err(PruningImportError::DaaScoreTooLarge(header.hash, header.daa_score, IMPORT_SCORE_LIMIT));
    }
    Ok(())
}

struct CachedPruningPointData<T: ?Sized> {
    pruning_point: Hash,
    data: Arc<T>,
}

impl<T> Clone for CachedPruningPointData<T> {
    fn clone(&self) -> Self {
        Self { pruning_point: self.pruning_point, data: self.data.clone() }
    }
}

pub struct PruningProofManager {
    db: Arc<DB>,

    headers_store: Arc<DbHeadersStore>,
    reachability_store: Arc<RwLock<DbReachabilityStore>>,
    reachability_relations_store: Arc<RwLock<DbRelationsStore>>,
    reachability_service: MTReachabilityService<DbReachabilityStore>,
    ghostdag_store: Arc<DbGhostdagStore>,
    relations_store: Arc<RwLock<DbRelationsStore>>,
    pruning_point_store: Arc<RwLock<DbPruningStore>>,
    past_pruning_points_store: Arc<DbPastPruningPointsStore>,
    virtual_stores: Arc<RwLock<VirtualStores>>,
    body_tips_store: Arc<RwLock<DbTipsStore>>,
    headers_selected_tip_store: Arc<RwLock<DbHeadersSelectedTipStore>>,
    depth_store: Arc<DbDepthStore>,
    selected_chain_store: Arc<RwLock<DbSelectedChainStore>>,
    pruning_samples_store: Arc<DbPruningSamplesStore>,
    _pruning_meta_stores: Arc<RwLock<PruningMetaStores>>,

    ghostdag_manager: DbGhostdagManager,
    traversal_manager: DbDagTraversalManager,
    window_manager: DbWindowManager,
    parents_manager: DbParentsManager,

    cached_proof: Mutex<Option<CachedPruningPointData<PruningPointProof>>>,
    cached_anticone: Mutex<Option<CachedPruningPointData<PruningPointTrustedData>>>,

    max_block_level: BlockLevel,
    genesis_hash: Hash,
    pruning_proof_m: u64,
    anticone_finalization_depth: u64,
    finality_depth: u64,
    ghostdag_k: KType,
    max_block_parents: u8,
    skip_proof_of_work: bool,
    // Post-PoM blocks carry no valid kHeavyHash PoW (PoM possession replaces it), so the proof's
    // per-level PoW check must skip them — mirror `pre_ghostdag_validation::check_pow_and_calc_block_level`.
    pom_activation: ForkActivation,
    // H3: from this score headers commit to `pom_final_state` and the PoW value / block level
    // are header-only derivable again — see `pom_aware_block_level`.
    pom_level_activation: ForkActivation,
    // v4: from this score the level-derivation anchor rises (see `resolve_max_block_level`).
    pom_maxlevel_v4_activation: ForkActivation,
    toccata_activation: ForkActivation,

    is_consensus_exiting: Arc<AtomicBool>,
}

impl PruningProofManager {
    fn check_header_direct_parents(&self, header: &Header) -> PruningImportResult<()> {
        let count = header.direct_parents().len();
        if count == 0 && header.hash != self.genesis_hash {
            return Err(PruningImportError::NonGenesisParentlessHeader(header.hash));
        }
        if count > self.max_block_parents as usize {
            return Err(RuleError::TooManyParents(count, self.max_block_parents as usize).into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        db: Arc<DB>,
        storage: &Arc<ConsensusStorage>,
        parents_manager: DbParentsManager,
        reachability_service: MTReachabilityService<DbReachabilityStore>,
        ghostdag_manager: DbGhostdagManager,
        traversal_manager: DbDagTraversalManager,
        window_manager: DbWindowManager,
        max_block_level: BlockLevel,
        genesis_hash: Hash,
        pruning_proof_m: u64,
        anticone_finalization_depth: u64,
        finality_depth: u64,
        ghostdag_k: KType,
        max_block_parents: u8,
        skip_proof_of_work: bool,
        pom_activation: ForkActivation,
        pom_level_activation: ForkActivation,
        pom_maxlevel_v4_activation: ForkActivation,
        toccata_activation: ForkActivation,
        is_consensus_exiting: Arc<AtomicBool>,
    ) -> Self {
        Self {
            db,
            headers_store: storage.headers_store.clone(),
            reachability_store: storage.reachability_store.clone(),
            reachability_relations_store: storage.reachability_relations_store.clone(),
            reachability_service,
            ghostdag_store: storage.ghostdag_store.clone(),
            relations_store: storage.relations_store.clone(),
            pruning_point_store: storage.pruning_point_store.clone(),
            _pruning_meta_stores: storage.pruning_meta_stores.clone(),
            past_pruning_points_store: storage.past_pruning_points_store.clone(),
            virtual_stores: storage.virtual_stores.clone(),
            body_tips_store: storage.body_tips_store.clone(),
            headers_selected_tip_store: storage.headers_selected_tip_store.clone(),
            selected_chain_store: storage.selected_chain_store.clone(),
            depth_store: storage.depth_store.clone(),
            pruning_samples_store: storage.pruning_samples_store.clone(),

            ghostdag_manager,
            traversal_manager,
            window_manager,
            parents_manager,

            cached_proof: Mutex::new(None),
            cached_anticone: Mutex::new(None),

            max_block_level,
            genesis_hash,
            pruning_proof_m,
            anticone_finalization_depth,
            finality_depth,
            ghostdag_k,
            max_block_parents,
            skip_proof_of_work,
            pom_activation,
            pom_level_activation,
            pom_maxlevel_v4_activation,
            toccata_activation,

            is_consensus_exiting,
        }
    }

    pub fn import_pruning_points(&self, pruning_points: &[Arc<Header>]) -> PruningImportResult<()> {
        let unique_count = pruning_points.iter().map(|h| h.hash).unique().count();
        if unique_count < pruning_points.len() {
            return Err(PruningImportError::DuplicatedPastPruningPoints(pruning_points.len() - unique_count));
        }
        for (i, header) in pruning_points.iter().enumerate() {
            self.past_pruning_points_store.set(i as u64, header.hash).unwrap();

            if i > 0 {
                let prev_blue_score = pruning_points[i - 1].blue_score;
                // This is a sufficient condition for running expected pruning point algo (v2)
                // over blocks B s.t. pruning point ∈ chain(B) w/o a risk of not converging
                if prev_blue_score >= header.blue_score {
                    return Err(PruningImportError::InconsistentPastPruningPoints(i - 1, i, prev_blue_score, header.blue_score));
                }
                // Store the i-1 pruning point as the last pruning sample from POV of the i'th pruning point.
                // If this data is inconsistent, then blocks above the pruning point will fail the expected
                // pruning point validation performed at are_pruning_points_in_valid_chain
                self.pruning_samples_store.insert(header.hash, pruning_points[i - 1].hash).unwrap();
            }

            if self.headers_store.has(header.hash).unwrap() {
                continue;
            }

            let block_level = pom_aware_block_level(header, self.max_block_level, self.pom_activation, self.pom_level_activation, self.pom_maxlevel_v4_activation);
            self.headers_store.insert(header.hash, header.clone(), block_level).unwrap();
        }

        let new_pruning_point = pruning_points.last().unwrap().hash;
        info!("Setting {new_pruning_point} as the staging pruning point");

        let mut pruning_point_write = self.pruning_point_store.write();
        let mut batch = WriteBatch::default();
        pruning_point_write.set_batch(&mut batch, new_pruning_point, (pruning_points.len() - 1) as u64).unwrap();
        pruning_point_write.set_retention_checkpoint(&mut batch, new_pruning_point).unwrap();
        pruning_point_write.set_retention_period_root(&mut batch, new_pruning_point).unwrap();
        self.db.write(batch).unwrap();
        drop(pruning_point_write);

        Ok(())
    }

    // Used in apply and validate
    fn estimate_proof_unique_size(&self, proof: &PruningPointProof) -> usize {
        let approx_history_size = proof[0][0].daa_score;
        let approx_unique_full_levels = f64::log2(approx_history_size as f64 / self.pruning_proof_m as f64).max(0f64) as usize;
        proof.iter().map(|l| l.len()).sum::<usize>().min((approx_unique_full_levels + 1) * self.pruning_proof_m as usize)
    }

    /// Returns the k + 1 chain blocks below this hash (inclusive). If data is missing
    /// the search is halted and a partial chain is returned.
    ///
    /// The returned hashes are guaranteed to have GHOSTDAG data
    pub(crate) fn get_ghostdag_chain_k_depth(&self, hash: Hash, ghostdag_k: KType) -> Vec<Hash> {
        let mut hashes = Vec::with_capacity(ghostdag_k as usize + 1);
        let mut current = hash;
        for _ in 0..=ghostdag_k {
            hashes.push(current);
            let Some(parent) = self.ghostdag_store.get_selected_parent(current).optional().unwrap() else {
                break;
            };
            if parent == self.genesis_hash || parent == blockhash::ORIGIN {
                break;
            }
            current = parent;
        }
        hashes
    }

    pub(crate) fn calculate_pruning_point_anticone_and_trusted_data(
        &self,
        pruning_point: Hash,
        virtual_parents: impl Iterator<Item = Hash>,
    ) -> PruningPointTrustedData {
        let anticone = self
            .traversal_manager
            .anticone(pruning_point, virtual_parents, None)
            .expect("no error is expected when max_traversal_allowed is None");
        let mut anticone = self.ghostdag_manager.sort_blocks(anticone);
        anticone.insert(0, pruning_point);

        let mut daa_window_blocks = BlockHashMap::new();
        let mut ghostdag_blocks = BlockHashMap::new();
        let mut header_only_chain_segment = Vec::new();
        let mut header_only_chain_segment_set = BlockHashSet::new();

        let ghostdag_k = self.ghostdag_k;

        // PRUNE SAFETY: called either via consensus under the prune guard or by the pruning processor (hence no pruning in parallel)

        for anticone_block in anticone.iter().copied() {
            let ghostdag = self.ghostdag_store.get_data(anticone_block).unwrap();
            let window = self.window_manager.block_window(&ghostdag, WindowType::DifficultyWindow).unwrap();
            let cover = self.window_manager.consecutive_cover_for_window(ghostdag, &window);

            for hash in cover {
                if let Entry::Vacant(e) = daa_window_blocks.entry(hash) {
                    e.insert(TrustedHeader {
                        header: self.headers_store.get_header(hash).unwrap(),
                        ghostdag: (&*self.ghostdag_store.get_data(hash).unwrap()).into(),
                    });
                }
            }

            let ghostdag_chain = self.get_ghostdag_chain_k_depth(anticone_block, ghostdag_k);
            for hash in ghostdag_chain {
                if let Entry::Vacant(e) = ghostdag_blocks.entry(hash) {
                    let ghostdag = self.ghostdag_store.get_data(hash).unwrap();
                    e.insert((&*ghostdag).into());

                    // We fill `ghostdag_blocks` only for keryxd-go legacy reasons, but the real set we
                    // send is `daa_window_blocks` which represents the full trusted sub-DAG in the antifuture
                    // of the pruning point which keryxd-rust nodes expect to get when synced with headers proof
                    //
                    // TODO(post-toccata): remove the redundant `ghostdag_blocks` field as part of cleaning up old P2P versions
                    if let Entry::Vacant(e) = daa_window_blocks.entry(hash) {
                        e.insert(TrustedHeader {
                            header: self.headers_store.get_header(hash).unwrap(),
                            ghostdag: (&*ghostdag).into(),
                        });
                    }
                }
            }
        }

        // We traverse the DAG in the past of the pruning point and its anticone in order to make sure
        // that the sub-DAG we share (which contains the union of DAA windows), is contiguous and includes
        // all blocks between the pruning point and the DAA window blocks. This is crucial for the syncee
        // to be able to build full reachability data of the sub-DAG and to actually validate that only the
        // claimed anticone is indeed the pp anticone and all the rest of the blocks are in the pp past.

        // We use the min blue-work in order to identify where the traversal can halt
        let min_blue_work = daa_window_blocks.values().map(|th| th.header.blue_work).min().expect("non empty");
        let mut queue = VecDeque::from_iter(anticone.iter().copied());
        let mut visited = BlockHashSet::from_iter(queue.iter().copied().chain(std::iter::once(blockhash::ORIGIN))); // Mark origin as visited to avoid processing it
        while let Some(current) = queue.pop_front() {
            if let Entry::Vacant(e) = daa_window_blocks.entry(current) {
                let header = self.headers_store.get_header(current).unwrap();
                if header.blue_work < min_blue_work {
                    continue;
                }
                let ghostdag = (&*self.ghostdag_store.get_data(current).unwrap()).into();
                e.insert(TrustedHeader { header, ghostdag });
            }

            // The relation store signifies precisely the node's contiguous Dag segment -
            // direct parents not included in it are not taken into account in the bfs traversal
            let known_parents = self.relations_store.read().get_parents(current).unwrap();
            for parent in known_parents.iter().copied() {
                if visited.insert(parent) {
                    queue.push_back(parent);
                }
            }
        }

        if self.toccata_activation.is_active(self.headers_store.get_daa_score(pruning_point).unwrap()) {
            let pruning_point_header = self.headers_store.get_header(pruning_point).unwrap();
            // Post-Toccata chain qualification enforces first parent = selected parent.
            let pruning_point_sp = pruning_point_header.direct_parents().first().copied().expect("never called for genesis");
            // Pruning point txs use this selected parent as seqcommit context, so the syncer must provide
            // the selected-parent chain segment that can be queried from that context.
            let context_blue_score = self.headers_store.get_blue_score(pruning_point_sp).unwrap();

            // We rely on the fact that finality depth is the interval between pruning points, so this chain segment
            // is always accessible and valid (this function is called before pruning above the prev pruning point)
            let threshold = self.finality_depth;

            for current in self.reachability_service.default_backward_chain_iterator(pruning_point) {
                if !daa_window_blocks.contains_key(&current) && header_only_chain_segment_set.insert(current) {
                    // No need for full ghostdag data here; syncees only need the header for seq-commitment access.
                    header_only_chain_segment.push(current);
                }

                let current_header = self.headers_store.get_compact_header_data(current).unwrap();
                // This cutoff also covers the inactivity-shortcut anchor.
                // Chain qualification gives pp.bs >= pp.sp.bs + 1, so a block failing the check
                // satisfies `current.bs + F <= pp.sp.bs <= pp.bs - 1`, i.e. `current.bs <= pp.bs - F - 1`.
                // pp.inactivity_shortcut is by definition the highest chain block with
                // `bs <= pp.bs - F - 1` (see `compute_inactivity_shortcut_block`), so its bs is at
                // least the break block's bs. The iteration walks the chain in decreasing bs and
                // pushes before checking, so pp.inactivity_shortcut is always included in the segment.
                if !seq_commit_within_threshold(context_blue_score, current_header.blue_score, threshold) {
                    break;
                }

                if !self.toccata_activation.is_active(current_header.daa_score) {
                    // We are not demanded to provide the chain segment for blocks below the Toccata activation
                    // See the chain-qualification check in the utxo validation code for details as well as
                    // code in SeqCommitAccessor
                    break;
                }
            }
        }

        PruningPointTrustedData {
            anticone,
            daa_window_blocks: daa_window_blocks.into_values().collect_vec(),
            header_only_chain_segment,
            ghostdag_blocks: ghostdag_blocks.into_iter().map(|(hash, ghostdag)| TrustedGhostdagData { hash, ghostdag }).collect_vec(),
        }
    }

    pub fn get_pruning_point_proof(&self) -> Arc<PruningPointProof> {
        let pp = self.pruning_point_store.read().pruning_point().unwrap();
        let mut cache_lock = self.cached_proof.lock();
        if let Some(cache) = cache_lock.clone()
            && cache.pruning_point == pp
        {
            return cache.data;
        }
        let proof = Arc::new(self.build_pruning_point_proof(pp));
        info!(
            "Built headers proof with overall {} headers ({} unique)",
            proof.iter().map(|l| l.len()).sum::<usize>(),
            proof.iter().flatten().unique_by(|h| h.hash).count()
        );
        cache_lock.replace(CachedPruningPointData { pruning_point: pp, data: proof.clone() });
        proof
    }

    pub fn get_pruning_point_anticone_and_trusted_data(&self) -> ConsensusResult<Arc<PruningPointTrustedData>> {
        let pp = self.pruning_point_store.read().pruning_point().unwrap();
        if pp == self.genesis_hash {
            return Err(ConsensusError::GeneralOwned(format!("local pruning point is genesis {}", pp)));
        }
        let mut cache_lock = self.cached_anticone.lock();
        if let Some(cache) = cache_lock.clone()
            && cache.pruning_point == pp
        {
            return Ok(cache.data);
        }

        let virtual_state = self.virtual_stores.read().state.get().unwrap();
        let pp_bs = self.headers_store.get_blue_score(pp).unwrap();

        // The anticone is considered final only if the pruning point is at sufficient depth from virtual
        if virtual_state.ghostdag_data.blue_score >= pp_bs + self.anticone_finalization_depth {
            let anticone = Arc::new(self.calculate_pruning_point_anticone_and_trusted_data(pp, virtual_state.parents.iter().copied()));
            cache_lock.replace(CachedPruningPointData { pruning_point: pp, data: anticone.clone() });
            Ok(anticone)
        } else {
            Err(ConsensusError::PruningPointInsufficientDepth)
        }
    }
}

trait GhostdagReaderExt
where
    Self: GhostdagStoreReader,
{
    /// Extension method to get the block at blue depth `depth` from `high` via this store reader. Used by build and validate.
    fn block_at_depth(&self, high: Hash, depth: u64) -> Result<Hash, ProofInternalError> {
        let high_gd = self
            .get_compact_data(high)
            .map_err(|err| ProofInternalError::BlockAtDepth(format!("high: {high}, depth: {depth}, {err}")))?;
        let mut current_gd = high_gd;
        let mut current = high;
        while current_gd.blue_score + depth >= high_gd.blue_score {
            if current_gd.selected_parent.is_origin() {
                break;
            }
            let prev = current;
            current = current_gd.selected_parent;
            current_gd = self.get_compact_data(current).map_err(|err| {
                ProofInternalError::BlockAtDepth(format!(
                    "high: {}, depth: {}, current: {}, high blue score: {}, current blue score: {}, {}",
                    high, depth, prev, high_gd.blue_score, current_gd.blue_score, err
                ))
            })?;
        }
        Ok(current)
    }
}

impl<T: GhostdagStoreReader> GhostdagReaderExt for T {}

/// Computes the block level to persist for a pruning-point-proof header, mirroring
/// `pre_ghostdag_validation::check_pow_and_calc_block_level`'s real-time behavior across the
/// three eras:
/// - pre-`pom_activation`: legacy kHeavyHash-derived level (`calc_block_level`);
/// - dead zone [`pom_activation`, `pom_level_activation`): headers carry no header-derivable
///   PoW value (PoM possession replaced kHeavyHash, and `pom_final_state` was not committed
///   yet), so the level is forced to 0;
/// - at/after `pom_level_activation` (H3): the header commits to the walk's final state, so
///   the level is derived from `pom_pow_value` again (`calc_pom_block_level_check_pow`).
///
/// This matters because `import_pruning_points` persists the result into the SAME shared
/// `headers_store` that real-time header processing populates. Before this helper existed, this
/// call site used the raw `calc_block_level(header, max_block_level)` with no PoM awareness,
/// which could disagree with the level the real-time path would have assigned to the same header
/// had it arrived through normal sync. Readers of `headers_store` (e.g. `parents_builder` and
/// `post_pow_validation::check_indirect_parents`) assume a single consistent level per block
/// regardless of which path stored it, so the two computations must agree.
fn pom_aware_block_level(
    header: &Header,
    max_block_level: BlockLevel,
    pom_activation: ForkActivation,
    pom_level_activation: ForkActivation,
    pom_maxlevel_v4_activation: ForkActivation,
) -> BlockLevel {
    if pom_level_activation.is_active(header.daa_score) {
        let anchor = resolve_max_block_level(pom_maxlevel_v4_activation, max_block_level, header.daa_score);
        keryx_pow::calc_pom_block_level_check_pow(header, anchor, max_block_level).0
    } else if pom_activation.is_active(header.daa_score) {
        0
    } else {
        calc_block_level(header, max_block_level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_with_daa_score(daa_score: u64) -> Header {
        // A single non-empty parent level avoids `calc_block_level`'s genesis shortcut
        // (`parents_by_level.is_empty()` => `max_block_level`), so the result is driven purely by
        // the (deterministic, nonce/timestamp-independent-of-pass/fail) PoW-derived level.
        let mut header = Header::from_precomputed_hash(Hash::from_bytes([1u8; 32]), vec![Hash::from_bytes([2u8; 32])]);
        header.daa_score = daa_score;
        header
    }

    #[test]
    fn pom_aware_block_level_forces_zero_once_active() {
        let header = header_with_daa_score(1_000);
        let raw = calc_block_level(&header, 225);

        // Before activation: behaves exactly like the raw, non-PoM-aware calculation.
        assert_eq!(pom_aware_block_level(&header, 225, ForkActivation::never(), ForkActivation::never(), ForkActivation::never()), raw);
        assert_eq!(pom_aware_block_level(&header, 225, ForkActivation::new(1_001), ForkActivation::never(), ForkActivation::never()), raw);

        // At and after activation: forced to 0 regardless of what the raw PoW-derived level is.
        assert_eq!(pom_aware_block_level(&header, 225, ForkActivation::new(1_000), ForkActivation::never(), ForkActivation::never()), 0);
        assert_eq!(pom_aware_block_level(&header, 225, ForkActivation::always(), ForkActivation::never(), ForkActivation::never()), 0);
    }

    #[test]
    fn pom_aware_block_level_matches_real_time_validation_boundary() {
        // The activation boundary is inclusive (`is_active` is `>=`), exactly like
        // `pre_ghostdag_validation::check_pow_and_calc_block_level`'s `pom_activation.is_active(..)`
        // check. Headers one DAA score before activation must NOT be zeroed; headers at the
        // activation DAA score must be.
        let activation = ForkActivation::new(37_780_000);

        let before = header_with_daa_score(37_779_999);
        let raw_before = calc_block_level(&before, 225);
        assert_eq!(pom_aware_block_level(&before, 225, activation, ForkActivation::never(), ForkActivation::never()), raw_before);

        let at = header_with_daa_score(37_780_000);
        assert_eq!(pom_aware_block_level(&at, 225, activation, ForkActivation::never(), ForkActivation::never()), 0);
    }

    #[test]
    fn pom_aware_block_level_h3_derives_from_committed_final_state() {
        // At/after `pom_level_activation` the level comes from the header-committed
        // `pom_final_state` fold, mirroring `calc_pom_block_level_check_pow` exactly —
        // NOT the legacy kHeavyHash level and NOT the dead-zone 0.
        let pom = ForkActivation::new(1_000);
        let h3 = ForkActivation::new(2_000);

        let mut header = header_with_daa_score(2_000);
        header.pom_final_state = 0xdead_beef_cafe_f00d;
        let expected = keryx_pow::calc_pom_block_level_check_pow(&header, 225, 225).0;
        assert_eq!(pom_aware_block_level(&header, 225, pom, h3, ForkActivation::never()), expected);

        // One score below H3: still the dead-zone 0.
        let mut before = header_with_daa_score(1_999);
        before.pom_final_state = 0xdead_beef_cafe_f00d;
        assert_eq!(pom_aware_block_level(&before, 225, pom, h3, ForkActivation::never()), 0);
    }

    #[test]
    fn pom_maxlevel_v4_raises_anchor_within_structural_clamp() {
        // v4 raises the level-derivation anchor (225 -> 250) but never the structural max:
        // a higher anchor can only raise or keep the derived level, always clamped to 225,
        // and genesis stays at the structural max.
        let pom = ForkActivation::new(1_000);
        let h3 = ForkActivation::new(2_000);
        let v4 = ForkActivation::new(3_000);

        let mut header = header_with_daa_score(3_000);
        header.pom_final_state = 0xdead_beef_cafe_f00d;
        let lvl_pre = pom_aware_block_level(&header, 225, pom, h3, ForkActivation::never());
        let lvl_post = pom_aware_block_level(&header, 225, pom, h3, v4);
        assert!(lvl_post >= lvl_pre);
        assert!(lvl_post <= 225);
    }
}
