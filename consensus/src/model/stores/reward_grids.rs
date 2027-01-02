use std::sync::Arc;

use keryx_consensus_core::BlockHasher;
use keryx_consensus_core::reward_grid::RewardGrids;
use keryx_database::prelude::CachePolicy;
use keryx_database::prelude::DB;
use keryx_database::prelude::StoreError;
use keryx_database::prelude::{BatchDbWriter, CachedDbAccess, DirectDbWriter};
use keryx_database::registry::DatabaseStorePrefixes;
use keryx_hashes::Hash;
use rocksdb::WriteBatch;

/// Read access to the reward grids published up to each UTXO-valid chain block, read to reward the
/// mergeset of its chain children.
pub trait RewardGridsStoreReader {
    fn get(&self, hash: Hash) -> Result<RewardGrids, StoreError>;
    fn has(&self, hash: Hash) -> Result<bool, StoreError>;
}

/// A DB + cache implementation of `RewardGridsStoreReader`, with concurrency support.
#[derive(Clone)]
pub struct DbRewardGridsStore {
    db: Arc<DB>,
    access: CachedDbAccess<Hash, RewardGrids, BlockHasher>,
}

impl DbRewardGridsStore {
    pub fn new(db: Arc<DB>, cache_policy: CachePolicy) -> Self {
        Self { db: Arc::clone(&db), access: CachedDbAccess::new(db, cache_policy, DatabaseStorePrefixes::RewardGrids.into()) }
    }

    pub fn clone_with_new_cache(&self, cache_policy: CachePolicy) -> Self {
        Self::new(Arc::clone(&self.db), cache_policy)
    }

    pub fn insert_batch(&self, batch: &mut WriteBatch, hash: Hash, grids: RewardGrids) -> Result<(), StoreError> {
        self.access.write(BatchDbWriter::new(batch), hash, grids)
    }

    /// Sets the grids of `hash` outside a batch (snapshot import at a new pruning point).
    pub fn set(&self, hash: Hash, grids: RewardGrids) -> Result<(), StoreError> {
        self.access.write(DirectDbWriter::new(&self.db), hash, grids)
    }

    pub fn delete_batch(&self, batch: &mut WriteBatch, hash: Hash) -> Result<(), StoreError> {
        self.access.delete(BatchDbWriter::new(batch), hash)
    }
}

impl RewardGridsStoreReader for DbRewardGridsStore {
    fn get(&self, hash: Hash) -> Result<RewardGrids, StoreError> {
        self.access.read(hash)
    }

    fn has(&self, hash: Hash) -> Result<bool, StoreError> {
        self.access.has(hash)
    }
}

