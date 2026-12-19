use std::sync::Arc;

use keryx_consensus_core::BlockHasher;
use keryx_consensus_core::krx_rate::KrxRates;
use keryx_database::prelude::CachePolicy;
use keryx_database::prelude::DB;
use keryx_database::prelude::StoreError;
use keryx_database::prelude::{BatchDbWriter, CachedDbAccess, DirectDbWriter};
use keryx_database::registry::DatabaseStorePrefixes;
use keryx_hashes::Hash;
use rocksdb::WriteBatch;

/// Read access to the KRX rates published up to each UTXO-valid chain block, read to price the
/// requests of its chain children.
pub trait KrxRatesStoreReader {
    fn get(&self, hash: Hash) -> Result<KrxRates, StoreError>;
    fn has(&self, hash: Hash) -> Result<bool, StoreError>;
}

/// A DB + cache implementation of `KrxRatesStoreReader`, with concurrency support.
#[derive(Clone)]
pub struct DbKrxRatesStore {
    db: Arc<DB>,
    access: CachedDbAccess<Hash, KrxRates, BlockHasher>,
}

impl DbKrxRatesStore {
    pub fn new(db: Arc<DB>, cache_policy: CachePolicy) -> Self {
        Self { db: Arc::clone(&db), access: CachedDbAccess::new(db, cache_policy, DatabaseStorePrefixes::KrxRates.into()) }
    }

    pub fn clone_with_new_cache(&self, cache_policy: CachePolicy) -> Self {
        Self::new(Arc::clone(&self.db), cache_policy)
    }

    pub fn insert_batch(&self, batch: &mut WriteBatch, hash: Hash, rates: KrxRates) -> Result<(), StoreError> {
        self.access.write(BatchDbWriter::new(batch), hash, rates)
    }

    /// Sets the rates of `hash` outside a batch (snapshot import at a new pruning point).
    pub fn set(&self, hash: Hash, rates: KrxRates) -> Result<(), StoreError> {
        self.access.write(DirectDbWriter::new(&self.db), hash, rates)
    }

    pub fn delete_batch(&self, batch: &mut WriteBatch, hash: Hash) -> Result<(), StoreError> {
        self.access.delete(BatchDbWriter::new(batch), hash)
    }
}

impl KrxRatesStoreReader for DbKrxRatesStore {
    fn get(&self, hash: Hash) -> Result<KrxRates, StoreError> {
        self.access.read(hash)
    }

    fn has(&self, hash: Hash) -> Result<bool, StoreError> {
        self.access.has(hash)
    }
}

