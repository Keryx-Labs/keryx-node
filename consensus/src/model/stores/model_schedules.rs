use std::sync::Arc;

use keryx_consensus_core::model_schedule::ModelSchedule;
use keryx_database::prelude::{CachePolicy, CachedDbAccess, DB, DirectDbWriter, StoreError};
use keryx_database::registry::DatabaseStorePrefixes;
use keryx_hashes::{Hash, ZERO_HASH};

use super::service_ledger_snapshot::SnapshotBlob;

/// Schedules of the models published on chain, keyed by their hash.
#[derive(Clone)]
pub struct DbModelSchedulesStore {
    db: Arc<DB>,
    access: CachedDbAccess<Hash, SnapshotBlob>,
}

impl DbModelSchedulesStore {
    pub fn new(db: Arc<DB>) -> Self {
        Self { db: Arc::clone(&db), access: CachedDbAccess::new(db, CachePolicy::Count(16), DatabaseStorePrefixes::ModelSchedules.into()) }
    }

    pub fn set(&self, schedule: &ModelSchedule) -> Result<(), StoreError> {
        self.access.write(DirectDbWriter::new(&self.db), schedule.hash(), SnapshotBlob(schedule.to_bytes().to_vec()))
    }

    /// The schedule of `hash`; `None` for the zero hash, which stands for no published model.
    pub fn get(&self, hash: Hash) -> Result<Option<&'static ModelSchedule>, StoreError> {
        if hash == ZERO_HASH {
            return Ok(None);
        }
        let bytes = self.access.read(hash)?.0;
        ModelSchedule::intern(&bytes).map(Some).ok_or_else(|| StoreError::DataInconsistency(format!("model schedule {hash}")))
    }
}
