use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub struct ProcessingCounters {
    pub blocks_submitted: AtomicU64,
    pub header_counts: AtomicU64,
    pub dep_counts: AtomicU64,
    pub mergeset_counts: AtomicU64,
    pub body_counts: AtomicU64,
    pub txs_counts: AtomicU64,
    pub chain_block_counts: AtomicU64,
    pub chain_disqualified_counts: AtomicU64,
    pub storage_mass_counts: AtomicU64,
    pub compute_mass_counts: AtomicU64,
    pub transient_mass_counts: AtomicU64,
    pub lane_update_counts: AtomicU64,
    /// App-cache hits for the address-balance index (virtual-commit RMW path).
    pub address_balance_cache_hits: AtomicU64,
    /// App-cache misses for the address-balance index — each miss is a RocksDB point read.
    pub address_balance_cache_misses: AtomicU64,
    /// App-cache hits for the coin-age bucket index.
    pub age_buckets_cache_hits: AtomicU64,
    /// App-cache misses for the coin-age bucket index.
    pub age_buckets_cache_misses: AtomicU64,
    /// Hits on the windowed-production prefix SeekForPrev cache.
    pub windowed_prefix_cache_hits: AtomicU64,
    /// Misses that fall through to a RocksDB `SeekForPrev` on the production prefix index.
    pub windowed_prefix_cache_misses: AtomicU64,
}

impl ProcessingCounters {
    pub fn snapshot(&self) -> ProcessingCountersSnapshot {
        ProcessingCountersSnapshot {
            blocks_submitted: self.blocks_submitted.load(Ordering::Relaxed),
            header_counts: self.header_counts.load(Ordering::Relaxed),
            dep_counts: self.dep_counts.load(Ordering::Relaxed),
            mergeset_counts: self.mergeset_counts.load(Ordering::Relaxed),
            body_counts: self.body_counts.load(Ordering::Relaxed),
            txs_counts: self.txs_counts.load(Ordering::Relaxed),
            chain_block_counts: self.chain_block_counts.load(Ordering::Relaxed),
            chain_disqualified_counts: self.chain_disqualified_counts.load(Ordering::Relaxed),
            storage_mass_counts: self.storage_mass_counts.load(Ordering::Relaxed),
            compute_mass_counts: self.compute_mass_counts.load(Ordering::Relaxed),
            transient_mass_counts: self.transient_mass_counts.load(Ordering::Relaxed),
            lane_update_counts: self.lane_update_counts.load(Ordering::Relaxed),
            address_balance_cache_hits: self.address_balance_cache_hits.load(Ordering::Relaxed),
            address_balance_cache_misses: self.address_balance_cache_misses.load(Ordering::Relaxed),
            age_buckets_cache_hits: self.age_buckets_cache_hits.load(Ordering::Relaxed),
            age_buckets_cache_misses: self.age_buckets_cache_misses.load(Ordering::Relaxed),
            windowed_prefix_cache_hits: self.windowed_prefix_cache_hits.load(Ordering::Relaxed),
            windowed_prefix_cache_misses: self.windowed_prefix_cache_misses.load(Ordering::Relaxed),
        }
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct ProcessingCountersSnapshot {
    pub blocks_submitted: u64,
    pub header_counts: u64,
    pub dep_counts: u64,
    pub mergeset_counts: u64,
    pub body_counts: u64,
    pub txs_counts: u64,
    pub chain_block_counts: u64,
    pub chain_disqualified_counts: u64,
    pub storage_mass_counts: u64,
    pub compute_mass_counts: u64,
    pub transient_mass_counts: u64,
    pub lane_update_counts: u64,
    pub address_balance_cache_hits: u64,
    pub address_balance_cache_misses: u64,
    pub age_buckets_cache_hits: u64,
    pub age_buckets_cache_misses: u64,
    pub windowed_prefix_cache_hits: u64,
    pub windowed_prefix_cache_misses: u64,
}

impl core::ops::Sub for &ProcessingCountersSnapshot {
    type Output = ProcessingCountersSnapshot;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::Output {
            blocks_submitted: self.blocks_submitted.saturating_sub(rhs.blocks_submitted),
            header_counts: self.header_counts.saturating_sub(rhs.header_counts),
            dep_counts: self.dep_counts.saturating_sub(rhs.dep_counts),
            mergeset_counts: self.mergeset_counts.saturating_sub(rhs.mergeset_counts),
            body_counts: self.body_counts.saturating_sub(rhs.body_counts),
            txs_counts: self.txs_counts.saturating_sub(rhs.txs_counts),
            chain_block_counts: self.chain_block_counts.saturating_sub(rhs.chain_block_counts),
            chain_disqualified_counts: self.chain_disqualified_counts.saturating_sub(rhs.chain_disqualified_counts),
            storage_mass_counts: self.storage_mass_counts.saturating_sub(rhs.storage_mass_counts),
            compute_mass_counts: self.compute_mass_counts.saturating_sub(rhs.compute_mass_counts),
            transient_mass_counts: self.transient_mass_counts.saturating_sub(rhs.transient_mass_counts),
            lane_update_counts: self.lane_update_counts.saturating_sub(rhs.lane_update_counts),
            address_balance_cache_hits: self.address_balance_cache_hits.saturating_sub(rhs.address_balance_cache_hits),
            address_balance_cache_misses: self.address_balance_cache_misses.saturating_sub(rhs.address_balance_cache_misses),
            age_buckets_cache_hits: self.age_buckets_cache_hits.saturating_sub(rhs.age_buckets_cache_hits),
            age_buckets_cache_misses: self.age_buckets_cache_misses.saturating_sub(rhs.age_buckets_cache_misses),
            windowed_prefix_cache_hits: self.windowed_prefix_cache_hits.saturating_sub(rhs.windowed_prefix_cache_hits),
            windowed_prefix_cache_misses: self.windowed_prefix_cache_misses.saturating_sub(rhs.windowed_prefix_cache_misses),
        }
    }
}
