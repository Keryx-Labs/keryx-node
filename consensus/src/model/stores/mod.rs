pub mod acceptance_data;
pub mod address_amount;
pub mod age_buckets;
pub mod maturation_queue;
pub mod ai_slash;
pub mod service_burn;
pub mod service_reward;
pub mod production_index_snapshot;
pub mod production_window;
pub mod service_ledger_snapshot;
pub mod service_first_seen;
pub mod service_strike;
pub mod collateral;
pub mod block_transactions;
pub mod block_window_cache;
pub mod children;
pub mod daa;
pub mod depth;
pub mod ghostdag;
pub mod headers;
pub mod headers_selected_tip;
pub mod past_pruning_points;
pub mod pom_proof;
pub mod pom_tier;
pub mod krx_rates;
pub mod model_schedules;
pub mod reward_grids;
pub mod tier_reserve;
pub mod production_seed;
pub mod pruning;
pub mod pruning_meta;
pub mod pruning_samples;
pub mod reachability;
pub mod relations;
pub mod selected_chain;
pub mod smt_metadata;
pub mod statuses;
pub mod tips;
pub mod utxo_diffs;
pub mod utxo_multisets;
pub mod utxo_set;
pub mod virtual_state;
pub mod windowed_production_prefix;

pub use keryx_database;
pub use keryx_database::prelude::DB;
use std::fmt::Display;

/// A row of a store iterator: raw key and decoded value.
pub type StoreRow<V> = Result<(Box<[u8]>, V), Box<dyn std::error::Error>>;

#[derive(PartialEq, Eq, Clone, Copy, Hash)]
pub(crate) struct U64Key([u8; size_of::<u64>()]);

impl From<u64> for U64Key {
    fn from(value: u64) -> Self {
        Self(value.to_le_bytes()) // TODO: Consider using big-endian for future ordering.
    }
}

impl AsRef<[u8]> for U64Key {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl Display for U64Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", u64::from_le_bytes(self.0))
    }
}
