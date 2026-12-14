use crate::{
    MiningCounters,
    feerate::{FeerateEstimator, FeerateEstimatorArgs},
    model::{
        owner_txs::{GroupedOwnerTransactions, ScriptPublicKeySet},
        tx_query::TransactionQuery,
    },
};

use self::{
    config::Config,
    model::{accepted_transactions::AcceptedTransactions, orphan_pool::OrphanPool, pool::Pool, transactions_pool::TransactionsPool},
    tx::Priority,
};
use keryx_consensus_core::{
    api::ConsensusApi,
    block::TemplateTransactionSelector,
    config::params::ForkActivation,
    tx::{MutableTransaction, TransactionId},
};
use std::collections::HashMap;
use keryx_core::time::Stopwatch;
use std::sync::Arc;

pub(crate) mod check_transaction_limits;
pub(crate) mod check_transaction_standard;
pub mod config;
pub mod errors;
pub(crate) mod handle_new_block_transactions;
pub(crate) mod model;
pub(crate) mod populate_entries_and_try_validate;
pub(crate) mod remove_transaction;
pub(crate) mod replace_by_fee;
pub(crate) mod validate_and_insert_transaction;

/// A pending response: its responder escrow key (`None` for an unsigned v1 responder) and tx id.
type ResponseEntry = (Option<[u8; 32]>, TransactionId);

/// DAA during which an opening or a request part a block carried is refused again.
const CARRIED_OPENING_HOLD_DAA: u64 = 100;

/// Mempool contains transactions intended to be inserted into a block and mined.
///
/// Some important properties to consider:
///
/// - Transactions can be chained, so a transaction can have parents and chained
///   dependencies in the mempool.
/// - A transaction can have some of its outpoints refer to missing outputs when
///   added to the mempool. In this case it is considered orphan.
/// - An orphan transaction is unorphaned when all its UTXO entries have been
///   built or found.
/// - There are transaction priorities: high and low.
/// - Transactions submitted to the mempool by a RPC call have **high priority**.
///   They are owned by the node, they never expire in the mempool and the node
///   rebroadcasts them once in a while.
/// - Transactions received through P2P have **low-priority**. They expire after
///   24 hours and are removed if not inserted in a block for mining.
pub(crate) struct Mempool {
    config: Arc<Config>,
    // TODO(post-toccata): remove this field, will be unused after post-toccata cleanups
    toccata_activation: ForkActivation,
    transaction_pool: TransactionsPool,
    orphan_pool: OrphanPool,
    accepted_transactions: AcceptedTransactions,
    counters: Arc<MiningCounters>,
    /// Deduplication index: request_hash → pending (responder escrow key, tx_id) entries.
    /// One AiResponse per (request, responder); `None` is the unsigned v1 responder.
    ai_response_index: HashMap<[u8; 32], Vec<ResponseEntry>>,
    /// Deduplication index: response_hash → tx_id. One AiChallenge per response.
    ai_challenge_index: HashMap<[u8; 32], TransactionId>,
    /// Deduplication index: (response tx id, piece, attention path) → opening tx_id. One opening
    /// per piece of a response, and per path for an attention phase.
    ai_opening_index: HashMap<validate_and_insert_transaction::OpeningKey, TransactionId>,
    /// Private-inference index: request tx id → the escrow keys the pending AiRequest is sealed
    /// to. Admits a named responder's inline-body AiResponse while its request still sits here.
    ai_private_request_index: HashMap<[u8; 32], Vec<[u8; 32]>>,
    /// Openings and responses the consensus awaits, as of a virtual DAA score; read when a full
    /// mempool makes room.
    awaited_ai_cache: Option<(u64, std::collections::HashSet<TransactionId>)>,
    /// Openings and request parts carried by a recent block, by the DAA score of that block.
    carried_openings: HashMap<TransactionId, u64>,
    /// Requests sent in parts that are pending here or that a recent block carried: their part
    /// hashes, and the DAA score they were last seen at. Admits their parts ahead of the ledger.
    ai_split_requests: HashMap<[u8; 32], (Vec<[u8; 32]>, u64)>,
    /// Request parts in the transaction pool.
    ai_request_parts: std::collections::HashSet<TransactionId>,
}

impl Mempool {
    pub(crate) fn new(config: Arc<Config>, toccata_activation: ForkActivation, counters: Arc<MiningCounters>) -> Self {
        let transaction_pool = TransactionsPool::new(config.clone());
        let orphan_pool = OrphanPool::new(config.clone());
        let accepted_transactions = AcceptedTransactions::new(config.clone());
        Self {
            config,
            toccata_activation,
            transaction_pool,
            orphan_pool,
            accepted_transactions,
            counters,
            ai_response_index: HashMap::new(),
            ai_challenge_index: HashMap::new(),
            ai_opening_index: HashMap::new(),
            ai_private_request_index: HashMap::new(),
            awaited_ai_cache: None,
            carried_openings: HashMap::new(),
            ai_split_requests: HashMap::new(),
            ai_request_parts: Default::default(),
        }
    }

    pub(crate) fn get_transaction(&self, transaction_id: &TransactionId, query: TransactionQuery) -> Option<MutableTransaction> {
        let mut transaction = None;
        if query.include_transaction_pool() {
            transaction = self.transaction_pool.get(transaction_id);
        }
        if transaction.is_none() && query.include_orphan_pool() {
            transaction = self.orphan_pool.get(transaction_id);
        }
        transaction.map(|x| x.mtx.clone())
    }

    pub(crate) fn has_transaction(&self, transaction_id: &TransactionId, query: TransactionQuery) -> bool {
        (query.include_transaction_pool() && self.transaction_pool.has(transaction_id))
            || (query.include_orphan_pool() && self.orphan_pool.has(transaction_id))
    }

    pub(crate) fn get_all_transactions(&self, query: TransactionQuery) -> (Vec<MutableTransaction>, Vec<MutableTransaction>) {
        let transactions = if query.include_transaction_pool() { self.transaction_pool.get_all_transactions() } else { vec![] };
        let orphans = if query.include_orphan_pool() { self.orphan_pool.get_all_transactions() } else { vec![] };
        (transactions, orphans)
    }

    pub(crate) fn get_all_transaction_ids(&self, query: TransactionQuery) -> (Vec<TransactionId>, Vec<TransactionId>) {
        let transactions = if query.include_transaction_pool() { self.transaction_pool.get_all_transaction_ids() } else { vec![] };
        let orphans = if query.include_orphan_pool() { self.orphan_pool.get_all_transaction_ids() } else { vec![] };
        (transactions, orphans)
    }

    pub(crate) fn get_transactions_by_addresses(
        &self,
        script_public_keys: &ScriptPublicKeySet,
        query: TransactionQuery,
    ) -> GroupedOwnerTransactions {
        let mut owner_set = GroupedOwnerTransactions::default();
        if query.include_transaction_pool() {
            self.transaction_pool.fill_owner_set_transactions(script_public_keys, &mut owner_set);
        }
        if query.include_orphan_pool() {
            self.orphan_pool.fill_owner_set_transactions(script_public_keys, &mut owner_set);
        }
        owner_set
    }

    pub(crate) fn transaction_count(&self, query: TransactionQuery) -> usize {
        let mut count = 0;
        if query.include_transaction_pool() {
            #[allow(clippy::arithmetic_side_effects, reason = "ARITH-SAFETY(COUNTER)")]
            {
                count += self.transaction_pool.len()
            }
        }
        if query.include_orphan_pool() {
            #[allow(clippy::arithmetic_side_effects, reason = "ARITH-SAFETY(COUNTER)")]
            {
                count += self.orphan_pool.len()
            }
        }
        count
    }

    pub(crate) fn ready_transaction_count(&self) -> usize {
        self.transaction_pool.ready_transaction_count()
    }

    pub(crate) fn ready_transaction_total_mass(&self) -> u64 {
        self.transaction_pool.ready_transaction_total_mass()
    }

    /// Dynamically builds a transaction selector based on the specific state of the ready transactions frontier,
    /// led by an awaited opening if any
    pub(crate) fn build_selector(&self, consensus: &dyn ConsensusApi) -> Box<dyn TemplateTransactionSelector> {
        let _sw = Stopwatch::<10>::with_threshold("build_selector op");
        let (leads, mass) = self.leading_transactions(consensus);
        if leads.is_empty() {
            self.transaction_pool.build_selector()
        } else {
            self.transaction_pool.build_selector_leading(leads, mass)
        }
    }

    /// Builds a feerate estimator based on internal state of the ready transactions frontier
    pub(crate) fn build_feerate_estimator(&self, args: FeerateEstimatorArgs) -> FeerateEstimator {
        self.transaction_pool.build_feerate_estimator(args)
    }

    pub(crate) fn all_transaction_ids_with_priority(&self, priority: Priority) -> Vec<TransactionId> {
        let _sw = Stopwatch::<15>::with_threshold("all_transaction_ids_with_priority op");
        self.transaction_pool.all_transaction_ids_with_priority(priority)
    }

    pub(crate) fn update_revalidated_transaction(&mut self, transaction: MutableTransaction) -> bool {
        self.transaction_pool.update_revalidated_transaction(transaction)
    }

    pub(crate) fn has_accepted_transaction(&self, transaction_id: &TransactionId) -> bool {
        self.accepted_transactions.has(transaction_id)
    }

    pub(crate) fn unaccepted_transactions(&self, transactions: Vec<TransactionId>) -> Vec<TransactionId> {
        self.accepted_transactions.unaccepted(&mut transactions.into_iter())
    }

    pub(crate) fn unknown_transactions(&self, transactions: Vec<TransactionId>) -> Vec<TransactionId> {
        let mut not_in_pools_txs = transactions
            .into_iter()
            .filter(|transaction_id| {
                !(self.transaction_pool.has(transaction_id)
                    || self.orphan_pool.has(transaction_id)
                    || self.carried_openings.contains_key(transaction_id))
            });
        self.accepted_transactions.unaccepted(&mut not_in_pools_txs)
    }

    #[cfg(test)]
    pub(crate) fn get_estimated_size(&self) -> usize {
        self.transaction_pool.get_estimated_size()
    }
}

pub mod tx {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Priority {
        /// Provenance is P2P
        Low,
        /// Provenance is RPC submit
        High,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Orphan {
        Forbidden,
        Allowed,
    }

    /// Replace by Fee (RBF) policy
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum RbfPolicy {
        /// ### RBF is forbidden
        ///
        /// Inserts the incoming transaction.
        ///
        /// Conditions of success:
        ///
        /// - no double spend
        ///
        /// If conditions are not met, leaves the mempool unchanged and fails with a double spend error.
        Forbidden,

        /// ### RBF may occur
        ///
        /// Identifies double spends in mempool and their owning transactions checking in order every input of the incoming
        /// transaction.
        ///
        /// Removes all mempool transactions owning double spends and inserts the incoming transaction.
        ///
        /// Conditions of success:
        ///
        /// - on absence of double spends, always succeeds
        /// - on double spends, the incoming transaction has a higher fee/mass ratio than the mempool transaction owning
        ///   the first double spend
        ///
        /// If conditions are not met, leaves the mempool unchanged and fails with a double spend or a tx fee/mass too low error.
        Allowed,

        /// ### RBF must occur
        ///
        /// Identifies double spends in mempool and their owning transactions checking in order every input of the incoming
        /// transaction.
        ///
        /// Removes the mempool transaction owning the double spends and inserts the incoming transaction.
        ///
        /// Conditions of success:
        ///
        /// - at least one double spend
        /// - all double spends belong to the same mempool transaction
        /// - the incoming transaction has a higher fee/mass ratio than the mempool double spending transaction.
        ///
        /// If conditions are not met, leaves the mempool unchanged and fails with a double spend or a tx fee/mass too low error.
        Mandatory,
    }
}
