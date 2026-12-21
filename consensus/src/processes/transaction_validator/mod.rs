pub mod errors;
pub mod tx_validation_in_header_context;
pub mod tx_validation_in_isolation;
pub mod tx_validation_in_utxo_context;
use std::sync::Arc;

use keryx_txscript::{
    SigCacheKey,
    caches::{Cache, TxScriptCacheCounters},
};

use keryx_consensus_core::{
    KType,
    config::params::{ForkActivation, ForkedParam},
    mass::{ContextualMasses, MassCalculator},
    tx::VerifiableTransaction,
};

#[derive(Clone)]
pub struct TransactionValidator {
    max_tx_inputs: usize,
    max_tx_outputs: usize,
    max_signature_script_len: ForkedParam<usize>,
    max_script_public_key_len: usize,
    coinbase_payload_script_public_key_max_len: u8,
    coinbase_maturity: u64,
    ghostdag_k: KType,
    sig_cache: Cache<SigCacheKey, bool>,
    toccata_activation: ForkActivation,
    zk_precompiles_activation: ForkActivation,
    h19_activation: ForkActivation,
    mass_per_sig_op: u64,

    pub(crate) mass_calculator: MassCalculator,
}

impl TransactionValidator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_tx_inputs: usize,
        max_tx_outputs: usize,
        max_signature_script_len: impl Into<ForkedParam<usize>>,
        max_script_public_key_len: usize,
        coinbase_payload_script_public_key_max_len: u8,
        coinbase_maturity: u64,
        ghostdag_k: KType,
        counters: Arc<TxScriptCacheCounters>,
        mass_calculator: MassCalculator,
        toccata_activation: ForkActivation,
        zk_precompiles_activation: ForkActivation,
        h19_activation: ForkActivation,
        mass_per_sig_op: u64,
    ) -> Self {
        Self {
            max_tx_inputs,
            max_tx_outputs,
            max_signature_script_len: max_signature_script_len.into(),
            max_script_public_key_len,
            coinbase_payload_script_public_key_max_len,
            coinbase_maturity,
            ghostdag_k,
            sig_cache: Cache::with_counters(10_000, counters),
            mass_calculator,
            toccata_activation,
            zk_precompiles_activation,
            h19_activation,
            mass_per_sig_op,
        }
    }

    pub fn new_for_tests(
        max_tx_inputs: usize,
        max_tx_outputs: usize,
        max_signature_script_len: impl Into<ForkedParam<usize>>,
        max_script_public_key_len: usize,
        coinbase_payload_script_public_key_max_len: u8,
        coinbase_maturity: u64,
        ghostdag_k: KType,
        counters: Arc<TxScriptCacheCounters>,
    ) -> Self {
        Self {
            max_tx_inputs,
            max_tx_outputs,
            max_signature_script_len: max_signature_script_len.into(),
            max_script_public_key_len,
            coinbase_payload_script_public_key_max_len,
            coinbase_maturity,
            ghostdag_k,
            sig_cache: Cache::with_counters(10_000, counters),
            mass_calculator: MassCalculator::new(0, 0, 0),
            toccata_activation: ForkActivation::never(),
            zk_precompiles_activation: ForkActivation::never(),
            h19_activation: ForkActivation::never(),
            mass_per_sig_op: 0,
        }
    }

    /// Storage mass of `tx` carried by a block at `daa_score`. From `h19_activation` the reward
    /// vault of a request is not charged.
    pub(crate) fn contextual_masses(&self, tx: &impl VerifiableTransaction, daa_score: u64) -> Option<ContextualMasses> {
        let free_vault = self.h19_activation.is_active(daa_score) && tx.tx().is_ai_request();
        self.mass_calculator.calc_contextual_masses_of_outputs(tx, |out| {
            !free_vault || out.script_public_key.script() != &keryx_inference::INFERENCE_VAULT_SCRIPT[..]
        })
    }
}
