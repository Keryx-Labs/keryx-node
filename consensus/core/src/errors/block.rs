use std::{collections::HashMap, fmt::Display};

use crate::{
    BlueWorkType,
    errors::{coinbase::CoinbaseError, tx::TxRuleError},
    subnets::SubnetworkId,
    tx::{TransactionId, TransactionOutpoint},
};
use itertools::Itertools;
use keryx_hashes::Hash;
use thiserror::Error;

#[derive(Clone, Debug)]
pub struct VecDisplay<T: Display>(pub Vec<T>);
impl<T: Display> Display for VecDisplay<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}]", self.0.iter().map(|item| item.to_string()).join(", "))
    }
}

#[derive(Clone, Debug)]
pub struct TwoDimVecDisplay<T: Display + Clone>(pub Vec<Vec<T>>);
impl<T: Display + Clone> Display for TwoDimVecDisplay<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[\n\t{}\n]", self.0.iter().cloned().map(|item| VecDisplay(item).to_string()).join(", \n\t"))
    }
}

#[derive(Error, Debug, Clone)]
pub enum RuleError {
    #[error("wrong block version: got {0} but expected {1}")]
    WrongBlockVersion(u16, u16),

    #[error("the block timestamp is too far into the future: block timestamp is {0} but maximum timestamp allowed is {1}")]
    TimeTooFarIntoTheFuture(u64, u64),

    #[error("block has no parents")]
    NoParents,

    #[error("block has too many parents: got {0} when the limit is {1}")]
    TooManyParents(usize, usize),

    #[error("block has ORIGIN as one of its parents")]
    OriginParent,

    #[error("parent {0} is an ancestor of parent {1}")]
    InvalidParentsRelation(Hash, Hash),

    #[error("parent {0} is invalid")]
    InvalidParent(Hash),

    #[error("block has missing parents: {0:?}")]
    MissingParents(Vec<Hash>),

    #[error("pruning point {0} is not in the past of this block")]
    PruningViolation(Hash),

    #[error("expected header daa score {0} but got {1}")]
    UnexpectedHeaderDaaScore(u64, u64),

    #[error("expected header blue score {0} but got {1}")]
    UnexpectedHeaderBlueScore(u64, u64),

    #[error("expected header blue work {0} but got {1}")]
    UnexpectedHeaderBlueWork(BlueWorkType, BlueWorkType),

    #[error("block {0} difficulty of {1} is not the expected value of {2}")]
    UnexpectedDifficulty(Hash, u32, u32),

    #[error("block timestamp of {0} is not after expected {1}")]
    TimeTooOld(u64, u64),

    #[error("block is known to be invalid")]
    KnownInvalid,

    #[error("block merges {0} blocks > {1} merge set size limit")]
    MergeSetTooBig(u64, u64),

    #[error("block is violating bounded merge depth")]
    ViolatingBoundedMergeDepth,

    #[error("invalid merkle root: header indicates {0} but calculated value is {1}")]
    BadMerkleRoot(Hash, Hash),

    #[error("block has no transactions")]
    NoTransactions,

    #[error("block first transaction is not coinbase")]
    FirstTxNotCoinbase,

    #[error("block has second coinbase transaction as index {0}")]
    MultipleCoinbases(usize),

    #[error("bad coinbase payload: {0}")]
    BadCoinbasePayload(CoinbaseError),

    #[error("PoM possession proof missing")]
    PomProofMissing,

    #[error("block task opening missing")]
    BlockTaskMissing,

    #[error("invalid block task opening: {0:?}")]
    BadBlockTask(keryx_verifiable_inference::verify::Fail),

    #[error("PoM witness already failed verification for this block (negative cache)")]
    KnownBadPomWitness,

    #[error("PoM possession proof references unknown tier {0}")]
    PomUnknownTier(u8),

    #[error("invalid PoM possession proof: {0:?}")]
    BadPomProof(crate::pom::PomVerifyError),

    #[error("invalid PoM v3 (H6 matrix-walk) proof: {0:?}")]
    BadPomProofV3(crate::pom_v3::PomV3VerifyError),

    #[error("invalid PoM v4 (re-walk) proof: {0:?}")]
    BadPomProofV4(crate::pom_v4::PomV4VerifyError),

    #[error("header pom_final_state {0} does not match the possession proof final state {1}")]
    PomFinalStateMismatch(u64, u64),

    #[error("header commits tier {0} but the possession proof proves tier {1}")]
    PomDeclaredTierMismatch(u8, u8),

    #[error("coinbase blue score of {0} is not the expected value of {1}")]
    BadCoinbasePayloadBlueScore(u64, u64),

    #[error("transaction in isolation validation failed for tx {0}: {1}")]
    TxInIsolationValidationFailed(TransactionId, TxRuleError),

    #[error("block compute mass {0} exceeds limit of {1}")]
    ExceedsComputeMassLimit(u64, u64),

    #[error("block transient storage mass {0} exceeds limit of {1}")]
    ExceedsTransientMassLimit(u64, u64),

    #[error("block persistent storage mass {0} exceeds limit of {1}")]
    ExceedsStorageMassLimit(u64, u64),

    #[error("block has {0} lanes, exceeding limit of {1}")]
    ExceedsLanesPerBlockLimit(usize, usize),

    #[error("block lane {0} gas {1} exceeds limit of {2}")]
    ExceedsGasPerLaneLimit(SubnetworkId, u64, u64),

    #[error("outpoint {0} is spent more than once on the same block")]
    DoubleSpendInSameBlock(TransactionOutpoint),

    #[error("outpoint {0} is created and spent on the same block")]
    ChainedTransaction(TransactionOutpoint),

    #[error("transaction in context validation failed for tx {0}: {1}")]
    TxInContextFailed(TransactionId, TxRuleError),

    #[error("wrong coinbase subsidy: expected {0} but got {1}")]
    WrongSubsidy(u64, u64),

    #[error("transaction {0} is found more than once in the block")]
    DuplicateTransactions(TransactionId),

    #[error("block has invalid proof-of-work")]
    InvalidPoW,

    #[error("expected header pruning point is {0} but got {1}")]
    WrongHeaderPruningPoint(Hash, Hash),

    #[error("header pruning point {0} is not a known header")]
    UnknownHeaderPruningPoint(Hash),

    #[error("block {0} first direct parent is {2} but selected parent is {1}")]
    WrongSelectedParentOrder(Hash, Hash, Hash),

    #[error("expected indirect parents {0} but got {1}")]
    UnexpectedIndirectParents(TwoDimVecDisplay<Hash>, TwoDimVecDisplay<Hash>),

    #[error("block {0} UTXO commitment is invalid - block header indicates {1}, but calculated value is {2}")]
    BadUTXOCommitment(Hash, Hash, Hash),

    #[error("block {0} accepted ID merkle root is invalid - block header indicates {1}, but calculated value is {2}")]
    BadAcceptedIDMerkleRoot(Hash, Hash, Hash),

    #[error("block {0} service-state commitment is invalid - block header indicates {1}, but the sealed state at its pruning point is {2}")]
    BadServiceStateCommitment(Hash, Hash, Hash),

    #[error("service-state commitment cannot be checked: no service-ledger snapshot at pruning point {0}")]
    MissingServiceLedgerSnapshot(Hash),

    #[error("service-state commitment cannot be checked: no production-index snapshot at pruning point {0}")]
    MissingProductionIndexSnapshot(Hash),

    #[error("coinbase announces no escrow delegation (`/escrow:` + `/esig:`), mandatory at/after the H6 gate")]
    MissingEscrowDelegation,

    #[error("coinbase escrow delegation signature does not verify against the payout key")]
    BadEscrowDelegation,

    #[error("coinbase escrow key is not a valid public key, mandatory at/after the H19 gate")]
    InvalidEscrowKey,

    #[error("coinbase transaction is not built as expected")]
    BadCoinbaseTransaction,

    #[error("{0} non-coinbase transactions (out of {1}) are invalid in UTXO context")]
    InvalidTransactionsInUtxoContext(usize, usize),

    #[error("AiResponse tx {0} references model_id {1} not declared in coinbase ai:cap:")]
    AiResponseModelCapMissing(TransactionId, String),

    #[error("AiResponse tx {0} carries a signed (v2) payload before its activation")]
    AiResponseV2BeforeActivation(TransactionId),

    #[error("AiResponse tx {0} carries an inline body before the private-inference activation")]
    AiResponseBodyBeforeActivation(TransactionId),

    #[error("AiRequest tx {0} payload of {1} bytes exceeds the maximum of its era")]
    AiRequestTooLongBeforeActivation(TransactionId, usize),

    #[error("AiRequest tx {0} is not a private-inference request: {1}")]
    AiRequestNotPrivate(TransactionId, String),

    #[error("AiResponse tx {0} carries no inline private body")]
    AiResponseWithoutPrivateBody(TransactionId),

    #[error("opening tx {0} before the verifiable-inference activation")]
    AiOpeningBeforeActivation(TransactionId),

    #[error("AiResponse tx {0} carries a trace commitment before the verifiable-inference activation")]
    AiTraceBeforeActivation(TransactionId),

    #[error("AiResponse tx {0} carries no trace commitment")]
    AiResponseWithoutTrace(TransactionId),

    #[error("opening tx {0} does not decode")]
    AiOpeningMalformed(TransactionId),

    #[error("AI tx {0} carries inputs, outputs, a lock time, gas or a version other than zero")]
    AiTxForm(TransactionId),

    #[error("AiResponse tx {0} carries a {1}-byte body above the pre-stage-2 maximum")]
    AiResponseBodyTooLong(TransactionId, usize),

    #[error("block carries {0} opening transactions, at most one is allowed")]
    TooManyAiOpenings(usize),

    #[error("request part tx {0}: {1}")]
    BadAiRequestPart(TransactionId, String),

    #[error("KRX rate tx {0} before the H19 activation")]
    KrxRateBeforeActivation(TransactionId),

    #[error("reward grid tx {0} before the Ignition activation")]
    RewardGridBeforeActivation(TransactionId),

    #[error("block carries {0} request part transactions, at most one is allowed")]
    TooManyAiRequestParts(usize),

    #[error("AiRequest tx {0} max_tokens {1} exceeds the cap {2}")]
    AiRequestMaxTokensExceeded(TransactionId, u32, u32),

    #[error("AiRequest tx {0} to a decision model carries max_tokens {1}, not 0")]
    AiRequestDecisionMaxTokens(TransactionId, u32),

    #[error("AiRequest tx {0} inference_reward {1} sompi is below minimum {2} sompi for model {3}")]
    AiRequestInferenceRewardBelowMinimum(TransactionId, u64, u64, String),

    #[error("AiRequest tx {0} priority_fee {1} sompi is below the minimum {2} sompi")]
    AiRequestPriorityFeeBelowMinimum(TransactionId, u64, u64),

    #[error("AiRequest tx {0} fee {1} sompi is less than inference_reward + priority_fee = {2} sompi")]
    AiRequestFeeBelowInferenceReward(TransactionId, u64, u64),

    #[error("AiRequest tx {0} is missing escrow output[1] (required for UTXO escrow design)")]
    AiRequestMissingEscrowOutput(TransactionId),

    #[error("AiRequest tx {0} output[1] script is not a valid CSV P2PK escrow script")]
    AiRequestInvalidEscrowScript(TransactionId),

    #[error("AiRequest tx {0} escrow output value {1} sompi is below inference_reward {2} sompi")]
    AiRequestEscrowBelowInferenceReward(TransactionId, u64, u64),

    #[error("invalid transactions in new block template")]
    InvalidTransactionsInNewBlock(HashMap<TransactionId, TxRuleError>),

    #[error("DAA window data has only {0} entries")]
    InsufficientDaaWindowSize(usize),

    /// Currently this error is never created because it is impossible to submit such a block
    #[error("cannot add block body to a pruned block")]
    PrunedBlock,
}

pub type BlockProcessResult<T> = std::result::Result<T, RuleError>;
