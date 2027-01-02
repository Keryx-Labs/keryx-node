pub use super::{
    bps::{Bps, TenBps},
    constants::consensus::*,
    genesis::{DEVNET_GENESIS, GENESIS, GenesisBlock, SIMNET_GENESIS, TESTNET_GENESIS},
};

// ── Inference reward minimums ─────────────────────────────────────────────────
// model_id = sha2-256(primary_weight_file) = CIDv0_decoded_bytes[2..34].

/// TinyLlama 1.1B — sha2-256(QmdqcmS8aMngiZWYYdeZEaW22N6XRTd9zK5ZCJG1MPmrQ3)
pub const TINYLLAMA_MODEL_ID: [u8; 32] = [
    0xe6, 0x4a, 0xf3, 0x68, 0xec, 0x93, 0x51, 0xa5,
    0xa4, 0xc0, 0xec, 0x7a, 0xe4, 0x7d, 0x42, 0xad,
    0xa7, 0xf6, 0xb3, 0xf1, 0xa6, 0xe6, 0x0f, 0xc7,
    0x3d, 0x0e, 0xb6, 0xca, 0x29, 0x53, 0x64, 0x5c,
];

/// DeepSeek-R1-8B — sha2-256(QmYK1faUGNMYZ2UKeSpUoUoFpRarZQEwfPCHbYNG2ib2mR)
pub const DEEPSEEK_R1_8B_MODEL_ID: [u8; 32] = [
    0x94, 0x29, 0x67, 0x33, 0x16, 0xbc, 0x40, 0xec,
    0x06, 0x67, 0x89, 0x45, 0x34, 0x57, 0x8b, 0x41,
    0x23, 0x6f, 0xc7, 0xee, 0xa4, 0xd9, 0x31, 0xf1,
    0x48, 0x9c, 0x34, 0xc5, 0x83, 0x7f, 0x42, 0xf4,
];

/// DeepSeek-R1-32B — sha2-256(model.gguf) computed locally
pub const DEEPSEEK_R1_32B_MODEL_ID: [u8; 32] = [
    0xbe, 0xd9, 0xb0, 0xf5, 0x51, 0xf5, 0xb9, 0x5b,
    0xf9, 0xda, 0x58, 0x88, 0xa4, 0x8f, 0x0f, 0x87,
    0xc3, 0x7a, 0xd6, 0xb7, 0x25, 0x19, 0xc4, 0xcb,
    0xd7, 0x75, 0xf5, 0x4a, 0xc0, 0xb9, 0xfc, 0x62,
];

/// LLaMA-3.3-70B — sha2-256(model.gguf) computed locally
pub const LLAMA_3_3_70B_MODEL_ID: [u8; 32] = [
    0xaa, 0xd2, 0xcf, 0x33, 0x48, 0xd8, 0xc7, 0xfd,
    0xbd, 0x2c, 0x0d, 0xd5, 0x8e, 0x0d, 0x99, 0x36,
    0x84, 0x50, 0xd4, 0x3c, 0x95, 0x84, 0xae, 0xf8,
    0x1a, 0x46, 0x7d, 0xd3, 0x47, 0x56, 0x13, 0x44,
];

/// Per-model minimum inference_reward in sompi. Legacy (pre-OPoI-v2) lineup.
pub const INFERENCE_REWARD_MINIMUMS: &[([u8; 32], u64)] = &[
    (TINYLLAMA_MODEL_ID,         50_000_000),   // 0.5 KRX
    (DEEPSEEK_R1_8B_MODEL_ID,   150_000_000),   // 1.5 KRX
    (DEEPSEEK_R1_32B_MODEL_ID,  250_000_000),   // 2.5 KRX
    (LLAMA_3_3_70B_MODEL_ID,   400_000_000),   // 4.0 KRX
];

// ── OPoI v2 lineup (uncensored / abliterated) ─────────────────────────────────
// Active from `opoi_v2_activation`. Weights + tokenizers pinned on the Keryx IPFS
// gateway. model_id = base58-decode(weight CID)[2..34] = sha2-256(model.gguf).

/// Gemma-3-4B-it-abliterated — sha2-256(Qma1CbFzWTNhy2ReVjDG1GvM5q2Uy4VhqTbnS9c641jUQ6)
pub const GEMMA_3_4B_MODEL_ID: [u8; 32] = [
    0xad, 0x50, 0xad, 0x0b, 0xd4, 0x61, 0xd8, 0xab,
    0x44, 0xef, 0xc0, 0x21, 0x49, 0x89, 0xeb, 0x33,
    0x29, 0x16, 0x85, 0xef, 0x4a, 0xde, 0x22, 0xa0,
    0xf4, 0xf2, 0x17, 0xd0, 0x32, 0x66, 0xd8, 0x37,
];

/// Dolphin-3.0-Llama-3.1-8B — sha2-256(QmYJtFpaDnVwAVSbzRo42fsb19nLpt8LHe8WVKoyxd4AkZ)
pub const DOLPHIN_LLAMA3_8B_MODEL_ID: [u8; 32] = [
    0x94, 0x21, 0x06, 0x6a, 0x64, 0x00, 0xc9, 0x8b,
    0xa1, 0x37, 0x11, 0x4f, 0x7f, 0x4b, 0x7d, 0x4a,
    0x2d, 0xdf, 0x13, 0xab, 0x16, 0x3a, 0x5d, 0xe3,
    0x8c, 0x01, 0x84, 0x79, 0x3a, 0xf6, 0x31, 0x3a,
];

/// Qwen3-32B-abliterated — sha2-256(QmVBwp5n3muQJwYNLTHSu3EnzBWviQqfh58FvHvKRfLtam)
pub const QWEN3_32B_MODEL_ID: [u8; 32] = [
    0x65, 0xc6, 0xeb, 0x6f, 0xe1, 0x8b, 0x9e, 0xfd,
    0x80, 0x60, 0xab, 0x9d, 0x2d, 0x03, 0xbb, 0x9b,
    0x01, 0x05, 0x0a, 0x3b, 0x13, 0x78, 0xcb, 0xac,
    0x00, 0x0c, 0x5c, 0xc0, 0xac, 0xdc, 0x0d, 0x2a,
];

/// Llama-3.3-70B-Instruct-abliterated — sha2-256(QmPdTayXcEsfUwMCoMKKcLSv7Dwpp2xVBWELwrG2M7Rhzu)
pub const LLAMA_3_3_70B_ABLITERATED_MODEL_ID: [u8; 32] = [
    0x13, 0x29, 0xfb, 0xe2, 0x1b, 0x3f, 0x36, 0xf6,
    0xd0, 0x06, 0x89, 0xfc, 0xaa, 0x74, 0xf7, 0xa2,
    0x22, 0xb8, 0xcc, 0x4c, 0x08, 0xc0, 0x19, 0x1f,
    0xeb, 0x23, 0x97, 0x55, 0xa7, 0x23, 0x42, 0x1e,
];

// --- H2 lineup refresh (gated by `very_light_activation`). MUST mirror the miner's `models.rs`. ---

/// Qwen3-1.7B-abliterated Q4_K_M (mlabonne base, locally quantized). New `--very-light` tier 0
/// post-H2. CIDv0[2..34] of model.gguf — must match the miner's `QWEN3_1_7B.model_id`.
pub const QWEN3_1_7B_MODEL_ID: [u8; 32] = [
    0x4f, 0x21, 0xdd, 0xeb, 0x7d, 0x62, 0xbd, 0x22,
    0x65, 0xbc, 0x54, 0x23, 0x0d, 0x53, 0x6c, 0xa3,
    0xf1, 0x74, 0x99, 0x27, 0x78, 0x0f, 0x52, 0x8c,
    0x3c, 0x41, 0xfa, 0x29, 0x11, 0xdf, 0x4d, 0x72,
];

/// Llama-3.3-70B-Instruct-abliterated Q2_K_L (bartowski). Replaces the 48 GB Q4 as the post-H2
/// top tier so a 32 GB 5090 can serve it. CIDv0[2..34] of model.gguf — must match the miner's
/// `LLAMA_3_3_70B_Q2.model_id`. Verified: a fresh bartowski download re-hashes to exactly this CID
/// (`QmVjsK1LBMjk24tawUrGyWUEXHQwkcPgeetC5JpNZL7p1J`), so the model_id and R_T below are canonical.
pub const LLAMA_3_3_70B_Q2_MODEL_ID: [u8; 32] = [
    0x6d, 0xf4, 0x6a, 0x78, 0xcb, 0xe4, 0xdc, 0x57,
    0x9f, 0x04, 0xdb, 0xd8, 0x01, 0xf1, 0xa5, 0x20,
    0xb9, 0xea, 0xe2, 0x8c, 0xe7, 0xb5, 0x0c, 0x8d,
    0xa7, 0x87, 0x4b, 0xfa, 0x3f, 0xb5, 0x10, 0x8d,
];

/// Per-model minimum inference_reward in sompi. OPoI v2 lineup, enforced from
/// `opoi_v2_activation` (replaces `INFERENCE_REWARD_MINIMUMS` at that DAA score).
pub const INFERENCE_REWARD_MINIMUMS_V2: &[([u8; 32], u64)] = &[
    (GEMMA_3_4B_MODEL_ID,                 50_000_000),   // 0.5 KRX  (--light)
    (DOLPHIN_LLAMA3_8B_MODEL_ID,         150_000_000),   // 1.5 KRX  (default)
    (QWEN3_32B_MODEL_ID,                 250_000_000),   // 2.5 KRX  (--high)
    (LLAMA_3_3_70B_ABLITERATED_MODEL_ID, 400_000_000),   // 4.0 KRX  (--very-high)
];

/// Per-model minimum inference_reward in sompi. H2 (5-tier) lineup, enforced from
/// `inference_min_h2_activation` (replaces `INFERENCE_REWARD_MINIMUMS_V2` at that DAA score).
/// The v2 table above was never extended when the H2 lineup shipped, so two served models had no
/// enforced floor: `--very-light` Qwen3-1.7B (absent) and the top tier 70B-Q2 (the v2 table still
/// lists the retired 70B-Q4 model_id). This table adds both, mirroring the dApp's advertised floors.
/// Gated at a FUTURE DAA — never at `very_light_activation` (already past): applying a stricter
/// minimum to a historical block would reject it on IBD re-validation and diverge the UTXO set.
/// Node-only enforcement (the miner does not check minimums), so no miner lockstep is required.
pub const INFERENCE_REWARD_MINIMUMS_V2_H2: &[([u8; 32], u64)] = &[
    (QWEN3_1_7B_MODEL_ID,          30_000_000),   // 0.3 KRX  (--very-light)
    (GEMMA_3_4B_MODEL_ID,          50_000_000),   // 0.5 KRX  (--light)
    (DOLPHIN_LLAMA3_8B_MODEL_ID,  150_000_000),   // 1.5 KRX  (default)
    (QWEN3_32B_MODEL_ID,          250_000_000),   // 2.5 KRX  (--high)
    (LLAMA_3_3_70B_Q2_MODEL_ID,   400_000_000),   // 4.0 KRX  (--very-high, Q2_K_L)
];

/// SINGLE flip point for the H4 hard fork on mainnet. `u64::MAX` = dormant (every H4 gate reads as
/// `never()`). Set this to the chosen H4 DAA score at release — it drives BOTH mainnet coin-age
/// gates (`coin_age_activation` + `coin_age_verification_activation`) in one edit. The miner's
/// `COIN_AGE_VERIFICATION_ACTIVATION_DAA` MUST be set to the exact same value (node↔miner lockstep).
/// NOTE: the H4 difficulty reset is a SEPARATE entry (see `difficulty_reset_activations`), because
/// the existing H2 reset at 38_951_445 is load-bearing history that must not move.
pub const H4_ACTIVATION_DAA: u64 = 54_766_000;

/// Single activation gate for the ENTIRE H5 bundle — parallel-block cap, non-foldable `transition()`
/// walk + `verify_merkle` bound, and the tier-0 model swap. `u64::MAX` = dormant; set this to the
/// real DAA at H5 release and every H5 feature flips together in one edit. MUST be mirrored on the
/// miner side (walk + lineup). See KERYX-KRX/H5_hardfork_plan.
pub const H5_ACTIVATION_DAA: u64 = 59_009_037;

/// H5.1 emergency-relaunch gate (2026-07-24). Set to the virtual daa of the isolated relaunch
/// base (a template inherits the virtual's daa, so all stored blocks are <= gate-1 and every
/// newly mined block is at/after the gate). At/after this score the walk seed derives from the
/// H5.1-salted pph words (`POM_H5_1_PPH_SALT`) — blocks mined by pre-H5.1 binaries fail body
/// validation, capping the abandoned outside branch at the gate. MUST be mirrored miner-side.
pub const H5_1_ACTIVATION_DAA: u64 = 59_027_921;

/// H5.2 chain-anchoring activation: at/after this score the walk seed derives from the
/// H5.2-salted pph words (`POM_H5_2_PPH_SALT`). The relaunched chain was mined solo at low
/// difficulty; this gate makes every pre-gate fork point permanently uncompetitive (blocks
/// mined with an earlier seed era fail body validation beyond it). MUST be mirrored miner-side.
pub const H5_2_ACTIVATION_DAA: u64 = 59_170_000;

/// H5.3 relaunch activation: opens a difficulty-reset window (`difficulty_reset_activation_h5_3`).
pub const H5_3_ACTIVATION_DAA: u64 = 63_250_000;

/// H5.4 activation: opens a difficulty-reset window (`difficulty_reset_activation_h5_4`). Equals the
/// virtual DAA score of the relaunch base; never advance past it on an older binary.
pub const H5_4_ACTIVATION_DAA: u64 = 63_280_622;

/// H9 relaunch difficulty reset. MUST equal the virtual_daa_score of the frozen relaunch base:
/// a template inherits the virtual's daa (not virtual+1), so the reset fires on the very first
/// re-mined block. Update before building the relaunch binary.
pub const H9_ACTIVATION_DAA: u64 = 80_932_000;

/// H10: re-walk seed switch. Node+miner lockstep.
pub const H10_ACTIVATION_DAA: u64 = 87_360_000;
/// Testnet mirror of `H10_ACTIVATION_DAA`.
pub const TESTNET_H10_ACTIVATION_DAA: u64 = 1;

/// H11: service-ledger snapshot commitment (`service_ledger_activation`). Node-only.
pub const H11_ACTIVATION_DAA: u64 = 89_120_000;

/// H12: production-index snapshot commitment (`production_index_activation`). Node-only.
/// Targets 2026-09-05 ~16:00 UTC (from daa 89_706_379 at 2026-09-02 09:42 UTC, ~10.1 daa/s).
pub const H12_ACTIVATION_DAA: u64 = 92_550_000;

/// H13: coinbase and service-state verification enforced by every node (`exact_verification_activation`).
/// Targets 2026-09-06 ~19:45 UTC (from daa 92_654_952 at 2026-09-05 18:59 UTC, ~10.0 daa/s).
pub const H13_ACTIVATION_DAA: u64 = 93_550_000;

/// H14: private inference (`private_inference_activation`). Node and miner.
/// Targets 2026-10-09 ~14:00 UTC (from daa 117_774_522 at 2026-10-04 18:37 UTC, ~10.13 daa/s).
pub const H14_ACTIVATION_DAA: u64 = 121_985_000;

/// Mainnet H15 gate: every verifiable-inference, audit, attention, PoM v5 and holder-reward v3 rule. Node and miner.
pub const H15_ACTIVATION_DAA: u64 = 140_115_000;

/// Testnet H15 gate: every verifiable-inference, audit and holder-reward v3 rule. Node and miner.
pub const TESTNET_H15_ACTIVATION_DAA: u64 = 1;
/// Mainnet H16 gate. Node and miner.
pub const H16_ACTIVATION_DAA: u64 = 147_000_000;

/// Testnet H16 gate.
pub const TESTNET_H16_ACTIVATION_DAA: u64 = 1;

/// Mainnet H17 gate.
pub const H17_ACTIVATION_DAA: u64 = 153_085_000;

/// Testnet H17 gate.
pub const TESTNET_H17_ACTIVATION_DAA: u64 = 1;

/// Mainnet H18 gate. Node and miner.
pub const H18_ACTIVATION_DAA: u64 = 171_205_000;

/// Testnet H18 gate. Node and miner.
pub const TESTNET_H18_ACTIVATION_DAA: u64 = 1;

/// Mainnet H19 gate. Node and miner.
pub const H19_ACTIVATION_DAA: u64 = 189_350_000;

/// Testnet H19 gate. Node and miner.
pub const TESTNET_H19_ACTIVATION_DAA: u64 = 1;

/// Mainnet Ignition gate. Node and miner.
pub const IGNITION_ACTIVATION_DAA: u64 = 201_450_000;

/// Testnet Ignition gate.
pub const TESTNET_IGNITION_ACTIVATION_DAA: u64 = 3_000;

/// Number of tiers of the H18 lineup.
pub const H18_TIER_COUNT: usize = 8;

/// Number of tiers of the H19 lineup.
pub const H19_TIER_COUNT: usize = 9;

/// Chain-anchor checkpoint (LOCAL PEERING POLICY, not a consensus rule — patched and unpatched
/// nodes accept exactly the same blocks): a selected-chain block of the relaunched (bubble)
/// chain, together with its daa score. Once the local DAG contains this block, IBD chain
/// negotiation refuses (and bans) any syncer whose selected chain excludes it — abandoned-branch
/// peers are cut off before a single header is downloaded. Enforcement is armed once the local
/// DAG knows the block — or, after the anchor gets pruned, once the local pruning point sits
/// at/above the anchor daa (only the anchored chain validates past the H5.2 gate, so a
/// post-anchor pruning point witnesses it). Fresh-bootstrap nodes are never affected.
/// Selected-chain block e6c79b3a8f243fff463518dd65b49854b81a24d310c095816dd05fab521cf784,
/// pinned 2026-08-23 on the H9 relaunch chain. It MUST sit above the score where the
/// abandoned branch diverged (the H9 relaunch base tip, DAA 80_922_655): both branches
/// share every block below that score, so only a block above it discriminates. Re-pin it whenever
/// the relaunch base is rebuilt — an anchor absent from the local DAG leaves `anchor_witnessed`
/// false, which disarms the check silently rather than breaking it.
/// (Previous anchors: 4a67afe0d5ccd72df90f24f67dac8fcce8bf968ca1cdbf969262237724768359, daa
/// 79_216_325, pinned 2026-08-20 for the v4 relaunch;
/// 9d68af87fa9f312f33b6a2dd4009b3ed33bb42556cf2bcf643a56ec759ddbb48, daa
/// 76_317_223, pinned 2026-08-15 for the H6 (v1.4.7) relaunch;
/// bb184bbc384e45ea2c0113bb51dcf95226eaadca89387760a60f5299023cc4f4, daa
/// 63_277_286, pinned 2026-07-31 for the H5.4 relaunch;
/// d5f19559ff7cc7c482e5ae6c06d5c3d5f7988daf815b17dd41e93974fa09696f, daa
/// 63_257_773, pinned 2026-07-30 for the H5.3 relaunch;
/// 3461d9178083b24dadb13618758b5c4c92faa7c3c5dc1acdcd6a6abe5300e2ce, daa 59_192_679, pinned
/// 2026-07-25 for the H5.2 relaunch.)
/// Sealed service-state checkpoint: the commitment over every service-bond row with event daa at
/// or below `SERVICE_STATE_CHECKPOINT_DAA`, pinned 2026-08-28. Local peering policy: a synced
/// service state must reproduce it to be imported.
pub const SERVICE_STATE_CHECKPOINT_DAA: u64 = 84_318_294;
pub const SERVICE_STATE_CHECKPOINT: Hash = Hash::from_bytes([
    0xe7, 0x9e, 0xc6, 0x0a, 0x3c, 0x09, 0x13, 0xc1, 0x71, 0x66, 0x3e, 0x79, 0x2d, 0x92, 0x2f, 0x82,
    0x7e, 0xaf, 0x42, 0xfb, 0xd3, 0x71, 0x6d, 0xc4, 0xc3, 0xf9, 0x40, 0x53, 0xb4, 0xaa, 0x43, 0x01,
]);

pub const CHAIN_ANCHOR_DAA: u64 = 80_934_094;
pub const CHAIN_ANCHOR_HASH: Hash = Hash::from_bytes([
    0xe6, 0xc7, 0x9b, 0x3a, 0x8f, 0x24, 0x3f, 0xff, 0x46, 0x35, 0x18, 0xdd, 0x65, 0xb4, 0x98, 0x54,
    0xb8, 0x1a, 0x24, 0xd3, 0x10, 0xc0, 0x95, 0x81, 0x6d, 0xd0, 0x5f, 0xab, 0x52, 0x1c, 0xf7, 0x84,
]);

/// H5 parallel-block cap: max blocks per selected-parent counted in the DAA score (and paid).
/// The surplus is forced into `mergeset_non_daa` — excluded from both the DAA increment and the
/// coinbase payment — never rejected (rejection at admission is non-deterministic → split).
/// Gated by `h5_activation` on the selected parent's DAA score.
pub const PARALLEL_BLOCK_CAP_N: usize = 20;

// --- H4 lineup refresh (gated by `coin_age_activation`, bundled into H4). Fully candle-independent:
// every model is UNTIED (llama.cpp hosts the walk + inference in one resident copy). MUST mirror the
// miner's `models.rs`. Each `model_id` = CIDv0[2..34] of the pinned GGUF; each `root` from the offline
// builder (`WeightIndex::build_from_gguf`), spike-verified byte-identical. Dormant on mainnet until
// `coin_age_activation` is scheduled. ---

/// EXAONE-4.0-1.2B-abliterated Q4_K_M (LG). H4 tier 0 (--very-light), replaces Qwen3-1.7B.
pub const EXAONE_4_0_1_2B_MODEL_ID: [u8; 32] = [
    0x30, 0x0a, 0x99, 0xb3, 0xa8, 0x5b, 0x0a, 0xb4,
    0x5d, 0x1d, 0x93, 0x0b, 0xb7, 0xb1, 0xd4, 0xb0,
    0xf3, 0x59, 0x83, 0xd5, 0x21, 0xe7, 0x9f, 0xf2,
    0x11, 0x93, 0xa6, 0x90, 0x8d, 0xc4, 0xb8, 0x10,
];

/// Mistral-7B-Instruct-v0.3-abliterated Q6_K (Mistral). H4 tier 1 (--light), replaces Gemma-3-4B.
pub const MISTRAL_7B_V03_MODEL_ID: [u8; 32] = [
    0x8c, 0x2f, 0xea, 0x60, 0x0f, 0x0e, 0xef, 0xe7,
    0x04, 0x87, 0x41, 0xa5, 0x11, 0x9c, 0xb7, 0xbe,
    0x30, 0x30, 0x37, 0xf5, 0x9f, 0xc0, 0x26, 0xe4,
    0x83, 0x82, 0x65, 0x8f, 0x23, 0x58, 0x1e, 0x0a,
];

/// GLM-4-9B-0414-abliterated Q6_K (Zhipu). H4 tier 2 (default), replaces Dolphin-8B.
pub const GLM_4_9B_0414_MODEL_ID: [u8; 32] = [
    0xfa, 0x2f, 0x13, 0xbe, 0x08, 0x50, 0xe2, 0x6c,
    0x5c, 0xe8, 0x6c, 0x7a, 0xc7, 0x9d, 0xa8, 0x5e,
    0x30, 0x0c, 0x1d, 0xa8, 0xb3, 0x29, 0x0f, 0x9a,
    0x18, 0xd4, 0x71, 0x05, 0xf1, 0xf2, 0x14, 0x0a,
];

/// Qwen3.6-27B-abliterated Q4_K_M (Alibaba, arch qwen35 hybrid-SSM). H4 tier 3 (--high), replaces Qwen3-32B.
pub const QWEN3_6_27B_MODEL_ID: [u8; 32] = [
    0xb8, 0xbd, 0xc0, 0x1f, 0xa4, 0x07, 0xea, 0xb9,
    0x43, 0xe4, 0xfe, 0xfc, 0x80, 0x74, 0x83, 0xb3,
    0x9f, 0x81, 0x42, 0x78, 0x52, 0x56, 0x04, 0x9e,
    0x1f, 0x55, 0x96, 0x98, 0xa5, 0x28, 0x47, 0x46,
];

/// Qwen3.8-27B-abliterated Q4_K (huihui-ai, arch qwen35 hybrid-SSM). H14 tier 3 (--high), replaces
/// Qwen3.6-27B. `model_id` = CIDv0[2..34] of the pinned GGUF
/// (IPFS QmW7LDz7ZTfw9vpAR9jMhFHWriLhxh728Kihp7oTSLgvyg).
pub const QWEN3_8_27B_MODEL_ID: [u8; 32] = [
    0x73, 0x74, 0x0b, 0x44, 0x3b, 0xdc, 0x00, 0xaf,
    0xda, 0x5f, 0xa3, 0x4e, 0xb9, 0x99, 0x9d, 0x3f,
    0xea, 0x77, 0xdc, 0xc3, 0xf6, 0xde, 0x23, 0x8f,
    0xab, 0x70, 0x13, 0x94, 0xcd, 0xc9, 0x6f, 0xb3,
];

/// Kimi-Linear-48B-A3B-abliterated Q4_K_M (Moonshot, MoE). H4 tier 4 (--very-high), replaces Llama-70B-Q2.
pub const KIMI_LINEAR_48B_MODEL_ID: [u8; 32] = [
    0x3d, 0xc0, 0x93, 0x58, 0xad, 0x75, 0xc6, 0xef,
    0x0c, 0x9c, 0x86, 0xee, 0x4f, 0x47, 0xc4, 0xd6,
    0xac, 0xda, 0x96, 0x1f, 0xec, 0xbd, 0x0e, 0x4f,
    0x9c, 0xf5, 0x5e, 0x8f, 0x0f, 0xdf, 0xfd, 0xdb,
];

/// Per-model minimum inference_reward in sompi. H4 (candle-free) lineup, enforced from
/// `coin_age_activation`. New bareme 0.5/1/1.5/2.5/4 KRX. Node-only enforcement (no miner lockstep).
/// Gated at the H4 boundary (never applied to historical blocks — see the H2 table's rationale).
pub const INFERENCE_REWARD_MINIMUMS_V2_H4: &[([u8; 32], u64)] = &[
    (EXAONE_4_0_1_2B_MODEL_ID,     50_000_000),   // 0.5 KRX  (--very-light)
    (MISTRAL_7B_V03_MODEL_ID,     100_000_000),   // 1.0 KRX  (--light)
    (GLM_4_9B_0414_MODEL_ID,      150_000_000),   // 1.5 KRX  (default)
    (QWEN3_6_27B_MODEL_ID,        250_000_000),   // 2.5 KRX  (--high)
    (KIMI_LINEAR_48B_MODEL_ID,    400_000_000),   // 4.0 KRX  (--very-high)
];

/// Per-model minimum inference_reward in sompi, H6 lineup — enforced from `pom_v3_activation`.
/// The H6 tier-0 floor starts at 1 KRX (a 9B-class model, no sub-1-KRX tier anymore) and the
/// new 12B tier prices between GLM-9B and Qwen3.6-27B.
pub const INFERENCE_REWARD_MINIMUMS_V2_H6: &[([u8; 32], u64)] = &[
    (QWEN3_5_9B_ABLITERATED_MODEL_ID,  100_000_000),   // 1.0 KRX  (--very-light)
    (GLM_4_9B_0414_MODEL_ID,           150_000_000),   // 1.5 KRX  (--light)
    (GEMMA_4_12B_ABLITERATED_MODEL_ID, 200_000_000),   // 2.0 KRX  (default)
    (QWEN3_6_27B_MODEL_ID,             250_000_000),   // 2.5 KRX  (--high)
    (KIMI_LINEAR_48B_MODEL_ID,         400_000_000),   // 4.0 KRX  (--very-high)
];

/// Per-model `inference_reward` floors once `private_inference_activation` (H14) is live: fixed per
/// tier, 0.5 KRX more at each step up, no per-token surcharge (the 0.3 KRX priority fee comes on top).
pub const INFERENCE_REWARD_MINIMUMS_FLAT: &[([u8; 32], u64)] = &[
    (QWEN3_5_9B_ABLITERATED_MODEL_ID,   50_000_000), // 0.5 KRX
    (GLM_4_9B_0414_MODEL_ID,           100_000_000), // 1.0 KRX
    (GEMMA_4_12B_ABLITERATED_MODEL_ID, 150_000_000), // 1.5 KRX
    (QWEN3_8_27B_MODEL_ID,             200_000_000), // 2.0 KRX
    (KIMI_LINEAR_48B_MODEL_ID,         250_000_000), // 2.5 KRX
];

/// Kev-4B Q8_0 (ggml-org GGUF, arch qwen35, decision model). H18 tier 0. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmcYss4ww73a1FGPWPJUpXyyrvHucX84ebGPV955pVp1uJ).
pub const KEV_4B_MODEL_ID: [u8; 32] = [
    0xd3, 0x25, 0x75, 0xe6, 0x1a, 0xf4, 0x9d, 0x71,
    0xfa, 0x6c, 0x31, 0x0f, 0x6d, 0x6b, 0xef, 0xe1,
    0xfe, 0x4b, 0xa9, 0xe3, 0x84, 0xbc, 0x03, 0xa1,
    0x61, 0x81, 0x94, 0x0e, 0x5c, 0xeb, 0x52, 0x51,
];

/// GLiDE-9B Q8_0 (arch qwen35, decision model `pplx-decider`). H18 tier 1. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmciZXM4qf2b73krJvibAsn3CeTH4HxVnW3VPTvcbU4N9N).
pub const GLIDE_9B_MODEL_ID: [u8; 32] = [
    0xd5, 0xa0, 0x88, 0x0f, 0x9f, 0x32, 0x92, 0x33,
    0xf2, 0xe2, 0x1d, 0xcf, 0x1d, 0xc9, 0xcc, 0x43,
    0x81, 0x04, 0x80, 0x03, 0x20, 0x09, 0x61, 0xbb,
    0x9c, 0x47, 0xcd, 0x67, 0x99, 0x5f, 0x71, 0x81,
];

/// Label token of each GLiDE-9B option code (`A`..`Z`, then the single-token `AA`..`ZZ`), in option order.
pub const GLIDE_9B_LABELS: [u32; 255] = [
    32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 5840, 1803, 1646, 1745, 13276, 8018, 1825, 28946, 15015, 29595,
    11568, 939, 1354, 1058, 18183, 2456, 88898, 905, 1846, 802, 33869, 7839,
    14006, 2860, 2926, 22828, 6844, 9798, 4738, 9265, 11261, 19278, 36513, 93801,
    8335, 14544, 85266, 9110, 28000, 15137, 4525, 25261, 12717, 7116, 17078, 14497,
    57339, 74909, 52072, 19305, 4887, 12607, 3580, 6281, 2036, 9362, 8533, 2080,
    10911, 2925, 3040, 9690, 27731, 8023, 6901, 8702, 6211, 1123, 16307, 18990,
    64045, 63037, 33380, 6151, 3392, 5449, 3967, 1113, 5095, 51923, 49600, 17099,
    51483, 17756, 16037, 8135, 30237, 5683, 9992, 7444, 5751, 10284, 20887, 59884,
    52396, 16103, 67547, 18535, 8006, 7263, 1425, 6878, 14453, 9097, 44072, 76089,
    68720, 2662, 2629, 923, 6548, 8924, 52194, 622, 1515, 1300, 37523, 44473,
    36530, 3152, 93924, 3505, 15731, 6542, 14176, 11091, 1686, 11660, 80440, 18836,
    26132, 5934, 24794, 40229, 3660, 11361, 10191, 8225, 3860, 78413, 17680, 15900,
    78138, 15653, 5213, 22150, 39500, 10460, 35131, 21563, 43194, 27127, 3697, 20011,
    24368, 15058, 23658, 8362, 16035, 24583, 52857, 38403, 60456, 81519, 40097, 16522,
    29722, 21756, 18567, 1736, 48043, 87013, 22456, 23165, 55523, 13097, 50397, 41741,
    23073, 6401, 86538, 16585, 11622, 2464, 84982, 75516, 36984, 58795, 47217, 59675,
    5681, 3151, 1271, 887, 5203, 2685, 1849, 72470, 5370, 74063, 27629, 1655,
    1728, 669, 3682, 3191, 59865, 2712, 1580, 922, 77243, 2990, 78493, 5228,
    2750, 42711, 44568, 56402, 48236, 38993, 43559, 61250, 32942, 86302, 25310, 26313,
    81770, 12185, 78382,
];

/// Gemma-4-26B-A4B abliterated IQ4_XS (Huihui abliteration, mradermacher i1 GGUF, arch gemma4). H18 tier 2.
/// `model_id` = CIDv0[2..34] of the pinned GGUF (IPFS QmNU23SBh466V5pBQNxq2nmmu3iKBohVxkoXeMo3XHt46j).
pub const GEMMA_4_26B_A4B_MODEL_ID: [u8; 32] = [
    0x01, 0xe3, 0x2f, 0xef, 0x39, 0x7f, 0x94, 0xef,
    0x3e, 0x04, 0x72, 0x72, 0x0f, 0xad, 0x5a, 0x56,
    0xdc, 0x39, 0x59, 0x52, 0x9d, 0x10, 0x4a, 0x35,
    0x4a, 0xae, 0xb3, 0x9b, 0x84, 0xe0, 0xb5, 0xf0,
];

/// Inkling-2-Mini Uncensored Q5_K (AtomicChat GGUF, arch inkling2_loop), its loop controllers requantized
/// to Q8_0. H18 tier 3. `model_id` = CIDv0[2..34] of the pinned GGUF (IPFS QmRCQ5PebPtWqhvRo5kCeNuCdz5Cr4KvLNVLKQgbU66u6Z).
pub const INKLING_2_MINI_MODEL_ID: [u8; 32] = [
    0x2a, 0x75, 0xde, 0x62, 0xc3, 0x85, 0xb4, 0xe1,
    0x34, 0x08, 0x07, 0x7f, 0x38, 0x7d, 0x1c, 0x09,
    0x61, 0x88, 0xf6, 0x48, 0x29, 0xe3, 0xce, 0xc4,
    0x31, 0xa9, 0x28, 0xbe, 0x54, 0x45, 0xad, 0x8a,
];

/// Qwen3.8-27B TURBO Q8_0 (DavidAU GGUF, arch qwen35, no MTP layer). H18 tier 4. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmWd79wSS5aTJST51mNx1LuuQJ46HA662xLhWhKppz5GfE).
pub const QWEN3_8_27B_TURBO_MODEL_ID: [u8; 32] = [
    0x7b, 0x14, 0xb0, 0xb4, 0xaa, 0xc3, 0x01, 0x69,
    0x2a, 0x39, 0x3d, 0x5c, 0x07, 0x46, 0xa8, 0xb7,
    0x3c, 0xc5, 0x50, 0xd1, 0xfb, 0x5f, 0xde, 0x4a,
    0xa9, 0x9f, 0xe9, 0x45, 0xbb, 0x26, 0x7c, 0x15,
];

/// Ling-3.2-air abliterated IQ4_XS (mrfakename GGUF, arch bailingmoe3), its F32 products requantized to
/// Q8_0. H18 tier 5. `model_id` = CIDv0[2..34] of the pinned GGUF (IPFS QmWDardst1FKK1uiYAdY9HiPLrALxxaLGXpEomwTbNUHRz).
pub const LING_3_2_AIR_MODEL_ID: [u8; 32] = [
    0x75, 0x0e, 0x12, 0xbe, 0xd0, 0x7f, 0xd6, 0xc4,
    0x97, 0x5f, 0x67, 0x06, 0x7a, 0x8d, 0xfd, 0x3c,
    0xc3, 0x56, 0xb4, 0x2a, 0x4e, 0xa7, 0x0a, 0x7c,
    0x36, 0x18, 0xf1, 0xba, 0xa9, 0xf8, 0x29, 0x31,
];

/// GLM-5.3-Flash Uncensored IQ2_XXS (orcarouter abliteration, BoldingBuilds GGUF, arch glm5-next), its BF16
/// tensors and `indexer.proj` requantized to Q8_0. H18 tier 6. `model_id` = CIDv0[2..34] of the
/// pinned GGUF (IPFS QmRzv32qPfEb7G3Be3ZCPr5rDJoRb5fQE1bouYdv7R2SYv).
pub const GLM_5_3_FLASH_MODEL_ID: [u8; 32] = [
    0x36, 0x60, 0x76, 0x06, 0x59, 0xdf, 0x7f, 0x17,
    0x26, 0xc0, 0x47, 0xde, 0x0b, 0x30, 0x54, 0x62,
    0xdc, 0xd4, 0xb2, 0x29, 0x11, 0x62, 0x2c, 0x03,
    0xbe, 0xee, 0x10, 0xcd, 0x29, 0x46, 0x99, 0x67,
];

/// DeepSeek-V4.1-Flash-1017 Uncensored IQ2_XXS (ISTA-DASLab GSQ-RCO, Abiray abliteration) with its hyper-connection
/// mixes, compressor and indexer requantized to Q8_0; the Engram tables are a separate file committed by the
/// manifest. H18 tier 7. `model_id` = CIDv0[2..34] of the pinned GGUF
/// (IPFS QmUVDi26TQFWwTdsiyXkRT5spb2poP7LYTmNEKeQDaLuBS).
pub const DEEPSEEK_V4_1_FLASH_MODEL_ID: [u8; 32] = [
    0x5b, 0x58, 0x14, 0x5d, 0xac, 0xfc, 0x85, 0x65,
    0x25, 0x4f, 0x25, 0x6b, 0xa0, 0x0e, 0x9e, 0xe9,
    0x91, 0xd9, 0x99, 0x58, 0xae, 0xb1, 0x33, 0x87,
    0x67, 0x68, 0xb1, 0x37, 0x76, 0xcc, 0xbd, 0x75,
];

/// Per-model `inference_reward` floors once `h18_activation` is live. Models that left the lineup
/// keep an entry no request can meet.
pub const INFERENCE_REWARD_MINIMUMS_H18: &[([u8; 32], u64)] = &[
    (KEV_4B_MODEL_ID,                   50_000_000), // 0.5 KRX
    (GLIDE_9B_MODEL_ID,                100_000_000), // 1.0 KRX
    (GEMMA_4_26B_A4B_MODEL_ID,         150_000_000), // 1.5 KRX
    (INKLING_2_MINI_MODEL_ID,          200_000_000), // 2.0 KRX
    (QWEN3_8_27B_TURBO_MODEL_ID,       250_000_000), // 2.5 KRX
    (LING_3_2_AIR_MODEL_ID,            275_000_000), // 2.75 KRX
    (GLM_5_3_FLASH_MODEL_ID,           300_000_000), // 3.0 KRX
    (DEEPSEEK_V4_1_FLASH_MODEL_ID,     400_000_000), // 4.0 KRX
    (QWEN3_5_9B_ABLITERATED_MODEL_ID,  u64::MAX),
    (GLM_4_9B_0414_MODEL_ID,           u64::MAX),
    (GEMMA_4_12B_ABLITERATED_MODEL_ID, u64::MAX),
    (QWEN3_8_27B_MODEL_ID,             u64::MAX),
    (KIMI_LINEAR_48B_MODEL_ID,         u64::MAX),
];

/// Gemma-4-26B-A4B IQ3_M (Huihui abliterated, mradermacher GGUF, arch gemma4 MoE). H19 tier 2. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmVg8kEhGKwVGjxg6K8if9BvPpR2DDrTXazx4gR7ATgBny).
pub const GEMMA_4_26B_A4B_SMALL_MODEL_ID: [u8; 32] = [
    0x6c, 0xff, 0x8b, 0x8a, 0xda, 0x12, 0x90, 0xd6,
    0x9d, 0x8c, 0xa1, 0x64, 0x02, 0xac, 0xde, 0x29,
    0x4a, 0xc4, 0x56, 0xaa, 0x9c, 0xff, 0x9f, 0x92,
    0xcf, 0x61, 0x02, 0x48, 0x4c, 0x6a, 0xea, 0xaa,
];

/// Cerno-27B v1.1 Q4_K_M (arch qwen35, decision model). H19 tier 3. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmerNcQUgMJEGS7V9w3MAr7GpmWkK7eaA6D8JX3XbXWcEd).
pub const CERNO_27B_MODEL_ID: [u8; 32] = [
    0xf5, 0x58, 0x36, 0x73, 0x2d, 0xaa, 0x1f, 0x6a,
    0xe8, 0x30, 0x68, 0x06, 0x21, 0x9c, 0x87, 0xff,
    0x05, 0xee, 0x27, 0x63, 0x15, 0xa0, 0x6b, 0x25,
    0xf3, 0xe8, 0x98, 0x04, 0x42, 0x5c, 0x61, 0x2a,
];

/// Inkling-2-Mini Q6_K (AtomicChat uncensored, loop controllers in Q8_0). H19 tier 4. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmPJ3PqPM5MkjoPnCQMPRGT75Pv3neo22c4hBZeE5wdsS1).
pub const INKLING_2_MINI_Q6_MODEL_ID: [u8; 32] = [
    0x0e, 0x30, 0x98, 0x2f, 0xcb, 0xbd, 0xca, 0x3b,
    0x38, 0x82, 0x96, 0xe9, 0x12, 0xfa, 0xc5, 0x62,
    0xad, 0xd3, 0xea, 0x48, 0x4a, 0xa2, 0xe5, 0xd2,
    0x96, 0x28, 0xf6, 0x5f, 0xe0, 0x14, 0xbd, 0xf2,
];

/// Qwen4-35B-A3B Q8_0 (AtomicChat uncensored, body without the n-gram table). H19 tier 5. `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmQouMuTSeHadVX4we1fqYJ4S3h1n7b6NJVkUzfAhWnRMn).
pub const QWEN4_35B_A3B_MODEL_ID: [u8; 32] = [
    0x24, 0xb2, 0x9f, 0x57, 0x68, 0xb3, 0x4e, 0x65,
    0x3c, 0x22, 0x93, 0xc9, 0x2f, 0x98, 0x53, 0x34,
    0xba, 0x00, 0x4a, 0xc5, 0x09, 0x42, 0x45, 0x1f,
    0x19, 0x63, 0xc3, 0x94, 0x89, 0x6d, 0xef, 0x2d,
];

/// DeepSeek-V4.1-Flash-1214 Uncensored IQ2_XXS (AtomicChat GSQ-RCO), hyper-connection mixes, compressor and
/// indexer requantized to Q8_0, routers in BF16; the Engram tables are a separate file committed by the
/// manifest. H19 tier 8 (IPFS QmdyYiaRf9zpNpFVAegYoMrbM5u9ADxDjJRveMNw1fsbo4).
pub const DEEPSEEK_V4_1_FLASH_1214_MODEL_ID: [u8; 32] = [
    0xe8, 0x53, 0x04, 0xce, 0xd8, 0xa8, 0x6a, 0x04,
    0x99, 0x89, 0x92, 0x2a, 0xd4, 0x9b, 0x0a, 0xd2,
    0xdd, 0xd5, 0x52, 0x29, 0x16, 0x60, 0xaf, 0x67,
    0x35, 0xc0, 0x2b, 0xe3, 0x73, 0x20, 0x1d, 0x67,
];

/// Price of a request from `h19_activation`, in units of 1e-8 USD per 1 000 prompt tokens. Read in
/// sompi it is the price at 1 USD per KRX. A requested answer token costs
/// [`INFERENCE_ANSWER_PRICE_FACTOR_H19`] prompt tokens.
pub const INFERENCE_PRICES_H19: &[([u8; 32], u64)] = &[
    (KEV_4B_MODEL_ID,              500),
    (GLIDE_9B_MODEL_ID,            800),
    (GEMMA_4_26B_A4B_SMALL_MODEL_ID, 1_000),
    (CERNO_27B_MODEL_ID,         1_300),
    (INKLING_2_MINI_Q6_MODEL_ID, 1_600),
    (QWEN4_35B_A3B_MODEL_ID,     1_700),
    (LING_3_2_AIR_MODEL_ID,      1_900),
    (GLM_5_3_FLASH_MODEL_ID,     2_200),
    (DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 2_500),
];

/// Prompt tokens a request pays for, at least.
pub const INFERENCE_PRICE_MIN_TOKENS_H19: u64 = 1_000;
/// Sealed prompt bytes that cost one prompt token, at least.
pub const INFERENCE_PRICE_BYTES_PER_TOKEN_H19: u64 = 4;
/// Price of one token of `max_tokens`, in prompt tokens.
pub const INFERENCE_ANSWER_PRICE_FACTOR_H19: u64 = 6;

/// Rate of the KRX until the first publication, in [`crate::krx_rate`] units.
pub const KRX_RATE_INITIAL: u64 = 3_800_000;

/// Prompt tokens a request to `tier` pays for: the `prompt_tokens` it announces (0 = none, then
/// the most a responder reads of `sealed_len` bytes), and no less than its size and the minimum.
fn priced_prompt_tokens_h19(tier: u8, sealed_len: usize, prompt_tokens: u32) -> u64 {
    let read = match prompt_tokens {
        0 => crate::collateral::prompt_tokens_bound(tier, sealed_len.min(u32::MAX as usize) as u32, Lineup::H19),
        t => t,
    };
    (read as u64).max((sealed_len as u64).div_ceil(INFERENCE_PRICE_BYTES_PER_TOKEN_H19)).max(INFERENCE_PRICE_MIN_TOKENS_H19)
}

/// `(inference_reward, priority_fee)`, in sompi, a request to `model_id` must pay at `rate`: its
/// prompt takes `sealed_len` bytes, it announces `prompt_tokens` (0 = none) and asks for `max_tokens`.
pub fn inference_price_h19(model_id: &[u8; 32], sealed_len: usize, prompt_tokens: u32, max_tokens: u32, rate: u64) -> Option<(u64, u64)> {
    let (per_kilotoken, units) = inference_units_h19(model_id, sealed_len, prompt_tokens, max_tokens)?;
    Some(crate::krx_rate::price_at_rate(per_kilotoken, units, rate))
}

/// Minimum `priority_fee` from `ignition_activation`, in sompi: the flat minimum transaction fee.
pub const INFERENCE_FEE_MIN_IGNITION: u64 = 300_000;

/// [`inference_price_h19`] from `ignition_activation`: the whole price is the `inference_reward`,
/// the `priority_fee` is the flat network fee.
pub fn inference_price_ignition(
    model_id: &[u8; 32],
    sealed_len: usize,
    prompt_tokens: u32,
    max_tokens: u32,
    rate: u64,
    lineup: Lineup,
) -> Option<(u64, u64)> {
    let tier = lineup.tiers().iter().position(|t| t.model_id == *model_id)? as u8;
    let (per_kilotoken, units) = match lineup.published_model(tier) {
        Some(m) => (m.price, inference_units(tier, sealed_len, prompt_tokens, max_tokens)),
        None => inference_units_h19(model_id, sealed_len, prompt_tokens, max_tokens)?,
    };
    Some((crate::krx_rate::full_price_at_rate(per_kilotoken, units, rate), INFERENCE_FEE_MIN_IGNITION))
}

/// Price per 1 000 tokens of `model_id` and the prompt tokens a request to it pays for.
fn inference_units_h19(model_id: &[u8; 32], sealed_len: usize, prompt_tokens: u32, max_tokens: u32) -> Option<(u64, u64)> {
    let tier = INFERENCE_PRICES_H19.iter().position(|(id, _)| id == model_id)?;
    Some((INFERENCE_PRICES_H19[tier].1, inference_units(tier as u8, sealed_len, prompt_tokens, max_tokens)))
}

/// Prompt tokens a request to `tier` pays for, its answer included.
fn inference_units(tier: u8, sealed_len: usize, prompt_tokens: u32, max_tokens: u32) -> u64 {
    priced_prompt_tokens_h19(tier, sealed_len, prompt_tokens) + max_tokens as u64 * INFERENCE_ANSWER_PRICE_FACTOR_H19
}

// --- Proof-of-Model possession (post-PoW). See POM_CONSENSUS_SPEC.md. ---

/// Data-dependent 32 B reads per possession-walk attempt (the memory-hard work core).
/// K=256 — chosen compromise: ~25 MH/s on a 3090 with solid possession strictness.
pub const POM_WALK_STEPS: u32 = 256;
/// Fiat-Shamir-opened steps revealed per `PomProof`.
pub const POM_OPENINGS: usize = 32;

/// Depth, in DAA score below the virtual, beyond which a served block ships WITHOUT its ~228 KB
/// possession proof. Above this depth a peer can still be relaying the block and will reject a
/// naked one, so this must stay above every path that verifies proofs.
///
/// It is bounded structurally, not by observation. Relay itself sits at the tip, and IBD skips
/// proof verification (`skip_pom_proof`), so the deepest proof-requiring path is orphan resolution
/// — and that is capped twice: `orphan_resolution_range = 5 + ceil(log2(bps))` = 9 at 10 BPS (the
/// locator reaches ~2^9 = 512 blocks), and `check_orphan_ibd_conditions` hands over to IBD as soon
/// as the orphan leaves `[ibd_daa - max_orphans/10, ibd_daa + max_orphans/2)` with
/// `max_orphans = MAX_ORPHANS_UPPER_BOUND = 1024`. The real horizon is therefore ~1 024 DAA; this
/// value keeps a ~1.5x margin over it. A value set too low is self-detecting rather than silent:
/// `warn_if_serving_naked_pom_block` raises an `error!` the first time a block inside the window
/// would be served naked — the wedge condition, caught before it cascades.
pub const POM_PROOF_SERVE_DEPTH_DAA: u64 = 1_500;

/// Selected-chain depth, in CHAIN BLOCKS, behind which a persisted `PomProof` may be
/// garbage-collected. Deliberately a different unit from [`POM_PROOF_SERVE_DEPTH_DAA`], and
/// deliberately NOT the same horizon: the GC must retain a SUPERSET of what serving can still be
/// asked for (`POM_PROOF_SERVE_DEPTH_DAA`), or it deletes a proof the node is about to ship —
/// exactly the naked-block wedge of 2026-06-29. On this chain the selected-chain daa advances
/// ~1 per chain block, so this value must stay above the serve depth in DAA, or it reopens the
/// wedge the guard-rail warns about.
///
/// Lowered 25_000 → 5_000 at the H5.3 relaunch, → 2_000 (serve depth 1_500) at the v4 relaunch.
///
/// Deleting a proof can never corrupt consensus state: it is not part of the UTXO set, and the
/// header `utxo_commitment` already pins the state. The GC pass runs unconditionally on every node
/// (see the pruning processor) — no flag, transparent — so pruned datadirs stay bounded by design.
pub const POM_PROOF_GC_DEPTH_CHAIN_BLOCKS: u64 = 2_000;

/// Level-derivation anchor at/after `pom_maxlevel_v4_activation`. Must exceed the largest
/// `target.bits()` the chain runs at (239 at `genesis.bits = 0x1e7fffff`) with margin, and stay
/// within `BlockLevel` (u8) and below `MAX_WORK_LEVEL` headroom.
pub const POM_MAXLEVEL_V4: BlockLevel = 250;

/// Single source of truth for the per-era level-derivation anchor. Callers without a `Params`
/// (level-assignment and `level_work` sites) resolve the anchor through this; `structural_max`
/// is the network's `max_block_level` (unchanged level count / genesis anchor / clamp ceiling).
#[inline]
#[must_use]
pub fn resolve_max_block_level(activation: ForkActivation, structural_max: BlockLevel, daa_score: u64) -> BlockLevel {
    if activation.is_active(daa_score) { POM_MAXLEVEL_V4.max(structural_max) } else { structural_max }
}

/// Per-tier possession anchors `R_T` (32 B-chunk blake3 Merkle root) + `N` (chunk count),
/// produced offline by `pom-rt-builder` (canonical: name-sorted GGUF tensors). Tier index =
/// slice position; `model_id` ties the tier to the declared model. Difficulty stays global
/// (no per-tier target — measured ~1.5x hashrate spread over 10x model size).
pub const POM_TIERS: &[crate::pom::PomTier] = &[
    crate::pom::PomTier {
        model_id: GEMMA_3_4B_MODEL_ID,
        root: [
            0x84, 0x6c, 0xaa, 0x40, 0x0c, 0xf0, 0x14, 0x13, 0x21, 0x18, 0x49, 0x5d, 0x22, 0xe4, 0xbf, 0xa2,
            0x42, 0x45, 0x4e, 0xac, 0x0d, 0x83, 0x5c, 0x3f, 0x8e, 0x63, 0x47, 0xd0, 0x13, 0x9d, 0x1b, 0x7e,
        ],
        chunks: 77_604_776,
    },
    crate::pom::PomTier {
        model_id: DOLPHIN_LLAMA3_8B_MODEL_ID,
        root: [
            0x13, 0x3f, 0x62, 0x7b, 0x88, 0x2e, 0xf8, 0x56, 0x78, 0x5a, 0x83, 0x98, 0x6a, 0x9b, 0x1a, 0xdf,
            0xed, 0xff, 0xf0, 0x74, 0x4a, 0x1f, 0x94, 0x21, 0xec, 0x4d, 0xa6, 0xe9, 0x46, 0x68, 0x15, 0xde,
        ],
        chunks: 153_528_426,
    },
    // Qwen3-32B (Q4_K_M, 707 tensors, 18.40 GiB) — R_T from pom-rt-builder streaming Merkle.
    crate::pom::PomTier {
        model_id: QWEN3_32B_MODEL_ID,
        root: [
            0xe2, 0xaa, 0x66, 0x59, 0xaa, 0xb4, 0x38, 0x7e, 0xb5, 0xfd, 0x79, 0x40, 0x9c, 0x0a, 0x1a, 0x68,
            0x86, 0x3a, 0x3d, 0xef, 0x3b, 0x66, 0x2c, 0xb4, 0x06, 0x16, 0x97, 0xf0, 0xea, 0x87, 0xfa, 0x58,
        ],
        chunks: 617_380_448,
    },
    // Llama-3.3-70B (Q4_K_M, 724 tensors, 39.59 GiB) — R_T from pom-rt-builder streaming Merkle.
    crate::pom::PomTier {
        model_id: LLAMA_3_3_70B_ABLITERATED_MODEL_ID,
        root: [
            0x53, 0x5f, 0xc2, 0xac, 0xb6, 0x09, 0x7b, 0x5d, 0xf8, 0x83, 0xec, 0x50, 0x66, 0x9a, 0x7f, 0x48,
            0xdc, 0x9f, 0x3b, 0xd5, 0x98, 0x74, 0x28, 0x59, 0xb8, 0xbb, 0x4c, 0xac, 0x3b, 0x35, 0x26, 0xaa,
        ],
        chunks: 1_328_516_616,
    },
];

/// Post-H2 (5-tier) possession anchors, gated by `very_light_activation`. Inserts `--very-light`
/// Qwen3-1.7B at tier 0 (the existing tiers shift up by one) and replaces the top tier's 70B Q4
/// with the 32 GB-servable Q2_K_L. MUST mirror the miner's `pom_tier_index` post-H2 ordering:
/// Qwen3-1.7B=0, Gemma=1, Dolphin=2, Qwen3-32B=3, Llama-70B-Q2=4.
pub const POM_TIERS_H2: &[crate::pom::PomTier] = &[
    // Qwen3-1.7B (Q4_K_M, 310 tensors, 1.026 GiB) — R_T from pom-rt-builder streaming Merkle.
    crate::pom::PomTier {
        model_id: QWEN3_1_7B_MODEL_ID,
        root: [
            0xd0, 0x9a, 0x0b, 0x1c, 0x26, 0x25, 0x69, 0xc2, 0x39, 0xfa, 0xcc, 0xf6, 0x41, 0xf8, 0xe4, 0x35,
            0x4a, 0x15, 0x77, 0x50, 0x1b, 0xa8, 0x42, 0xbc, 0x64, 0x9a, 0x87, 0x6d, 0xe1, 0xaf, 0x9a, 0x5d,
        ],
        chunks: 34_420_544,
    },
    POM_TIERS[0], // Gemma-3-4B
    POM_TIERS[1], // Dolphin-Llama3-8B
    POM_TIERS[2], // Qwen3-32B
    // Llama-3.3-70B-Q2_K_L (724 tensors, 25.512 GiB) — R_T from pom-rt-builder streaming Merkle.
    // GGUF re-downloaded from bartowski; CID verified == the recorded model_id before computing R_T.
    crate::pom::PomTier {
        model_id: LLAMA_3_3_70B_Q2_MODEL_ID,
        root: [
            0xb9, 0x6c, 0xfc, 0xb5, 0x38, 0xae, 0xb0, 0x66, 0xa1, 0x8c, 0xea, 0xa1, 0x1c, 0x8b, 0x1a, 0x04,
            0x4f, 0x91, 0x32, 0x40, 0x8e, 0x87, 0x04, 0x8e, 0xb7, 0x41, 0xfe, 0x73, 0xed, 0x1b, 0xf6, 0x18,
        ],
        chunks: 856_040_456,
    },
];

/// H4 (candle-free) possession anchors, gated by `coin_age_activation`. Same 5-tier ORDER as H2
/// (tier index → reward position unchanged), swapping every model for an UNTIED one so llama.cpp
/// hosts walk + inference with no candle: EXAONE-1.2B=0, Mistral-7B=1, GLM-4-9B=2, Qwen3.6-27B=3,
/// Kimi-Linear-48B=4. MUST mirror the miner's `pom_tier_index` H4 ordering. Roots spike-verified.
pub const POM_TIERS_H4: &[crate::pom::PomTier] = &[
    crate::pom::PomTier {
        model_id: EXAONE_4_0_1_2B_MODEL_ID,
        root: [
            0xcc, 0x8b, 0x25, 0xc4, 0xe1, 0xaa, 0x7a, 0xb9, 0xbb, 0x99, 0x41, 0xda, 0x16, 0x18, 0xf9, 0xab,
            0x29, 0x38, 0xea, 0x85, 0x07, 0x7b, 0x88, 0x79, 0xeb, 0xd7, 0xd4, 0x91, 0x6a, 0xc3, 0x8d, 0xdd,
        ],
        chunks: 28_943_588,
    },
    crate::pom::PomTier {
        model_id: MISTRAL_7B_V03_MODEL_ID,
        root: [
            0xd7, 0x6a, 0xcb, 0xbe, 0x8c, 0x24, 0x29, 0x81, 0x6c, 0x02, 0xa4, 0xdb, 0xd9, 0xf2, 0x09, 0xa0,
            0x87, 0x85, 0xef, 0x97, 0x5c, 0xd1, 0x38, 0xf5, 0x18, 0x22, 0x76, 0x12, 0x0b, 0xa2, 0x0e, 0xc5,
        ],
        chunks: 185_827_840,
    },
    crate::pom::PomTier {
        model_id: GLM_4_9B_0414_MODEL_ID,
        root: [
            0x1b, 0xa8, 0xb8, 0xb1, 0x34, 0x41, 0x03, 0xfa, 0xa0, 0xa7, 0x47, 0x89, 0xd9, 0x39, 0xc3, 0x3c,
            0x23, 0xba, 0x5c, 0x3c, 0x41, 0xbb, 0x1a, 0x89, 0x5a, 0xb6, 0xe8, 0xbf, 0xec, 0xb0, 0x78, 0x7d,
        ],
        chunks: 258_040_832,
    },
    crate::pom::PomTier {
        model_id: QWEN3_6_27B_MODEL_ID,
        root: [
            0x85, 0x23, 0xf4, 0x14, 0x8d, 0x22, 0xc7, 0x71, 0x3b, 0xfc, 0x11, 0x32, 0xb4, 0xaf, 0x3d, 0x4b,
            0x97, 0x61, 0xa2, 0x03, 0xfb, 0x33, 0xf1, 0x8e, 0xe7, 0x55, 0x67, 0xbd, 0xee, 0x51, 0x2b, 0x0a,
        ],
        chunks: 516_762_688,
    },
    crate::pom::PomTier {
        model_id: KIMI_LINEAR_48B_MODEL_ID,
        root: [
            0x95, 0x74, 0x71, 0x0f, 0xfa, 0xb6, 0x78, 0xf0, 0x68, 0xb4, 0xe6, 0x5a, 0xbe, 0x72, 0x40, 0x86,
            0x2d, 0xa1, 0x5b, 0xb1, 0x6e, 0xa8, 0x2f, 0xd1, 0x62, 0xa9, 0x35, 0x1a, 0x10, 0x51, 0x99, 0x59,
        ],
        chunks: 927_994_064,
    },
];

/// Qwen3-8B-abliterated Q4_K_S (huihui-ai, mradermacher GGUF). H5 tier 0 (--very-light), replaces
/// EXAONE. `model_id` = CIDv0[2..34] of the pinned GGUF (IPFS Qm...ccwHVeZYVzEq6A5ofk76MxrnwzMnSjAVt9PaUQ7zfLXm).
pub const QWEN3_8B_ABLITERATED_MODEL_ID: [u8; 32] = [
    0xd4, 0x2f, 0xa6, 0xee, 0x00, 0xe0, 0x7d, 0x49,
    0xb0, 0x46, 0x09, 0x0a, 0x56, 0xaf, 0x0e, 0x7b,
    0xd6, 0x10, 0x25, 0x93, 0x7c, 0x50, 0x2e, 0x2c,
    0x57, 0x4a, 0x72, 0x87, 0x4c, 0x35, 0x0d, 0x24,
];

/// H5 possession anchors — same 5-tier ORDER as H4, swapping ONLY tier 0's model (raising the
/// tier-0 VRAM floor to ~6 GB). Tiers 1-4 are unchanged from H4 (same models → same R_T). Gated by
/// `h5_activation`.
pub const POM_TIERS_H5: &[crate::pom::PomTier] = &[
    // Tier 0: Qwen3-8B-abliterated Q4_K_S. root = pom-rt-builder R_T over the pinned GGUF's 32 B
    // chunks (name-sorted tensors | blake3 leaf | blake3 tree); chunks = N reported by the builder.
    crate::pom::PomTier {
        model_id: QWEN3_8B_ABLITERATED_MODEL_ID,
        root: [
            0xa1, 0xcb, 0xff, 0xfa, 0xae, 0xb9, 0x71, 0xcb, 0x29, 0x7b, 0x7e, 0x01, 0xff, 0x41, 0x09, 0x72,
            0x3e, 0x43, 0x97, 0x41, 0xcd, 0x42, 0x68, 0x22, 0x5f, 0x0c, 0x30, 0xa3, 0x33, 0xe6, 0x9a, 0x68,
        ],
        chunks: 149_876_736,
    },
    POM_TIERS_H4[1],
    POM_TIERS_H4[2],
    POM_TIERS_H4[3],
    POM_TIERS_H4[4],
];

/// Qwen3.5-9B-abliterated Q5_K_M (huihui-ai abliteration, mradermacher GGUF). H6 tier 0
/// (--very-light): replaces BOTH Qwen3-8B (old tier 0, quality) and Mistral-7B-v0.3 (old
/// tier 1, 2024 lineage) — the H6 lineup keeps 5 tiers by inserting a 16 GB-class tier 2.
/// `model_id` = CIDv0[2..34] of the pinned GGUF
/// (IPFS Qmb5E3zospd78SfiRHB9iZWNz29xuwRJufieZbWzEFBuGB).
pub const QWEN3_5_9B_ABLITERATED_MODEL_ID: [u8; 32] = [
    0xbd, 0x34, 0x56, 0x8c, 0xd8, 0x9f, 0x5f, 0x19,
    0xc6, 0xc3, 0xa6, 0xe1, 0xa6, 0x1b, 0x92, 0x9b,
    0xc8, 0x68, 0x70, 0x94, 0x09, 0xea, 0xad, 0x8e,
    0x67, 0x2d, 0x85, 0xf3, 0xc1, 0xeb, 0x57, 0x10,
];

/// gemma-4-12B-it-abliterated Q6_K (huihui-ai abliteration, mradermacher GGUF). H6 tier 2:
/// fills the 16 GB-card gap between GLM-9B (~8 GB) and Qwen3.6-27B (~17 GB). `model_id` =
/// CIDv0[2..34] of the pinned GGUF (IPFS QmSDVicqRDwitecBaPitHsAePLUEamgL4KfrBWYHVWQyx9).
pub const GEMMA_4_12B_ABLITERATED_MODEL_ID: [u8; 32] = [
    0x39, 0x99, 0x84, 0x04, 0x56, 0x00, 0xf7, 0xd5,
    0x8d, 0x1b, 0x2c, 0xf0, 0x1e, 0x6a, 0x4b, 0xf4,
    0x66, 0xfa, 0x15, 0xc7, 0xac, 0x31, 0xbd, 0x0d,
    0xd1, 0xa7, 0x1e, 0x00, 0x3b, 0x61, 0x7c, 0xc6,
];

/// H6 possession anchors — 5 tiers, same count as H4/H5 so the tier-reward bareme, the
/// coinbase decode and every per-tier mechanism stay untouched. Changes vs H5: tier 0 =
/// Qwen3.5-9B, tier 1 = GLM-9B (slides from position 2), tier 2 = gemma-4-12B
/// (NEW, 16 GB cards), tiers 3-4 unchanged. Gated by `pom_v3_activation` (the single H6
/// gate). Roots from pom-rt-builder over the pinned GGUFs (name-sorted tensors,
/// floor(len/32) 32 B chunks, blake3 leaf/tree).
pub const POM_TIERS_H6: &[crate::pom::PomTier] = &[
    crate::pom::PomTier {
        model_id: QWEN3_5_9B_ABLITERATED_MODEL_ID,
        root: [
            0x2c, 0x49, 0x71, 0x64, 0xea, 0xf2, 0x00, 0x78, 0xad, 0xd2, 0x0e, 0x82, 0xae, 0x4e, 0x1b, 0x0f,
            0xdb, 0x27, 0xd3, 0xfd, 0xd5, 0xea, 0xef, 0xc1, 0xc4, 0x8f, 0x20, 0x41, 0x11, 0xe1, 0x4e, 0x88,
        ],
        chunks: 203_469_888,
    },
    POM_TIERS_H4[2], // GLM-4-9B, tier 2 -> 1
    crate::pom::PomTier {
        model_id: GEMMA_4_12B_ABLITERATED_MODEL_ID,
        root: [
            0x8e, 0x4d, 0x5b, 0xe3, 0xaa, 0x7c, 0x3a, 0xb9, 0x35, 0x83, 0x5f, 0xf5, 0xe1, 0x9d, 0x7a, 0x3d,
            0xfa, 0x11, 0x8a, 0xf3, 0x24, 0xd5, 0xba, 0x65, 0x16, 0x29, 0xd6, 0xed, 0x16, 0x1a, 0x1e, 0x37,
        ],
        chunks: 305_318_656,
    },
    POM_TIERS_H4[3], // Qwen3.6-27B, unchanged
    POM_TIERS_H4[4], // Kimi-Linear-48B, unchanged
];

/// H14 possession anchors — the H6 set with tier 3 swapped to Qwen3.8-27B. Gated by
/// `private_inference_activation`.
pub const POM_TIERS_H14: &[crate::pom::PomTier] = &[
    POM_TIERS_H6[0],
    POM_TIERS_H6[1],
    POM_TIERS_H6[2],
    crate::pom::PomTier {
        model_id: QWEN3_8_27B_MODEL_ID,
        root: [
            0x40, 0x6c, 0x19, 0x56, 0xf9, 0xf5, 0xdd, 0x13, 0x4d, 0x34, 0x61, 0xc6, 0x19, 0x11, 0x32, 0xa3,
            0xb1, 0x57, 0x2c, 0xc1, 0x6f, 0x39, 0x5a, 0x2b, 0xc2, 0xf1, 0xc6, 0x69, 0xfa, 0xe3, 0x74, 0xa1,
        ],
        chunks: 524_991_232,
    },
    POM_TIERS_H6[4],
];

/// Context pad tiles of each `POM_TIERS_H14` tier under the v5 walk; 0 = no pad.
pub const POM_V5_PAD_TILES_H14: [u64; 5] = [638_976, 3_213_312, 4_804_608, 6_471_680, 2_450_432];

/// Context pad tiles of each `POM_TIERS_H14` tier from `pad_margin_activation`.
pub const POM_V5_PAD_TILES_H16: [u64; 5] = [434_176, 3_008_512, 4_599_808, 6_266_880, 2_245_632];

/// H18 possession anchors, by tier. Gated by `h18_activation`; tiers are appended as they are
/// pinned, and the gate stays unscheduled until all `H18_TIER_COUNT` are.
pub const POM_TIERS_H18: &[crate::pom::PomTier] = &[
    crate::pom::PomTier {
        model_id: KEV_4B_MODEL_ID,
        root: [
            0xb3, 0x14, 0x69, 0x21, 0xa4, 0x1a, 0xf0, 0xb9, 0x23, 0xe6, 0xc8, 0xa8, 0xd9, 0xec, 0x4d, 0xeb,
            0x8b, 0xea, 0x8c, 0x62, 0xc7, 0x51, 0xd8, 0xfb, 0x69, 0xba, 0x2f, 0x43, 0xc7, 0xc1, 0x57, 0x2f,
        ],
        chunks: 139_775_936,
    },
    crate::pom::PomTier {
        model_id: GLIDE_9B_MODEL_ID,
        root: [
            0xa8, 0x06, 0xde, 0xa3, 0xde, 0x48, 0x9d, 0x0b, 0x1c, 0xf0, 0xd4, 0x1c, 0x90, 0x8c, 0x38, 0x05,
            0xd4, 0x90, 0x47, 0xd3, 0x7c, 0xbb, 0x3a, 0x4f, 0x02, 0x56, 0xec, 0x91, 0xe4, 0xb5, 0x99, 0x76,
        ],
        chunks: 297_391_680,
    },
    crate::pom::PomTier {
        model_id: GEMMA_4_26B_A4B_MODEL_ID,
        root: [
            0x9e, 0x5e, 0xc4, 0x74, 0xca, 0x29, 0xfb, 0x48, 0x5a, 0x2f, 0x8b, 0x85, 0x52, 0xc3, 0xb1, 0x86,
            0x2d, 0x98, 0x91, 0x78, 0xcd, 0x58, 0x43, 0x87, 0x23, 0x6d, 0xb3, 0x05, 0x5d, 0x42, 0x9c, 0xc5,
        ],
        chunks: 434_434_464,
    },
    crate::pom::PomTier {
        model_id: INKLING_2_MINI_MODEL_ID,
        root: [
            0xa1, 0x1b, 0x69, 0x91, 0x4f, 0x15, 0x1b, 0x64, 0x62, 0xba, 0x8a, 0xef, 0xfe, 0xef, 0x82, 0x3e,
            0x2c, 0x68, 0x56, 0x05, 0xf5, 0xc6, 0x99, 0xe0, 0x26, 0x87, 0x10, 0xdd, 0x51, 0xc2, 0x14, 0xa1,
        ],
        chunks: 595_675_680,
    },
    crate::pom::PomTier {
        model_id: QWEN3_8_27B_TURBO_MODEL_ID,
        root: [
            0x78, 0x0e, 0x92, 0xa6, 0x90, 0x65, 0x5e, 0x44, 0x98, 0x0a, 0xba, 0xb5, 0x81, 0xba, 0xbb, 0x96,
            0x59, 0xa4, 0xa2, 0xda, 0xee, 0x8c, 0x7f, 0x3f, 0x26, 0xd5, 0x7b, 0xab, 0xe8, 0xbe, 0xb8, 0x43,
        ],
        chunks: 930_522_048,
    },
    crate::pom::PomTier {
        model_id: LING_3_2_AIR_MODEL_ID,
        root: [
            0xa9, 0xb6, 0x1b, 0x4e, 0xcc, 0x71, 0xce, 0x29, 0xdb, 0x44, 0xad, 0xe0, 0xfc, 0xdc, 0x68, 0x5b,
            0x55, 0x3e, 0xb8, 0x57, 0x34, 0x7c, 0x13, 0x1d, 0x21, 0x46, 0xb6, 0xe0, 0x16, 0x55, 0x2d, 0x12,
        ],
        chunks: 2_211_741_276,
    },
    crate::pom::PomTier {
        model_id: GLM_5_3_FLASH_MODEL_ID,
        root: [
            0x01, 0xe1, 0x5d, 0xd4, 0xd9, 0x3d, 0xbc, 0x76, 0x87, 0xcc, 0xa2, 0xc1, 0xa5, 0xb8, 0x2e, 0xbf,
            0xff, 0xd4, 0x5e, 0xda, 0x80, 0xfe, 0xea, 0x61, 0x5f, 0x0d, 0x2c, 0x4b, 0xfa, 0xb7, 0x77, 0xe2,
        ],
        chunks: 3_027_050_698,
    },
    crate::pom::PomTier {
        model_id: DEEPSEEK_V4_1_FLASH_MODEL_ID,
        root: [
            0xd0, 0xb4, 0xd5, 0xd4, 0xe5, 0x8a, 0xf5, 0x82, 0x9f, 0xfd, 0xda, 0x05, 0x16, 0xac, 0xe4, 0x2a,
            0xb2, 0x4b, 0x87, 0x27, 0x20, 0x12, 0x56, 0x2f, 0xa7, 0xae, 0x2e, 0x60, 0xc4, 0x97, 0xba, 0x2e,
        ],
        chunks: 4_325_058_544,
    },
];

/// Context pad tiles of each `POM_TIERS_H18` tier.
pub const POM_V5_PAD_TILES_H18: &[u64] = &[2_345_984, 1_465_344, 1_019_904, 4_113_408, 1_979_392, 11_763_712, 2_916_352, 9_437_184];

const _: () = assert!(
    POM_V5_PAD_TILES_H14.len() == POM_TIERS_H14.len()
        && POM_V5_PAD_TILES_H16.len() == POM_TIERS_H14.len()
        && POM_V5_PAD_TILES_H18.len() == POM_TIERS_H18.len()
        && POM_TIERS_H18.len() <= H18_TIER_COUNT
);

/// H19 possession anchors, by tier. Gated by `h19_activation`, which stays unscheduled until every
/// tier has its pad and its trace data.
pub const POM_TIERS_H19: &[crate::pom::PomTier] = &[
    POM_TIERS_H18[0],
    POM_TIERS_H18[1],
    crate::pom::PomTier {
        model_id: GEMMA_4_26B_A4B_SMALL_MODEL_ID,
        root: [
            0x40, 0x85, 0x04, 0x15, 0x9b, 0xd7, 0xe0, 0x0a, 0xa5, 0x3f, 0x7c, 0x5d, 0x40, 0xd9, 0xc1, 0x44,
            0xe1, 0xdc, 0xbd, 0x23, 0xc8, 0xfd, 0x8e, 0xde, 0xc7, 0x5a, 0x68, 0x05, 0x2c, 0x69, 0x81, 0x56,
        ],
        chunks: 386_773_136,
    },
    crate::pom::PomTier {
        model_id: CERNO_27B_MODEL_ID,
        root: [
            0x31, 0x9d, 0x59, 0x33, 0x30, 0xec, 0x6a, 0x0f, 0x2a, 0x98, 0x2e, 0x00, 0x5d, 0x79, 0x6e, 0xe5,
            0x3d, 0x4f, 0x2d, 0x36, 0x09, 0xd4, 0xb7, 0x16, 0xd6, 0x8e, 0xee, 0xf4, 0x02, 0xc9, 0xb2, 0x9b,
        ],
        chunks: 516_762_688,
    },
    crate::pom::PomTier {
        model_id: INKLING_2_MINI_Q6_MODEL_ID,
        root: [
            0x56, 0x30, 0xb5, 0xde, 0x5b, 0xaa, 0x1e, 0xd0, 0xa0, 0x19, 0x2c, 0xcf, 0x8f, 0xab, 0x46, 0xd6,
            0xfa, 0x7c, 0xea, 0x2b, 0x74, 0x8f, 0x65, 0x76, 0x9f, 0x45, 0xf0, 0x85, 0x9e, 0x3e, 0x02, 0xd1,
        ],
        chunks: 742_984_224,
    },
    crate::pom::PomTier {
        model_id: QWEN4_35B_A3B_MODEL_ID,
        root: [
            0x90, 0xd7, 0x9f, 0x92, 0xea, 0xf4, 0x44, 0x69, 0x69, 0x95, 0x3d, 0xb6, 0x7e, 0x52, 0x00, 0x87,
            0xe3, 0xa1, 0x3c, 0x90, 0x50, 0xb4, 0x3d, 0x1d, 0xea, 0x3e, 0x56, 0x4e, 0x44, 0x96, 0x99, 0x04,
        ],
        chunks: 1_194_006_896,
    },
    POM_TIERS_H18[5],
    POM_TIERS_H18[6],
    crate::pom::PomTier {
        model_id: DEEPSEEK_V4_1_FLASH_1214_MODEL_ID,
        root: [
            0xa3, 0xa7, 0x08, 0x43, 0x3d, 0x6d, 0x22, 0x8e, 0xec, 0x18, 0xb6, 0xec, 0x4b, 0xe9, 0xbb, 0x3c,
            0x87, 0xd4, 0xac, 0x6c, 0x17, 0xcd, 0xb1, 0x7d, 0x2a, 0xe1, 0xb4, 0xec, 0xa0, 0x1c, 0x10, 0x9f,
        ],
        chunks: 4_314_362_864,
    },
];

/// Context pad tiles of each `POM_TIERS_H19` tier.
pub const POM_V5_PAD_TILES_H19: &[u64] = &[2_156_544, 1_374_208, 1_427_456, 6_846_464, 7_682_048, 4_292_608, 11_763_712, 2_916_352, 9_437_184];

const _: () = assert!(POM_TIERS_H19.len() == H19_TIER_COUNT && POM_V5_PAD_TILES_H19.len() == H19_TIER_COUNT);

/// Lineup the per-tier rules follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lineup {
    /// `POM_TIERS_H14`, before `h18_activation`.
    H14,
    /// `POM_TIERS_H18`, from `h18_activation`.
    H18,
    /// `POM_TIERS_H19`, from `h19_activation`.
    H19,
    /// The H19 lineup with the models published on chain.
    Published(&'static crate::model_schedule::PublishedLineup),
}

impl Lineup {
    /// Lineup of a block or request at `daa_score`.
    pub fn at(h18: ForkActivation, h19: ForkActivation, daa_score: u64) -> Lineup {
        if h19.is_active(daa_score) {
            Lineup::H19
        } else if h18.is_active(daa_score) {
            Lineup::H18
        } else {
            Lineup::H14
        }
    }

    /// [`Self::at`] with the models of `schedule`.
    pub fn with_models(h18: ForkActivation, h19: ForkActivation, schedule: Option<&crate::model_schedule::ModelSchedule>, daa_score: u64) -> Lineup {
        Self::at(h18, h19, daa_score).published(schedule, daa_score)
    }

    /// This lineup with the models `schedule` has in force at `daa_score`.
    pub fn published(self, schedule: Option<&crate::model_schedule::ModelSchedule>, daa_score: u64) -> Lineup {
        if self == Lineup::H19 { schedule.and_then(|s| s.at(daa_score)).unwrap_or(self) } else { self }
    }

    /// Whether the lineup is the H19 one or follows it.
    pub fn from_h19(self) -> bool {
        matches!(self, Lineup::H19 | Lineup::Published(_))
    }

    /// The published model `tier` serves, if any.
    pub fn published_model(self, tier: u8) -> Option<&'static crate::model_schedule::PublishedModel> {
        match self {
            Lineup::Published(l) => l.model(tier),
            _ => None,
        }
    }

    /// Possession anchors of the lineup.
    pub fn tiers(self) -> &'static [crate::pom::PomTier] {
        match self {
            Lineup::H14 => POM_TIERS_H14,
            Lineup::H18 => POM_TIERS_H18,
            Lineup::H19 => POM_TIERS_H19,
            Lineup::Published(l) => l.tiers(),
        }
    }
}

/// Whether `tier` serves another model file under `to` than under `from`.
pub fn lineup_tier_replaced(tier: u8, from: Lineup, to: Lineup) -> bool {
    let published = [from, to].iter().any(|l| matches!(l, Lineup::Published(_)));
    let model = |l: Lineup| l.tiers().get(tier as usize).map(|t| (t.model_id, published.then_some(t.root)));
    model(from) != model(to)
}

/// Context pad tiles of `tier`; 0 = no pad.
pub fn pom_v5_pad_tiles(tier: u8, pad_margin: bool, lineup: Lineup) -> u64 {
    if let Some(m) = lineup.published_model(tier) {
        return m.pad_tiles;
    }
    let table: &[u64] = match lineup {
        Lineup::H18 => POM_V5_PAD_TILES_H18,
        Lineup::H19 | Lineup::Published(_) => POM_V5_PAD_TILES_H19,
        Lineup::H14 if pad_margin => &POM_V5_PAD_TILES_H16,
        Lineup::H14 => &POM_V5_PAD_TILES_H14,
    };
    table.get(tier as usize).copied().unwrap_or(0)
}

/// Matmul manifest of a tier: root `M_T`, entry count and product count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceManifest {
    pub m_t: [u8; 32],
    pub n_entries: u64,
    pub n_products: u64,
}

/// Trace manifests of the H14 lineup, by tier; `None` = no manifest.
pub const TRACE_MANIFESTS_H14: [Option<TraceManifest>; 5] = [
    Some(TraceManifest {
        m_t: [
            0x4c, 0x62, 0x12, 0xd1, 0x6c, 0x7f, 0xc5, 0x73, 0xb3, 0x72, 0xe5, 0x7e, 0x60, 0x17, 0x61, 0x90,
            0xb6, 0x3e, 0xd3, 0x63, 0x7a, 0x7b, 0xdf, 0xa9, 0x3f, 0xbf, 0x6a, 0x7c, 0xa2, 0xbf, 0xd4, 0x92,
        ],
        n_entries: 249,
        n_products: 249,
    }),
    Some(TraceManifest {
        m_t: [
            0xc5, 0x86, 0xbd, 0x7c, 0x3e, 0xf5, 0xae, 0xad, 0xd6, 0x69, 0xa4, 0x8e, 0x28, 0xbe, 0xb1, 0x35,
            0xa9, 0xdf, 0x43, 0x89, 0x0b, 0xf4, 0xb3, 0x0a, 0x26, 0x07, 0x2c, 0xde, 0xbb, 0xa1, 0xb0, 0x45,
        ],
        n_entries: 361,
        n_products: 241,
    }),
    Some(TraceManifest {
        m_t: [
            0x15, 0x50, 0xe2, 0xf3, 0xa7, 0x09, 0xf1, 0x65, 0x36, 0x63, 0x11, 0x11, 0x96, 0xed, 0xeb, 0x80,
            0x88, 0xa0, 0xc5, 0x08, 0x73, 0x68, 0x7e, 0x70, 0xef, 0x77, 0xbb, 0xbc, 0xda, 0xa9, 0x49, 0xc8,
        ],
        n_entries: 329,
        n_products: 329,
    }),
    Some(TraceManifest {
        m_t: [
            0x5f, 0xf3, 0xb4, 0x2f, 0xf0, 0x43, 0x56, 0x10, 0x6a, 0xe7, 0xa5, 0x65, 0x12, 0x32, 0x1f, 0xae,
            0x0f, 0x37, 0xbd, 0xe1, 0x71, 0x49, 0x5b, 0x77, 0x4b, 0xf9, 0x44, 0xe4, 0xd0, 0x23, 0x5c, 0x33,
        ],
        n_entries: 497,
        n_products: 497,
    }),
    None,
];

/// Trace manifests of the H14 lineup with the embedding and layer-0 norm entries, by tier.
pub const TRACE_MANIFESTS_PREFIX: [Option<TraceManifest>; 5] = [
    Some(TraceManifest {
        m_t: [
            0x9b, 0x80, 0x2a, 0xe5, 0xf4, 0xca, 0xfe, 0x07, 0x3b, 0xd9, 0x7b, 0x72, 0x22, 0x2a, 0x77, 0xf4,
            0x4e, 0xb5, 0x97, 0x49, 0x1a, 0xb0, 0x72, 0x35, 0x18, 0x0c, 0x5e, 0xf8, 0x78, 0x3f, 0x62, 0xbc,
        ],
        n_entries: 251,
        n_products: 249,
    }),
    Some(TraceManifest {
        m_t: [
            0x5d, 0x67, 0x8f, 0xfb, 0xd6, 0xc4, 0x16, 0x4c, 0xc8, 0xd4, 0x00, 0x61, 0x68, 0xad, 0xc2, 0x76,
            0x54, 0x1f, 0xdf, 0x3f, 0x18, 0x1e, 0xa8, 0xa8, 0x9c, 0xac, 0x70, 0x23, 0x1e, 0x7d, 0x7d, 0x1a,
        ],
        n_entries: 363,
        n_products: 241,
    }),
    Some(TraceManifest {
        m_t: [
            0xc0, 0x9c, 0x80, 0xb1, 0x81, 0x5b, 0x93, 0xdb, 0xa8, 0xb4, 0x30, 0xf2, 0x64, 0x8e, 0x50, 0xbe,
            0x87, 0x13, 0x7d, 0xe9, 0x45, 0xf9, 0x6c, 0xa8, 0x2e, 0x4c, 0xfa, 0x20, 0x84, 0xb2, 0xa8, 0x08,
        ],
        n_entries: 331,
        n_products: 329,
    }),
    Some(TraceManifest {
        m_t: [
            0x98, 0xdc, 0x87, 0xdc, 0x3c, 0xf1, 0x29, 0x72, 0x32, 0xe8, 0x9e, 0x58, 0xbf, 0xae, 0x50, 0x1c,
            0x11, 0x72, 0xba, 0x05, 0x62, 0x68, 0x07, 0xa0, 0x86, 0xca, 0x38, 0xcd, 0xaf, 0xfb, 0x4c, 0x47,
        ],
        n_entries: 499,
        n_products: 497,
    }),
    None,
];

/// Prefix context of a tier (`keryx_verifiable_inference::prefix::PrefixCtx`).
pub type TracePrefix = keryx_verifiable_inference::prefix::PrefixCtx;

/// Prefix contexts of the H14 lineup, by tier; `None` = no manifest.
pub const TRACE_PREFIXES: [Option<TracePrefix>; 5] = [
    Some(TracePrefix {
        table: [
            188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
            204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
            220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
            47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
            63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
            79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
            222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
            238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
            254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
            124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
            140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
            156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
            172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
        ],
        offset: 6,
        embd_entry: 249,
        norm_entry: 250,
        pre_norm: keryx_verifiable_inference::manifest::NONE,
        eps: 9.999999974752427e-07,
        embd_scale: 1.0,
    }),
    Some(TracePrefix {
        table: [
            188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
            204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
            220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
            47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
            63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
            79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
            222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
            238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
            254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
            124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
            140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
            156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
            172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
        ],
        offset: 7,
        embd_entry: 361,
        norm_entry: 362,
        pre_norm: keryx_verifiable_inference::manifest::NONE,
        eps: 9.999999747378752e-06,
        embd_scale: 1.0,
    }),
    Some(TracePrefix {
        table: [
            238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 107, 249, 250, 251, 252, 253,
            254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269,
            270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285,
            286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301,
            302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317,
            318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333,
            334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349,
            350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365,
            366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381,
            382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397,
            398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413,
            414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429,
            430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445,
            446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461,
            462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
            478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493,
        ],
        offset: 7,
        embd_entry: 329,
        norm_entry: 330,
        pre_norm: keryx_verifiable_inference::manifest::NONE,
        eps: 9.999999974752427e-07,
        embd_scale: 61.967735290527344,
    }),
    Some(TracePrefix {
        table: [
            188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
            204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
            220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
            15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
            31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
            47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
            63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
            79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
            222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
            238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
            254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
            108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
            124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
            140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
            156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
            172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
        ],
        offset: 6,
        embd_entry: 497,
        norm_entry: 498,
        pre_norm: keryx_verifiable_inference::manifest::NONE,
        eps: 9.999999974752427e-07,
        embd_scale: 1.0,
    }),
    None,
];

/// Stage-2 data of a tier: its chain manifest, chain context and prefix context.
#[derive(Clone, Debug)]
pub struct TraceChain {
    pub manifest: TraceManifest,
    pub ctx: keryx_verifiable_inference::chain::ChainCtx,
    pub prefix: TracePrefix,
}

/// Stage-2 data of the H14 lineup, by tier.
pub const TRACE_CHAINS_H15: [Option<TraceChain>; 5] = [
    Some(TraceChain {
        manifest: TraceManifest {
            m_t: [
                0x9f, 0x1e, 0xa2, 0x86, 0x81, 0xbf, 0xa1, 0x0a, 0x6a, 0xfe, 0x4d, 0x68, 0xcb, 0xe2, 0x7e, 0xbe,
                0xa8, 0x65, 0x6f, 0x76, 0x36, 0x9a, 0xf1, 0xbf, 0xa2, 0xad, 0xbf, 0x71, 0xe1, 0x03, 0x74, 0xd0,
            ],
            n_entries: 347,
            n_products: 249,
        },
        ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: false, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
            n_layers: 32,
            layer_base: 315,
            embd_entry: 249,
            eps: 9.999999974752427e-07,
            embd_scale: 1.0,
            trim_last: false,
            n_used: 0,
            n_attn: 0, n_recur: 0, seq_heads: 0,
        },
        prefix: TracePrefix {
            table: [
                188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
                204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
                220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
                47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
                63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
                79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
                222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
                238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
                254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
                108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
                124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
                140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
                156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
                172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
            ],
            offset: 6,
            embd_entry: 249,
            norm_entry: 250,
            pre_norm: keryx_verifiable_inference::manifest::NONE,
            eps: 9.999999974752427e-07,
            embd_scale: 1.0,
        },
    }),
    Some(TraceChain {
        manifest: TraceManifest {
            m_t: [
                0x04, 0x31, 0xfa, 0x87, 0xe1, 0xa4, 0x8b, 0x48, 0x15, 0x13, 0x70, 0xc3, 0xfc, 0x76, 0x04, 0xde,
                0x9b, 0x72, 0x46, 0x1c, 0x9a, 0xc8, 0x28, 0x81, 0xbe, 0xee, 0xbb, 0x11, 0xfe, 0xbb, 0xfd, 0xeb,
            ],
            n_entries: 563,
            n_products: 241,
        },
        ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: false, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
            n_layers: 40,
            layer_base: 523,
            embd_entry: 361,
            eps: 9.999999747378752e-06,
            embd_scale: 1.0,
            trim_last: true,
            n_used: 0,
            n_attn: 0, n_recur: 0, seq_heads: 0,
        },
        prefix: TracePrefix {
            table: [
                188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
                204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
                220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
                47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
                63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
                79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
                222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
                238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
                254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
                108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
                124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
                140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
                156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
                172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
            ],
            offset: 7,
            embd_entry: 361,
            norm_entry: 362,
            pre_norm: keryx_verifiable_inference::manifest::NONE,
            eps: 9.999999747378752e-06,
            embd_scale: 1.0,
        },
    }),
    Some(TraceChain {
        manifest: TraceManifest {
            m_t: [
                0x44, 0x63, 0xe8, 0x28, 0x28, 0xcc, 0x45, 0x8e, 0xc8, 0x67, 0x53, 0xa2, 0xc7, 0x92, 0xd8, 0xf0,
                0xda, 0x50, 0xc0, 0xd1, 0x3d, 0x97, 0x58, 0xb9, 0xa4, 0x9a, 0xd0, 0x30, 0xdc, 0x2b, 0xef, 0x0f,
            ],
            n_entries: 571,
            n_products: 329,
        },
        ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: false, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
            n_layers: 48,
            layer_base: 523,
            embd_entry: 329,
            eps: 9.999999974752427e-07,
            embd_scale: 61.967735290527344,
            trim_last: false,
            n_used: 0,
            n_attn: 0, n_recur: 0, seq_heads: 0,
        },
        prefix: TracePrefix {
            table: [
                238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 107, 249, 250, 251, 252, 253,
                254, 255, 256, 257, 258, 259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269,
                270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285,
                286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301,
                302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317,
                318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333,
                334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349,
                350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365,
                366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381,
                382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397,
                398, 399, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413,
                414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429,
                430, 431, 432, 433, 434, 435, 436, 437, 438, 439, 440, 441, 442, 443, 444, 445,
                446, 447, 448, 449, 450, 451, 452, 453, 454, 455, 456, 457, 458, 459, 460, 461,
                462, 463, 464, 465, 466, 467, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
                478, 479, 480, 481, 482, 483, 484, 485, 486, 487, 488, 489, 490, 491, 492, 493,
            ],
            offset: 7,
            embd_entry: 329,
            norm_entry: 330,
            pre_norm: keryx_verifiable_inference::manifest::NONE,
            eps: 9.999999974752427e-07,
            embd_scale: 61.967735290527344,
        },
    }),
    Some(TraceChain {
        manifest: TraceManifest {
            m_t: [
                0xbc, 0x41, 0x71, 0x10, 0xea, 0x8e, 0x18, 0xdb, 0x4f, 0xe6, 0xfe, 0x65, 0x6b, 0xb6, 0xc7, 0xa4,
                0x73, 0x75, 0x58, 0x5c, 0x86, 0xf9, 0x04, 0x7a, 0xb7, 0xe4, 0x0c, 0x28, 0xe1, 0x1d, 0x08, 0x00,
            ],
            n_entries: 691,
            n_products: 497,
        },
        ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: false, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
            n_layers: 64,
            layer_base: 627,
            embd_entry: 497,
            eps: 9.999999974752427e-07,
            embd_scale: 1.0,
            trim_last: false,
            n_used: 0,
            n_attn: 0, n_recur: 0, seq_heads: 0,
        },
        prefix: TracePrefix {
            table: [
                188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
                204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
                220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
                47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
                63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
                79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
                222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
                238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
                254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
                108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
                124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
                140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
                156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
                172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
            ],
            offset: 6,
            embd_entry: 497,
            norm_entry: 498,
            pre_norm: keryx_verifiable_inference::manifest::NONE,
            eps: 9.999999974752427e-07,
            embd_scale: 1.0,
        },
    }),
    Some(TraceChain {
        manifest: TraceManifest {
            m_t: [
                0xc8, 0x46, 0xb9, 0xcf, 0x4d, 0x7f, 0xd0, 0x11, 0x96, 0x53, 0xd5, 0x17, 0xc1, 0x1c, 0xec, 0x3a,
                0xc0, 0x96, 0x01, 0x3e, 0xd0, 0x72, 0x68, 0x83, 0x9d, 0xb6, 0x94, 0x9f, 0x0d, 0xe7, 0xdb, 0x93,
            ],
            n_entries: 530,
            n_products: 375,
        },
        ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: false, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
            n_layers: 27,
            layer_base: 503,
            embd_entry: 395,
            eps: 9.999999747378752e-06,
            embd_scale: 1.0,
            trim_last: true,
            n_used: 8,
            n_attn: 0, n_recur: 0, seq_heads: 0,
        },
        prefix: TracePrefix {
            table: [
                188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203,
                204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219,
                220, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46,
                47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62,
                63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78,
                79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 221,
                222, 223, 224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237,
                238, 239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253,
                254, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 255, 106, 107,
                108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123,
                124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139,
                140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155,
                156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171,
                172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187,
            ],
            offset: 6,
            embd_entry: 395,
            norm_entry: 396,
            pre_norm: keryx_verifiable_inference::manifest::NONE,
            eps: 9.999999747378752e-06,
            embd_scale: 1.0,
        },
    }),
];

/// Manifests of the H14 lineup under the attention rules, with the attention and recurrent layers
/// they describe.
#[derive(Clone, Copy, Debug)]
pub struct TraceNext {
    pub manifest: TraceManifest,
    pub n_attn: u32,
    pub n_recur: u32,
    pub seq_heads: u32,
    /// Selection leaves per position of the sparse attention layers.
    pub n_sel: u32,
    /// Compressed row sequence leaves and n-gram stream leaves per position.
    pub n_comp: u32,
    pub n_engram: u32,
}

/// Next-gate manifests of the H14 lineup, by tier.
pub const TRACE_ATTN_H_NEXT: [Option<TraceNext>; 5] = [
    Some(TraceNext {
        manifest: TraceManifest {
            m_t: [
                0x2f, 0x39, 0xaf, 0x56, 0xc0, 0xe3, 0x25, 0x24, 0xa4, 0x49, 0x15, 0xe1, 0xca, 0x6a, 0xe8, 0xdb,
                0x4d, 0xd2, 0xfc, 0x12, 0x7d, 0xbf, 0x1c, 0x99, 0xba, 0x9a, 0x2b, 0x8c, 0xac, 0x86, 0x02, 0xee,
            ],
            n_entries: 459,
            n_products: 249,
        },
        n_attn: 8,
        n_recur: 24,
        seq_heads: 32,
        n_sel: 0,
        n_comp: 0,
        n_engram: 0,
    }),
    Some(TraceNext {
        manifest: TraceManifest {
            m_t: [
                0x3b, 0xbe, 0x87, 0xed, 0x68, 0xf0, 0xeb, 0x59, 0xe2, 0xb2, 0x1b, 0xe9, 0x99, 0x6f, 0xf3, 0x28,
                0xd5, 0x64, 0x47, 0xdf, 0xbe, 0x5b, 0x8b, 0x2e, 0x98, 0xcc, 0xa6, 0x87, 0x24, 0x27, 0xcb, 0x66,
            ],
            n_entries: 563,
            n_products: 241,
        },
        n_attn: 40,
        n_recur: 0,
        seq_heads: 2,
        n_sel: 0,
        n_comp: 0,
        n_engram: 0,
    }),
    Some(TraceNext {
        manifest: TraceManifest {
            m_t: [
                0x0b, 0xf8, 0x50, 0x5d, 0x05, 0x55, 0x17, 0xe9, 0x96, 0x74, 0x43, 0x19, 0x01, 0x76, 0x47, 0x75,
                0x2a, 0xb1, 0xa5, 0xbf, 0xc6, 0xa3, 0x93, 0xb3, 0x6d, 0x66, 0x74, 0x14, 0xd4, 0x8f, 0xbe, 0x69,
            ],
            n_entries: 668,
            n_products: 329,
        },
        n_attn: 48,
        n_recur: 0,
        seq_heads: 8,
        n_sel: 0,
        n_comp: 0,
        n_engram: 0,
    }),
    Some(TraceNext {
        manifest: TraceManifest {
            m_t: [
                0x91, 0x79, 0xf6, 0x34, 0xdf, 0x5d, 0xcc, 0x73, 0x2b, 0x71, 0x32, 0xea, 0x54, 0xb0, 0x9c, 0x98,
                0xfa, 0x00, 0xc6, 0x48, 0x32, 0x02, 0xa7, 0x6a, 0x50, 0xf0, 0x64, 0xa1, 0xd4, 0x09, 0x38, 0x1d,
            ],
            n_entries: 915,
            n_products: 497,
        },
        n_attn: 16,
        n_recur: 48,
        seq_heads: 48,
        n_sel: 0,
        n_comp: 0,
        n_engram: 0,
    }),
    Some(TraceNext {
        manifest: TraceManifest {
            m_t: [
                0x95, 0xdd, 0x7a, 0x2f, 0x92, 0x66, 0xed, 0x59, 0x61, 0x13, 0x0e, 0x33, 0xab, 0x75, 0xd9, 0x2a,
                0x03, 0x57, 0x74, 0xda, 0xd5, 0xf7, 0x42, 0x77, 0xb8, 0x3b, 0x45, 0xa5, 0xfa, 0xc7, 0x2a, 0xd3,
            ],
            n_entries: 657,
            n_products: 375,
        },
        n_attn: 7,
        n_recur: 20,
        seq_heads: 32,
        n_sel: 0,
        n_comp: 0,
        n_engram: 0,
    }),
];

/// Trace data of a tier whose model joined the lineup at H18.
#[derive(Clone, Debug)]
pub struct TraceTierH18 {
    pub prefix_manifest: TraceManifest,
    pub chain: TraceChain,
    pub attn: TraceNext,
    /// Pointer head of a decision model.
    pub decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
}

/// Models whose requests are decisions (`max_tokens` = 0, answered without generation).
pub const DECISION_MODELS_H18: &[[u8; 32]] = &[KEV_4B_MODEL_ID, GLIDE_9B_MODEL_ID];

/// The same from `h19_activation`.
pub const DECISION_MODELS_H19: &[[u8; 32]] = &[KEV_4B_MODEL_ID, GLIDE_9B_MODEL_ID, CERNO_27B_MODEL_ID];

/// Whether `model_id` is a decision model under `lineup`.
pub fn is_decision_model(model_id: &[u8; 32], lineup: Lineup) -> bool {
    if let Lineup::Published(l) = lineup {
        return l.is_decision(model_id);
    }
    let models = if lineup == Lineup::H19 { DECISION_MODELS_H19 } else { DECISION_MODELS_H18 };
    models.contains(model_id)
}

const KEV_PREFIX: TracePrefix = TracePrefix { offset: 1, embd_entry: 250, norm_entry: 251, ..QWEN3_5_PREFIX };

const GEMMA_4_26B_A4B_PREFIX: TracePrefix = match TRACE_PREFIXES {
    [_, _, Some(p), ..] => TracePrefix { embd_entry: 266, norm_entry: 267, embd_scale: 53.06599807739258, ..p },
    _ => panic!(),
};

/// Layer 0 reads the embedding normed twice.
const INKLING_2_MINI_PREFIX: TracePrefix = TracePrefix { offset: 5, embd_entry: 737, norm_entry: 739, pre_norm: 1047, ..QWEN3_5_PREFIX };

const QWEN3_8_TURBO_PREFIX: TracePrefix = TracePrefix { embd_entry: 496, norm_entry: 497, ..QWEN3_5_PREFIX };

const CERNO_27B_PREFIX: TracePrefix = TracePrefix { offset: 3, embd_entry: 497, norm_entry: 498, ..QWEN3_5_PREFIX };

/// The norm covers the repeated embedding, one weight per stream.
const QWEN4_35B_A3B_PREFIX: TracePrefix = TracePrefix { embd_entry: 555, norm_entry: 556, ..QWEN3_5_PREFIX };

const LING_3_2_AIR_PREFIX: TracePrefix = TracePrefix { embd_entry: 569, norm_entry: 570, ..QWEN3_5_PREFIX };

/// No norm weight: the first product of the layer-0 half reads the repeated embedding normed without weight.
const GLM5_3_FLASH_PREFIX: TracePrefix = TracePrefix {
    offset: 13,
    embd_entry: 802,
    norm_entry: keryx_verifiable_inference::manifest::NONE,
    eps: 9.999999747378752e-06,
    embd_scale: 1.0,
    ..QWEN3_5_PREFIX
};

/// DeepSeek byte tokens; no norm weight, as GLM-5.3.
const DEEPSEEK41_PREFIX: TracePrefix = TracePrefix {
    table: [
        191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206,
        207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222,
        223, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
        34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
        50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
        66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
        82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 224,
        225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240,
        241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255, 256,
        257, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 258, 109, 110,
        111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126,
        127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142,
        143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158,
        159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174,
        175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190,
    ],
    offset: 5,
    embd_entry: 546,
    norm_entry: keryx_verifiable_inference::manifest::NONE,
    pre_norm: keryx_verifiable_inference::manifest::NONE,
    eps: 9.999999682655225e-21,
    embd_scale: 1.0,
};

const QWEN3_5_PREFIX: TracePrefix = match TRACE_PREFIXES {
    [Some(p), ..] => p,
    _ => panic!(),
};

/// Trace data of each tier of the H18 lineup; `None` = not traced.
pub const TRACE_TIERS_H18: [Option<TraceTierH18>; H18_TIER_COUNT] = [
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0x03, 0x0a, 0xf3, 0x2e, 0x77, 0xff, 0x5f, 0x9e, 0x8d, 0x1e, 0x37, 0x33, 0x7c, 0x27, 0xef, 0x89,
                0x26, 0x5a, 0x50, 0xb8, 0x15, 0xde, 0x47, 0x3b, 0xe7, 0xb2, 0x9e, 0xc1, 0x2d, 0x26, 0xa3, 0xb5,
            ],
            n_entries: 252,
            n_products: 249,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0xb4, 0xb7, 0x36, 0xb1, 0x09, 0xd9, 0x1e, 0xae, 0x13, 0x00, 0x5d, 0xd9, 0xff, 0xae, 0xe7, 0x1d,
                    0x1c, 0xfb, 0xb6, 0x5c, 0x2d, 0x36, 0xb9, 0x13, 0xb4, 0x2f, 0x45, 0x65, 0xcd, 0xbb, 0x0b, 0x32,
                ],
                n_entries: 348,
                n_products: 249,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
                n_layers: 32,
                layer_base: 316,
                embd_entry: 250,
                eps: 9.999999974752427e-07,
                embd_scale: 1.0,
                trim_last: false,
                n_used: 0,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
            },
            prefix: KEV_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0xf4, 0x40, 0xb6, 0x9d, 0xc8, 0xa0, 0x9f, 0xdc, 0x32, 0x45, 0xdb, 0x51, 0x57, 0x8f, 0x1d, 0xa6,
                    0xb1, 0x9a, 0x45, 0x3d, 0xe1, 0x85, 0xbf, 0x22, 0x70, 0x0c, 0x2a, 0xa1, 0x5c, 0x09, 0x93, 0x3a,
                ],
                n_entries: 460,
                n_products: 249,
            },
            n_attn: 8,
            n_recur: 24,
            seq_heads: 32,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
        },
        decision: Some(keryx_verifiable_inference::decision::DecisionCtx { head_rank: 248, marker_tok: 248_050, pointer_tok: 248_062, labels: &[] }),
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0xe2, 0x92, 0x54, 0xc3, 0xe0, 0x5d, 0x3d, 0x8c, 0x78, 0x7c, 0x44, 0xa8, 0x50, 0x68, 0xab, 0xce,
                0xbf, 0x5f, 0x8c, 0xf6, 0xd0, 0xb3, 0x3d, 0x50, 0x2c, 0x63, 0x53, 0x30, 0x91, 0x26, 0x94, 0x16,
            ],
            n_entries: 251,
            n_products: 249,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0x72, 0x03, 0x02, 0xd1, 0xf8, 0x80, 0xfc, 0xee, 0x19, 0x76, 0x9a, 0x49, 0xe1, 0x7d, 0xad, 0xd9,
                    0xe2, 0x5f, 0x79, 0xc2, 0x51, 0xee, 0xc5, 0xf9, 0x01, 0x7e, 0x76, 0x9f, 0xea, 0x44, 0x7b, 0x8b,
                ],
                n_entries: 347,
                n_products: 249,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
                n_layers: 32,
                layer_base: 315,
                embd_entry: 249,
                eps: 9.999999974752427e-07,
                embd_scale: 1.0,
                trim_last: true,
                n_used: 0,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
            },
            prefix: QWEN3_5_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0x8d, 0x1a, 0xd3, 0x43, 0x70, 0xb2, 0x75, 0x4b, 0xc1, 0x14, 0x2d, 0x6b, 0x60, 0x82, 0xe8, 0x43,
                    0x4f, 0xaa, 0x64, 0x19, 0xd8, 0xc8, 0x29, 0x69, 0xd7, 0x9e, 0xb6, 0x11, 0x98, 0x4c, 0xd4, 0xb0,
                ],
                n_entries: 459,
                n_products: 249,
            },
            n_attn: 8,
            n_recur: 24,
            seq_heads: 32,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
        },
        decision: Some(keryx_verifiable_inference::decision::DecisionCtx {
            head_rank: 248,
            marker_tok: keryx_verifiable_inference::manifest::NONE,
            pointer_tok: 271,
            labels: &GLIDE_9B_LABELS,
        }),
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0x2c, 0x26, 0xc4, 0x2d, 0xe0, 0xd2, 0xee, 0x50, 0xe1, 0x65, 0xc8, 0x66, 0xba, 0x27, 0x43, 0xbc,
                0x25, 0x7b, 0xb4, 0xcf, 0xad, 0xe3, 0x2f, 0xbb, 0x26, 0x53, 0x46, 0x0e, 0x14, 0x77, 0x09, 0x39,
            ],
            n_entries: 268,
            n_products: 266,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0x31, 0xf0, 0x75, 0x9e, 0x0a, 0xd1, 0xc4, 0x13, 0xdf, 0xc7, 0x44, 0x77, 0xdc, 0x7f, 0xf1, 0xbd,
                    0x97, 0xb5, 0x08, 0x0b, 0xad, 0x7f, 0xad, 0x80, 0x03, 0x5e, 0xe8, 0xbc, 0xda, 0x71, 0x7a, 0x02,
                ],
                n_entries: 598,
                n_products: 266,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 30,
                n_layers: 30,
                layer_base: 568,
                embd_entry: 266,
                eps: 9.999999974752427e-07,
                embd_scale: 53.06599807739258,
                trim_last: true,
                n_used: 8,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
            },
            prefix: GEMMA_4_26B_A4B_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0xba, 0x8d, 0x48, 0x7d, 0x2e, 0x83, 0x70, 0xc6, 0xfb, 0x68, 0x2e, 0xcc, 0xcf, 0xaa, 0xc4, 0xfe,
                    0xe8, 0x05, 0x1b, 0x00, 0x0e, 0x71, 0x51, 0xf4, 0x9f, 0x2f, 0x46, 0x56, 0xbc, 0x5f, 0xcd, 0x71,
                ],
                n_entries: 659,
                n_products: 266,
            },
            n_attn: 30,
            n_recur: 0,
            seq_heads: 8,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
        },
        decision: None,
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0x44, 0x75, 0x12, 0xa6, 0x49, 0x23, 0x1f, 0x4a, 0x40, 0xdd, 0x35, 0xd4, 0x75, 0x4e, 0x85, 0xa2,
                0xd6, 0xaa, 0x4b, 0x96, 0x8e, 0xef, 0xb2, 0xfe, 0xcb, 0x2f, 0x1d, 0x7c, 0x17, 0x07, 0xbb, 0x75,
            ],
            n_entries: 739,
            n_products: 737,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0xc6, 0x57, 0x37, 0x5a, 0xd0, 0x48, 0x87, 0x5f, 0xbe, 0xac, 0x88, 0x4a, 0x5c, 0x6b, 0x38, 0x06,
                    0x3c, 0x1a, 0x8c, 0xec, 0x6f, 0x32, 0x70, 0x1c, 0xb6, 0xc0, 0x52, 0x27, 0xcd, 0x44, 0x0f, 0x48,
                ],
                n_entries: 1120,
                n_products: 737,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 48,
                n_layers: 48,
                layer_base: 1072,
                embd_entry: 737,
                eps: 9.999999974752427e-07,
                embd_scale: 1.0,
                trim_last: false,
                n_used: 8,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
            },
            prefix: INKLING_2_MINI_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0xc6, 0x57, 0x37, 0x5a, 0xd0, 0x48, 0x87, 0x5f, 0xbe, 0xac, 0x88, 0x4a, 0x5c, 0x6b, 0x38, 0x06,
                    0x3c, 0x1a, 0x8c, 0xec, 0x6f, 0x32, 0x70, 0x1c, 0xb6, 0xc0, 0x52, 0x27, 0xcd, 0x44, 0x0f, 0x48,
                ],
                n_entries: 1120,
                n_products: 737,
            },
            n_attn: 48,
            n_recur: 0,
            seq_heads: 8,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
        },
        decision: None,
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0xc1, 0xd3, 0x9a, 0xe1, 0x33, 0x9f, 0xf9, 0xbc, 0x90, 0xe1, 0x7e, 0x6d, 0xe0, 0x0d, 0xc9, 0x6f,
                0xd5, 0xba, 0x38, 0xa7, 0xb5, 0xb9, 0xdf, 0xa1, 0xd2, 0x8d, 0xac, 0xa3, 0x80, 0x51, 0x24, 0xb7,
            ],
            n_entries: 498,
            n_products: 496,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0xc9, 0xb9, 0x75, 0x56, 0x4b, 0x63, 0xa6, 0xbc, 0xfe, 0x2a, 0xd9, 0x6b, 0x19, 0x79, 0xd1, 0x27,
                    0xf9, 0x70, 0x05, 0x3a, 0xf4, 0xde, 0x12, 0xd1, 0x68, 0xdd, 0x16, 0x68, 0x28, 0x79, 0x4b, 0x63,
                ],
                n_entries: 690,
                n_products: 496,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
                n_layers: 64,
                layer_base: 626,
                embd_entry: 496,
                eps: 9.999999974752427e-07,
                embd_scale: 1.0,
                trim_last: true,
                n_used: 0,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
            },
            prefix: QWEN3_8_TURBO_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0x9a, 0xb9, 0x7c, 0xe8, 0x6a, 0x75, 0xe9, 0xa7, 0x92, 0x8a, 0x65, 0x21, 0x0c, 0x22, 0x0c, 0x19,
                    0x26, 0x6a, 0xf2, 0x51, 0x8e, 0xc2, 0x52, 0xe6, 0x0b, 0x08, 0x33, 0x5a, 0xdb, 0x2f, 0x7c, 0xc2,
                ],
                n_entries: 914,
                n_products: 496,
            },
            n_attn: 16,
            n_recur: 48,
            seq_heads: 48,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
        },
        decision: None,
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0x96, 0x36, 0x7d, 0xda, 0x94, 0x54, 0x5e, 0x09, 0xf2, 0x5a, 0x26, 0x01, 0x69, 0x1b, 0x9e, 0x97,
                0x87, 0x18, 0xa7, 0xb3, 0xdc, 0x01, 0xef, 0x8f, 0x3a, 0xf7, 0x82, 0x57, 0x3b, 0xce, 0x1e, 0xa9,
            ],
            n_entries: 571,
            n_products: 534,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0x81, 0xa0, 0x14, 0x3c, 0x03, 0xc7, 0x36, 0x70, 0x7a, 0x89, 0x5b, 0x2f, 0x8f, 0x2e, 0xc2, 0x4e,
                    0x17, 0x0e, 0x4d, 0xd4, 0x09, 0x36, 0xe6, 0x36, 0xf8, 0x30, 0x6c, 0x29, 0x2c, 0x09, 0xe8, 0x33,
                ],
                n_entries: 777,
                n_products: 534,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx { resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true, n_sel: 0, n_comp: 0, n_engram: 0, n_moe_out: 0,
                n_layers: 42,
                layer_base: 735,
                embd_entry: 569,
                eps: 9.999999974752427e-07,
                embd_scale: 1.0,
                trim_last: true,
                n_used: 8,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
            },
            prefix: LING_3_2_AIR_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0x1c, 0x39, 0x42, 0x16, 0x6b, 0x7c, 0x72, 0x9a, 0x24, 0xb3, 0x10, 0x0b, 0x9c, 0x8a, 0x16, 0x12,
                    0x0c, 0xe6, 0x59, 0x97, 0x75, 0xc5, 0xf5, 0x84, 0x31, 0xf2, 0x20, 0xb7, 0x92, 0x44, 0xa0, 0x1f,
                ],
                n_entries: 994,
                n_products: 534,
            },
            n_attn: 7,
            n_recur: 35,
            seq_heads: 32,
            n_sel: 0,
            n_comp: 0,
            n_engram: 0,
        },
        decision: None,
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0xc8, 0x5f, 0x9f, 0x00, 0xc1, 0xad, 0x0b, 0xb3, 0xce, 0x65, 0x20, 0xa5, 0x05, 0xed, 0xef, 0x75,
                0xbb, 0x24, 0x94, 0xf3, 0xcf, 0x3f, 0x3c, 0xed, 0x43, 0xa3, 0x82, 0x7b, 0xdb, 0xa1, 0x77, 0xc2,
            ],
            n_entries: 804,
            n_products: 768,
        },
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0xe2, 0x86, 0x98, 0x36, 0x1c, 0xe8, 0x8e, 0x4c, 0x42, 0x73, 0x4d, 0xf8, 0xab, 0xa4, 0x42, 0xbd,
                    0x1c, 0x26, 0xca, 0x1d, 0xfe, 0x26, 0x09, 0x17, 0x01, 0xcf, 0x16, 0x69, 0x7c, 0x74, 0x17, 0xf7,
                ],
                n_entries: 1124,
                n_products: 768,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx {
                resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true,
                n_layers: 45,
                layer_base: 1079,
                embd_entry: 802,
                eps: 9.999999747378752e-06,
                embd_scale: 1.0,
                trim_last: false,
                n_used: 8,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
                n_sel: 0,
                n_comp: 0,
                n_engram: 0,
                n_moe_out: 0,
            },
            prefix: GLM5_3_FLASH_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0xf6, 0xb1, 0xd9, 0xb2, 0x1f, 0xa5, 0x99, 0x4a, 0x31, 0x52, 0xe6, 0x51, 0x97, 0x24, 0x02, 0xf7,
                    0x35, 0x20, 0x9b, 0x7b, 0xe9, 0xbd, 0x0e, 0x3d, 0x9a, 0xc9, 0x71, 0xc8, 0x6a, 0xf7, 0xa2, 0x73,
                ],
                n_entries: 1372,
                n_products: 768,
            },
            n_attn: 11,
            n_recur: 34,
            seq_heads: 64,
            n_sel: 11,
            n_comp: 0,
            n_engram: 0,
        },
        decision: None,
    }),
    Some(TraceTierH18 {
        prefix_manifest: TraceManifest {
            m_t: [
                0x5d, 0x6d, 0xbd, 0x55, 0x9b, 0x8e, 0xbe, 0xc6, 0x6e, 0xdd, 0xf5, 0xf2, 0x7e, 0x09, 0x60, 0xb4,
                0xf1, 0x63, 0x5b, 0xc6, 0x67, 0x37, 0xf3, 0x87, 0xdc, 0x9c, 0x60, 0x3a, 0xc0, 0x92, 0x9c, 0xc1,
            ],
            n_entries: 548,
            n_products: 546,
        },
        // attention is active wherever this lineup is: the chain fields hold the attention manifest
        chain: TraceChain {
            manifest: TraceManifest {
                m_t: [
                    0xe8, 0x96, 0x97, 0xa3, 0xa8, 0x50, 0x86, 0xd4, 0x90, 0x85, 0xd8, 0x20, 0x43, 0x78, 0xa1, 0xc0,
                    0x2a, 0x47, 0x9a, 0x86, 0x26, 0x97, 0x27, 0x0c, 0x32, 0xcf, 0x40, 0xad, 0x78, 0xb0, 0x0e, 0x98,
                ],
                n_entries: 962,
                n_products: 546,
            },
            ctx: keryx_verifiable_inference::chain::ChainCtx {
                resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true,
                n_layers: 40,
                layer_base: 832,
                embd_entry: 546,
                eps: 9.999999682655225e-21,
                embd_scale: 1.0,
                trim_last: false,
                n_used: 6,
                n_attn: 0,
                n_recur: 0,
                seq_heads: 0,
                n_sel: 0,
                n_comp: 0,
                n_engram: 0,
                n_moe_out: 0,
            },
            prefix: DEEPSEEK41_PREFIX,
        },
        attn: TraceNext {
            manifest: TraceManifest {
                m_t: [
                    0xe8, 0x96, 0x97, 0xa3, 0xa8, 0x50, 0x86, 0xd4, 0x90, 0x85, 0xd8, 0x20, 0x43, 0x78, 0xa1, 0xc0,
                    0x2a, 0x47, 0x9a, 0x86, 0x26, 0x97, 0x27, 0x0c, 0x32, 0xcf, 0x40, 0xad, 0x78, 0xb0, 0x0e, 0x98,
                ],
                n_entries: 962,
                n_products: 546,
            },
            n_attn: 40,
            n_recur: 0,
            seq_heads: 1,
            n_sel: 9,
            n_comp: 4,
            n_engram: 2,
        },
        decision: None,
    }),
];

/// Audit rules of a tier: the verifier context, the prefix context under the prefix rule, the
/// chain context under stage 2, and whether every traced response is audited.
#[derive(Clone, Debug)]
pub struct TraceRules {
    pub ctx: keryx_verifiable_inference::verify::TierCtx,
    pub prefix: Option<TracePrefix>,
    pub chain: Option<keryx_verifiable_inference::chain::ChainCtx>,
    pub audit_all: bool,
    /// An audit also needs the attention opening of the response.
    pub attention: bool,
    /// An audit also needs the decision opening of the response.
    pub decision: Option<keryx_verifiable_inference::decision::DecisionCtx>,
    /// The stage-2 trace piece may come in parts.
    pub chain_parts: bool,
}

impl TraceRules {
    /// The rules with their H19 changes, for a request accepted at/after `h19_activation`.
    pub fn with_h19(mut self, active: bool) -> Self {
        if let Some(chain) = &mut self.chain {
            chain.output_role_feed = active;
        }
        self
    }

    /// The rules with the links of the drawn slot, for a request accepted at/after `trace_slot_activation`.
    pub fn with_slot_links(mut self, active: bool) -> Self {
        if let Some(chain) = &mut self.chain {
            chain.slot_links |= active;
        }
        self
    }

    /// The rules of `tier` in `lineup` with their Ignition changes, for a request accepted
    /// at/after `ignition_activation`.
    pub fn with_ignition(mut self, tier: u8, lineup: Lineup, active: bool) -> Self {
        if let (true, Some(chain), Some(t)) = (active, &mut self.chain, lineup.tiers().get(tier as usize)) {
            if lineup.published_model(tier).is_none() {
                (chain.resid_rms_min, chain.resid_rms_max) = resid_rms_ignition(&t.model_id);
            }
        }
        self
    }
}

/// Trace data of the models H19 adds to the lineup.
static TRACE_MODELS_H19: &[([u8; 32], TraceTierH18)] = &[
    (
        GEMMA_4_26B_A4B_SMALL_MODEL_ID,
        TraceTierH18 {
            prefix_manifest: TraceManifest {
                m_t: [
                    0x58, 0x3d, 0x46, 0x4c, 0x2d, 0x97, 0x31, 0xc8, 0x8d, 0xcd, 0xbf, 0x23, 0x1f, 0xf4, 0xeb, 0x27,
                    0x2d, 0x1c, 0x33, 0x48, 0x8f, 0xed, 0x81, 0x1f, 0xec, 0xd7, 0xcb, 0x10, 0x49, 0x66, 0x3c, 0x71,
                ],
                n_entries: 268,
                n_products: 266,
            },
            chain: TraceChain {
                manifest: TraceManifest {
                    m_t: [
                        0xb6, 0xd1, 0xb9, 0x70, 0x31, 0x1c, 0x7c, 0x9f, 0xbd, 0xfb, 0x55, 0x4c, 0xd8, 0x4f, 0x3b, 0x02,
                        0x95, 0x11, 0xc1, 0x8e, 0x5e, 0x1b, 0x36, 0xd8, 0x04, 0x21, 0x09, 0xce, 0x42, 0xde, 0x2c, 0xfe,
                    ],
                    n_entries: 598,
                    n_products: 266,
                },
                ctx: keryx_verifiable_inference::chain::ChainCtx {
                    resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false,
                    recur_out_f16: true,
                    n_sel: 0,
                    n_comp: 0,
                    n_engram: 0,
                    n_moe_out: 30,
                    n_layers: 30,
                    layer_base: 568,
                    embd_entry: 266,
                    eps: 9.999999974752427e-07,
                    embd_scale: 53.06599807739258,
                    trim_last: true,
                    n_used: 8,
                    n_attn: 0,
                    n_recur: 0,
                    seq_heads: 0,
                },
                prefix: GEMMA_4_26B_A4B_PREFIX,
            },
            attn: TraceNext {
                manifest: TraceManifest {
                    m_t: [
                        0x2f, 0x8f, 0x2c, 0x52, 0x78, 0x64, 0x3f, 0xf2, 0x80, 0xd3, 0x9a, 0x6f, 0xd8, 0xea, 0xf1, 0xca,
                        0xb2, 0x0b, 0xb8, 0xcb, 0xee, 0xe2, 0x85, 0xdb, 0x8d, 0x4e, 0x49, 0x1a, 0xc6, 0x70, 0x14, 0x21,
                    ],
                    n_entries: 659,
                    n_products: 266,
                },
                n_attn: 30,
                n_recur: 0,
                seq_heads: 8,
                n_sel: 0,
                n_comp: 0,
                n_engram: 0,
            },
            decision: None,
        },
    ),
    (
        CERNO_27B_MODEL_ID,
        TraceTierH18 {
            prefix_manifest: TraceManifest {
                m_t: [
                    0xf0, 0x92, 0x63, 0x38, 0xe7, 0x9c, 0xfc, 0x19, 0xb1, 0xe8, 0x53, 0x5a, 0xb0, 0x7f, 0xdc, 0x1e,
                    0xc8, 0x91, 0x0a, 0x61, 0xa6, 0x15, 0xcc, 0x40, 0x82, 0xe7, 0x04, 0xe6, 0xe9, 0x7e, 0x8e, 0xb8,
                ],
                n_entries: 499,
                n_products: 497,
            },
            chain: TraceChain {
                manifest: TraceManifest {
                    m_t: [
                        0xdd, 0xea, 0xfc, 0x0c, 0x94, 0x34, 0xa1, 0xcd, 0x4b, 0x18, 0xc5, 0x56, 0xde, 0x31, 0x95, 0xdc,
                        0x89, 0x7f, 0xda, 0x20, 0x6a, 0x45, 0x73, 0xb6, 0xe2, 0x46, 0xf3, 0xeb, 0x92, 0xea, 0xfa, 0xb1,
                    ],
                    n_entries: 691,
                    n_products: 497,
                },
                ctx: keryx_verifiable_inference::chain::ChainCtx {
                    resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false,
                    recur_out_f16: true,
                    n_sel: 0,
                    n_comp: 0,
                    n_engram: 0,
                    n_moe_out: 0,
                    n_layers: 64,
                    layer_base: 627,
                    embd_entry: 497,
                    eps: 9.999999974752427e-07,
                    embd_scale: 1.0,
                    trim_last: true,
                    n_used: 0,
                    n_attn: 0,
                    n_recur: 0,
                    seq_heads: 0,
                },
                prefix: CERNO_27B_PREFIX,
            },
            attn: TraceNext {
                manifest: TraceManifest {
                    m_t: [
                        0x60, 0x9f, 0xc4, 0xda, 0x29, 0x2c, 0xfa, 0x06, 0x19, 0xc1, 0xc2, 0xe7, 0xa4, 0x6f, 0x9c, 0x07,
                        0xaa, 0x6a, 0x72, 0x4c, 0x56, 0x80, 0x3e, 0x08, 0xfb, 0x35, 0x35, 0x67, 0xf8, 0x62, 0x11, 0x12,
                    ],
                    n_entries: 915,
                    n_products: 497,
                },
                n_attn: 16,
                n_recur: 48,
                seq_heads: 48,
                n_sel: 0,
                n_comp: 0,
                n_engram: 0,
            },
            decision: Some(keryx_verifiable_inference::decision::DecisionCtx {
                head_rank: 496,
                marker_tok: keryx_verifiable_inference::manifest::NONE,
                pointer_tok: 318,
                labels: &GLIDE_9B_LABELS,
            }),
        },
    ),
    (
        INKLING_2_MINI_Q6_MODEL_ID,
        TraceTierH18 {
            prefix_manifest: TraceManifest {
                m_t: [
                    0x90, 0x86, 0x5e, 0xa6, 0xad, 0x46, 0x3d, 0xc4, 0x37, 0xc9, 0x5b, 0x9c, 0x98, 0x70, 0xe0, 0x10,
                    0x0f, 0x59, 0x72, 0x26, 0xe8, 0x8c, 0x8e, 0x85, 0x3f, 0xc1, 0x48, 0x6c, 0x0a, 0xc9, 0x77, 0x29,
                ],
                n_entries: 739,
                n_products: 737,
            },
            chain: TraceChain {
                manifest: TraceManifest {
                    m_t: [
                        0x2b, 0xfa, 0x13, 0x00, 0xd2, 0x43, 0x41, 0x7a, 0x08, 0xa5, 0x2e, 0x69, 0x75, 0x77, 0x50, 0x0f,
                        0x76, 0xdf, 0x99, 0xe8, 0x65, 0x4a, 0x41, 0xeb, 0xc1, 0xa9, 0x30, 0xd6, 0xde, 0xbb, 0x76, 0x3d,
                    ],
                    n_entries: 1120,
                    n_products: 737,
                },
                ctx: keryx_verifiable_inference::chain::ChainCtx {
                    resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false,
                    recur_out_f16: true,
                    n_sel: 0,
                    n_comp: 0,
                    n_engram: 0,
                    n_moe_out: 48,
                    n_layers: 48,
                    layer_base: 1072,
                    embd_entry: 737,
                    eps: 9.999999974752427e-07,
                    embd_scale: 1.0,
                    trim_last: false,
                    n_used: 8,
                    n_attn: 0,
                    n_recur: 0,
                    seq_heads: 0,
                },
                prefix: INKLING_2_MINI_PREFIX,
            },
            attn: TraceNext {
                manifest: TraceManifest {
                    m_t: [
                        0x2b, 0xfa, 0x13, 0x00, 0xd2, 0x43, 0x41, 0x7a, 0x08, 0xa5, 0x2e, 0x69, 0x75, 0x77, 0x50, 0x0f,
                        0x76, 0xdf, 0x99, 0xe8, 0x65, 0x4a, 0x41, 0xeb, 0xc1, 0xa9, 0x30, 0xd6, 0xde, 0xbb, 0x76, 0x3d,
                    ],
                    n_entries: 1120,
                    n_products: 737,
                },
                n_attn: 48,
                n_recur: 0,
                seq_heads: 8,
                n_sel: 0,
                n_comp: 0,
                n_engram: 0,
            },
            decision: None,
        },
    ),
    (
        QWEN4_35B_A3B_MODEL_ID,
        TraceTierH18 {
            prefix_manifest: TraceManifest {
                m_t: [
                    0x81, 0xff, 0xf6, 0x7b, 0xa3, 0x28, 0xce, 0x62, 0xd2, 0x64, 0x0c, 0x9b, 0xdc, 0x50, 0x66, 0x4e,
                    0x4b, 0xd6, 0xe4, 0xc5, 0x6c, 0x3b, 0xbf, 0xa9, 0xf5, 0xc6, 0x97, 0xa9, 0xc0, 0x43, 0x26, 0x1d,
                ],
                n_entries: 921,
                n_products: 555,
            },
            chain: TraceChain {
                manifest: TraceManifest {
                    m_t: [
                        0x81, 0xff, 0xf6, 0x7b, 0xa3, 0x28, 0xce, 0x62, 0xd2, 0x64, 0x0c, 0x9b, 0xdc, 0x50, 0x66, 0x4e,
                        0x4b, 0xd6, 0xe4, 0xc5, 0x6c, 0x3b, 0xbf, 0xa9, 0xf5, 0xc6, 0x97, 0xa9, 0xc0, 0x43, 0x26, 0x1d,
                    ],
                    n_entries: 921,
                    n_products: 555,
                },
                ctx: keryx_verifiable_inference::chain::ChainCtx {
                    resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false,
                    recur_out_f16: true,
                    n_sel: 0,
                    n_comp: 0,
                    n_engram: 0,
                    n_moe_out: 0,
                    n_layers: 40,
                    layer_base: 717,
                    embd_entry: 555,
                    eps: 9.999999974752427e-07,
                    embd_scale: 1.0,
                    trim_last: true,
                    n_used: 8,
                    n_attn: 0,
                    n_recur: 0,
                    seq_heads: 0,
                },
                prefix: QWEN4_35B_A3B_PREFIX,
            },
            attn: TraceNext {
                manifest: TraceManifest {
                    m_t: [
                        0x81, 0xff, 0xf6, 0x7b, 0xa3, 0x28, 0xce, 0x62, 0xd2, 0x64, 0x0c, 0x9b, 0xdc, 0x50, 0x66, 0x4e,
                        0x4b, 0xd6, 0xe4, 0xc5, 0x6c, 0x3b, 0xbf, 0xa9, 0xf5, 0xc6, 0x97, 0xa9, 0xc0, 0x43, 0x26, 0x1d,
                    ],
                    n_entries: 921,
                    n_products: 555,
                },
                n_attn: 10,
                n_recur: 30,
                seq_heads: 32,
                n_sel: 11,
                n_comp: 0,
                n_engram: 1,
            },
            decision: None,
        },
    ),
    (
        DEEPSEEK_V4_1_FLASH_1214_MODEL_ID,
        TraceTierH18 {
            prefix_manifest: TraceManifest {
                m_t: [
                    0x8b, 0x68, 0x59, 0x90, 0x76, 0x8b, 0x9c, 0x03, 0x85, 0x9c, 0xa0, 0x92, 0x5d, 0xe7, 0xf4, 0xc9,
                    0x37, 0x21, 0x02, 0xaa, 0xf3, 0xfb, 0x41, 0x9e, 0x7e, 0x64, 0x54, 0x07, 0x56, 0xc0, 0x5e, 0x34,
                ],
                n_entries: 548,
                n_products: 546,
            },
            // attention is active wherever this lineup is: the chain fields hold the attention manifest
            chain: TraceChain {
                manifest: TraceManifest {
                    m_t: [
                        0x1e, 0x4a, 0xec, 0x54, 0x9e, 0xd8, 0x3f, 0xcc, 0x3a, 0x20, 0x16, 0xfd, 0x8e, 0x8a, 0x02, 0xbd,
                        0xcc, 0xa8, 0xa0, 0x43, 0xd3, 0x77, 0x37, 0xcf, 0x05, 0xa2, 0xb4, 0xca, 0xba, 0xe7, 0x4a, 0xa1,
                    ],
                    n_entries: 962,
                    n_products: 546,
                },
                ctx: keryx_verifiable_inference::chain::ChainCtx {
                    resid_rms_min: keryx_verifiable_inference::chain::RESID_RMS_MIN, resid_rms_max: keryx_verifiable_inference::chain::RESID_RMS_MAX, output_role_feed: false, slot_links: false, recur_out_f16: true,
                    n_layers: 40,
                    layer_base: 832,
                    embd_entry: 546,
                    eps: 9.999999682655225e-21,
                    embd_scale: 1.0,
                    trim_last: false,
                    n_used: 6,
                    n_attn: 0,
                    n_recur: 0,
                    seq_heads: 0,
                    n_sel: 0,
                    n_comp: 0,
                    n_engram: 0,
                    n_moe_out: 0,
                },
                prefix: DEEPSEEK41_PREFIX,
            },
            attn: TraceNext {
                manifest: TraceManifest {
                    m_t: [
                        0x1e, 0x4a, 0xec, 0x54, 0x9e, 0xd8, 0x3f, 0xcc, 0x3a, 0x20, 0x16, 0xfd, 0x8e, 0x8a, 0x02, 0xbd,
                        0xcc, 0xa8, 0xa0, 0x43, 0xd3, 0x77, 0x37, 0xcf, 0x05, 0xa2, 0xb4, 0xca, 0xba, 0xe7, 0x4a, 0xa1,
                    ],
                    n_entries: 962,
                    n_products: 546,
                },
                n_attn: 40,
                n_recur: 0,
                seq_heads: 1,
                n_sel: 9,
                n_comp: 4,
                n_engram: 2,
            },
            decision: None,
        },
    ),
];

/// Lower and upper RMS bounds of the residuals of `model_id` from `ignition_activation`.
fn resid_rms_ignition(model_id: &[u8; 32]) -> (f64, f64) {
    use keryx_verifiable_inference::chain::{RESID_RMS_MAX, RESID_RMS_MIN};
    match *model_id {
        GLM_5_3_FLASH_MODEL_ID => (1e-4, RESID_RMS_MAX),
        DEEPSEEK_V4_1_FLASH_1214_MODEL_ID => (RESID_RMS_MIN, 32_768.0),
        _ => (RESID_RMS_MIN, RESID_RMS_MAX),
    }
}

/// Trace data of `tier` from H18: it follows the model, whatever tier the model serves.
fn trace_tier(tier: u8, lineup: Lineup) -> Option<TraceTierH18> {
    let model = lineup.tiers().get(tier as usize)?.model_id;
    if let Some((_, trace)) = TRACE_MODELS_H19.iter().find(|(m, _)| *m == model) {
        return Some(trace.clone());
    }
    let index = POM_TIERS_H18.iter().position(|t| t.model_id == model)?;
    TRACE_TIERS_H18.get(index)?.clone()
}

/// Audit rules of `tier` in `lineup`; `prefix` selects the prefix rule and its manifests,
/// `chain` stage 2 and its manifests, `attention` the attention manifests of the tiers that have one.
pub fn trace_rules(tier: u8, prefix: bool, audit_all: bool, chain: bool, attention: bool, lineup: Lineup) -> Option<TraceRules> {
    if let Some(m) = lineup.published_model(tier) {
        return (chain && attention).then(|| TraceRules {
            ctx: m.tier_ctx(),
            prefix: Some(m.prefix.clone()),
            chain: Some(m.chain.clone()),
            audit_all,
            attention: true,
            decision: m.decision,
            chain_parts: true,
        });
    }
    let h18 = match lineup {
        Lineup::H18 | Lineup::H19 | Lineup::Published(_) => Some(trace_tier(tier, lineup)?),
        Lineup::H14 => None,
    };
    let t = lineup.tiers().get(tier as usize)?;
    if chain {
        let (mut c, next) = match &h18 {
            Some(h) => (h.chain.clone(), Some(h.attn)),
            None => (TRACE_CHAINS_H15.get(tier as usize)?.clone()?, *TRACE_ATTN_H_NEXT.get(tier as usize)?),
        };
        let attn = if attention { next } else { None };
        if let Some(n) = &attn {
            c.manifest = n.manifest;
            c.ctx.n_attn = n.n_attn;
            c.ctx.n_recur = n.n_recur;
            c.ctx.seq_heads = n.seq_heads;
            c.ctx.n_sel = n.n_sel;
            c.ctx.n_comp = n.n_comp;
            c.ctx.n_engram = n.n_engram;
        }
        let ctx = keryx_verifiable_inference::verify::TierCtx {
            r_t: t.root,
            n_chunks: t.chunks,
            m_t: c.manifest.m_t,
            n_entries: c.manifest.n_entries,
            n_products: c.manifest.n_products,
        };
        let decision = h18.as_ref().and_then(|h| h.decision);
        return Some(TraceRules { ctx, prefix: Some(c.prefix), chain: Some(c.ctx), audit_all, attention: attn.is_some(), decision, chain_parts: h18.is_some() });
    }
    let m = match &h18 {
        Some(h) if prefix => h.prefix_manifest,
        Some(_) => return None,
        None => (*(if prefix { &TRACE_MANIFESTS_PREFIX } else { &TRACE_MANIFESTS_H14 }).get(tier as usize)?)?,
    };
    let ctx = keryx_verifiable_inference::verify::TierCtx {
        r_t: t.root,
        n_chunks: t.chunks,
        m_t: m.m_t,
        n_entries: m.n_entries,
        n_products: m.n_products,
    };
    let prefix = match (&h18, prefix) {
        (_, false) => None,
        (Some(h), true) => Some(h.chain.prefix.clone()),
        (None, true) => Some(TRACE_PREFIXES.get(tier as usize)?.clone()?),
    };
    Some(TraceRules { ctx, prefix, chain: None, audit_all, attention: false, decision: None, chain_parts: false })
}

/// Context floor of each tier of the H14 lineup, in tokens: the context a responder is held to.
/// Must equal the miner's `ctx_floor` per model.
pub const CONTEXT_FLOORS_H14: [u32; 5] = [8_192, 32_768, 32_768, 32_768, 32_768];

/// Context floor of each `POM_TIERS_H18` tier, in tokens.
pub const CONTEXT_FLOORS_H18: &[u32] = &[32_768, 32_768, 32_768, 32_768, 32_768, 32_768, 32_768, 32_768];

const _: () = assert!(CONTEXT_FLOORS_H18.len() == POM_TIERS_H18.len());

/// Context floor of each tier from `h19_activation`, in tokens.
pub const CONTEXT_FLOORS_H19: &[u32] = &[65_536; H19_TIER_COUNT];

/// Largest sealed prompt sent in parts from `ignition_activation`, whatever its model, in bytes.
pub const MAX_SPLIT_PROMPT_LEN_IGNITION: usize = 2 * 65_536;

const _: () = assert!(CONTEXT_FLOORS_H19.len() == H19_TIER_COUNT);

/// Positions the chat template and the request prefix add to a prompt, at most.
pub const CONTEXT_OVERHEAD_TOKENS: u32 = 512;

/// Context floor of `tier`, in tokens.
pub fn context_floor(tier: u8, lineup: Lineup) -> Option<u32> {
    let floors: &[u32] = match lineup {
        Lineup::H14 => &CONTEXT_FLOORS_H14,
        Lineup::H18 => CONTEXT_FLOORS_H18,
        Lineup::H19 | Lineup::Published(_) => CONTEXT_FLOORS_H19,
    };
    floors.get(tier as usize).copied()
}

/// Longest prompt, in bytes, sure to fit the context floor of `tier` under `max_tokens`: a
/// token spans at least one byte.
pub fn safe_prompt_len(tier: u8, max_tokens: u32, lineup: Lineup) -> Option<u32> {
    Some(context_floor(tier, lineup)?.saturating_sub(max_tokens.saturating_add(CONTEXT_OVERHEAD_TOKENS)))
}

/// Largest sealed prompt a request to `model_id` may send in parts: two bytes per token of the
/// tier context floor.
pub fn max_split_prompt_len_h19(model_id: &[u8; 32], lineup: Lineup) -> Option<usize> {
    let tier = lineup.tiers().iter().position(|t| t.model_id == *model_id)?;
    Some(2 * context_floor(tier as u8, Lineup::H19)? as usize)
}

/// Whether a traced prompt of `n_prompt` positions fits the context floor of `tier` with its
/// `max_tokens` budget.
pub fn prompt_fits_floor(tier: u8, n_prompt: u32, max_tokens: u32, lineup: Lineup) -> bool {
    context_floor(tier, lineup).is_some_and(|floor| n_prompt.saturating_add(max_tokens) <= floor)
}

/// Tier lineup of the service ledger and the provider queries: the set of `lineup` from H18, else
/// the H14 set once `private_inference_activation` is live, else the H6 set.
pub fn service_tiers(private_inference_active: bool, lineup: Lineup) -> &'static [crate::pom::PomTier] {
    if lineup != Lineup::H14 {
        lineup.tiers()
    } else if private_inference_active {
        POM_TIERS_H14
    } else {
        POM_TIERS_H6
    }
}

/// Possession anchors for a block at `daa_score`: the set of `lineup` from H18, the
/// H14 set once `private_inference_activation` is live, else the H6 set, else the H5 set once `h5_activation` is live (tier-0 model swap),
/// else the H4 candle-free set, else the 5-tier H2 set once `very_light_activation`, else the
/// legacy 4-tier set. The choice MUST be made per block from that block's own DAA (never
/// frozen) — an archival/IBD node recomputing an older block under a newer scheme would validate
/// against the wrong anchors and reject the chain.
pub fn pom_tiers(
    lineup: Lineup,
    private_inference_active: bool,
    pom_v3_active: bool,
    h5_active: bool,
    coin_age_active: bool,
    very_light_active: bool,
) -> &'static [crate::pom::PomTier] {
    if lineup != Lineup::H14 {
        lineup.tiers()
    } else if private_inference_active {
        POM_TIERS_H14
    } else if pom_v3_active {
        POM_TIERS_H6
    } else if h5_active {
        POM_TIERS_H5
    } else if coin_age_active {
        POM_TIERS_H4
    } else if very_light_active {
        POM_TIERS_H2
    } else {
        POM_TIERS
    }
}

/// Tier-reward — multiplier in basis points applied to the *immediate miner cut* (the 75 %
/// paid at once, after the R&D and escrow cuts) of a block's subsidy, indexed by the block's
/// cryptographically-proven PoM tier (`PomProof::tier`, the slice position in `POM_TIERS`).
/// Heavier model ⇒ larger share kept. The un-earned delta is burned (see the coinbase manager),
/// so the total block reward, the R&D cut and the escrow cut are untouched. The top tier is the
/// 100 % reference. Gated by `pom_activation` (a proven tier only exists under PoM).
///
/// 6-point steps: a compromise between the bench-justified 10-point spread (the PoM walk hashrate is
/// near-flat across tiers — ~5 % drop over an 8× model-size range on a 3090 — so a small step barely
/// beats the dip; see KERYX-KRX/tier_reward_bench.md) and the need to soften the *multiplicative*
/// compound now that tier-reward and holder-reward co-activate at the same mainnet H. The combined
/// miner cut is `tier_bps × ratio_bps`, so a 10-point tier floor stacked on the 40 % holder floor
/// dropped the worst case to 28 %; 6-point steps lift the tier floor to 82 % (worst case ≈ 33 %) while
/// keeping each tier-up worth a meaningful ~+6-7 %.
///   0  Gemma-3-4B        --light       -18%
///   1  Dolphin-Llama3-8B default       -12%
///   2  Qwen3-32B         --high         -6%
///   3  Llama-3.3-70B     --very-high     0%
pub const TIER_REWARD_BPS: [u64; 4] = [8_200, 8_800, 9_400, 10_000];

/// Post-H2 (5-tier) tier-reward schedule, gated by `very_light_activation`. 8-point steps with the
/// 70B-Q2 as the 100 % top, so `--very-light` (Qwen3-1.7B) bottoms out at −32 %: smallest model ⇒
/// weakest possession ⇒ lowest reward, deliberately steep to discourage low-effort farming of the
/// entry tier. Wider than the legacy 4-tier 6-point spread — the H2 curve re-spaces all five tiers.
///   0  Qwen3-1.7B        --very-light  -32%
///   1  Gemma-3-4B        --light       -24%
///   2  Dolphin-Llama3-8B default       -16%
///   3  Qwen3-32B         --high         -8%
///   4  Llama-3.3-70B-Q2  --very-high     0%
pub const TIER_REWARD_BPS_H2: [u64; 5] = [6_800, 7_600, 8_400, 9_200, 10_000];

/// H6 (5-tier) tier-reward schedule, gated by `pom_v3_activation`. Widens the H2 8-point steps to
/// 10-point steps with the top tier still the 100 % reference, so the entry tier bottoms out at
/// −40 % (vs −32 % under H2): a steeper possession gradient across the H6 lineup. Same five tiers,
/// so the coinbase decode and every per-tier mechanism are unchanged.
///   0  Qwen3.5-9B    -40%
///   1  GLM-4-9B      -30%
///   2  Gemma-4-12B   -20%
///   3  Qwen3.6-27B   -10%
///   4  Kimi-48B        0%
pub const TIER_REWARD_BPS_H6: [u64; 5] = [6_000, 7_000, 8_000, 9_000, 10_000];

/// H18 (8-tier) tier-reward schedule, gated by `h18_activation`. A value above the divisor pays
/// its excess from the tier reserve, which collects the shortfall of the values below it.
pub const TIER_REWARD_BPS_H18: [u64; H18_TIER_COUNT] = [4_500, 6_000, 7_500, 8_500, 9_500, 25_000, 28_000, 54_000];

/// H19 (9-tier) tier-reward schedule, gated by `h19_activation`.
pub const TIER_REWARD_BPS_H19: [u64; H19_TIER_COUNT] = [2_500, 4_000, 5_500, 6_000, 9_500, 20_000, 35_000, 40_000, 120_000];

/// Tier-reward schedule from `ignition_activation` until the first one published on chain.
pub const TIER_REWARD_BPS_IGNITION: [u64; H19_TIER_COUNT] = [2_500, 4_000, 5_500, 6_000, 7_000, 8_500, 35_000, 36_000, 90_000];

/// Ceiling of the tier reserve before `ignition_activation`, in sompi; inflow above it is burned.
pub const TIER_RESERVE_CAP_SOMPI: u64 = 360_000 * crate::constants::SOMPI_PER_KASPA;

/// Rules of the tier reserve for a block, chosen from its own DAA score.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierReserveRule {
    /// Ceiling above which inflow is burned, if any.
    pub cap: Option<u64>,
    /// The part of a miner cut its holder ratio withholds feeds the reserve instead of the burn.
    pub keeps_ratio_shortfall: bool,
}

pub const TIER_RESERVE_RULE_H18: TierReserveRule =
    TierReserveRule { cap: Some(TIER_RESERVE_CAP_SOMPI), keeps_ratio_shortfall: false };

pub const TIER_RESERVE_RULE_IGNITION: TierReserveRule = TierReserveRule { cap: None, keeps_ratio_shortfall: true };

/// Chain blocks over which the tier excess average of the reserve is taken.
pub const TIER_RESERVE_AVERAGE_BLOCKS: u64 = 3_000;

/// Chain blocks of average excess the reserve must hold for draws to be paid in full.
pub const TIER_RESERVE_HORIZON_BLOCKS: u64 = 600;

/// Tier-reward schedule for a block at `daa_score`: H19 once `h19_activation` is live (9 tiers), 8-tier H18 once `h18_activation` is live,
/// 5-tier H6 once `pom_v3_activation` is live, 5-tier H2 once `very_light_activation`, legacy
/// 4-tier before. Chosen per block from that block's own DAA (never frozen) — same gating
/// discipline as `pom_tiers`, so archival/IBD recomputation of older blocks stays canonical.
pub fn tier_reward_bps(very_light_active: bool, pom_v3_active: bool, h18_active: bool, h19_active: bool) -> &'static [u64] {
    if h19_active {
        &TIER_REWARD_BPS_H19
    } else if h18_active {
        &TIER_REWARD_BPS_H18
    } else if pom_v3_active {
        &TIER_REWARD_BPS_H6
    } else if very_light_active {
        &TIER_REWARD_BPS_H2
    } else {
        &TIER_REWARD_BPS
    }
}

/// Basis-points divisor for `TIER_REWARD_BPS` (= the top-tier 100 % reference).
pub const TIER_REWARD_BPS_DIVISOR: u64 = 10_000;

/// Ratio-reward — holder-weighted multiplier (bps) applied to the *immediate miner cut*, indexed
/// by the holder ratio `balance ÷ windowed_production` (see `ratio_reward_bps`). It clones the
/// tier-reward machinery but swaps the proven model-tier input for a ratio bucket computed by the
/// node from chain state (no miner input). The un-earned delta is burned, so the total reward, the
/// R&D cut and the escrow cut are untouched. When the tier-reward is also active the two factors
/// **compound** multiplicatively on the miner cut. Gated by `ratio_reward_activation`.
///
/// 6 brackets, brutal, floor 40 %: a miner holding < 1 window of its own production (a dumper)
/// keeps 40 %; holding ~1 month of production keeps 100 %. See KERYX-KRX/ratio_reward_spec.md.
pub const RATIO_REWARD_BPS: [u64; 6] = [4_000, 5_200, 6_400, 7_600, 8_800, 10_000];

/// Basis-points divisor for `RATIO_REWARD_BPS` (= the top-bracket 100 % reference).
pub const RATIO_REWARD_BPS_DIVISOR: u64 = 10_000;

/// Bracket entry thresholds, expressed as integer multiples of windowed production. Bracket `i`
/// is reached when `balance >= RATIO_REWARD_THRESHOLDS[i] * windowed_production`. Must be sorted
/// ascending and start at 0 (bracket 0 always reachable). Reading: 0/1/3/7/15/30 windows held.
pub const RATIO_REWARD_THRESHOLDS: [u64; 6] = [0, 1, 3, 7, 15, 30];

/// Ratio-reward v2 — recalibrated bracket table, gated by `coin_age_activation` (bundled into H4,
/// one hardfork instead of two): higher floor (50 % instead of 40 %, less burn overall) and a
/// gentler 9-step ramp to 100 % over 90 days. Deliberately stays within 0-100 % — a bracket above
/// 100 % would let the ratio bonus compensate the tier-reward penalty, which was rejected: it
/// would let a miner with the hardware for a big tier deliberately run a small one and, given
/// enough patience, still reach full reward — undermining the tier-reward's entire purpose
/// (rewarding real model capacity). See KERYX-KRX/ratio_reward_spec.md (v2 addendum).
pub const RATIO_REWARD_BPS_V2: [u64; 9] = [5_000, 5_500, 6_000, 6_500, 7_000, 7_500, 8_000, 9_000, 10_000];

/// Bracket entry thresholds for `RATIO_REWARD_BPS_V2`, same semantics as `RATIO_REWARD_THRESHOLDS`
/// (integer multiples of windowed production; 1 window = 24h at 10 BPS today). Reading:
/// 0/3/7/15/30/45/60/75/90 days held.
pub const RATIO_REWARD_THRESHOLDS_V2: [u64; 9] = [0, 3, 7, 15, 30, 45, 60, 75, 90];

/// Ratio-reward v3 bracket table, gated by `ratio_reward_v3_activation`: 5 % with nothing held,
/// 10 % at 10 days of production held, then +10 % every 10 days to 80 % at 80 days, then +5 %
/// every 10 days, 100 % at 120 days.
pub const RATIO_REWARD_BPS_V3: [u64; 13] =
    [500, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000, 8_000, 8_500, 9_000, 9_500, 10_000];

/// Bracket entry thresholds for `RATIO_REWARD_BPS_V3`, same semantics as `RATIO_REWARD_THRESHOLDS_V2`.
pub const RATIO_REWARD_THRESHOLDS_V3: [u64; 13] = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];

/// H19 bracket entry thresholds for `RATIO_REWARD_BPS_V3`, gated by `h19_activation`.
pub const RATIO_REWARD_THRESHOLDS_H19: [u64; 13] = [0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240];

/// Length (in blocks) of the trailing window over which a payout address's production (coinbase
/// earned) is summed. 24h at 10 BPS = 864_000 blocks. HARD CONSTRAINT: must stay `< pruning_depth`
/// (~30h) so the window always falls inside retained history and is reconstructible on IBD.
///
/// PRE-H3 ONLY. This window was applied in SELECTED-CHAIN block units, but the chain advances at
/// ~2.2 chain blocks/s (mergesets absorb the 10 BPS DAG width), so "24h" was really ~4.6 real
/// days — and drifting with mergeset size. Superseded at `pom_level_activation` by
/// [`RATIO_REWARD_WINDOW_DAA`].
pub const RATIO_REWARD_WINDOW: u64 = 864_000;

/// H3 ratio-reward window, in DAA score (true block count): 24h at 10 BPS = 864_000 DAA, a FIXED
/// real-time duration regardless of mergeset width. Used for blocks at/after `pom_level_activation`
/// together with per-blue production accounting (production = the base cuts of every PAID mergeset
/// blue, the exact mirror of coinbase payment — replacing the selected-chain-only accounting whose
/// ~1.7× connectivity bias and 4.6-day effective window drifted from the spec). The spec reading
/// "top bracket = 30 days of production held" is exact again. HARD CONSTRAINT: spans far less
/// selected-chain depth than the legacy window (~190k chain blocks), comfortably inside pruning.
pub const RATIO_REWARD_WINDOW_DAA: u64 = 864_000;

/// Coin-age (holder-reward v3) maturity period, in DAA score: 24h at 10 BPS. A coin younger
/// than this counts toward the ratio numerator at the linear prorata of its age (`v·age/W`);
/// at/after it, at its full face value. Set equal to the production window: 24h of holding is
/// enough to break bracket-farming by address hopping, while keeping the maturity ramp short so
/// normal holders are not over-penalised. See
/// KERYX-KRX/coin_age_holder_reward_spec.md §2/§9. Used at/after `coin_age_activation`.
pub const COIN_AGE_MATURITY_W: u64 = 864_000; // 24h at 10 BPS

/// Returns the `RATIO_REWARD_BPS` multiplier for a payout address given its `balance` and its
/// `production` over the trailing window. The caller MUST floor `production` at one block subsidy
/// (a zero-history / freshly-rotated address would otherwise hit the top bracket for free).
pub fn ratio_reward_bps(balance: u64, production: u64) -> u64 {
    ratio_bracket_bps(balance, production, &RATIO_REWARD_THRESHOLDS, &RATIO_REWARD_BPS)
}

/// Same as `ratio_reward_bps`, against the recalibrated `RATIO_REWARD_BPS_V2` table. Gated by
/// `coin_age_activation` (bundled into H4).
pub fn ratio_reward_bps_v2(balance: u64, production: u64) -> u64 {
    ratio_bracket_bps(balance, production, &RATIO_REWARD_THRESHOLDS_V2, &RATIO_REWARD_BPS_V2)
}

/// Same as `ratio_reward_bps`, against the `RATIO_REWARD_BPS_V3` table.
pub fn ratio_reward_bps_v3(balance: u64, production: u64) -> u64 {
    ratio_bracket_bps(balance, production, &RATIO_REWARD_THRESHOLDS_V3, &RATIO_REWARD_BPS_V3)
}

/// Same as `ratio_reward_bps_v3`, against the `RATIO_REWARD_THRESHOLDS_H19` thresholds.
pub fn ratio_reward_bps_h19(balance: u64, production: u64) -> u64 {
    ratio_bracket_bps(balance, production, &RATIO_REWARD_THRESHOLDS_H19, &RATIO_REWARD_BPS_V3)
}

/// Number of equal slices the ratio-reward window is cut into for the probation rule.
pub const RATIO_PROBATION_SLICES: u64 = 8;

/// Blocks of production ignored in the latest slice before it is scaled up.
pub const RATIO_PROBATION_MARGIN_BLOCKS: u64 = 0;

/// Ratio-reward production floor, in blocks of base miner cut, once the probation rule is active.
pub const RATIO_PROBATION_FLOOR_BLOCKS: u64 = 4;

/// An address leaves probation once its oldest slice times this factor covers its latest slice.
pub const RATIO_PROBATION_OLDEST_FACTOR: u64 = 2;

/// Whether an address is on probation: its oldest-slice production, times
/// `RATIO_PROBATION_OLDEST_FACTOR`, is below its latest-slice production less
/// `RATIO_PROBATION_MARGIN_BLOCKS` blocks of `block_cut`.
pub fn ratio_on_probation(oldest_slice: u64, latest_slice: u64, block_cut: u64) -> bool {
    let base = latest_slice.saturating_sub(RATIO_PROBATION_MARGIN_BLOCKS.saturating_mul(block_cut));
    (oldest_slice as u128) * (RATIO_PROBATION_OLDEST_FACTOR as u128) < base as u128
}

/// Ratio-reward production of an address: its windowed production, or, while it is on probation
/// (`ratio_on_probation`), at least its latest slice less the margin, scaled to the whole window at 90 %.
pub fn ratio_probation_production(windowed: u64, oldest_slice: u64, latest_slice: u64, block_cut: u64) -> u64 {
    if !ratio_on_probation(oldest_slice, latest_slice, block_cut) {
        return windowed;
    }
    let base = latest_slice.saturating_sub(RATIO_PROBATION_MARGIN_BLOCKS.saturating_mul(block_cut)) as u128;
    let rate = base * (RATIO_PROBATION_SLICES as u128) * 9 / 10;
    windowed.max(rate.min(u64::MAX as u128) as u64)
}

/// Division-free bracket scan shared by `ratio_reward_bps`/`ratio_reward_bps_v2`: bracket `i` is
/// reached iff `balance >= thresholds[i] * production`. Thresholds are ascending, so the first
/// failing bracket ends the scan. `u128` math avoids overflow on the `threshold * production`
/// product. `thresholds` and `bps_table` MUST be the same length.
fn ratio_bracket_bps(balance: u64, production: u64, thresholds: &[u64], bps_table: &[u64]) -> u64 {
    let mut bps = bps_table[0];
    for i in 0..thresholds.len() {
        if (balance as u128) >= (thresholds[i] as u128) * (production as u128) {
            bps = bps_table[i];
        } else {
            break;
        }
    }
    bps
}

use crate::{
    BlockLevel, KType,
    constants::{BLOCK_VERSION, STORAGE_MASS_PARAMETER, TOCCATA_BLOCK_VERSION},
    mass::{BlockLaneLimits, BlockMassLimits, MassCofactors},
    network::{NetworkId, NetworkType},
};
use keryx_addresses::Prefix;
use keryx_hashes::Hash;
use keryx_math::Uint256;
use serde::{Deserialize, Serialize};
use std::{
    cmp::min,
    ops::{Deref, DerefMut},
};

const MEMPOOL_BLOCK_MASS_ACTIVATION_DELAY_SECONDS: u64 = 24 * 60 * 60;
const PRIOR_MAX_SIGNATURE_SCRIPT_LEN: usize = 10_000;
// Increased for stark proofs. This value is effectively covered by the post-Toccata
// transient block mass limit: 1_000_000 transient mass / 4 grams-per-byte = 250_000
// bytes for the entire block, so a larger signature script cannot be accepted anyway.
// TODO(post-toccata): check whether this early signature-script length guard can be
// removed entirely, or whether it remains useful as cheap early protection.
const NEW_MAX_SIGNATURE_SCRIPT_LEN: usize = 250_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkActivation(u64);

impl ForkActivation {
    const NEVER: u64 = u64::MAX;
    const ALWAYS: u64 = 0;

    pub const fn new(daa_score: u64) -> Self {
        Self(daa_score)
    }

    pub const fn never() -> Self {
        Self(Self::NEVER)
    }

    pub const fn always() -> Self {
        Self(Self::ALWAYS)
    }

    /// Returns the actual DAA score triggering the activation. Should be used only
    /// for cases where the explicit value is required for computations (e.g., coinbase subsidy).
    /// Otherwise, **activation checks should always go through `self.is_active(..)`**
    pub fn daa_score(self) -> u64 {
        self.0
    }

    pub fn is_active(self, current_daa_score: u64) -> bool {
        current_daa_score >= self.0
    }

    pub fn delayed_by(self, daa_score_delta: u64) -> Self {
        match self.0 {
            Self::ALWAYS | Self::NEVER => self,
            daa_score => Self(daa_score.saturating_add(daa_score_delta)),
        }
    }

    pub fn early_by(self, daa_score_delta: u64) -> Self {
        match self.0 {
            Self::ALWAYS | Self::NEVER => self,
            daa_score => Self(daa_score.saturating_sub(daa_score_delta)),
        }
    }

    /// Checks if the fork was "recently" activated, i.e., in the time frame of the provided range.
    /// This function returns false for forks that were always active, since they were never activated.
    pub fn is_within_range_from_activation(self, current_daa_score: u64, range: u64) -> bool {
        self != Self::always() && self.is_active(current_daa_score) && current_daa_score < self.0 + range
    }

    /// Checks if the fork is expected to be activated "soon", i.e., in the time frame of the provided range.
    /// Returns the distance from activation if so, or `None` otherwise.
    pub fn is_within_range_before_activation(self, current_daa_score: u64, range: u64) -> Option<u64> {
        if !self.is_active(current_daa_score) && current_daa_score + range > self.0 { Some(self.0 - current_daa_score) } else { None }
    }
}

/// A consensus parameter which depends on forking activation
#[derive(Clone, Copy, Debug)]
pub struct ForkedParam<T: Copy> {
    pre: T,
    post: T,
    activation: ForkActivation,
}

impl<T: Copy> ForkedParam<T> {
    const fn new(pre: T, post: T, activation: ForkActivation) -> Self {
        Self { pre, post, activation }
    }

    pub const fn new_const(val: T) -> Self {
        Self { pre: val, post: val, activation: ForkActivation::never() }
    }

    pub fn activation(&self) -> ForkActivation {
        self.activation
    }

    pub fn get(&self, daa_score: u64) -> T {
        if self.activation.is_active(daa_score) { self.post } else { self.pre }
    }

    pub fn with_delayed_activation(&self, delay_daa_score: u64) -> Self {
        Self::new(self.pre, self.post, self.activation.delayed_by(delay_daa_score))
    }

    /// Returns the value before activation (=pre unless activation = always)
    pub fn before(&self) -> T {
        match self.activation.0 {
            ForkActivation::ALWAYS => self.post,
            _ => self.pre,
        }
    }

    /// Returns the permanent long-term value after activation (=post unless the activation is never scheduled)
    pub fn after(&self) -> T {
        match self.activation.0 {
            ForkActivation::NEVER => self.pre,
            _ => self.post,
        }
    }

    /// Returns the configured post-fork value regardless of whether activation is scheduled.
    pub fn raw_post(&self) -> T {
        self.post
    }

    /// Maps the ForkedParam<T> to a new ForkedParam<U> by applying a map function on both pre and post
    pub fn map<U: Copy, F: Fn(T) -> U>(&self, f: F) -> ForkedParam<U> {
        ForkedParam::new(f(self.pre), f(self.post), self.activation)
    }
}

impl<T: Copy> From<T> for ForkedParam<T> {
    fn from(value: T) -> Self {
        Self::new_const(value)
    }
}

impl<T: Copy + Ord> ForkedParam<T> {
    /// Returns the min of `pre` and `post` values. Useful for non-consensus initializations
    /// which require knowledge of the value bounds.
    ///
    /// Note that if activation is not scheduled (set to never) then pre is always returned,
    /// and if activation is set to always (since inception), post will be returned.
    pub fn lower_bound(&self) -> T {
        match self.activation.0 {
            ForkActivation::NEVER => self.pre,
            ForkActivation::ALWAYS => self.post,
            _ => self.pre.min(self.post),
        }
    }

    /// Returns the max of `pre` and `post` values. Useful for non-consensus initializations
    /// which require knowledge of the value bounds.
    ///
    /// Note that if activation is not scheduled (set to never) then pre is always returned,
    /// and if activation is set to always (since inception), post will be returned.
    pub fn upper_bound(&self) -> T {
        match self.activation.0 {
            ForkActivation::NEVER => self.pre,
            ForkActivation::ALWAYS => self.post,
            _ => self.pre.max(self.post),
        }
    }
}

/// Blockrate-related consensus params.
/// Grouped together under a single struct because they are logically related and
/// in order to easily support **future BPS acceleration hardforks** (by simply adding
/// a forked instance of blockrate params to the main [`Params`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BlockrateParams {
    pub target_time_per_block: u64, // (milliseconds)
    pub ghostdag_k: KType,
    pub past_median_time_sample_rate: u64,
    pub difficulty_sample_rate: u64,
    pub max_block_parents: u8,
    pub mergeset_size_limit: u64,
    pub merge_depth: u64,
    pub finality_depth: u64,
    pub pruning_depth: u64,
    pub coinbase_maturity: u64,
}

impl BlockrateParams {
    pub const fn new<const BPS: u64>() -> Self {
        Self {
            target_time_per_block: Bps::<BPS>::target_time_per_block(),
            ghostdag_k: Bps::<BPS>::ghostdag_k(),
            past_median_time_sample_rate: Bps::<BPS>::past_median_time_sample_rate(),
            difficulty_sample_rate: Bps::<BPS>::difficulty_adjustment_sample_rate(),
            max_block_parents: Bps::<BPS>::max_block_parents(),
            mergeset_size_limit: Bps::<BPS>::mergeset_size_limit(),
            merge_depth: Bps::<BPS>::merge_depth_bound(),
            finality_depth: Bps::<BPS>::finality_depth(),
            pruning_depth: Bps::<BPS>::pruning_depth(),
            coinbase_maturity: Bps::<BPS>::coinbase_maturity(),
        }
    }

    pub const fn increase_max_block_parents(mut self, max_block_parents: u8) -> Self {
        if self.max_block_parents < max_block_parents {
            self.max_block_parents = max_block_parents;
        }
        self
    }

    /// Test networks only: shrinks the depths so pruning points and finality come within hours.
    pub const fn with_depths(mut self, finality_depth: u64, pruning_depth: u64, merge_depth: u64) -> Self {
        self.finality_depth = finality_depth;
        self.pruning_depth = pruning_depth;
        self.merge_depth = merge_depth;
        self
    }

    /// Test networks only: denser window sampling, so the difficulty and median-time windows span
    /// fewer blocks than the finality depth.
    pub const fn with_sample_rates(mut self, past_median_time_sample_rate: u64, difficulty_sample_rate: u64) -> Self {
        self.past_median_time_sample_rate = past_median_time_sample_rate;
        self.difficulty_sample_rate = difficulty_sample_rate;
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverrideParams {
    /// Timestamp deviation tolerance (in seconds)
    pub timestamp_deviation_tolerance: Option<u64>,

    /// Size of the sampled block window that is used to calculate the past median time of each block
    pub past_median_time_window_size: Option<usize>,

    /// Size of the sampled block window that is used to calculate the required difficulty of each block
    pub difficulty_window_size: Option<usize>,

    /// The minimum size a difficulty window (full or sampled) must have to trigger a DAA calculation
    pub min_difficulty_window_size: Option<usize>,

    pub coinbase_payload_script_public_key_max_len: Option<u8>,
    pub max_coinbase_payload_len: Option<usize>,

    pub max_tx_inputs: Option<usize>,
    pub max_tx_outputs: Option<usize>,
    pub prior_max_signature_script_len: Option<usize>,
    pub new_max_signature_script_len: Option<usize>,
    pub max_script_public_key_len: Option<usize>,
    pub mass_per_tx_byte: Option<u64>,
    pub mass_per_script_pub_key_byte: Option<u64>,
    pub mass_per_sig_op: Option<u64>,
    pub prior_block_mass_limits: Option<BlockMassLimits>,
    pub new_transient_mass_limit: Option<u64>,
    pub block_lane_limits: Option<BlockLaneLimits>,

    /// The parameter for scaling inverse KRX value to mass units (KIP-0009)
    pub storage_mass_parameter: Option<u64>,

    /// DAA score after which the pre-deflationary period switches to the deflationary period
    pub deflationary_phase_daa_score: Option<u64>,

    pub pre_deflationary_phase_base_subsidy: Option<u64>,
    pub skip_proof_of_work: Option<bool>,
    pub max_block_level: Option<BlockLevel>,
    pub pruning_proof_m: Option<u64>,

    /// Blockrate-related params
    pub blockrate: Option<BlockrateParams>,

    /// Target time per block prior to the crescendo hardfork (in milliseconds)
    pub pre_crescendo_target_time_per_block: Option<u64>,

    /// Crescendo activation DAA score
    pub crescendo_activation: Option<ForkActivation>,

    /// Model capability enforcement hardfork activation DAA score
    pub model_cap_enforcement_activation: Option<ForkActivation>,

    #[serde(skip)]
    pub inference_reward_minimums: Option<&'static [([u8; 32], u64)]>,

    pub service_burnable_window_daa: Option<u64>,
    pub service_strike_interval_daa: Option<u64>,
    pub service_suspension_daa: Option<u64>,
    pub service_standing_lag_daa: Option<u64>,
    pub ratio_reward_window: Option<u64>,
    pub ratio_reward_window_daa: Option<u64>,

    pub toccata_activation: Option<ForkActivation>,
    pub zk_precompiles_activation: Option<ForkActivation>,
    pub service_control_key: Option<keryx_hashes::Hash>,
    pub krx_rate_key: Option<keryx_hashes::Hash>,
    pub reward_grid: Option<crate::reward_grid::RewardGridParams>,
}

impl From<Params> for OverrideParams {
    fn from(p: Params) -> Self {
        Self {
            timestamp_deviation_tolerance: Some(p.timestamp_deviation_tolerance),
            pre_crescendo_target_time_per_block: Some(p.pre_crescendo_target_time_per_block),
            difficulty_window_size: Some(p.difficulty_window_size),
            past_median_time_window_size: Some(p.past_median_time_window_size),
            min_difficulty_window_size: Some(p.min_difficulty_window_size),
            coinbase_payload_script_public_key_max_len: Some(p.coinbase_payload_script_public_key_max_len),
            max_coinbase_payload_len: Some(p.max_coinbase_payload_len),
            max_tx_inputs: Some(p.max_tx_inputs),
            max_tx_outputs: Some(p.max_tx_outputs),
            prior_max_signature_script_len: Some(p.prior_max_signature_script_len),
            new_max_signature_script_len: Some(p.new_max_signature_script_len),
            max_script_public_key_len: Some(p.max_script_public_key_len),
            mass_per_tx_byte: Some(p.mass_per_tx_byte),
            mass_per_script_pub_key_byte: Some(p.mass_per_script_pub_key_byte),
            mass_per_sig_op: Some(p.mass_per_sig_op),
            prior_block_mass_limits: Some(p.prior_block_mass_limits),
            new_transient_mass_limit: Some(p.new_transient_mass_limit),
            block_lane_limits: Some(p.block_lane_limits),
            storage_mass_parameter: Some(p.storage_mass_parameter),
            deflationary_phase_daa_score: Some(p.deflationary_phase_daa_score),
            pre_deflationary_phase_base_subsidy: Some(p.pre_deflationary_phase_base_subsidy),
            skip_proof_of_work: Some(p.skip_proof_of_work),
            max_block_level: Some(p.max_block_level),
            pruning_proof_m: Some(p.pruning_proof_m),
            blockrate: Some(p.blockrate),
            crescendo_activation: Some(p.crescendo_activation),
            model_cap_enforcement_activation: Some(p.model_cap_enforcement_activation),
            inference_reward_minimums: Some(p.inference_reward_minimums),
            service_burnable_window_daa: Some(p.service_burnable_window_daa),
            service_strike_interval_daa: Some(p.service_strike_interval_daa),
            service_suspension_daa: Some(p.service_suspension_daa),
            service_standing_lag_daa: Some(p.service_standing_lag_daa),
            ratio_reward_window: Some(p.ratio_reward_window),
            ratio_reward_window_daa: Some(p.ratio_reward_window_daa),
            toccata_activation: Some(p.toccata_activation),
            zk_precompiles_activation: Some(p.zk_precompiles_activation),
            service_control_key: Some(p.service_control_key),
            krx_rate_key: Some(p.krx_rate_key),
            reward_grid: Some(p.reward_grid),
        }
    }
}

/// Key of the address whose AiRequests are control requests.
pub const SERVICE_CONTROL_KEY: [u8; 32] = [
    0x1c, 0x27, 0xef, 0x9f, 0x7d, 0xbd, 0xc5, 0x94, 0xb4, 0x52, 0x7b, 0xf3, 0x9e, 0xde, 0x74, 0xf4,
    0xbe, 0xcc, 0x84, 0x03, 0x98, 0xa8, 0xb3, 0x68, 0x12, 0xe9, 0xa7, 0x7d, 0xb6, 0x2e, 0x9d, 0x24,
];

/// Key of the address that publishes the KRX rate.
pub const KRX_RATE_KEY: [u8; 32] = [
    0xb9, 0x29, 0x81, 0xb6, 0x26, 0x3b, 0x3b, 0xde, 0x1f, 0xb4, 0x9b, 0xa7, 0x29, 0x99, 0x93, 0x91,
    0x2d, 0xc4, 0xac, 0x87, 0xab, 0x24, 0x1a, 0x9d, 0xd7, 0x06, 0xd5, 0x61, 0x97, 0x47, 0xe9, 0x36,
];

/// Key of the address that publishes the reward grids.
pub const REWARD_GRID_KEY: [u8; 32] = [
    0x06, 0xe9, 0x76, 0x59, 0xe4, 0xb2, 0xaf, 0x96, 0xab, 0xef, 0x76, 0xf6, 0x96, 0x61, 0x55, 0xb7,
    0x80, 0x68, 0x4a, 0x58, 0x57, 0x3c, 0x77, 0x59, 0x7c, 0x54, 0xbe, 0x7d, 0xcf, 0xde, 0xbd, 0xcd,
];

/// Publisher and notices of the reward grids.
pub const REWARD_GRID: crate::reward_grid::RewardGridParams = crate::reward_grid::RewardGridParams {
    key: keryx_hashes::Hash::from_bytes(REWARD_GRID_KEY),
    tier_notice: 2 * 864_000,
    holder_notice: 2 * 864_000,
    model_notice: 2 * 864_000,
    model_lock: 864_000,
};

/// Testnet notices, short enough to try a publication.
pub const TESTNET_REWARD_GRID: crate::reward_grid::RewardGridParams = crate::reward_grid::RewardGridParams {
    tier_notice: 3_000,
    holder_notice: 3_000,
    model_notice: 3_000,
    model_lock: 1_500,
    ..REWARD_GRID
};

/// Consensus parameters. Contains settings and configurations which are consensus-sensitive.
/// Changing one of these on a network node would exclude and prevent it from reaching consensus
/// with the other unmodified nodes.
#[derive(Clone, Debug)]
pub struct Params {
    pub dns_seeders: &'static [&'static str],
    pub automatic_ban_exemptions: &'static [&'static str],
    pub net: NetworkId,
    pub genesis: GenesisBlock,

    /// Timestamp deviation tolerance (in seconds)
    pub timestamp_deviation_tolerance: u64,

    /// Defines the highest allowed proof of work difficulty value for a block as a [`Uint256`]
    pub max_difficulty_target: Uint256,

    /// Highest allowed proof of work difficulty as a floating number
    pub max_difficulty_target_f64: f64,

    /// Size of the sampled block window that is used to calculate the past median time of each block
    pub past_median_time_window_size: usize,

    /// Size of the sampled block window that is used to calculate the required difficulty of each block
    pub difficulty_window_size: usize,

    /// The minimum size a difficulty window must have to trigger a DAA calculation
    pub min_difficulty_window_size: usize,

    pub coinbase_payload_script_public_key_max_len: u8,
    pub max_coinbase_payload_len: usize,

    pub max_tx_inputs: usize,
    pub max_tx_outputs: usize,
    pub prior_max_signature_script_len: usize,
    pub new_max_signature_script_len: usize,
    pub max_script_public_key_len: usize,

    pub mass_per_tx_byte: u64,
    pub mass_per_script_pub_key_byte: u64,
    pub mass_per_sig_op: u64,
    pub prior_block_mass_limits: BlockMassLimits,
    pub new_transient_mass_limit: u64,
    pub block_lane_limits: BlockLaneLimits,

    /// The parameter for scaling inverse KRX value to mass units (KIP-0009)
    pub storage_mass_parameter: u64,

    /// DAA score after which the pre-deflationary period switches to the deflationary period
    pub deflationary_phase_daa_score: u64,

    pub pre_deflationary_phase_base_subsidy: u64,
    pub skip_proof_of_work: bool,
    pub max_block_level: BlockLevel,
    pub pruning_proof_m: u64,

    /// Blockrate-related params
    pub blockrate: BlockrateParams,

    /// Target time per block prior to the crescendo hardfork (in milliseconds).
    /// Required permanently in order to calculate the subsidy month from the current DAA score
    pub pre_crescendo_target_time_per_block: u64,

    /// Crescendo activation DAA score
    pub crescendo_activation: ForkActivation,

    /// Model capability enforcement hardfork activation DAA score.
    /// After this score, blocks containing AiResponse txs whose model_id is not
    /// declared in the coinbase ai:cap: field are rejected by consensus.
    pub model_cap_enforcement_activation: ForkActivation,

    /// Per-model minimum inference_reward (sompi) enforced from `model_cap_enforcement_activation`.
    /// AiRequest txs below the minimum for their model_id are rejected.
    /// Fulfilled inference_rewards are redirected from the fee burn to the responding miner.
    pub inference_reward_minimums: &'static [([u8; 32], u64)],

    /// OPoI v2 hardfork activation DAA score. From this score the uncensored model
    /// lineup (`inference_reward_minimums_v2`) replaces the legacy `inference_reward_minimums`.
    /// DAA-gated so IBD re-validation keeps the legacy table for historical blocks
    /// (swapping it unconditionally would diverge the UTXO set on pre-fork history).
    pub opoi_v2_activation: ForkActivation,

    /// OPoI v2 per-model minimum inference_reward (sompi). Used in place of
    /// `inference_reward_minimums` for blocks at or after `opoi_v2_activation`.
    pub inference_reward_minimums_v2: &'static [([u8; 32], u64)],

    /// Proof-of-Model possession activation DAA score. At/after this score every block must
    /// carry a valid `PomProof` (verified in `post_pow_validation` against `POM_TIERS`).
    /// DAA-gated so IBD re-validation of pre-fork history keeps the legacy self-verifying PoW.
    pub pom_activation: ForkActivation,
    /// H2 lineup refresh (very-light Qwen3-1.7B + 70B-Q2) gate. Selects the 5-tier `POM_TIERS_H2` /
    /// `TIER_REWARD_BPS_H2` over the legacy 4-tier sets. MUST equal the miner's
    /// `VERY_LIGHT_ACTIVATION_DAA` for the running network. Dormant until the H2 DAA is chosen.
    pub very_light_activation: ForkActivation,

    /// PoM block-level hardfork (H3) activation DAA score. At/after this score:
    /// (1) `Header::pom_final_state` becomes consensus — hashed into the block hash and
    /// cross-checked against `PomProof::final_state` in body validation; (2) the PoW value
    /// `pom_pow_value(pom_final_state, pre_pow_hash)` is re-checked against the target at
    /// header validation (header-only, no weights needed); (3) the block level is derived
    /// from that value again instead of being forced to 0, un-degenerating the pruning proof
    /// (level 0 alone carried the whole post-`pom_activation` span — 3.26M headers and
    /// growing — which killed from-scratch IBD). Blocks in the dead zone
    /// [`pom_activation`, here) keep level 0 forever; the proof fully self-heals once the
    /// pruning point passes this score. MUST equal the miner's activation for the running
    /// network — miners must fill `pom_final_state` from the winning walk.
    pub pom_level_activation: ForkActivation,

    /// H2 per-model minimum inference_reward gate. From this score `inference_reward_minimums_v2_h2`
    /// (5-tier, incl. Qwen3-1.7B + 70B-Q2) replaces `inference_reward_minimums_v2`. MUST be a FUTURE
    /// DAA — never `very_light_activation` (already past) — so IBD re-validation of historical blocks
    /// keeps the v2 table; a stricter minimum applied retroactively would reject a past AiRequest and
    /// diverge the UTXO set. Node-only enforcement (no miner involvement).
    pub inference_min_h2_activation: ForkActivation,

    /// H2 (5-tier) per-model minimum inference_reward (sompi). Used in place of
    /// `inference_reward_minimums_v2` for blocks at or after `inference_min_h2_activation`.
    pub inference_reward_minimums_v2_h2: &'static [([u8; 32], u64)],

    /// PoW SALT v2 hardfork activation DAA score.
    /// After this score, `KERYX_MATRIX_SALT_V2` is used for matrix generation instead of v1.
    /// Any miner binary compiled against v1 will compute a different matrix and its blocks
    /// will fail PoW validation — this is the forced-update mechanism.
    /// Set to `ForkActivation::never()` to disable (default for mainnet until announced).
    pub pow_salt_v2_activation: ForkActivation,

    /// PoW SALT v4 hardfork activation DAA score (chain relaunch).
    /// After this score, `KERYX_MATRIX_SALT_V4` is used for matrix generation instead of v2.
    /// This forks cleanly away from the abandoned SALT-v3 / diff-spiral chain while keeping
    /// stock difficulty (no genesis reset). Same forced-update mechanism as v2.
    pub pow_salt_v4_activation: ForkActivation,

    /// Block-level anchor hardfork (v4). At/after this score the level-derivation anchor used
    /// by `calc_level_from_pow`/`level_work` switches from `max_block_level` to
    /// `POM_MAXLEVEL_V4`, so that at post-reset difficulty (`target.bits() ~ 239` at
    /// `genesis.bits`) the anchor exceeds the target and the level distribution is no longer
    /// clamped to 0 — re-populating the higher GHOSTDAG levels the pruning proof needs.
    /// Structural level count and genesis anchor stay at `max_block_level`. Resolve through
    /// `max_block_level_at(daa_score)`. `never()` to disable.
    pub pom_maxlevel_v4_activation: ForkActivation,

    /// PoM proof-format v4 (re-walk) hardfork activation DAA score. At/after this score the
    /// block PoM witness is verified by `verify_pom_proof_v4_container` (re-walk) instead of
    /// the v3 spot-check. Node+miner lockstep. `never()` to disable.
    pub pom_v4_activation: ForkActivation,

    /// PoM v5: the re-walk also reads the tier's context pad. Strictly later than
    /// `private_inference_activation`. Node+miner lockstep.
    /// `never()` = dormant.
    pub pom_v5_activation: ForkActivation,

    /// H10 activation DAA score. At/after this score the re-walk seed is `pom_block_seed_h10`.
    /// Strictly later than `pom_v4_activation`. Node+miner lockstep. `never()` to disable.
    pub h10_activation: ForkActivation,

    /// Ratio-reward (holder-weighted miner-cut bonus) activation DAA score. At/after this score
    /// the coinbase miner cut is scaled by the producer's holder ratio bracket (`RATIO_REWARD_BPS`,
    /// computed by the node from the balance + windowed-production indexes). DAA-gated so IBD
    /// re-validation of pre-fork history is unaffected (empty map ⇒ full cut, no burn).
    pub ratio_reward_activation: ForkActivation,

    /// Ratio/tier coinbase VERIFICATION boundary. Coinbase ratio/tier outputs are re-derived and
    /// checked only at/after this score; below it they are trusted (the `utxo_commitment` still pins
    /// the UTXO set). Rationale: the pre-relaunch chain's coinbases were built by the old regime with a
    /// path-dependent windowed-production value that NO clean recomputation (legacy rebuild or
    /// prefix-sum) reproduces — so that history is intrinsically non-revalidatable and must be trusted,
    /// while the cleanly re-mined chain at/after the relaunch frontier is fully verified by the
    /// deterministic prefix-sum. Mainnet = the relaunch frontier; other networks = 0 (verify all, no
    /// corrupted history). Distinct from `trust_coinbase()` (node-local: archival/env/catch-up) — this
    /// is a consensus rule, identical on every node, and also covers the IBD/staging path.
    pub ratio_verification_activation: ForkActivation,

    /// Difficulty-reset hardfork activation DAA score (chain relaunch). At/after this score the
    /// difficulty window discards every sample that precedes the reset, so the chain resumes at
    /// `genesis.bits` and the DAA re-converges to the post-fork (PoM-only) hashrate within one
    /// window. Needed when a hardfork sheds most of the pre-fork hashrate (e.g. non-PoM pools cut
    /// off at `pom_activation`), leaving stock difficulty far too high and the chain frozen.
    /// Forward-only: blocks below this score keep their original bits (no re-org). `never()` to disable.
    pub difficulty_reset_activation: ForkActivation,

    /// SECOND difficulty-reset window, for the H4 relaunch. Additive to `difficulty_reset_activation`:
    /// each reset is a self-contained window `[activation, activation + full_window)` that forces
    /// `genesis.bits`. A dedicated field (rather than moving the existing one) because the H2 reset at
    /// `difficulty_reset_activation` is load-bearing consensus history — an archival node re-derives
    /// those blocks, so its window must never shift. Driven by `H4_ACTIVATION_DAA`. `never()` while H4
    /// is unscheduled.
    pub difficulty_reset_activation_h4: ForkActivation,

    /// THIRD difficulty-reset window, for the H5 relaunch. Additive to the previous two (same
    /// self-contained `[activation, activation + full_window)` → `genesis.bits` semantics); a
    /// dedicated field so the H2/H4 resets stay load-bearing consensus history that archival nodes
    /// re-derive unshifted. Driven by `H5_ACTIVATION_DAA` (H5 sheds the ~92% dominant hashrate at
    /// relaunch, so stock difficulty is far too high). `never()` while H5 is unscheduled.
    pub difficulty_reset_activation_h5: ForkActivation,

    /// FOURTH difficulty-reset window, for the H5.3 relaunch. Same self-contained semantics and the
    /// same reason for a dedicated field. Driven by `H5_3_ACTIVATION_DAA` — the difficulty at the
    /// relaunch score is the pre-incident one (measured 1.64 G, calibrated for ~36 GH/s), so
    /// without this window a chain restarting on partial hashrate would crawl until the DAA window
    /// caught up. `never()` while H5.3 is unscheduled.
    pub difficulty_reset_activation_h5_3: ForkActivation,

    /// FIFTH difficulty-reset window, for the H5.4 (v1.4.2) relaunch. Same self-contained
    /// semantics and the same reason for a dedicated field. Driven by `H5_4_ACTIVATION_DAA` — the
    /// DAA on the relaunch chain had decayed to ~52 before the gate, leaving the abandoned branch
    /// a live cumulative-weight race. `never()` while H5.4 is unscheduled.
    pub difficulty_reset_activation_h5_4: ForkActivation,

    /// Sixth difficulty-reset window. MUST be set to the same score as `pom_v3_activation`.
    pub difficulty_reset_activation_h6: ForkActivation,

    /// Seventh difficulty-reset window, for the v4 relaunch. Same self-contained semantics; pins
    /// the same reset bits as `h6_reset_bits` so a single GPU can mine the first post-gate blocks.
    pub difficulty_reset_activation_v4: ForkActivation,

    /// Target the H6 reset window pins. `None` keeps `genesis.bits`. Read by both the template
    /// builder and block validation — they MUST agree or every mined block is rejected.
    pub h6_reset_bits: Option<u32>,

    /// Eighth difficulty-reset window, for the H9 relaunch. Carries its own target rather than
    /// reusing `h6_reset_bits`, which is calibrated for a PoM v3 walk.
    pub difficulty_reset_activation_h9: ForkActivation,

    /// Target the H9 reset window pins. `None` keeps `genesis.bits`. Read by both the template
    /// builder and block validation — they MUST agree or every mined block is rejected.
    pub h9_reset_bits: Option<u32>,

    /// Single H5 bundle activation, keyed on the selected parent's DAA score. Drives every H5
    /// feature (parallel-block cap now; non-foldable walk + tier-0 swap when they land). Driven by
    /// `H5_ACTIVATION_DAA`. `never()` on nets where H5 does not apply.
    pub h5_activation: ForkActivation,

    /// H5.1 emergency-relaunch activation (walk-seed salt v2), keyed on the block's own DAA
    /// score. Driven by `H5_1_ACTIVATION_DAA`. `never()` on nets where H5.1 does not apply.
    /// No difficulty-reset companion: the relaunch base sits inside the H5 reset window
    /// (genesis bits), so templates are already minable.
    pub h5_1_activation: ForkActivation,

    /// H5.2 chain-anchoring activation (walk-seed salt v3), keyed on the block's own DAA
    /// score. Driven by `H5_2_ACTIVATION_DAA`. `never()` on nets where H5.2 does not apply.
    pub h5_2_activation: ForkActivation,

    /// H6 matrix-walk activation (PoM proof v3), keyed on the block's own DAA score. At/after
    /// this score `check_pom_proof` requires the `PomProofV3` witness (spot-checked matrix
    /// walk, `pom_v3`); `Header::pom_final_state` carries `pom_v3::fold64(roots[K])` so every
    /// header-only mechanism is unchanged. `never()` until H6 is scheduled — a hard fork that
    /// MUST ship with its own difficulty reset (the v3 walk is ~3 orders of magnitude slower
    /// per nonce than the v2 hash walk).
    pub pom_v3_activation: ForkActivation,

    /// Service-bond v2 window retune: halves the cohort-eligibility window (6 000 → 3 000 DAA)
    /// and raises the response-window base (300 → 3 000 DAA). Changes the audit fold, hence the
    /// sealed service state — must be armed above every live tip before the binary ships.
    pub service_bond_v2_activation: ForkActivation,

    /// H8 — vault reward routing: an AiRequest accepted at or after this daa must lock its
    /// `inference_reward` in the keyless vault output, and a coinbase mints it to the first
    /// accepted responder once the win is finality-deep. Changes coinbase validation and the
    /// sealed service state — must be armed above every live tip before the binary ships.
    pub reward_routing_activation: ForkActivation,
    /// Private inference: an AiRequest whose prompt is a private-inference envelope (sealed to
    /// named responder escrow keys) restricts its audit cohort, credit and vault to those
    /// responders, and a signed AiResponse may carry the sealed answer inline. Changes the audit
    /// fold, hence the sealed service state, and admits longer response payloads — must be armed
    /// above every live tip before the binary ships. `never()` = dormant. This is the H14
    /// hardfork: it also switches the `inference_reward` floors to `INFERENCE_REWARD_MINIMUMS_FLAT`
    /// (fixed per model, no per-token surcharge).
    pub private_inference_activation: ForkActivation,
    /// H15: verifiable inference. A signed AiResponse carries a trace commitment, a later chain
    /// block draws audited responses, and the responder answers with an opening transaction.
    /// Changes the audit fold. `never()` = dormant.
    pub verifiable_inference_activation: ForkActivation,
    /// A trace commitment must fit the sealed sizes of its request and answer
    /// (`keryx_verifiable_inference::shape`), or the response is neither credited nor audited.
    /// Changes the audit fold. `never()` = dormant.
    pub trace_shape_activation: ForkActivation,
    /// A traced prompt carries the request id and the audit opens one of those positions
    /// against the model embedding (`keryx_verifiable_inference::prefix`); implies the shape
    /// rule. Changes the audit fold. `never()` = dormant.
    pub trace_prefix_activation: ForkActivation,
    /// Every traced response is audited, at most once within the ledger memory. Changes the
    /// audit fold. `never()` = dormant.
    pub trace_audit_activation: ForkActivation,
    /// A missing opening strikes without the strike interval guard, and a traced response under
    /// the audit rule resets the streak at its accepted opening instead of at the response.
    /// `never()` = dormant.
    pub trace_sanction_activation: ForkActivation,
    /// A cohort member silent on a request whose prompt may exceed the tier context floor is
    /// not struck unless a traced response of a cohort member proved the prompt fit. Changes
    /// the audit fold. `never()` = dormant.
    pub trace_context_activation: ForkActivation,
    /// The reward of a routed request goes to a draw among the cohort members credited within
    /// its draw window, seeded by the chain block that closes it. Changes the audit fold.
    /// `never()` = dormant.
    pub reward_draw_activation: ForkActivation,
    /// An audit armed at or after it is judged on the measured work of its request and on the
    /// queue of each member; an answer past its deadline is struck as a silence. Changes the
    /// audit fold. `never()` = dormant.
    pub service_window_v3_activation: ForkActivation,
    /// A traced response accepted more than once by one chain block is judged once by the shape
    /// and root rules. Changes the audit fold. `never()` = dormant.
    pub trace_dedup_activation: ForkActivation,
    /// The holder ratio bracket follows `RATIO_REWARD_BPS_V3`. Changes the coinbase.
    /// `never()` = dormant.
    pub ratio_reward_v3_activation: ForkActivation,
    /// Traced responses and their openings follow stage 2. Changes the audit fold.
    /// `never()` = dormant.
    pub trace_chain_activation: ForkActivation,
    /// Blocks commit and open the task of their window. Header format and hashing change.
    /// `never()` = dormant.
    pub block_task_activation: ForkActivation,
    /// An opening may name the seed block it was built for; one naming another seed than its
    /// audit's is passed over and the audit keeps waiting. Changes the audit fold.
    /// `never()` = dormant.
    pub trace_seed_bind_activation: ForkActivation,
    /// Attention openings of responses (`VERSION_ATTN`) are accepted. `never()` = dormant.
    pub attention_activation: ForkActivation,
    /// Header `service_state_hash` also commits the service-ledger snapshot at the pruning point
    /// (see `collateral::service_commitment_v2`); a fresh sync imports and verifies that snapshot.
    pub service_ledger_activation: ForkActivation,
    /// H12: production-index snapshot commitment (`service_commitment_v3`). Node-only.
    pub production_index_activation: ForkActivation,
    /// H13: coinbase and service-state verification enforced by every node; trusted before.
    pub exact_verification_activation: ForkActivation,
    /// H16: suspensions judged at the selected parent's DAA, over every recorded window.
    pub suspension_pov_activation: ForkActivation,
    /// H16: an untraced response on an audited tier does not serve its request.
    pub untraced_response_activation: ForkActivation,
    /// H16: a traced answer is judged on its own shape when that window is longer.
    pub answer_shape_window_activation: ForkActivation,
    /// H16: a request strikes an identity at most once, whichever path misses first.
    pub one_miss_per_request_activation: ForkActivation,
    /// H16: every miss path escalates through the same ladder, at most once per strike interval.
    pub uniform_strike_activation: ForkActivation,
    /// H16: arming an audit pushes the open audits of its escrow key by its work.
    pub audit_queue_activation: ForkActivation,
    /// H16: context pad tiles from `POM_V5_PAD_TILES_H16`.
    pub pad_margin_activation: ForkActivation,
    /// H17: ratio-reward production of an address on probation, see `ratio_probation_production`.
    pub ratio_probation_activation: ForkActivation,
    /// H18: the 8-tier lineup (`POM_TIERS_H18`) and its per-tier rules.
    pub h18_activation: ForkActivation,
    /// H19 rules. On mainnet and testnet `toccata_activation` carries the same score.
    pub h19_activation: ForkActivation,
    /// Ignition: tier reserve under `TIER_RESERVE_RULE_IGNITION`, requests priced by
    /// `inference_price_ignition`, residual bounds per model.
    pub ignition_activation: ForkActivation,

    /// Slot rule of the audited input links.
    pub trace_slot_activation: ForkActivation,

    /// Requests are sealed without recipients, their key released to the drawn miners. Not before
    /// `h19_activation`.
    pub key_release_activation: ForkActivation,
    /// Key of the address that pays for control requests.
    pub service_control_key: keryx_hashes::Hash,
    /// Key of the address whose KRX rate publications count.
    pub krx_rate_key: keryx_hashes::Hash,
    /// Publisher and notices of the reward grids, from `ignition_activation`.
    pub reward_grid: crate::reward_grid::RewardGridParams,
    /// DAA window during which an escrow claim stays burnable (`collateral::SERVICE_BURNABLE_WINDOW_DAA`
    /// on mainnet; shrunk on test networks together with the depths).
    pub service_burnable_window_daa: u64,
    /// Minimum DAA between two strikes of a miner (`collateral::SERVICE_STRIKE_INTERVAL_DAA` on mainnet).
    pub service_strike_interval_daa: u64,
    /// DAA a suspension lasts (`collateral::SERVICE_SUSPENSION_DAA` on mainnet).
    pub service_suspension_daa: u64,
    /// DAA an identity must have been sighted for to earn its tier rate (`collateral::SERVICE_STANDING_LAG_DAA`
    /// on mainnet). Must exceed the finality depth by more than one virtual resolution.
    pub service_standing_lag_daa: u64,

    /// Chain-anchor checkpoint `(hash, daa_score)` — local peering policy, see `CHAIN_ANCHOR_HASH`.
    /// `None` disables enforcement (all nets but mainnet).
    pub chain_anchor: Option<(Hash, u64)>,
    /// Sealed service-state checkpoint `(daa_score, commitment)` — local peering policy, see
    /// `SERVICE_STATE_CHECKPOINT`. `None` disables it (all nets but mainnet).
    pub service_state_checkpoint: Option<(u64, Hash)>,

    /// Length (in blocks) of the trailing selected-chain window over which a payout address's
    /// production (base coinbase miner-cut earned) is summed for the ratio-reward denominator.
    /// Defaults to `RATIO_REWARD_WINDOW`; a Params field (not the const) so tests can shrink it to
    /// exercise the window slide. HARD CONSTRAINT: must stay `< pruning_depth`.
    /// PRE-H3 ONLY — superseded by `ratio_reward_window_daa` at `pom_level_activation`.
    pub ratio_reward_window: u64,

    /// H3 ratio-reward window in DAA score (fixed real-time duration, per-blue accounting era).
    /// Defaults to `RATIO_REWARD_WINDOW_DAA`; a Params field so tests can shrink it.
    pub ratio_reward_window_daa: u64,

    /// Coin-age holder-reward (v3, H4) activation DAA score. At/after this score the ratio-reward
    /// numerator switches from the instantaneous balance to the per-coin-capped effective balance
    /// (`coin_age::eff_balance_from_buckets`). Requires the `effective_daa` UtxoEntry field
    /// (hard fork: UTXO commitment changes at this boundary). `never()` until H4 is scheduled.
    pub coin_age_activation: ForkActivation,

    /// Coin-age VERIFICATION boundary (mirrors `ratio_verification_activation`): coinbase outputs
    /// are re-derived with the coin-age numerator and enforced only at/after this score, covering
    /// the post-activation migration window where trusted transition blocks may precede full
    /// cross-node determinism. `never()` until H4 is scheduled.
    pub coin_age_verification_activation: ForkActivation,

    /// Coin-age maturity period in DAA score. Defaults to `COIN_AGE_MATURITY_W` (24h); a
    /// Params field (not the const) so tests can shrink it to exercise the maturity ramp and
    /// the immature→mature bucket promotion.
    pub coin_age_maturity_w: u64,

    pub toccata_activation: ForkActivation,

    /// Activation of `OpZkPrecompile`. Has no effect before `toccata_activation`.
    pub zk_precompiles_activation: ForkActivation,
}

impl Params {
    /// Level-derivation anchor at/after `pom_maxlevel_v4_activation` (see the field doc).
    #[inline]
    #[must_use]
    pub fn max_block_level_at(&self, daa_score: u64) -> BlockLevel {
        resolve_max_block_level(self.pom_maxlevel_v4_activation, self.max_block_level, daa_score)
    }

    /// Returns the past median time sample rate
    #[inline]
    #[must_use]
    pub fn past_median_time_sample_rate(&self) -> u64 {
        self.blockrate.past_median_time_sample_rate
    }

    /// Returns the difficulty sample rate
    #[inline]
    #[must_use]
    pub fn difficulty_sample_rate(&self) -> u64 {
        self.blockrate.difficulty_sample_rate
    }

    /// Returns the target time per block (milliseconds)
    #[inline]
    #[must_use]
    pub fn target_time_per_block(&self) -> u64 {
        self.blockrate.target_time_per_block
    }

    /// Returns the expected number of blocks per second
    #[inline]
    #[must_use]
    pub fn bps(&self) -> u64 {
        1000 / self.blockrate.target_time_per_block
    }

    /// Returns the expected number of blocks per second throughout history (currently represented as [`ForkedParam`]).
    /// Required permanently in order to calculate the subsidy month from the current DAA score.
    #[inline]
    #[must_use]
    pub fn bps_history(&self) -> ForkedParam<u64> {
        ForkedParam::new(
            1000 / self.pre_crescendo_target_time_per_block,
            1000 / self.blockrate.target_time_per_block,
            self.crescendo_activation,
        )
    }

    /// Returns the forked per-dimension block mass limits.
    #[inline]
    #[must_use]
    pub fn block_mass_limits(&self) -> ForkedParam<BlockMassLimits> {
        let mut new_block_mass_limits = self.prior_block_mass_limits;
        new_block_mass_limits.transient = self.new_transient_mass_limit;
        ForkedParam::new(self.prior_block_mass_limits, new_block_mass_limits, self.toccata_activation)
    }

    /// Returns the forked cofactors for normalizing block mass dimensions.
    #[inline]
    #[must_use]
    pub fn block_mass_cofactors(&self) -> ForkedParam<MassCofactors> {
        self.block_mass_limits().map(|limits| limits.cofactors())
    }

    /// Returns the block mass limits used for mempool policy.
    ///
    /// Mempool policy lags the consensus transient mass relaxation, so transactions
    /// near activation are normalized by the stricter pre-activation limits.
    #[inline]
    #[must_use]
    pub fn mempool_block_mass_limits(&self) -> ForkedParam<BlockMassLimits> {
        let block_mass_limits = self.block_mass_limits();
        let prior_limits = block_mass_limits.before();
        let new_limits = block_mass_limits.after();
        assert_eq!(
            new_limits.compute, prior_limits.compute,
            "delaying mempool mass activation assumes the compute mass limit does not change"
        );
        assert_eq!(
            new_limits.storage, prior_limits.storage,
            "delaying mempool mass activation assumes the storage mass limit does not change"
        );
        assert!(
            new_limits.transient >= prior_limits.transient,
            "delaying mempool mass activation is only safe when the post-activation transient limit is not stricter"
        );

        block_mass_limits.with_delayed_activation(MEMPOOL_BLOCK_MASS_ACTIVATION_DELAY_SECONDS.saturating_mul(self.bps()))
    }

    /// Returns the mempool policy cofactors for normalizing block mass dimensions.
    #[inline]
    #[must_use]
    pub fn mempool_block_mass_cofactors(&self) -> ForkedParam<MassCofactors> {
        let cofactors = self.mempool_block_mass_limits().map(|limits| limits.cofactors());
        assert_eq!(
            cofactors.before().reference,
            cofactors.after().reference,
            "mempool mass normalization assumes the reference mass is stable across activation"
        );
        cofactors
    }

    /// Returns the forked maximum signature script length.
    #[inline]
    #[must_use]
    pub fn max_signature_script_len(&self) -> ForkedParam<usize> {
        ForkedParam::new(self.prior_max_signature_script_len, self.new_max_signature_script_len, self.toccata_activation)
    }

    pub fn ghostdag_k(&self) -> KType {
        self.blockrate.ghostdag_k
    }

    pub fn max_block_parents(&self) -> u8 {
        self.blockrate.max_block_parents
    }

    pub fn mergeset_size_limit(&self) -> u64 {
        self.blockrate.mergeset_size_limit
    }

    pub fn merge_depth(&self) -> u64 {
        self.blockrate.merge_depth
    }

    pub fn finality_depth(&self) -> u64 {
        self.blockrate.finality_depth
    }

    pub fn pruning_depth(&self) -> u64 {
        self.blockrate.pruning_depth
    }

    pub fn coinbase_maturity(&self) -> u64 {
        self.blockrate.coinbase_maturity
    }

    pub fn finality_duration_in_milliseconds(&self) -> u64 {
        self.blockrate.target_time_per_block * self.blockrate.finality_depth
    }

    pub fn difficulty_window_duration_in_block_units(&self) -> u64 {
        self.blockrate.difficulty_sample_rate * self.difficulty_window_size as u64
    }

    pub fn expected_difficulty_window_duration_in_milliseconds(&self) -> u64 {
        self.blockrate.target_time_per_block * self.blockrate.difficulty_sample_rate * self.difficulty_window_size as u64
    }

    /// Returns the depth at which the anticone of a chain block is final (i.e., is a permanently closed set).
    /// Based on the analysis at <https://github.com/kaspanet/docs/blob/main/Reference/prunality/Prunality.pdf>
    /// and on the decomposition of merge depth (rule R-I therein) from finality depth (φ)
    pub fn anticone_finalization_depth(&self) -> u64 {
        let anticone_finalization_depth = self.blockrate.finality_depth
            + self.blockrate.merge_depth
            + 4 * self.blockrate.mergeset_size_limit * self.blockrate.ghostdag_k as u64
            + 2 * self.blockrate.ghostdag_k as u64
            + 2;

        // In mainnet it's guaranteed that `self.pruning_depth` is greater
        // than `anticone_finalization_depth`, but for some tests we use
        // a smaller (unsafe) pruning depth, so we return the minimum of
        // the two to avoid a situation where a block can be pruned and
        // not finalized.
        min(self.blockrate.pruning_depth, anticone_finalization_depth)
    }

    pub fn block_version(&self) -> ForkedParam<u16> {
        ForkedParam::new(BLOCK_VERSION, TOCCATA_BLOCK_VERSION, self.toccata_activation)
    }

    pub fn network_name(&self) -> String {
        self.net.to_prefixed()
    }

    pub fn prefix(&self) -> Prefix {
        self.net.into()
    }

    pub fn default_p2p_port(&self) -> u16 {
        self.net.default_p2p_port()
    }

    pub fn default_rpc_port(&self) -> u16 {
        self.net.default_rpc_port()
    }

    pub fn override_params(self, overrides: OverrideParams) -> Self {
        Self {
            dns_seeders: self.dns_seeders,
            automatic_ban_exemptions: self.automatic_ban_exemptions,
            net: self.net,
            genesis: self.genesis.clone(),

            timestamp_deviation_tolerance: overrides.timestamp_deviation_tolerance.unwrap_or(self.timestamp_deviation_tolerance),

            max_difficulty_target: self.max_difficulty_target,
            max_difficulty_target_f64: self.max_difficulty_target_f64,

            difficulty_window_size: overrides.difficulty_window_size.unwrap_or(self.difficulty_window_size),
            past_median_time_window_size: overrides.past_median_time_window_size.unwrap_or(self.past_median_time_window_size),
            min_difficulty_window_size: overrides.min_difficulty_window_size.unwrap_or(self.min_difficulty_window_size),

            coinbase_payload_script_public_key_max_len: overrides
                .coinbase_payload_script_public_key_max_len
                .unwrap_or(self.coinbase_payload_script_public_key_max_len),

            max_coinbase_payload_len: overrides.max_coinbase_payload_len.unwrap_or(self.max_coinbase_payload_len),

            max_tx_inputs: overrides.max_tx_inputs.unwrap_or(self.max_tx_inputs),
            max_tx_outputs: overrides.max_tx_outputs.unwrap_or(self.max_tx_outputs),
            prior_max_signature_script_len: overrides.prior_max_signature_script_len.unwrap_or(self.prior_max_signature_script_len),
            new_max_signature_script_len: overrides.new_max_signature_script_len.unwrap_or(self.new_max_signature_script_len),
            max_script_public_key_len: overrides.max_script_public_key_len.unwrap_or(self.max_script_public_key_len),
            mass_per_tx_byte: overrides.mass_per_tx_byte.unwrap_or(self.mass_per_tx_byte),
            mass_per_script_pub_key_byte: overrides.mass_per_script_pub_key_byte.unwrap_or(self.mass_per_script_pub_key_byte),
            mass_per_sig_op: overrides.mass_per_sig_op.unwrap_or(self.mass_per_sig_op),
            prior_block_mass_limits: overrides.prior_block_mass_limits.unwrap_or(self.prior_block_mass_limits),
            new_transient_mass_limit: overrides.new_transient_mass_limit.unwrap_or(self.new_transient_mass_limit),
            block_lane_limits: overrides.block_lane_limits.unwrap_or(self.block_lane_limits),

            storage_mass_parameter: overrides.storage_mass_parameter.unwrap_or(self.storage_mass_parameter),

            deflationary_phase_daa_score: overrides.deflationary_phase_daa_score.unwrap_or(self.deflationary_phase_daa_score),

            pre_deflationary_phase_base_subsidy: overrides
                .pre_deflationary_phase_base_subsidy
                .unwrap_or(self.pre_deflationary_phase_base_subsidy),

            skip_proof_of_work: overrides.skip_proof_of_work.unwrap_or(self.skip_proof_of_work),

            max_block_level: overrides.max_block_level.unwrap_or(self.max_block_level),

            pruning_proof_m: overrides.pruning_proof_m.unwrap_or(self.pruning_proof_m),

            blockrate: overrides.blockrate.clone().unwrap_or(self.blockrate.clone()),

            pre_crescendo_target_time_per_block: overrides
                .pre_crescendo_target_time_per_block
                .unwrap_or(self.pre_crescendo_target_time_per_block),

            crescendo_activation: overrides.crescendo_activation.unwrap_or(self.crescendo_activation),

            model_cap_enforcement_activation: overrides
                .model_cap_enforcement_activation
                .unwrap_or(self.model_cap_enforcement_activation),

            inference_reward_minimums: overrides
                .inference_reward_minimums
                .unwrap_or(self.inference_reward_minimums),

            opoi_v2_activation: self.opoi_v2_activation,

            inference_reward_minimums_v2: self.inference_reward_minimums_v2,

            pom_activation: self.pom_activation,

            very_light_activation: self.very_light_activation,

            pom_level_activation: self.pom_level_activation,

            inference_min_h2_activation: self.inference_min_h2_activation,
            inference_reward_minimums_v2_h2: self.inference_reward_minimums_v2_h2,

            pow_salt_v2_activation: self.pow_salt_v2_activation,

            pow_salt_v4_activation: self.pow_salt_v4_activation,

            pom_maxlevel_v4_activation: self.pom_maxlevel_v4_activation,
            pom_v4_activation: self.pom_v4_activation,
            pom_v5_activation: self.pom_v5_activation,
            h10_activation: self.h10_activation,

            ratio_reward_activation: self.ratio_reward_activation,
            ratio_verification_activation: self.ratio_verification_activation,
            difficulty_reset_activation: self.difficulty_reset_activation,
            difficulty_reset_activation_h4: self.difficulty_reset_activation_h4,
            difficulty_reset_activation_h5: self.difficulty_reset_activation_h5,
            difficulty_reset_activation_h5_3: self.difficulty_reset_activation_h5_3,
            difficulty_reset_activation_h5_4: self.difficulty_reset_activation_h5_4,
            difficulty_reset_activation_h6: self.difficulty_reset_activation_h6,
            difficulty_reset_activation_v4: self.difficulty_reset_activation_v4,
            h6_reset_bits: self.h6_reset_bits,
            difficulty_reset_activation_h9: self.difficulty_reset_activation_h9,
            h9_reset_bits: self.h9_reset_bits,
            h5_activation: self.h5_activation,
            h5_1_activation: self.h5_1_activation,
            h5_2_activation: self.h5_2_activation,
            pom_v3_activation: self.pom_v3_activation,
            service_bond_v2_activation: self.service_bond_v2_activation,
            reward_routing_activation: self.reward_routing_activation,
            private_inference_activation: self.private_inference_activation,
            verifiable_inference_activation: self.verifiable_inference_activation,
            trace_shape_activation: self.trace_shape_activation,
            trace_prefix_activation: self.trace_prefix_activation,
            trace_audit_activation: self.trace_audit_activation,
            trace_sanction_activation: self.trace_sanction_activation,
            trace_context_activation: self.trace_context_activation,
            reward_draw_activation: self.reward_draw_activation,
            service_window_v3_activation: self.service_window_v3_activation,
            trace_dedup_activation: self.trace_dedup_activation,
            ratio_reward_v3_activation: self.ratio_reward_v3_activation,
            trace_chain_activation: self.trace_chain_activation,
            block_task_activation: self.block_task_activation,
            trace_seed_bind_activation: self.trace_seed_bind_activation,
            attention_activation: self.attention_activation,
            service_ledger_activation: self.service_ledger_activation,
            production_index_activation: self.production_index_activation,
            exact_verification_activation: self.exact_verification_activation,
            suspension_pov_activation: self.suspension_pov_activation,
            untraced_response_activation: self.untraced_response_activation,
            answer_shape_window_activation: self.answer_shape_window_activation,
            one_miss_per_request_activation: self.one_miss_per_request_activation,
            uniform_strike_activation: self.uniform_strike_activation,
            audit_queue_activation: self.audit_queue_activation,
            pad_margin_activation: self.pad_margin_activation,
            ratio_probation_activation: self.ratio_probation_activation,
            h18_activation: self.h18_activation,
            h19_activation: self.h19_activation,
            ignition_activation: self.ignition_activation,
            trace_slot_activation: self.trace_slot_activation,
            key_release_activation: self.key_release_activation,
            service_control_key: overrides.service_control_key.unwrap_or(self.service_control_key),
            krx_rate_key: overrides.krx_rate_key.unwrap_or(self.krx_rate_key),
            reward_grid: overrides.reward_grid.unwrap_or(self.reward_grid),
            service_burnable_window_daa: overrides.service_burnable_window_daa.unwrap_or(self.service_burnable_window_daa),
            service_strike_interval_daa: overrides.service_strike_interval_daa.unwrap_or(self.service_strike_interval_daa),
            service_suspension_daa: overrides.service_suspension_daa.unwrap_or(self.service_suspension_daa),
            service_standing_lag_daa: overrides.service_standing_lag_daa.unwrap_or(self.service_standing_lag_daa),

            chain_anchor: self.chain_anchor,
            service_state_checkpoint: self.service_state_checkpoint,

            ratio_reward_window: overrides.ratio_reward_window.unwrap_or(self.ratio_reward_window),
            ratio_reward_window_daa: overrides.ratio_reward_window_daa.unwrap_or(self.ratio_reward_window_daa),

            coin_age_activation: self.coin_age_activation,
            coin_age_verification_activation: self.coin_age_verification_activation,
            coin_age_maturity_w: self.coin_age_maturity_w,
            toccata_activation: overrides.toccata_activation.unwrap_or(self.toccata_activation),
            zk_precompiles_activation: overrides.zk_precompiles_activation.unwrap_or(self.zk_precompiles_activation),
        }
    }
}

impl Deref for Params {
    type Target = BlockrateParams;

    fn deref(&self) -> &Self::Target {
        &self.blockrate
    }
}

impl DerefMut for Params {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.blockrate
    }
}

impl From<NetworkType> for Params {
    fn from(value: NetworkType) -> Self {
        match value {
            NetworkType::Mainnet => MAINNET_PARAMS,
            NetworkType::Testnet => TESTNET_PARAMS,
            NetworkType::Devnet => DEVNET_PARAMS,
            NetworkType::Simnet => SIMNET_PARAMS,
        }
    }
}

impl From<NetworkId> for Params {
    fn from(value: NetworkId) -> Self {
        match value.network_type {
            NetworkType::Mainnet => MAINNET_PARAMS,
            NetworkType::Testnet => match value.suffix {
                Some(10) => TESTNET_PARAMS,
                Some(x) => panic!("Testnet suffix {} is not supported", x),
                None => panic!("Testnet suffix not provided"),
            },
            NetworkType::Devnet => DEVNET_PARAMS,
            NetworkType::Simnet => SIMNET_PARAMS,
        }
    }
}

const MAINNET_BOOTSTRAP_PEER: &str = "141.95.35.181";

pub const MAINNET_PARAMS: Params = Params {
    // A literal IP is valid here: the seeder string is resolved through
    // `(seeder, default_port).to_socket_addrs()`, which parses an IP address before
    // falling back to a DNS lookup. It acts as a fixed bootstrap peer on port 22111.
    dns_seeders: &["seed.keryx-labs.com", MAINNET_BOOTSTRAP_PEER],
    automatic_ban_exemptions: &[MAINNET_BOOTSTRAP_PEER],
    net: NetworkId::new(NetworkType::Mainnet),
    genesis: GENESIS,
    timestamp_deviation_tolerance: TIMESTAMP_DEVIATION_TOLERANCE,
    max_difficulty_target: MAX_DIFFICULTY_TARGET,
    max_difficulty_target_f64: MAX_DIFFICULTY_TARGET_AS_F64,
    past_median_time_window_size: MEDIAN_TIME_SAMPLED_WINDOW_SIZE as usize,
    difficulty_window_size: DIFFICULTY_SAMPLED_WINDOW_SIZE as usize,
    min_difficulty_window_size: MIN_DIFFICULTY_WINDOW_SIZE,
    coinbase_payload_script_public_key_max_len: 150,
    max_coinbase_payload_len: 2048,

    // Limit the cost of calculating compute/transient/storage masses
    max_tx_inputs: 1000,
    max_tx_outputs: 1000,
    // Transient mass enforces a limit of 125Kb, however script engine max scripts size is 10Kb so there's no point in surpassing that.
    prior_max_signature_script_len: PRIOR_MAX_SIGNATURE_SCRIPT_LEN,
    new_max_signature_script_len: NEW_MAX_SIGNATURE_SCRIPT_LEN,
    // Compute mass enforces a limit of ~45.5Kb, however script engine max scripts size is 10Kb so there's no point in surpassing that.
    // Note that storage mass will kick in and gradually penalize also for lower lengths (generalized KIP-0009, plurality will be high).
    max_script_public_key_len: 10_000,

    mass_per_tx_byte: 1,
    mass_per_script_pub_key_byte: 10,
    mass_per_sig_op: 1000,
    prior_block_mass_limits: BlockMassLimits::with_shared_limit(500_000),
    new_transient_mass_limit: 1_000_000,
    block_lane_limits: BlockLaneLimits { lanes_per_block: DEFAULT_LANES_PER_BLOCK_LIMIT, gas_per_lane: DEFAULT_GAS_PER_LANE_LIMIT },

    storage_mass_parameter: STORAGE_MASS_PARAMETER,

    // Keryx launches at 10 BPS from genesis with Crescendo always active.
    // No pre-emission bootstrapping phase is needed — the emission schedule starts at block 0.
    deflationary_phase_daa_score: 0,
    pre_deflationary_phase_base_subsidy: TenBps::pre_deflationary_phase_base_subsidy(),
    skip_proof_of_work: false,
    max_block_level: 225,
    pruning_proof_m: 1000,

    blockrate: BlockrateParams::new::<10>(),

    pre_crescendo_target_time_per_block: TenBps::target_time_per_block(),

    crescendo_activation: ForkActivation::new(0),

    // Hardfork activation: 2026-05-28 15:00 UTC — DAA 11_409_033 + ~4_140_000 (115h × 10 BPS).
    model_cap_enforcement_activation: ForkActivation::new(15_550_000),
    inference_reward_minimums: INFERENCE_REWARD_MINIMUMS,

    // OPoI v2: uncensored lineup swap. Mainnet H = DAA 37_780_000 (2026-06-26 18:00 UTC), bundled
    // with PoM + ratio-reward into a single hardfork. MUST equal the miner's OPOI_V2_ACTIVATION_DAA.
    opoi_v2_activation: ForkActivation::new(37_780_000),
    inference_reward_minimums_v2: INFERENCE_REWARD_MINIMUMS_V2,

    // PoM possession: mainnet H = DAA 37_780_000 (2026-06-26 18:00 UTC). This is a mining-algorithm
    // hardfork (kHeavyHash → Proof-of-Model) — every miner MUST run a PoM binary with the pinned
    // GGUF models by H, and pom_activation MUST equal the miner's POM_ACTIVATION_DAA, or its blocks
    // are rejected and it forks off the chain.
    pom_activation: ForkActivation::new(37_780_000),
    very_light_activation: ForkActivation::new(38_951_445), // H2 = frozen frontier; mirrors miner VERY_LIGHT_ACTIVATION_DAA

    // PoM block-level hardfork (H3): restores header-only PoW verification + real block levels
    // (pruning proof un-degeneration, from-scratch IBD), salts the pph words feeding the PoM
    // folds (POM_H3_PPH_SALT, forced update) and aligns the coinbase output cap with the OPoI
    // builder (3*(K+1)+4). Full hardfork — header format + hash change, every node AND miner
    // must upgrade before this score. DAA picked 2026-07-05 08:49 UTC (tip 43,117,871)
    // targeting activation ≈ 2026-07-05 18:00 UTC (~17:55–18:10 at 10–9.7 DAA/s).
    // MUST mirror the miner's H3 activation (POM_LEVEL_ACTIVATION_DAA) for the running network.
    pom_level_activation: ForkActivation::new(43_450_000),

    // H2 inference_reward minimums (adds Qwen3-1.7B + 70B-Q2, missed when the H2 lineup shipped).
    // Gated at the H3 DAA (43_450_000): H3 is a hard fork that forces every node onto v1.3.1,
    // which already carries this floor table, so the minimums activate in the same single event
    // instead of a separate ~2026-07-09 point to coordinate. Soft-fork semantics (new-valid ⊆
    // old-valid). NOT gated at very_light_activation (past) to avoid re-validation divergence.
    inference_min_h2_activation: ForkActivation::new(43_450_000),
    inference_reward_minimums_v2_h2: INFERENCE_REWARD_MINIMUMS_V2_H2,

    // PoW SALT v2: emergency activation 2026-05-30 ~15:00 UTC.
    // DAA estimate: 16_501_908 (current) + 774_000 (21.5h × 10 BPS) = 17_275_908 → rounded down for 2 min margin.
    pow_salt_v2_activation: ForkActivation::new(17_275_000),

    // PoW SALT v4: chain relaunch on stock difficulty. At this score the salt switches v2→v4,
    // forking cleanly away from the abandoned SALT-v3 / diff-1-spiral chain. Same DAA as the
    // old v3 gate so a datadir restored from before this point continues seamlessly into v4.
    pow_salt_v4_activation: ForkActivation::new(21_932_751),
    pom_maxlevel_v4_activation: ForkActivation::new(79_210_000), // relaunch frontier
    pom_v4_activation: ForkActivation::new(79_210_000), // relaunch frontier
    pom_v5_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    h10_activation: ForkActivation::new(H10_ACTIVATION_DAA),

    // Ratio-reward (holder-weighted miner cut). Mainnet activation H = DAA 37_780_000, targeting
    // 2026-06-26 18:00 UTC at 10 BPS (measured: DAA 34_950_043 at 2026-06-23 11:24 UTC; +282_960 s
    // × 10 = +2_829_600, rounded up ~36 s for a small margin so it lands at/after the announced time).
    // Node-only gate (the miner has no ratio-reward logic). Before H the placeholder map is empty ⇒
    // no-op, IBD/old blocks unaffected.
    ratio_reward_activation: ForkActivation::new(37_780_000),
    // Coinbase ratio/tier enforcement boundary. Confirmed cross-node determinism (archival vs pruned
    // compute identical balance + prefix-sum production ⇒ identical coinbase) in observe-only mode, so
    // enforcement is re-enabled at/after this DAA. Set ABOVE the post-relaunch transition blocks (which
    // were mined with a stale balance index before the fix) so they stay trusted; only the cleanly
    // computed blocks above it are enforced. Below this score the coinbase is trusted (utxo_commitment
    // pins state) — covers both the non-revalidatable pre-relaunch history and the transition blocks.
    ratio_verification_activation: ForkActivation::new(38_980_000),
    // Difficulty reset (chain relaunch). H = DAA 37_780_000 shed almost all pre-fork hashrate
    // (non-PoM pools cut off), leaving stock difficulty calibrated to ~456 GH/s while only the
    // PoM hashrate (~tens of MH/s) remained valid → chain froze at the fork.
    // Gated AT the fork DAA (= ratio-reward activation, the clean/corrupt boundary): the relaunch
    // base is a pre-fork datadir synced to the last block with daa < H (the fork-era blocks at
    // daa >= H are auto-rejected by the deterministic coinbase/difficulty), so re-mining starts
    // with virtual_daa_score >= H and the reset fires on the very first re-mined block. The reset
    // filters the difficulty window down to samples with daa_score >= this score — only the top
    // boundary layer (well under MIN_DIFFICULTY_WINDOW_SIZE=150) — so the calc falls back to
    // genesis.bits. The chain relaunches at the launch target and the DAA re-converges upward to
    // the real PoM hashrate within one window. MUST match across all honest nodes.
    difficulty_reset_activation: ForkActivation::new(38_951_445),
    // H4 relaunch difficulty reset — additive, driven by the single H4 flip point.
    difficulty_reset_activation_h4: ForkActivation::new(H4_ACTIVATION_DAA),
    // H5 relaunch difficulty reset — additive, gated at the same DAA as the H5 bundle. The relaunch
    // base is the archival datadir synced to the live tip; the gate equals the frozen
    // virtual_daa_score (59_009_037) — the daa_score every newly-mined block will carry (a template
    // inherits the virtual's daa, NOT virtual+1) — so all stored H4/walk_v1 blocks (daa <=
    // 59_009_036, plus f4ba3d20 at 59_009_012) stay pre-H5 and the very first re-mined block fires
    // the reset, same as H4.
    difficulty_reset_activation_h5: ForkActivation::new(H5_ACTIVATION_DAA),
    difficulty_reset_activation_h5_3: ForkActivation::new(H5_3_ACTIVATION_DAA),
    // H5.4 relaunch difficulty reset — additive, gate = the frozen virtual daa of the v1.4.2
    // relaunch chain (see H5_4_ACTIVATION_DAA for the placement rule).
    difficulty_reset_activation_h5_4: ForkActivation::new(H5_4_ACTIVATION_DAA),
    // H6 reset — armed together with `pom_v3_activation`, at the same score. Target set to the
    // testnet H6 value: sized for the hashrate present at a cold restart, not a live crossing.
    // The difficulty window re-converges upward as miners return.
    difficulty_reset_activation_h6: ForkActivation::new(76_316_623),
    difficulty_reset_activation_v4: ForkActivation::new(79_210_000),
    h6_reset_bits: Some(0x1f7fffff),
    difficulty_reset_activation_h9: ForkActivation::new(H9_ACTIVATION_DAA),
    // D = 25 000: one GPU at 500 kH/s under a PoM v4 walk.
    h9_reset_bits: Some(0x1f014f8b),
    // H5 bundle gate — set to the relaunch tip DAA. Every H5 feature flips at this score.
    h5_activation: ForkActivation::new(H5_ACTIVATION_DAA),
    // H5.1 emergency relaunch — gate = virtual daa of the isolated base (2026-07-24).
    h5_1_activation: ForkActivation::new(H5_1_ACTIVATION_DAA),
    h5_2_activation: ForkActivation::new(H5_2_ACTIVATION_DAA),
    // H6 matrix walk, armed together with its difficulty-reset companion at the same score.
    // Gate = virtual daa of the relaunch base: active from the first post-relaunch block.
    pom_v3_activation: ForkActivation::new(76_316_623),
    // H7 service-bond v2. Scheduled for 2026-08-17 20:00 CEST: measured from daa 77_196_191 at
    // 09:01 UTC at the chain's own rate over the preceding hours (~10.12 daa/s).
    service_bond_v2_activation: ForkActivation::new(77_525_000),
    reward_routing_activation: ForkActivation::new(79_210_000),
    private_inference_activation: ForkActivation::new(H14_ACTIVATION_DAA),
    verifiable_inference_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_shape_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_prefix_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_audit_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_sanction_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_context_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    reward_draw_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    service_window_v3_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_dedup_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    ratio_reward_v3_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    trace_chain_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    block_task_activation: ForkActivation::never(),
    trace_seed_bind_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    attention_activation: ForkActivation::new(H15_ACTIVATION_DAA),
    service_ledger_activation: ForkActivation::new(H11_ACTIVATION_DAA),
    production_index_activation: ForkActivation::new(H12_ACTIVATION_DAA),
    exact_verification_activation: ForkActivation::new(H13_ACTIVATION_DAA),
    suspension_pov_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    untraced_response_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    answer_shape_window_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    one_miss_per_request_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    uniform_strike_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    audit_queue_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    pad_margin_activation: ForkActivation::new(H16_ACTIVATION_DAA),
    ratio_probation_activation: ForkActivation::new(H17_ACTIVATION_DAA),
    h18_activation: ForkActivation::new(H18_ACTIVATION_DAA),
    h19_activation: ForkActivation::new(H19_ACTIVATION_DAA),
    ignition_activation: ForkActivation::new(IGNITION_ACTIVATION_DAA),
    trace_slot_activation: ForkActivation::new(IGNITION_ACTIVATION_DAA),
    key_release_activation: ForkActivation::new(IGNITION_ACTIVATION_DAA),
    service_control_key: keryx_hashes::Hash::from_bytes(SERVICE_CONTROL_KEY),
    krx_rate_key: keryx_hashes::Hash::from_bytes(KRX_RATE_KEY),
    reward_grid: REWARD_GRID,
    service_burnable_window_daa: crate::collateral::SERVICE_BURNABLE_WINDOW_DAA,
    service_strike_interval_daa: crate::collateral::SERVICE_STRIKE_INTERVAL_DAA,
    service_suspension_daa: crate::collateral::SERVICE_SUSPENSION_DAA,
    service_standing_lag_daa: crate::collateral::SERVICE_STANDING_LAG_DAA,
    chain_anchor: Some((CHAIN_ANCHOR_HASH, CHAIN_ANCHOR_DAA)),
    service_state_checkpoint: Some((SERVICE_STATE_CHECKPOINT_DAA, SERVICE_STATE_CHECKPOINT)),
    ratio_reward_window: RATIO_REWARD_WINDOW,
    ratio_reward_window_daa: RATIO_REWARD_WINDOW_DAA,

    // Coin-age holder-reward (v3): DORMANT until the H4 hard fork is scheduled. The whole
    // machinery (effective_daa UtxoEntry field, bucket indexes, maturation queue), plus the
    // recalibrated ratio-reward v2 bracket table, gates here — one hardfork, one gate.
    // Both driven by the single `H4_ACTIVATION_DAA` flip point (set it at release).
    coin_age_activation: ForkActivation::new(H4_ACTIVATION_DAA),
    coin_age_verification_activation: ForkActivation::new(H4_ACTIVATION_DAA),
    coin_age_maturity_w: COIN_AGE_MATURITY_W,

    toccata_activation: ForkActivation::new(H19_ACTIVATION_DAA),
    zk_precompiles_activation: ForkActivation::never(),
};

pub const TESTNET_PARAMS: Params = Params {
    dns_seeders: &[],
    automatic_ban_exemptions: &[],
    net: NetworkId::with_suffix(NetworkType::Testnet, 10),
    genesis: TESTNET_GENESIS,
    timestamp_deviation_tolerance: TIMESTAMP_DEVIATION_TOLERANCE,
    max_difficulty_target: MAX_DIFFICULTY_TARGET,
    max_difficulty_target_f64: MAX_DIFFICULTY_TARGET_AS_F64,
    past_median_time_window_size: MEDIAN_TIME_SAMPLED_WINDOW_SIZE as usize,
    difficulty_window_size: DIFFICULTY_SAMPLED_WINDOW_SIZE as usize,
    min_difficulty_window_size: MIN_DIFFICULTY_WINDOW_SIZE,
    coinbase_payload_script_public_key_max_len: 150,
    max_coinbase_payload_len: 2048,

    // Limit the cost of calculating compute/transient/storage masses
    max_tx_inputs: 1000,
    max_tx_outputs: 1000,
    // Transient mass enforces a limit of 125Kb, however script engine max scripts size is 10Kb so there's no point in surpassing that.
    prior_max_signature_script_len: PRIOR_MAX_SIGNATURE_SCRIPT_LEN,
    new_max_signature_script_len: NEW_MAX_SIGNATURE_SCRIPT_LEN,
    // Compute mass enforces a limit of ~45.5Kb, however script engine max scripts size is 10Kb so there's no point in surpassing that.
    // Note that storage mass will kick in and gradually penalize also for lower lengths (generalized KIP-0009, plurality will be high).
    max_script_public_key_len: 10_000,

    mass_per_tx_byte: 1,
    mass_per_script_pub_key_byte: 10,
    mass_per_sig_op: 1000,
    prior_block_mass_limits: BlockMassLimits::with_shared_limit(500_000),
    new_transient_mass_limit: 1_000_000,
    block_lane_limits: BlockLaneLimits { lanes_per_block: DEFAULT_LANES_PER_BLOCK_LIMIT, gas_per_lane: DEFAULT_GAS_PER_LANE_LIMIT },

    storage_mass_parameter: STORAGE_MASS_PARAMETER,

    // Keryx testnet launches at 10 BPS from genesis with Crescendo always active.
    deflationary_phase_daa_score: 0,
    pre_deflationary_phase_base_subsidy: TenBps::pre_deflationary_phase_base_subsidy(),
    skip_proof_of_work: false,
    max_block_level: 250,
    pruning_proof_m: 1000,

    blockrate: BlockrateParams::new::<10>().with_depths(6_000, 33_000, 6_000).with_sample_rates(10, 4),

    pre_crescendo_target_time_per_block: TenBps::target_time_per_block(),

    crescendo_activation: ForkActivation::new(0),

    // Testnet: model capability + inference_reward enforcement ON from genesis, so the
    // legacy lineup is enforced from block 0 and the v2 swap below is the only transition.
    model_cap_enforcement_activation: ForkActivation::always(),
    inference_reward_minimums: INFERENCE_REWARD_MINIMUMS,

    // Testnet mirrors the current mainnet state from genesis: every fork shipped on mainnet
    // is active from the first blocks, so the only transition exercised on this testnet is
    // Ignition at `TESTNET_IGNITION_ACTIVATION_DAA`.
    opoi_v2_activation: ForkActivation::new(0),
    inference_reward_minimums_v2: INFERENCE_REWARD_MINIMUMS_V2,

    // PoM possession: active from genesis (mainnet-state baseline).
    pom_activation: ForkActivation::new(1),
    very_light_activation: ForkActivation::new(0), // H2 5-tier lineup from genesis
    // H3 block levels: active from the first mined block (mainnet-state baseline; the H3
    // transition was rehearsed on the previous testnet). `new(1)` and NOT `new(0)`/`always()`:
    // this activation also drives the global header-hashing switch (`init_pom_level_activation`),
    // and genesis (daa 0) must keep its pinned legacy hash, which does not commit
    // `pom_final_state`. MUST mirror the miner's testnet activation.
    pom_level_activation: ForkActivation::new(1),
    inference_min_h2_activation: ForkActivation::new(0),
    inference_reward_minimums_v2_h2: INFERENCE_REWARD_MINIMUMS_V2_H2,

    // PoW SALT v2: testnet active from genesis (no mid-chain transition — only opoi_v2
    // at DAA 1000 transitions on this testnet). Mainnet keeps new(17_275_000).
    pow_salt_v2_activation: ForkActivation::new(0),

    // PoW SALT v4: active from genesis on testnet to mirror the live mainnet PoW (salt v4)
    // during the pre-PoM era, so the kHeavyHash→PoM transition test is a faithful H rehearsal.
    pow_salt_v4_activation: ForkActivation::new(0),
    pom_maxlevel_v4_activation: ForkActivation::new(1),
    pom_v4_activation: ForkActivation::new(1),
    pom_v5_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    h10_activation: ForkActivation::new(TESTNET_H10_ACTIVATION_DAA),

    // Ratio-reward: active from genesis (mainnet-state baseline).
    ratio_reward_activation: ForkActivation::new(0),
    ratio_verification_activation: ForkActivation::new(0), // no corrupted history on testnet — verify all
    // Testnet has no frozen-chain history to relaunch from; the H2 difficulty reset stays disabled.
    difficulty_reset_activation: ForkActivation::never(),
    // No frozen chain to relaunch from on a fresh testnet — the relaunch resets stay disabled.
    difficulty_reset_activation_h4: ForkActivation::never(),
    difficulty_reset_activation_h5: ForkActivation::never(),
    difficulty_reset_activation_h5_3: ForkActivation::never(),
    difficulty_reset_activation_h5_4: ForkActivation::never(),
    // Deliberately ONE ABOVE pom_v3_activation here, unlike mainnet where the two coincide.
    // `is_within_range_from_activation` is false for an always-active gate, so a value of 0 would
    // open no reset window at all and the chain would sit at genesis bits (0x1e7fffff) — one
    // exponent step, i.e. 256x harder than the reset target, which starves a single-GPU testnet.
    // At 1 the window covers [1, 26_441), far past the H7 gate.
    difficulty_reset_activation_h6: ForkActivation::new(1),
    difficulty_reset_activation_v4: ForkActivation::new(1),
    h6_reset_bits: Some(0x1f7fffff),
    difficulty_reset_activation_h9: ForkActivation::never(),
    h9_reset_bits: None,
    h5_activation: ForkActivation::new(0),
    h5_1_activation: ForkActivation::new(0),
    h5_2_activation: ForkActivation::new(0),
    // H6 matrix walk from genesis: this testnet starts in the mainnet's post-H6 state, so the
    // only era transition it crosses is H7. It MUST be 0 and not 1 — the miner keeps no pre-H6
    // model lineup, so below this gate it has no model to walk and cannot mine at all. Genesis
    // itself is committed without body validation, so the mandatory escrow delegation never
    // applies to it. MUST mirror the miner's gate.
    pom_v3_activation: ForkActivation::new(1),
    // H7 service-bond v2 — arm ABOVE the live testnet tip before deploying: the fold is sealed,
    // flipping it below already-folded history splits the testnet.
    service_bond_v2_activation: ForkActivation::new(0),
    reward_routing_activation: ForkActivation::new(0),
    // Private inference — arm ABOVE the live testnet tip before deploying: the fold is sealed,
    // flipping it below already-folded history splits the testnet.
    private_inference_activation: ForkActivation::new(1),
    verifiable_inference_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_shape_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_prefix_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_audit_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_sanction_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_context_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    reward_draw_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    service_window_v3_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_dedup_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    ratio_reward_v3_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    trace_chain_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    block_task_activation: ForkActivation::never(),
    trace_seed_bind_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    attention_activation: ForkActivation::new(TESTNET_H15_ACTIVATION_DAA),
    service_ledger_activation: ForkActivation::new(1),
    production_index_activation: ForkActivation::new(1),
    exact_verification_activation: ForkActivation::new(1),
    suspension_pov_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    untraced_response_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    answer_shape_window_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    one_miss_per_request_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    uniform_strike_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    audit_queue_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    pad_margin_activation: ForkActivation::new(TESTNET_H16_ACTIVATION_DAA),
    ratio_probation_activation: ForkActivation::new(TESTNET_H17_ACTIVATION_DAA),
    h18_activation: ForkActivation::new(TESTNET_H18_ACTIVATION_DAA),
    h19_activation: ForkActivation::new(TESTNET_H19_ACTIVATION_DAA),
    ignition_activation: ForkActivation::new(TESTNET_IGNITION_ACTIVATION_DAA),
    trace_slot_activation: ForkActivation::new(TESTNET_IGNITION_ACTIVATION_DAA),
    key_release_activation: ForkActivation::new(TESTNET_IGNITION_ACTIVATION_DAA),
    service_control_key: keryx_hashes::Hash::from_bytes(SERVICE_CONTROL_KEY),
    krx_rate_key: keryx_hashes::Hash::from_bytes(KRX_RATE_KEY),
    reward_grid: TESTNET_REWARD_GRID,
    service_burnable_window_daa: 6_000,
    service_strike_interval_daa: 3_000,
    service_suspension_daa: 6_000,
    service_standing_lag_daa: 9_000,
    chain_anchor: None,
    service_state_checkpoint: None,
    // Testnet override: shrink the production window to ~100 s (1_000 blocks @ 10 BPS) instead of
    // the 24h mainnet value, so the holder ratio climbs through its brackets within a test session
    // rather than ~30 days. Still well under pruning_depth. Same shrink for the H3 daa window.
    ratio_reward_window: 1_000,
    ratio_reward_window_daa: 1_000,

    // Coin-age holder-reward (v3): active from genesis with the rest of the mainnet state — FIFO
    // anchors, per-coin muhash field, effective-balance ratio numerator and the recalibrated
    // ratio-reward v2 bracket table all apply from block 0, with the shrunk maturity ramp (W=2_000).
    coin_age_activation: ForkActivation::new(0),
    coin_age_verification_activation: ForkActivation::new(0),
    coin_age_maturity_w: 2_000,

    toccata_activation: ForkActivation::new(TESTNET_H19_ACTIVATION_DAA),
    zk_precompiles_activation: ForkActivation::never(),
};

pub const SIMNET_PARAMS: Params = Params {
    dns_seeders: &[],
    automatic_ban_exemptions: &[],
    net: NetworkId::new(NetworkType::Simnet),
    genesis: SIMNET_GENESIS,
    timestamp_deviation_tolerance: TIMESTAMP_DEVIATION_TOLERANCE,
    max_difficulty_target: MAX_DIFFICULTY_TARGET,
    max_difficulty_target_f64: MAX_DIFFICULTY_TARGET_AS_F64,
    past_median_time_window_size: MEDIAN_TIME_SAMPLED_WINDOW_SIZE as usize,
    difficulty_window_size: DIFFICULTY_SAMPLED_WINDOW_SIZE as usize,
    min_difficulty_window_size: MIN_DIFFICULTY_WINDOW_SIZE,

    deflationary_phase_daa_score: TenBps::deflationary_phase_daa_score(),
    pre_deflationary_phase_base_subsidy: TenBps::pre_deflationary_phase_base_subsidy(),
    coinbase_payload_script_public_key_max_len: 150,
    max_coinbase_payload_len: 2048,

    max_tx_inputs: 1000,
    max_tx_outputs: 1000,
    prior_max_signature_script_len: NEW_MAX_SIGNATURE_SCRIPT_LEN,
    new_max_signature_script_len: NEW_MAX_SIGNATURE_SCRIPT_LEN,
    max_script_public_key_len: 10_000,

    mass_per_tx_byte: 1,
    mass_per_script_pub_key_byte: 10,
    mass_per_sig_op: 1000,
    // Transient mass is increased for stark proofs
    prior_block_mass_limits: BlockMassLimits::with_shared_limit(500_000),
    new_transient_mass_limit: 1_000_000,
    block_lane_limits: BlockLaneLimits { lanes_per_block: DEFAULT_LANES_PER_BLOCK_LIMIT, gas_per_lane: DEFAULT_GAS_PER_LANE_LIMIT },

    storage_mass_parameter: STORAGE_MASS_PARAMETER,

    skip_proof_of_work: true, // For simnet only, PoW can be simulated by default
    max_block_level: 250,
    pruning_proof_m: PRUNING_PROOF_M,

    // For simnet, we deviate from default 10BPS configuration and allow at least 64 parents in order to support mempool benchmarks out of the box
    blockrate: BlockrateParams::new::<10>().increase_max_block_parents(64),

    pre_crescendo_target_time_per_block: TenBps::target_time_per_block(),

    crescendo_activation: ForkActivation::always(),

    model_cap_enforcement_activation: ForkActivation::always(),
    inference_reward_minimums: INFERENCE_REWARD_MINIMUMS,
    opoi_v2_activation: ForkActivation::always(),
    inference_reward_minimums_v2: INFERENCE_REWARD_MINIMUMS_V2,
    // PoM possession: dormant until miner emission (§6) + P2P transport land; flip with §7.
    pom_activation: ForkActivation::never(),
    very_light_activation: ForkActivation::never(),
    pom_level_activation: ForkActivation::never(),
    inference_min_h2_activation: ForkActivation::never(),
    inference_reward_minimums_v2_h2: INFERENCE_REWARD_MINIMUMS_V2_H2,
    pow_salt_v2_activation: ForkActivation::never(),
    pow_salt_v4_activation: ForkActivation::never(),
    pom_maxlevel_v4_activation: ForkActivation::never(),
    pom_v4_activation: ForkActivation::never(),
    pom_v5_activation: ForkActivation::never(),
    h10_activation: ForkActivation::never(),
    ratio_reward_activation: ForkActivation::never(),
    ratio_verification_activation: ForkActivation::new(0), // verify all (no corrupted history)
    difficulty_reset_activation: ForkActivation::never(),
    difficulty_reset_activation_h4: ForkActivation::never(),
    difficulty_reset_activation_h5: ForkActivation::never(),
    difficulty_reset_activation_h5_3: ForkActivation::never(),
    difficulty_reset_activation_h5_4: ForkActivation::never(),
    difficulty_reset_activation_h6: ForkActivation::never(),
    difficulty_reset_activation_v4: ForkActivation::never(),
    h6_reset_bits: None,
    difficulty_reset_activation_h9: ForkActivation::never(),
    h9_reset_bits: None,
    h5_activation: ForkActivation::never(),
    h5_1_activation: ForkActivation::never(),
    h5_2_activation: ForkActivation::never(),
    pom_v3_activation: ForkActivation::never(),
    service_bond_v2_activation: ForkActivation::never(),
    reward_routing_activation: ForkActivation::never(),
    private_inference_activation: ForkActivation::never(),
    verifiable_inference_activation: ForkActivation::never(),
    trace_shape_activation: ForkActivation::never(),
    trace_prefix_activation: ForkActivation::never(),
    trace_audit_activation: ForkActivation::never(),
    trace_sanction_activation: ForkActivation::never(),
    trace_context_activation: ForkActivation::never(),
    reward_draw_activation: ForkActivation::never(),
    service_window_v3_activation: ForkActivation::never(),
    trace_dedup_activation: ForkActivation::never(),
    ratio_reward_v3_activation: ForkActivation::never(),
    trace_chain_activation: ForkActivation::never(),
    block_task_activation: ForkActivation::never(),
    trace_seed_bind_activation: ForkActivation::never(),
    attention_activation: ForkActivation::never(),
    service_ledger_activation: ForkActivation::never(),
    production_index_activation: ForkActivation::never(),
    exact_verification_activation: ForkActivation::never(),
    suspension_pov_activation: ForkActivation::never(),
    untraced_response_activation: ForkActivation::never(),
    answer_shape_window_activation: ForkActivation::never(),
    one_miss_per_request_activation: ForkActivation::never(),
    uniform_strike_activation: ForkActivation::never(),
    audit_queue_activation: ForkActivation::never(),
    pad_margin_activation: ForkActivation::never(),
    ratio_probation_activation: ForkActivation::never(),
    h18_activation: ForkActivation::never(),
    h19_activation: ForkActivation::never(),
    ignition_activation: ForkActivation::never(),
    trace_slot_activation: ForkActivation::never(),
    key_release_activation: ForkActivation::never(),
    service_control_key: keryx_hashes::Hash::from_bytes(SERVICE_CONTROL_KEY),
    krx_rate_key: keryx_hashes::Hash::from_bytes(KRX_RATE_KEY),
    reward_grid: REWARD_GRID,
    service_burnable_window_daa: crate::collateral::SERVICE_BURNABLE_WINDOW_DAA,
    service_strike_interval_daa: crate::collateral::SERVICE_STRIKE_INTERVAL_DAA,
    service_suspension_daa: crate::collateral::SERVICE_SUSPENSION_DAA,
    service_standing_lag_daa: crate::collateral::SERVICE_STANDING_LAG_DAA,
    chain_anchor: None,
    service_state_checkpoint: None,
    ratio_reward_window: RATIO_REWARD_WINDOW,
    ratio_reward_window_daa: RATIO_REWARD_WINDOW_DAA,

    // Coin-age holder-reward (v3): DORMANT until the H4 hard fork is scheduled. The whole
    // machinery (effective_daa UtxoEntry field, bucket indexes, maturation queue) gates here.
    coin_age_activation: ForkActivation::never(),
    coin_age_verification_activation: ForkActivation::never(),
    coin_age_maturity_w: COIN_AGE_MATURITY_W,
    toccata_activation: ForkActivation::always(),
    zk_precompiles_activation: ForkActivation::never(),
};

pub const DEVNET_PARAMS: Params = Params {
    dns_seeders: &[],
    automatic_ban_exemptions: &[],
    net: NetworkId::new(NetworkType::Devnet),
    genesis: DEVNET_GENESIS,
    timestamp_deviation_tolerance: TIMESTAMP_DEVIATION_TOLERANCE,
    max_difficulty_target: MAX_DIFFICULTY_TARGET,
    max_difficulty_target_f64: MAX_DIFFICULTY_TARGET_AS_F64,
    past_median_time_window_size: MEDIAN_TIME_SAMPLED_WINDOW_SIZE as usize,
    difficulty_window_size: DIFFICULTY_SAMPLED_WINDOW_SIZE as usize,
    min_difficulty_window_size: MIN_DIFFICULTY_WINDOW_SIZE,
    coinbase_payload_script_public_key_max_len: 150,
    max_coinbase_payload_len: 2048,

    max_tx_inputs: 1000,
    max_tx_outputs: 1000,
    prior_max_signature_script_len: NEW_MAX_SIGNATURE_SCRIPT_LEN,
    new_max_signature_script_len: NEW_MAX_SIGNATURE_SCRIPT_LEN,
    max_script_public_key_len: 10_000,

    mass_per_tx_byte: 1,
    mass_per_script_pub_key_byte: 10,
    mass_per_sig_op: 1000,

    // Transient mass is increased for stark proofs
    prior_block_mass_limits: BlockMassLimits::with_shared_limit(500_000),
    new_transient_mass_limit: 1_000_000,
    block_lane_limits: BlockLaneLimits { lanes_per_block: DEFAULT_LANES_PER_BLOCK_LIMIT, gas_per_lane: DEFAULT_GAS_PER_LANE_LIMIT },

    storage_mass_parameter: STORAGE_MASS_PARAMETER,

    deflationary_phase_daa_score: 0,
    pre_deflationary_phase_base_subsidy: TenBps::pre_deflationary_phase_base_subsidy(),
    skip_proof_of_work: false,
    max_block_level: 250,
    pruning_proof_m: 1000,

    blockrate: BlockrateParams::new::<10>(),

    pre_crescendo_target_time_per_block: TenBps::target_time_per_block(),

    crescendo_activation: ForkActivation::always(),

    model_cap_enforcement_activation: ForkActivation::always(),
    inference_reward_minimums: INFERENCE_REWARD_MINIMUMS,
    opoi_v2_activation: ForkActivation::always(),
    inference_reward_minimums_v2: INFERENCE_REWARD_MINIMUMS_V2,
    // PoM possession: dormant until miner emission (§6) + P2P transport land; flip with §7.
    pom_activation: ForkActivation::never(),
    very_light_activation: ForkActivation::never(),
    pom_level_activation: ForkActivation::never(),
    inference_min_h2_activation: ForkActivation::never(),
    inference_reward_minimums_v2_h2: INFERENCE_REWARD_MINIMUMS_V2_H2,
    pow_salt_v2_activation: ForkActivation::never(),
    pow_salt_v4_activation: ForkActivation::never(),
    pom_maxlevel_v4_activation: ForkActivation::never(),
    pom_v4_activation: ForkActivation::never(),
    pom_v5_activation: ForkActivation::never(),
    h10_activation: ForkActivation::never(),
    ratio_reward_activation: ForkActivation::never(),
    ratio_verification_activation: ForkActivation::new(0), // verify all (no corrupted history)
    difficulty_reset_activation: ForkActivation::never(),
    difficulty_reset_activation_h4: ForkActivation::never(),
    difficulty_reset_activation_h5: ForkActivation::never(),
    difficulty_reset_activation_h5_3: ForkActivation::never(),
    difficulty_reset_activation_h5_4: ForkActivation::never(),
    difficulty_reset_activation_h6: ForkActivation::never(),
    difficulty_reset_activation_v4: ForkActivation::never(),
    h6_reset_bits: None,
    difficulty_reset_activation_h9: ForkActivation::never(),
    h9_reset_bits: None,
    h5_activation: ForkActivation::never(),
    h5_1_activation: ForkActivation::never(),
    h5_2_activation: ForkActivation::never(),
    pom_v3_activation: ForkActivation::never(),
    service_bond_v2_activation: ForkActivation::never(),
    reward_routing_activation: ForkActivation::never(),
    private_inference_activation: ForkActivation::never(),
    verifiable_inference_activation: ForkActivation::never(),
    trace_shape_activation: ForkActivation::never(),
    trace_prefix_activation: ForkActivation::never(),
    trace_audit_activation: ForkActivation::never(),
    trace_sanction_activation: ForkActivation::never(),
    trace_context_activation: ForkActivation::never(),
    reward_draw_activation: ForkActivation::never(),
    service_window_v3_activation: ForkActivation::never(),
    trace_dedup_activation: ForkActivation::never(),
    ratio_reward_v3_activation: ForkActivation::never(),
    trace_chain_activation: ForkActivation::never(),
    block_task_activation: ForkActivation::never(),
    trace_seed_bind_activation: ForkActivation::never(),
    attention_activation: ForkActivation::never(),
    service_ledger_activation: ForkActivation::never(),
    production_index_activation: ForkActivation::never(),
    exact_verification_activation: ForkActivation::never(),
    suspension_pov_activation: ForkActivation::never(),
    untraced_response_activation: ForkActivation::never(),
    answer_shape_window_activation: ForkActivation::never(),
    one_miss_per_request_activation: ForkActivation::never(),
    uniform_strike_activation: ForkActivation::never(),
    audit_queue_activation: ForkActivation::never(),
    pad_margin_activation: ForkActivation::never(),
    ratio_probation_activation: ForkActivation::never(),
    h18_activation: ForkActivation::never(),
    h19_activation: ForkActivation::never(),
    ignition_activation: ForkActivation::never(),
    trace_slot_activation: ForkActivation::never(),
    key_release_activation: ForkActivation::never(),
    service_control_key: keryx_hashes::Hash::from_bytes(SERVICE_CONTROL_KEY),
    krx_rate_key: keryx_hashes::Hash::from_bytes(KRX_RATE_KEY),
    reward_grid: REWARD_GRID,
    service_burnable_window_daa: crate::collateral::SERVICE_BURNABLE_WINDOW_DAA,
    service_strike_interval_daa: crate::collateral::SERVICE_STRIKE_INTERVAL_DAA,
    service_suspension_daa: crate::collateral::SERVICE_SUSPENSION_DAA,
    service_standing_lag_daa: crate::collateral::SERVICE_STANDING_LAG_DAA,
    chain_anchor: None,
    service_state_checkpoint: None,
    ratio_reward_window: RATIO_REWARD_WINDOW,
    ratio_reward_window_daa: RATIO_REWARD_WINDOW_DAA,

    // Coin-age holder-reward (v3): DORMANT until the H4 hard fork is scheduled. The whole
    // machinery (effective_daa UtxoEntry field, bucket indexes, maturation queue) gates here.
    coin_age_activation: ForkActivation::never(),
    coin_age_verification_activation: ForkActivation::never(),
    coin_age_maturity_w: COIN_AGE_MATURITY_W,
    toccata_activation: ForkActivation::never(),
    zk_precompiles_activation: ForkActivation::never(),
};

#[cfg(test)]
mod ratio_reward_bps_tests {
    use super::*;

    const P: u64 = 1_000_000; // arbitrary windowed production

    #[test]
    fn v1_brackets_unchanged() {
        // Regression lock for the pre-existing table after factoring out `ratio_bracket_bps`.
        assert_eq!(ratio_reward_bps(0, P), 4_000);
        assert_eq!(ratio_reward_bps(P, P), 5_200);
        assert_eq!(ratio_reward_bps(3 * P, P), 6_400);
        assert_eq!(ratio_reward_bps(7 * P, P), 7_600);
        assert_eq!(ratio_reward_bps(15 * P, P), 8_800);
        assert_eq!(ratio_reward_bps(30 * P, P), 10_000);
        assert_eq!(ratio_reward_bps(1_000 * P, P), 10_000); // holding far beyond top bracket stays capped
    }

    #[test]
    fn v2_brackets_exact_boundaries() {
        assert_eq!(ratio_reward_bps_v2(0, P), 5_000);
        assert_eq!(ratio_reward_bps_v2(3 * P, P), 5_500);
        assert_eq!(ratio_reward_bps_v2(7 * P, P), 6_000);
        assert_eq!(ratio_reward_bps_v2(15 * P, P), 6_500);
        assert_eq!(ratio_reward_bps_v2(30 * P, P), 7_000);
        assert_eq!(ratio_reward_bps_v2(45 * P, P), 7_500);
        assert_eq!(ratio_reward_bps_v2(60 * P, P), 8_000);
        assert_eq!(ratio_reward_bps_v2(75 * P, P), 9_000); // note: 85% bracket deliberately skipped
        assert_eq!(ratio_reward_bps_v2(90 * P, P), 10_000);
    }

    #[test]
    fn v2_never_exceeds_100_percent() {
        // No bracket above 100%, unlike a tier-compensation table would need — by design.
        assert!(RATIO_REWARD_BPS_V2.iter().all(|&bps| bps <= RATIO_REWARD_BPS_DIVISOR));
        assert_eq!(ratio_reward_bps_v2(u64::MAX / 2, P), 10_000); // extreme holding still capped at 100%
    }

    #[test]
    fn v2_one_below_each_threshold_stays_in_lower_bracket() {
        // Off-by-one just under each threshold must NOT round up to the next bracket.
        assert_eq!(ratio_reward_bps_v2(3 * P - 1, P), 5_000);
        assert_eq!(ratio_reward_bps_v2(90 * P - 1, P), 9_000);
    }

    #[test]
    fn v3_brackets() {
        assert_eq!(ratio_reward_bps_v3(0, P), 500);
        assert_eq!(ratio_reward_bps_v3(10 * P - 1, P), 500);
        assert_eq!(ratio_reward_bps_v3(10 * P, P), 1_000);
        assert_eq!(ratio_reward_bps_v3(22 * P, P), 2_000);
        assert_eq!(ratio_reward_bps_v3(80 * P, P), 8_000);
        assert_eq!(ratio_reward_bps_v3(90 * P, P), 8_500);
        assert_eq!(ratio_reward_bps_v3(120 * P - 1, P), 9_500);
        assert_eq!(ratio_reward_bps_v3(120 * P, P), 10_000);
        assert_eq!(ratio_reward_bps_v3(u64::MAX / 2, P), 10_000);
        for (i, &t) in RATIO_REWARD_THRESHOLDS_V3.iter().enumerate().skip(1) {
            assert_eq!(t, 10 * i as u64);
        }
        assert_eq!(ratio_reward_bps_h19(20 * P - 1, P), 500);
        assert_eq!(ratio_reward_bps_h19(20 * P, P), 1_000);
        assert_eq!(ratio_reward_bps_h19(120 * P, P), 6_000);
        assert_eq!(ratio_reward_bps_h19(180 * P, P), 8_500);
        assert_eq!(ratio_reward_bps_h19(240 * P - 1, P), 9_500);
        assert_eq!(ratio_reward_bps_h19(240 * P, P), 10_000);
        for (i, &t) in RATIO_REWARD_THRESHOLDS_H19.iter().enumerate().skip(1) {
            assert_eq!(t, 20 * i as u64);
        }
    }
}

#[cfg(test)]
mod h15_gate_tests {
    use super::*;

    #[test]
    fn mainnet_h15_rules_share_one_gate_after_h14() {
        let p = &MAINNET_PARAMS;
        let gates = [
            p.pom_v5_activation,
            p.verifiable_inference_activation,
            p.trace_shape_activation,
            p.trace_prefix_activation,
            p.trace_audit_activation,
            p.trace_sanction_activation,
            p.trace_context_activation,
            p.reward_draw_activation,
            p.service_window_v3_activation,
            p.trace_dedup_activation,
            p.ratio_reward_v3_activation,
            p.trace_chain_activation,
            p.trace_seed_bind_activation,
            p.attention_activation,
        ];
        for g in gates {
            assert_eq!(g.daa_score(), H15_ACTIVATION_DAA);
        }
        const { assert!(H15_ACTIVATION_DAA > H14_ACTIVATION_DAA) };
        assert!(p.private_inference_activation.daa_score() < H15_ACTIVATION_DAA);
        assert_eq!(p.block_task_activation, ForkActivation::never());
        assert_eq!(TESTNET_PARAMS.block_task_activation, ForkActivation::never());
    }
}

#[cfg(test)]
mod pad_table_tests {
    use super::*;

    #[test]
    fn pad_tables_are_frozen() {
        assert_eq!(POM_V5_PAD_TILES_H14, [638_976, 3_213_312, 4_804_608, 6_471_680, 2_450_432]);
        assert_eq!(POM_V5_PAD_TILES_H16, [434_176, 3_008_512, 4_599_808, 6_266_880, 2_245_632]);
        for t in 0..POM_TIERS_H14.len() {
            assert_eq!(POM_V5_PAD_TILES_H16[t], POM_V5_PAD_TILES_H14[t] - 204_800);
            assert!(POM_V5_PAD_TILES_H16[t] > 0);
            assert_eq!(pom_v5_pad_tiles(t as u8, false, Lineup::H14), POM_V5_PAD_TILES_H14[t]);
            assert_eq!(pom_v5_pad_tiles(t as u8, true, Lineup::H14), POM_V5_PAD_TILES_H16[t]);
        }
        assert_eq!(pom_v5_pad_tiles(POM_TIERS_H14.len() as u8, false, Lineup::H14), 0);
        assert_eq!(pom_v5_pad_tiles(POM_TIERS_H14.len() as u8, true, Lineup::H14), 0);
    }

    #[test]
    fn h16_gates() {
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS] {
            let h16 = [
                p.suspension_pov_activation,
                p.untraced_response_activation,
                p.answer_shape_window_activation,
                p.one_miss_per_request_activation,
                p.uniform_strike_activation,
                p.audit_queue_activation,
                p.pad_margin_activation,
            ];
            let expected = if std::ptr::eq(p, &TESTNET_PARAMS) { TESTNET_H16_ACTIVATION_DAA } else { H16_ACTIVATION_DAA };
            for g in h16 {
                assert_eq!(g.daa_score(), expected);
            }
        }
        assert!(TESTNET_H16_ACTIVATION_DAA >= TESTNET_H15_ACTIVATION_DAA);
        assert!(H16_ACTIVATION_DAA > H15_ACTIVATION_DAA);
        assert_eq!(H16_ACTIVATION_DAA, 147_000_000);
    }

    #[test]
    fn ratio_probation_production_rule() {
        let cut = 100;
        assert!(!ratio_on_probation(0, 0, cut));
        assert_eq!(ratio_probation_production(5_000, 0, 0, cut), 5_000);
        assert!(ratio_on_probation(0, 1, cut));
        assert_eq!(ratio_probation_production(0, 0, 1, cut), 7);
        assert_eq!(ratio_probation_production(5_000, 0, 400, cut), 5_000);
        assert_eq!(ratio_probation_production(1_000, 0, 1_400, cut), 10_080);
        assert_eq!(ratio_probation_production(9_000, 0, 1_400, cut), 10_080);
        assert_eq!(ratio_probation_production(0, 0, u64::MAX, 0), u64::MAX);
        assert!(ratio_on_probation(cut, 40 * cut, cut));
        assert_eq!(ratio_probation_production(41 * cut, cut, 40 * cut, cut), 40 * 72 * cut / 10);
        assert!(!ratio_on_probation(36 * cut, 36 * cut, cut));
        assert_eq!(ratio_probation_production(288 * cut, 36 * cut, 36 * cut, cut), 288 * cut);
        assert!(!ratio_on_probation(18 * cut, 36 * cut, cut));
        assert!(ratio_on_probation(18 * cut - 1, 36 * cut, cut));
        assert!(!ratio_on_probation(18 * cut, 36 * cut, cut));
        assert!(ratio_on_probation(12 * cut, 36 * cut, cut));
        assert!(!ratio_on_probation(u64::MAX, u64::MAX, cut));
        assert!(ratio_on_probation(u64::MAX / 4, u64::MAX, 0));
    }

    #[test]
    fn h18_gate_waits_for_the_full_lineup() {
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS, &SIMNET_PARAMS, &DEVNET_PARAMS] {
            assert!(
                p.h18_activation == ForkActivation::never() || POM_TIERS_H18.len() == H18_TIER_COUNT,
                "H18 scheduled with {} of {H18_TIER_COUNT} tiers pinned",
                POM_TIERS_H18.len()
            );
        }
    }

    #[test]
    fn h19_gate_waits_for_the_full_lineup() {
        let pinned = |t: usize| {
            POM_V5_PAD_TILES_H19[t] > 0
                && trace_rules(t as u8, true, true, true, true, Lineup::H19).is_some()
        };
        let missing: Vec<usize> = (0..H19_TIER_COUNT).filter(|t| !pinned(*t)).collect();
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS, &SIMNET_PARAMS, &DEVNET_PARAMS] {
            assert!(p.h19_activation == ForkActivation::never() || missing.is_empty(), "H19 scheduled with tiers {missing:?} not pinned");
        }
    }

    #[test]
    fn h19_traces_its_new_models() {
        for (t, n_products) in [(2u8, 266u64), (3, 497), (4, 737), (5, 555)] {
            let tier = &POM_TIERS_H19[t as usize];
            let r = trace_rules(t, true, true, true, true, Lineup::H19).unwrap();
            assert_eq!((r.ctx.r_t, r.ctx.n_chunks, r.ctx.n_products), (tier.root, tier.chunks, n_products));
            assert!(r.attention && r.chain_parts);
            assert_eq!(r.decision.is_some(), is_decision_model(&tier.model_id, Lineup::H19));
        }
        let cerno = trace_rules(3, true, true, true, true, Lineup::H19).unwrap();
        let head = cerno.decision.unwrap();
        assert_eq!((head.head_rank as u64, head.labels.len()), (cerno.ctx.n_products - 1, 255));
        assert_eq!(cerno.prefix.unwrap().offset, 3);
        let qwen4 = trace_rules(5, true, true, true, true, Lineup::H19).unwrap();
        let ch = qwen4.chain.unwrap();
        assert_eq!((ch.n_layers, ch.n_attn, ch.n_recur, ch.seq_heads, ch.n_sel, ch.n_engram), (40, 10, 30, 32, 11, 1));
        let p = qwen4.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry), (6, 555, 556));
        for t in 0..H19_TIER_COUNT as u8 {
            assert!(trace_rules(t, true, true, true, true, Lineup::H19).is_some());
        }
    }

    #[test]
    fn h18_traces_tiers_0_and_1() {
        for t in (0..H18_TIER_COUNT as u8).filter(|t| *t > 7) {
            assert!(trace_rules(t, true, true, true, true, Lineup::H18).is_none());
            assert!(trace_rules(t, true, true, false, false, Lineup::H18).is_none());
        }
        assert!(trace_rules(1, false, true, false, false, Lineup::H18).is_none());
        let t1 = TRACE_TIERS_H18[1].as_ref().unwrap();
        let attn = trace_rules(1, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[1].root, POM_TIERS_H18[1].chunks));
        assert_eq!(attn.ctx.m_t, t1.attn.manifest.m_t);
        assert!(attn.attention);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_attn, ch.n_recur, ch.seq_heads), (8, 24, 32));
        let base = trace_rules(1, true, true, true, false, Lineup::H18).unwrap();
        assert_eq!(base.ctx.m_t, t1.chain.manifest.m_t);
        assert!(!base.attention && base.chain.unwrap().n_attn == 0);
        let pre = trace_rules(1, true, true, false, false, Lineup::H18).unwrap();
        assert_eq!(pre.ctx.m_t, t1.prefix_manifest.m_t);
        assert!(pre.chain.is_none());
        // the Qwen3.5 tokenizer of H14 tier 0, not the GLM one of H14 tier 1
        for r in [&attn, &base, &pre] {
            assert_eq!(r.prefix.as_ref(), TRACE_PREFIXES[0].as_ref());
            assert_ne!(r.ctx.m_t, trace_rules(1, true, true, true, true, Lineup::H14).unwrap().ctx.m_t);
        }
        assert!(pre.decision.is_none());
        for r in [&attn, &base] {
            let d = r.decision.unwrap();
            assert_eq!((d.head_rank, d.pointer_tok, d.labels.len(), d.labels[0], d.labels[25]), (248, 271, 255, 32, 57));
            assert!(d.head_rank < r.ctx.n_products as u32);
        }
    }

    #[test]
    fn h18_tier_4_traces_qwen3_8_turbo() {
        let t4 = TRACE_TIERS_H18[4].as_ref().unwrap();
        let attn = trace_rules(4, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[4].root, POM_TIERS_H18[4].chunks));
        assert_eq!(attn.ctx.m_t, t4.attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.n_attn, ch.n_recur, ch.seq_heads, ch.trim_last), (64, 16, 48, 48, true));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry), (6, 496, 497));
    }

    #[test]
    fn h18_tier_7_traces_deepseek_v4_1_flash() {
        assert_eq!(POM_TIERS_H18[7].model_id, DEEPSEEK_V4_1_FLASH_MODEL_ID);
        let t7 = TRACE_TIERS_H18[7].as_ref().unwrap();
        let attn = trace_rules(7, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[7].root, POM_TIERS_H18[7].chunks));
        assert_eq!(attn.ctx.m_t, t7.attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.n_attn, ch.seq_heads, ch.n_sel, ch.n_comp, ch.n_engram), (40, 40, 1, 9, 4, 2));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry, p.table[0], p.table[0xff]), (5, 546, keryx_verifiable_inference::manifest::NONE, 191, 190));
    }

    #[test]
    fn h19_tier_8_traces_deepseek_v4_1_flash_1214() {
        assert_eq!(POM_TIERS_H19[8].model_id, DEEPSEEK_V4_1_FLASH_1214_MODEL_ID);
        let t8 = trace_tier(8, Lineup::H19).unwrap();
        let attn = trace_rules(8, true, true, true, true, Lineup::H19).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H19[8].root, POM_TIERS_H19[8].chunks));
        assert_eq!(attn.ctx.m_t, t8.attn.manifest.m_t);
        assert_ne!(attn.ctx.m_t, TRACE_TIERS_H18[7].as_ref().unwrap().attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.n_attn, ch.seq_heads, ch.n_sel, ch.n_comp, ch.n_engram), (40, 40, 1, 9, 4, 2));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry, p.table[0], p.table[0xff]), (5, 546, keryx_verifiable_inference::manifest::NONE, 191, 190));
    }

    #[test]
    fn recurrent_output_f16_slack_is_h18_only() {
        for t in 0..H18_TIER_COUNT as u8 {
            for attn in [true, false] {
                assert!(trace_rules(t, true, true, true, attn, Lineup::H18).unwrap().chain.unwrap().recur_out_f16);
            }
        }
        let mut pre = 0;
        for t in 0..5u8 {
            if let Some(ch) = trace_rules(t, true, true, true, true, Lineup::H14).and_then(|r| r.chain) {
                assert!(!ch.recur_out_f16);
                pre += 1;
            }
        }
        assert!(pre > 0);
    }

    #[test]
    fn h18_tier_5_traces_ling_3_2_air() {
        assert_eq!(POM_TIERS_H18[5].model_id, LING_3_2_AIR_MODEL_ID);
        let t5 = TRACE_TIERS_H18[5].as_ref().unwrap();
        let attn = trace_rules(5, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[5].root, POM_TIERS_H18[5].chunks));
        assert_eq!(attn.ctx.m_t, t5.attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.layer_base, ch.n_used, ch.n_attn, ch.n_recur, ch.seq_heads, ch.trim_last), (42, 735, 8, 7, 35, 32, true));
        let base = trace_rules(5, true, true, true, false, Lineup::H18).unwrap();
        assert_eq!((base.ctx.m_t, base.chain.unwrap().n_attn), (t5.chain.manifest.m_t, 0));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry, p.table), (6, 569, 570, QWEN3_5_PREFIX.table));
        assert!(attn.decision.is_none());
    }

    #[test]
    fn h18_tier_6_traces_glm_5_3_flash() {
        assert_eq!(POM_TIERS_H18[6].model_id, GLM_5_3_FLASH_MODEL_ID);
        let t6 = TRACE_TIERS_H18[6].as_ref().unwrap();
        let attn = trace_rules(6, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[6].root, POM_TIERS_H18[6].chunks));
        assert_eq!(attn.ctx.m_t, t6.attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.n_attn, ch.n_recur, ch.seq_heads, ch.n_sel, ch.trim_last), (45, 11, 34, 64, 11, false));
        let base = trace_rules(6, true, true, true, false, Lineup::H18).unwrap();
        assert_eq!((base.ctx.m_t, base.chain.unwrap().n_sel), (t6.chain.manifest.m_t, 0));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry), (13, 802, keryx_verifiable_inference::manifest::NONE));
        assert_eq!(p.table, QWEN3_5_PREFIX.table);
    }

    #[test]
    fn h18_tier_2_traces_gemma_4_26b_a4b() {
        assert_eq!(POM_TIERS_H18[2].model_id, GEMMA_4_26B_A4B_MODEL_ID);
        let t2 = TRACE_TIERS_H18[2].as_ref().unwrap();
        let attn = trace_rules(2, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[2].root, POM_TIERS_H18[2].chunks));
        assert_eq!(attn.ctx.m_t, t2.attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.layer_base, ch.n_used, ch.n_attn, ch.n_recur, ch.seq_heads, ch.trim_last, ch.n_moe_out), (30, 568, 8, 30, 0, 8, true, 30));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry, p.table), (7, 266, 267, TRACE_PREFIXES[2].as_ref().unwrap().table));
        assert!(attn.decision.is_none());
    }

    #[test]
    fn h18_tier_3_traces_inkling_2_mini() {
        assert_eq!(POM_TIERS_H18[3].model_id, INKLING_2_MINI_MODEL_ID);
        let t3 = TRACE_TIERS_H18[3].as_ref().unwrap();
        let attn = trace_rules(3, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[3].root, POM_TIERS_H18[3].chunks));
        assert_eq!(attn.ctx.m_t, t3.attn.manifest.m_t);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_layers, ch.layer_base, ch.n_used, ch.n_attn, ch.n_recur, ch.seq_heads, ch.trim_last, ch.n_moe_out), (48, 1072, 8, 48, 0, 8, false, 48));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry, p.pre_norm, p.table), (5, 737, 739, 1047, TRACE_PREFIXES[0].as_ref().unwrap().table));
        assert!(attn.decision.is_none());
    }

    #[test]
    fn h18_tier_0_is_the_traced_decision_model() {
        let decision = |model: &[u8; 32]| is_decision_model(model, Lineup::H18);
        assert!(decision(&KEV_4B_MODEL_ID) && decision(&GLIDE_9B_MODEL_ID) && !decision(&GEMMA_4_26B_A4B_MODEL_ID));
        assert_eq!(POM_TIERS_H18[0].model_id, KEV_4B_MODEL_ID);
        let t0 = TRACE_TIERS_H18[0].as_ref().unwrap();
        let attn = trace_rules(0, true, true, true, true, Lineup::H18).unwrap();
        assert_eq!((attn.ctx.r_t, attn.ctx.n_chunks), (POM_TIERS_H18[0].root, POM_TIERS_H18[0].chunks));
        assert_eq!(attn.ctx.m_t, t0.attn.manifest.m_t);
        let d = attn.decision.unwrap();
        assert_eq!((d.head_rank, d.marker_tok, d.pointer_tok), (248, 248_050, 248_062));
        assert!(d.head_rank < attn.ctx.n_products as u32);
        let ch = attn.chain.unwrap();
        assert_eq!((ch.n_attn, ch.n_recur, ch.seq_heads, ch.trim_last), (8, 24, 32, false));
        let p = attn.prefix.unwrap();
        assert_eq!((p.offset, p.embd_entry, p.norm_entry, p.table), (1, 250, 251, TRACE_PREFIXES[0].as_ref().unwrap().table));
        assert!(trace_rules(0, true, true, false, false, Lineup::H18).unwrap().decision.is_none());
    }

    #[test]
    fn only_the_testnet_shortens_the_strikes() {
        let durations = |p: &Params| (p.service_strike_interval_daa, p.service_suspension_daa);
        assert_eq!(durations(&MAINNET_PARAMS), (36_000, 864_000));
        assert_eq!(durations(&TESTNET_PARAMS), (3_000, 6_000));
    }

    /// Standing reads events up to the lag behind a block: they must be final on every node even when
    /// the virtual moves by its longest step, an eighth of the finality depth, plus a full mergeset.
    #[test]
    fn the_standing_lag_outlasts_finality() {
        assert_eq!((MAINNET_PARAMS.service_standing_lag_daa, TESTNET_PARAMS.service_standing_lag_daa), (504_000, 9_000));
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS] {
            let step = p.finality_depth() / 8 + p.mergeset_size_limit();
            assert!(p.service_standing_lag_daa > p.finality_depth() + step, "{}", p.net);
        }
    }

    #[test]
    fn the_reward_grid_key_is_the_publishing_address() {
        let address = keryx_addresses::Address::new(keryx_addresses::Prefix::Mainnet, keryx_addresses::Version::PubKey, &REWARD_GRID_KEY);
        assert_eq!(address.to_string(), "keryx:qqrwjajeuje2l94taam0d9np2kmcq6z2tptnca6e032tulw0m67u67ugn2xwf");
        assert_ne!(REWARD_GRID_KEY, KRX_RATE_KEY);
    }

    #[test]
    fn the_krx_rate_key_is_the_publishing_address() {
        let address = |prefix| keryx_addresses::Address::new(prefix, keryx_addresses::Version::PubKey, &KRX_RATE_KEY).to_string();
        assert_eq!(address(keryx_addresses::Prefix::Mainnet), "keryx:qzujnqdkycanhhslkjd6w2vejwgjm39vs74jgx5a6urd2cvhgl5nvlnkyge00");
        assert_eq!(address(keryx_addresses::Prefix::Testnet), "keryxtest:qzujnqdkycanhhslkjd6w2vejwgjm39vs74jgx5a6urd2cvhgl5nvssrqvnr3");
    }

    #[test]
    fn h19_prices_follow_the_tier_the_size_and_the_answer() {
        assert_eq!(INFERENCE_PRICES_H19.iter().map(|(id, _)| *id).collect::<Vec<_>>(), POM_TIERS_H19.iter().map(|t| t.model_id).collect::<Vec<_>>());
        assert!(INFERENCE_PRICES_H19.windows(2).all(|w| w[0].1 < w[1].1));
        const USD: u64 = crate::krx_rate::RATE_UNITS_PER_USD;
        const FLOOR: u64 = USD / 100;
        let floor = |model: &[u8; 32], tokens| inference_price_h19(model, 0, tokens, 0, FLOOR);
        assert_eq!(floor(&KEV_4B_MODEL_ID, 0), Some((45_000, 5_000)));
        assert_eq!(floor(&KEV_4B_MODEL_ID, 1_000), Some((45_000, 5_000)));
        assert_eq!(floor(&KEV_4B_MODEL_ID, 1_001), Some((45_045, 5_005)));
        assert_eq!(inference_price_h19(&KEV_4B_MODEL_ID, 0, 1_001, 0, USD), Some((450, 51)));
        // 64 000 tokens on the top tier: 0.0016 USD.
        assert_eq!(inference_price_h19(&DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 0, 64_000, 0, USD), Some((144_000, 16_000)));
        // 1 000 answer tokens cost 6 000 prompt tokens.
        assert_eq!(inference_price_h19(&DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 0, 64_000, 1_000, USD), inference_price_h19(&DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 0, 70_000, 0, USD));
        assert_eq!(inference_price_h19(&DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 0, 0, 32_768, FLOOR), Some((44_461_800, 4_940_200)));
        assert_eq!(floor(&DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 64_000), Some((14_400_000, 1_600_000)));
        // 0.017 USD per million on the 48 GB tier.
        assert_eq!(inference_price_h19(&QWEN4_35B_A3B_MODEL_ID, 0, 1_000_000, 0, USD), Some((1_530_000, 170_000)));
        for retired in [QWEN3_8_27B_MODEL_ID, QWEN3_8_27B_TURBO_MODEL_ID, INKLING_2_MINI_MODEL_ID, GEMMA_4_26B_A4B_MODEL_ID, DEEPSEEK_V4_1_FLASH_MODEL_ID] {
            assert_eq!(floor(&retired, 1_000), None);
        }
        // A compressed prompt pays for its tokens, a prompt announced too short for its size.
        let units = |sealed, tokens| priced_prompt_tokens_h19(2, sealed, tokens);
        assert_eq!((units(23_606, 62_500), units(82_263, 31_500), units(250_000, 62_500)), (62_500, 31_500, 62_500));
        assert_eq!((units(131_072, 1), units(4_001, 1), units(10, 1)), (32_768, 1_001, 1_000));
        // Without an announcement it pays for all a responder may read.
        assert_eq!((units(0, 0), units(1_000, 0), units(50_000, 0)), (1_000, 10_000, 65_536));
        // At the rate of 2026-12-19: 4.21 KRX for a 62 500-token prompt on the top tier.
        assert_eq!(inference_price_h19(&DEEPSEEK_V4_1_FLASH_1214_MODEL_ID, 0, 62_500, 256, KRX_RATE_INITIAL), Some((379_160_526, 42_128_948)));
    }

    #[test]
    fn ignition_pays_the_whole_price_to_the_responder() {
        for (model, _) in INFERENCE_PRICES_H19 {
            for (sealed, tokens, answer) in [(0, 0, 0), (0, 1_001, 256), (23_606, 62_500, 4_096), (250_000, 62_500, 0)] {
                for rate in [crate::krx_rate::MIN_RATE, KRX_RATE_INITIAL, crate::krx_rate::MAX_RATE] {
                    let (reward, fee) = inference_price_h19(model, sealed, tokens, answer, rate).unwrap();
                    assert_eq!(inference_price_ignition(model, sealed, tokens, answer, rate, Lineup::H19), Some((reward + fee, 300_000)));
                }
            }
        }
        assert_eq!(inference_price_ignition(&QWEN3_8_27B_MODEL_ID, 0, 1_000, 0, KRX_RATE_INITIAL, Lineup::H19), None);
    }

    #[test]
    fn h19_lineup_rules() {
        let (h18, h19) = (ForkActivation::new(1_000), ForkActivation::new(2_000));
        assert_eq!(Lineup::at(h18, h19, 1_999), Lineup::H18);
        assert_eq!(Lineup::at(h18, h19, 2_000), Lineup::H19);
        let models = |tiers: &[crate::pom::PomTier]| tiers.iter().map(|t| t.model_id).collect::<Vec<_>>();
        assert_eq!(models(service_tiers(true, Lineup::H19)), models(POM_TIERS_H19));
        assert_eq!(models(pom_tiers(Lineup::H19, true, true, true, true, true)), models(POM_TIERS_H19));
        assert_eq!(models(POM_TIERS_H19).into_iter().collect::<std::collections::HashSet<_>>().len(), H19_TIER_COUNT);
        // Tiers 0 and 1 keep their model, the last three move up by one, the others change.
        for (t, from) in [Some(0), Some(1), None, None, None, None, Some(5), Some(6), None].into_iter().enumerate() {
            let t = t as u8;
            assert_eq!(lineup_tier_replaced(t, Lineup::H18, Lineup::H19), from != Some(t));
            assert_eq!(context_floor(t, Lineup::H19), Some(65_536));
            assert!(context_floor(t, Lineup::H19).unwrap() <= keryx_verifiable_inference::shape::MAX_TRACE_POSITIONS_H19);
            let rules = |t, l| trace_rules(t, true, true, true, true, l).map(|r| (r.ctx.r_t, r.ctx.m_t));
            match from {
                Some(from) => {
                    assert_eq!(POM_TIERS_H19[t as usize].root, POM_TIERS_H18[from as usize].root);
                    assert!(rules(t, Lineup::H19).is_some());
                    assert_eq!(rules(t, Lineup::H19), rules(from, Lineup::H18));
                }
                None => assert!(POM_TIERS_H18.iter().all(|old| old.model_id != POM_TIERS_H19[t as usize].model_id)),
            }
        }
        assert_eq!(context_floor(H19_TIER_COUNT as u8, Lineup::H19), None);
        assert!(is_decision_model(&CERNO_27B_MODEL_ID, Lineup::H19) && !is_decision_model(&CERNO_27B_MODEL_ID, Lineup::H18));
        assert_eq!(max_split_prompt_len_h19(&QWEN4_35B_A3B_MODEL_ID, Lineup::H19), Some(2 * 65_536));
        assert_eq!(max_split_prompt_len_h19(&QWEN3_8_27B_TURBO_MODEL_ID, Lineup::H19), None);
        let bps = tier_reward_bps(true, true, true, true);
        assert_eq!(bps, &TIER_REWARD_BPS_H19);
        assert!(bps.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(bps[6..], [35_000, 40_000, 120_000]);
    }

    #[test]
    fn h18_lineup_rules() {
        let anchors = |tiers: &[crate::pom::PomTier]| tiers.iter().map(|t| (t.model_id, t.root, t.chunks)).collect::<Vec<_>>();
        let h18 = ForkActivation::new(1_000);
        let never = ForkActivation::never();
        assert_eq!(Lineup::at(h18, never, 999), Lineup::H14);
        assert_eq!(Lineup::at(h18, never, 1_000), Lineup::H18);
        assert_eq!(Lineup::at(never, never, u64::MAX - 1), Lineup::H14);
        assert_eq!(tier_reward_bps(true, true, true, false), &TIER_REWARD_BPS_H18);
        assert_eq!(tier_reward_bps(true, true, false, false), &TIER_REWARD_BPS_H6);
        assert!(TIER_REWARD_BPS_H18.windows(2).all(|w| w[0] < w[1]));
        assert!(TIER_REWARD_BPS_H18[..5].iter().all(|b| *b < TIER_REWARD_BPS_DIVISOR));
        assert!(TIER_REWARD_BPS_H18[5..].iter().all(|b| *b > TIER_REWARD_BPS_DIVISOR));
        assert_eq!(anchors(pom_tiers(Lineup::H18, true, true, true, true, true)), anchors(POM_TIERS_H18));
        assert_eq!(anchors(service_tiers(true, Lineup::H18)), anchors(POM_TIERS_H18));
        for (t, tier) in POM_TIERS_H18.iter().enumerate() {
            assert!(lineup_tier_replaced(t as u8, Lineup::H14, Lineup::H18));
            assert!(POM_TIERS_H14.iter().all(|old| old.model_id != tier.model_id));
            assert_eq!(pom_v5_pad_tiles(t as u8, true, Lineup::H18), POM_V5_PAD_TILES_H18[t]);
            assert_eq!(context_floor(t as u8, Lineup::H18), Some(CONTEXT_FLOORS_H18[t]));
            let floor = INFERENCE_REWARD_MINIMUMS_H18.iter().find(|(id, _)| *id == tier.model_id).map(|(_, f)| *f);
            assert!(floor.is_some_and(|f| f < u64::MAX));
        }
        for old in POM_TIERS_H14 {
            assert!(INFERENCE_REWARD_MINIMUMS_H18.iter().any(|(id, f)| *id == old.model_id && *f == u64::MAX));
        }
        assert_eq!(pom_v5_pad_tiles(POM_TIERS_H18.len() as u8, true, Lineup::H18), 0);
        assert!(!lineup_tier_replaced(0, Lineup::H14, Lineup::H14));
    }

    #[test]
    fn h19_trace_rules_only_open_the_output_role_feed() {
        for tier in 0..H18_TIER_COUNT as u8 {
            let Some(rules) = trace_rules(tier, true, true, true, true, Lineup::H18) else { continue };
            assert!(!rules.chain.as_ref().unwrap().output_role_feed);
            assert!(!rules.clone().with_h19(false).chain.unwrap().output_role_feed);
            assert!(rules.with_h19(true).chain.unwrap().output_role_feed);
        }
    }

    #[test]
    fn ignition_only_widens_the_residual_bounds_of_glm_and_deepseek_1214() {
        use keryx_verifiable_inference::chain::{ChainCtx, RESID_RMS_MAX, RESID_RMS_MIN};
        let mut widened = 0;
        for (tier, t) in POM_TIERS_H19.iter().enumerate() {
            let rules = trace_rules(tier as u8, true, true, true, true, Lineup::H19).unwrap().with_h19(true);
            let before = rules.clone().with_ignition(tier as u8, Lineup::H19, false).chain;
            let after = rules.clone().with_ignition(tier as u8, Lineup::H19, true).chain.unwrap();
            assert_eq!(before, rules.chain);
            let before = before.unwrap();
            assert_eq!((before.resid_rms_min, before.resid_rms_max), (RESID_RMS_MIN, RESID_RMS_MAX));
            let (min, max) = match t.model_id {
                GLM_5_3_FLASH_MODEL_ID => (1e-4, RESID_RMS_MAX),
                DEEPSEEK_V4_1_FLASH_1214_MODEL_ID => (RESID_RMS_MIN, 32_768.0),
                _ => (RESID_RMS_MIN, RESID_RMS_MAX),
            };
            assert_eq!(after, ChainCtx { resid_rms_min: min, resid_rms_max: max, ..before });
            widened += (after != before) as u32;
        }
        assert_eq!(widened, 2);
    }

    #[test]
    fn h19_and_toccata_share_one_score() {
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS] {
            assert_eq!(p.h19_activation, p.toccata_activation);
            assert!(p.h19_activation == ForkActivation::never() || p.h19_activation.daa_score() >= p.h18_activation.daa_score());
        }
    }

    #[test]
    fn ignition_gates_share_one_score() {
        assert_eq!(MAINNET_PARAMS.ignition_activation.daa_score(), IGNITION_ACTIVATION_DAA);
        assert_eq!(TESTNET_PARAMS.ignition_activation.daa_score(), TESTNET_IGNITION_ACTIVATION_DAA);
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS, &SIMNET_PARAMS, &DEVNET_PARAMS] {
            assert_eq!(p.trace_slot_activation, p.ignition_activation);
            assert_eq!(p.key_release_activation, p.ignition_activation);
        }
    }

    #[test]
    fn ignition_follows_h19() {
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS, &SIMNET_PARAMS, &DEVNET_PARAMS] {
            assert!(p.key_release_activation == ForkActivation::never() || p.key_release_activation.daa_score() > p.h19_activation.daa_score());
            assert!(p.ignition_activation == ForkActivation::never() || p.ignition_activation.daa_score() > p.h19_activation.daa_score());
        }
    }

    #[test]
    fn h18_gate_is_scheduled() {
        assert_eq!(MAINNET_PARAMS.h18_activation.daa_score(), H18_ACTIVATION_DAA);
        assert_eq!(TESTNET_PARAMS.h18_activation.daa_score(), TESTNET_H18_ACTIVATION_DAA);
        assert_eq!(TESTNET_PARAMS.h19_activation.daa_score(), TESTNET_H19_ACTIVATION_DAA);
        assert!(H18_ACTIVATION_DAA > H17_ACTIVATION_DAA);
        assert_eq!(H18_ACTIVATION_DAA, 171_205_000);
        for p in [&SIMNET_PARAMS, &DEVNET_PARAMS] {
            assert_eq!(p.h18_activation, ForkActivation::never());
        }
    }

    #[test]
    fn ratio_probation_gate_is_h17() {
        assert_eq!(MAINNET_PARAMS.ratio_probation_activation.daa_score(), H17_ACTIVATION_DAA);
        assert_eq!(TESTNET_PARAMS.ratio_probation_activation.daa_score(), TESTNET_H17_ACTIVATION_DAA);
        assert!(H17_ACTIVATION_DAA > H16_ACTIVATION_DAA);
        assert!(TESTNET_H17_ACTIVATION_DAA >= TESTNET_H16_ACTIVATION_DAA);
        assert_eq!(H17_ACTIVATION_DAA, 153_085_000);
        for p in [&SIMNET_PARAMS, &DEVNET_PARAMS] {
            assert_eq!(p.ratio_probation_activation, ForkActivation::never());
        }
    }

    #[test]
    fn pad_margin_gate_follows_pom_v5() {
        assert!(MAINNET_PARAMS.pad_margin_activation.daa_score() > MAINNET_PARAMS.pom_v5_activation.daa_score());
        assert!(TESTNET_PARAMS.pad_margin_activation.daa_score() >= TESTNET_PARAMS.pom_v5_activation.daa_score());
    }
}

#[cfg(test)]
mod h14_lineup_tests {
    use super::*;

    #[test]
    fn h14_swaps_only_tier_3() {
        let anchors = |tiers: &[crate::pom::PomTier]| tiers.iter().map(|t| (t.model_id, t.root, t.chunks)).collect::<Vec<_>>();
        assert_eq!(anchors(pom_tiers(Lineup::H14, true, true, true, true, true)), anchors(POM_TIERS_H14));
        assert_eq!(anchors(pom_tiers(Lineup::H14, false, true, true, true, true)), anchors(POM_TIERS_H6));
        assert_eq!(anchors(service_tiers(true, Lineup::H14)), anchors(POM_TIERS_H14));
        assert_eq!(anchors(service_tiers(false, Lineup::H14)), anchors(POM_TIERS_H6));
        assert_eq!(POM_TIERS_H14.len(), POM_TIERS_H6.len());
        for (i, (h6, h14)) in POM_TIERS_H6.iter().zip(POM_TIERS_H14).enumerate() {
            if i == 3 {
                assert_eq!(h14.model_id, QWEN3_8_27B_MODEL_ID);
                assert_eq!(h14.chunks, 524_991_232);
                assert_ne!(h14.root, h6.root);
            } else {
                assert_eq!((h6.model_id, h6.root, h6.chunks), (h14.model_id, h14.root, h14.chunks));
            }
        }
        assert!(INFERENCE_REWARD_MINIMUMS_FLAT.iter().all(|(id, _)| POM_TIERS_H14.iter().any(|t| t.model_id == *id)));
        let id: String = QWEN3_8_27B_MODEL_ID.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(id, "73740b443bdc00afda5fa34eb9999d3fea77dcc3f6de238fab701394cdc96fb3");
    }
}

#[cfg(test)]
mod trace_chain_tests {
    use super::*;

    #[test]
    fn stage2_arms_only_with_every_tier_covered() {
        for p in [&MAINNET_PARAMS, &TESTNET_PARAMS, &SIMNET_PARAMS, &DEVNET_PARAMS] {
            if p.trace_chain_activation != ForkActivation::never() {
                assert!(TRACE_CHAINS_H15.iter().all(Option::is_some));
            }
        }
    }

    #[test]
    fn attention_switches_only_the_tiers_that_have_a_manifest() {
        for tier in 0..5u8 {
            let base = trace_rules(tier, true, true, true, false, Lineup::H14).unwrap();
            let attn = trace_rules(tier, true, true, true, true, Lineup::H14).unwrap();
            assert!(!base.attention && base.chain.unwrap().n_attn == 0);
            match &TRACE_ATTN_H_NEXT[tier as usize] {
                Some(n) => {
                    let ctx = attn.chain.unwrap();
                    assert!(attn.attention && attn.ctx.m_t == n.manifest.m_t && ctx.n_attn == n.n_attn && ctx.n_recur == n.n_recur);
                    assert_ne!(attn.ctx.m_t, base.ctx.m_t);
                    assert!(n.n_attn > 0 && n.n_attn + n.n_recur <= ctx.n_layers && n.seq_heads > 0);
                }
                None => assert!(!attn.attention && attn.ctx.m_t == base.ctx.m_t),
            }
        }
        assert!(trace_rules(1, true, true, false, true, Lineup::H14).is_some_and(|r| !r.attention));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn override_params_deserializes_toccata_activation() {
        let override_params: OverrideParams = serde_json::from_str(r#"{"toccata_activation":42}"#).unwrap();

        assert_eq!(override_params.toccata_activation, Some(ForkActivation::new(42)));
    }

    #[test]
    fn override_params_rejects_unknown_top_level_fields() {
        let err = serde_json::from_str::<OverrideParams>(r#"{"unexpected":42}"#).unwrap_err();

        assert!(err.to_string().contains("unknown field `unexpected`"), "{err}");
    }

    #[test]
    fn override_params_rejects_unknown_nested_blockrate_fields() {
        let err = serde_json::from_str::<OverrideParams>(
            r#"{
                "blockrate": {
                    "target_time_per_block": 100,
                    "ghostdag_k": 124,
                    "past_median_time_sample_rate": 10,
                    "difficulty_sample_rate": 2,
                    "max_block_parents": 16,
                    "mergeset_size_limit": 248,
                    "merge_depth": 36000,
                    "finality_depth": 432000,
                    "pruning_depth": 1080000,
                    "coinbase_maturity": 200,
                    "unexpected": 1
                }
            }"#,
        )
        .unwrap_err();

        assert!(err.to_string().contains("unknown field `unexpected`"), "{err}");
    }

    #[test]
    fn override_params_rejects_unknown_nested_mass_limit_fields() {
        let err = serde_json::from_str::<OverrideParams>(
            r#"{
                "prior_block_mass_limits": {
                    "storage": 500000,
                    "compute": 500000,
                    "transient": 500000,
                    "unexpected": 1
                }
            }"#,
        )
        .unwrap_err();

        assert!(err.to_string().contains("unknown field `unexpected`"), "{err}");
    }
}
