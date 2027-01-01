use keryx_addresses::{Address, Prefix, Version};
use keryx_consensus_core::{
    BlockHashMap, BlockHashSet,
    coinbase::*,
    collateral::{CHALLENGE_WINDOW_BLOCKS, SERVICE_BOND_CSV_WINDOW_BLOCKS},
    config::params::{
        ForkActivation, RATIO_REWARD_BPS_DIVISOR, TIER_RESERVE_AVERAGE_BLOCKS, TIER_RESERVE_HORIZON_BLOCKS,
        TIER_RESERVE_RULE_H18, TIER_RESERVE_RULE_IGNITION, TIER_REWARD_BPS_DIVISOR, TierReserveRule,
    },
    errors::coinbase::{CoinbaseError, CoinbaseResult},
    subnets,
    tx::{ScriptPublicKey, ScriptVec, Transaction, TransactionOutput},
};
use keryx_hashes::{Hash, Hasher, TransactionHash};
use keryx_txscript::{
    opcodes::codes::{OpCheckSequenceVerify, OpCheckSig},
    script_builder::ScriptBuilder,
    standard::pay_to_address_script,
};
use std::convert::TryInto;

use crate::{constants, model::stores::ghostdag::GhostdagData};

/// Outcome of folding the tier reserve over one block: the state after it, the amount each drawing
/// blue receives from it, and the inflow burned above the ceiling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TierReserveFold {
    pub after: TierReserve,
    pub draws: BlockHashMap<u64>,
    pub overflow: u64,
}

/// Range the reserve after a block can take whatever the holder ratios of its drawing blues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TierReserveBounds {
    pub min: u64,
    pub max: u64,
    pub ask_average: u64,
}

/// Part of a miner cut a tier value earns before any reserve draw: the whole cut is the most.
fn tier_earned(miner_cut: u64, tier_bps: u64) -> u64 {
    miner_cut * tier_bps.min(TIER_REWARD_BPS_DIVISOR) / TIER_REWARD_BPS_DIVISOR
}

fn tier_excess(miner_cut: u64, tier_bps: u64) -> u128 {
    miner_cut as u128 * tier_bps.saturating_sub(TIER_REWARD_BPS_DIVISOR) as u128 / TIER_REWARD_BPS_DIVISOR as u128
}

/// Part of an earned miner cut its holder ratio pays.
fn ratio_paid(earned: u64, ratio_bps: u64) -> u64 {
    earned * ratio_bps / RATIO_REWARD_BPS_DIVISOR
}

/// Fill applied to every ask of a block, fixed by the state before it: full while the reserve holds
/// `TIER_RESERVE_HORIZON_BLOCKS` of average excess, proportional below.
fn tier_fill(before: &TierReserve, ask: u128) -> u128 {
    let budget = TIER_RESERVE_HORIZON_BLOCKS as u128 * before.ask_average as u128;
    if budget <= before.reserve as u128 { ask } else { ask * before.reserve as u128 / budget }
}

fn tier_inflow(rewarded: &[(Hash, u64, u64)]) -> u64 {
    rewarded.iter().map(|(_, cut, bps)| cut - tier_earned(*cut, *bps)).sum()
}

fn tier_ask_average(before: &TierReserve, rewarded: &[(Hash, u64, u64)]) -> u64 {
    let excess: u128 = rewarded.iter().map(|(_, cut, bps)| tier_excess(*cut, *bps)).sum();
    let n = TIER_RESERVE_AVERAGE_BLOCKS as u128;
    ((before.ask_average as u128 * (n - 1) + excess) / n).min(u64::MAX as u128) as u64
}

/// Reserve fold over `(blue, miner cut, tier bps)` entries (see `CoinbaseManager::tier_reserve_entries`).
/// Every blue below the divisor adds its tier shortfall, and under `keeps_ratio_shortfall` every blue
/// adds what its holder ratio withholds from its earned cut. Every blue above the divisor asks for its
/// tier excess scaled by its holder ratio, and receives that ask times the fill fixed by the state
/// before the block, the same wherever the blue is merged; if the block's draws exceed the reserve they
/// are shared pro rata. What is not drawn stays; inflow above the ceiling of the rule is burned.
pub fn fold_tier_reserve(
    rule: &TierReserveRule,
    before: TierReserve,
    rewarded: &[(Hash, u64, u64)],
    ratio_bps_by_block: &BlockHashMap<u64>,
) -> TierReserveFold {
    let ratio_of = |blue: &Hash| ratio_bps_by_block.get(blue).copied().unwrap_or(RATIO_REWARD_BPS_DIVISOR);
    let mut available = before.reserve.saturating_add(tier_inflow(rewarded));
    if rule.keeps_ratio_shortfall {
        available += rewarded
            .iter()
            .map(|(blue, cut, bps)| {
                let earned = tier_earned(*cut, *bps);
                earned - ratio_paid(earned, ratio_of(blue))
            })
            .sum::<u64>();
    }
    let mut wanted: Vec<(Hash, u128)> = rewarded
        .iter()
        .filter(|(_, _, bps)| *bps > TIER_REWARD_BPS_DIVISOR)
        .map(|(blue, cut, bps)| {
            let ask = tier_excess(*cut, *bps) * ratio_of(blue) as u128 / RATIO_REWARD_BPS_DIVISOR as u128;
            (*blue, tier_fill(&before, ask))
        })
        .collect();
    let total: u128 = wanted.iter().map(|(_, w)| *w).sum();
    if total > available as u128 {
        for (_, w) in wanted.iter_mut() {
            *w = *w * available as u128 / total;
        }
    }
    let draws: BlockHashMap<u64> = wanted.into_iter().filter(|(_, w)| *w > 0).map(|(b, w)| (b, w as u64)).collect();
    let left = available - draws.values().sum::<u64>();
    let overflow = rule.cap.map_or(0, |cap| left.saturating_sub(cap));
    TierReserveFold {
        after: TierReserve { reserve: left - overflow, ask_average: tier_ask_average(&before, rewarded) },
        draws,
        overflow,
    }
}

/// Bounds of the reserve after a block over every holder ratio from `lowest_ratio_bps` up: no draw and the lowest ratio at most,
/// full-ratio draws at least.
pub fn tier_reserve_bounds(rule: &TierReserveRule, before: TierReserve, rewarded: &[(Hash, u64, u64)], lowest_ratio_bps: u64) -> TierReserveBounds {
    let available = before.reserve.saturating_add(tier_inflow(rewarded)) as u128;
    let full: u128 = rewarded.iter().map(|(_, cut, bps)| tier_fill(&before, tier_excess(*cut, *bps))).sum();
    let withheld: u128 = if rule.keeps_ratio_shortfall {
        rewarded
            .iter()
            .map(|(_, cut, bps)| {
                let earned = tier_earned(*cut, *bps);
                (earned - ratio_paid(earned, lowest_ratio_bps)) as u128
            })
            .sum()
    } else {
        0
    };
    let cap = rule.cap.unwrap_or(u64::MAX) as u128;
    TierReserveBounds {
        min: (available - full.min(available)).min(cap) as u64,
        max: (available + withheld).min(cap) as u64,
        ask_average: tier_ask_average(&before, rewarded),
    }
}

// ── R&D allocation ────────────────────────────────────────────────────────────

/// Protocol-level R&D allocation: 5% of every block reward (500 basis points).
const RD_ALLOCATION_BPS: u64 = 500;
const RD_ALLOCATION_BPS_DIVISOR: u64 = 10_000;

// ── OPoI escrow split ─────────────────────────────────────────────────────────

/// 20 % of each blue-block reward is sent to the miner's escrow SPK (OPoI)
/// or burned (standard miner).  Applied on the gross reward before the R&D cut.
const ESCROW_RATE_BPS: u64 = 2_000;
const ESCROW_RATE_BPS_DIVISOR: u64 = 10_000;


/// Seed used to derive the provably-unspendable burn address.
/// `TransactionHash("KERYX_PROOF_OF_BURN_V1")` is not a valid EC point →
/// no private key exists → coins sent here are permanently removed from supply.
const BURN_SEED: &[u8] = b"KERYX_PROOF_OF_BURN_V1";

/// Mainnet address that receives the R&D allocation.
pub const RD_ALLOCATION_ADDRESS: &str =
    "keryx:qp8zp9wnpqhgygpsv25px8whw0ee7md72s0tgy78x5wt7ryk6w525aqm045zv";

/// Consensus bound on coinbase output count for the era selected by `h3` (`pom_level_activation`).
///
/// Pre-H3: the legacy `K + 2` cap inherited from the upstream one-output-per-blue builder.
/// Post-H3: the OPoI builder's structural max — up to three outputs per mergeset blue (fee
/// burn, miner cut, escrow/burn; blues are bounded by K + 1) plus four aggregates (red-fee
/// burn, red reward, R&D allocation, reward burn) = `3 * (K + 1) + 4` (379 on mainnet, K=124).
///
/// The legacy cap contradicts this builder: with zero fees (2 outputs per blue) a chain block
/// merging ≥ 62 blues can only build a coinbase every validator rejects, halting the network
/// — the 2026-07-04 storm peaked at 123 outputs (~60 blues), 2 blues short. Aligning the
/// validator is a consensus loosening, hence the H3 gate (all nodes upgrade at that DAA).
/// Root-caused by Dizzztroyer (PR #16).
pub fn coinbase_outputs_limit(ghostdag_k: u64, h3: bool, h8: bool) -> u64 {
    let base = if h3 { 3 * (ghostdag_k + 1) + 4 } else { ghostdag_k + 2 };
    // H8 adds up to MAX_REWARD_MINTS_PER_BLOCK inference-reward mint outputs.
    if h8 { base + keryx_consensus_core::collateral::MAX_REWARD_MINTS_PER_BLOCK as u64 } else { base }
}

// ─────────────────────────────────────────────────────────────────────────────

const LENGTH_OF_BLUE_SCORE: usize = size_of::<u64>();
const LENGTH_OF_SUBSIDY: usize = size_of::<u64>();
const LENGTH_OF_SCRIPT_PUB_KEY_VERSION: usize = size_of::<u16>();
const LENGTH_OF_SCRIPT_PUB_KEY_LENGTH: usize = size_of::<u8>();

const MIN_PAYLOAD_LENGTH: usize =
    LENGTH_OF_BLUE_SCORE + LENGTH_OF_SUBSIDY + LENGTH_OF_SCRIPT_PUB_KEY_VERSION + LENGTH_OF_SCRIPT_PUB_KEY_LENGTH;

// A year is 365.25 days; a month is 365.25/12 = 30.4375 days.
// SECONDS_PER_MONTH = 30.4375 * 24 * 60 * 60
const SECONDS_PER_MONTH: u64 = 2_629_800;

// ── Keryx emission constants ──────────────────────────────────────────────────

/// Genesis block reward per second (sompi/second).
///
/// At 10 BPS this yields 540_000_000 sompi/block = 5.4 KRX/block.
///
/// With monthly-granularity 4-year halvings the discrete geometric series converges:
///   total = S0 × SPM / (1 − 2^(−1/48))
///         ≈ 5.4e9 × 2_629_800 × 69.75
///         ≈ 9.905 B KRX
/// giving a hard cap of ≈ 9.905 B KRX for the main emission phase (< 10 B KRX).
///
/// Note: KRX/second = 54, KRX/block = 5.4 (at 10 BPS: sompi/block = S0 / BPS).
///
/// Emission milestones:
///   Year  4 →  50% mined (~4.95 B KRX) — first halving event
///   Year  8 →  75% mined
///   Year 12 →  87.5% mined
///   Year ~129 → integer reward reaches 0, tail emission activates
const KRX_GENESIS_REWARD_PER_SECOND: u64 = 5_400_000_000;

/// Halving interval in calendar months (48 months = 4-year halving cycle).
///
/// This ensures that no more than 50% of the total supply is emitted during
/// the first 4 years, spreading meaningful block rewards over ~129 years
/// before the tail emission floor takes over.
const KRX_HALVING_PERIOD_MONTHS: u32 = 48;

/// Tail emission rate (sompi/second) applied once the main schedule is
/// exhausted (~129 years after genesis).
///
/// At 10 BPS this equals 1 sompi/block — a non-zero floor that extends
/// miner incentives to 200+ years while keeping the effective supply cap
/// at ≈ 9.905 B KRX.
const KRX_TAIL_EMISSION_PER_SECOND: u64 = 10;

// ─────────────────────────────────────────────────────────────────────────────

/// Builds a CSV-timelocked P2PK script for the OPoI escrow output.
///
/// Script: `<csv_blocks> OP_CSV <pubkey_32> OP_CHECKSIG`
///
/// The output cannot be spent until the spending transaction's input sequence
/// satisfies the relative lock (>= csv_blocks deep).
fn build_escrow_script(pubkey_bytes: &[u8], csv_blocks: u64) -> Option<ScriptPublicKey> {
    // Keryx's OP_CSV pops its argument — no OP_DROP needed after it.
    let script = ScriptBuilder::new()
        .add_sequence(csv_blocks)
        .ok()?
        .add_op(OpCheckSequenceVerify)
        .ok()?
        .add_data(pubkey_bytes)
        .ok()?
        .add_op(OpCheckSig)
        .ok()?
        .drain();
    Some(ScriptPublicKey::from_vec(0, script))
}

/// Extracts the 32-byte escrow pubkey announced in a coinbase payload's extra data
/// (`/escrow:<hex64>` field), if present. Canonical implementation lives in
/// `keryx_consensus_core::collateral` (shared with the RPC template guard).
pub fn parse_escrow_pubkey_from_extra_data(extra_data: &[u8]) -> Option<[u8; 32]> {
    keryx_consensus_core::collateral::parse_escrow_pubkey(extra_data)
}

/// Returns the provably-unspendable burn SPK derived from BURN_SEED.
///
/// Called by the AiChallenge deposit validator to verify that a challenger's
/// deposit output actually targets the canonical burn address.
pub(crate) fn burn_script_public_key() -> ScriptPublicKey {
    let burn_hash = TransactionHash::hash(BURN_SEED);
    let burn_address = Address::new(Prefix::Mainnet, Version::PubKey, &burn_hash.as_bytes());
    pay_to_address_script(&burn_address)
}

/// Build the per-block emission schedule at construction time.
///
/// Each entry in the returned Vec covers one calendar month starting from
/// `emission_start_daa_score`. 4-year halvings are implemented by decaying
/// the per-second reward as `S0 × 2^(−month / KRX_HALVING_PERIOD_MONTHS)`.
/// The schedule terminates when the integer per-second reward truncates to 0
/// (1552 months / ~129 years at the genesis constant above).
fn build_emission_schedule(bps: u64) -> Vec<u64> {
    let mut schedule = Vec::new();
    let mut month: u32 = 0;
    loop {
        let reward_per_second = (KRX_GENESIS_REWARD_PER_SECOND as f64
            * 2f64.powf(-(month as f64) / KRX_HALVING_PERIOD_MONTHS as f64))
            as u64;
        if reward_per_second == 0 {
            break;
        }
        schedule.push(reward_per_second.div_ceil(bps));
        month += 1;
    }
    schedule
}

#[derive(Clone)]
pub struct CoinbaseManager {
    coinbase_payload_script_public_key_max_len: u8,
    max_coinbase_payload_len: usize,
    /// DAA score at which the deflationary emission phase begins.
    emission_start_daa_score: u64,
    /// Flat per-block subsidy paid before the deflationary phase starts.
    pre_emission_base_subsidy: u64,
    /// Network block rate (blocks per second). Fixed at 10 for Keryx mainnet.
    bps: u64,
    /// Per-block reward indexed by calendar month since `emission_start_daa_score`.
    /// Covers ~129 years of 4-year-halving emission.
    emission_schedule: Vec<u64>,
    /// Per-block subsidy applied indefinitely once `emission_schedule` is exhausted.
    tail_emission_per_block: u64,
    /// Script public key for the protocol R&D allocation output (5% of every block reward).
    rd_allocation_script_public_key: ScriptPublicKey,
    /// Provably-unspendable burn SPK — receives the 20% escrow cut of standard miners.
    burn_script_public_key: ScriptPublicKey,
    /// H6 gate — at/after this DAA the subsidy of a merged DAA-red block is BURNED instead of
    /// paid to the merging miner (like red fees already are). Removes the economic incentive to
    /// induce other miners' blocks to go red — a connectivity edge no longer transfers their
    /// subsidy into the merger's pocket. Keyed on the merging block's own daa_score.
    pom_v3_activation: ForkActivation,
    /// Escrow-delegation verification cache: certs are static per miner, so the schnorr verify
    /// runs once per (payout SPK, escrow key, sig) triple. Shared across manager clones.
    delegation_cache: std::sync::Arc<parking_lot::RwLock<std::collections::HashMap<keryx_hashes::Hash, bool>>>,
    toccata_activation: ForkActivation,
    /// From this gate the escrow cut of a suspended producer is burned with his miner cut.
    h19_activation: ForkActivation,
    ignition_activation: ForkActivation,
}

/// Struct used to streamline payload parsing
struct PayloadParser<'a> {
    remaining: &'a [u8], // The unparsed remainder
}

impl<'a> PayloadParser<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { remaining: data }
    }

    /// Returns a slice with the first `n` bytes of `remaining`, while setting `remaining` to the remaining part
    fn take(&mut self, n: usize) -> &[u8] {
        let (segment, remaining) = self.remaining.split_at(n);
        self.remaining = remaining;
        segment
    }
}

impl CoinbaseManager {
    pub fn new(
        coinbase_payload_script_public_key_max_len: u8,
        max_coinbase_payload_len: usize,
        emission_start_daa_score: u64,
        pre_emission_base_subsidy: u64,
        bps: u64,
        pom_v3_activation: ForkActivation,
        toccata_activation: ForkActivation,
        h19_activation: ForkActivation,
        ignition_activation: ForkActivation,
    ) -> Self {
        let emission_schedule = build_emission_schedule(bps);
        let tail_emission_per_block = KRX_TAIL_EMISSION_PER_SECOND.div_ceil(bps);

        let rd_address = Address::try_from(RD_ALLOCATION_ADDRESS)
            .expect("hardcoded R&D allocation address must be valid");
        let rd_allocation_script_public_key = pay_to_address_script(&rd_address);

        let burn_hash = TransactionHash::hash(BURN_SEED);
        let burn_address = Address::new(Prefix::Mainnet, Version::PubKey, &burn_hash.as_bytes());
        let burn_script_public_key = pay_to_address_script(&burn_address);

        Self {
            coinbase_payload_script_public_key_max_len,
            max_coinbase_payload_len,
            emission_start_daa_score,
            pre_emission_base_subsidy,
            bps,
            emission_schedule,
            tail_emission_per_block,
            rd_allocation_script_public_key,
            burn_script_public_key,
            pom_v3_activation,
            delegation_cache: Default::default(),
            toccata_activation,
            h19_activation,
            ignition_activation,
        }
    }

    /// Tier reserve rules of a chain block at `daa_score`.
    pub fn tier_reserve_rule(&self, daa_score: u64) -> &'static TierReserveRule {
        if self.ignition_activation.is_active(daa_score) { &TIER_RESERVE_RULE_IGNITION } else { &TIER_RESERVE_RULE_H18 }
    }

    /// Cached escrow-delegation verification (see `collateral::verify_escrow_delegation`).
    pub fn verify_escrow_delegation_cached(&self, version: u16, script: &[u8], escrow_pubkey: &[u8; 32], sig: &[u8; 64]) -> bool {
        let mut data = Vec::with_capacity(2 + script.len() + 96);
        data.extend_from_slice(&version.to_le_bytes());
        data.extend_from_slice(script);
        data.extend_from_slice(escrow_pubkey);
        data.extend_from_slice(sig);
        let key = TransactionHash::hash(data);
        if let Some(&ok) = self.delegation_cache.read().get(&key) {
            return ok;
        }
        let ok = keryx_consensus_core::collateral::verify_escrow_delegation(version, script, escrow_pubkey, sig);
        let mut cache = self.delegation_cache.write();
        if cache.len() >= 4096 {
            cache.clear();
        }
        cache.insert(key, ok);
        ok
    }

    pub fn expected_coinbase_transaction<T: AsRef<[u8]>>(
        &self,
        daa_score: u64,
        miner_data: MinerData<T>,
        ghostdag_data: &GhostdagData,
        mergeset_rewards: &BlockHashMap<BlockRewardData>,
        mergeset_non_daa: &BlockHashSet,
        // Tier-reward: blue block hash → multiplier (bps) for its *miner cut* only.
        // Empty / missing entry ⇒ full `TIER_REWARD_BPS_DIVISOR` (no penalty), so this is a
        // no-op before `pom_activation`. Built by the caller from each merged block's proven
        // PoM tier (see `tier_bps_by_block`).
        tier_bps_by_block: &BlockHashMap<u64>,
        // Ratio-reward: blue block hash → multiplier (bps) for its *miner cut* only, from the
        // producer's holder ratio bracket. Empty / missing entry ⇒ full `RATIO_REWARD_BPS_DIVISOR`
        // (no penalty), so this is a no-op before `ratio_reward_activation`. Compounds
        // multiplicatively with `tier_bps_by_block` (see `ratio_bps_by_block`).
        ratio_bps_by_block: &BlockHashMap<u64>,
        // Tier reserve before this block (the selected parent's), or `None` before the reserve rule.
        // Under the rule a tier value above the divisor draws its excess from the reserve, and the
        // shortfall of a value below it feeds the reserve instead of the burn.
        tier_reserve: Option<TierReserve>,
        // Service-bond suspension: blue block hashes whose producer is under a finality-deep
        // production suspension as of this block. Their entire miner cut is burned (they earn
        // nothing), the reorg-immune analogue of "this producer's blocks are invalid". Empty
        // before the suspension can exist, so a no-op pre-H6.
        suspended_blues: &BlockHashSet,
        // H8 reward routing: inference-reward mints finalized by this block's selected parent,
        // in canonical `(event daa, request hash)` order (see `service_reward_mints_for`).
        // Empty pre-gate, so a no-op before `reward_routing_activation`.
        reward_mints: &[(ScriptPublicKey, u64)],
    ) -> CoinbaseResult<CoinbaseTransactionTemplate> {
        // × 2 for (miner + escrow/burn) per blue, + 1 for possible red reward, + 1 for R&D
        // allocation, + 1 for the accumulated tier-reward burn
        let mut outputs = Vec::with_capacity(ghostdag_data.mergeset_blues.len() * 2 + 3);
        let mut rd_total = 0u64;
        // Sum of the per-blue miner-cut reductions (tier-reward and ratio-reward combined), burned
        // in a single output below. Keeps the total block reward equal to the schedule subsidy —
        // only the miner's share is penalised.
        let mut reward_burn_total = 0u64;
        let reserve_rule = self.tier_reserve_rule(daa_score);
        let reserve = tier_reserve.map(|before| {
            let rewarded =
                self.tier_reserve_entries(ghostdag_data, mergeset_rewards, mergeset_non_daa, tier_bps_by_block, suspended_blues);
            fold_tier_reserve(reserve_rule, before, &rewarded, ratio_bps_by_block)
        });

        // Add outputs for each mergeset blue block (∩ DAA window).
        // Transaction fees: 100% burned — no miner benefit, maximum supply destruction.
        // Block subsidy split:
        //   5%  → R&D allocation (accumulated into a single output at the end)
        //   20% → escrow SPK (OPoI miner) or burn SPK (standard miner)
        //   75% → miner's script_public_key
        // Note that combinatorically it is nearly impossible for a blue block to be non-DAA.
        for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
            let reward_data = mergeset_rewards.get(blue).unwrap();
            // All fees burn 100% — deflationary by design.
            if reward_data.total_fees > 0 {
                outputs.push(TransactionOutput::new(reward_data.total_fees, self.burn_script_public_key.clone()));
            }
            if reward_data.subsidy > 0 {
                let rd_cut = reward_data.subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
                let escrow_cut = reward_data.subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
                rd_total += rd_cut;
                let miner_subsidy = reward_data.subsidy - rd_cut - escrow_cut;
                // Scale only the miner cut; the shortfall is burned below. R&D and escrow keep their
                // full-subsidy base, total unchanged. The tier-reward (proven model) and the
                // ratio-reward (holder ratio) compound multiplicatively: a missing entry in either
                // map is the full divisor (no penalty), so each is independently a no-op before its
                // own activation. Integer divisions are applied in a fixed order for determinism.
                let tier_bps = tier_bps_by_block.get(blue).copied().unwrap_or(TIER_REWARD_BPS_DIVISOR);
                let ratio_bps = ratio_bps_by_block.get(blue).copied().unwrap_or(RATIO_REWARD_BPS_DIVISOR);
                // A suspended producer earns nothing: his whole miner cut is burned, and from H19 his
                // escrow cut too. The total block reward is unchanged.
                let suspended = suspended_blues.contains(blue);
                let miner_paid = if suspended {
                    reward_burn_total += miner_subsidy;
                    0
                } else if let Some(fold) = &reserve {
                    // Under the reserve rule the tier shortfall went to the reserve and the draw is
                    // already ratio-scaled (`fold_tier_reserve`). The ratio part of the base burns, unless
                    // the rule keeps it in the reserve.
                    let earned = tier_earned(miner_subsidy, tier_bps);
                    let paid = ratio_paid(earned, ratio_bps);
                    if !reserve_rule.keeps_ratio_shortfall {
                        reward_burn_total += earned - paid;
                    }
                    paid + fold.draws.get(blue).copied().unwrap_or(0)
                } else {
                    let paid = ratio_paid(tier_earned(miner_subsidy, tier_bps), ratio_bps);
                    reward_burn_total += miner_subsidy - paid;
                    paid
                };
                // Zero-value outputs are rejected in isolation, so a fully-burned miner cut emits
                // none: the amount is already in `reward_burn_total`.
                if miner_paid > 0 {
                    outputs.push(TransactionOutput::new(miner_paid, reward_data.script_public_key.clone()));
                }
                if suspended && self.h19_activation.is_active(daa_score) {
                    reward_burn_total += escrow_cut;
                } else if escrow_cut > 0 {
                    let escrow_spk = reward_data
                        .escrow_script_public_key
                        .clone()
                        .unwrap_or_else(|| self.burn_script_public_key.clone());
                    outputs.push(TransactionOutput::new(escrow_cut, escrow_spk));
                }
            }
        }

        // Collect all rewards from mergeset reds ∩ DAA window.
        // Fees from red blocks are always burned. The subsidy of a DAA-red block goes to the
        // merging miner pre-H6, and is BURNED at/after the H6 gate: paying it out rewards
        // inducing other miners' blocks to go red (see `pom_v3_activation` doc), so past the
        // gate it joins the red fees in the burn output.
        let burn_red_subsidy = self.pom_v3_activation.is_active(daa_score);
        let mut red_subsidy = 0u64;
        let mut red_fees = 0u64;

        for red in ghostdag_data.mergeset_reds.iter() {
            let reward_data = mergeset_rewards.get(red).unwrap();
            if mergeset_non_daa.contains(red) {
                // Non-DAA red: subsidy forfeited, fees burned.
                red_fees += reward_data.total_fees;
            } else if burn_red_subsidy {
                // DAA red, post-H6: both subsidy and fees burned.
                red_fees += reward_data.subsidy + reward_data.total_fees;
            } else {
                // DAA red, pre-H6: subsidy goes to merging miner, fees burned.
                red_subsidy += reward_data.subsidy;
                red_fees += reward_data.total_fees;
            }
        }

        // Burn 100% of fees from red blocks.
        if red_fees > 0 {
            outputs.push(TransactionOutput::new(red_fees, self.burn_script_public_key.clone()));
        }

        // Track the index of the red reward output so modify_block_template can rewrite
        // the correct output when the miner address changes, regardless of output ordering.
        let mut red_reward_output_index: Option<usize> = None;

        if red_subsidy > 0 {
            let rd_cut = red_subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
            rd_total += rd_cut;
            red_reward_output_index = Some(outputs.len());
            outputs.push(TransactionOutput::new(red_subsidy - rd_cut, miner_data.script_public_key.clone()));
        }

        // Single R&D allocation output — 5% of the total block reward, sent to the protocol treasury.
        if rd_total > 0 {
            outputs.push(TransactionOutput::new(rd_total, self.rd_allocation_script_public_key.clone()));
        }

        // Reserve inflow above the ceiling is burned with the miner-cut reductions.
        if let Some(fold) = &reserve {
            reward_burn_total += fold.overflow;
        }

        // Burn the accumulated miner-cut reductions (tier + ratio) in one output. Appended last so
        // it never shifts `red_reward_output_index`. Zero before both rewards activate.
        if reward_burn_total > 0 {
            outputs.push(TransactionOutput::new(reward_burn_total, self.burn_script_public_key.clone()));
        }

        // Inference-reward mints, in the caller's canonical order, after every other output.
        for (spk, amount) in reward_mints {
            outputs.push(TransactionOutput::new(*amount, spk.clone()));
        }

        // Build the current block's payload
        let subsidy = self.calc_block_subsidy(daa_score);
        let payload = self.serialize_coinbase_payload(&CoinbaseData { blue_score: ghostdag_data.blue_score, subsidy, miner_data })?;

        let tx_version =
            if self.toccata_activation.is_active(daa_score) { constants::TX_VERSION_TOCCATA } else { constants::TX_VERSION };

        Ok(CoinbaseTransactionTemplate {
            tx: Transaction::new(tx_version, vec![], outputs, 0, subnets::SUBNETWORK_ID_COINBASE, 0, payload),
            has_red_reward: red_subsidy > 0 || red_fees > 0,
            red_reward_output_index,
            tier_reserve_after: reserve.map(|fold| fold.after),
        })
    }

    /// Miner cut of a blue block's subsidy: the subsidy minus its R&D and escrow cuts.
    fn miner_cut(subsidy: u64) -> u64 {
        subsidy - subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR - subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR
    }

    /// Reserve entries `(blue, miner cut, tier bps)` of a block's rewarded blues, in mergeset order:
    /// non-DAA, suspended and zero-subsidy blues neither add nor draw.
    pub fn tier_reserve_entries(
        &self,
        ghostdag_data: &GhostdagData,
        mergeset_rewards: &BlockHashMap<BlockRewardData>,
        mergeset_non_daa: &BlockHashSet,
        tier_bps_by_block: &BlockHashMap<u64>,
        suspended_blues: &BlockHashSet,
    ) -> Vec<(Hash, u64, u64)> {
        ghostdag_data
            .mergeset_blues
            .iter()
            .filter(|h| !mergeset_non_daa.contains(h) && !suspended_blues.contains(h))
            .filter_map(|h| {
                let subsidy = mergeset_rewards.get(h).unwrap().subsidy;
                (subsidy > 0)
                    .then(|| (*h, Self::miner_cut(subsidy), tier_bps_by_block.get(h).copied().unwrap_or(TIER_REWARD_BPS_DIVISOR)))
            })
            .collect()
    }

    /// Tier reserve after a chain block, read off its actual coinbase: the reserve before it, plus
    /// every amount the coinbase had to distribute (subsidies and fees of its rewarded blues, fees and
    /// subsidies of its DAA reds, fees of its non-DAA reds, inference-reward mints), minus every
    /// output. `None` when the coinbase pays out more than that.
    pub fn tier_reserve_implied(
        &self,
        before: u64,
        coinbase: &Transaction,
        ghostdag_data: &GhostdagData,
        mergeset_rewards: &BlockHashMap<BlockRewardData>,
        mergeset_non_daa: &BlockHashSet,
        reward_mints: &[(ScriptPublicKey, u64)],
    ) -> Option<u64> {
        let mut inputs = before as u128 + reward_mints.iter().map(|(_, a)| *a as u128).sum::<u128>();
        for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
            let r = mergeset_rewards.get(blue).unwrap();
            inputs += r.subsidy as u128 + r.total_fees as u128;
        }
        for red in ghostdag_data.mergeset_reds.iter() {
            let r = mergeset_rewards.get(red).unwrap();
            inputs += r.total_fees as u128 + if mergeset_non_daa.contains(red) { 0 } else { r.subsidy as u128 };
        }
        let outputs: u128 = coinbase.outputs.iter().map(|o| o.value as u128).sum();
        inputs.checked_sub(outputs).and_then(|after| u64::try_from(after).ok())
    }

    /// Reserve overflow a coinbase burned under `keeps_ratio_shortfall`: its miner-cut burn output
    /// minus the cuts of its suspended blues. `None` when the coinbase does not carry them.
    pub fn tier_reserve_overflow(
        &self,
        coinbase: &Transaction,
        ghostdag_data: &GhostdagData,
        mergeset_rewards: &BlockHashMap<BlockRewardData>,
        mergeset_non_daa: &BlockHashSet,
        suspended_blues: &BlockHashSet,
        reward_mints: &[(ScriptPublicKey, u64)],
    ) -> Option<u64> {
        let (mut rd_total, mut suspended_cuts) = (0u64, 0u64);
        for blue in ghostdag_data.mergeset_blues.iter().filter(|h| !mergeset_non_daa.contains(h)) {
            let subsidy = mergeset_rewards.get(blue).unwrap().subsidy;
            let rd_cut = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
            rd_total += rd_cut;
            if suspended_blues.contains(blue) {
                suspended_cuts += subsidy - rd_cut;
            }
        }
        if rd_total == 0 {
            return Some(0);
        }
        // The R&D output is followed by the miner-cut burn, if any, then by the mints.
        let outputs = &coinbase.outputs[..coinbase.outputs.len().checked_sub(reward_mints.len())?];
        let is_rd = |o: &TransactionOutput| o.script_public_key == self.rd_allocation_script_public_key && o.value == rd_total;
        let burned = match outputs {
            [.., rd] if is_rd(rd) => 0,
            [.., rd, burn] if is_rd(rd) && burn.script_public_key == self.burn_script_public_key => burn.value,
            _ => return None,
        };
        burned.checked_sub(suspended_cuts)
    }

    pub fn serialize_coinbase_payload<T: AsRef<[u8]>>(&self, data: &CoinbaseData<T>) -> CoinbaseResult<Vec<u8>> {
        let script_pub_key_len = data.miner_data.script_public_key.script().len();
        if script_pub_key_len > self.coinbase_payload_script_public_key_max_len as usize {
            return Err(CoinbaseError::PayloadScriptPublicKeyLenAboveMax(
                script_pub_key_len,
                self.coinbase_payload_script_public_key_max_len,
            ));
        }
        let payload: Vec<u8> = data.blue_score.to_le_bytes().iter().copied()                    // Blue score                   (u64)
            .chain(data.subsidy.to_le_bytes().iter().copied())                                  // Subsidy                      (u64)
            .chain(data.miner_data.script_public_key.version().to_le_bytes().iter().copied())   // Script public key version    (u16)
            .chain((script_pub_key_len as u8).to_le_bytes().iter().copied())                    // Script public key length     (u8)
            .chain(data.miner_data.script_public_key.script().iter().copied())                  // Script public key
            .chain(data.miner_data.extra_data.as_ref().iter().copied())                         // Extra data
            .collect();

        Ok(payload)
    }

    pub fn modify_coinbase_payload<T: AsRef<[u8]>>(&self, mut payload: Vec<u8>, miner_data: &MinerData<T>) -> CoinbaseResult<Vec<u8>> {
        let script_pub_key_len = miner_data.script_public_key.script().len();
        if script_pub_key_len > self.coinbase_payload_script_public_key_max_len as usize {
            return Err(CoinbaseError::PayloadScriptPublicKeyLenAboveMax(
                script_pub_key_len,
                self.coinbase_payload_script_public_key_max_len,
            ));
        }

        // Keep only blue score and subsidy. Note that truncate does not modify capacity, so
        // the usual case where the payloads are the same size will not trigger a reallocation
        payload.truncate(LENGTH_OF_BLUE_SCORE + LENGTH_OF_SUBSIDY);
        payload.extend(
            miner_data.script_public_key.version().to_le_bytes().iter().copied() // Script public key version (u16)
                .chain((script_pub_key_len as u8).to_le_bytes().iter().copied()) // Script public key length  (u8)
                .chain(miner_data.script_public_key.script().iter().copied())    // Script public key
                .chain(miner_data.extra_data.as_ref().iter().copied()),          // Extra data
        );

        Ok(payload)
    }

    /// OPoI Phase 2 — verifies the coinbase inference tag against the fixed-point MLP.
    ///
    /// Parses the `extra_data` portion of `payload` looking for the pattern
    /// `/{nonce_hex16}/ai:v1:{tag_hex16}`, then checks that the claimed tag
    /// matches the output of the deterministic fixed-point model for that nonce.
    ///
    /// The fixed-point model (`model_fixed`) uses pure i32/i64 arithmetic and
    /// produces bit-exact results on every CPU — eliminating the floating-point
    /// non-determinism that blocked Phase 1 value verification.
    ///
    /// Active from genesis (chain relaunch — no fork activation needed).
    pub fn validate_opoi_tag(&self, payload: &[u8]) -> CoinbaseResult<()> {
        match keryx_inference::parse_opoi(payload) {
            Some((nonce, claimed_tag)) => {
                if keryx_inference::verify_tag_fixed(nonce, &claimed_tag) {
                    Ok(())
                } else {
                    Err(CoinbaseError::OPoiTagInvalid(nonce, claimed_tag))
                }
            }
            None => Err(CoinbaseError::OPoiTagMissing),
        }
    }

    /// Parses the miner's escrow public key from coinbase `extra_data` and returns a
    /// CSV-timelocked script for the escrow output.
    ///
    /// Looks for `/escrow:` followed by exactly 64 hex chars (32-byte Schnorr pubkey).
    /// Returns `None` if the marker is absent or the key is malformed — treated as a
    /// standard miner whose escrow cut is sent to the burn address instead.
    /// The CSV lock is gated by the rewarding block's own daa score: the service-bond lock
    /// (~22 h) at/after `pom_v3_activation`, the legacy challenge window (~1 h) before.
    pub fn parse_escrow_from_extra_data(&self, extra_data: &[u8], daa_score: u64) -> Option<ScriptPublicKey> {
        let pubkey_bytes = parse_escrow_pubkey_from_extra_data(extra_data)?;
        let csv_blocks = if self.pom_v3_activation.is_active(daa_score) {
            SERVICE_BOND_CSV_WINDOW_BLOCKS
        } else {
            CHALLENGE_WINDOW_BLOCKS
        };
        build_escrow_script(&pubkey_bytes, csv_blocks)
    }

    pub fn deserialize_coinbase_payload<'a>(&self, payload: &'a [u8]) -> CoinbaseResult<CoinbaseData<&'a [u8]>> {
        if payload.len() < MIN_PAYLOAD_LENGTH {
            return Err(CoinbaseError::PayloadLenBelowMin(payload.len(), MIN_PAYLOAD_LENGTH));
        }

        if payload.len() > self.max_coinbase_payload_len {
            return Err(CoinbaseError::PayloadLenAboveMax(payload.len(), self.max_coinbase_payload_len));
        }

        let mut parser = PayloadParser::new(payload);

        let blue_score = u64::from_le_bytes(parser.take(LENGTH_OF_BLUE_SCORE).try_into().unwrap());
        let subsidy = u64::from_le_bytes(parser.take(LENGTH_OF_SUBSIDY).try_into().unwrap());
        let script_pub_key_version = u16::from_le_bytes(parser.take(LENGTH_OF_SCRIPT_PUB_KEY_VERSION).try_into().unwrap());
        let script_pub_key_len = u8::from_le_bytes(parser.take(LENGTH_OF_SCRIPT_PUB_KEY_LENGTH).try_into().unwrap());

        if script_pub_key_len > self.coinbase_payload_script_public_key_max_len {
            return Err(CoinbaseError::PayloadScriptPublicKeyLenAboveMax(
                script_pub_key_len as usize,
                self.coinbase_payload_script_public_key_max_len,
            ));
        }

        if parser.remaining.len() < script_pub_key_len as usize {
            return Err(CoinbaseError::PayloadCantContainScriptPublicKey(
                payload.len(),
                MIN_PAYLOAD_LENGTH + script_pub_key_len as usize,
            ));
        }

        let script_public_key =
            ScriptPublicKey::new(script_pub_key_version, ScriptVec::from_slice(parser.take(script_pub_key_len as usize)));
        let extra_data = parser.remaining;

        Ok(CoinbaseData { blue_score, subsidy, miner_data: MinerData { script_public_key, extra_data } })
    }

    /// Returns the per-block subsidy at the given DAA score.
    ///
    /// Three-phase emission layout:
    /// 1. `daa_score < emission_start_daa_score` → flat `pre_emission_base_subsidy`
    /// 2. Month index within `emission_schedule` → 4-year-halving reward (~129 years)
    /// 3. Past the schedule                      → `tail_emission_per_block`
    pub fn calc_block_subsidy(&self, daa_score: u64) -> u64 {
        if daa_score < self.emission_start_daa_score {
            return self.pre_emission_base_subsidy;
        }
        let month = self.emission_month(daa_score);
        if month < self.emission_schedule.len() {
            self.emission_schedule[month]
        } else {
            self.tail_emission_per_block
        }
    }

    /// Base (un-scaled) miner cut of a single block subsidy at `daa_score`: the block subsidy minus
    /// the R&D and escrow allocations, BEFORE any tier/ratio-reward scaling. This is the exogenous
    /// "mining output" of one selected-chain block, used by the ratio-reward windowed-production
    /// index (see `ratio_bps_by_block`) — deliberately the base cut, not the paid (post-scaling)
    /// amount, so production stays independent of the reward policy it feeds. Mirrors the per-blue
    /// split in `expected_coinbase_transaction` (`miner_subsidy = subsidy − rd_cut − escrow_cut`).
    pub fn base_miner_cut(&self, daa_score: u64) -> u64 {
        let subsidy = self.calc_block_subsidy(daa_score);
        let rd_cut = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
        let escrow_cut = subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
        subsidy - rd_cut - escrow_cut
    }

    /// Returns the number of elapsed calendar months since the emission phase started.
    ///
    /// Note: called only when `daa_score >= self.emission_start_daa_score`.
    fn emission_month(&self, daa_score: u64) -> usize {
        // DAA score difference divided by BPS gives elapsed seconds.
        let seconds_since_start = (daa_score - self.emission_start_daa_score) / self.bps;
        (seconds_since_start / SECONDS_PER_MONTH) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::MAINNET_PARAMS;
    use keryx_consensus_core::{
        config::params::Params,
        constants::SOMPI_PER_KASPA,
    };

    #[test]
    fn control_requests_are_paid_by_the_control_address() {
        let address = Address::try_from("keryx:qqwz0mul0k7ut9952fal88k7wn6tanyyqwv23vmgzt56wldk96wjg3f0rftz7").unwrap();
        assert_eq!(address.version, Version::PubKey);
        assert_eq!(address.payload.as_slice(), keryx_consensus_core::config::params::SERVICE_CONTROL_KEY);
    }

    #[test]
    fn coinbase_outputs_limit_by_era() {
        let k = MAINNET_PARAMS.ghostdag_k() as u64;
        assert_eq!(k, 124, "10 BPS ghostdag K");
        // Pre-H3: legacy upstream cap. Post-H3: builder structural max (3 per blue + 4 aggregates).
        assert_eq!(coinbase_outputs_limit(k, false, false), 126);
        assert_eq!(coinbase_outputs_limit(k, true, false), 379);
        // The H3 bound must cover the worst case the builder can emit: 3 outputs for each of the
        // K+1 mergeset blues plus the 4 aggregate outputs.
        assert_eq!(coinbase_outputs_limit(k, true, false), 3 * (k + 1) + 4);
        assert_eq!(coinbase_outputs_limit(k, true, true), 3 * (k + 1) + 4 + 64);
    }

    fn create_manager(params: &Params) -> CoinbaseManager {
        CoinbaseManager::new(
            params.coinbase_payload_script_public_key_max_len,
            params.max_coinbase_payload_len,
            params.deflationary_phase_daa_score,
            params.pre_deflationary_phase_base_subsidy,
            params.bps_history().after(),
            params.pom_v3_activation,
            params.toccata_activation,
            params.h19_activation,
            params.ignition_activation,
        )
    }

    /// The escrow CSV lock is era-gated on the rewarding block's daa score: legacy challenge
    /// window before `pom_v3_activation`, service-bond lock at/after. Both eras must classify as
    /// the same structural CsvPubKey (spend paths and escrow detection are value-agnostic).
    #[test]
    fn escrow_csv_lock_is_era_gated() {
        use keryx_consensus_core::config::params::ForkActivation;
        use keryx_txscript::script_class::ScriptClass;

        let mut params = MAINNET_PARAMS;
        params.pom_v3_activation = ForkActivation::new(1_000);
        let manager = create_manager(&params);
        let extra = format!("/miner/escrow:{}", "11".repeat(32)).into_bytes();

        let legacy = manager.parse_escrow_from_extra_data(&extra, 999).unwrap();
        let bonded = manager.parse_escrow_from_extra_data(&extra, 1_000).unwrap();
        assert_ne!(legacy.script(), bonded.script(), "the CSV lock must change at the gate");
        assert!(ScriptClass::is_csv_pay_to_pubkey(legacy.script()));
        assert!(ScriptClass::is_csv_pay_to_pubkey(bonded.script()));

        let expected_legacy = build_escrow_script(&[0x11u8; 32], CHALLENGE_WINDOW_BLOCKS).unwrap();
        let expected_bonded = build_escrow_script(&[0x11u8; 32], SERVICE_BOND_CSV_WINDOW_BLOCKS).unwrap();
        assert_eq!(legacy, expected_legacy);
        assert_eq!(bonded, expected_bonded);
    }

    #[test]
    fn base_miner_cut_is_subsidy_minus_rd_and_escrow() {
        let cbm = create_manager(&MAINNET_PARAMS);
        // Across the emission phases (flat pre-emission, scheduled, tail), the base miner cut is the
        // block subsidy minus the R&D and escrow allocations, BEFORE any tier/ratio scaling.
        for daa in [0u64, 1, 1_000_000, 100_000_000, 10_000_000_000] {
            let s = cbm.calc_block_subsidy(daa);
            let expected = s - s * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR - s * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
            assert_eq!(cbm.base_miner_cut(daa), expected, "daa={daa}");
            assert!(cbm.base_miner_cut(daa) <= s, "base cut never exceeds the subsidy");
        }
    }

    // ── tier-reward ───────────────────────────────────────────────────────────

    use keryx_consensus_core::blockhash::BlockHashes;
    use keryx_consensus_core::config::params::{RATIO_REWARD_BPS, RATIO_REWARD_BPS_DIVISOR, RATIO_REWARD_BPS_V3, TIER_REWARD_BPS};
    use keryx_consensus_core::{HashKTypeMap, HashMapCustomHasher};
    use keryx_hashes::Hash;

    /// Builds a `GhostdagData` whose mergeset blues are exactly `blues` (no reds), enough to
    /// drive `expected_coinbase_transaction`.
    fn ghostdag_with_blues(blues: Vec<Hash>) -> GhostdagData {
        let selected_parent = blues[0];
        GhostdagData::new(
            0,
            Default::default(),
            selected_parent,
            BlockHashes::new(blues),
            BlockHashes::new(vec![]),
            HashKTypeMap::new(BlockHashMap::new()),
        )
    }

    /// Two blue blocks with equal subsidy but different proven tiers: the floor tier (0, −18 %)
    /// and the top tier (3, 0 %). Only the *miner cut* is scaled, the shortfall is burned, and
    /// the total block reward, the escrow cuts and the R&D cut are untouched.
    #[test]
    fn tier_reserve_feeds_and_pays_the_datacenter_tiers() {
        use keryx_consensus_core::config::params::{TIER_RESERVE_CAP_SOMPI, TIER_REWARD_BPS_H18};
        let cbm = create_manager(&MAINNET_PARAMS);
        let subsidy = 1_000_000_000u64;
        let cut = CoinbaseManager::miner_cut(subsidy);
        let (small, mid, big): (Hash, Hash, Hash) = (1.into(), 2.into(), 3.into());
        let spk = |b: u8| ScriptPublicKey::from_vec(0, vec![b]);
        let mut mergeset_rewards = BlockHashMap::new();
        for (h, b) in [(small, 0xa0), (mid, 0xb0), (big, 0xc0)] {
            mergeset_rewards.insert(h, BlockRewardData::new_with_escrow(subsidy, 0, spk(b), Some(spk(b + 1))));
        }
        let ghostdag = ghostdag_with_blues(vec![small, mid, big]);
        let none = BlockHashSet::new();
        let mut tier_bps = BlockHashMap::new();
        tier_bps.insert(small, TIER_REWARD_BPS_H18[0]);
        tier_bps.insert(mid, TIER_REWARD_BPS_DIVISOR);
        let top = TIER_REWARD_BPS_H18[TIER_REWARD_BPS_H18.len() - 1];
        tier_bps.insert(big, top);
        let coinbase = |reserve: u64, ratio: &BlockHashMap<u64>, suspended: &BlockHashSet| {
            cbm.expected_coinbase_transaction(
                0,
                MinerData::new(spk(0xee), vec![]),
                &ghostdag,
                &mergeset_rewards,
                &none,
                &tier_bps,
                ratio,
                Some(TierReserve { reserve, ask_average: 0 }),
                suspended,
                &[],
            )
            .unwrap()
        };
        let paid = |t: &CoinbaseTransactionTemplate, b: u8| {
            t.tx.outputs.iter().filter(|o| o.script_public_key == spk(b)).map(|o| o.value).sum::<u64>()
        };
        let burned = |t: &CoinbaseTransactionTemplate| {
            t.tx.outputs.iter().filter(|o| o.script_public_key == cbm.burn_script_public_key).map(|o| o.value).sum::<u64>()
        };
        let wanted = cut * (top - TIER_REWARD_BPS_DIVISOR) / TIER_REWARD_BPS_DIVISOR;
        let inflow = cut - cut * TIER_REWARD_BPS_H18[0] / TIER_REWARD_BPS_DIVISOR;

        // A full reserve pays the whole bonus; the small blue's shortfall is kept, nothing burned.
        let full = coinbase(10 * wanted, &BlockHashMap::new(), &none);
        assert_eq!(paid(&full, 0xa0), cut - inflow);
        assert_eq!(paid(&full, 0xb0), cut);
        assert_eq!(paid(&full, 0xc0), cut + wanted);
        assert_eq!(burned(&full), 0);
        assert_eq!(full.tier_reserve_after.map(|r| r.reserve), Some(10 * wanted + inflow - wanted));

        // An empty reserve pays only what this block's own small blues fed into it.
        let empty = coinbase(0, &BlockHashMap::new(), &none);
        assert_eq!(paid(&empty, 0xc0), cut + inflow);
        assert_eq!(empty.tier_reserve_after.map(|r| r.reserve), Some(0));

        // At the ceiling the bonus still draws, and the reserve ends below it.
        let capped = coinbase(TIER_RESERVE_CAP_SOMPI, &BlockHashMap::new(), &none);
        assert_eq!(paid(&capped, 0xc0), cut + wanted);
        assert_eq!(capped.tier_reserve_after.map(|r| r.reserve), Some(TIER_RESERVE_CAP_SOMPI + inflow - wanted));
        assert_eq!(burned(&capped), 0);

        // The holder ratio scales the draw too: the base part it withholds burns, the bonus part it
        // withholds stays in the reserve for the next drawers.
        let mut half = BlockHashMap::new();
        half.insert(big, RATIO_REWARD_BPS_DIVISOR / 2);
        let ratio = coinbase(10 * wanted, &half, &none);
        assert_eq!(paid(&ratio, 0xc0), cut / 2 + wanted / 2);
        assert_eq!(burned(&ratio), cut - cut / 2);
        assert_eq!(ratio.tier_reserve_after.map(|r| r.reserve), Some(10 * wanted + inflow - wanted / 2));

        // A suspended producer neither feeds nor draws.
        let mut sus_set = BlockHashSet::new();
        sus_set.insert(small);
        sus_set.insert(big);
        let sus = coinbase(10 * wanted, &BlockHashMap::new(), &sus_set);
        assert_eq!(paid(&sus, 0xa0) + paid(&sus, 0xc0), 0);
        assert_eq!(sus.tier_reserve_after.map(|r| r.reserve), Some(10 * wanted));

        // Supply: reserve change + every output = the mergeset subsidies.
        for (t, before) in
            [(&full, 10 * wanted), (&empty, 0), (&capped, TIER_RESERVE_CAP_SOMPI), (&ratio, 10 * wanted), (&sus, 10 * wanted)]
        {
            let out: u64 = t.tx.outputs.iter().map(|o| o.value).sum();
            let after = t.tier_reserve_after.unwrap().reserve;
            assert_eq!(out as i128 + after as i128 - before as i128, 3 * subsidy as i128);
            // Reading the reserve off the coinbase gives the rule's own value, inside the trusted bounds.
            assert_eq!(cbm.tier_reserve_implied(before, &t.tx, &ghostdag, &mergeset_rewards, &none, &[]), Some(after));
            let suspended = if std::ptr::eq(t, &sus) { sus_set.clone() } else { none.clone() };
            let rewarded = cbm.tier_reserve_entries(&ghostdag, &mergeset_rewards, &none, &tier_bps, &suspended);
            let bounds = tier_reserve_bounds(&TIER_RESERVE_RULE_H18, TierReserve { reserve: before, ask_average: 0 }, &rewarded, RATIO_REWARD_BPS_V3[0]);
            assert!((bounds.min..=bounds.max).contains(&after));
        }
        // Full holder ratio is the lowest the reserve can end.
        let rewarded = cbm.tier_reserve_entries(&ghostdag, &mergeset_rewards, &none, &tier_bps, &none);
        assert_eq!(
            tier_reserve_bounds(&TIER_RESERVE_RULE_H18, TierReserve { reserve: 10 * wanted, ask_average: 0 }, &rewarded, RATIO_REWARD_BPS_V3[0]).min,
            full.tier_reserve_after.unwrap().reserve
        );
        // A coinbase paying out more than it had to distribute implies no reserve.
        let mut inflated = full.tx.clone();
        inflated.outputs[0].value += 10 * wanted + inflow;
        assert_eq!(cbm.tier_reserve_implied(10 * wanted, &inflated, &ghostdag, &mergeset_rewards, &none, &[]), None);
    }

    #[test]
    fn tier_reserve_fill_is_fixed_by_the_parent() {
        let (a, b, c): (Hash, Hash, Hash) = (1.into(), 2.into(), 3.into());
        let cut = 1_000u64;
        let at = |reserve: u64, ask_average: u64| TierReserve { reserve, ask_average };
        let full = BlockHashMap::new();
        let two = [(a, cut, 20_000), (b, cut, 20_000)];
        // Enough for everyone: each drawer gets its whole ask.
        let rich = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(5_000, 0), &two, &full);
        assert_eq!((rich.draws.get(&a), rich.draws.get(&b), rich.after.reserve), (Some(&1_000), Some(&1_000), 3_000));
        // Below the horizon every ask gets the same fill, whatever it is merged with.
        let avg = 10;
        let budget = TIER_RESERVE_HORIZON_BLOCKS * avg;
        let together = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(budget / 6, avg), &two, &full);
        let alone = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(budget / 6, avg), &[(c, cut, 20_000)], &full);
        assert_eq!(together.draws.get(&a), Some(&166));
        assert_eq!(together.draws.get(&b), Some(&166));
        assert_eq!(alone.draws.get(&c), Some(&166));
        // Draws above what the block can pay are shared pro rata, the remainder stays.
        let short = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(1_500, 0), &two, &full);
        assert_eq!((short.draws.get(&a), short.draws.get(&b), short.after.reserve), (Some(&750), Some(&750), 0));
        let swapped = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(1_500, 0), &[(b, cut, 20_000), (a, cut, 20_000)], &full);
        assert_eq!(swapped.draws, short.draws);
        let odd = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(1_001, 0), &two, &full);
        assert_eq!((odd.draws.get(&a), odd.draws.get(&b), odd.after.reserve), (Some(&500), Some(&500), 1));
        // A low holder ratio asks less; what it leaves stays in the reserve.
        let mut half = BlockHashMap::new();
        half.insert(a, RATIO_REWARD_BPS_DIVISOR / 2);
        let weighted = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(600, 0), &two, &half);
        assert_eq!((weighted.draws.get(&a), weighted.draws.get(&b)), (Some(&200), Some(&400)));
        let rich_half = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(5_000, 0), &two, &half);
        assert_eq!((rich_half.draws.get(&a), rich_half.after.reserve), (Some(&500), 3_500));
        // Trusted bounds hold for any ratio, rounding included.
        for (before, ratios) in [(at(1_001, 0), &full), (at(600, 0), &half), (at(budget / 6, avg), &half), (at(5_000, 0), &half)] {
            let bounds = tier_reserve_bounds(&TIER_RESERVE_RULE_H18, before, &two, RATIO_REWARD_BPS_V3[0]);
            let fold = fold_tier_reserve(&TIER_RESERVE_RULE_H18, before, &two, ratios);
            assert!((bounds.min..=bounds.max).contains(&fold.after.reserve));
            assert_eq!(bounds.ask_average, fold.after.ask_average);
        }
        // A small blue of the same block feeds the drawers.
        let fed = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(0, 0), &[(a, cut, 6_000), (b, cut, 20_000)], &full);
        assert_eq!((fed.draws.get(&b), fed.after.reserve), (Some(&400), 0));
        // Inflow above the ceiling is burned, not kept.
        let cap = keryx_consensus_core::config::params::TIER_RESERVE_CAP_SOMPI;
        let over = fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(cap, 0), &[(a, cut, 6_000)], &full);
        assert_eq!((over.after.reserve, over.overflow), (cap, 400));
        // The average follows the excess of every chain block, drawn or not.
        let n = TIER_RESERVE_AVERAGE_BLOCKS;
        assert_eq!(fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(0, 0), &[(a, n * 1_000, 20_000)], &full).after.ask_average, 1_000);
        assert_eq!(fold_tier_reserve(&TIER_RESERVE_RULE_H18, at(0, n), &[(a, cut, 6_000)], &full).after.ask_average, n - 1);
    }

    #[test]
    fn ignition_reserve_keeps_the_ratio_shortfall() {
        use keryx_consensus_core::config::params::{TIER_RESERVE_CAP_SOMPI, TIER_REWARD_BPS_H19};
        let rule = &TIER_RESERVE_RULE_IGNITION;
        let (a, b, c): (Hash, Hash, Hash) = (1.into(), 2.into(), 3.into());
        let cut = 1_000_000u64;
        let at = |reserve: u64, ask_average: u64| TierReserve { reserve, ask_average };
        let entries = [(a, cut, TIER_REWARD_BPS_H19[5]), (b, cut, TIER_REWARD_BPS_H19[8]), (c, cut, TIER_REWARD_BPS_H19[0])];
        let low: BlockHashMap<u64> = [(a, 500), (b, 5_000), (c, 500)].into_iter().collect();
        let (first, last) = (cut, 11 * cut);

        // What a holder ratio withholds from the earned cut is kept, once.
        let before = at(TIER_RESERVE_CAP_SOMPI, 0);
        let fold = fold_tier_reserve(rule, before, &entries, &low);
        let earned = cut / 4;
        let inflow = (cut - earned) + (cut - cut / 20) + cut / 2 + (earned - earned / 20);
        assert_eq!([a, b].map(|h| fold.draws[&h]), [first / 20, last / 2]);
        assert_eq!(fold.after.reserve, before.reserve + inflow - first / 20 - last / 2);

        // Below the horizon every tier gets the same fill.
        let average = 100_000_000_000u64;
        let budget = TIER_RESERVE_HORIZON_BLOCKS * average;
        for (reserve, part) in [(budget, 1), (budget / 2, 2), (budget / 4, 4)] {
            let fold = fold_tier_reserve(rule, at(reserve, average), &entries, &BlockHashMap::new());
            assert_eq!([a, b].map(|h| fold.draws[&h]), [first / part, last / part]);
        }

        // Nothing is burned, however large the reserve.
        for reserve in [TIER_RESERVE_CAP_SOMPI, 100_000_000_000_000_000] {
            let over = fold_tier_reserve(rule, at(reserve, 0), &entries[2..], &low);
            assert_eq!((over.after.reserve, over.overflow), (reserve + cut - earned / 20, 0));
        }
    }

    #[test]
    fn reserve_bounds_hold_for_every_ratio() {
        use keryx_consensus_core::config::params::TIER_REWARD_BPS_H19;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for round in 0..20_000 {
            let rule = [&TIER_RESERVE_RULE_H18, &TIER_RESERVE_RULE_IGNITION][round % 2];
            let entries: Vec<(Hash, u64, u64)> =
                (0..1 + next(12)).map(|i| ((i + 1).into(), 1 + next(400_000_000), TIER_REWARD_BPS_H19[next(9) as usize])).collect();
            let uniform = next(3);
            let ratios: BlockHashMap<u64> = entries
                .iter()
                .map(|(h, _, _)| {
                    let step = if uniform == 0 { 0 } else if uniform == 1 { 12 } else { next(13) as usize };
                    (*h, RATIO_REWARD_BPS_V3[step])
                })
                .collect();
            let top = rule.cap.unwrap_or(100_000_000_000_000_000);
            let scale = [1, 1_000_000_000, 2_000_000_000_000, top][next(4) as usize];
            let near_cap = next(4) == 0;
            let reserve = if near_cap { top - next(1_000_000_000) } else { next(scale + 1) };
            let before = TierReserve { reserve, ask_average: next(3_000_000_000) * next(2) };
            let fold = fold_tier_reserve(rule, before, &entries, &ratios);
            let bounds = tier_reserve_bounds(rule, before, &entries, RATIO_REWARD_BPS_V3[0]);
            assert!((bounds.min..=bounds.max).contains(&fold.after.reserve), "{rule:?} {before:?} {entries:?} {ratios:?} {bounds:?} {fold:?}");
            assert_eq!(bounds.ask_average, fold.after.ask_average);
            assert!(fold.overflow == 0 || Some(fold.after.reserve) == rule.cap);
            // What the block earns either pays, stays in the reserve or burns.
            let paid: u64 = entries
                .iter()
                .map(|(h, cut, bps)| ratio_paid(tier_earned(*cut, *bps), ratios[h]) + fold.draws.get(h).copied().unwrap_or(0))
                .sum();
            let ratio_burn: u64 = if rule.keeps_ratio_shortfall {
                0
            } else {
                entries.iter().map(|(h, cut, bps)| tier_earned(*cut, *bps) - ratio_paid(tier_earned(*cut, *bps), ratios[h])).sum()
            };
            let cuts: u64 = entries.iter().map(|(_, cut, _)| cut).sum();
            assert_eq!(before.reserve + cuts, fold.after.reserve + fold.overflow + paid + ratio_burn);
        }
    }

    #[test]
    fn ignition_coinbase_burns_only_suspended_cuts() {
        use keryx_consensus_core::config::params::TIER_RESERVE_CAP_SOMPI;
        let mut params = MAINNET_PARAMS;
        params.h19_activation = ForkActivation::always();
        params.ignition_activation = ForkActivation::new(1_000);
        let cbm = create_manager(&params);
        let subsidy = 1_000_000_000u64;
        let (small, big, bad): (Hash, Hash, Hash) = (1.into(), 2.into(), 3.into());
        let spk = |b: u8| ScriptPublicKey::from_vec(0, vec![b]);
        let mut rewards = BlockHashMap::new();
        for (h, b) in [(small, 0xa0), (big, 0xb0), (bad, 0xc0)] {
            rewards.insert(h, BlockRewardData::new_with_escrow(subsidy, 9, spk(b), Some(spk(b + 1))));
        }
        let ghostdag = ghostdag_with_blues(vec![small, big, bad]);
        let none = BlockHashSet::new();
        let one: BlockHashSet = [bad].into_iter().collect();
        let tiers: BlockHashMap<u64> = [(small, 2_500), (big, 120_000), (bad, 9_500)].into_iter().collect();
        let ratios: BlockHashMap<u64> = [(small, 500), (big, 10_000), (bad, 2_000)].into_iter().collect();
        let mints = [(spk(0xd0), 77u64)];
        let cap = TIER_RESERVE_CAP_SOMPI;
        for suspended in [&none, &one] {
            for reserve in [0, cap / 2, cap, 1_000 * cap] {
                let before = TierReserve { reserve, ask_average: 0 };
                let build = |daa: u64, big_ratio: u64| {
                    let mut ratios = ratios.clone();
                    ratios.insert(big, big_ratio);
                    let miner = MinerData::new(spk(0xee), vec![]);
                    cbm.expected_coinbase_transaction(daa, miner, &ghostdag, &rewards, &none, &tiers, &ratios, Some(before), suspended, &mints)
                        .unwrap()
                };
                let overflow = |tx: &Transaction| cbm.tier_reserve_overflow(tx, &ghostdag, &rewards, &none, suspended, &mints);
                for big_ratio in [500, 10_000] {
                    let new = build(1_000, big_ratio);
                    let after = new.tier_reserve_after.unwrap().reserve;
                    let total: u64 = new.tx.outputs.iter().map(|o| o.value).sum();
                    assert_eq!(total as i128 + after as i128 - reserve as i128, (3 * (subsidy + 9) + 77) as i128);
                    assert_eq!(cbm.tier_reserve_implied(reserve, &new.tx, &ghostdag, &rewards, &none, &mints), Some(after));
                    assert_eq!(overflow(&new.tx), Some(0));
                    assert!(new.tx.outputs.iter().all(|o| o.value > 0));
                }
                // The previous rule burns the ratio shortfall: told apart.
                if reserve <= cap {
                    let old = build(999, 10_000);
                    assert!(overflow(&old.tx).unwrap() > 0);
                    assert!(old.tier_reserve_after.unwrap().reserve <= cap);
                }
            }
        }
        // A coinbase without its R&D output carries no readable burn.
        let mut cut_short = cbm
            .expected_coinbase_transaction(1_000, MinerData::new(spk(0xee), vec![]), &ghostdag, &rewards, &none, &tiers, &ratios, Some(TierReserve::default()), &none, &[])
            .unwrap()
            .tx;
        assert_eq!(cbm.tier_reserve_overflow(&cut_short, &ghostdag, &rewards, &none, &none, &[]), Some(0));
        cut_short.outputs.pop();
        assert_eq!(cbm.tier_reserve_overflow(&cut_short, &ghostdag, &rewards, &none, &none, &[]), None);
    }

    #[test]
    fn tier_reward_scales_only_miner_cut() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let subsidy = 1_000_000_000u64;

        let (h_a, h_b): (Hash, Hash) = (1.into(), 2.into());
        let spk_a = ScriptPublicKey::from_vec(0, vec![0xaa]);
        let spk_b = ScriptPublicKey::from_vec(0, vec![0xbb]);
        let escrow_a = ScriptPublicKey::from_vec(0, vec![0xa1]);
        let escrow_b = ScriptPublicKey::from_vec(0, vec![0xb1]);

        let mut mergeset_rewards = BlockHashMap::new();
        mergeset_rewards.insert(h_a, BlockRewardData::new_with_escrow(subsidy, 0, spk_a.clone(), Some(escrow_a.clone())));
        mergeset_rewards.insert(h_b, BlockRewardData::new_with_escrow(subsidy, 0, spk_b.clone(), Some(escrow_b.clone())));

        let ghostdag = ghostdag_with_blues(vec![h_a, h_b]);
        let non_daa = BlockHashSet::new();
        let miner_data = MinerData::new(ScriptPublicKey::from_vec(0, vec![0xcc]), vec![]);

        // A = floor tier (−18 %), B = top tier (full).
        let mut tier_bps = BlockHashMap::new();
        tier_bps.insert(h_a, TIER_REWARD_BPS[0]);
        tier_bps.insert(h_b, TIER_REWARD_BPS[3]);
        // Ratio-reward inactive here → empty map (no compounding), isolates the tier behaviour.
        let ratio_bps = BlockHashMap::new();

        let tx = cbm
            .expected_coinbase_transaction(0, miner_data, &ghostdag, &mergeset_rewards, &non_daa, &tier_bps, &ratio_bps, None, &BlockHashSet::new(), &[])
            .unwrap()
            .tx;

        let rd = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
        let escrow = subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
        let full_miner = subsidy - rd - escrow;
        let miner_a = full_miner * TIER_REWARD_BPS[0] / TIER_REWARD_BPS_DIVISOR; // −18 %
        let miner_b = full_miner; // top tier, full

        let value_of = |spk: &ScriptPublicKey| tx.outputs.iter().find(|o| &o.script_public_key == spk).map(|o| o.value);

        // Miner cut scaled by tier.
        assert_eq!(value_of(&spk_a), Some(miner_a), "floor-tier miner cut must be −18 %");
        assert_eq!(value_of(&spk_b), Some(miner_b), "top-tier miner cut must be full");
        assert!(miner_a < miner_b, "serving a heavier model must pay the miner strictly more");

        // Escrow cuts untouched by the tier penalty.
        assert_eq!(value_of(&escrow_a), Some(escrow), "escrow cut must keep its full base");
        assert_eq!(value_of(&escrow_b), Some(escrow), "escrow cut must keep its full base");

        // Total block reward unchanged — the delta is burned, not removed.
        let total: u64 = tx.outputs.iter().map(|o| o.value).sum();
        assert_eq!(total, 2 * subsidy, "tier penalty must not change the total block reward");
    }

    /// A suspended producer earns nothing: his entire miner cut is burned, while the escrow and
    /// R&D cuts keep their full base and the total block reward is unchanged.
    #[test]
    fn suspended_producer_miner_cut_burned() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let subsidy = 1_000_000_000u64;

        let (h_a, h_b): (Hash, Hash) = (1.into(), 2.into());
        let spk_a = ScriptPublicKey::from_vec(0, vec![0xaa]);
        let spk_b = ScriptPublicKey::from_vec(0, vec![0xbb]);
        let escrow_a = ScriptPublicKey::from_vec(0, vec![0xa1]);
        let escrow_b = ScriptPublicKey::from_vec(0, vec![0xb1]);

        let mut mergeset_rewards = BlockHashMap::new();
        mergeset_rewards.insert(h_a, BlockRewardData::new_with_escrow(subsidy, 0, spk_a.clone(), Some(escrow_a.clone())));
        mergeset_rewards.insert(h_b, BlockRewardData::new_with_escrow(subsidy, 0, spk_b.clone(), Some(escrow_b.clone())));

        let ghostdag = ghostdag_with_blues(vec![h_a, h_b]);
        let miner_data = MinerData::new(ScriptPublicKey::from_vec(0, vec![0xcc]), vec![]);

        // A is suspended; B is not.
        let mut suspended = BlockHashSet::new();
        suspended.insert(h_a);

        let tx = cbm
            .expected_coinbase_transaction(
                0,
                miner_data,
                &ghostdag,
                &mergeset_rewards,
                &BlockHashSet::new(),
                &BlockHashMap::new(),
                &BlockHashMap::new(),
                None,
                &suspended,
                &[],
            )
            .unwrap()
            .tx;

        let rd = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
        let escrow = subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
        let full_miner = subsidy - rd - escrow;
        let value_of = |spk: &ScriptPublicKey| tx.outputs.iter().find(|o| &o.script_public_key == spk).map(|o| o.value);

        // Suspended producer's miner cut is fully burned; the other is paid in full. The withheld
        // cut emits NO output at all — a zero-value one would make the coinbase invalid in
        // isolation, so every block merging a suspended producer's blue would be rejected.
        assert_eq!(value_of(&spk_a), None, "suspended producer must get no miner output");
        assert_eq!(value_of(&spk_b), Some(full_miner), "the un-suspended producer is paid in full");
        assert!(tx.outputs.iter().all(|o| o.value > 0), "a zero-value output makes the coinbase invalid in isolation");
        // Escrow cuts untouched for both.
        assert_eq!(value_of(&escrow_a), Some(escrow), "escrow cut keeps its full base even when suspended");
        assert_eq!(value_of(&escrow_b), Some(escrow));
        // Total block reward unchanged — the withheld cut is burned, not removed.
        let total: u64 = tx.outputs.iter().map(|o| o.value).sum();
        assert_eq!(total, 2 * subsidy, "suspension must not change the total block reward");
    }

    /// From H19 the escrow cut of a suspended producer is burned too: his blocks leave him no output,
    /// the other producers keep both cuts, and the total and the tier reserve do not move.
    #[test]
    fn suspended_producer_escrow_burned_from_h19() {
        let mut params = MAINNET_PARAMS;
        params.h19_activation = ForkActivation::new(1_000);
        let cbm = create_manager(&params);
        let subsidy = 1_000_000_000u64;
        let (h_a, h_b): (Hash, Hash) = (1.into(), 2.into());
        let [spk_a, spk_b, escrow_a, escrow_b] = [0xaa, 0xbb, 0xa1, 0xb1].map(|b| ScriptPublicKey::from_vec(0, vec![b]));
        let mut mergeset_rewards = BlockHashMap::new();
        mergeset_rewards.insert(h_a, BlockRewardData::new_with_escrow(subsidy, 7, spk_a.clone(), Some(escrow_a.clone())));
        mergeset_rewards.insert(h_b, BlockRewardData::new_with_escrow(subsidy, 0, spk_b.clone(), Some(escrow_b.clone())));
        let ghostdag = ghostdag_with_blues(vec![h_a, h_b]);
        let none = BlockHashSet::new();
        let suspended: BlockHashSet = [h_a].into_iter().collect();
        let escrow = subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
        let reserve = TierReserve::default();

        let coinbase = |daa: u64, suspended: &BlockHashSet, reserve: Option<TierReserve>| {
            let miner_data = MinerData::new(ScriptPublicKey::from_vec(0, vec![0xcc]), vec![]);
            cbm.expected_coinbase_transaction(
                daa,
                miner_data,
                &ghostdag,
                &mergeset_rewards,
                &none,
                &BlockHashMap::new(),
                &BlockHashMap::new(),
                reserve,
                suspended,
                &[],
            )
            .unwrap()
            .tx
        };
        let value_of = |tx: &Transaction, spk: &ScriptPublicKey| tx.outputs.iter().find(|o| &o.script_public_key == spk).map(|o| o.value);
        let total = |tx: &Transaction| tx.outputs.iter().map(|o| o.value).sum::<u64>();

        for with_reserve in [None, Some(reserve)] {
            let before = coinbase(999, &suspended, with_reserve);
            let after = coinbase(1_000, &suspended, with_reserve);
            let free = coinbase(1_000, &none, with_reserve);
            assert_eq!((value_of(&before, &spk_a), value_of(&before, &escrow_a)), (None, Some(escrow)));
            assert_eq!((value_of(&after, &spk_a), value_of(&after, &escrow_a)), (None, None));
            assert_eq!(value_of(&free, &escrow_a), Some(escrow));
            assert!(value_of(&after, &spk_b).is_some());
            assert_eq!(value_of(&after, &escrow_b), Some(escrow));
            assert_eq!([total(&before), total(&after), total(&free)], [2 * subsidy + 7; 3]);
            assert!(after.outputs.iter().all(|o| o.value > 0));
            let implied = cbm.tier_reserve_implied(reserve.reserve, &after, &ghostdag, &mergeset_rewards, &none, &[]);
            assert_eq!(implied, Some(reserve.reserve));
        }
    }

    /// Empty tier map (the pre-`pom_activation` state) is a no-op: the miner cut is paid in full,
    /// the total is unchanged, and no extra burn output is appended.
    #[test]
    fn tier_reward_empty_map_is_noop() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let subsidy = 1_000_000_000u64;

        let h_a: Hash = 1.into();
        let spk_a = ScriptPublicKey::from_vec(0, vec![0xaa]);
        let escrow_a = ScriptPublicKey::from_vec(0, vec![0xa1]);

        let mut mergeset_rewards = BlockHashMap::new();
        mergeset_rewards.insert(h_a, BlockRewardData::new_with_escrow(subsidy, 0, spk_a.clone(), Some(escrow_a.clone())));

        let ghostdag = ghostdag_with_blues(vec![h_a]);
        let non_daa = BlockHashSet::new();
        let miner_data = MinerData::new(ScriptPublicKey::from_vec(0, vec![0xcc]), vec![]);

        // No gate → empty maps.
        let tier_bps = BlockHashMap::new();
        let ratio_bps = BlockHashMap::new();

        let tx = cbm
            .expected_coinbase_transaction(0, miner_data, &ghostdag, &mergeset_rewards, &non_daa, &tier_bps, &ratio_bps, None, &BlockHashSet::new(), &[])
            .unwrap()
            .tx;

        let rd = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
        let escrow = subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
        let full_miner = subsidy - rd - escrow;

        let value_of = |spk: &ScriptPublicKey| tx.outputs.iter().find(|o| &o.script_public_key == spk).map(|o| o.value);
        assert_eq!(value_of(&spk_a), Some(full_miner), "no gate ⇒ full miner cut");
        // 1 miner + 1 escrow + 1 R&D, and NO tier-burn output appended.
        assert_eq!(tx.outputs.len(), 3, "no penalty ⇒ no extra burn output");
        let total: u64 = tx.outputs.iter().map(|o| o.value).sum();
        assert_eq!(total, subsidy, "total reward equals the single block subsidy");
    }

    /// Tier-reward and ratio-reward compound multiplicatively on the miner cut: a block at the
    /// floor tier (−18 %) AND the floor ratio bracket (40 %) keeps 0.82 × 0.40 = 0.328 of its cut,
    /// the combined shortfall is burned, and the total block reward is unchanged.
    #[test]
    fn tier_and_ratio_reward_compound() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let subsidy = 1_000_000_000u64;

        let h_a: Hash = 1.into();
        let spk_a = ScriptPublicKey::from_vec(0, vec![0xaa]);
        let escrow_a = ScriptPublicKey::from_vec(0, vec![0xa1]);

        let mut mergeset_rewards = BlockHashMap::new();
        mergeset_rewards.insert(h_a, BlockRewardData::new_with_escrow(subsidy, 0, spk_a.clone(), Some(escrow_a.clone())));

        let ghostdag = ghostdag_with_blues(vec![h_a]);
        let non_daa = BlockHashSet::new();
        let miner_data = MinerData::new(ScriptPublicKey::from_vec(0, vec![0xcc]), vec![]);

        let mut tier_bps = BlockHashMap::new();
        tier_bps.insert(h_a, TIER_REWARD_BPS[0]); // floor tier −18 %
        let mut ratio_bps = BlockHashMap::new();
        ratio_bps.insert(h_a, RATIO_REWARD_BPS[0]); // floor bracket 40 %

        let tx = cbm
            .expected_coinbase_transaction(0, miner_data, &ghostdag, &mergeset_rewards, &non_daa, &tier_bps, &ratio_bps, None, &BlockHashSet::new(), &[])
            .unwrap()
            .tx;

        let rd = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;
        let escrow = subsidy * ESCROW_RATE_BPS / ESCROW_RATE_BPS_DIVISOR;
        let full_miner = subsidy - rd - escrow;
        let tier_only = full_miner * TIER_REWARD_BPS[0] / TIER_REWARD_BPS_DIVISOR;
        // Same fixed division order as the coinbase manager.
        let expected_miner = tier_only * RATIO_REWARD_BPS[0] / RATIO_REWARD_BPS_DIVISOR;

        let value_of = |spk: &ScriptPublicKey| tx.outputs.iter().find(|o| &o.script_public_key == spk).map(|o| o.value);
        assert_eq!(value_of(&spk_a), Some(expected_miner), "miner cut must be tier × ratio compounded");
        assert!(expected_miner < tier_only, "ratio floor must cut further than tier alone");

        // Escrow untouched by either penalty.
        assert_eq!(value_of(&escrow_a), Some(escrow), "escrow cut must keep its full base");

        // Total unchanged — combined shortfall burned.
        let total: u64 = tx.outputs.iter().map(|o| o.value).sum();
        assert_eq!(total, subsidy, "compound penalty must not change the total block reward");
    }

    #[test]
    fn emission_schedule_sanity_test() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let bps = MAINNET_PARAMS.bps_history().after();

        let expected_month0 = KRX_GENESIS_REWARD_PER_SECOND.div_ceil(bps);
        assert_eq!(cbm.emission_schedule[0], expected_month0, "month-0 reward must match genesis constant");

        // 4-year halving: month 48 must be ~half of month 0 (off-by-one from div_ceil is ok)
        let month48 = cbm.emission_schedule[KRX_HALVING_PERIOD_MONTHS as usize];
        let expected_half = expected_month0 / 2;
        assert!(
            month48 == expected_half || month48 == expected_half + 1,
            "month-48 reward ({}) should be ~half of month-0 ({})",
            month48,
            expected_month0
        );

        // No zero-reward entries in the main schedule
        assert!(cbm.emission_schedule.iter().all(|&r| r > 0), "emission schedule must not contain zero entries");
        assert!(!cbm.emission_schedule.is_empty(), "emission schedule must be non-empty");

        println!(
            "Emission schedule: {} months ≈ {} years",
            cbm.emission_schedule.len(),
            cbm.emission_schedule.len() / 12
        );
        println!("Month-0 per-block reward: {} sompi = {} KRX", expected_month0, expected_month0 / SOMPI_PER_KASPA);
    }

    #[test]
    fn total_emission_approximately_10b_krx_test() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let bps = MAINNET_PARAMS.bps_history().after();

        // Main-phase emission: each schedule entry covers SECONDS_PER_MONTH × bps blocks
        let main_emission: u64 = cbm.emission_schedule.iter().map(|&r| r * SECONDS_PER_MONTH * bps).sum();
        let main_emission_krx = main_emission / SOMPI_PER_KASPA;

        println!("Main-phase emission: {} sompi = {} KRX", main_emission, main_emission_krx);

        // Target band: 9 – 11 B KRX
        assert!(main_emission_krx >= 9_000_000_000, "emission too low: {} KRX", main_emission_krx);
        assert!(main_emission_krx <= 11_000_000_000, "emission too high: {} KRX", main_emission_krx);
    }

    #[test]
    fn tail_emission_test() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let bps = MAINNET_PARAMS.bps_history().after();

        // Construct a DAA score well past the end of the main schedule
        let past_schedule_daa = MAINNET_PARAMS.deflationary_phase_daa_score
            + (cbm.emission_schedule.len() as u64 + 100) * SECONDS_PER_MONTH * bps;

        let subsidy = cbm.calc_block_subsidy(past_schedule_daa);
        let expected_tail = KRX_TAIL_EMISSION_PER_SECOND.div_ceil(bps);
        assert_eq!(subsidy, expected_tail, "tail emission must be active past schedule end");
        assert_eq!(subsidy, cbm.tail_emission_per_block);
    }

    #[test]
    fn halving_test() {
        let cbm = create_manager(&MAINNET_PARAMS);
        let bps = MAINNET_PARAMS.bps_history().after();
        let blocks_per_halving = KRX_HALVING_PERIOD_MONTHS as u64 * SECONDS_PER_MONTH * bps;

        let base = cbm.calc_block_subsidy(MAINNET_PARAMS.deflationary_phase_daa_score);
        let after_one = cbm.calc_block_subsidy(MAINNET_PARAMS.deflationary_phase_daa_score + blocks_per_halving);
        let after_two = cbm.calc_block_subsidy(MAINNET_PARAMS.deflationary_phase_daa_score + 2 * blocks_per_halving);

        // Each halving must cut the reward by ~half (rounding tolerates ±1)
        assert!(
            after_one == base / 2 || after_one == base / 2 + 1,
            "after 1 halving: {} (expected ≈ {})",
            after_one,
            base / 2
        );
        assert!(
            after_two == base / 4 || after_two == base / 4 + 1,
            "after 2 halvings: {} (expected ≈ {})",
            after_two,
            base / 4
        );
    }

    #[test]
    fn pre_emission_phase_test() {
        let cbm = create_manager(&MAINNET_PARAMS);

        // Keryx has no pre-emission bootstrapping phase: emission starts at genesis (daa_score = 0).
        assert_eq!(MAINNET_PARAMS.deflationary_phase_daa_score, 0,
            "Keryx emission must start at genesis — no pre-emission phase");

        // Genesis block (daa_score = 0) must immediately yield the first emission schedule entry.
        assert_eq!(cbm.calc_block_subsidy(0), cbm.emission_schedule[0],
            "genesis block reward must match emission schedule month 0");

        // Block 1 must also yield month-0 reward (same calendar month as genesis).
        assert_eq!(cbm.calc_block_subsidy(1), cbm.emission_schedule[0],
            "block 1 reward must still be in emission schedule month 0");
    }

    #[test]
    fn payload_serialization_test() {
        let cbm = create_manager(&MAINNET_PARAMS);

        let script_data = [33u8, 255];
        let extra_data = [2u8, 3];
        let data = CoinbaseData {
            blue_score: 56,
            subsidy: 1_590_000_000,
            miner_data: MinerData {
                script_public_key: ScriptPublicKey::new(0, ScriptVec::from_slice(&script_data)),
                extra_data: &extra_data as &[u8],
            },
        };

        let payload = cbm.serialize_coinbase_payload(&data).unwrap();
        let deserialized_data = cbm.deserialize_coinbase_payload(&payload).unwrap();

        assert_eq!(data, deserialized_data);
    }

    #[test]
    fn modify_payload_test() {
        let cbm = create_manager(&MAINNET_PARAMS);

        let script_data = [33u8, 255];
        let extra_data = [2u8, 3, 23, 98];
        let data = CoinbaseData {
            blue_score: 56345,
            subsidy: 1_590_000_000,
            miner_data: MinerData {
                script_public_key: ScriptPublicKey::new(0, ScriptVec::from_slice(&script_data)),
                extra_data: &extra_data,
            },
        };

        let data2 = CoinbaseData {
            blue_score: data.blue_score,
            subsidy: data.subsidy,
            miner_data: MinerData {
                script_public_key: ScriptPublicKey::new(0, ScriptVec::from_slice(&[33u8, 255, 33])),
                extra_data: &[2u8, 3, 23, 98, 34, 34] as &[u8],
            },
        };

        let mut payload = cbm.serialize_coinbase_payload(&data).unwrap();
        payload = cbm.modify_coinbase_payload(payload, &data2.miner_data).unwrap();
        let deserialized_data = cbm.deserialize_coinbase_payload(&payload).unwrap();

        assert_eq!(data2, deserialized_data);
    }

    #[test]
    fn expected_coinbase_transaction_selects_version_by_toccata_activation() {
        let cbm = CoinbaseManager::new(
            MAINNET_PARAMS.coinbase_payload_script_public_key_max_len,
            MAINNET_PARAMS.max_coinbase_payload_len,
            MAINNET_PARAMS.deflationary_phase_daa_score,
            MAINNET_PARAMS.pre_deflationary_phase_base_subsidy,
            MAINNET_PARAMS.bps_history().after(),
            ForkActivation::never(),
            ForkActivation::new(100),
            ForkActivation::never(),
            ForkActivation::never(),
        );
        let version = |daa_score| {
            cbm.expected_coinbase_transaction(
                daa_score,
                MinerData::new(ScriptPublicKey::from_vec(0, vec![1, 2, 3]), vec![4, 5, 6]),
                &GhostdagData::default(),
                &Default::default(),
                &Default::default(),
                &BlockHashMap::new(),
                &BlockHashMap::new(),
                None,
                &BlockHashSet::new(),
                &[],
            )
            .unwrap()
            .tx
            .version
        };
        assert_eq!(version(99), constants::TX_VERSION);
        assert_eq!(version(100), constants::TX_VERSION_TOCCATA);
    }

    /// A `GhostdagData` with one blue (selected parent) and one DAA-red block in the mergeset.
    fn ghostdag_with_red(blue: Hash, red: Hash) -> GhostdagData {
        GhostdagData::new(
            0,
            Default::default(),
            blue,
            BlockHashes::new(vec![blue]),
            BlockHashes::new(vec![red]),
            HashKTypeMap::new(BlockHashMap::new()),
        )
    }

    /// A merging block carrying one DAA-red: pre-H6 the red subsidy is paid to the merging miner
    /// (minus the R&D cut); post-H6 it is burned like the red fees. Total supply is conserved in
    /// both eras — this is a pure redistribution.
    #[test]
    fn red_subsidy_burned_post_h6() {
        let subsidy = 1_000_000_000u64;
        let red_fees = 7_000_000u64;
        let (blue, red): (Hash, Hash) = (1.into(), 2.into());
        let miner_spk = ScriptPublicKey::from_vec(0, vec![0xcc]);
        let burn_spk = super::burn_script_public_key();

        let build = |gate: ForkActivation| {
            let cbm = CoinbaseManager::new(
                MAINNET_PARAMS.coinbase_payload_script_public_key_max_len,
                MAINNET_PARAMS.max_coinbase_payload_len,
                MAINNET_PARAMS.deflationary_phase_daa_score,
                MAINNET_PARAMS.pre_deflationary_phase_base_subsidy,
                MAINNET_PARAMS.bps_history().after(),
                gate,
                ForkActivation::never(),
                ForkActivation::never(),
                ForkActivation::never(),
            );
            let mut mergeset_rewards = BlockHashMap::new();
            // Blue with no subsidy (isolate the red), red with subsidy + fees.
            mergeset_rewards.insert(blue, BlockRewardData::new(0, 0, miner_spk.clone()));
            mergeset_rewards.insert(red, BlockRewardData::new(subsidy, red_fees, ScriptPublicKey::from_vec(0, vec![0xdd])));
            let ghostdag = ghostdag_with_red(blue, red);
            let miner_data = MinerData::new(miner_spk.clone(), vec![]);
            cbm.expected_coinbase_transaction(
                0,
                miner_data,
                &ghostdag,
                &mergeset_rewards,
                &BlockHashSet::new(),
                &BlockHashMap::new(),
                &BlockHashMap::new(),
                None,
                &BlockHashSet::new(),
                &[],
            )
            .unwrap()
            .tx
        };

        let value_to = |tx: &Transaction, spk: &ScriptPublicKey| {
            tx.outputs.iter().filter(|o| &o.script_public_key == spk).map(|o| o.value).sum::<u64>()
        };
        let rd_cut = subsidy * RD_ALLOCATION_BPS / RD_ALLOCATION_BPS_DIVISOR;

        // Pre-H6: the merging miner is paid the red subsidy minus the R&D cut; red fees are burned.
        let pre = build(ForkActivation::never());
        assert_eq!(value_to(&pre, &miner_spk), subsidy - rd_cut, "pre-H6: merger keeps the red subsidy");
        assert_eq!(value_to(&pre, &burn_spk), red_fees, "pre-H6: only red fees are burned");

        // Post-H6: the merging miner gets nothing from the red; subsidy AND fees are burned.
        let post = build(ForkActivation::new(0));
        assert_eq!(value_to(&post, &miner_spk), 0, "post-H6: merger gets nothing from the red");
        assert_eq!(value_to(&post, &burn_spk), subsidy + red_fees, "post-H6: red subsidy joins the burn");

        // Total distributed is identical across eras — no supply created or destroyed by the switch.
        let total = |tx: &Transaction| tx.outputs.iter().map(|o| o.value).sum::<u64>();
        assert_eq!(total(&pre), total(&post), "the burn switch is a pure redistribution");
    }
}
