//! Reward grids published on chain: tier rewards and holder reward, in force after a notice.

use crate::config::params::{H19_TIER_COUNT, RATIO_REWARD_BPS_DIVISOR, RATIO_REWARD_BPS_V3, RATIO_REWARD_THRESHOLDS_H19, TIER_REWARD_BPS_IGNITION};
use serde::{Deserialize, Serialize};

/// Tier rewards a publication may set, in bps, by tier.
pub const TIER_GRID_BOUNDS: [(u64, u64); H19_TIER_COUNT] = [
    (1_000, 15_000),
    (1_000, 15_000),
    (1_000, 15_000),
    (1_000, 15_000),
    (1_000, 20_000),
    (1_000, 40_000),
    (1_000, 70_000),
    (1_000, 80_000),
    (1_000, 240_000),
];
/// Days of production held for the full holder reward a publication may set.
pub const HOLDER_TOP_DAYS_BOUNDS: (u64, u64) = (30, 300);
/// Lowest holder reward a publication may set, in bps.
pub const HOLDER_FLOOR_BPS_MIN: u64 = 500;
/// Brackets of a holder grid.
pub const HOLDER_BRACKETS: usize = RATIO_REWARD_BPS_V3.len();

const PUBLICATION_VERSION: u8 = 1;
const KIND_TIERS: u8 = 0;
const KIND_HOLDER: u8 = 1;
const TIERS_LEN: usize = 4 * H19_TIER_COUNT;
const HOLDER_LEN: usize = 4 * HOLDER_BRACKETS;
/// Payload of a publication: `[version: 1] [kind: 1]`, then `[bps: 4 LE]` by tier or
/// `[days: 2 LE] [bps: 2 LE]` by bracket.
pub const PUBLICATION_LEN_MIN: usize = 2 + TIERS_LEN;
pub const PUBLICATION_LEN_MAX: usize = 2 + HOLDER_LEN;

/// Who publishes the grids, and the DAA scores between an accepted publication and its effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewardGridParams {
    pub key: keryx_hashes::Hash,
    pub tier_notice: u64,
    pub holder_notice: u64,
    /// Notice of a published model, and its last part during which the model is no longer replaced.
    pub model_notice: u64,
    pub model_lock: u64,
}

/// Tier rewards, in bps by tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierGrid(pub [u64; H19_TIER_COUNT]);

/// Holder reward: days of production held and bps, by bracket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HolderGrid {
    pub days: [u64; HOLDER_BRACKETS],
    pub bps: [u64; HOLDER_BRACKETS],
}

/// Grids in force until the first publications.
pub const TIER_GRID_INITIAL: TierGrid = TierGrid(TIER_REWARD_BPS_IGNITION);
pub const HOLDER_GRID_INITIAL: HolderGrid = HolderGrid { days: RATIO_REWARD_THRESHOLDS_H19, bps: RATIO_REWARD_BPS_V3 };

/// A grid within its bounds, encoded in a fixed number of bytes.
trait Grid: Copy {
    const LEN: usize;
    fn is_valid(&self) -> bool;
    fn write(&self, out: &mut Vec<u8>);
    fn read(bytes: &[u8]) -> Self;

    fn decode(bytes: &[u8]) -> Option<Self> {
        (bytes.len() == Self::LEN).then(|| Self::read(bytes)).filter(Self::is_valid)
    }
}

impl Grid for TierGrid {
    const LEN: usize = TIERS_LEN;

    fn is_valid(&self) -> bool {
        self.0.iter().zip(TIER_GRID_BOUNDS).all(|(bps, (min, max))| (min..=max).contains(bps))
    }

    fn write(&self, out: &mut Vec<u8>) {
        self.0.iter().for_each(|bps| out.extend_from_slice(&(*bps as u32).to_le_bytes()));
    }

    fn read(bytes: &[u8]) -> Self {
        Self(std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()) as u64))
    }
}

impl Grid for HolderGrid {
    const LEN: usize = HOLDER_LEN;

    fn is_valid(&self) -> bool {
        let (min, max) = HOLDER_TOP_DAYS_BOUNDS;
        self.days[0] == 0
            && self.days.windows(2).all(|d| d[0] < d[1])
            && (min..=max).contains(&self.days[HOLDER_BRACKETS - 1])
            && self.bps[0] >= HOLDER_FLOOR_BPS_MIN
            && self.bps.windows(2).all(|b| b[0] <= b[1])
            && self.bps[HOLDER_BRACKETS - 1] == RATIO_REWARD_BPS_DIVISOR
    }

    fn write(&self, out: &mut Vec<u8>) {
        for (days, bps) in self.days.iter().zip(self.bps) {
            out.extend_from_slice(&(*days as u16).to_le_bytes());
            out.extend_from_slice(&(bps as u16).to_le_bytes());
        }
    }

    fn read(bytes: &[u8]) -> Self {
        let at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]) as u64;
        Self { days: std::array::from_fn(|i| at(4 * i)), bps: std::array::from_fn(|i| at(4 * i + 2)) }
    }
}

impl HolderGrid {
    /// Multiplier, in bps, of an address holding `balance` against its `production` of a day.
    pub fn bps_of(&self, balance: u64, production: u64) -> u64 {
        let reached = self.days.iter().take_while(|days| balance as u128 >= **days as u128 * production as u128).count();
        self.bps[reached.max(1) - 1]
    }
}

/// A grid carried by a publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Publication {
    Tiers(TierGrid),
    Holder(HolderGrid),
}

impl Publication {
    /// Payload publishing this grid; `None` when it is out of bounds.
    pub fn encode(&self) -> Option<Vec<u8>> {
        let mut out = vec![PUBLICATION_VERSION];
        match self {
            Self::Tiers(grid) if grid.is_valid() => {
                out.push(KIND_TIERS);
                grid.write(&mut out);
            }
            Self::Holder(grid) if grid.is_valid() => {
                out.push(KIND_HOLDER);
                grid.write(&mut out);
            }
            _ => return None,
        }
        Some(out)
    }

    /// Grid carried by a publication payload; `None` when malformed or out of bounds.
    pub fn decode(payload: &[u8]) -> Option<Self> {
        match payload {
            [PUBLICATION_VERSION, KIND_TIERS, grid @ ..] => TierGrid::decode(grid).map(Self::Tiers),
            [PUBLICATION_VERSION, KIND_HOLDER, grid @ ..] => HolderGrid::decode(grid).map(Self::Holder),
            _ => None,
        }
    }
}

/// The published grid in force, if any, and the one waiting for its DAA score.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Track<G> {
    current: Option<G>,
    next: Option<(u64, G)>,
}

impl<G> Default for Track<G> {
    fn default() -> Self {
        Self { current: None, next: None }
    }
}

impl<G: Grid> Track<G> {
    fn at(&self, daa_score: u64) -> Option<G> {
        self.next.filter(|(from, _)| *from <= daa_score).map(|(_, grid)| grid).or(self.current)
    }

    fn waiting(&self, daa_score: u64) -> Option<(u64, G)> {
        self.next.filter(|(from, _)| *from > daa_score)
    }

    fn record(&mut self, daa_score: u64, notice: u64, grid: G) {
        self.current = self.at(daa_score);
        self.next = Some((daa_score.saturating_add(notice.max(1)), grid));
    }

    fn write(&self, out: &mut Vec<u8>) {
        out.push(self.current.is_some() as u8 | (self.next.is_some() as u8) << 1);
        if let Some(grid) = &self.current {
            grid.write(out);
        }
        if let Some((from, grid)) = &self.next {
            out.extend_from_slice(&from.to_le_bytes());
            grid.write(out);
        }
    }

    fn read(bytes: &mut &[u8]) -> Option<Self> {
        let flags = *bytes.split_off_first()?;
        if flags > 3 {
            return None;
        }
        let current = if flags & 1 != 0 { Some(G::decode(bytes.split_off(..G::LEN)?)?) } else { None };
        let next = if flags & 2 != 0 {
            let from = u64::from_le_bytes(bytes.split_off(..8)?.try_into().unwrap());
            Some((from, G::decode(bytes.split_off(..G::LEN)?)?))
        } else {
            None
        };
        Some(Self { current, next })
    }
}

/// Grids published on a chain. A publication replaces the one of its kind still waiting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewardGrids {
    tiers: Track<TierGrid>,
    holder: Track<HolderGrid>,
    /// Hash of the [`crate::model_schedule::ModelSchedule`]; zero = no published model.
    pub models: keryx_hashes::Hash,
    /// Last inference reward minted: its DAA score and request hash.
    pub minted: Option<(u64, [u8; 32])>,
}

impl keryx_utils::mem_size::MemSizeEstimator for RewardGrids {
    fn estimate_mem_bytes(&self) -> usize {
        size_of::<Self>()
    }
}

impl RewardGrids {
    /// Records the publication accepted at `daa_score`.
    pub fn record(&mut self, daa_score: u64, params: &RewardGridParams, publication: Publication) {
        match publication {
            Publication::Tiers(grid) => self.tiers.record(daa_score, params.tier_notice, grid),
            Publication::Holder(grid) => self.holder.record(daa_score, params.holder_notice, grid),
        }
    }

    /// Tier rewards in force at `daa_score`.
    pub fn tiers(&self, daa_score: u64) -> TierGrid {
        self.tiers.at(daa_score).unwrap_or(TIER_GRID_INITIAL)
    }

    /// Holder reward in force at `daa_score`.
    pub fn holder(&self, daa_score: u64) -> HolderGrid {
        self.holder.at(daa_score).unwrap_or(HOLDER_GRID_INITIAL)
    }

    /// Tier rewards published but not in force yet at `daa_score`, with their DAA score.
    pub fn next_tiers(&self, daa_score: u64) -> Option<(u64, TierGrid)> {
        self.tiers.waiting(daa_score)
    }

    /// Holder reward published but not in force yet at `daa_score`, with its DAA score.
    pub fn next_holder(&self, daa_score: u64) -> Option<(u64, HolderGrid)> {
        self.holder.waiting(daa_score)
    }

    /// Canonical encoding.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.tiers.write(&mut out);
        self.holder.write(&mut out);
        out.extend_from_slice(&self.models.as_bytes());
        let (daa, request) = self.minted.unwrap_or_default();
        out.push(self.minted.is_some() as u8);
        out.extend_from_slice(&daa.to_le_bytes());
        out.extend_from_slice(&request);
        out
    }

    /// Parses [`Self::to_bytes`] output from the front of `bytes`, which moves past it.
    pub fn read(bytes: &mut &[u8]) -> Option<Self> {
        let (tiers, holder) = (Track::read(bytes)?, Track::read(bytes)?);
        let models = keryx_hashes::Hash::from_bytes(bytes.split_off(..32)?.try_into().unwrap());
        let some = *bytes.split_off_first()?;
        let minted = (u64::from_le_bytes(bytes.split_off(..8)?.try_into().unwrap()), bytes.split_off(..32)?.try_into().unwrap());
        let minted = match some {
            0 if minted == Default::default() => None,
            1 => Some(minted),
            _ => return None,
        };
        Some(Self { tiers, holder, models, minted })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::params::ratio_reward_bps_h19;

    const PARAMS: RewardGridParams = RewardGridParams { key: keryx_hashes::ZERO_HASH, tier_notice: 100, holder_notice: 1_000, model_notice: 0, model_lock: 0 };

    #[test]
    fn the_last_reward_minted_is_kept() {
        let state = RewardGrids { minted: Some((7, [9; 32])), ..Default::default() };
        let mut bytes = state.to_bytes();
        assert_eq!(RewardGrids::read(&mut &bytes[..]), Some(state));
        bytes[34] = 0;
        assert_eq!(RewardGrids::read(&mut &bytes[..]), None, "one encoding per state");
    }

    fn tiers(t5: u64) -> TierGrid {
        let mut grid = TIER_GRID_INITIAL;
        grid.0[5] = t5;
        grid
    }

    fn holder(floor: u64) -> HolderGrid {
        let mut grid = HOLDER_GRID_INITIAL;
        grid.bps[0] = floor;
        grid
    }

    #[test]
    fn publications_round_trip_within_bounds() {
        let (low, high) = (TierGrid(TIER_GRID_BOUNDS.map(|b| b.0)), TierGrid(TIER_GRID_BOUNDS.map(|b| b.1)));
        for p in [Publication::Tiers(TIER_GRID_INITIAL), Publication::Tiers(low), Publication::Tiers(high), Publication::Holder(HOLDER_GRID_INITIAL)] {
            let bytes = p.encode().unwrap();
            assert!((PUBLICATION_LEN_MIN..=PUBLICATION_LEN_MAX).contains(&bytes.len()));
            assert_eq!(Publication::decode(&bytes), Some(p));
            for bad in [&bytes[..bytes.len() - 1], &[&bytes[..], &[0]].concat(), &[&[2], &bytes[1..]].concat(), &[&[1, 2], &bytes[2..]].concat()] {
                assert_eq!(Publication::decode(bad), None);
            }
        }
        assert_eq!(Publication::decode(&[]), None);
        for tier in 0..H19_TIER_COUNT {
            for value in [TIER_GRID_BOUNDS[tier].0 - 1, TIER_GRID_BOUNDS[tier].1 + 1] {
                let mut grid = TIER_GRID_INITIAL;
                grid.0[tier] = value;
                assert_eq!(Publication::Tiers(grid).encode(), None);
                let mut raw = vec![PUBLICATION_VERSION, KIND_TIERS];
                grid.write(&mut raw);
                assert_eq!(Publication::decode(&raw), None);
            }
        }
    }

    #[test]
    fn a_holder_grid_out_of_shape_is_refused() {
        let edits: [fn(&mut HolderGrid); 9] = [
            |g| g.days[0] = 1,
            |g| g.days[4] = g.days[3],
            |g| g.days[12] = 301,
            |g| g.days = std::array::from_fn(|i| i as u64),
            |g| g.bps[0] = HOLDER_FLOOR_BPS_MIN - 1,
            |g| g.bps[5] = g.bps[4] - 1,
            |g| g.bps[12] = 9_999,
            |g| g.bps[12] = 10_001,
            |g| g.bps[11] = 10_001,
        ];
        for edit in edits {
            let mut grid = HOLDER_GRID_INITIAL;
            edit(&mut grid);
            assert_eq!(Publication::Holder(grid).encode(), None, "{grid:?}");
            let mut raw = vec![PUBLICATION_VERSION, KIND_HOLDER];
            grid.write(&mut raw);
            assert_eq!(Publication::decode(&raw), None, "{grid:?}");
        }
    }

    #[test]
    fn the_initial_holder_grid_is_the_h19_rule() {
        for production in [0u64, 1, 7, 1_000_003, u64::MAX / 300] {
            for days in 0..=260u64 {
                for balance in [(days * production).saturating_sub(1), days * production, days * production + 1] {
                    assert_eq!(HOLDER_GRID_INITIAL.bps_of(balance, production), ratio_reward_bps_h19(balance, production), "{balance} / {production}");
                }
            }
        }
    }

    #[test]
    fn a_grid_waits_for_its_notice() {
        let mut state = RewardGrids::default();
        assert_eq!((state.tiers(0), state.holder(u64::MAX)), (TIER_GRID_INITIAL, HOLDER_GRID_INITIAL));
        state.record(50, &PARAMS, Publication::Tiers(tiers(17_500)));
        state.record(50, &PARAMS, Publication::Holder(holder(1_000)));
        assert_eq!((state.tiers(149), state.tiers(150)), (TIER_GRID_INITIAL, tiers(17_500)));
        assert_eq!((state.next_tiers(149), state.next_tiers(150)), (Some((150, tiers(17_500))), None));
        assert_eq!((state.holder(1_049), state.holder(1_050)), (HOLDER_GRID_INITIAL, holder(1_000)));
        assert_eq!(state.next_holder(1_049), Some((1_050, holder(1_000))));

        // One in force stays so until the next takes effect; one still waiting is replaced.
        state.record(400, &PARAMS, Publication::Tiers(tiers(19_000)));
        assert_eq!((state.tiers(400), state.tiers(499), state.tiers(500)), (tiers(17_500), tiers(17_500), tiers(19_000)));
        state.record(450, &PARAMS, Publication::Tiers(tiers(9_500)));
        assert_eq!((state.tiers(500), state.tiers(549), state.tiers(550)), (tiers(17_500), tiers(17_500), tiers(9_500)));
        assert_eq!(state.holder(1_050), holder(1_000));
    }

    #[test]
    fn the_state_encodes_canonically() {
        let mut state = RewardGrids::default();
        assert_eq!(state.to_bytes(), [0; 75]);
        state.models = keryx_hashes::Hash::from_bytes([7; 32]);
        let mut daa = 0;
        for step in 0..40u64 {
            daa += 37 * (step % 5);
            let p = if step % 3 == 0 { Publication::Holder(holder(500 + step)) } else { Publication::Tiers(tiers(10_000 + step)) };
            state.record(daa, &PARAMS, p);
            let bytes = state.to_bytes();
            let mut rest = &[&bytes[..], &[9, 9]].concat()[..];
            assert_eq!(RewardGrids::read(&mut rest), Some(state));
            assert_eq!(rest, [9, 9]);
            assert_eq!(RewardGrids::read(&mut &bytes[..bytes.len() - 1]), None);
        }
        let mut bytes = state.to_bytes();
        bytes[0] = 4;
        assert_eq!(RewardGrids::read(&mut &bytes[..]), None);
        let mut bytes = state.to_bytes();
        bytes[1..5].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(RewardGrids::read(&mut &bytes[..]), None, "out of bounds");
    }
}
