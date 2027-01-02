//! KRX rate published on chain: reference rate of an hour, and request prices at a rate.

use serde::{Deserialize, Serialize};

/// Units of a rate: 1e-10 USD per KRX.
pub const RATE_UNITS_PER_USD: u64 = 10_000_000_000;
/// Rates a publication may carry: 0.000001 to 100 USD per KRX.
pub const MIN_RATE: u64 = RATE_UNITS_PER_USD / 1_000_000;
pub const MAX_RATE: u64 = 100 * RATE_UNITS_PER_USD;
/// DAA scores of a rate hour.
pub const RATE_HOUR_DAA: u64 = 36_000;
/// Complete hours the reference rate is the median of.
pub const RATE_WINDOW_HOURS: u64 = 24;

const PUBLICATION_VERSION: u8 = 1;
/// Payload of a publication: `[version: 1] [rate: 8 LE]`.
pub const PUBLICATION_LEN: usize = 9;

/// Payload publishing `rate`.
pub fn encode_publication(rate: u64) -> [u8; PUBLICATION_LEN] {
    let mut out = [0; PUBLICATION_LEN];
    out[0] = PUBLICATION_VERSION;
    out[1..].copy_from_slice(&rate.to_le_bytes());
    out
}

/// Rate carried by a publication payload; `None` when malformed or out of bounds.
pub fn decode_publication(payload: &[u8]) -> Option<u64> {
    let (version, rate) = payload.split_first()?;
    let rate = u64::from_le_bytes(rate.try_into().ok()?);
    (*version == PUBLICATION_VERSION && (MIN_RATE..=MAX_RATE).contains(&rate)).then_some(rate)
}

/// Rates published on a chain, one per hour, oldest first. Holds what the reference rates of the
/// current and previous hours read.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KrxRates {
    hours: Vec<(u64, u64)>,
}

impl keryx_utils::mem_size::MemSizeEstimator for KrxRates {
    fn estimate_mem_bytes(&self) -> usize {
        size_of::<Self>() + self.hours.len() * size_of::<(u64, u64)>()
    }
}

impl KrxRates {
    /// Hours held, at most.
    pub const MAX_HOURS: usize = RATE_WINDOW_HOURS as usize + 3;

    /// The `(hour, rate)` pairs held, oldest first.
    pub fn hours(&self) -> &[(u64, u64)] {
        &self.hours
    }

    /// Rebuilds a state from [`Self::hours`]; `None` when no history leads to it.
    pub fn from_hours(hours: Vec<(u64, u64)>) -> Option<Self> {
        let mut state = Self::default();
        for (hour, rate) in hours.iter() {
            if !(MIN_RATE..=MAX_RATE).contains(rate) || !state.record(hour.checked_mul(RATE_HOUR_DAA)?, *rate) {
                return None;
            }
        }
        (state.hours == hours).then_some(state)
    }

    /// Records the publication accepted at `daa_score`; only the first of an hour counts.
    /// Returns whether the state changed.
    pub fn record(&mut self, daa_score: u64, rate: u64) -> bool {
        let hour = daa_score / RATE_HOUR_DAA;
        if self.hours.last().is_some_and(|(last, _)| *last >= hour) {
            return false;
        }
        self.hours.push((hour, rate));
        // The hours both windows may read from now on, and the last rate before them.
        let kept = hour.saturating_sub(RATE_WINDOW_HOURS + 1);
        let older = self.hours.iter().take_while(|(h, _)| *h < kept).count();
        self.hours.drain(..older.saturating_sub(1));
        true
    }

    /// Reference rate throughout the hour of `daa_score`: the lower median of the rates published
    /// in the `RATE_WINDOW_HOURS` complete hours before it, else the last rate published before
    /// it, else `initial`.
    pub fn reference(&self, daa_score: u64, initial: u64) -> u64 {
        self.reference_of_hour(daa_score / RATE_HOUR_DAA, initial)
    }

    /// Highest rate a request accepted at `daa_score` may have been priced at: the reference of
    /// its hour or of the previous one.
    pub fn accepted(&self, daa_score: u64, initial: u64) -> u64 {
        let hour = daa_score / RATE_HOUR_DAA;
        self.reference_of_hour(hour, initial).max(self.reference_of_hour(hour.saturating_sub(1), initial))
    }

    fn reference_of_hour(&self, hour: u64, initial: u64) -> u64 {
        let before = &self.hours[..self.hours.partition_point(|(h, _)| *h < hour)];
        let first = before.partition_point(|(h, _)| h.saturating_add(RATE_WINDOW_HOURS) < hour);
        let mut rates: Vec<u64> = before[first..].iter().map(|(_, r)| *r).collect();
        if rates.is_empty() {
            return before.last().map_or(initial, |(_, r)| *r);
        }
        rates.sort_unstable();
        rates[(rates.len() - 1) / 2]
    }
}

/// Price, in sompi, of `units` prompt tokens at `per_kilotoken` (1e-8 USD per 1 000 tokens) and `rate`.
pub fn full_price_at_rate(per_kilotoken: u64, units: u64, rate: u64) -> u64 {
    const SCALE: u128 = RATE_UNITS_PER_USD as u128 / 1_000;
    let price = (per_kilotoken as u128 * units as u128).saturating_mul(SCALE).div_ceil(rate.max(1) as u128);
    price.min(u64::MAX as u128) as u64
}

/// [`full_price_at_rate`] as `(inference_reward, priority_fee)`: nine tenths to the responder, one
/// tenth burned.
pub fn price_at_rate(per_kilotoken: u64, units: u64, rate: u64) -> (u64, u64) {
    let price = full_price_at_rate(per_kilotoken, units, rate);
    let fee = price.div_ceil(10);
    (price - fee, fee)
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: u64 = RATE_HOUR_DAA;
    const INITIAL: u64 = 3_800_000;

    /// Deterministic pseudo-random sequence.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// The rule read literally on the whole history of accepted publications.
    fn expected(history: &[(u64, u64)], daa: u64) -> u64 {
        let hour = daa / H;
        let mut first = std::collections::BTreeMap::new();
        for (at, rate) in history {
            first.entry(at / H).or_insert(*rate);
        }
        let mut window: Vec<u64> = (1..=RATE_WINDOW_HOURS).filter_map(|back| hour.checked_sub(back)).filter_map(|h| first.get(&h).copied()).collect();
        if window.is_empty() {
            return first.range(..hour).next_back().map_or(INITIAL, |(_, r)| *r);
        }
        window.sort();
        window[(window.len() - 1) / 2]
    }

    fn hourly(rates: impl IntoIterator<Item = u64>) -> KrxRates {
        let mut s = KrxRates::default();
        for (h, r) in rates.into_iter().enumerate() {
            assert!(s.record(1_000 * H + h as u64 * H + 7, r));
        }
        s
    }

    #[test]
    fn publications_round_trip_within_bounds() {
        for rate in [MIN_RATE, INITIAL, MAX_RATE] {
            assert_eq!(decode_publication(&encode_publication(rate)), Some(rate));
        }
        assert_eq!(encode_publication(INITIAL), [1, 0xc0, 0xfb, 0x39, 0, 0, 0, 0, 0]);
        for rate in [0, MIN_RATE - 1, MAX_RATE + 1, u64::MAX] {
            assert_eq!(decode_publication(&encode_publication(rate)), None);
        }
        let mut other = encode_publication(INITIAL);
        other[0] = 2;
        assert_eq!(decode_publication(&other), None);
        for len in [0, 1, 8, 10] {
            assert_eq!(decode_publication(&[1; 10][..len]), None);
        }
    }

    #[test]
    fn the_pruned_state_follows_the_rule_on_any_history() {
        for seed in 1..=400u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let (mut state, mut history, mut daa) = (KrxRates::default(), Vec::new(), rng.next(40 * H));
            for _ in 0..120 {
                // Several in an hour, steady ones, and silences up to three days.
                daa += match rng.next(10) {
                    0..=2 => rng.next(H / 2),
                    3..=8 => H / 2 + rng.next(H),
                    _ => rng.next(72 * H),
                };
                let rate = MIN_RATE + rng.next(1_000_000);
                state.record(daa, rate);
                history.push((daa, rate));
                assert!(state.hours.len() <= KrxRates::MAX_HOURS);
                assert_eq!(KrxRates::from_hours(state.hours().to_vec()).as_ref(), Some(&state));
                for ahead in [0, 1, H - daa % H, H, 5 * H, 23 * H, 24 * H, 25 * H, 26 * H, 200 * H] {
                    let at = daa + ahead;
                    assert_eq!(state.reference(at, INITIAL), expected(&history, at), "seed {seed}, daa {at}");
                    assert_eq!(state.accepted(at, INITIAL), expected(&history, at).max(expected(&history, at.saturating_sub(H))), "seed {seed}, daa {at}");
                }
            }
        }
    }

    #[test]
    fn a_state_no_history_leads_to_is_refused() {
        for hours in [vec![(5, INITIAL), (5, INITIAL)], vec![(6, INITIAL), (5, INITIAL)], vec![(5, 0)], vec![(5, MAX_RATE + 1)], vec![(u64::MAX, INITIAL)], vec![(1, INITIAL), (2, INITIAL), (500, INITIAL)]] {
            assert_eq!(KrxRates::from_hours(hours), None);
        }
        assert_eq!(KrxRates::from_hours(vec![]), Some(KrxRates::default()));
    }

    #[test]
    fn only_the_first_publication_of_an_hour_counts() {
        let mut s = hourly([INITIAL; 24]);
        let next = 1_024 * H;
        assert!(s.record(next, INITIAL));
        let before = s.clone();
        for k in 1..=100 {
            assert!(!s.record(next + k, MAX_RATE));
        }
        assert_eq!(s, before);
        assert!(!s.record(next - H, MAX_RATE), "an hour already past");
        assert_eq!(s, before);
    }

    #[test]
    fn the_reference_holds_for_a_whole_hour() {
        let mut s = hourly((0..30).map(|h| INITIAL + h * 1_000));
        let start = 1_030 * H;
        let held = s.reference(start, INITIAL);
        s.record(start + 10, 9 * INITIAL);
        for daa in [start, start + 10, start + 11, start + H - 1] {
            assert_eq!(s.reference(daa, INITIAL), held);
        }
        assert_ne!(s.reference(start + H, INITIAL), held);
    }

    #[test]
    fn a_price_stays_accepted_through_the_next_hour() {
        let mut rng = Rng(77);
        let mut s = KrxRates::default();
        let mut paid = Vec::new();
        for h in 1..2_000u64 {
            let start = h * H;
            let rate = s.reference(start, INITIAL);
            paid.push((h, price_at_rate(2_500, 64_036, rate)));
            for daa in [start, start + H / 2, start + H - 1] {
                if daa == start + H / 2 && rng.next(8) > 0 {
                    s.record(daa, MIN_RATE + rng.next(10_000_000));
                }
                let floor = price_at_rate(2_500, 64_036, s.accepted(daa, INITIAL));
                for (at, price) in paid.iter().filter(|(at, _)| at + 1 >= h) {
                    assert!(price.0 >= floor.0 && price.1 >= floor.1, "paid in hour {at}, judged in {h}");
                }
            }
        }
    }

    #[test]
    fn a_spike_is_ignored_and_a_real_move_is_followed() {
        let at = |s: &KrxRates, hours: u64| s.reference((1_000 + hours) * H, INITIAL);
        let spike = hourly((0..48).map(|h| if (24..35).contains(&h) { 10 * INITIAL } else { INITIAL }));
        assert_eq!(at(&spike, 48), INITIAL);
        let doubled = |n: u64| at(&hourly((0..24 + n).map(|h| if h < 24 { INITIAL } else { 2 * INITIAL })), 24 + n);
        assert_eq!((doubled(12), doubled(13)), (INITIAL, 2 * INITIAL));
        let halved = |n: u64| at(&hourly((0..24 + n).map(|h| if h < 24 { INITIAL } else { INITIAL / 2 })), 24 + n);
        assert_eq!((halved(11), halved(12)), (INITIAL, INITIAL / 2));
    }

    #[test]
    fn silence_keeps_the_last_rate() {
        assert_eq!(KrxRates::default().reference(5 * H, INITIAL), INITIAL);
        let mut s = hourly((1..=24).map(|h| h * INITIAL));
        let last = 24 * INITIAL;
        for hours in [24 + 24, 24 + 100, 24 + 100_000] {
            assert_eq!(s.reference((1_000 + hours) * H, INITIAL), last);
        }
        // The first rate after a long silence stands alone from the next hour on.
        s.record(2_000 * H, 5 * INITIAL);
        assert_eq!((s.reference(2_000 * H, INITIAL), s.reference(2_001 * H, INITIAL)), (last, 5 * INITIAL));
        assert_eq!(s.accepted(2_001 * H, INITIAL), last);
    }

    #[test]
    fn prices_match_the_fixed_rates_they_replace() {
        // (per_kilotoken * krx_per_usd * units) / 1 000, at 1 000 and 100 KRX per USD.
        for per in [500u64, 800, 1_000, 1_300, 1_600, 1_700, 1_900, 2_200, 2_500] {
            for units in [1_000u64, 1_001, 2_536, 62_500, 64_036, 262_143] {
                for krx_per_usd in [1_000u64, 100] {
                    let price = (per * krx_per_usd * units).div_ceil(1_000);
                    let fee = price.div_ceil(10);
                    assert_eq!(price_at_rate(per, units, RATE_UNITS_PER_USD / krx_per_usd), (price - fee, fee));
                }
            }
        }
        let total = |per, units| { let (r, f) = price_at_rate(per, units, INITIAL); r + f };
        assert_eq!((total(500, 1_000), total(2_500, 2_536), total(2_500, 64_036)), (1_315_790, 16_684_211, 421_289_474));
    }

    #[test]
    fn prices_never_overflow_and_fall_with_the_rate() {
        let units = u32::MAX as u64 * 7;
        assert!(price_at_rate(2_500, units, MIN_RATE).0 > 0);
        assert_eq!(price_at_rate(u64::MAX, u64::MAX, 1), (u64::MAX - u64::MAX.div_ceil(10), u64::MAX.div_ceil(10)));
        let mut last = u64::MAX;
        for rate in [MIN_RATE, 100_000, INITIAL, 10_000_000, RATE_UNITS_PER_USD, MAX_RATE] {
            let (reward, fee) = price_at_rate(1_000, 64_036, rate);
            assert!(reward + fee < last && fee > 0);
            last = reward + fee;
        }
    }
}
