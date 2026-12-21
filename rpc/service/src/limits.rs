//! Per-client-address limits on public RPC methods.

use parking_lot::Mutex;
use std::{
    collections::HashMap,
    net::{IpAddr, Ipv6Addr},
    time::{Duration, Instant},
};

/// Addresses tracked before the refilled ones are dropped.
const MAX_TRACKED_ADDRESSES: usize = 10_000;

struct Bucket {
    tokens: f64,
    at: Instant,
}

/// Token bucket per client address.
pub struct AddressLimiter {
    refill_per_sec: f64,
    capacity: f64,
    buckets: Mutex<HashMap<IpAddr, Bucket>>,
}

impl AddressLimiter {
    pub fn new(refill_per_sec: u32, capacity: u32) -> Self {
        Self { refill_per_sec: refill_per_sec as f64, capacity: capacity as f64, buckets: Default::default() }
    }

    /// Takes `cost` tokens, or returns `false` and takes none when the address has fewer left.
    pub fn try_take(&self, ip: Option<IpAddr>, cost: u32) -> bool {
        self.try_take_at(ip, cost, Instant::now())
    }

    /// Whether the address has any token left.
    pub fn has_tokens(&self, ip: Option<IpAddr>) -> bool {
        self.has_tokens_at(ip, Instant::now())
    }

    /// Takes up to `cost` tokens.
    pub fn charge(&self, ip: Option<IpAddr>, cost: u32) {
        self.charge_at(ip, cost, Instant::now())
    }

    fn try_take_at(&self, ip: Option<IpAddr>, cost: u32, now: Instant) -> bool {
        self.with_bucket(ip, now, |tokens| {
            let allowed = *tokens >= cost as f64;
            if allowed {
                *tokens -= cost as f64;
            }
            allowed
        })
        .unwrap_or(true)
    }

    fn has_tokens_at(&self, ip: Option<IpAddr>, now: Instant) -> bool {
        self.with_bucket(ip, now, |tokens| *tokens >= 1.0).unwrap_or(true)
    }

    fn charge_at(&self, ip: Option<IpAddr>, cost: u32, now: Instant) {
        self.with_bucket(ip, now, |tokens| *tokens = (*tokens - cost as f64).max(0.0));
    }

    fn with_bucket<T>(&self, ip: Option<IpAddr>, now: Instant, f: impl FnOnce(&mut f64) -> T) -> Option<T> {
        let key = limiter_key(ip?)?;
        let mut buckets = self.buckets.lock();
        if buckets.len() >= MAX_TRACKED_ADDRESSES && !buckets.contains_key(&key) {
            let full_after = Duration::from_secs_f64(self.capacity / self.refill_per_sec);
            buckets.retain(|_, b| now.saturating_duration_since(b.at) < full_after);
            if buckets.len() >= MAX_TRACKED_ADDRESSES {
                buckets.clear();
            }
        }
        let bucket = buckets.entry(key).or_insert(Bucket { tokens: self.capacity, at: now });
        let refill = now.saturating_duration_since(bucket.at).as_secs_f64() * self.refill_per_sec;
        bucket.tokens = (bucket.tokens + refill).min(self.capacity);
        bucket.at = now;
        Some(f(&mut bucket.tokens))
    }
}

/// The address a client is counted under: its IPv4 address or its IPv6 /64.
fn limiter_key(ip: IpAddr) -> Option<IpAddr> {
    match ip.to_canonical() {
        ip if ip.is_loopback() => None,
        IpAddr::V6(v6) => Some(IpAddr::V6(Ipv6Addr::from_bits(v6.to_bits() & !(u64::MAX as u128)))),
        v4 => Some(v4),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> Option<IpAddr> {
        Some(s.parse().unwrap())
    }

    #[test]
    fn each_address_spends_its_own_tokens_and_refills() {
        let limiter = AddressLimiter::new(10, 100);
        let start = Instant::now();
        assert!(limiter.try_take_at(ip("1.2.3.4"), 100, start));
        assert!(!limiter.try_take_at(ip("1.2.3.4"), 1, start));
        assert!(!limiter.try_take_at(ip("::ffff:1.2.3.4"), 1, start));
        assert!(limiter.try_take_at(ip("1.2.3.5"), 100, start));
        assert!(limiter.try_take_at(ip("1.2.3.4"), 10, start + Duration::from_secs(1)));
        assert!(!limiter.try_take_at(ip("1.2.3.4"), 101, start + Duration::from_secs(3_600)));
    }

    #[test]
    fn an_ipv6_network_counts_as_one_client() {
        let limiter = AddressLimiter::new(1, 1);
        let now = Instant::now();
        assert!(limiter.try_take_at(ip("2001:db8:0:1::1"), 1, now));
        assert!(!limiter.try_take_at(ip("2001:db8:0:1::2"), 1, now));
        assert!(limiter.try_take_at(ip("2001:db8:0:2::1"), 1, now));
    }

    #[test]
    fn local_clients_are_exempt() {
        let limiter = AddressLimiter::new(1, 1);
        for client in [None, ip("127.0.0.1"), ip("::1"), ip("::ffff:127.0.0.1")] {
            assert!((0..10).all(|_| limiter.try_take(client, 1_000)));
            limiter.charge(client, 1_000);
            assert!(limiter.has_tokens(client));
        }
    }

    #[test]
    fn charges_empty_the_bucket_until_it_refills() {
        let limiter = AddressLimiter::new(1, 3);
        let now = Instant::now();
        for _ in 0..3 {
            assert!(limiter.has_tokens_at(ip("1.2.3.4"), now));
            limiter.charge_at(ip("1.2.3.4"), 1, now);
        }
        assert!(!limiter.has_tokens_at(ip("1.2.3.4"), now));
        assert!(limiter.has_tokens_at(ip("1.2.3.4"), now + Duration::from_secs(1)));
    }

    #[test]
    fn tracked_addresses_stay_bounded() {
        let limiter = AddressLimiter::new(1, 10);
        let now = Instant::now();
        for i in 0..(MAX_TRACKED_ADDRESSES as u32 + 50) {
            limiter.charge_at(Some(IpAddr::V4((0x0a00_0000 + i).into())), 1, now);
        }
        assert!(limiter.buckets.lock().len() <= MAX_TRACKED_ADDRESSES);
    }
}
