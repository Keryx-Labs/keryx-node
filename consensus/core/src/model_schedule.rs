//! Models published on chain: the model a tier serves, in force after a notice.

use crate::collateral::SERVICE_WINDOW_RATE_H19;
use crate::config::params::{
    H19_TIER_COUNT, INFERENCE_PRICES_H19, Lineup, POM_TIERS_H19, is_decision_model, pom_v5_pad_tiles, trace_rules,
};
use crate::pom::PomTier;
use crate::reward_grid::RewardGridParams;
use keryx_hashes::Hash;
pub use keryx_verifiable_inference::published::{MODEL_PUBLICATION_LEN_MAX, MODEL_PUBLICATION_LEN_MIN, PublishedModel, is_model_publication};
use std::{
    collections::HashMap,
    sync::{LazyLock, Mutex},
};

/// Models a schedule holds at most.
pub const MODEL_SCHEDULE_MAX: usize = 256;
/// DAA a full schedule keeps a model for after its replacement: 30 days.
pub const MODEL_HISTORY_DAA: u64 = 30 * 864_000;
const H19_NAMES: [&str; H19_TIER_COUNT] =
    ["Kev-4B", "GLiDE-9B", "Gemma-4-26B", "Cerno-27B", "Inkling-2-Mini", "Qwen4-35B-A3B", "Ling-3.2-Air", "GLM-5.3-Flash", "DeepSeek-V4.1"];
const H19_MIN_VRAM_MB: [u32; H19_TIER_COUNT] = [8_000, 12_000, 16_000, 24_000, 32_000, 42_000, 76_000, 93_000, 135_000];

const _: () = assert!(keryx_verifiable_inference::published::MODEL_TIERS == H19_TIER_COUNT);

/// The H19 model of `tier`, as a publication would carry it.
pub fn h19_model(tier: u8) -> Option<PublishedModel> {
    let anchor = POM_TIERS_H19.get(tier as usize)?;
    let rules = trace_rules(tier, true, true, true, true, Lineup::H19)?.with_h19(true).with_slot_links(true).with_ignition(tier, Lineup::H19, true);
    Some(PublishedModel {
        tier,
        model_id: anchor.model_id,
        root: anchor.root,
        chunks: anchor.chunks,
        pad_tiles: pom_v5_pad_tiles(tier, true, Lineup::H19),
        price: INFERENCE_PRICES_H19[tier as usize].1,
        window_rate: SERVICE_WINDOW_RATE_H19[tier as usize],
        m_t: rules.ctx.m_t,
        n_entries: rules.ctx.n_entries,
        n_products: rules.ctx.n_products,
        chain: rules.chain?,
        prefix: rules.prefix?,
        decision: rules.decision,
        name: H19_NAMES[tier as usize].to_string(),
        min_vram_mb: H19_MIN_VRAM_MB[tier as usize],
        bundle: [0; 32],
    })
}

/// Lineup of a schedule from one of its changes on.
#[derive(Debug)]
pub struct PublishedLineup {
    tiers: [PomTier; H19_TIER_COUNT],
    models: [Option<&'static PublishedModel>; H19_TIER_COUNT],
}

impl PartialEq for PublishedLineup {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for PublishedLineup {}

impl PublishedLineup {
    pub fn tiers(&self) -> &[PomTier] {
        &self.tiers
    }

    /// The published model of `tier`; `None` while it serves its H19 model.
    pub fn model(&self, tier: u8) -> Option<&'static PublishedModel> {
        *self.models.get(tier as usize)?
    }

    /// Whether `model_id` is a decision model of the lineup.
    pub fn is_decision(&self, model_id: &[u8; 32]) -> bool {
        self.tiers.iter().zip(&self.models).find(|(t, _)| t.model_id == *model_id).is_some_and(|(_, m)| match m {
            Some(m) => m.decision.is_some(),
            None => is_decision_model(model_id, Lineup::H19),
        })
    }
}

/// Every model published on a chain, oldest first, with the DAA score each is served from.
#[derive(Debug)]
pub struct ModelSchedule {
    hash: Hash,
    bytes: Vec<u8>,
    entries: Vec<(u64, &'static PublishedModel)>,
    lineups: Vec<&'static PublishedLineup>,
}

impl PartialEq for ModelSchedule {
    fn eq(&self, other: &Self) -> bool {
        self.hash == other.hash
    }
}

impl Eq for ModelSchedule {}

impl ModelSchedule {
    /// The schedule encoded by `bytes`; one value is kept per content for the life of the process.
    pub fn intern(bytes: &[u8]) -> Option<&'static Self> {
        static KNOWN: LazyLock<Mutex<HashMap<Hash, &'static ModelSchedule>>> = LazyLock::new(Default::default);
        let hash = Hash::from_bytes(*blake3::hash(bytes).as_bytes());
        if let Some(s) = KNOWN.lock().unwrap().get(&hash) {
            return Some(s);
        }
        let mut rest = bytes;
        let mut entries: Vec<(u64, &'static PublishedModel)> = Vec::new();
        while !rest.is_empty() {
            let from = u64::from_le_bytes(rest.split_off(..8)?.try_into().unwrap());
            let len = u16::from_le_bytes(rest.split_off(..2)?.try_into().unwrap()) as usize;
            let model = PublishedModel::decode(rest.split_off(..len)?)?;
            if entries.last().is_some_and(|(f, _)| *f > from) || entries.len() == MODEL_SCHEDULE_MAX {
                return None;
            }
            entries.push((from, Box::leak(Box::new(model))));
        }
        let (mut tiers, mut models) = ([POM_TIERS_H19[0]; H19_TIER_COUNT], [None; H19_TIER_COUNT]);
        tiers.copy_from_slice(POM_TIERS_H19);
        let mut lineups: Vec<&'static PublishedLineup> = Vec::new();
        for (_, m) in &entries {
            let t = m.tier as usize;
            if tiers.iter().enumerate().any(|(i, x)| i != t && x.model_id == m.model_id) {
                return None;
            }
            tiers[t] = PomTier { model_id: m.model_id, root: m.root, chunks: m.chunks };
            models[t] = Some(*m);
            lineups.push(Box::leak(Box::new(PublishedLineup { tiers, models })));
        }
        let s: &'static Self = Box::leak(Box::new(Self { hash, bytes: bytes.to_vec(), entries, lineups }));
        Some(KNOWN.lock().unwrap().entry(hash).or_insert(s))
    }

    /// The schedule made of publication payloads, oldest first, with the DAA score of each.
    pub fn from_publications<'a>(publications: impl IntoIterator<Item = (u64, &'a [u8])>) -> Option<&'static Self> {
        let mut bytes = Vec::new();
        for (from, payload) in publications {
            if payload.len() > MODEL_PUBLICATION_LEN_MAX {
                return None;
            }
            write_entry(&mut bytes, from, payload);
        }
        Self::intern(&bytes)
    }

    /// The schedule after the publication of `model` accepted at `daa_score`; `None` when it has no
    /// effect. It replaces the one of its tier still waiting, unless that one is locked.
    pub fn record(current: Option<&'static Self>, daa_score: u64, params: &RewardGridParams, model: &PublishedModel) -> Option<&'static Self> {
        let payload = model.encode()?;
        let from = daa_score.checked_add(params.model_notice.max(params.model_lock + 1))?;
        let kept: Vec<(u64, u8, Vec<u8>)> = current
            .map_or(&[][..], |s| &s.entries)
            .iter()
            .filter(|(f, m)| m.tier != model.tier || *f <= daa_score.saturating_add(params.model_lock))
            .map(|(f, m)| Some((*f, m.tier, m.encode()?)))
            .collect::<Option<_>>()?;
        let without = |dropped: Option<usize>| {
            let mut bytes = Vec::new();
            for (_, (f, _, m)) in kept.iter().enumerate().filter(|(i, _)| Some(*i) != dropped) {
                write_entry(&mut bytes, *f, m);
            }
            write_entry(&mut bytes, from, &payload);
            Self::intern(&bytes)
        };
        if kept.len() < MODEL_SCHEDULE_MAX {
            return without(None);
        }
        // A full schedule drops its oldest model replaced for long enough.
        let replaced = |i: usize| kept[i + 1..].iter().any(|(f, tier, _)| *tier == kept[i].1 && f.saturating_add(MODEL_HISTORY_DAA) <= daa_score);
        (0..kept.len()).filter(|i| replaced(*i)).find_map(|i| without(Some(i)))
    }

    pub fn hash(&self) -> Hash {
        self.hash
    }

    pub fn to_bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn entries(&self) -> &[(u64, &'static PublishedModel)] {
        &self.entries
    }

    /// Lineup after each change, oldest first.
    pub fn lineups(&self) -> &[&'static PublishedLineup] {
        &self.lineups
    }

    /// Lineup in force at `daa_score`; `None` while it is the H19 one.
    pub fn at(&self, daa_score: u64) -> Option<Lineup> {
        let n = self.entries.partition_point(|(from, _)| *from <= daa_score);
        Some(Lineup::Published(self.lineups[n.checked_sub(1)?]))
    }

    /// DAA score from which `tier` serves the model it has at `daa_score`; `None` = since H19.
    pub fn served_from(&self, tier: u8, daa_score: u64) -> Option<u64> {
        let initial = POM_TIERS_H19.get(tier as usize)?;
        let mut served = ((initial.model_id, initial.root), None);
        for (from, m) in self.entries.iter().filter(|(from, m)| m.tier == tier && *from <= daa_score) {
            if (m.model_id, m.root) != served.0 {
                served = ((m.model_id, m.root), Some(*from));
            }
        }
        served.1
    }
}

fn write_entry(out: &mut Vec<u8>, from: u64, payload: &[u8]) {
    out.extend_from_slice(&from.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    out.extend_from_slice(payload);
}

/// Schedule of the chain a consensus follows.
#[derive(Debug, Default)]
pub struct LiveModels(std::sync::RwLock<Option<&'static ModelSchedule>>);

impl LiveModels {
    pub const fn new() -> Self {
        Self(std::sync::RwLock::new(None))
    }

    pub fn get(&self) -> Option<&'static ModelSchedule> {
        *self.0.read().unwrap()
    }

    pub fn set(&self, schedule: Option<&'static ModelSchedule>) {
        *self.0.write().unwrap() = schedule;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keryx_verifiable_inference::published::MODEL_PRICE_BOUNDS;
    use crate::config::params::{KRX_RATE_INITIAL, inference_price_ignition, lineup_tier_replaced, max_split_prompt_len_h19, safe_prompt_len};

    const PARAMS: RewardGridParams =
        RewardGridParams { key: keryx_hashes::ZERO_HASH, tier_notice: 0, holder_notice: 0, model_notice: 100, model_lock: 20 };

    fn model(tier: u8, id: u8) -> PublishedModel {
        let mut m = h19_model(tier).unwrap();
        m.model_id = [id; 32];
        m
    }

    fn record(current: Option<&'static ModelSchedule>, daa: u64, m: &PublishedModel) -> Option<&'static ModelSchedule> {
        ModelSchedule::record(current, daa, &PARAMS, m)
    }

    fn served(s: &ModelSchedule, tier: usize, daa: u64) -> [u8; 32] {
        Lineup::H19.published(Some(s), daa).tiers()[tier].model_id
    }

    /// Publishing a model of the lineup changes none of its rules.
    #[test]
    fn a_published_model_follows_the_rules_of_the_lineup() {
        for tier in 0..H19_TIER_COUNT as u8 {
            let m = h19_model(tier).unwrap();
            let payload = m.encode().unwrap();
            assert!((MODEL_PUBLICATION_LEN_MIN..=MODEL_PUBLICATION_LEN_MAX).contains(&payload.len()), "{}", payload.len());
            assert_eq!(PublishedModel::decode(&payload).unwrap().encode().unwrap(), payload);
            let s = record(None, 10, &m).unwrap();
            assert_eq!(s.at(109), None);
            let (old, new) = (Lineup::H19, s.at(110).unwrap());
            assert_ne!(old, new);
            let rules = |l| {
                let r = trace_rules(tier, true, true, true, true, l).unwrap().with_h19(true).with_slot_links(true).with_ignition(tier, l, true);
                format!("{r:?}")
            };
            assert_eq!(rules(old), rules(new), "tier {tier}");
            let id = m.model_id;
            let facts = |l: Lineup| {
                (
                    pom_v5_pad_tiles(tier, true, l),
                    is_decision_model(&id, l),
                    inference_price_ignition(&id, 5_000, 2_000, 500, KRX_RATE_INITIAL, l),
                    max_split_prompt_len_h19(&id, l),
                    safe_prompt_len(tier, 500, l),
                    crate::collateral::service_window_daa_v3(tier, 2_000, 500, l),
                )
            };
            assert_eq!(facts(old), facts(new), "tier {tier}");
            for t in 0..H19_TIER_COUNT as u8 {
                assert!(!lineup_tier_replaced(t, old, new));
                assert_eq!(rules_of(t, old), rules_of(t, new));
            }
            // Same model: its miners stay eligible.
            assert_eq!(s.served_from(tier, 1_000), None);
        }
    }

    fn rules_of(tier: u8, l: Lineup) -> String {
        format!("{:?}", trace_rules(tier, true, true, true, true, l).unwrap().with_ignition(tier, l, true).ctx)
    }

    #[test]
    fn a_malformed_model_is_refused() {
        let payload = h19_model(1).unwrap().encode().unwrap();
        assert!(PublishedModel::decode(&payload[..payload.len() - 1]).is_none());
        assert!(PublishedModel::decode(&[&payload[..], &[0]].concat()).is_none());
        assert!(PublishedModel::decode(&[&[2], &payload[1..]].concat()).is_none());
        for n in 0..payload.len() {
            let _ = PublishedModel::decode(&payload[..n]);
        }
        let edits: [fn(&mut PublishedModel); 19] = [
            |m| m.tier = 9,
            |m| m.model_id = [0; 32],
            |m| m.chunks = 0,
            |m| m.chunks = u64::MAX,
            |m| m.pad_tiles = 0,
            |m| m.price = 0,
            |m| m.price = MODEL_PRICE_BOUNDS.1 + 1,
            |m| m.window_rate = 0,
            |m| m.n_products = m.n_entries + 1,
            |m| m.chain.n_layers = 0,
            |m| m.chain.n_attn = u32::MAX,
            |m| m.chain.eps = f64::NAN,
            |m| m.chain.resid_rms_max = f64::INFINITY,
            |m| m.chain.resid_rms_min = m.chain.resid_rms_max,
            |m| m.prefix.embd_entry = u32::MAX - 1,
            |m| m.name.clear(),
            |m| m.name = "a/b".into(),
            |m| m.name = "..".into(),
            |m| m.name = "a".repeat(49),
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut m = h19_model(1).unwrap();
            edit(&mut m);
            assert!(m.encode().is_none(), "edit {i}");
        }
    }

    #[test]
    fn a_waiting_model_is_replaced_until_it_locks() {
        let first = record(None, 0, &model(2, 0xa1)).unwrap();
        let replaced = record(Some(first), 79, &model(2, 0xa2)).unwrap();
        assert_eq!(replaced.entries().len(), 1);
        assert_eq!((served(replaced, 2, 178), served(replaced, 2, 179)), (POM_TIERS_H19[2].model_id, [0xa2; 32]));
        // Locked: the new one comes after it.
        let queued = record(Some(first), 80, &model(2, 0xa2)).unwrap();
        assert_eq!((served(queued, 2, 100), served(queued, 2, 179), served(queued, 2, 180)), ([0xa1; 32], [0xa1; 32], [0xa2; 32]));
        assert_eq!((queued.served_from(2, 99), queued.served_from(2, 150), queued.served_from(2, 200)), (None, Some(100), Some(180)));
        // Whatever follows the lock, the lineup of the coming locked span is the same on every branch.
        for daa in 80..=100 {
            assert_eq!(served(first, 2, daa), served(queued, 2, daa));
        }
        // Another tier waits on its own.
        let both = record(Some(first), 50, &model(3, 0xb1)).unwrap();
        assert_eq!((served(both, 2, 160), served(both, 3, 149), served(both, 3, 150)), ([0xa1; 32], POM_TIERS_H19[3].model_id, [0xb1; 32]));
        // A price alone keeps the miners of the model.
        let mut dearer = model(2, 0xa1);
        dearer.price += 1;
        assert_eq!(record(Some(first), 300, &dearer).unwrap().served_from(2, 500), Some(100));
    }

    #[test]
    fn another_file_under_the_same_id_replaces_the_model() {
        let first = record(None, 0, &model(2, 0xa1)).unwrap();
        let mut other = model(2, 0xa1);
        other.root[0] ^= 1;
        let s = record(Some(first), 300, &other).unwrap();
        assert_eq!(s.served_from(2, 500), Some(400));
        assert!(lineup_tier_replaced(2, s.at(399).unwrap(), s.at(400).unwrap()));
        assert!(!lineup_tier_replaced(3, s.at(399).unwrap(), s.at(400).unwrap()));
    }

    #[test]
    fn a_full_schedule_drops_its_oldest_replaced_model() {
        let models: Vec<Vec<u8>> = (0..MODEL_SCHEDULE_MAX).map(|i| model(2, 1 + (i % 200) as u8).encode().unwrap()).collect();
        let full = ModelSchedule::from_publications(models.iter().enumerate().map(|(i, m)| (1_000 * (i as u64 + 1), &m[..]))).unwrap();
        assert!(record(Some(full), 1_000 * MODEL_SCHEDULE_MAX as u64, &model(3, 0xf1)).is_none());
        let daa = MODEL_HISTORY_DAA + 2_000;
        let next = record(Some(full), daa, &model(3, 0xf1)).unwrap();
        assert_eq!((next.entries().len(), next.entries()[0].0), (MODEL_SCHEDULE_MAX, 2_000));
        for at in [2_000, 50_000, daa + 99] {
            assert_eq!(served(next, 2, at), served(full, 2, at));
        }
        assert_eq!(served(next, 3, daa + 100), [0xf1; 32]);
    }

    #[test]
    fn a_model_serves_one_tier() {
        let mut m = h19_model(4).unwrap();
        m.tier = 3;
        assert!(record(None, 0, &m).is_none());
        let s = record(None, 0, &model(2, 0xa1)).unwrap();
        assert!(record(Some(s), 200, &model(3, 0xa1)).is_none());
        assert!(!Lineup::H19.published(Some(s), 100).tiers().iter().any(|t| t.model_id == POM_TIERS_H19[2].model_id));
        assert_eq!(inference_price_ignition(&POM_TIERS_H19[2].model_id, 0, 1_000, 10, KRX_RATE_INITIAL, s.at(100).unwrap()), None);
    }

    #[test]
    fn a_schedule_comes_back_from_its_bytes() {
        let s = record(Some(record(None, 0, &model(2, 0xa1)).unwrap()), 90, &model(0, 0xc1)).unwrap();
        assert!(std::ptr::eq(ModelSchedule::intern(s.to_bytes()).unwrap(), s));
        let payloads: Vec<_> = s.entries().iter().map(|(from, m)| (*from, m.encode().unwrap())).collect();
        assert_eq!(ModelSchedule::from_publications(payloads.iter().map(|(from, p)| (*from, &p[..]))), Some(s));
        assert!(ModelSchedule::from_publications(payloads.iter().rev().map(|(from, p)| (*from, &p[..]))).is_none());
        assert!(ModelSchedule::intern(&s.to_bytes()[..s.to_bytes().len() - 1]).is_none());
    }

    /// An earlier lineup never takes a published model.
    #[test]
    fn earlier_lineups_ignore_the_schedule() {
        let s = record(None, 0, &model(2, 0xa1)).unwrap();
        for l in [Lineup::H14, Lineup::H18] {
            assert_eq!(l.published(Some(s), 1_000), l);
        }
        assert_eq!(Lineup::H19.published(None, 1_000), Lineup::H19);
    }
}
