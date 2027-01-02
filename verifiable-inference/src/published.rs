//! Payload publishing the model of a tier on chain.

use crate::{chain::ChainCtx, decision::DecisionCtx, prefix::PrefixCtx, verify::TierCtx};
use std::sync::{LazyLock, Mutex};

const PUBLICATION_VERSION: u8 = 1;
const KIND_MODEL: u8 = 2;
/// Tiers a model can be published for.
pub const MODEL_TIERS: usize = 9;
pub const MODEL_PRICE_BOUNDS: (u64, u64) = (100, 25_000);
pub const MODEL_RATE_BOUNDS: (u64, u64) = (35, 400);
pub const MODEL_PAD_BOUNDS: (u64, u64) = (262_144, 33_554_432);
pub const MODEL_CHUNKS_BOUNDS: (u64, u64) = (1 << 20, 1 << 36);
const MAX_LABELS: usize = crate::decision::MAX_OPTIONS;
const MAX_NAME: usize = 48;

/// A model and every per-tier rule that follows it.
#[derive(Clone, Debug)]
pub struct PublishedModel {
    pub tier: u8,
    pub model_id: [u8; 32],
    /// Weight root and number of weight chunks.
    pub root: [u8; 32],
    pub chunks: u64,
    pub pad_tiles: u64,
    /// 1e-8 USD per 1 000 prompt tokens.
    pub price: u64,
    /// Hundredths of a DAA per generated token.
    pub window_rate: u64,
    pub m_t: [u8; 32],
    pub n_entries: u64,
    pub n_products: u64,
    pub chain: ChainCtx,
    pub prefix: PrefixCtx,
    pub decision: Option<DecisionCtx>,
    pub name: String,
    pub min_vram_mb: u32,
    /// CIDv0 digest of the file a miner needs to serve the model; zero = built in its release.
    pub bundle: [u8; 32],
}

/// Payload lengths of a publication.
pub const MODEL_PUBLICATION_LEN_MIN: usize = 2 + FIXED_LEN + 2 + 2;
pub const MODEL_PUBLICATION_LEN_MAX: usize = 2 + FIXED_LEN + 14 + 4 * MAX_LABELS + 1 + MAX_NAME;
/// Everything but the decision and name sections.
const FIXED_LEN: usize = 1 + 96 + 4 * 8 + 32 + 2 * 8 + 11 * 4 + 4 * 8 + 1 + 1024 + 4 * 4 + 2 * 8 + 4;

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        self.0.split_off(..N)?.try_into().ok()
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take::<1>()?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        self.take().map(u32::from_le_bytes)
    }
    fn u64(&mut self) -> Option<u64> {
        self.take().map(u64::from_le_bytes)
    }
    fn f64(&mut self) -> Option<f64> {
        self.take().map(f64::from_le_bytes)
    }
}

impl PublishedModel {
    /// Payload publishing this model; `None` when it is out of bounds.
    pub fn encode(&self) -> Option<Vec<u8>> {
        if !self.is_valid() {
            return None;
        }
        let mut o = vec![PUBLICATION_VERSION, KIND_MODEL, self.tier];
        o.extend_from_slice(&self.model_id);
        o.extend_from_slice(&self.root);
        for v in [self.chunks, self.pad_tiles, self.price, self.window_rate] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.m_t);
        for v in [self.n_entries, self.n_products] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        let c = &self.chain;
        for v in [c.n_layers, c.layer_base, c.embd_entry, c.n_used, c.n_attn, c.n_recur, c.seq_heads, c.n_sel, c.n_comp, c.n_engram, c.n_moe_out] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for v in [c.eps, c.embd_scale, c.resid_rms_min, c.resid_rms_max] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.push(c.trim_last as u8 | (c.recur_out_f16 as u8) << 1);
        let p = &self.prefix;
        for v in p.table.iter().chain(&[p.offset, p.embd_entry, p.norm_entry, p.pre_norm]) {
            o.extend_from_slice(&v.to_le_bytes());
        }
        for v in [p.eps, p.embd_scale] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.min_vram_mb.to_le_bytes());
        o.extend_from_slice(&self.bundle);
        match &self.decision {
            None => o.extend_from_slice(&0u16.to_le_bytes()),
            Some(d) => {
                o.extend_from_slice(&(1 + d.labels.len() as u16).to_le_bytes());
                for v in [d.head_rank, d.marker_tok, d.pointer_tok].iter().chain(d.labels) {
                    o.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        o.push(self.name.len() as u8);
        o.extend_from_slice(self.name.as_bytes());
        Some(o)
    }

    /// Model carried by a publication payload; `None` when malformed or out of bounds.
    pub fn decode(payload: &[u8]) -> Option<Self> {
        let mut r = Reader(payload);
        if r.take()? != [PUBLICATION_VERSION, KIND_MODEL] {
            return None;
        }
        let tier = r.u8()?;
        let (model_id, root, chunks) = (r.take()?, r.take()?, r.u64()?);
        let (pad_tiles, price, window_rate) = (r.u64()?, r.u64()?, r.u64()?);
        let (m_t, n_entries, n_products) = (r.take()?, r.u64()?, r.u64()?);
        let mut n = [0u32; 11];
        for v in &mut n {
            *v = r.u32()?;
        }
        let [n_layers, layer_base, embd_entry, n_used, n_attn, n_recur, seq_heads, n_sel, n_comp, n_engram, n_moe_out] = n;
        let (eps, embd_scale, resid_rms_min, resid_rms_max) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?);
        let flags = r.u8()?;
        if flags > 3 {
            return None;
        }
        let chain = ChainCtx {
            n_layers,
            layer_base,
            embd_entry,
            eps,
            embd_scale,
            trim_last: flags & 1 != 0,
            n_used,
            n_attn,
            n_recur,
            seq_heads,
            n_sel,
            n_comp,
            n_engram,
            n_moe_out,
            recur_out_f16: flags & 2 != 0,
            output_role_feed: true, slot_links: true,
            resid_rms_min,
            resid_rms_max,
        };
        let mut table = [0u32; 256];
        for v in &mut table {
            *v = r.u32()?;
        }
        let (offset, embd_entry, norm_entry, pre_norm) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        let prefix = PrefixCtx { table, offset, embd_entry, norm_entry, pre_norm, eps: r.f64()?, embd_scale: r.f64()? };
        let min_vram_mb = r.u32()?;
        let bundle = r.take()?;
        let decision = match u16::from_le_bytes(r.take()?) as usize {
            0 => None,
            n if n - 1 <= MAX_LABELS => {
                let (head_rank, marker_tok, pointer_tok) = (r.u32()?, r.u32()?, r.u32()?);
                let labels = (1..n).map(|_| r.u32()).collect::<Option<Vec<_>>>()?;
                Some(DecisionCtx { head_rank, marker_tok, pointer_tok, labels: intern_labels(labels) })
            }
            _ => return None,
        };
        let name_len = r.u8()? as usize;
        let name = std::str::from_utf8(r.0.split_off(..name_len)?).ok()?.to_string();
        let model = Self { tier, model_id, root, chunks, pad_tiles, price, window_rate, m_t, n_entries, n_products, chain, prefix, decision, name, min_vram_mb, bundle };
        (r.0.is_empty() && model.is_valid()).then_some(model)
    }

    fn is_valid(&self) -> bool {
        let within = |v: u64, (min, max): (u64, u64)| (min..=max).contains(&v);
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let (c, p) = (&self.chain, &self.prefix);
        let entry = |e: u32| (e as u64) < self.n_entries;
        let optional = |e: u32| e == crate::manifest::NONE || entry(e);
        (self.tier as usize) < MODEL_TIERS
            && self.model_id != [0; 32]
            && within(self.chunks, MODEL_CHUNKS_BOUNDS)
            && within(self.pad_tiles, MODEL_PAD_BOUNDS)
            && within(self.price, MODEL_PRICE_BOUNDS)
            && within(self.window_rate, MODEL_RATE_BOUNDS)
            && (1..=self.n_entries).contains(&self.n_products)
            && self.n_entries <= 1 << 20
            && (1..=1_024).contains(&c.n_layers)
            && c.layer_base as u64 + c.n_layers as u64 <= self.n_entries
            && entry(c.embd_entry)
            && c.n_attn as u64 + c.n_recur as u64 <= c.n_layers as u64
            && c.n_attn > 0
            && (c.n_moe_out == 0 || c.n_moe_out == c.n_layers)
            && (1..=1_024).contains(&c.seq_heads)
            && c.n_used <= 256
            && [c.n_sel, c.n_comp, c.n_engram, c.n_moe_out].iter().all(|v| *v <= 1_024)
            && c.output_role_feed
            && c.slot_links
            && [c.eps, c.embd_scale, c.resid_rms_min, c.resid_rms_max, p.eps, p.embd_scale].into_iter().all(positive)
            && c.resid_rms_min >= crate::chain::RESID_CHUNK_RMS_MIN
            && c.resid_rms_min < c.resid_rms_max
            && (p.embd_entry, p.eps) == (c.embd_entry, c.eps)
            && (p.embd_scale == c.embd_scale || p.pre_norm != crate::manifest::NONE)
            && (p.embd_scale == 1.0 || p.pre_norm == crate::manifest::NONE)
            && p.offset <= 1_024
            && entry(p.embd_entry)
            && optional(p.norm_entry)
            && optional(p.pre_norm)
            && self.decision.is_none_or(|d| (d.head_rank as u64) < self.n_products && d.labels.len() <= MAX_LABELS)
            && (1..=MAX_NAME).contains(&self.name.len())
            && self.name.as_bytes()[0].is_ascii_alphanumeric()
            && self.name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._".contains(&b))
    }

    /// Anchors and manifest of the audits of the model.
    pub fn tier_ctx(&self) -> TierCtx {
        TierCtx { r_t: self.root, n_chunks: self.chunks, m_t: self.m_t, n_entries: self.n_entries, n_products: self.n_products }
    }
}

/// Whether `payload` publishes a model rather than a grid.
pub fn is_model_publication(payload: &[u8]) -> bool {
    payload.starts_with(&[PUBLICATION_VERSION, KIND_MODEL])
}

fn intern_labels(labels: Vec<u32>) -> &'static [u32] {
    static LABELS: LazyLock<Mutex<std::collections::HashSet<&'static [u32]>>> = LazyLock::new(Default::default);
    let mut known = LABELS.lock().unwrap();
    if let Some(l) = known.get(&labels[..]) {
        return l;
    }
    let l: &'static [u32] = Box::leak(labels.into_boxed_slice());
    known.insert(l);
    l
}
