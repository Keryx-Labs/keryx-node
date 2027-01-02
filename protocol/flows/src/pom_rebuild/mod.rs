//! Local rebuild of PoM proofs from the model files.
//!
//! By default the rebuilt proofs are only compared with the received ones. With
//! `--pom-proofless-relay`, relay blocks of the held tiers are received without their proof; the
//! rebuilt one then goes through the same validation and storage as a received one.

mod gguf;
mod weights;

use keryx_consensus_core::{
    block::Block,
    config::{
        Config,
        params::{pom_v5_pad_tiles, service_tiers},
    },
    hashing::header::hash_override_nonce_time,
    header::Header,
    pom::{PomProof, PomTier, lineup_at, pom_block_seed_rewalk_era, pom_pow_value_h3, private_inference_active},
    pom_v4::PomV4VerifyError,
    pom_v5::{v5_pad_seed, v5_prove_with},
};
use keryx_core::{info, warn};
use parking_lot::{Mutex, RwLock};
use std::{
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};
use thiserror::Error;
use tokio::sync::Semaphore;
use weights::{WeightFile, count_chunks};

const MAX_PARALLEL_REBUILDS: usize = 4;
const REPORT_INTERVAL: Duration = Duration::from_secs(60);
const MAX_DIR_DEPTH: usize = 4;

#[derive(Debug, Error)]
pub enum PomRebuildError {
    #[error("weights unreadable: {0}")]
    Weights(#[from] io::Error),
    #[error("walk failed: {0:?}")]
    Walk(PomV4VerifyError),
    #[error("rebuilt state does not match the header")]
    StateMismatch,
    #[error("no local model for this block")]
    NoModel,
    #[error("rebuild task failed")]
    Aborted,
}

impl From<PomV4VerifyError> for PomRebuildError {
    fn from(e: PomV4VerifyError) -> Self {
        Self::Walk(e)
    }
}

/// Proof of the block behind `header`, rebuilt from the weights of its tier.
fn rebuild_proof(weights: &WeightFile, header: &Header, tier: &PomTier, n_pad_tiles: u64) -> Result<PomProof, PomRebuildError> {
    let pre_pow_hash = hash_override_nonce_time(header, 0, 0).as_bytes();
    let seed = pom_block_seed_rewalk_era(&pre_pow_hash, header.timestamp, header.nonce, header.daa_score);
    let pad_seed = v5_pad_seed(header.pom_tier, &tier.model_id, &tier.root);
    let (v4, final_state) = v5_prove_with(seed, header.pom_tier, tier.chunks, &pad_seed, n_pad_tiles, |tile| {
        weights.tile(tile).map_err(PomRebuildError::from)
    })?;
    if final_state != header.pom_final_state {
        return Err(PomRebuildError::StateMismatch);
    }
    Ok(PomProof {
        tier: header.pom_tier,
        trace_root: [0u8; 32],
        pow_value: pom_pow_value_h3(final_state, &pre_pow_hash),
        final_state,
        initial_trace_path: vec![],
        final_trace_path: vec![],
        openings: vec![],
        steps_v2: None,
        v3: None,
        v4: Some(v4),
        task: None,
    })
}

#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    rebuilt: u64,
    different: u64,
    failed: u64,
    busy: u64,
    other_tiers: u64,
    proof_bytes: u64,
    total_time: Duration,
    max_time: Duration,
}

/// Whether the proof of `block` can be left out for a peer that announced `rebuildable_tiers`.
pub(crate) fn peer_rebuilds_proof(config: &Config, block: &Block, rebuildable_tiers: u32) -> bool {
    config.pom_v5_activation.is_active(block.header.daa_score)
        && rebuildable_tiers.checked_shr(block.header.pom_tier as u32).is_some_and(|bits| bits & 1 == 1)
        && block.pom_proof.as_ref().is_none_or(|p| p.task.is_none())
}

fn tiers_at(daa_score: u64) -> &'static [PomTier] {
    service_tiers(private_inference_active(daa_score), lineup_at(daa_score))
}

/// Rebuilds PoM proofs of the tiers whose model is held locally.
pub struct PomRebuilder {
    config: Arc<Config>,
    models: RwLock<Vec<Arc<WeightFile>>>,
    permits: Arc<Semaphore>,
    stats: Mutex<Stats>,
}

impl PomRebuilder {
    /// Starts loading the models of `--pom-models-dir` in the background; `None` without the option.
    pub fn start(config: &Arc<Config>) -> Option<Arc<Self>> {
        let Some(dir) = config.pom_models_dir.clone() else {
            if config.pom_proofless_relay {
                warn!("--pom-proofless-relay has no effect without --pom-models-dir");
            }
            return None;
        };
        let rebuilder = Arc::new(Self::new(config.clone()));
        let loader = rebuilder.clone();
        if let Err(e) = std::thread::Builder::new().name("pom-models".to_string()).spawn(move || loader.load_models(&dir)) {
            warn!("PoM rebuild: cannot start the model loader: {e}");
            return None;
        }
        Some(rebuilder)
    }

    fn new(config: Arc<Config>) -> Self {
        Self {
            config,
            models: Default::default(),
            permits: Arc::new(Semaphore::new(MAX_PARALLEL_REBUILDS)),
            stats: Default::default(),
        }
    }

    /// Tiers to announce in a block request, one bit each; 0 unless `--pom-proofless-relay` is set.
    pub fn rebuildable_tiers(&self, virtual_daa_score: u64) -> u32 {
        if !self.config.pom_proofless_relay || !self.config.pom_v5_activation.is_active(virtual_daa_score) {
            return 0;
        }
        let models = self.models.read();
        tiers_at(virtual_daa_score)
            .iter()
            .take(u32::BITS as usize)
            .enumerate()
            .filter(|(_, t)| models.iter().any(|m| *m.root() == t.root))
            .fold(0, |bits, (i, _)| bits | 1 << i)
    }

    /// Whether `block` needs a proof of the v5 walk and came without one.
    pub fn lacks_proof(&self, block: &Block) -> bool {
        block.pom_proof.is_none() && !block.is_header_only() && self.config.pom_v5_activation.is_active(block.header.daa_score)
    }

    fn model_of(&self, header: &Header) -> Option<(&'static PomTier, Arc<WeightFile>)> {
        let tier = tiers_at(header.daa_score).get(header.pom_tier as usize)?;
        let weights = self.models.read().iter().find(|m| *m.root() == tier.root).cloned()?;
        Some((tier, weights))
    }

    /// Rebuilds the proof of `header` with `weights`; a model that no longer reads back is dropped.
    fn run(&self, header: &Header, tier: &PomTier, weights: &WeightFile) -> Result<PomProof, PomRebuildError> {
        let n_pad_tiles = pom_v5_pad_tiles(
            header.pom_tier,
            self.config.pad_margin_activation.is_active(header.daa_score),
            lineup_at(header.daa_score),
        );
        let start = Instant::now();
        let result = rebuild_proof(weights, header, tier, n_pad_tiles);
        let elapsed = start.elapsed();
        if let Err(PomRebuildError::Weights(e)) = &result {
            let mut models = self.models.write();
            let before = models.len();
            models.retain(|m| m.root() != weights.root());
            if models.len() < before {
                warn!("PoM rebuild: model of tier {} dropped until restart: {e}", header.pom_tier);
            }
        }
        let mut stats = self.stats.lock();
        match &result {
            Ok(proof) => {
                stats.rebuilt += 1;
                stats.proof_bytes += proof.approx_bytes() as u64;
                stats.total_time += elapsed;
                stats.max_time = stats.max_time.max(elapsed);
            }
            Err(_) => stats.failed += 1,
        }
        result
    }

    /// Proof of a relay block received without it.
    pub async fn rebuild(self: &Arc<Self>, header: &Arc<Header>) -> Result<PomProof, PomRebuildError> {
        self.report_if_due();
        let (tier, weights) = self.model_of(header).ok_or(PomRebuildError::NoModel)?;
        let permit = self.permits.clone().acquire_owned().await.map_err(|_| PomRebuildError::Aborted)?;
        let (this, header) = (self.clone(), header.clone());
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            this.run(&header, tier, &weights)
        })
        .await
        .map_err(|_| PomRebuildError::Aborted)?
    }

    fn load_models(&self, dir: &Path) {
        let mut files = Vec::new();
        if let Err(e) = find_models(dir, 0, &mut files) {
            warn!("PoM rebuild: cannot read {}: {e}", dir.display());
        }
        files.sort();
        for path in files {
            match count_chunks(&path) {
                Ok(n) if pinned_tiers().any(|t| t.chunks == n) => {}
                Ok(_) => {
                    info!("PoM rebuild: {} is not a model of the network, skipped", path.display());
                    continue;
                }
                Err(e) => {
                    warn!("PoM rebuild: {} skipped: {e}", path.display());
                    continue;
                }
            }
            info!("PoM rebuild: loading {}", path.display());
            match WeightFile::open(&path) {
                Ok(w) if !pinned_tiers().any(|t| t.root == *w.root() && t.chunks == w.n_chunks()) => {
                    warn!("PoM rebuild: {} does not match its model, skipped", path.display())
                }
                Ok(w) => {
                    let mut models = self.models.write();
                    if !models.iter().any(|m| m.root() == w.root()) {
                        models.push(Arc::new(w));
                    }
                    info!("PoM rebuild: {} ready", path.display());
                }
                Err(e) => warn!("PoM rebuild: {} skipped: {e}", path.display()),
            }
        }
        info!("PoM rebuild: {} model(s) available", self.models.read().len());
    }

    /// Rebuilds the proof of an accepted block in the background and compares it with the received one.
    pub fn observe(self: &Arc<Self>, block: &Block) {
        let header = &block.header;
        if self.config.pom_proofless_relay
            || !self.config.pom_v5_activation.is_active(header.daa_score)
            || self.models.read().is_empty()
        {
            return;
        }
        let Some(received) = block.pom_proof.clone() else { return };
        self.report_if_due();
        let Some((tier, weights)) = self.model_of(header) else {
            self.stats.lock().other_tiers += 1;
            return;
        };
        let Ok(permit) = self.permits.clone().try_acquire_owned() else {
            self.stats.lock().busy += 1;
            return;
        };
        let (this, header) = (self.clone(), header.clone());
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            match this.run(&header, tier, &weights) {
                Ok(mut proof) => {
                    proof.task = received.task.clone();
                    if proof.to_wire_bytes() != received.to_wire_bytes() {
                        this.stats.lock().different += 1;
                        warn!("PoM rebuild: proof of block {} (tier {}) differs from the received one", header.hash, header.pom_tier);
                    }
                }
                Err(e) => warn!("PoM rebuild: block {} (tier {}): {e}", header.hash, header.pom_tier),
            }
        });
    }

    fn report_if_due(&self) {
        let mut stats = self.stats.lock();
        let since = *stats.since.get_or_insert_with(Instant::now);
        if since.elapsed() < REPORT_INTERVAL {
            return;
        }
        let s = std::mem::replace(&mut *stats, Stats { since: Some(Instant::now()), ..Default::default() });
        drop(stats);
        let detail = if self.config.pom_proofless_relay {
            "not downloaded".to_string()
        } else {
            format!("compared, {} different, {} skipped (busy), {} of other tiers", s.different, s.busy, s.other_tiers)
        };
        info!(
            "PoM rebuild: {} proofs in {} s ({:.1} MB), {}; {} failed; {} ms average, {} ms max",
            s.rebuilt,
            since.elapsed().as_secs(),
            s.proof_bytes as f64 / 1e6,
            detail,
            s.failed,
            s.total_time.as_millis() as u64 / s.rebuilt.max(1),
            s.max_time.as_millis(),
        );
    }
}

/// Tiers of every lineup the v5 walk runs on.
fn pinned_tiers() -> impl Iterator<Item = &'static PomTier> {
    use keryx_consensus_core::config::params::Lineup;
    let published = keryx_consensus_core::pom::published_models().into_iter().flat_map(|s| s.lineups());
    [Lineup::H14, Lineup::H18, Lineup::H19].into_iter().flat_map(|l| l.tiers()).chain(published.flat_map(|l| l.tiers()))
}

fn find_models(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() {
            if depth < MAX_DIR_DEPTH {
                let _ = find_models(&path, depth + 1, out);
            }
        } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
