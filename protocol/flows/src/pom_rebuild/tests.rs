use super::{gguf::read_tensors, weights::WeightFile, *};
use keryx_consensus_core::{
    pom::{blake, hash_pair},
    pom_v4::{POM_V4_CHUNK_BYTES, v4_n_tiles},
    pom_v5::{v5_prove, verify_pom_proof_v5_container},
};
use std::io::Write;

struct TestDir(PathBuf);

impl TestDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("keryx-pom-rebuild-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes a GGUF of I8 tensors and returns its weights in tree order.
fn write_gguf(path: &Path, tensors: &[(&str, usize)]) -> Vec<u8> {
    let string = |out: &mut Vec<u8>, s: &str| {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    };
    let mut head = Vec::new();
    head.extend(0x4655_4747u32.to_le_bytes());
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend(2u64.to_le_bytes());
    string(&mut head, "general.alignment");
    head.extend(4u32.to_le_bytes());
    head.extend(64u32.to_le_bytes());
    string(&mut head, "general.tags");
    head.extend(9u32.to_le_bytes());
    head.extend(8u32.to_le_bytes());
    head.extend(2u64.to_le_bytes());
    string(&mut head, "a");
    string(&mut head, "bc");

    let (mut data, mut by_name) = (Vec::new(), Vec::new());
    let mut h = 0x1234_5678_9ABC_DEF1u64;
    for &(name, len) in tensors {
        data.resize(data.len().next_multiple_of(64), 0);
        let bytes: Vec<u8> = (0..len)
            .map(|_| {
                h ^= h << 13;
                h ^= h >> 7;
                h ^= h << 17;
                h as u8
            })
            .collect();
        string(&mut head, name);
        head.extend(1u32.to_le_bytes());
        head.extend((len as u64).to_le_bytes());
        head.extend(24u32.to_le_bytes());
        head.extend((data.len() as u64).to_le_bytes());
        data.extend(&bytes);
        by_name.push((name, bytes));
    }
    head.resize(head.len().next_multiple_of(64), 0);
    let mut f = fs::File::create(path).unwrap();
    f.write_all(&head).unwrap();
    f.write_all(&data).unwrap();

    by_name.sort_by_key(|(name, _)| *name);
    by_name.iter().flat_map(|(_, b)| b[..b.len() / POM_V4_CHUNK_BYTES * POM_V4_CHUNK_BYTES].to_vec()).collect()
}

fn leaves_and_root(blob: &[u8]) -> (Vec<[u8; 32]>, [u8; 32]) {
    let leaves: Vec<[u8; 32]> = blob.chunks_exact(POM_V4_CHUNK_BYTES).map(blake).collect();
    let mut level = leaves.clone();
    while level.len() > 1 {
        level = level.chunks(2).map(|p| hash_pair(&p[0], p.last().unwrap())).collect();
    }
    (leaves, level[0])
}

/// Tensors out of name order, with lengths that are not whole tiles nor whole chunks.
const TENSORS: &[(&str, usize)] = &[("c.weight", 70_001), ("a.weight", 33_000), ("tiny", 7), ("b.weight", 12_345 * 2)];

fn header(final_state: u64) -> Header {
    let mut h = Header::from_precomputed_hash(Default::default(), vec![]);
    h.nonce = 77;
    h.timestamp = 1_234_567;
    h.pom_tier = 0;
    h.pom_final_state = final_state;
    h
}

#[test]
fn rebuilt_proof_is_byte_identical_to_the_reference() {
    const PADS: u64 = 64;
    let dir = TestDir::new("identical");
    let path = dir.0.join("model.gguf");
    let blob = write_gguf(&path, TENSORS);
    let (leaves, root) = leaves_and_root(&blob);
    let weights = WeightFile::open(&path).unwrap();
    assert_eq!((weights.root(), weights.n_chunks()), (&root, leaves.len() as u64));

    let tier = PomTier { model_id: [5; 32], root, chunks: leaves.len() as u64 };
    let mut h = header(0);
    let pph = hash_override_nonce_time(&h, 0, 0).as_bytes();
    let seed = pom_block_seed_rewalk_era(&pph, h.timestamp, h.nonce, h.daa_score);
    let pad_seed = v5_pad_seed(0, &tier.model_id, &root);
    let (reference, final_state) = v5_prove(seed, 0, &blob, &leaves, &pad_seed, PADS).unwrap();
    assert!(matches!(rebuild_proof(&weights, &h, &tier, PADS), Err(PomRebuildError::StateMismatch)));

    h.pom_final_state = final_state;
    let rebuilt = rebuild_proof(&weights, &h, &tier, PADS).unwrap();
    let expected = PomProof { v4: Some(reference), ..rebuilt.clone() };
    assert_eq!(rebuilt.to_wire_bytes(), expected.to_wire_bytes());
    verify_pom_proof_v5_container(seed, &rebuilt, tier.chunks, &root, &pad_seed, PADS, &[0xff; 32], |s| pom_pow_value_h3(s, &pph))
        .unwrap();
}

#[test]
fn every_tile_path_reaches_the_root() {
    let dir = TestDir::new("paths");
    let path = dir.0.join("model.gguf");
    let blob = write_gguf(&path, TENSORS);
    let weights = WeightFile::open(&path).unwrap();
    for tile in 0..v4_n_tiles(weights.n_chunks()) {
        let (bytes, siblings) = weights.tile(tile).unwrap();
        let at = tile as usize * bytes.len();
        assert_eq!(bytes, blob[at..at + bytes.len()]);
        let mut node = keryx_consensus_core::pom_v4::v4_tile_subtree_root(&bytes);
        let mut index = tile;
        for s in siblings {
            node = if index & 1 == 0 { hash_pair(&node, &s) } else { hash_pair(&s, &node) };
            index >>= 1;
        }
        assert_eq!(&node, weights.root(), "tile {tile}");
    }
    assert!(weights.tile(v4_n_tiles(weights.n_chunks())).is_err());
}

#[test]
fn a_damaged_or_stale_tree_is_rebuilt() {
    let dir = TestDir::new("stale");
    let path = dir.0.join("model.gguf");
    write_gguf(&path, TENSORS);
    let root = *WeightFile::open(&path).unwrap().root();
    let tree = dir.0.join("model.gguf.pom-tree");

    let mut bytes = fs::read(&tree).unwrap();
    bytes[100] ^= 1;
    fs::write(&tree, &bytes).unwrap();
    assert_eq!(*WeightFile::open(&path).unwrap().root(), root);
    fs::write(&tree, b"short").unwrap();
    assert_eq!(*WeightFile::open(&path).unwrap().root(), root);

    write_gguf(&path, &[("a.weight", 50_000)]);
    assert_ne!(*WeightFile::open(&path).unwrap().root(), root);
}

#[test]
fn weights_changed_after_loading_are_reported_as_unreadable() {
    let dir = TestDir::new("changed");
    let path = dir.0.join("model.gguf");
    write_gguf(&path, TENSORS);
    let weights = WeightFile::open(&path).unwrap();
    assert!(weights.tile(3).is_ok());
    let len = fs::metadata(&path).unwrap().len() as usize;
    fs::OpenOptions::new().write(true).open(&path).unwrap().write_all(&vec![0u8; len]).unwrap();
    assert!(weights.tile(3).is_err());
}

fn config(proofless: bool) -> Arc<Config> {
    let mut config = Config::new(keryx_consensus_core::config::params::TESTNET_PARAMS);
    config.pom_proofless_relay = proofless;
    Arc::new(config)
}

#[test]
fn a_proof_is_left_out_only_for_an_announced_tier() {
    let config = config(false);
    let mut h = header(0);
    h.daa_score = config.pom_v5_activation.daa_score();
    h.pom_tier = 3;
    let proof = |task| PomProof {
        tier: 3,
        trace_root: [0; 32],
        pow_value: [0; 32],
        final_state: 0,
        initial_trace_path: vec![],
        final_trace_path: vec![],
        openings: vec![],
        steps_v2: None,
        v3: None,
        v4: None,
        task,
    };
    let block = Block::from_header(h.clone()).with_pom_proof(proof(None));
    assert!(peer_rebuilds_proof(&config, &block, 1 << 3));
    assert!(!peer_rebuilds_proof(&config, &block, 0), "older peers never set the field");
    assert!(!peer_rebuilds_proof(&config, &block, !(1 << 3)));
    assert!(!peer_rebuilds_proof(&config, &Block::from_header(h.clone()).with_pom_proof(proof(Some(vec![1]))), u32::MAX));
    h.pom_tier = 200;
    assert!(!peer_rebuilds_proof(&config, &Block::from_header(h.clone()), u32::MAX));
    h.pom_tier = 3;
    h.daa_score -= 1;
    assert!(!peer_rebuilds_proof(&config, &Block::from_header(h), u32::MAX));
}

#[test]
fn nothing_is_announced_without_the_option_or_a_model() {
    assert_eq!(PomRebuilder::new(config(false)).rebuildable_tiers(u64::MAX - 1), 0);
    assert_eq!(PomRebuilder::new(config(true)).rebuildable_tiers(u64::MAX - 1), 0);
}

#[test]
fn a_truncated_or_foreign_file_is_refused() {
    let dir = TestDir::new("refused");
    let path = dir.0.join("model.gguf");
    write_gguf(&path, TENSORS);
    let full = fs::read(&path).unwrap();
    assert_eq!(read_tensors(&mut io::Cursor::new(&full)).unwrap().len(), TENSORS.len());
    fs::write(&path, &full[..full.len() - 100]).unwrap();
    assert!(WeightFile::open(&path).is_err());
    fs::write(&path, b"not a model").unwrap();
    assert!(WeightFile::open(&path).is_err());
}

/// `KERYX_POM_MODEL=<gguf> cargo test --release -p keryx-p2p-flows real_model -- --ignored --nocapture`
#[test]
#[ignore = "needs a model file"]
fn real_model_proofs_verify() {
    use keryx_consensus_core::config::params::Lineup;
    let path = PathBuf::from(std::env::var("KERYX_POM_MODEL").expect("KERYX_POM_MODEL"));
    let start = Instant::now();
    let weights = WeightFile::open(&path).unwrap();
    println!("opened in {:?}", start.elapsed());
    let (index, tier, pads) = [Lineup::H18, Lineup::H19]
        .into_iter()
        .flat_map(|l| l.tiers().iter().enumerate().map(move |(i, t)| (i as u8, t, pom_v5_pad_tiles(i as u8, true, l))))
        .find(|(_, t, _)| t.root == *weights.root())
        .expect("not a model of the network");
    assert_eq!(tier.chunks, weights.n_chunks());
    let pad_seed = v5_pad_seed(index, &tier.model_id, &tier.root);
    let (mut times, mut bytes) = (Vec::new(), 0);
    for seed in 0..200u64 {
        let start = Instant::now();
        let (v4, final_state) =
            v5_prove_with(seed, index, tier.chunks, &pad_seed, pads, |t| weights.tile(t).map_err(PomRebuildError::from)).unwrap();
        times.push(start.elapsed());
        bytes += v4.approx_bytes();
        let verified = keryx_consensus_core::pom_v5::verify_pom_proof_v5(seed, &v4, &tier.root, tier.chunks, &pad_seed, pads);
        assert_eq!(verified, Ok(final_state));
    }
    times.sort();
    println!("tier {index}: {} KB per proof, median {:?}, p95 {:?}, max {:?}", bytes / 200_000, times[100], times[190], times[199]);
}

/// A block served without its proof over the wire comes back complete.
#[tokio::test]
#[ignore = "needs a model file"]
async fn real_model_completes_a_proofless_block() {
    use keryx_consensus_core::config::params::Lineup;
    use keryx_p2p_lib::{
        convert::{
            block::EncodedPomProof,
            header::{HeaderFormat, Versioned},
        },
        pb::BlockMessage,
    };
    let config = config(true);
    keryx_consensus_core::pom::init_private_inference_activation(config.private_inference_activation.daa_score());
    keryx_consensus_core::pom::init_h18_activation(config.h18_activation.daa_score());
    let daa_score = config.h18_activation.daa_score() + 10;
    let weights = Arc::new(WeightFile::open(&PathBuf::from(std::env::var("KERYX_POM_MODEL").unwrap())).unwrap());
    let index = Lineup::H18.tiers().iter().position(|t| t.root == *weights.root()).unwrap() as u8;
    let tier = &Lineup::H18.tiers()[index as usize];

    let rebuilder = Arc::new(PomRebuilder::new(config.clone()));
    rebuilder.models.write().push(weights.clone());
    assert_eq!(rebuilder.rebuildable_tiers(daa_score), 1 << index);

    let mut h = header(0);
    h.daa_score = daa_score;
    h.pom_tier = index;
    let pph = hash_override_nonce_time(&h, 0, 0).as_bytes();
    let seed = pom_block_seed_rewalk_era(&pph, h.timestamp, h.nonce, h.daa_score);
    let pads = pom_v5_pad_tiles(index, config.pad_margin_activation.is_active(daa_score), Lineup::H18);
    let pad_seed = v5_pad_seed(index, &tier.model_id, &tier.root);
    let (_, final_state) =
        v5_prove_with(seed, index, tier.chunks, &pad_seed, pads, |t| weights.tile(t).map_err(PomRebuildError::from)).unwrap();
    assert!(matches!(rebuilder.rebuild(&Arc::new(h.clone())).await, Err(PomRebuildError::StateMismatch)));
    assert_ne!(rebuilder.rebuildable_tiers(daa_score), 0, "a bad header does not cost the model");

    h.pom_final_state = final_state;
    h.finalize();
    let sent = Block::new(h, vec![Default::default()]);
    let wire: BlockMessage = (HeaderFormat::Compressed, EncodedPomProof::default(), &sent).into();
    let received: Block = Versioned(HeaderFormat::Compressed, wire).try_into().unwrap();
    assert!(rebuilder.lacks_proof(&received));
    let complete = received.clone().with_pom_proof(rebuilder.rebuild(&received.header).await.unwrap());
    assert!(!rebuilder.lacks_proof(&complete));
    verify_pom_proof_v5_container(
        seed,
        complete.pom_proof.as_ref().unwrap(),
        tier.chunks,
        &tier.root,
        &pad_seed,
        pads,
        &[0xff; 32],
        |s| pom_pow_value_h3(s, &pph),
    )
    .unwrap();
}
