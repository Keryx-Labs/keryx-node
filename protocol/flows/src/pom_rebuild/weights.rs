//! Weight file of one model, with the upper part of its Merkle tree kept next to it.

use super::gguf::read_tensors;
use keryx_consensus_core::{
    pom::{blake, hash_pair, verify_merkle},
    pom_v4::{POM_V4_CHUNK_BYTES, POM_V4_TILE_BYTES, POM_V4_TILE_CHUNKS, v4_n_tiles, v4_tile_subtree_root},
};
use std::{
    fs::{self, File},
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

type Node = [u8; 32];

const NODE_BYTES: u64 = 32;
/// Lowest tree level stored on disk; the levels below are folded from the weights.
const GROUP_LEVEL: u32 = 8;
const GROUP_CHUNKS: u64 = 1 << GROUP_LEVEL;
const GROUP_TILES: u64 = GROUP_CHUNKS / POM_V4_TILE_CHUNKS;
const TILE_LEVEL: u32 = POM_V4_TILE_CHUNKS.trailing_zeros();
/// Levels up to this width are kept in memory.
const MAX_CACHED_NODES: u64 = 1 << 16;

const TREE_MAGIC: [u8; 8] = *b"KRXPOMT1";
const TREE_HEADER_BYTES: u64 = 64;

struct Level {
    offset: u64,
    len: u64,
    cached: Option<Vec<Node>>,
}

/// A model file able to produce any weight tile with its Merkle path.
pub struct WeightFile {
    file: File,
    /// `(first chunk, file offset)` of each tensor, in tree order.
    segments: Vec<(u64, u64)>,
    n_chunks: u64,
    tree: File,
    levels: Vec<Level>,
    root: Node,
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0;
    while done < buf.len() {
        match std::os::windows::fs::FileExt::seek_read(file, &mut buf[done..], offset + done as u64)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => done += n,
        }
    }
    Ok(())
}

/// Folds a level into its parent, pairing an odd tail with itself.
fn fold(level: &mut Vec<Node>) {
    let parents = level.len().div_ceil(2);
    for i in 0..parents {
        let left = level[2 * i];
        let right = level.get(2 * i + 1).copied().unwrap_or(left);
        level[i] = hash_pair(&left, &right);
    }
    level.truncate(parents);
}

fn group_node(bytes: &[u8]) -> Node {
    let mut level: Vec<Node> = bytes.chunks_exact(POM_V4_CHUNK_BYTES).map(blake).collect();
    for _ in 0..GROUP_LEVEL {
        fold(&mut level);
    }
    level[0]
}

/// Chunks of the model at `path`, without reading its weights.
pub fn count_chunks(path: &Path) -> io::Result<u64> {
    layout(&File::open(path)?).map(|(_, n)| n)
}

fn layout(file: &File) -> io::Result<(Vec<(u64, u64)>, u64)> {
    let file_len = file.metadata()?.len();
    let mut segments = Vec::new();
    let mut n_chunks = 0u64;
    for t in read_tensors(&mut BufReader::new(file))? {
        if t.offset.checked_add(t.len).is_none_or(|end| end > file_len) {
            return Err(invalid("GGUF: truncated file"));
        }
        let chunks = t.len / POM_V4_CHUNK_BYTES as u64;
        if chunks > 0 {
            segments.push((n_chunks, t.offset));
            n_chunks += chunks;
        }
    }
    Ok((segments, n_chunks))
}

fn read_chunks(file: &File, segments: &[(u64, u64)], n_chunks: u64, first: u64, buf: &mut [u8]) -> io::Result<()> {
    let chunk_bytes = POM_V4_CHUNK_BYTES as u64;
    let (mut chunk, mut done) = (first, 0usize);
    let mut s = segments.partition_point(|&(start, _)| start <= first).saturating_sub(1);
    while done < buf.len() {
        let &(start, offset) = segments.get(s).ok_or_else(|| invalid("chunk out of range"))?;
        let end = segments.get(s + 1).map_or(n_chunks, |&(next, _)| next);
        let take = ((end.saturating_sub(chunk) * chunk_bytes) as usize).min(buf.len() - done);
        read_at(file, &mut buf[done..done + take], offset + (chunk - start) * chunk_bytes)?;
        done += take;
        chunk += take as u64 / chunk_bytes;
        s += 1;
    }
    Ok(())
}

/// `(offset, width)` of each stored level, the root last.
fn level_layout(n_chunks: u64) -> Vec<(u64, u64)> {
    let mut len = n_chunks.div_ceil(GROUP_CHUNKS);
    let mut offset = TREE_HEADER_BYTES;
    let mut out = vec![(offset, len)];
    while len > 1 {
        offset += len * NODE_BYTES;
        len = len.div_ceil(2);
        out.push((offset, len));
    }
    out
}

fn tree_header(file: &File, n_chunks: u64, root: &Node) -> io::Result<[u8; TREE_HEADER_BYTES as usize]> {
    let meta = file.metadata()?;
    let modified = meta.modified()?.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut out = [0u8; TREE_HEADER_BYTES as usize];
    out[..8].copy_from_slice(&TREE_MAGIC);
    out[8..16].copy_from_slice(&n_chunks.to_le_bytes());
    out[16..24].copy_from_slice(&meta.len().to_le_bytes());
    out[24..32].copy_from_slice(&modified.to_le_bytes());
    out[32..].copy_from_slice(root);
    Ok(out)
}

fn read_nodes(tree: &File, offset: u64, len: u64) -> io::Result<Vec<Node>> {
    let mut bytes = vec![0u8; (len * NODE_BYTES) as usize];
    read_at(tree, &mut bytes, offset)?;
    Ok(bytes.chunks_exact(NODE_BYTES as usize).map(|n| n.try_into().unwrap()).collect())
}

/// Root of the stored tree, when every level folds into the next and the tree belongs to `file`.
fn check_tree(tree: &File, file: &File, n_chunks: u64) -> io::Result<Node> {
    let levels = level_layout(n_chunks);
    let &(root_offset, _) = levels.last().unwrap();
    if tree.metadata()?.len() != root_offset + NODE_BYTES {
        return Err(invalid("weight tree has the wrong size"));
    }
    let mut nodes = read_nodes(tree, levels[0].0, levels[0].1)?;
    for &(offset, len) in &levels[1..] {
        fold(&mut nodes);
        if read_nodes(tree, offset, len)? != nodes {
            return Err(invalid("weight tree is corrupted"));
        }
    }
    let mut header = [0u8; TREE_HEADER_BYTES as usize];
    read_at(tree, &mut header, 0)?;
    if header != tree_header(file, n_chunks, &nodes[0])? {
        return Err(invalid("weight tree belongs to another file"));
    }
    Ok(nodes[0])
}

fn build_tree(file: &File, segments: &[(u64, u64)], n_chunks: u64, tree_path: &Path) -> io::Result<()> {
    const SLAB_GROUPS: u64 = 512;
    let mut nodes: Vec<Node> = Vec::with_capacity(n_chunks.div_ceil(GROUP_CHUNKS) as usize);
    let mut slab = vec![0u8; (SLAB_GROUPS * GROUP_CHUNKS) as usize * POM_V4_CHUNK_BYTES];
    let mut chunk = 0;
    while chunk < n_chunks {
        let take = (SLAB_GROUPS * GROUP_CHUNKS).min(n_chunks - chunk);
        let buf = &mut slab[..take as usize * POM_V4_CHUNK_BYTES];
        read_chunks(file, segments, n_chunks, chunk, buf)?;
        nodes.extend(buf.chunks(GROUP_CHUNKS as usize * POM_V4_CHUNK_BYTES).map(group_node));
        chunk += take;
    }

    let mut building = tree_path.as_os_str().to_owned();
    building.push(".building");
    let building = PathBuf::from(building);
    let mut out = BufWriter::new(File::create(&building)?);
    out.write_all(&[0u8; TREE_HEADER_BYTES as usize])?;
    loop {
        out.write_all(nodes.as_flattened())?;
        if nodes.len() == 1 {
            break;
        }
        fold(&mut nodes);
    }
    let mut out = out.into_inner().map_err(|e| e.into_error())?;
    io::Seek::rewind(&mut out)?;
    out.write_all(&tree_header(file, n_chunks, &nodes[0])?)?;
    out.sync_all()?;
    drop(out);
    fs::rename(&building, tree_path)
}

impl WeightFile {
    /// Opens the model at `path`, building its tree file on first use.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let (segments, n_chunks) = layout(&file)?;
        if n_chunks <= GROUP_CHUNKS {
            return Err(invalid("model is too small"));
        }
        let mut tree_path = path.as_os_str().to_owned();
        tree_path.push(".pom-tree");
        let tree_path = PathBuf::from(tree_path);
        let open_tree = || -> io::Result<(File, Node)> {
            let tree = File::open(&tree_path)?;
            let root = check_tree(&tree, &file, n_chunks)?;
            Ok((tree, root))
        };
        let (tree, root) = match open_tree() {
            Ok(found) => found,
            Err(_) => {
                build_tree(&file, &segments, n_chunks, &tree_path)?;
                open_tree()?
            }
        };
        let levels = level_layout(n_chunks)
            .into_iter()
            .map(|(offset, len)| {
                let cached = if len <= MAX_CACHED_NODES { Some(read_nodes(&tree, offset, len)?) } else { None };
                Ok(Level { offset, len, cached })
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self { file, segments, n_chunks, tree, levels, root })
    }

    pub fn root(&self) -> &Node {
        &self.root
    }

    pub fn n_chunks(&self) -> u64 {
        self.n_chunks
    }

    fn node(&self, level: &Level, index: u64) -> io::Result<Node> {
        if let Some(nodes) = &level.cached {
            return Ok(nodes[index as usize]);
        }
        let mut node = [0u8; NODE_BYTES as usize];
        read_at(&self.tree, &mut node, level.offset + index * NODE_BYTES)?;
        Ok(node)
    }

    /// Weight tile `tile` and its Merkle path up to the root.
    pub fn tile(&self, tile: u64) -> io::Result<(Vec<u8>, Vec<Node>)> {
        if tile >= v4_n_tiles(self.n_chunks) {
            return Err(invalid("tile out of range"));
        }
        let first = tile / GROUP_TILES * GROUP_CHUNKS;
        let chunks = GROUP_CHUNKS.min(self.n_chunks - first) as usize;
        let mut group = vec![0u8; chunks * POM_V4_CHUNK_BYTES];
        read_chunks(&self.file, &self.segments, self.n_chunks, first, &mut group)?;

        let mut nodes: Vec<Node> = group.chunks_exact(POM_V4_CHUNK_BYTES).map(blake).collect();
        for _ in 0..TILE_LEVEL {
            fold(&mut nodes);
        }
        let mut path = Vec::with_capacity(32);
        let mut index = (tile % GROUP_TILES) as usize;
        for _ in TILE_LEVEL..GROUP_LEVEL {
            path.push(nodes.get(index ^ 1).copied().unwrap_or(nodes[index]));
            fold(&mut nodes);
            index >>= 1;
        }
        let mut index = tile / GROUP_TILES;
        for level in &self.levels[..self.levels.len() - 1] {
            let sibling = if index ^ 1 < level.len { index ^ 1 } else { index };
            path.push(self.node(level, sibling)?);
            index >>= 1;
        }

        let at = (tile % GROUP_TILES) as usize * POM_V4_TILE_BYTES;
        let bytes = group[at..at + POM_V4_TILE_BYTES].to_vec();
        if !verify_merkle(v4_tile_subtree_root(&bytes), tile, &path, &self.root) {
            return Err(invalid("weights changed on disk"));
        }
        Ok((bytes, path))
    }
}
