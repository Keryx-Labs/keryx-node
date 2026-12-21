//! Tensor directory of a GGUF file: where each tensor's bytes are, in the order the weight tree uses.

use std::io::{self, Read, Seek, SeekFrom};

const GGUF_MAGIC: u32 = 0x4655_4747;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_COUNT: u64 = 1_000_000;
const MAX_STRING_LEN: u64 = 64 * 1024 * 1024;
const MAX_ARRAY_DEPTH: u32 = 4;

/// Byte range of one tensor in the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRange {
    pub name: String,
    pub offset: u64,
    pub len: u64,
}

fn bad(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("GGUF: {}", msg.into()))
}

/// `(elements per block, bytes per block)` of a GGML type.
fn type_layout(dtype: u32) -> io::Result<(u64, u64)> {
    Ok(match dtype {
        0 => (1, 4),
        1 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        25 => (1, 2),
        26 => (1, 4),
        27 => (1, 8),
        28 => (1, 8),
        29 => (256, 56),
        30 => (1, 2),
        other => return Err(bad(format!("unsupported tensor type {other}"))),
    })
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(r: &mut impl Read) -> io::Result<String> {
    let len = read_u64(r)?;
    if len > MAX_STRING_LEN {
        return Err(bad("string too long"));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| bad("string is not UTF-8"))
}

/// Skips one metadata value and returns it when it is a `u32` or `u64`.
fn skip_value<R: Read + Seek>(r: &mut R, value_type: u32, depth: u32) -> io::Result<Option<u64>> {
    let fixed = |t: u32| match t {
        0 | 1 | 7 => Some(1u64),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };
    match value_type {
        4 => Ok(Some(read_u32(r)? as u64)),
        10 => Ok(Some(read_u64(r)?)),
        8 => read_string(r).map(|_| None),
        9 if depth < MAX_ARRAY_DEPTH => {
            let element_type = read_u32(r)?;
            let n = read_u64(r)?;
            if let Some(size) = fixed(element_type) {
                let bytes = n.checked_mul(size).and_then(|b| i64::try_from(b).ok()).ok_or_else(|| bad("array too long"))?;
                r.seek(SeekFrom::Current(bytes))?;
            } else {
                for _ in 0..n {
                    skip_value(r, element_type, depth + 1)?;
                }
            }
            Ok(None)
        }
        t => {
            let size = fixed(t).ok_or_else(|| bad(format!("unsupported metadata type {t}")))?;
            r.seek(SeekFrom::Current(size as i64))?;
            Ok(None)
        }
    }
}

/// Tensors of the GGUF in `r`, sorted by name, with absolute offsets.
pub fn read_tensors<R: Read + Seek>(r: &mut R) -> io::Result<Vec<TensorRange>> {
    r.seek(SeekFrom::Start(0))?;
    if read_u32(r)? != GGUF_MAGIC {
        return Err(bad("bad magic"));
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        return Err(bad(format!("unsupported version {version}")));
    }
    let (n_tensors, n_kv) = (read_u64(r)?, read_u64(r)?);
    if n_tensors > MAX_COUNT || n_kv > MAX_COUNT {
        return Err(bad("unreasonable header"));
    }
    let mut alignment = DEFAULT_ALIGNMENT;
    for _ in 0..n_kv {
        let key = read_string(r)?;
        let value_type = read_u32(r)?;
        if let Some(v) = skip_value(r, value_type, 0)?
            && key == "general.alignment"
            && v > 0
        {
            alignment = v;
        }
    }
    let mut tensors = Vec::new();
    for _ in 0..n_tensors {
        let name = read_string(r)?;
        let n_dims = read_u32(r)?;
        if n_dims > 8 {
            return Err(bad(format!("tensor {name} has {n_dims} dimensions")));
        }
        let (mut elements, mut row) = (1u64, 1u64);
        for d in 0..n_dims {
            let ne = read_u64(r)?;
            if d == 0 {
                row = ne;
            }
            elements = elements.checked_mul(ne).ok_or_else(|| bad(format!("tensor {name} is too large")))?;
        }
        let (block, block_bytes) = type_layout(read_u32(r)?)?;
        let offset = read_u64(r)?;
        if !row.is_multiple_of(block) {
            return Err(bad(format!("tensor {name} has a partial block")));
        }
        let len = (elements / block).checked_mul(block_bytes).ok_or_else(|| bad(format!("tensor {name} is too large")))?;
        tensors.push(TensorRange { name, offset, len });
    }
    let data = r.stream_position()?.checked_next_multiple_of(alignment).ok_or_else(|| bad("bad alignment"))?;
    for t in tensors.iter_mut() {
        t.offset = t.offset.checked_add(data).ok_or_else(|| bad("bad tensor offset"))?;
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tensors)
}
