//! The fixed `.sdx` v1 layout (docs/specs/sdx-format.md), Rust side: dtype table, writer and
//! header reader. `"SYDX"` | u32 version | u64 header_len | JSON header | zero pad to 64 KiB |
//! tensor blob. The C++ reader is engine/src/format/sdx_file.cpp.

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use xxhash_rust::xxh64::Xxh64;

pub const MAGIC: [u8; 4] = *b"SYDX";
pub const FORMAT_VERSION: u32 = 1;
pub const PREAMBLE_BYTES: u64 = 16;
pub const DATA_ALIGNMENT: u64 = 65536;
/// Tensor offsets and the planes inside a quantized tensor are 256-byte aligned (§1, §2.4).
pub const TENSOR_ALIGNMENT: u64 = 256;

#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("header serialization failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("header must be a JSON object")]
    HeaderNotObject,
    #[error("tensor '{name}': {reason}")]
    BadTensor { name: String, reason: String },
}

/// Layout of a written file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Written {
    pub header_bytes: u64,
    pub data_offset: u64,
}

pub const fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

/// Stored element formats (sdx-format.md §2.4). Every per-dtype fact lives in [`DTYPES`] and the
/// methods below only read that table. Adding a dtype = one variant here, one row in [`DTYPES`],
/// one row in sydrix-convert's GGUF table, and the engine kernels (ADR-005 A′).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    /// GGUF `Q8_0` re-laid out as planes (bit-exact, ADR-002).
    Q8_0,
    /// GGUF `Q4_K` re-laid out as planes (bit-exact, ADR-002).
    Q4K,
    /// GGUF `Q6_K` re-laid out as planes (bit-exact, ADR-002).
    Q6K,
    /// GGUF `Q5_0` re-laid out as planes (bit-exact, ADR-002).
    Q5_0,
    /// GGUF `Q5_K` re-laid out as planes (bit-exact, ADR-002). The newest come last: the order is
    /// the C++ `Dtype` order.
    Q5K,
}

/// Plane layout of a quantized dtype (§2.4): every row of a `[out, in]` tensor is cut into
/// groups of `group` weights, and each group contributes `bytes[i]` bytes to plane `i`. Plane 0
/// starts at offset 0, plane `i + 1` at the 256-aligned end of plane `i`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Planes {
    pub group: u64,
    pub bytes: &'static [u64],
}

/// How the elements of a dtype are stored in a `row_major` tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Fixed-size elements, with this many bytes each (f32, f16).
    Element(u64),
    Planes(Planes),
}

/// One row of [`DTYPES`]: the `.sdx`-level facts of a stored dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtypeInfo {
    pub dtype: Dtype,
    /// As written in the header's `dtype` field.
    pub name: &'static str,
    pub layout: Layout,
}

/// The dtype table, the Rust twin of `kDtypes` in engine/src/format/dtype.hpp. Rows follow the
/// [`Dtype`] declaration order, which [`Dtype::info`] relies on (checked at compile time below).
pub const DTYPES: &[DtypeInfo] = &[
    DtypeInfo {
        dtype: Dtype::F32,
        name: "f32",
        layout: Layout::Element(4),
    },
    DtypeInfo {
        dtype: Dtype::F16,
        name: "f16",
        layout: Layout::Element(2),
    },
    DtypeInfo {
        dtype: Dtype::Q8_0,
        name: "q8_0",
        // qs, scales
        layout: Layout::Planes(Planes {
            group: 32,
            bytes: &[32, 2],
        }),
    },
    DtypeInfo {
        dtype: Dtype::Q4K,
        name: "q4_k",
        // qs, scales (6-bit packed), dm (d, dmin)
        layout: Layout::Planes(Planes {
            group: 256,
            bytes: &[128, 12, 4],
        }),
    },
    DtypeInfo {
        dtype: Dtype::Q6K,
        name: "q6_k",
        // ql, qh, scales (int8), d
        layout: Layout::Planes(Planes {
            group: 256,
            bytes: &[128, 64, 16, 2],
        }),
    },
    DtypeInfo {
        dtype: Dtype::Q5_0,
        name: "q5_0",
        // qs (low 4 bits), qh (5th bits), scales
        layout: Layout::Planes(Planes {
            group: 32,
            bytes: &[16, 4, 2],
        }),
    },
    DtypeInfo {
        dtype: Dtype::Q5K,
        name: "q5_k",
        // qs (low 4 bits), qh (5th bits), scales (6-bit packed), dm (d, dmin)
        layout: Layout::Planes(Planes {
            group: 256,
            bytes: &[128, 32, 12, 4],
        }),
    },
];

// `Dtype::info` indexes DTYPES by discriminant, so a misordered row would silently answer for
// the wrong dtype. Catch that at compile time.
const _: () = {
    let mut i = 0;
    while i < DTYPES.len() {
        assert!(DTYPES[i].dtype as usize == i);
        i += 1;
    }
};

impl Dtype {
    /// The table row of this dtype.
    pub const fn info(self) -> &'static DtypeInfo {
        &DTYPES[self as usize]
    }

    /// Parses a header `dtype` name; `None` for names this version does not know.
    pub fn from_name(name: &str) -> Option<Dtype> {
        DTYPES.iter().find(|d| d.name == name).map(|d| d.dtype)
    }

    pub const fn as_str(self) -> &'static str {
        self.info().name
    }

    /// Plane layout of the quantized dtypes (sdx-format.md §2.4); `None` for f32 / f16.
    pub const fn planes(self) -> Option<Planes> {
        match self.info().layout {
            Layout::Planes(p) => Some(p),
            Layout::Element(_) => None,
        }
    }

    /// Byte size of a `row_major` tensor of this dtype, or `None` when the shape violates the
    /// rank / divisibility rules of §2.4 or the size overflows.
    pub fn tensor_bytes(self, shape: &[u64]) -> Option<u64> {
        if shape.is_empty() || shape.contains(&0) {
            return None;
        }
        let n = shape.iter().try_fold(1_u64, |acc, &d| acc.checked_mul(d))?;
        match (self.info().layout, shape) {
            (Layout::Element(size), [_] | [_, _]) => n.checked_mul(size),
            (Layout::Planes(p), &[rows, cols]) => {
                if cols % p.group != 0 {
                    return None;
                }
                let groups = rows.checked_mul(cols / p.group)?;
                let mut end = 0_u64;
                for (i, &b) in p.bytes.iter().enumerate() {
                    let start = if i == 0 {
                        0
                    } else {
                        align_up(end, TENSOR_ALIGNMENT)
                    };
                    end = start.checked_add(groups.checked_mul(b)?)?;
                }
                Some(end)
            }
            _ => None,
        }
    }
}

/// One tensor of a file written by [`write_streaming`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
}

/// Writes `header` (canonical, compact JSON) and `blob` as a `.sdx` file. Used for small
/// hand-made files in tests; real conversions go through [`write_streaming`].
pub fn write_file(
    path: &Path,
    header: &serde_json::Value,
    blob: &[u8],
) -> Result<Written, WriteError> {
    if !header.is_object() {
        return Err(WriteError::HeaderNotObject);
    }
    let header_json = serde_json::to_vec(header)?;
    let header_bytes = header_json.len() as u64;
    let data_offset = align_up(PREAMBLE_BYTES + header_bytes, DATA_ALIGNMENT);
    let padding = data_offset - PREAMBLE_BYTES - header_bytes;

    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_preamble(&mut out, header_bytes)?;
    out.write_all(&header_json)?;
    out.write_all(&vec![0_u8; padding as usize])?;
    out.write_all(blob)?;
    out.flush()?;
    Ok(Written {
        header_bytes,
        data_offset,
    })
}

fn write_preamble(out: &mut impl Write, header_bytes: u64) -> std::io::Result<()> {
    out.write_all(&MAGIC)?;
    out.write_all(&FORMAT_VERSION.to_le_bytes())?;
    out.write_all(&header_bytes.to_le_bytes())
}

/// Placeholder written before the data is hashed; same width as a real digest so the header
/// length (and therefore `data_offset`) does not change when the digests are patched in.
const HASH_PLACEHOLDER: &str = "0000000000000000";

fn header_with_tensors(
    base: &Map<String, Value>,
    tensors: &[TensorSpec],
    offsets: &[(u64, u64)],
    hashes: &[String],
) -> Result<Vec<u8>, WriteError> {
    let entries: Vec<Value> = tensors
        .iter()
        .zip(offsets)
        .zip(hashes)
        .map(|((t, &(offset, bytes)), hash)| {
            json!({
                "name": t.name,
                "dtype": t.dtype.as_str(),
                "shape": t.shape,
                "layout": "row_major",
                "offset": offset,
                "bytes": bytes,
                "xxh64": hash,
            })
        })
        .collect();
    let mut header = base.clone();
    header.insert("tensors".into(), Value::Array(entries));
    // serde_json's default Map is a BTreeMap: keys come out sorted, as §2.5 requires.
    Ok(serde_json::to_vec(&Value::Object(header))?)
}

/// Offset and size of every tensor in the blob, and where the blob ends.
fn layout(tensors: &[TensorSpec]) -> Result<(Vec<(u64, u64)>, u64), WriteError> {
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0_u64;
    for t in tensors {
        let bytes = t
            .dtype
            .tensor_bytes(&t.shape)
            .ok_or_else(|| WriteError::BadTensor {
                name: t.name.clone(),
                reason: format!("shape {:?} invalid for {}", t.shape, t.dtype.as_str()),
            })?;
        let offset = align_up(cursor, TENSOR_ALIGNMENT);
        offsets.push((offset, bytes));
        cursor = offset + bytes;
    }
    Ok((offsets, cursor))
}

/// A file with the header that [`write_streaming`] would write, but only a hole where the tensor
/// data goes (it takes no disk space) and zeros for the hashes. It tells a reader of the header
/// what the model is, so that what loading it would take can be worked out before the weights
/// exist; it holds no weights and is no model.
pub fn write_header_only(
    path: &Path,
    base: &Map<String, Value>,
    tensors: &[TensorSpec],
) -> Result<Written, WriteError> {
    let (offsets, blob_bytes) = layout(tensors)?;
    let hashes = vec![HASH_PLACEHOLDER.to_string(); tensors.len()];
    let header = header_with_tensors(base, tensors, &offsets, &hashes)?;
    let header_bytes = header.len() as u64;
    let data_offset = align_up(PREAMBLE_BYTES + header_bytes, DATA_ALIGNMENT);
    let file = std::fs::File::create(path)?;
    let mut out = std::io::BufWriter::new(file);
    write_preamble(&mut out, header_bytes)?;
    out.write_all(&header)?;
    out.flush()?;
    out.into_inner()
        .map_err(|e| e.into_error())?
        .set_len(data_offset + blob_bytes)?;
    Ok(Written {
        header_bytes,
        data_offset,
    })
}

/// Streams a `.sdx` file: `base` is the JSON header without `tensors`; `produce` returns the
/// stored bytes of each tensor in order (one tensor in memory at a time). Offsets are assigned
/// sequentially with 256-byte alignment, each tensor is hashed with XXH64 (seed 0), and the
/// file is written to `<path>.partial` and renamed only on success.
pub fn write_streaming<E, F>(
    path: &Path,
    base: &Map<String, Value>,
    tensors: &[TensorSpec],
    mut produce: F,
) -> Result<Written, E>
where
    E: From<WriteError>,
    F: FnMut(&TensorSpec) -> Result<Vec<u8>, E>,
{
    if base.contains_key("tensors") {
        return Err(WriteError::BadTensor {
            name: "tensors".into(),
            reason: "base header must not contain 'tensors'".into(),
        }
        .into());
    }
    let (offsets, _) = layout(tensors)?;

    let mut hashes = vec![HASH_PLACEHOLDER.to_string(); tensors.len()];
    let draft = header_with_tensors(base, tensors, &offsets, &hashes)?;
    let header_bytes = draft.len() as u64;
    let data_offset = align_up(PREAMBLE_BYTES + header_bytes, DATA_ALIGNMENT);

    let partial = PathBuf::from(format!("{}.partial", path.display()));
    let file = std::fs::File::create(&partial).map_err(WriteError::from)?;
    let mut out = std::io::BufWriter::with_capacity(8 << 20, file);
    let mut write = |out: &mut std::io::BufWriter<std::fs::File>| -> Result<(), E> {
        write_preamble(out, header_bytes).map_err(WriteError::from)?;
        out.write_all(&draft).map_err(WriteError::from)?;
        let mut pos = PREAMBLE_BYTES + header_bytes;
        for (i, t) in tensors.iter().enumerate() {
            let (offset, bytes) = offsets[i];
            let target = data_offset + offset;
            out.write_all(&vec![0_u8; (target - pos) as usize])
                .map_err(WriteError::from)?;
            let data = produce(t)?;
            if data.len() as u64 != bytes {
                return Err(WriteError::BadTensor {
                    name: t.name.clone(),
                    reason: format!("produced {} bytes, expected {bytes}", data.len()),
                }
                .into());
            }
            let mut hasher = Xxh64::new(0);
            hasher.update(&data);
            hashes[i] = format!("{:016x}", hasher.digest());
            out.write_all(&data).map_err(WriteError::from)?;
            pos = target + bytes;
        }
        let final_header = header_with_tensors(base, tensors, &offsets, &hashes)?;
        if final_header.len() != draft.len() {
            return Err(WriteError::BadTensor {
                name: "<header>".into(),
                reason: "header length changed after hashing".into(),
            }
            .into());
        }
        out.seek(SeekFrom::Start(PREAMBLE_BYTES))
            .map_err(WriteError::from)?;
        out.write_all(&final_header).map_err(WriteError::from)?;
        out.flush().map_err(WriteError::from)?;
        Ok(())
    };
    if let Err(e) = write(&mut out) {
        drop(out);
        let _ = std::fs::remove_file(&partial);
        return Err(e);
    }
    drop(out);
    std::fs::rename(&partial, path).map_err(WriteError::from)?;
    Ok(Written {
        header_bytes,
        data_offset,
    })
}

#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {reason}")]
    Format { path: PathBuf, reason: String },
}

/// Largest JSON header we accept (the C++ reader has the same bound, sdx-format.md §2.6).
const MAX_HEADER_BYTES: u64 = 64 << 20;

/// A parsed `.sdx` header (without the tensor data).
#[derive(Debug, Clone)]
pub struct Header {
    pub json: Value,
    /// Absolute file offset of the tensor blob.
    pub data_offset: u64,
}

/// One `tensors[]` entry (sdx-format.md §2.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Relative to the data blob.
    pub offset: u64,
    pub bytes: u64,
}

impl Header {
    pub fn model_id(&self) -> Option<&str> {
        self.json["model_id"].as_str()
    }

    pub fn tensors(&self) -> Vec<TensorEntry> {
        self.json["tensors"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(|e| {
                        Some(TensorEntry {
                            name: e["name"].as_str()?.to_string(),
                            dtype: e["dtype"].as_str()?.to_string(),
                            shape: serde_json::from_value(e["shape"].clone()).ok()?,
                            offset: e["offset"].as_u64()?,
                            bytes: e["bytes"].as_u64()?,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

/// Reads and checks the preamble and JSON header (not the tensor data, nor the deep checks of
/// sdx-format.md §2.6, which the engine does at load).
pub fn read_header(path: &Path) -> Result<Header, ReadError> {
    use std::io::Read;
    let io = |source| ReadError::Io {
        path: path.to_path_buf(),
        source,
    };
    let bad = |reason: String| ReadError::Format {
        path: path.to_path_buf(),
        reason,
    };
    let mut f = std::fs::File::open(path).map_err(io)?;
    let mut pre = [0u8; PREAMBLE_BYTES as usize];
    f.read_exact(&mut pre).map_err(io)?;
    if pre[0..4] != MAGIC {
        return Err(bad("not a .sdx file (bad magic)".into()));
    }
    let version = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
    if version != FORMAT_VERSION {
        return Err(bad(format!(
            "format_version {version}, expected {FORMAT_VERSION}"
        )));
    }
    let header_len = u64::from_le_bytes([
        pre[8], pre[9], pre[10], pre[11], pre[12], pre[13], pre[14], pre[15],
    ]);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(bad(format!("implausible header length {header_len}")));
    }
    let mut buf = vec![0u8; header_len as usize];
    f.read_exact(&mut buf).map_err(io)?;
    let json: Value = serde_json::from_slice(&buf).map_err(|e| bad(format!("header: {e}")))?;
    if !json.is_object() {
        return Err(bad("header is not a JSON object".into()));
    }
    Ok(Header {
        json,
        data_offset: align_up(PREAMBLE_BYTES + header_len, DATA_ALIGNMENT),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn tmp(name: &str) -> Result<PathBuf, std::io::Error> {
        let dir = std::env::temp_dir().join("sydrix-format-test");
        std::fs::create_dir_all(&dir)?;
        Ok(dir.join(name))
    }

    #[test]
    fn layout_is_aligned_and_little_endian() -> Result<(), Box<dyn std::error::Error>> {
        let path = tmp("layout.sdx")?;
        let written = write_file(&path, &serde_json::json!({"k": 1}), &[1, 2, 3])?;
        assert_eq!(written.data_offset % DATA_ALIGNMENT, 0);

        let mut bytes = Vec::new();
        std::fs::File::open(&path)?.read_to_end(&mut bytes)?;
        assert_eq!(&bytes[0..4], b"SYDX");
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into()?), FORMAT_VERSION);
        assert_eq!(
            u64::from_le_bytes(bytes[8..16].try_into()?),
            written.header_bytes
        );
        assert_eq!(&bytes[written.data_offset as usize..], &[1, 2, 3]);
        Ok(())
    }

    #[test]
    fn non_object_header_is_rejected() {
        let path = std::env::temp_dir().join("sydrix-convert-bad.sdx");
        assert!(matches!(
            write_file(&path, &serde_json::json!([1]), &[]),
            Err(WriteError::HeaderNotObject)
        ));
    }

    #[test]
    fn tensor_bytes_matches_spec() {
        // q8_0: qs 256 (already aligned) + 2 rows x 4 groups x 2 bytes; the Qwen3-0.6B
        // embedding is exactly as large as its GGUF block_q8_0 form (34 bytes per 32).
        assert_eq!(Dtype::Q8_0.tensor_bytes(&[2, 128]), Some(272));
        assert_eq!(Dtype::Q8_0.tensor_bytes(&[151936, 1024]), Some(165_306_368));
        assert_eq!(Dtype::Q8_0.tensor_bytes(&[2, 48]), None);
        // K-quants: one 256-weight super-block per row here, so planes need padding:
        // q4_k qs 2x128 = 256 | scales 24 -> pad to 512 | dm 8 = 520.
        assert_eq!(Dtype::Q4K.tensor_bytes(&[2, 256]), Some(520));
        // q6_k ql 256 | qh 128 -> 512 | scales 32 -> 768 | d 4 = 772.
        assert_eq!(Dtype::Q6K.tensor_bytes(&[2, 256]), Some(772));
        assert_eq!(Dtype::Q6K.tensor_bytes(&[2, 128]), None);
        // Big tensors keep the GGUF size: Q6_K is 210 bytes and Q4_K 144 bytes per 256.
        assert_eq!(
            Dtype::Q6K.tensor_bytes(&[151936, 1024]),
            Some(151936 * 4 * 210)
        );
        assert_eq!(Dtype::Q4K.tensor_bytes(&[4096, 1024]), Some(4096 * 4 * 144));
        // q5_0, [2, 64] = 4 groups: qs 64 | qh 16 at 256 | scales 8 at 512 -> 520.
        assert_eq!(Dtype::Q5_0.tensor_bytes(&[2, 64]), Some(520));
        assert_eq!(Dtype::Q5_0.tensor_bytes(&[2, 48]), None);
        // Big tensors keep the GGUF size: Q5_0 is 22 bytes per 32.
        assert_eq!(Dtype::Q5_0.tensor_bytes(&[2304, 896]), Some(2304 * 28 * 22));
        assert_eq!(Dtype::F16.tensor_bytes(&[4096, 1024]), Some(8_388_608));
        assert_eq!(Dtype::F32.tensor_bytes(&[1024]), Some(4096));
        assert_eq!(Dtype::Q4K.tensor_bytes(&[1024]), None);
        assert_eq!(Dtype::F16.tensor_bytes(&[1 << 40, 1 << 40]), None);
        assert_eq!(Dtype::F16.tensor_bytes(&[2, 2, 2]), None);
    }

    #[test]
    fn dtype_table_is_the_single_source() {
        const ALL: [Dtype; 7] = [
            Dtype::F32,
            Dtype::F16,
            Dtype::Q8_0,
            Dtype::Q4K,
            Dtype::Q6K,
            Dtype::Q5_0,
            Dtype::Q5K,
        ];
        assert_eq!(DTYPES.len(), ALL.len());
        for d in ALL {
            assert_eq!(d.info().dtype, d);
            assert_eq!(Dtype::from_name(d.as_str()), Some(d));
            assert_eq!(
                d.planes().is_some(),
                matches!(d.info().layout, Layout::Planes(_))
            );
        }
        // Names of dtypes this format no longer stores are rejected, not silently mapped.
        assert_eq!(Dtype::from_name("q8g128"), None);
        assert_eq!(Dtype::from_name("q4g64"), None);
        assert_eq!(Dtype::from_name("Q4_K"), None);
    }

    #[test]
    fn streaming_writer_places_hashes_and_aligns() -> Result<(), Box<dyn std::error::Error>> {
        let path = tmp("stream.sdx")?;
        let tensors = vec![
            TensorSpec {
                name: "a".into(),
                dtype: Dtype::F32,
                shape: vec![3],
            },
            TensorSpec {
                name: "b".into(),
                dtype: Dtype::F16,
                shape: vec![2, 5],
            },
        ];
        let mut base = Map::new();
        base.insert("format".into(), json!("sdx"));
        let written = write_streaming::<WriteError, _>(&path, &base, &tensors, |t| {
            let n = t.dtype.tensor_bytes(&t.shape).unwrap_or(0) as usize;
            Ok(vec![t.name.as_bytes()[0]; n])
        })?;

        let bytes = std::fs::read(&path)?;
        let header: Value = serde_json::from_slice(
            &bytes[PREAMBLE_BYTES as usize..(PREAMBLE_BYTES + written.header_bytes) as usize],
        )?;
        let entries = header["tensors"].as_array().ok_or("no tensors")?;
        assert_eq!(entries[0]["offset"], 0);
        assert_eq!(entries[1]["offset"], 256);
        for (entry, fill) in entries.iter().zip(*b"ab") {
            let off = written.data_offset + entry["offset"].as_u64().ok_or("offset")?;
            let len = entry["bytes"].as_u64().ok_or("bytes")?;
            let data = &bytes[off as usize..(off + len) as usize];
            assert!(data.iter().all(|&b| b == fill));
            let expect = format!("{:016x}", xxhash_rust::xxh64::xxh64(data, 0));
            assert_eq!(entry["xxh64"], expect.as_str());
        }
        assert!(!PathBuf::from(format!("{}.partial", path.display())).exists());
        Ok(())
    }

    #[test]
    fn streaming_writer_rejects_wrong_size_and_cleans_up() -> Result<(), Box<dyn std::error::Error>>
    {
        let path = tmp("stream-bad.sdx")?;
        let _ = std::fs::remove_file(&path);
        let tensors = vec![TensorSpec {
            name: "a".into(),
            dtype: Dtype::F32,
            shape: vec![4],
        }];
        let result =
            write_streaming::<WriteError, _>(&path, &Map::new(), &tensors, |_| Ok(vec![0; 3]));
        assert!(matches!(result, Err(WriteError::BadTensor { .. })));
        assert!(!path.exists());
        assert!(!PathBuf::from(format!("{}.partial", path.display())).exists());
        Ok(())
    }

    #[test]
    fn header_reader_round_trips() -> Result<(), Box<dyn std::error::Error>> {
        let path = tmp("read.sdx")?;
        let header = json!({"model_id": "m", "tensors": [
            {"name": "w", "dtype": "f32", "shape": [2], "offset": 0, "bytes": 8}
        ]});
        let written = write_file(&path, &header, &[0u8; 8])?;
        let h = read_header(&path)?;
        assert_eq!(h.model_id(), Some("m"));
        assert_eq!(h.data_offset, written.data_offset);
        assert_eq!(h.tensors().first().map(|t| t.shape.clone()), Some(vec![2]));
        std::fs::write(&path, b"NOPE0000000000000000")?;
        assert!(read_header(&path).is_err());
        Ok(())
    }
}
