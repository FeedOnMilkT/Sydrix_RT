//! Writer for the fixed `.sdx` v1 layout (docs/specs/sdx-format.md):
//! `"SYDX"` | u32 version | u64 header_len | JSON header | zero pad to 64 KiB | tensor blob.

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

/// Stored element formats (sdx-format.md §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    Q8G128,
    Q4G64,
}

impl Dtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F16 => "f16",
            Dtype::Q8G128 => "q8g128",
            Dtype::Q4G64 => "q4g64",
        }
    }

    /// Byte size of a `row_major` tensor of this dtype, or `None` when the shape violates the
    /// rank / divisibility rules of §2.4 or the size overflows.
    pub fn tensor_bytes(self, shape: &[u64]) -> Option<u64> {
        if shape.is_empty() || shape.contains(&0) {
            return None;
        }
        let n = shape.iter().try_fold(1_u64, |acc, &d| acc.checked_mul(d))?;
        match self {
            Dtype::F32 | Dtype::F16 if shape.len() <= 2 => {
                n.checked_mul(if self == Dtype::F32 { 4 } else { 2 })
            }
            Dtype::Q8G128 | Dtype::Q4G64 if shape.len() == 2 => {
                let (rows, cols) = (shape[0], shape[1]);
                let group = if self == Dtype::Q8G128 { 128 } else { 64 };
                if cols % group != 0 {
                    return None;
                }
                let plane = rows.checked_mul(cols / group)?.checked_mul(2)?;
                if self == Dtype::Q8G128 {
                    align_up(n, TENSOR_ALIGNMENT).checked_add(plane)
                } else {
                    let scales = align_up(n / 2, TENSOR_ALIGNMENT);
                    let biases = scales.checked_add(align_up(plane, TENSOR_ALIGNMENT))?;
                    biases.checked_add(plane)
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn tmp(name: &str) -> Result<PathBuf, std::io::Error> {
        let dir = std::env::temp_dir().join("sydrix-convert-test");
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
        // Same numbers as engine/tests/test_sdx_file.cpp and sdx-format.md §2.1.
        assert_eq!(Dtype::Q4G64.tensor_bytes(&[151936, 1024]), Some(87_515_136));
        assert_eq!(Dtype::Q4G64.tensor_bytes(&[2, 128]), Some(520));
        assert_eq!(Dtype::Q8G128.tensor_bytes(&[2, 128]), Some(260));
        assert_eq!(Dtype::F16.tensor_bytes(&[4096, 1024]), Some(8_388_608));
        assert_eq!(Dtype::F32.tensor_bytes(&[1024]), Some(4096));
        assert_eq!(Dtype::Q8G128.tensor_bytes(&[1024]), None);
        assert_eq!(Dtype::Q4G64.tensor_bytes(&[8, 96]), None);
        assert_eq!(Dtype::F16.tensor_bytes(&[1 << 40, 1 << 40]), None);
        assert_eq!(Dtype::F16.tensor_bytes(&[2, 2, 2]), None);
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
}
