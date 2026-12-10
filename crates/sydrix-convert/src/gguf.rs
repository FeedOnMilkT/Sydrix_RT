//! Minimal GGUF reader (v2/v3, little-endian): metadata key/values and the tensor table.
//! Tensor data is not copied; callers slice the memory map with [`GgufTensor::range`].
//!
//! Format reference: ggml `docs/gguf.md`. Array values (tokenizer vocab, merges) are skipped
//! and only their length is kept: the converter takes tokenizer files from the HF repo.

use std::collections::BTreeMap;
use std::ops::Range;

pub const MAGIC: [u8; 4] = *b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// ggml tensor types the converter knows by name and size (`ggml.h` `enum ggml_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    BF16,
    Other(u32),
}

impl GgmlType {
    pub const fn from_id(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            30 => Self::BF16,
            other => Self::Other(other),
        }
    }

    pub fn name(self) -> String {
        match self {
            Self::F32 => "F32".into(),
            Self::F16 => "F16".into(),
            Self::Q4_0 => "Q4_0".into(),
            Self::Q4_1 => "Q4_1".into(),
            Self::Q5_0 => "Q5_0".into(),
            Self::Q5_1 => "Q5_1".into(),
            Self::Q8_0 => "Q8_0".into(),
            Self::Q2K => "Q2_K".into(),
            Self::Q3K => "Q3_K".into(),
            Self::Q4K => "Q4_K".into(),
            Self::Q5K => "Q5_K".into(),
            Self::Q6K => "Q6_K".into(),
            Self::BF16 => "BF16".into(),
            Self::Other(id) => format!("ggml_type_{id}"),
        }
    }

    /// (elements per block, bytes per block) from ggml-common.h; `None` for unknown types.
    pub const fn block(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 | Self::BF16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Other(_) => None,
        }
    }
}

/// llama.cpp `general.file_type` (`enum llama_ftype`) as the usual quant label, e.g. `Q4_K_M`.
pub fn file_type_name(ftype: u64) -> String {
    let name = match ftype {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        32 => "BF16",
        38 => "MXFP4_MOE",
        _ => return format!("ftype_{ftype}"),
    };
    name.to_string()
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// All unsigned integer widths.
    U64(u64),
    /// All signed integer widths.
    I64(i64),
    /// f32 and f64.
    F64(f64),
    Bool(bool),
    Str(String),
    /// Contents skipped; element type id and length kept.
    Array {
        elem_type: u32,
        len: u64,
    },
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (innermost) dimension.
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Absolute byte range in the file.
    pub range: Range<usize>,
}

impl GgufTensor {
    /// Logical shape outermost-first (`[out, in]` for a matrix), the `.sdx` convention.
    pub fn shape(&self) -> Vec<usize> {
        self.dims.iter().rev().map(|&d| d as usize).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub kv: BTreeMap<String, GgufValue>,
    /// In file order.
    pub tensors: Vec<GgufTensor>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[error("bad GGUF file: {0}")]
pub struct GgufError(pub String);

fn err<T>(msg: impl Into<String>) -> Result<T, GgufError> {
    Err(GgufError(msg.into()))
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| GgufError(format!("truncated at byte {}", self.pos)))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut a = [0_u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn len(&mut self) -> Result<usize, GgufError> {
        let n = self.u64()?;
        usize::try_from(n).or_else(|_| err(format!("length {n} too large")))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let n = self.len()?;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).or_else(|_| err("string is not UTF-8"))
    }

    /// Fixed byte width of a scalar value type, `None` for string / array.
    fn scalar_width(t: u32) -> Option<usize> {
        match t {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn value(&mut self, t: u32) -> Result<GgufValue, GgufError> {
        Ok(match t {
            0 => GgufValue::U64(u64::from(self.array::<1>()?[0])),
            1 => GgufValue::I64(i64::from(i8::from_le_bytes(self.array()?))),
            2 => GgufValue::U64(u64::from(u16::from_le_bytes(self.array()?))),
            3 => GgufValue::I64(i64::from(i16::from_le_bytes(self.array()?))),
            4 => GgufValue::U64(u64::from(self.u32()?)),
            5 => GgufValue::I64(i64::from(i32::from_le_bytes(self.array()?))),
            6 => GgufValue::F64(f64::from(f32::from_le_bytes(self.array()?))),
            7 => GgufValue::Bool(self.array::<1>()?[0] != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()?;
                self.skip_array(elem_type, len)?;
                GgufValue::Array { elem_type, len }
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(i64::from_le_bytes(self.array()?)),
            12 => GgufValue::F64(f64::from_le_bytes(self.array()?)),
            other => return err(format!("unknown value type {other}")),
        })
    }

    fn skip_array(&mut self, elem_type: u32, len: u64) -> Result<(), GgufError> {
        let len = usize::try_from(len).or_else(|_| err("array too long"))?;
        if let Some(w) = Self::scalar_width(elem_type) {
            let bytes = len
                .checked_mul(w)
                .ok_or_else(|| GgufError("array too long".into()))?;
            self.take(bytes)?;
            return Ok(());
        }
        for _ in 0..len {
            match elem_type {
                8 => {
                    let n = self.len()?;
                    self.take(n)?;
                }
                9 => {
                    let inner = self.u32()?;
                    let n = self.u64()?;
                    self.skip_array(inner, n)?;
                }
                other => return err(format!("unknown array element type {other}")),
            }
        }
        Ok(())
    }
}

impl GgufFile {
    /// Parses the header and tensor table of a GGUF file held in `buf` (normally a memory map)
    /// and checks every tensor's data range lies inside `buf`.
    pub fn parse(buf: &[u8]) -> Result<Self, GgufError> {
        let mut c = Cursor { buf, pos: 0 };
        if c.take(4)? != MAGIC {
            return err("missing GGUF magic");
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return err(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            ));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;

        let mut kv = BTreeMap::new();
        for _ in 0..n_kv {
            let key = c.string()?;
            let t = c.u32()?;
            let value = c.value(t)?;
            if kv.insert(key.clone(), value).is_some() {
                return err(format!("duplicate key '{key}'"));
            }
        }
        let alignment = match kv.get("general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some(v) => v
                .as_u64()
                .filter(|a| a.is_power_of_two())
                .ok_or_else(|| GgufError("general.alignment must be a power of two".into()))?,
        };

        struct Raw {
            name: String,
            dims: Vec<u64>,
            ggml_type: GgmlType,
            offset: u64,
        }
        let mut raw = Vec::new();
        for _ in 0..n_tensors {
            let name = c.string()?;
            let n_dims = c.u32()?;
            if n_dims == 0 || n_dims > 4 {
                return err(format!("tensor '{name}': {n_dims} dims"));
            }
            let dims = (0..n_dims)
                .map(|_| c.u64())
                .collect::<Result<Vec<_>, _>>()?;
            let ggml_type = GgmlType::from_id(c.u32()?);
            let offset = c.u64()?;
            raw.push(Raw {
                name,
                dims,
                ggml_type,
                offset,
            });
        }
        let data_start = (c.pos as u64).div_ceil(alignment) * alignment;

        let mut tensors = Vec::with_capacity(raw.len());
        for r in raw {
            let bad = |why: &str| GgufError(format!("tensor '{}': {why}", r.name));
            let (block_elems, block_bytes) = r
                .ggml_type
                .block()
                .ok_or_else(|| bad(&format!("unknown ggml type {}", r.ggml_type.name())))?;
            let n = r
                .dims
                .iter()
                .try_fold(1_u64, |acc, &d| acc.checked_mul(d))
                .filter(|&n| n > 0)
                .ok_or_else(|| bad("empty or overflowing shape"))?;
            if r.dims[0] % block_elems != 0 {
                return Err(bad("row length is not a multiple of the block size"));
            }
            if r.offset % alignment != 0 {
                return Err(bad("data offset is not aligned"));
            }
            let bytes = (n / block_elems)
                .checked_mul(block_bytes)
                .ok_or_else(|| bad("size overflows"))?;
            let begin = data_start
                .checked_add(r.offset)
                .ok_or_else(|| bad("offset overflows"))?;
            let end = begin
                .checked_add(bytes)
                .filter(|&e| e <= buf.len() as u64)
                .ok_or_else(|| bad("data runs past the end of the file"))?;
            tensors.push(GgufTensor {
                name: r.name,
                dims: r.dims,
                ggml_type: r.ggml_type,
                range: begin as usize..end as usize,
            });
        }
        Ok(Self {
            version,
            alignment,
            kv,
            tensors,
        })
    }

    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }

    /// `general.architecture`, e.g. `qwen3`.
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture")?.as_str()
    }

    /// The quant label of the whole file (`general.file_type`), e.g. `Q8_0`.
    pub fn quant_label(&self) -> Option<String> {
        self.get("general.file_type")?.as_u64().map(file_type_name)
    }
}

/// Builds small GGUF files for tests here and in dependent crates (the converter itself never
/// writes GGUF).
#[doc(hidden)]
pub mod build {
    use super::GgmlType;

    pub enum Value {
        U32(u32),
        F32(f32),
        Str(String),
        StrArray(Vec<String>),
    }

    pub struct Tensor {
        pub name: String,
        /// ggml order (innermost first).
        pub dims: Vec<u64>,
        pub ggml_type: u32,
        pub data: Vec<u8>,
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    pub fn gguf(kv: &[(&str, Value)], tensors: &[Tensor]) -> Vec<u8> {
        const ALIGN: usize = 32;
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3_u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            put_str(&mut out, k);
            match v {
                Value::U32(x) => {
                    out.extend_from_slice(&4_u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Value::F32(x) => {
                    out.extend_from_slice(&6_u32.to_le_bytes());
                    out.extend_from_slice(&x.to_le_bytes());
                }
                Value::Str(s) => {
                    out.extend_from_slice(&8_u32.to_le_bytes());
                    put_str(&mut out, s);
                }
                Value::StrArray(items) => {
                    out.extend_from_slice(&9_u32.to_le_bytes());
                    out.extend_from_slice(&8_u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        put_str(&mut out, s);
                    }
                }
            }
        }
        let mut offset = 0_usize;
        let mut offsets = Vec::new();
        for t in tensors {
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ggml_type.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offsets.push(offset);
            offset = (offset + t.data.len()).div_ceil(ALIGN) * ALIGN;
        }
        out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
        let start = out.len();
        for (t, off) in tensors.iter().zip(offsets) {
            out.resize(start + off, 0);
            out.extend_from_slice(&t.data);
        }
        out
    }

    /// Encodes f32 values as Q8_0 blocks the way llama.cpp's reference quantizer does.
    pub fn q8_0(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for block in values.chunks(32) {
            let amax = block.iter().fold(0_f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d == 0.0 { 0.0 } else { 1.0 / d };
            out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
            out.extend(
                block
                    .iter()
                    .map(|v| ((v * id).round() as i8).to_le_bytes()[0]),
            );
        }
        out
    }

    /// `n_weights / 256` pseudo-random `Q4_K` or `Q6_K` blocks (deterministic in `seed`) with
    /// finite f16 scale fields. Not a quantization of anything: tests that only check the
    /// bit-exact re-layout need arbitrary valid blocks.
    pub fn k_blocks(t: GgmlType, n_weights: u64, seed: u64) -> Vec<u8> {
        let (bytes, f16_at): (usize, &[usize]) = match t {
            GgmlType::Q4K => (144, &[0, 2]),
            GgmlType::Q6K => (210, &[208]),
            _ => panic!("k_blocks: {} is not a K-quant handled here", t.name()),
        };
        let mut state = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut out = Vec::new();
        for b in 0..n_weights / 256 {
            let start = out.len();
            out.extend((0..bytes).map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 56) as u8
            }));
            for (k, &at) in f16_at.iter().enumerate() {
                let d = half::f16::from_f32(0.01 * (1.0 + b as f32 + k as f32));
                out[start + at..start + at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            }
        }
        out
    }

    pub const fn id(t: GgmlType) -> u32 {
        match t {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4K => 12,
            GgmlType::Q6K => 14,
            GgmlType::BF16 => 30,
            _ => u32::MAX,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::build::{Tensor, Value, gguf};
    use super::*;

    fn sample() -> Vec<u8> {
        gguf(
            &[
                ("general.architecture", Value::Str("qwen3".into())),
                ("general.file_type", Value::U32(7)),
                ("qwen3.rope.freq_base", Value::F32(1e6)),
                (
                    "tokenizer.ggml.tokens",
                    Value::StrArray(vec!["a".into(), "bc".into()]),
                ),
                ("qwen3.block_count", Value::U32(2)),
            ],
            &[
                Tensor {
                    name: "norm".into(),
                    dims: vec![3],
                    ggml_type: 0,
                    data: vec![0; 12],
                },
                Tensor {
                    name: "w".into(),
                    dims: vec![64, 2],
                    ggml_type: 8,
                    data: vec![7; 4 * 34],
                },
            ],
        )
    }

    #[test]
    fn parses_metadata_and_tensor_table() -> Result<(), GgufError> {
        let buf = sample();
        let f = GgufFile::parse(&buf)?;
        assert_eq!(f.version, 3);
        assert_eq!(f.architecture(), Some("qwen3"));
        assert_eq!(f.quant_label().as_deref(), Some("Q8_0"));
        assert_eq!(
            f.get("qwen3.block_count").and_then(GgufValue::as_u64),
            Some(2)
        );
        assert_eq!(
            f.get("qwen3.rope.freq_base").and_then(GgufValue::as_f64),
            Some(1e6)
        );
        assert_eq!(
            f.get("tokenizer.ggml.tokens"),
            Some(&GgufValue::Array {
                elem_type: 8,
                len: 2
            })
        );
        assert_eq!(f.tensors.len(), 2);
        let w = &f.tensors[1];
        assert_eq!(w.ggml_type, GgmlType::Q8_0);
        assert_eq!(w.shape(), vec![2, 64]);
        assert_eq!(w.range.len(), 4 * 34);
        assert_eq!(w.range.start % 32, 0);
        assert!(buf[w.range.clone()].iter().all(|&b| b == 7));
        Ok(())
    }

    #[test]
    fn rejects_truncation_and_garbage() {
        let buf = sample();
        assert!(GgufFile::parse(&buf[..buf.len() - 1]).is_err());
        assert!(GgufFile::parse(&buf[..40]).is_err());
        let mut bad = buf.clone();
        bad[0] = b'X';
        assert_eq!(
            GgufFile::parse(&bad),
            Err(GgufError("missing GGUF magic".into()))
        );
        let mut v1 = buf;
        v1[4] = 1;
        assert!(GgufFile::parse(&v1).is_err());
    }
}
