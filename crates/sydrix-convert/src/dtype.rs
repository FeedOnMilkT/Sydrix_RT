//! From GGUF tensor types to stored `.sdx` dtypes (sdx-format.md §2.4), all lossless: 1-D
//! tensors widened to f32, F16 matrices copied, quant blocks re-laid out into planes.

use half::{bf16, f16};

use crate::gguf::GgmlType;
use crate::sdx::Dtype;
use crate::source::SrcType;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DtypeError {
    #[error("unsupported source type {0} here (expected BF16, F16 or F32)")]
    Unsupported(SrcType),
    #[error("source byte length {len} is not a whole number of {block}-byte quant blocks")]
    RaggedBlocks { len: usize, block: usize },
    #[error("quant block {block} has a non-finite f16 scale")]
    BadScale { block: usize },
    #[error("{0:?} is not stored from GGUF quant blocks")]
    NotBlocked(Dtype),
    #[error("source byte length {len} is not a multiple of the element size {elem}")]
    Ragged { len: usize, elem: usize },
}

fn elem_size(dtype: SrcType) -> Result<usize, DtypeError> {
    match dtype {
        SrcType::BF16 | SrcType::F16 => Ok(2),
        SrcType::F32 => Ok(4),
        other => Err(DtypeError::Unsupported(other)),
    }
}

/// Where the bytes of each `.sdx` plane sit inside one GGUF block (`ggml-common.h`), in plane
/// order of [`Dtype::planes`], plus the offsets of the block's f16 scale fields.
struct BlockMap {
    bytes: usize,
    /// (offset, length) inside the block, one entry per plane.
    fields: &'static [(usize, usize)],
    f16_at: &'static [usize],
}

const fn block_map(dtype: Dtype) -> Option<BlockMap> {
    match dtype {
        // block_q8_0: f16 d | i8 qs[32]
        Dtype::Q8_0 => Some(BlockMap {
            bytes: 34,
            fields: &[(2, 32), (0, 2)],
            f16_at: &[0],
        }),
        // block_q4_K: f16 d | f16 dmin | u8 scales[12] | u8 qs[128]
        Dtype::Q4K => Some(BlockMap {
            bytes: 144,
            fields: &[(16, 128), (4, 12), (0, 4)],
            f16_at: &[0, 2],
        }),
        // block_q6_K: u8 ql[128] | u8 qh[64] | i8 scales[16] | f16 d
        Dtype::Q6K => Some(BlockMap {
            bytes: 210,
            fields: &[(0, 128), (128, 64), (192, 16), (208, 2)],
            f16_at: &[208],
        }),
        _ => None,
    }
}

/// The GGUF tensor type stored losslessly as `dtype`, if any.
pub const fn gguf_source(dtype: Dtype) -> Option<SrcType> {
    match dtype {
        Dtype::Q8_0 => Some(SrcType::Q8_0),
        Dtype::Q4K => Some(SrcType::Ggml(GgmlType::Q4K)),
        Dtype::Q6K => Some(SrcType::Ggml(GgmlType::Q6K)),
        _ => None,
    }
}

/// Splits GGUF quant blocks of the type stored as `dtype` (`q8_0`, `q4_k`, `q6_k`) into the
/// `.sdx` planes of sdx-format.md §2.4, appending to `planes` (one `Vec` per plane) in source
/// order. Bit-exact: every byte is copied unchanged, so a row-major `[out, in]` source yields
/// planes of `[out][in / group · bytes]`. Rejects non-finite f16 scales.
pub fn split_blocks(dtype: Dtype, bytes: &[u8], planes: &mut [Vec<u8>]) -> Result<(), DtypeError> {
    let map = block_map(dtype).ok_or(DtypeError::NotBlocked(dtype))?;
    assert_eq!(
        planes.len(),
        map.fields.len(),
        "one Vec per {dtype:?} plane"
    );
    if !bytes.len().is_multiple_of(map.bytes) {
        return Err(DtypeError::RaggedBlocks {
            len: bytes.len(),
            block: map.bytes,
        });
    }
    let blocks = bytes.len() / map.bytes;
    for (plane, &(_, len)) in planes.iter_mut().zip(map.fields) {
        plane.reserve(blocks * len);
    }
    for (i, b) in bytes.chunks_exact(map.bytes).enumerate() {
        for &at in map.f16_at {
            if !f16::from_bits(u16::from_le_bytes([b[at], b[at + 1]])).is_finite() {
                return Err(DtypeError::BadScale { block: i });
            }
        }
        for (plane, &(off, len)) in planes.iter_mut().zip(map.fields) {
            plane.extend_from_slice(&b[off..off + len]);
        }
    }
    Ok(())
}

/// Decodes little-endian source elements to f32 (exact for all three source dtypes) and feeds
/// them to `sink` in order.
fn for_each_f32(
    dtype: SrcType,
    bytes: &[u8],
    mut sink: impl FnMut(usize, f32) -> Result<(), DtypeError>,
) -> Result<(), DtypeError> {
    let elem = elem_size(dtype)?;
    if !bytes.len().is_multiple_of(elem) {
        return Err(DtypeError::Ragged {
            len: bytes.len(),
            elem,
        });
    }
    match dtype {
        SrcType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .try_for_each(|(i, c)| sink(i, bf16::from_bits(u16::from_le_bytes(*c)).to_f32())),
        SrcType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .try_for_each(|(i, c)| sink(i, f16::from_bits(u16::from_le_bytes(*c)).to_f32())),
        _ => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .try_for_each(|(i, c)| sink(i, f32::from_le_bytes(*c))),
    }
}

/// Number of elements in `bytes` of `dtype`.
pub fn element_count(dtype: SrcType, bytes: &[u8]) -> Result<usize, DtypeError> {
    Ok(bytes.len() / elem_size(dtype)?)
}

/// Appends `bytes` (source `dtype`) to `out` as little-endian f32 (always exact).
pub fn append_f32(dtype: SrcType, bytes: &[u8], out: &mut Vec<u8>) -> Result<(), DtypeError> {
    out.reserve(element_count(dtype, bytes)? * 4);
    for_each_f32(dtype, bytes, |_, value| {
        out.extend_from_slice(&value.to_le_bytes());
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
            .collect()
    }

    fn f16_values(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect()
    }

    #[test]
    fn f32_output_is_exact() -> Result<(), DtypeError> {
        let mut out = Vec::new();
        append_f32(SrcType::BF16, &bf16_bytes(&[1.5, -3.0]), &mut out)?;
        let back: Vec<f32> = out
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(back, vec![1.5, -3.0]);
        Ok(())
    }

    #[test]
    fn q8_0_blocks_split_into_planes() -> Result<(), DtypeError> {
        // Two blocks: scale 0.5 with q = 0..31, scale -2 with q = -1 each.
        let mut src = Vec::new();
        src.extend_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        src.extend((0..32_i8).map(|q| q.to_le_bytes()[0]));
        src.extend_from_slice(&f16::from_f32(-2.0).to_bits().to_le_bytes());
        src.extend([0xFF_u8; 32]);
        let mut planes = [Vec::new(), Vec::new()];
        split_blocks(Dtype::Q8_0, &src, &mut planes)?;
        let [qs, scales] = &planes;
        assert_eq!(qs.len(), 64);
        assert_eq!(qs[5], 5);
        assert_eq!(qs[40], 0xFF);
        assert_eq!(f16_values(scales), vec![0.5, -2.0]);

        assert!(matches!(
            split_blocks(Dtype::Q8_0, &src[..33], &mut planes),
            Err(DtypeError::RaggedBlocks { .. })
        ));
        let mut nan = src.clone();
        nan[34..36].copy_from_slice(&f16::NAN.to_bits().to_le_bytes());
        assert_eq!(
            split_blocks(Dtype::Q8_0, &nan, &mut planes),
            Err(DtypeError::BadScale { block: 1 })
        );
        Ok(())
    }

    #[test]
    fn k_quant_blocks_split_into_planes() -> Result<(), DtypeError> {
        // Byte k of each block is k % 251 (+1 in the second block); f16 fields set to 1.0.
        let one = f16::from_f32(1.0).to_bits().to_le_bytes();
        let block = |size: usize, f16_at: &[usize], salt: u8| {
            let mut b: Vec<u8> = (0..size).map(|k| (k % 251) as u8 + salt).collect();
            for &at in f16_at {
                b[at..at + 2].copy_from_slice(&one);
            }
            b
        };
        let q4: Vec<u8> = [block(144, &[0, 2], 0), block(144, &[0, 2], 1)].concat();
        let mut p = [Vec::new(), Vec::new(), Vec::new()];
        split_blocks(Dtype::Q4K, &q4, &mut p)?;
        assert_eq!(p[0], [&q4[16..144], &q4[160..288]].concat()); // qs
        assert_eq!(p[1], [&q4[4..16], &q4[148..160]].concat()); // scales
        assert_eq!(f16_values(&p[2]), vec![1.0; 4]); // d, dmin per block

        let q6: Vec<u8> = [block(210, &[208], 0), block(210, &[208], 1)].concat();
        let mut p = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        split_blocks(Dtype::Q6K, &q6, &mut p)?;
        assert_eq!(p[0], [&q6[0..128], &q6[210..338]].concat()); // ql
        assert_eq!(p[1], [&q6[128..192], &q6[338..402]].concat()); // qh
        assert_eq!(p[2], [&q6[192..208], &q6[402..418]].concat()); // scales
        assert_eq!(f16_values(&p[3]), vec![1.0; 2]); // d

        let mut inf = q4.clone();
        inf[146..148].copy_from_slice(&f16::INFINITY.to_bits().to_le_bytes()); // dmin, block 1
        let mut p = [Vec::new(), Vec::new(), Vec::new()];
        assert_eq!(
            split_blocks(Dtype::Q4K, &inf, &mut p),
            Err(DtypeError::BadScale { block: 1 })
        );
        assert_eq!(
            split_blocks(Dtype::F16, &q4, &mut p),
            Err(DtypeError::NotBlocked(Dtype::F16))
        );
        Ok(())
    }

    #[test]
    fn unsupported_and_ragged_inputs() {
        let mut out = Vec::new();
        assert_eq!(
            append_f32(SrcType::Q8_0, &[0], &mut out),
            Err(DtypeError::Unsupported(SrcType::Q8_0))
        );
        assert_eq!(
            append_f32(SrcType::BF16, &[0, 0, 0], &mut out),
            Err(DtypeError::Ragged { len: 3, elem: 2 })
        );
    }
}
