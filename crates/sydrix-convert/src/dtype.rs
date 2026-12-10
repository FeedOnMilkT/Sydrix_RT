//! Element conversion from safetensors source dtypes to stored `.sdx` dtypes
//! (sdx-format.md §2.4: f16 for matrices, f32 for 1-D tensors).

use half::{bf16, f16};
use safetensors::Dtype as SrcDtype;

/// Largest finite f16. Values beyond it are a conversion error, never silently clamped (§2.4).
const F16_MAX: f32 = 65504.0;
/// Smallest positive normal f16 (2^-14); nonzero values below it lose precision.
const F16_MIN_NORMAL: f32 = 6.103_515_6e-5;

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum DtypeError {
    #[error("unsupported source dtype {0:?} (expected BF16, F16 or F32)")]
    Unsupported(SrcDtype),
    #[error("source byte length {len} is not a multiple of the element size {elem}")]
    Ragged { len: usize, elem: usize },
    #[error("value {value} at element {index} does not fit in f16 (|x| > 65504 or not finite)")]
    F16Overflow { index: usize, value: f32 },
}

/// Precision loss counters for a bf16/f32 -> f16 conversion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct F16Stats {
    pub elements: u64,
    /// Nonzero values stored as f16 subnormals (reduced precision).
    pub subnormal: u64,
    /// Nonzero values that rounded to zero.
    pub flushed_to_zero: u64,
}

impl F16Stats {
    pub fn add(&mut self, other: &F16Stats) {
        self.elements += other.elements;
        self.subnormal += other.subnormal;
        self.flushed_to_zero += other.flushed_to_zero;
    }
}

fn elem_size(dtype: SrcDtype) -> Result<usize, DtypeError> {
    match dtype {
        SrcDtype::BF16 | SrcDtype::F16 => Ok(2),
        SrcDtype::F32 => Ok(4),
        other => Err(DtypeError::Unsupported(other)),
    }
}

/// Decodes little-endian source elements to f32 (exact for all three source dtypes) and feeds
/// them to `sink` in order.
fn for_each_f32(
    dtype: SrcDtype,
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
        SrcDtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .try_for_each(|(i, c)| sink(i, bf16::from_bits(u16::from_le_bytes(*c)).to_f32())),
        SrcDtype::F16 => bytes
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
pub fn element_count(dtype: SrcDtype, bytes: &[u8]) -> Result<usize, DtypeError> {
    Ok(bytes.len() / elem_size(dtype)?)
}

/// Appends `bytes` (source `dtype`) to `out` as little-endian f16, round-to-nearest-even.
pub fn append_f16(
    dtype: SrcDtype,
    bytes: &[u8],
    out: &mut Vec<u8>,
    stats: &mut F16Stats,
) -> Result<(), DtypeError> {
    out.reserve(element_count(dtype, bytes)? * 2);
    for_each_f32(dtype, bytes, |index, value| {
        if !value.is_finite() || value.abs() > F16_MAX {
            return Err(DtypeError::F16Overflow { index, value });
        }
        let h = f16::from_f32(value);
        stats.elements += 1;
        if value != 0.0 && value.abs() < F16_MIN_NORMAL {
            if h.to_f32() == 0.0 {
                stats.flushed_to_zero += 1;
            } else {
                stats.subnormal += 1;
            }
        }
        out.extend_from_slice(&h.to_bits().to_le_bytes());
        Ok(())
    })
}

/// Appends `bytes` (source `dtype`) to `out` as little-endian f32 (always exact).
pub fn append_f32(dtype: SrcDtype, bytes: &[u8], out: &mut Vec<u8>) -> Result<(), DtypeError> {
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
    fn bf16_to_f16_is_exact_in_normal_range() -> Result<(), DtypeError> {
        let values = [0.0, -0.0, 1.0, -2.5, 192.0, 0.007_812_5, 65280.0];
        let mut out = Vec::new();
        let mut stats = F16Stats::default();
        append_f16(SrcDtype::BF16, &bf16_bytes(&values), &mut out, &mut stats)?;
        let src: Vec<f32> = values.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
        assert_eq!(f16_values(&out), src);
        assert_eq!(stats.elements, values.len() as u64);
        assert_eq!((stats.subnormal, stats.flushed_to_zero), (0, 0));
        Ok(())
    }

    #[test]
    fn tiny_values_are_counted() -> Result<(), DtypeError> {
        // 2^-20 is an f16 subnormal; 2^-30 rounds to zero.
        let values = [2f32.powi(-20), 2f32.powi(-30)];
        let mut out = Vec::new();
        let mut stats = F16Stats::default();
        append_f16(SrcDtype::BF16, &bf16_bytes(&values), &mut out, &mut stats)?;
        assert_eq!(stats.subnormal, 1);
        assert_eq!(stats.flushed_to_zero, 1);
        assert_eq!(f16_values(&out), vec![2f32.powi(-20), 0.0]);
        Ok(())
    }

    #[test]
    fn overflow_is_an_error() {
        let mut out = Vec::new();
        let mut stats = F16Stats::default();
        let err = append_f16(
            SrcDtype::BF16,
            &bf16_bytes(&[1.0, 70000.0]),
            &mut out,
            &mut stats,
        );
        assert!(matches!(err, Err(DtypeError::F16Overflow { index: 1, .. })));
        let nan = append_f16(
            SrcDtype::BF16,
            &bf16_bytes(&[f32::NAN]),
            &mut out,
            &mut stats,
        );
        assert!(matches!(nan, Err(DtypeError::F16Overflow { index: 0, .. })));
    }

    #[test]
    fn f32_output_is_exact() -> Result<(), DtypeError> {
        let mut out = Vec::new();
        append_f32(SrcDtype::BF16, &bf16_bytes(&[1.5, -3.0]), &mut out)?;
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
    fn unsupported_and_ragged_inputs() {
        let mut out = Vec::new();
        assert_eq!(
            append_f32(SrcDtype::I8, &[0], &mut out),
            Err(DtypeError::Unsupported(SrcDtype::I8))
        );
        assert_eq!(
            append_f32(SrcDtype::BF16, &[0, 0, 0], &mut out),
            Err(DtypeError::Ragged { len: 3, elem: 2 })
        );
    }
}
