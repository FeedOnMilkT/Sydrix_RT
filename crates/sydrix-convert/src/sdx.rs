//! Writer for the fixed `.sdx` v1 layout:
//! `"SYDX"` | u32 version | u64 header_len | JSON header | zero pad to 64 KiB | tensor blob.

use std::io::Write;
use std::path::Path;

pub const MAGIC: [u8; 4] = *b"SYDX";
pub const FORMAT_VERSION: u32 = 1;
pub const PREAMBLE_BYTES: u64 = 16;
pub const DATA_ALIGNMENT: u64 = 65536;

#[derive(Debug, thiserror::Error)]
pub enum WriteError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("header serialization failed: {0}")]
    Json(#[from] serde_json::Error),
    #[error("header must be a JSON object")]
    HeaderNotObject,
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

/// Writes `header` (canonical, compact JSON) and `blob` as a `.sdx` file.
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
    out.write_all(&MAGIC)?;
    out.write_all(&FORMAT_VERSION.to_le_bytes())?;
    out.write_all(&header_bytes.to_le_bytes())?;
    out.write_all(&header_json)?;
    out.write_all(&vec![0_u8; padding as usize])?;
    out.write_all(blob)?;
    out.flush()?;
    Ok(Written {
        header_bytes,
        data_offset,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn layout_is_aligned_and_little_endian() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join("sydrix-convert-test");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("layout.sdx");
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
}
