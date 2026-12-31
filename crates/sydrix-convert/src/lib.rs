//! Quantized GGUF (from Hugging Face) -> `.sdx` converter; float models are not converted
//! (ADR-004).
//!
//! - [`source`]: resolve a hub repo id / snapshot dir, memory-map a GGUF file
//! - [`gguf`]: GGUF header / tensor-table reader
//! - [`add_mtp`]: a converted model with the MTP block of a GGUF file added to it
//! - [`arch`]: per-family mapping to canonical tensors + ArchDescriptor (arch-descriptor.md)
//! - [`dtype`]: lossless element handling (1-D -> f32) and quant-block re-layout into planes
//! - [`requantize`]: the explicit, lossy step from one stored dtype to a smaller one
//! - [`sdx`]: re-export of [`sydrix_format::sdx`] (writer, dtype table)
//! - [`convert`]: the pipeline tying them together
//! - `testing` (feature `test-support`): GGUF writer and tiny-Qwen3 hub fixture for tests

pub mod add_mtp;
pub mod arch;
pub mod convert;
pub mod dtype;
pub mod gguf;
pub mod requantize;
pub mod source;
#[cfg(any(test, feature = "test-support"))]
pub mod testing;

pub use sydrix_format::sdx;

pub use convert::{ConvertError, ConvertOptions, ConvertReport, DryRun, convert, dry_run};
