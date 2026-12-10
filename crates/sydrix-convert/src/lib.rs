//! Quantized GGUF (from Hugging Face) -> `.sdx` converter; float models are not converted
//! (ADR-004).
//!
//! - [`source`]: resolve a hub repo id / snapshot dir, memory-map a GGUF file
//! - [`gguf`]: GGUF header / tensor-table reader
//! - [`arch`]: per-family mapping to canonical tensors + ArchDescriptor (arch-descriptor.md)
//! - [`dtype`]: lossless element handling (1-D -> f32) and quant-block re-layout into planes
//! - [`sdx`]: the `.sdx` writer (sdx-format.md)
//! - [`convert`]: the pipeline tying them together

pub mod arch;
pub mod convert;
pub mod dtype;
pub mod gguf;
pub mod sdx;
pub mod source;

pub use convert::{ConvertError, ConvertOptions, ConvertReport, convert};
