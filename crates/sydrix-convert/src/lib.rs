//! Hugging Face safetensors -> `.sdx` converter.
//!
//! - [`source`]: resolve a hub repo id / snapshot dir, memory-map the safetensors shards
//! - [`arch`]: per-family mapping to canonical tensors + ArchDescriptor (arch-descriptor.md)
//! - [`dtype`]: element conversion (bf16/f16/f32 -> f16/f32)
//! - [`sdx`]: the `.sdx` writer (sdx-format.md)
//! - [`convert`]: the pipeline tying them together

pub mod arch;
pub mod convert;
pub mod dtype;
pub mod sdx;
pub mod source;

pub use convert::{ConvertError, ConvertOptions, ConvertReport, Quant, convert};
