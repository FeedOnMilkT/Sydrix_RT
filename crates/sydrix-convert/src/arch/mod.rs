//! Per-family translation from a Hugging Face checkpoint to the canonical `.sdx` form
//! (arch-descriptor.md). Each family module turns `config.json` into an ArchDescriptor and a
//! list of canonical tensors built from source tensors; the rest of the converter is
//! family-agnostic. Adding a family = one new module + one `match` arm in [`plan`].
//!
//! GGUF input (ADR-002 Q6) reuses the same plan: the family module rebuilds a config.json from
//! the GGUF metadata and maps llama.cpp tensor names back to HF names, so a model converted from
//! safetensors or from GGUF gets the same ArchDescriptor and fusion.

pub mod qwen3;

use serde_json::Value;

use crate::gguf::GgufFile;

/// One canonical output tensor (arch-descriptor.md §5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutTensor {
    /// Canonical name, e.g. `layers.0.attn.qkv`.
    pub name: String,
    /// Logical shape `[out, in]` (or `[n]`), derived from config.json, not from the weights,
    /// so a checkpoint that disagrees with its own config is caught.
    pub shape: Vec<u64>,
    /// Source tensors concatenated along dim 0, in order (fused QKV = [q, k, v]).
    pub sources: Vec<String>,
}

/// Everything the converter needs from a family module.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchPlan {
    /// The `arch` object of the `.sdx` header.
    pub arch: Value,
    /// Output tensors in file order.
    pub tensors: Vec<OutTensor>,
    /// Source tensors deliberately not stored, each required to be bit-identical to another
    /// source tensor (e.g. `lm_head.weight` == `model.embed_tokens.weight` when tied).
    pub dropped_duplicates: Vec<(String, String)>,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ArchError {
    #[error("config.json: {0}")]
    Config(String),
    #[error("unsupported model_type '{0}' (supported: qwen3)")]
    UnsupportedModelType(String),
    #[error("unsupported configuration: {0}")]
    Unsupported(String),
}

/// Dispatches on `config.json`'s `model_type`. This is the only place a family name is looked
/// at; the engine never sees it (arch-descriptor.md §1).
pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let model_type = config["model_type"]
        .as_str()
        .ok_or_else(|| ArchError::Config("missing model_type".into()))?;
    match model_type {
        "qwen3" => qwen3::plan(config),
        other => Err(ArchError::UnsupportedModelType(other.to_string())),
    }
}

/// GGUF -> (config.json equivalent, tensor-name map to HF names), dispatched on
/// `general.architecture`.
pub struct GgufMapping {
    pub config: Value,
    pub rename: fn(&str) -> String,
}

pub fn gguf_mapping(file: &GgufFile) -> Result<GgufMapping, ArchError> {
    let arch = file
        .architecture()
        .ok_or_else(|| ArchError::Config("GGUF has no general.architecture".into()))?;
    match arch {
        "qwen3" => Ok(GgufMapping {
            config: qwen3::config_from_gguf(file)?,
            rename: qwen3::hf_name,
        }),
        other => Err(ArchError::UnsupportedModelType(other.to_string())),
    }
}
