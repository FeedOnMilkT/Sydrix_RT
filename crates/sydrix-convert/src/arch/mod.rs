//! Per-family translation from a Hugging Face checkpoint to the canonical `.sdx` form
//! (arch-descriptor.md). Each family module turns `config.json` into an ArchDescriptor and a
//! list of canonical tensors built from source tensors; the rest of the converter is
//! family-agnostic. Adding a family = one new module + one row in [`FAMILIES`].
//!
//! GGUF input (ADR-002 Q6) reuses the same plan: the family module rebuilds a config.json from
//! the GGUF metadata and maps llama.cpp tensor names back to HF names, so a model converted from
//! safetensors or from GGUF gets the same ArchDescriptor and fusion.

pub mod bailing;
mod gguf_plan;
pub mod mellum;
pub mod nemotron_h;
pub mod qwen3;
pub mod qwen35;

use std::ops::Range;

use serde_json::Value;

use crate::gguf::GgufFile;

/// Some rows of a source: `count` of them from `first` on, and again every `step` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowRuns {
    pub first: u64,
    pub count: u64,
    pub step: u64,
}

impl RowRuns {
    /// The runs in a source of `rows` rows, which must be a whole number of steps.
    pub fn ranges(self, rows: u64) -> Option<impl Iterator<Item = Range<u64>>> {
        let fits = self.count > 0
            && self.first + self.count <= self.step
            && rows.is_multiple_of(self.step);
        fits.then(|| {
            (0..rows / self.step).map(move |i| {
                let at = i * self.step + self.first;
                at..at + self.count
            })
        })
    }
}

/// One canonical output tensor (arch-descriptor.md §5).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutTensor {
    /// Canonical name, e.g. `layers.0.attn.qkv`.
    pub name: String,
    /// Logical shape `[out, in]` (or `[n]`), derived from config.json, not from the weights,
    /// so a checkpoint that disagrees with its own config is caught.
    pub shape: Vec<u64>,
    /// Source tensors concatenated along dim 0, in order (fused QKV = [q, k, v]); with
    /// `groups > 1`, interleaved instead.
    pub sources: Vec<String>,
    /// 1: every source is a 2-D matrix and the output is their plain row concatenation.
    /// `g > 1`: every source (but the `tail`) is a 3-D `[g, r, in]` stack (MoE experts) and the
    /// output is `[g * Σ r, in]`: group 0 of source 0, group 0 of source 1, ..., then group 1 of
    /// source 0, and so on (arch-descriptor.md §5: expert `e` owns its gate rows, then its up
    /// rows). Only whole rows move.
    pub groups: u64,
    /// A 2-D matrix stored as f32 from an f32 source (the MoE router): the only way a float
    /// matrix gets in, since float models are not converted (ADR-004).
    pub full_precision: bool,
    /// With `groups > 1`: how many of the last sources are plain 2-D matrices appended whole
    /// after the interleaved block (the shared experts follow the routed ones).
    pub tail: usize,
    /// By index into `sources`: those that give only some of their rows. The rest must be used
    /// elsewhere, by this tensor or another.
    pub picked: Vec<(usize, RowRuns)>,
}

impl OutTensor {
    pub fn new(name: String, shape: Vec<u64>, sources: Vec<String>) -> Self {
        Self {
            name,
            shape,
            sources,
            groups: 1,
            full_precision: false,
            tail: 0,
            picked: Vec::new(),
        }
    }

    pub fn picking(mut self, source: usize, rows: RowRuns) -> Self {
        self.picked.push((source, rows));
        self
    }

    /// The rows that source `idx` gives; `None`: all.
    pub fn picked_rows(&self, idx: usize) -> Option<RowRuns> {
        self.picked
            .iter()
            .find(|(i, _)| *i == idx)
            .map(|(_, rows)| *rows)
    }

    pub fn interleaved(mut self, groups: u64) -> Self {
        self.groups = groups;
        self
    }

    pub fn with_tail(mut self, tail: usize) -> Self {
        self.tail = tail;
        self
    }

    /// Whether source `idx` is one of the interleaved `[groups, r, in]` stacks.
    pub fn is_grouped(&self, idx: usize) -> bool {
        self.groups > 1 && idx + self.tail < self.sources.len()
    }

    pub fn full_precision(mut self) -> Self {
        self.full_precision = true;
        self
    }
}

/// Everything the converter needs from a family module.
#[derive(Debug, Clone, PartialEq)]
pub struct ArchPlan {
    /// The `arch` object of the `.sdx` header. `heads.mtp` is absent if the configuration does not
    /// tell whether the weights have the block; a GGUF file always does.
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
    #[error("unsupported model_type '{0}' (supported: {supported})", supported = supported())]
    UnsupportedModelType(String),
    #[error("unsupported configuration: {0}")]
    Unsupported(String),
}

/// Edits a config.json equivalent in place.
type ConfigEdit = fn(&mut Value) -> Result<(), ArchError>;

/// What a family module provides.
struct Family {
    /// `model_type` in config.json.
    model_type: &'static str,
    /// `general.architecture` in GGUF.
    gguf_arch: &'static str,
    plan: fn(&Value) -> Result<ArchPlan, ArchError>,
    config_from_gguf: fn(&GgufFile) -> Result<Value, ArchError>,
    /// llama.cpp tensor name -> the name in the plan's sources: HF's, or its own where
    /// llama.cpp's converter changed the tensors as well.
    rename: fn(&str) -> String,
    /// Writes into config.json the per-layer facts that derive from the full layer count, so
    /// that [`truncate_layers`] keeps the kind of every layer it keeps.
    pin_layers: Option<ConfigEdit>,
}

/// Every supported family. This is the only place a family name is looked at; the engine never
/// sees it (arch-descriptor.md §1).
const FAMILIES: &[Family] = &[
    Family {
        model_type: "qwen3",
        gguf_arch: "qwen3",
        plan: qwen3::plan,
        config_from_gguf: qwen3::config_from_gguf,
        rename: qwen3::hf_name,
        pin_layers: None,
    },
    Family {
        model_type: "mellum",
        gguf_arch: "mellum",
        plan: mellum::plan,
        config_from_gguf: mellum::config_from_gguf,
        rename: mellum::hf_name,
        pin_layers: None,
    },
    Family {
        model_type: "bailing_hybrid",
        gguf_arch: "bailingmoe3",
        plan: bailing::plan,
        config_from_gguf: bailing::config_from_gguf,
        rename: bailing::hf_name,
        pin_layers: Some(bailing::pin_layer_types),
    },
    Family {
        model_type: "qwen3_5_text",
        gguf_arch: "qwen35",
        plan: qwen35::plan,
        config_from_gguf: qwen35::config_from_gguf,
        rename: str::to_string,
        pin_layers: None,
    },
    Family {
        model_type: "nemotron_h",
        gguf_arch: "nemotron_h",
        plan: nemotron_h::plan,
        config_from_gguf: nemotron_h::config_from_gguf,
        rename: str::to_string,
        pin_layers: None,
    },
];

fn supported() -> String {
    let names: Vec<_> = FAMILIES.iter().map(|f| f.model_type).collect();
    names.join(", ")
}

/// The language model's part of a config.json: multimodal checkpoints nest it.
pub fn text_config(mut config: Value) -> Value {
    let Some(mut text) = config
        .get_mut("text_config")
        .filter(|t| t.is_object())
        .map(Value::take)
    else {
        return config;
    };
    if text.get("tie_word_embeddings").is_none() {
        text["tie_word_embeddings"] = config["tie_word_embeddings"].take();
    }
    text
}

/// Plans the conversion of the family named by `config.json`'s `model_type`.
pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let model_type = config["model_type"]
        .as_str()
        .ok_or_else(|| ArchError::Config("missing model_type".into()))?;
    let family = FAMILIES
        .iter()
        .find(|f| f.model_type == model_type)
        .ok_or_else(|| ArchError::UnsupportedModelType(model_type.to_string()))?;
    (family.plan)(config)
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
    let family = FAMILIES
        .iter()
        .find(|f| f.gguf_arch == arch)
        .ok_or_else(|| ArchError::UnsupportedModelType(arch.to_string()))?;
    Ok(GgufMapping {
        config: (family.config_from_gguf)(file)?,
        rename: family.rename,
    })
}

/// Keeps only the first `n` layers of a config.json equivalent (golden tests on a model that
/// does not fit in memory, ADR-003) and drops an MTP head, which hangs off the full trunk.
pub fn truncate_layers(config: &mut Value, n: u64) -> Result<(), ArchError> {
    let total = config["num_hidden_layers"]
        .as_u64()
        .ok_or_else(|| ArchError::Config("missing num_hidden_layers".into()))?;
    if n == 0 || n > total {
        return Err(ArchError::Unsupported(format!(
            "cannot keep {n} of {total} layers"
        )));
    }
    let pin = FAMILIES
        .iter()
        .find(|f| config["model_type"].as_str() == Some(f.model_type))
        .and_then(|f| f.pin_layers);
    if let Some(pin) = pin {
        pin(config)?;
    }
    config["num_hidden_layers"] = n.into();
    if config.get("num_nextn_predict_layers").is_some() {
        config["num_nextn_predict_layers"] = 0.into();
    }
    Ok(())
}

/// GGUF stores float hyperparameters as f32; the shortest decimal that round-trips through f32
/// recovers what config.json says (1e-6, not 9.999999974752427e-7).
pub(crate) fn f32_decimal(x: f64) -> f64 {
    (x as f32).to_string().parse().unwrap_or(x)
}

/// `activation_dtype` from the checkpoint's `torch_dtype` / `dtype`.
pub(crate) fn activation_dtype(torch_dtype: Option<&str>) -> &'static str {
    match torch_dtype {
        Some("float16") => "f16",
        Some("float32") => "f32",
        _ => "bf16",
    }
}

/// Shapes of one GQA attention block.
pub(crate) struct AttnDims {
    pub hidden: u64,
    pub head_dim: u64,
    pub q_dim: u64,
    pub kv_dim: u64,
    pub bias: bool,
}

/// The tensors of one GQA block with QK-norm (`attn_norm` through `attn.o`), fused as in
/// arch-descriptor.md §5. `src` / `dst` turn a part name into the HF source name / canonical
/// name of that layer (`layers.3.<part>`, `mtp.0.<part>`).
pub(crate) fn attention_tensors(
    d: &AttnDims,
    src: &dyn Fn(&str) -> String,
    dst: &dyn Fn(&str) -> String,
) -> Vec<OutTensor> {
    let (h, q, kv) = (d.hidden, d.q_dim, d.kv_dim);
    let t = OutTensor::new;
    let mut out = vec![
        t(
            dst("attn_norm"),
            vec![h],
            vec![src("input_layernorm.weight")],
        ),
        t(
            dst("attn.qkv"),
            vec![q + 2 * kv, h],
            vec![
                src("self_attn.q_proj.weight"),
                src("self_attn.k_proj.weight"),
                src("self_attn.v_proj.weight"),
            ],
        ),
    ];
    if d.bias {
        out.push(t(
            dst("attn.qkv_bias"),
            vec![q + 2 * kv],
            vec![
                src("self_attn.q_proj.bias"),
                src("self_attn.k_proj.bias"),
                src("self_attn.v_proj.bias"),
            ],
        ));
    }
    out.extend([
        t(
            dst("attn.q_norm"),
            vec![d.head_dim],
            vec![src("self_attn.q_norm.weight")],
        ),
        t(
            dst("attn.k_norm"),
            vec![d.head_dim],
            vec![src("self_attn.k_norm.weight")],
        ),
        t(
            dst("attn.o"),
            vec![h, q],
            vec![src("self_attn.o_proj.weight")],
        ),
    ]);
    out
}

/// llama.cpp tensor name -> HF name for the parts every GQA family shares: the global tensors
/// and the attention part of a block (`gguf-py` `TensorNameMap`). `block_part` maps the rest of
/// a block (FFN, MTP) from the llama.cpp part name to the HF one; it wins over the shared
/// names, for families whose attention is not named `self_attn`. Unknown names are returned
/// unchanged so the converter reports them as unmapped.
pub(crate) fn hf_name_with(gguf: &str, block_part: fn(&str) -> Option<&'static str>) -> String {
    match gguf {
        "token_embd.weight" => return "model.embed_tokens.weight".into(),
        "output_norm.weight" => return "model.norm.weight".into(),
        "output.weight" => return "lm_head.weight".into(),
        _ => {}
    }
    let Some((layer, rest)) = gguf
        .strip_prefix("blk.")
        .and_then(|r| r.split_once('.'))
        .filter(|(l, _)| l.parse::<u64>().is_ok())
    else {
        return gguf.to_string();
    };
    let Some((part, suffix)) = rest.rsplit_once('.') else {
        return gguf.to_string();
    };
    let hf = match block_part(part) {
        Some(hf) => hf,
        None => match part {
            "attn_norm" => "input_layernorm",
            "attn_q" => "self_attn.q_proj",
            "attn_k" => "self_attn.k_proj",
            "attn_v" => "self_attn.v_proj",
            "attn_output" => "self_attn.o_proj",
            "attn_q_norm" => "self_attn.q_norm",
            "attn_k_norm" => "self_attn.k_norm",
            "ffn_norm" => "post_attention_layernorm",
            _ => return gguf.to_string(),
        },
    };
    format!("model.layers.{layer}.{hf}.{suffix}")
}
