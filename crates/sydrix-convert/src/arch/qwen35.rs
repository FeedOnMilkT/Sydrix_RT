//! Qwen3.5 (the text model): gated delta net layers with a gated full-attention layer after every
//! few of them, a dense SwiGLU FFN in all (arch-descriptor.md §4.5, §5).
//!
//! llama.cpp's converter changed the tensors: it put the value heads in tiled order, added the 1
//! that the norms leave out, and stores `-exp(A_log)`. So the plan names its tensors, not HF's.

use serde::Deserialize;
use serde_json::{Value, json};

use super::gguf_plan::{Hyperparameters, TensorList};
use super::{ArchError, ArchPlan, OutTensor, RowRuns, activation_dtype};
use crate::gguf::GgufFile;

const FULL: &str = "full_attention";
const LINEAR: &str = "linear_attention";

#[derive(Debug, Deserialize)]
struct Config {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    /// May be longer than `num_hidden_layers` (a truncated model): the first entries count.
    layer_types: Vec<String>,
    intermediate_size: u64,
    max_position_embeddings: u64,
    rms_norm_eps: f64,
    tie_word_embeddings: bool,
    hidden_act: String,

    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: u64,
    #[serde(default)]
    attention_bias: bool,
    attn_output_gate: bool,
    rope_parameters: Rope,

    linear_conv_kernel_dim: u64,
    linear_key_head_dim: u64,
    linear_value_head_dim: u64,
    linear_num_key_heads: u64,
    linear_num_value_heads: u64,

    /// MTP blocks after the layers, of a GGUF file. HF's config.json does not have it: its
    /// `mtp_num_hidden_layers` counts the block also for files that leave it out.
    num_nextn_predict_layers: Option<u64>,

    dtype: Option<String>,
}

/// Text has the same position in all three sections of the multimodal RoPE, which makes it the
/// ordinary one.
#[derive(Debug, Deserialize)]
struct Rope {
    rope_type: String,
    rope_theta: f64,
    partial_rotary_factor: f64,
}

fn unsupported<T>(msg: impl Into<String>) -> Result<T, ArchError> {
    Err(ArchError::Unsupported(msg.into()))
}

pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let c = Config::deserialize(config).map_err(|e| ArchError::Config(e.to_string()))?;
    if c.hidden_act != "silu" {
        return unsupported(format!("hidden_act = {}", c.hidden_act));
    }
    if c.attention_bias {
        return unsupported("attention bias");
    }
    if c.rope_parameters.rope_type != "default" {
        return unsupported(format!("rope_type = {}", c.rope_parameters.rope_type));
    }
    if c.linear_key_head_dim != c.linear_value_head_dim {
        return unsupported("a delta net whose keys and values differ in width");
    }
    let (qk_heads, v_heads) = (c.linear_num_key_heads, c.linear_num_value_heads);
    if qk_heads == 0 || v_heads % qk_heads != 0 {
        return Err(ArchError::Config(format!(
            "{v_heads} value heads are not a multiple of {qk_heads} key heads"
        )));
    }
    let n = c.num_hidden_layers;
    let types = c
        .layer_types
        .get(..n as usize)
        .ok_or_else(|| ArchError::Config("layer_types is shorter than the layers".into()))?;

    let h = c.hidden_size;
    let mut layers = Vec::new();
    let mut t = TensorList::new(c.vocab_size, h);
    for (i, kind) in (0..n).zip(types) {
        layers.push(block(&mut t, &c, i, kind)?);
    }
    let mut tensors = t.finish(c.vocab_size, c.tie_word_embeddings);
    let heads = match c.num_nextn_predict_layers {
        None => json!({}), // not known
        Some(0) => json!({"mtp": null}),
        Some(1) => {
            let (block, more) = mtp_block(&c)?;
            tensors.extend(more);
            json!({"mtp": {"layers": [block]}})
        }
        Some(n) => return unsupported(format!("{n} MTP blocks (only 1)")),
    };

    let arch = json!({
        "arch_version": 1,
        "vocab_size": c.vocab_size,
        "hidden": h,
        "n_layers": n,
        "context_length": c.max_position_embeddings,
        "tie_embeddings": c.tie_word_embeddings,
        "norm": {"kind": "rmsnorm", "eps": c.rms_norm_eps, "offset": 0.0},
        "rope": {
            "kind": "neox", "theta": c.rope_parameters.rope_theta,
            "rotary_dim": (c.head_dim as f64 * c.rope_parameters.partial_rotary_factor).round() as u64,
            "scaling": null,
        },
        "layers": layers,
        "final_norm": true,
        "heads": heads,
        "activation_dtype": activation_dtype(c.dtype.as_deref()),
    });
    Ok(ArchPlan {
        arch,
        tensors,
        dropped_duplicates: Vec::new(),
    })
}

/// Adds the tensors of block `i` to the list and returns its description.
fn block(t: &mut TensorList, c: &Config, i: u64, kind: &str) -> Result<Value, ArchError> {
    let (qk_heads, v_heads) = (c.linear_num_key_heads, c.linear_num_value_heads);
    let (h, d) = (c.hidden_size, c.linear_key_head_dim);
    let (qk, v) = (qk_heads * d, v_heads * d);
    let q = c.num_attention_heads * c.head_dim;
    let kv = c.num_key_value_heads * c.head_dim;
    let gate = if c.attn_output_gate { q } else { 0 };
    let ff = c.intermediate_size;

    t.layer(i, "attn_norm", &[h], &["attn_norm.weight"]);
    let mixer = match kind {
        FULL => {
            let sources = ["attn_q.weight", "attn_k.weight", "attn_v.weight"];
            if c.attn_output_gate {
                // attn_q has a head's query rows, then its gate rows, and so on.
                let part = |first| RowRuns {
                    first,
                    count: c.head_dim,
                    step: 2 * c.head_dim,
                };
                let [q_src, k_src, v_src] = sources;
                t.layer(
                    i,
                    "attn.qkv",
                    &[gate + q + 2 * kv, h],
                    &[q_src, q_src, k_src, v_src],
                )
                .picked = vec![(0, part(c.head_dim)), (1, part(0))];
            } else {
                t.layer(i, "attn.qkv", &[q + 2 * kv, h], &sources);
            }
            t.layer(i, "attn.q_norm", &[c.head_dim], &["attn_q_norm.weight"]);
            t.layer(i, "attn.k_norm", &[c.head_dim], &["attn_k_norm.weight"]);
            t.layer(i, "attn.o", &[h, q], &["attn_output.weight"]);
            json!({
                "kind": "gqa", "n_heads": c.num_attention_heads,
                "n_kv_heads": c.num_key_value_heads, "head_dim": c.head_dim,
                "qk_norm": true, "bias": false, "output_gate": c.attn_output_gate,
            })
        }
        LINEAR => {
            t.layer(
                i,
                "attn.proj",
                &[2 * qk + 2 * v + 2 * v_heads, h],
                &[
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_beta.weight",
                    "ssm_alpha.weight",
                ],
            );
            t.layer(
                i,
                "attn.conv",
                &[2 * qk + v, c.linear_conv_kernel_dim],
                &["ssm_conv1d.weight"],
            )
            .full_precision = true;
            t.layer(i, "attn.decay_bias", &[v_heads], &["ssm_dt.bias"]);
            t.layer(i, "attn.decay_scale", &[v_heads], &["ssm_a"]);
            t.layer(i, "attn.o_norm", &[d], &["ssm_norm.weight"]);
            t.layer(i, "attn.o", &[h, v], &["ssm_out.weight"]);
            json!({
                "kind": "gated_delta_net", "n_heads": v_heads, "n_qk_heads": qk_heads,
                "qk_layout": "tiled", "head_dim": d, "conv_kernel": c.linear_conv_kernel_dim,
            })
        }
        other => return unsupported(format!("layer type '{other}'")),
    };
    t.layer(i, "ffn_norm", &[h], &["post_attention_norm.weight"]);
    t.layer(
        i,
        "ffn.gate_up",
        &[2 * ff, h],
        &["ffn_gate.weight", "ffn_up.weight"],
    );
    t.layer(i, "ffn.down", &[h, ff], &["ffn_down.weight"]);
    Ok(json!({"mixer": mixer, "ffn": {"kind": "dense_swiglu", "intermediate": ff}}))
}

/// The MTP block (arch-descriptor.md §4.1), which the GGUF has behind the layers. It is a layer with
/// full attention, and has a few tensors of its own.
fn mtp_block(c: &Config) -> Result<(Value, Vec<OutTensor>), ArchError> {
    let (h, i) = (c.hidden_size, c.num_hidden_layers);
    let own = |name: &str, shape: &[u64], source: &str| {
        let source = format!("blk.{i}.nextn.{source}.weight");
        OutTensor::new(format!("mtp.0.{name}"), shape.to_vec(), vec![source])
    };
    let mut tensors = vec![
        own("enorm", &[h], "enorm"),
        own("hnorm", &[h], "hnorm"),
        own("eh_proj", &[h, 2 * h], "eh_proj"),
        own("norm", &[h], "shared_head_norm"),
    ];
    let mut t = TensorList::new(c.vocab_size, h);
    let layer = block(&mut t, c, i, FULL)?;
    let trunk = format!("layers.{i}.");
    for mut tensor in t.tensors.into_iter().skip(1) {
        if let Some(name) = tensor.name.strip_prefix(&trunk) {
            tensor.name = format!("mtp.0.{name}");
        }
        tensors.push(tensor);
    }
    Ok((layer, tensors))
}

/// The config.json fields that [`plan`] reads (llama.cpp `conversion/qwen.py`, Qwen3_5TextModel).
pub fn config_from_gguf(file: &GgufFile) -> Result<Value, ArchError> {
    let p = Hyperparameters::new(file)?;
    // Some files count the MTP block without having it.
    let (n, blocks) = p.trunk_layers()?;
    let with_mtp = blocks > 0 && p.has_tensor(&format!("blk.{n}.nextn.eh_proj.weight"));
    let every = p.int("full_attention_interval")?.max(1);
    let types: Vec<&str> = (1..=n)
        .map(|i| if i % every == 0 { FULL } else { LINEAR })
        .collect();
    let head_dim = p.int("attention.key_length")?;
    let first_full = every - 1;
    let q_rows = file
        .tensors
        .iter()
        .find(|t| t.name == format!("blk.{first_full}.attn_q.weight"))
        .and_then(|t| t.dims.get(1).copied());
    let heads = p.int("attention.head_count")?;
    Ok(json!({
        "model_type": "qwen3_5_text",
        "vocab_size": p.vocab_size()?,
        "hidden_size": p.int("embedding_length")?,
        "num_hidden_layers": n,
        "num_nextn_predict_layers": if with_mtp { blocks } else { 0 },
        "layer_types": types,
        "intermediate_size": p.int("feed_forward_length")?,
        "max_position_embeddings": p.int("context_length")?,
        "rms_norm_eps": p.float("attention.layer_norm_rms_epsilon")?,
        "tie_word_embeddings": !p.has_tensor("output.weight"),
        "hidden_act": "silu",
        "num_attention_heads": heads,
        "num_key_value_heads": p.int("attention.head_count_kv")?,
        "head_dim": head_dim,
        "attention_bias": p.has_tensor(&format!("blk.{first_full}.attn_q.bias")),
        "attn_output_gate": q_rows == Some(2 * heads * head_dim),
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": p.float("rope.freq_base")?,
            "partial_rotary_factor": p.int("rope.dimension_count")? as f64 / head_dim as f64,
        },
        "linear_conv_kernel_dim": p.int("ssm.conv_kernel")?,
        "linear_key_head_dim": p.int("ssm.state_size")?,
        "linear_value_head_dim": p.int("ssm.inner_size")? / p.int("ssm.time_step_rank")?.max(1),
        "linear_num_key_heads": p.int("ssm.group_count")?,
        "linear_num_value_heads": p.int("ssm.time_step_rank")?,
    }))
}
