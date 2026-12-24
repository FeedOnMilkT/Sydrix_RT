//! Nemotron-H (NVIDIA-Nemotron-3-Nano-4B): every layer is a single sub-block, a Mamba-2 mixer,
//! grouped-query attention without position encoding or an FFN without a gate
//! (arch-descriptor.md §3.2, §4.6, §5).
//!
//! llama.cpp's converter stores `-exp(A_log)`, so the plan names its tensors, not HF's.

use serde::Deserialize;
use serde_json::{Value, json};

use super::gguf_plan::{Hyperparameters, TensorList};
use super::{ArchError, ArchPlan, activation_dtype};
use crate::gguf::GgufFile;

#[derive(Debug, Deserialize)]
struct Config {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    /// A letter per layer: `M` Mamba-2, `*` attention, `-` FFN. May be longer than
    /// `num_hidden_layers` (a truncated model): the first ones count.
    hybrid_override_pattern: String,
    max_position_embeddings: u64,
    rms_norm_eps: f64,
    #[serde(default)]
    tie_word_embeddings: bool,

    intermediate_size: u64,
    mlp_hidden_act: String,
    #[serde(default)]
    mlp_bias: bool,

    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: u64,
    #[serde(default)]
    attention_bias: bool,

    mamba_num_heads: u64,
    mamba_head_dim: u64,
    ssm_state_size: u64,
    n_groups: u64,
    conv_kernel: u64,
    use_conv_bias: bool,
    #[serde(default)]
    use_bias: bool,
    #[serde(default)]
    mamba_proj_bias: bool,

    torch_dtype: Option<String>,
}

fn unsupported<T>(msg: impl Into<String>) -> Result<T, ArchError> {
    Err(ArchError::Unsupported(msg.into()))
}

pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let c = Config::deserialize(config).map_err(|e| ArchError::Config(e.to_string()))?;
    if c.mlp_bias || c.attention_bias || c.use_bias || c.mamba_proj_bias {
        return unsupported("biases of the projections");
    }
    if c.mlp_hidden_act != "relu2" {
        return unsupported(format!("mlp_hidden_act = {}", c.mlp_hidden_act));
    }
    let n = c.num_hidden_layers;
    let kinds = c
        .hybrid_override_pattern
        .as_bytes()
        .get(..n as usize)
        .ok_or_else(|| {
            ArchError::Config("hybrid_override_pattern is shorter than the layers".into())
        })?;

    let h = c.hidden_size;
    let (q, kv) = (
        c.num_attention_heads * c.head_dim,
        c.num_key_value_heads * c.head_dim,
    );
    let (w, bc) = (
        c.mamba_num_heads * c.mamba_head_dim,
        2 * c.n_groups * c.ssm_state_size,
    );

    let mut layers = Vec::new();
    let mut t = TensorList::new(c.vocab_size, h);
    for (i, kind) in (0..n).zip(kinds) {
        // llama.cpp calls the norm of a layer attn_norm, whatever it stands before.
        let norm = &["attn_norm.weight"];
        layers.push(match kind {
            b'M' => {
                t.layer(i, "attn_norm", &[h], norm);
                t.layer(
                    i,
                    "attn.proj",
                    &[2 * w + bc + c.mamba_num_heads, h],
                    &["ssm_in.weight"],
                );
                t.layer(
                    i,
                    "attn.conv",
                    &[w + bc, c.conv_kernel],
                    &["ssm_conv1d.weight"],
                )
                .full_precision = true;
                if c.use_conv_bias {
                    t.layer(i, "attn.conv_bias", &[w + bc], &["ssm_conv1d.bias"]);
                }
                let heads = [c.mamba_num_heads];
                t.layer(i, "attn.decay_scale", &heads, &["ssm_a"]);
                t.layer(i, "attn.dt_bias", &heads, &["ssm_dt.bias"]);
                t.layer(i, "attn.skip", &heads, &["ssm_d"]);
                t.layer(i, "attn.o_norm", &[w], &["ssm_norm.weight"]);
                t.layer(i, "attn.o", &[h, w], &["ssm_out.weight"]);
                json!({"mixer": {
                    "kind": "mamba2", "n_heads": c.mamba_num_heads, "head_dim": c.mamba_head_dim,
                    "d_state": c.ssm_state_size, "n_groups": c.n_groups,
                    "conv_kernel": c.conv_kernel, "conv_bias": c.use_conv_bias,
                }, "ffn": null})
            }
            b'*' => {
                t.layer(i, "attn_norm", &[h], norm);
                t.layer(
                    i,
                    "attn.qkv",
                    &[q + 2 * kv, h],
                    &["attn_q.weight", "attn_k.weight", "attn_v.weight"],
                );
                t.layer(i, "attn.o", &[h, q], &["attn_output.weight"]);
                json!({"mixer": {
                    "kind": "gqa", "n_heads": c.num_attention_heads,
                    "n_kv_heads": c.num_key_value_heads, "head_dim": c.head_dim,
                    "qk_norm": false, "bias": false,
                }, "ffn": null})
            }
            b'-' => {
                let f = c.intermediate_size;
                t.layer(i, "ffn_norm", &[h], norm);
                t.layer(i, "ffn.up", &[f, h], &["ffn_up.weight"]);
                t.layer(i, "ffn.down", &[h, f], &["ffn_down.weight"]);
                json!({"mixer": null, "ffn": {
                    "kind": "dense", "intermediate": f, "activation": "relu2",
                }})
            }
            other => return unsupported(format!("layer kind '{}'", char::from(*other))),
        });
    }

    let arch = json!({
        "arch_version": 1,
        "vocab_size": c.vocab_size,
        "hidden": h,
        "n_layers": n,
        "context_length": c.max_position_embeddings,
        "tie_embeddings": c.tie_word_embeddings,
        "norm": {"kind": "rmsnorm", "eps": c.rms_norm_eps, "offset": 0.0},
        "rope": {"kind": "none"},
        "layers": layers,
        "final_norm": true,
        "heads": {"mtp": null},
        "activation_dtype": activation_dtype(c.torch_dtype.as_deref()),
    });
    Ok(ArchPlan {
        arch,
        tensors: t.finish(c.vocab_size, c.tie_word_embeddings),
        dropped_duplicates: Vec::new(),
    })
}

fn widest(v: &[u64]) -> u64 {
    v.iter().copied().max().unwrap_or(0)
}

/// The config.json fields that [`plan`] reads (llama.cpp `conversion/nemotron.py`, NemotronHModel).
pub fn config_from_gguf(file: &GgufFile) -> Result<Value, ArchError> {
    let p = Hyperparameters::new(file)?;
    if p.opt_int("expert_count").is_some_and(|n| n > 0) {
        return unsupported("a mixture of experts");
    }
    let n = p.int("block_count")?;
    // A layer with an FFN or with heads for keys is of that kind, the others are Mamba-2.
    let ff = p.per_layer("feed_forward_length", n)?;
    let kv_heads = p.per_layer("attention.head_count_kv", n)?;
    let pattern: String = ff
        .iter()
        .zip(&kv_heads)
        .map(|(&ff, &kv)| match (ff, kv) {
            (0, 0) => 'M',
            (0, _) => '*',
            _ => '-',
        })
        .collect();
    // One value for the layers with attention, or one per layer (0 elsewhere).
    let heads = widest(&p.per_layer("attention.head_count", n)?);
    let uniform = |v: &[u64]| v.iter().all(|&x| x == 0 || x == widest(v));
    if !uniform(&ff) || !uniform(&kv_heads) {
        return unsupported("layers of one kind that differ in size");
    }
    let of_kind = |c: char| pattern.find(c);
    let has = |kind: char, part: &str| {
        of_kind(kind).is_some_and(|i| p.has_tensor(&format!("blk.{i}.{part}")))
    };
    let mamba_heads = p.int("ssm.time_step_rank")?;
    Ok(json!({
        "model_type": "nemotron_h",
        "vocab_size": p.vocab_size()?,
        "hidden_size": p.int("embedding_length")?,
        "num_hidden_layers": n,
        "hybrid_override_pattern": pattern,
        "max_position_embeddings": p.int("context_length")?,
        "rms_norm_eps": p.float("attention.layer_norm_rms_epsilon")?,
        "tie_word_embeddings": !p.has_tensor("output.weight"),
        "intermediate_size": widest(&ff),
        "mlp_hidden_act": "relu2",
        "mlp_bias": has('-', "ffn_up.bias"),
        "num_attention_heads": heads,
        "num_key_value_heads": widest(&kv_heads),
        "head_dim": p.int("attention.key_length")?,
        "attention_bias": has('*', "attn_q.bias"),
        "mamba_num_heads": mamba_heads,
        "mamba_head_dim": p.int("ssm.inner_size")? / mamba_heads.max(1),
        "ssm_state_size": p.int("ssm.state_size")?,
        "n_groups": p.int("ssm.group_count")?,
        "conv_kernel": p.int("ssm.conv_kernel")?,
        "use_conv_bias": has('M', "ssm_conv1d.bias"),
        "use_bias": has('M', "ssm_in.bias"),
    }))
}
