//! Mellum (JetBrains Mellum2.1 12B-A2.5B): GQA with per-head QK RMSNorm and NeoX RoPE, in
//! groups of sliding-window layers (plain RoPE) and a global layer (YaRN), a softmax-routed MoE
//! FFN in every layer, and one MTP block (arch-descriptor.md §4, §4.1, §5).
//!
//! The same descriptor must come out of the HF `config.json` (`rope_parameters`, `layer_types`,
//! `num_nextn_predict_layers`) and of the GGUF metadata, which spells the same facts as
//! `mellum.*` keys; the GGUF counts the MTP block in `block_count`.

use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    ArchError, ArchPlan, AttnDims, OutTensor, activation_dtype, attention_tensors, f32_decimal,
    hf_name_with,
};
use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Deserialize)]
struct RopeParams {
    rope_type: String,
    rope_theta: f64,
    factor: Option<f64>,
    original_max_position_embeddings: Option<u64>,
    beta_fast: Option<f64>,
    beta_slow: Option<f64>,
    attention_factor: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RopeParameters {
    full_attention: RopeParams,
    sliding_attention: Option<RopeParams>,
}

fn yes() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct Config {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: Option<u64>,
    moe_intermediate_size: u64,
    num_experts: u64,
    num_experts_per_tok: u64,
    #[serde(default = "yes")]
    norm_topk_prob: bool,
    rms_norm_eps: f64,
    max_position_embeddings: u64,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    hidden_act: Option<String>,
    use_sliding_window: Option<bool>,
    sliding_window: Option<u64>,
    /// May be longer than `num_hidden_layers` (a truncated model): the first entries count.
    layer_types: Option<Vec<String>>,
    mlp_layer_types: Option<Vec<String>>,
    mtp_layer_types: Option<Vec<String>>,
    num_nextn_predict_layers: Option<u64>,
    rope_parameters: RopeParameters,
    dtype: Option<String>,
    torch_dtype: Option<String>,
}

fn unsupported<T>(msg: impl Into<String>) -> Result<T, ArchError> {
    Err(ArchError::Unsupported(msg.into()))
}

/// The descriptor's `rope` object for one set of HF RoPE parameters.
fn rope_json(p: &RopeParams, head_dim: u64) -> Result<Value, ArchError> {
    let scaling = match p.rope_type.as_str() {
        "default" => Value::Null,
        "yarn" => {
            let need = |v: Option<f64>, what: &str| {
                v.ok_or_else(|| ArchError::Config(format!("yarn rope without {what}")))
            };
            let factor = need(p.factor, "factor")?;
            let original = p
                .original_max_position_embeddings
                .ok_or_else(|| ArchError::Config("yarn rope without original context".into()))?;
            // HF defaults: beta_fast 32, beta_slow 1, attention factor 0.1 ln(factor) + 1.
            json!({
                "kind": "yarn",
                "factor": f32_decimal(factor),
                "original_context": original,
                "beta_fast": f32_decimal(p.beta_fast.unwrap_or(32.0)),
                "beta_slow": f32_decimal(p.beta_slow.unwrap_or(1.0)),
                "attention_factor": f32_decimal(
                    p.attention_factor.unwrap_or_else(|| 0.1 * factor.ln() + 1.0)
                ),
            })
        }
        other => return unsupported(format!("rope_type '{other}'")),
    };
    Ok(json!({
        "kind": "neox",
        "theta": f32_decimal(p.rope_theta),
        "rotary_dim": head_dim,
        "scaling": scaling,
    }))
}

/// `true` for a sliding-window layer type, `false` for a global one.
fn is_swa(layer_type: &str) -> Result<bool, ArchError> {
    match layer_type {
        "sliding_attention" => Ok(true),
        "full_attention" => Ok(false),
        other => unsupported(format!("layer type '{other}'")),
    }
}

/// Length of the shortest repeating prefix of `kinds` (the whole length when none repeats).
fn period(kinds: &[bool]) -> usize {
    (1..=kinds.len())
        .find(|p| {
            kinds.len().is_multiple_of(*p)
                && kinds.iter().enumerate().all(|(i, k)| *k == kinds[i % p])
        })
        .unwrap_or(kinds.len())
}

pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let c = Config::deserialize(config).map_err(|e| ArchError::Config(e.to_string()))?;

    if c.attention_bias {
        return unsupported("attention_bias = true");
    }
    if let Some(act) = c.hidden_act.as_deref().filter(|a| *a != "silu") {
        return unsupported(format!("hidden_act = {act}"));
    }
    if c.mlp_layer_types.iter().flatten().any(|t| t != "sparse") {
        return unsupported("dense MLP layers (mlp_layer_types)");
    }
    if c.num_attention_heads == 0
        || c.num_key_value_heads == 0
        || c.num_attention_heads % c.num_key_value_heads != 0
    {
        return Err(ArchError::Config(format!(
            "num_attention_heads {} must be a positive multiple of num_key_value_heads {}",
            c.num_attention_heads, c.num_key_value_heads
        )));
    }
    let head_dim = c.head_dim.unwrap_or(c.hidden_size / c.num_attention_heads);
    if head_dim == 0 || head_dim % 2 != 0 {
        return Err(ArchError::Config(format!(
            "head_dim {head_dim} must be even and > 0"
        )));
    }
    if c.num_experts == 0 || c.num_experts_per_tok == 0 || c.num_experts_per_tok > c.num_experts {
        return Err(ArchError::Config(format!(
            "num_experts_per_tok {} must be in 1..={}",
            c.num_experts_per_tok, c.num_experts
        )));
    }
    let n = c.num_hidden_layers as usize;
    if n == 0 {
        return Err(ArchError::Config("num_hidden_layers is 0".into()));
    }
    let n_mtp = c.num_nextn_predict_layers.unwrap_or(0);
    if n_mtp > 1 {
        return unsupported(format!("{n_mtp} MTP blocks (only 1)"));
    }

    // Sliding windows apply when enabled and sized (as llama.cpp's converter decides).
    let sliding = c.use_sliding_window != Some(false) && c.sliding_window.is_some();
    let kinds: Vec<bool> = if sliding {
        let types = c
            .layer_types
            .as_deref()
            .filter(|t| t.len() >= n)
            .ok_or_else(|| {
                ArchError::Config("layer_types missing or shorter than layers".into())
            })?;
        types[..n]
            .iter()
            .map(|t| is_swa(t))
            .collect::<Result<_, _>>()?
    } else {
        vec![false; n]
    };
    // MTP blocks default to sliding-window attention (transformers), when windows are on.
    let mtp_swa = match (n_mtp, sliding) {
        (1, true) => match c.mtp_layer_types.as_deref().and_then(<[String]>::first) {
            Some(t) => is_swa(t)?,
            None => true,
        },
        _ => false,
    };

    let full_rope = rope_json(&c.rope_parameters.full_attention, head_dim)?;
    let swa_rope = match (
        &c.rope_parameters.sliding_attention,
        kinds.contains(&true) || mtp_swa,
    ) {
        (Some(p), true) => Some(rope_json(p, head_dim)?),
        (None, true) => {
            return Err(ArchError::Config(
                "rope_parameters.sliding_attention missing".into(),
            ));
        }
        _ => None,
    };
    let layer = |swa: bool| -> Value {
        let mut mixer = json!({
            "kind": if swa { "swa" } else { "gqa" },
            "n_heads": c.num_attention_heads,
            "n_kv_heads": c.num_key_value_heads,
            "head_dim": head_dim,
            "qk_norm": true,
            "bias": false,
        });
        if swa {
            mixer["window"] = json!(c.sliding_window);
            mixer["rope"] = swa_rope.clone().unwrap_or(Value::Null);
        }
        json!({
            "mixer": mixer,
            "ffn": {
                "kind": "moe",
                "n_experts": c.num_experts,
                "top_k": c.num_experts_per_tok,
                "n_shared": 0,
                "expert_intermediate": c.moe_intermediate_size,
                "router": {"score": "softmax", "norm_topk": c.norm_topk_prob},
            },
        })
    };
    let p = period(&kinds);
    let layers = if p < n {
        json!({"pattern": kinds[..p].iter().map(|&k| layer(k)).collect::<Vec<_>>(), "repeat": n / p})
    } else {
        Value::Array(kinds.iter().map(|&k| layer(k)).collect())
    };
    let mtp = if n_mtp == 1 {
        json!({"layers": [layer(mtp_swa)]})
    } else {
        Value::Null
    };

    let arch = json!({
        "arch_version": 1,
        "vocab_size": c.vocab_size,
        "hidden": c.hidden_size,
        "n_layers": c.num_hidden_layers,
        "context_length": c.max_position_embeddings,
        "tie_embeddings": c.tie_word_embeddings,
        "norm": {"kind": "rmsnorm", "eps": f32_decimal(c.rms_norm_eps), "offset": 0.0},
        "rope": full_rope,
        "layers": layers,
        "final_norm": true,
        "heads": {"mtp": mtp},
        "activation_dtype": activation_dtype(c.dtype.as_deref().or(c.torch_dtype.as_deref())),
    });

    let h = c.hidden_size;
    let (experts, f) = (c.num_experts, c.moe_intermediate_size);
    let dims = AttnDims {
        hidden: h,
        head_dim,
        q_dim: c.num_attention_heads * head_dim,
        kv_dim: c.num_key_value_heads * head_dim,
        bias: false,
    };
    let t = OutTensor::new;
    // One block: attention, then the MoE FFN. `src` / `dst` name the layer's tensors (an MTP
    // block is a regular block under `mtp.0.`).
    let block = |src: &dyn Fn(&str) -> String, dst: &dyn Fn(&str) -> String| {
        let mut out = attention_tensors(&dims, src, dst);
        out.extend([
            t(
                dst("ffn_norm"),
                vec![h],
                vec![src("post_attention_layernorm.weight")],
            ),
            t(
                dst("ffn.router"),
                vec![experts, h],
                vec![src("mlp.gate.weight")],
            )
            .full_precision(),
            t(
                dst("ffn.experts.gate_up"),
                vec![experts * 2 * f, h],
                vec![
                    src("mlp.experts.gate_proj.weight"),
                    src("mlp.experts.up_proj.weight"),
                ],
            )
            .interleaved(experts),
            t(
                dst("ffn.experts.down"),
                vec![experts * h, f],
                vec![src("mlp.experts.down_proj.weight")],
            )
            .interleaved(experts),
        ]);
        out
    };

    let mut tensors = vec![t(
        "tok_embd".into(),
        vec![c.vocab_size, h],
        vec!["model.embed_tokens.weight".into()],
    )];
    for i in 0..c.num_hidden_layers {
        tensors.extend(block(&|s| format!("model.layers.{i}.{s}"), &|s| {
            format!("layers.{i}.{s}")
        }));
    }
    tensors.push(t(
        "output_norm".into(),
        vec![h],
        vec!["model.norm.weight".into()],
    ));
    let mut dropped_duplicates = Vec::new();
    if c.tie_word_embeddings {
        dropped_duplicates.push(("lm_head.weight".into(), "model.embed_tokens.weight".into()));
    } else {
        tensors.push(t(
            "lm_head".into(),
            vec![c.vocab_size, h],
            vec!["lm_head.weight".into()],
        ));
    }
    if n_mtp == 1 {
        // The MTP block follows the trunk in the GGUF (block `n_layers`).
        let src = |s: &str| format!("model.layers.{}.{s}", c.num_hidden_layers);
        let dst = |s: &str| format!("mtp.0.{s}");
        let norm = |name: &str, from: &str| t(dst(name), vec![h], vec![src(from)]);
        tensors.extend([
            norm("enorm", "enorm.weight"),
            norm("hnorm", "hnorm.weight"),
            t(dst("eh_proj"), vec![h, 2 * h], vec![src("eh_proj.weight")]),
            norm("norm", "shared_head.norm.weight"),
        ]);
        tensors.extend(block(&src, &dst));
    }

    Ok(ArchPlan {
        arch,
        tensors,
        dropped_duplicates,
    })
}

/// Rebuilds the config.json fields [`plan`] reads from `mellum.*` GGUF metadata (llama.cpp
/// `conversion/mellum.py`, `src/models/mellum.cpp`). What GGUF expresses through tensors (tied
/// output, the MTP block) is read from the tensor table.
pub fn config_from_gguf(file: &GgufFile) -> Result<Value, ArchError> {
    let key = |k: &str| format!("mellum.{k}");
    let get = |k: &str| file.get(&key(k));
    let int = |k: &str| {
        get(k)
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| ArchError::Config(format!("GGUF missing integer {}", key(k))))
    };
    let float = |k: &str| {
        get(k)
            .and_then(GgufValue::as_f64)
            .ok_or_else(|| ArchError::Config(format!("GGUF missing float {}", key(k))))
    };
    let has = |name: &str| file.tensors.iter().any(|t| t.name == name);

    if get("expert_gating_func")
        .and_then(GgufValue::as_u64)
        .is_some_and(|f| f != 1)
    {
        return unsupported("expert_gating_func is not softmax");
    }
    let embd = file
        .tensors
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .ok_or_else(|| ArchError::Config("GGUF has no token_embd.weight".into()))?;
    let vocab_size = *embd
        .dims
        .get(1)
        .ok_or_else(|| ArchError::Config("token_embd.weight is not 2-D".into()))?;
    let n_heads = int("attention.head_count")?;
    let hidden = int("embedding_length")?;
    let head_dim = match get("attention.key_length") {
        Some(v) => v
            .as_u64()
            .ok_or_else(|| ArchError::Config("attention.key_length is not an integer".into()))?,
        None => hidden / n_heads.max(1),
    };
    if get("attention.value_length")
        .and_then(GgufValue::as_u64)
        .is_some_and(|v| v != head_dim)
    {
        return unsupported("attention.value_length differs from key_length");
    }

    // `block_count` counts the MTP blocks after the trunk.
    let n_next = get("nextn_predict_layers")
        .and_then(GgufValue::as_u64)
        .unwrap_or(0);
    let n_main = int("block_count")?
        .checked_sub(n_next)
        .filter(|&n| n > 0)
        .ok_or_else(|| ArchError::Config("block_count is not above nextn_predict_layers".into()))?;
    let with_mtp = n_next > 0 && has(&format!("blk.{n_main}.nextn.eh_proj.weight"));
    let n_mtp = if with_mtp { n_next } else { 0 };

    let freq_base = float("rope.freq_base")?;
    let full_rope = match get("rope.scaling.type").and_then(GgufValue::as_str) {
        None | Some("none") => json!({"rope_type": "default", "rope_theta": freq_base}),
        Some("yarn") => {
            let mut p = json!({
                "rope_type": "yarn",
                "rope_theta": freq_base,
                "factor": float("rope.scaling.factor")?,
                "original_max_position_embeddings": int("rope.scaling.original_context_length")?,
            });
            for (hf, gguf) in [
                ("beta_fast", "rope.scaling.yarn_beta_fast"),
                ("beta_slow", "rope.scaling.yarn_beta_slow"),
                ("attention_factor", "rope.scaling.yarn_attn_factor"),
            ] {
                if get(gguf).is_some() {
                    p[hf] = json!(float(gguf)?);
                }
            }
            p
        }
        Some(kind) => json!({"rope_type": kind, "rope_theta": freq_base}),
    };
    let swa_base = get("rope.freq_base_swa")
        .and_then(GgufValue::as_f64)
        .unwrap_or(freq_base);

    let mut config = json!({
        "model_type": "mellum",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "num_hidden_layers": n_main,
        "num_attention_heads": n_heads,
        "num_key_value_heads": int("attention.head_count_kv")?,
        "head_dim": head_dim,
        "moe_intermediate_size": int("expert_feed_forward_length")?,
        "num_experts": int("expert_count")?,
        "num_experts_per_tok": int("expert_used_count")?,
        "rms_norm_eps": float("attention.layer_norm_rms_epsilon")?,
        "max_position_embeddings": int("context_length")?,
        "tie_word_embeddings": !has("output.weight"),
        "attention_bias": has("blk.0.attn_q.bias"),
        "hidden_act": "silu",
        "num_nextn_predict_layers": n_mtp,
        "rope_parameters": {
            "full_attention": full_rope,
            "sliding_attention": {"rope_type": "default", "rope_theta": swa_base},
        },
    });
    if let Some(&GgufValue::Bool(norm)) = get("expert_weights_norm") {
        config["norm_topk_prob"] = json!(norm);
    }
    if let Some(window) = get("attention.sliding_window") {
        let window = window.as_u64().ok_or_else(|| {
            ArchError::Config("attention.sliding_window is not an integer".into())
        })?;
        // One flag per block, the MTP block's last.
        let pattern = get("attention.sliding_window_pattern")
            .and_then(GgufValue::as_bools)
            .filter(|p| p.len() as u64 >= n_main + n_mtp)
            .ok_or_else(|| {
                ArchError::Config("GGUF has no usable attention.sliding_window_pattern".into())
            })?;
        let name = |&swa: &bool| {
            if swa {
                "sliding_attention"
            } else {
                "full_attention"
            }
        };
        let main = n_main as usize;
        config["use_sliding_window"] = json!(true);
        config["sliding_window"] = json!(window);
        config["layer_types"] = json!(pattern[..main].iter().map(name).collect::<Vec<_>>());
        if n_mtp > 0 {
            config["mtp_layer_types"] = json!(
                pattern[main..main + n_mtp as usize]
                    .iter()
                    .map(name)
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(config)
}

/// llama.cpp tensor name -> HF name for the Mellum FFN and MTP parts. The MTP block is block
/// `n_layers` in the GGUF; its `nextn.*` tensors map to `model.layers.<n>.eh_proj` etc., as
/// llama.cpp's converter names them in the other direction.
pub fn hf_name(gguf: &str) -> String {
    hf_name_with(gguf, |part| match part {
        "ffn_gate_inp" => Some("mlp.gate"),
        "ffn_gate_exps" => Some("mlp.experts.gate_proj"),
        "ffn_up_exps" => Some("mlp.experts.up_proj"),
        "ffn_down_exps" => Some("mlp.experts.down_proj"),
        "nextn.eh_proj" => Some("eh_proj"),
        "nextn.enorm" => Some("enorm"),
        "nextn.hnorm" => Some("hnorm"),
        "nextn.shared_head_norm" => Some("shared_head.norm"),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP config.json (revision 6eab2856), trimmed to
    /// the fields we read; layer_types as in the file (3 sliding, 1 full, 7 times).
    fn real_config() -> Value {
        let types: Vec<&str> = (0..28)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        json!({
            "model_type": "mellum", "attention_bias": false, "dtype": "bfloat16",
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 2304,
            "intermediate_size": 7168, "layer_types": types,
            "mlp_layer_types": vec!["sparse"; 28], "max_position_embeddings": 131072,
            "moe_intermediate_size": 896, "norm_topk_prob": true, "num_attention_heads": 32,
            "num_experts": 64, "num_experts_per_tok": 8, "num_hidden_layers": 28,
            "num_key_value_heads": 4, "num_nextn_predict_layers": 1, "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "yarn", "rope_theta": 500000.0, "factor": 16.0,
                    "original_max_position_embeddings": 8192, "beta_fast": 32.0,
                    "beta_slow": 1.0, "attention_factor": 1.2772588722239782
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0}
            },
            "sliding_window": 1024, "tie_word_embeddings": false, "use_sliding_window": true,
            "vocab_size": 98304
        })
    }

    fn swa_layer() -> Value {
        json!({
            "mixer": {
                "kind": "swa", "n_heads": 32, "n_kv_heads": 4, "head_dim": 128,
                "qk_norm": true, "bias": false, "window": 1024,
                "rope": {"kind": "neox", "theta": 500000.0, "rotary_dim": 128, "scaling": null}
            },
            "ffn": {
                "kind": "moe", "n_experts": 64, "top_k": 8, "n_shared": 0,
                "expert_intermediate": 896,
                "router": {"score": "softmax", "norm_topk": true}
            }
        })
    }

    fn gqa_layer() -> Value {
        let mut layer = swa_layer();
        layer["mixer"] = json!({
            "kind": "gqa", "n_heads": 32, "n_kv_heads": 4, "head_dim": 128,
            "qk_norm": true, "bias": false
        });
        layer
    }

    fn real_descriptor() -> Value {
        json!({
            "arch_version": 1, "vocab_size": 98304, "hidden": 2304, "n_layers": 28,
            "context_length": 131072, "tie_embeddings": false,
            "norm": {"kind": "rmsnorm", "eps": 1e-6, "offset": 0.0},
            "rope": {
                "kind": "neox", "theta": 500000.0, "rotary_dim": 128,
                "scaling": {
                    "kind": "yarn", "factor": 16.0, "original_context": 8192,
                    "beta_fast": 32.0, "beta_slow": 1.0, "attention_factor": 1.2772589
                }
            },
            "layers": {
                "pattern": [swa_layer(), swa_layer(), swa_layer(), gqa_layer()], "repeat": 7
            },
            "final_norm": true,
            "heads": {"mtp": {"layers": [swa_layer()]}},
            "activation_dtype": "bf16"
        })
    }

    #[test]
    fn descriptor_of_the_real_config() -> Result<(), ArchError> {
        assert_eq!(plan(&real_config())?.arch, real_descriptor());

        // A missing attention factor is HF's default, as the same f32 decimal.
        let mut cfg = real_config();
        cfg["rope_parameters"]["full_attention"]
            .as_object_mut()
            .map(|o| o.remove("attention_factor"));
        assert_eq!(plan(&cfg)?.arch, real_descriptor());

        // No MTP head, and a non-periodic layer pattern written out in full.
        let mut cfg = real_config();
        cfg["num_nextn_predict_layers"] = json!(0);
        cfg["num_hidden_layers"] = json!(3);
        cfg["layer_types"] = json!(["sliding_attention", "full_attention", "full_attention"]);
        let arch = plan(&cfg)?.arch;
        assert_eq!(arch["heads"]["mtp"], Value::Null);
        assert_eq!(
            arch["layers"],
            json!([swa_layer(), gqa_layer(), gqa_layer()])
        );
        Ok(())
    }

    #[test]
    fn tensors_follow_canonical_names_and_shapes() -> Result<(), ArchError> {
        let p = plan(&real_config())?;
        // tok_embd + 28 x (5 attention + ffn_norm + router + 2 experts) + output_norm +
        // lm_head + MTP (4 + 9).
        assert_eq!(p.tensors.len(), 1 + 28 * 9 + 2 + 4 + 9);
        let find = |n: &str| {
            p.tensors
                .iter()
                .find(|t| t.name == n)
                .ok_or_else(|| ArchError::Config(format!("no tensor {n}")))
        };
        let gate_up = find("layers.5.ffn.experts.gate_up")?;
        assert_eq!(gate_up.shape, vec![64 * 2 * 896, 2304]);
        assert_eq!(gate_up.groups, 64);
        assert_eq!(
            gate_up.sources,
            vec![
                "model.layers.5.mlp.experts.gate_proj.weight",
                "model.layers.5.mlp.experts.up_proj.weight"
            ]
        );
        let down = find("layers.5.ffn.experts.down")?;
        assert_eq!(
            (down.shape.clone(), down.groups),
            (vec![64 * 2304, 896], 64)
        );
        let router = find("layers.0.ffn.router")?;
        assert_eq!(router.shape, vec![64, 2304]);
        assert!(router.full_precision && router.groups == 1);
        assert_eq!(find("layers.0.attn.qkv")?.shape, vec![4096 + 2 * 512, 2304]);
        assert_eq!(find("lm_head")?.shape, vec![98304, 2304]);

        assert_eq!(find("mtp.0.eh_proj")?.shape, vec![2304, 2 * 2304]);
        assert_eq!(
            find("mtp.0.eh_proj")?.sources,
            vec!["model.layers.28.eh_proj.weight"]
        );
        assert_eq!(
            find("mtp.0.norm")?.sources,
            vec!["model.layers.28.shared_head.norm.weight"]
        );
        assert_eq!(
            find("mtp.0.attn.qkv")?.sources[0],
            "model.layers.28.self_attn.q_proj.weight"
        );
        assert_eq!(find("mtp.0.ffn.experts.gate_up")?.groups, 64);
        for name in [
            "mtp.0.enorm",
            "mtp.0.hnorm",
            "mtp.0.attn_norm",
            "mtp.0.ffn_norm",
        ] {
            assert_eq!(find(name)?.shape, vec![2304]);
        }
        Ok(())
    }

    #[test]
    fn gguf_metadata_gives_the_same_descriptor() -> Result<(), Box<dyn std::error::Error>> {
        use crate::testing::{Tensor, Value as V, gguf};
        let u = |x: u32| V::U32(x);
        let tensor = |name: &str, dims: Vec<u64>| Tensor {
            name: name.into(),
            data: vec![0; 4 * dims.iter().product::<u64>() as usize],
            dims,
            ggml_type: 0,
        };
        // Metadata of JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF (mtp/...Q4_K_M.gguf): 29
        // blocks, the last being the MTP block; stand-in tensors (names and token_embd dims).
        let pattern: Vec<bool> = (0..29).map(|i| i % 4 != 3).collect();
        let kv = |with_nextn_key: bool| {
            let mut kv = vec![
                ("general.architecture", V::Str("mellum".into())),
                ("mellum.block_count", u(29)),
                ("mellum.context_length", u(131072)),
                ("mellum.embedding_length", u(2304)),
                ("mellum.feed_forward_length", u(7168)),
                ("mellum.attention.head_count", u(32)),
                ("mellum.attention.head_count_kv", u(4)),
                ("mellum.rope.scaling.type", V::Str("yarn".into())),
                ("mellum.rope.scaling.factor", V::F32(16.0)),
                ("mellum.rope.scaling.original_context_length", u(8192)),
                ("mellum.rope.scaling.yarn_attn_factor", V::F32(1.277_258_9)),
                ("mellum.rope.scaling.yarn_beta_fast", V::F32(32.0)),
                ("mellum.rope.scaling.yarn_beta_slow", V::F32(1.0)),
                ("mellum.rope.freq_base", V::F32(500000.0)),
                ("mellum.rope.freq_base_swa", V::F32(500000.0)),
                ("mellum.attention.layer_norm_rms_epsilon", V::F32(1e-6)),
                ("mellum.expert_count", u(64)),
                ("mellum.expert_used_count", u(8)),
                ("mellum.attention.key_length", u(128)),
                ("mellum.attention.value_length", u(128)),
                ("mellum.expert_feed_forward_length", u(896)),
                ("mellum.attention.sliding_window", u(1024)),
                (
                    "mellum.attention.sliding_window_pattern",
                    V::BoolArray(pattern.clone()),
                ),
                ("mellum.expert_weights_norm", V::Bool(true)),
            ];
            if with_nextn_key {
                kv.push(("mellum.nextn_predict_layers", u(1)));
            }
            kv
        };
        let tensors = [
            tensor("token_embd.weight", vec![1, 98304]),
            tensor("output.weight", vec![1, 98304]),
            tensor("blk.28.nextn.eh_proj.weight", vec![1]),
        ];
        let buf = gguf(&kv(true), &tensors);
        let from_gguf = plan(&config_from_gguf(&GgufFile::parse(&buf)?)?)?;
        assert_eq!(from_gguf.arch, real_descriptor());
        assert_eq!(from_gguf.arch, plan(&real_config())?.arch);

        // A GGUF without MTP tensors (or without the key) has 28 blocks and no MTP head.
        let mut no_mtp = kv(false);
        no_mtp[1] = ("mellum.block_count", u(28));
        let buf = gguf(&no_mtp, &tensors[..2]);
        let arch = plan(&config_from_gguf(&GgufFile::parse(&buf)?)?)?.arch;
        assert_eq!(arch["heads"]["mtp"], Value::Null);
        assert_eq!(arch["n_layers"], 28);
        Ok(())
    }

    #[test]
    fn gguf_names_map_to_hf_names() {
        assert_eq!(hf_name("output.weight"), "lm_head.weight");
        assert_eq!(
            hf_name("blk.3.ffn_gate_inp.weight"),
            "model.layers.3.mlp.gate.weight"
        );
        assert_eq!(
            hf_name("blk.3.ffn_down_exps.weight"),
            "model.layers.3.mlp.experts.down_proj.weight"
        );
        assert_eq!(
            hf_name("blk.28.nextn.shared_head_norm.weight"),
            "model.layers.28.shared_head.norm.weight"
        );
        assert_eq!(
            hf_name("blk.28.attn_k_norm.weight"),
            "model.layers.28.self_attn.k_norm.weight"
        );
        assert_eq!(hf_name("blk.3.ffn_gate.weight"), "blk.3.ffn_gate.weight");
    }

    #[test]
    fn unsupported_configs() {
        let with = |f: &dyn Fn(&mut Value)| {
            let mut cfg = real_config();
            f(&mut cfg);
            plan(&cfg)
        };
        assert!(matches!(
            with(&|c| c["mlp_layer_types"][3] = json!("dense")),
            Err(ArchError::Unsupported(_))
        ));
        assert!(matches!(
            with(&|c| c["layer_types"][0] = json!("linear_attention")),
            Err(ArchError::Unsupported(_))
        ));
        assert!(matches!(
            with(&|c| c["num_nextn_predict_layers"] = json!(2)),
            Err(ArchError::Unsupported(_))
        ));
        assert!(matches!(
            with(&|c| c["rope_parameters"]["full_attention"]["rope_type"] = json!("linear")),
            Err(ArchError::Unsupported(_))
        ));
        assert!(matches!(
            with(&|c| c["num_experts_per_tok"] = json!(65)),
            Err(ArchError::Config(_))
        ));
        assert!(matches!(
            with(&|c| c["layer_types"] = json!(["full_attention"])),
            Err(ArchError::Config(_))
        ));
    }
}
