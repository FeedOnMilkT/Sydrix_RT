//! Qwen3 dense models (Qwen3-0.6B … 32B): GQA with per-head QK RMSNorm, SwiGLU FFN,
//! NeoX RoPE, pre-norm residual (arch-descriptor.md §7).

use serde::Deserialize;
use serde_json::{Value, json};

use super::{ArchError, ArchPlan, OutTensor};
use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Deserialize)]
struct Config {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    num_key_value_heads: u64,
    head_dim: Option<u64>,
    intermediate_size: u64,
    rms_norm_eps: f64,
    rope_theta: f64,
    max_position_embeddings: u64,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    rope_scaling: Option<Value>,
    #[serde(default)]
    use_sliding_window: bool,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    torch_dtype: Option<String>,
}

fn activation_dtype(torch_dtype: Option<&str>) -> &'static str {
    match torch_dtype {
        Some("float16") => "f16",
        Some("float32") => "f32",
        _ => "bf16",
    }
}

pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let c = Config::deserialize(config).map_err(|e| ArchError::Config(e.to_string()))?;

    // Reject what the descriptor below would describe wrongly; each becomes a descriptor field
    // when a model actually needs it.
    if c.rope_scaling.as_ref().is_some_and(|v| !v.is_null()) {
        return Err(ArchError::Unsupported(
            "rope_scaling is set; only unscaled RoPE is mapped so far".into(),
        ));
    }
    if c.use_sliding_window {
        return Err(ArchError::Unsupported("use_sliding_window = true".into()));
    }
    if let Some(act) = c.hidden_act.as_deref().filter(|a| *a != "silu") {
        return Err(ArchError::Unsupported(format!("hidden_act = {act}")));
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

    let arch = json!({
        "arch_version": 1,
        "vocab_size": c.vocab_size,
        "hidden": c.hidden_size,
        "n_layers": c.num_hidden_layers,
        "context_length": c.max_position_embeddings,
        "tie_embeddings": c.tie_word_embeddings,
        "norm": {"kind": "rmsnorm", "eps": c.rms_norm_eps, "offset": 0.0},
        "rope": {"kind": "neox", "theta": c.rope_theta, "rotary_dim": head_dim, "scaling": null},
        "layers": {
            "pattern": [{
                "mixer": {
                    "kind": "gqa",
                    "n_heads": c.num_attention_heads,
                    "n_kv_heads": c.num_key_value_heads,
                    "head_dim": head_dim,
                    "qk_norm": true,
                    "bias": c.attention_bias,
                },
                "ffn": {"kind": "dense_swiglu", "intermediate": c.intermediate_size},
            }],
            "repeat": c.num_hidden_layers,
        },
        "final_norm": true,
        "heads": {"mtp": null},
        "activation_dtype": activation_dtype(c.torch_dtype.as_deref()),
    });

    let h = c.hidden_size;
    let q_dim = c.num_attention_heads * head_dim;
    let kv_dim = c.num_key_value_heads * head_dim;
    let ff = c.intermediate_size;
    let t = |name: String, shape: Vec<u64>, sources: Vec<String>| OutTensor {
        name,
        shape,
        sources,
    };

    let mut tensors = vec![t(
        "tok_embd".into(),
        vec![c.vocab_size, h],
        vec!["model.embed_tokens.weight".into()],
    )];
    for i in 0..c.num_hidden_layers {
        let src = |s: &str| format!("model.layers.{i}.{s}");
        let dst = |s: &str| format!("layers.{i}.{s}");
        tensors.push(t(
            dst("attn_norm"),
            vec![h],
            vec![src("input_layernorm.weight")],
        ));
        tensors.push(t(
            dst("attn.qkv"),
            vec![q_dim + 2 * kv_dim, h],
            vec![
                src("self_attn.q_proj.weight"),
                src("self_attn.k_proj.weight"),
                src("self_attn.v_proj.weight"),
            ],
        ));
        if c.attention_bias {
            tensors.push(t(
                dst("attn.qkv_bias"),
                vec![q_dim + 2 * kv_dim],
                vec![
                    src("self_attn.q_proj.bias"),
                    src("self_attn.k_proj.bias"),
                    src("self_attn.v_proj.bias"),
                ],
            ));
        }
        tensors.push(t(
            dst("attn.q_norm"),
            vec![head_dim],
            vec![src("self_attn.q_norm.weight")],
        ));
        tensors.push(t(
            dst("attn.k_norm"),
            vec![head_dim],
            vec![src("self_attn.k_norm.weight")],
        ));
        tensors.push(t(
            dst("attn.o"),
            vec![h, q_dim],
            vec![src("self_attn.o_proj.weight")],
        ));
        tensors.push(t(
            dst("ffn_norm"),
            vec![h],
            vec![src("post_attention_layernorm.weight")],
        ));
        tensors.push(t(
            dst("ffn.gate_up"),
            vec![2 * ff, h],
            vec![src("mlp.gate_proj.weight"), src("mlp.up_proj.weight")],
        ));
        tensors.push(t(
            dst("ffn.down"),
            vec![h, ff],
            vec![src("mlp.down_proj.weight")],
        ));
    }
    tensors.push(t(
        "output_norm".into(),
        vec![h],
        vec!["model.norm.weight".into()],
    ));

    let mut dropped_duplicates = Vec::new();
    if c.tie_word_embeddings {
        // Many tied checkpoints still ship lm_head.weight; the converter checks it is identical
        // (and fails if it is present but different).
        dropped_duplicates.push(("lm_head.weight".into(), "model.embed_tokens.weight".into()));
    } else {
        tensors.push(t(
            "lm_head".into(),
            vec![c.vocab_size, h],
            vec!["lm_head.weight".into()],
        ));
    }

    Ok(ArchPlan {
        arch,
        tensors,
        dropped_duplicates,
    })
}

/// GGUF stores float hyperparameters as f32; the shortest decimal that round-trips through f32
/// recovers what config.json says (1e-6, not 9.999999974752427e-7).
fn f32_decimal(x: f64) -> f64 {
    (x as f32).to_string().parse().unwrap_or(x)
}

/// Rebuilds the config.json fields [`plan`] reads from GGUF metadata (llama.cpp
/// `convert_hf_to_gguf.py`, Qwen3Model). Structure that GGUF expresses through tensors (tied
/// output, attention bias) is read from the tensor table.
pub fn config_from_gguf(file: &GgufFile) -> Result<Value, ArchError> {
    let key = |k: &str| format!("qwen3.{k}");
    let get = |k: &str| file.get(&key(k));
    let int = |k: &str| {
        get(k)
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| ArchError::Config(format!("GGUF missing integer {}", key(k))))
    };
    let float = |k: &str| {
        get(k)
            .and_then(GgufValue::as_f64)
            .map(f32_decimal)
            .ok_or_else(|| ArchError::Config(format!("GGUF missing float {}", key(k))))
    };
    let has = |name: &str| file.tensors.iter().any(|t| t.name == name);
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
        return Err(ArchError::Unsupported(
            "attention.value_length differs from key_length".into(),
        ));
    }
    // Any RoPE scaling makes the plan reject the model (same as a config.json with it set).
    let rope_scaling = match get("rope.scaling.type").and_then(GgufValue::as_str) {
        None | Some("none") => Value::Null,
        Some(kind) => json!({"rope_type": kind}),
    };
    Ok(json!({
        "model_type": "qwen3",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "num_hidden_layers": int("block_count")?,
        "num_attention_heads": n_heads,
        "num_key_value_heads": int("attention.head_count_kv")?,
        "head_dim": head_dim,
        "intermediate_size": int("feed_forward_length")?,
        "rms_norm_eps": float("attention.layer_norm_rms_epsilon")?,
        "rope_theta": float("rope.freq_base")?,
        "max_position_embeddings": int("context_length")?,
        "tie_word_embeddings": !has("output.weight"),
        "attention_bias": has("blk.0.attn_q.bias"),
        "rope_scaling": rope_scaling,
        "use_sliding_window": false,
        "hidden_act": "silu",
    }))
}

/// llama.cpp tensor name -> HF name (`gguf-py` `TensorNameMap` for Qwen3). Unknown names are
/// returned unchanged so the converter reports them as unmapped.
pub fn hf_name(gguf: &str) -> String {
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
    let hf = match part {
        "attn_norm" => "input_layernorm",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_output" => "self_attn.o_proj",
        "attn_q_norm" => "self_attn.q_norm",
        "attn_k_norm" => "self_attn.k_norm",
        "ffn_norm" => "post_attention_layernorm",
        "ffn_gate" => "mlp.gate_proj",
        "ffn_up" => "mlp.up_proj",
        "ffn_down" => "mlp.down_proj",
        _ => return gguf.to_string(),
    };
    format!("model.layers.{layer}.{hf}.{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen/Qwen3-0.6B config.json (revision c1899de2), trimmed to the fields we read.
    fn qwen3_0_6b() -> Value {
        json!({
            "model_type": "qwen3", "attention_bias": false, "head_dim": 128,
            "hidden_act": "silu", "hidden_size": 1024, "intermediate_size": 3072,
            "max_position_embeddings": 40960, "num_attention_heads": 16,
            "num_hidden_layers": 28, "num_key_value_heads": 8, "rms_norm_eps": 1e-6,
            "rope_scaling": null, "rope_theta": 1000000, "tie_word_embeddings": true,
            "torch_dtype": "bfloat16", "use_sliding_window": false, "vocab_size": 151936
        })
    }

    #[test]
    fn descriptor_matches_spec_example() -> Result<(), ArchError> {
        let p = plan(&qwen3_0_6b())?;
        // arch-descriptor.md §7, field by field.
        let expected = json!({
            "arch_version": 1, "vocab_size": 151936, "hidden": 1024, "n_layers": 28,
            "context_length": 40960, "tie_embeddings": true,
            "norm": {"kind": "rmsnorm", "eps": 1e-6, "offset": 0.0},
            "rope": {"kind": "neox", "theta": 1000000.0, "rotary_dim": 128, "scaling": null},
            "layers": {"pattern": [{
                "mixer": {"kind": "gqa", "n_heads": 16, "n_kv_heads": 8, "head_dim": 128,
                          "qk_norm": true, "bias": false},
                "ffn": {"kind": "dense_swiglu", "intermediate": 3072}}], "repeat": 28},
            "final_norm": true, "heads": {"mtp": null}, "activation_dtype": "bf16"
        });
        assert_eq!(p.arch, expected);
        Ok(())
    }

    #[test]
    fn tensors_follow_canonical_names_and_shapes() -> Result<(), ArchError> {
        let p = plan(&qwen3_0_6b())?;
        // tok_embd + 28 layers x 8 + output_norm; no lm_head (tied).
        assert_eq!(p.tensors.len(), 1 + 28 * 8 + 1);
        let find = |n: &str| p.tensors.iter().find(|t| t.name == n);
        let qkv = find("layers.0.attn.qkv").ok_or(ArchError::Config("qkv".into()))?;
        assert_eq!(qkv.shape, vec![4096, 1024]);
        assert_eq!(qkv.sources.len(), 3);
        assert!(qkv.sources[0].ends_with("q_proj.weight"));
        assert!(qkv.sources[2].ends_with("v_proj.weight"));
        let gate_up = find("layers.27.ffn.gate_up").ok_or(ArchError::Config("gate_up".into()))?;
        assert_eq!(gate_up.shape, vec![6144, 1024]);
        assert!(gate_up.sources[0].ends_with("gate_proj.weight"));
        assert_eq!(
            find("layers.3.attn.o").map(|t| t.shape.clone()),
            Some(vec![1024, 2048])
        );
        assert_eq!(
            find("layers.3.ffn.down").map(|t| t.shape.clone()),
            Some(vec![1024, 3072])
        );
        assert!(find("lm_head").is_none());
        assert_eq!(
            p.dropped_duplicates,
            vec![("lm_head.weight".into(), "model.embed_tokens.weight".into())]
        );
        Ok(())
    }

    #[test]
    fn gguf_metadata_gives_the_same_descriptor() -> Result<(), Box<dyn std::error::Error>> {
        use crate::gguf::build::{Tensor, Value as V, gguf};
        let u = |x: u32| V::U32(x);
        let tensor = |name: &str, dims: Vec<u64>| Tensor {
            name: name.into(),
            data: vec![0; 4 * dims.iter().product::<u64>() as usize],
            dims,
            ggml_type: 0,
        };
        // Metadata of Qwen/Qwen3-0.6B-GGUF (Q8_0); tensors are stand-ins (only names / dims of
        // token_embd are read).
        let buf = gguf(
            &[
                ("general.architecture", V::Str("qwen3".into())),
                ("qwen3.block_count", u(28)),
                ("qwen3.context_length", u(40960)),
                ("qwen3.embedding_length", u(1024)),
                ("qwen3.feed_forward_length", u(3072)),
                ("qwen3.attention.head_count", u(16)),
                ("qwen3.attention.head_count_kv", u(8)),
                ("qwen3.rope.freq_base", V::F32(1_000_000.0)),
                ("qwen3.attention.layer_norm_rms_epsilon", V::F32(1e-6)),
                ("qwen3.attention.key_length", u(128)),
                ("qwen3.attention.value_length", u(128)),
            ],
            &[
                tensor("token_embd.weight", vec![1, 151936]),
                tensor("blk.0.attn_q.weight", vec![1]),
            ],
        );
        let file = GgufFile::parse(&buf)?;
        let from_gguf = plan(&config_from_gguf(&file)?)?;
        assert_eq!(from_gguf.arch, plan(&qwen3_0_6b())?.arch);
        Ok(())
    }

    #[test]
    fn gguf_names_map_to_hf_names() {
        assert_eq!(hf_name("token_embd.weight"), "model.embed_tokens.weight");
        assert_eq!(hf_name("output.weight"), "lm_head.weight");
        assert_eq!(
            hf_name("blk.12.attn_k_norm.weight"),
            "model.layers.12.self_attn.k_norm.weight"
        );
        assert_eq!(
            hf_name("blk.0.attn_q.bias"),
            "model.layers.0.self_attn.q_proj.bias"
        );
        assert_eq!(
            hf_name("blk.3.ffn_down.weight"),
            "model.layers.3.mlp.down_proj.weight"
        );
        assert_eq!(hf_name("blk.3.mystery.weight"), "blk.3.mystery.weight");
        assert_eq!(hf_name("rope_freqs.weight"), "rope_freqs.weight");
    }

    #[test]
    fn untied_and_unsupported_configs() -> Result<(), ArchError> {
        let mut cfg = qwen3_0_6b();
        cfg["tie_word_embeddings"] = json!(false);
        assert!(plan(&cfg)?.tensors.iter().any(|t| t.name == "lm_head"));

        let mut cfg = qwen3_0_6b();
        cfg["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0});
        assert!(matches!(plan(&cfg), Err(ArchError::Unsupported(_))));

        let mut cfg = qwen3_0_6b();
        cfg["num_key_value_heads"] = json!(5);
        assert!(matches!(plan(&cfg), Err(ArchError::Config(_))));

        let mut cfg = qwen3_0_6b();
        cfg["model_type"] = json!("llama");
        assert_eq!(
            super::super::plan(&cfg),
            Err(ArchError::UnsupportedModelType("llama".into()))
        );
        Ok(())
    }
}
