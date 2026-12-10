//! Qwen3 dense models (Qwen3-0.6B … 32B): GQA with per-head QK RMSNorm, SwiGLU FFN,
//! NeoX RoPE, pre-norm residual (arch-descriptor.md §7).

use serde::Deserialize;
use serde_json::{Value, json};

use super::{ArchError, ArchPlan, OutTensor};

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
