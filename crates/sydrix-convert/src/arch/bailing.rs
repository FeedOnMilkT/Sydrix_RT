//! Ling-3.0-tiny (inclusionAI Bailing hybrid; GGUF architecture `bailingmoe3`): Kimi delta
//! attention (`kda`) layers with a gated MLA layer after every `layer_group_size - 1` of them,
//! a dense SwiGLU FFN in the leading layers and a sigmoid-routed MoE with shared experts in the
//! rest (arch-descriptor.md §4.2, §4.3, §4.4, §5).
//!
//! The same descriptor must come out of the HF `config.json` and of the GGUF metadata. HF
//! derives the layer kinds from `layer_group_size`; the GGUF spells them out as a per-layer
//! `head_count_kv` (0 = KDA), so the rebuilt config carries an explicit `layer_types`.

use serde::Deserialize;
use serde_json::{Value, json};

use super::{ArchError, ArchPlan, OutTensor, activation_dtype, f32_decimal, hf_name_with};
use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Deserialize)]
struct Config {
    vocab_size: u64,
    hidden_size: u64,
    num_hidden_layers: u64,
    num_attention_heads: u64,
    /// The KDA head width.
    head_dim: u64,
    intermediate_size: u64,
    max_position_embeddings: u64,
    rms_norm_eps: f64,
    rope_theta: f64,
    rope_interleave: Option<bool>,
    rope_scaling: Option<Value>,
    rotary_dim: Option<u64>,
    #[serde(default)]
    tie_word_embeddings: bool,
    hidden_act: Option<String>,
    #[serde(default)]
    use_qkv_bias: bool,
    #[serde(default)]
    use_bias: bool,
    /// May be longer than `num_hidden_layers` (a truncated model): the first entries count.
    layer_types: Option<Vec<String>>,
    layer_group_size: Option<u64>,

    // KDA
    short_conv_kernel_size: u64,
    kda_lower_bound: f64,
    #[serde(default)]
    kda_safe_gate: bool,
    #[serde(default)]
    no_kda_lora: bool,
    #[serde(default)]
    use_kda_lora: bool,
    linear_silu: Option<bool>,

    // Gated MLA
    q_lora_rank: Option<u64>,
    kv_lora_rank: u64,
    qk_nope_head_dim: u64,
    qk_rope_head_dim: u64,
    v_head_dim: u64,
    gated_attention_proj_granularity_type: Option<String>,

    // FFN
    #[serde(default)]
    first_k_dense_replace: u64,
    moe_intermediate_size: u64,
    moe_shared_expert_intermediate_size: Option<u64>,
    num_shared_experts: Option<u64>,
    num_experts: u64,
    num_experts_per_tok: u64,
    n_group: Option<u64>,
    topk_group: Option<u64>,
    routed_scaling_factor: f64,
    norm_topk_prob: bool,
    score_function: String,
    moe_router_enable_expert_bias: bool,
    scale_router_input: Option<bool>,
    expert_swiglu_limit_list: Option<Value>,
    share_expert_swiglu_limit_list: Option<Value>,
    num_nextn_predict_layers: Option<u64>,

    dtype: Option<String>,
    torch_dtype: Option<String>,
}

fn unsupported<T>(msg: impl Into<String>) -> Result<T, ArchError> {
    Err(ArchError::Unsupported(msg.into()))
}

fn config_err<T>(msg: impl Into<String>) -> Result<T, ArchError> {
    Err(ArchError::Config(msg.into()))
}

const MLA: &str = "full_attention";
const KDA: &str = "linear_attention";

/// `true` for a gated-MLA layer, `false` for a KDA one: the explicit `layer_types`, else HF's
/// rule (every `layer_group_size`-th layer, and any layers past the last whole group).
fn layer_kinds(c: &Config) -> Result<Vec<bool>, ArchError> {
    let n = c.num_hidden_layers;
    if let Some(types) = &c.layer_types {
        let first = types
            .get(..n as usize)
            .ok_or_else(|| ArchError::Config("layer_types shorter than layers".into()))?;
        return first
            .iter()
            .map(|t| match t.as_str() {
                MLA => Ok(true),
                KDA => Ok(false),
                other => unsupported(format!("layer type '{other}'")),
            })
            .collect();
    }
    let group = c
        .layer_group_size
        .filter(|&g| g > 0)
        .ok_or_else(|| ArchError::Config("layer_group_size missing".into()))?;
    Ok((0..n)
        .map(|i| (i + 1) % group == 0 || i >= n / group * group)
        .collect())
}

/// Writes `layer_types` for the full model into config.json, so that keeping only the first
/// layers (`truncate_layers`) keeps their kinds: HF's rule depends on the total layer count.
pub fn pin_layer_types(config: &mut Value) -> Result<(), ArchError> {
    if config.get("layer_types").is_some() {
        return Ok(());
    }
    let c = Config::deserialize(&*config).map_err(|e| ArchError::Config(e.to_string()))?;
    let types: Vec<&str> = layer_kinds(&c)?
        .iter()
        .map(|&mla| if mla { MLA } else { KDA })
        .collect();
    config["layer_types"] = json!(types);
    Ok(())
}

pub fn plan(config: &Value) -> Result<ArchPlan, ArchError> {
    let c = Config::deserialize(config).map_err(|e| ArchError::Config(e.to_string()))?;

    // What the engine contract cannot express is refused rather than ignored.
    if c.use_kda_lora || !c.no_kda_lora {
        return unsupported("KDA LoRA projections");
    }
    if !c.kda_safe_gate {
        return unsupported("kda_safe_gate = false");
    }
    if c.linear_silu == Some(false) {
        return unsupported("linear_silu = false");
    }
    if c.gated_attention_proj_granularity_type.as_deref() != Some("head_wise") {
        return unsupported("an attention gate that is not per head");
    }
    if c.use_qkv_bias || c.use_bias {
        return unsupported("attention bias");
    }
    if c.rope_scaling.as_ref().is_some_and(|s| !s.is_null()) {
        return unsupported("rope_scaling");
    }
    if c.rope_interleave != Some(true) {
        return unsupported("rope_interleave = false (only adjacent pairs)");
    }
    if let Some(act) = c.hidden_act.as_deref().filter(|a| *a != "silu") {
        return unsupported(format!("hidden_act = {act}"));
    }
    if c.score_function != "sigmoid" {
        return unsupported(format!("score_function = {}", c.score_function));
    }
    if c.scale_router_input == Some(true) {
        return unsupported("scale_router_input = true");
    }
    if c.expert_swiglu_limit_list.is_some() || c.share_expert_swiglu_limit_list.is_some() {
        return unsupported("SwiGLU clamps (expert_swiglu_limit_list)");
    }
    if c.num_nextn_predict_layers.unwrap_or(0) > 0 {
        return unsupported("MTP layers");
    }
    let q_rank = c
        .q_lora_rank
        .ok_or_else(|| ArchError::Unsupported("MLA without q_lora_rank".into()))?;

    let (h, heads, d) = (c.hidden_size, c.num_attention_heads, c.head_dim);
    let rope_dim = c.qk_rope_head_dim;
    if heads == 0 || d == 0 || c.kv_lora_rank == 0 || q_rank == 0 || c.v_head_dim == 0 {
        return config_err("head counts, head and rank sizes must be positive");
    }
    if c.qk_nope_head_dim == 0 || rope_dim == 0 || rope_dim % 2 != 0 {
        return config_err(format!(
            "qk_nope_head_dim {} must be > 0 and qk_rope_head_dim {rope_dim} even and > 0",
            c.qk_nope_head_dim
        ));
    }
    if c.rotary_dim.is_some_and(|r| r != rope_dim) {
        return config_err("rotary_dim differs from qk_rope_head_dim");
    }
    if c.short_conv_kernel_size < 2 || c.kda_lower_bound >= 0.0 {
        return config_err("short_conv_kernel_size must be >= 2 and kda_lower_bound < 0");
    }

    // The shared experts are `num_shared_experts` experts of the routed width, as one MLP.
    let (e, f, top_k) = (
        c.num_experts,
        c.moe_intermediate_size,
        c.num_experts_per_tok,
    );
    let n_shared = c.num_shared_experts.unwrap_or(0);
    if n_shared > 0 {
        let width = c.moe_shared_expert_intermediate_size.ok_or_else(|| {
            ArchError::Config("moe_shared_expert_intermediate_size missing".into())
        })? * n_shared;
        if width != n_shared * f {
            return unsupported(format!(
                "shared experts of width {width}, not {n_shared} x {f}"
            ));
        }
    }
    let (groups, groups_used) = (c.n_group.unwrap_or(1), c.topk_group.unwrap_or(1));
    if groups == 0 || e % groups != 0 {
        return unsupported(format!("{e} experts in {groups} groups"));
    }
    if groups_used == 0 || groups_used > groups || top_k == 0 || top_k > groups_used * (e / groups)
    {
        return config_err(format!(
            "num_experts_per_tok {top_k} with {groups_used} of {groups} groups of {e} experts"
        ));
    }

    let n = c.num_hidden_layers;
    if n == 0 {
        return config_err("num_hidden_layers is 0");
    }
    let kinds = layer_kinds(&c)?;
    let kda = json!({
        "kind": "kda", "n_heads": heads, "head_dim": d,
        "conv_kernel": c.short_conv_kernel_size,
        "decay_floor": f32_decimal(c.kda_lower_bound),
    });
    let mla = json!({
        "kind": "gated_mla", "n_heads": heads, "q_rank": q_rank,
        "kv_rank": c.kv_lora_rank, "nope_dim": c.qk_nope_head_dim, "v_dim": c.v_head_dim,
    });
    let dense = json!({"kind": "dense_swiglu", "intermediate": c.intermediate_size});
    let moe = json!({
        "kind": "moe", "n_experts": e, "top_k": top_k, "n_shared": n_shared,
        "expert_intermediate": f,
        "router": {
            "score": "sigmoid", "norm_topk": c.norm_topk_prob,
            "scale": f32_decimal(c.routed_scaling_factor),
            "bias": c.moe_router_enable_expert_bias,
            "groups": groups, "groups_used": groups_used,
        },
    });
    let layers: Vec<Value> = (0..n)
        .map(|i| {
            json!({
                "mixer": if kinds[i as usize] { mla.clone() } else { kda.clone() },
                "ffn": if i < c.first_k_dense_replace { dense.clone() } else { moe.clone() },
            })
        })
        .collect();
    let arch = json!({
        "arch_version": 1,
        "vocab_size": c.vocab_size,
        "hidden": h,
        "n_layers": n,
        "context_length": c.max_position_embeddings,
        "tie_embeddings": c.tie_word_embeddings,
        "norm": {"kind": "rmsnorm", "eps": f32_decimal(c.rms_norm_eps), "offset": 0.0},
        "rope": {
            "kind": "gptj", "theta": f32_decimal(c.rope_theta), "rotary_dim": rope_dim,
            "scaling": null,
        },
        "layers": layers,
        "final_norm": true,
        "heads": {"mtp": null},
        "activation_dtype": activation_dtype(c.dtype.as_deref().or(c.torch_dtype.as_deref())),
    });

    let t = OutTensor::new;
    let hd = heads * d;
    let mut tensors = vec![t(
        "tok_embd".into(),
        vec![c.vocab_size, h],
        vec!["model.embed_tokens.weight".into()],
    )];
    for i in 0..n {
        let src = |s: &str| format!("model.layers.{i}.{s}");
        let dst = |s: &str| format!("layers.{i}.{s}");
        tensors.push(t(
            dst("attn_norm"),
            vec![h],
            vec![src("input_layernorm.weight")],
        ));
        if kinds[i as usize] {
            let (nope, v) = (c.qk_nope_head_dim, c.v_head_dim);
            tensors.extend([
                t(
                    dst("attn.down"),
                    vec![q_rank + c.kv_lora_rank + rope_dim + heads, h],
                    vec![
                        src("attention.q_a_proj.weight"),
                        src("attention.kv_a_proj_with_mqa.weight"),
                        src("attention.g_proj.weight"),
                    ],
                ),
                t(
                    dst("attn.q_norm"),
                    vec![q_rank],
                    vec![src("attention.q_a_layernorm.weight")],
                ),
                t(
                    dst("attn.kv_norm"),
                    vec![c.kv_lora_rank],
                    vec![src("attention.kv_a_layernorm.weight")],
                ),
                t(
                    dst("attn.q_up"),
                    vec![heads * (nope + rope_dim), q_rank],
                    vec![src("attention.q_b_proj.weight")],
                ),
                // One 3-D source per tensor: head h is its run h.
                t(
                    dst("attn.k_up_t"),
                    vec![heads * c.kv_lora_rank, nope],
                    vec![src("attention.k_b_proj.weight")],
                )
                .interleaved(heads),
                t(
                    dst("attn.v_up"),
                    vec![heads * v, c.kv_lora_rank],
                    vec![src("attention.v_b_proj.weight")],
                )
                .interleaved(heads),
                t(
                    dst("attn.o"),
                    vec![h, heads * v],
                    vec![src("attention.o_proj.weight")],
                ),
            ]);
        } else {
            tensors.extend([
                // v last: it is the one that may be stored in another type than the rest.
                t(
                    dst("attn.proj"),
                    vec![5 * hd + heads, h],
                    ["q_proj", "k_proj", "f_proj", "g_proj", "b_proj", "v_proj"]
                        .map(|p| src(&format!("attention.{p}.weight")))
                        .to_vec(),
                ),
                t(
                    dst("attn.conv"),
                    vec![3 * hd, c.short_conv_kernel_size],
                    ["q_conv1d", "k_conv1d", "v_conv1d"]
                        .map(|p| src(&format!("attention.{p}.weight")))
                        .to_vec(),
                )
                .full_precision(),
                t(
                    dst("attn.decay_bias"),
                    vec![hd],
                    vec![src("attention.dt.bias")],
                ),
                t(
                    dst("attn.decay_scale"),
                    vec![heads],
                    vec![src("attention.decay_scale")],
                ),
                t(
                    dst("attn.o_norm"),
                    vec![d],
                    vec![src("attention.o_norm.weight")],
                ),
                t(
                    dst("attn.o"),
                    vec![h, hd],
                    vec![src("attention.o_proj.weight")],
                ),
            ]);
        }
        tensors.push(t(
            dst("ffn_norm"),
            vec![h],
            vec![src("post_attention_layernorm.weight")],
        ));
        if i < c.first_k_dense_replace {
            let w = c.intermediate_size;
            tensors.extend([
                t(
                    dst("ffn.gate_up"),
                    vec![2 * w, h],
                    vec![src("mlp.gate_proj.weight"), src("mlp.up_proj.weight")],
                ),
                t(
                    dst("ffn.down"),
                    vec![h, w],
                    vec![src("mlp.down_proj.weight")],
                ),
            ]);
            continue;
        }
        tensors
            .push(t(dst("ffn.router"), vec![e, h], vec![src("mlp.gate.weight")]).full_precision());
        if c.moe_router_enable_expert_bias {
            tensors.push(t(
                dst("ffn.router_bias"),
                vec![e],
                vec![src("mlp.gate.expert.bias")],
            ));
        }
        // Routed experts interleaved per expert, then the shared experts' rows.
        let stack = |name: &str, shape: Vec<u64>, parts: &[&str]| {
            let mut sources: Vec<String> = parts
                .iter()
                .map(|p| src(&format!("mlp.experts.{p}.weight")))
                .collect();
            let tail = if n_shared > 0 { parts.len() } else { 0 };
            sources.extend(
                parts
                    .iter()
                    .take(tail)
                    .map(|p| src(&format!("mlp.shared_experts.{p}.weight"))),
            );
            t(dst(name), shape, sources).interleaved(e).with_tail(tail)
        };
        tensors.extend([
            stack(
                "ffn.experts.gate_up",
                vec![(e + n_shared) * 2 * f, h],
                &["gate_proj", "up_proj"],
            ),
            stack(
                "ffn.experts.down",
                vec![(e + n_shared) * h, f],
                &["down_proj"],
            ),
        ]);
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

    Ok(ArchPlan {
        arch,
        tensors,
        dropped_duplicates,
    })
}

/// Rebuilds the config.json fields [`plan`] reads from `bailingmoe3.*` GGUF metadata (llama.cpp
/// `conversion/bailingmoe3.py`, `src/models/bailingmoe3.cpp`). What GGUF expresses through
/// tensors (tied output, biases, the shape of the attention gate) is read from the tensor table.
pub fn config_from_gguf(file: &GgufFile) -> Result<Value, ArchError> {
    let key = |k: &str| format!("bailingmoe3.{k}");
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
    let flag = |k: &str| match get(k) {
        Some(&GgufValue::Bool(b)) => Ok(b),
        _ => Err(ArchError::Config(format!("GGUF missing flag {}", key(k)))),
    };
    let global = |name: &str| file.tensors.iter().find(|t| t.name == name);
    // A per-layer tensor, by its name without the `blk.N` prefix.
    let layer_tensor = |part: &str| {
        let suffix = format!(".{part}");
        file.tensors.iter().find(|t| t.name.ends_with(&suffix))
    };

    if file.kv.keys().any(|k| k.contains("swiglu_clamp")) {
        return unsupported("SwiGLU clamps");
    }
    if get("rope.scaling.type")
        .and_then(GgufValue::as_str)
        .is_some_and(|t| t != "none")
    {
        return unsupported("rope scaling");
    }
    let score_function = match int("expert_gating_func")? {
        1 => "softmax",
        2 => "sigmoid",
        other => return unsupported(format!("expert_gating_func {other}")),
    };
    let vocab_size = *global("token_embd.weight")
        .and_then(|t| t.dims.get(1))
        .ok_or_else(|| ArchError::Config("GGUF has no 2-D token_embd.weight".into()))?;
    let heads = int("attention.head_count")?;

    // `block_count` counts MTP blocks after the trunk.
    let n_next = get("nextn_predict_layers")
        .and_then(GgufValue::as_u64)
        .unwrap_or(0);
    let n_main = int("block_count")?
        .checked_sub(n_next)
        .filter(|&n| n > 0)
        .ok_or_else(|| ArchError::Config("block_count is not above nextn_predict_layers".into()))?;
    // One head count per block: nonzero = MLA layer.
    let kv_heads = get("attention.head_count_kv")
        .and_then(GgufValue::as_ints)
        .filter(|k| k.len() as u64 >= n_main)
        .ok_or_else(|| ArchError::Config("GGUF has no per-layer head_count_kv".into()))?;
    let layer_types: Vec<&str> = kv_heads
        .iter()
        .map(|&k| if k != 0 { MLA } else { KDA })
        .collect();

    let rope_dim = int("rope.dimension_count")?;
    let nope = int("attention.key_length_mla")?
        .checked_sub(rope_dim)
        .ok_or_else(|| ArchError::Config("key_length_mla is below the rope dimension".into()))?;
    let kv_rank = int("attention.kv_lora_rank")?;
    if int("attention.key_length")? != kv_rank + rope_dim {
        return config_err("attention.key_length is not kv_lora_rank + rope dimension");
    }
    let granularity = match layer_tensor("attn_gate.weight").and_then(|t| t.dims.get(1)) {
        Some(&w) if w != heads => "element_wise",
        _ => "head_wise",
    };
    let biased = file.tensors.iter().any(|t| {
        t.name.ends_with(".bias")
            && !(t.name.ends_with(".exp_probs_b.bias") || t.name.ends_with(".ssm_dt.bias"))
    });
    let scale = float("expert_weights_scale").unwrap_or(1.0);

    let mut config = json!({
        "model_type": "bailing_hybrid",
        "vocab_size": vocab_size,
        "hidden_size": int("embedding_length")?,
        "num_hidden_layers": n_main,
        "num_attention_heads": heads,
        "head_dim": int("kda.head_dim")?,
        "intermediate_size": int("feed_forward_length")?,
        "max_position_embeddings": int("context_length")?,
        "rms_norm_eps": float("attention.layer_norm_rms_epsilon")?,
        "rope_theta": float("rope.freq_base")?,
        "rope_interleave": true,
        "rope_scaling": null,
        "tie_word_embeddings": global("output.weight").is_none(),
        "hidden_act": "silu",
        "use_qkv_bias": biased,
        "layer_types": layer_types,
        "short_conv_kernel_size": int("ssm.conv_kernel")?,
        "kda_lower_bound": float("kda.gate_lower_bound")?,
        "kda_safe_gate": flag("kda.safe_gate")?,
        // The GGUF has full f and g projections; llama.cpp refuses the LoRA form.
        "no_kda_lora": true,
        "use_kda_lora": false,
        "linear_silu": true,
        "kv_lora_rank": kv_rank,
        "qk_nope_head_dim": nope,
        "qk_rope_head_dim": rope_dim,
        "v_head_dim": int("attention.value_length_mla")?,
        "gated_attention_proj_granularity_type": granularity,
        "first_k_dense_replace": get("leading_dense_block_count")
            .and_then(GgufValue::as_u64)
            .unwrap_or(0),
        "moe_intermediate_size": int("expert_feed_forward_length")?,
        "num_shared_experts": get("expert_shared_count")
            .and_then(GgufValue::as_u64)
            .unwrap_or(0),
        "num_experts": int("expert_count")?,
        "num_experts_per_tok": int("expert_used_count")?,
        "n_group": get("expert_group_count").and_then(GgufValue::as_u64).unwrap_or(1),
        "topk_group": get("expert_group_used_count").and_then(GgufValue::as_u64).unwrap_or(1),
        "routed_scaling_factor": if scale == 0.0 { 1.0 } else { scale },
        "norm_topk_prob": flag("expert_weights_norm").unwrap_or(false),
        "score_function": score_function,
        "moe_router_enable_expert_bias": layer_tensor("exp_probs_b.bias").is_some(),
        "num_nextn_predict_layers": n_next,
    });
    if let Some(q) = get("attention.q_lora_rank").and_then(GgufValue::as_u64) {
        config["q_lora_rank"] = json!(q);
    }
    if let Some(w) = get("expert_shared_feed_forward_length").and_then(GgufValue::as_u64) {
        config["moe_shared_expert_intermediate_size"] = json!(w);
    }
    Ok(config)
}

/// llama.cpp tensor name -> HF name. HF's own names are used where there is one; GGUF `ssm_a`
/// holds `exp(A_log)`, so it becomes `decay_scale`, and `attn_k_b` / `attn_v_b` are the two
/// halves of `kv_b_proj`. Names only matter inside the converter.
pub fn hf_name(gguf: &str) -> String {
    // The one tensor without a `.weight` / `.bias` suffix.
    if let Some(layer) = gguf
        .strip_prefix("blk.")
        .and_then(|r| r.strip_suffix(".ssm_a"))
        .filter(|l| l.parse::<u64>().is_ok())
    {
        return format!("model.layers.{layer}.attention.decay_scale");
    }
    hf_name_with(gguf, |part| match part {
        "attn_q" => Some("attention.q_proj"),
        "attn_k" => Some("attention.k_proj"),
        "attn_v" => Some("attention.v_proj"),
        "attn_output" => Some("attention.o_proj"),
        "ssm_f_a" => Some("attention.f_proj"),
        "ssm_g_a" | "attn_gate" => Some("attention.g_proj"),
        "ssm_beta" => Some("attention.b_proj"),
        "ssm_conv1d_q" => Some("attention.q_conv1d"),
        "ssm_conv1d_k" => Some("attention.k_conv1d"),
        "ssm_conv1d_v" => Some("attention.v_conv1d"),
        "ssm_dt" => Some("attention.dt"),
        "ssm_norm" => Some("attention.o_norm"),
        "attn_q_a" => Some("attention.q_a_proj"),
        "attn_q_a_norm" => Some("attention.q_a_layernorm"),
        "attn_q_b" => Some("attention.q_b_proj"),
        "attn_kv_a_mqa" => Some("attention.kv_a_proj_with_mqa"),
        "attn_kv_a_norm" => Some("attention.kv_a_layernorm"),
        "attn_k_b" => Some("attention.k_b_proj"),
        "attn_v_b" => Some("attention.v_b_proj"),
        "ffn_gate" => Some("mlp.gate_proj"),
        "ffn_up" => Some("mlp.up_proj"),
        "ffn_down" => Some("mlp.down_proj"),
        "ffn_gate_inp" => Some("mlp.gate"),
        "exp_probs_b" => Some("mlp.gate.expert"),
        "ffn_gate_exps" => Some("mlp.experts.gate_proj"),
        "ffn_up_exps" => Some("mlp.experts.up_proj"),
        "ffn_down_exps" => Some("mlp.experts.down_proj"),
        "ffn_gate_shexp" => Some("mlp.shared_experts.gate_proj"),
        "ffn_up_shexp" => Some("mlp.shared_experts.up_proj"),
        "ffn_down_shexp" => Some("mlp.shared_experts.down_proj"),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufError;

    /// inclusionAI/Ling-3.0-tiny config.json, trimmed to the fields we read.
    fn real_config() -> Value {
        // Two halves: one `json!` of this size exceeds the macro recursion limit.
        let mut config = json!({
            "model_type": "bailing_hybrid", "torch_dtype": "bfloat16", "head_dim": 128,
            "hidden_act": "silu", "hidden_size": 1536, "intermediate_size": 4608,
            "gated_attention_proj_granularity_type": "head_wise",
            "kda_lower_bound": -5, "kda_safe_gate": true, "no_kda_lora": true,
            "use_kda_lora": false, "linear_silu": true, "kv_lora_rank": 512,
            "q_lora_rank": 256, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
            "v_head_dim": 128, "layer_group_size": 4, "max_position_embeddings": 131072,
            "num_attention_heads": 16, "num_hidden_layers": 24, "rms_norm_eps": 1e-06,
            "rope_interleave": true, "rope_scaling": null, "rope_theta": 6000000,
            "rotary_dim": 64, "short_conv_kernel_size": 4, "tie_word_embeddings": false,
            "use_bias": false, "use_qkv_bias": false, "vocab_size": 157184
        });
        let ffn = json!({
            "first_k_dense_replace": 1, "moe_intermediate_size": 512,
            "moe_router_enable_expert_bias": true,
            "moe_shared_expert_intermediate_size": 512, "n_group": 8, "topk_group": 4,
            "norm_topk_prob": true, "num_experts": 128, "num_experts_per_tok": 8,
            "num_nextn_predict_layers": 0, "num_shared_experts": 1,
            "routed_scaling_factor": 2.5, "scale_router_input": false,
            "score_function": "sigmoid", "expert_swiglu_limit_list": null,
            "share_expert_swiglu_limit_list": null
        });
        if let (Some(base), Some(more)) = (config.as_object_mut(), ffn.as_object()) {
            base.extend(more.clone());
        }
        config
    }

    fn kda_layer(ffn: Value) -> Value {
        json!({
            "mixer": {
                "kind": "kda", "n_heads": 16, "head_dim": 128, "conv_kernel": 4,
                "decay_floor": -5.0
            },
            "ffn": ffn
        })
    }

    fn mla_layer(ffn: Value) -> Value {
        json!({
            "mixer": {
                "kind": "gated_mla", "n_heads": 16, "q_rank": 256, "kv_rank": 512,
                "nope_dim": 128, "v_dim": 128
            },
            "ffn": ffn
        })
    }

    fn moe() -> Value {
        json!({
            "kind": "moe", "n_experts": 128, "top_k": 8, "n_shared": 1,
            "expert_intermediate": 512,
            "router": {
                "score": "sigmoid", "norm_topk": true, "scale": 2.5, "bias": true,
                "groups": 8, "groups_used": 4
            }
        })
    }

    fn dense() -> Value {
        json!({"kind": "dense_swiglu", "intermediate": 4608})
    }

    /// Layer 0 dense, the rest MoE; every fourth layer MLA.
    fn layers(n: u64) -> Vec<Value> {
        (0..n)
            .map(|i| {
                let ffn = if i == 0 { dense() } else { moe() };
                if (i + 1) % 4 == 0 {
                    mla_layer(ffn)
                } else {
                    kda_layer(ffn)
                }
            })
            .collect()
    }

    fn real_descriptor() -> Value {
        json!({
            "arch_version": 1, "vocab_size": 157184, "hidden": 1536, "n_layers": 24,
            "context_length": 131072, "tie_embeddings": false,
            "norm": {"kind": "rmsnorm", "eps": 1e-6, "offset": 0.0},
            "rope": {"kind": "gptj", "theta": 6000000.0, "rotary_dim": 64, "scaling": null},
            "layers": layers(24),
            "final_norm": true, "heads": {"mtp": null}, "activation_dtype": "bf16"
        })
    }

    #[test]
    fn descriptor_of_the_real_config() -> Result<(), ArchError> {
        assert_eq!(plan(&real_config())?.arch, real_descriptor());

        // Without shared experts and router bias: no appended rows, no bias tensor.
        let mut cfg = real_config();
        cfg["num_shared_experts"] = json!(0);
        cfg["moe_router_enable_expert_bias"] = json!(false);
        let p = plan(&cfg)?;
        assert_eq!(p.arch["layers"][1]["ffn"]["n_shared"], 0);
        assert_eq!(p.arch["layers"][1]["ffn"]["router"]["bias"], false);
        let named = |n: &str| p.tensors.iter().find(|t| t.name == n);
        let gate_up =
            named("layers.1.ffn.experts.gate_up").ok_or(ArchError::Config("none".into()))?;
        assert_eq!(gate_up.shape, vec![128 * 2 * 512, 1536]);
        assert_eq!((gate_up.sources.len(), gate_up.tail), (2, 0));
        assert!(named("layers.1.ffn.router_bias").is_none());
        Ok(())
    }

    #[test]
    fn tensors_follow_canonical_names_and_shapes() -> Result<(), ArchError> {
        let p = plan(&real_config())?;
        // tok_embd, output_norm, lm_head; layer 0: 8 + 2; 17 KDA MoE layers x (8 + 4); 6 MLA
        // layers x (9 + 4).
        assert_eq!(p.tensors.len(), 3 + 10 + 17 * 12 + 6 * 13);
        let find = |n: &str| {
            p.tensors
                .iter()
                .find(|t| t.name == n)
                .ok_or_else(|| ArchError::Config(format!("no tensor {n}")))
        };
        let shape_of = |n: &str| find(n).map(|t| t.shape.clone());
        let src = |l: u64, parts: &[&str]| -> Vec<String> {
            parts
                .iter()
                .map(|p| format!("model.layers.{l}.{p}.weight"))
                .collect()
        };

        // Layer 0: KDA with a dense FFN.
        let proj = find("layers.0.attn.proj")?;
        assert_eq!(proj.shape, vec![5 * 2048 + 16, 1536]);
        assert_eq!(
            proj.sources,
            src(
                0,
                &[
                    "attention.q_proj",
                    "attention.k_proj",
                    "attention.f_proj",
                    "attention.g_proj",
                    "attention.b_proj",
                    "attention.v_proj"
                ]
            )
        );
        let conv = find("layers.0.attn.conv")?;
        assert_eq!(conv.shape, vec![3 * 2048, 4]);
        assert!(conv.full_precision);
        assert_eq!(
            conv.sources,
            src(
                0,
                &[
                    "attention.q_conv1d",
                    "attention.k_conv1d",
                    "attention.v_conv1d"
                ]
            )
        );
        assert_eq!(shape_of("layers.0.attn.decay_bias")?, vec![2048]);
        assert_eq!(shape_of("layers.0.attn.decay_scale")?, vec![16]);
        assert_eq!(
            find("layers.0.attn.decay_scale")?.sources,
            vec!["model.layers.0.attention.decay_scale"]
        );
        assert_eq!(shape_of("layers.0.attn.o_norm")?, vec![128]);
        assert_eq!(shape_of("layers.0.attn.o")?, vec![1536, 2048]);
        assert_eq!(shape_of("layers.0.ffn.gate_up")?, vec![2 * 4608, 1536]);
        assert_eq!(shape_of("layers.0.ffn.down")?, vec![1536, 4608]);
        assert!(p.tensors.iter().all(|t| t.name != "layers.0.ffn.router"));

        // Layer 1: KDA with the MoE; routed experts interleaved, shared experts as the tail.
        let gate_up = find("layers.1.ffn.experts.gate_up")?;
        assert_eq!(gate_up.shape, vec![129 * 2 * 512, 1536]);
        assert_eq!((gate_up.groups, gate_up.tail), (128, 2));
        assert_eq!(
            gate_up.sources,
            src(
                1,
                &[
                    "mlp.experts.gate_proj",
                    "mlp.experts.up_proj",
                    "mlp.shared_experts.gate_proj",
                    "mlp.shared_experts.up_proj"
                ]
            )
        );
        let down = find("layers.1.ffn.experts.down")?;
        assert_eq!(down.shape, vec![129 * 1536, 512]);
        assert_eq!((down.groups, down.tail), (128, 1));
        assert_eq!(
            down.sources,
            src(
                1,
                &["mlp.experts.down_proj", "mlp.shared_experts.down_proj"]
            )
        );
        let router = find("layers.1.ffn.router")?;
        assert_eq!(router.shape, vec![128, 1536]);
        assert!(router.full_precision);
        assert_eq!(shape_of("layers.1.ffn.router_bias")?, vec![128]);
        assert_eq!(
            find("layers.1.ffn.router_bias")?.sources,
            vec!["model.layers.1.mlp.gate.expert.bias"]
        );

        // Layer 3: gated MLA.
        let down = find("layers.3.attn.down")?;
        assert_eq!(down.shape, vec![256 + 512 + 64 + 16, 1536]);
        assert_eq!(
            down.sources,
            src(
                3,
                &[
                    "attention.q_a_proj",
                    "attention.kv_a_proj_with_mqa",
                    "attention.g_proj"
                ]
            )
        );
        assert_eq!(shape_of("layers.3.attn.q_norm")?, vec![256]);
        assert_eq!(shape_of("layers.3.attn.kv_norm")?, vec![512]);
        assert_eq!(shape_of("layers.3.attn.q_up")?, vec![16 * 192, 256]);
        let k_up_t = find("layers.3.attn.k_up_t")?;
        assert_eq!(
            (k_up_t.shape.clone(), k_up_t.groups),
            (vec![16 * 512, 128], 16)
        );
        let v_up = find("layers.3.attn.v_up")?;
        assert_eq!((v_up.shape.clone(), v_up.groups), (vec![16 * 128, 512], 16));
        assert_eq!(shape_of("layers.3.attn.o")?, vec![1536, 2048]);
        assert!(p.tensors.iter().all(|t| t.name != "layers.3.attn.proj"));

        assert_eq!(shape_of("lm_head")?, vec![157184, 1536]);
        assert_eq!(shape_of("tok_embd")?, vec![157184, 1536]);
        Ok(())
    }

    type Metadata = Vec<(&'static str, crate::testing::Value)>;

    /// The header of inclusionAI/Ling-3.0-tiny-GGUF (Q4_K_M), with stand-in tensors: names and
    /// the dims the metadata reader looks at.
    fn gguf_header(patch: &dyn Fn(&mut Metadata)) -> Vec<u8> {
        use crate::testing::{Tensor, Value as V, gguf};
        let u = V::U32;
        let mut kv = vec![
            ("general.architecture", V::Str("bailingmoe3".into())),
            ("bailingmoe3.block_count", u(24)),
            ("bailingmoe3.context_length", u(131072)),
            ("bailingmoe3.embedding_length", u(1536)),
            ("bailingmoe3.feed_forward_length", u(4608)),
            ("bailingmoe3.attention.head_count", u(16)),
            (
                "bailingmoe3.attention.head_count_kv",
                V::U32Array((0..24).map(|i| u32::from(i % 4 == 3)).collect()),
            ),
            ("bailingmoe3.rope.freq_base", V::F32(6000000.0)),
            ("bailingmoe3.attention.layer_norm_rms_epsilon", V::F32(1e-6)),
            ("bailingmoe3.expert_count", u(128)),
            ("bailingmoe3.expert_used_count", u(8)),
            ("bailingmoe3.expert_group_count", u(8)),
            ("bailingmoe3.expert_group_used_count", u(4)),
            ("bailingmoe3.expert_gating_func", u(2)),
            ("bailingmoe3.attention.key_length", u(576)),
            ("bailingmoe3.attention.value_length", u(128)),
            ("bailingmoe3.vocab_size", u(157184)),
            ("bailingmoe3.ssm.conv_kernel", u(4)),
            ("bailingmoe3.kda.head_dim", u(128)),
            ("bailingmoe3.kda.safe_gate", V::Bool(true)),
            ("bailingmoe3.kda.gate_lower_bound", V::F32(-5.0)),
            ("bailingmoe3.attention.q_lora_rank", u(256)),
            ("bailingmoe3.attention.kv_lora_rank", u(512)),
            ("bailingmoe3.rope.dimension_count", u(64)),
            ("bailingmoe3.attention.key_length_mla", u(192)),
            ("bailingmoe3.attention.value_length_mla", u(128)),
            ("bailingmoe3.expert_feed_forward_length", u(512)),
            ("bailingmoe3.expert_shared_feed_forward_length", u(512)),
            ("bailingmoe3.expert_shared_count", u(1)),
            ("bailingmoe3.leading_dense_block_count", u(1)),
            ("bailingmoe3.expert_weights_scale", V::F32(2.5)),
            ("bailingmoe3.expert_weights_norm", V::Bool(true)),
        ];
        patch(&mut kv);
        let tensor = |name: &str, dims: Vec<u64>| Tensor {
            name: name.into(),
            data: vec![0; 4 * dims.iter().product::<u64>() as usize],
            dims,
            ggml_type: 0,
        };
        let tensors = [
            tensor("token_embd.weight", vec![1536, 157184]),
            tensor("output.weight", vec![1536, 157184]),
            tensor("blk.3.attn_gate.weight", vec![1536, 16]),
            tensor("blk.1.exp_probs_b.bias", vec![128]),
            tensor("blk.0.ssm_dt.bias", vec![2048]),
        ];
        gguf(&kv, &tensors)
    }

    #[test]
    fn gguf_metadata_gives_the_same_descriptor() -> Result<(), Box<dyn std::error::Error>> {
        let buf = gguf_header(&|_| {});
        let from_gguf = plan(&config_from_gguf(&GgufFile::parse(&buf)?)?)?;
        assert_eq!(from_gguf.arch, real_descriptor());
        assert_eq!(from_gguf.arch, plan(&real_config())?.arch);
        Ok(())
    }

    #[test]
    fn gguf_options_the_engine_cannot_express_are_refused() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::testing::Value as V;
        // Replaces (or adds) one metadata key, then plans from the changed header.
        let refused = |key: &'static str, value: &dyn Fn() -> V| -> Result<bool, GgufError> {
            let buf = gguf_header(&|kv| {
                kv.retain(|(k, _)| *k != key);
                kv.push((key, value()));
            });
            let config = config_from_gguf(&GgufFile::parse(&buf)?);
            Ok(matches!(
                config.and_then(|c| plan(&c)),
                Err(ArchError::Unsupported(_))
            ))
        };
        assert!(refused("bailingmoe3.swiglu_clamp_exp", &|| V::U32(1))?);
        assert!(refused("bailingmoe3.rope.scaling.type", &|| V::Str(
            "yarn".into()
        ))?);
        assert!(refused("bailingmoe3.nextn_predict_layers", &|| V::U32(1))?);
        assert!(refused("bailingmoe3.kda.safe_gate", &|| V::Bool(false))?);
        assert!(refused("bailingmoe3.expert_gating_func", &|| V::U32(1))?);
        assert!(refused("bailingmoe3.expert_group_count", &|| V::U32(7))?);
        // And the unchanged header is fine.
        assert!(!refused("bailingmoe3.expert_group_count", &|| V::U32(8))?);
        Ok(())
    }

    #[test]
    fn gguf_names_map_to_hf_names() {
        let cases = [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output.weight", "lm_head.weight"),
            (
                "blk.4.attn_q.weight",
                "model.layers.4.attention.q_proj.weight",
            ),
            ("blk.4.ssm_a", "model.layers.4.attention.decay_scale"),
            ("blk.4.ssm_dt.bias", "model.layers.4.attention.dt.bias"),
            (
                "blk.4.ssm_f_a.weight",
                "model.layers.4.attention.f_proj.weight",
            ),
            (
                "blk.4.ssm_g_a.weight",
                "model.layers.4.attention.g_proj.weight",
            ),
            (
                "blk.3.attn_gate.weight",
                "model.layers.3.attention.g_proj.weight",
            ),
            (
                "blk.4.ssm_conv1d_k.weight",
                "model.layers.4.attention.k_conv1d.weight",
            ),
            (
                "blk.3.attn_k_b.weight",
                "model.layers.3.attention.k_b_proj.weight",
            ),
            (
                "blk.3.attn_output.weight",
                "model.layers.3.attention.o_proj.weight",
            ),
            (
                "blk.4.attn_norm.weight",
                "model.layers.4.input_layernorm.weight",
            ),
            (
                "blk.4.exp_probs_b.bias",
                "model.layers.4.mlp.gate.expert.bias",
            ),
            (
                "blk.4.ffn_gate_shexp.weight",
                "model.layers.4.mlp.shared_experts.gate_proj.weight",
            ),
            (
                "blk.4.ffn_down_exps.weight",
                "model.layers.4.mlp.experts.down_proj.weight",
            ),
            (
                "blk.0.ffn_gate.weight",
                "model.layers.0.mlp.gate_proj.weight",
            ),
            ("blk.4.mystery.weight", "blk.4.mystery.weight"),
            ("blk.x.ssm_a", "blk.x.ssm_a"),
        ];
        for (gguf, hf) in cases {
            assert_eq!(hf_name(gguf), hf, "{gguf}");
        }
    }

    #[test]
    fn unsupported_configs() {
        let with = |f: &dyn Fn(&mut Value)| {
            let mut cfg = real_config();
            f(&mut cfg);
            plan(&cfg)
        };
        let refused = |r: Result<ArchPlan, ArchError>| matches!(r, Err(ArchError::Unsupported(_)));
        assert!(refused(with(&|c| c["no_kda_lora"] = json!(false))));
        assert!(refused(with(&|c| c["use_kda_lora"] = json!(true))));
        assert!(refused(with(&|c| c["kda_safe_gate"] = json!(false))));
        assert!(refused(with(
            &|c| c["gated_attention_proj_granularity_type"] = json!("element_wise")
        )));
        assert!(refused(with(&|c| c["use_qkv_bias"] = json!(true))));
        assert!(refused(with(&|c| c["use_bias"] = json!(true))));
        assert!(refused(with(
            &|c| c["rope_scaling"] = json!({"type": "yarn"})
        )));
        assert!(refused(with(&|c| c["rope_interleave"] = json!(false))));
        assert!(refused(with(&|c| c["score_function"] = json!("softmax"))));
        assert!(refused(with(&|c| c["num_nextn_predict_layers"] = json!(1))));
        assert!(refused(with(
            &|c| c["expert_swiglu_limit_list"] = json!([7.0])
        )));
        assert!(refused(with(&|c| c["n_group"] = json!(7))));
        assert!(refused(with(
            &|c| c["moe_shared_expert_intermediate_size"] = json!(1024)
        )));
        assert!(refused(with(
            &|c| c["layer_types"] = json!(vec!["sliding_attention"; 24])
        )));
        assert!(refused(with(&|c| c["q_lora_rank"] = Value::Null)));
        assert!(matches!(
            with(&|c| c["topk_group"] = json!(9)),
            Err(ArchError::Config(_))
        ));
        assert!(matches!(
            with(&|c| c["num_experts_per_tok"] = json!(65)),
            Err(ArchError::Config(_))
        ));
        assert!(matches!(
            with(&|c| c["kda_lower_bound"] = json!(0)),
            Err(ArchError::Config(_))
        ));
    }

    #[test]
    fn truncation_keeps_the_kinds_of_the_kept_layers() -> Result<(), Box<dyn std::error::Error>> {
        use super::super::truncate_layers;
        // HF's rule alone would make layer 4 of a 5-layer model MLA; it is KDA in the full one.
        let mut cfg = real_config();
        truncate_layers(&mut cfg, 5)?;
        let arch = plan(&cfg)?.arch;
        assert_eq!(arch["n_layers"], 5);
        assert_eq!(arch["layers"], json!(layers(5)));
        assert_eq!(arch["layers"][4]["mixer"]["kind"], "kda");

        // The GGUF side agrees, and an explicit `layer_types` survives truncation.
        let buf = gguf_header(&|_| {});
        let mut from_gguf = config_from_gguf(&GgufFile::parse(&buf)?)?;
        truncate_layers(&mut from_gguf, 5)?;
        assert_eq!(plan(&from_gguf)?.arch, arch);
        let mut cfg = real_config();
        truncate_layers(&mut cfg, 5)?;
        assert_eq!(cfg["layer_types"].as_array().map(Vec::len), Some(24));

        assert!(truncate_layers(&mut real_config(), 25).is_err());
        Ok(())
    }
}
