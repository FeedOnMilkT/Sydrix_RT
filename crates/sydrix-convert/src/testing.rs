//! Test fixtures for this crate's tests and dependent crates' tests (feature `test-support`):
//! a minimal GGUF writer, encoders for test tensor data, and tiny synthetic Qwen3 / Mellum /
//! Ling written as a Hugging Face hub cache (GGUF repo + base repo with config.json /
//! tokenizer.json). The converter itself never writes GGUF.

use std::collections::HashMap;
use std::path::Path;

use serde_json::json;

use crate::gguf::GgmlType;

pub enum Value {
    U32(u32),
    Bool(bool),
    F32(f32),
    Str(String),
    StrArray(Vec<String>),
    BoolArray(Vec<bool>),
    U32Array(Vec<u32>),
}

pub struct Tensor {
    pub name: String,
    /// ggml order (innermost first).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub data: Vec<u8>,
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

pub fn gguf(kv: &[(&str, Value)], tensors: &[Tensor]) -> Vec<u8> {
    const ALIGN: usize = 32;
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3_u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
    for (k, v) in kv {
        put_str(&mut out, k);
        match v {
            Value::U32(x) => {
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Value::Bool(x) => {
                out.extend_from_slice(&7_u32.to_le_bytes());
                out.push(u8::from(*x));
            }
            Value::F32(x) => {
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Value::Str(s) => {
                out.extend_from_slice(&8_u32.to_le_bytes());
                put_str(&mut out, s);
            }
            Value::BoolArray(items) => {
                out.extend_from_slice(&9_u32.to_le_bytes());
                out.extend_from_slice(&7_u32.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                out.extend(items.iter().map(|&b| u8::from(b)));
            }
            Value::U32Array(items) => {
                out.extend_from_slice(&9_u32.to_le_bytes());
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for x in items {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Value::StrArray(items) => {
                out.extend_from_slice(&9_u32.to_le_bytes());
                out.extend_from_slice(&8_u32.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for s in items {
                    put_str(&mut out, s);
                }
            }
        }
    }
    let mut offset = 0_usize;
    let mut offsets = Vec::new();
    for t in tensors {
        put_str(&mut out, &t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&(offset as u64).to_le_bytes());
        offsets.push(offset);
        offset = (offset + t.data.len()).div_ceil(ALIGN) * ALIGN;
    }
    out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
    let start = out.len();
    for (t, off) in tensors.iter().zip(offsets) {
        out.resize(start + off, 0);
        out.extend_from_slice(&t.data);
    }
    out
}

/// Encodes f32 values as Q8_0 blocks the way llama.cpp's reference quantizer does.
pub fn q8_0(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for block in values.chunks(32) {
        let amax = block.iter().fold(0_f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        out.extend(
            block
                .iter()
                .map(|v| ((v * id).round() as i8).to_le_bytes()[0]),
        );
    }
    out
}

/// The stored bytes (planes, sdx-format.md §2.4) of a `q8_0` tensor `[rows, cols]` made from
/// `values`, quantized the llama.cpp way.
pub fn q8_0_stored(values: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    use crate::sdx::{Dtype, TENSOR_ALIGNMENT, align_up};
    assert_eq!(values.len(), rows * cols);
    let mut planes = vec![Vec::new(); 2];
    crate::dtype::split_blocks(Dtype::Q8_0, &q8_0(values), &mut planes)
        .unwrap_or_else(|e| panic!("q8_0 blocks: {e}"));
    let mut out = planes[0].clone();
    out.resize(align_up(out.len() as u64, TENSOR_ALIGNMENT) as usize, 0);
    out.extend_from_slice(&planes[1]);
    assert_eq!(
        Dtype::Q8_0.tensor_bytes(&[rows as u64, cols as u64]),
        Some(out.len() as u64)
    );
    out
}

/// Decodes the stored bytes of a `q8_0` tensor `[rows, cols]` as sdx-format.md §2.4 says:
/// `scale · q`.
pub fn dequant_q8_0(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let at = (rows * cols).div_ceil(256) * 256;
    (0..rows * cols)
        .map(|i| {
            let g = i / 32;
            half::f16::from_le_bytes([bytes[at + 2 * g], bytes[at + 2 * g + 1]]).to_f32()
                * f32::from(bytes[i] as i8)
        })
        .collect()
}

/// Decodes the stored bytes of a `q5_0` tensor `[rows, cols]` as sdx-format.md §2.4 says:
/// `scale · (q − 16)`, written from the text of the spec and nothing else.
pub fn dequant_q5_0(bytes: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let groups = rows * cols / 32;
    let align = |x: usize| x.div_ceil(256) * 256;
    let qh_at = align(groups * 16);
    let scales_at = qh_at + align(groups * 4);
    (0..rows * cols)
        .map(|i| {
            let (g, e) = (i / 32, i % 32);
            let byte = bytes[g * 16 + e % 16];
            let low = i32::from(if e < 16 { byte & 0x0F } else { byte >> 4 });
            let mut qh = [0_u8; 4];
            qh.copy_from_slice(&bytes[qh_at + 4 * g..qh_at + 4 * g + 4]);
            let high = ((u32::from_le_bytes(qh) >> e) & 1) as i32;
            let d =
                half::f16::from_le_bytes([bytes[scales_at + 2 * g], bytes[scales_at + 2 * g + 1]]);
            d.to_f32() * (low + 16 * high - 16) as f32
        })
        .collect()
}

/// One tensor of a file made by [`write_sdx`]: `data` is its stored bytes.
pub struct SdxTensor {
    pub name: String,
    pub dtype: crate::sdx::Dtype,
    pub shape: Vec<u64>,
    pub data: Vec<u8>,
}

/// A small `.sdx` file with these tensors in this order, a header the loaders accept (an empty
/// architecture, one tokenizer file name) and `metadata.quant`. For tests of tools that read and
/// write whole files; the model itself is not valid.
pub fn write_sdx(path: &Path, tensors: &[SdxTensor]) -> Result<(), crate::sdx::WriteError> {
    use crate::sdx::{TensorSpec, WriteError};
    let specs: Vec<TensorSpec> = tensors
        .iter()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.clone(),
        })
        .collect();
    let mut base = serde_json::Map::new();
    for (key, value) in [
        ("format", json!("sdx")),
        ("model_id", json!("tiny")),
        (
            "converter",
            json!({"name": "sydrix-convert", "version": "0"}),
        ),
        (
            "source",
            json!({"kind": "hf", "id": "x/y", "revision": null}),
        ),
        ("arch", json!({})),
        (
            "tokenizer",
            json!({"embedded": false, "files": ["tokenizer.json"]}),
        ),
        ("metadata", json!({"quant": "Q4_K_M"})),
    ] {
        base.insert(key.into(), value);
    }
    let mut next = tensors.iter();
    crate::sdx::write_streaming::<WriteError, _>(path, &base, &specs, |_| {
        Ok(next.next().map(|t| t.data.clone()).unwrap_or_default())
    })
    .map(|_| ())
}

/// Pseudo-random `Q4_K`, `Q5_K`, `Q6_K` or `Q5_0` blocks (deterministic in `seed`) covering
/// `n_weights`, with finite f16 scale fields. Not a quantization of anything: tests that only
/// check the bit-exact re-layout need arbitrary valid blocks.
pub fn k_blocks(t: GgmlType, n_weights: u64, seed: u64) -> Vec<u8> {
    let (weights, bytes, f16_at): (u64, usize, &[usize]) = match t {
        GgmlType::Q4K => (256, 144, &[0, 2]),
        GgmlType::Q5K => (256, 176, &[0, 2]),
        GgmlType::Q6K => (256, 210, &[208]),
        GgmlType::Q5_0 => (32, 22, &[0]),
        _ => panic!("k_blocks: {} is not a quant handled here", t.name()),
    };
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut out = Vec::new();
    for b in 0..n_weights / weights {
        let start = out.len();
        out.extend((0..bytes).map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        }));
        for (k, &at) in f16_at.iter().enumerate() {
            let d = half::f16::from_f32(0.01 * (1.0 + (b % 50) as f32 + k as f32));
            out[start + at..start + at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        }
    }
    out
}

/// Deterministic pseudo-random values in [center - scale, center + scale] (xorshift).
pub fn values(n: u64, seed: u64, scale: f32, center: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 40) as f32 / (1u64 << 24) as f32; // [0, 1)
            center + scale * (2.0 * u - 1.0)
        })
        .collect()
}

/// Test bytes of `n` weights of GGML type `ggml_type`, deterministic in `seed`: real Q8_0 /
/// F16 / BF16 / F32 encodings of [`values`] (1-D tensors are norms near 1), arbitrary valid
/// Q4_K / Q5_K / Q6_K / Q5_0 blocks, zeros for any other type (error-path tests).
pub fn tensor_data(ggml_type: u32, n: u64, seed: u64, is_norm: bool) -> Vec<u8> {
    let (scale, center) = if is_norm { (0.2, 1.0) } else { (0.25, 0.0) };
    let v = values(n, seed + 1, scale, center);
    // The numeric ids are mapped once, in GgmlType::from_id.
    match GgmlType::from_id(ggml_type) {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::F16 => v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
            .collect(),
        GgmlType::BF16 => v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => q8_0(&v),
        t @ (GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q5_0) => {
            k_blocks(t, n, seed)
        }
        _ => vec![0; n as usize],
    }
}

/// A tiny Qwen3 (`layers` layers of GQA + dense SwiGLU, tied embeddings).
#[derive(Debug, Clone, Copy)]
pub struct TinyQwen3 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub ff: u64,
    pub context: u64,
}

/// One GGUF tensor of the fixture: GGUF name, logical shape `[out, in]`, GGML type id.
pub type TensorDef = (String, Vec<u64>, u32);

impl TinyQwen3 {
    /// The base repo's HF `config.json`.
    pub fn config(&self) -> serde_json::Value {
        json!({
            "model_type": "qwen3", "vocab_size": self.vocab, "hidden_size": self.hidden,
            "num_hidden_layers": self.layers, "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads, "head_dim": self.head_dim,
            "intermediate_size": self.ff, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000,
            "max_position_embeddings": self.context, "tie_word_embeddings": true,
            "attention_bias": false, "rope_scaling": null, "hidden_act": "silu",
            "torch_dtype": "bfloat16"
        })
    }

    /// Every GGUF tensor in file order: `matrix(name)` gives each matrix's type, norms are F32.
    pub fn tensors(&self, matrix: &dyn Fn(&str) -> u32) -> Vec<TensorDef> {
        let (h, q, kv) = (
            self.hidden,
            self.heads * self.head_dim,
            self.kv_heads * self.head_dim,
        );
        let m = |name: String, shape: Vec<u64>| {
            let ty = matrix(&name);
            (name, shape, ty)
        };
        let mut out = vec![m("token_embd.weight".into(), vec![self.vocab, h])];
        for i in 0..self.layers {
            let b = |s: &str| format!("blk.{i}.{s}.weight");
            out.extend([
                (b("attn_norm"), vec![h], 0),
                m(b("attn_q"), vec![q, h]),
                m(b("attn_k"), vec![kv, h]),
                m(b("attn_v"), vec![kv, h]),
                m(b("attn_output"), vec![h, q]),
                (b("attn_q_norm"), vec![self.head_dim], 0),
                (b("attn_k_norm"), vec![self.head_dim], 0),
                (b("ffn_norm"), vec![h], 0),
                m(b("ffn_gate"), vec![self.ff, h]),
                m(b("ffn_up"), vec![self.ff, h]),
                m(b("ffn_down"), vec![h, self.ff]),
            ]);
        }
        out.push(("output_norm.weight".into(), vec![h], 0));
        out
    }

    /// GGUF metadata as llama.cpp writes it for Qwen3; `file_type` 7 = Q8_0, 15 = Q4_K_M.
    pub fn metadata(&self, file_type: u32) -> Vec<(&'static str, Value)> {
        let u = |x: u64| Value::U32(x as u32);
        vec![
            ("general.architecture", Value::Str("qwen3".into())),
            ("general.file_type", Value::U32(file_type)),
            ("qwen3.block_count", u(self.layers)),
            ("qwen3.context_length", u(self.context)),
            ("qwen3.embedding_length", u(self.hidden)),
            ("qwen3.feed_forward_length", u(self.ff)),
            ("qwen3.attention.head_count", u(self.heads)),
            ("qwen3.attention.head_count_kv", u(self.kv_heads)),
            ("qwen3.attention.key_length", u(self.head_dim)),
            ("qwen3.attention.value_length", u(self.head_dim)),
            ("qwen3.rope.freq_base", Value::F32(1e6)),
            ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            (
                "tokenizer.ggml.tokens",
                Value::StrArray(vec!["x".into(); self.vocab as usize]),
            ),
        ]
    }
}

/// A tiny Mellum: `layers` trunk blocks (3 sliding-window, then 1 global, repeating) plus an MTP
/// block, 4-expert top-2 MoE in every block. Sizes keep every matrix `in` dimension a multiple
/// of its quant group: 256 for the K-quants (hidden, head_dim x heads), 32 for Q5_0 / Q8_0
/// (expert_ff).
#[derive(Debug, Clone, Copy)]
pub struct TinyMellum {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub experts: u64,
    pub top_k: u64,
    pub expert_ff: u64,
    pub window: u64,
    pub context: u64,
    /// Whether the checkpoint carries the MTP block (GGUF block `layers`).
    pub mtp: bool,
}

impl TinyMellum {
    pub const DEFAULT: Self = Self {
        vocab: 8,
        hidden: 256,
        layers: 4,
        heads: 2,
        kv_heads: 1,
        head_dim: 128,
        experts: 4,
        top_k: 2,
        expert_ff: 64,
        window: 16,
        context: 256,
        mtp: true,
    };

    fn is_swa(i: u64) -> bool {
        i % 4 != 3
    }

    /// The base repo's HF `config.json` (as JetBrains ships it).
    pub fn config(&self) -> serde_json::Value {
        let types: Vec<&str> = (0..self.layers)
            .map(|i| {
                if Self::is_swa(i) {
                    "sliding_attention"
                } else {
                    "full_attention"
                }
            })
            .collect();
        json!({
            "model_type": "mellum", "attention_bias": false, "dtype": "bfloat16",
            "head_dim": self.head_dim, "hidden_act": "silu", "hidden_size": self.hidden,
            "layer_types": types, "mlp_layer_types": vec!["sparse"; self.layers as usize],
            "max_position_embeddings": self.context,
            "moe_intermediate_size": self.expert_ff, "norm_topk_prob": true,
            "num_attention_heads": self.heads, "num_experts": self.experts,
            "num_experts_per_tok": self.top_k, "num_hidden_layers": self.layers,
            "num_key_value_heads": self.kv_heads,
            "num_nextn_predict_layers": u64::from(self.mtp), "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "yarn", "rope_theta": 500000.0, "factor": 16.0,
                    "original_max_position_embeddings": 8192, "beta_fast": 32.0,
                    "beta_slow": 1.0, "attention_factor": 1.2772588722239782
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0}
            },
            "sliding_window": self.window, "tie_word_embeddings": false,
            "use_sliding_window": true, "vocab_size": self.vocab
        })
    }

    /// Every GGUF tensor in file order: `matrix(name)` gives each matrix's type (llama.cpp
    /// keeps the router `ffn_gate_inp` F32); norms are F32. Expert tensors are 3-D
    /// `[experts, out, in]`.
    pub fn tensors(&self, matrix: &dyn Fn(&str) -> u32) -> Vec<TensorDef> {
        let (h, e, f) = (self.hidden, self.experts, self.expert_ff);
        let (q, kv) = (self.heads * self.head_dim, self.kv_heads * self.head_dim);
        let m = |name: String, shape: Vec<u64>| {
            let ty = matrix(&name);
            (name, shape, ty)
        };
        let mut out = vec![m("token_embd.weight".into(), vec![self.vocab, h])];
        for i in 0..self.layers + u64::from(self.mtp) {
            let b = |s: &str| format!("blk.{i}.{s}.weight");
            out.extend([
                (b("attn_norm"), vec![h], 0),
                m(b("attn_q"), vec![q, h]),
                m(b("attn_k"), vec![kv, h]),
                m(b("attn_v"), vec![kv, h]),
                m(b("attn_output"), vec![h, q]),
                (b("attn_q_norm"), vec![self.head_dim], 0),
                (b("attn_k_norm"), vec![self.head_dim], 0),
                (b("ffn_norm"), vec![h], 0),
                m(b("ffn_gate_inp"), vec![e, h]),
                m(b("ffn_gate_exps"), vec![e, f, h]),
                m(b("ffn_up_exps"), vec![e, f, h]),
                m(b("ffn_down_exps"), vec![e, h, f]),
            ]);
            if i == self.layers {
                out.extend([
                    m(b("nextn.eh_proj"), vec![h, 2 * h]),
                    (b("nextn.enorm"), vec![h], 0),
                    (b("nextn.hnorm"), vec![h], 0),
                    (b("nextn.shared_head_norm"), vec![h], 0),
                ]);
            }
        }
        out.push(("output_norm.weight".into(), vec![h], 0));
        out.push(m("output.weight".into(), vec![self.vocab, h]));
        out
    }

    /// GGUF metadata as llama.cpp writes it for Mellum (the MTP block counts in `block_count`
    /// and in the sliding-window pattern); `file_type` 15 = Q4_K_M.
    pub fn metadata(&self, file_type: u32) -> Vec<(&'static str, Value)> {
        let u = |x: u64| Value::U32(x as u32);
        let blocks = self.layers + u64::from(self.mtp);
        let mut kv = vec![
            ("general.architecture", Value::Str("mellum".into())),
            ("general.file_type", Value::U32(file_type)),
            ("mellum.block_count", u(blocks)),
            ("mellum.context_length", u(self.context)),
            ("mellum.embedding_length", u(self.hidden)),
            ("mellum.feed_forward_length", u(7168)),
            ("mellum.attention.head_count", u(self.heads)),
            ("mellum.attention.head_count_kv", u(self.kv_heads)),
            ("mellum.rope.scaling.type", Value::Str("yarn".into())),
            ("mellum.rope.scaling.factor", Value::F32(16.0)),
            ("mellum.rope.scaling.original_context_length", u(8192)),
            (
                "mellum.rope.scaling.yarn_attn_factor",
                Value::F32(1.277_258_9),
            ),
            ("mellum.rope.scaling.yarn_beta_fast", Value::F32(32.0)),
            ("mellum.rope.scaling.yarn_beta_slow", Value::F32(1.0)),
            ("mellum.rope.freq_base", Value::F32(500000.0)),
            ("mellum.rope.freq_base_swa", Value::F32(500000.0)),
            ("mellum.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("mellum.expert_count", u(self.experts)),
            ("mellum.expert_used_count", u(self.top_k)),
            ("mellum.attention.key_length", u(self.head_dim)),
            ("mellum.attention.value_length", u(self.head_dim)),
            ("mellum.expert_feed_forward_length", u(self.expert_ff)),
            ("mellum.attention.sliding_window", u(self.window)),
            (
                "mellum.attention.sliding_window_pattern",
                Value::BoolArray(
                    (0..blocks)
                        .map(|i| i >= self.layers || Self::is_swa(i))
                        .collect(),
                ),
            ),
            ("mellum.expert_weights_norm", Value::Bool(true)),
            (
                "tokenizer.ggml.tokens",
                Value::StrArray(vec!["x".into(); self.vocab as usize]),
            ),
        ];
        if self.mtp {
            kv.push(("mellum.nextn_predict_layers", u(1)));
        }
        kv
    }
}

/// A tiny Ling-3.0: `layers` blocks, MLA in every fourth and KDA elsewhere, a dense FFN in
/// block 0 and a 4-expert top-2 MoE (2 groups, 1 used) with one shared expert after it. Sizes
/// keep every matrix `in` dimension a multiple of its quant group (256 for the K-quants, 32
/// for Q5_0).
#[derive(Debug, Clone, Copy)]
pub struct TinyLing {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub heads: u64,
    pub head_dim: u64,
    pub conv: u64,
    pub q_rank: u64,
    pub kv_rank: u64,
    pub nope: u64,
    pub rope: u64,
    pub v_dim: u64,
    pub dense_ff: u64,
    pub experts: u64,
    pub top_k: u64,
    pub expert_ff: u64,
    pub context: u64,
}

impl TinyLing {
    pub const DEFAULT: Self = Self {
        vocab: 8,
        hidden: 256,
        layers: 4,
        heads: 2,
        head_dim: 128,
        conv: 4,
        q_rank: 256,
        kv_rank: 256,
        nope: 128,
        rope: 64,
        v_dim: 128,
        dense_ff: 256,
        experts: 4,
        top_k: 2,
        expert_ff: 256,
        context: 256,
    };

    pub fn is_mla(i: u64) -> bool {
        (i + 1).is_multiple_of(4)
    }

    /// The GGML type of each matrix in what llama.cpp's Q4_K_M mix does to Ling, in miniature:
    /// Q4_K, except attn_v (Q6_K in block 0), ffn_down and its shared expert (Q6_K except in block
    /// 2), the output (Q6_K) and the transposed `attn_k_b` (Q5_0).
    pub fn q4_k_m(name: &str) -> u32 {
        const Q5_0: u32 = 6;
        const Q4_K: u32 = 12;
        const Q6_K: u32 = 14;
        let block: u32 = name
            .strip_prefix("blk.")
            .and_then(|r| r.split('.').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or(0);
        if name.contains("ffn_gate_inp") || name.contains("ssm_conv1d") {
            0 // the router and the conv kernels stay F32
        } else if name.contains("attn_k_b") {
            Q5_0
        } else if name.contains("attn_v.weight") {
            if block == 0 { Q6_K } else { Q4_K }
        } else if name.contains("ffn_down") {
            if block == 2 { Q4_K } else { Q6_K }
        } else if name == "output.weight" {
            Q6_K
        } else {
            Q4_K
        }
    }

    /// The base repo's HF `config.json` (as inclusionAI ships it, without `layer_types`).
    pub fn config(&self) -> serde_json::Value {
        // Two halves: one `json!` of this size exceeds the macro recursion limit.
        let mut config = json!({
            "model_type": "bailing_hybrid", "hidden_size": self.hidden,
            "vocab_size": self.vocab, "num_hidden_layers": self.layers,
            "num_attention_heads": self.heads, "head_dim": self.head_dim,
            "intermediate_size": self.dense_ff, "max_position_embeddings": self.context,
            "rms_norm_eps": 1e-6, "rope_theta": 6000000, "rotary_dim": self.rope,
            "rope_interleave": true, "rope_scaling": null, "tie_word_embeddings": false,
            "hidden_act": "silu", "use_qkv_bias": false, "use_bias": false,
            "layer_group_size": 4, "short_conv_kernel_size": self.conv,
            "kda_lower_bound": -5, "kda_safe_gate": true, "no_kda_lora": true,
            "use_kda_lora": false, "linear_silu": true, "q_lora_rank": self.q_rank,
            "kv_lora_rank": self.kv_rank, "qk_nope_head_dim": self.nope,
            "qk_rope_head_dim": self.rope, "v_head_dim": self.v_dim,
            "gated_attention_proj_granularity_type": "head_wise",
            "torch_dtype": "bfloat16"
        });
        let ffn = json!({
            "first_k_dense_replace": 1, "moe_intermediate_size": self.expert_ff,
            "moe_shared_expert_intermediate_size": self.expert_ff, "num_shared_experts": 1,
            "num_experts": self.experts, "num_experts_per_tok": self.top_k, "n_group": 2,
            "topk_group": 1, "routed_scaling_factor": 2.5, "norm_topk_prob": true,
            "score_function": "sigmoid", "moe_router_enable_expert_bias": true,
            "scale_router_input": false, "expert_swiglu_limit_list": null,
            "share_expert_swiglu_limit_list": null, "num_nextn_predict_layers": 0
        });
        if let (Some(base), Some(more)) = (config.as_object_mut(), ffn.as_object()) {
            base.extend(more.clone());
        }
        config
    }

    /// Every GGUF tensor in file order. `matrix(name)` gives each matrix's type (llama.cpp keeps
    /// the router and the conv kernels F32; `ssm_a` is always F32). Expert tensors are 3-D
    /// `[experts, out, in]`; the conv kernel is `[channels, 1, kernel]`, `ssm_a` `[heads, 1]`
    /// and `attn_k_b` is stored transposed.
    pub fn tensors(&self, matrix: &dyn Fn(&str) -> u32) -> Vec<TensorDef> {
        let (h, nh, d) = (self.hidden, self.heads, self.head_dim);
        let (hd, e, f) = (nh * d, self.experts, self.expert_ff);
        let m = |name: String, shape: Vec<u64>| {
            let ty = matrix(&name);
            (name, shape, ty)
        };
        let mut out = vec![m("token_embd.weight".into(), vec![self.vocab, h])];
        for i in 0..self.layers {
            let b = |s: &str| format!("blk.{i}.{s}.weight");
            out.push((b("attn_norm"), vec![h], 0));
            if Self::is_mla(i) {
                out.extend([
                    m(b("attn_q_a"), vec![self.q_rank, h]),
                    (b("attn_q_a_norm"), vec![self.q_rank], 0),
                    m(
                        b("attn_q_b"),
                        vec![nh * (self.nope + self.rope), self.q_rank],
                    ),
                    m(b("attn_kv_a_mqa"), vec![self.kv_rank + self.rope, h]),
                    (b("attn_kv_a_norm"), vec![self.kv_rank], 0),
                    m(b("attn_k_b"), vec![nh, self.kv_rank, self.nope]),
                    m(b("attn_v_b"), vec![nh, self.v_dim, self.kv_rank]),
                    m(b("attn_gate"), vec![nh, h]),
                    m(b("attn_output"), vec![h, nh * self.v_dim]),
                ]);
            } else {
                out.extend([
                    m(b("attn_q"), vec![hd, h]),
                    m(b("attn_k"), vec![hd, h]),
                    m(b("attn_v"), vec![hd, h]),
                    m(b("ssm_f_a"), vec![hd, h]),
                    m(b("ssm_g_a"), vec![hd, h]),
                    m(b("ssm_beta"), vec![nh, h]),
                    m(b("ssm_conv1d_q"), vec![hd, 1, self.conv]),
                    m(b("ssm_conv1d_k"), vec![hd, 1, self.conv]),
                    m(b("ssm_conv1d_v"), vec![hd, 1, self.conv]),
                    (format!("blk.{i}.ssm_a"), vec![nh, 1], 0),
                    (format!("blk.{i}.ssm_dt.bias"), vec![hd], 0),
                    (b("ssm_norm"), vec![d], 0),
                    m(b("attn_output"), vec![h, hd]),
                ]);
            }
            out.push((b("ffn_norm"), vec![h], 0));
            if i == 0 {
                out.extend([
                    m(b("ffn_gate"), vec![self.dense_ff, h]),
                    m(b("ffn_up"), vec![self.dense_ff, h]),
                    m(b("ffn_down"), vec![h, self.dense_ff]),
                ]);
                continue;
            }
            out.extend([
                m(b("ffn_gate_inp"), vec![e, h]),
                (format!("blk.{i}.exp_probs_b.bias"), vec![e], 0),
                m(b("ffn_gate_exps"), vec![e, f, h]),
                m(b("ffn_up_exps"), vec![e, f, h]),
                m(b("ffn_down_exps"), vec![e, h, f]),
                m(b("ffn_gate_shexp"), vec![f, h]),
                m(b("ffn_up_shexp"), vec![f, h]),
                m(b("ffn_down_shexp"), vec![h, f]),
            ]);
        }
        out.push(("output_norm.weight".into(), vec![h], 0));
        out.push(m("output.weight".into(), vec![self.vocab, h]));
        out
    }

    /// GGUF metadata as llama.cpp writes it for `bailingmoe3`; `file_type` 15 = Q4_K_M.
    pub fn metadata(&self, file_type: u32) -> Vec<(&'static str, Value)> {
        let u = |x: u64| Value::U32(x as u32);
        vec![
            ("general.architecture", Value::Str("bailingmoe3".into())),
            ("general.file_type", Value::U32(file_type)),
            ("bailingmoe3.block_count", u(self.layers)),
            ("bailingmoe3.context_length", u(self.context)),
            ("bailingmoe3.embedding_length", u(self.hidden)),
            ("bailingmoe3.feed_forward_length", u(self.dense_ff)),
            ("bailingmoe3.attention.head_count", u(self.heads)),
            (
                "bailingmoe3.attention.head_count_kv",
                Value::U32Array(
                    (0..self.layers)
                        .map(|i| u32::from(Self::is_mla(i)))
                        .collect(),
                ),
            ),
            ("bailingmoe3.rope.freq_base", Value::F32(6000000.0)),
            (
                "bailingmoe3.attention.layer_norm_rms_epsilon",
                Value::F32(1e-6),
            ),
            ("bailingmoe3.expert_count", u(self.experts)),
            ("bailingmoe3.expert_used_count", u(self.top_k)),
            ("bailingmoe3.expert_group_count", u(2)),
            ("bailingmoe3.expert_group_used_count", u(1)),
            ("bailingmoe3.expert_gating_func", u(2)),
            (
                "bailingmoe3.attention.key_length",
                u(self.kv_rank + self.rope),
            ),
            (
                "bailingmoe3.attention.value_length",
                u(self.kv_rank + self.rope),
            ),
            ("bailingmoe3.vocab_size", u(self.vocab)),
            ("bailingmoe3.ssm.conv_kernel", u(self.conv)),
            ("bailingmoe3.kda.head_dim", u(self.head_dim)),
            ("bailingmoe3.kda.safe_gate", Value::Bool(true)),
            ("bailingmoe3.kda.gate_lower_bound", Value::F32(-5.0)),
            ("bailingmoe3.attention.q_lora_rank", u(self.q_rank)),
            ("bailingmoe3.attention.kv_lora_rank", u(self.kv_rank)),
            ("bailingmoe3.rope.dimension_count", u(self.rope)),
            (
                "bailingmoe3.attention.key_length_mla",
                u(self.nope + self.rope),
            ),
            ("bailingmoe3.attention.value_length_mla", u(self.v_dim)),
            ("bailingmoe3.expert_feed_forward_length", u(self.expert_ff)),
            (
                "bailingmoe3.expert_shared_feed_forward_length",
                u(self.expert_ff),
            ),
            ("bailingmoe3.expert_shared_count", u(1)),
            ("bailingmoe3.leading_dense_block_count", u(1)),
            ("bailingmoe3.expert_weights_scale", Value::F32(2.5)),
            ("bailingmoe3.expert_weights_norm", Value::Bool(true)),
            (
                "tokenizer.ggml.tokens",
                Value::StrArray(vec!["x".into(); self.vocab as usize]),
            ),
        ]
    }
}

/// A Hugging Face hub cache under `root` (`models--<org>--<name>/snapshots/<sha>/`).
pub struct Hub<'a> {
    pub root: &'a Path,
}

impl Hub<'_> {
    /// Writes `files` (name, bytes) into the snapshot `sha` of `repo` (`Org/Name`).
    pub fn write_repo(
        &self,
        repo: &str,
        sha: &str,
        files: &[(&str, &[u8])],
    ) -> std::io::Result<()> {
        let dir = self
            .root
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots")
            .join(sha);
        std::fs::create_dir_all(&dir)?;
        for (name, bytes) in files {
            let path = dir.join(name);
            // A name may be in a subdirectory of the repo (e.g. `mtp/Model-Q4_K_M.gguf`).
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(path, bytes)?;
        }
        Ok(())
    }

    /// The base repo: `config.json` + a stub `tokenizer.json`.
    pub fn write_base_repo(
        &self,
        repo: &str,
        sha: &str,
        config: &serde_json::Value,
    ) -> std::io::Result<()> {
        let config = config.to_string();
        self.write_repo(
            repo,
            sha,
            &[
                ("config.json", config.as_bytes()),
                ("tokenizer.json", b"{}"),
            ],
        )
    }

    /// A GGUF repo with one file holding `tensors` (data from [`tensor_data`], seeded by index);
    /// returns the raw tensor bytes by GGUF name.
    pub fn write_gguf_repo(
        &self,
        repo: &str,
        sha: &str,
        file: &str,
        metadata: &[(&str, Value)],
        tensors: &[TensorDef],
    ) -> std::io::Result<HashMap<String, Vec<u8>>> {
        let built: Vec<Tensor> = tensors
            .iter()
            .enumerate()
            .map(|(k, (name, shape, ty))| Tensor {
                name: name.clone(),
                dims: shape.iter().rev().copied().collect(),
                ggml_type: *ty,
                data: tensor_data(*ty, shape.iter().product(), k as u64, shape.len() == 1),
            })
            .collect();
        self.write_repo(repo, sha, &[(file, &gguf(metadata, &built))])?;
        Ok(built.into_iter().map(|t| (t.name, t.data)).collect())
    }
}
