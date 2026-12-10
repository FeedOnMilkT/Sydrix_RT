//! Test fixtures for this crate's tests and dependent crates' tests (feature `test-support`):
//! a minimal GGUF writer, encoders for test tensor data, and a tiny synthetic Qwen3 written as
//! a Hugging Face hub cache (GGUF repo + base repo with config.json / tokenizer.json). The
//! converter itself never writes GGUF.

use std::collections::HashMap;
use std::path::Path;

use serde_json::json;

use crate::gguf::GgmlType;

pub enum Value {
    U32(u32),
    F32(f32),
    Str(String),
    StrArray(Vec<String>),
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
            Value::F32(x) => {
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Value::Str(s) => {
                out.extend_from_slice(&8_u32.to_le_bytes());
                put_str(&mut out, s);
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

/// `n_weights / 256` pseudo-random `Q4_K` or `Q6_K` blocks (deterministic in `seed`) with
/// finite f16 scale fields. Not a quantization of anything: tests that only check the
/// bit-exact re-layout need arbitrary valid blocks.
pub fn k_blocks(t: GgmlType, n_weights: u64, seed: u64) -> Vec<u8> {
    let (bytes, f16_at): (usize, &[usize]) = match t {
        GgmlType::Q4K => (144, &[0, 2]),
        GgmlType::Q6K => (210, &[208]),
        _ => panic!("k_blocks: {} is not a K-quant handled here", t.name()),
    };
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut out = Vec::new();
    for b in 0..n_weights / 256 {
        let start = out.len();
        out.extend((0..bytes).map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 56) as u8
        }));
        for (k, &at) in f16_at.iter().enumerate() {
            let d = half::f16::from_f32(0.01 * (1.0 + b as f32 + k as f32));
            out[start + at..start + at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
        }
    }
    out
}

pub const fn id(t: GgmlType) -> u32 {
    match t {
        GgmlType::F32 => 0,
        GgmlType::F16 => 1,
        GgmlType::Q8_0 => 8,
        GgmlType::Q4K => 12,
        GgmlType::Q6K => 14,
        GgmlType::BF16 => 30,
        _ => u32::MAX,
    }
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
/// K-quant blocks, zeros for any other type (error-path tests).
pub fn tensor_data(ggml_type: u32, n: u64, seed: u64, is_norm: bool) -> Vec<u8> {
    let (scale, center) = if is_norm { (0.2, 1.0) } else { (0.25, 0.0) };
    let v = values(n, seed + 1, scale, center);
    match ggml_type {
        0 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        1 => v
            .iter()
            .flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes())
            .collect(),
        30 => v
            .iter()
            .flat_map(|x| half::bf16::from_f32(*x).to_bits().to_le_bytes())
            .collect(),
        8 => q8_0(&v),
        12 => k_blocks(GgmlType::Q4K, n, seed),
        14 => k_blocks(GgmlType::Q6K, n, seed),
        6 => vec![0; (n / 32 * 22) as usize], // Q5_0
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
            std::fs::write(dir.join(name), bytes)?;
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
