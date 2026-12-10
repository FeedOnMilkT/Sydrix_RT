//! GGUF input (ADR-002): tiny Qwen3 GGUFs are converted bit-exactly into `.sdx` planes — Q8_0
//! matrices, and a Q4_K_M-like mix (Q4_K, Q6_K V / down / embedding) whose fused QKV becomes
//! row parts; header provenance, ArchDescriptor cross-check against the base repo, determinism,
//! and the error paths (float or unsupported matrices, unmapped tensor, missing tokenizer).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sydrix_convert::dtype::split_blocks;
use sydrix_convert::gguf::GgmlType;
use sydrix_convert::gguf::build::{Tensor, Value as V, gguf, k_blocks, q8_0};
use sydrix_convert::sdx::Dtype;
use sydrix_convert::source::{HfSnapshot, resolve};
use sydrix_convert::{ConvertError, ConvertOptions, convert};

type BoxError = Box<dyn std::error::Error>;
type TestResult = Result<(), BoxError>;

const SHA_GGUF: &str = "1111111111111111111111111111111111111111";
const SHA_BASE: &str = "2222222222222222222222222222222222222222";
const VOCAB: u64 = 8;

/// 1 layer, 2 heads, 1 kv head: q width 2·head_dim, kv width head_dim.
#[derive(Clone, Copy)]
struct Dims {
    h: u64,
    head_dim: u64,
    ff: u64,
}

/// Q8_0 groups are 32 wide.
const SMALL: Dims = Dims {
    h: 32,
    head_dim: 16,
    ff: 64,
};
/// K-quant super-blocks are 256 wide, so every `in` dimension must be a multiple of 256.
const WIDE: Dims = Dims {
    h: 256,
    head_dim: 128,
    ff: 256,
};

impl Dims {
    fn q(self) -> u64 {
        2 * self.head_dim
    }
    fn kv(self) -> u64 {
        self.head_dim
    }
}

const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q6_K: u32 = 14;
/// Q4_K_M as llama.cpp makes it (in some layers): Q6_K for attn_v, ffn_down and the tied
/// embedding, Q4_K elsewhere.
fn q4_k_m(name: &str) -> u32 {
    if ["attn_v", "ffn_down", "token_embd"]
        .iter()
        .any(|k| name.contains(k))
    {
        Q6_K
    } else {
        Q4_K
    }
}

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn base_config(d: Dims, ff: u64) -> Value {
    json!({
        "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": d.h, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": d.head_dim,
        "intermediate_size": ff, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
        "max_position_embeddings": 256, "tie_word_embeddings": true, "attention_bias": false,
        "rope_scaling": null, "hidden_act": "silu", "torch_dtype": "bfloat16"
    })
}

/// (GGUF name, shape [out, in], ggml type) of every tensor: `matrix(name)` for matrices, F32
/// for norms.
fn tensors(d: Dims, matrix: &dyn Fn(&str) -> u32) -> Vec<(String, Vec<u64>, u32)> {
    let b = |s: &str| format!("blk.0.{s}.weight");
    let m = |name: String, shape: Vec<u64>| {
        let ty = matrix(&name);
        (name, shape, ty)
    };
    vec![
        m("token_embd.weight".into(), vec![VOCAB, d.h]),
        (b("attn_norm"), vec![d.h], 0),
        m(b("attn_q"), vec![d.q(), d.h]),
        m(b("attn_k"), vec![d.kv(), d.h]),
        m(b("attn_v"), vec![d.kv(), d.h]),
        m(b("attn_output"), vec![d.h, d.q()]),
        (b("attn_q_norm"), vec![d.head_dim], 0),
        (b("attn_k_norm"), vec![d.head_dim], 0),
        (b("ffn_norm"), vec![d.h], 0),
        m(b("ffn_gate"), vec![d.ff, d.h]),
        m(b("ffn_up"), vec![d.ff, d.h]),
        m(b("ffn_down"), vec![d.h, d.ff]),
        ("output_norm.weight".into(), vec![d.h], 0),
    ]
}

/// Where a test GGUF is written and what it is called.
struct Repo<'a> {
    file: &'a str,
    /// `general.file_type` (7 = Q8_0, 15 = Q4_K_M).
    file_type: u32,
}

const Q8_REPO: Repo = Repo {
    file: "Tiny-Q8_0.gguf",
    file_type: 7,
};
const Q4KM_REPO: Repo = Repo {
    file: "Tiny-Q4_K_M.gguf",
    file_type: 15,
};

/// Writes a GGUF repo snapshot and a base HF repo (config.json + tokenizer.json) under one hub
/// cache; returns the raw GGUF tensor bytes by GGUF name.
fn write_repos(
    root: &Path,
    repo: &Repo,
    d: Dims,
    matrix: &dyn Fn(&str) -> u32,
    base_ff: u64,
    extra: Option<(String, Vec<u64>, u32)>,
) -> Result<std::collections::HashMap<String, Vec<u8>>, BoxError> {
    let _ = std::fs::remove_dir_all(root);
    let gguf_dir = root
        .join("models--Test--Tiny-GGUF/snapshots")
        .join(SHA_GGUF);
    let base_dir = root.join("models--Test--Tiny/snapshots").join(SHA_BASE);
    std::fs::create_dir_all(&gguf_dir)?;
    std::fs::create_dir_all(&base_dir)?;
    std::fs::write(
        base_dir.join("config.json"),
        base_config(d, base_ff).to_string(),
    )?;
    std::fs::write(base_dir.join("tokenizer.json"), "{}")?;

    let mut raw = std::collections::HashMap::new();
    let built: Vec<Tensor> = tensors(d, matrix)
        .into_iter()
        .chain(extra)
        .enumerate()
        .map(|(k, (name, shape, ty))| {
            let n: u64 = shape.iter().product();
            // Distinct, sign-mixed values per tensor; norms near 1.
            let vals: Vec<f32> = (0..n)
                .map(|j| ((k as f32 + 1.0) * 0.37 + j as f32 * 0.113).sin() * (k as f32 + 1.0))
                .collect();
            let data = match ty {
                Q8_0 => q8_0(&vals),
                Q4_K => k_blocks(GgmlType::Q4K, n, k as u64),
                Q6_K => k_blocks(GgmlType::Q6K, n, k as u64),
                1 | 30 => vals
                    .iter()
                    .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                    .collect(),
                6 => vec![0; (n / 32 * 22) as usize], // Q5_0, only for the error path
                _ => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            };
            raw.insert(name.clone(), data.clone());
            Tensor {
                name,
                dims: shape.iter().rev().copied().collect(),
                ggml_type: ty,
                data,
            }
        })
        .collect();
    let u = V::U32;
    let file = gguf(
        &[
            ("general.architecture", V::Str("qwen3".into())),
            ("general.file_type", u(repo.file_type)),
            ("qwen3.block_count", u(1)),
            ("qwen3.context_length", u(256)),
            ("qwen3.embedding_length", u(d.h as u32)),
            ("qwen3.feed_forward_length", u(d.ff as u32)),
            ("qwen3.attention.head_count", u(2)),
            ("qwen3.attention.head_count_kv", u(1)),
            ("qwen3.attention.key_length", u(d.head_dim as u32)),
            ("qwen3.attention.value_length", u(d.head_dim as u32)),
            ("qwen3.rope.freq_base", V::F32(1e6)),
            ("qwen3.attention.layer_norm_rms_epsilon", V::F32(1e-6)),
            (
                "tokenizer.ggml.tokens",
                V::StrArray(vec!["x".into(); VOCAB as usize]),
            ),
        ],
        &built,
    );
    std::fs::write(gguf_dir.join(repo.file), file)?;
    Ok(raw)
}

fn opts(
    root: &Path,
    repo: &Repo,
    tokenizer_from: Option<HfSnapshot>,
    out: &Path,
) -> Result<ConvertOptions, BoxError> {
    Ok(ConvertOptions {
        snapshot: resolve("Test/Tiny-GGUF", None, root)?,
        gguf_file: repo.file.into(),
        tokenizer_from,
        model_id: "tiny-gguf".into(),
        out_path: out.to_path_buf(),
    })
}

struct Sdx {
    header: Value,
    data: Vec<u8>,
}

fn read_sdx(path: &Path) -> Result<Sdx, BoxError> {
    let bytes = std::fs::read(path)?;
    let len = u64::from_le_bytes(bytes[8..16].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&bytes[16..16 + len])?;
    let data_offset = (16 + len).div_ceil(65536) * 65536;
    Ok(Sdx {
        header,
        data: bytes[data_offset..].to_vec(),
    })
}

impl Sdx {
    fn tensor(&self, name: &str) -> Result<(String, Vec<u64>, &[u8]), BoxError> {
        let e = self.header["tensors"]
            .as_array()
            .ok_or("tensors")?
            .iter()
            .find(|e| e["name"] == name)
            .ok_or_else(|| format!("no tensor {name}"))?;
        let off = e["offset"].as_u64().ok_or("offset")? as usize;
        let len = e["bytes"].as_u64().ok_or("bytes")? as usize;
        Ok((
            e["dtype"].as_str().ok_or("dtype")?.to_string(),
            serde_json::from_value(e["shape"].clone())?,
            &self.data[off..off + len],
        ))
    }
}

/// The `dtype` planes expected for rows stacked from `sources` (sdx-format.md §2.4).
fn planes(
    raw: &std::collections::HashMap<String, Vec<u8>>,
    dtype: Dtype,
    sources: &[&str],
) -> Result<Vec<u8>, BoxError> {
    let n = dtype.planes().ok_or("not quantized")?.bytes.len();
    let mut planes = vec![Vec::new(); n];
    for s in sources {
        split_blocks(dtype, &raw[*s], &mut planes)?;
    }
    let mut out = Vec::new();
    for p in planes {
        out.resize(out.len().div_ceil(256) * 256, 0);
        out.extend(p);
    }
    Ok(out)
}

#[test]
fn q8_0_gguf_converts_bit_exactly() -> TestResult {
    let d = SMALL;
    let root = tmp("gguf-ok");
    let raw = write_repos(&root, &Q8_REPO, d, &|_| Q8_0, d.ff, None)?;
    let out = root.join("out").join("q8_0.sdx");
    let base = resolve("Test/Tiny", None, &root)?;
    let report = convert(&opts(&root, &Q8_REPO, Some(base), &out)?)?;
    assert_eq!(report.quant, "Q8_0");
    assert_eq!(report.tensors, 1 + 8 + 1);
    assert!(root.join("out/tokenizer.json").is_file());

    let sdx = read_sdx(&out)?;
    assert_eq!(
        sdx.header["source"],
        json!({"kind": "hf", "id": "Test/Tiny-GGUF", "revision": SHA_GGUF, "file": "Tiny-Q8_0.gguf"})
    );
    assert_eq!(
        sdx.header["metadata"],
        json!({"quant": "Q8_0", "tokenizer_source": {"id": "Test/Tiny", "revision": SHA_BASE}})
    );
    // Same descriptor as converting the base repo's config.json (also enforced by convert).
    assert_eq!(
        sdx.header["arch"],
        sydrix_convert::arch::plan(&base_config(d, d.ff))?.arch
    );
    assert_eq!(sdx.header["arch"]["tie_embeddings"], true);

    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.qkv")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q8_0", vec![d.q() + 2 * d.kv(), d.h])
    );
    let b = |s: &str| format!("blk.0.{s}.weight");
    let q8 = Dtype::Q8_0;
    assert_eq!(
        bytes,
        planes(&raw, q8, &[&b("attn_q"), &b("attn_k"), &b("attn_v")])?
    );
    let (_, _, bytes) = sdx.tensor("layers.0.ffn.gate_up")?;
    assert_eq!(bytes, planes(&raw, q8, &[&b("ffn_gate"), &b("ffn_up")])?);
    let (dtype, shape, bytes) = sdx.tensor("tok_embd")?;
    assert_eq!((dtype.as_str(), shape), ("q8_0", vec![VOCAB, d.h]));
    assert_eq!(bytes, planes(&raw, q8, &["token_embd.weight"])?);
    let (dtype, _, bytes) = sdx.tensor("layers.0.attn.k_norm")?;
    assert_eq!(
        (dtype.as_str(), bytes),
        ("f32", raw[&b("attn_k_norm")].as_slice())
    );
    assert!(sdx.tensor("lm_head").is_err());

    // Deterministic: converting again gives a byte-identical file.
    let again = root.join("out").join("again.sdx");
    convert(&opts(
        &root,
        &Q8_REPO,
        Some(resolve("Test/Tiny", None, &root)?),
        &again,
    )?)?;
    assert_eq!(std::fs::read(&out)?, std::fs::read(&again)?);
    Ok(())
}

#[test]
fn q4_k_m_gguf_converts_bit_exactly_with_row_parts() -> TestResult {
    let d = WIDE;
    let root = tmp("gguf-q4km");
    let raw = write_repos(&root, &Q4KM_REPO, d, &q4_k_m, d.ff, None)?;
    let out = root.join("out").join("q4_k_m.sdx");
    let base = resolve("Test/Tiny", None, &root)?;
    let report = convert(&opts(&root, &Q4KM_REPO, Some(base), &out)?)?;
    assert_eq!(report.quant, "Q4_K_M");
    // qkv is two parts, so one tensor more than the Q8_0 file.
    assert_eq!(report.tensors, 1 + 9 + 1);

    let sdx = read_sdx(&out)?;
    let b = |s: &str| format!("blk.0.{s}.weight");
    let (q4, q6) = (Dtype::Q4K, Dtype::Q6K);
    // Q and K (Q4_K) and V (Q6_K) cannot share one tensor: row parts in Q, K, V order.
    assert!(sdx.tensor("layers.0.attn.qkv").is_err());
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.qkv.part0")?;
    assert_eq!((dtype.as_str(), shape), ("q4_k", vec![d.q() + d.kv(), d.h]));
    assert_eq!(bytes, planes(&raw, q4, &[&b("attn_q"), &b("attn_k")])?);
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.qkv.part1")?;
    assert_eq!((dtype.as_str(), shape), ("q6_k", vec![d.kv(), d.h]));
    assert_eq!(bytes, planes(&raw, q6, &[&b("attn_v")])?);
    assert!(sdx.tensor("layers.0.attn.qkv.part2").is_err());

    let (dtype, _, bytes) = sdx.tensor("layers.0.ffn.gate_up")?;
    assert_eq!(dtype, "q4_k");
    assert_eq!(bytes, planes(&raw, q4, &[&b("ffn_gate"), &b("ffn_up")])?);
    let (dtype, _, bytes) = sdx.tensor("layers.0.ffn.down")?;
    assert_eq!(dtype, "q6_k");
    assert_eq!(bytes, planes(&raw, q6, &[&b("ffn_down")])?);
    let (dtype, _, bytes) = sdx.tensor("tok_embd")?;
    assert_eq!(dtype, "q6_k");
    assert_eq!(bytes, planes(&raw, q6, &["token_embd.weight"])?);
    Ok(())
}

#[test]
fn gguf_error_paths() -> TestResult {
    let d = SMALL;
    let all_q8 = |_: &str| Q8_0;
    let root = tmp("gguf-errors");
    write_repos(&root, &Q8_REPO, d, &all_q8, d.ff, None)?;
    let out = root.join("bad.sdx");
    let check = |r: Result<_, ConvertError>, needle: &str| match r {
        Err(ConvertError::Check(m)) if m.contains(needle) => Ok(()),
        Err(e) => Err(format!("expected '{needle}', got {e}")),
        Ok(_) => Err(format!("expected '{needle}', got success")),
    };

    // No tokenizer.json in the GGUF repo and no --tokenizer-from.
    check(
        convert(&opts(&root, &Q8_REPO, None, &out)?),
        "tokenizer.json",
    )?;

    // Base repo describing another model (different intermediate size).
    write_repos(&root, &Q8_REPO, d, &all_q8, d.ff * 2, None)?;
    let base = || resolve("Test/Tiny", None, &root);
    check(
        convert(&opts(&root, &Q8_REPO, Some(base()?), &out)?),
        "different model",
    )?;

    // A float model (BF16 matrices) is not converted (ADR-004).
    write_repos(&root, &Q8_REPO, d, &|_| 30, d.ff, None)?;
    check(
        convert(&opts(&root, &Q8_REPO, Some(base()?), &out)?),
        "float models are not supported",
    )?;

    // A tensor the family module does not map.
    let extra = ("blk.0.attn_extra.weight".to_string(), vec![d.h], 0);
    write_repos(&root, &Q8_REPO, d, &all_q8, d.ff, Some(extra))?;
    check(
        convert(&opts(&root, &Q8_REPO, Some(base()?), &out)?),
        "not mapped",
    )?;

    // A GGUF type without an .sdx dtype yet (Q5_0 attn_v).
    let q5_v = |name: &str| if name.contains("attn_v") { 6 } else { Q8_0 };
    write_repos(&root, &Q8_REPO, d, &q5_v, d.ff, None)?;
    check(
        convert(&opts(&root, &Q8_REPO, Some(base()?), &out)?),
        "Q5_0 is not supported",
    )?;
    assert!(!out.exists());
    Ok(())
}
