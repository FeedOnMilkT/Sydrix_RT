//! GGUF input (ADR-002): tiny Qwen3 GGUFs are converted bit-exactly into `.sdx` planes — Q8_0
//! matrices, and a Q4_K_M-like mix (Q4_K, Q6_K V / down / embedding) whose fused QKV becomes
//! row parts; header provenance, ArchDescriptor cross-check against the base repo, determinism,
//! and the error paths (float or unsupported matrices, unmapped tensor, missing tokenizer).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sydrix_convert::dtype::split_blocks;
use sydrix_convert::sdx::Dtype;
use sydrix_convert::source::{HfSnapshot, resolve};
use sydrix_convert::testing::{Hub, TensorDef, TinyQwen3};
use sydrix_convert::{ConvertError, ConvertOptions, convert};

type BoxError = Box<dyn std::error::Error>;
type TestResult = Result<(), BoxError>;

const SHA_GGUF: &str = "1111111111111111111111111111111111111111";
const SHA_BASE: &str = "2222222222222222222222222222222222222222";

/// 1 layer, 2 heads, 1 kv head. Q8_0 groups are 32 wide.
const SMALL: TinyQwen3 = TinyQwen3 {
    vocab: 8,
    hidden: 32,
    layers: 1,
    heads: 2,
    kv_heads: 1,
    head_dim: 16,
    ff: 64,
    context: 256,
};
/// K-quant super-blocks are 256 wide, so every `in` dimension must be a multiple of 256.
const WIDE: TinyQwen3 = TinyQwen3 {
    hidden: 256,
    head_dim: 128,
    ff: 256,
    ..SMALL
};

fn q(d: TinyQwen3) -> u64 {
    d.heads * d.head_dim
}
fn kv(d: TinyQwen3) -> u64 {
    d.kv_heads * d.head_dim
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

fn base_config(d: TinyQwen3, ff: u64) -> Value {
    TinyQwen3 { ff, ..d }.config()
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
    d: TinyQwen3,
    matrix: &dyn Fn(&str) -> u32,
    base_ff: u64,
    extra: Option<TensorDef>,
) -> Result<std::collections::HashMap<String, Vec<u8>>, BoxError> {
    let _ = std::fs::remove_dir_all(root);
    let hub = Hub { root };
    hub.write_base_repo("Test/Tiny", SHA_BASE, &base_config(d, base_ff))?;
    let tensors: Vec<TensorDef> = d.tensors(matrix).into_iter().chain(extra).collect();
    Ok(hub.write_gguf_repo(
        "Test/Tiny-GGUF",
        SHA_GGUF,
        repo.file,
        &d.metadata(repo.file_type),
        &tensors,
    )?)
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
    entries: Vec<sydrix_convert::sdx::TensorEntry>,
}

fn read_sdx(path: &Path) -> Result<Sdx, BoxError> {
    let h = sydrix_convert::sdx::read_header(path)?;
    let bytes = std::fs::read(path)?;
    Ok(Sdx {
        entries: h.tensors(),
        data: bytes[h.data_offset as usize..].to_vec(),
        header: h.json,
    })
}

impl Sdx {
    fn tensor(&self, name: &str) -> Result<(String, Vec<u64>, &[u8]), BoxError> {
        let e = self
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| format!("no tensor {name}"))?;
        let (off, len) = (e.offset as usize, e.bytes as usize);
        Ok((e.dtype.clone(), e.shape.clone(), &self.data[off..off + len]))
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
        ("q8_0", vec![q(d) + 2 * kv(d), d.hidden])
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
    assert_eq!((dtype.as_str(), shape), ("q8_0", vec![d.vocab, d.hidden]));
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
    assert_eq!(
        (dtype.as_str(), shape),
        ("q4_k", vec![q(d) + kv(d), d.hidden])
    );
    assert_eq!(bytes, planes(&raw, q4, &[&b("attn_q"), &b("attn_k")])?);
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.qkv.part1")?;
    assert_eq!((dtype.as_str(), shape), ("q6_k", vec![kv(d), d.hidden]));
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
    let extra = ("blk.0.attn_extra.weight".to_string(), vec![d.hidden], 0);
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
