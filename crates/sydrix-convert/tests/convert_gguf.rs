//! GGUF input (ADR-002): tiny Qwen3 GGUFs are converted bit-exactly into `.sdx` planes — Q8_0
//! matrices, and a Q4_K_M-like mix (Q4_K, Q6_K V / down / embedding) whose fused QKV becomes
//! row parts; a tiny Mellum (MoE experts interleaved per expert, Q5_0, f32 router, MTP block,
//! GGUF file in a repo subdirectory); a tiny Ling (KDA and gated-MLA layers, shared experts
//! appended to the routed ones, f32 conv kernels); header provenance, ArchDescriptor cross-check against the base repo, determinism,
//! and the error paths (float or unsupported matrices, unmapped tensor, missing tokenizer).

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sydrix_convert::dtype::split_blocks;
use sydrix_convert::sdx::Dtype;
use sydrix_convert::source::{HfSnapshot, resolve};
use sydrix_convert::testing::{Hub, TensorDef, TinyLing, TinyMellum, TinyQwen3};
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
        max_layers: None,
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

    // A GGUF type without an .sdx dtype yet (Q5_1 attn_v).
    let q5_v = |name: &str| if name.contains("attn_v") { 7 } else { Q8_0 };
    write_repos(&root, &Q8_REPO, d, &q5_v, d.ff, None)?;
    check(
        convert(&opts(&root, &Q8_REPO, Some(base()?), &out)?),
        "Q5_1 is not supported",
    )?;
    assert!(!out.exists());
    Ok(())
}

// ---- Mellum: MoE experts, Q5_0, f32 router, MTP block ----

const Q5_0: u32 = 6;
const MELLUM_FILE: &str = "mtp/Tiny-MTP-Q4_K_M.gguf";

/// What llama.cpp's Q4_K_M mix does to Mellum, in miniature: Q4_K everywhere, Q6_K for attn_v
/// and the output, an F32 router, and ffn_down experts Q8_0 in even blocks and Q5_0 in odd ones.
fn mellum_q4_k_m(name: &str) -> u32 {
    let block: u32 = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    if name.contains("ffn_gate_inp") {
        0 // the router stays F32
    } else if name.contains("ffn_down_exps") {
        if block.is_multiple_of(2) { Q8_0 } else { Q5_0 }
    } else if name.contains("attn_v") || name == "output.weight" {
        Q6_K
    } else {
        Q4_K
    }
}

/// A Mellum GGUF repo (file in a subdirectory) plus a base repo whose config.json describes
/// `base`; returns the raw GGUF tensor bytes by GGUF name.
fn write_mellum_repos(
    root: &Path,
    gguf: TinyMellum,
    base: TinyMellum,
    matrix: &dyn Fn(&str) -> u32,
) -> Result<std::collections::HashMap<String, Vec<u8>>, BoxError> {
    let _ = std::fs::remove_dir_all(root);
    let hub = Hub { root };
    hub.write_base_repo("Test/TinyMellum", SHA_BASE, &base.config())?;
    Ok(hub.write_gguf_repo(
        "Test/TinyMellum-GGUF",
        SHA_GGUF,
        MELLUM_FILE,
        &gguf.metadata(15),
        &gguf.tensors(matrix),
    )?)
}

fn mellum_opts(
    root: &Path,
    out: &Path,
    max_layers: Option<u64>,
) -> Result<ConvertOptions, BoxError> {
    Ok(ConvertOptions {
        snapshot: resolve("Test/TinyMellum-GGUF", None, root)?,
        gguf_file: MELLUM_FILE.into(),
        tokenizer_from: Some(resolve("Test/TinyMellum", None, root)?),
        model_id: "tiny-mellum".into(),
        out_path: out.to_path_buf(),
        max_layers,
    })
}

#[test]
fn mellum_gguf_converts_bit_exactly() -> TestResult {
    let d = TinyMellum::DEFAULT;
    let (e, f, h) = (d.experts as usize, d.expert_ff as usize, d.hidden as usize);
    let root = tmp("gguf-mellum");
    let raw = write_mellum_repos(&root, d, d, &mellum_q4_k_m)?;
    let out = root.join("out").join("q4_k_m.sdx");
    let report = convert(&mellum_opts(&root, &out, None)?)?;
    assert_eq!(report.quant, "Q4_K_M");
    // tok_embd, output_norm, lm_head; 5 blocks (trunk + MTP) x 10 (attn.qkv is two parts: Q, K
    // are Q4_K and V is Q6_K); MTP's enorm, hnorm, eh_proj, norm.
    assert_eq!(report.tensors, 3 + 5 * 10 + 4);

    let sdx = read_sdx(&out)?;
    let arch = &sdx.header["arch"];
    assert_eq!(arch["n_layers"], 4);
    assert_eq!(arch["layers"].as_array().map(Vec::len), Some(4));
    assert_eq!(arch["layers"][0]["mixer"]["kind"], "swa");
    assert_eq!(arch["layers"][0]["mixer"]["rope"]["scaling"], Value::Null);
    assert_eq!(arch["layers"][3]["mixer"]["kind"], "gqa");
    assert_eq!(arch["rope"]["scaling"]["attention_factor"], 1.2772589);
    assert_eq!(arch["layers"][0]["ffn"]["kind"], "moe");
    assert_eq!(
        arch["heads"]["mtp"]["layers"][0]["mixer"]["window"],
        d.window
    );
    // Same descriptor from the HF config.json (also enforced by convert).
    assert_eq!(*arch, sydrix_convert::arch::plan(&d.config())?.arch);

    // Expert tensors: expert e owns rows [e*2f, (e+1)*2f), gate rows first, then up rows. The
    // Q4_K qs plane of a one-super-block row is 128 bytes at 16..144 of its GGUF block.
    let (dtype, shape, bytes) = sdx.tensor("layers.1.ffn.experts.gate_up")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q4_k", vec![(e * 2 * f) as u64, h as u64])
    );
    let (gate, up) = (
        &raw["blk.1.ffn_gate_exps.weight"],
        &raw["blk.1.ffn_up_exps.weight"],
    );
    for x in 0..e {
        for r in [0, f - 1] {
            let qs = |row: usize| &bytes[row * 128..(row + 1) * 128];
            let from = |raw: &[u8]| raw[(x * f + r) * 144 + 16..][..128].to_vec();
            assert_eq!(qs(x * 2 * f + r), from(gate), "gate, expert {x} row {r}");
            assert_eq!(qs(x * 2 * f + f + r), from(up), "up, expert {x} row {r}");
        }
    }
    // The whole tensor, including the scale planes: per expert its gate run, then its up run.
    let mut expected = vec![Vec::new(); 3];
    for x in 0..e {
        for raw in [gate, up] {
            let run = raw.len() / e;
            split_blocks(Dtype::Q4K, &raw[x * run..(x + 1) * run], &mut expected)?;
        }
    }
    let planes_bytes = |p: Vec<Vec<u8>>| {
        let mut out = Vec::new();
        for plane in p {
            out.resize(out.len().div_ceil(256) * 256, 0);
            out.extend(plane);
        }
        out
    };
    assert_eq!(bytes, planes_bytes(expected));

    // Down experts: Q8_0 in even blocks, Q5_0 in odd ones, whole expert stack as one matrix.
    let b = |s: &str| format!("blk.1.{s}.weight");
    let (dtype, shape, bytes) = sdx.tensor("layers.1.ffn.experts.down")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q5_0", vec![(e * h) as u64, f as u64])
    );
    assert_eq!(bytes, planes(&raw, Dtype::Q5_0, &[&b("ffn_down_exps")])?);
    // Q5_0 planes straight from the block layout `f16 d | u8 qh[4] | u8 qs[16]`: 2 groups per
    // row, qs plane at 0, qh plane at align256(rows*2*16), scale plane after align256(rows*2*4).
    let down = &raw[&b("ffn_down_exps")];
    let rows = e * h;
    let qh_at = (rows * 2 * 16).next_multiple_of(256);
    let d_at = qh_at + (rows * 2 * 4).next_multiple_of(256);
    assert_eq!(&bytes[..16], &down[6..22]);
    assert_eq!(&bytes[16..32], &down[22 + 6..44]);
    assert_eq!(&bytes[qh_at..qh_at + 4], &down[2..6]);
    assert_eq!(&bytes[d_at..d_at + 2], &down[0..2]);
    let (dtype, _, _) = sdx.tensor("layers.0.ffn.experts.down")?;
    assert_eq!(dtype, "q8_0");

    // The router stays f32.
    let (dtype, shape, bytes) = sdx.tensor("layers.2.ffn.router")?;
    assert_eq!((dtype.as_str(), shape), ("f32", vec![e as u64, h as u64]));
    assert_eq!(bytes, raw["blk.2.ffn_gate_inp.weight"].as_slice());

    // The MTP block is GGUF block 4, under `mtp.0.`.
    let (dtype, shape, _) = sdx.tensor("mtp.0.eh_proj")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q4_k", vec![h as u64, 2 * h as u64])
    );
    for (name, gguf) in [
        ("mtp.0.enorm", "blk.4.nextn.enorm.weight"),
        ("mtp.0.hnorm", "blk.4.nextn.hnorm.weight"),
        ("mtp.0.norm", "blk.4.nextn.shared_head_norm.weight"),
        ("mtp.0.attn.k_norm", "blk.4.attn_k_norm.weight"),
    ] {
        assert_eq!(sdx.tensor(name)?.2, raw[gguf].as_slice(), "{name}");
    }
    let (dtype, _, bytes) = sdx.tensor("mtp.0.ffn.experts.down")?;
    assert_eq!(dtype, "q8_0");
    assert_eq!(
        bytes,
        planes(&raw, Dtype::Q8_0, &["blk.4.ffn_down_exps.weight"])?
    );
    assert!(sdx.tensor("layers.4.attn_norm").is_err());

    // Truncation (golden tests): first 2 layers, no MTP head, the rest of the file ignored.
    let small = root.join("out").join("small.sdx");
    let report = convert(&mellum_opts(&root, &small, Some(2))?)?;
    assert_eq!(report.tensors, 3 + 2 * 10);
    let sdx = read_sdx(&small)?;
    assert_eq!(sdx.header["arch"]["n_layers"], 2);
    assert_eq!(sdx.header["arch"]["heads"]["mtp"], Value::Null);
    assert_eq!(sdx.header["metadata"]["max_layers"], 2);
    assert!(sdx.tensor("layers.2.attn_norm").is_err());
    assert!(sdx.tensor("mtp.0.eh_proj").is_err());
    Ok(())
}

#[test]
fn mellum_error_paths() -> TestResult {
    let d = TinyMellum::DEFAULT;
    let root = tmp("gguf-mellum-errors");
    let out = root.join("bad.sdx");
    let check = |r: Result<_, ConvertError>, needle: &str| match r {
        Err(ConvertError::Check(m)) if m.contains(needle) => Ok(()),
        Err(e) => Err(format!("expected '{needle}', got {e}")),
        Ok(_) => Err(format!("expected '{needle}', got success")),
    };

    // Gate and up experts of one layer in different types cannot be interleaved.
    let split = |name: &str| {
        if name == "blk.1.ffn_up_exps.weight" {
            Q8_0
        } else {
            mellum_q4_k_m(name)
        }
    };
    write_mellum_repos(&root, d, d, &split)?;
    check(convert(&mellum_opts(&root, &out, None)?), "interleaved")?;

    // A quantized router is not copied as f32.
    let quantized_router = |name: &str| {
        if name.contains("ffn_gate_inp") {
            Q8_0
        } else {
            mellum_q4_k_m(name)
        }
    };
    write_mellum_repos(&root, d, d, &quantized_router)?;
    check(convert(&mellum_opts(&root, &out, None)?), "expected F32")?;

    // A GGUF without the MTP block paired with the MTP checkpoint's config.json.
    let no_mtp = TinyMellum { mtp: false, ..d };
    write_mellum_repos(&root, no_mtp, d, &mellum_q4_k_m)?;
    check(convert(&mellum_opts(&root, &out, None)?), "different model")?;
    // On its own it converts, with `heads.mtp` null.
    write_mellum_repos(&root, no_mtp, no_mtp, &mellum_q4_k_m)?;
    let report = convert(&mellum_opts(&root, &out, None)?)?;
    assert_eq!(report.tensors, 3 + 4 * 10);
    assert_eq!(read_sdx(&out)?.header["arch"]["heads"]["mtp"], Value::Null);
    Ok(())
}

// ---- Ling: KDA + gated MLA, dense then MoE with a shared expert, f32 conv kernels ----

const Q5_0_ID: u32 = 6;
const F16: u32 = 1;
const LING_FILE: &str = "Tiny-Ling-Q4_K_M.gguf";

/// What llama.cpp's Q4_K_M mix does to Ling, in miniature: Q4_K, except attn_v (Q6_K in block
/// 0), ffn_down and its shared expert (Q6_K except in block 2), the output (Q6_K) and the
/// transposed `attn_k_b` (Q5_0).
fn ling_q4_k_m(name: &str) -> u32 {
    let block: u32 = name
        .strip_prefix("blk.")
        .and_then(|r| r.split('.').next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0);
    if name.contains("ffn_gate_inp") || name.contains("ssm_conv1d") {
        0 // the router and the conv kernels stay F32
    } else if name.contains("attn_k_b") {
        Q5_0_ID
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

fn write_ling_repos(
    root: &Path,
    d: TinyLing,
    matrix: &dyn Fn(&str) -> u32,
) -> Result<std::collections::HashMap<String, Vec<u8>>, BoxError> {
    let _ = std::fs::remove_dir_all(root);
    let hub = Hub { root };
    hub.write_base_repo("Test/TinyLing", SHA_BASE, &d.config())?;
    Ok(hub.write_gguf_repo(
        "Test/TinyLing-GGUF",
        SHA_GGUF,
        LING_FILE,
        &d.metadata(15),
        &d.tensors(matrix),
    )?)
}

fn ling_opts(root: &Path, out: &Path, max_layers: Option<u64>) -> Result<ConvertOptions, BoxError> {
    Ok(ConvertOptions {
        snapshot: resolve("Test/TinyLing-GGUF", None, root)?,
        gguf_file: LING_FILE.into(),
        tokenizer_from: Some(resolve("Test/TinyLing", None, root)?),
        model_id: "tiny-ling".into(),
        out_path: out.to_path_buf(),
        max_layers,
    })
}

/// Planes of `groups` interleaved stacks (one run per group from each of `stacks`) followed by
/// the whole `tail` matrices.
fn interleaved_planes(
    raw: &std::collections::HashMap<String, Vec<u8>>,
    dtype: Dtype,
    groups: usize,
    stacks: &[&str],
    tail: &[&str],
) -> Result<Vec<u8>, BoxError> {
    let mut planes = vec![Vec::new(); dtype.planes().ok_or("not quantized")?.bytes.len()];
    for g in 0..groups {
        for s in stacks {
            let run = raw[*s].len() / groups;
            split_blocks(dtype, &raw[*s][g * run..(g + 1) * run], &mut planes)?;
        }
    }
    for s in tail {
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
fn ling_gguf_converts_bit_exactly() -> TestResult {
    let d = TinyLing::DEFAULT;
    let (e, f, h) = (d.experts as usize, d.expert_ff as usize, d.hidden);
    let hd = d.heads * d.head_dim;
    let root = tmp("gguf-ling");
    let raw = write_ling_repos(&root, d, &ling_q4_k_m)?;
    let out = root.join("out").join("q4_k_m.sdx");
    let report = convert(&ling_opts(&root, &out, None)?)?;
    assert_eq!(report.quant, "Q4_K_M");
    // tok_embd, output_norm, lm_head; block 0 (KDA, dense, attn.proj in two parts) 11; blocks 1
    // and 2 (KDA, MoE) 12 each; block 3 (MLA, MoE) 13.
    assert_eq!(report.tensors, 3 + 11 + 12 + 12 + 13);

    let sdx = read_sdx(&out)?;
    let arch = &sdx.header["arch"];
    assert_eq!(arch["layers"][0]["mixer"]["kind"], "kda");
    assert_eq!(arch["layers"][0]["ffn"]["kind"], "dense_swiglu");
    assert_eq!(arch["layers"][1]["ffn"]["router"]["groups_used"], 1);
    assert_eq!(arch["layers"][3]["mixer"]["kind"], "gated_mla");
    // Same descriptor from the HF config.json (also enforced by convert).
    assert_eq!(*arch, sydrix_convert::arch::plan(&d.config())?.arch);

    // Shared expert: after the routed experts' (gate, up) pairs come its gate rows, then its up
    // rows. One Q4_K row is one super-block; its qs plane is 128 bytes at 16..144.
    let b = |l: u32, s: &str| format!("blk.{l}.{s}.weight");
    let (dtype, shape, bytes) = sdx.tensor("layers.1.ffn.experts.gate_up")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q4_k", vec![((e + 1) * 2 * f) as u64, h])
    );
    let first_shared_row = e * 2 * f;
    let qs = |row: usize| &bytes[row * 128..(row + 1) * 128];
    for (row, src) in [
        (first_shared_row, "ffn_gate_shexp"),
        (first_shared_row + f, "ffn_up_shexp"),
    ] {
        let raw = &raw[&b(1, src)];
        assert_eq!(qs(row), &raw[16..144], "{src} first row");
        assert_eq!(
            qs(row + f - 1),
            &raw[(f - 1) * 144 + 16..][..128],
            "{src} last row"
        );
    }
    assert_eq!(
        qs(2 * f),
        &raw[&b(1, "ffn_gate_exps")][f * 144 + 16..][..128],
        "expert 1, gate row 0"
    );
    assert_eq!(
        bytes,
        interleaved_planes(
            &raw,
            Dtype::Q4K,
            e,
            &[&b(1, "ffn_gate_exps"), &b(1, "ffn_up_exps")],
            &[&b(1, "ffn_gate_shexp"), &b(1, "ffn_up_shexp")]
        )?
    );
    let (dtype, shape, bytes) = sdx.tensor("layers.1.ffn.experts.down")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q6_k", vec![((e + 1) * h as usize) as u64, f as u64])
    );
    assert_eq!(
        bytes,
        interleaved_planes(
            &raw,
            Dtype::Q6K,
            e,
            &[&b(1, "ffn_down_exps")],
            &[&b(1, "ffn_down_shexp")]
        )?
    );
    // Router and its bias are f32 and copied as they are.
    let (dtype, shape, bytes) = sdx.tensor("layers.2.ffn.router")?;
    assert_eq!((dtype.as_str(), shape), ("f32", vec![e as u64, h]));
    assert_eq!(bytes, raw[&b(2, "ffn_gate_inp")].as_slice());
    let (dtype, shape, bytes) = sdx.tensor("layers.2.ffn.router_bias")?;
    assert_eq!((dtype.as_str(), shape), ("f32", vec![e as u64]));
    assert_eq!(bytes, raw["blk.2.exp_probs_b.bias"].as_slice());

    // KDA block 0: v is Q6_K, so attn.proj = [q, k, f, g, b] (Q4_K) + [v] (Q6_K).
    let rows_a = 4 * hd + d.heads;
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.proj.part0")?;
    assert_eq!((dtype.as_str(), shape), ("q4_k", vec![rows_a, h]));
    let a_parts = ["attn_q", "attn_k", "ssm_f_a", "ssm_g_a", "ssm_beta"].map(|s| b(0, s));
    let a_refs: Vec<&str> = a_parts.iter().map(String::as_str).collect();
    assert_eq!(bytes, planes(&raw, Dtype::Q4K, &a_refs)?);
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.proj.part1")?;
    assert_eq!((dtype.as_str(), shape), ("q6_k", vec![hd, h]));
    assert_eq!(bytes, planes(&raw, Dtype::Q6K, &[&b(0, "attn_v")])?);
    assert!(sdx.tensor("layers.0.attn.proj").is_err());
    // Block 1 has a Q4_K v: one tensor with the six sources in one run.
    let (dtype, shape, bytes) = sdx.tensor("layers.1.attn.proj")?;
    assert_eq!((dtype.as_str(), shape), ("q4_k", vec![rows_a + hd, h]));
    let all: Vec<String> = [
        "attn_q", "attn_k", "ssm_f_a", "ssm_g_a", "ssm_beta", "attn_v",
    ]
    .iter()
    .map(|s| b(1, s))
    .collect();
    let all: Vec<&str> = all.iter().map(String::as_str).collect();
    assert_eq!(bytes, planes(&raw, Dtype::Q4K, &all)?);

    // Conv kernels: q, k, v channel rows one after the other, kernel index 0 first, f32.
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.conv")?;
    assert_eq!((dtype.as_str(), shape), ("f32", vec![3 * hd, d.conv]));
    let conv: Vec<u8> = ["ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v"]
        .iter()
        .flat_map(|s| raw[&b(0, s)].clone())
        .collect();
    assert_eq!(bytes, conv.as_slice());
    let (dtype, shape, bytes) = sdx.tensor("layers.0.attn.decay_scale")?;
    assert_eq!((dtype.as_str(), shape), ("f32", vec![d.heads]));
    assert_eq!(bytes, raw["blk.0.ssm_a"].as_slice());
    assert_eq!(
        sdx.tensor("layers.0.attn.decay_bias")?.2,
        raw["blk.0.ssm_dt.bias"]
    );
    assert_eq!(
        sdx.tensor("layers.0.attn.o_norm")?.2,
        raw[&b(0, "ssm_norm")]
    );

    // Gated MLA block 3.
    let (dtype, shape, bytes) = sdx.tensor("layers.3.attn.down")?;
    let down_rows = d.q_rank + d.kv_rank + d.rope + d.heads;
    assert_eq!((dtype.as_str(), shape), ("q4_k", vec![down_rows, h]));
    assert_eq!(
        bytes,
        planes(
            &raw,
            Dtype::Q4K,
            &[
                &b(3, "attn_q_a"),
                &b(3, "attn_kv_a_mqa"),
                &b(3, "attn_gate")
            ]
        )?
    );
    let (dtype, shape, bytes) = sdx.tensor("layers.3.attn.k_up_t")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q5_0", vec![d.heads * d.kv_rank, d.nope])
    );
    assert_eq!(bytes, planes(&raw, Dtype::Q5_0, &[&b(3, "attn_k_b")])?);
    let (dtype, shape, bytes) = sdx.tensor("layers.3.attn.v_up")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("q4_k", vec![d.heads * d.v_dim, d.kv_rank])
    );
    assert_eq!(bytes, planes(&raw, Dtype::Q4K, &[&b(3, "attn_v_b")])?);
    assert_eq!(
        sdx.tensor("layers.3.attn.q_norm")?.2,
        raw[&b(3, "attn_q_a_norm")]
    );
    assert!(sdx.tensor("layers.3.attn.proj").is_err());

    // Truncation keeps the kinds: with 2 layers HF's own rule would call both of them MLA.
    let small = root.join("out").join("small.sdx");
    let report = convert(&ling_opts(&root, &small, Some(2))?)?;
    assert_eq!(report.tensors, 3 + 11 + 12);
    let sdx = read_sdx(&small)?;
    assert_eq!(sdx.header["arch"]["n_layers"], 2);
    assert_eq!(sdx.header["arch"]["layers"][1]["mixer"]["kind"], "kda");
    assert_eq!(sdx.header["metadata"]["max_layers"], 2);
    assert!(sdx.tensor("layers.2.attn_norm").is_err());
    Ok(())
}

#[test]
fn ling_error_paths() -> TestResult {
    let d = TinyLing::DEFAULT;
    let root = tmp("gguf-ling-errors");
    let out = root.join("bad.sdx");
    // A shared expert stored in another type than the routed ones cannot be appended.
    let mixed = |name: &str| {
        if name == "blk.1.ffn_up_shexp.weight" {
            Q8_0
        } else {
            ling_q4_k_m(name)
        }
    };
    write_ling_repos(&root, d, &mixed)?;
    match convert(&ling_opts(&root, &out, None)?) {
        Err(ConvertError::Check(m)) if m.contains("interleaved") => {}
        other => return Err(format!("expected the dtype error, got {other:?}").into()),
    }
    // A conv kernel that is not f32 is not copied as f32.
    let half_conv = |name: &str| {
        if name == "blk.0.ssm_conv1d_k.weight" {
            F16
        } else {
            ling_q4_k_m(name)
        }
    };
    write_ling_repos(&root, d, &half_conv)?;
    match convert(&ling_opts(&root, &out, None)?) {
        Err(ConvertError::Check(m)) if m.contains("expected F32") => {}
        other => return Err(format!("expected the f32 error, got {other:?}").into()),
    }
    Ok(())
}
