//! End-to-end conversion of a tiny synthetic Qwen3 checkpoint: fusion order, dtype policy,
//! header contents, tied-embedding check, unmapped-tensor check, determinism.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use half::{bf16, f16};
use safetensors::{Dtype as SrcDtype, tensor::TensorView};
use serde_json::{Value, json};
use sydrix_convert::source::HfSnapshot;
use sydrix_convert::{ConvertError, ConvertOptions, Quant, convert};

type BoxError = Box<dyn std::error::Error>;
type TestResult = Result<(), BoxError>;
/// Source values by tensor name.
type Values = HashMap<String, Vec<f32>>;
/// (dtype, shape, values) of a stored tensor.
type Stored = (String, Vec<u64>, Vec<f32>);

const SHA: &str = "0123456789abcdef0123456789abcdef01234567";
// hidden 8, 2 heads x head_dim 4 (q 8), 1 kv head (kv 4), ffn 16, vocab 10, 2 layers.
const H: usize = 8;
const Q: usize = 8;
const KV: usize = 4;
const FF: usize = 16;
const V: usize = 10;

fn config(tied: bool) -> Value {
    json!({
        "model_type": "qwen3", "vocab_size": V, "hidden_size": H, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "intermediate_size": FF, "rms_norm_eps": 1e-6, "rope_theta": 10000,
        "max_position_embeddings": 128, "tie_word_embeddings": tied, "attention_bias": false,
        "rope_scaling": null, "hidden_act": "silu", "torch_dtype": "bfloat16"
    })
}

/// Source tensors; element j of tensor #k is bf16(k + j/1024), so values identify the tensor.
fn source_tensors() -> Vec<(String, Vec<usize>)> {
    let mut t = vec![("model.embed_tokens.weight".to_string(), vec![V, H])];
    for i in 0..2 {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        t.extend([
            (p("input_layernorm.weight"), vec![H]),
            (p("self_attn.q_proj.weight"), vec![Q, H]),
            (p("self_attn.k_proj.weight"), vec![KV, H]),
            (p("self_attn.v_proj.weight"), vec![KV, H]),
            (p("self_attn.o_proj.weight"), vec![H, Q]),
            (p("self_attn.q_norm.weight"), vec![4]),
            (p("self_attn.k_norm.weight"), vec![4]),
            (p("post_attention_layernorm.weight"), vec![H]),
            (p("mlp.gate_proj.weight"), vec![FF, H]),
            (p("mlp.up_proj.weight"), vec![FF, H]),
            (p("mlp.down_proj.weight"), vec![H, FF]),
        ]);
    }
    t.push(("model.norm.weight".into(), vec![H]));
    t.push(("lm_head.weight".into(), vec![V, H]));
    t
}

fn value_of(k: usize, j: usize) -> f32 {
    k as f32 + j as f32 / 1024.0
}

/// Writes a snapshot under a fake hub cache; returns (snapshot, values by source name).
fn write_snapshot(
    root: &Path,
    tied: bool,
    tweak: impl Fn(&str, &mut Vec<f32>),
    extra: Option<&str>,
) -> Result<(HfSnapshot, Values), BoxError> {
    let dir = root.join("models--Test--Tiny").join("snapshots").join(SHA);
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("config.json"), config(tied).to_string())?;
    let tokenizer = dir.join("tokenizer.json");
    std::fs::write(&tokenizer, "{}")?;
    // Hub-cache files are read-only; the copy next to the .sdx must still be replaceable.
    let mut perms = std::fs::metadata(&tokenizer)?.permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&tokenizer, perms)?;

    let mut names = source_tensors();
    if let Some(e) = extra {
        names.push((e.to_string(), vec![2]));
    }
    let mut values = HashMap::new();
    let mut bytes = Vec::new();
    for (k, (name, shape)) in names.iter().enumerate() {
        // lm_head mirrors the embedding (tied checkpoints ship an identical copy).
        let src_k = if name == "lm_head.weight" { 0 } else { k };
        let n: usize = shape.iter().product();
        let mut v: Vec<f32> = (0..n).map(|j| value_of(src_k, j)).collect();
        tweak(name, &mut v);
        // Keep the bf16-rounded values: that is what the file holds and f16 must reproduce.
        let v: Vec<f32> = v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
        bytes.push(
            v.iter()
                .flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        values.insert(name.clone(), v);
    }
    let views: Vec<(String, TensorView<'_>)> = names
        .iter()
        .zip(&bytes)
        .map(|((name, shape), b)| {
            Ok((
                name.clone(),
                TensorView::new(SrcDtype::BF16, shape.clone(), b)?,
            ))
        })
        .collect::<Result<_, safetensors::SafeTensorError>>()?;
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))?;

    let snapshot = sydrix_convert::source::resolve("Test/Tiny", None, root)?;
    Ok((snapshot, values))
}

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

struct Parsed {
    header: Value,
    data: Vec<u8>,
}

fn read_sdx(path: &Path) -> Result<Parsed, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let len = u64::from_le_bytes(bytes[8..16].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&bytes[16..16 + len])?;
    let data_offset = (16 + len).div_ceil(65536) * 65536;
    Ok(Parsed {
        header,
        data: bytes[data_offset..].to_vec(),
    })
}

impl Parsed {
    fn tensor(&self, name: &str) -> Result<Stored, BoxError> {
        let e = self.header["tensors"]
            .as_array()
            .ok_or("tensors")?
            .iter()
            .find(|e| e["name"] == name)
            .ok_or_else(|| format!("no tensor {name}"))?;
        let dtype = e["dtype"].as_str().ok_or("dtype")?.to_string();
        let shape: Vec<u64> = serde_json::from_value(e["shape"].clone())?;
        let off = e["offset"].as_u64().ok_or("offset")? as usize;
        let len = e["bytes"].as_u64().ok_or("bytes")? as usize;
        let raw = &self.data[off..off + len];
        let vals = match dtype.as_str() {
            "f16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_bits(u16::from_le_bytes(*c)).to_f32())
                .collect(),
            "f32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            other => return Err(format!("unexpected dtype {other}").into()),
        };
        Ok((dtype, shape, vals))
    }
}

fn opts(snapshot: HfSnapshot, out: PathBuf) -> ConvertOptions {
    ConvertOptions {
        snapshot,
        model_id: "tiny-test".into(),
        quant: Quant::F16,
        out_path: out,
    }
}

#[test]
fn converts_fuses_and_describes() -> TestResult {
    let root = tmp("tiny-ok");
    let (snapshot, src) = write_snapshot(&root, true, |_, _| {}, None)?;
    let out = root.join("out").join("f16.sdx");
    let report = convert(&opts(snapshot, out.clone()))?;
    assert_eq!(report.tensors, 1 + 2 * 8 + 1);
    assert_eq!(report.tokenizer_files, vec!["tokenizer.json".to_string()]);
    assert!(root.join("out").join("tokenizer.json").is_file());

    let p = read_sdx(&out)?;
    assert_eq!(p.header["format"], "sdx");
    assert_eq!(p.header["model_id"], "tiny-test");
    assert_eq!(
        p.header["source"],
        json!({"kind": "hf", "id": "Test/Tiny", "revision": SHA})
    );
    assert_eq!(p.header["arch"]["layers"]["repeat"], 2);
    assert_eq!(p.header["metadata"]["quant"], "f16");

    // Fused QKV = [q; k; v] rows, stored f16.
    let (dtype, shape, qkv) = p.tensor("layers.1.attn.qkv")?;
    assert_eq!(
        (dtype.as_str(), shape),
        ("f16", vec![(Q + 2 * KV) as u64, H as u64])
    );
    let expect: Vec<f32> = ["q_proj", "k_proj", "v_proj"]
        .iter()
        .flat_map(|p| src[&format!("model.layers.1.self_attn.{p}.weight")].clone())
        .collect();
    assert_eq!(qkv, expect);

    let (_, _, gate_up) = p.tensor("layers.0.ffn.gate_up")?;
    let expect: Vec<f32> = ["gate_proj", "up_proj"]
        .iter()
        .flat_map(|p| src[&format!("model.layers.0.mlp.{p}.weight")].clone())
        .collect();
    assert_eq!(gate_up, expect);

    // 1-D tensors are f32.
    let (dtype, _, norm) = p.tensor("layers.0.attn.q_norm")?;
    assert_eq!(dtype, "f32");
    assert_eq!(norm, src["model.layers.0.self_attn.q_norm.weight"]);

    // Tied: no lm_head stored.
    assert!(p.tensor("lm_head").is_err());

    // Deterministic, and re-runnable into the same directory: byte-identical output.
    let first = std::fs::read(&out)?;
    let snapshot = sydrix_convert::source::resolve("Test/Tiny", None, &root)?;
    convert(&opts(snapshot, out.clone()))?;
    assert_eq!(first, std::fs::read(&out)?);
    Ok(())
}

#[test]
fn tied_lm_head_must_match_embedding() -> TestResult {
    let root = tmp("tiny-tied-mismatch");
    let tweak = |name: &str, v: &mut Vec<f32>| {
        if name == "lm_head.weight" {
            v[0] += 1.0;
        }
    };
    let (snapshot, _) = write_snapshot(&root, true, tweak, None)?;
    let err = convert(&opts(snapshot, root.join("f16.sdx")));
    assert!(matches!(err, Err(ConvertError::Check(m)) if m.contains("lm_head.weight")));
    assert!(!root.join("f16.sdx").exists());
    Ok(())
}

#[test]
fn unmapped_source_tensor_is_an_error() -> TestResult {
    let root = tmp("tiny-unmapped");
    let (snapshot, _) = write_snapshot(&root, true, |_, _| {}, Some("model.mystery.weight"))?;
    let err = convert(&opts(snapshot, root.join("f16.sdx")));
    assert!(matches!(err, Err(ConvertError::Check(m)) if m.contains("model.mystery.weight")));
    Ok(())
}

#[test]
fn f16_overflow_aborts_without_output() -> TestResult {
    let root = tmp("tiny-overflow");
    let tweak = |name: &str, v: &mut Vec<f32>| {
        if name == "model.layers.0.mlp.down_proj.weight" {
            v[3] = 1.0e6;
        }
    };
    let (snapshot, _) = write_snapshot(&root, true, tweak, None)?;
    let out = root.join("f16.sdx");
    let err = convert(&opts(snapshot, out.clone()));
    assert!(
        matches!(err, Err(ConvertError::Dtype { tensor, .. }) if tensor == "layers.0.ffn.down")
    );
    assert!(!out.exists());
    assert!(!PathBuf::from(format!("{}.partial", out.display())).exists());
    Ok(())
}
