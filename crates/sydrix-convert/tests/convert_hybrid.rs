//! Tiny Qwen3.5 (delta nets and gated attention) and Nemotron-H (one sub-block per layer) GGUFs:
//! descriptor equal to the one from the HF config.json, tensors moved bit for bit, truncation, and
//! what a plan that leaves rows unused is told.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use serde_json::{Value as Json, json};
use sydrix_convert::arch::RowRuns;
use sydrix_convert::dtype::split_blocks;
use sydrix_convert::sdx::{Dtype, read_header};
use sydrix_convert::source::resolve;
use sydrix_convert::testing::{Hub, TensorDef, Value};
use sydrix_convert::{ConvertOptions, convert};

type BoxError = Box<dyn std::error::Error>;
type TestResult = Result<(), BoxError>;

const SHA: &str = "1111111111111111111111111111111111111111";
const F32: u32 = 0;
const Q5_0: u32 = 6;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;
const Q5_K: u32 = 13;
const Q6_K: u32 = 14;

/// A model as its two repos publish it.
struct Tiny {
    name: &'static str,
    /// HF config.json.
    config: Json,
    metadata: Vec<(&'static str, Value)>,
    tensors: Vec<TensorDef>,
}

struct Converted {
    header: Json,
    data: Vec<u8>,
    /// The source tensors by llama.cpp's name.
    raw: HashMap<String, Vec<u8>>,
}

impl Converted {
    /// dtype, shape and bytes.
    fn tensor(&self, name: &str) -> Result<(&str, Vec<u64>, &[u8]), BoxError> {
        let t = self.header["tensors"]
            .as_array()
            .and_then(|ts| ts.iter().find(|t| t["name"] == name))
            .ok_or_else(|| format!("no tensor {name}"))?;
        let int = |v: &Json| v.as_u64().unwrap_or_default();
        let at = int(&t["offset"]) as usize;
        Ok((
            t["dtype"].as_str().unwrap_or_default(),
            t["shape"]
                .as_array()
                .map(|s| s.iter().map(int).collect())
                .unwrap_or_default(),
            &self.data[at..at + int(&t["bytes"]) as usize],
        ))
    }

    fn check(&self, name: &str, dtype: Dtype, shape: &[u64], source: &[u8]) -> TestResult {
        let (got_dtype, got_shape, bytes) = self.tensor(name)?;
        assert_eq!((got_dtype, got_shape.as_slice()), (dtype.as_str(), shape));
        let expected = match dtype.planes() {
            None => source.to_vec(),
            Some(p) => {
                let mut planes = vec![Vec::new(); p.bytes.len()];
                split_blocks(dtype, source, &mut planes)?;
                let mut out = Vec::new();
                for p in planes {
                    out.resize(out.len().div_ceil(256) * 256, 0);
                    out.extend(p);
                }
                out
            }
        };
        assert!(bytes == expected, "{name}: bytes differ");
        Ok(())
    }
}

/// A directory of its own for every conversion: the tests run at the same time.
fn new_root(m: &Tiny) -> PathBuf {
    static RUNS: AtomicU32 = AtomicU32::new(0);
    let run = RUNS.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("hybrid-{}-{run}", m.name))
}

fn run(m: &Tiny, max_layers: Option<u64>) -> Result<Converted, BoxError> {
    let root = new_root(m);
    let _ = std::fs::remove_dir_all(&root);
    let hub = Hub { root: &root };
    hub.write_base_repo("Test/Base", SHA, &m.config)?;
    let raw = hub.write_gguf_repo("Test/GGUF", SHA, "m.gguf", &m.metadata, &m.tensors)?;
    let out = root.join("out/m.sdx");
    convert(&ConvertOptions {
        snapshot: resolve("Test/GGUF", None, &root)?,
        gguf_file: "m.gguf".into(),
        tokenizer_from: Some(resolve("Test/Base", None, &root)?),
        model_id: m.name.into(),
        out_path: out.clone(),
        max_layers,
    })?;
    let header = read_header(&out)?;
    let data = std::fs::read(&out)?[header.data_offset as usize..].to_vec();
    let _ = std::fs::remove_dir_all(&root);
    Ok(Converted {
        header: header.json,
        data,
        raw,
    })
}

fn u(x: u64) -> Value {
    Value::U32(x as u32)
}

const VOCAB: u64 = 8;
const H: u64 = 256;

/// Two delta nets (2 key heads, 4 value heads of 128), then full attention (2 heads, 1 for keys, of
/// 256 dims), twice over.
fn qwen35() -> Tiny {
    let (qk, v, vh) = (256, 512, 4);
    let mut tensors: Vec<TensorDef> = vec![("token_embd.weight".into(), vec![VOCAB, H], Q6_K)];
    for i in 0..6 {
        let mut add = |name: &str, shape: &[u64], ty: u32| {
            tensors.push((format!("blk.{i}.{name}"), shape.to_vec(), ty));
        };
        add("attn_norm.weight", &[H], F32);
        if i % 3 == 2 {
            add("attn_q.weight", &[2 * 512, H], Q4_K);
            add("attn_k.weight", &[256, H], Q4_K);
            add("attn_v.weight", &[256, H], if i == 2 { Q6_K } else { Q4_K });
            add("attn_output.weight", &[H, 512], Q4_K);
            add("attn_q_norm.weight", &[256], F32);
            add("attn_k_norm.weight", &[256], F32);
        } else {
            add("attn_qkv.weight", &[2 * qk + v, H], Q5_K);
            add("attn_gate.weight", &[v, H], Q4_K);
            add("ssm_alpha.weight", &[vh, H], Q8_0);
            add("ssm_beta.weight", &[vh, H], Q8_0);
            add("ssm_conv1d.weight", &[2 * qk + v, 4], F32);
            add("ssm_a", &[vh], F32);
            add("ssm_dt.bias", &[vh], F32);
            add("ssm_norm.weight", &[128], F32);
            add("ssm_out.weight", &[H, v], Q5_K);
        }
        add("post_attention_norm.weight", &[H], F32);
        add("ffn_gate.weight", &[512, H], Q4_K);
        add("ffn_up.weight", &[512, H], Q4_K);
        add("ffn_down.weight", &[H, 512], Q6_K);
    }
    tensors.push(("output_norm.weight".into(), vec![H], F32));
    let kinds = ["linear_attention", "linear_attention", "full_attention"].repeat(2);
    Tiny {
        name: "qwen35",
        config: json!({
            "model_type": "qwen3_5", "tie_word_embeddings": true,
            "vision_config": {"depth": 24},
            "text_config": {
                "model_type": "qwen3_5_text", "vocab_size": VOCAB, "hidden_size": H,
                "num_hidden_layers": 6, "layer_types": kinds, "intermediate_size": 512,
                "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "hidden_act": "silu",
                "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 256,
                "attention_bias": false, "attn_output_gate": true,
                "rope_parameters": {
                    "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25
                },
                "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_num_key_heads": 2,
                "linear_num_value_heads": 4, "dtype": "bfloat16"
            }
        }),
        metadata: vec![
            ("general.architecture", Value::Str("qwen35".into())),
            ("general.file_type", u(15)),
            ("qwen35.block_count", u(6)),
            ("qwen35.context_length", u(1024)),
            ("qwen35.embedding_length", u(H)),
            ("qwen35.feed_forward_length", u(512)),
            ("qwen35.attention.head_count", u(2)),
            ("qwen35.attention.head_count_kv", u(1)),
            ("qwen35.attention.key_length", u(256)),
            ("qwen35.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
            ("qwen35.rope.freq_base", Value::F32(1e7)),
            ("qwen35.rope.dimension_count", u(64)),
            ("qwen35.full_attention_interval", u(3)),
            ("qwen35.ssm.conv_kernel", u(4)),
            ("qwen35.ssm.state_size", u(128)),
            ("qwen35.ssm.group_count", u(2)),
            ("qwen35.ssm.time_step_rank", u(4)),
            ("qwen35.ssm.inner_size", u(512)),
        ],
        tensors,
    }
}

#[test]
fn qwen35_converts_bit_exactly() -> TestResult {
    let m = run(&qwen35(), None)?;
    let layers = &m.header["arch"]["layers"];
    assert_eq!(
        layers[0]["mixer"],
        json!({"kind": "gated_delta_net", "n_heads": 4, "n_qk_heads": 2, "qk_layout": "tiled",
               "head_dim": 128,
               "conv_kernel": 4})
    );
    assert_eq!(
        layers[2]["mixer"],
        json!({"kind": "gqa", "n_heads": 2, "n_kv_heads": 1, "head_dim": 256, "qk_norm": true,
               "bias": false, "output_gate": true})
    );
    assert_eq!(m.header["arch"]["rope"]["rotary_dim"], 64);
    assert_eq!(m.header["arch"]["tie_embeddings"], true);

    // A delta net's projection: three stored types, so three row parts.
    let raw = |name: &str| m.raw[name].as_slice();
    let proj = "layers.0.attn.proj";
    m.check(
        &format!("{proj}.part0"),
        Dtype::Q5K,
        &[1024, H],
        raw("blk.0.attn_qkv.weight"),
    )?;
    m.check(
        &format!("{proj}.part1"),
        Dtype::Q4K,
        &[512, H],
        raw("blk.0.attn_gate.weight"),
    )?;
    let ba = [raw("blk.0.ssm_beta.weight"), raw("blk.0.ssm_alpha.weight")].concat();
    m.check(&format!("{proj}.part2"), Dtype::Q8_0, &[8, H], &ba)?;
    m.check(
        "layers.0.attn.conv",
        Dtype::F32,
        &[1024, 4],
        raw("blk.0.ssm_conv1d.weight"),
    )?;
    m.check(
        "layers.0.attn.decay_scale",
        Dtype::F32,
        &[4],
        raw("blk.0.ssm_a"),
    )?;
    m.check(
        "layers.0.attn.decay_bias",
        Dtype::F32,
        &[4],
        raw("blk.0.ssm_dt.bias"),
    )?;
    m.check(
        "layers.0.attn.o",
        Dtype::Q5K,
        &[H, 512],
        raw("blk.0.ssm_out.weight"),
    )?;

    // Gated attention: the gate rows of both heads, their query rows, then the keys; a Q4_K row of
    // 256 weights has 144 bytes.
    for (i, v_joins) in [(2, false), (5, true)] {
        let q = raw(&format!("blk.{i}.attn_q.weight")).chunks(256 * 144);
        let q: Vec<&[u8]> = q.collect();
        assert_eq!(q.len(), 4);
        let mut rows = [
            q[1],
            q[3],
            q[0],
            q[2],
            raw(&format!("blk.{i}.attn_k.weight")),
        ]
        .concat();
        let v = raw(&format!("blk.{i}.attn_v.weight"));
        let name = format!("layers.{i}.attn.qkv");
        if v_joins {
            rows.extend_from_slice(v);
            m.check(&name, Dtype::Q4K, &[1536, H], &rows)?;
        } else {
            m.check(&format!("{name}.part0"), Dtype::Q4K, &[1280, H], &rows)?;
            m.check(&format!("{name}.part1"), Dtype::Q6K, &[256, H], v)?;
        }
    }
    Ok(())
}

/// Mamba-2 (4 heads of 64, 2 groups), FFN, attention, FFN, Mamba-2, Mamba-2.
fn nemotron() -> Tiny {
    let (w, bc) = (256, 2 * 2 * 128);
    let pattern = "M-*-MM";
    let mut tensors: Vec<TensorDef> = vec![("token_embd.weight".into(), vec![VOCAB, H], Q5_0)];
    for (i, kind) in pattern.chars().enumerate() {
        let mut add = |name: &str, shape: &[u64], ty: u32| {
            tensors.push((format!("blk.{i}.{name}"), shape.to_vec(), ty));
        };
        add("attn_norm.weight", &[H], F32);
        match kind {
            'M' => {
                add("ssm_in.weight", &[2 * w + bc + 4, H], Q5_0);
                add("ssm_conv1d.weight", &[w + bc, 4], F32);
                add("ssm_conv1d.bias", &[w + bc], F32);
                add("ssm_a", &[4, 1], F32);
                add("ssm_d", &[4, 1], F32);
                add("ssm_dt.bias", &[4], F32);
                add("ssm_norm.weight", &[2, 128], F32);
                add("ssm_out.weight", &[H, w], Q4_K);
            }
            '*' => {
                add("attn_q.weight", &[512, H], Q5_0);
                add("attn_k.weight", &[128, H], Q5_0);
                add("attn_v.weight", &[128, H], Q8_0);
                add("attn_output.weight", &[H, 512], Q4_K);
            }
            _ => {
                add("ffn_up.weight", &[512, H], Q5_0);
                add("ffn_down.weight", &[H, 512], Q6_K);
            }
        }
    }
    tensors.push(("output_norm.weight".into(), vec![H], F32));
    tensors.push(("output.weight".into(), vec![VOCAB, H], Q8_0));
    let per_layer = |c: char, x: u32| {
        Value::U32Array(
            pattern
                .chars()
                .map(|k| if k == c { x } else { 0 })
                .collect(),
        )
    };
    Tiny {
        name: "nemotron-h",
        // The checkpoint says less about the context than the GGUF.
        config: json!({
            "model_type": "nemotron_h", "vocab_size": VOCAB, "hidden_size": H,
            "num_hidden_layers": 6, "hybrid_override_pattern": pattern,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-5, "tie_word_embeddings": false,
            "intermediate_size": 512, "mlp_hidden_act": "relu2", "mlp_bias": false,
            "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 128,
            "attention_bias": false, "mamba_num_heads": 4, "mamba_head_dim": 64,
            "ssm_state_size": 128, "n_groups": 2, "conv_kernel": 4, "use_conv_bias": true,
            "use_bias": false, "mamba_proj_bias": false, "torch_dtype": "bfloat16"
        }),
        metadata: vec![
            ("general.architecture", Value::Str("nemotron_h".into())),
            ("general.file_type", u(15)),
            ("nemotron_h.block_count", u(6)),
            ("nemotron_h.context_length", u(4096)),
            ("nemotron_h.embedding_length", u(H)),
            ("nemotron_h.feed_forward_length", per_layer('-', 512)),
            ("nemotron_h.attention.head_count", u(4)),
            ("nemotron_h.attention.head_count_kv", per_layer('*', 1)),
            ("nemotron_h.attention.key_length", u(128)),
            (
                "nemotron_h.attention.layer_norm_rms_epsilon",
                Value::F32(1e-5),
            ),
            ("nemotron_h.ssm.conv_kernel", u(4)),
            ("nemotron_h.ssm.state_size", u(128)),
            ("nemotron_h.ssm.group_count", u(2)),
            ("nemotron_h.ssm.inner_size", u(w)),
            ("nemotron_h.ssm.time_step_rank", u(4)),
        ],
        tensors,
    }
}

#[test]
fn nemotron_h_converts_bit_exactly() -> TestResult {
    let m = run(&nemotron(), None)?;
    let arch = &m.header["arch"];
    assert_eq!(
        arch["layers"][0],
        json!({"mixer": {"kind": "mamba2", "n_heads": 4, "head_dim": 64, "d_state": 128,
                         "n_groups": 2, "conv_kernel": 4, "conv_bias": true}, "ffn": null})
    );
    assert_eq!(
        arch["layers"][1],
        json!({"mixer": null,
               "ffn": {"kind": "dense", "intermediate": 512, "activation": "relu2"}})
    );
    assert_eq!(arch["layers"][2]["mixer"]["kind"], "gqa");
    assert_eq!(arch["rope"], json!({"kind": "none"}));
    assert_eq!(arch["context_length"], 1024, "the lower one of both limits");

    let raw = |name: &str| m.raw[name].as_slice();
    m.check(
        "layers.0.attn.proj",
        Dtype::Q5_0,
        &[1028, H],
        raw("blk.0.ssm_in.weight"),
    )?;
    m.check(
        "layers.0.attn.conv_bias",
        Dtype::F32,
        &[768],
        raw("blk.0.ssm_conv1d.bias"),
    )?;
    m.check("layers.0.attn.skip", Dtype::F32, &[4], raw("blk.0.ssm_d"))?;
    m.check(
        "layers.0.attn.o_norm",
        Dtype::F32,
        &[256],
        raw("blk.0.ssm_norm.weight"),
    )?;
    // The norm of a layer goes by what it stands before.
    m.check(
        "layers.1.ffn_norm",
        Dtype::F32,
        &[H],
        raw("blk.1.attn_norm.weight"),
    )?;
    assert!(m.tensor("layers.1.attn_norm").is_err());
    m.check(
        "layers.1.ffn.up",
        Dtype::Q5_0,
        &[512, H],
        raw("blk.1.ffn_up.weight"),
    )?;
    let qk = [raw("blk.2.attn_q.weight"), raw("blk.2.attn_k.weight")].concat();
    m.check("layers.2.attn.qkv.part0", Dtype::Q5_0, &[640, H], &qk)?;
    m.check("lm_head", Dtype::Q8_0, &[VOCAB, H], raw("output.weight"))?;
    Ok(())
}

/// llama.cpp may write the head count per layer, as it does the key-value heads.
#[test]
fn nemotron_h_heads_may_be_given_per_layer() -> TestResult {
    let mut m = nemotron();
    for (key, value) in &mut m.metadata {
        if *key == "nemotron_h.attention.head_count" {
            *value = Value::U32Array(vec![0, 0, 4, 0, 0, 0]);
        }
    }
    let arch = run(&m, None)?.header["arch"].clone();
    assert_eq!(arch["layers"][2]["mixer"]["n_heads"], 4);
    Ok(())
}

#[test]
fn truncation_keeps_the_kinds() -> TestResult {
    for (m, n) in [(qwen35(), 3), (nemotron(), 3)] {
        let whole = run(&m, None)?;
        let cut = run(&m, Some(n))?;
        let layers = |c: &Converted| c.header["arch"]["layers"].as_array().cloned();
        assert_eq!(
            layers(&cut),
            layers(&whole).map(|l| l[..n as usize].to_vec())
        );
    }
    Ok(())
}

#[test]
fn row_runs_cover_whole_steps_only() {
    let runs = |first, count, step| RowRuns { first, count, step };
    let rows = |r: RowRuns, n| r.ranges(n).map(|it| it.flatten().collect::<Vec<_>>());
    assert_eq!(rows(runs(1, 1, 3), 6), Some(vec![1, 4]));
    assert_eq!(rows(runs(0, 2, 4), 8), Some(vec![0, 1, 4, 5]));
    assert_eq!(rows(runs(0, 2, 4), 6), None, "half a step is left");
    assert_eq!(rows(runs(3, 2, 4), 8), None, "a run beyond its step");
    assert_eq!(rows(runs(0, 0, 4), 8), None);
}
