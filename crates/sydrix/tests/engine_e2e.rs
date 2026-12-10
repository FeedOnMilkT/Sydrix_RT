//! Rust converter -> C++ engine -> Rust session, end to end:
//! a synthetic Qwen3 Q8_0 GGUF is converted by `sydrix-convert`, loaded through the C ABI and run
//! (prefill, greedy and sampled decode, truncate, context limit, stats).
//! The smoke test on real models (ADR-003) runs for every `$SYDRIX_HOME/models/<model>/*.sdx`
//! it knows prompts for.
use std::path::{Path, PathBuf};

use serde_json::json;
use sydrix::{ErrorKind, LoadOptions, Runtime, RuntimeOptions, Sampling, SessionOptions};
use sydrix_convert::gguf::build::{Tensor, Value as V, gguf, q8_0};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SHA_GGUF: &str = "89abcdef0123456789abcdef0123456789abcdef";
const SHA_BASE: &str = "0123456789abcdef0123456789abcdef01234567";
// Shapes the P1 kernels support: head_dim multiple of 32; Q8_0 needs inner dims % 32.
const H: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const FF: usize = 96;
const VOCAB: usize = 128;
const LAYERS: usize = 2;

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// Deterministic pseudo-random values in [-scale, scale] (no RNG crate needed).
fn values(n: usize, seed: u64, scale: f32, center: f32) -> Vec<f32> {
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

/// A GGUF repo (Q8_0 matrices, F32 norms) plus the base repo with config.json + tokenizer.json.
fn write_repos(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let _ = std::fs::remove_dir_all(root);
    let gguf_dir = root.join("models--Test--E2e-GGUF/snapshots").join(SHA_GGUF);
    let base_dir = root.join("models--Test--E2e/snapshots").join(SHA_BASE);
    std::fs::create_dir_all(&gguf_dir)?;
    std::fs::create_dir_all(&base_dir)?;
    let config = json!({
        "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": H,
        "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "intermediate_size": FF,
        "rms_norm_eps": 1e-6, "rope_theta": 1_000_000, "max_position_embeddings": 64,
        "tie_word_embeddings": true, "attention_bias": false, "rope_scaling": null,
        "hidden_act": "silu", "torch_dtype": "bfloat16"
    });
    std::fs::write(base_dir.join("config.json"), config.to_string())?;
    std::fs::write(base_dir.join("tokenizer.json"), "{}")?;

    // (GGUF name, shape [out, in], scale, center); 1-D tensors are norms near 1.
    let mut tensors: Vec<(String, Vec<usize>, f32, f32)> =
        vec![("token_embd.weight".into(), vec![VOCAB, H], 1.0, 0.0)];
    for i in 0..LAYERS {
        let b = |s: &str| format!("blk.{i}.{s}.weight");
        tensors.extend([
            (b("attn_norm"), vec![H], 0.2, 1.0),
            (b("attn_q"), vec![HEADS * HEAD_DIM, H], 0.25, 0.0),
            (b("attn_k"), vec![KV_HEADS * HEAD_DIM, H], 0.25, 0.0),
            (b("attn_v"), vec![KV_HEADS * HEAD_DIM, H], 0.25, 0.0),
            (b("attn_output"), vec![H, HEADS * HEAD_DIM], 0.15, 0.0),
            (b("attn_q_norm"), vec![HEAD_DIM], 0.2, 1.0),
            (b("attn_k_norm"), vec![HEAD_DIM], 0.2, 1.0),
            (b("ffn_norm"), vec![H], 0.2, 1.0),
            (b("ffn_gate"), vec![FF, H], 0.25, 0.0),
            (b("ffn_up"), vec![FF, H], 0.25, 0.0),
            (b("ffn_down"), vec![H, FF], 0.15, 0.0),
        ]);
    }
    tensors.push(("output_norm.weight".into(), vec![H], 0.2, 1.0));

    let built: Vec<Tensor> = tensors
        .into_iter()
        .enumerate()
        .map(|(k, (name, shape, scale, center))| {
            let v = values(shape.iter().product(), k as u64 + 1, scale, center);
            let (ggml_type, data) = if shape.len() == 2 {
                (8, q8_0(&v))
            } else {
                (0, v.iter().flat_map(|x| x.to_le_bytes()).collect())
            };
            Tensor {
                name,
                dims: shape.iter().rev().map(|&d| d as u64).collect(),
                ggml_type,
                data,
            }
        })
        .collect();
    let u = |x: usize| V::U32(x as u32);
    let file = gguf(
        &[
            ("general.architecture", V::Str("qwen3".into())),
            ("general.file_type", V::U32(7)),
            ("qwen3.block_count", u(LAYERS)),
            ("qwen3.context_length", u(64)),
            ("qwen3.embedding_length", u(H)),
            ("qwen3.feed_forward_length", u(FF)),
            ("qwen3.attention.head_count", u(HEADS)),
            ("qwen3.attention.head_count_kv", u(KV_HEADS)),
            ("qwen3.attention.key_length", u(HEAD_DIM)),
            ("qwen3.attention.value_length", u(HEAD_DIM)),
            ("qwen3.rope.freq_base", V::F32(1e6)),
            ("qwen3.attention.layer_norm_rms_epsilon", V::F32(1e-6)),
            (
                "tokenizer.ggml.tokens",
                V::StrArray(vec!["x".into(); VOCAB]),
            ),
        ],
        &built,
    );
    std::fs::write(gguf_dir.join("E2e-Q8_0.gguf"), file)?;
    Ok(())
}

fn convert_synthetic() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let root = tmp("e2e-hub");
    write_repos(&root)?;
    let resolve = |repo| sydrix_convert::source::resolve(repo, None, &root);
    let out_path = tmp("e2e-out").join("q8_0.sdx");
    std::fs::create_dir_all(tmp("e2e-out"))?;
    sydrix_convert::convert(&sydrix_convert::ConvertOptions {
        snapshot: resolve("Test/E2e-GGUF")?,
        gguf_file: "E2e-Q8_0.gguf".into(),
        tokenizer_from: Some(resolve("Test/E2e")?),
        model_id: "e2e-tiny".into(),
        out_path: out_path.clone(),
    })?;
    Ok(out_path)
}

#[test]
fn converted_model_runs_through_the_engine() -> TestResult {
    let sdx = convert_synthetic()?;
    let rt = Runtime::new(&RuntimeOptions::default())?;
    let model = match rt.load_model(
        &sdx,
        &LoadOptions {
            verify_checksums: true,
        },
    ) {
        Ok(m) => m,
        Err(e) if e.kind == ErrorKind::Unsupported => {
            eprintln!("skip: {e}");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    let info = model.info()?;
    assert_eq!(info.model_id, "e2e-tiny");
    assert_eq!(info.vocab_size as usize, VOCAB);
    assert_eq!(info.n_layers as usize, LAYERS);
    assert_eq!(info.context_length, 64);
    assert!(info.placed_units.contains(sydrix::Units::GPU));

    let mut s = model.session(&SessionOptions {
        max_context: 32,
        ..SessionOptions::default()
    })?;
    let prompt: Vec<i32> = (0..10).map(|i| (i * 13 + 5) % VOCAB as i32).collect();
    s.prefill(&prompt)?;
    let greedy = Sampling::default();
    let mut first = Vec::new();
    for _ in 0..6 {
        first.push(s.decode(&greedy, None)?);
    }
    assert!(first.iter().all(|&t| (0..VOCAB as i32).contains(&t)));
    assert_eq!(s.n_tokens(), 16);

    // Prefix reuse reproduces the same greedy continuation.
    s.truncate(prompt.len())?;
    let mut again = Vec::new();
    for _ in 0..6 {
        again.push(s.decode(&greedy, None)?);
    }
    assert_eq!(first, again);

    // Constrained decode: only token 7 allowed.
    let mut mask = vec![0u32; VOCAB.div_ceil(32)];
    mask[0] = 1 << 7;
    assert_eq!(s.decode(&greedy, Some(&mask))?, 7);

    // Seeded sampling is reproducible.
    let hot = Sampling {
        temperature: 1.2,
        top_p: 0.95,
        seed: 42,
        ..Sampling::default()
    };
    let n = s.n_tokens();
    let a = s.decode(&hot, None)?;
    s.truncate(n)?;
    let b = s.decode(&hot, None)?;
    assert_eq!(a, b);

    // Context limit: 32 tokens max.
    let fill = vec![1i32; 32 - s.n_tokens()];
    s.prefill(&fill)?;
    let err = s
        .decode(&greedy, None)
        .err()
        .ok_or("expected ContextFull")?;
    assert_eq!(err.kind, ErrorKind::ContextFull);
    assert_eq!(s.n_tokens(), 32);

    let stats = rt.stats(false)?;
    assert!(stats.decode_tokens >= 14);
    assert!(stats.resident_bytes > 0);
    Ok(())
}

/// One fixed smoke question (ADR-003): greedy decode must produce `expect` within the first
/// `SMOKE_STEPS` tokens. Token ids are for the Qwen3 tokenizer (shared by every Qwen3 size).
struct Smoke {
    name: &'static str,
    prompt: &'static [i32],
    expect: i32,
}

const SMOKE_STEPS: usize = 4;

const QWEN3_SMOKE: &[Smoke] = &[
    // "The capital of France is" -> " Paris"
    Smoke {
        name: "en-fact",
        prompt: &[785, 6722, 315, 9625, 374],
        expect: 12095,
    },
    // "法国的首都是巴黎，中国的首都是" -> "北京" (one-shot: the bare question reads as a
    // fill-in-the-blank to 0.6B, which answers "____")
    Smoke {
        name: "zh-fact",
        prompt: &[
            104328, 9370, 59975, 100132, 106004, 3837, 105538, 59975, 100132,
        ],
        expect: 68990,
    },
    // "def add(a, b):\n    return" -> " a"
    Smoke {
        name: "code",
        prompt: &[750, 912, 2877, 11, 293, 982, 262, 470],
        expect: 264,
    },
];

/// Smoke test for every converted Qwen3 model present under `$SYDRIX_HOME/models` (ADR-003: each
/// new model / quant file gets this, not an HF golden check). Missing files are skipped.
#[test]
fn real_qwen3_smoke() -> TestResult {
    let home = std::env::var_os("SYDRIX_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".sydrix")))
        .ok_or("no HOME")?;
    let mut failures = Vec::new();
    for file in [
        "qwen3-0.6b/q8_0.sdx",
        "qwen3-0.6b/q4_k_m.sdx",
        "qwen3-4b/q8_0.sdx",
        "qwen3-4b/q4_k_m.sdx",
    ] {
        let sdx = home.join("models").join(file);
        if !sdx.exists() {
            eprintln!("skip: {} not present", sdx.display());
            continue;
        }
        let rt = Runtime::new(&RuntimeOptions::default())?;
        let model = rt.load_model(&sdx, &LoadOptions::default())?;
        for case in QWEN3_SMOKE {
            let mut s = model.session(&SessionOptions {
                max_context: 64,
                ..SessionOptions::default()
            })?;
            s.prefill(case.prompt)?;
            let mut out = Vec::with_capacity(SMOKE_STEPS);
            for _ in 0..SMOKE_STEPS {
                out.push(s.decode(&Sampling::default(), None)?);
            }
            let ok = out.contains(&case.expect);
            eprintln!(
                "{file} {}: {out:?} {}",
                case.name,
                if ok { "ok" } else { "MISSING" }
            );
            if !ok {
                failures.push(format!(
                    "{file} {}: {out:?}, expected {}",
                    case.name, case.expect
                ));
            }
        }
    }
    assert!(failures.is_empty(), "smoke failures: {failures:#?}");
    Ok(())
}
