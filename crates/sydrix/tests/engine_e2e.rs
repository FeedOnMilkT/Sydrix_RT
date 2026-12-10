//! Rust converter -> C++ engine -> Rust session, end to end:
//! a synthetic Qwen3 safetensors checkpoint is converted by `sydrix-convert`, loaded through the
//! C ABI and run (prefill, greedy and sampled decode, truncate, context limit, stats).
//! The real Qwen3-0.6B check runs only when `$SYDRIX_HOME/models/qwen3-0.6b/f16.sdx` exists.
use std::path::{Path, PathBuf};

use half::bf16;
use safetensors::{Dtype, tensor::TensorView};
use serde_json::json;
use sydrix::{ErrorKind, LoadOptions, Runtime, RuntimeOptions, Sampling, SessionOptions};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const SHA: &str = "89abcdef0123456789abcdef0123456789abcdef";
// Shapes the P1 kernels support: head_dim multiple of 32.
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

fn write_checkpoint(root: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let dir = root.join("models--Test--E2e").join("snapshots").join(SHA);
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(&dir)?;
    let config = json!({
        "model_type": "qwen3", "vocab_size": VOCAB, "hidden_size": H,
        "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM, "intermediate_size": FF,
        "rms_norm_eps": 1e-6, "rope_theta": 1_000_000, "max_position_embeddings": 64,
        "tie_word_embeddings": true, "attention_bias": false, "rope_scaling": null,
        "hidden_act": "silu", "torch_dtype": "bfloat16"
    });
    std::fs::write(dir.join("config.json"), config.to_string())?;
    std::fs::write(dir.join("tokenizer.json"), "{}")?;

    let mut tensors: Vec<(String, Vec<usize>, f32, f32)> =
        vec![("model.embed_tokens.weight".into(), vec![VOCAB, H], 1.0, 0.0)];
    for i in 0..LAYERS {
        let p = |s: &str| format!("model.layers.{i}.{s}");
        tensors.extend([
            (p("input_layernorm.weight"), vec![H], 0.2, 1.0),
            (
                p("self_attn.q_proj.weight"),
                vec![HEADS * HEAD_DIM, H],
                0.25,
                0.0,
            ),
            (
                p("self_attn.k_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, H],
                0.25,
                0.0,
            ),
            (
                p("self_attn.v_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, H],
                0.25,
                0.0,
            ),
            (
                p("self_attn.o_proj.weight"),
                vec![H, HEADS * HEAD_DIM],
                0.15,
                0.0,
            ),
            (p("self_attn.q_norm.weight"), vec![HEAD_DIM], 0.2, 1.0),
            (p("self_attn.k_norm.weight"), vec![HEAD_DIM], 0.2, 1.0),
            (p("post_attention_layernorm.weight"), vec![H], 0.2, 1.0),
            (p("mlp.gate_proj.weight"), vec![FF, H], 0.25, 0.0),
            (p("mlp.up_proj.weight"), vec![FF, H], 0.25, 0.0),
            (p("mlp.down_proj.weight"), vec![H, FF], 0.15, 0.0),
        ]);
    }
    tensors.push(("model.norm.weight".into(), vec![H], 0.2, 1.0));

    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .enumerate()
        .map(|(k, (_, shape, scale, center))| {
            values(shape.iter().product(), k as u64 + 1, *scale, *center)
                .iter()
                .flat_map(|&x| bf16::from_f32(x).to_bits().to_le_bytes())
                .collect()
        })
        .collect();
    let views = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, shape, _, _), b)| {
            Ok((
                name.clone(),
                TensorView::new(Dtype::BF16, shape.clone(), b)?,
            ))
        })
        .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors"))?;
    Ok(())
}

fn convert_synthetic() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let root = tmp("e2e-hub");
    write_checkpoint(&root)?;
    let snapshot = sydrix_convert::source::resolve("Test/E2e", None, &root)?;
    let out_path = tmp("e2e-out").join("f16.sdx");
    std::fs::create_dir_all(tmp("e2e-out"))?;
    sydrix_convert::convert(&sydrix_convert::ConvertOptions {
        snapshot,
        model_id: "e2e-tiny".into(),
        quant: sydrix_convert::Quant::F16,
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

#[test]
fn real_qwen3_answers_paris() -> TestResult {
    let home = std::env::var_os("SYDRIX_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".sydrix")))
        .ok_or("no HOME")?;
    let sdx = home.join("models/qwen3-0.6b/f16.sdx");
    if !sdx.exists() {
        eprintln!("skip: {} not present", sdx.display());
        return Ok(());
    }
    let rt = Runtime::new(&RuntimeOptions::default())?;
    let model = rt.load_model(&sdx, &LoadOptions::default())?;
    let mut s = model.session(&SessionOptions {
        max_context: 256,
        ..SessionOptions::default()
    })?;
    // "The capital of France is" (golden case prefill-en) -> " Paris" (12095).
    s.prefill(&[785, 6722, 315, 9625, 374])?;
    assert_eq!(s.decode(&Sampling::default(), None)?, 12095);
    Ok(())
}
