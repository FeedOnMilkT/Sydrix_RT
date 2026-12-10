//! Rust converter -> C++ engine -> Rust session, end to end:
//! a synthetic Qwen3 Q8_0 GGUF is converted by `sydrix-convert`, loaded through the C ABI and run
//! (prefill, greedy and sampled decode, truncate, context limit, stats).
//! The smoke test on real models (ADR-003) lives in crates/sydrix-server/tests/smoke_models.rs.
use std::path::PathBuf;

use sydrix::{ErrorKind, LoadOptions, Runtime, RuntimeOptions, Sampling, SessionOptions};
use sydrix_convert::testing::{Hub, TinyQwen3};

type TestResult = Result<(), Box<dyn std::error::Error>>;

// Shapes the P1 kernels support: head_dim multiple of 32; Q8_0 needs inner dims % 32.
const TINY: TinyQwen3 = TinyQwen3 {
    vocab: 128,
    hidden: 64,
    layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 32,
    ff: 96,
    context: 64,
};
const VOCAB: usize = TINY.vocab as usize;

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// The synthetic Q8_0 GGUF (plus base repo) converted to `.sdx`.
fn convert_synthetic() -> Result<PathBuf, Box<dyn std::error::Error>> {
    let root = tmp("e2e-hub");
    let _ = std::fs::remove_dir_all(&root);
    let hub = Hub { root: &root };
    let (sha_gguf, sha_base) = ("89abcdef".repeat(5), "01234567".repeat(5));
    hub.write_base_repo("Test/E2e", &sha_base, &TINY.config())?;
    hub.write_gguf_repo(
        "Test/E2e-GGUF",
        &sha_gguf,
        "E2e-Q8_0.gguf",
        &TINY.metadata(7),
        &TINY.tensors(&|_| 8),
    )?;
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
    assert_eq!(u64::from(info.n_layers), TINY.layers);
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
