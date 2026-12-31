//! Rust converter -> C++ engine -> Rust session, end to end. Synthetic tiny Qwen3 models, one per
//! matrix dtype the engine runs (q8_0, f16, q4_k, q6_k) and a Q4_K_M-like mix of q4_k and q6_k,
//! are converted by `sydrix-convert`, loaded through the C ABI and decoded.
//!
//! The load is the cross-language check (ADR-005 A′ ③): the C++ loader validates every tensor's
//! byte count against its own dtype table, so a plane layout that differs between the Rust table
//! (sydrix-format) and the C++ one (engine/src/format/dtype.hpp) fails here.
//! The smoke test on real models (ADR-003) lives in crates/sydrix-server/tests/smoke_models.rs.
use std::path::{Path, PathBuf};

use std::panic::{AssertUnwindSafe, catch_unwind};

use sydrix::{
    DraftStats, ErrorKind, FinishReason, GenerateOptions, LoadOptions, Runtime, RuntimeOptions,
    Sampling, SessionOptions, Verdict,
};
use sydrix_convert::testing::{Hub, TinyQwen3};
use sydrix_format::sdx::{Dtype, read_header};

type BoxError = Box<dyn std::error::Error>;
type TestResult = Result<(), BoxError>;

// GGML type ids (ggml.h) of the matrices the variants use.
const GGML_F16: u32 = 1;
const GGML_Q8_0: u32 = 8;
const GGML_Q4_K: u32 = 12;
const GGML_Q6_K: u32 = 14;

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

/// K-quant super-blocks are 256 wide, so every `in` dimension must be a multiple of 256: hidden,
/// attn_output's Q width and ff. head_dim 96 gives a KV width of 96, whose scale and dm planes are
/// not multiples of 256. The odd vocabulary makes every plane of the embedding unaligned, so a
/// plane-order mismatch changes that tensor's byte count (the mutation check relies on this).
const WIDE: TinyQwen3 = TinyQwen3 {
    vocab: 129,
    hidden: 256,
    layers: 1,
    heads: 8,
    kv_heads: 1,
    head_dim: 96,
    ff: 512,
    context: 64,
};

/// Which GGML type each matrix of a synthetic model gets.
#[derive(Clone, Copy)]
enum Matrices {
    /// Every matrix has this GGML type.
    All(u32),
    /// As llama.cpp makes Q4_K_M: Q6_K for attn_v, ffn_down and the tied embedding, Q4_K elsewhere.
    Q4KM,
}

impl Matrices {
    fn ty(self, name: &str) -> u32 {
        match self {
            Matrices::All(t) => t,
            Matrices::Q4KM
                if ["attn_v", "ffn_down", "token_embd"]
                    .iter()
                    .any(|k| name.contains(k)) =>
            {
                GGML_Q6_K
            }
            Matrices::Q4KM => GGML_Q4_K,
        }
    }
}

/// One synthetic model to convert and run.
struct Variant {
    name: &'static str,
    cfg: TinyQwen3,
    /// `general.file_type`, as llama.cpp writes it for this mix.
    file_type: u32,
    matrices: Matrices,
    /// The matrix dtypes the converted file must use (norms are always f32).
    dtypes: &'static [Dtype],
}

const Q8_0_MODEL: Variant = Variant {
    name: "q8_0",
    cfg: TINY,
    file_type: 7,
    matrices: Matrices::All(GGML_Q8_0),
    dtypes: &[Dtype::Q8_0],
};
const F16_MODEL: Variant = Variant {
    name: "f16",
    cfg: TINY,
    file_type: 1,
    matrices: Matrices::All(GGML_F16),
    dtypes: &[Dtype::F16],
};
const Q4_K_MODEL: Variant = Variant {
    name: "q4_k",
    cfg: WIDE,
    file_type: 14,
    matrices: Matrices::All(GGML_Q4_K),
    dtypes: &[Dtype::Q4K],
};
const Q6_K_MODEL: Variant = Variant {
    name: "q6_k",
    cfg: WIDE,
    file_type: 18,
    matrices: Matrices::All(GGML_Q6_K),
    dtypes: &[Dtype::Q6K],
};
/// Same shape as `Q8_0_MODEL`, with a cache of its own so the generate test can run in parallel.
const GENERATE_MODEL: Variant = Variant {
    name: "generate",
    cfg: TINY,
    file_type: 7,
    matrices: Matrices::All(GGML_Q8_0),
    dtypes: &[Dtype::Q8_0],
};
/// The same, for the release test.
const RELEASE_MODEL: Variant = Variant {
    name: "release",
    cfg: TINY,
    file_type: 7,
    matrices: Matrices::All(GGML_Q8_0),
    dtypes: &[Dtype::Q8_0],
};
const Q4_K_M_MODEL: Variant = Variant {
    name: "q4_k_m",
    cfg: WIDE,
    file_type: 15,
    matrices: Matrices::Q4KM,
    dtypes: &[Dtype::Q4K, Dtype::Q6K],
};

/// `None` where the engine's kernels cannot run, as on the GPU of a virtual machine.
fn runtime() -> Result<Option<Runtime>, BoxError> {
    let mut rt = Runtime::new(&RuntimeOptions::default())?;
    match rt.selftest() {
        Ok(()) => Ok(Some(rt)),
        Err(e) if e.kind == ErrorKind::Unsupported => {
            eprintln!("skip (hardware): {e}");
            Ok(None)
        }
        Err(e) => Err(e.into()),
    }
}

fn tmp(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// Writes `v` as a GGUF repo and a base repo in a fresh hub cache, converts it to `.sdx` and
/// returns the output path. Each variant has its own cache, so tests can run in parallel.
fn convert_variant(v: &Variant) -> Result<PathBuf, BoxError> {
    let root = tmp(&format!("e2e-hub-{}", v.name));
    let _ = std::fs::remove_dir_all(&root);
    let hub = Hub { root: &root };
    let (sha_gguf, sha_base) = ("89abcdef".repeat(5), "01234567".repeat(5));
    let gguf_file = format!("E2e-{}.gguf", v.name);
    hub.write_base_repo("Test/E2e", &sha_base, &v.cfg.config())?;
    hub.write_gguf_repo(
        "Test/E2e-GGUF",
        &sha_gguf,
        &gguf_file,
        &v.cfg.metadata(v.file_type),
        &v.cfg.tensors(&|name| v.matrices.ty(name)),
    )?;
    let resolve = |repo| sydrix_convert::source::resolve(repo, None, &root);
    let out_dir = tmp(&format!("e2e-out-{}", v.name));
    std::fs::create_dir_all(&out_dir)?;
    let out_path = out_dir.join("model.sdx");
    sydrix_convert::convert(&sydrix_convert::ConvertOptions {
        snapshot: resolve("Test/E2e-GGUF")?,
        gguf_file,
        tokenizer_from: Some(resolve("Test/E2e")?),
        model_id: format!("e2e-{}", v.name),
        out_path: out_path.clone(),
        max_layers: None,
    })?;
    Ok(out_path)
}

/// The header's tensor dtypes, parsed with the Rust table: every expected matrix dtype occurs,
/// and no other matrix dtype does (f32 is for the norms).
fn check_dtypes(sdx: &Path, expected: &[Dtype]) -> TestResult {
    let seen = read_header(sdx)?
        .tensors()
        .iter()
        .map(|t| Dtype::from_name(&t.dtype).ok_or_else(|| format!("unknown dtype '{}'", t.dtype)))
        .collect::<Result<Vec<Dtype>, String>>()?;
    for d in expected {
        assert!(
            seen.contains(d),
            "no {} tensor in {}",
            d.as_str(),
            sdx.display()
        );
    }
    for d in &seen {
        assert!(
            *d == Dtype::F32 || expected.contains(d),
            "unexpected {} tensor in {}",
            d.as_str(),
            sdx.display()
        );
    }
    Ok(())
}

/// Converts, loads through the C ABI and runs a prompt plus a few greedy decode steps.
fn run_variant(v: &Variant) -> TestResult {
    let sdx = convert_variant(v)?;
    check_dtypes(&sdx, v.dtypes)?;
    let vocab = v.cfg.vocab as usize;
    let Some(rt) = runtime()? else {
        return Ok(());
    };
    let model = rt.load_model(
        &sdx,
        &LoadOptions {
            verify_checksums: true,
            ..LoadOptions::default()
        },
    )?;
    let info = model.info()?;
    assert_eq!(info.model_id, format!("e2e-{}", v.name));
    assert_eq!(info.vocab_size as usize, vocab);
    assert_eq!(u64::from(info.n_layers), v.cfg.layers);

    let mut s = model.session(&SessionOptions {
        max_context: 32,
        ..SessionOptions::default()
    })?;
    let prompt: Vec<i32> = (0..10).map(|i| (i * 13 + 5) % vocab as i32).collect();
    s.prefill(&prompt)?;
    for _ in 0..4 {
        let t = s.decode(&Sampling::default(), None)?;
        assert!(
            (0..vocab as i32).contains(&t),
            "token {t} outside the vocabulary"
        );
    }
    assert_eq!(s.n_tokens(), prompt.len() + 4);
    Ok(())
}

#[test]
fn q8_0_model_runs_through_the_engine() -> TestResult {
    let sdx = convert_variant(&Q8_0_MODEL)?;
    check_dtypes(&sdx, Q8_0_MODEL.dtypes)?;
    let Some(rt) = runtime()? else {
        return Ok(());
    };
    let model = rt.load_model(
        &sdx,
        &LoadOptions {
            verify_checksums: true,
            ..LoadOptions::default()
        },
    )?;
    let info = model.info()?;
    assert_eq!(info.model_id, "e2e-q8_0");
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
    assert_eq!(s.truncate(prompt.len())?, prompt.len());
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
    assert_eq!(s.truncate(n)?, n);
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
fn f16_model_runs_through_the_engine() -> TestResult {
    run_variant(&F16_MODEL)
}

#[test]
fn q4_k_model_runs_through_the_engine() -> TestResult {
    run_variant(&Q4_K_MODEL)
}

#[test]
fn q6_k_model_runs_through_the_engine() -> TestResult {
    run_variant(&Q6_K_MODEL)
}

#[test]
fn q4_k_m_mixed_model_runs_through_the_engine() -> TestResult {
    run_variant(&Q4_K_M_MODEL)
}

/// `Session::generate` through the C ABI against repeated `decode`: tokens, finish reasons, stop
/// tokens, the callback (stop and panic), the context limit and the state left behind.
#[test]
fn generate_matches_decode_through_the_engine() -> TestResult {
    let sdx = convert_variant(&GENERATE_MODEL)?;
    let Some(rt) = runtime()? else {
        return Ok(());
    };
    let model = rt.load_model(&sdx, &LoadOptions::default())?;
    let options = SessionOptions {
        max_context: 40,
        ..SessionOptions::default()
    };
    let prompt: Vec<i32> = (0..10).map(|i| (i * 13 + 5) % VOCAB as i32).collect();
    let greedy = Sampling::default();
    let fresh = || -> Result<_, BoxError> {
        let mut s = model.session(&options)?;
        s.prefill(&prompt)?;
        Ok(s)
    };
    let decode_n = |s: &mut sydrix::Session<'_>, sampling: &Sampling, n: usize| {
        (0..n)
            .map(|_| s.decode(sampling, None))
            .collect::<Result<Vec<i32>, _>>()
    };
    let collect = |s: &mut sydrix::Session<'_>, opts: &GenerateOptions<'_>| {
        let mut tokens = Vec::new();
        let generated = s.generate(opts, |t| {
            tokens.push(t);
            Verdict::GoOn
        })?;
        Ok::<_, sydrix::Error>((tokens, generated))
    };

    // Greedy: eight tokens, as eight decode calls.
    let mut a = fresh()?;
    let mut b = fresh()?;
    let (tokens, generated) = collect(
        &mut a,
        &GenerateOptions {
            max_tokens: 8,
            ..GenerateOptions::default()
        },
    )?;
    let want = decode_n(&mut b, &greedy, 8)?;
    assert_eq!(tokens, want);
    assert_eq!(generated.tokens, 8);
    assert_eq!(generated.finish, FinishReason::MaxTokens);
    assert_eq!(a.n_tokens(), prompt.len() + 8);
    // The state afterwards continues like the decode-built one.
    assert_eq!(decode_n(&mut a, &greedy, 3)?, decode_n(&mut b, &greedy, 3)?);

    // Stop token: accepted, in the history, passed to the callback, and it ends generation.
    let p = (1..want.len())
        .find(|&i| !want[..i].contains(&want[i]))
        .ok_or("greedy continuation repeats one token")?;
    let mut a = fresh()?;
    let stop = [want[p]];
    let (tokens, generated) = collect(
        &mut a,
        &GenerateOptions {
            max_tokens: 8,
            stop_tokens: &stop,
            ..GenerateOptions::default()
        },
    )?;
    assert_eq!(tokens, want[..=p]);
    assert_eq!(generated.tokens as usize, p + 1);
    assert_eq!(generated.finish, FinishReason::StopToken);
    assert_eq!(a.n_tokens(), prompt.len() + p + 1);

    // The callback stops generation.
    let mut a = fresh()?;
    let mut seen = Vec::new();
    let generated = a.generate(&GenerateOptions::default(), |t| {
        seen.push(t);
        if seen.len() == 2 {
            Verdict::Stop
        } else {
            Verdict::GoOn
        }
    })?;
    assert_eq!(seen, want[..2]);
    assert_eq!(generated.tokens, 2);
    assert_eq!(generated.finish, FinishReason::Callback);

    // A refused token was never drawn: under a mask that rules it out another one comes instead.
    let mut a = fresh()?;
    let mut seen = Vec::new();
    let generated = a.generate(&GenerateOptions::default(), |t| {
        if seen.len() == 2 {
            return Verdict::Refuse;
        }
        seen.push(t);
        Verdict::GoOn
    })?;
    assert_eq!(seen, want[..2]);
    assert_eq!(
        (generated.tokens, generated.finish),
        (2, FinishReason::Refused)
    );
    assert_eq!(a.n_tokens(), prompt.len() + 2);
    let mut mask = vec![u32::MAX; (model.info()?.vocab_size as usize).div_ceil(32)];
    mask[want[2] as usize / 32] &= !(1 << (want[2] % 32));
    let (tokens, generated) = collect(
        &mut a,
        &GenerateOptions {
            max_tokens: 4,
            first_mask: Some(&mask),
            ..GenerateOptions::default()
        },
    )?;
    assert_eq!(generated.tokens, 4);
    assert_ne!(tokens[0], want[2]);
    let mut b = fresh()?;
    decode_n(&mut b, &greedy, 2)?;
    assert_eq!(tokens[0], b.decode(&greedy, Some(&mask))?);
    assert_eq!(tokens[1..], decode_n(&mut b, &greedy, 3)?);

    // A panic in the callback must not unwind through C: generation stops after that token, the
    // panic resumes in the caller, and the session is intact.
    let mut a = fresh()?;
    let caught = catch_unwind(AssertUnwindSafe(|| {
        a.generate(&GenerateOptions::default(), |_| panic!("callback panic"))
    }));
    assert!(caught.is_err());
    assert_eq!(a.n_tokens(), prompt.len() + 1);
    assert_eq!(decode_n(&mut a, &greedy, 2)?, want[1..3]);

    // max_tokens 0 does nothing; a full context is a finish reason, not an error.
    let mut a = fresh()?;
    let (tokens, generated) = collect(
        &mut a,
        &GenerateOptions {
            max_tokens: 0,
            ..GenerateOptions::default()
        },
    )?;
    assert!(tokens.is_empty());
    assert_eq!(generated.finish, FinishReason::MaxTokens);
    let (tokens, generated) = collect(&mut a, &GenerateOptions::default())?;
    assert_eq!(tokens.len(), 30);
    assert_eq!(generated.finish, FinishReason::ContextFull);
    assert_eq!(a.n_tokens(), 40);
    let (tokens, generated) = collect(&mut a, &GenerateOptions::default())?;
    assert!(tokens.is_empty());
    assert_eq!(generated.finish, FinishReason::ContextFull);

    // Sampling: seeded temperature + top_k runs on the GPU, no top_k on the CPU; both are
    // reproducible and equal to decode with the same seed.
    for (top_k, penalty) in [(30, 1.0), (0, 1.0), (30, 1.3)] {
        let hot = Sampling {
            temperature: 1.2,
            top_p: 0.95,
            top_k,
            repetition_penalty: penalty,
            seed: 42,
            ..Sampling::default()
        };
        let mut a = fresh()?;
        let mut b = fresh()?;
        let (tokens, _) = collect(
            &mut a,
            &GenerateOptions {
                sampling: hot,
                max_tokens: 12,
                ..GenerateOptions::default()
            },
        )?;
        assert_eq!(tokens, decode_n(&mut b, &hot, 12)?, "top_k {top_k}");
    }

    // Drafts change nothing but the number of passes: what a tiny model writes repeats itself.
    let mut b = fresh()?;
    let (want, _) = collect(&mut b, &GenerateOptions::default())?;
    assert_eq!(b.drafts()?, DraftStats::default());
    let mut a = model.session(&SessionOptions {
        drafts: true,
        ..options.clone()
    })?;
    a.prefill(&prompt)?;
    let (tokens, generated) = collect(&mut a, &GenerateOptions::default())?;
    assert_eq!(tokens, want);
    assert_eq!(generated.finish, FinishReason::ContextFull);
    let drafts = a.drafts()?;
    assert!(
        drafts.right > 0 && drafts.right <= drafts.tried,
        "{drafts:?}"
    );
    assert!(drafts.passes < tokens.len() as u64, "{drafts:?}");

    // Invalid sampling parameters are an error and leave the session alone.
    let mut a = fresh()?;
    let bad = GenerateOptions {
        sampling: Sampling {
            top_p: 0.0,
            ..Sampling::default()
        },
        ..GenerateOptions::default()
    };
    let err = a
        .generate(&bad, |_| Verdict::GoOn)
        .err()
        .ok_or("expected InvalidArgument")?;
    assert_eq!(err.kind, ErrorKind::InvalidArgument);
    assert_eq!(a.n_tokens(), prompt.len());

    let stats = rt.stats(false)?;
    assert!(stats.decode_tokens >= 8 + 2 + 30);
    Ok(())
}

/// `Session::release` and the memory numbers through the C ABI: the estimate is what the ledger
/// holds, the parts of the stats add up, a release gives the state back and keeps the model, and a
/// new session goes on.
#[test]
fn release_gives_the_state_back_and_the_estimate_is_what_is_held() -> TestResult {
    let sdx = convert_variant(&RELEASE_MODEL)?;
    let Some(rt) = runtime()? else {
        return Ok(());
    };
    let load = LoadOptions::default();
    let options = SessionOptions {
        max_context: 40,
        ..SessionOptions::default()
    };
    let plan = rt.estimate_memory(&sdx, &load, &options)?;
    assert_eq!(
        plan.total_bytes,
        plan.weight_bytes + plan.state_bytes + plan.activations_bytes + plan.neural_engine_bytes
    );
    let parts = |s: &sydrix::Stats| {
        s.weights_bytes + s.state_bytes + s.activations_bytes + s.neural_engine_bytes
    };

    let model = rt.load_model(&sdx, &load)?;
    let mut session = model.session(&options)?;
    let prompt: Vec<i32> = (0..10).map(|i| (i * 13 + 5) % VOCAB as i32).collect();
    session.prefill(&prompt)?;
    let held = rt.stats(false)?;
    assert_eq!(held.weights_bytes, plan.weight_bytes);
    assert_eq!(held.state_bytes, plan.state_bytes);
    assert_eq!(held.activations_bytes, plan.activations_bytes);
    assert_eq!(held.neural_engine_bytes, plan.neural_engine_bytes);
    assert_eq!(held.resident_bytes, plan.total_bytes);
    assert_eq!(parts(&held), held.resident_bytes);

    session.release()?;
    let released = rt.stats(false)?;
    assert_eq!(released.state_bytes, 0);
    assert_eq!(released.activations_bytes, 0);
    assert_eq!(released.neural_engine_bytes, 0);
    assert_eq!(released.weights_bytes, held.weights_bytes);
    assert_eq!(parts(&released), released.resident_bytes);
    assert_eq!(session.n_tokens(), 0);
    // A second call does nothing.
    session.release()?;
    assert_eq!(rt.stats(false)?.resident_bytes, released.resident_bytes);
    // What needs the state says why it is gone.
    let err = session
        .prefill(&prompt)
        .err()
        .ok_or("expected MemoryPressure")?;
    assert_eq!(err.kind, ErrorKind::MemoryPressure);
    let err = session
        .decode(&Sampling::default(), None)
        .err()
        .ok_or("expected MemoryPressure")?;
    assert_eq!(err.kind, ErrorKind::MemoryPressure);

    // The model stays loaded: a new session takes up the same memory and decodes.
    drop(session);
    let mut next = model.session(&options)?;
    next.prefill(&prompt)?;
    next.decode(&Sampling::default(), None)?;
    let again = rt.stats(false)?;
    assert_eq!(again.state_bytes, held.state_bytes);
    assert_eq!(again.activations_bytes, held.activations_bytes);
    assert_eq!(parts(&again), again.resident_bytes);
    Ok(())
}
