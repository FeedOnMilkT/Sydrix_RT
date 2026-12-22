//! `sydrix bench`: prefill (pp) and decode (tg) throughput of one model, in the shape of
//! llama-bench so the two can be lined up by tools/bench/run_bench.py (development-conventions.md
//! §6-7). One runtime, one model and one session sized for the largest test; every test starts
//! from `truncate(0)`, so the timings never include another test's KV cache.
//!
//! The tg tests time one `Session::generate` call (greedy, no stop tokens), not `n` calls of
//! `decode`: that is what a server runs, so the measurement includes GPU sampling and the
//! two-deep pipeline (ADR-008 ⑤) rather than one synchronous step per token.

use std::ops::ControlFlow;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, bail, ensure};
use serde_json::{Value, json};
use sydrix::{
    FinishReason, GenerateOptions, KvDtype, LoadOptions, Sampling, Session, SessionOptions,
};
use sydrix_format::sdx::{self, Header};
use sydrix_server::card;

/// Fixed seed of the synthetic prompt tokens: every run prefills the same ids.
const TOKEN_SEED: u64 = 0x5359_4458_4241_5443;
/// Synthetic ids avoid the first and last `SPECIAL_MARGIN` ids of the vocabulary, where
/// special, control and byte-fallback tokens live.
const SPECIAL_MARGIN: u32 = 1000;
/// Decimal gigabyte, the unit of the bandwidth column.
const GB: f64 = 1e9;

#[derive(clap::Args)]
pub struct BenchArgs {
    /// Model id (looked up in $SYDRIX_HOME/models/<id>/) or a .sdx path.
    pub model: String,
    /// Quant file under the model directory (default: the model card's default_quant).
    #[arg(long)]
    pub quant: Option<String>,
    /// Prompt lengths of the pp tests (prefill throughput).
    #[arg(
        short = 'p',
        long = "prompt",
        value_delimiter = ',',
        default_values_t = [128, 256, 512, 1024, 2048]
    )]
    pub prompts: Vec<u32>,
    /// Generated tokens of each tg test (decode throughput).
    #[arg(short = 'n', long = "gen", value_delimiter = ',', default_values_t = [128])]
    pub gens: Vec<u32>,
    /// Context depths of the tg tests: decode after this many prefilled tokens.
    #[arg(
        short = 'd',
        long = "depth",
        value_delimiter = ',',
        default_values_t = [0, 1024, 4096]
    )]
    pub depths: Vec<u32>,
    /// Timed repetitions per test.
    #[arg(short = 'r', long = "reps", default_value_t = 5)]
    pub reps: u32,
    /// Untimed repetitions per test before the timed ones.
    #[arg(long, default_value_t = 1)]
    pub warmup: u32,
    /// Write the full result as JSON here (the markdown table is always printed).
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Bytes one decode step reads, split into the part that does not depend on the context and the
/// part that grows with it. Built from the `.sdx` header alone (sdx-format.md §2.3,
/// arch-descriptor.md §3, §5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeBytes {
    /// Every tensor a decode step reads. The token embedding counts one row when it is not
    /// also the output head (`tie_embeddings: false`): a decode step only gathers one row of it.
    pub weight_bytes: u64,
    /// K and V of one cached position, summed over all layers, at f16 (2 bytes per element).
    pub kv_bytes_per_position: u64,
}

impl DecodeBytes {
    /// Bytes read by one decode token when the context holds `avg_ctx` positions on average.
    pub fn per_token(&self, avg_ctx: f64) -> f64 {
        self.weight_bytes as f64 + self.kv_bytes_per_position as f64 * avg_ctx
    }
}

/// Computes [`DecodeBytes`] from a `.sdx` header.
///
/// This is the single place the bandwidth model lives. It is exact for dense models whose
/// layers are `gqa` mixers with dense FFNs (Qwen3 in P1). It is NOT correct for MoE models
/// (P5): a decode step reads only the routed experts (top_k + shared) of each MoE layer, so
/// the expert tensors must be counted per active expert, not as a whole. Recurrent mixers
/// (`mamba2`, `kda`, `gated_mla`, P6) read a fixed state rather than per-position KV; they add
/// no KV bytes here, and their state reads are not counted either.
pub fn decode_bytes(header: &Header) -> anyhow::Result<DecodeBytes> {
    let arch = &header.json["arch"];
    let tie = arch["tie_embeddings"]
        .as_bool()
        .context("arch.tie_embeddings is missing")?;

    let mut weight_bytes = 0_u64;
    for t in header.tensors() {
        if t.name == "tok_embd" && !tie {
            let rows = t.shape.first().copied().unwrap_or(0);
            ensure!(rows > 0, "tok_embd has no rows");
            // Padding of the planes is spread over the rows; this is at most a few bytes per row.
            weight_bytes += t.bytes.div_ceil(rows);
        } else {
            weight_bytes += t.bytes;
        }
    }

    let mut kv_elements_per_position = 0_u64;
    let layers = expand_layers(arch)?;
    for layer in &layers {
        let mixer = &layer["mixer"];
        if matches!(mixer["kind"].as_str(), Some("gqa" | "swa")) {
            let n_kv = mixer["n_kv_heads"]
                .as_u64()
                .context("gqa mixer without n_kv_heads")?;
            let head_dim = mixer["head_dim"]
                .as_u64()
                .context("gqa mixer without head_dim")?;
            kv_elements_per_position += n_kv * head_dim;
        }
    }
    // K and V (factor 2), f16 elements (2 bytes).
    let kv_bytes_per_position = 2 * 2 * kv_elements_per_position;

    Ok(DecodeBytes {
        weight_bytes,
        kv_bytes_per_position,
    })
}

/// The layer list of the ArchDescriptor, expanded (arch-descriptor.md §3.1).
fn expand_layers(arch: &Value) -> anyhow::Result<Vec<&Value>> {
    let n_layers = arch["n_layers"]
        .as_u64()
        .context("arch.n_layers is missing")? as usize;
    let layers: Vec<&Value> = match &arch["layers"] {
        Value::Array(list) => list.iter().collect(),
        Value::Object(pattern) => {
            let period = pattern["pattern"]
                .as_array()
                .context("layers.pattern is missing")?;
            let repeat = pattern["repeat"]
                .as_u64()
                .context("layers.repeat is missing")?;
            (0..repeat).flat_map(|_| period.iter()).collect()
        }
        _ => bail!("arch.layers must be an array or a pattern object"),
    };
    ensure!(
        layers.len() == n_layers,
        "layers expand to {} entries, arch.n_layers is {n_layers}",
        layers.len()
    );
    Ok(layers)
}

/// One timed test: per-repetition throughput and the GPU busy fraction of its window.
struct TestResult {
    name: String,
    n_prompt: u32,
    n_gen: u32,
    depth: u32,
    tok_s: Vec<f64>,
    /// Only tg tests: bytes read per token and the per-repetition bandwidth, in GB/s.
    bytes_per_token: Option<f64>,
    gb_s: Vec<f64>,
    gpu_busy_fraction: f64,
    max_cb_gpu_us: u64,
    command_buffer_count: u64,
    cb_gap_seconds: f64,
}

/// Mean and sample standard deviation (n - 1); the deviation is 0 for a single sample.
fn mean_stddev(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// `count` deterministic synthetic prompt ids (splitmix64 stream, fixed seed).
fn synthetic_tokens(count: usize, vocab: u32) -> Vec<i32> {
    let span = u64::from(vocab - 2 * SPECIAL_MARGIN);
    let mut state = TOKEN_SEED;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (u64::from(SPECIAL_MARGIN) + z % span) as i32
        })
        .collect()
}

/// Times `f` once, in seconds.
fn timed(f: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<f64> {
    let started = Instant::now();
    f()?;
    Ok(started.elapsed().as_secs_f64())
}

/// pp<p>: prefill `tokens` from an empty session, `warmup` + `reps` times.
fn bench_prefill(
    rt: &sydrix::Runtime,
    session: &mut Session<'_>,
    tokens: &[i32],
    args: &BenchArgs,
) -> anyhow::Result<TestResult> {
    let p = tokens.len() as u32;
    for _ in 0..args.warmup {
        session.truncate(0)?;
        session.prefill(tokens)?;
    }
    rt.stats(true)?;
    let mut tok_s = Vec::with_capacity(args.reps as usize);
    for _ in 0..args.reps {
        session.truncate(0)?;
        let secs = timed(|| Ok(session.prefill(tokens)?))?;
        tok_s.push(f64::from(p) / secs);
    }
    let st = rt.stats(false)?;
    Ok(TestResult {
        name: format!("pp{p}"),
        n_prompt: p,
        n_gen: 0,
        depth: 0,
        tok_s,
        bytes_per_token: None,
        gb_s: Vec::new(),
        gpu_busy_fraction: st.gpu_busy_fraction,
        max_cb_gpu_us: st.max_cb_gpu_us,
        command_buffer_count: st.command_buffer_count,
        cb_gap_seconds: st.cb_gap_seconds,
    })
}

/// tg<n>@d<d>: prefill `prefix` (untimed), then time one greedy `generate` of `n` tokens. `bytes`
/// turns the token rate into the bandwidth column at the average context `d + n / 2`.
fn bench_decode(
    rt: &sydrix::Runtime,
    session: &mut Session<'_>,
    prefix: &[i32],
    n: u32,
    depth: u32,
    bytes: &DecodeBytes,
    args: &BenchArgs,
) -> anyhow::Result<TestResult> {
    let options = GenerateOptions {
        sampling: Sampling::default(),
        max_tokens: n,
        stop_tokens: &[],
    };
    let run = |session: &mut Session<'_>| -> anyhow::Result<f64> {
        session.truncate(0)?;
        session.prefill(prefix)?;
        timed(|| {
            let generated = session.generate(&options, |_| ControlFlow::Continue(()))?;
            ensure!(
                generated.tokens == n && generated.finish == FinishReason::MaxTokens,
                "generate stopped after {} of {n} tokens ({:?})",
                generated.tokens,
                generated.finish
            );
            Ok(())
        })
    };
    for _ in 0..args.warmup {
        run(session)?;
    }
    rt.stats(true)?;
    let mut tok_s = Vec::with_capacity(args.reps as usize);
    for _ in 0..args.reps {
        let secs = run(session)?;
        tok_s.push(f64::from(n) / secs);
    }
    let st = rt.stats(false)?;

    let avg_ctx = f64::from(depth) + f64::from(n) / 2.0;
    let per_token = bytes.per_token(avg_ctx);
    let gb_s = tok_s.iter().map(|t| per_token * t / GB).collect();
    Ok(TestResult {
        name: format!("tg{n}@d{depth}"),
        n_prompt: 0,
        n_gen: n,
        depth,
        tok_s,
        bytes_per_token: Some(per_token),
        gb_s,
        gpu_busy_fraction: st.gpu_busy_fraction,
        max_cb_gpu_us: st.max_cb_gpu_us,
        command_buffer_count: st.command_buffer_count,
        cb_gap_seconds: st.cb_gap_seconds,
    })
}

/// Current UTC time as RFC 3339, e.g. `2026-12-10T16:00:00Z`.
fn utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil date from a day count since 1970-01-01 (H. Hinnant's days_from_civil inverse).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

fn result_json(t: &TestResult) -> Value {
    let (mean, sd) = mean_stddev(&t.tok_s);
    let bandwidth = match t.bytes_per_token {
        Some(bytes) => {
            let (gb_mean, gb_sd) = mean_stddev(&t.gb_s);
            json!({
                "bytes_per_token": bytes,
                "mean": gb_mean,
                "stddev": gb_sd,
                "samples": t.gb_s,
            })
        }
        None => Value::Null,
    };
    json!({
        "name": t.name,
        "n_prompt": t.n_prompt,
        "n_gen": t.n_gen,
        "depth": t.depth,
        "tokens_per_second": {"mean": mean, "stddev": sd, "samples": t.tok_s},
        "bandwidth_gb_s": bandwidth,
        "gpu_busy_fraction": t.gpu_busy_fraction,
        "max_cb_gpu_us": t.max_cb_gpu_us,
        "command_buffer_count": t.command_buffer_count,
        "cb_gap_seconds": t.cb_gap_seconds,
    })
}

pub fn run(args: &BenchArgs, options: &sydrix::RuntimeOptions) -> anyhow::Result<()> {
    ensure!(args.reps >= 1, "--reps must be at least 1");
    ensure!(
        !args.prompts.is_empty() || !args.gens.is_empty(),
        "nothing to run: give --prompt and/or --gen"
    );
    ensure!(
        args.prompts.iter().all(|&p| p >= 1) && args.gens.iter().all(|&n| n >= 1),
        "prompt and generation lengths must be at least 1"
    );

    let resolved = card::resolve(&args.model, args.quant.as_deref())?;
    let sdx_path = resolved.sdx.clone();
    let header =
        sdx::read_header(&sdx_path).with_context(|| format!("reading {}", sdx_path.display()))?;
    let bytes = decode_bytes(&header)?;
    let file_bytes = std::fs::metadata(&sdx_path)?.len();
    let model_id = header.model_id().unwrap_or_default().to_string();
    let quant = sdx_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();

    let rt = sydrix::Runtime::new(options).context("creating runtime")?;
    let device = rt.device_info()?;
    let model = rt
        .load_model(&sdx_path, &LoadOptions::default())
        .with_context(|| format!("loading {}", sdx_path.display()))?;
    let info = model.info()?;
    ensure!(
        info.vocab_size > 2 * SPECIAL_MARGIN,
        "vocabulary of {} tokens is too small for synthetic prompts",
        info.vocab_size
    );

    // Decode needs the logits of a prefilled token, so a depth of 0 prefills one token.
    let prefix_len = |d: u32| d.max(1);
    let max_prompt = args.prompts.iter().copied().max().unwrap_or(0);
    let max_tg = args
        .gens
        .iter()
        .flat_map(|&n| args.depths.iter().map(move |&d| prefix_len(d) + n))
        .max()
        .unwrap_or(0);
    let max_context = max_prompt.max(max_tg);
    ensure!(
        max_context <= info.context_length,
        "the largest test needs {max_context} tokens of context, the model has {}",
        info.context_length
    );

    let mut session = model.session(&SessionOptions {
        max_context,
        kv_dtype: KvDtype::F16,
        ..Default::default()
    })?;

    let mut results = Vec::new();
    for &p in &args.prompts {
        let tokens = synthetic_tokens(p as usize, info.vocab_size);
        let result = bench_prefill(&rt, &mut session, &tokens, args)?;
        report_progress(&result);
        results.push(result);
    }
    for &n in &args.gens {
        for &d in &args.depths {
            let prefix = synthetic_tokens(prefix_len(d) as usize, info.vocab_size);
            let result = bench_decode(&rt, &mut session, &prefix, n, d, &bytes, args)?;
            report_progress(&result);
            results.push(result);
        }
    }

    print_table(&model_id, &quant, &results);

    if let Some(out) = &args.out {
        let profile = match options.profile {
            sydrix::Profile::Dedicated => "dedicated",
            sydrix::Profile::Companion => "companion",
        };
        let doc = json!({
            "tool": "sydrix bench",
            "timestamp": utc_timestamp(),
            "engine": sydrix::engine_version(),
            "model_id": model_id,
            "quant": quant,
            "sdx_path": sdx_path,
            // Where the weights came from (sdx-format.md §2.2): the comparison runner finds the
            // same GGUF in the Hugging Face cache for llama-bench.
            "source": header.json["source"].clone(),
            "file_bytes": file_bytes,
            "profile": profile,
            "kv_dtype": "f16",
            "arch": {
                "n_layers": info.n_layers,
                "vocab_size": info.vocab_size,
                "context_length": info.context_length,
            },
            "bytes_model": {
                "weight_bytes": bytes.weight_bytes,
                "kv_bytes_per_position": bytes.kv_bytes_per_position,
            },
            "device": {
                "gpu_name": device.gpu_name,
                "unified_memory_bytes": device.unified_memory_bytes,
                "gpu_recommended_working_set_bytes": device.gpu_recommended_working_set_bytes,
                "cpu_performance_cores": device.cpu_performance_cores,
                "cpu_efficiency_cores": device.cpu_efficiency_cores,
                "ane_cores": device.ane_cores,
            },
            "settings": {
                "prompts": args.prompts,
                "gens": args.gens,
                "depths": args.depths,
                "reps": args.reps,
                "warmup": args.warmup,
                "token_seed": TOKEN_SEED,
                "max_context": max_context,
            },
            "tests": results.iter().map(result_json).collect::<Vec<_>>(),
        });
        if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(out, serde_json::to_string_pretty(&doc)?)
            .with_context(|| format!("writing {}", out.display()))?;
        eprintln!("wrote    {}", out.display());
    }
    Ok(())
}

fn report_progress(t: &TestResult) {
    let (mean, sd) = mean_stddev(&t.tok_s);
    eprintln!("{:<16} {mean:9.2} ± {sd:.2} tok/s", t.name);
}

/// llama-bench-style markdown table: one row per test.
fn print_table(model_id: &str, quant: &str, results: &[TestResult]) {
    println!("| model | quant | test | t/s | GB/s | GPU busy |");
    println!("| --- | --- | --- | ---: | ---: | ---: |");
    for t in results {
        let (mean, sd) = mean_stddev(&t.tok_s);
        let bandwidth = match t.bytes_per_token {
            Some(_) => {
                let (gb, gb_sd) = mean_stddev(&t.gb_s);
                format!("{gb:.1} ± {gb_sd:.1}")
            }
            None => "-".into(),
        };
        println!(
            "| {model_id} | {quant} | {} | {mean:.2} ± {sd:.2} | {bandwidth} | {:.1}% |",
            t.name,
            t.gpu_busy_fraction * 100.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of a tiny GQA model, tied or untied embeddings.
    fn header(tie: bool) -> Header {
        let json = json!({
            "model_id": "tiny",
            "arch": {
                "n_layers": 2,
                "tie_embeddings": tie,
                "layers": {
                    "pattern": [{"mixer": {"kind": "gqa", "n_heads": 4, "n_kv_heads": 2, "head_dim": 8},
                                 "ffn": {"kind": "dense_swiglu", "intermediate": 16}}],
                    "repeat": 2
                }
            },
            "tensors": [
                {"name": "tok_embd", "dtype": "q8_0", "shape": [100, 32], "layout": "row_major",
                 "offset": 0, "bytes": 3400},
                {"name": "layers.0.attn.qkv", "dtype": "f16", "shape": [4, 4], "layout": "row_major",
                 "offset": 4096, "bytes": 32},
                {"name": "layers.1.attn.qkv", "dtype": "f16", "shape": [4, 4], "layout": "row_major",
                 "offset": 8192, "bytes": 32}
            ]
        });
        Header {
            json,
            data_offset: 65536,
        }
    }

    #[test]
    fn tied_embedding_is_read_in_full() -> anyhow::Result<()> {
        let bytes = decode_bytes(&header(true))?;
        assert_eq!(bytes.weight_bytes, 3400 + 64);
        // 2 layers x (2 kv heads x 8) elements x K and V x f16.
        assert_eq!(bytes.kv_bytes_per_position, 2 * 2 * 16 * 2);
        Ok(())
    }

    #[test]
    fn untied_embedding_contributes_one_row() -> anyhow::Result<()> {
        let bytes = decode_bytes(&header(false))?;
        // 3400 bytes over 100 rows: 34 bytes per row, rounded up.
        assert_eq!(bytes.weight_bytes, 34 + 64);
        Ok(())
    }

    #[test]
    fn decode_bytes_grow_with_average_context() {
        let bytes = DecodeBytes {
            weight_bytes: 1000,
            kv_bytes_per_position: 64,
        };
        // Depth 1024 with 128 generated tokens reads on average 1024 + 64 positions.
        assert_eq!(bytes.per_token(1024.0 + 64.0), 1000.0 + 64.0 * 1088.0);
    }

    #[test]
    fn layer_count_must_match() {
        let mut h = header(true);
        h.json["arch"]["n_layers"] = json!(3);
        assert!(decode_bytes(&h).is_err());
    }

    #[test]
    fn synthetic_tokens_are_deterministic_and_in_range() {
        let a = synthetic_tokens(512, 151_936);
        assert_eq!(a, synthetic_tokens(512, 151_936));
        assert!(a.iter().all(|&t| (1000..151_936 - 1000).contains(&t)));
        // A shorter prompt is a prefix of a longer one, so pp tests share their ids.
        assert_eq!(a[..128], synthetic_tokens(128, 151_936)[..]);
    }

    #[test]
    fn mean_and_sample_stddev() {
        let (mean, sd) = mean_stddev(&[2.0, 4.0, 6.0]);
        assert!((mean - 4.0).abs() < 1e-12);
        assert!((sd - 2.0).abs() < 1e-12);
        assert_eq!(mean_stddev(&[7.0]), (7.0, 0.0));
    }

    #[test]
    fn timestamp_has_rfc3339_shape() {
        let ts = utc_timestamp();
        assert_eq!(ts.len(), 20, "{ts}");
        assert!(ts.ends_with('Z') && ts.as_bytes()[10] == b'T', "{ts}");
    }
}
