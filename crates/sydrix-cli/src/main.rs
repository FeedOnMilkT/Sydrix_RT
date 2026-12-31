//! `sydrix` CLI; `sydrix help` lists the commands.

mod add_mtp;
mod bench;
mod cache;
mod chat;
mod check;
mod memory;
mod requantize;

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};
use memory::gib;
use sydrix_server::worker::WorkerOptions;

#[derive(Parser)]
#[command(name = "sydrix", version, about = "Sydrix_RT local inference engine")]
struct Cli {
    /// Resource profile.
    #[arg(long, value_enum, default_value_t = ProfileArg::Dedicated, global = true)]
    profile: ProfileArg,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProfileArg {
    Dedicated,
    Companion,
}

/// Sharing prefill with the Neural Engine.
#[derive(clap::Args, Clone, Copy)]
pub struct AneOpt {
    /// Weights of the Neural Engine's share of prefill; needs graphs from `scripts/dev ane-calibrate`,
    /// without them the GPU does everything.
    #[arg(long, value_enum, default_value_t = AneArg::Int8)]
    pub ane: AneArg,
}

#[derive(Clone, Copy, ValueEnum)]
pub enum AneArg {
    Int8,
    Off,
}

impl From<AneOpt> for sydrix::AneWeights {
    fn from(opt: AneOpt) -> Self {
        match opt.ane {
            AneArg::Int8 => Self::Int8,
            AneArg::Off => Self::Off,
        }
    }
}

/// Guessing tokens.
#[derive(clap::Args, Clone, Copy)]
struct DraftOpt {
    /// Guess tokens and check several in one pass: those that repeat the conversation, such as code
    /// that is being edited, and what the MTP block of the model says, if its file has one. The
    /// text is the same, but for candidates that are nearly tied. Has no effect on models that
    /// cannot take back a wrong guess.
    #[arg(long)]
    drafts: bool,
}

/// Which model to load.
#[derive(clap::Args, Clone)]
struct ModelOpt {
    /// Model id (qwen3-4b, looked up in $SYDRIX_HOME/models/<id>/) or a .sdx path.
    model: String,
    /// Quant file under the model directory (default: the model card's default_quant).
    #[arg(long)]
    quant: Option<String>,
    /// Context length in tokens (default: the model card's value for --profile).
    #[arg(long, default_value_t = 0)]
    ctx: u32,
    #[command(flatten)]
    ane: AneOpt,
    #[command(flatten)]
    drafts: DraftOpt,
    #[command(flatten)]
    cache: cache::CacheOpt,
}

#[derive(Subcommand)]
enum Command {
    /// Show compute units detected on this machine.
    Info,
    /// Show system memory budget, or estimate memory needed to load a model without allocating it.
    Mem {
        /// Optional model id (e.g. qwen3-4b) or .sdx path.
        model: Option<String>,
        /// Quant file under the model directory (default: the model card's default_quant).
        #[arg(long)]
        quant: Option<String>,
        /// Context length in tokens (0 = fit to profile card default or available memory).
        #[arg(long, default_value_t = 0)]
        ctx: u32,
        // The graphs the estimate counts are the ones `serve` and `run` would load.
        #[command(flatten)]
        ane: AneOpt,
        #[command(flatten)]
        drafts: DraftOpt,
    },
    /// Chat with a model in the terminal (or answer one --prompt and exit).
    Run {
        #[command(flatten)]
        model: ModelOpt,
        /// Start with thinking off (Qwen3 enable_thinking = false); toggle with /think.
        #[arg(long)]
        no_think: bool,
        /// Answer this one message and exit.
        #[arg(long, short)]
        prompt: Option<String>,
        #[arg(long)]
        max_tokens: Option<u32>,
        /// Override the model card's temperature (0 = greedy).
        #[arg(long)]
        temperature: Option<f32>,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Fixed smoke questions (ADR-003) on one model, or on every converted model with --all.
    Smoke {
        /// Model id or .sdx path (omit with --all).
        model: Option<String>,
        #[arg(long)]
        quant: Option<String>,
        #[arg(long)]
        all: bool,
    },
    /// OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models) for pi agent.
    Serve {
        /// Model id (qwen3-4b, looked up in $SYDRIX_HOME/models/<id>/) or a .sdx path. Without it,
        /// the server loads the model that a request names, and frees the last one first.
        model: Option<String>,
        /// Quant file under the model directory (default: the model card's default_quant).
        #[arg(long, requires = "model")]
        quant: Option<String>,
        /// Context length in tokens (default: the model card's value for --profile).
        #[arg(long, default_value_t = 0, requires = "model")]
        ctx: u32,
        #[command(flatten)]
        ane: AneOpt,
        #[command(flatten)]
        drafts: DraftOpt,
        #[command(flatten)]
        cache: cache::CacheOpt,
        /// Free the memory of the model after this long without a request; 0 = keep it. The next
        /// request loads it again. Default: 5 without <MODEL>, else as --profile has it.
        #[arg(long, value_name = "MINUTES")]
        unload_after: Option<u32>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8765)]
        port: u16,
        /// Another name by which clients reach this server, such as that of a proxy in front of it.
        /// Requests under names that are not known are refused: they could come from a web page.
        /// Can be given more than once.
        #[arg(long, value_name = "NAME")]
        allow_host: Vec<String>,
    },
    /// Conversations stored by --session-cache.
    Cache {
        #[command(subcommand)]
        action: cache::Action,
    },
    /// Run the GPU smoke kernel.
    Selftest,
    /// Prefill (pp) and decode (tg) throughput, llama-bench style; see bench.rs.
    Bench(bench::BenchArgs),
    /// Validate the preamble of a .sdx file.
    Inspect { path: PathBuf },
    /// Find out what a model still needs: a converted one (id or .sdx), or a GGUF file before
    /// it is downloaded in full or converted.
    Check(check::CheckArgs),
    /// Convert a quantized GGUF file from a Hugging Face repo to .sdx, keeping its quantization
    /// bit-exact (default output: $SYDRIX_HOME/models/<model-id>/<quant>.sdx, tokenizer files
    /// alongside; <quant> is the GGUF quant label in lowercase, e.g. q4_k_m). Float models are
    /// not converted (ADR-004).
    Convert(ConvertArgs),
    /// Quantize chosen tensors of a converted file to a smaller dtype and write a new file;
    /// everything else is copied byte for byte. LOSSY, and the one explicit exception to the
    /// lossless conversion (only q8_0 -> q5_0 exists). Never overwrites; --dry-run shows the plan.
    Requantize(requantize::Args),
    /// Add the MTP block of a GGUF file to a converted model, as a new file: with it, --drafts can
    /// guess text that the conversation does not contain yet. The model itself is copied byte for
    /// byte, and its calibration goes with it. Never overwrites.
    AddMtp(add_mtp::Args),
}

#[derive(clap::Args)]
struct ConvertArgs {
    /// Hub repo id of the GGUF repo (looked up in $HF_HUB_CACHE, default
    /// $SYDRIX_HOME/hf-cache) or a snapshot directory.
    model: String,
    /// Sydrix model id, e.g. qwen3-0.6b.
    #[arg(long)]
    model_id: String,
    /// The GGUF file of the repo to convert, e.g. Qwen3-4B-Q4_K_M.gguf.
    #[arg(long)]
    gguf: String,
    /// Take tokenizer files from this repo id / directory (GGUF repos rarely ship
    /// tokenizer.json); its config.json must describe the same model.
    #[arg(long)]
    tokenizer_from: Option<String>,
    /// Commit sha or branch of the cached snapshot (repo ids only).
    #[arg(long)]
    revision: Option<String>,
    /// Output path instead of the default.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Write nothing: say what the conversion would do and what it would stop on (architecture,
    /// dtypes, tensors that have no place in the plan, the tokenizer). The GGUF file may be only
    /// the beginning of a download. `sydrix check` also asks the engine and looks at the chat
    /// template.
    #[arg(long)]
    dry_run: bool,
    /// Keep only the first N layers and drop the MTP head (ADR-003 golden tests on models that
    /// do not fit in memory). Test files only: the default output path is not used, give --out.
    #[arg(long, requires = "out")]
    layers: Option<u64>,
}

/// Quant label of a GGUF file (`general.file_type`), read before converting to name the output.
fn gguf_quant_label(path: &std::path::Path) -> anyhow::Result<String> {
    let file = sydrix_convert::source::read_gguf_header(path)?;
    Ok(file.quant_label().unwrap_or_else(|| "gguf".into()))
}

fn convert(args: ConvertArgs) -> anyhow::Result<()> {
    let ConvertArgs {
        model,
        model_id,
        gguf,
        tokenizer_from,
        revision,
        out,
        dry_run,
        layers,
    } = args;
    let home = sydrix_format::store::sydrix_home()?;
    let hub_cache = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("hf-cache"));
    let snapshot = sydrix_convert::source::resolve(&model, revision.as_deref(), &hub_cache)
        .with_context(|| format!("resolving {model}"))?;
    let tokenizer_from = tokenizer_from
        .map(|t| {
            sydrix_convert::source::resolve(&t, None, &hub_cache)
                .with_context(|| format!("resolving {t}"))
        })
        .transpose()?;
    if dry_run {
        let opts = sydrix_convert::ConvertOptions {
            gguf_file: gguf,
            tokenizer_from,
            snapshot,
            model_id,
            out_path: out.unwrap_or_default(),
            max_layers: layers,
        };
        println!("source   {}", opts.snapshot.dir.display());
        let run = sydrix_convert::dry_run(&opts).with_context(|| format!("reading {model}"))?;
        return check::dry_run_report(&run, &opts);
    }
    let out_name = gguf_quant_label(&snapshot.dir.join(&gguf))?.to_lowercase();
    let out_path = out.unwrap_or_else(|| {
        sydrix_format::store::ModelStore::at(home.join("models")).sdx_path(&model_id, &out_name)
    });
    println!("source   {}", snapshot.dir.display());
    let started = std::time::Instant::now();
    let report = sydrix_convert::convert(&sydrix_convert::ConvertOptions {
        gguf_file: gguf,
        tokenizer_from,
        snapshot,
        model_id: model_id.clone(),
        out_path,
        max_layers: layers,
    })
    .with_context(|| format!("converting {model}"))?;
    println!(
        "wrote    {} ({:.2} GiB, {} tensors, {:.1} s)",
        report.out_path.display(),
        gib(report.file_bytes),
        report.tensors,
        started.elapsed().as_secs_f64()
    );
    println!("quant    {}", report.quant);
    println!("tokenizer {}", report.tokenizer_files.join(", "));
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let profile = match cli.profile {
        ProfileArg::Dedicated => sydrix::Profile::Dedicated,
        ProfileArg::Companion => sydrix::Profile::Companion,
    };
    let options = sydrix::RuntimeOptions {
        profile,
        ..Default::default()
    };
    let worker_options =
        |ctx, ane: AneOpt, drafts: DraftOpt, cache: cache::CacheOpt| WorkerOptions {
            profile,
            max_context: ctx,
            ane: ane.into(),
            drafts: drafts.drafts,
            cache: cache.into(),
            ..WorkerOptions::default()
        };
    match cli.command {
        Command::Run {
            model,
            no_think,
            prompt,
            max_tokens,
            temperature,
            seed,
        } => chat::run(chat::RunArgs {
            model: chat::ModelArgs {
                options: worker_options(model.ctx, model.ane, model.drafts, model.cache),
                model: model.model,
                quant: model.quant,
            },
            no_think,
            prompt,
            max_tokens,
            temperature,
            seed,
        })?,
        Command::Smoke { model, quant, all } => {
            let models = match (model, all) {
                (_, true) => chat::all_models(profile)?,
                (Some(model), false) => vec![chat::ModelArgs {
                    model,
                    quant,
                    options: chat::smoke_options(profile),
                }],
                (None, false) => anyhow::bail!("give a model or --all"),
            };
            chat::smoke(&models)?;
        }
        Command::Cache { action } => cache::run(&action)?,
        Command::Serve {
            model,
            quant,
            ctx,
            ane,
            drafts,
            cache,
            unload_after,
            host,
            port,
            allow_host,
        } => {
            let mut options = worker_options(ctx, ane, drafts, cache);
            options.idle_release = unload_after.map(|minutes| match minutes {
                0 => Duration::MAX,
                m => Duration::from_secs(60 * u64::from(m)),
            });
            chat::serve(model, quant, options, &host, port, &allow_host)?;
        }
        Command::Info => {
            let rt = sydrix::Runtime::new(&options).context("creating runtime")?;
            let info = rt.device_info()?;
            let units = info.available_units;
            println!("sydrix engine {}", sydrix::engine_version());
            println!("chip           {}", sydrix::chip_id());
            println!("GPU            {}", info.gpu_name);
            println!("unified memory {:.1} GiB", gib(info.unified_memory_bytes));
            println!(
                "GPU working set {:.1} GiB (recommended max)",
                gib(info.gpu_recommended_working_set_bytes)
            );
            println!(
                "CPU            {}P + {}E cores",
                info.cpu_performance_cores, info.cpu_efficiency_cores
            );
            println!("ANE            {} cores", info.ane_cores);
            println!(
                "units          cpu={} gpu={} ane={}",
                units.contains(sydrix::Units::CPU),
                units.contains(sydrix::Units::GPU),
                units.contains(sydrix::Units::ANE)
            );
        }
        Command::Mem {
            model,
            quant,
            ctx,
            ane,
            drafts,
        } => {
            let resolved = model
                .map(|m| sydrix_server::card::resolve(&m, quant.as_deref()))
                .transpose()?;
            let rt = sydrix::Runtime::new(&sydrix::RuntimeOptions {
                min_headroom_mib: resolved
                    .as_ref()
                    .map_or(0, |r| r.card.profiles.get(profile).min_headroom_mib),
                ..options
            })
            .context("creating runtime")?;
            let stats = rt.stats(false)?;
            let profile_name = match profile {
                sydrix::Profile::Dedicated => "dedicated",
                sydrix::Profile::Companion => "companion",
            };
            println!("profile            {profile_name}");
            println!(
                "profile budget     {:.2} GiB",
                gib(stats.memory_budget_bytes)
            );
            println!(
                "system reclaimable {:.2} GiB",
                gib(stats.system_reclaimable_bytes)
            );
            println!("headroom floor     {:.2} GiB", gib(stats.headroom_bytes));
            println!("available now      {:.2} GiB", gib(stats.available_bytes));
            println!("swap used          {:.2} GiB", gib(stats.swap_used_bytes));
            println!("pressure           {}", stats.pressure.as_str());
            if let Some(resolved) = resolved {
                let (req_ctx, allow_clamp) = if ctx > 0 {
                    (ctx, false)
                } else {
                    (resolved.card.profiles.get(profile).max_context, true)
                };
                let plan = rt.estimate_memory(
                    &resolved.sdx,
                    &sydrix_server::worker::load_options(ane.into(), drafts.drafts),
                    &sydrix::SessionOptions {
                        max_context: req_ctx,
                        allow_clamp_context: allow_clamp,
                        drafts: drafts.drafts,
                        ..Default::default()
                    },
                )?;
                println!();
                println!(
                    "model              {} ({})",
                    resolved.name,
                    resolved.sdx.display()
                );
                println!("weights            {:.2} GiB", gib(plan.weight_bytes));
                println!(
                    "activations        {:.1} MiB",
                    plan.activations_bytes as f64 / (1u64 << 20) as f64
                );
                println!(
                    "state (KV)         {:.2} GiB ({} ctx, {:.1} KiB/tok)",
                    gib(plan.state_bytes),
                    plan.max_context,
                    plan.state_bytes_per_token as f64 / 1024.0
                );
                if plan.neural_engine_bytes != 0 {
                    println!(
                        "neural engine      {:.1} MiB",
                        plan.neural_engine_bytes as f64 / (1u64 << 20) as f64
                    );
                }
                println!("total needed       {:.2} GiB", gib(plan.total_bytes));
                println!("left to the system {:.2} GiB", gib(plan.headroom_bytes));
                println!(
                    "max fitting ctx    {} / {} tokens",
                    plan.fit_context, plan.model_context_length
                );
                // `serve` and `run` may have the system compress idle programs first.
                let verdict =
                    memory::verdict(&plan, resolved.card.profiles.get(profile).squeeze_mib);
                println!("verdict            {}", verdict.describe());
                if let memory::Verdict::Short { .. } | memory::Verdict::Never { .. } = verdict {
                    anyhow::bail!(
                        "model {} at ctx {} does not fit (needs {:.2} GiB, available {:.2} GiB, at most {} tokens fit)",
                        resolved.name,
                        req_ctx,
                        gib(memory::essential_bytes(&plan)),
                        gib(plan.available_bytes),
                        plan.fit_context
                    );
                }
            }
        }
        Command::Selftest => {
            let mut rt = sydrix::Runtime::new(&options).context("creating runtime")?;
            rt.selftest().context("GPU selftest")?;
            println!("GPU selftest passed");
        }
        Command::Inspect { path } => {
            let info = sydrix::inspect_file(&path)
                .with_context(|| format!("inspecting {}", path.display()))?;
            println!("{info:#?}");
        }
        Command::Convert(args) => convert(args)?,
        Command::Requantize(args) => requantize::run(args)?,
        Command::AddMtp(args) => add_mtp::run(args)?,
        Command::Check(args) => check::run(args, profile, &options)?,
        Command::Bench(args) => {
            let mut bench_opts = options;
            bench_opts.memory_wait_seconds = 600;
            bench::run(args, &bench_opts)?;
        }
    }
    Ok(())
}
