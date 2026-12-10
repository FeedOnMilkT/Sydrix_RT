//! `sydrix` CLI. Commands: `info`, `selftest`, `inspect`, `convert`. Later: serve, run, bench,
//! calibrate, profile (development-plan.md §3).
use std::path::PathBuf;

use anyhow::Context;
use clap::{Parser, Subcommand, ValueEnum};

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

#[derive(Subcommand)]
enum Command {
    /// Show compute units detected on this machine.
    Info,
    /// Run the GPU smoke kernel.
    Selftest,
    /// Validate the preamble of a .sdx file.
    Inspect { path: PathBuf },
    /// Convert a Hugging Face checkpoint to .sdx (default output:
    /// $SYDRIX_HOME/models/<model-id>/<quant>.sdx, tokenizer files alongside).
    Convert {
        /// Hub repo id (looked up in $HF_HUB_CACHE, default $SYDRIX_HOME/hf-cache) or a
        /// snapshot directory.
        model: String,
        /// Sydrix model id, e.g. qwen3-0.6b.
        #[arg(long)]
        model_id: String,
        #[arg(long, value_enum, default_value_t = QuantArg::F16)]
        quant: QuantArg,
        /// Commit sha or branch of the cached snapshot (repo ids only).
        #[arg(long)]
        revision: Option<String>,
        /// Output path instead of the default.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum QuantArg {
    F16,
}

/// `$SYDRIX_HOME`, default `~/.sydrix` (development-conventions.md §3).
fn sydrix_home() -> anyhow::Result<PathBuf> {
    if let Some(home) = std::env::var_os("SYDRIX_HOME") {
        return Ok(PathBuf::from(home));
    }
    let home = std::env::var_os("HOME").context("neither SYDRIX_HOME nor HOME is set")?;
    Ok(PathBuf::from(home).join(".sydrix"))
}

fn convert(
    model: &str,
    model_id: &str,
    quant: QuantArg,
    revision: Option<&str>,
    out: Option<PathBuf>,
) -> anyhow::Result<()> {
    let home = sydrix_home()?;
    let hub_cache = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("hf-cache"));
    let quant = match quant {
        QuantArg::F16 => sydrix_convert::Quant::F16,
    };
    let snapshot = sydrix_convert::source::resolve(model, revision, &hub_cache)
        .with_context(|| format!("resolving {model}"))?;
    let out_path = out.unwrap_or_else(|| {
        home.join("models")
            .join(model_id)
            .join(format!("{}.sdx", quant.as_str()))
    });
    println!("source   {}", snapshot.dir.display());
    let started = std::time::Instant::now();
    let report = sydrix_convert::convert(&sydrix_convert::ConvertOptions {
        snapshot,
        model_id: model_id.to_string(),
        quant,
        out_path,
    })
    .with_context(|| format!("converting {model}"))?;
    let f16 = report.f16;
    println!(
        "wrote    {} ({:.2} GiB, {} tensors, {:.1} s)",
        report.out_path.display(),
        gib(report.file_bytes),
        report.tensors,
        started.elapsed().as_secs_f64()
    );
    println!("tokenizer {}", report.tokenizer_files.join(", "));
    if f16.elements > 0 {
        println!(
            "f16      {} elements; {} became subnormal ({:.3}%), {} flushed to zero ({:.4}%)",
            f16.elements,
            f16.subnormal,
            100.0 * f16.subnormal as f64 / f16.elements as f64,
            f16.flushed_to_zero,
            100.0 * f16.flushed_to_zero as f64 / f16.elements as f64
        );
    }
    Ok(())
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let options = sydrix::RuntimeOptions {
        profile: match cli.profile {
            ProfileArg::Dedicated => sydrix::Profile::Dedicated,
            ProfileArg::Companion => sydrix::Profile::Companion,
        },
        ..Default::default()
    };

    match cli.command {
        Command::Info => {
            let rt = sydrix::Runtime::new(&options).context("creating runtime")?;
            let info = rt.device_info()?;
            let units = info.available_units;
            println!("sydrix engine {}", sydrix::engine_version());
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
        Command::Convert {
            model,
            model_id,
            quant,
            revision,
            out,
        } => convert(&model, &model_id, quant, revision.as_deref(), out)?,
    }
    Ok(())
}
