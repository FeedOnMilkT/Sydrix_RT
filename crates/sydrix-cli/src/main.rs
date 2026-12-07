//! `sydrix` CLI. P0 commands: `info`, `selftest`, `inspect`. Later: serve, run, bench, convert,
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
    }
    Ok(())
}
