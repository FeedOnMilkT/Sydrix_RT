//! `sydrix requantize`: the explicit, lossy second step on a finished `.sdx` file (the work is
//! in `sydrix_convert::requantize`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, bail};
use sydrix_convert::requantize::{self, DISK_MARGIN, Plan, TensorReport};
use sydrix_format::sdx::Dtype;

use crate::memory::gib;

#[derive(clap::Args)]
pub struct Args {
    /// Model id (looked up in $SYDRIX_HOME/models/<id>/) or a .sdx path.
    model: String,
    /// Quant file under the model directory (default: the model card's default_quant).
    #[arg(long)]
    quant: Option<String>,
    /// Tensors to change, by name; `*` stands for one dot-separated part of a name, so
    /// 'layers.*.ffn.experts.down' is the same tensor of every layer and not 'mtp.0.ffn...'.
    /// Matching tensors that are not --from (or already --to) stay as they are.
    #[arg(long, value_name = "PATTERN")]
    tensors: String,
    /// The dtype the tensors have now. Only q8_0 exists.
    #[arg(long, value_name = "DTYPE")]
    from: String,
    /// The dtype they get. Only q5_0 exists.
    #[arg(long, value_name = "DTYPE")]
    to: String,
    /// Name of the new quant: the file <as>.sdx next to the old one, which the model's other
    /// files (tokenizer, card) belong to as well.
    #[arg(long = "as", value_name = "QUANT", conflicts_with = "out")]
    as_quant: Option<String>,
    /// Path of the new file (.sdx), instead of --as. Tokenizer files are copied next to it.
    #[arg(long, required_unless_present = "as_quant")]
    out: Option<PathBuf>,
    /// Write nothing: say which tensors would change, by how much the file shrinks and whether
    /// the disk has room.
    #[arg(long)]
    dry_run: bool,
    /// Threads to quantize with (default: half of the cores, so that the Mac stays usable).
    #[arg(long)]
    threads: Option<usize>,
}

fn dtype(name: &str) -> anyhow::Result<Dtype> {
    Dtype::from_name(name).with_context(|| format!("'{name}' is not a dtype of .sdx files"))
}

/// `<quant>.sdx` next to the file it is made from.
pub(crate) fn named_like(sdx: &Path, quant: &str) -> anyhow::Result<PathBuf> {
    let ok = !quant.is_empty()
        && quant
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-');
    if !ok {
        bail!("the quant name '{quant}' must be lowercase letters, digits, '_' and '-'");
    }
    Ok(sdx.with_file_name(format!("{quant}.sdx")))
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

fn print_plan(plan: &Plan, out: &Path) {
    println!("source   {}", plan.src.display());
    println!("new file {}", out.display());
    println!(
        "pattern  {}: {} -> {}",
        plan.pattern,
        plan.from.as_str(),
        plan.to.as_str()
    );
    println!("change   {} tensors:", plan.items.len());
    for i in &plan.items {
        println!(
            "  {:<36} {:?}  {:.1} -> {:.1} MiB",
            i.name,
            i.shape,
            mib(i.bytes_before),
            mib(i.bytes_after)
        );
    }
    if !plan.already.is_empty() {
        println!(
            "kept     {} matching tensors that are {} already",
            plan.already.len(),
            plan.to.as_str()
        );
    }
    if !plan.other.is_empty() {
        let names: Vec<_> = plan
            .other
            .iter()
            .map(|(n, d)| format!("{n} ({d})"))
            .collect();
        println!(
            "kept     {} matching tensors of another dtype: {}",
            plan.other.len(),
            names.join(", ")
        );
    }
    println!(
        "size     {:.2} GiB -> about {:.2} GiB, {:.2} GiB saved; the other {} tensors are copied as they are",
        gib(plan.src_file_bytes),
        gib(plan.out_file_bytes()),
        gib(plan.bytes_saved()),
        plan.tensor_count() - plan.items.len()
    );
}

pub fn run(args: Args) -> anyhow::Result<()> {
    let Args {
        model,
        quant,
        tensors,
        from,
        to,
        as_quant,
        out,
        dry_run,
        threads,
    } = args;
    let (from, to) = (dtype(&from)?, dtype(&to)?);
    if model.ends_with(".sdx") && quant.is_some() {
        bail!("--quant names a file of the model's directory; {model} is a path already");
    }
    let src = sydrix_server::card::resolve(&model, quant.as_deref())?.sdx;
    let out = match (out, as_quant) {
        (Some(out), _) => out,
        (None, Some(quant)) => named_like(&src, &quant)?,
        (None, None) => bail!("give --as <quant> or --out <path>"),
    };
    let plan = requantize::plan(&src, &tensors, from, to)?;
    print_plan(&plan, &out);
    requantize::check_output(&plan, &out, DISK_MARGIN)?;
    let free = requantize::free_bytes(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    );
    match free {
        Some(free) => println!(
            "disk     {:.1} GiB free, {:.1} GiB needed with a margin of {:.0} GiB: enough",
            gib(free),
            gib(plan.out_file_bytes() + DISK_MARGIN),
            gib(DISK_MARGIN)
        ),
        None => println!("disk     the system does not say how much is free"),
    }
    if dry_run {
        println!("dry run  nothing written");
        return Ok(());
    }
    println!(
        "note     this loses precision: the new tensors are not what the model's makers \
         shipped. Look at what the model answers before relying on it (sydrix smoke)."
    );
    let threads = threads.unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1))
    });
    let started = Instant::now();
    let mut last = started;
    let report = requantize::run(
        &plan,
        &out,
        threads,
        DISK_MARGIN,
        &mut |r: &TensorReport| {
            let q = &r.quality;
            println!(
                "  {:<36} rel. RMS error {:.4} (llama.cpp's rule: {:.4}), worst group {:.3} ({:.3}), {:.1} s",
                r.item.name,
                q.rel_rms(),
                q.plain_rel_rms(),
                q.worst_group_rel_rms(),
                q.plain_worst_group_rel_rms(),
                last.elapsed().as_secs_f64()
            );
            last = Instant::now();
        },
    )?;
    let q = &report.quality;
    println!(
        "total    rel. RMS error {:.4} (llama.cpp's rule: {:.4}) over {} tensors",
        q.rel_rms(),
        q.plain_rel_rms(),
        report.tensors.len()
    );
    println!(
        "wrote    {} ({:.2} GiB, {:.2} GiB saved, {:.1} s)",
        report.out.display(),
        gib(report.out_file_bytes),
        gib(report.bytes_saved),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: Args,
    }

    fn parse(extra: &[&str]) -> Result<Cli, clap::Error> {
        let base = [
            "x",
            "m",
            "--tensors",
            "a.*",
            "--from",
            "q8_0",
            "--to",
            "q5_0",
        ];
        Cli::try_parse_from(base.iter().chain(extra))
    }

    #[test]
    fn the_target_is_named_once() {
        assert!(parse(&["--as", "q4_k_m_d5"]).is_ok());
        assert!(parse(&["--out", "/tmp/m.sdx", "--dry-run"]).is_ok());
        assert!(parse(&[]).is_err());
        assert!(parse(&["--as", "a", "--out", "/tmp/m.sdx"]).is_err());
    }

    #[test]
    fn the_new_quant_is_a_file_next_to_the_old_one() -> anyhow::Result<()> {
        let old = Path::new("/models/m/q4_k_m.sdx");
        assert_eq!(
            named_like(old, "q4_k_m_d5")?,
            Path::new("/models/m/q4_k_m_d5.sdx")
        );
        for bad in ["", "../x", "a/b", "A", "x.sdx", "a b"] {
            assert!(named_like(old, bad).is_err(), "{bad:?}");
        }
        assert!(dtype("q5_0").is_ok());
        assert!(dtype("q9").is_err());
        Ok(())
    }
}
