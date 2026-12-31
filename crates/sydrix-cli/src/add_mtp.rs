//! `sydrix add-mtp`: a converted model with the MTP block of a GGUF file (the work is in
//! `sydrix_convert::add_mtp`), and what was calibrated for the old file, which holds for the new
//! one: the layers are the same, byte for byte.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, bail};
use sydrix_convert::add_mtp;
use sydrix_convert::requantize::DISK_MARGIN;

use crate::memory::gib;
use crate::requantize::named_like;

#[derive(clap::Args)]
pub struct Args {
    /// Model id (looked up in $SYDRIX_HOME/models/<id>/) or a .sdx path.
    model: String,
    /// Quant file under the model directory (default: the model card's default_quant).
    #[arg(long)]
    quant: Option<String>,
    /// A GGUF file of the same model that has the block. How its other tensors are quantized does
    /// not matter, for they are not used.
    #[arg(long, value_name = "FILE")]
    gguf: PathBuf,
    /// Name of the new quant: the file <as>.sdx next to the old one (default: <quant>_mtp).
    #[arg(long = "as", value_name = "QUANT")]
    as_quant: Option<String>,
    /// Write nothing: say whether the files fit together and how large the new one is.
    #[arg(long)]
    dry_run: bool,
}

fn stem(sdx: &Path) -> anyhow::Result<&str> {
    sdx.file_stem()
        .and_then(|s| s.to_str())
        .with_context(|| format!("{} has no name", sdx.display()))
}

pub fn run(args: Args) -> anyhow::Result<()> {
    if args.model.ends_with(".sdx") && args.quant.is_some() {
        bail!(
            "--quant names a file of the model's directory; {} is a path already",
            args.model
        );
    }
    let model = sydrix_server::card::resolve(&args.model, args.quant.as_deref())?;
    let old = stem(&model.sdx)?;
    let new = args.as_quant.unwrap_or_else(|| format!("{old}_mtp"));
    let out = named_like(&model.sdx, &new)?;
    let started = Instant::now();
    let plan = add_mtp::plan(&model.sdx, &args.gguf)?;
    println!("source   {}", model.sdx.display());
    println!("block    {}", args.gguf.display());
    println!("new file {}", out.display());
    println!(
        "size     {:.2} GiB -> about {:.2} GiB; {} tensors are copied as they are, {} added",
        gib(plan.src_file_bytes()),
        gib(plan.out_file_bytes()),
        plan.tensor_count(),
        plan.added().count()
    );
    add_mtp::check_output(&plan, &out, DISK_MARGIN)?;
    if args.dry_run {
        println!("dry run  nothing written");
        return Ok(());
    }
    let bytes = add_mtp::run(&plan, &out, DISK_MARGIN)?;
    println!(
        "wrote    {} ({:.2} GiB, {:.1} s)",
        out.display(),
        gib(bytes),
        started.elapsed().as_secs_f64()
    );
    let calib = sydrix_format::store::sydrix_home()?.join("calib");
    if carry_calibration(&calib, &model.card.model.id, old, &new)? {
        println!("kept     the calibration of {old}, for the layers are the same");
    }
    Ok(())
}

/// Copies what was measured for `<old>.sdx` on any chip, unless `<new>.sdx` has its own. Whether
/// there was something.
fn carry_calibration(calib: &Path, model: &str, old: &str, new: &str) -> anyhow::Result<bool> {
    let Ok(chips) = std::fs::read_dir(calib) else {
        return Ok(false);
    };
    let mut any = false;
    for chip in chips {
        let dir = chip?.path().join(model);
        let schedule = |stem: &str| dir.join(format!("{stem}.schedule.json"));
        let (from, to) = (schedule(old), schedule(new));
        if from.is_file() && !to.exists() {
            let text = std::fs::read_to_string(&from)
                .with_context(|| format!("reading {}", from.display()))?;
            let mut json: serde_json::Value = serde_json::from_str(&text)
                .with_context(|| format!("reading {}", from.display()))?;
            if let Some(file) = json.pointer_mut("/for/file") {
                *file = format!("{new}.sdx").into();
            }
            std::fs::write(&to, serde_json::to_string_pretty(&json)? + "\n")
                .with_context(|| format!("writing {}", to.display()))?;
            any = true;
        }
        let ane = dir.join("ane");
        if ane.join(old).is_dir() && !ane.join(new).exists() {
            copy_dir(&ane.join(old), &ane.join(new))?;
            any = true;
        }
    }
    Ok(any)
}

fn copy_dir(from: &Path, to: &Path) -> anyhow::Result<()> {
    std::fs::create_dir(to).with_context(|| format!("creating {}", to.display()))?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_dir(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), &target)
                .with_context(|| format!("writing {}", target.display()))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_calibration_goes_with_the_layers() -> anyhow::Result<()> {
        let calib = std::env::temp_dir().join(format!("sydrix-add-mtp-{}", std::process::id()));
        let dir = calib.join("chip/m");
        std::fs::create_dir_all(dir.join("ane/q/coreml-8bit"))?;
        std::fs::write(dir.join("ane/q/coreml-8bit/products.json"), "{}")?;
        std::fs::write(
            dir.join("q.schedule.json"),
            r#"{"for": {"file": "q.sdx"}, "version": 1}"#,
        )?;
        assert!(carry_calibration(&calib, "m", "q", "q_mtp")?);
        let text = std::fs::read_to_string(dir.join("q_mtp.schedule.json"))?;
        let json: serde_json::Value = serde_json::from_str(&text)?;
        assert_eq!(json["for"]["file"], "q_mtp.sdx");
        assert_eq!(json["version"], 1);
        assert!(dir.join("ane/q_mtp/coreml-8bit/products.json").is_file());
        // What the new file has of its own stays.
        std::fs::write(dir.join("q_mtp.schedule.json"), "mine")?;
        assert!(!carry_calibration(&calib, "m", "q", "q_mtp")?);
        assert_eq!(
            std::fs::read_to_string(dir.join("q_mtp.schedule.json"))?,
            "mine"
        );
        assert!(!carry_calibration(&calib, "m", "other", "x")?);
        assert!(!carry_calibration(&calib.join("none"), "m", "q", "x")?);
        std::fs::remove_dir_all(&calib)?;
        Ok(())
    }
}
