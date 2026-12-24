//! `sydrix check <model>`: what someone who brings a model of their own runs to learn what is
//! still to do, before any weights are downloaded or converted where that is possible.
//!
//! - a GGUF file ([`source`]): the architecture, dtypes, tensors with no place in the plan, the
//!   Blocks the engine lacks, the chat template and tool format, roughly the memory
//! - a converted model ([`model`]): its file, card, chat format, tokenizer, stop tokens, context
//!   limits, memory, and in a source checkout also the pi entries, golden case and calibration
//!
//! Every rule is the one that the conversion, the engine or the server applies: this module only
//! asks them and says what to do next. `sydrix convert --dry-run` prints [`source::items`].

mod chat;
mod engine;
mod model;
mod repo;
mod source;

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};

use crate::AneOpt;

#[derive(clap::Args)]
pub struct CheckArgs {
    /// A converted model (id such as qwen3-4b, or a .sdx path), or a model to check before
    /// converting it: a .gguf file, a snapshot directory, or a hub repo id with --gguf.
    model: String,
    /// The GGUF file of the repo to check, e.g. Qwen3-4B-Q4_K_M.gguf (the only .gguf of a
    /// directory is taken without it).
    #[arg(long)]
    gguf: Option<String>,
    /// Take tokenizer files from this repo id / directory, as `convert --tokenizer-from`.
    #[arg(long)]
    tokenizer_from: Option<String>,
    /// Commit sha or branch of the cached snapshot (repo ids only).
    #[arg(long)]
    revision: Option<String>,
    /// Quant file of a converted model under its directory.
    #[arg(long)]
    quant: Option<String>,
    /// Context length in tokens for the memory estimate (0 = the card's value, or 16384 for a
    /// model that has no card yet).
    #[arg(long, default_value_t = 0)]
    ctx: u32,
    #[command(flatten)]
    ane: AneOpt,
}

/// Where a check stands on one point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Ok,
    /// Still to do, or not known here; the model can be used without it.
    Todo,
    /// The model cannot be used until this is fixed.
    Fail,
}

#[derive(Debug, Clone)]
pub struct Item {
    pub name: &'static str,
    pub level: Level,
    pub text: String,
    /// What to do next, one step per line.
    pub next: Vec<String>,
}

impl Item {
    pub fn ok(name: &'static str, text: impl Into<String>) -> Self {
        Self {
            name,
            level: Level::Ok,
            text: text.into(),
            next: Vec::new(),
        }
    }

    pub fn todo(name: &'static str, text: impl Into<String>, next: &[&str]) -> Self {
        Self::with(Level::Todo, name, text, next)
    }

    pub fn fail(name: &'static str, text: impl Into<String>, next: &[&str]) -> Self {
        Self::with(Level::Fail, name, text, next)
    }

    fn with(level: Level, name: &'static str, text: impl Into<String>, next: &[&str]) -> Self {
        Self {
            name,
            level,
            text: text.into(),
            next: next.iter().map(|s| (*s).to_string()).collect(),
        }
    }
}

/// Width of the level and name columns; later lines of an item start under its text.
const INDENT: usize = 22;

/// The items as lines for a person.
pub fn render(items: &[Item]) -> String {
    let mut out = String::new();
    for item in items {
        let tag = match item.level {
            Level::Ok => "ok",
            Level::Todo => "todo",
            Level::Fail => "FAIL",
        };
        let pad = " ".repeat(INDENT);
        let mut lines = item.text.lines();
        out.push_str(&format!(
            "{tag:<6}{:<16}{}\n",
            item.name,
            lines.next().unwrap_or_default()
        ));
        for line in lines {
            out.push_str(&format!("{pad}{line}\n"));
        }
        for step in &item.next {
            out.push_str(&format!("{pad}-> {step}\n"));
        }
    }
    out
}

pub fn failures(items: &[Item]) -> usize {
    items.iter().filter(|i| i.level == Level::Fail).count()
}

/// What a `model` argument names.
#[derive(Debug, PartialEq, Eq)]
enum Kind {
    /// A converted model's file.
    Sdx(PathBuf),
    /// A converted model's id in the store.
    Id(String),
    /// A GGUF file.
    GgufFile(PathBuf),
    /// A snapshot directory or hub repo id, whose GGUF file `--gguf` or its only one names.
    Repo(String),
}

fn kind_of(model: &str, gguf: Option<&str>) -> Kind {
    let path = Path::new(model);
    let extension = path.extension().and_then(|e| e.to_str());
    match extension {
        Some("sdx") => Kind::Sdx(path.to_path_buf()),
        Some("gguf") => Kind::GgufFile(path.to_path_buf()),
        _ if gguf.is_some() || path.is_dir() || model.contains('/') => Kind::Repo(model.into()),
        _ => Kind::Id(model.into()),
    }
}

/// The directory that holds hub snapshots, as `sydrix convert` finds it.
pub fn hub_cache() -> anyhow::Result<PathBuf> {
    let home = sydrix_format::store::sydrix_home()?;
    Ok(std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("hf-cache")))
}

/// The `.gguf` file of a snapshot: `wanted`, or the only one there is.
pub fn pick_gguf(dir: &Path, wanted: Option<&str>) -> anyhow::Result<String> {
    if let Some(file) = wanted {
        return Ok(file.to_string());
    }
    let mut files: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".gguf"))
        .collect();
    files.sort();
    match files.as_slice() {
        [one] => Ok(one.clone()),
        [] => bail!(
            "no .gguf file in {}; fetch one with \
             `scripts/dev hf-fetch <repo> --include '<file>.gguf'` \
             (a download that stops after the first few MiB is enough for this check)",
            dir.display()
        ),
        many => bail!(
            "{} has {} .gguf files; say which one with --gguf: {}",
            dir.display(),
            many.len(),
            many.join(", ")
        ),
    }
}

/// What `sydrix convert --dry-run` prints: the findings of the dry run, and an error if the
/// conversion would stop on one of them.
pub fn dry_run_report(
    run: &sydrix_convert::DryRun,
    opts: &sydrix_convert::ConvertOptions,
) -> anyhow::Result<()> {
    let mut items = source::items(run, opts);
    if let Some(arch) = &run.arch {
        items.push(engine::kinds_item(arch));
    }
    print!("{}", render(&items));
    println!("nothing was written");
    match failures(&items) {
        0 => Ok(()),
        n => bail!("{n} problem(s) above: `sydrix convert` would stop on them"),
    }
}

pub fn run(
    args: CheckArgs,
    profile: sydrix::Profile,
    options: &sydrix::RuntimeOptions,
) -> anyhow::Result<()> {
    let items = match kind_of(&args.model, args.gguf.as_deref()) {
        Kind::Sdx(path) => model::check(model::Which::File(path), &args, profile, options)?,
        Kind::Id(id) => model::check(model::Which::Id(id), &args, profile, options)?,
        Kind::GgufFile(path) => {
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let file = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .with_context(|| format!("{} has no file name", path.display()))?;
            source::check(&dir.to_string_lossy(), Some(&file), &args, profile, options)?
        }
        Kind::Repo(repo) => source::check(&repo, args.gguf.as_deref(), &args, profile, options)?,
    };
    print!("{}", render(&items));
    match failures(&items) {
        0 => Ok(()),
        n => bail!("{n} check(s) failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_argument_says_what_is_checked() {
        let kind = |m, g| kind_of(m, g);
        assert_eq!(kind("a/b.sdx", None), Kind::Sdx("a/b.sdx".into()));
        assert_eq!(kind("m.gguf", None), Kind::GgufFile("m.gguf".into()));
        assert_eq!(kind("qwen3-4b", None), Kind::Id("qwen3-4b".into()));
        assert_eq!(
            kind("Qwen/Qwen3-4B-GGUF", None),
            Kind::Repo("Qwen/Qwen3-4B-GGUF".into())
        );
        assert_eq!(
            kind("qwen3-4b", Some("x.gguf")),
            Kind::Repo("qwen3-4b".into())
        );
    }

    #[test]
    fn items_read_as_lines_with_the_next_step_under_the_text() {
        let items = [
            Item::ok("model file", "a.sdx"),
            Item::fail("dtypes", "Q5_1: 3 tensors\nmore", &["pick another quant"]),
        ];
        let text = render(&items);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "ok    model file      a.sdx");
        assert_eq!(lines[1], "FAIL  dtypes          Q5_1: 3 tensors");
        assert_eq!(lines[2], format!("{}more", " ".repeat(INDENT)));
        assert_eq!(
            lines[3],
            format!("{}-> pick another quant", " ".repeat(INDENT))
        );
        assert_eq!(failures(&items), 1);
    }

    #[test]
    fn a_directory_with_one_gguf_needs_no_name() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("sydrix-pick-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("a.gguf"), b"")?;
        assert_eq!(pick_gguf(&dir, None)?, "a.gguf");
        assert_eq!(pick_gguf(&dir, Some("b.gguf"))?, "b.gguf");
        std::fs::write(dir.join("b.gguf"), b"")?;
        let why = pick_gguf(&dir, None).err().map(|e| e.to_string());
        assert!(why.is_some_and(|w| w.contains("a.gguf, b.gguf")));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
