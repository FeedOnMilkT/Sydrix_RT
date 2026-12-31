//! An explicit, lossy second step on a finished `.sdx` file: chosen tensors are quantized to a
//! smaller dtype and written to a new file, everything else is copied byte for byte. Conversion
//! from GGUF stays lossless; this exists for a model that is a little too large for the machine,
//! e.g. with tensors in `q8_0` where llama.cpp wanted `q6_k`, which needs `in % 256 == 0`.
//!
//! The header of the result records what was done in `metadata.requantized`
//! (sdx-format.md §2.7). Peak memory is one tensor in and one out, whatever the file's size.

mod pattern;
mod q8_to_q5;

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::sdx::{self, Dtype, Header, ReadError, TensorEntry, TensorSpec, WriteError};
pub use pattern::matches;
pub use q8_to_q5::{GROUP, Quality, QuantError, q8_0_to_q5_0};

/// What must stay free on the disk besides the new file.
pub const DISK_MARGIN: u64 = 2 << 30;

/// The steps there are, as `(from, to)`.
pub const SUPPORTED: &[(Dtype, Dtype)] = &[(Dtype::Q8_0, Dtype::Q5_0)];

#[derive(Debug, thiserror::Error)]
pub enum RequantError {
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error("requantizing {from} to {to} is not supported; the only step there is: {steps}")]
    Unsupported {
        from: &'static str,
        to: &'static str,
        steps: String,
    },
    #[error("the pattern '{pattern}' matches no tensor of {file}")]
    NoMatch { pattern: String, file: PathBuf },
    #[error(
        "the pattern '{pattern}' matches {matched} tensors of {file}, but none of them is \
         {from} (they are: {found})"
    )]
    NoneOfKind {
        pattern: String,
        file: PathBuf,
        matched: usize,
        from: &'static str,
        found: String,
    },
    #[error("tensor '{name}': {reason}")]
    BadTensor { name: String, reason: String },
    #[error("tensor '{name}': {source}")]
    Quant { name: String, source: QuantError },
    #[error("{0} exists; this command never overwrites a file")]
    Exists(PathBuf),
    #[error("{0}: the output of this command must be a .sdx file in a directory that exists")]
    BadOutput(PathBuf),
    #[error(
        "not enough free space in {dir}: the new file takes about {need:.2} GiB with the margin \
         of {margin:.2} GiB, {free:.2} GiB are free"
    )]
    DiskSpace {
        dir: PathBuf,
        need: f64,
        margin: f64,
        free: f64,
    },
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> RequantError + '_ {
    move |source| RequantError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// One tensor that will change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    pub shape: Vec<u64>,
    pub bytes_before: u64,
    pub bytes_after: u64,
}

/// What a run would do, worked out from the header alone.
#[derive(Debug)]
pub struct Plan {
    pub src: PathBuf,
    pub pattern: String,
    pub from: Dtype,
    pub to: Dtype,
    header: Header,
    entries: Vec<TensorEntry>,
    /// The tensors to change, in file order.
    pub items: Vec<Item>,
    /// Matched tensors that are in `to` already.
    pub already: Vec<String>,
    /// Matched tensors of some other dtype, which are left alone.
    pub other: Vec<(String, String)>,
    pub src_file_bytes: u64,
}

impl Plan {
    pub fn bytes_saved(&self) -> u64 {
        self.items
            .iter()
            .map(|i| i.bytes_before.saturating_sub(i.bytes_after))
            .sum()
    }

    /// Size of the new file, give or take the padding between tensors.
    pub fn out_file_bytes(&self) -> u64 {
        self.src_file_bytes.saturating_sub(self.bytes_saved())
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }
}

/// Finds what `pattern` selects in `src` and checks that it can be done.
pub fn plan(src: &Path, pattern: &str, from: Dtype, to: Dtype) -> Result<Plan, RequantError> {
    if !SUPPORTED.contains(&(from, to)) {
        return Err(RequantError::Unsupported {
            from: from.as_str(),
            to: to.as_str(),
            steps: SUPPORTED
                .iter()
                .map(|(f, t)| format!("{} -> {}", f.as_str(), t.as_str()))
                .collect::<Vec<_>>()
                .join(", "),
        });
    }
    let header = sdx::read_header(src)?;
    let entries = header.tensors();
    let src_file_bytes = std::fs::metadata(src).map_err(io(src))?.len();
    let blob_bytes = src_file_bytes.saturating_sub(header.data_offset);
    let n_listed = header.json["tensors"].as_array().map_or(0, Vec::len);
    if entries.len() != n_listed {
        return Err(RequantError::BadTensor {
            name: "<tensors>".into(),
            reason: "an entry of the tensor list is incomplete".into(),
        });
    }

    let (mut items, mut already, mut other) = (Vec::new(), Vec::new(), Vec::new());
    let mut matched = 0;
    for e in &entries {
        if !matches(pattern, &e.name) {
            continue;
        }
        matched += 1;
        if e.dtype == to.as_str() {
            already.push(e.name.clone());
            continue;
        }
        if e.dtype != from.as_str() {
            other.push((e.name.clone(), e.dtype.clone()));
            continue;
        }
        let bad = |reason: String| RequantError::BadTensor {
            name: e.name.clone(),
            reason,
        };
        if e.shape.len() != 2 {
            return Err(bad(format!("shape {:?} is not [out, in]", e.shape)));
        }
        let after = to.tensor_bytes(&e.shape).ok_or_else(|| {
            bad(format!(
                "shape {:?} does not fit {}: `in` must be a multiple of {GROUP}",
                e.shape,
                to.as_str()
            ))
        })?;
        if from.tensor_bytes(&e.shape) != Some(e.bytes) {
            return Err(bad(format!(
                "{} bytes do not match shape {:?} of {}",
                e.bytes,
                e.shape,
                from.as_str()
            )));
        }
        if e.offset
            .checked_add(e.bytes)
            .is_none_or(|end| end > blob_bytes)
        {
            return Err(bad("lies beyond the end of the file".into()));
        }
        items.push(Item {
            name: e.name.clone(),
            shape: e.shape.clone(),
            bytes_before: e.bytes,
            bytes_after: after,
        });
    }
    if matched == 0 {
        return Err(RequantError::NoMatch {
            pattern: pattern.into(),
            file: src.into(),
        });
    }
    if items.is_empty() && already.is_empty() {
        let mut kinds: Vec<&str> = other.iter().map(|(_, d)| d.as_str()).collect();
        kinds.sort_unstable();
        kinds.dedup();
        return Err(RequantError::NoneOfKind {
            pattern: pattern.into(),
            file: src.into(),
            matched,
            from: from.as_str(),
            found: kinds.join(", "),
        });
    }
    if items.is_empty() {
        return Err(RequantError::NoneOfKind {
            pattern: pattern.into(),
            file: src.into(),
            matched,
            from: from.as_str(),
            found: format!("{} already", to.as_str()),
        });
    }
    Ok(Plan {
        src: src.into(),
        pattern: pattern.into(),
        from,
        to,
        header,
        entries,
        items,
        already,
        other,
        src_file_bytes,
    })
}

/// Free bytes on the disk that holds `dir`; `None` if the system does not say.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    let s = rustix::fs::statvfs(dir).ok()?;
    Some(s.f_bavail.saturating_mul(s.f_frsize))
}

/// What to check about the place the new file goes to; the same checks `run` makes before it
/// writes anything.
pub fn check_output(plan: &Plan, out: &Path, disk_margin: u64) -> Result<(), RequantError> {
    check_target(out, plan.out_file_bytes(), disk_margin)
}

/// The same for any new file of `bytes`.
pub(crate) fn check_target(out: &Path, bytes: u64, disk_margin: u64) -> Result<(), RequantError> {
    let dir = out_dir(out);
    if out.extension().is_none_or(|e| e != "sdx") || !dir.is_dir() {
        return Err(RequantError::BadOutput(out.into()));
    }
    if std::fs::symlink_metadata(out).is_ok() {
        return Err(RequantError::Exists(out.into()));
    }
    let need = bytes.saturating_add(disk_margin);
    match free_bytes(&dir) {
        Some(free) if free < need => Err(RequantError::DiskSpace {
            dir,
            need: gib(need),
            margin: gib(disk_margin),
            free: gib(free),
        }),
        _ => Ok(()),
    }
}

pub(crate) fn out_dir(out: &Path) -> PathBuf {
    out.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf()
}

/// How one tensor came out.
#[derive(Debug, Clone)]
pub struct TensorReport {
    pub item: Item,
    pub quality: Quality,
}

#[derive(Debug)]
pub struct Report {
    pub out: PathBuf,
    pub tensors: Vec<TensorReport>,
    /// All changed tensors together.
    pub quality: Quality,
    pub bytes_saved: u64,
    pub out_file_bytes: u64,
}

/// The header of the new file: the old one without its tensors, and the step recorded.
fn base_header(plan: &Plan) -> Result<Map<String, Value>, RequantError> {
    let bad = |reason: &str| RequantError::BadTensor {
        name: "<header>".into(),
        reason: reason.into(),
    };
    let Value::Object(mut base) = plan.header.json.clone() else {
        return Err(bad("the header is not an object"));
    };
    base.remove("tensors");
    let metadata = base.entry("metadata").or_insert_with(|| json!({}));
    let metadata = metadata
        .as_object_mut()
        .ok_or_else(|| bad("metadata is not an object"))?;
    let steps = metadata.entry("requantized").or_insert_with(|| json!([]));
    let steps = steps
        .as_array_mut()
        .ok_or_else(|| bad("metadata.requantized is not an array"))?;
    steps.push(json!({
        "from": plan.from.as_str(),
        "pattern": plan.pattern,
        "rule": "least-squares scale search",
        "source_file": plan.src.file_name().map(|n| n.to_string_lossy()),
        "tensors": plan.items.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(),
        "to": plan.to.as_str(),
    }));
    Ok(base)
}

/// The new file's tokenizer files, when it goes to another directory than the old one: the
/// header names them and the loader looks for them next to the `.sdx`.
pub(crate) fn copy_tokenizer_files(
    src: &Path,
    header: &Header,
    out: &Path,
) -> Result<(), RequantError> {
    let (Some(from_dir), Some(to_dir)) = (src.parent(), out.parent()) else {
        return Ok(());
    };
    let canon = |p: &Path| {
        std::fs::canonicalize(if p.as_os_str().is_empty() {
            Path::new(".")
        } else {
            p
        })
    };
    if canon(from_dir).map_err(io(from_dir))? == canon(to_dir).map_err(io(to_dir))? {
        return Ok(());
    }
    let files = header.json["tokenizer"]["files"].as_array();
    for name in files.into_iter().flatten().filter_map(Value::as_str) {
        if name.contains('/') || name == ".." {
            continue;
        }
        let (from, to) = (from_dir.join(name), to_dir.join(name));
        if from.is_file() && !to.exists() {
            std::fs::copy(&from, &to).map_err(io(&to))?;
        }
    }
    Ok(())
}

/// Makes `tmp` the file `out` without ever replacing one that is there.
pub(crate) fn publish(tmp: &Path, out: &Path) -> Result<(), RequantError> {
    match std::fs::hard_link(tmp, out) {
        Ok(()) => {
            let _ = std::fs::remove_file(tmp);
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(RequantError::Exists(out.into()))
        }
        // A disk without hard links: look, then rename.
        Err(_) if std::fs::symlink_metadata(out).is_ok() => Err(RequantError::Exists(out.into())),
        Err(_) => std::fs::rename(tmp, out).map_err(io(out)),
    }
}

/// Writes the new file. The data goes to a temporary file in the same directory and is renamed
/// at the end, so a run that stops leaves nothing under the final name. `progress` is called
/// after every changed tensor.
pub fn run(
    plan: &Plan,
    out: &Path,
    threads: usize,
    disk_margin: u64,
    progress: &mut dyn FnMut(&TensorReport),
) -> Result<Report, RequantError> {
    check_output(plan, out, disk_margin)?;
    let base = base_header(plan)?;
    let specs = plan
        .entries
        .iter()
        .map(|e| {
            let dtype = if plan.items.iter().any(|i| i.name == e.name) {
                plan.to
            } else {
                Dtype::from_name(&e.dtype).ok_or_else(|| RequantError::BadTensor {
                    name: e.name.clone(),
                    reason: format!("dtype '{}' is not known to this version", e.dtype),
                })?
            };
            Ok(TensorSpec {
                name: e.name.clone(),
                dtype,
                shape: e.shape.clone(),
            })
        })
        .collect::<Result<Vec<_>, RequantError>>()?;

    let file = std::fs::File::open(&plan.src).map_err(io(&plan.src))?;
    // Eight GB read once: the system's cache has better uses for the memory.
    let _ = rustix::fs::fcntl_nocache(&file, true);
    let data_offset = plan.header.data_offset;

    let dir = out_dir(out);
    let name = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = dir.join(format!(".{name}.requantize-{}.tmp", std::process::id()));

    let mut reports = Vec::new();
    let mut next = 0_usize;
    let written = sdx::write_streaming::<RequantError, _>(&tmp, &base, &specs, |spec| {
        let entry = plan
            .entries
            .get(next)
            .filter(|e| e.name == spec.name)
            .ok_or_else(|| RequantError::BadTensor {
                name: spec.name.clone(),
                reason: "tensors came in another order than they were planned".into(),
            })?;
        next += 1;
        let mut buf = vec![0_u8; entry.bytes as usize];
        file.read_exact_at(&mut buf, data_offset + entry.offset)
            .map_err(io(&plan.src))?;
        let Some(item) = plan.items.iter().find(|i| i.name == entry.name) else {
            return Ok(buf);
        };
        let (rows, cols) = (item.shape[0] as usize, item.shape[1] as usize);
        let (bytes, quality) =
            q8_0_to_q5_0(&buf, rows, cols, threads).map_err(|source| RequantError::Quant {
                name: item.name.clone(),
                source,
            })?;
        let report = TensorReport {
            item: item.clone(),
            quality,
        };
        progress(&report);
        reports.push(report);
        Ok(bytes)
    });
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    let published =
        publish(&tmp, out).and_then(|()| copy_tokenizer_files(&plan.src, &plan.header, out));
    if let Err(e) = published {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    let mut quality = Quality::default();
    for r in &reports {
        quality.add(&r.quality);
    }
    let out_file_bytes = std::fs::metadata(out).map_err(io(out))?.len();
    Ok(Report {
        out: out.into(),
        tensors: reports,
        quality,
        bytes_saved: plan.bytes_saved(),
        out_file_bytes,
    })
}

#[cfg(test)]
mod tests;
