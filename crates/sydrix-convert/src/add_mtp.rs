//! Adds the MTP block of a GGUF file to a converted model, as a new file. The makers of GGUF files
//! publish the block, if at all, in files of their own whose other tensors are quantized in another
//! way. Here the model stays what it was, byte for byte, and so do its answers and what was
//! calibrated for it; only the block (arch-descriptor.md §4.1) comes from the GGUF file.

use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::convert::{ConvertError, Part};
use crate::requantize::{RequantError, check_target, copy_tokenizer_files, out_dir, publish};
use crate::sdx::{self, Dtype, Header, ReadError, TensorEntry, TensorSpec, WriteError};

const BLOCK: &str = "mtp.";
/// Stored as it is in every GGUF file of a model, however its matrices are quantized.
const SAME_IN_BOTH: &str = "output_norm";

#[derive(Debug, thiserror::Error)]
pub enum AddMtpError {
    #[error(transparent)]
    Gguf(#[from] ConvertError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error(transparent)]
    File(#[from] RequantError),
    #[error("{0} has an MTP block already")]
    HasOne(PathBuf),
    #[error("{0} has no MTP block")]
    HasNone(PathBuf),
    #[error("{gguf} is not a file of the same model: {why}")]
    OtherModel { gguf: PathBuf, why: String },
    #[error("{path}: {reason}")]
    Damaged { path: PathBuf, reason: String },
}

/// What a run would do; the files have been looked at, and fit together.
pub struct Plan {
    pub src: PathBuf,
    pub gguf: PathBuf,
    header: Header,
    entries: Vec<TensorEntry>,
    part: Part,
    src_file_bytes: u64,
}

impl Plan {
    /// The tensors that are added.
    pub fn added(&self) -> impl Iterator<Item = &TensorSpec> {
        let specs = self.part.specs.iter();
        specs.filter(|s| s.name.starts_with(BLOCK))
    }

    pub fn bytes_added(&self) -> u64 {
        self.added()
            .filter_map(|s| s.dtype.tensor_bytes(&s.shape))
            .sum()
    }

    /// Size of the new file, give or take the padding between tensors.
    pub fn out_file_bytes(&self) -> u64 {
        self.src_file_bytes + self.bytes_added()
    }

    pub fn src_file_bytes(&self) -> u64 {
        self.src_file_bytes
    }

    pub fn tensor_count(&self) -> usize {
        self.entries.len()
    }
}

/// Where two descriptions differ in something that both of them say; what only one says is a
/// default that was not written at some time.
fn difference(a: &Value, b: &Value, at: &str) -> Option<String> {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => a
            .iter()
            .find_map(|(k, v)| difference(v, b.get(k)?, &format!("{at}.{k}"))),
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => a
            .iter()
            .zip(b)
            .enumerate()
            .find_map(|(i, (x, y))| difference(x, y, &format!("{at}[{i}]"))),
        _ if a == b => None,
        _ => Some(format!("{at} is {a} in one and {b} in the other")),
    }
}

fn read_tensor(
    path: &Path,
    file: &std::fs::File,
    header: &Header,
    entry: &TensorEntry,
) -> Result<Vec<u8>, AddMtpError> {
    let mut bytes = vec![0_u8; entry.bytes as usize];
    file.read_exact_at(&mut bytes, header.data_offset + entry.offset)
        .map_err(|source| RequantError::Io {
            path: path.into(),
            source,
        })?;
    Ok(bytes)
}

fn open(path: &Path) -> Result<std::fs::File, AddMtpError> {
    Ok(
        std::fs::File::open(path).map_err(|source| RequantError::Io {
            path: path.into(),
            source,
        })?,
    )
}

/// Looks at both files and checks that the one's block belongs to the other's model.
pub fn plan(src: &Path, gguf: &Path) -> Result<Plan, AddMtpError> {
    let header = sdx::read_header(src)?;
    let entries = header.tensors();
    if header.json["tensors"].as_array().map_or(0, Vec::len) != entries.len() {
        return Err(AddMtpError::Damaged {
            path: src.into(),
            reason: "an entry of the tensor list is incomplete".into(),
        });
    }
    if entries.iter().any(|e| e.name.starts_with(BLOCK)) {
        return Err(AddMtpError::HasOne(src.into()));
    }
    let part = Part::open(gguf, &[BLOCK, SAME_IN_BOTH])?;
    if part.arch["heads"]["mtp"].is_null() {
        return Err(AddMtpError::HasNone(gguf.into()));
    }
    let other = |why| AddMtpError::OtherModel {
        gguf: gguf.into(),
        why,
    };
    let trunk = |arch: &Value| {
        let mut arch = arch.clone();
        if let Some(a) = arch.as_object_mut() {
            a.remove("heads");
            a.remove("context_length"); // published with several limits
        }
        arch
    };
    if let Some(why) = difference(&trunk(&header.json["arch"]), &trunk(&part.arch), "arch") {
        return Err(other(why));
    }
    let file = open(src)?;
    let norm = entries.iter().find(|e| e.name == SAME_IN_BOTH);
    let norm = norm.ok_or_else(|| other(format!("no '{SAME_IN_BOTH}' to compare")))?;
    if read_tensor(src, &file, &header, norm)? != part.bytes_of(SAME_IN_BOTH)? {
        return Err(other(format!("its '{SAME_IN_BOTH}' has other values")));
    }
    Ok(Plan {
        src: src.into(),
        gguf: gguf.into(),
        src_file_bytes: std::fs::metadata(src)
            .map_err(|source| RequantError::Io {
                path: src.into(),
                source,
            })?
            .len(),
        header,
        entries,
        part,
    })
}

pub fn check_output(plan: &Plan, out: &Path, disk_margin: u64) -> Result<(), AddMtpError> {
    Ok(check_target(out, plan.out_file_bytes(), disk_margin)?)
}

/// The header of the new file: the old one with the block in it and where that came from.
fn base_header(plan: &Plan) -> Result<Map<String, Value>, AddMtpError> {
    let mut json = plan.header.json.clone();
    json["arch"]["heads"] = plan.part.arch["heads"].clone();
    let file = plan.gguf.file_name().map(|n| n.to_string_lossy());
    json["metadata"]["mtp_source"] = json!({ "file": file });
    let Value::Object(mut base) = json else {
        return Err(AddMtpError::Damaged {
            path: plan.src.clone(),
            reason: "the header is not an object".into(),
        });
    };
    base.remove("tensors");
    Ok(base)
}

/// Writes the new file, and gives its size. It appears under its name when it is complete.
pub fn run(plan: &Plan, out: &Path, disk_margin: u64) -> Result<u64, AddMtpError> {
    check_output(plan, out, disk_margin)?;
    let base = base_header(plan)?;
    let mut specs = Vec::with_capacity(plan.entries.len());
    for e in &plan.entries {
        specs.push(TensorSpec {
            name: e.name.clone(),
            dtype: Dtype::from_name(&e.dtype).ok_or_else(|| AddMtpError::Damaged {
                path: plan.src.clone(),
                reason: format!("dtype '{}' is not known to this version", e.dtype),
            })?,
            shape: e.shape.clone(),
        });
    }
    specs.extend(plan.added().cloned());

    let file = open(&plan.src)?;
    let _ = rustix::fs::fcntl_nocache(&file, true); // read once
    let name = out
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = out_dir(out).join(format!(".{name}.add-mtp-{}.tmp", std::process::id()));
    let mut old = plan.entries.iter();
    let written =
        sdx::write_streaming::<AddMtpError, _>(&tmp, &base, &specs, |spec| match old.next() {
            Some(e) => read_tensor(&plan.src, &file, &plan.header, e),
            None => Ok(plan.part.bytes_of(&spec.name)?),
        });
    let done = written.and_then(|_| {
        publish(&tmp, out)?;
        Ok(copy_tokenizer_files(&plan.src, &plan.header, out)?)
    });
    if let Err(e) = done {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    let size = std::fs::metadata(out).map_err(|source| RequantError::Io {
        path: out.into(),
        source,
    })?;
    Ok(size.len())
}
