//! Family-agnostic conversion pipeline: snapshot -> ArchPlan -> checked, fused, converted
//! tensors -> `.sdx` (sdx-format.md §2.5).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::arch::{self, ArchError, ArchPlan, OutTensor};
use crate::dtype::{self, DtypeError, F16Stats};
use crate::sdx::{self, Dtype, TensorSpec, WriteError};
use crate::source::{HfSnapshot, SourceError, WeightSet};

/// Storage choice for 2-D tensors (1-D tensors are always f32, §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quant {
    F16,
}

impl Quant {
    pub const fn as_str(self) -> &'static str {
        match self {
            Quant::F16 => "f16",
        }
    }

    const fn matrix_dtype(self) -> Dtype {
        match self {
            Quant::F16 => Dtype::F16,
        }
    }
}

/// Tokenizer files copied next to the `.sdx` (sdx-format.md §2.2 `tokenizer`), if present.
const TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
];

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error(transparent)]
    Source(#[from] SourceError),
    #[error(transparent)]
    Arch(#[from] ArchError),
    #[error(transparent)]
    Write(#[from] WriteError),
    #[error("tensor '{tensor}': {source}")]
    Dtype { tensor: String, source: DtypeError },
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("config.json is not valid JSON: {0}")]
    ConfigJson(serde_json::Error),
    #[error("{0}")]
    Check(String),
}

#[derive(Debug, Clone)]
pub struct ConvertOptions {
    pub snapshot: HfSnapshot,
    /// Sydrix model id written to the header (e.g. `qwen3-0.6b`).
    pub model_id: String,
    pub quant: Quant,
    /// Output `.sdx` path; tokenizer files go to the same directory.
    pub out_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct ConvertReport {
    pub out_path: PathBuf,
    pub tensors: usize,
    pub file_bytes: u64,
    pub f16: F16Stats,
    pub tokenizer_files: Vec<String>,
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> ConvertError + '_ {
    move |source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Checks the plan against the actual weights before anything is written: every planned source
/// exists with a matching shape, every source tensor is used exactly once (an unmapped tensor
/// means the family module misunderstands this checkpoint), and dropped duplicates really are
/// bit-identical.
fn check_plan(plan: &ArchPlan, weights: &WeightSet) -> Result<(), ConvertError> {
    let mut used = BTreeSet::new();
    for out in &plan.tensors {
        let mut rows = 0_u64;
        for name in &out.sources {
            if !used.insert(name.as_str()) {
                return Err(ConvertError::Check(format!("source '{name}' used twice")));
            }
            let src = weights.get(name).ok_or_else(|| {
                ConvertError::Check(format!("'{}' needs missing source '{name}'", out.name))
            })?;
            let shape: Vec<u64> = src.shape.iter().map(|&d| d as u64).collect();
            if shape.len() != out.shape.len() || shape[1..] != out.shape[1..] {
                return Err(ConvertError::Check(format!(
                    "'{}': source '{name}' has shape {shape:?}, incompatible with {:?}",
                    out.name, out.shape
                )));
            }
            rows += shape[0];
        }
        if rows != out.shape[0] {
            return Err(ConvertError::Check(format!(
                "'{}': sources stack to {rows} rows, config implies {}",
                out.name, out.shape[0]
            )));
        }
    }
    for (dup, original) in &plan.dropped_duplicates {
        let Some(d) = weights.get(dup) else { continue };
        let o = weights
            .get(original)
            .ok_or_else(|| ConvertError::Check(format!("missing '{original}'")))?;
        if d.dtype != o.dtype || d.shape != o.shape || d.data != o.data {
            return Err(ConvertError::Check(format!(
                "'{dup}' is expected to equal '{original}' (tied) but differs"
            )));
        }
        used.insert(dup.as_str());
    }
    let unused: Vec<&str> = weights.names().filter(|n| !used.contains(n)).collect();
    if !unused.is_empty() {
        return Err(ConvertError::Check(format!(
            "{} source tensor(s) not mapped, e.g. {:?}",
            unused.len(),
            &unused[..unused.len().min(5)]
        )));
    }
    Ok(())
}

fn produce(
    out: &OutTensor,
    dtype: Dtype,
    weights: &WeightSet,
    stats: &mut F16Stats,
) -> Result<Vec<u8>, ConvertError> {
    let mut bytes = Vec::new();
    for name in &out.sources {
        let src = weights
            .get(name)
            .ok_or_else(|| ConvertError::Check(format!("missing source '{name}'")))?;
        let tag = |source| ConvertError::Dtype {
            tensor: out.name.clone(),
            source,
        };
        // Row-major [out, in] sources stack along dim 0 by plain concatenation.
        match dtype {
            Dtype::F32 => dtype::append_f32(src.dtype, src.data, &mut bytes).map_err(tag)?,
            Dtype::F16 => dtype::append_f16(src.dtype, src.data, &mut bytes, stats).map_err(tag)?,
            Dtype::Q8G128 | Dtype::Q4G64 => {
                return Err(ConvertError::Check(format!(
                    "{} is not implemented yet (P1.6)",
                    dtype.as_str()
                )));
            }
        }
    }
    Ok(bytes)
}

fn read_config(dir: &Path) -> Result<Value, ConvertError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(io(&path))?;
    serde_json::from_str(&text).map_err(ConvertError::ConfigJson)
}

/// Converts one snapshot. Output is deterministic: same snapshot + options + converter version
/// give a byte-identical file (§2.5).
pub fn convert(opts: &ConvertOptions) -> Result<ConvertReport, ConvertError> {
    let dir = &opts.snapshot.dir;
    let plan = arch::plan(&read_config(dir)?)?;
    let weights = WeightSet::open(dir)?;
    check_plan(&plan, &weights)?;

    let specs: Vec<TensorSpec> = plan
        .tensors
        .iter()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            dtype: if t.shape.len() == 1 {
                Dtype::F32
            } else {
                opts.quant.matrix_dtype()
            },
            shape: t.shape.clone(),
        })
        .collect();

    let tokenizer_files: Vec<String> = TOKENIZER_FILES
        .iter()
        .filter(|f| dir.join(f).is_file())
        .map(|f| (*f).to_string())
        .collect();

    let mut header = Map::new();
    header.insert("format".into(), json!("sdx"));
    header.insert("model_id".into(), json!(opts.model_id));
    header.insert(
        "converter".into(),
        json!({"name": "sydrix-convert", "version": env!("CARGO_PKG_VERSION")}),
    );
    header.insert(
        "source".into(),
        json!({
            "kind": "hf",
            "id": opts.snapshot.repo_id.clone().unwrap_or_else(|| {
                dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
            }),
            "revision": opts.snapshot.revision,
        }),
    );
    header.insert("arch".into(), plan.arch.clone());
    header.insert(
        "tokenizer".into(),
        json!({"embedded": false, "files": tokenizer_files}),
    );
    header.insert("metadata".into(), json!({"quant": opts.quant.as_str()}));

    let out_dir = opts
        .out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(out_dir).map_err(io(out_dir))?;

    let mut stats = F16Stats::default();
    let by_name = |name: &str| plan.tensors.iter().find(|t| t.name == name);
    sdx::write_streaming::<ConvertError, _>(&opts.out_path, &header, &specs, |spec| {
        let out = by_name(&spec.name)
            .ok_or_else(|| ConvertError::Check(format!("unplanned tensor '{}'", spec.name)))?;
        let mut tensor_stats = F16Stats::default();
        let bytes = produce(out, spec.dtype, &weights, &mut tensor_stats)?;
        stats.add(&tensor_stats);
        Ok(bytes)
    })?;

    for f in &tokenizer_files {
        let (from, to) = (dir.join(f), out_dir.join(f));
        // Not fs::copy: hub-cache blobs are read-only and copy() keeps that mode, which would
        // make the next conversion into this directory fail to overwrite the file.
        let data = std::fs::read(&from).map_err(io(&from))?;
        match std::fs::remove_file(&to) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(io(&to)(e)),
            _ => {}
        }
        std::fs::write(&to, data).map_err(io(&to))?;
    }

    let file_bytes = std::fs::metadata(&opts.out_path)
        .map_err(io(&opts.out_path))?
        .len();
    Ok(ConvertReport {
        out_path: opts.out_path.clone(),
        tensors: specs.len(),
        file_bytes,
        f16: stats,
        tokenizer_files,
    })
}
