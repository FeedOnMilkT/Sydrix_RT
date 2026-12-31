//! Family-agnostic conversion pipeline: one GGUF file -> ArchPlan -> checked, fused, re-laid
//! out tensors -> `.sdx` (sdx-format.md §2.5). Only quantized models are converted (ADR-002,
//! ADR-004): every value is kept bit-exact.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::arch::{self, ArchError, ArchPlan, OutTensor, RowRuns};
use crate::dtype::{self, DtypeError};
use crate::sdx::{self, Dtype, TENSOR_ALIGNMENT, TensorSpec, WriteError, align_up};
use crate::source::{HfSnapshot, SourceError, SourceTensor, SrcType, WeightSet};

/// Tokenizer files copied next to the `.sdx` (sdx-format.md §2.2 `tokenizer`), if present.
const TOKENIZER_FILES: &[&str] = &[
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
];

mod dry_run;

pub use dry_run::{DryRun, Plan, TypeCount, Unsupported, dry_run};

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
    /// The repo holding the GGUF file.
    pub snapshot: HfSnapshot,
    /// File name of the GGUF file inside `snapshot` (one repo holds one file per quant).
    pub gguf_file: String,
    /// Repo to take tokenizer files from instead of `snapshot` (GGUF repos rarely ship
    /// tokenizer.json). When it has a config.json, its ArchDescriptor must match the converted
    /// one, which catches pairing a GGUF with the wrong base model.
    pub tokenizer_from: Option<HfSnapshot>,
    /// Sydrix model id written to the header (e.g. `qwen3-0.6b`).
    pub model_id: String,
    /// Output `.sdx` path; tokenizer files go to the same directory.
    pub out_path: PathBuf,
    /// Keep only the first N layers and drop the MTP head: a small model with the same
    /// architecture for golden tests of models that do not fit in memory (ADR-003). Weights of
    /// the dropped layers are ignored, so this is for test files only.
    pub max_layers: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ConvertReport {
    pub out_path: PathBuf,
    /// `metadata.quant`: the GGUF file's quant label such as `Q4_K_M`.
    pub quant: String,
    pub tensors: usize,
    pub file_bytes: u64,
    pub tokenizer_files: Vec<String>,
}

fn io(path: &Path) -> impl FnOnce(std::io::Error) -> ConvertError + '_ {
    move |source| ConvertError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// The shape of a source tensor as compared with the planned output. A plain tensor may come
/// from a source with extra singleton dims (GGUF stores a conv kernel as `[c, 1, k]` and a
/// per-head scalar as `[h, 1]`); they are dropped. A vector is its source's values in order.
fn source_shape(out: &OutTensor, shape: &[usize]) -> Vec<u64> {
    if out.shape.len() == 1 {
        return vec![shape.iter().map(|&d| d as u64).product()];
    }
    let keep_all = out.groups > 1 || shape.len() <= out.shape.len();
    shape
        .iter()
        .filter(|&&d| keep_all || d != 1)
        .map(|&d| d as u64)
        .collect()
}

/// What a plan and a checkpoint say about each other. Every fault is listed, not only the
/// first, so that someone who brings a model of their own sees all that is missing in one run.
#[derive(Debug, Default, Clone)]
pub struct PlanFindings {
    /// Why the plan cannot be used with these weights: a source that is missing, a shape that
    /// does not fit, rows used twice or not at all, a tied tensor that differs from its twin.
    pub faults: Vec<String>,
    /// Source tensors that no output tensor takes (the family module does not know them).
    pub unmapped: Vec<String>,
    /// Dropped duplicates whose bytes are not in the file (a file that ends early): they could
    /// not be compared with their twins.
    pub not_compared: Vec<String>,
}

/// Looks at the plan against the weights: every planned source exists with a matching shape,
/// every row of every source tensor is used exactly once (an unmapped tensor means the family
/// module misunderstands this checkpoint), and dropped duplicates really are bit-identical.
/// Reads shapes and types only, except to compare duplicates.
pub fn find_faults(plan: &ArchPlan, weights: &WeightSet) -> PlanFindings {
    let mut found = PlanFindings::default();
    let mut used = BTreeSet::new();
    let mut picked: BTreeMap<&str, Vec<bool>> = BTreeMap::new(); // which rows are used
    for out in &plan.tensors {
        let mut rows = 0_u64;
        let mut sound = true;
        for (idx, name) in out.sources.iter().enumerate() {
            let runs = out.picked_rows(idx);
            let first_use = used.insert(name.as_str());
            if !first_use && (runs.is_none() || !picked.contains_key(name.as_str())) {
                found.faults.push(format!("source '{name}' used twice"));
                sound = false;
                continue;
            }
            let Some((_, src_shape)) = weights.info(name) else {
                found
                    .faults
                    .push(format!("'{}' needs missing source '{name}'", out.name));
                sound = false;
                continue;
            };
            let shape = source_shape(out, src_shape);
            let grouped = out.is_grouped(idx);
            // Grouped sources are `[groups, r, in]` stacks that contribute `groups * r` rows.
            let fits = if !grouped {
                shape.len() == out.shape.len() && shape[1..] == out.shape[1..]
            } else {
                out.shape.len() == 2
                    && shape.len() == 3
                    && shape[0] == out.groups
                    && shape[2] == out.shape[1]
            };
            if !fits {
                found.faults.push(format!(
                    "'{}': source '{name}' has shape {shape:?}, incompatible with {:?} \
                     ({} group(s))",
                    out.name, out.shape, out.groups
                ));
                sound = false;
                continue;
            }
            rows += if grouped {
                shape[0] * shape[1]
            } else if let Some(runs) = runs {
                let mut bad = |what| {
                    found
                        .faults
                        .push(format!("'{}': {runs:?} of '{name}' {what}", out.name));
                };
                let taken = picked
                    .entry(name)
                    .or_insert_with(|| vec![false; shape[0] as usize]);
                let Some(ranges) = runs.ranges(shape[0]) else {
                    bad("do not fit");
                    sound = false;
                    continue;
                };
                let mut count = 0;
                for row in ranges.flatten() {
                    if std::mem::replace(&mut taken[row as usize], true) {
                        bad("are used twice");
                        sound = false;
                        break;
                    }
                    count += 1;
                }
                count
            } else {
                shape[0]
            };
        }
        if sound && rows != out.shape[0] {
            found.faults.push(format!(
                "'{}': sources stack to {rows} rows, config implies {}",
                out.name, out.shape[0]
            ));
        }
    }
    for (name, rows) in &picked {
        if rows.contains(&false) {
            found
                .faults
                .push(format!("'{name}': some rows are not used"));
        }
    }
    for (dup, original) in &plan.dropped_duplicates {
        if weights.info(dup).is_none() {
            continue;
        }
        if weights.info(original).is_none() {
            found.faults.push(format!("missing '{original}'"));
            continue;
        }
        used.insert(dup.as_str());
        match (weights.get(dup), weights.get(original)) {
            (Some(d), Some(o)) => {
                if d.dtype != o.dtype || d.shape != o.shape || d.data != o.data {
                    found.faults.push(format!(
                        "'{dup}' is expected to equal '{original}' (tied) but differs"
                    ));
                }
            }
            _ => found.not_compared.push(dup.clone()),
        }
    }
    found.unmapped = weights
        .names()
        .filter(|n| !used.contains(n))
        .map(str::to_string)
        .collect();
    found
}

/// [`find_faults`] before anything is written: the first fault is an error, and so are unmapped
/// sources, unless `truncated` drops layers on purpose.
fn check_plan(plan: &ArchPlan, weights: &WeightSet, truncated: bool) -> Result<(), ConvertError> {
    let found = find_faults(plan, weights);
    if let Some(fault) = found.faults.into_iter().next() {
        return Err(ConvertError::Check(fault));
    }
    let unused = &found.unmapped;
    if !unused.is_empty() && !truncated {
        return Err(ConvertError::Check(format!(
            "{} source tensor(s) not mapped, e.g. {:?}",
            unused.len(),
            &unused[..unused.len().min(5)]
        )));
    }
    Ok(())
}

/// The stored dtype of one source matrix: its own GGUF quantization, kept bit-exact, as the
/// GGUF table in `dtype` maps it. F16 matrices (occasionally left unquantized inside quantized
/// files) are copied as f16; BF16 / F32 matrices mean a float model, which is not converted
/// (ADR-004).
fn matrix_dtype(name: &str, src: SrcType) -> Result<Dtype, ConvertError> {
    dtype::dtype_of_source(src).ok_or_else(|| match src {
        SrcType::BF16 | SrcType::F32 => ConvertError::Check(format!(
            "'{name}': {src} matrix — float models are not supported, use a quantized GGUF \
             (ADR-004)"
        )),
        other => {
            let supported: Vec<String> = dtype::stored_sources().map(|s| s.to_string()).collect();
            ConvertError::Check(format!(
                "'{name}': source type {other} is not supported yet (so far: {})",
                supported.join(", ")
            ))
        }
    })
}

/// A source tensor, or the rows of it that count.
#[derive(Clone)]
struct Source {
    name: String,
    rows: Option<RowRuns>,
}

fn sources_of(t: &OutTensor) -> Vec<Source> {
    t.sources
        .iter()
        .enumerate()
        .map(|(idx, name)| Source {
            name: name.clone(),
            rows: t.picked_rows(idx),
        })
        .collect()
}

/// One tensor as written to the file: a planned output tensor, or a row part of one.
struct Segment {
    name: String,
    dtype: Dtype,
    shape: Vec<u64>,
    sources: Vec<Source>,
    /// See [`OutTensor::groups`].
    groups: u64,
    /// See [`OutTensor::tail`].
    tail: usize,
}

/// Splits the planned tensors into what is written. 1-D tensors are f32. A matrix whose sources
/// all store as the same dtype is one tensor; otherwise (e.g. Q4_K_M: Q/K in Q4_K, V in Q6_K)
/// each run of consecutive same-dtype sources becomes a row part `<name>.part<k>`
/// (arch-descriptor.md §5) — no source is ever re-quantized to make the types match. Interleaved
/// (expert) tensors are never split: their sources, shared experts included, must share one
/// dtype.
fn segments(plan: &ArchPlan, weights: &WeightSet) -> Result<Vec<Segment>, ConvertError> {
    let mut out = Vec::new();
    for t in &plan.tensors {
        if t.shape.len() == 1 {
            out.push(Segment {
                name: t.name.clone(),
                dtype: Dtype::F32,
                shape: t.shape.clone(),
                sources: sources_of(t),
                groups: 1,
                tail: 0,
            });
            continue;
        }
        if t.full_precision {
            // Only an f32 source is copied as f32; a quantized or bf16 router would need a
            // conversion this converter does not do.
            let all_f32 = t.groups == 1
                && t.sources.iter().all(|n| {
                    weights.info(n).is_some_and(|(dtype, shape)| {
                        dtype == SrcType::F32 && source_shape(t, shape).len() == 2
                    })
                });
            if !all_f32 {
                return Err(ConvertError::Check(format!(
                    "'{}': expected F32 matrix source(s) {:?}",
                    t.name, t.sources
                )));
            }
            out.push(Segment {
                name: t.name.clone(),
                dtype: Dtype::F32,
                shape: t.shape.clone(),
                sources: sources_of(t),
                groups: 1,
                tail: 0,
            });
            continue;
        }
        // (dtype, rows, sources) per run of consecutive sources with the same stored dtype.
        let mut runs: Vec<(Dtype, u64, Vec<Source>)> = Vec::new();
        for (idx, source) in sources_of(t).into_iter().enumerate() {
            let name = &source.name;
            let (src_type, shape) = weights
                .info(name)
                .ok_or_else(|| ConvertError::Check(format!("missing source '{name}'")))?;
            let dtype = matrix_dtype(name, src_type)?;
            let rows = match source.rows {
                _ if t.is_grouped(idx) => (shape[0] * shape[1]) as u64,
                Some(runs) => shape[0] as u64 / runs.step * runs.count,
                None => shape[0] as u64,
            };
            match runs.last_mut() {
                Some((d, r, sources)) if *d == dtype => {
                    *r += rows;
                    sources.push(source);
                }
                _ => runs.push((dtype, rows, vec![source])),
            }
        }
        if t.groups > 1 && runs.len() > 1 {
            return Err(ConvertError::Check(format!(
                "'{}': sources {:?} are stored as different dtypes ({}); interleaved tensors \
                 cannot be split into row parts",
                t.name,
                t.sources,
                runs.iter()
                    .map(|(d, ..)| d.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let single = runs.len() == 1;
        for (k, (dtype, rows, sources)) in runs.into_iter().enumerate() {
            out.push(Segment {
                name: if single {
                    t.name.clone()
                } else {
                    format!("{}.part{k}", t.name)
                },
                dtype,
                shape: vec![rows, t.shape[1]],
                sources,
                groups: t.groups,
                tail: t.tail,
            });
        }
    }
    Ok(out)
}

/// The bytes of one segment. The interleaved sources are cut into `groups` equal runs of whole
/// rows and emitted group by group (source 0's run, source 1's run, ...), so for one group per
/// source this is plain row concatenation; the `tail` sources follow whole.
fn produce(seg: &Segment, weights: &WeightSet) -> Result<Vec<u8>, ConvertError> {
    let tag = |source| ConvertError::Dtype {
        tensor: seg.name.clone(),
        source,
    };
    let sources = seg
        .sources
        .iter()
        .map(|Source { name, .. }| {
            weights
                .get(name)
                .ok_or_else(|| ConvertError::Check(format!("missing source '{name}'")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let groups = seg.groups as usize;
    let mut bytes = Vec::new();
    // Quantized dtypes: one Vec per plane, filled run by run, concatenated at the end.
    let mut planes: Vec<Vec<u8>> = seg
        .dtype
        .planes()
        .map_or_else(Vec::new, |p| vec![Vec::new(); p.bytes.len()]);
    let mut append = |src: &SourceTensor, data: &[u8]| -> Result<(), ConvertError> {
        if seg.dtype == Dtype::F32 {
            return dtype::append_f32(src.dtype, data, &mut bytes).map_err(tag);
        }
        // A matrix must come from the GGUF type this dtype stores losslessly (dtype table).
        if dtype::gguf_source(seg.dtype) != Some(src.dtype) {
            return Err(tag(DtypeError::Unsupported(src.dtype)));
        }
        if seg.dtype.planes().is_some() {
            dtype::split_blocks(seg.dtype, data, &mut planes).map_err(tag)
        } else {
            bytes.extend_from_slice(data); // f16: bit-exact copy, no planes
            Ok(())
        }
    };
    let (stacks, tail) = sources.split_at(sources.len() - seg.tail);
    for group in 0..groups {
        for (src, Source { name, rows }) in stacks.iter().zip(&seg.sources) {
            if let Some(runs) = rows {
                let row = src.data.len() / src.shape[0];
                for r in runs.ranges(src.shape[0] as u64).into_iter().flatten() {
                    append(src, &src.data[r.start as usize * row..r.end as usize * row])?;
                }
                continue;
            }
            let run = src.data.len() / groups;
            let data = src
                .data
                .get(group * run..(group + 1) * run)
                .ok_or_else(|| ConvertError::Check(format!("'{name}': bad group size")))?;
            append(src, data)?;
        }
    }
    for src in tail {
        append(src, src.data)?;
    }
    for plane in planes {
        bytes.resize(align_up(bytes.len() as u64, TENSOR_ALIGNMENT) as usize, 0);
        bytes.extend_from_slice(&plane);
    }
    Ok(bytes)
}

/// The repo that the tokenizer comes from may say what model it is: when it has a config.json,
/// its ArchDescriptor must match the converted one, which catches pairing a GGUF with the wrong
/// base model.
fn compare_with_base(
    base: &HfSnapshot,
    plan: &mut ArchPlan,
    max_layers: Option<u64>,
) -> Result<(), ConvertError> {
    if !base.dir.join("config.json").is_file() {
        return Ok(());
    }
    let mut base_config = read_config(&base.dir)?;
    if let Some(n) = max_layers {
        arch::truncate_layers(&mut base_config, n)?;
    }
    let mut base_arch = arch::plan(&base_config)?.arch;
    // One architecture may be published with several limits; the lowest one is safe.
    let limit = |arch: &Value| arch["context_length"].as_u64();
    if let (Some(a), Some(b)) = (limit(&plan.arch), limit(&base_arch)) {
        plan.arch["context_length"] = a.min(b).into();
        base_arch["context_length"] = a.min(b).into();
    }
    // The configuration of some families does not tell whether a file has the MTP block.
    if base_arch["heads"].get("mtp").is_none() {
        base_arch["heads"]["mtp"] = plan.arch["heads"]["mtp"].clone();
    }
    if base_arch != plan.arch {
        return Err(ConvertError::Check(format!(
            "{} describes a different model than the weights:\n  weights: {}\n  {}: {}",
            repo_id(base),
            plan.arch,
            repo_id(base),
            base_arch
        )));
    }
    Ok(())
}

/// The repo's name for messages and provenance: `Org/Name`, else its directory's name.
fn repo_id(s: &HfSnapshot) -> String {
    s.repo_id.clone().unwrap_or_else(|| {
        s.dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    })
}

fn read_config(dir: &Path) -> Result<Value, ConvertError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(io(&path))?;
    serde_json::from_str(&text)
        .map(arch::text_config)
        .map_err(ConvertError::ConfigJson)
}

/// Where the GGUF file is.
fn gguf_path(opts: &ConvertOptions) -> Result<PathBuf, ConvertError> {
    let file = &opts.gguf_file;
    let path = opts.snapshot.dir.join(file);
    if path.is_file() {
        Ok(path)
    } else {
        Err(ConvertError::Check(format!(
            "{file} is not in {} — fetch it with `scripts/dev hf-fetch <repo> --include '{file}'`",
            opts.snapshot.dir.display()
        )))
    }
}

/// Where the tokenizer files are: the GGUF's repo unless `tokenizer_from` says otherwise.
fn tokenizer_dir(opts: &ConvertOptions) -> &Path {
    opts.tokenizer_from
        .as_ref()
        .map_or(opts.snapshot.dir.as_path(), |s| s.dir.as_path())
}

fn tokenizer_files(dir: &Path) -> Vec<String> {
    TOKENIZER_FILES
        .iter()
        .filter(|f| dir.join(f).is_file())
        .map(|f| (*f).to_string())
        .collect()
}

fn no_tokenizer(dir: &Path) -> ConvertError {
    ConvertError::Check(format!(
        "no tokenizer.json in {} — GGUF repos usually lack one; pass the original HF repo \
         as tokenizer source (CLI: --tokenizer-from)",
        dir.display()
    ))
}

fn specs_of(segments: &[Segment]) -> Vec<TensorSpec> {
    segments
        .iter()
        .map(|s| TensorSpec {
            name: s.name.clone(),
            dtype: s.dtype,
            shape: s.shape.clone(),
        })
        .collect()
}

/// The `.sdx` header without its tensor list.
fn header_of(
    opts: &ConvertOptions,
    arch: &Value,
    quant_label: &str,
    tokenizer_files: &[String],
) -> Map<String, Value> {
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
            "id": repo_id(&opts.snapshot),
            "revision": opts.snapshot.revision,
            "file": opts.gguf_file,
        }),
    );
    header.insert("arch".into(), arch.clone());
    header.insert(
        "tokenizer".into(),
        json!({"embedded": false, "files": tokenizer_files}),
    );
    let mut metadata = json!({"quant": quant_label});
    if let Some(base) = &opts.tokenizer_from {
        metadata["tokenizer_source"] = json!({"id": repo_id(base), "revision": base.revision});
    }
    if let Some(n) = opts.max_layers {
        metadata["max_layers"] = json!(n);
    }
    header.insert("metadata".into(), metadata);
    header
}

/// The tensors of a GGUF file whose names have a prefix, for a file that is made from another one.
pub(crate) struct Part {
    pub arch: Value,
    pub specs: Vec<TensorSpec>,
    weights: WeightSet,
    segments: Vec<Segment>,
}

impl Part {
    /// The whole file has to make sense as a model; only `prefixes` have to be of dtypes that are
    /// stored.
    pub fn open(gguf: &Path, prefixes: &[&str]) -> Result<Self, ConvertError> {
        let (mut weights, header) = WeightSet::open_gguf(gguf)?;
        let mapping = arch::gguf_mapping(&header)?;
        weights.rename(mapping.rename)?;
        let mut plan = arch::plan(&mapping.config)?;
        check_plan(&plan, &weights, false)?;
        plan.tensors
            .retain(|t| prefixes.iter().any(|p| t.name.starts_with(p)));
        let segments = segments(&plan, &weights)?;
        Ok(Self {
            arch: plan.arch,
            specs: specs_of(&segments),
            weights,
            segments,
        })
    }

    pub fn bytes_of(&self, name: &str) -> Result<Vec<u8>, ConvertError> {
        let segment = self.segments.iter().find(|s| s.name == name);
        let missing = || ConvertError::Check(format!("the GGUF file has no '{name}'"));
        produce(segment.ok_or_else(missing)?, &self.weights)
    }
}

/// Converts one snapshot. Output is deterministic: same snapshot + options + converter version
/// give a byte-identical file (§2.5).
pub fn convert(opts: &ConvertOptions) -> Result<ConvertReport, ConvertError> {
    let path = gguf_path(opts)?;
    let (mut weights, gguf) = WeightSet::open_gguf(&path)?;
    let mapping = arch::gguf_mapping(&gguf)?;
    weights.rename(mapping.rename)?;
    let mut config = mapping.config;
    if let Some(n) = opts.max_layers {
        arch::truncate_layers(&mut config, n)?;
    }
    let mut plan = arch::plan(&config)?;
    let quant_label = gguf.quant_label().unwrap_or_else(|| "GGUF".into());
    check_plan(&plan, &weights, opts.max_layers.is_some())?;

    let tok_dir = tokenizer_dir(opts);
    if let Some(base) = &opts.tokenizer_from {
        compare_with_base(base, &mut plan, opts.max_layers)?;
    }

    let segments = segments(&plan, &weights)?;
    let specs = specs_of(&segments);

    let tokenizer_files = tokenizer_files(tok_dir);
    if !tokenizer_files.iter().any(|f| f == "tokenizer.json") {
        return Err(no_tokenizer(tok_dir));
    }
    let header = header_of(opts, &plan.arch, &quant_label, &tokenizer_files);

    let out_dir = opts
        .out_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(out_dir).map_err(io(out_dir))?;

    let by_name = |name: &str| segments.iter().find(|s| s.name == name);
    sdx::write_streaming::<ConvertError, _>(&opts.out_path, &header, &specs, |spec| {
        let seg = by_name(&spec.name)
            .ok_or_else(|| ConvertError::Check(format!("unplanned tensor '{}'", spec.name)))?;
        produce(seg, &weights)
    })?;

    for f in &tokenizer_files {
        let (from, to) = (tok_dir.join(f), out_dir.join(f));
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
        quant: quant_label,
        tensors: specs.len(),
        file_bytes,
        tokenizer_files,
    })
}
