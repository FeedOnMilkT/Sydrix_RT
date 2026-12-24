//! What a conversion would do, found out without writing anything and, when only the beginning
//! of the GGUF file is there (its metadata and tensor table come first), without its weights.
//! It runs the same steps as [`convert`](super::convert) and collects every fault instead of
//! stopping at the first, so that someone who brings a model of their own learns all that is
//! missing in one run.

use std::collections::BTreeMap;

use super::*;

/// How many tensors of one GGUF type the file holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeCount {
    pub name: String,
    pub tensors: usize,
    pub bytes: u64,
}

/// Matrices of one GGUF type that cannot be stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsupported {
    pub type_name: String,
    /// BF16 and F32 matrices: a model that was never quantized (ADR-004).
    pub float: bool,
    pub tensors: Vec<String>,
}

/// What would be written, for [`DryRun::write_stub`].
#[derive(Debug, Clone)]
pub struct Plan {
    header: Map<String, Value>,
    specs: Vec<TensorSpec>,
}

#[derive(Debug, Clone)]
pub struct DryRun {
    /// `general.architecture` of the GGUF file.
    pub gguf_arch: Option<String>,
    /// The quant label of the file (`Q4_K_M`).
    pub quant: String,
    pub tensors_in_file: usize,
    /// Bytes of the file that are there, and bytes it has when whole.
    pub bytes_there: u64,
    pub bytes_whole: u64,
    /// GGUF types of the file's tensors, the most bytes first.
    pub types: Vec<TypeCount>,
    /// Why no plan could be made: the architecture is not known, or a hyperparameter the family
    /// module needs is not in the file.
    pub plan_error: Option<String>,
    /// `tokenizer.chat_template` of the GGUF file, for a repo that has no tokenizer_config.json.
    pub chat_template: Option<String>,
    /// The ArchDescriptor that the weights describe.
    pub arch: Option<Value>,
    /// Faults, unmapped tensors and the like (see [`PlanFindings`]).
    pub findings: PlanFindings,
    pub unsupported: Vec<Unsupported>,
    /// Tensors that the converted file would hold.
    pub out_tensors: usize,
    /// Bytes of the tensors that the converted file would hold.
    pub stored_bytes: u64,
    /// The base repo describes another model than the weights, or cannot be read.
    pub base_mismatch: Option<String>,
    /// No tokenizer.json in the repo that the tokenizer comes from.
    pub tokenizer_missing: bool,
    plan: Option<Plan>,
}

impl DryRun {
    /// Whether `convert` with the same options would go through (or, for a file that ends
    /// early, would not stop at anything but the missing bytes).
    pub fn is_clean(&self) -> bool {
        self.plan_error.is_none()
            && self.findings.faults.is_empty()
            && self.findings.unmapped.is_empty()
            && self.unsupported.is_empty()
            && self.base_mismatch.is_none()
            && !self.tokenizer_missing
            && self.plan.is_some()
    }

    /// Whether the file is whole, with all the bytes of its tensors.
    pub fn is_whole(&self) -> bool {
        self.bytes_there >= self.bytes_whole
    }

    /// Writes a file with the header of the converted model and a hole where its weights would
    /// go ([`sdx::write_header_only`]), so that the engine can say what loading it would take.
    /// `None` when there is no plan to write.
    pub fn write_stub(&self, path: &Path) -> Option<Result<(), ConvertError>> {
        let plan = self.plan.as_ref()?;
        Some(
            sdx::write_header_only(path, &plan.header, &plan.specs)
                .map(|_| ())
                .map_err(ConvertError::from),
        )
    }
}

/// Matrix sources whose GGUF type has no stored dtype, and vector sources that are not float.
fn unsupported_sources(plan: &ArchPlan, weights: &WeightSet) -> Vec<Unsupported> {
    let mut by_type: BTreeMap<String, Unsupported> = BTreeMap::new();
    for out in &plan.tensors {
        let vector = out.shape.len() == 1;
        for name in &out.sources {
            let Some((src, _)) = weights.info(name) else {
                continue;
            };
            let float = matches!(src, SrcType::BF16 | SrcType::F32);
            let flat = vector || out.full_precision;
            let bad = if flat {
                !(float || src == SrcType::F16)
            } else {
                dtype::dtype_of_source(src).is_none()
            };
            if !bad {
                continue;
            }
            by_type
                .entry(src.to_string())
                .or_insert_with(|| Unsupported {
                    type_name: src.to_string(),
                    float: float && !flat,
                    tensors: Vec::new(),
                })
                .tensors
                .push(name.clone());
        }
    }
    by_type.into_values().collect()
}

/// Plans the conversion of `opts` and checks it against the file, which may be only the
/// beginning of a GGUF file. Fails only when there is nothing to look at: no such file, or not a
/// GGUF file.
pub fn dry_run(opts: &ConvertOptions) -> Result<DryRun, ConvertError> {
    let path = gguf_path(opts)?;
    let (mut weights, gguf) = WeightSet::open_gguf_head(&path)?;
    let mut types: BTreeMap<String, TypeCount> = BTreeMap::new();
    for t in &gguf.tensors {
        let name = SrcType::from_ggml(t.ggml_type).to_string();
        let count = types.entry(name.clone()).or_insert(TypeCount {
            name,
            tensors: 0,
            bytes: 0,
        });
        count.tensors += 1;
        count.bytes += t.range.len() as u64;
    }
    let mut types: Vec<TypeCount> = types.into_values().collect();
    types.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.name.cmp(&b.name)));
    let bytes_there = std::fs::metadata(&path).map_err(io(&path))?.len();
    let mut run = DryRun {
        gguf_arch: gguf.architecture().map(str::to_string),
        quant: gguf.quant_label().unwrap_or_else(|| "GGUF".into()),
        tensors_in_file: gguf.tensors.len(),
        bytes_there,
        bytes_whole: gguf.data_end(),
        types,
        plan_error: None,
        chat_template: gguf
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        arch: None,
        findings: PlanFindings::default(),
        unsupported: Vec::new(),
        out_tensors: 0,
        stored_bytes: 0,
        base_mismatch: None,
        tokenizer_missing: false,
        plan: None,
    };

    let tokenizer_files = tokenizer_files(tokenizer_dir(opts));
    run.tokenizer_missing = !tokenizer_files.iter().any(|f| f == "tokenizer.json");

    let planned = (|| -> Result<ArchPlan, ConvertError> {
        let mapping = arch::gguf_mapping(&gguf)?;
        weights.rename(mapping.rename)?;
        let mut config = mapping.config;
        if let Some(n) = opts.max_layers {
            arch::truncate_layers(&mut config, n)?;
        }
        Ok(arch::plan(&config)?)
    })();
    let mut plan = match planned {
        Ok(plan) => plan,
        Err(e) => {
            run.plan_error = Some(e.to_string());
            return Ok(run);
        }
    };
    run.findings = find_faults(&plan, &weights);
    if opts.max_layers.is_some() {
        run.findings.unmapped.clear();
    }
    run.unsupported = unsupported_sources(&plan, &weights);
    if let Some(base) = &opts.tokenizer_from
        && let Err(e) = compare_with_base(base, &mut plan, opts.max_layers)
    {
        run.base_mismatch = Some(e.to_string());
    }
    run.arch = Some(plan.arch.clone());

    if run.findings.faults.is_empty() && run.unsupported.is_empty() {
        match segments(&plan, &weights) {
            Ok(segments) => {
                let specs = specs_of(&segments);
                run.out_tensors = specs.len();
                run.stored_bytes = specs
                    .iter()
                    .filter_map(|s| s.dtype.tensor_bytes(&s.shape))
                    .sum();
                run.plan = Some(Plan {
                    header: header_of(opts, &plan.arch, &run.quant, &tokenizer_files),
                    specs,
                });
            }
            Err(e) => run.findings.faults.push(e.to_string()),
        }
    }
    Ok(run)
}
