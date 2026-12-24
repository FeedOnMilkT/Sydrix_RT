//! `dry_run` (what `sydrix convert --dry-run` and `sydrix check` show): it finds out what a
//! conversion would do without writing the model, lists every fault at once, and works on a GGUF
//! file of which only the beginning (metadata and tensor table) was downloaded.

use std::path::{Path, PathBuf};

use sydrix_convert::gguf::GgufFile;
use sydrix_convert::source::resolve;
use sydrix_convert::testing::{Hub, TensorDef, TinyQwen3, Value, gguf};
use sydrix_convert::{ConvertOptions, convert, dry_run};

type BoxError = Box<dyn std::error::Error>;
type TestResult = Result<(), BoxError>;

const SHA_GGUF: &str = "1111111111111111111111111111111111111111";
const SHA_BASE: &str = "2222222222222222222222222222222222222222";
const FILE: &str = "Tiny-Q8_0.gguf";
const Q8_0: u32 = 8;
const Q5_1: u32 = 7;
const BF16: u32 = 30;

const TINY: TinyQwen3 = TinyQwen3 {
    vocab: 8,
    hidden: 32,
    layers: 1,
    heads: 2,
    kv_heads: 1,
    head_dim: 16,
    ff: 64,
    context: 256,
};

fn root(name: &str) -> PathBuf {
    let root = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("dry-run-{name}"));
    let _ = std::fs::remove_dir_all(&root);
    root
}

/// A Hub with a GGUF repo (`tensors` of `TINY`, matrices of the type `matrix(name)`), and a base
/// repo with the tokenizer.
fn write(root: &Path, matrix: &dyn Fn(&str) -> u32, extra: Option<TensorDef>) -> TestResult {
    let hub = Hub { root };
    hub.write_base_repo("Test/Tiny", SHA_BASE, &TINY.config())?;
    let tensors: Vec<TensorDef> = TINY.tensors(matrix).into_iter().chain(extra).collect();
    hub.write_gguf_repo(
        "Test/Tiny-GGUF",
        SHA_GGUF,
        FILE,
        &TINY.metadata(7),
        &tensors,
    )?;
    Ok(())
}

fn opts(root: &Path, out: &Path) -> Result<ConvertOptions, BoxError> {
    Ok(ConvertOptions {
        snapshot: resolve("Test/Tiny-GGUF", None, root)?,
        gguf_file: FILE.into(),
        tokenizer_from: Some(resolve("Test/Tiny", None, root)?),
        model_id: "tiny".into(),
        out_path: out.to_path_buf(),
        max_layers: None,
    })
}

#[test]
fn a_clean_model_reports_what_the_conversion_writes() -> TestResult {
    let root = root("clean");
    write(&root, &|_| Q8_0, None)?;
    let out = root.join("out/tiny.sdx");
    let o = opts(&root, &out)?;

    let run = dry_run(&o)?;
    assert!(run.is_clean(), "{run:?}");
    assert!(run.is_whole());
    assert_eq!(run.gguf_arch.as_deref(), Some("qwen3"));
    assert_eq!(run.quant, "Q8_0");
    assert!(run.types.iter().any(|t| t.name == "Q8_0" && t.tensors == 8));
    assert!(
        !out.exists() && !root.join("out").exists(),
        "nothing is written"
    );

    // The numbers are those of the real conversion.
    convert(&o)?;
    let header = sydrix_convert::sdx::read_header(&out)?;
    let tensors = header.tensors();
    assert_eq!(run.out_tensors, tensors.len());
    assert_eq!(
        run.stored_bytes,
        tensors.iter().map(|t| t.bytes).sum::<u64>()
    );
    assert_eq!(run.arch.as_ref(), Some(&header.json["arch"]));
    Ok(())
}

#[test]
fn every_fault_is_listed_at_once() -> TestResult {
    let root = root("faults");
    // A Q5_1 attention V, a BF16 gate matrix (a float model), and a tensor nobody maps.
    let types = |name: &str| match () {
        () if name.contains("attn_v") => Q5_1,
        () if name.contains("ffn_gate") => BF16,
        () => Q8_0,
    };
    let extra = ("blk.0.attn_extra.weight".to_string(), vec![TINY.hidden], 0);
    write(&root, &types, Some(extra))?;
    let run = dry_run(&opts(&root, &root.join("bad.sdx"))?)?;

    assert!(!run.is_clean());
    assert_eq!(run.findings.unmapped, ["blk.0.attn_extra.weight"]);
    let find = |name: &str| run.unsupported.iter().find(|u| u.type_name == name);
    let q5 = find("Q5_1").ok_or("Q5_1 is listed")?;
    // Named as the plan names them (the HF name).
    assert!(!q5.float && q5.tensors == ["model.layers.0.self_attn.v_proj.weight"]);
    let bf16 = find("BF16").ok_or("BF16 is listed")?;
    assert!(bf16.float && bf16.tensors == ["model.layers.0.mlp.gate_proj.weight"]);
    assert!(run.write_stub(&root.join("stub.sdx")).is_none());
    Ok(())
}

#[test]
fn a_file_that_ends_after_its_tensor_table_can_be_looked_at() -> TestResult {
    let root = root("head");
    write(&root, &|_| Q8_0, None)?;
    let o = opts(&root, &root.join("out.sdx"))?;
    let path = o.snapshot.dir.join(FILE);
    let whole = std::fs::read(&path)?;
    let first = GgufFile::parse(&whole)?
        .tensors
        .iter()
        .map(|t| t.range.start)
        .min()
        .ok_or("no tensors")?;
    // Replaces the hub's (read-only) link with the beginning of the file.
    std::fs::remove_file(&path)?;
    std::fs::write(&path, &whole[..first])?;

    let run = dry_run(&o)?;
    assert!(run.is_clean(), "{run:?}");
    assert!(!run.is_whole());
    assert_eq!(run.bytes_there, first as u64);
    assert_eq!(run.bytes_whole, whole.len() as u64);
    assert!(run.stored_bytes > 0);
    // Converting needs the weights, and says so rather than reading past the end.
    assert!(convert(&o).is_err());

    // The stub says what loading would take: its header is the model's, its data a hole.
    let stub = root.join("stub.sdx");
    run.write_stub(&stub).ok_or("no stub")??;
    let header = sydrix_convert::sdx::read_header(&stub)?;
    assert_eq!(header.model_id(), Some("tiny"));
    let blob = header.tensors().iter().map(|t| t.offset + t.bytes).max();
    assert_eq!(
        std::fs::metadata(&stub)?.len(),
        header.data_offset + blob.ok_or("no tensors")?
    );
    Ok(())
}

#[test]
fn an_unknown_architecture_still_shows_the_dtypes() -> TestResult {
    let root = root("unknown");
    let hub = Hub { root: &root };
    let kv = [
        ("general.architecture", Value::Str("wibble".into())),
        ("general.file_type", Value::U32(15)),
    ];
    let tensor = sydrix_convert::testing::Tensor {
        name: "blk.0.attn_q.weight".into(),
        dims: vec![256, 4],
        ggml_type: 12,
        data: sydrix_convert::testing::tensor_data(12, 1024, 0, false),
    };
    hub.write_repo("Test/Odd", SHA_GGUF, &[(FILE, &gguf(&kv, &[tensor]))])?;
    let o = ConvertOptions {
        snapshot: resolve("Test/Odd", None, &root)?,
        gguf_file: FILE.into(),
        tokenizer_from: None,
        model_id: "odd".into(),
        out_path: root.join("odd.sdx"),
        max_layers: None,
    };
    let run = dry_run(&o)?;
    assert!(!run.is_clean());
    let why = run.plan_error.as_deref().ok_or("no plan error")?;
    assert!(why.contains("wibble") && why.contains("supported"), "{why}");
    assert_eq!(run.gguf_arch.as_deref(), Some("wibble"));
    assert!(run.tokenizer_missing, "the repo has no tokenizer.json");
    assert_eq!(run.types.len(), 1);
    assert_eq!(run.types[0].name, "Q4_K");
    Ok(())
}
