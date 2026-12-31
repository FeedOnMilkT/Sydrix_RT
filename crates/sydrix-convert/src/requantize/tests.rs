use std::path::{Path, PathBuf};

use super::*;
use crate::testing::{self, SdxTensor};

type R<T = ()> = Result<T, Box<dyn std::error::Error>>;

const ROWS: usize = 64;
const COLS: usize = 96;

/// A fresh directory for one test.
fn scratch(name: &str) -> R<PathBuf> {
    let dir = std::env::temp_dir().join(format!("sydrix-requantize-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn q8(kind: u64, seed: u64) -> Vec<u8> {
    let mut v = testing::values((ROWS * COLS) as u64, seed, 0.2, 0.0);
    if kind == 1 {
        // A few large values among small ones.
        for x in v.iter_mut() {
            *x = x.powi(3);
        }
    }
    testing::q8_0_stored(&v, ROWS, COLS)
}

fn tensor(name: &str, dtype: Dtype, shape: &[u64], data: Vec<u8>) -> SdxTensor {
    SdxTensor {
        name: name.into(),
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

/// Like the Mellum file in miniature: the expert `down` of three layers (two `q8_0`, one
/// `q5_0` already), the one of the MTP head, and tensors of other kinds around them.
fn fixture(dir: &Path) -> R<PathBuf> {
    let path = dir.join("q4_k_m.sdx");
    let shape = [ROWS as u64, COLS as u64];
    let (already, _) = q8_0_to_q5_0(&q8(0, 40), ROWS, COLS, 1)?;
    let tensors = vec![
        tensor("tok_embd", Dtype::Q8_0, &shape, q8(0, 41)),
        tensor("layers.0.attn.o", Dtype::F16, &[4, 8], vec![7; 64]),
        tensor("layers.0.ffn.experts.down", Dtype::Q8_0, &shape, q8(0, 42)),
        tensor("layers.0.ffn_norm", Dtype::F32, &[5], vec![9; 20]),
        tensor("layers.1.ffn.experts.down", Dtype::Q5_0, &shape, already),
        tensor("layers.2.ffn.experts.down", Dtype::Q8_0, &shape, q8(1, 43)),
        tensor("mtp.0.ffn.experts.down", Dtype::Q8_0, &shape, q8(0, 44)),
    ];
    testing::write_sdx(&path, &tensors)?;
    std::fs::write(dir.join("tokenizer.json"), b"{}")?;
    Ok(path)
}

const PATTERN: &str = "layers.*.ffn.experts.down";

fn plan_of(src: &Path) -> R<Plan> {
    Ok(plan(src, PATTERN, Dtype::Q8_0, Dtype::Q5_0)?)
}

fn blob_of(path: &Path, entry: &TensorEntry, data_offset: u64) -> R<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    f.seek(SeekFrom::Start(data_offset + entry.offset))?;
    let mut buf = vec![0; entry.bytes as usize];
    f.read_exact(&mut buf)?;
    Ok(buf)
}

fn no_progress(_: &TensorReport) {}

fn files_in(dir: &Path) -> R<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(dir)?
        .map(|e| e.map(|e| e.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_, _>>()?;
    names.sort();
    Ok(names)
}

#[test]
fn changes_the_chosen_tensors_and_copies_the_rest() -> R {
    let dir = scratch("copy")?;
    let src = fixture(&dir)?;
    let plan = plan_of(&src)?;
    // layers.1 is q5_0 already, mtp.0 is not matched by the pattern.
    let names: Vec<&str> = plan.items.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(
        names,
        ["layers.0.ffn.experts.down", "layers.2.ffn.experts.down"]
    );
    assert_eq!(plan.already, ["layers.1.ffn.experts.down"]);
    assert!(plan.other.is_empty());

    let out = dir.join("q4_k_m_d5.sdx");
    let mut seen = Vec::new();
    let report = run(&plan, &out, 2, 0, &mut |r| seen.push(r.item.name.clone()))?;
    assert_eq!(seen, names);
    assert_eq!(report.tensors.len(), 2);

    let (old, new) = (sdx::read_header(&src)?, sdx::read_header(&out)?);
    let (old_t, new_t) = (old.tensors(), new.tensors());
    assert_eq!(
        old_t.iter().map(|t| &t.name).collect::<Vec<_>>(),
        new_t.iter().map(|t| &t.name).collect::<Vec<_>>()
    );
    let hashes = |h: &sdx::Header| -> Vec<String> {
        h.json["tensors"]
            .as_array()
            .map(|a| a.iter().map(|e| e["xxh64"].to_string()).collect())
            .unwrap_or_default()
    };
    let (old_h, new_h) = (hashes(&old), hashes(&new));
    let mut end = 0;
    for (i, (a, b)) in old_t.iter().zip(&new_t).enumerate() {
        assert_eq!(a.shape, b.shape);
        // Sorted, not overlapping, and as large as the dtype table says.
        assert!(b.offset >= end && b.offset % 256 == 0, "{}", b.name);
        end = b.offset + b.bytes;
        let dtype = Dtype::from_name(&b.dtype).ok_or("dtype")?;
        assert_eq!(dtype.tensor_bytes(&b.shape), Some(b.bytes));
        let (before, after) = (
            blob_of(&src, a, old.data_offset)?,
            blob_of(&out, b, new.data_offset)?,
        );
        if plan.items.iter().any(|it| it.name == a.name) {
            assert_eq!((a.dtype.as_str(), b.dtype.as_str()), ("q8_0", "q5_0"));
            let (rows, cols) = (a.shape[0] as usize, a.shape[1] as usize);
            let x = testing::dequant_q8_0(&before, rows, cols);
            let y = testing::dequant_q5_0(&after, rows, cols);
            let energy: f64 = x.iter().map(|v| f64::from(v * v)).sum();
            let err: f64 = x
                .iter()
                .zip(&y)
                .map(|(p, q)| f64::from(p - q).powi(2))
                .sum();
            assert!((err / energy).sqrt() < 0.07, "{}", a.name);
            assert!(b.bytes < a.bytes);
            assert_ne!(old_h[i], new_h[i]);
        } else {
            // Not touched: the same dtype, the same bytes, the same hash.
            assert_eq!(a.dtype, b.dtype, "{}", a.name);
            assert_eq!(before, after, "{}", a.name);
            assert_eq!(old_h[i], new_h[i], "{}", a.name);
        }
    }

    // The report is what the files say.
    let (qa, qb) = (&report.tensors[0].quality, &report.quality);
    assert!(qa.rel_rms() > 0.0 && qb.rel_rms() > 0.0);
    assert!(qb.sq_err <= qb.plain_sq_err);
    assert_eq!(report.bytes_saved, plan.bytes_saved());
    let actual = std::fs::metadata(&src)?.len() - std::fs::metadata(&out)?.len();
    assert!(actual.abs_diff(report.bytes_saved) <= 256 * 8, "{actual}");
    assert_eq!(report.out_file_bytes, std::fs::metadata(&out)?.len());
    // Only the new file is added: no temporary file stays.
    assert_eq!(
        files_in(&dir)?,
        ["q4_k_m.sdx", "q4_k_m_d5.sdx", "tokenizer.json"]
    );
    Ok(())
}

#[test]
fn the_header_says_what_was_done_and_keeps_the_rest() -> R {
    let dir = scratch("header")?;
    let src = fixture(&dir)?;
    let out = dir.join("again.sdx");
    run(&plan_of(&src)?, &out, 1, 0, &mut no_progress)?;
    let (old, new) = (sdx::read_header(&src)?.json, sdx::read_header(&out)?.json);
    for key in [
        "format",
        "model_id",
        "converter",
        "source",
        "arch",
        "tokenizer",
    ] {
        assert_eq!(old[key], new[key], "{key}");
    }
    assert_eq!(new["metadata"]["quant"], "Q4_K_M");
    let steps = new["metadata"]["requantized"].as_array().ok_or("steps")?;
    assert_eq!(steps.len(), 1);
    let step = &steps[0];
    assert_eq!(
        (&step["from"], &step["to"]),
        (&json!("q8_0"), &json!("q5_0"))
    );
    assert_eq!(step["pattern"], PATTERN);
    assert_eq!(step["source_file"], "q4_k_m.sdx");
    assert_eq!(
        step["tensors"],
        json!(["layers.0.ffn.experts.down", "layers.2.ffn.experts.down"])
    );
    assert!(old["metadata"].get("requantized").is_none());

    // A second step on the result is added to the list, and what the first did stays there.
    let out2 = dir.join("twice.sdx");
    let second = plan(&out, "mtp.*.ffn.experts.down", Dtype::Q8_0, Dtype::Q5_0)?;
    run(&second, &out2, 1, 0, &mut no_progress)?;
    let steps = sdx::read_header(&out2)?.json["metadata"]["requantized"].clone();
    assert_eq!(steps.as_array().map(Vec::len), Some(2));
    assert_eq!(steps[0], new["metadata"]["requantized"][0]);
    assert_eq!(steps[1]["tensors"], json!(["mtp.0.ffn.experts.down"]));
    Ok(())
}

#[test]
fn the_same_input_gives_the_same_file_on_any_number_of_threads() -> R {
    let dir = scratch("determinism")?;
    let src = fixture(&dir)?;
    let (a, b) = (dir.join("a.sdx"), dir.join("b.sdx"));
    run(&plan_of(&src)?, &a, 1, 0, &mut no_progress)?;
    run(&plan_of(&src)?, &b, 5, 0, &mut no_progress)?;
    assert_eq!(std::fs::read(a)?, std::fs::read(b)?);
    Ok(())
}

#[test]
fn refusals() -> R {
    let dir = scratch("refusals")?;
    let src = fixture(&dir)?;
    let (q8, q5) = (Dtype::Q8_0, Dtype::Q5_0);

    // Only q8_0 -> q5_0 exists.
    for (from, to) in [
        (Dtype::F16, Dtype::Q4K),
        (q5, q8),
        (Dtype::Q6K, q5),
        (q8, Dtype::Q6K),
        (q8, q8),
    ] {
        let e = plan(&src, PATTERN, from, to).err().ok_or("accepted")?;
        assert!(matches!(e, RequantError::Unsupported { .. }), "{e}");
        assert!(e.to_string().contains("q8_0 -> q5_0"), "{e}");
    }
    // A pattern that matches nothing: also by a star that would have to cross a dot.
    for pattern in [
        "nothing.*",
        "layers.*",
        "layers.*.experts.down",
        "layers.0.ffn.experts",
    ] {
        let e = plan(&src, pattern, q8, q5).err().ok_or("accepted")?;
        assert!(matches!(e, RequantError::NoMatch { .. }), "{pattern}: {e}");
    }
    // Matches, but nothing of the kind: f16 and f32 tensors, or only q5_0 ones.
    let e = plan(&src, "layers.0.*.*", q8, q5).err().ok_or("accepted")?;
    assert!(e.to_string().contains("f16"), "{e}");
    let e = plan(&src, "layers.1.ffn.experts.down", q8, q5)
        .err()
        .ok_or("accepted")?;
    assert!(matches!(e, RequantError::NoneOfKind { .. }) && e.to_string().contains("q5_0"));

    // `in` that is not a multiple of 32: the file is made by hand, as no writer would.
    let bad = dir.join("bad.sdx");
    let header = json!({"format": "sdx", "model_id": "m", "tensors": [
        {"name": "w", "dtype": "q8_0", "shape": [2, 48], "layout": "row_major",
         "offset": 0, "bytes": 100, "xxh64": "0000000000000000"}
    ]});
    sdx::write_file(&bad, &header, &[0; 256])?;
    let e = plan(&bad, "w", q8, q5).err().ok_or("accepted")?;
    assert!(
        matches!(&e, RequantError::BadTensor { name, .. } if name == "w"),
        "{e}"
    );
    assert!(e.to_string().contains("multiple of 32"), "{e}");
    // Not a matrix, and a size that does not match the shape.
    for (shape, bytes) in [("[96]", 96), ("[2, 64]", 100)] {
        let header = json!({"tensors": [{"name": "w", "dtype": "q8_0",
            "shape": serde_json::from_str::<Value>(shape)?, "layout": "row_major",
            "offset": 0, "bytes": bytes, "xxh64": "0000000000000000"}]});
        sdx::write_file(&bad, &header, &[0; 256])?;
        assert!(plan(&bad, "w", q8, q5).is_err(), "{shape}");
    }
    // A tensor that reaches beyond the end of the file.
    let header = json!({"tensors": [{"name": "w", "dtype": "q8_0", "shape": [2, 64],
        "layout": "row_major", "offset": 0, "bytes": 264, "xxh64": "0000000000000000"}]});
    sdx::write_file(&bad, &header, &[0; 16])?;
    let e = plan(&bad, "w", q8, q5).err().ok_or("accepted")?;
    assert!(e.to_string().contains("end of the file"), "{e}");
    Ok(())
}

#[test]
fn never_overwrites() -> R {
    let dir = scratch("overwrite")?;
    let src = fixture(&dir)?;
    let plan = plan_of(&src)?;
    let before = std::fs::read(&src)?;
    // The file itself, another file, a directory, a dangling link.
    let other = dir.join("other.sdx");
    std::fs::write(&other, b"keep me")?;
    std::fs::create_dir(dir.join("dir.sdx"))?;
    std::os::unix::fs::symlink(dir.join("nowhere"), dir.join("link.sdx"))?;
    for out in [
        src.clone(),
        other.clone(),
        dir.join("dir.sdx"),
        dir.join("link.sdx"),
    ] {
        let e = run(&plan, &out, 1, 0, &mut no_progress)
            .err()
            .ok_or("overwrote")?;
        assert!(matches!(e, RequantError::Exists(_)), "{e}");
    }
    assert_eq!(std::fs::read(&src)?, before);
    assert_eq!(std::fs::read(&other)?, b"keep me");
    assert!(!dir.join("nowhere").exists());

    // Somebody else makes the file while this one is being written: the rename must not
    // replace it. (`publish` is the step that decides.)
    let tmp = dir.join("tmp.partial");
    std::fs::write(&tmp, b"new")?;
    assert!(matches!(
        publish(&tmp, &other),
        Err(RequantError::Exists(_))
    ));
    assert_eq!(std::fs::read(&other)?, b"keep me");
    let fresh = dir.join("fresh.sdx");
    publish(&tmp, &fresh)?;
    assert_eq!(std::fs::read(&fresh)?, b"new");
    assert!(!tmp.exists());
    Ok(())
}

#[test]
fn the_output_must_be_a_sdx_file_in_a_directory_that_exists() -> R {
    let dir = scratch("output")?;
    let plan = plan_of(&fixture(&dir)?)?;
    for out in [
        dir.join("model.bin"),
        dir.join("no-such-dir/m.sdx"),
        dir.join("noext"),
    ] {
        let e = run(&plan, &out, 1, 0, &mut no_progress)
            .err()
            .ok_or("accepted")?;
        assert!(matches!(e, RequantError::BadOutput(_)), "{e}");
    }
    assert_eq!(files_in(&dir)?, ["q4_k_m.sdx", "tokenizer.json"]);
    Ok(())
}

#[test]
fn not_enough_disk_is_found_before_anything_is_written() -> R {
    let dir = scratch("disk")?;
    let plan = plan_of(&fixture(&dir)?)?;
    let out = dir.join("x.sdx");
    if free_bytes(&dir).is_none() {
        eprintln!("skip (hardware): the system does not say how much disk is free");
        return Ok(());
    }
    let e = run(&plan, &out, 1, u64::MAX / 2, &mut no_progress)
        .err()
        .ok_or("no check")?;
    assert!(matches!(e, RequantError::DiskSpace { .. }), "{e}");
    assert_eq!(files_in(&dir)?, ["q4_k_m.sdx", "tokenizer.json"]);
    Ok(())
}

#[test]
fn a_run_that_fails_leaves_nothing_under_the_final_name() -> R {
    // The source is cut short after planning, so the last tensor cannot be read.
    let dir = scratch("cut")?;
    let src = fixture(&dir)?;
    let plan = plan_of(&src)?;
    let size = std::fs::metadata(&src)?.len();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&src)?
        .set_len(size - 8000)?;
    let out = dir.join("out.sdx");
    let e = run(&plan, &out, 2, 0, &mut no_progress)
        .err()
        .ok_or("no failure")?;
    assert!(matches!(e, RequantError::Io { .. }), "{e}");
    assert_eq!(files_in(&dir)?, ["q4_k_m.sdx", "tokenizer.json"]);

    // A tensor that cannot be quantized, after one that has been written: a scale that is NaN.
    let dir = scratch("nan")?;
    let src = fixture(&dir)?;
    let plan = plan_of(&src)?;
    let h = sdx::read_header(&src)?;
    let entry = h
        .tensors()
        .into_iter()
        .find(|t| t.name == "layers.2.ffn.experts.down")
        .ok_or("entry")?;
    let scales_at = h.data_offset + entry.offset + (ROWS * COLS).div_ceil(256) as u64 * 256;
    let mut bytes = std::fs::read(&src)?;
    bytes[scales_at as usize..scales_at as usize + 2]
        .copy_from_slice(&half::f16::NAN.to_le_bytes());
    std::fs::write(&src, bytes)?;
    let e = run(&plan, &dir.join("out.sdx"), 2, 0, &mut no_progress)
        .err()
        .ok_or("no failure")?;
    assert!(
        matches!(&e, RequantError::Quant { name, .. } if name == "layers.2.ffn.experts.down"),
        "{e}"
    );
    assert_eq!(files_in(&dir)?, ["q4_k_m.sdx", "tokenizer.json"]);
    Ok(())
}

#[test]
fn tokenizer_files_follow_a_file_in_another_directory() -> R {
    let dir = scratch("tokenizer")?;
    let src = fixture(&dir)?;
    let plan = plan_of(&src)?;
    let other = dir.join("elsewhere");
    std::fs::create_dir(&other)?;
    run(&plan, &other.join("m.sdx"), 1, 0, &mut no_progress)?;
    assert_eq!(files_in(&other)?, ["m.sdx", "tokenizer.json"]);
    // One that is there stays as it is.
    let third = dir.join("third");
    std::fs::create_dir(&third)?;
    std::fs::write(third.join("tokenizer.json"), b"mine")?;
    run(&plan, &third.join("m.sdx"), 1, 0, &mut no_progress)?;
    assert_eq!(std::fs::read(third.join("tokenizer.json"))?, b"mine");
    Ok(())
}

#[test]
fn the_plan_counts_what_it_would_save() -> R {
    let dir = scratch("plan")?;
    let plan = plan_of(&fixture(&dir)?)?;
    let shape = [ROWS as u64, COLS as u64];
    let (before, after) = (
        Dtype::Q8_0.tensor_bytes(&shape).ok_or("size")?,
        Dtype::Q5_0.tensor_bytes(&shape).ok_or("size")?,
    );
    assert_eq!(plan.bytes_saved(), 2 * (before - after));
    assert_eq!(plan.tensor_count(), 7);
    assert!(plan.out_file_bytes() < plan.src_file_bytes);
    // Dry runs write nothing: planning does not create a file.
    assert_eq!(files_in(&dir)?, ["q4_k_m.sdx", "tokenizer.json"]);
    Ok(())
}
