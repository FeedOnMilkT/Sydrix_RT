//! Rust writes a .sdx file (sydrix-convert), C++ reads it back (engine via C ABI).
use std::path::PathBuf;

fn tmp(name: &str) -> PathBuf {
    // CARGO_TARGET_TMPDIR lives under build/cargo (temporary area).
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name)
}

#[test]
fn rust_writer_cpp_reader_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let path = tmp("roundtrip.sdx");
    let header = serde_json::json!({"format": "sdx", "arch": null, "tensors": []});
    let blob = vec![0xAB_u8; 300];
    let written = sydrix_format::sdx::write_file(&path, &header, &blob)?;

    let info = sydrix::inspect_file(&path)?;
    assert_eq!(info.format_version, sydrix_format::sdx::FORMAT_VERSION);
    assert_eq!(info.header_bytes, written.header_bytes);
    assert_eq!(info.data_offset, written.data_offset);
    assert_eq!(info.file_bytes, written.data_offset + blob.len() as u64);
    Ok(())
}

#[test]
fn cpp_reader_rejects_garbage() -> Result<(), Box<dyn std::error::Error>> {
    let path = tmp("garbage.sdx");
    std::fs::write(&path, b"definitely not an sdx file")?;
    let err = sydrix::inspect_file(&path)
        .err()
        .ok_or("expected an error")?;
    assert_eq!(err.kind, sydrix::ErrorKind::Format);
    Ok(())
}

#[test]
fn runtime_reports_units_and_runs_selftest() -> Result<(), Box<dyn std::error::Error>> {
    let mut rt = sydrix::Runtime::new(&sydrix::RuntimeOptions::default())?;
    let info = rt.device_info()?;
    assert!(
        info.available_units
            .contains(sydrix::Units::CPU | sydrix::Units::GPU)
    );
    match rt.selftest() {
        Ok(()) => {}
        Err(e) if e.kind == sydrix::ErrorKind::Unsupported => {
            eprintln!("skip (hardware): selftest: {e}")
        }
        Err(e) => return Err(e.into()),
    }
    Ok(())
}
