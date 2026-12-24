//! Embeds every model card of `configs/models/`: adding a file there adds the model.

use std::fmt::Write;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = Path::new(&std::env::var("CARGO_MANIFEST_DIR")?).join("../../configs/models");
    println!("cargo::rerun-if-changed={}", dir.display());
    let mut cards: Vec<_> = std::fs::read_dir(&dir)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "toml"))
        .collect();
    cards.sort();
    let mut code = String::from("const CARDS: &[(&str, &str)] = &[\n");
    for path in &cards {
        // The file name but for ".toml": model ids have dots.
        let id = path.file_stem().ok_or("a card without a name")?;
        let id = id.to_str().ok_or("a card's name is not UTF-8")?;
        let path = path.canonicalize()?;
        writeln!(code, "    ({id:?}, include_str!({path:?})),")?;
    }
    code.push_str("];\n");
    std::fs::write(Path::new(&std::env::var("OUT_DIR")?).join("cards.rs"), code)?;
    Ok(())
}
