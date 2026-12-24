//! The model store: `$SYDRIX_HOME/models/<model-id>/<quant>.sdx`, plus the tokenizer files next
//! to each `.sdx` (development-conventions.md §3).

use std::path::{Path, PathBuf};

/// `$SYDRIX_HOME`, or `~/.sydrix` when it is unset or empty (as in the engine's coordinator).
pub fn sydrix_home() -> std::io::Result<PathBuf> {
    if let Some(home) = std::env::var_os("SYDRIX_HOME").filter(|h| !h.is_empty()) {
        return Ok(PathBuf::from(home));
    }
    let home = std::env::var_os("HOME").ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "neither SYDRIX_HOME nor HOME is set",
        )
    })?;
    Ok(PathBuf::from(home).join(".sydrix"))
}

/// Converted models under one root (normally `$SYDRIX_HOME/models`).
#[derive(Debug, Clone)]
pub struct ModelStore {
    root: PathBuf,
}

impl ModelStore {
    /// The store under `$SYDRIX_HOME/models`.
    pub fn open() -> std::io::Result<Self> {
        Ok(Self::at(sydrix_home()?.join("models")))
    }

    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn model_dir(&self, model_id: &str) -> PathBuf {
        self.root.join(model_id)
    }

    pub fn sdx_path(&self, model_id: &str, quant: &str) -> PathBuf {
        self.model_dir(model_id).join(format!("{quant}.sdx"))
    }

    /// Ids of the models with at least one converted quant, sorted.
    pub fn models(&self) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut ids: Vec<String> = entries
            .filter_map(|e| Some(e.ok()?.file_name().to_string_lossy().into_owned()))
            .filter(|id| !self.quants(id).is_empty())
            .collect();
        ids.sort();
        ids
    }

    /// Converted quants of `model_id` (the `.sdx` file stems), sorted; empty if none.
    pub fn quants(&self, model_id: &str) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(self.model_dir(model_id)) else {
            return Vec::new();
        };
        let mut quants: Vec<String> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "sdx"))
            .filter_map(|p| Some(p.file_stem()?.to_string_lossy().into_owned()))
            .collect();
        quants.sort();
        quants
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_sdx_quants_sorted() -> std::io::Result<()> {
        let root = std::env::temp_dir().join("sydrix-format-store-test");
        let _ = std::fs::remove_dir_all(&root);
        let store = ModelStore::at(&root);
        assert!(store.quants("m").is_empty());
        std::fs::create_dir_all(store.model_dir("m"))?;
        for f in ["q8_0.sdx", "q4_k_m.sdx", "tokenizer.json"] {
            std::fs::write(store.model_dir("m").join(f), b"")?;
        }
        assert_eq!(store.quants("m"), ["q4_k_m", "q8_0"]);
        std::fs::create_dir_all(store.model_dir("only-a-tokenizer"))?;
        assert_eq!(store.models(), ["m"]);
        assert_eq!(store.sdx_path("m", "q8_0"), root.join("m/q8_0.sdx"));
        Ok(())
    }
}
