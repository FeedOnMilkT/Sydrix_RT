//! Conversion input: a Hugging Face model snapshot (config.json + safetensors shards).
//!
//! Models come from Hugging Face (`scripts/dev hf-fetch` downloads into `$SYDRIX_HOME/hf-cache`).
//! The hub cache layout is `models--<org>--<name>/{refs/<branch>, snapshots/<sha>/...}`.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use safetensors::{Dtype as SrcDtype, SafeTensors, tensor::Metadata};

#[derive(Debug, thiserror::Error)]
pub enum SourceError {
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{0}")]
    Resolve(String),
    #[error("bad safetensors file {path}: {reason}")]
    Safetensors { path: PathBuf, reason: String },
    #[error("tensor '{0}' appears in more than one shard")]
    DuplicateTensor(String),
}

fn io_err(path: &Path) -> impl FnOnce(std::io::Error) -> SourceError + '_ {
    move |source| SourceError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// A resolved snapshot directory plus what we know about its origin (`source` in the header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfSnapshot {
    pub dir: PathBuf,
    /// `org/name`, when the directory lives in a hub cache.
    pub repo_id: Option<String>,
    /// Commit sha, when the directory is `.../snapshots/<sha>`.
    pub revision: Option<String>,
}

fn is_commit_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Identifies `org/name` and the commit from a `models--org--name/snapshots/<sha>` path.
fn describe_dir(dir: &Path) -> HfSnapshot {
    let canonical = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    let sha = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| is_commit_sha(n));
    let parent = canonical.parent();
    let in_snapshots =
        parent.and_then(|p| p.file_name()).and_then(|n| n.to_str()) == Some("snapshots");
    let repo_id = parent
        .and_then(|p| p.parent())
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("models--"))
        .map(|n| n.replacen("--", "/", 1));
    match (sha, in_snapshots) {
        (Some(sha), true) => HfSnapshot {
            dir: canonical.clone(),
            repo_id,
            revision: Some(sha.to_string()),
        },
        _ => HfSnapshot {
            dir: canonical,
            repo_id: None,
            revision: None,
        },
    }
}

/// Resolves `model` — an existing directory, or a hub repo id such as `Qwen/Qwen3-0.6B` looked
/// up in `hub_cache` — to a snapshot. `revision` may be a commit sha or a branch name; without
/// it, `refs/main` is used, or the only snapshot present.
pub fn resolve(
    model: &str,
    revision: Option<&str>,
    hub_cache: &Path,
) -> Result<HfSnapshot, SourceError> {
    let as_path = Path::new(model);
    if as_path.is_dir() {
        if revision.is_some() {
            return Err(SourceError::Resolve(
                "--revision only applies to a repo id, not a directory".into(),
            ));
        }
        return Ok(describe_dir(as_path));
    }
    let Some((org, name)) = model.split_once('/') else {
        return Err(SourceError::Resolve(format!(
            "'{model}' is neither a directory nor an org/name repo id"
        )));
    };
    let repo_dir = hub_cache.join(format!("models--{org}--{name}"));
    if !repo_dir.is_dir() {
        return Err(SourceError::Resolve(format!(
            "{model} is not in {} — run `scripts/dev hf-fetch {model}` first",
            hub_cache.display()
        )));
    }
    let snapshots = repo_dir.join("snapshots");
    let read_ref = |branch: &str| -> Option<String> {
        std::fs::read_to_string(repo_dir.join("refs").join(branch))
            .ok()
            .map(|s| s.trim().to_string())
    };
    let sha = match revision {
        Some(r) if is_commit_sha(r) => r.to_string(),
        Some(branch) => read_ref(branch)
            .ok_or_else(|| SourceError::Resolve(format!("no ref '{branch}' cached for {model}")))?,
        None => match read_ref("main") {
            Some(sha) => sha,
            None => {
                let mut shas: Vec<String> = std::fs::read_dir(&snapshots)
                    .map_err(io_err(&snapshots))?
                    .filter_map(|e| e.ok()?.file_name().into_string().ok())
                    .filter(|n| is_commit_sha(n))
                    .collect();
                shas.sort();
                match shas.as_slice() {
                    [only] => only.clone(),
                    [] => {
                        return Err(SourceError::Resolve(format!(
                            "no snapshot cached for {model}"
                        )));
                    }
                    _ => {
                        return Err(SourceError::Resolve(format!(
                            "several snapshots cached for {model} ({}); pass --revision",
                            shas.join(", ")
                        )));
                    }
                }
            }
        },
    };
    let dir = snapshots.join(&sha);
    if !dir.is_dir() {
        return Err(SourceError::Resolve(format!(
            "revision {sha} of {model} is not cached — run `scripts/dev hf-fetch {model} --revision {sha}`"
        )));
    }
    Ok(HfSnapshot {
        dir,
        repo_id: Some(model.to_string()),
        revision: Some(sha),
    })
}

/// Maps a file read-only.
#[allow(unsafe_code)]
fn map_file(path: &Path) -> Result<Mmap, SourceError> {
    let file = File::open(path).map_err(io_err(path))?;
    // SAFETY: the mapping is read-only and lives only for one conversion. Weight files in the
    // hub cache are immutable blobs; if another process truncated one mid-conversion we could
    // fault, which is the accepted trade-off for not copying multi-GB files into memory.
    unsafe { Mmap::map(&file) }.map_err(io_err(path))
}

struct Shard {
    path: PathBuf,
    map: Mmap,
    data_start: usize,
    metadata: Metadata,
}

/// One source tensor: its dtype, shape and raw little-endian bytes inside the mapping.
#[derive(Debug, Clone, Copy)]
pub struct SourceTensor<'a> {
    pub dtype: SrcDtype,
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

/// All safetensors shards of a snapshot, memory-mapped.
pub struct WeightSet {
    shards: Vec<Shard>,
    index: BTreeMap<String, usize>,
}

impl WeightSet {
    /// Opens `model.safetensors.index.json`'s shards when present, otherwise every
    /// `*.safetensors` file in `dir` (sorted, for determinism).
    pub fn open(dir: &Path) -> Result<Self, SourceError> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut files: Vec<PathBuf> = if index_path.is_file() {
            let text = std::fs::read_to_string(&index_path).map_err(io_err(&index_path))?;
            let json: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| SourceError::Safetensors {
                    path: index_path.clone(),
                    reason: e.to_string(),
                })?;
            let map = json["weight_map"]
                .as_object()
                .ok_or_else(|| SourceError::Safetensors {
                    path: index_path.clone(),
                    reason: "missing weight_map".into(),
                })?;
            let mut names: Vec<&str> = map.values().filter_map(|v| v.as_str()).collect();
            names.sort_unstable();
            names.dedup();
            names.into_iter().map(|n| dir.join(n)).collect()
        } else {
            std::fs::read_dir(dir)
                .map_err(io_err(dir))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
                .collect()
        };
        files.sort();
        if files.is_empty() {
            return Err(SourceError::Resolve(format!(
                "no .safetensors files in {}",
                dir.display()
            )));
        }

        let mut shards = Vec::with_capacity(files.len());
        let mut index = BTreeMap::new();
        for path in files {
            let map = map_file(&path)?;
            let (header_len, metadata) =
                SafeTensors::read_metadata(&map).map_err(|e| SourceError::Safetensors {
                    path: path.clone(),
                    reason: e.to_string(),
                })?;
            for name in metadata.tensors().into_keys() {
                if index.insert(name.clone(), shards.len()).is_some() {
                    return Err(SourceError::DuplicateTensor(name));
                }
            }
            shards.push(Shard {
                path,
                map,
                data_start: 8 + header_len,
                metadata,
            });
        }
        Ok(Self { shards, index })
    }

    /// Tensor names in sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Option<SourceTensor<'_>> {
        let shard = &self.shards[*self.index.get(name)?];
        let info = shard.metadata.info(name)?;
        let (begin, end) = info.data_offsets;
        let data = shard
            .map
            .get(shard.data_start + begin..shard.data_start + end)?;
        Some(SourceTensor {
            dtype: info.dtype,
            shape: &info.shape,
            data,
        })
    }

    /// Paths of the mapped shards (for messages).
    pub fn shard_paths(&self) -> impl Iterator<Item = &Path> {
        self.shards.iter().map(|s| s.path.as_path())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(name: &str) -> Result<PathBuf, std::io::Error> {
        let dir = std::env::temp_dir()
            .join("sydrix-convert-source")
            .join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

    #[test]
    fn resolves_repo_ids_in_a_hub_cache() -> Result<(), Box<dyn std::error::Error>> {
        let cache = tmp_dir("hub")?;
        let repo = cache.join("models--Org--Model-1B");
        std::fs::create_dir_all(repo.join("snapshots").join(SHA_A))?;

        // Only one snapshot, no refs/main: pick it.
        let snap = resolve("Org/Model-1B", None, &cache)?;
        assert_eq!(snap.revision.as_deref(), Some(SHA_A));
        assert_eq!(snap.repo_id.as_deref(), Some("Org/Model-1B"));

        // Two snapshots: ambiguous without refs/main or --revision.
        std::fs::create_dir_all(repo.join("snapshots").join(SHA_B))?;
        assert!(resolve("Org/Model-1B", None, &cache).is_err());
        assert_eq!(
            resolve("Org/Model-1B", Some(SHA_B), &cache)?
                .revision
                .as_deref(),
            Some(SHA_B)
        );
        std::fs::create_dir_all(repo.join("refs"))?;
        std::fs::write(repo.join("refs").join("main"), format!("{SHA_A}\n"))?;
        assert_eq!(
            resolve("Org/Model-1B", None, &cache)?.revision.as_deref(),
            Some(SHA_A)
        );

        // A snapshot directory passed directly keeps its origin.
        let direct = resolve(
            repo.join("snapshots").join(SHA_B).to_str().ok_or("path")?,
            None,
            &cache,
        )?;
        assert_eq!(direct.repo_id.as_deref(), Some("Org/Model-1B"));
        assert_eq!(direct.revision.as_deref(), Some(SHA_B));

        assert!(resolve("Org/Missing", None, &cache).is_err());
        assert!(resolve("not-a-repo", None, &cache).is_err());
        Ok(())
    }

    #[test]
    fn plain_directory_has_no_origin() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tmp_dir("plain")?;
        let snap = resolve(dir.to_str().ok_or("path")?, None, &dir)?;
        assert_eq!((snap.repo_id, snap.revision), (None, None));
        Ok(())
    }
}
