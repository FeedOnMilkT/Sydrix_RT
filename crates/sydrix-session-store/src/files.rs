//! The files of the store and the thread that reads and writes them.

use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{ErrorKind, Result, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::time::SystemTime;

use serde::{Deserialize, Serialize};

use crate::{ModelKey, SEGMENT_TOKENS, Totals, segment_bytes};

const FORMAT: u32 = 3;
const STATE: &str = "state.bin";
const INDEX: &str = "index.json";
const TOTALS: &str = "stats.json";
const LOCK: &str = "lock";
/// Entry ids are `s-<hex>`: nothing else under the root is ever deleted.
const ID_PREFIX: &str = "s-";
/// What `tmutil addexclusion` sets: the binary plist of the string "com.apple.backupd". The command
/// itself can take ten seconds.
const BACKUP_EXCLUSION: &[u8] = b"bplist00_\x10\x11com.apple.backupd\x08\
    \0\0\0\0\0\0\x01\x01\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\x1c";
/// An entry directory and, if its index is usable, what it says and when it was used last.
pub type Found = (String, Option<(Index, SystemTime)>);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Index {
    format: u32,
    pub model: ModelKey,
    /// `SEGMENT_TOKENS` per segment.
    pub tokens: Vec<i32>,
    /// xxh64 of every segment's state, seeded by [`seed`].
    pub segments: Vec<u64>,
    /// Whether every token of a segment had all of its state, see [`ModelKey::window`].
    pub whole: Vec<bool>,
}

impl Index {
    pub fn new(model: ModelKey) -> Self {
        Self {
            format: FORMAT,
            model,
            tokens: Vec::new(),
            segments: Vec::new(),
            whole: Vec::new(),
        }
    }

    /// Forgets the segments from `keep` on.
    pub fn truncate(&mut self, keep: usize) {
        self.segments.truncate(keep);
        self.whole.truncate(keep);
        self.tokens.truncate(keep * SEGMENT_TOKENS);
    }

    /// Seed of the hash of segment `s`, which must exist.
    pub fn seed(&self, s: usize) -> u64 {
        seed(
            s.checked_sub(1).map_or(0, |k| self.segments[k]),
            &self.tokens[s * SEGMENT_TOKENS..(s + 1) * SEGMENT_TOKENS],
            self.whole[s],
        )
    }

    /// Most of the first `tokens` tokens after which a session can go on: the state of the last
    /// [`ModelKey::window`] of them is whole.
    pub fn usable(&self, tokens: usize) -> usize {
        let mut end = tokens / SEGMENT_TOKENS;
        loop {
            let first = (end * SEGMENT_TOKENS).saturating_sub(self.model.window as usize);
            match (first / SEGMENT_TOKENS..end).find(|&s| !self.whole[s]) {
                // Whatever ends behind it needs it too.
                Some(s) => end = s,
                None => return end * SEGMENT_TOKENS,
            }
        }
    }
}

pub fn hash(bytes: &[u8]) -> u64 {
    xxhash_rust::xxh64::xxh64(bytes, 0)
}

/// Seed of the hash of a segment: its tokens and, through `prev` (the hash of the segment before,
/// 0 for the first), everything before them. The state of a token depends on all of those, so an
/// index that was edited cannot make state fit tokens it was not computed for, nor pass for whole.
pub fn seed(prev: u64, tokens: &[i32], whole: bool) -> u64 {
    let mut bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
    bytes.push(u8::from(whole));
    xxhash_rust::xxh64::xxh64(&bytes, prev)
}

pub fn segment_hash(state: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh64::xxh64(state, seed)
}

pub fn new_id() -> String {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{ID_PREFIX}{:x}-{n:x}", crate::unix_nanos())
}

/// Creates `root` if needed and takes its lock, which lasts until the file is closed.
pub fn lock(root: &Path) -> Result<File> {
    if !root.exists() {
        DirBuilder::new().recursive(true).mode(0o700).create(root)?;
        // Best effort: without it a backup keeps old conversations.
        let _ = rustix::fs::setxattr(
            root,
            "com.apple.metadata:com_apple_backup_excludeItem",
            BACKUP_EXCLUSION,
            rustix::fs::XattrFlags::empty(),
        );
    }
    let file = private(OpenOptions::new().create(true).truncate(false)).open(root.join(LOCK))?;
    file.try_lock().map_err(|e| match e {
        std::fs::TryLockError::WouldBlock => std::io::Error::new(
            ErrorKind::ResourceBusy,
            format!("{} is in use by another sydrix process", root.display()),
        ),
        std::fs::TryLockError::Error(e) => e,
    })?;
    Ok(file)
}

fn private(options: &mut OpenOptions) -> &mut OpenOptions {
    options.read(true).write(true).mode(0o600)
}

/// Every entry directory; `None` for one whose index is missing, damaged or of another format.
pub fn scan(root: &Path) -> Result<Vec<Found>> {
    let dirs = match std::fs::read_dir(root) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        dirs => dirs?,
    };
    let mut out = Vec::new();
    for dir in dirs {
        let dir = dir?;
        let Ok(id) = dir.file_name().into_string() else {
            continue;
        };
        if id.starts_with(ID_PREFIX) && dir.file_type()?.is_dir() {
            out.push((id, read_index(&dir.path())));
        }
    }
    Ok(out)
}

fn read_index(dir: &Path) -> Option<(Index, SystemTime)> {
    let path = dir.join(INDEX);
    let mut index: Index = serde_json::from_slice(&std::fs::read(&path).ok()?).ok()?;
    let segment = segment_bytes(&index.model);
    if index.format != FORMAT || segment == 0 {
        return None;
    }
    // A state file cut short still has its first segments.
    let there = std::fs::metadata(dir.join(STATE)).ok()?.len() / segment;
    let whole = (index.tokens.len() / SEGMENT_TOKENS)
        .min(index.segments.len())
        .min(index.whole.len())
        .min(there as usize);
    if whole == 0 {
        return None;
    }
    index.truncate(whole);
    let used = std::fs::metadata(&path).and_then(|m| m.modified()).ok()?;
    Some((index, used))
}

pub fn remove(root: &Path, id: &str) -> Result<()> {
    match std::fs::remove_dir_all(root.join(id)) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        r => r,
    }
}

pub fn read_totals(root: &Path) -> Totals {
    std::fs::read(root.join(TOTALS))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub fn remove_totals(root: &Path) -> Result<()> {
    match std::fs::remove_file(root.join(TOTALS)) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        r => r,
    }
}

pub fn free_bytes(root: &Path) -> Option<u64> {
    let s = rustix::fs::statvfs(root).ok()?;
    Some(s.f_bavail * s.f_frsize)
}

/// Replaces `path` as a whole. No fsync: what a power cut loses is a cache, and hashes tell.
fn replace(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    let done = private(OpenOptions::new().create(true).truncate(true))
        .open(&tmp)
        .and_then(|mut f| f.write_all(bytes))
        .and_then(|()| std::fs::rename(&tmp, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp); // a full disk must not keep half a file
    }
    done
}

pub enum Command {
    Write {
        id: String,
        offset: u64,
        buffer: Vec<u8>,
    },
    Read {
        id: String,
        offset: u64,
        hash: u64,
        seed: u64,
        buffer: Vec<u8>,
    },
    Commit {
        id: String,
        index: Index,
    },
    Touch(String),
    Remove(String),
    Totals(Totals),
}

/// Answer to every `Write` and `Read`, in order.
pub struct Reply {
    pub buffer: Vec<u8>,
    pub ok: bool,
}

pub struct Worker {
    root: PathBuf,
    broken: Arc<AtomicBool>,
    /// The state file used last.
    open: Option<(String, File)>,
    /// A failure that does not stop the writing has been told.
    warned: bool,
}

impl Worker {
    pub fn new(root: PathBuf, broken: Arc<AtomicBool>) -> Self {
        Self {
            root,
            broken,
            open: None,
            warned: false,
        }
    }

    pub fn run(mut self, commands: &Receiver<Command>, replies: &Sender<Reply>) {
        while let Ok(command) = commands.recv() {
            // A failed write of state or index stops all writing: the index must not name what is
            // not there. Totals and the rest only cost a message.
            let mut vital = true;
            let result = match command {
                Command::Write { id, offset, buffer } => {
                    let r = self.write(&id, offset, &buffer);
                    let ok = r.is_ok();
                    let _ = replies.send(Reply { buffer, ok });
                    r
                }
                Command::Read {
                    id,
                    offset,
                    hash: want,
                    seed,
                    mut buffer,
                } => {
                    // A segment that cannot be read is as good as a damaged one.
                    let ok = self
                        .state(&id)
                        .and_then(|f| f.read_exact_at(&mut buffer, offset))
                        .is_ok()
                        && segment_hash(&buffer, seed) == want;
                    let _ = replies.send(Reply { buffer, ok });
                    Ok(())
                }
                Command::Commit { .. } if self.broken.load(Ordering::Acquire) => Ok(()),
                Command::Commit { id, index } => serde_json::to_vec(&index)
                    .map_err(std::io::Error::from)
                    .and_then(|bytes| replace(&self.root.join(&id).join(INDEX), &bytes))
                    .and_then(|()| self.trim(&id, &index)),
                Command::Touch(id) => {
                    vital = false;
                    File::open(self.root.join(id).join(INDEX))
                        .and_then(|f| f.set_modified(SystemTime::now()))
                }
                Command::Remove(id) => {
                    vital = false;
                    self.open.take_if(|(open, _)| *open == id);
                    remove(&self.root, &id)
                }
                Command::Totals(totals) => {
                    vital = false;
                    serde_json::to_vec(&totals)
                        .map_err(std::io::Error::from)
                        .and_then(|bytes| replace(&self.root.join(TOTALS), &bytes))
                }
            };
            if let Err(e) = result {
                if vital && !self.broken.swap(true, Ordering::AcqRel) {
                    eprintln!("[session cache] writing stopped: {e}");
                } else if !vital && !self.warned {
                    self.warned = true;
                    eprintln!("[session cache] {e}");
                }
            }
        }
    }

    fn write(&mut self, id: &str, offset: u64, bytes: &[u8]) -> Result<()> {
        if self.broken.load(Ordering::Acquire) {
            return Ok(());
        }
        self.state(id)?.write_all_at(bytes, offset)
    }

    /// Cuts what the index of `id` does not name from the end of its state file: the quota counts
    /// what the indexes name, and the disk must not hold more.
    fn trim(&mut self, id: &str, index: &Index) -> Result<()> {
        let keep = (index.segments.len() as u64).saturating_mul(segment_bytes(&index.model));
        let file = self.state(id)?;
        if file.metadata()?.len() > keep {
            file.set_len(keep)?;
        }
        Ok(())
    }

    /// The state file of `id`, past the system's file cache: the point is to free memory.
    fn state(&mut self, id: &str) -> Result<&File> {
        if self.open.as_ref().is_none_or(|(open, _)| open != id) {
            let dir = self.root.join(id);
            DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
            let file =
                private(OpenOptions::new().create(true).truncate(false)).open(dir.join(STATE))?;
            rustix::fs::fcntl_nocache(&file, true)?;
            self.open = Some((id.to_string(), file));
        }
        match &self.open {
            Some((_, file)) => Ok(file),
            None => Err(ErrorKind::NotFound.into()),
        }
    }
}
