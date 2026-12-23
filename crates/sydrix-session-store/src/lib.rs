//! The KV state of idle sessions on disk (ADR-009). This crate knows bytes and token ids, not the
//! engine: its caller exports the state of [`SEGMENT_TOKENS`] tokens at a time into a buffer from
//! here, and gets the same bytes back later.
//!
//! ```text
//! <root>/lock              held by the one process that uses the store
//! <root>/stats.json        totals since the store was created
//! <root>/<id>/state.bin    segments, append-only
//! <root>/<id>/index.json   model, layout, tokens, chained xxh64 of every segment; replaced atomically
//! ```
//!
//! Only segments named in `index.json` count, and only if their hash matches, so a file that was
//! cut short or overwritten halfway costs a recomputation and nothing else. The hash of a segment
//! covers its state, its tokens and the hash before it: state is never given for other tokens. The state gives the
//! conversation away: directories are 0700, files 0600, and Time Machine skips them.
//!
//! File work runs on a thread of the store. The caller keeps its own thread: it only waits for a
//! buffer, for as long as it chooses to, or for a restore it asked for.

mod files;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SendError, Sender, TryRecvError, channel};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use files::{Command, Index, Reply};

/// Tokens per segment, the unit of writing, checking and restoring.
pub const SEGMENT_TOKENS: usize = 32;
/// Segments in flight between the caller and the disk.
const BUFFERS: usize = 2;

/// What the bytes belong to. State is only valid for the same weights and the same layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelKey {
    /// Where the model file is. Entries of the same place with another hash are stale.
    pub path: String,
    /// Hash of the file's header, which names the hash of every tensor.
    pub header_hash: u64,
    pub file_bytes: u64,
    pub layout_id: u64,
    pub bytes_per_token: u64,
    /// To go on after some tokens, the state of this many before must be whole. That of older ones
    /// may lack what layers with a window of the context no longer read. 0: always whole.
    pub window: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// All entries together; the least recently used ones go first.
    pub quota_bytes: u64,
    /// Nothing is written that would leave less than this free on the disk.
    pub min_free_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            quota_bytes: 8 << 30,
            min_free_bytes: 20 << 30,
        }
    }
}

/// Totals since the store was created.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Totals {
    pub written_bytes: u64,
    pub restores: u64,
    pub restored_tokens: u64,
}

/// One stored conversation, as `sydrix cache list` shows it.
#[derive(Debug, Clone)]
pub struct EntryInfo {
    pub id: String,
    pub model: String,
    pub tokens: usize,
    pub bytes: u64,
    pub last_used: SystemTime,
}

struct Entry {
    id: String,
    index: Index,
    last_used: SystemTime,
}

impl Entry {
    fn bytes(&self) -> u64 {
        (self.index.segments.len() as u64).saturating_mul(segment_bytes(&self.index.model))
    }
}

/// Saturates: the model of an entry on disk is whatever its index says.
fn segment_bytes(model: &ModelKey) -> u64 {
    (SEGMENT_TOKENS as u64).saturating_mul(model.bytes_per_token)
}

/// Segments of `entry` to write next, from [`SessionStore::plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    entry: String,
    pub segments: std::ops::Range<usize>,
}

/// A stored prefix of a prompt, from [`SessionStore::lookup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Match {
    entry: String,
    /// Tokens of the prompt whose state is stored, a multiple of [`SEGMENT_TOKENS`].
    pub tokens: usize,
}

pub struct SessionStore {
    model: ModelKey,
    limits: Limits,
    root: PathBuf,
    entries: Vec<Entry>,
    totals: Totals,
    spare: Vec<Vec<u8>>,
    /// Buffers that exist: spare, with the disk, or with the caller.
    allocated: usize,
    /// Writes and reads sent whose reply has not been received.
    in_flight: usize,
    commands: Option<Sender<Command>>,
    replies: Receiver<Reply>,
    /// Set by the I/O thread when a write fails; nothing is written any more.
    broken: Arc<AtomicBool>,
    disk_is_low: bool,
    io: Option<std::thread::JoinHandle<()>>,
    /// Keeps other processes out until it is closed.
    _lock: std::fs::File,
}

/// How many leading tokens `a` and `b` share.
pub fn common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl SessionStore {
    /// Opens (or creates) the store at `root`. Fails when another process uses it. Entries that
    /// cannot be read, or that belong to an older file at the place of `model`, are deleted.
    pub fn open(root: &Path, model: ModelKey, limits: Limits) -> std::io::Result<Self> {
        let lock = files::lock(root)?;
        let mut entries = Vec::new();
        for (id, found) in files::scan(root)? {
            let stale = |m: &ModelKey| m.path == model.path && *m != model;
            match found {
                Some((index, last_used)) if !stale(&index.model) => entries.push(Entry {
                    id,
                    index,
                    last_used,
                }),
                _ => files::remove(root, &id)?,
            }
        }
        let broken = Arc::new(AtomicBool::new(false));
        let (commands, inbox) = channel();
        let (outbox, replies) = channel();
        let worker = files::Worker::new(root.to_path_buf(), Arc::clone(&broken));
        let io = std::thread::Builder::new()
            .name("sydrix-session-io".into())
            .spawn(move || worker.run(&inbox, &outbox))?;
        Ok(Self {
            totals: files::read_totals(root),
            model,
            limits,
            root: root.to_path_buf(),
            entries,
            spare: Vec::new(),
            allocated: 0,
            in_flight: 0,
            commands: Some(commands),
            replies,
            broken,
            disk_is_low: false,
            io: Some(io),
            _lock: lock,
        })
    }

    pub fn segment_bytes(&self) -> usize {
        segment_bytes(&self.model) as usize
    }

    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Whether the last [`Self::plan`] was refused because the disk is almost full.
    pub fn disk_is_low(&self) -> bool {
        self.disk_is_low
    }

    pub fn totals(&self) -> Totals {
        self.totals
    }

    fn send(&self, command: Command) {
        if let Some(tx) = &self.commands {
            // The thread only ends when this sender is dropped.
            let _ = tx.send(command);
        }
    }

    fn position(&self, id: &str) -> Option<usize> {
        self.entries.iter().position(|e| e.id == id)
    }

    /// The entry of this model that shares the longest prefix with `tokens`.
    fn closest(&self, tokens: &[i32]) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.index.model == self.model)
            .map(|(i, e)| (i, common_prefix(&e.index.tokens, tokens)))
            .max_by_key(|(_, common)| *common)
    }

    /// The longest stored prefix of `prompt` that a session can continue, if there is a segment.
    pub fn lookup(&self, prompt: &[i32]) -> Option<Match> {
        self.entries
            .iter()
            .filter(|e| e.index.model == self.model)
            .map(|e| Match {
                entry: e.id.clone(),
                tokens: e.index.usable(common_prefix(&e.index.tokens, prompt)),
            })
            .max_by_key(|m| m.tokens)
            .filter(|m| m.tokens > 0)
    }

    /// Reads the state of tokens `from..found.tokens` (`from` a multiple of [`SEGMENT_TOKENS`])
    /// and hands it to `segment` in order: the tokens of one segment, their state and whether it is
    /// whole. Returns how many tokens were delivered; fewer than asked for when a segment is damaged, which also
    /// drops that segment and what follows it from the store. An error of `segment` ends it too.
    pub fn restore<E>(
        &mut self,
        found: &Match,
        from: usize,
        mut segment: impl FnMut(&[i32], &[u8], bool) -> Result<(), E>,
    ) -> Result<usize, E> {
        while self.in_flight > 0 {
            self.receive(None); // writes of an interrupted flush
        }
        // Nobody holds a buffer now; one the caller lost is not missed.
        self.allocated = self.spare.len();
        let Some(at) = self.position(&found.entry) else {
            return Ok(0);
        };
        // `found` may be older than the entry.
        let end = (found.tokens / SEGMENT_TOKENS).min(self.entries[at].index.segments.len());
        let first = from / SEGMENT_TOKENS;
        let bytes = self.segment_bytes();
        let mut asked = first;
        let mut done = first;
        let mut damaged = false;
        let mut failure = None;
        while done < end && !damaged && failure.is_none() {
            while asked < end {
                let Some(buffer) = self.spare_buffer(bytes) else {
                    break;
                };
                let index = &self.entries[at].index;
                let command = Command::Read {
                    id: found.entry.clone(),
                    offset: (asked * bytes) as u64,
                    hash: index.segments[asked],
                    seed: index.seed(asked),
                    buffer,
                };
                self.send_with_buffer(command);
                asked += 1;
            }
            let Ok(reply) = self.replies.recv() else {
                self.in_flight = 0;
                break;
            };
            self.in_flight = self.in_flight.saturating_sub(1);
            if reply.ok {
                let tokens = done * SEGMENT_TOKENS..(done + 1) * SEGMENT_TOKENS;
                let index = &self.entries[at].index;
                match segment(&index.tokens[tokens], &reply.buffer, index.whole[done]) {
                    Ok(()) => done += 1,
                    Err(e) => failure = Some(e),
                }
            } else {
                damaged = true;
            }
            self.spare.push(reply.buffer);
        }
        while self.in_flight > 0 {
            self.receive(None); // reads asked for ahead of a failure
        }
        self.release_buffers();
        if damaged {
            self.cut(at, done);
        }
        if done > first {
            let restored = (done - first) * SEGMENT_TOKENS;
            self.totals.restores = self.totals.restores.saturating_add(1);
            self.totals.restored_tokens =
                self.totals.restored_tokens.saturating_add(restored as u64);
            self.entries[at].last_used = SystemTime::now();
            self.send(Command::Touch(found.entry.clone()));
            self.send(Command::Totals(self.totals));
        }
        match failure {
            Some(e) => Err(e),
            None => Ok((done - first) * SEGMENT_TOKENS),
        }
    }

    /// Forgets the segments from `keep` on.
    fn cut(&mut self, at: usize, keep: usize) {
        if keep == 0 {
            let entry = self.entries.remove(at);
            self.send(Command::Remove(entry.id));
            return;
        }
        self.entries[at].index.truncate(keep);
        self.send(Command::Commit {
            id: self.entries[at].id.clone(),
            index: self.entries[at].index.clone(),
        });
    }

    /// What of a session holding `tokens` is not stored yet, as whole segments. Makes room for it
    /// by evicting other entries. `None` when there is nothing to write or no room.
    ///
    /// The session continues the entry it shares at least half of that entry with: a changed end
    /// is overwritten. Otherwise it is another conversation and gets an entry of its own.
    pub fn plan(&mut self, tokens: &[i32]) -> Option<Plan> {
        if self.broken.load(Ordering::Acquire) {
            return None;
        }
        self.reap();
        if self.in_flight == 0 {
            self.allocated = self.spare.len(); // a new flush holds nothing yet
        }
        let end = tokens.len() / SEGMENT_TOKENS;
        let closest = self
            .closest(tokens)
            .filter(|&(i, common)| common > 0 && 2 * common >= self.entries[i].index.tokens.len());
        let first = closest.map_or(0, |(_, common)| common / SEGMENT_TOKENS);
        if first >= end {
            return None;
        }
        let id = match closest {
            Some((i, _)) => self.entries[i].id.clone(),
            None => files::new_id(),
        };
        // Room for the entry as it will be; what it has now is replaced.
        let segment = segment_bytes(&self.model);
        let wanted = end as u64 * segment;
        let mut others: u64 = (self.entries.iter())
            .filter(|e| e.id != id)
            .map(Entry::bytes)
            .fold(0, u64::saturating_add);
        if wanted > self.limits.quota_bytes {
            return None;
        }
        let mut by_age: Vec<&Entry> = self.entries.iter().filter(|e| e.id != id).collect();
        by_age.sort_by_key(|e| e.last_used);
        let mut free = files::free_bytes(&self.root)?;
        let mut evicted = Vec::new();
        for entry in by_age {
            if others.saturating_add(wanted) <= self.limits.quota_bytes {
                break;
            }
            others = others.saturating_sub(entry.bytes());
            free = free.saturating_add(entry.bytes());
            evicted.push(entry.id.clone());
        }
        let new_bytes = (end - first) as u64 * segment;
        self.disk_is_low = free < self.limits.min_free_bytes.saturating_add(new_bytes);
        if self.disk_is_low {
            return None; // before anything is lost
        }
        for id in evicted {
            self.entries.retain(|e| e.id != id);
            self.send(Command::Remove(id));
        }
        match self.position(&id) {
            Some(i) => self.entries[i].index.truncate(first),
            None => self.entries.push(Entry {
                id: id.clone(),
                index: Index::new(self.model.clone()),
                last_used: SystemTime::now(),
            }),
        }
        Some(Plan {
            entry: id,
            segments: first..end,
        })
    }

    /// A buffer of [`Self::segment_bytes`], waiting up to `timeout` for the disk to catch up.
    pub fn buffer(&mut self, timeout: Duration) -> Option<Vec<u8>> {
        let bytes = self.segment_bytes();
        if let Some(buffer) = self.spare_buffer(bytes) {
            return Some(buffer);
        }
        self.receive(Some(timeout));
        self.spare.pop()
    }

    /// Queues the next segment of `plan`: the state of `tokens`, which are [`SEGMENT_TOKENS`], and
    /// whether it is whole.
    pub fn write(&mut self, plan: &Plan, tokens: &[i32], state: Vec<u8>, whole: bool) {
        let Some(at) = self.position(&plan.entry) else {
            self.spare.push(state);
            return;
        };
        let bytes = state.len() as u64;
        let index = &mut self.entries[at].index;
        let offset = index.segments.len() as u64 * bytes;
        let prev = index.segments.last().copied().unwrap_or(0);
        index.segments.push(files::segment_hash(
            &state,
            files::seed(prev, tokens, whole),
        ));
        index.whole.push(whole);
        index.tokens.extend_from_slice(tokens);
        self.totals.written_bytes = self.totals.written_bytes.saturating_add(bytes);
        self.send_with_buffer(Command::Write {
            id: plan.entry.clone(),
            offset,
            buffer: state,
        });
    }

    /// Makes the segments written so far count. Also after a flush that was cut short.
    pub fn commit(&mut self, plan: &Plan) {
        let Some(at) = self.position(&plan.entry) else {
            return;
        };
        if self.entries[at].index.segments.is_empty() {
            self.entries.remove(at);
            self.send(Command::Remove(plan.entry.clone()));
            return;
        }
        self.entries[at].last_used = SystemTime::now();
        self.send(Command::Commit {
            id: plan.entry.clone(),
            index: self.entries[at].index.clone(),
        });
        self.send(Command::Totals(self.totals));
    }

    /// Frees the buffers once the disk is done with them; false while it is not. The caller holds
    /// no buffer then: one it lost (dropped instead of written) is forgotten.
    pub fn try_release_buffers(&mut self) -> bool {
        self.reap();
        if self.in_flight > 0 {
            return false;
        }
        self.release_buffers();
        true
    }

    fn release_buffers(&mut self) {
        self.allocated = 0;
        self.spare = Vec::new();
    }

    /// Takes the replies that are there.
    fn reap(&mut self) {
        loop {
            match self.replies.try_recv() {
                Ok(reply) => self.received(reply),
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.in_flight = 0;
                    break;
                }
            }
        }
    }

    fn received(&mut self, reply: Reply) {
        self.in_flight = self.in_flight.saturating_sub(1);
        self.spare.push(reply.buffer);
    }

    fn spare_buffer(&mut self, bytes: usize) -> Option<Vec<u8>> {
        if let Some(buffer) = self.spare.pop() {
            return Some(buffer);
        }
        (self.allocated < BUFFERS).then(|| {
            self.allocated += 1;
            vec![0; bytes]
        })
    }

    /// A `Write` or `Read`: its buffer comes back with the reply.
    fn send_with_buffer(&mut self, command: Command) {
        let Some(tx) = &self.commands else {
            return;
        };
        match tx.send(command) {
            Ok(()) => self.in_flight += 1,
            // The thread is gone: the buffer is still ours.
            Err(SendError(Command::Write { buffer, .. } | Command::Read { buffer, .. })) => {
                self.spare.push(buffer);
            }
            Err(_) => {}
        }
    }

    fn receive(&mut self, timeout: Option<Duration>) {
        let reply = match timeout {
            Some(t) => self.replies.recv_timeout(t).ok(),
            None => self.replies.recv().ok(),
        };
        match reply {
            Some(reply) => self.received(reply),
            // Without its thread the store has lost what it had sent.
            None if timeout.is_none() => self.in_flight = 0,
            None => {}
        }
    }
}

impl Drop for SessionStore {
    fn drop(&mut self) {
        self.commands = None; // the thread finishes what is queued and ends
        if let Some(io) = self.io.take() {
            let _ = io.join();
        }
    }
}

/// The entries at `root`, the most recently used first, and the totals. Reads only.
pub fn list(root: &Path) -> std::io::Result<(Vec<EntryInfo>, Totals)> {
    let mut out: Vec<EntryInfo> = files::scan(root)?
        .into_iter()
        .filter_map(|(id, found)| {
            let (index, last_used) = found?;
            Some(EntryInfo {
                id,
                tokens: index.tokens.len(),
                bytes: (index.segments.len() as u64).saturating_mul(segment_bytes(&index.model)),
                model: index.model.path,
                last_used,
            })
        })
        .collect();
    out.sort_by_key(|e| std::cmp::Reverse(e.last_used));
    Ok((out, files::read_totals(root)))
}

/// Deletes every entry and the totals; returns how many entries there were. Fails while a process
/// uses the store.
pub fn clear(root: &Path) -> std::io::Result<usize> {
    if !root.exists() {
        return Ok(0);
    }
    let _lock = files::lock(root)?;
    let entries = files::scan(root)?;
    for (id, _) in &entries {
        files::remove(root, id)?;
    }
    files::remove_totals(root)?;
    Ok(entries.len())
}

/// Hash that tells model files apart, for [`ModelKey::header_hash`].
pub fn header_hash(header: &[u8]) -> u64 {
    files::hash(header)
}

fn unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

#[cfg(test)]
mod tests;
