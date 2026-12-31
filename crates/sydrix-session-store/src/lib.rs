//! The KV state of idle sessions on disk (ADR-009). This crate knows bytes and token ids, not the
//! engine: its caller exports the state of [`SEGMENT_TOKENS`] tokens at a time into a buffer from
//! here, and gets the same bytes back later.
//!
//! ```text
//! <root>/lock              held by the one process that uses the store
//! <root>/stats.json        totals since the store was created
//! <root>/<id>/state.bin    segments, append-only
//! <root>/<id>/point-N.bin  the recurrent state after N tokens, behind the state of the last N % 32
//! <root>/<id>/index.json   model, layout, tokens, chained xxh64 of every part; replaced atomically
//! ```
//!
//! Recurrent state (ADR-018) is not made of tokens: a session can only go on where all of it was
//! stored. Such a place is a point. It is large, so an entry has at most [`MAX_POINTS`].
//!
//! Only segments and points named in `index.json` count, and only if their hash matches, so a file that was
//! cut short or overwritten halfway costs a recomputation and nothing else. The hash of a segment
//! covers its state, its tokens and the hash before it: state is never given for other tokens. The
//! state gives the conversation away: directories are 0700, files 0600, and Time Machine skips them.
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

use files::{Command, Index, Place, Point, Reply};

/// Tokens per segment, the unit of writing, checking and restoring.
pub const SEGMENT_TOKENS: usize = 32;
/// Parts in flight between the caller and the disk.
const BUFFERS: usize = 2;
/// Points of one entry: the two of the last turn, and one to go back to when it is asked again.
const MAX_POINTS: usize = 3;

/// A piece of state that fits a buffer: what is written, checked and read at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    /// The state of `n` tokens from `first` on: a segment, or fewer that end at a point.
    Tokens { first: usize, n: usize },
    /// `bytes` from `offset` on of the recurrent state after the first `after` tokens.
    Carry {
        after: usize,
        offset: u64,
        bytes: usize,
    },
}

impl Part {
    fn segment(s: usize) -> Self {
        Self::Tokens {
            first: s * SEGMENT_TOKENS,
            n: SEGMENT_TOKENS,
        }
    }

    /// The point it belongs to, if it is not a segment.
    fn point(self) -> Option<usize> {
        match self {
            Self::Tokens { first, n } => (n < SEGMENT_TOKENS).then_some(first + n),
            Self::Carry { after, .. } => Some(after),
        }
    }
}

/// A [`Part`] on its way back to a session, with the tokens it belongs to.
#[derive(Debug, Clone, Copy)]
pub enum Stored<'a> {
    Tokens {
        tokens: &'a [i32],
        state: &'a [u8],
        whole: bool,
    },
    /// The recurrent state after all tokens before it; `offset` 0 comes first.
    Carry { offset: u64, state: &'a [u8] },
}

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
    /// Size of the recurrent state, 0 without any.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub carry_bytes: u64,
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde asks for"
)]
fn is_zero(n: &u64) -> bool {
    *n == 0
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
        self.index.bytes()
    }
}

/// Saturates: the model of an entry on disk is whatever its index says.
fn segment_bytes(model: &ModelKey) -> u64 {
    (SEGMENT_TOKENS as u64).saturating_mul(model.bytes_per_token)
}

/// What of `entry` to write next, in this order, from [`SessionStore::plan`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan {
    entry: String,
    pub parts: Vec<Part>,
}

/// A stored prefix of a prompt, from [`SessionStore::lookup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Match {
    entry: String,
    /// Tokens of the prompt whose state is stored: a multiple of [`SEGMENT_TOKENS`] unless the
    /// model has recurrent state.
    pub tokens: usize,
}

pub struct SessionStore {
    model: ModelKey,
    limits: Limits,
    root: PathBuf,
    entries: Vec<Entry>,
    totals: Totals,
    /// The point whose parts are being written; it counts when it has all of them.
    draft: Option<Point>,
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
            draft: None,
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

    pub fn part_bytes(&self, part: Part) -> usize {
        match part {
            Part::Tokens { n, .. } => n * self.model.bytes_per_token as usize,
            Part::Carry { bytes, .. } => bytes,
        }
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

    /// The longest stored prefix of `prompt` that a session can continue, if there is any.
    pub fn lookup(&self, prompt: &[i32]) -> Option<Match> {
        self.entries
            .iter()
            .filter(|e| e.index.model == self.model)
            .map(|e| Match {
                entry: e.id.clone(),
                tokens: e.index.usable(prompt),
            })
            .max_by_key(|m| m.tokens)
            .filter(|m| m.tokens > 0)
    }

    /// Reads the state of tokens `from..found.tokens` (`from` a multiple of [`SEGMENT_TOKENS`])
    /// and hands it to `stored` in order: the state of tokens, a segment at a time, then the
    /// recurrent state after them if the model has any. Returns how many tokens were delivered;
    /// fewer than asked for when a part is damaged, which also drops that part and what depends on
    /// it from the store. With recurrent state it is all of them or none. An error of `stored` ends
    /// it too.
    pub fn restore<E>(
        &mut self,
        found: &Match,
        from: usize,
        mut stored: impl FnMut(Stored<'_>) -> Result<(), E>,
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
        let index = &self.entries[at].index;
        let point = index.points.iter().find(|p| p.tokens == found.tokens);
        if self.model.carry_bytes != 0 && point.is_none() {
            return Ok(0);
        }
        let point = point.cloned();
        let body = point.as_ref().map_or(found.tokens, Point::body);
        let end = (body / SEGMENT_TOKENS).min(index.segments.len());
        let first = from / SEGMENT_TOKENS;
        let mut parts: Vec<Part> = (first..end).map(Part::segment).collect();
        let segments = parts.len();
        if point.is_some() {
            parts.extend(files::point_parts(&self.model, found.tokens));
        }
        let (mut asked, mut done) = (0, 0);
        let mut damaged = false;
        let mut failure = None;
        while done < parts.len() && !damaged && failure.is_none() {
            while asked < parts.len() {
                let part = parts[asked];
                let Some(mut buffer) = self.spare_buffer() else {
                    break;
                };
                buffer.truncate(self.part_bytes(part));
                let index = &self.entries[at].index;
                let (hash, seed) = match &point {
                    Some(p) if asked >= segments => {
                        let k = asked - segments;
                        (p.parts[k], index.point_seed(p, k))
                    }
                    _ => (index.segments[first + asked], index.seed(first + asked)),
                };
                self.send_with_buffer(Command::Read {
                    place: Place::new(&found.entry, &self.model, part),
                    hash,
                    seed,
                    buffer,
                });
                asked += 1;
            }
            let Ok(reply) = self.replies.recv() else {
                self.in_flight = 0;
                break;
            };
            self.in_flight = self.in_flight.saturating_sub(1);
            if reply.ok {
                let index = &self.entries[at].index;
                let state = &reply.buffer[..];
                let given = match (parts[done], &point) {
                    (Part::Carry { offset, .. }, _) => Stored::Carry { offset, state },
                    (Part::Tokens { .. }, Some(p)) if done >= segments => Stored::Tokens {
                        tokens: &p.tail,
                        state,
                        whole: p.whole,
                    },
                    (Part::Tokens { first, n }, _) => Stored::Tokens {
                        tokens: &index.tokens[first..first + n],
                        state,
                        whole: index.whole[first / SEGMENT_TOKENS],
                    },
                };
                match stored(given) {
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
        let delivered = match &point {
            Some(p) if done == parts.len() => p.tokens.saturating_sub(first * SEGMENT_TOKENS),
            Some(_) => 0,
            None => done * SEGMENT_TOKENS,
        };
        if damaged && done < segments {
            self.cut(at, first + done);
        } else if damaged {
            self.entries[at]
                .index
                .points
                .retain(|p| p.tokens != found.tokens);
            self.commit_entry(at);
        }
        if delivered > 0 {
            self.totals.restores = self.totals.restores.saturating_add(1);
            self.totals.restored_tokens =
                self.totals.restored_tokens.saturating_add(delivered as u64);
            self.entries[at].last_used = SystemTime::now();
            self.send(Command::Touch(found.entry.clone()));
            self.send(Command::Totals(self.totals));
        }
        match failure {
            Some(e) => Err(e),
            None => Ok(delivered),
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
        self.commit_entry(at);
    }

    fn commit_entry(&self, at: usize) {
        self.send(Command::Commit {
            id: self.entries[at].id.clone(),
            index: self.entries[at].index.clone(),
        });
    }

    /// What of a session holding `tokens` is not stored yet: whole segments and, for a model with
    /// recurrent state, a point after so many tokens as `points` says (in ascending order), unless
    /// a session could go on fewer than `min_gain` tokens before it anyway. Makes room for it by
    /// evicting other entries. `None` when there is nothing to write or no room.
    ///
    /// The session continues the entry it shares at least half of that entry with: a changed end
    /// is overwritten. Otherwise it is another conversation and gets an entry of its own.
    pub fn plan(&mut self, tokens: &[i32], points: &[usize], min_gain: usize) -> Option<Plan> {
        self.draft = None;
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
        // A conversation that is only shorter than what is stored overwrites nothing.
        let keep = match closest {
            Some((i, _)) if first >= end => self.entries[i].index.segments.len(),
            _ => first,
        };
        let mut kept: Vec<usize> = closest.map_or_else(Vec::new, |(i, _)| {
            (self.entries[i].index.points.iter())
                .filter(|p| p.body() <= keep * SEGMENT_TOKENS && p.agrees(tokens))
                .map(|p| p.tokens)
                .collect()
        });
        let mut new: Vec<usize> = Vec::new();
        for &n in points {
            let before = kept.iter().chain(&new).filter(|&&p| p <= n).max();
            let gain = n - before.copied().unwrap_or(0);
            if self.model.carry_bytes != 0 && n <= tokens.len() && gain >= min_gain.max(1) {
                new.push(n);
            }
        }
        if !new.is_empty() {
            kept.retain(|&p| p <= tokens.len()); // what is asked for now goes first
        }
        let mut last_points: Vec<usize> = kept.iter().chain(&new).copied().collect();
        last_points.sort_unstable();
        last_points.drain(..last_points.len().saturating_sub(MAX_POINTS));
        new.retain(|n| last_points.contains(n));
        if first >= end && new.is_empty() {
            return None;
        }
        let id = match closest {
            Some((i, _)) => self.entries[i].id.clone(),
            None => files::new_id(),
        };
        // Room for the entry as it will be; what it has now is replaced.
        let segment = segment_bytes(&self.model);
        let point_bytes = |points: &[usize]| -> u64 {
            (points.iter().map(|&n| files::point_bytes(&self.model, n))).sum()
        };
        let wanted = end.max(keep) as u64 * segment + point_bytes(&last_points);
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
        let new_bytes = end.saturating_sub(first) as u64 * segment + point_bytes(&new);
        self.disk_is_low = free < self.limits.min_free_bytes.saturating_add(new_bytes);
        if self.disk_is_low {
            return None; // before anything is lost
        }
        for id in evicted {
            self.entries.retain(|e| e.id != id);
            self.send(Command::Remove(id));
        }
        match self.position(&id) {
            Some(i) => {
                let index = &mut self.entries[i].index;
                index.truncate(keep);
                index.points.retain(|p| kept.contains(&p.tokens));
            }
            None => self.entries.push(Entry {
                id: id.clone(),
                index: Index::new(self.model.clone()),
                last_used: SystemTime::now(),
            }),
        }
        // A point as soon as its segments are there: a flush may be cut short.
        let mut parts = Vec::new();
        let mut new = new.into_iter().peekable();
        for s in first..=end.max(first) {
            while let Some(n) = new.next_if(|n| n / SEGMENT_TOKENS <= s) {
                parts.extend(files::point_parts(&self.model, n));
            }
            if s < end {
                parts.push(Part::segment(s));
            }
        }
        Some(Plan { entry: id, parts })
    }

    /// A buffer for `part`, waiting up to `timeout` for the disk to catch up.
    pub fn buffer(&mut self, part: Part, timeout: Duration) -> Option<Vec<u8>> {
        let mut buffer = self.spare_buffer().or_else(|| {
            self.receive(Some(timeout));
            self.spare_buffer()
        })?;
        buffer.truncate(self.part_bytes(part));
        Some(buffer)
    }

    /// Queues `part`, the next one of `plan`, of a session holding `tokens`. `whole`: whether the
    /// tokens of a [`Part::Tokens`] had all of their state.
    pub fn write(&mut self, plan: &Plan, part: Part, tokens: &[i32], state: Vec<u8>, whole: bool) {
        let Some(at) = self.position(&plan.entry) else {
            self.spare.push(state);
            return;
        };
        let index = &mut self.entries[at].index;
        match part {
            Part::Tokens { first, n } if n == SEGMENT_TOKENS => {
                let own = &tokens[first..first + n];
                let prev = index.segments.last().copied().unwrap_or(0);
                let seed = files::seed(prev, own, whole);
                index.segments.push(files::segment_hash(&state, seed));
                index.whole.push(whole);
                index.tokens.extend_from_slice(own);
            }
            Part::Tokens { first, n } => {
                self.draft = Some(Point {
                    tokens: first + n,
                    tail: tokens[first..first + n].to_vec(),
                    whole,
                    parts: Vec::new(),
                });
            }
            Part::Carry { after, offset, .. } => {
                if offset == 0 && after % SEGMENT_TOKENS == 0 {
                    self.draft = Some(Point {
                        tokens: after,
                        tail: Vec::new(),
                        whole: true,
                        parts: Vec::new(),
                    });
                }
            }
        }
        if let Some(n) = part.point() {
            let Some(mut draft) = self.draft.take_if(|d| d.tokens == n) else {
                self.spare.push(state); // its first part never came
                return;
            };
            let seed = index.point_seed(&draft, draft.parts.len());
            draft.parts.push(files::segment_hash(&state, seed));
            if draft.parts.len() < files::point_parts(&self.model, n).count() {
                self.draft = Some(draft);
            } else {
                index.points.retain(|p| p.tokens != n);
                index.points.push(draft);
                index.points.sort_by_key(|p| p.tokens);
                if index.points.len() > MAX_POINTS {
                    index.points.remove(0);
                }
            }
        }
        self.totals.written_bytes = self.totals.written_bytes.saturating_add(state.len() as u64);
        self.send_with_buffer(Command::Write {
            place: Place::new(&plan.entry, &self.model, part),
            buffer: state,
        });
    }

    /// Makes the segments and points written so far count. Also after a flush that was cut short.
    pub fn commit(&mut self, plan: &Plan) {
        self.draft = None;
        let Some(at) = self.position(&plan.entry) else {
            return;
        };
        if self.entries[at].index.segments.is_empty() {
            self.entries.remove(at);
            self.send(Command::Remove(plan.entry.clone()));
            return;
        }
        self.entries[at].last_used = SystemTime::now();
        self.commit_entry(at);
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

    /// Of [`Self::segment_bytes`]; the last user may have made it shorter.
    fn spare_buffer(&mut self) -> Option<Vec<u8>> {
        let bytes = self.segment_bytes();
        if let Some(mut buffer) = self.spare.pop() {
            buffer.resize(bytes, 0);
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
                bytes: index.bytes(),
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
