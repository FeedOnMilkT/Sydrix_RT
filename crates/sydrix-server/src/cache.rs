//! When the state of a session goes to disk and comes back (ADR-009 ②, ⑤): the policy between the
//! engine thread and `sydrix-session-store`. Everything here runs between requests.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use sydrix::Session;
use sydrix_format::store::sydrix_home;
use sydrix_session_store::{Limits, ModelKey, SEGMENT_TOKENS, SessionStore, header_hash};

use crate::worker::Job;

/// Prefills shorter than this say little about the speed of long ones.
const RATE_MIN_TOKENS: usize = 64;
/// How long a save waits for the disk before it looks for a request again.
const POLL: Duration = Duration::from_millis(2);

#[derive(Debug, Clone)]
pub struct CacheOptions {
    /// Where the files are; `None` = [`root`].
    pub root: Option<PathBuf>,
    pub limits: Limits,
    /// How long a session is left alone before it is saved.
    pub idle_delay: Duration,
    /// A session that costs less than this to recompute is not written.
    pub worth_saving: Duration,
}

impl Default for CacheOptions {
    fn default() -> Self {
        Self {
            root: None,
            limits: Limits::default(),
            idle_delay: Duration::from_secs(2),
            worth_saving: Duration::from_secs(1),
        }
    }
}

/// `$SYDRIX_HOME/cache/sessions`
pub fn root() -> std::io::Result<PathBuf> {
    Ok(sydrix_home()?.join("cache").join("sessions"))
}

pub struct SessionCache {
    store: SessionStore,
    idle_delay: Duration,
    worth_saving: Duration,
    /// Tokens per second of the last prefill long enough to tell.
    prefill_rate: Option<f64>,
    interrupted: bool,
    told_disk_is_low: bool,
}

fn model_key(sdx: &Path, session: &Session<'_>) -> anyhow::Result<ModelKey> {
    use std::io::Read;
    let file = sydrix::inspect_file(sdx)?;
    // The header names the hash of every tensor, so it stands for the whole file.
    let mut header = Vec::new();
    std::fs::File::open(sdx)?
        .take(file.data_offset)
        .read_to_end(&mut header)?;
    let state = session.state_info()?;
    Ok(ModelKey {
        path: std::fs::canonicalize(sdx)?.display().to_string(),
        header_hash: header_hash(&header),
        file_bytes: file.file_bytes,
        layout_id: state.layout_id,
        bytes_per_token: state.bytes_per_token,
        window: state.window,
    })
}

impl SessionCache {
    /// `None`, with a message, when it cannot be used: the server works without it.
    pub fn open(options: &CacheOptions, sdx: &Path, session: &Session<'_>) -> Option<Self> {
        let opened = model_key(sdx, session).and_then(|key| {
            let root = options.root.clone().map_or_else(root, Ok)?;
            Ok(SessionStore::open(&root, key, options.limits)?)
        });
        match opened {
            Ok(store) => Some(Self {
                store,
                idle_delay: options.idle_delay,
                worth_saving: options.worth_saving,
                prefill_rate: None,
                interrupted: false,
                told_disk_is_low: false,
            }),
            Err(e) => {
                eprintln!("[session cache] off: {e:#}");
                None
            }
        }
    }

    pub fn idle_delay(&self) -> Duration {
        self.idle_delay
    }

    /// Whether the last [`Self::save`] ended early.
    pub fn interrupted(&self) -> bool {
        self.interrupted
    }

    pub fn note_prefill(&mut self, tokens: usize, took: Duration) {
        if tokens >= RATE_MIN_TOKENS && !took.is_zero() {
            self.prefill_rate = Some(tokens as f64 / took.as_secs_f64());
        }
    }

    /// Writes what of `history` is not stored yet. Returns early with the first job that arrives;
    /// the segments written until then count.
    pub(crate) fn save(
        &mut self,
        session: &Session<'_>,
        history: &[i32],
        jobs: &Receiver<Job>,
    ) -> Option<Job> {
        self.interrupted = false;
        let rate = self.prefill_rate?;
        if (history.len() as f64) < rate * self.worth_saving.as_secs_f64() {
            return None;
        }
        let Some(plan) = self.store.plan(history) else {
            if self.store.disk_is_low() && !self.told_disk_is_low {
                self.told_disk_is_low = true;
                eprintln!(
                    "[session cache] not saving: the disk would have less than {} GiB left",
                    self.store.limits().min_free_bytes >> 30
                );
            }
            return None;
        };
        let mut job = None;
        'segments: for s in plan.segments.clone() {
            let mut buffer = loop {
                match jobs.try_recv() {
                    Ok(j) => {
                        self.interrupted = true;
                        job = Some(j);
                        break 'segments;
                    }
                    // Nobody is left to come back to this conversation in this process.
                    Err(TryRecvError::Disconnected) => break 'segments,
                    Err(TryRecvError::Empty) => {}
                }
                if let Some(buffer) = self.store.buffer(POLL) {
                    break buffer;
                }
            };
            let first = s * SEGMENT_TOKENS;
            let whole = match session.export_state(first, SEGMENT_TOKENS, &mut buffer) {
                Ok(whole) => whole,
                Err(e) => {
                    eprintln!("[session cache] cannot save: {e}");
                    break;
                }
            };
            let tokens = &history[first..first + SEGMENT_TOKENS];
            self.store.write(&plan, tokens, buffer, whole);
        }
        self.store.commit(&plan);
        while job.is_none() && !self.store.try_release_buffers() {
            job = jobs.recv_timeout(POLL).ok();
        }
        job
    }

    /// Gives back the memory of an interrupted [`Self::save`], unless the disk still works on it.
    pub(crate) fn free_buffers(&mut self) {
        self.store.try_release_buffers();
    }

    /// Continues `history`, a prefix of `prompt` that is in the session, with stored state if that
    /// reaches further. On an error the session and `history` still agree.
    pub(crate) fn restore(
        &mut self,
        session: &mut Session<'_>,
        history: &mut Vec<i32>,
        prompt: &[i32],
    ) -> sydrix::Result<()> {
        let Some(found) = self.store.lookup(prompt) else {
            return Ok(());
        };
        let from = history.len() / SEGMENT_TOKENS * SEGMENT_TOKENS;
        if found.tokens < history.len() + SEGMENT_TOKENS {
            return Ok(());
        }
        let started = Instant::now();
        let from = session.truncate(from)?;
        history.truncate(from);
        let restored = self.store.restore(&found, from, |tokens, state, whole| {
            session.import_state(tokens, state, whole)?;
            history.extend_from_slice(tokens);
            Ok(())
        });
        // A restore that ended early may have left a point the session cannot go on from.
        history.truncate(session.truncate(history.len())?);
        let restored = restored?;
        eprintln!(
            "[session cache] restored {restored} tokens in {:.0} ms",
            started.elapsed().as_secs_f64() * 1e3
        );
        Ok(())
    }
}
