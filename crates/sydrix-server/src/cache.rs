//! When the state of a session goes to disk and comes back (ADR-009 ②, ⑤): the policy between the
//! engine thread and `sydrix-session-store`. Everything here runs between requests.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, TryRecvError};
use std::time::{Duration, Instant};

use sydrix::Session;
use sydrix_format::store::sydrix_home;
use sydrix_session_store::{
    Limits, ModelKey, Part, SEGMENT_TOKENS, SessionStore, Stored, header_hash,
};

use crate::worker::Job;

/// Prefills shorter than this say little about the speed of long ones.
const RATE_MIN_TOKENS: usize = 64;
/// How long a save waits for the disk before it looks for a request again.
const POLL: Duration = Duration::from_millis(2);
/// Reading the state of this many tokens takes less time than computing one of them.
const READ_AHEAD: usize = 64;
/// More than an entry has points.
const RESTORE_ATTEMPTS: usize = 4;

#[derive(Debug, Clone)]
pub struct CacheOptions {
    /// Where the files are; `None` = [`root`].
    pub root: Option<PathBuf>,
    pub limits: Limits,
    /// How long a session is left alone before it is saved.
    pub idle_delay: Duration,
    /// A session that costs less than this to recompute is not written.
    pub worth_saving: Duration,
    /// The recurrent state at one more place, which is as large as that of many tokens, is written
    /// if it saves this much when the conversation goes on from there.
    pub worth_a_point: Duration,
}

impl Default for CacheOptions {
    fn default() -> Self {
        Self {
            root: None,
            limits: Limits::default(),
            idle_delay: Duration::from_secs(2),
            worth_saving: Duration::from_secs(1),
            worth_a_point: Duration::from_millis(250),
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
    worth_a_point: Duration,
    /// The recurrent state is as large as the state of this many tokens; 0 without any.
    carry_tokens: usize,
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
    anyhow::ensure!(
        state.bytes_per_token != 0,
        "the model keeps no state of single tokens"
    );
    Ok(ModelKey {
        path: std::fs::canonicalize(sdx)?.display().to_string(),
        header_hash: header_hash(&header),
        file_bytes: file.file_bytes,
        layout_id: state.layout_id,
        bytes_per_token: state.bytes_per_token,
        window: state.window,
        carry_bytes: state.carry_bytes,
    })
}

impl SessionCache {
    /// `None`, with a message, when it cannot be used: the server works without it.
    pub fn open(options: &CacheOptions, sdx: &Path, session: &Session<'_>) -> Option<Self> {
        let opened = model_key(sdx, session).and_then(|key| {
            let root = options.root.clone().map_or_else(root, Ok)?;
            let carry_tokens = key.carry_bytes.div_ceil(key.bytes_per_token) as usize;
            Ok((
                SessionStore::open(&root, key, options.limits)?,
                carry_tokens,
            ))
        });
        match opened {
            Ok((store, carry_tokens)) => Some(Self {
                store,
                carry_tokens,
                idle_delay: options.idle_delay,
                worth_saving: options.worth_saving,
                worth_a_point: options.worth_a_point,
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

    /// Where a later prompt can go on from, of the places whose recurrent state the session still
    /// has: the end of what the template writes the same way again, and the end of the reply.
    fn points(&self, session: &Session<'_>, settled: usize, end: usize) -> Vec<usize> {
        if self.carry_tokens == 0 {
            return Vec::new();
        }
        let mut points = vec![settled, end];
        points.dedup();
        points.retain(|&n| n > 0 && session.kept(n).is_ok_and(|kept| kept == n));
        points
    }

    /// Writes what of `history` is not stored yet; the first `settled` tokens of it (0: unknown)
    /// will be part of the next prompt. Returns early with the first job that arrives; what was
    /// written until then counts.
    pub(crate) fn save(
        &mut self,
        session: &Session<'_>,
        history: &[i32],
        settled: usize,
        jobs: &Receiver<Job>,
    ) -> Option<Job> {
        self.interrupted = false;
        let rate = self.prefill_rate?;
        if (history.len() as f64) < rate * self.worth_saving.as_secs_f64() {
            return None;
        }
        let points = self.points(session, settled, history.len());
        if points.is_empty() && self.carry_tokens != 0 {
            return None; // nothing could go on from it
        }
        let min_gain = (rate * self.worth_a_point.as_secs_f64()) as usize;
        let Some(plan) = self.store.plan(history, &points, min_gain) else {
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
        'parts: for &part in &plan.parts {
            let mut buffer = loop {
                match jobs.try_recv() {
                    Ok(j) => {
                        self.interrupted = true;
                        job = Some(j);
                        break 'parts;
                    }
                    // Nobody is left to come back to this conversation in this process.
                    Err(TryRecvError::Disconnected) => break 'parts,
                    Err(TryRecvError::Empty) => {}
                }
                if let Some(buffer) = self.store.buffer(part, POLL) {
                    break buffer;
                }
            };
            let exported = match part {
                Part::Tokens { first, n } => session.export_state(first, n, &mut buffer),
                Part::Carry { after, offset, .. } => session
                    .export_carry(after, offset, &mut buffer)
                    .map(|()| true),
            };
            let whole = match exported {
                Ok(whole) => whole,
                Err(e) => {
                    eprintln!("[session cache] cannot save: {e}");
                    break;
                }
            };
            self.store.write(&plan, part, history, buffer, whole);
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
        // Once, and again for every damaged point: the one before it may do.
        for _ in 0..RESTORE_ATTEMPTS {
            let Some(found) = self.store.lookup(prompt) else {
                break;
            };
            // Segments go on from a segment, and a recurrent state may be kept in the middle of one.
            let mut from = history.len();
            loop {
                from = session.kept(from / SEGMENT_TOKENS * SEGMENT_TOKENS)?;
                if from.is_multiple_of(SEGMENT_TOKENS) {
                    break;
                }
            }
            let gain = found.tokens.saturating_sub(history.len());
            let read = found.tokens.saturating_sub(from) + self.carry_tokens;
            if gain < SEGMENT_TOKENS || gain * READ_AHEAD < read {
                break;
            }
            let started = Instant::now();
            let from = session.truncate(from)?;
            history.truncate(from);
            let restored = self.store.restore(&found, from, |part| {
                match part {
                    Stored::Tokens {
                        tokens,
                        state,
                        whole,
                    } => {
                        session.import_state(tokens, state, whole)?;
                        history.extend_from_slice(tokens);
                    }
                    Stored::Carry { offset, state } => session.import_carry(offset, state)?,
                }
                Ok(())
            });
            // A restore that ended early may have left a point the session cannot go on from.
            history.truncate(session.truncate(history.len())?);
            let restored = restored?;
            if restored > 0 {
                eprintln!(
                    "[session cache] restored {restored} tokens in {:.0} ms",
                    started.elapsed().as_secs_f64() * 1e3
                );
            }
            if history.len() >= found.tokens {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use anyhow::{Context, ensure};
    use sydrix::Sampling;
    use sydrix_chat::RenderOptions;
    use sydrix_session_store::{EntryInfo, list};
    use tokio::sync::mpsc::unbounded_channel;

    use super::*;
    use crate::testing::{self, Tiny};
    use crate::worker::{ChatRequest, GenEvent, GenParams, Usage, Worker, WorkerOptions};

    struct Dir(PathBuf);

    impl Dir {
        fn new(name: &str) -> Self {
            let name = format!("sydrix-server-cache-{name}-{}", std::process::id());
            Self(std::env::temp_dir().join(name))
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A server that writes every conversation at once, whatever it costs to compute.
    fn worker(tiny: Tiny, cache: Option<&Path>) -> anyhow::Result<Worker> {
        let cache = cache.map(|root| CacheOptions {
            root: Some(root.to_path_buf()),
            idle_delay: Duration::from_millis(20),
            worth_saving: Duration::ZERO,
            worth_a_point: Duration::ZERO,
            limits: Limits {
                quota_bytes: 1 << 30,
                min_free_bytes: 0, // whatever this machine has left
            },
        });
        let options = WorkerOptions {
            cache,
            ..testing::options()
        };
        Worker::start(testing::model(tiny)?, &options)
    }

    type Talk = Vec<(&'static str, String)>;

    fn ask(worker: &Worker, talk: &Talk) -> anyhow::Result<(String, Usage)> {
        let messages: Vec<_> = (talk.iter())
            .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
            .collect();
        let (events, mut rx) = unbounded_channel();
        worker.chat(ChatRequest {
            messages: serde_json::from_value(messages.into())?,
            render: RenderOptions {
                add_generation_prompt: true,
                ..RenderOptions::default()
            },
            params: GenParams {
                sampling: Sampling::default(),
                max_tokens: Some(24),
                stop: Vec::new(),
            },
            events,
        })?;
        let mut said = String::new();
        loop {
            match rx.blocking_recv().context("the engine thread is gone")? {
                GenEvent::Started => {}
                GenEvent::Output(output) => said += &format!("{output:?}"),
                GenEvent::Done { usage, .. } => return Ok((said, usage)),
                GenEvent::Error(e) => anyhow::bail!("{e}"),
            }
        }
    }

    fn talk(about: &str) -> Talk {
        vec![("user", format!("Tell me about {about}. ").repeat(40))]
    }

    /// The next message of the user. The reply is written differently than it came, as templates do
    /// with thoughts.
    fn go_on(talk: &Talk) -> Talk {
        let mut next = talk.clone();
        next.push(("assistant", "Yes.".into()));
        next.push(("user", "And what about the wind?".into()));
        next
    }

    /// Waits until `n` conversations are stored and no file changes any more.
    fn stored(root: &Path, n: usize) -> anyhow::Result<Vec<EntryInfo>> {
        let started = Instant::now();
        let mut last = 0;
        loop {
            std::thread::sleep(Duration::from_millis(150));
            let entries = list(root)?.0;
            let bytes = entries.iter().map(|e| e.bytes).sum();
            if entries.len() == n && bytes == last {
                return Ok(entries);
            }
            last = bytes;
            ensure!(
                started.elapsed() < Duration::from_secs(20),
                "{} conversations are stored, not {n}",
                entries.len()
            );
        }
    }

    const KINDS: [Tiny; 2] = [Tiny::Attention, Tiny::Recurrent];

    #[test]
    fn a_conversation_goes_on_from_disk_as_if_it_had_stayed_in_memory() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        for kind in KINDS {
            let dir = Dir::new(&format!("restart-{kind:?}"));
            let (sea, sky) = (talk("the sea"), talk("the sky at night"));
            let stayed = worker(kind, None)?;
            let (said, first) = ask(&stayed, &sea)?;
            let (want, in_memory) = ask(&stayed, &go_on(&sea))?;
            drop(stayed);
            ensure!(!dir.0.exists(), "files without a cache");

            let one = worker(kind, Some(&dir.0))?;
            assert_eq!(ask(&one, &sea)?.0, said);
            stored(&dir.0, 1)?;
            // Another conversation takes its place, and it comes back.
            ask(&one, &sky)?;
            stored(&dir.0, 2)?;
            let (got, switched) = ask(&one, &go_on(&sea))?;
            assert_eq!(got, want, "{kind:?} after another conversation");
            drop(one);

            let two = worker(kind, Some(&dir.0))?;
            let (got, restarted) = ask(&two, &go_on(&sea))?;
            assert_eq!(got, want, "{kind:?} after a restart");
            for usage in [switched, restarted] {
                // Nearly all that the session in memory had, which goes back to the same place.
                let lost = in_memory.cached_tokens.saturating_sub(usage.cached_tokens);
                assert!(
                    lost < SEGMENT_TOKENS as u32,
                    "{kind:?}: {lost} fewer tokens"
                );
                assert!(usage.cached_tokens + 40 > first.prompt_tokens, "{kind:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_damaged_file_costs_time_and_not_the_answer() -> anyhow::Result<()> {
        if !testing::engine_runs()? {
            return Ok(());
        }
        let dir = Dir::new("damage");
        let sea = talk("the sea");
        let (want, _) = ask(&worker(Tiny::Recurrent, None)?, &go_on(&sea))?;
        let one = worker(Tiny::Recurrent, Some(&dir.0))?;
        ask(&one, &sea)?;
        let entry = stored(&dir.0, 1)?.remove(0);
        drop(one);
        let folder = dir.0.join(&entry.id);
        let mut damaged = 0;
        for file in std::fs::read_dir(&folder)? {
            let path = file?.path();
            if path.extension().is_some_and(|e| e == "bin") {
                let mut bytes = std::fs::read(&path)?;
                let last = bytes.len() - 1;
                bytes[last] ^= 1;
                std::fs::write(&path, bytes)?;
                damaged += 1;
            }
        }
        assert!(damaged >= 2, "segments and a point, not {damaged} files");
        let two = worker(Tiny::Recurrent, Some(&dir.0))?;
        let (got, usage) = ask(&two, &go_on(&sea))?;
        assert_eq!(got, want);
        assert_eq!(usage.cached_tokens, 0);
        // The next time it is stored as if nothing had happened.
        stored(&dir.0, 1)?;
        drop(two);
        let (again, usage) = ask(&worker(Tiny::Recurrent, Some(&dir.0))?, &go_on(&sea))?;
        assert_eq!(again, want);
        assert!(usage.cached_tokens > 0);
        Ok(())
    }
}
