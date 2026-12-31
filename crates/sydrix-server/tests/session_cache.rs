//! ADR-009 on real models: a conversation continued from disk by a new process gives the same
//! tokens as one that was never interrupted. Skipped without the converted 0.6B models.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::ensure;
use sydrix::Sampling;
use sydrix_chat::OutputEvent;
use sydrix_format::store::ModelStore;
use sydrix_server::cache::CacheOptions;
use sydrix_server::card;
use sydrix_server::worker::{GenEvent, GenParams, RawRequest, Usage, Worker, WorkerOptions};
use sydrix_session_store::{EntryInfo, Limits, SEGMENT_TOKENS, list};
use tokio::sync::mpsc::unbounded_channel;

const TEXT: &str = include_str!("../../../tests/golden/texts/zh.txt");

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn worker(
    quant: &str,
    cache: Option<&Path>,
    idle_release: Option<Duration>,
) -> anyhow::Result<Worker> {
    Worker::start(
        card::resolve("qwen3-0.6b", Some(quant))?,
        &WorkerOptions {
            max_context: 4096,
            memory_wait_seconds: 600,
            cache: cache.map(|root| CacheOptions {
                root: Some(root.to_path_buf()),
                idle_delay: Duration::from_millis(50),
                worth_saving: Duration::ZERO,
                worth_a_point: Duration::ZERO,
                limits: Limits {
                    quota_bytes: 1 << 30,
                    min_free_bytes: 0, // whatever this machine has left
                },
            }),
            idle_release,
            ..WorkerOptions::default()
        },
    )
}

fn complete(worker: &Worker, prompt: &str) -> anyhow::Result<(String, Usage)> {
    let (tx, mut rx) = unbounded_channel();
    worker.raw(RawRequest {
        prompt: prompt.to_string(),
        params: GenParams {
            sampling: Sampling::default(),
            max_tokens: Some(64),
            stop: Vec::new(),
        },
        events: tx,
    })?;
    let mut text = String::new();
    while let Some(ev) = rx.blocking_recv() {
        match ev {
            GenEvent::Output(OutputEvent::Content(t)) => text.push_str(&t),
            GenEvent::Started | GenEvent::Output(_) => {}
            GenEvent::Done { usage, .. } => return Ok((text, usage)),
            GenEvent::Error(e) => anyhow::bail!("{e}"),
        }
    }
    anyhow::bail!("the engine thread is gone")
}

/// Waits until `tokens` tokens of one conversation are stored.
fn stored(root: &Path, tokens: u32) -> anyhow::Result<EntryInfo> {
    let want = tokens as usize / SEGMENT_TOKENS * SEGMENT_TOKENS;
    let started = Instant::now();
    loop {
        if let Some(e) = list(root)?.0.into_iter().find(|e| e.tokens == want) {
            return Ok(e);
        }
        ensure!(
            started.elapsed() < Duration::from_secs(20),
            "nothing with {want} tokens was stored"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn continues_exactly(quant: &str) -> anyhow::Result<()> {
    if !ModelStore::open()?.sdx_path("qwen3-0.6b", quant).is_file() {
        eprintln!("skip: qwen3-0.6b {quant} is not converted");
        return Ok(());
    }
    let name = format!("sydrix-session-cache-{quant}-{}", std::process::id());
    let dir = Dir(std::env::temp_dir().join(name));
    let first: String = TEXT.chars().take(1500).collect();

    let plain = worker(quant, None, None)?;
    let (answer, _) = complete(&plain, &first)?;
    let second = format!("{first}{answer}\n\n总之，");
    let (want, usage) = complete(&plain, &second)?;
    ensure!(
        usage.cached_tokens > 800,
        "the prefix in memory was not used"
    );
    drop(plain);
    ensure!(!dir.0.exists(), "files without a cache");

    let one = worker(quant, Some(&dir.0), None)?;
    let (same, usage) = complete(&one, &first)?;
    ensure!(same == answer);
    let entry = stored(&dir.0, usage.prompt_tokens + usage.completion_tokens)?;
    drop(one);

    let two = worker(quant, Some(&dir.0), None)?;
    let (got, usage) = complete(&two, &second)?;
    eprintln!(
        "{quant}: {} of {} prompt tokens from disk, {:.0} ms to the first token",
        usage.cached_tokens,
        usage.prompt_tokens,
        usage.prefill_seconds * 1e3
    );
    ensure!(usage.cached_tokens > 800, "nothing was restored");
    ensure!(got == want, "from disk: {got:?}\nuninterrupted: {want:?}");
    drop(two);

    // Damage in the middle: the part before it is used, the answer is the same.
    let state = dir.0.join(&entry.id).join("state.bin");
    let mut bytes = std::fs::read(&state)?;
    let middle = bytes.len() / 3;
    bytes[middle] ^= 1;
    std::fs::write(&state, bytes)?;
    let three = worker(quant, Some(&dir.0), None)?;
    let (got, usage) = complete(&three, &second)?;
    ensure!((200..800).contains(&usage.cached_tokens));
    ensure!(
        got == want,
        "after damage: {got:?}\nuninterrupted: {want:?}"
    );
    drop(three);

    // Released after a pause, session and model: only the disk remembers.
    for (cache, reused) in [(None, 0..1), (Some(dir.0.as_path()), 800..usize::MAX)] {
        let worker = worker(quant, cache, Some(Duration::from_millis(200)))?;
        let (_, usage) = complete(&worker, &first)?;
        if cache.is_some() {
            stored(&dir.0, usage.prompt_tokens + usage.completion_tokens)?;
        }
        std::thread::sleep(Duration::from_secs(1));
        let (got, usage) = complete(&worker, &second)?;
        ensure!(
            reused.contains(&(usage.cached_tokens as usize)),
            "{} tokens reused after a release",
            usage.cached_tokens
        );
        ensure!(got == want, "after a release: {got:?}\nwanted: {want:?}");
    }
    Ok(())
}

#[test]
fn a_conversation_from_disk_continues_token_for_token() -> anyhow::Result<()> {
    for quant in ["q4_k_m", "q8_0"] {
        continues_exactly(quant)?;
    }
    Ok(())
}
