//! The store against a made-up engine: the state of token t at position p is a pattern of both.

use std::convert::Infallible;
use std::os::unix::fs::PermissionsExt;

use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

const BYTES_PER_TOKEN: usize = 512;
const WAIT: Duration = Duration::from_secs(10);

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("sydrix-store-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn model(path: &str, header_hash: u64) -> ModelKey {
    ModelKey {
        path: path.into(),
        header_hash,
        file_bytes: 1000,
        layout_id: 7,
        bytes_per_token: BYTES_PER_TOKEN as u64,
        window: 0,
        carry_bytes: 0,
    }
}

/// A recurrent state of two and a half segments.
const CARRY_BYTES: usize = SEGMENT_TOKENS * BYTES_PER_TOKEN * 5 / 2;

fn recurrent() -> ModelKey {
    ModelKey {
        carry_bytes: CARRY_BYTES as u64,
        ..model("r", 1)
    }
}

fn open_recurrent(dir: &Dir) -> std::io::Result<SessionStore> {
    SessionStore::open(&dir.0, recurrent(), limits(1000))
}

fn limits(segments: u64) -> Limits {
    Limits {
        quota_bytes: segments * (SEGMENT_TOKENS * BYTES_PER_TOKEN) as u64,
        min_free_bytes: 0,
    }
}

fn open(dir: &Dir) -> std::io::Result<SessionStore> {
    SessionStore::open(&dir.0, model("a", 1), limits(1000))
}

fn state_of(tokens: &[i32], first: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, t) in tokens.iter().enumerate() {
        out.extend((0..BYTES_PER_TOKEN).map(|b| ((first + i) * 31 + *t as usize * 7 + b) as u8));
    }
    out
}

/// The made-up recurrent state after `tokens`: every one of them changes all of it.
fn carry_of(tokens: &[i32]) -> Vec<u8> {
    let mut mixed: u64 = 1;
    for t in tokens {
        mixed = (mixed ^ u64::from(t.cast_unsigned())).wrapping_mul(0x0100_0000_01B3);
    }
    (0..CARRY_BYTES as u64)
        .map(|b| (mixed.wrapping_add(b).wrapping_mul(0x9E37_79B9) >> 24) as u8)
        .collect()
}

fn conversation(seed: i32, n: usize) -> Vec<i32> {
    (0..n as i32)
        .map(|i| (i * 17 + seed * 1001) % 5000)
        .collect()
}

/// Writes what `plan` asks for, at most `max` parts; returns the parts written.
fn save(store: &mut SessionStore, tokens: &[i32], max: usize) -> usize {
    save_with(store, tokens, max, |_| true)
}

/// The same, with segments that are only `whole` in part.
fn save_with(
    store: &mut SessionStore,
    tokens: &[i32],
    max: usize,
    whole: impl Fn(usize) -> bool,
) -> usize {
    save_points(store, tokens, &[], max, whole)
}

/// The same, with points.
fn save_points(
    store: &mut SessionStore,
    tokens: &[i32],
    points: &[usize],
    max: usize,
    whole: impl Fn(usize) -> bool,
) -> usize {
    let Some(plan) = store.plan(tokens, points, 1) else {
        return 0;
    };
    let mut written = 0;
    for &part in plan.parts.iter().take(max) {
        let Some(mut buffer) = store.buffer(part, WAIT) else {
            break;
        };
        let whole = match part {
            Part::Tokens { first, n } => {
                buffer.copy_from_slice(&state_of(&tokens[first..first + n], first));
                whole(first / SEGMENT_TOKENS)
            }
            Part::Carry {
                after,
                offset,
                bytes,
            } => {
                let from = offset as usize;
                buffer.copy_from_slice(&carry_of(&tokens[..after])[from..from + bytes]);
                true
            }
        };
        store.write(&plan, part, tokens, buffer, whole);
        written += 1;
    }
    store.commit(&plan);
    written
}

/// Tokens of `prompt` that come back, checking every byte.
fn load(store: &mut SessionStore, prompt: &[i32], from: usize) -> usize {
    let Some(found) = store.lookup(prompt) else {
        return 0;
    };
    let mut at = from;
    let mut carried = 0;
    let got = store.restore(&found, from, |part| {
        match part {
            Stored::Tokens { tokens, state, .. } => {
                assert_eq!(tokens, &prompt[at..at + tokens.len()]);
                assert!(
                    state == state_of(tokens, at),
                    "wrong bytes for the tokens at {at}"
                );
                at += tokens.len();
            }
            Stored::Carry { offset, state } => {
                assert_eq!(offset as usize, carried);
                assert!(
                    *state == carry_of(&prompt[..at])[carried..carried + state.len()],
                    "wrong recurrent state after {at}"
                );
                carried += state.len();
            }
        }
        Ok::<(), Infallible>(())
    });
    if store.model.carry_bytes != 0 && carried < CARRY_BYTES {
        assert_eq!(got, Ok(0), "without the recurrent state it is nothing");
        return 0;
    }
    assert_eq!(got, Ok(at - from));
    at - from
}

fn only_entry(dir: &Dir) -> std::io::Result<PathBuf> {
    let (entries, _) = list(&dir.0)?;
    assert_eq!(entries.len(), 1);
    Ok(dir.0.join(&entries[0].id))
}

#[test]
fn survives_a_restart_and_only_appends() -> TestResult {
    let dir = Dir::new("restart");
    let talk = conversation(1, 200);
    let mut store = open(&dir)?;
    assert_eq!(save(&mut store, &talk[..100], usize::MAX), 3);
    assert_eq!(save(&mut store, &talk[..100], usize::MAX), 0);
    assert_eq!(save(&mut store, &talk, usize::MAX), 3); // 200 tokens = 6 segments
    drop(store);

    let mut store = open(&dir)?;
    assert_eq!(load(&mut store, &talk, 0), 192);
    assert_eq!(load(&mut store, &talk, 64), 128);
    assert_eq!(load(&mut store, &talk[..70], 0), 64);
    assert!(store.lookup(&conversation(2, 100)).is_none());
    assert_eq!(store.totals().restores, 3);
    assert_eq!(store.totals().restored_tokens, 192 + 128 + 64);
    let segment = store.segment_bytes() as u64;
    assert_eq!(store.totals().written_bytes, 6 * segment);
    drop(store);
    assert_eq!(list(&dir.0)?.1.restores, 3);
    Ok(())
}

#[test]
fn only_what_a_session_can_continue_is_offered() -> TestResult {
    let dir = Dir::new("window");
    let key = ModelKey {
        window: 70, // reaches into the third segment before
        ..model("a", 1)
    };
    let talk = conversation(1, 400);
    let whole = |s: usize| s != 3 && s != 4;
    let mut store = SessionStore::open(&dir.0, key.clone(), limits(1000))?;
    assert_eq!(save_with(&mut store, &talk, usize::MAX, whole), 12);
    for _ in 0..2 {
        let offered = |n: usize| store.lookup(&talk[..n]).map_or(0, |m| m.tokens);
        assert_eq!(offered(260), 256); // 5, 6 and 7 are whole
        assert_eq!(offered(255), 96); // 6, 5 and 4 are not, nor is anything that ends in 3 or 4
        assert_eq!(offered(130), 96);
        assert_eq!(offered(90), 64);
        assert_eq!(offered(31), 0);
        let found = store.lookup(&talk).ok_or("nothing found")?;
        let mut flags = Vec::new();
        let got = store.restore(&found, 64, |part| {
            if let Stored::Tokens { whole, .. } = part {
                flags.push(whole);
            }
            Ok::<(), Infallible>(())
        });
        assert_eq!(got, Ok(320));
        assert_eq!(flags[..4], [true, false, false, true]);
        assert!(flags[4..].iter().all(|w| *w));
        drop(store);
        store = SessionStore::open(&dir.0, key.clone(), limits(1000))?;
    }
    // A conversation that shares less, but all of it whole, is worth more.
    let mut other = talk[..170].to_vec();
    other.extend(conversation(2, 400));
    assert_eq!(save(&mut store, &other, usize::MAX), 17);
    assert_eq!(load(&mut store, &talk[..200], 0), 160);
    Ok(())
}

/// Files of points of the only entry.
fn point_files(dir: &Dir) -> std::io::Result<Vec<String>> {
    let mut names: Vec<String> = std::fs::read_dir(only_entry(dir)?)?
        .filter_map(|f| f.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with("point-"))
        .collect();
    names.sort();
    Ok(names)
}

#[test]
fn recurrent_state_comes_back_only_at_a_point() -> TestResult {
    let dir = Dir::new("points");
    let talk = conversation(1, 200);
    let mut store = open_recurrent(&dir)?;
    // 6 segments, the tail of 100 and 3 parts of recurrent state, 3 parts without a tail at 192
    let parts = save_points(&mut store, &talk, &[100, 192], usize::MAX, |_| true);
    assert_eq!(parts, 6 + 4 + 3);
    assert_eq!(
        save_points(&mut store, &talk, &[100, 192], usize::MAX, |_| true),
        0
    );
    for _ in 0..2 {
        assert_eq!(load(&mut store, &talk, 0), 192);
        assert_eq!(load(&mut store, &talk, 64), 128);
        // One token has to be left, and between the points there is nothing to go on from.
        assert_eq!(load(&mut store, &talk[..192], 0), 100);
        assert_eq!(load(&mut store, &talk[..101], 32), 68);
        assert!(store.lookup(&talk[..100]).is_none());
        // The tail counts, not only the segments.
        let mut other = talk.clone();
        other[99] += 1;
        assert!(store.lookup(&other).is_none());
        drop(store);
        store = open_recurrent(&dir)?;
    }
    let bytes = list(&dir.0)?.0[0].bytes;
    let on_disk: u64 = std::fs::read_dir(only_entry(&dir)?)?
        .filter_map(|f| f.ok())
        .filter(|f| f.file_name() != "index.json")
        .filter_map(|f| Some(f.metadata().ok()?.len()))
        .sum();
    assert_eq!(bytes, on_disk, "the quota counts what is there");
    Ok(())
}

#[test]
fn a_window_must_be_whole_up_to_the_point() -> TestResult {
    let dir = Dir::new("point-window");
    let key = ModelKey {
        window: 40,
        ..recurrent()
    };
    let talk = conversation(1, 200);
    let mut store = SessionStore::open(&dir.0, key, limits(1000))?;
    let whole = |s: usize| s != 3;
    save_points(&mut store, &talk, &[110, 140, 190], usize::MAX, whole);
    let offered = |n: usize| store.lookup(&talk[..n]).map_or(0, |m| m.tokens);
    assert_eq!(offered(200), 190); // reads 150..190
    assert_eq!(offered(190), 0); // 140 reads 100..140, and the tail of 110 is of segment 3 as well
    Ok(())
}

#[test]
fn only_the_last_points_are_kept() -> TestResult {
    let dir = Dir::new("last-points");
    let talk = conversation(1, 400);
    let mut store = open_recurrent(&dir)?;
    for n in [100, 150, 200, 250] {
        save_points(&mut store, &talk[..n], &[n], usize::MAX, |_| true);
    }
    // One that is hardly further on is not worth its size.
    assert!(store.plan(&talk[..255], &[255], 32).is_none());
    drop(store); // its files are written
    assert_eq!(
        point_files(&dir)?,
        ["point-150.bin", "point-200.bin", "point-250.bin"]
    );
    let mut store = open_recurrent(&dir)?;
    assert_eq!(load(&mut store, &talk, 0), 250);
    assert!(store.lookup(&talk[..150]).is_none());
    // A changed end takes the points behind it along, also one whose segments are still right.
    let mut edited = talk[..300].to_vec();
    edited[195..].fill(9);
    save_points(&mut store, &edited, &[300], usize::MAX, |_| true);
    assert_eq!(load(&mut store, &talk, 0), 150);
    edited.push(1);
    assert_eq!(load(&mut store, &edited, 0), 300);
    drop(store);
    assert_eq!(point_files(&dir)?, ["point-150.bin", "point-300.bin"]);
    // Going back to an earlier place is worth a point too, and overwrites nothing.
    let mut store = open_recurrent(&dir)?;
    save_points(&mut store, &edited[..200], &[200], usize::MAX, |_| true);
    assert_eq!(load(&mut store, &edited[..220], 0), 200);
    assert_eq!(list(&dir.0)?.0[0].tokens, 288);
    Ok(())
}

#[test]
fn a_point_that_was_cut_short_or_damaged_is_not_used() -> TestResult {
    let dir = Dir::new("damaged-point");
    let talk = conversation(1, 200);
    let mut store = open_recurrent(&dir)?;
    // 3 segments, the point after 100 and the segments up to 190, but only half of its point
    save_points(&mut store, &talk, &[100, 190], 3 + 4 + 2 + 2, |_| true);
    assert_eq!(load(&mut store, &talk, 0), 100);
    save_points(&mut store, &talk, &[100, 190], usize::MAX, |_| true);
    assert_eq!(load(&mut store, &talk, 0), 190);
    drop(store);

    let last = only_entry(&dir)?.join("point-190.bin");
    let mut bytes = std::fs::read(&last)?;
    let intact = bytes.clone();
    for at in [0, 30 * BYTES_PER_TOKEN, intact.len() - 1] {
        bytes.clone_from(&intact);
        bytes[at] ^= 1;
        let index = only_entry(&dir)?.join("index.json");
        let before = std::fs::read(&index)?;
        std::fs::write(&last, &bytes)?;
        let mut store = open_recurrent(&dir)?;
        assert_eq!(load(&mut store, &talk, 0), 0, "byte {at}");
        assert_eq!(load(&mut store, &talk, 0), 100, "the one before is as good");
        drop(store);
        assert!(!last.exists());
        std::fs::write(&index, before)?;
        std::fs::write(&last, &intact)?;
    }
    // Cut short: known when the store opens. A damaged segment takes the points behind it along.
    std::fs::write(&last, &intact[..intact.len() - 1])?;
    let mut store = open_recurrent(&dir)?;
    assert_eq!(load(&mut store, &talk, 0), 100);
    drop(store);
    let state = only_entry(&dir)?.join("state.bin");
    let mut bytes = std::fs::read(&state)?;
    bytes[SEGMENT_TOKENS * BYTES_PER_TOKEN] ^= 1;
    std::fs::write(&state, bytes)?;
    let mut store = open_recurrent(&dir)?;
    assert_eq!(load(&mut store, &talk, 0), 0);
    assert!(store.lookup(&talk).is_none());
    Ok(())
}

#[test]
fn an_index_without_recurrent_state_is_as_it_was() -> TestResult {
    let dir = Dir::new("same-index");
    let mut store = open(&dir)?;
    // Points are for models that have such a state.
    save_points(
        &mut store,
        &conversation(1, 64),
        &[40, 64],
        usize::MAX,
        |_| true,
    );
    drop(store);
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(only_entry(&dir)?.join("index.json"))?)?;
    assert_eq!(index["format"], 3);
    assert!(index.get("points").is_none());
    assert!(index["model"].get("carry_bytes").is_none());
    assert!(point_files(&dir)?.is_empty());
    Ok(())
}

#[test]
fn an_edited_conversation_is_rewritten_and_another_one_is_kept_apart() -> TestResult {
    let dir = Dir::new("edit");
    let mut store = open(&dir)?;
    let talk = conversation(1, 320);
    save(&mut store, &talk, usize::MAX);
    let mut edited = talk.clone();
    edited[250..].fill(9);
    assert_eq!(save(&mut store, &edited, usize::MAX), 3); // from segment 7 on
    assert_eq!(load(&mut store, &edited, 0), 320);
    assert_eq!(load(&mut store, &talk, 0), 224);
    // Shares a short beginning only (a system prompt).
    let mut other = talk[..64].to_vec();
    other.extend(conversation(5, 100));
    assert_eq!(save(&mut store, &other, usize::MAX), 5);
    assert_eq!(load(&mut store, &other, 0), 160);
    assert_eq!(load(&mut store, &edited, 0), 320);
    Ok(())
}

#[test]
fn an_interrupted_flush_keeps_what_was_written() -> TestResult {
    let dir = Dir::new("interrupted");
    let mut store = open(&dir)?;
    let talk = conversation(1, 320);
    assert_eq!(save(&mut store, &talk, 4), 4);
    assert_eq!(load(&mut store, &talk, 0), 128);
    assert_eq!(save(&mut store, &talk, usize::MAX), 6);
    assert_eq!(load(&mut store, &talk, 0), 320);
    // Nothing at all was written: no entry stays behind.
    assert_eq!(save(&mut store, &conversation(2, 64), 0), 0);
    drop(store);
    assert_eq!(list(&dir.0)?.0.len(), 1);
    Ok(())
}

#[test]
fn damage_anywhere_only_costs_a_recomputation() -> TestResult {
    let talk = conversation(1, 320);
    let segment = SEGMENT_TOKENS * BYTES_PER_TOKEN;
    for step in 0..20 {
        for flip in [false, true] {
            let dir = Dir::new(&format!("damage-{step}-{flip}"));
            save(&mut open(&dir)?, &talk, usize::MAX);
            let file = only_entry(&dir)?.join("state.bin");
            let mut bytes = std::fs::read(&file)?;
            let at = bytes.len() * step / 20 + step;
            if flip {
                bytes[at] ^= 0x10;
            } else {
                bytes.truncate(at);
            }
            std::fs::write(&file, &bytes)?;
            let mut store = open(&dir)?;
            assert_eq!(load(&mut store, &talk, 0), at / segment * SEGMENT_TOKENS);
            // The rest is written again, and then all of it is there.
            save(&mut store, &talk, usize::MAX);
            assert_eq!(load(&mut store, &talk, 0), 320);
        }
    }
    Ok(())
}

#[test]
fn the_state_file_never_holds_more_than_the_index_names() -> TestResult {
    let dir = Dir::new("trim");
    let talk = conversation(1, 320);
    save(&mut open(&dir)?, &talk, usize::MAX);
    let file = only_entry(&dir)?.join("state.bin");
    let mut bytes = std::fs::read(&file)?;
    bytes[3 * SEGMENT + 5] ^= 1;
    std::fs::write(&file, &bytes)?;
    let mut store = open(&dir)?;
    assert_eq!(load(&mut store, &talk, 0), 96); // the damaged segment is forgotten
    drop(store);
    assert_eq!(std::fs::metadata(&file)?.len() as usize, 3 * SEGMENT);
    // What an interrupted flush left behind goes with the next commit.
    std::fs::write(&file, [bytes.as_slice(), &[7; 999]].concat())?;
    let mut store = open(&dir)?;
    save(&mut store, &talk[..160], usize::MAX);
    assert_eq!(load(&mut store, &talk, 0), 160);
    drop(store);
    assert_eq!(std::fs::metadata(&file)?.len() as usize, 5 * SEGMENT);
    Ok(())
}

#[test]
fn a_damaged_index_drops_the_entry() -> TestResult {
    let talk = conversation(1, 320);
    let dir = Dir::new("index");
    save(&mut open(&dir)?, &talk, usize::MAX);
    let whole = std::fs::read(only_entry(&dir)?.join("index.json"))?;
    for step in 0..20 {
        let file = only_entry(&dir)?.join("index.json");
        std::fs::write(&file, &whole[..whole.len() * step / 20])?;
        let mut store = open(&dir)?;
        assert_eq!(load(&mut store, &talk, 0), 0);
        save(&mut store, &talk, usize::MAX);
    }
    // Valid JSON with other tokens than the state belongs to cannot be told from the real one, but
    // one whose lengths disagree is cut to what is consistent.
    let file = only_entry(&dir)?.join("index.json");
    let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
    if let Some(tokens) = json["tokens"].as_array_mut() {
        tokens.truncate(100);
    }
    std::fs::write(&file, serde_json::to_vec(&json)?)?;
    assert_eq!(load(&mut open(&dir)?, &talk, 0), 96);
    Ok(())
}

#[test]
fn other_models_are_kept_and_a_replaced_model_is_dropped() -> TestResult {
    let dir = Dir::new("models");
    let talk = conversation(1, 64);
    save(&mut open(&dir)?, &talk, usize::MAX);
    let mut other = SessionStore::open(&dir.0, model("b", 5), limits(1000))?;
    assert_eq!(load(&mut other, &talk, 0), 0);
    save(&mut other, &talk, usize::MAX);
    drop(other);
    assert_eq!(list(&dir.0)?.0.len(), 2);
    // The file at "a" was converted again.
    let mut replaced = SessionStore::open(&dir.0, model("a", 2), limits(1000))?;
    assert_eq!(load(&mut replaced, &talk, 0), 0);
    drop(replaced);
    let (entries, _) = list(&dir.0)?;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].model, "b");
    Ok(())
}

#[test]
fn quota_evicts_the_least_recently_used() -> TestResult {
    let dir = Dir::new("quota");
    let mut store = SessionStore::open(&dir.0, model("a", 1), limits(10))?;
    let talks: Vec<_> = (1..=4)
        .map(|s| conversation(s, 4 * SEGMENT_TOKENS))
        .collect();
    save(&mut store, &talks[0], usize::MAX);
    save(&mut store, &talks[1], usize::MAX);
    assert_eq!(load(&mut store, &talks[0], 0), 128); // used again, so talk 1 is the oldest
    save(&mut store, &talks[2], usize::MAX);
    assert_eq!(load(&mut store, &talks[1], 0), 0);
    assert_eq!(load(&mut store, &talks[0], 0), 128);
    assert_eq!(load(&mut store, &talks[2], 0), 128);
    assert_eq!(
        save(
            &mut store,
            &conversation(9, 11 * SEGMENT_TOKENS),
            usize::MAX
        ),
        0
    );
    drop(store);
    assert_eq!(list(&dir.0)?.0.len(), 2);

    let full = Limits {
        min_free_bytes: u64::MAX / 2,
        ..limits(1000)
    };
    let mut store = SessionStore::open(&dir.0, model("a", 1), full)?;
    assert!(!store.disk_is_low());
    assert_eq!(save(&mut store, &talks[3], usize::MAX), 0);
    assert!(store.disk_is_low());
    Ok(())
}

#[test]
fn one_process_at_a_time_and_clear() -> TestResult {
    let dir = Dir::new("lock");
    assert_eq!(clear(&dir.0)?, 0);
    assert!(!dir.0.exists());
    let mut store = open(&dir)?;
    save(&mut store, &conversation(1, 64), usize::MAX);
    assert!(open(&dir).is_err());
    assert!(clear(&dir.0).is_err());
    drop(store);
    std::fs::write(dir.0.join("notes.txt"), "not ours")?;
    assert_eq!(clear(&dir.0)?, 1);
    assert!(list(&dir.0)?.0.is_empty());
    assert!(dir.0.join("notes.txt").exists());
    Ok(())
}

#[test]
fn files_are_private() -> TestResult {
    let dir = Dir::new("private");
    save(&mut open(&dir)?, &conversation(1, 64), usize::MAX);
    let entry = only_entry(&dir)?;
    let mode =
        |p: &Path| Ok::<_, std::io::Error>(std::fs::metadata(p)?.permissions().mode() & 0o777);
    assert_eq!(mode(&dir.0)?, 0o700);
    assert_eq!(mode(&entry)?, 0o700);
    assert_eq!(mode(&entry.join("state.bin"))?, 0o600);
    assert_eq!(mode(&entry.join("index.json"))?, 0o600);
    Ok(())
}

#[test]
fn time_machine_skips_the_store() -> TestResult {
    let dir = Dir::new("backup");
    drop(open(&dir)?);
    let mut value = [0u8; 128];
    let n = rustix::fs::getxattr(
        &dir.0,
        "com.apple.metadata:com_apple_backup_excludeItem",
        &mut value[..],
    )?;
    assert_eq!(n, 61); // as `tmutil addexclusion` writes it
    assert!(value.windows(17).any(|w| w == b"com.apple.backupd"));
    Ok(())
}

#[test]
fn buffers_the_caller_lost_do_not_stall_the_store() -> TestResult {
    let dir = Dir::new("lost");
    let mut store = open(&dir)?;
    let talk = conversation(1, 96);
    save(&mut store, &talk, usize::MAX);
    // A caller whose export failed drops its buffer instead of writing it.
    let lose = |store: &mut SessionStore, seed| {
        let plan = store.plan(&conversation(seed, 96), &[], 1);
        assert!(plan.is_some());
        let part = Part::segment(0);
        assert!(store.buffer(part, WAIT).is_some());
        assert!(store.buffer(part, WAIT).is_some());
        assert!(store.buffer(part, Duration::from_millis(5)).is_none());
        if let Some(plan) = plan {
            store.commit(&plan);
        }
    };
    lose(&mut store, 2);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let restored = load(&mut store, &talk, 0);
        let _ = tx.send((restored, store));
    });
    let (restored, mut store) = rx.recv_timeout(WAIT)?;
    assert_eq!(restored, 96);
    lose(&mut store, 3);
    let talk = conversation(4, 64);
    assert_eq!(save(&mut store, &talk, usize::MAX), 2);
    assert_eq!(load(&mut store, &talk, 0), 64);
    lose(&mut store, 5);
    assert!(store.try_release_buffers());
    assert_eq!(save(&mut store, &conversation(6, 64), usize::MAX), 2);
    Ok(())
}

// ---- random damage ----

const DAMAGES: usize = 1000;
/// Cases run side by side: the time goes to waiting for the disk.
const LANES: usize = 4;
const SEGMENT: usize = SEGMENT_TOKENS * BYTES_PER_TOKEN;
/// Segments of the two stored conversations (256 and 192 tokens).
const SEGMENTS: [usize; 2] = [8, 6];

/// splitmix64
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }

    /// 1 to `max` random bytes.
    fn junk(&mut self, max: usize) -> Vec<u8> {
        let n = 1 + self.below(max);
        self.bytes(n)
    }
}

#[derive(Clone)]
struct Saved {
    id: String,
    state: Option<Vec<u8>>,
    index: Option<Vec<u8>>,
}

/// A file made at `root/<path>`; `None` makes a directory.
type Extra = (String, Option<Vec<u8>>);

fn write_out(root: &Path, entries: &[Saved], extra: &[Extra]) -> std::io::Result<()> {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root)?;
    for e in entries {
        let dir = root.join(&e.id);
        std::fs::create_dir_all(&dir)?;
        if let Some(bytes) = &e.state {
            std::fs::write(dir.join("state.bin"), bytes)?;
        }
        if let Some(bytes) = &e.index {
            std::fs::write(dir.join("index.json"), bytes)?;
        }
    }
    for (path, content) in extra {
        let path = root.join(path);
        match content {
            Some(bytes) => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(path, bytes)?;
            }
            None => {
                let _ = std::fs::remove_file(&path);
                std::fs::create_dir_all(path)?;
            }
        }
    }
    Ok(())
}

/// Damages `bytes` the way `how` says; returns its name.
fn damage(rng: &mut Rng, bytes: &mut Vec<u8>, how: usize) -> &'static str {
    let len = bytes.len();
    if len == 0 {
        bytes.extend(rng.bytes(100));
        return "empty";
    }
    match how {
        0 => {
            for _ in 0..=rng.below(3) {
                let at = rng.below(len);
                bytes[at] ^= 1 << rng.below(8);
            }
            "flip"
        }
        1 => {
            bytes.truncate(rng.below(len));
            "truncate"
        }
        2 => {
            let at = rng.below(len);
            let end = (at + 1 + rng.below(len.min(3 * SEGMENT))).min(len);
            let junk = rng.bytes(end - at);
            bytes[at..end].copy_from_slice(&junk);
            "overwrite"
        }
        3 => {
            for _ in 0..=rng.below(2) {
                let page = rng.below(len.div_ceil(4096));
                bytes[page * 4096..((page + 1) * 4096).min(len)].fill(0);
            }
            "zero_pages"
        }
        4 => {
            let junk = rng.junk(5000);
            bytes.extend(junk);
            "append"
        }
        _ => {
            let keep = rng.below(len);
            bytes[keep..].fill(0);
            "zero_tail"
        }
    }
}

/// An index that parses but says something else.
fn mutate_index(rng: &mut Rng, index: &[u8]) -> Result<(Vec<u8>, &'static str), serde_json::Error> {
    let mut v: serde_json::Value = serde_json::from_slice(index)?;
    let how = rng.below(17);
    let name = match how {
        0 => {
            v["model"]["bytes_per_token"] = u64::MAX.into();
            "bytes_per_token_max"
        }
        1 => {
            v["model"]["bytes_per_token"] = 0.into();
            "bytes_per_token_zero"
        }
        2 => {
            v["model"]["bytes_per_token"] = (1u64 << 62).into();
            "bytes_per_token_huge"
        }
        3 | 4 => {
            let key = if how == 3 { "tokens" } else { "segments" };
            let keep = rng.below(300);
            if let Some(a) = v[key].as_array_mut() {
                a.truncate(keep);
            }
            "shorter"
        }
        5 => {
            let more: Vec<serde_json::Value> = (0..1 + rng.below(100))
                .map(|_| (rng.next() as i64).into())
                .collect();
            if let Some(a) = v["segments"].as_array_mut() {
                a.extend(more);
            }
            "more_segments"
        }
        6 => {
            v["format"] = 2.into();
            "format"
        }
        7 => {
            let tokens: Vec<serde_json::Value> = (0..rng.below(300))
                .map(|_| (rng.below(5000) as i64).into())
                .collect();
            v["tokens"] = tokens.into();
            "other_tokens"
        }
        8 => {
            v["model"]["path"] = "elsewhere".into();
            "other_path"
        }
        9 => {
            v["model"]["layout_id"] = 8.into();
            "other_layout"
        }
        10 => {
            v["tokens"][rng.below(100)] = (1i64 << 40).into();
            "token_out_of_range"
        }
        11 => {
            v["segments"] = "text".into();
            "segments_text"
        }
        12 => {
            v.as_object_mut().map(|o| o.remove("tokens"));
            "no_tokens"
        }
        13 => {
            v["segments"][rng.below(6)] = u64::MAX.into();
            "segment_hash"
        }
        14 => {
            v["whole"][rng.below(6)] = false.into();
            "not_whole"
        }
        15 => {
            v["whole"] = vec![true; rng.below(9)].into();
            "whole_count"
        }
        _ => {
            v["tokens"][rng.below(100)] = (-1i64).into();
            "negative_token"
        }
    };
    Ok((serde_json::to_vec(&v)?, name))
}

/// What a restore must deliver from a state file that may have been damaged: the segments of the
/// original that are still intact, in a row.
struct Oracle {
    good: Vec<bool>,
    /// Segments the store still has (it forgets from the first damaged one it has met).
    end: usize,
}

impl Oracle {
    fn new(original: &[u8], now: Option<&[u8]>, index: bool, segments: usize) -> Self {
        let now = now.filter(|_| index).unwrap_or(&[]);
        let end = (now.len() / SEGMENT).min(segments);
        let good = (0..end)
            .map(|k| {
                now[k * SEGMENT..(k + 1) * SEGMENT] == original[k * SEGMENT..(k + 1) * SEGMENT]
            })
            .collect();
        Self { good, end }
    }

    /// Tokens delivered for the segments `from..limit`, as the store must, and its cut.
    fn take(&mut self, from: usize, limit: usize) -> usize {
        let hi = limit.min(self.end);
        let run = (from..hi).take_while(|&k| self.good[k]).count();
        if from + run < hi {
            self.end = from + run;
        }
        run * SEGMENT_TOKENS
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Expect {
    /// Index and state file are as they were except for what the oracle sees.
    Exact,
    /// Nothing may come back.
    Nothing,
    /// Only that what comes back is right.
    Loose,
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    match (
        payload.downcast_ref::<&str>(),
        payload.downcast_ref::<String>(),
    ) {
        (Some(s), _) => (*s).to_string(),
        (_, Some(s)) => s.clone(),
        _ => "panic".into(),
    }
}

struct Pristine {
    entries: [Saved; 2],
    talks: [Vec<i32>; 2],
}

/// Damages the two stored conversations the way case `case` says, then opens, looks up and
/// restores. Returns what the case did.
fn damaged_case(
    case: usize,
    root: &Path,
    pristine: &Pristine,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut rng = Rng(0x5EED_0000_D15C ^ case as u64);
    let mut entries = pristine.entries.clone();
    let mut extra: Vec<Extra> = Vec::new();
    let mut expect = Expect::Exact;
    let kind = case % 10;
    let mut what = String::new();
    let pick = |rng: &mut Rng| rng.below(2);
    match kind {
        0..=3 => {
            let both = rng.below(4) == 0;
            let first = pick(&mut rng);
            for (w, e) in entries.iter_mut().enumerate() {
                if (both || w == first)
                    && let Some(s) = e.state.as_mut()
                {
                    what = format!("state:{}", damage(&mut rng, s, kind));
                }
            }
        }
        4 => {
            let (a, b) = (entries[0].state.take(), entries[1].state.take());
            (entries[0].state, entries[1].state) = (b, a);
            what = "swap:state".into();
        }
        5 => {
            let (a, b) = (entries[0].index.take(), entries[1].index.take());
            (entries[0].index, entries[1].index) = (b, a);
            expect = Expect::Nothing;
            what = "swap:index".into();
        }
        6 => {
            expect = Expect::Loose;
            let how = rng.below(6);
            let both = rng.below(3) == 0;
            let first = pick(&mut rng);
            for (w, e) in entries.iter_mut().enumerate() {
                if (both || w == first)
                    && let Some(i) = e.index.as_mut()
                {
                    what = format!("index:{}", damage(&mut rng, i, how));
                }
            }
        }
        7 => {
            expect = Expect::Loose;
            let w = pick(&mut rng);
            if let Some(i) = entries[w].index.as_mut() {
                let (bytes, name) = mutate_index(&mut rng, i)?;
                *i = bytes;
                what = format!("json:{name}");
            }
        }
        8 => {
            for j in 0..1 + rng.below(3) {
                let w = pick(&mut rng);
                let id = entries[w].id.clone();
                let n = case * 10 + j;
                let index = entries[w].index.clone().unwrap_or_default();
                let name = match rng.below(13) {
                    0 => {
                        let junk = rng.junk(9000);
                        entries[w].state.get_or_insert_with(Vec::new).extend(junk);
                        "state_tail"
                    }
                    1 => {
                        let cut = rng.below(index.len());
                        extra.push((format!("{id}/index.tmp"), Some(index[..cut].to_vec())));
                        "index_tmp"
                    }
                    2 => {
                        extra.push((format!("s-dead-{n}/state.bin"), Some(rng.bytes(5000))));
                        "dir_without_index"
                    }
                    3 => {
                        extra.push((format!("s-nostate-{n}/index.json"), Some(index)));
                        "dir_without_state"
                    }
                    4 => {
                        extra.push((format!("s-short-{n}/index.json"), Some(index)));
                        extra.push((format!("s-short-{n}/state.bin"), Some(Vec::new())));
                        "dir_with_empty_state"
                    }
                    5 => {
                        extra.push((format!("s-void-{n}"), None));
                        "empty_dir"
                    }
                    6 => {
                        extra.push((format!("s-file-{n}"), Some(rng.bytes(10))));
                        "plain_file"
                    }
                    7 => {
                        // The crash came before the first rename.
                        extra.push((format!("{id}/index.tmp"), Some(index)));
                        entries[w].index = None;
                        "no_index"
                    }
                    8 => {
                        entries[w].state = None;
                        "no_state"
                    }
                    9 => {
                        entries[w].state = None;
                        extra.push((format!("{id}/state.bin"), None));
                        "state_is_a_dir"
                    }
                    10 => {
                        entries[w].index = None;
                        extra.push((format!("{id}/index.json"), None));
                        "index_is_a_dir"
                    }
                    11 => {
                        // Same tokens, other bytes.
                        let state = entries[w].state.clone().unwrap_or_default();
                        extra.push((format!("s-twin-{n}/index.json"), Some(index)));
                        extra.push((
                            format!("s-twin-{n}/state.bin"),
                            Some(rng.bytes(state.len())),
                        ));
                        expect = Expect::Loose;
                        "twin_with_junk"
                    }
                    _ => {
                        let state = entries[w].state.clone().unwrap_or_default();
                        extra.push((format!("s-twin-{n}/index.json"), Some(index)));
                        extra.push((format!("s-twin-{n}/state.bin"), Some(state)));
                        expect = Expect::Loose;
                        "twin"
                    }
                };
                what = format!("{what}{name} ");
            }
        }
        _ => {
            let junk = rng.junk(100);
            let valid = r#"{"written_bytes":5,"restores":1,"restored_tokens":32}"#;
            let huge = format!(
                r#"{{"written_bytes":{m},"restores":{m},"restored_tokens":{m}}}"#,
                m = u64::MAX
            );
            let (name, stats) = match rng.below(7) {
                0 => ("stats_junk", Some(junk.clone())),
                1 => (
                    "stats_cut",
                    Some(valid.as_bytes()[..rng.below(valid.len())].to_vec()),
                ),
                2 => ("stats_huge", Some(huge.into_bytes())),
                3 => ("stats_negative", Some(br#"{"written_bytes":-1}"#.to_vec())),
                4 => ("stats_empty", Some(Vec::new())),
                5 => ("stats_is_a_dir", None),
                _ => ("stats_ok", Some(valid.as_bytes().to_vec())),
            };
            extra.push(("stats.json".into(), stats));
            extra.push(("stats.tmp".into(), Some(junk.clone())));
            extra.push(("lock".into(), Some(junk)));
            what = name.into();
        }
    }
    write_out(root, &entries, &extra)?;
    if std::env::var_os("DAMAGE_TRACE").is_some() {
        eprintln!("case {case}: {what}");
    }

    let mut oracles = [0, 1].map(|w| {
        let original = pristine.entries[w].state.as_deref().unwrap_or_default();
        Oracle::new(
            original,
            entries[w].state.as_deref(),
            entries[w].index.is_some(),
            SEGMENTS[w],
        )
    });
    let mut store = SessionStore::open(root, model("a", 1), limits(1000))?;
    let stored = [8 * SEGMENT_TOKENS, 6 * SEGMENT_TOKENS];
    let mut probe = |store: &mut SessionStore,
                     rng: &mut Rng,
                     w: usize,
                     prompt: &[i32],
                     common: usize,
                     expect: Expect| {
        let from = rng.below(SEGMENTS[w] + 1);
        let limit = common.min(stored[w]) / SEGMENT_TOKENS;
        let got = load(store, prompt, from * SEGMENT_TOKENS);
        match expect {
            Expect::Exact => assert_eq!(got, oracles[w].take(from, limit), "entry {w} from {from}"),
            Expect::Nothing => assert_eq!(got, 0),
            Expect::Loose => assert!(got <= stored[w]),
        }
    };
    for w in 0..2 {
        let mut prompt = pristine.talks[w].clone();
        prompt.extend(conversation(7, 40)); // a longer prompt than what is stored
        let at = rng.below(prompt.len());
        let whole = prompt.clone();
        prompt[at] += 1;
        probe(&mut store, &mut rng, w, &prompt, at, expect);
        probe(&mut store, &mut rng, w, &whole, whole.len(), expect);
        if expect != Expect::Exact {
            // The conversation that the damaged index claims to hold.
            let claimed = entries[w].index.as_deref().and_then(|b| {
                let v: serde_json::Value = serde_json::from_slice(b).ok()?;
                serde_json::from_value::<Vec<i32>>(v["tokens"].clone()).ok()
            });
            if let Some(claimed) = claimed {
                let n = claimed.len();
                probe(&mut store, &mut rng, w, &claimed, n, Expect::Loose);
            }
        }
    }
    let alien = conversation(9, 100);
    assert_eq!(load(&mut store, &alien, 0), 0);
    let _ = list(root)?;

    // The store takes in a new conversation and gives it back, also after a restart.
    let talk = conversation(3, 70);
    assert_eq!(
        save(&mut store, &talk, usize::MAX),
        2,
        "a new conversation is saved"
    );
    assert_eq!(load(&mut store, &talk, 0), 64);
    if case.is_multiple_of(3) {
        drop(store);
        let mut store = SessionStore::open(root, model("a", 1), limits(1000))?;
        assert_eq!(load(&mut store, &talk, 0), 64, "after a restart");
        drop(store);
    } else {
        drop(store);
    }
    if kind != 9 && case.is_multiple_of(7) {
        clear(root)?;
        assert!(list(root)?.0.is_empty());
    }
    Ok(format!(
        "{}:{}",
        [
            "flip",
            "truncate",
            "overwrite",
            "zero",
            "swap_state",
            "swap_index",
            "index",
            "json",
            "leftover",
            "stats"
        ][kind],
        what.trim()
    ))
}

#[test]
fn a_thousand_random_damages_cost_a_recomputation_and_nothing_else() -> TestResult {
    let started = std::time::Instant::now();
    let dir = Dir::new("random");
    // The two conversations as they are stored when nothing goes wrong.
    let talks = [conversation(1, 256), conversation(2, 192)];
    let mut store = open(&dir)?;
    for talk in &talks {
        assert_eq!(
            save(&mut store, talk, usize::MAX),
            talk.len() / SEGMENT_TOKENS
        );
    }
    drop(store);
    let (found, _) = list(&dir.0)?;
    let mut entries = Vec::new();
    for want in [256, 192] {
        let Some(e) = found.iter().find(|e| e.tokens == want) else {
            return Err("entry missing".into());
        };
        let path = dir.0.join(&e.id);
        entries.push(Saved {
            id: e.id.clone(),
            state: Some(std::fs::read(path.join("state.bin"))?),
            index: Some(std::fs::read(path.join("index.json"))?),
        });
    }
    let Ok(entries) = <[Saved; 2]>::try_from(entries) else {
        return Err("two entries".into());
    };
    let pristine = Pristine { entries, talks };

    let counts = std::sync::Mutex::new(std::collections::BTreeMap::<String, usize>::new());
    let failure = std::sync::Mutex::new(None::<String>);
    std::thread::scope(|scope| {
        for lane in 0..LANES {
            let (pristine, counts, failure) = (&pristine, &counts, &failure);
            scope.spawn(move || {
                let root = std::env::temp_dir()
                    .join(format!("sydrix-store-damage-{}-{lane}", std::process::id()));
                for case in (lane..DAMAGES).step_by(LANES) {
                    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        damaged_case(case, &root, pristine).map_err(|e| e.to_string())
                    }));
                    let outcome = match ran {
                        Ok(Ok(what)) => {
                            let name = what.split(' ').next().unwrap_or_default().to_string();
                            if let Ok(mut counts) = counts.lock() {
                                *counts.entry(name).or_default() += 1;
                            }
                            continue;
                        }
                        Ok(Err(e)) => format!("case {case}: {e}"),
                        Err(p) => format!("case {case} panicked: {}", panic_text(&*p)),
                    };
                    if let Ok(mut failure) = failure.lock() {
                        failure.get_or_insert(outcome);
                    }
                    break;
                }
                let _ = std::fs::remove_dir_all(&root);
            });
        }
    });
    if let Some(message) = failure.into_inner()? {
        return Err(message.into());
    }
    let counts = counts.into_inner()?;
    for (what, n) in &counts {
        eprintln!("{n:4} {what}");
    }
    eprintln!(
        "{DAMAGES} damages in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// The same for the files of an entry with points, any of them. [`load`] checks what comes back.
#[test]
fn random_damages_of_points_cost_a_recomputation_and_nothing_else() -> TestResult {
    let dir = Dir::new("damaged-points");
    let talk = conversation(1, 200);
    let mut store = open_recurrent(&dir)?;
    save_points(&mut store, &talk, &[100, 128, 190], usize::MAX, |_| true);
    drop(store);
    let entry = only_entry(&dir)?;
    let mut files = Vec::new();
    for file in std::fs::read_dir(&entry)? {
        let path = file?.path();
        files.push((path.clone(), std::fs::read(path)?));
    }
    files.sort();
    assert_eq!(files.len(), 5, "index, state and three points");

    let mut seen = std::collections::BTreeMap::new();
    for case in 0..300 {
        let mut rng = Rng(0x5EED_0000_9017 ^ case as u64);
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&entry)?;
        let victim = rng.below(files.len());
        for (k, (path, bytes)) in files.iter().enumerate() {
            let mut bytes = bytes.clone();
            if k == victim {
                damage(&mut rng, &mut bytes, case % 6);
            }
            if k != victim || case % 7 != 0 {
                std::fs::write(path, bytes)?; // else the file is missing
            }
        }
        let mut store = open_recurrent(&dir)?;
        // Every damaged point is dropped when it is met, and the one before it tried.
        let got = (0..4).map(|_| load(&mut store, &talk, 0)).max();
        assert!(
            matches!(got, Some(0 | 100 | 128 | 190)),
            "case {case}: {got:?}"
        );
        *seen.entry(got).or_insert(0) += 1;
        save_points(&mut store, &talk, &[100, 190], usize::MAX, |_| true);
        assert_eq!(load(&mut store, &talk, 0), 190, "case {case}: stored again");
    }
    // Damage to one file mostly leaves another place to go on from.
    assert_eq!(seen.len(), 4, "{seen:?}");
    Ok(())
}

#[test]
fn common_prefix_lengths() {
    assert_eq!(common_prefix(&[], &[1, 2]), 0);
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 2, 4]), 2);
    assert_eq!(common_prefix(&[1, 2], &[1, 2, 3]), 2);
    assert_eq!(common_prefix(&[1, 2, 3], &[1, 2]), 2);
}
