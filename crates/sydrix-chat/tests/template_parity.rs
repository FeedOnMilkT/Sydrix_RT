//! Chat template + tokenizer parity with transformers. Every `tests/golden/chat-*.json` is one
//! model: its `chat_format`, the id of a token that must stop a reply (`stop_token`) and the cases;
//! the reference output comes from `scripts/dev chat-golden`. A model is added with its file alone.
//! The reference, or the tokenizer files, may be absent: that model is skipped. A format without
//! cases, or cases of an unknown format, fail.
use std::fmt::Debug;
use std::path::PathBuf;

use sydrix_chat::template::json_to_value;
use sydrix_chat::{ChatFormat, ChatModel, Detokenizer, RenderOptions};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A case file of `tests/golden`.
struct Golden {
    /// `chat-<model>`
    stem: String,
    chat_format: String,
    stop: i64,
}

/// All `tests/golden/chat-*.json`, by name.
fn goldens() -> Result<Vec<Golden>, Box<dyn std::error::Error>> {
    let mut found = Vec::new();
    for entry in std::fs::read_dir(repo().join("tests/golden"))? {
        let path = entry?.path();
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if !stem.starts_with("chat-") || path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let spec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        let field = |key: &str| format!("{stem}.json has no {key}");
        found.push(Golden {
            stem: stem.to_string(),
            chat_format: spec["chat_format"]
                .as_str()
                .ok_or_else(|| field("chat_format"))?
                .to_string(),
            stop: spec["stop_token"]
                .as_i64()
                .ok_or_else(|| field("stop_token"))?,
        });
    }
    found.sort_by(|a, b| a.stem.cmp(&b.stem));
    Ok(found)
}

/// `Err` naming `what` unless the two are equal.
fn same<T: PartialEq + Debug>(got: T, want: T, what: &str) -> TestResult {
    if got == want {
        Ok(())
    } else {
        Err(format!("{what}: got {got:?}, want {want:?}").into())
    }
}

/// Checks the cases of `tests/golden/<stem>.json` and the reference texts against transformers'
/// output, and that `stop` is among the format's stop tokens.
fn check(golden: &Golden) -> TestResult {
    let stem = golden.stem.as_str();
    let expected_path = repo().join(format!(".scratch/golden/{stem}/expected.json"));
    if !expected_path.exists() {
        eprintln!(
            "skip: {} absent (scripts/dev chat-golden)",
            expected_path.display()
        );
        return Ok(());
    }
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&expected_path)?)?;
    let model_dir = PathBuf::from(expected["model_dir"].as_str().ok_or("model_dir")?);
    if !model_dir.join("tokenizer.json").exists() {
        eprintln!("skip: no tokenizer in {}", model_dir.display());
        return Ok(());
    }
    let format = ChatFormat::from_name(&golden.chat_format)
        .ok_or_else(|| format!("no chat format {}", golden.chat_format))?;
    let chat = ChatModel::load(&model_dir, format)?;
    // Order-preserving parse: tool schemas render in the file's key order, like Python.
    let spec = json_to_value(&std::fs::read_to_string(
        repo().join(format!("tests/golden/{stem}.json")),
    )?)?;

    let mut checked = 0;
    for case in spec.get_attr("cases")?.try_iter()? {
        let name = case.get_attr("name")?.to_string();
        let want = &expected["cases"][&name];
        let mut extra = Vec::new();
        let thinking = case.get_attr("enable_thinking")?;
        if !thinking.is_undefined() {
            extra.push(("enable_thinking".to_string(), thinking));
        }
        let kwargs = case.get_attr("kwargs")?;
        if !kwargs.is_undefined() {
            for key in kwargs.try_iter()? {
                extra.push((key.to_string(), kwargs.get_item(&key)?));
            }
        }
        let tools = case.get_attr("tools")?;
        let options = RenderOptions {
            tools: (!tools.is_undefined()).then_some(tools),
            add_generation_prompt: true,
            extra,
        };
        let (text, ids) = chat.prompt_tokens(&case.get_attr("messages")?, &options)?;
        same(
            text.as_str(),
            want["text"].as_str().ok_or("text")?,
            &format!("{name}: text"),
        )?;
        let want_ids: Vec<i32> = serde_json::from_value(want["ids"].clone())?;
        same(ids, want_ids, &format!("{name}: ids"))?;
        checked += 1;
    }
    same(
        checked,
        expected["cases"].as_object().map_or(0, |m| m.len()),
        "cases in the reference",
    )?;

    for item in expected["texts"].as_array().ok_or("texts")? {
        let text = item["text"].as_str().ok_or("text")?;
        let want: Vec<i32> = serde_json::from_value(item["ids"].clone())?;
        let ids = chat.tokenizer.encode(text)?;
        same(ids.clone(), want, &format!("ids of {text:?}"))?;
        // Decode (as transformers; normalization makes it differ from the input, e.g. NFC),
        // also streamed token by token.
        let decoded = item["decoded"].as_str().ok_or("decoded")?;
        same(
            chat.tokenizer.decode(&ids)?.as_str(),
            decoded,
            &format!("decode {text:?}"),
        )?;
        let mut d = Detokenizer::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&d.push(&chat.tokenizer, id)?);
        }
        streamed.push_str(&d.finish(&chat.tokenizer)?);
        same(streamed.as_str(), decoded, &format!("streamed {text:?}"))?;
    }
    if !chat
        .stop_tokens
        .iter()
        .any(|&t| i64::from(t) == golden.stop)
    {
        return Err(format!(
            "{} is not a stop token: {:?}",
            golden.stop, chat.stop_tokens
        )
        .into());
    }
    Ok(())
}

/// Every format has cases, and every case file is of a format there is.
#[test]
fn every_chat_format_has_golden_cases() -> TestResult {
    let goldens = goldens()?;
    let mut faults = Vec::new();
    for format in ChatFormat::ALL {
        if !goldens.iter().any(|g| g.chat_format == format.name) {
            faults.push(format!(
                "format {}: no tests/golden/chat-*.json with it (scripts/dev chat-golden)",
                format.name
            ));
        }
    }
    for g in &goldens {
        if ChatFormat::from_name(&g.chat_format).is_none() {
            faults.push(format!("{}: no chat format {}", g.stem, g.chat_format));
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
    Ok(())
}

#[test]
fn templates_and_tokenizers_match_transformers() -> TestResult {
    let faults: Vec<String> = goldens()?
        .iter()
        .filter_map(|g| check(g).err().map(|e| format!("{}: {e}", g.stem)))
        .collect();
    assert!(faults.is_empty(), "{}", faults.join("\n"));
    Ok(())
}
