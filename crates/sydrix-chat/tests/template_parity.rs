//! Chat template + tokenizer parity with transformers (tests/golden/chat-<model>.json; reference
//! from `scripts/dev chat-golden`). Skipped when the reference or the tokenizer files are absent.
use std::path::PathBuf;

use sydrix_chat::template::json_to_value;
use sydrix_chat::{ChatFormat, ChatModel, Detokenizer, RenderOptions};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Checks the cases of `tests/golden/<stem>.json` and the reference texts against transformers'
/// output; `stop` is an id that must be among the format's stop tokens.
fn check(stem: &str, format: &str, stop: i32) -> TestResult {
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
    let format = ChatFormat::from_name(format).ok_or("no such format")?;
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
        assert_eq!(text, want["text"].as_str().ok_or("text")?, "{name}: text");
        let want_ids: Vec<i32> = serde_json::from_value(want["ids"].clone())?;
        assert_eq!(ids, want_ids, "{name}: ids");
        checked += 1;
    }
    assert_eq!(
        checked,
        expected["cases"].as_object().map_or(0, |m| m.len())
    );

    for item in expected["texts"].as_array().ok_or("texts")? {
        let text = item["text"].as_str().ok_or("text")?;
        let want: Vec<i32> = serde_json::from_value(item["ids"].clone())?;
        let ids = chat.tokenizer.encode(text)?;
        assert_eq!(ids, want, "{text:?}");
        // Decode (as transformers; normalization makes it differ from the input, e.g. NFC),
        // also streamed token by token.
        let decoded = item["decoded"].as_str().ok_or("decoded")?;
        assert_eq!(chat.tokenizer.decode(&ids)?, decoded);
        let mut d = Detokenizer::new();
        let mut streamed = String::new();
        for &id in &ids {
            streamed.push_str(&d.push(&chat.tokenizer, id)?);
        }
        streamed.push_str(&d.finish(&chat.tokenizer)?);
        assert_eq!(streamed, decoded);
    }
    assert!(
        chat.stop_tokens.contains(&stop),
        "stop tokens {:?}",
        chat.stop_tokens
    );
    Ok(())
}

#[test]
fn qwen3_template_and_tokenizer_match_transformers() -> TestResult {
    check("chat-qwen3", "qwen3", 151645) // <|im_end|>
}

#[test]
fn ling_template_and_tokenizer_match_transformers() -> TestResult {
    check("chat-ling", "ling", 156895) // <|role_end|>
}

#[test]
fn qwen35_template_and_tokenizer_match_transformers() -> TestResult {
    check("chat-qwen35", "function_xml", 248046) // <|im_end|>
}

#[test]
fn nemotron_template_and_tokenizer_match_transformers() -> TestResult {
    check("chat-nemotron", "function_xml", 11) // <|im_end|>
}
