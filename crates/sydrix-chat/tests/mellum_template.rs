//! Mellum2.1's own chat template, tokenizer and stop tokens through the existing `qwen3`
//! format (ChatML with Qwen-style `<tool_call>` blocks). Skipped when the HF snapshot of
//! JetBrains/Mellum2.1-12B-A2.5B-Instruct-MTP is not in `$SYDRIX_HOME/hf-cache`.
use std::path::PathBuf;

use sydrix_chat::template::json_to_value;
use sydrix_chat::{ChatFormat, ChatModel, OutputEvent, RenderOptions};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The first snapshot directory of the repo that has a tokenizer.json, if cached.
fn snapshot() -> Option<PathBuf> {
    let home = std::env::var_os("SYDRIX_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".sydrix")))?;
    let snapshots = home
        .join("hf-cache/models--JetBrains--Mellum2.1-12B-A2.5B-Instruct-MTP")
        .join("snapshots");
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| p.join("tokenizer.json").is_file() && p.join("chat_template.jinja").is_file())
}

#[test]
fn qwen3_format_serves_the_mellum_template() -> TestResult {
    let Some(dir) = snapshot() else {
        eprintln!("skip: Mellum2.1 Instruct snapshot not cached");
        return Ok(());
    };
    let format = ChatFormat::from_name("qwen3").ok_or("no qwen3 format")?;
    let chat = ChatModel::load(&dir, format)?;
    // <|im_end|> is the model's eos (config eos_token_id 28); <|endoftext|> is id 0.
    assert_eq!(chat.stop_tokens, vec![28, 0]);

    let options = |tools| RenderOptions {
        tools,
        add_generation_prompt: true,
        extra: Vec::new(),
    };
    let messages = json_to_value(
        r#"[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]"#,
    )?;
    let (text, ids) = chat.prompt_tokens(&messages, &options(None))?;
    assert_eq!(
        text,
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
         <|im_start|>assistant\n"
    );
    assert_eq!(ids.first(), Some(&27), "<|im_start|>");
    assert_eq!(ids.last(), Some(&chat.tokenizer.encode("\n")?[0]));

    // Tools, a tool call by the assistant and its result.
    let tools = json_to_value(
        r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]"#,
    )?;
    let messages = json_to_value(
        r#"[{"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function",
              "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": "18 C"}]"#,
    )?;
    let (text, _) = chat.prompt_tokens(&messages, &options(Some(tools)))?;
    assert!(text.starts_with(
        "<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the \
         user query.\n\nYou are provided with function signatures within <tools></tools> XML \
         tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \
         \"parameters\": {\"type\": \"object\"}}}\n</tools>\n\nFor each function call"
    ));
    assert!(text.ends_with(
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n\
         {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call><|im_end|>\n\
         <|im_start|>user\n<tool_response>\n18 C\n</tool_response><|im_end|>\n\
         <|im_start|>assistant\n"
    ));

    // The tool call format the template teaches is the one the parser reads.
    let mut parser = (format.parser)();
    let mut events = parser.push(
        "Checking.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>",
    );
    events.extend(parser.finish());
    assert_eq!(
        events,
        vec![
            OutputEvent::Content("Checking.".into()),
            OutputEvent::ToolCall(sydrix_chat::ToolCall {
                name: "get_weather".into(),
                arguments: "{\"city\":\"Rome\"}".into(),
            }),
        ]
    );
    Ok(())
}
