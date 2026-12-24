//! Ling-3.0-tiny's own chat template, tokenizer and the `ling` format together. Skipped when the
//! HF snapshot of inclusionAI/Ling-3.0-tiny is not in `$SYDRIX_HOME/hf-cache`.
//!
//! The round trip matters to the engine: it reuses its state only up to the first token where the
//! prompt of the next turn differs from what it has generated, and this model has a recurrent
//! state that cannot be rewound cheaply. So what the parser makes of a reply, put back as an
//! assistant message and rendered by the template, should be the generated text.
use std::path::PathBuf;

use sydrix_chat::template::json_to_value;
use sydrix_chat::{ChatFormat, ChatModel, OutputEvent, RenderOptions, ReplyContext};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn snapshot() -> Option<PathBuf> {
    let home = std::env::var_os("SYDRIX_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".sydrix")))?;
    let snapshots = home
        .join("hf-cache/models--inclusionAI--Ling-3.0-tiny")
        .join("snapshots");
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .find(|p| {
            [
                "tokenizer.json",
                "chat_template.jinja",
                "tokenizer_config.json",
            ]
            .iter()
            .all(|f| p.join(f).is_file())
        })
}

fn load() -> Result<Option<ChatModel>, Box<dyn std::error::Error>> {
    let Some(dir) = snapshot() else {
        eprintln!("skip: Ling-3.0-tiny snapshot not cached");
        return Ok(None);
    };
    let format = ChatFormat::from_name("ling").ok_or("no ling format")?;
    Ok(Some(ChatModel::load(&dir, format)?))
}

const TOOLS: &str = r#"[
  {"type": "function", "function": {"name": "get_weather", "description": "Weather",
    "parameters": {"type": "object", "properties": {
      "city": {"type": "string"}, "days": {"type": "integer"}, "details": {"type": "boolean"},
      "hours": {"type": "array", "items": {"type": "integer"}}, "note": {"type": "string"}}}}},
  {"type": "function", "function": {"name": "ls", "parameters": {"type": "object"}}}
]"#;

const USER: &str = r#"{"role": "user", "content": "How is the weather in Paris and Rome?"}"#;

fn options(thinking: bool) -> Result<RenderOptions, Box<dyn std::error::Error>> {
    Ok(RenderOptions {
        tools: Some(json_to_value(TOOLS)?),
        add_generation_prompt: true,
        extra: vec![("enable_thinking".into(), thinking.into())],
    })
}

/// The reply as the client assembles it from the events: an assistant message in JSON, with the
/// arguments as text so that their order survives.
fn assistant_message(events: &[OutputEvent]) -> String {
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for ev in events {
        match ev {
            OutputEvent::Reasoning(t) => reasoning.push_str(t),
            OutputEvent::Content(t) => content.push_str(t),
            OutputEvent::ToolCall(c) => calls.push(format!(
                r#"{{"type": "function", "function": {{"name": {:?}, "arguments": {}}}}}"#,
                c.name, c.arguments
            )),
        }
    }
    let quote = |s: &str| serde_json::Value::from(s).to_string();
    let mut message = format!(r#"{{"role": "assistant", "content": {}"#, quote(&content));
    if !reasoning.is_empty() {
        message += &format!(r#", "reasoning_content": {}"#, quote(&reasoning));
    }
    if !calls.is_empty() {
        message += &format!(r#", "tool_calls": [{}]"#, calls.join(", "));
    }
    message + "}"
}

struct Trip {
    events: Vec<OutputEvent>,
    /// The prompt, the reply and the end of the turn: what the engine has in its state.
    generated: String,
    /// What the next turn's prompt holds for this turn.
    rendered: String,
}

fn round_trip(
    chat: &ChatModel,
    thinking: bool,
    reply: &str,
) -> Result<Trip, Box<dyn std::error::Error>> {
    let history = format!("[{USER}]");
    let options = options(thinking)?;
    let (prompt, _) = chat.prompt_tokens(&json_to_value(&history)?, &options)?;
    let mut parser = chat
        .start_reply(&json_to_value(&history)?, &options)?
        .parser;
    // Pieces of three characters, as a stream of tokens.
    let chars: Vec<char> = reply.chars().collect();
    let mut events = Vec::new();
    for piece in chars.chunks(3) {
        for ev in parser.push(&piece.iter().collect::<String>()) {
            match (events.last_mut(), ev) {
                (Some(OutputEvent::Content(a)), OutputEvent::Content(b)) => a.push_str(&b),
                (Some(OutputEvent::Reasoning(a)), OutputEvent::Reasoning(b)) => a.push_str(&b),
                (_, ev) => events.push(ev),
            }
        }
    }
    events.extend(parser.finish());
    let full = format!("[{USER}, {}]", assistant_message(&events));
    let rendered = chat.template.render(
        &json_to_value(&full)?,
        &RenderOptions {
            add_generation_prompt: false,
            ..options
        },
    )?;
    Ok(Trip {
        events,
        generated: format!("{prompt}{reply}<|role_end|>"),
        rendered,
    })
}

#[test]
fn the_prompt_tells_the_parser_where_the_reply_starts() -> TestResult {
    let Some(chat) = load()? else { return Ok(()) };
    assert_eq!(chat.stop_tokens, vec![156895, 156892]);
    let messages = json_to_value(&format!("[{USER}]"))?;
    let (text, _) = chat.prompt_tokens(&messages, &options(true)?)?;
    assert!(text.ends_with("<role>ASSISTANT</role>\n<think>"));
    assert!(ReplyContext::new(&text, None).reasoning_open);
    let (text, _) = chat.prompt_tokens(&messages, &options(false)?)?;
    assert!(text.ends_with("<role>ASSISTANT</role>\n<think></think>"));
    assert!(!ReplyContext::new(&text, None).reasoning_open);

    // Reasoning first when the prompt opened it; and the tools type the arguments.
    let reply = "Weather.</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>42</arg_value><arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>";
    let trip = round_trip(&chat, true, reply)?;
    assert_eq!(trip.events[0], OutputEvent::Reasoning("Weather.".into()));
    assert_eq!(
        trip.events[1],
        OutputEvent::ToolCall(sydrix_chat::ToolCall {
            name: "get_weather".into(),
            arguments: r#"{"city":"42","days":3}"#.into()
        })
    );
    Ok(())
}

/// Replies as the template teaches them: the parts of the reply come back exactly.
#[test]
fn what_the_model_writes_like_the_template_comes_back_unchanged() -> TestResult {
    let Some(chat) = load()? else { return Ok(()) };
    let call = |city: &str| {
        format!(
            "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>{city}</arg_value>\n</tool_call>"
        )
    };
    let cases: Vec<(&str, bool, String)> = vec![
        ("reasoning and answer", true, "The user wants to know a capital.\nIt is Paris.</think>Paris is the capital of France.".into()),
        ("reasoning and answer, Chinese", true, "用户在问天气。</think>巴黎今天晴，罗马多云。".into()),
        ("answer after empty reasoning", true, "</think>Hello!".into()),
        ("without thinking", false, "Paris is the capital of France.\nRome is the capital of Italy.".into()),
        ("without thinking, leading newline", false, "\nParis.".into()),
        ("reasoning and a call", true, format!("I need the weather.</think>{}", call("Paris"))),
        (
            "content and two calls",
            true,
            format!("Both.</think>Checking both cities.\n{}\n{}", call("Paris"), call("Rome")),
        ),
        ("a call without thinking", false, call("Paris")),
        ("content and a call without thinking", false, format!("One moment.\n{}", call("Rome"))),
        (
            "arguments of every type",
            true,
            "Details.</think><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Zürich\n  (中文) <b> </tool_call> <arg_key>x</arg_key>\n</arg_value><arg_key>days</arg_key>\n<arg_value>3</arg_value><arg_key>details</arg_key>\n<arg_value>true</arg_value><arg_key>hours</arg_key>\n<arg_value>[9, 12, 18]</arg_value><arg_key>note</arg_key>\n<arg_value>42</arg_value>\n</tool_call>".into(),
        ),
        ("a call without arguments", true, "List.</think><tool_call>ls\n\n</tool_call>".into()),
    ];
    for (name, thinking, reply) in cases {
        let trip = round_trip(&chat, thinking, &reply)?;
        assert_eq!(trip.rendered, trip.generated, "{name}");
    }
    Ok(())
}

/// Replies that the template would not have written: the engine has to prefill from the first
/// difference on. Each is stated here with what the template makes of it.
#[test]
fn what_differs_after_the_round_trip() -> TestResult {
    let Some(chat) = load()? else { return Ok(()) };
    let ls = "<tool_call>ls\n\n</tool_call>";
    let get = |sep: &str, value: &str| {
        format!(
            "<tool_call>get_weather{sep}<arg_key>days</arg_key>{sep}<arg_value>{value}</arg_value>{sep}</tool_call>"
        )
    };
    // (name, thinking, reply, the text it renders as instead of the reply)
    let cases: Vec<(&str, bool, String, String)> = vec![
        // The template strips `\n` at both ends of the reasoning and at the start of the answer.
        ("newlines around the reasoning", true, "\nHm.\n</think>\n\nParis.".into(), "Hm.</think>Paris.".into()),
        // ... and keeps nothing of reasoning that is only newlines: the answer is written as it is.
        ("reasoning of newlines only", true, "\n</think>\nParis.".into(), "</think>\nParis.".into()),
        // Whitespace that ends the answer is not content.
        ("trailing newline of the answer", true, "Hm.</think>Paris.\n".into(), "Hm.</think>Paris.".into()),
        ("trailing newlines before a call", true, format!("Hm.</think>Let me see.\n\n\n{ls}"), format!("Hm.</think>Let me see.\n{ls}")),
        // Whitespace between the blocks of a call, and between the calls.
        ("a call after a blank line", true, format!("Hm.</think>\n{ls}"), format!("Hm.</think>{ls}")),
        ("a blank line between two calls", true, format!("Hm.</think>{ls}\n\n{ls}"), format!("Hm.</think>{ls}\n{ls}")),
        // The template writes `\n` between a key and its value and nothing between a value and
        // the next key; a call written with newlines everywhere comes back in the template's way.
        (
            "newlines between the pairs",
            true,
            "Hm.</think><tool_call>get_weather\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n<arg_key>details</arg_key>\n<arg_value>true</arg_value>\n</tool_call>".into(),
            "Hm.</think><tool_call>get_weather\n<arg_key>days</arg_key>\n<arg_value>3</arg_value><arg_key>details</arg_key>\n<arg_value>true</arg_value>\n</tool_call>".into(),
        ),
        ("no newline after the name", true, "Hm.</think><tool_call>get_weather<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>".into(), "Hm.</think><tool_call>get_weather\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>".into()),
        // Values other than strings are written again by the template's `tojson`.
        ("list without spaces", true, "Hm.</think><tool_call>get_weather\n<arg_key>hours</arg_key>\n<arg_value>[9,12]</arg_value>\n</tool_call>".into(), "Hm.</think><tool_call>get_weather\n<arg_key>hours</arg_key>\n<arg_value>[9, 12]</arg_value>\n</tool_call>".into()),
        ("padded number", true, format!("Hm.</think>{}", get("\n", " 3 ")), format!("Hm.</think>{}", get("\n", "3"))),
        ("float written as exponent", true, "Hm.</think><tool_call>get_weather\n<arg_key>days</arg_key>\n<arg_value>1e2</arg_value>\n</tool_call>".into(), "Hm.</think><tool_call>get_weather\n<arg_key>days</arg_key>\n<arg_value>100.0</arg_value>\n</tool_call>".into()),
    ];
    for (name, thinking, reply, instead) in cases {
        let trip = round_trip(&chat, thinking, &reply)?;
        let (prompt, _) =
            chat.prompt_tokens(&json_to_value(&format!("[{USER}]"))?, &options(thinking)?)?;
        assert_eq!(
            trip.rendered,
            format!("{prompt}{instead}<|role_end|>"),
            "{name}"
        );
        assert_ne!(trip.rendered, trip.generated, "{name}");
    }
    Ok(())
}

/// The arguments of a call without its `</arg_value>` reach the client as the model wrote them, and
/// the client sends them back with every later request.
#[test]
fn a_conversation_goes_on_after_a_badly_written_call() -> TestResult {
    let Some(model) = load()? else {
        return Ok(());
    };
    let messages = json_to_value(
        r#"[{"role": "user", "content": "Read a.txt"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function",
              "function": {"name": "read", "arguments": "<arg_key>path</arg_key>\n<arg_value>a.txt"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "Error: the arguments are not valid JSON"}]"#,
    )?;
    let options = RenderOptions {
        add_generation_prompt: true,
        ..RenderOptions::default()
    };
    let (text, _) = model.prompt_tokens(&messages, &options)?;
    assert!(text.contains("<tool_call>read"), "{text}");
    assert!(text.contains("<arg_value>a.txt"), "{text}");
    assert!(text.contains("the arguments are not valid JSON"), "{text}");
    Ok(())
}
