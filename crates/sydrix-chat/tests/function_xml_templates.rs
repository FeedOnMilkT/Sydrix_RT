//! The chat templates of Qwen3.5-4B and NVIDIA-Nemotron-3-Nano-4B together with the
//! `function_xml` format that serves both. Skipped when the HF snapshot of a model is not in
//! `$SYDRIX_HOME/hf-cache`.
//!
//! The round trip matters to the engine: it reuses its state only up to the first token where the
//! prompt of the next turn differs from what it has generated, and both models have a recurrent
//! state that cannot be rewound cheaply. So what the parser makes of a reply, put back as an
//! assistant message and rendered by the template, should be the generated text.
//!
//! The templates write the blocks of a reply a little differently (see [`Model`]), and each test
//! says what a template makes of a reply that is not written as the template would write it.
use std::path::PathBuf;

use sydrix_chat::template::json_to_value;
use sydrix_chat::{ChatFormat, ChatModel, OutputEvent, RenderOptions, ReplyContext};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// One model, with what its template writes around the blocks of an assistant turn.
struct Model {
    name: &'static str,
    /// Directory of the snapshot in `hf-cache`.
    repo: &'static str,
    stop_tokens: &'static [i32],
    /// The end of the prompt with thinking on, and with thinking off.
    opens_thinking: &'static str,
    thinking_off: &'static str,
    /// Written between `</think>` and the answer.
    after_reasoning: &'static str,
    /// Written between the text of the answer and the first call.
    before_calls: &'static str,
    /// Written after the last call.
    after_calls: &'static str,
    /// Written before a call that has no text before it, when thinking is off.
    bare_call: &'static str,
}

const QWEN: Model = Model {
    name: "Qwen3.5-4B",
    repo: "models--Qwen--Qwen3.5-4B",
    stop_tokens: &[248046, 248044], // <|im_end|> <|endoftext|>
    opens_thinking: "<|im_start|>assistant\n<think>\n",
    thinking_off: "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    after_reasoning: "\n\n",
    before_calls: "\n\n",
    after_calls: "",
    bare_call: "",
};

const NEMOTRON: Model = Model {
    name: "NVIDIA-Nemotron-3-Nano-4B",
    repo: "models--nvidia--NVIDIA-Nemotron-3-Nano-4B-BF16",
    stop_tokens: &[11, 2], // <|im_end|> </s>
    opens_thinking: "<|im_start|>assistant\n<think>\n",
    thinking_off: "<|im_start|>assistant\n<think></think>",
    after_reasoning: "\n",
    before_calls: "\n",
    after_calls: "\n",
    bare_call: "\n",
};

fn snapshot(repo: &str) -> Option<PathBuf> {
    let home = std::env::var_os("SYDRIX_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".sydrix")))?;
    std::fs::read_dir(home.join("hf-cache").join(repo).join("snapshots"))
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

impl Model {
    fn load(&self) -> Result<Option<ChatModel>, Box<dyn std::error::Error>> {
        let Some(dir) = snapshot(self.repo) else {
            eprintln!("skip: {} snapshot not cached", self.name);
            return Ok(None);
        };
        let format = ChatFormat::from_name("function_xml").ok_or("no function_xml format")?;
        Ok(Some(ChatModel::load(&dir, format)?))
    }

    /// A reply as the template writes it back: `reasoning` closed by `</think>` (thinking on), the
    /// answer and the calls.
    fn reply(&self, thinking: bool, reasoning: &str, content: &str, calls: &[String]) -> String {
        let mut reply = String::new();
        if thinking {
            reply += &format!("{reasoning}\n</think>{}", self.after_reasoning);
        }
        reply += content;
        if !calls.is_empty() {
            if !content.is_empty() {
                reply += self.before_calls;
            } else if !thinking {
                reply += self.bare_call;
            }
            reply += &calls.join("\n");
            reply += self.after_calls;
        }
        reply
    }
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

fn weather(city: &str) -> String {
    format!(
        "<tool_call>\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n</tool_call>"
    )
}

const LS: &str = "<tool_call>\n<function=ls>\n</function>\n</tool_call>";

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

/// Feeds `reply` to the parser in pieces of three characters, as a stream of tokens.
fn parse(
    chat: &ChatModel,
    history: &str,
    options: &RenderOptions,
    reply: &str,
) -> Result<Vec<OutputEvent>, Box<dyn std::error::Error>> {
    let mut parser = chat.start_reply(&json_to_value(history)?, options)?.parser;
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
    Ok(events)
}

struct Trip {
    events: Vec<OutputEvent>,
    /// The prompt, the reply and the end of the turn: what the engine has in its state. The
    /// template writes a newline after the end of the turn, which the model does not generate.
    generated: String,
    /// What the next turn's prompt holds for this turn.
    rendered: String,
    /// The prompt up to where the reply of the model starts: the same on both sides.
    head: String,
}

fn round_trip(
    chat: &ChatModel,
    thinking: bool,
    reply: &str,
) -> Result<Trip, Box<dyn std::error::Error>> {
    let history = format!("[{USER}]");
    let options = options(thinking)?;
    let (prompt, _) = chat.prompt_tokens(&json_to_value(&history)?, &options)?;
    let events = parse(chat, &history, &options, reply)?;
    let full = format!("[{USER}, {}]", assistant_message(&events));
    let rendered = chat.template.render(
        &json_to_value(&full)?,
        &RenderOptions {
            add_generation_prompt: false,
            ..options
        },
    )?;
    let head = prompt
        .rfind("<|im_start|>assistant\n")
        .map_or(0, |at| at + 22);
    Ok(Trip {
        events,
        head: prompt[..head].to_string(),
        generated: format!("{prompt}{reply}<|im_end|>\n"),
        rendered,
    })
}

#[test]
fn the_prompt_tells_the_parser_where_the_reply_starts() -> TestResult {
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        let name = model.name;
        assert_eq!(chat.stop_tokens, model.stop_tokens, "{name}");
        let messages = json_to_value(&format!("[{USER}]"))?;
        let (text, _) = chat.prompt_tokens(&messages, &options(true)?)?;
        assert!(text.ends_with(model.opens_thinking), "{name}: {text:?}");
        assert!(ReplyContext::new(&text, None).reasoning_open, "{name}");
        let (text, _) = chat.prompt_tokens(&messages, &options(false)?)?;
        assert!(text.ends_with(model.thinking_off), "{name}: {text:?}");
        assert!(!ReplyContext::new(&text, None).reasoning_open, "{name}");

        // Reasoning first when the prompt opened it; and the tools type the arguments.
        let reply = model.reply(true, "Weather.", "", &[weather("42")]);
        let reply = reply.replace(
            "</parameter>\n</function>",
            "</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=details>\nFalse\n</parameter>\n</function>",
        );
        let trip = round_trip(&chat, true, &reply)?;
        assert_eq!(
            trip.events[0],
            OutputEvent::Reasoning("Weather.".into()),
            "{name}"
        );
        assert_eq!(
            trip.events[1],
            OutputEvent::ToolCall(sydrix_chat::ToolCall {
                name: "get_weather".into(),
                arguments: r#"{"city":"42","days":3,"details":false}"#.into()
            }),
            "{name}"
        );
        assert_eq!(trip.rendered, trip.generated, "{name}");
    }
    Ok(())
}

/// Replies as the template teaches them: the parts of the reply come back exactly.
#[test]
fn what_the_model_writes_like_the_template_comes_back_unchanged() -> TestResult {
    let every_type = "<tool_call>\n<function=get_weather>\n<parameter=city>\nZürich\n  (中文) <b> </tool_call> <parameter=x>\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=details>\nTrue\n</parameter>\n<parameter=hours>\n[9, 12, 18]\n</parameter>\n<parameter=note>\n42\n</parameter>\n</function>\n</tool_call>".to_string();
    let multiline = "<tool_call>\n<function=get_weather>\n<parameter=note>\n\nfirst line\n\n  last line \n\n</parameter>\n</function>\n</tool_call>".to_string();
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        // (name, thinking, reasoning, content, calls)
        let cases: Vec<(&str, bool, &str, &str, Vec<String>)> = vec![
            (
                "reasoning and answer",
                true,
                "The user wants a capital.\nIt is Paris.",
                "Paris is the capital of France.",
                vec![],
            ),
            (
                "reasoning and answer, Chinese",
                true,
                "用户在问天气。",
                "巴黎今天晴，罗马多云。",
                vec![],
            ),
            (
                "without thinking",
                false,
                "",
                "Paris is the capital of France.\nRome is the capital of Italy.",
                vec![],
            ),
            (
                "reasoning and a call",
                true,
                "I need the weather.",
                "",
                vec![weather("Paris")],
            ),
            (
                "content and two calls",
                true,
                "Both.",
                "Checking both cities.",
                vec![weather("Paris"), weather("Rome")],
            ),
            (
                "a call without thinking",
                false,
                "",
                "",
                vec![weather("Paris")],
            ),
            (
                "content and a call without thinking",
                false,
                "",
                "One moment.",
                vec![weather("Rome")],
            ),
            (
                "two calls without thinking",
                false,
                "",
                "",
                vec![weather("Paris"), LS.to_string()],
            ),
            (
                "arguments of every type",
                true,
                "Details.",
                "",
                vec![every_type.clone()],
            ),
            (
                "a value of several lines",
                true,
                "Notes.",
                "",
                vec![multiline.clone()],
            ),
            (
                "a call without arguments",
                true,
                "List.",
                "",
                vec![LS.to_string()],
            ),
        ];
        for (name, thinking, reasoning, content, calls) in cases {
            let reply = model.reply(thinking, reasoning, content, &calls);
            let trip = round_trip(&chat, thinking, &reply)?;
            assert_eq!(trip.rendered, trip.generated, "{}: {name}", model.name);
        }
    }
    Ok(())
}

/// Replies that the template would not have written: the engine has to prefill from the first
/// difference on. Each is stated here with what the template makes of it, as the whole assistant
/// turn (`instead`, without the end of the turn).
#[test]
fn what_differs_after_the_round_trip() -> TestResult {
    let days = |value: &str| {
        format!(
            "<tool_call>\n<function=get_weather>\n<parameter=days>\n{value}\n</parameter>\n</function>\n</tool_call>"
        )
    };
    let paris = weather("Paris");
    let ls = LS;
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        let name = model.name;
        let (after, before, end, bare) = (
            model.after_reasoning,
            model.before_calls,
            model.after_calls,
            model.bare_call,
        );
        // The turn as the template writes it, thinking on and off. Qwen3.5 writes the block also
        // for an empty reasoning, Nemotron does not.
        let think = |reasoning: &str, rest: &str| {
            if reasoning.is_empty() && name != QWEN.name {
                format!("<think></think>{rest}")
            } else {
                format!("<think>\n{reasoning}\n</think>{after}{rest}")
            }
        };
        let closed = model
            .thinking_off
            .trim_start_matches("<|im_start|>assistant\n");
        let off = |rest: &str| format!("{closed}{rest}");
        // (name, thinking, reply, the turn as the template writes it)
        let mut cases: Vec<(String, bool, String, String)> = vec![
            // Newlines at the start of the reasoning, and at its end, are not reasoning.
            (
                "newlines around the reasoning".into(),
                true,
                format!("\nHm.\n\n</think>{after}Paris."),
                think("Hm.", "Paris."),
            ),
            // The answer ends where its text does.
            (
                "trailing newlines of the answer".into(),
                true,
                format!("Hm.\n</think>{after}Paris.\n\n"),
                think("Hm.", "Paris."),
            ),
            // Whitespace between the blocks of the turn is the template's.
            (
                "a blank line more before the first call".into(),
                true,
                format!("Hm.\n</think>{after}Let me see.\n\n\n{ls}"),
                think("Hm.", &format!("Let me see.{before}{ls}{end}")),
            ),
            (
                "a blank line between two calls".into(),
                true,
                format!("Hm.\n</think>{after}{ls}\n\n{ls}"),
                think("Hm.", &format!("{ls}\n{ls}{end}")),
            ),
            (
                "the newline after the last call".into(),
                false,
                format!("{bare}{paris}{}", if end.is_empty() { "\n" } else { "" }),
                off(&format!("{bare}{paris}{end}")),
            ),
            (
                "no newline between the tags of a call".into(),
                true,
                format!(
                    "Hm.\n</think>{after}<tool_call><function=get_weather><parameter=days>3</parameter></function></tool_call>"
                ),
                think("Hm.", &format!("{}{end}", days("3"))),
            ),
            // Values other than strings are written again by the template.
            (
                "padded number".into(),
                true,
                format!("Hm.\n</think>{after}{}", days(" 3 ")),
                think("Hm.", &format!("{}{end}", days("3"))),
            ),
            (
                "list without spaces".into(),
                true,
                format!(
                    "Hm.\n</think>{after}{}",
                    days("[9,12]").replace("days", "hours")
                ),
                think(
                    "Hm.",
                    &format!("{}{end}", days("[9, 12]").replace("days", "hours")),
                ),
            ),
            (
                "float written as exponent".into(),
                true,
                format!("Hm.\n</think>{after}{}", days("1e2")),
                think("Hm.", &format!("{}{end}", days("100.0"))),
            ),
            (
                "a boolean in lower case".into(),
                true,
                format!(
                    "Hm.\n</think>{after}{}",
                    days("true").replace("days", "details")
                ),
                think(
                    "Hm.",
                    &format!("{}{end}", days("True").replace("days", "details")),
                ),
            ),
            // The message has its text first and its calls after it.
            (
                "text after a call".into(),
                true,
                format!("Hm.\n</think>{after}{paris}\nDone."),
                think("Hm.", &format!("Done.{before}{paris}{end}")),
            ),
            // The tags a call may lack.
            (
                "a call without </function>".into(),
                true,
                format!("Hm.\n</think>{after}{}", ls.replace("</function>\n", "")),
                think("Hm.", &format!("{ls}{end}")),
            ),
            (
                "a call without </tool_call> at the end of the turn".into(),
                true,
                format!("Hm.\n</think>{after}{}", ls.replace("\n</tool_call>", "")),
                think("Hm.", &format!("{ls}{end}")),
            ),
            // A call written in the reasoning is a call after it.
            (
                "a call that ends the reasoning".into(),
                true,
                format!("Let me look.\n{ls}"),
                think("Let me look.", &format!("{ls}{end}")),
            ),
        ];
        if name == QWEN.name {
            cases.extend([
                // Reasoning of nothing but newlines is none, and is written as empty.
                (
                    "reasoning of newlines only".into(),
                    true,
                    "\n\n</think>\n\nParis.".into(),
                    "<think>\n\n</think>\n\nParis.".into(),
                ),
                // The template strips every blank at the start of the answer.
                (
                    "a blank line more before the answer".into(),
                    true,
                    "Hm.\n</think>\n\n\n\nParis.".into(),
                    "<think>\nHm.\n</think>\n\nParis.".into(),
                ),
            ]);
        } else {
            cases.extend([
                // An empty reasoning is written as `<think></think>`, which the prompt does not
                // hold: the difference starts right after `<think>`.
                (
                    "empty reasoning".into(),
                    true,
                    "\n</think>\nHello!".into(),
                    "<think></think>Hello!".into(),
                ),
                // The template keeps the blanks at the start of the answer, the parser drops them.
                (
                    "a blank line more before the answer".into(),
                    true,
                    "Hm.\n</think>\n\nParis.".into(),
                    "<think>\nHm.\n</think>\nParis.".into(),
                ),
                (
                    "a newline before the answer, thinking off".into(),
                    false,
                    "\nParis.".into(),
                    "<think></think>Paris.".into(),
                ),
            ]);
        }
        for (case, thinking, reply, instead) in cases {
            let trip = round_trip(&chat, thinking, &reply)?;
            assert_eq!(
                trip.rendered,
                format!("{}{instead}<|im_end|>\n", trip.head),
                "{name}: {case}"
            );
            assert_ne!(trip.rendered, trip.generated, "{name}: {case}");
        }
    }
    Ok(())
}

/// The longest common prefix of two texts, in bytes.
fn common_prefix(a: &str, b: &str) -> usize {
    a.char_indices()
        .zip(b.chars())
        .find(|((_, x), y)| x != y)
        .map_or(a.len().min(b.len()), |((at, _), _)| at)
}

/// The turns of an agent that calls tools keep what the engine has generated: the reasoning of
/// the turns after the last user message stays in the prompt.
#[test]
fn the_state_is_kept_while_a_tool_is_used() -> TestResult {
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        for thinking in [true, false] {
            let call = weather("Paris");
            let reply = model.reply(thinking, "I need the weather.", "Checking.", &[call]);
            let options = options(thinking)?;
            let history = format!("[{USER}]");
            let (prompt, _) = chat.prompt_tokens(&json_to_value(&history)?, &options)?;
            let events = parse(&chat, &history, &options, &reply)?;
            let next = format!(
                r#"[{USER}, {}, {{"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}}]"#,
                assistant_message(&events)
            );
            let (next, _) = chat.prompt_tokens(&json_to_value(&next)?, &options)?;
            let generated = format!("{prompt}{reply}<|im_end|>\n");
            assert!(
                next.starts_with(&generated),
                "{} (thinking {thinking}): differs at {:?}",
                model.name,
                next[common_prefix(&next, &generated)..]
                    .chars()
                    .take(40)
                    .collect::<String>()
            );
        }
    }
    Ok(())
}

/// The turns before the last user message are written without their reasoning. That is the
/// templates' rule, not the parser's: where the next prompt departs from what was generated.
#[test]
fn a_new_user_turn_drops_the_reasoning_of_the_turns_before() -> TestResult {
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        for thinking in [true, false] {
            let reply = model.reply(thinking, "Capital of France.", "Paris.", &[]);
            let options = options(thinking)?;
            let history = format!("[{USER}]");
            let (prompt, _) = chat.prompt_tokens(&json_to_value(&history)?, &options)?;
            let events = parse(&chat, &history, &options, &reply)?;
            let again = r#"{"role": "user", "content": "And Italy?"}"#;
            let next = format!("[{USER}, {}, {again}]", assistant_message(&events));
            let (next, _) = chat.prompt_tokens(&json_to_value(&next)?, &options)?;
            let generated = format!("{prompt}{reply}<|im_end|>\n");
            let same = &generated[..common_prefix(&next, &generated)];
            let case = format!("{} (thinking {thinking})", model.name);
            if model.name == QWEN.name {
                // The block `<think>…</think>` is gone, empty or not: the whole reply is prefilled.
                assert!(
                    same.ends_with("<|im_start|>assistant\n"),
                    "{case}: {same:?}"
                );
            } else if thinking {
                assert!(same.ends_with("assistant\n<think>"), "{case}: {same:?}");
            } else {
                // `<think></think>` is already in the prompt: everything is kept.
                assert_eq!(same, generated, "{case}");
            }
        }
    }
    Ok(())
}

/// Where the engine keeps the recurrent state for the next user turn (`settled_tokens`): in the
/// part of the prompt that is still the same by then, whether the prompt ends with the user's
/// message or with the result of a tool, and not far from where the two part.
#[test]
fn the_settled_part_of_a_prompt_outlives_the_turn() -> TestResult {
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        for thinking in [true, false] {
            let options = options(thinking)?;
            let call = weather("Paris");
            let reply = model.reply(thinking, "I need the weather.", "Checking.", &[call]);
            let first = format!("[{USER}]");
            let called = assistant_message(&parse(&chat, &first, &options, &reply)?);
            let result = r#"{"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}"#;
            let second = format!("[{USER}, {called}, {result}]");
            let next = format!(
                "[{USER}, {called}, {result}, {}, {}]",
                r#"{"role": "assistant", "content": "It is sunny."}"#,
                r#"{"role": "user", "content": "And Rome?"}"#
            );
            let (_, next) = chat.prompt_tokens(&json_to_value(&next)?, &options)?;
            for history in [first, second] {
                let case = format!("{} (thinking {thinking}): {history}", model.name);
                let messages = json_to_value(&history)?;
                let (_, prompt) = chat.prompt_tokens(&messages, &options)?;
                let settled = chat
                    .settled_tokens(&messages, &options, &prompt)?
                    .ok_or("the template does not tell")?;
                let same = prompt.iter().zip(&next).take_while(|(a, b)| a == b);
                let same = same.count();
                assert!(settled < prompt.len(), "{case}");
                assert!(settled <= same, "{case}: {settled} of {same}");
                let end = chat.tokenizer.decode(&prompt[settled - 1..settled])?;
                assert_eq!(end, "\n", "{case}");
                if model.name == QWEN.name {
                    // `<|im_start|>assistant\n` is all that is read again.
                    assert_eq!(same - settled, 3, "{case}");
                }
            }
        }
        // Nothing to go back to without a user's message.
        let system = json_to_value(r#"[{"role": "assistant", "content": "Hi."}]"#)?;
        assert_eq!(
            chat.settled_tokens(&system, &options(false)?, &[1, 2])?,
            None
        );
    }
    Ok(())
}

/// The arguments of a call without its `</parameter>` reach the client as the model wrote them,
/// and the client sends them back with every later request.
#[test]
fn a_conversation_goes_on_after_a_badly_written_call() -> TestResult {
    for model in [QWEN, NEMOTRON] {
        let Some(chat) = model.load()? else { continue };
        let broken =
            "<tool_call>\n<function=read>\n<parameter=path>\na.txt\n</function>\n</tool_call>";
        let options = options(false)?;
        let events = parse(&chat, &format!("[{USER}]"), &options, broken)?;
        let [OutputEvent::ToolCall(call)] = events.as_slice() else {
            return Err(format!("{}: {events:?}", model.name).into());
        };
        assert_eq!(call.name, "read");
        assert_eq!(call.arguments, "<parameter=path>\na.txt\n</function>");
        let messages = json_to_value(&format!(
            r#"[{{"role": "user", "content": "Read a.txt"}},
                {{"role": "assistant", "content": "", "tool_calls": [{{"id": "1", "type": "function",
                  "function": {{"name": "read", "arguments": {}}}}}]}},
                {{"role": "tool", "tool_call_id": "1", "content": "Error: the arguments are not valid JSON"}}]"#,
            serde_json::Value::from(call.arguments.as_str())
        ))?;
        let options = RenderOptions {
            add_generation_prompt: true,
            ..RenderOptions::default()
        };
        let (text, _) = chat.prompt_tokens(&messages, &options)?;
        assert!(text.contains("<function=read>"), "{}: {text}", model.name);
        assert!(
            text.contains("a.txt\n</function>"),
            "{}: {text}",
            model.name
        );
        assert!(
            text.contains("the arguments are not valid JSON"),
            "{}: {text}",
            model.name
        );
    }
    Ok(())
}

/// What the template refuses it refuses here too (transformers raises the same errors).
#[test]
fn the_template_refuses_what_it_refuses_in_transformers() -> TestResult {
    let Some(chat) = QWEN.load()? else {
        return Ok(());
    };
    let options = options(true)?;
    let render = |messages: &str| -> Result<String, Box<dyn std::error::Error>> {
        Ok(chat.template.render(&json_to_value(messages)?, &options)?)
    };
    let system = r#"{"role": "system", "content": "Be brief."}"#;
    let assistant = r#"{"role": "assistant", "content": "Hi"}"#;
    assert!(render("[]").is_err());
    assert!(render(&format!("[{USER}, {system}]")).is_err());
    assert!(render(&format!("[{assistant}]")).is_err());
    assert!(render(&format!("[{system}, {USER}]")).is_ok());
    Ok(())
}
