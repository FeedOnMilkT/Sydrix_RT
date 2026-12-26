//! Whether a chat template and an output format belong together, found by rendering a canned
//! conversation that holds a tool call, reading the call back out of the rendered reply with the
//! format's own parser, and rendering the conversation again with what was read. Only the public
//! API of `sydrix-chat` is used: the template and the parser are the ones the server runs.

use std::path::Path;

use sydrix_chat::template::json_to_value;
use sydrix_chat::{ChatFormat, ChatTemplate, OutputEvent, RenderOptions, ReplyContext, Tokenizer};

use super::Item;

const TOOLS: &str = r#"[{"type":"function","function":{"name":"read_file",
    "description":"Read a file","parameters":{"type":"object","properties":{
    "path":{"type":"string"},"limit":{"type":"integer"}},"required":["path"]}}}]"#;
const NAME: &str = "read_file";
const ARGUMENTS: &str = r#"{"path":"a.txt","limit":3}"#;
const USER: &str = r#"{"role":"user","content":"Read the first lines of a.txt."}"#;

/// How a round trip ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Same(usize),
    /// Could not be tried: nothing is wrong that this can see.
    Skipped(String),
    Differs(String),
}

fn messages(arguments: Option<&str>) -> String {
    match arguments {
        None => format!("[{USER}]"),
        Some(arguments) => format!(
            r#"[{USER},{{"role":"assistant","content":"","tool_calls":[{{"id":"call_1",
            "type":"function","function":{{"name":"{NAME}","arguments":{arguments}}}}}]}}]"#
        ),
    }
}

fn options(add_generation_prompt: bool) -> Result<RenderOptions, String> {
    Ok(RenderOptions {
        tools: Some(json_to_value(TOOLS).map_err(|e| e.to_string())?),
        add_generation_prompt,
        extra: Vec::new(),
    })
}

fn render(template: &ChatTemplate, arguments: Option<&str>, reply: bool) -> Result<String, String> {
    let messages = json_to_value(&messages(arguments)).map_err(|e| e.to_string())?;
    template
        .render(&messages, &options(reply)?)
        .map_err(|e| e.to_string())
}

/// Bytes that two texts start with in common.
fn common_prefix(a: &str, b: &str) -> usize {
    a.char_indices()
        .zip(b.chars())
        .take_while(|((_, x), y)| x == y)
        .last()
        .map_or(0, |((i, c), _)| i + c.len_utf8())
}

fn preview(text: &str) -> String {
    let short: String = text.chars().take(160).collect();
    if short.len() < text.len() {
        format!("{short}...")
    } else {
        short
    }
}

/// The tool calls that `format` reads from the assistant's part of `full`, which starts where
/// `prompt` and `full` part ways (the prompt may open a thinking block that the history of the
/// turn closes).
fn read_calls(
    format: &ChatFormat,
    prompt: &str,
    full: &str,
) -> Result<(Vec<sydrix_chat::ToolCall>, String), String> {
    let start = common_prefix(prompt, full);
    let mut reply = &full[start..];
    if let Some(end) = format
        .stop_strings
        .iter()
        .filter_map(|stop| reply.find(stop))
        .min()
    {
        reply = &reply[..end];
    }
    if reply.trim().is_empty() {
        return Err("the template writes no assistant turn after the user's".into());
    }
    let tools = options(false)?.tools;
    let mut parser = (format.parser)(&ReplyContext::new(&full[..start], tools.as_ref()));
    let mut events = parser.push(reply);
    for event in parser.finish() {
        sydrix_chat::push_merged(&mut events, event);
    }
    let calls = events
        .into_iter()
        .filter_map(|e| match e {
            OutputEvent::ToolCall(call) => Some(call),
            _ => None,
        })
        .collect();
    Ok((calls, preview(reply)))
}

/// Renders the conversation with a tool call, parses the call out of the assistant's part of it
/// as `format` would parse a reply, and renders again with what was parsed: the call must be the
/// one that was written, and writing it again must give a text that is read back the same way
/// (the parser may order the keys of the arguments differently than the canned call does).
pub fn round_trip(template: &ChatTemplate, format: &ChatFormat) -> Outcome {
    let (prompt, full) = match (
        render(template, None, true),
        render(template, Some(ARGUMENTS), false),
    ) {
        (Ok(prompt), Ok(full)) => (prompt, full),
        (Err(e), _) | (_, Err(e)) => {
            return Outcome::Differs(format!("the template cannot render the conversation: {e}"));
        }
    };
    let (calls, reply) = match read_calls(format, &prompt, &full) {
        Ok(read) => read,
        Err(why) => return Outcome::Skipped(why),
    };
    let wanted: Option<serde_json::Value> = serde_json::from_str(ARGUMENTS).ok();
    let [call] = calls.as_slice() else {
        return Outcome::Differs(format!(
            "the {} parser found {} tool calls (not 1) in the reply that the template writes: \
             {reply}",
            format.name,
            calls.len(),
        ));
    };
    let got: Option<serde_json::Value> = serde_json::from_str(&call.arguments).ok();
    if call.name != NAME || got != wanted {
        return Outcome::Differs(format!(
            "the {} parser read {}({}) from {reply}; the call was {NAME}({ARGUMENTS})",
            format.name, call.name, call.arguments,
        ));
    }
    let again = match render(template, Some(&call.arguments), false) {
        Ok(again) => again,
        Err(e) => {
            return Outcome::Differs(format!("the template cannot render the parsed call: {e}"));
        }
    };
    match read_calls(format, &prompt, &again) {
        Ok((calls, _)) if calls.len() == 1 && calls[0].arguments == call.arguments => {
            Outcome::Same(again.len())
        }
        _ => Outcome::Differs(format!(
            "the call that was parsed, written by the template and parsed again, is another \
             call: {}",
            preview(&again[common_prefix(&full, &again)..])
        )),
    }
}

/// The formats whose turn-end token (the first of their stop tokens) the template writes after
/// an assistant message.
pub fn formats_of(template: &ChatTemplate) -> Vec<&'static ChatFormat> {
    let Ok(messages) =
        json_to_value(r#"[{"role":"user","content":"hi"},{"role":"assistant","content":"hello"}]"#)
    else {
        return Vec::new();
    };
    let Ok(text) = template.render(&messages, &RenderOptions::default()) else {
        return Vec::new();
    };
    ChatFormat::ALL
        .iter()
        .filter(|f| {
            f.stop_strings
                .first()
                .is_some_and(|stop| text.contains(stop))
        })
        .collect()
}

/// Whether the template writes the tools it is given into the prompt.
pub fn shows_tools(template: &ChatTemplate) -> bool {
    let with = render(template, None, true);
    let Ok(messages) = json_to_value(&messages(None)) else {
        return false;
    };
    let without = template.render(
        &messages,
        &RenderOptions {
            add_generation_prompt: true,
            ..RenderOptions::default()
        },
    );
    matches!((with, without), (Ok(a), Ok(b)) if a != b)
}

/// Whether the template's tool calls are read back by one of `formats`: the template must write
/// tools at all, and some format's parser must give the call back.
pub fn tool_format_item(template: &ChatTemplate, formats: &[&ChatFormat]) -> Item {
    if !shows_tools(template) {
        return Item::todo(
            "tool format",
            "the template writes no tool section: tools in a request would be ignored",
            &["not needed for plain chat; a model for agents needs a template that takes `tools`"],
        );
    }
    let results: Vec<(&str, Outcome)> = formats
        .iter()
        .map(|f| (f.name, round_trip(template, f)))
        .collect();
    if let Some((name, Outcome::Same(bytes))) =
        results.iter().find(|(_, o)| matches!(o, Outcome::Same(_)))
    {
        return Item::ok(
            "tool format",
            format!(
                "chat format {name}: a tool call rendered, parsed and rendered again gives the \
                 same {bytes} bytes"
            ),
        );
    }
    let text = results
        .iter()
        .map(|(name, outcome)| match outcome {
            Outcome::Skipped(why) => format!("{name}: not tried, {why}"),
            Outcome::Differs(why) => format!("{name}: {why}"),
            Outcome::Same(_) => String::new(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    if results
        .iter()
        .all(|(_, o)| matches!(o, Outcome::Skipped(_)))
    {
        return Item::todo("tool format", text, &[]);
    }
    Item::fail(
        "tool format",
        text,
        &[
            "the template writes tool calls in a way that no output parser reads back: add or \
             change the parser in crates/sydrix-chat/src/formats/ (extending.md section 2.1, \
             step 6)",
        ],
    )
}

/// The format's stop tokens that the tokenizer in `dir` knows (the server needs at least one).
pub fn stop_tokens_item(dir: &Path, format: &ChatFormat) -> Item {
    let tokenizer = match Tokenizer::from_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            return Item::fail(
                "stop tokens",
                format!("no tokenizer to look them up in: {e}"),
                &["tokenizer.json must be next to the model (`convert` copies it from its repo)"],
            );
        }
    };
    let (known, unknown): (Vec<_>, Vec<_>) = format
        .stop_strings
        .iter()
        .partition(|s| tokenizer.token_id(s).is_some());
    let ids = |list: &[&&str]| {
        list.iter()
            .map(|s| format!("{s} = {}", tokenizer.token_id(s).unwrap_or_default()))
            .collect::<Vec<_>>()
            .join(", ")
    };
    if known.is_empty() {
        return Item::fail(
            "stop tokens",
            format!(
                "none of the {} stop tokens {:?} is in the vocabulary",
                format.name, unknown
            ),
            &[
                "the chat format's stop_strings must name this model's turn-end token \
               (crates/sydrix-chat/src/formats/<family>.rs)",
            ],
        );
    }
    let mut text = ids(&known);
    if !unknown.is_empty() {
        text += &format!("; not in the vocabulary, so not used: {unknown:?}");
    }
    Item::ok("stop tokens", text)
}

#[cfg(test)]
/// ChatML with Qwen3's way of writing tool calls.
pub const CHATML: &str = r#"
{%- if tools %}<|im_start|>system
# Tools
{% for tool in tools %}{{ tool | tojson }}
{% endfor %}<|im_end|>
{% endif -%}
{%- for m in messages %}<|im_start|>{{ m.role }}
{{ m.content }}
{%- for call in m.tool_calls or [] %}
<tool_call>
{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}
</tool_call>
{%- endfor %}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn template(source: &str) -> anyhow::Result<ChatTemplate> {
        Ok(ChatTemplate::new(
            source.to_string(),
            String::new(),
            String::new(),
        )?)
    }

    fn format(name: &str) -> anyhow::Result<&'static ChatFormat> {
        ChatFormat::from_name(name).ok_or_else(|| anyhow::anyhow!("no format {name}"))
    }

    #[test]
    fn a_template_and_parser_that_agree_round_trip() -> anyhow::Result<()> {
        let t = template(CHATML)?;
        assert!(shows_tools(&t));
        // Formats that end a turn with the same token are all candidates.
        let names: Vec<&str> = formats_of(&t).iter().map(|f| f.name).collect();
        assert_eq!(names, ["qwen3", "function_xml"]);
        let outcome = round_trip(&t, format("qwen3")?);
        assert!(matches!(outcome, Outcome::Same(_)), "{outcome:?}");
        Ok(())
    }

    #[test]
    fn a_parser_for_another_tool_format_is_found_out() -> anyhow::Result<()> {
        // The same template, read by the parser of a family that ends turns differently.
        let outcome = round_trip(&template(CHATML)?, format("ling")?);
        assert!(
            matches!(&outcome, Outcome::Differs(why) if why.contains("ling")),
            "{outcome:?}"
        );
        Ok(())
    }

    #[test]
    fn a_template_that_leaves_the_tools_out_is_seen() -> anyhow::Result<()> {
        let plain = template(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n\
             {% endfor %}",
        )?;
        assert!(!shows_tools(&plain));
        Ok(())
    }
}
