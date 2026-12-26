//! Ling 3.0 (Bailing V3) output: reasoning, answer text and any number of tool calls
//!
//! ```text
//! <tool_call>{name}
//! <arg_key>{key}</arg_key>
//! <arg_value>{value}</arg_value><arg_key>…</arg_key>
//! <arg_value>…</arg_value>
//! </tool_call>
//! ```
//!
//! The template writes `<think>` as part of the prompt when thinking is on, so then the reply
//! starts inside the reasoning and ends it with `</think>`; without thinking the prompt holds
//! `<think></think>` and the reply starts with the answer. What the model puts between the tags of
//! a call varies (newlines after the name, between pairs), and none of it is data. A value is
//! everything between its own tags, whatever that looks like, and is not trimmed; how it is typed
//! is decided by the tool's schema ([`ToolSchemas`]).
//!
//! Whitespace between blocks and at the edges of reasoning and content is not content, but where
//! the template keeps it the parser does too, so that the reply can be written back as the same
//! text: it strips `\n` at both ends of the reasoning and at the start of the answer, and only
//! after reasoning (without any, the answer is written as it is).
//!
//! The rest (calls in reasoning, calls that were cut off, malformed calls) is in calls.rs.

use sydrix_guide::{Grammar, Id};

use super::calls::{
    CALL_CLOSE, CALL_OPEN, CallBody, CallParser, Layout, Pairs, SoFar, arguments_grammar, object,
    valid_name,
};
use super::{CallSyntax, ChatFormat, ToolCall, ToolSchemas};

pub const FORMAT: ChatFormat = ChatFormat {
    name: "ling",
    stop_strings: &["<|role_end|>", "<|endoftext|>"],
    parser: |ctx| Box::new(CallParser::<Call>::new(ctx, LAYOUT)),
    calls: CallSyntax {
        open: CALL_OPEN,
        close: CALL_CLOSE,
        grammar: call_grammar,
    },
};

/// Without reasoning the answer is written as it is, leading newlines included.
const LAYOUT: Layout = Layout {
    trim_bare_answer: false,
};

const KEY_OPEN: &str = "<arg_key>";
const KEY_CLOSE: &str = "</arg_key>";
const VALUE_OPEN: &str = "<arg_value>";
const VALUE_CLOSE: &str = "</arg_value>";

const PAIRS: Pairs = Pairs {
    key_open: KEY_OPEN,
    key_close: KEY_CLOSE,
    value_open: Some(VALUE_OPEN),
    value_close: VALUE_CLOSE,
    frame: "",
    python: false,
};

/// Where a call stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// The name, or between two pairs.
    Head,
    Key,
    /// Between `</arg_key>` and `<arg_value>`.
    AfterKey,
    Value,
}

/// A call being read.
struct Call {
    /// Opened inside the reasoning.
    in_reasoning: bool,
    part: Part,
    /// Everything after `<tool_call>` so far, but for the tag that closes it.
    raw: String,
    /// The text of the current part.
    text: String,
    name: Option<String>,
    key: String,
    args: Vec<(String, String)>,
    /// Text where there should be none, a key without a value …
    broken: bool,
}

impl CallBody for Call {
    fn new(in_reasoning: bool) -> Self {
        Self {
            in_reasoning,
            part: Part::Head,
            raw: String::new(),
            text: String::new(),
            name: None,
            key: String::new(),
            args: Vec::new(),
            broken: false,
        }
    }

    fn in_reasoning(&self) -> bool {
        self.in_reasoning
    }

    /// The tags that matter in the current part. Nothing but `</arg_value>` ends a value, so a
    /// value may hold the other tags.
    fn tags(&self) -> Vec<&'static str> {
        match self.part {
            Part::Head => vec![KEY_OPEN, CALL_CLOSE],
            Part::Key => vec![KEY_CLOSE, CALL_CLOSE],
            Part::AfterKey => vec![VALUE_OPEN, CALL_CLOSE],
            Part::Value => vec![VALUE_CLOSE],
        }
    }

    fn add(&mut self, text: &str) {
        self.raw.push_str(text);
        self.text.push_str(text);
    }

    fn tag(&mut self, tag: &'static str) -> bool {
        let text = std::mem::take(&mut self.text);
        if tag != CALL_CLOSE {
            self.raw.push_str(tag);
        }
        match (self.part, tag) {
            (Part::Head, KEY_OPEN | CALL_CLOSE) => {
                match &self.name {
                    None => self.name = Some(text.trim().to_string()),
                    Some(_) => self.broken |= !text.trim().is_empty(),
                }
                self.part = Part::Key;
                tag == CALL_CLOSE
            }
            (Part::Key, KEY_CLOSE) => {
                self.key = text.trim().to_string();
                self.part = Part::AfterKey;
                false
            }
            (Part::AfterKey, VALUE_OPEN) => {
                self.broken |= !text.trim().is_empty();
                self.part = Part::Value;
                false
            }
            (Part::Value, VALUE_CLOSE) => {
                let key = std::mem::take(&mut self.key);
                // Of a key that comes twice, JSON readers take the last value.
                self.args.push((key, text));
                self.part = Part::Head;
                false
            }
            // A call closed where a key or a value was due.
            _ => {
                self.broken = true;
                true
            }
        }
    }

    /// A value whose `</arg_value>` is missing, followed by the end of the call, is a closed (and
    /// malformed) call. Anything else is cut off.
    fn closed_at_end(&mut self) -> bool {
        if self.part != Part::Value {
            return false;
        }
        let Some(cut) = self.raw.trim_end().strip_suffix(CALL_CLOSE).map(str::len) else {
            return false;
        };
        self.raw.truncate(cut);
        self.broken = true;
        true
    }

    fn raw(&self) -> &str {
        &self.raw
    }

    fn done(mut self, tools: &ToolSchemas) -> Option<ToolCall> {
        let name = self.name.take().filter(|n| valid_name(n))?;
        let arguments = if self.broken {
            let raw = self.raw.trim_start();
            raw.strip_prefix(name.as_str())
                .unwrap_or(raw)
                .trim()
                .to_string()
        } else {
            object::<Self>(tools, &name, &self.args)
        };
        Some(ToolCall { name, arguments })
    }

    fn so_far(&self) -> Option<SoFar<'_>> {
        let name = (self.name.as_deref()).filter(|n| !self.broken && valid_name(n))?;
        let value = || (self.key.as_str(), self.text.as_str());
        Some(SoFar {
            name,
            args: &self.args,
            open: (self.part == Part::Value).then(value),
        })
    }

    fn typed(tools: &ToolSchemas, name: &str, key: &str, value: &str) -> String {
        tools.argument(name, key, value)
    }
}

fn call_grammar(g: &mut Grammar, tools: &ToolSchemas) -> Id {
    let (space, close) = (g.space(), g.literal(CALL_CLOSE));
    let calls: Vec<Id> = tools
        .iter()
        .map(|(name, parameters)| {
            let name = g.literal(name);
            let arguments = arguments_grammar(g, parameters, &PAIRS, close);
            g.seq(&[name, space, arguments])
        })
        .collect();
    let call = g.choice(&calls);
    g.seq(&[space, call])
}

#[cfg(test)]
mod tests {
    use super::super::push_merged;
    use super::super::{OutputEvent, OutputParser, ReplyContext};
    use super::*;
    use crate::template::json_to_value;

    fn context(reasoning_open: bool) -> ReplyContext {
        let tools = json_to_value(
            r#"[{"type": "function", "function": {"name": "set", "parameters": {"type": "object",
                  "properties": {"text": {"type": "string"}, "n": {"type": "integer"},
                                 "on": {"type": "boolean"}, "list": {"type": "array"}}}}}]"#,
        );
        ReplyContext {
            reasoning_open,
            tools: tools
                .map(|t| ToolSchemas::from_value(&t))
                .unwrap_or_default(),
        }
    }

    fn run_in(ctx: &ReplyContext, pieces: &[&str]) -> Vec<OutputEvent> {
        let mut p = CallParser::<Call>::new(ctx, LAYOUT);
        let mut out = Vec::new();
        for piece in pieces {
            for ev in p.push(piece) {
                push_merged(&mut out, ev);
            }
        }
        for ev in p.finish() {
            push_merged(&mut out, ev);
        }
        out
    }

    /// The text fed whole, a char at a time, and in two halves at every boundary.
    fn every_split(ctx: &ReplyContext, text: &str) -> Vec<Vec<OutputEvent>> {
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let mut all = vec![run_in(ctx, &[text]), run_in(ctx, &refs)];
        for (i, _) in text.char_indices().skip(1) {
            all.push(run_in(ctx, &[&text[..i], &text[i..]]));
        }
        all
    }

    fn call(name: &str, arguments: &str) -> OutputEvent {
        OutputEvent::ToolCall(ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        })
    }

    fn reasoning(text: &str) -> OutputEvent {
        OutputEvent::Reasoning(text.into())
    }

    fn content(text: &str) -> OutputEvent {
        OutputEvent::Content(text.into())
    }

    #[test]
    fn reasoning_then_answer() {
        let ctx = context(true);
        for got in every_split(&ctx, "Let me think.\nOK.</think>Paris is the capital.") {
            assert_eq!(
                got,
                [
                    reasoning("Let me think.\nOK."),
                    content("Paris is the capital.")
                ]
            );
        }
        // Newlines the template would strip anyway.
        for got in every_split(&ctx, "\nHm.\n</think>\n\nParis.\n") {
            assert_eq!(got, [reasoning("Hm."), content("Paris.")]);
        }
        // Only reasoning, e.g. cut off by the token limit.
        for got in every_split(&ctx, "Still thinking") {
            assert_eq!(got, [reasoning("Still thinking")]);
        }
    }

    #[test]
    fn without_thinking_the_answer_is_written_as_it_is() {
        let ctx = context(false);
        for got in every_split(&ctx, "\n你好，\n世界") {
            assert_eq!(got, [content("\n你好，\n世界")]);
        }
        // No reasoning in the block: the template does not strip the answer either.
        for got in every_split(&context(true), "</think>\n\nAnswer") {
            assert_eq!(got, [content("\n\nAnswer")]);
        }
        for got in every_split(&ctx, "  \n") {
            assert_eq!(got, []);
        }
    }

    #[test]
    fn calls_are_typed_by_the_schema_and_keep_their_order() {
        let ctx = context(false);
        let text = "Setting.\n<tool_call>set\n<arg_key>text</arg_key>\n<arg_value>42</arg_value><arg_key>n</arg_key>\n<arg_value>42</arg_value><arg_key>on</arg_key>\n<arg_value>true</arg_value><arg_key>list</arg_key>\n<arg_value>[1, \"a\"]</arg_value><arg_key>other</arg_key>\n<arg_value>x</arg_value>\n</tool_call>";
        for got in every_split(&ctx, text) {
            assert_eq!(
                got,
                [
                    content("Setting."),
                    call(
                        "set",
                        r#"{"text":"42","n":42,"on":true,"list":[1, "a"],"other":"x"}"#
                    ),
                ]
            );
        }
    }

    #[test]
    fn what_the_model_puts_between_the_tags_is_not_data() {
        let ctx = context(false);
        let want = [call("set", r#"{"text":"a","n":1}"#)];
        for text in [
            "<tool_call>set<arg_key>text</arg_key><arg_value>a</arg_value><arg_key>n</arg_key><arg_value>1</arg_value></tool_call>",
            "<tool_call>set\n<arg_key>text</arg_key>\n<arg_value>a</arg_value>\n<arg_key>n</arg_key>\n<arg_value>1</arg_value>\n</tool_call>",
            "<tool_call>\n set \n\n<arg_key> text </arg_key> <arg_value>a</arg_value> \n <arg_key>n</arg_key>\n\n<arg_value> 1 </arg_value>\n\n</tool_call>\n",
        ] {
            // Only a string value keeps its blanks: a number is read as JSON.
            assert_eq!(run_in(&ctx, &[text]), want, "{text}");
        }
        for got in every_split(&ctx, "<tool_call>ls\n\n</tool_call>") {
            assert_eq!(got, [call("ls", "{}")]);
        }
    }

    #[test]
    fn a_value_ends_at_its_own_tag_and_is_not_trimmed() {
        let ctx = context(false);
        let value = "  a < b </tool_call> <arg_key>x</arg_key> <think> 中文\n\n\ttab \n";
        let text = format!(
            "<tool_call>set\n<arg_key>text</arg_key>\n<arg_value>{value}</arg_value>\n</tool_call>"
        );
        let arguments = format!(r#"{{"text":{}}}"#, serde_json::Value::from(value));
        for got in every_split(&ctx, &text) {
            assert_eq!(got, [call("set", &arguments)]);
        }
        // An empty value.
        let text = "<tool_call>set\n<arg_key>text</arg_key>\n<arg_value></arg_value>\n</tool_call>";
        assert_eq!(run_in(&ctx, &[text]), [call("set", r#"{"text":""}"#)]);
    }

    #[test]
    fn answer_and_several_calls() {
        let ctx = context(true);
        let text = "Need two.</think>First.\n<tool_call>ls\n<arg_key>p</arg_key>\n<arg_value>a</arg_value>\n</tool_call>\n<tool_call>ls\n<arg_key>p</arg_key>\n<arg_value>b</arg_value>\n</tool_call>";
        for got in every_split(&ctx, text) {
            assert_eq!(
                got,
                [
                    reasoning("Need two."),
                    content("First."),
                    call("ls", r#"{"p":"a"}"#),
                    call("ls", r#"{"p":"b"}"#),
                ]
            );
        }
        // Straight after the reasoning.
        let text = "Go.</think><tool_call>ls\n\n</tool_call>";
        for got in every_split(&ctx, text) {
            assert_eq!(got, [reasoning("Go."), call("ls", "{}")]);
        }
    }

    #[test]
    fn a_call_that_ends_the_turn_inside_the_reasoning_is_meant() {
        let ctx = context(true);
        let one = "<tool_call>ls\n<arg_key>p</arg_key>\n<arg_value>a</arg_value>\n</tool_call>";
        for got in every_split(&ctx, &format!("Let me look.\n{one}\n")) {
            assert_eq!(got, [reasoning("Let me look."), call("ls", r#"{"p":"a"}"#)]);
        }
        for got in every_split(&ctx, &format!("Both.{one}\n{one}")) {
            let ls = || call("ls", r#"{"p":"a"}"#);
            assert_eq!(got, [reasoning("Both."), ls(), ls()]);
        }
        // Only considered, then more reasoning or an answer.
        for got in every_split(&ctx, &format!("Maybe {one}? Yes.</think>Done.")) {
            assert_eq!(
                got,
                [reasoning(&format!("Maybe {one}? Yes.")), content("Done.")]
            );
        }
        for got in every_split(&ctx, &format!("Maybe {one}</think>")) {
            assert_eq!(got, [reasoning(&format!("Maybe {one}"))]);
        }
        for got in every_split(
            &ctx,
            &format!("Maybe {one}\n</think>\n<tool_call>ls\n\n</tool_call>"),
        ) {
            assert_eq!(got, [reasoning(&format!("Maybe {one}")), call("ls", "{}")]);
        }
        // The tag only mentioned, a call cut off by the token limit, a malformed one.
        for rest in [
            "<tool_call> is the tag.</think>Done.",
            "<tool_call>rm\n<arg_key>p</arg_key>\n<arg_value>/tm",
            "<tool_call>rm\n<arg_key>p</arg_key>\n<arg_value>/tmp</arg_value>",
            "<tool_call>rm\n<arg_key>p</arg_key>\n<arg_val",
            "<tool_call>I will call it",
        ] {
            for got in every_split(&ctx, &format!("Hm. {rest}")) {
                assert!(
                    !got.iter().any(|e| matches!(e, OutputEvent::ToolCall(_))),
                    "{rest}"
                );
                let thought = rest.split("</think>").next().unwrap_or(rest);
                assert_eq!(got[0], reasoning(&format!("Hm. {thought}")), "{rest}");
            }
        }
    }

    #[test]
    fn a_string_goes_out_while_it_is_written() {
        let start = "<tool_call>set\n<arg_key>n</arg_key>\n<arg_value>1</arg_value>\n<arg_key>text</arg_key>\n<arg_value>";
        for (text, arguments) in [
            // Cut off in the value, closed, and with the end of the value missing.
            ("rm -r b\n", r#"{"n":1,"text":"rm -r b\n"#),
            ("a\n</arg_value></tool_call>", r#"{"n":1,"text":"a\n"}"#),
            ("a</tool_call>", r#"{"n":1,"text":"a</tool_call>"#),
        ] {
            for got in every_split(&context(false), &format!("x{start}{text}")) {
                assert_eq!(got, [content("x"), call("set", arguments)], "{text:?}");
            }
        }
        let mut p = CallParser::<Call>::new(&context(false), LAYOUT);
        assert_eq!(p.push(start), []);
        assert_eq!(p.push("a"), [call("set", r#"{"n":1,"text":"a"#)]);
        assert_eq!(p.push("\"b</arg"), [OutputEvent::Arguments("\\\"b".into())]);
    }

    #[test]
    fn a_call_cut_off_in_the_answer_stays_visible() {
        let ctx = context(false);
        for text in [
            "x<tool_call>set\n<arg_key>n</arg_key>\n<arg_value>1",
            "x<tool_call>set\n<arg_key>n</arg_key>\n<arg_value>1</arg_value>",
            "x<tool_call>set\n<arg_key>text</arg_key>\n<arg_value>",
            "x<tool_call>set\n<arg_key>te",
            "x<tool_call>set",
        ] {
            assert_eq!(run_in(&ctx, &[text]), [content(text)], "{text}");
        }
        // Not a call at all.
        let text = "a <tool_call>is the tag</tool_call> b";
        assert_eq!(run_in(&ctx, &[text]), [content(text)]);
        let text = "a <tool_call></tool_call> b";
        assert_eq!(run_in(&ctx, &[text]), [content(text)]);
        assert_eq!(run_in(&ctx, &["1 <", " 2"]), [content("1 < 2")]);
        assert_eq!(run_in(&ctx, &["a <"]), [content("a <")]);
    }

    #[test]
    fn closed_calls_that_are_malformed_reach_the_client() {
        let ctx = context(false);
        let broken = |rest: &str| format!("<tool_call>set{rest}</tool_call>");
        for (rest, arguments) in [
            // A key without its value.
            ("\n<arg_key>n</arg_key>\n", "<arg_key>n</arg_key>"),
            // Text between the pairs.
            (
                "\n<arg_key>n</arg_key>\n<arg_value>1</arg_value>oops<arg_key>on</arg_key>\n<arg_value>true</arg_value>\n",
                "<arg_key>n</arg_key>\n<arg_value>1</arg_value>oops<arg_key>on</arg_key>\n<arg_value>true</arg_value>",
            ),
            // The end of a value is missing.
            (
                "\n<arg_key>n</arg_key>\n<arg_value>1\n",
                "<arg_key>n</arg_key>\n<arg_value>1",
            ),
        ] {
            for got in every_split(&ctx, &broken(rest)) {
                assert_eq!(got, [call("set", arguments)], "{rest:?}");
            }
        }
        // The same inside reasoning that the turn ends in.
        let got = run_in(
            &context(true),
            &["Hm.", &broken("\n<arg_key>n</arg_key>\n")],
        );
        assert_eq!(got, [reasoning("Hm."), call("set", "<arg_key>n</arg_key>")]);
    }

    #[test]
    fn the_prompt_decides_where_the_reply_starts() {
        let open = ReplyContext::new("<role>ASSISTANT</role>\n<think>", None);
        assert!(open.reasoning_open);
        assert!(ReplyContext::new("x<think>\n", None).reasoning_open);
        for prompt in [
            "<role>ASSISTANT</role>\n<think></think>",
            "<role>HUMAN</role>use <think> tags<|role_end|><role>ASSISTANT</role>",
            "",
        ] {
            assert!(!ReplyContext::new(prompt, None).reasoning_open, "{prompt}");
        }
    }
}
