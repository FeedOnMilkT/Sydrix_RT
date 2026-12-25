//! Output of models whose template writes tool calls as XML with the function and its parameters
//! in tags (the Qwen3-Coder style):
//!
//! ```text
//! <tool_call>
//! <function={name}>
//! <parameter={key}>
//! {value}
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! A reply is reasoning, answer text and any number of such calls. The templates differ in the
//! whitespace around the blocks (`</think>\n\n` or `</think>\n` before the answer, a blank line or
//! a newline before the first call, a newline after the last one) and in how they close the
//! reasoning when thinking is off (`<think>\n\n</think>\n\n` or `<think></think>`), but all of
//! that is whitespace that the parser drops or text that the prompt already holds, so they need
//! no data of their own: both open `<think>` in the prompt when thinking is on (the reply then
//! starts in the reasoning) and close it there when it is off. What each template makes of a reply
//! when it writes it back is tested in `crates/sydrix-chat/tests/function_xml_templates.rs`.
//!
//! What the model puts around the tags of a call varies, and none of it is data but the value: it
//! is everything between its own tags with the one newline that the template writes after
//! `<parameter=key>` and the one before `</parameter>` taken off, so a value may hold anything,
//! tags and blank lines included. (A value that lacks its `</parameter>` therefore runs on to the
//! next one, or to the end of the turn.) Templates write a scalar with Python's `str`, so how a
//! value is typed is decided by the tool's schema, which also reads `True` and `None`
//! ([`ToolSchemas::argument_from_python`]).
//!
//! Whitespace between blocks and at the start of reasoning and answer is not content. (One
//! template trims the answer as the parser does; the other keeps blanks at its start, so a reply
//! that begins its answer with more than the template's own newline comes back different.)
//!
//! Small models now and then take a parameter's name for the tag: `<command>` … `</command>`. That
//! is read as the parameter if the tool has one of that name and nothing else is left over; the
//! client would get a call that it cannot run, and the model would copy it from the history. A call
//! without `</function>` is read as if it had the tag; a call that ends the turn after
//! `</function>`, without `</tool_call>`, is a call. The rest (calls in reasoning, calls that were
//! cut off, malformed calls) is in calls.rs.

use sydrix_guide::{Grammar, Id};

use super::calls::{
    CALL_CLOSE, CALL_OPEN, CallBody, CallParser, Layout, Pairs, arguments_grammar, valid_name,
};
use super::{CallSyntax, ChatFormat, ToolCall, ToolSchemas};

pub const FORMAT: ChatFormat = ChatFormat {
    name: "function_xml",
    // `</s>` is the end of sequence of some vocabularies; a vocabulary without a token drops it.
    stop_strings: &["<|im_end|>", "<|endoftext|>", "</s>"],
    parser: |ctx| Box::new(CallParser::<Call>::new(ctx, LAYOUT)),
    calls: CallSyntax {
        open: CALL_OPEN,
        close: CALL_CLOSE,
        grammar: call_grammar,
    },
};

/// The templates trim the answer, with or without reasoning before it.
const LAYOUT: Layout = Layout {
    trim_bare_answer: true,
};

const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAM_OPEN: &str = "<parameter=";
const PARAM_CLOSE: &str = "</parameter>";
/// Ends the name in `<function=name>` and `<parameter=key>`.
const NAME_END: &str = ">";

const PAIRS: Pairs = Pairs {
    key_open: PARAM_OPEN,
    key_close: NAME_END,
    value_open: None,
    value_close: PARAM_CLOSE,
    frame: "\n",
    python: true,
};

/// Where a call stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    /// After `<tool_call>`, before `<function=`.
    Head,
    /// The name of the function.
    Name,
    /// In the function, between two parameters.
    Body,
    /// The key of a parameter.
    Key,
    /// The value of a parameter.
    Value,
    /// After `</function>`.
    Tail,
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
    /// Text between the parameters, where there should be none.
    loose: Vec<String>,
    /// Text elsewhere where there should be none, a key without a value …
    broken: bool,
}

/// A value without the newline after its opening tag and the one before its closing tag.
fn unframed(text: &str) -> &str {
    let text = text.strip_prefix('\n').unwrap_or(text);
    text.strip_suffix('\n').unwrap_or(text)
}

/// The parameters in `text` if it is nothing but values between tags of their own names, which
/// `known` has to know.
fn by_name(text: &str, known: impl Fn(&str) -> bool) -> Option<Vec<(String, String)>> {
    let mut args = Vec::new();
    let mut rest = text.trim_start();
    while !rest.is_empty() {
        let (key, after) = rest.strip_prefix('<')?.split_once('>')?;
        let (value, after) = after.split_once(&format!("</{key}>"))?;
        args.push((
            known(key).then(|| key.to_string())?,
            unframed(value).to_string(),
        ));
        rest = after.trim_start();
    }
    Some(args)
}

impl Call {
    /// The last value of a parameter counts.
    fn set(&mut self, key: String, value: String) {
        match self.args.iter_mut().find(|(k, _)| *k == key) {
            Some(arg) => arg.1 = value,
            None => self.args.push((key, value)),
        }
    }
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
            loose: Vec::new(),
            broken: false,
        }
    }

    fn in_reasoning(&self) -> bool {
        self.in_reasoning
    }

    /// The tags that matter in the current part. Nothing but `</parameter>` ends a value, so a
    /// value may hold the other tags.
    fn tags(&self) -> Vec<&'static str> {
        match self.part {
            Part::Head => vec![FUNCTION_OPEN, CALL_CLOSE],
            Part::Name | Part::Key => vec![NAME_END, CALL_CLOSE],
            Part::Body => vec![PARAM_OPEN, FUNCTION_CLOSE, CALL_CLOSE],
            Part::Value => vec![PARAM_CLOSE],
            Part::Tail => vec![CALL_CLOSE],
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
        let blank = text.trim().is_empty();
        if self.part == Part::Body && !blank {
            self.loose.push(text.clone());
        }
        match (self.part, tag) {
            (Part::Head, FUNCTION_OPEN) => {
                self.broken |= !blank;
                self.part = Part::Name;
            }
            (Part::Name, NAME_END) => {
                self.name = Some(text.trim().to_string());
                self.part = Part::Body;
            }
            (Part::Body, PARAM_OPEN) => self.part = Part::Key,
            (Part::Body, FUNCTION_CLOSE) => self.part = Part::Tail,
            (Part::Key, NAME_END) => {
                self.key = text.trim().to_string();
                self.part = Part::Value;
            }
            (Part::Value, PARAM_CLOSE) => {
                let key = std::mem::take(&mut self.key);
                self.set(key, unframed(&text).to_string());
                self.part = Part::Body;
            }
            // The call ends, with or without `</function>` before it.
            (Part::Body, CALL_CLOSE) => return true,
            (Part::Tail, CALL_CLOSE) => {
                self.broken |= !blank;
                return true;
            }
            // A call closed where a name, a key or a value was due, or none of them was.
            _ => {
                self.broken = true;
                return true;
            }
        }
        false
    }

    /// A call whose function is closed lacks nothing but the tag that closes the call. A value
    /// whose `</parameter>` is missing, followed by the end of the call, is a closed (and
    /// malformed) call. Anything else is cut off.
    fn closed_at_end(&mut self) -> bool {
        match self.part {
            Part::Tail => self.text.trim().is_empty(),
            Part::Value => {
                let Some(cut) = self.raw.trim_end().strip_suffix(CALL_CLOSE).map(str::len) else {
                    return false;
                };
                self.raw.truncate(cut);
                self.broken = true;
                true
            }
            _ => false,
        }
    }

    fn raw(&self) -> &str {
        &self.raw
    }

    fn done(mut self, tools: &ToolSchemas) -> Option<ToolCall> {
        let name = self.name.take().filter(|n| valid_name(n))?;
        for text in std::mem::take(&mut self.loose) {
            match by_name(&text, |key| tools.has_parameter(&name, key)) {
                Some(args) => args.into_iter().for_each(|(k, v)| self.set(k, v)),
                None => self.broken = true,
            }
        }
        let arguments = if self.broken {
            // What follows `<function=name>`.
            let raw = self.raw.as_str();
            let after_name = raw
                .find(FUNCTION_OPEN)
                .map(|at| &raw[at + FUNCTION_OPEN.len()..]);
            let rest = after_name.and_then(|rest| rest.split_once(NAME_END));
            rest.map_or(raw, |(_, rest)| rest).trim().to_string()
        } else {
            let pairs: Vec<String> = (self.args.iter())
                .map(|(k, v)| {
                    format!(
                        "{}:{}",
                        serde_json::Value::from(k.as_str()),
                        tools.argument_from_python(&name, k, v)
                    )
                })
                .collect();
            format!("{{{}}}", pairs.join(","))
        };
        Some(ToolCall { name, arguments })
    }
}

fn call_grammar(g: &mut Grammar, tools: &ToolSchemas) -> Id {
    let (space, close) = (g.space(), g.literal(CALL_CLOSE));
    let function_close = g.literal(FUNCTION_CLOSE);
    // The parser does without `</function>`.
    let closed = g.seq(&[function_close, space, close]);
    let end = g.choice(&[closed, close]);
    let calls: Vec<Id> = tools
        .iter()
        .map(|(name, parameters)| {
            let name = g.literal(&format!("{name}{NAME_END}"));
            let arguments = arguments_grammar(g, parameters, &PAIRS, end);
            g.seq(&[name, space, arguments])
        })
        .collect();
    let (open, call) = (g.literal(FUNCTION_OPEN), g.choice(&calls));
    g.seq(&[space, open, call])
}

#[cfg(test)]
mod tests {
    use super::super::scan::push_merged;
    use super::super::{OutputEvent, OutputParser, ReplyContext};
    use super::*;
    use crate::template::json_to_value;

    fn context(reasoning_open: bool) -> ReplyContext {
        let tools = json_to_value(
            r#"[{"type": "function", "function": {"name": "set", "parameters": {"type": "object",
                  "properties": {"text": {"type": "string"}, "n": {"type": "integer"},
                                 "on": {"type": "boolean"}, "list": {"type": "array"},
                                 "opt": {"type": ["boolean", "null"]}}}}}]"#,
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

    /// A call as the templates write it, with one parameter.
    fn one(name: &str, key: &str, value: &str) -> String {
        format!(
            "<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>"
        )
    }

    #[test]
    fn reasoning_then_answer() {
        let ctx = context(true);
        // The two templates close the reasoning with a newline or with a blank line.
        for text in [
            "Let me think.\nOK.\n</think>\n\nParis is the capital.",
            "Let me think.\nOK.\n</think>\nParis is the capital.\n",
            "\nLet me think.\nOK.</think>Paris is the capital.",
        ] {
            for got in every_split(&ctx, text) {
                assert_eq!(
                    got,
                    [
                        reasoning("Let me think.\nOK."),
                        content("Paris is the capital.")
                    ],
                    "{text:?}"
                );
            }
        }
        // Empty reasoning, and reasoning cut off by the token limit.
        for got in every_split(&ctx, "\n</think>\n\nHello!") {
            assert_eq!(got, [content("Hello!")]);
        }
        for got in every_split(&ctx, "Still thinking") {
            assert_eq!(got, [reasoning("Still thinking")]);
        }
    }

    #[test]
    fn without_thinking_the_reply_starts_with_the_answer() {
        let ctx = context(false);
        for got in every_split(&ctx, "你好，\n世界\n") {
            assert_eq!(got, [content("你好，\n世界")]);
        }
        // `</think>` that nothing opened is text.
        for got in every_split(&ctx, "a </think> b <think>c") {
            assert_eq!(got, [content("a </think> b <think>c")]);
        }
        // On a line of its own before a call or the end, it closes what was never opened.
        let call_text = one("ls", "p", "a");
        for got in every_split(&ctx, &format!("Let's see.\n</think>\n\n{call_text}")) {
            assert_eq!(got, [content("Let's see."), call("ls", r#"{"p":"a"}"#)]);
        }
        for got in every_split(&ctx, "Done.\n</think>\n") {
            assert_eq!(got, [content("Done.")]);
        }
        for got in every_split(&ctx, "The tag is\n</think>\nand no other, or </think>") {
            let text = "The tag is\n</think>\nand no other, or </think>";
            assert_eq!(got, [content(text)]);
        }
        for got in every_split(&ctx, "\n  \n") {
            assert_eq!(got, []);
        }
    }

    #[test]
    fn calls_are_typed_by_the_schema_and_keep_their_order() {
        let ctx = context(false);
        let param = |key: &str, value: &str| format!("<parameter={key}>\n{value}\n</parameter>\n");
        let text = format!(
            "Setting.\n\n<tool_call>\n<function=set>\n{}{}{}{}{}{}</function>\n</tool_call>\n",
            param("text", "42"),
            param("n", "42"),
            param("on", "True"),
            param("list", "[1, \"a\"]"),
            param("opt", "None"),
            param("other", "False"),
        );
        for got in every_split(&ctx, &text) {
            assert_eq!(
                got,
                [
                    content("Setting."),
                    call(
                        "set",
                        r#"{"text":"42","n":42,"on":true,"list":[1, "a"],"opt":null,"other":"False"}"#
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
            "<tool_call><function=set><parameter=text>a</parameter><parameter=n>1</parameter></function></tool_call>",
            "<tool_call>\n<function=set>\n<parameter=text>\na\n</parameter>\n<parameter=n>\n1\n</parameter>\n</function>\n</tool_call>\n",
            "\n<tool_call> \n\n <function= set >\n\n  <parameter= text >a</parameter> \n<parameter=n>\n\n 1 \n\n</parameter>\n\n</function>\n\n</tool_call>\n\n",
        ] {
            // Only a string value keeps its blanks: a number is read as JSON.
            assert_eq!(run_in(&ctx, &[text]), want, "{text}");
        }
        for got in every_split(
            &ctx,
            "<tool_call>\n<function=ls>\n</function>\n</tool_call>",
        ) {
            assert_eq!(got, [call("ls", "{}")]);
        }
    }

    #[test]
    fn a_value_ends_at_its_own_tag_and_loses_only_the_framing_newlines() {
        let ctx = context(false);
        let value = "\n  a < b </tool_call> <parameter=x>\n</function> <think> 中文\n\n\ttab \n";
        for got in every_split(&ctx, &one("set", "text", value)) {
            let arguments = format!(r#"{{"text":{}}}"#, serde_json::Value::from(value));
            assert_eq!(got, [call("set", &arguments)]);
        }
        // Without the newlines of the framing, and empty.
        let text = "<tool_call>\n<function=set>\n<parameter=text> a </parameter>\n</function>\n</tool_call>";
        assert_eq!(run_in(&ctx, &[text]), [call("set", r#"{"text":" a "}"#)]);
        for (value, json) in [("", r#""""#), ("\n", r#""\n""#)] {
            let text = one("set", "text", value);
            let arguments = format!(r#"{{"text":{json}}}"#);
            assert_eq!(run_in(&ctx, &[&text]), [call("set", &arguments)]);
        }
        let text = "<tool_call>\n<function=set>\n<parameter=text>\n</parameter>\n</function>\n</tool_call>";
        assert_eq!(run_in(&ctx, &[text]), [call("set", r#"{"text":""}"#)]);
    }

    #[test]
    fn answer_and_several_calls() {
        let ctx = context(true);
        let text = format!(
            "Need two.\n</think>\n\nFirst.\n\n{}\n{}\n",
            one("ls", "p", "a"),
            one("ls", "p", "b")
        );
        for got in every_split(&ctx, &text) {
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
        // Straight after the reasoning, with or without the blank line.
        for sep in ["\n</think>\n\n", "\n</think>\n", "</think>"] {
            let text = format!("Go.{sep}{}", one("ls", "p", "a"));
            for got in every_split(&ctx, &text) {
                assert_eq!(
                    got,
                    [reasoning("Go."), call("ls", r#"{"p":"a"}"#)],
                    "{sep:?}"
                );
            }
        }
        // Text after a call is text again.
        let text = format!("{}\nDone.", one("ls", "p", "a"));
        for got in every_split(&context(false), &text) {
            assert_eq!(got, [call("ls", r#"{"p":"a"}"#), content("Done.")]);
        }
    }

    #[test]
    fn a_call_that_ends_the_turn_inside_the_reasoning_is_meant() {
        let ctx = context(true);
        let one = one("ls", "p", "a");
        let ls = || call("ls", r#"{"p":"a"}"#);
        for got in every_split(&ctx, &format!("Let me look.\n{one}\n")) {
            assert_eq!(got, [reasoning("Let me look."), ls()]);
        }
        for got in every_split(&ctx, &format!("Both.\n{one}\n{one}")) {
            assert_eq!(got, [reasoning("Both."), ls(), ls()]);
        }
        // Only considered, then more reasoning or an answer.
        for got in every_split(&ctx, &format!("Maybe {one}? Yes.\n</think>\n\nDone.")) {
            let thought = reasoning(&format!("Maybe {one}? Yes."));
            assert_eq!(got, [thought, content("Done.")]);
        }
        for got in every_split(&ctx, &format!("Maybe {one}\n</think>\n")) {
            assert_eq!(got, [reasoning(&format!("Maybe {one}"))]);
        }
        let text = format!(
            "Maybe {one}\n</think>\n\n<tool_call>\n<function=ls>\n</function>\n</tool_call>"
        );
        for got in every_split(&ctx, &text) {
            assert_eq!(got, [reasoning(&format!("Maybe {one}")), call("ls", "{}")]);
        }
        // The tag only mentioned, a call cut off by the token limit, a malformed one.
        for rest in [
            "<tool_call> is the tag.\n</think>\n\nDone.",
            "<tool_call>\n<function=rm>\n<parameter=p>\n/tm",
            "<tool_call>\n<function=rm>\n<parameter=p>\n/tmp\n</parameter>",
            "<tool_call>\n<function=rm>\n<param",
            "<tool_call>\nI will call it",
        ] {
            for got in every_split(&ctx, &format!("Hm. {rest}")) {
                assert!(
                    !got.iter().any(|e| matches!(e, OutputEvent::ToolCall(_))),
                    "{rest}"
                );
                let thought = rest.split("\n</think>").next().unwrap_or(rest);
                assert_eq!(got[0], reasoning(&format!("Hm. {thought}")), "{rest}");
            }
        }
    }

    #[test]
    fn a_call_cut_off_in_the_answer_stays_visible() {
        let ctx = context(false);
        for text in [
            "x<tool_call>\n<function=set>\n<parameter=text>\nrm -r b",
            "x<tool_call>\n<function=set>\n<parameter=text>\na\n</parameter>",
            "x<tool_call>\n<function=set>\n<param",
            "x<tool_call>\n<function=set",
            "x<tool_call>\n<function=set>",
        ] {
            assert_eq!(run_in(&ctx, &[text]), [content(text)], "{text}");
        }
        // Not a call at all, nor one in the other style of tool calls.
        for text in [
            "a <tool_call>is the tag</tool_call> b",
            "a <tool_call></tool_call> b",
            "<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>",
        ] {
            assert_eq!(run_in(&ctx, &[text]), [content(text)], "{text}");
        }
        assert_eq!(run_in(&ctx, &["1 <", " 2"]), [content("1 < 2")]);
        assert_eq!(run_in(&ctx, &["a <"]), [content("a <")]);
    }

    #[test]
    fn a_call_that_lacks_only_a_closing_tag_is_a_call() {
        let ctx = context(false);
        let want = [call("set", r#"{"n":1}"#)];
        let param = "<parameter=n>\n1\n</parameter>\n";
        // The end of the turn, or the end of the call, in place of `</function></tool_call>`.
        for text in [
            format!("<tool_call>\n<function=set>\n{param}</function>"),
            format!("<tool_call>\n<function=set>\n{param}</function>\n"),
            format!("<tool_call>\n<function=set>\n{param}</tool_call>"),
        ] {
            for got in every_split(&ctx, &text) {
                assert_eq!(got, want, "{text}");
            }
        }
    }

    #[test]
    fn a_parameter_in_a_tag_of_its_own_name_is_read() {
        let ctx = context(false);
        let set = |rest: &str| format!("<tool_call>\n<function=set>\n{rest}</tool_call>");
        for (rest, arguments) in [
            (
                "<text>\nfind . -exec ls {} \\;\n</text>\n</function>\n",
                r#"{"text":"find . -exec ls {} \\;"}"#,
            ),
            // Without `</function>`, two of them, and next to one that is written right.
            ("<text>a</text>\n<n>3</n>\n", r#"{"text":"a","n":3}"#),
            (
                "<parameter=on>\nTrue\n</parameter>\n<n>\n3\n</n>\n</function>\n",
                r#"{"on":true,"n":3}"#,
            ),
        ] {
            for got in every_split(&ctx, &set(rest)) {
                assert_eq!(got, [call("set", arguments)], "{rest:?}");
            }
        }
        // Not a parameter of the tool, not closed, or with something else beside it.
        for rest in [
            "<other>\na\n</other>\n</function>",
            "<text>\na\n</function>",
            "<text>a</text> b\n</function>",
        ] {
            for got in every_split(&ctx, &set(rest)) {
                assert_eq!(got, [call("set", rest)], "{rest:?}");
            }
        }
    }

    #[test]
    fn closed_calls_that_are_malformed_reach_the_client() {
        let ctx = context(false);
        let broken = |rest: &str| format!("<tool_call>\n<function=set>{rest}</tool_call>");
        for (rest, arguments) in [
            // A key without its value.
            ("\n<parameter=n>\n", "<parameter=n>"),
            // Text between the parameters.
            (
                "\n<parameter=n>\n1\n</parameter>\noops\n<parameter=on>\nTrue\n</parameter>\n</function>\n",
                "<parameter=n>\n1\n</parameter>\noops\n<parameter=on>\nTrue\n</parameter>\n</function>",
            ),
            // The end of a value is missing.
            (
                "\n<parameter=n>\n1\n</function>\n",
                "<parameter=n>\n1\n</function>",
            ),
            // Text after the function.
            ("\n</function>\noops\n", "</function>\noops"),
        ] {
            for got in every_split(&ctx, &broken(rest)) {
                assert_eq!(got, [call("set", arguments)], "{rest:?}");
            }
        }
        // The same inside reasoning that the turn ends in.
        let got = run_in(&context(true), &["Hm.", &broken("\n<parameter=n>\n")]);
        assert_eq!(got, [reasoning("Hm."), call("set", "<parameter=n>")]);
        // A badly written call costs neither the text around it nor the calls after it.
        let text = format!(
            "Before.\n{}\nBetween.\n{}",
            broken("\noops\n<parameter=n>\n1\n</parameter>\n</function>\n"),
            one("ls", "p", "a")
        );
        for got in every_split(&ctx, &text) {
            let oops = "oops\n<parameter=n>\n1\n</parameter>\n</function>";
            let calls = [call("set", oops), call("ls", r#"{"p":"a"}"#)];
            assert_eq!(got[0], content("Before."));
            assert_eq!(got[1..2], calls[..1]);
            assert_eq!(got[2], content("Between."));
            assert_eq!(got[3..], calls[1..]);
        }
        // No name: it stays text.
        let text = "<tool_call>\n<function=>\n</function>\n</tool_call>";
        assert_eq!(run_in(&ctx, &[text]), [content(text)]);
        let text = "<tool_call>\n<function=a b>\n</function>\n</tool_call>";
        assert_eq!(run_in(&ctx, &[text]), [content(text)]);
    }

    #[test]
    fn the_prompt_decides_where_the_reply_starts() {
        for prompt in [
            "<|im_start|>assistant\n<think>\n",
            "<|im_start|>user\nuse <think> tags<|im_end|>\n<|im_start|>assistant\n<think>",
        ] {
            assert!(ReplyContext::new(prompt, None).reasoning_open, "{prompt}");
        }
        for prompt in [
            // Thinking off, as the two templates write it.
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "<|im_start|>assistant\n<think></think>",
            "<|im_start|>user\nuse <think> tags<|im_end|>\n<|im_start|>assistant\n",
            "",
        ] {
            assert!(!ReplyContext::new(prompt, None).reasoning_open, "{prompt}");
        }
    }
}
