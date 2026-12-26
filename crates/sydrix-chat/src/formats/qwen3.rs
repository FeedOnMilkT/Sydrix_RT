//! Qwen3 output: `<think>\n…\n</think>\n\n` (optional, first), answer text, and any number of
//! `<tool_call>\n{"name": …, "arguments": {…}}\n</tool_call>` blocks.
//!
//! Text arrives in arbitrary pieces, so a tag can be split across pieces: anything that could be
//! the start of a tag is held back until it is decided. Whitespace between blocks (the `\n\n`
//! after `</think>`, newlines around tool calls) is not content.
//!
//! The arguments of a call go out as the model writes them, once their first member has begun; the
//! brace that closes them waits for the end of the call (see calls.rs, which does the same for calls
//! in tags).
//!
//! A thinking model sometimes ends its turn with a call but forgets to close `<think>` first. A
//! call that ends the turn is meant, wherever it stands; one that more text follows is not.

use sydrix_guide::{Grammar, Id};

use super::scan::{Held, Runs, partial_tag_len};
use super::{
    CallSyntax, ChatFormat, OutputEvent, OutputParser, ToolCall, ToolSchemas, push_merged,
};

/// Qwen3 (also Qwen2.5-style tool calls). The prompt usually leaves the model to open `<think>`
/// itself (`enable_thinking` true, the template default); one that opens it starts in reasoning.
pub const FORMAT: ChatFormat = ChatFormat {
    name: "qwen3",
    stop_strings: &["<|im_end|>", "<|endoftext|>"],
    parser: |ctx| Box::new(Qwen3Parser::starting_in(ctx.reasoning_open)),
    calls: CallSyntax {
        open: CALL_OPEN,
        close: CALL_CLOSE,
        grammar: call_grammar,
    },
};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Content,
    Thinking,
    /// In a call inside the reasoning.
    ThinkingCall,
    ToolCall,
}

pub struct Qwen3Parser {
    state: State,
    /// Undecided text (may hold a partial tag).
    buf: String,
    runs: Runs,
    call: String,
    /// The arguments in `call`, once their first member has begun.
    arguments: Option<Arguments>,
    /// Closed calls at the end of the reasoning so far (as raw JSON).
    held: Held<String>,
}

impl Default for Qwen3Parser {
    fn default() -> Self {
        Self::new()
    }
}

impl Qwen3Parser {
    pub fn new() -> Self {
        Self::starting_in(false)
    }

    /// `reasoning_open`: the prompt has opened `<think>`, so the reply starts with reasoning.
    pub fn starting_in(reasoning_open: bool) -> Self {
        Self {
            state: if reasoning_open {
                State::Thinking
            } else {
                State::Content
            },
            buf: String::new(),
            runs: Runs::new(),
            call: String::new(),
            arguments: None,
            held: Held::new(),
        }
    }

    /// More of a call in the answer: sends on what is new in its arguments.
    fn call_text(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
        self.call.push_str(text);
        if let Some(arguments) = &mut self.arguments {
            let more = arguments.read(&self.call);
            if !more.is_empty() {
                push_merged(out, OutputEvent::Arguments(more.to_owned()));
            }
        } else if let Some((name, start)) = arguments_start(&self.call)
            && (self.call[start..].strip_prefix('{'))
                .is_some_and(|members| members.trim_start().starts_with('"'))
        {
            let mut arguments = Arguments::new(start);
            let text = arguments.read(&self.call).to_owned();
            self.arguments = Some(arguments);
            self.runs.content_ws.clear(); // whitespace before a tool call is not content
            out.push(OutputEvent::ToolCall(ToolCall {
                name,
                arguments: text,
            }));
        }
    }

    fn finish_call(&mut self, out: &mut Vec<OutputEvent>) {
        let raw = std::mem::take(&mut self.call);
        if let Some(sent) = self.arguments.take() {
            let call = parse_call(&raw).or_else(|| malformed_call(&raw));
            sent.finish(&raw, call, out);
            self.runs.trim_start = true;
            return;
        }
        match parse_call(&raw).or_else(|| malformed_call(&raw)) {
            Some(call) => {
                self.runs.content_ws.clear(); // whitespace before a tool call is not content
                out.push(OutputEvent::ToolCall(call));
            }
            // Not even a tool's name: show it as text rather than lose it.
            None => self
                .runs
                .content(&format!("{CALL_OPEN}{raw}{CALL_CLOSE}"), out),
        }
        self.runs.trim_start = true;
    }
}

/// The object with the arguments in the text of a call, followed while the text grows.
struct Arguments {
    /// Where in the text it starts, and how far it has been read and sent.
    start: usize,
    at: usize,
    /// Brackets that are open.
    depth: usize,
    in_string: bool,
    escaped: bool,
    /// It has ended; the brace that ends it is at `at`, and has not been sent.
    ended: bool,
}

impl Arguments {
    fn new(start: usize) -> Self {
        Self {
            start,
            at: start,
            depth: 0,
            in_string: false,
            escaped: false,
            ended: false,
        }
    }

    /// Reads on in `call`; what is new, but for the brace that ends the object.
    fn read<'a>(&mut self, call: &'a str) -> &'a str {
        let from = self.at;
        if self.ended {
            return "";
        }
        for byte in &call.as_bytes()[from..] {
            match byte {
                _ if self.escaped => self.escaped = false,
                b'\\' if self.in_string => self.escaped = true,
                b'"' => self.in_string = !self.in_string,
                _ if self.in_string => {}
                b'{' | b'[' => self.depth += 1,
                b'}' | b']' if self.depth <= 1 => {
                    self.ended = true;
                    break;
                }
                b'}' | b']' => self.depth -= 1,
                _ => {}
            }
            self.at += 1;
        }
        &call[from..self.at]
    }

    /// At the end of the call in `raw`: the rest of the arguments, if there is a `call`.
    fn finish(self, raw: &str, call: Option<ToolCall>, out: &mut Vec<OutputEvent>) {
        let rest = call.and_then(|call| {
            let rest = call.arguments.strip_prefix(&raw[self.start..self.at])?;
            Some(rest.to_owned())
        });
        if let Some(rest) = rest.filter(|rest| !rest.is_empty()) {
            push_merged(out, OutputEvent::Arguments(rest));
        }
    }
}

/// The name of the tool, and where the arguments start in the text of a call.
fn arguments_start(raw: &str) -> Option<(String, usize)> {
    fn after<'a>(s: &'a str, token: &str) -> Option<&'a str> {
        s.trim_start().strip_prefix(token)
    }
    let rest = after(after(after(raw, "{")?, "\"name\"")?, ":")?;
    let mut strings = serde_json::Deserializer::from_str(rest).into_iter::<String>();
    let name = strings.next()?.ok()?;
    let rest = after(&rest[strings.byte_offset()..], ",")?;
    let rest = after(after(rest, "\"arguments\"")?, ":")?.trim_start();
    Some((name, raw.len() - rest.len()))
}

/// The arguments are the text that the model wrote, as far as they are where the template puts them.
fn parse_call(raw: &str) -> Option<ToolCall> {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments") {
        None | Some(serde_json::Value::Null) => "{}".to_string(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(object @ serde_json::Value::Object(_)) => match arguments_start(raw) {
            Some((_, start)) => {
                let mut arguments = Arguments::new(start);
                arguments.read(raw);
                raw[start..=arguments.at].to_string()
            }
            None => object.to_string(),
        },
        Some(other) => other.to_string(),
    };
    Some(ToolCall { name, arguments })
}

/// A call that the model closed, but whose JSON is broken: the tool's name, and the arguments as
/// the model wrote them. OpenAI's API leaves it to the client to check the arguments, so an agent
/// tells the model what is wrong and it tries again; as text, the call would end the agent's turn.
/// Only for closed calls: one cut off by the token limit must not reach a client that might run
/// the half of a command.
fn malformed_call(raw: &str) -> Option<ToolCall> {
    let (name, start) = arguments_start(raw)?;
    let rest = raw[start..].trim_end();
    // Without the brace that closes the call itself; if just that one is missing, nothing is.
    let whole = serde_json::from_str::<serde_json::Value>(rest).is_ok_and(|v| v.is_object());
    let arguments = if whole {
        rest
    } else {
        rest.strip_suffix('}').unwrap_or(rest).trim_end()
    };
    Some(ToolCall {
        name,
        arguments: arguments.to_owned(),
    })
}

/// The name comes first, as the template writes it: only then is it known what the arguments are.
fn call_grammar(g: &mut Grammar, tools: &ToolSchemas) -> Id {
    let space = g.space();
    let colon = g.literal(":");
    let field = |g: &mut Grammar, name: &str| {
        let name = g.literal(name);
        g.seq(&[name, space, colon, space])
    };
    let (open, comma, end) = (g.literal("{"), g.literal(","), g.literal("}"));
    let (name_is, arguments_are) = (field(g, "\"name\""), field(g, "\"arguments\""));
    let no_schema = serde_json::json!({"type": "object"});
    let calls: Vec<Id> = tools
        .iter()
        .map(|(name, parameters)| {
            let name = g.literal(&serde_json::Value::from(name).to_string());
            let parameters = match parameters.as_object() {
                Some(schema) if !schema.is_empty() => parameters,
                _ => &no_schema,
            };
            let arguments = g.json(parameters, parameters);
            g.seq(&[name, space, comma, space, arguments_are, arguments])
        })
        .collect();
    let call = g.choice(&calls);
    let close = g.literal(CALL_CLOSE);
    g.seq(&[space, open, space, name_is, call, space, end, space, close])
}

impl OutputParser for Qwen3Parser {
    fn push(&mut self, text: &str) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        self.buf.push_str(text);
        loop {
            let tags: &[&str] = match self.state {
                State::Content => &[THINK_OPEN, CALL_OPEN],
                State::Thinking => &[THINK_CLOSE, CALL_OPEN],
                State::ThinkingCall => &[THINK_CLOSE, CALL_CLOSE],
                State::ToolCall => &[CALL_CLOSE],
            };
            let found = tags
                .iter()
                .filter_map(|t| self.buf.find(t).map(|at| (at, *t)))
                .min_by_key(|(at, _)| *at);
            let Some((at, tag)) = found else {
                // No complete tag: release everything except a possible partial tag.
                let keep = partial_tag_len(&self.buf, tags);
                let ready: String = self.buf.drain(..self.buf.len() - keep).collect();
                match self.state {
                    State::Content => self.runs.content(&ready, &mut out),
                    State::Thinking => self.held.reasoning(&mut self.runs, &ready, &mut out),
                    State::ThinkingCall => self.call.push_str(&ready),
                    State::ToolCall => self.call_text(&ready, &mut out),
                }
                return out;
            };
            let before: String = self.buf.drain(..at).collect();
            self.buf.drain(..tag.len());
            match (self.state, tag) {
                (State::Content, THINK_OPEN) => {
                    self.runs.content(&before, &mut out);
                    self.state = State::Thinking;
                    self.runs.trim_start = true;
                }
                (State::Content, _) => {
                    self.runs.content(&before, &mut out);
                    self.state = State::ToolCall;
                }
                (State::Thinking, CALL_OPEN) => {
                    self.held.reasoning(&mut self.runs, &before, &mut out);
                    self.state = State::ThinkingCall;
                }
                (State::ThinkingCall, CALL_CLOSE) => {
                    self.call.push_str(&before);
                    let raw = std::mem::take(&mut self.call);
                    let text = format!("{CALL_OPEN}{raw}{CALL_CLOSE}");
                    self.held.hold(raw, &text);
                    self.state = State::Thinking;
                }
                (State::Thinking | State::ThinkingCall, _) => {
                    if self.state == State::ThinkingCall {
                        let raw = std::mem::take(&mut self.call);
                        self.held.text.push_str(&format!("{CALL_OPEN}{raw}"));
                    }
                    self.held.release(&mut self.runs, &mut out);
                    self.runs.reasoning(&before, &mut out);
                    self.runs.reasoning_ws.clear();
                    self.state = State::Content;
                    self.runs.trim_start = true;
                }
                (State::ToolCall, _) => {
                    self.call_text(&before, &mut out);
                    self.state = State::Content;
                    self.finish_call(&mut out);
                }
            }
        }
    }

    fn finish(&mut self) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        match self.state {
            State::Content => self.runs.content(&rest, &mut out),
            State::Thinking => {
                self.held.reasoning(&mut self.runs, &rest, &mut out);
                let calls: Option<Vec<_>> = (self.held.calls.iter())
                    .map(|raw| parse_call(raw).or_else(|| malformed_call(raw)))
                    .collect();
                match calls {
                    Some(calls) => out.extend(calls.into_iter().map(OutputEvent::ToolCall)),
                    None => self.held.release(&mut self.runs, &mut out),
                }
            }
            State::ThinkingCall => {
                let raw = std::mem::take(&mut self.call) + &rest;
                match parse_call(&raw) {
                    Some(call) => out.push(OutputEvent::ToolCall(call)),
                    None => {
                        self.held.text.push_str(&format!("{CALL_OPEN}{raw}"));
                        self.held.release(&mut self.runs, &mut out);
                    }
                }
            }
            State::ToolCall => {
                // Small models sometimes end the turn right after the JSON, without
                // `</tool_call>`: a complete call still counts. Otherwise (e.g. max_tokens hit
                // mid-JSON) it must not run: what has gone out stays without its last brace, and
                // a call of which nothing has gone out stays visible as text.
                self.call_text(&rest, &mut out);
                let raw = std::mem::take(&mut self.call);
                let sent = self.arguments.take();
                match (parse_call(&raw), sent) {
                    (call, Some(sent)) => sent.finish(&raw, call, &mut out),
                    (Some(call), None) => {
                        self.runs.content_ws.clear();
                        out.push(OutputEvent::ToolCall(call));
                    }
                    (None, None) => self.runs.content(&format!("{CALL_OPEN}{raw}"), &mut out),
                }
            }
        }
        self.state = State::Content;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::push_merged;
    use super::*;

    fn run(pieces: &[&str]) -> Vec<OutputEvent> {
        let mut p = Qwen3Parser::new();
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

    fn every_split(text: &str) -> Vec<Vec<OutputEvent>> {
        // Feed the text one char at a time and in two halves at every boundary.
        let chars: Vec<String> = text.chars().map(String::from).collect();
        let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
        let mut all = vec![run(&[text]), run(&refs)];
        for (i, _) in text.char_indices().skip(1) {
            all.push(run(&[&text[..i], &text[i..]]));
        }
        all
    }

    #[test]
    fn thinking_then_answer() {
        let text = "<think>\nLet me think.\nOK.\n</think>\n\nParis is the capital.";
        for got in every_split(text) {
            assert_eq!(
                got,
                vec![
                    OutputEvent::Reasoning("Let me think.\nOK.".into()),
                    OutputEvent::Content("Paris is the capital.".into()),
                ]
            );
        }
    }

    #[test]
    fn a_prompt_that_opened_the_reasoning_starts_the_reply_in_it() {
        let mut p = Qwen3Parser::starting_in(true);
        let mut out = Vec::new();
        for ev in p
            .push("\nHmm.\n</think>\n\nDone.")
            .into_iter()
            .chain(p.finish())
        {
            push_merged(&mut out, ev);
        }
        assert_eq!(
            out,
            [
                OutputEvent::Reasoning("Hmm.".into()),
                OutputEvent::Content("Done.".into())
            ]
        );
    }

    #[test]
    fn tool_calls_with_text_and_empty_think() {
        let text = "<think>\n\n</think>\n\nChecking.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>";
        for got in every_split(text) {
            assert_eq!(
                got,
                vec![
                    OutputEvent::Content("Checking.".into()),
                    OutputEvent::ToolCall(ToolCall {
                        name: "read".into(),
                        arguments: r#"{"path": "a.txt"}"#.into()
                    }),
                    OutputEvent::ToolCall(ToolCall {
                        name: "ls".into(),
                        arguments: "{}".into()
                    }),
                ]
            );
        }
    }

    #[test]
    fn arguments_go_out_while_they_are_written() {
        let text = "I will.\n<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"a\", \"content\": \"x = {\\\"";
        let mut p = Qwen3Parser::new();
        let mut out = p.push(text);
        assert_eq!(
            out,
            [
                OutputEvent::Content("I will.".into()),
                OutputEvent::ToolCall(ToolCall {
                    name: "write".into(),
                    arguments: r#"{"path": "a", "content": "x = {\""#.into()
                }),
            ]
        );
        assert_eq!(p.push("k}]"), [OutputEvent::Arguments("k}]".into())]);
        // The last brace of the arguments comes with the end of the call.
        assert_eq!(p.push("\"}}"), [OutputEvent::Arguments("\"".into())]);
        assert_eq!(
            p.push("\n</tool_call>"),
            [OutputEvent::Arguments("}".into())]
        );
        out = p.push("\nDone.");
        out.extend(p.finish());
        assert_eq!(out, [OutputEvent::Content("Done.".into())]);
    }

    #[test]
    fn closed_calls_with_broken_arguments_reach_the_client() {
        // Mellum2.1 Thinking, 2026-12-24: the object in the list is not closed.
        let edits = r#"{"path": "c.json", "edits": [{"oldText": "a,\n)", "newText": "a\n}"]}"#;
        let text =
            format!("<tool_call>\n{{\"name\": \"edit\", \"arguments\": {edits}}}\n</tool_call>");
        for got in every_split(&text) {
            assert_eq!(
                got,
                vec![OutputEvent::ToolCall(ToolCall {
                    name: "edit".into(),
                    arguments: edits.into()
                })]
            );
        }
        // Only the last brace is missing: the arguments are whole.
        assert_eq!(
            run(&["<tool_call>{\"name\": \"ls\", \"arguments\": {\"a\": {\"b\": 1}}</tool_call>"]),
            vec![OutputEvent::ToolCall(ToolCall {
                name: "ls".into(),
                arguments: r#"{"a": {"b": 1}}"#.into()
            })]
        );
    }

    #[test]
    fn a_call_that_ends_the_turn_inside_the_reasoning_is_meant() {
        // Mellum2.1 Thinking, 2026-12-24: no </think>, and the turn is over.
        let call = r#"<tool_call>
{"name": "ls", "arguments": {}}
</tool_call>"#;
        let ls = || {
            OutputEvent::ToolCall(ToolCall {
                name: "ls".into(),
                arguments: "{}".into(),
            })
        };
        let text = format!("<think>\nLet me look.\n\n{call}\n");
        for got in every_split(&text) {
            assert_eq!(got, [OutputEvent::Reasoning("Let me look.".into()), ls()]);
        }
        let text = format!("<think>\nBoth.\n{call}\n{call}");
        for got in every_split(&text) {
            assert_eq!(got, [OutputEvent::Reasoning("Both.".into()), ls(), ls()]);
        }
        // The model only considers it, then calls in earnest.
        let text = format!("<think>\nMaybe {call}? Yes.\n</think>\n\n{call}");
        for got in every_split(&text) {
            let thought = OutputEvent::Reasoning(format!("Maybe {call}? Yes."));
            assert_eq!(got, [thought, ls()]);
        }
        let text = format!("<think>\nMaybe {call}\n</think>\n\nDone.");
        for got in every_split(&text) {
            let thought = OutputEvent::Reasoning(format!("Maybe {call}"));
            assert_eq!(got, [thought, OutputEvent::Content("Done.".into())]);
        }
        // A tag that is only mentioned, and a call that the token limit cut off.
        for rest in [
            "<tool_call> is the tag.\n</think>\n\nDone.",
            "<tool_call>{\"name\": \"rm",
        ] {
            for got in every_split(&format!("<think>\n{rest}")) {
                assert!(!got.iter().any(|e| matches!(e, OutputEvent::ToolCall(_))));
                let thought = rest.split("\n</think>").next().unwrap_or(rest);
                assert_eq!(got[0], OutputEvent::Reasoning(thought.into()));
            }
        }
    }

    #[test]
    fn broken_or_unterminated_calls_stay_visible() {
        assert_eq!(
            run(&["a <tool_call>not json</tool_call> b"]),
            vec![OutputEvent::Content(
                "a <tool_call>not json</tool_call> b".into()
            )]
        );
        assert_eq!(
            run(&["x<tool_call>{\"name\": \"f\""]),
            vec![OutputEvent::Content("x<tool_call>{\"name\": \"f\"".into())]
        );
        // Complete JSON but no closing tag before the end of the turn: still a call.
        assert_eq!(
            run(&["ok\n<tool_call>\n{\"name\": \"ls\", \"arguments\": {\"a\": 1}}"]),
            vec![
                OutputEvent::Content("ok".into()),
                OutputEvent::ToolCall(ToolCall {
                    name: "ls".into(),
                    arguments: r#"{"a": 1}"#.into()
                }),
            ]
        );
        // No closing tag, and the JSON is not whole: perhaps cut off, so the arguments must not be
        // whole either, wherever the end came.
        let call = r#"<tool_call>{"name": "bash", "arguments": {"command": "rm -r b}", "n": [1]}"#;
        let start = call.find(r#"{"command"#).unwrap_or_default();
        for end in start + 2..=call.len() {
            for got in every_split(&call[..end]) {
                let [OutputEvent::ToolCall(got)] = got.as_slice() else {
                    panic!("{got:?}");
                };
                assert_eq!(got.name, "bash");
                assert_eq!(got.arguments, call[start..end.min(call.len() - 1)]);
                assert!(serde_json::from_str::<serde_json::Value>(&got.arguments).is_err());
            }
        }
        // A lone "<" that never becomes a tag is released at the end.
        assert_eq!(
            run(&["1 <", " 2"]),
            vec![OutputEvent::Content("1 < 2".into())]
        );
        assert_eq!(run(&["a <"]), vec![OutputEvent::Content("a <".into())]);
    }
}
