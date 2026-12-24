//! Qwen3 output: `<think>\n…\n</think>\n\n` (optional, first), answer text, and any number of
//! `<tool_call>\n{"name": …, "arguments": {…}}\n</tool_call>` blocks.
//!
//! Text arrives in arbitrary pieces, so a tag can be split across pieces: anything that could be
//! the start of a tag is held back until it is decided. Whitespace between blocks (the `\n\n`
//! after `</think>`, newlines around tool calls) is not content.
//!
//! A thinking model sometimes ends its turn with a call but forgets to close `<think>` first. A
//! call that ends the turn is meant, wherever it stands; one that more text follows is not.

use super::{ChatFormat, OutputEvent, OutputParser, ToolCall};

/// Qwen3 (also Qwen2.5-style tool calls). The prompt leaves the model to open `<think>` itself
/// (`enable_thinking` true, the template default).
pub const FORMAT: ChatFormat = ChatFormat {
    name: "qwen3",
    stop_strings: &["<|im_end|>", "<|endoftext|>"],
    parser: || Box::new(Qwen3Parser::new()),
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
    /// Whitespace-only content waiting to see whether real content follows.
    pending_ws: String,
    /// Strip leading newlines of the next reasoning / content run.
    trim_start: bool,
    /// Reasoning run's trailing newlines, released only if more reasoning follows.
    reasoning_ws: String,
    call: String,
    /// Closed calls at the end of the reasoning so far, and the same as text, for when they turn
    /// out to be reasoning.
    held_calls: Vec<String>,
    held_text: String,
}

impl Default for Qwen3Parser {
    fn default() -> Self {
        Self::new()
    }
}

/// Length of the longest suffix of `s` that is a proper prefix of one of `tags`.
fn partial_tag_len(s: &str, tags: &[&str]) -> usize {
    let mut best = 0;
    for tag in tags {
        for n in (1..tag.len()).rev() {
            if n > best
                && s.len() >= n
                && s.is_char_boundary(s.len() - n)
                && tag.starts_with(&s[s.len() - n..])
            {
                best = n;
                break;
            }
        }
    }
    best
}

impl Qwen3Parser {
    pub fn new() -> Self {
        Self {
            state: State::Content,
            buf: String::new(),
            pending_ws: String::new(),
            trim_start: true,
            reasoning_ws: String::new(),
            call: String::new(),
            held_calls: Vec::new(),
            held_text: String::new(),
        }
    }

    fn emit_content(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
        let mut text = text;
        if self.trim_start {
            text = text.trim_start_matches('\n');
            if text.is_empty() {
                return;
            }
            self.trim_start = false;
        }
        // Hold trailing whitespace; release it together with the next non-blank content.
        let body = text.trim_end();
        if body.is_empty() {
            self.pending_ws.push_str(text);
            return;
        }
        let mut s = std::mem::take(&mut self.pending_ws);
        s.push_str(body);
        self.pending_ws.push_str(&text[body.len()..]);
        push_merged(out, OutputEvent::Content(s));
    }

    fn emit_reasoning(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
        let mut text = text;
        if self.trim_start {
            text = text.trim_start_matches('\n');
            if text.is_empty() {
                return;
            }
            self.trim_start = false;
        }
        let body = text.trim_end_matches('\n');
        if body.is_empty() {
            self.reasoning_ws.push_str(text);
            return;
        }
        let mut s = std::mem::take(&mut self.reasoning_ws);
        s.push_str(body);
        self.reasoning_ws.push_str(&text[body.len()..]);
        push_merged(out, OutputEvent::Reasoning(s));
    }

    /// Reasoning text; after held calls anything but whitespace shows that they are reasoning too.
    fn think(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
        if !self.held_calls.is_empty() && text.trim().is_empty() {
            self.held_text.push_str(text);
            return;
        }
        self.release_held(out);
        self.emit_reasoning(text, out);
    }

    fn release_held(&mut self, out: &mut Vec<OutputEvent>) {
        self.held_calls.clear();
        let text = std::mem::take(&mut self.held_text);
        self.emit_reasoning(&text, out);
    }

    fn finish_call(&mut self, out: &mut Vec<OutputEvent>) {
        let raw = std::mem::take(&mut self.call);
        match parse_call(&raw).or_else(|| malformed_call(&raw)) {
            Some(call) => {
                self.pending_ws.clear(); // whitespace before a tool call is not content
                out.push(OutputEvent::ToolCall(call));
            }
            // Not even a tool's name: show it as text rather than lose it.
            None => self.emit_content(&format!("{CALL_OPEN}{raw}{CALL_CLOSE}"), out),
        }
        self.trim_start = true;
    }
}

fn push_merged(out: &mut Vec<OutputEvent>, ev: OutputEvent) {
    match (out.last_mut(), ev) {
        (Some(OutputEvent::Content(a)), OutputEvent::Content(b)) => a.push_str(&b),
        (Some(OutputEvent::Reasoning(a)), OutputEvent::Reasoning(b)) => a.push_str(&b),
        (_, ev) => out.push(ev),
    }
}

fn parse_call(raw: &str) -> Option<ToolCall> {
    let v: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments") {
        None | Some(serde_json::Value::Null) => "{}".to_string(),
        Some(serde_json::Value::String(s)) => s.clone(),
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
    fn after<'a>(s: &'a str, token: &str) -> Option<&'a str> {
        s.trim_start().strip_prefix(token)
    }
    let rest = after(after(after(raw, "{")?, "\"name\"")?, ":")?;
    let mut strings = serde_json::Deserializer::from_str(rest).into_iter::<String>();
    let name = strings.next()?.ok()?;
    let rest = after(&rest[strings.byte_offset()..], ",")?;
    let rest = after(after(rest, "\"arguments\"")?, ":")?;
    let rest = rest.trim();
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
                    State::Content => self.emit_content(&ready, &mut out),
                    State::Thinking => self.think(&ready, &mut out),
                    State::ThinkingCall | State::ToolCall => self.call.push_str(&ready),
                }
                return out;
            };
            let before: String = self.buf.drain(..at).collect();
            self.buf.drain(..tag.len());
            match (self.state, tag) {
                (State::Content, THINK_OPEN) => {
                    self.emit_content(&before, &mut out);
                    self.state = State::Thinking;
                    self.trim_start = true;
                }
                (State::Content, _) => {
                    self.emit_content(&before, &mut out);
                    self.state = State::ToolCall;
                }
                (State::Thinking, CALL_OPEN) => {
                    self.think(&before, &mut out);
                    self.state = State::ThinkingCall;
                }
                (State::ThinkingCall, CALL_CLOSE) => {
                    self.call.push_str(&before);
                    let raw = std::mem::take(&mut self.call);
                    self.held_text
                        .push_str(&format!("{CALL_OPEN}{raw}{CALL_CLOSE}"));
                    self.held_calls.push(raw);
                    self.state = State::Thinking;
                }
                (State::Thinking | State::ThinkingCall, _) => {
                    if self.state == State::ThinkingCall {
                        let raw = std::mem::take(&mut self.call);
                        self.held_text.push_str(&format!("{CALL_OPEN}{raw}"));
                    }
                    self.release_held(&mut out);
                    self.emit_reasoning(&before, &mut out);
                    self.reasoning_ws.clear();
                    self.state = State::Content;
                    self.trim_start = true;
                }
                (State::ToolCall, _) => {
                    self.call.push_str(&before);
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
            State::Content => self.emit_content(&rest, &mut out),
            State::Thinking => {
                self.think(&rest, &mut out);
                let calls: Option<Vec<_>> = (self.held_calls.iter())
                    .map(|raw| parse_call(raw).or_else(|| malformed_call(raw)))
                    .collect();
                match calls {
                    Some(calls) => out.extend(calls.into_iter().map(OutputEvent::ToolCall)),
                    None => self.release_held(&mut out),
                }
            }
            State::ThinkingCall => {
                let raw = std::mem::take(&mut self.call) + &rest;
                match parse_call(&raw) {
                    Some(call) => out.push(OutputEvent::ToolCall(call)),
                    None => {
                        self.held_text.push_str(&format!("{CALL_OPEN}{raw}"));
                        self.release_held(&mut out);
                    }
                }
            }
            State::ToolCall => {
                // Small models sometimes end the turn right after the JSON, without
                // `</tool_call>`: a complete call still counts. Otherwise (e.g. max_tokens hit
                // mid-JSON) keep it visible as text.
                let raw = std::mem::take(&mut self.call) + &rest;
                match parse_call(&raw) {
                    Some(call) => {
                        self.pending_ws.clear();
                        out.push(OutputEvent::ToolCall(call));
                    }
                    None => self.emit_content(&format!("{CALL_OPEN}{raw}"), &mut out),
                }
            }
        }
        self.state = State::Content;
        out
    }
}

#[cfg(test)]
mod tests {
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
    fn tool_calls_with_text_and_empty_think() {
        let text = "<think>\n\n</think>\n\nChecking.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"ls\", \"arguments\": {}}\n</tool_call>";
        for got in every_split(text) {
            assert_eq!(
                got,
                vec![
                    OutputEvent::Content("Checking.".into()),
                    OutputEvent::ToolCall(ToolCall {
                        name: "read".into(),
                        arguments: r#"{"path":"a.txt"}"#.into()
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
                    arguments: r#"{"a":1}"#.into()
                }),
            ]
        );
        // Broken JSON and no closing tag: perhaps cut off, so it must not run.
        assert_eq!(
            run(&["<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"rm -r b"]),
            vec![OutputEvent::Content(
                "<tool_call>{\"name\": \"bash\", \"arguments\": {\"command\": \"rm -r b".into()
            )]
        );
        // A lone "<" that never becomes a tag is released at the end.
        assert_eq!(
            run(&["1 <", " 2"]),
            vec![OutputEvent::Content("1 < 2".into())]
        );
        assert_eq!(run(&["a <"]), vec![OutputEvent::Content("a <".into())]);
    }
}
