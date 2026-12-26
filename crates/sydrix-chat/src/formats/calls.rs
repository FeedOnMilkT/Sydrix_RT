//! What formats with tagged tool calls share: a reply is reasoning (up to `</think>`), answer text
//! and any number of `<tool_call>` … `</tool_call>` blocks. The format says how the inside of a
//! block reads ([`CallBody`]); this module does the rest: holding back a possible partial tag,
//! calls that more text follows inside reasoning, calls that the token limit cut off, and the
//! whitespace between the blocks.
//!
//! A call inside reasoning that is never closed and ends the turn is meant (see qwen3.rs); a call
//! that the token limit cut off is not, and neither is one that more text follows. A call that
//! was closed but is malformed reaches the client with the arguments as the model wrote them, so
//! that an agent can tell the model what is wrong.
//!
//! The arguments of a call go out while the model writes them, from the first text of a string on:
//! a file can take many seconds to write. What went out cannot be taken back, so only that is sent
//! which no later text changes: a value whose type depends on all of it waits for its end, as does
//! a call inside reasoning. A call that turns out malformed, or is cut off, stays without its last
//! brace ([`OutputEvent::Arguments`]).
//!
//! With thinking off some models still end what they write before a call with `</think>`, on a line
//! of its own. Nothing opened it, so it is dropped if no answer text follows.

use serde_json::Value;
use sydrix_guide::{Grammar, Id, Members};

use super::arguments::{Bare, bare};
use super::scan::{Held, Runs, partial_tag_len};
use super::{OutputEvent, OutputParser, ReplyContext, ToolCall, ToolSchemas, push_merged};

pub(super) const THINK_CLOSE: &str = "</think>";
pub(super) const CALL_OPEN: &str = "<tool_call>";
pub(super) const CALL_CLOSE: &str = "</tool_call>";

/// The inside of one `<tool_call>` block, read tag by tag.
pub(super) trait CallBody: Send + Sized {
    /// `in_reasoning`: the call opened inside the reasoning.
    fn new(in_reasoning: bool) -> Self;
    fn in_reasoning(&self) -> bool;
    /// The tags that matter now, `</think>` aside (the parser adds it for a call in reasoning).
    fn tags(&self) -> Vec<&'static str>;
    /// Text that came before the next tag.
    fn add(&mut self, text: &str);
    /// Reads a tag; true when the call is complete.
    fn tag(&mut self, tag: &'static str) -> bool;
    /// Everything after `<tool_call>` so far, but for the tag that closes the call.
    fn raw(&self) -> &str;
    /// At the end of the turn: whether a call that no `</tool_call>` closed is closed all the same
    /// (it may fix up what it holds).
    fn closed_at_end(&mut self) -> bool;
    /// The call as the client gets it; `None` if there is no tool's name.
    fn done(self, tools: &ToolSchemas) -> Option<ToolCall>;
    /// What is known of the call before it ends; `None` if it has no name yet or is malformed.
    fn so_far(&self) -> Option<SoFar<'_>>;
    /// The value of an argument as JSON text.
    fn typed(tools: &ToolSchemas, name: &str, key: &str, value: &str) -> String;
}

/// A call that is being read.
pub(super) struct SoFar<'a> {
    pub name: &'a str,
    /// The arguments that are complete; more may follow, but these stay as they are.
    pub args: &'a [(String, String)],
    /// The key and the start of the value that is being read, without what may not belong to it.
    pub open: Option<(&'a str, &'a str)>,
}

/// The arguments of a complete call.
pub(super) fn object<C: CallBody>(
    tools: &ToolSchemas,
    name: &str,
    args: &[(String, String)],
) -> String {
    let pairs: Vec<String> = (args.iter())
        .map(|(key, value)| format!("{}{}", json_key(key), C::typed(tools, name, key, value)))
        .collect();
    format!("{{{}}}", pairs.join(","))
}

fn json_key(key: &str) -> String {
    format!("{}:", Value::from(key))
}

/// `text` as it stands inside a JSON string.
fn escaped(text: &str) -> String {
    let quoted = Value::from(text).to_string();
    quoted[1..quoted.len() - 1].to_string()
}

/// How much of a call has gone out.
#[derive(Default)]
struct Sent {
    /// Arguments that are complete.
    args: usize,
    /// Bytes of the value after them, if it has begun.
    value: Option<usize>,
}

/// Whether `name` can be the name of a tool.
pub(super) fn valid_name(name: &str) -> bool {
    !name.is_empty() && !name.contains(|c: char| c.is_whitespace() || c == '<' || c == '>')
}

/// How a family writes the arguments of a call: a key and a value in tags, one pair after another.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pairs {
    pub key_open: &'static str,
    pub key_close: &'static str,
    /// `None`: the value follows its key.
    pub value_open: Option<&'static str>,
    pub value_close: &'static str,
    /// What the template puts between a value and its tags.
    pub frame: &'static str,
    /// The template writes `True`, `False` and `None`.
    pub python: bool,
}

/// The pairs, each key once, and the `end` of the call.
pub(super) fn arguments_grammar(g: &mut Grammar, parameters: &Value, pairs: &Pairs, end: Id) -> Id {
    let space = g.space();
    let style = Bare {
        frame: pairs.frame,
        end: pairs.value_close,
        python: pairs.python,
    };
    let pair = |g: &mut Grammar, mut parts: Vec<Id>, value: Id| {
        if let Some(open) = pairs.value_open {
            parts.extend([space, g.literal(open)]);
        }
        parts.extend([value, space]);
        g.seq(&parts)
    };
    let required = |name: &str| {
        (parameters.get("required").and_then(Value::as_array))
            .is_some_and(|names| names.iter().any(|n| n.as_str() == Some(name)))
    };
    let mut members = Vec::new();
    for (name, schema) in (parameters.get("properties").and_then(Value::as_object))
        .into_iter()
        .flatten()
    {
        let key = g.literal(&format!("{}{name}{}", pairs.key_open, pairs.key_close));
        let value = bare(g, schema, parameters, &style);
        members.push((pair(g, vec![key], value), required(name)));
    }
    // As in `Grammar::json`: other keys only if the schema says so, or names none.
    let extra = match parameters.get("additionalProperties") {
        Some(Value::Bool(allowed)) => *allowed,
        Some(_) => true,
        None => members.is_empty(),
    };
    let extra = extra.then(|| {
        let key = [g.literal(pairs.key_open), g.text_until(pairs.key_close)];
        let value = g.text_until(pairs.value_close);
        pair(g, key.to_vec(), value)
    });
    g.members(Members {
        members,
        extra,
        between: None,
        end,
        nonempty: false,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Content,
    Thinking,
}

/// Where the family's template differs in what it writes around the blocks. The parser leaves out
/// what the template writes itself, so that a reply as the template would write it comes back as
/// the same text.
#[derive(Debug, Clone, Copy)]
pub(super) struct Layout {
    /// The template strips newlines from the start of the answer also where there was no
    /// reasoning (else it writes such an answer as it is).
    pub trim_bare_answer: bool,
}

pub(super) struct CallParser<C> {
    layout: Layout,
    mode: Mode,
    call: Option<C>,
    /// Set once the start of `call` has gone out.
    sent: Option<Sent>,
    /// Undecided text (may hold a partial tag).
    buf: String,
    runs: Runs,
    held: Held<Option<ToolCall>>,
    tools: ToolSchemas,
}

impl<C: CallBody> CallParser<C> {
    pub fn new(ctx: &ReplyContext, layout: Layout) -> Self {
        Self {
            layout,
            mode: if ctx.reasoning_open {
                Mode::Thinking
            } else {
                Mode::Content
            },
            call: None,
            sent: None,
            buf: String::new(),
            runs: Runs {
                trim_start: ctx.reasoning_open || layout.trim_bare_answer,
                ..Runs::new()
            },
            held: Held::new(),
            tools: ctx.tools.clone(),
        }
    }

    fn tags(&self) -> Vec<&'static str> {
        match (&self.call, self.mode) {
            (Some(call), _) => {
                let mut tags = call.tags();
                if call.in_reasoning() {
                    tags.push(THINK_CLOSE);
                }
                tags
            }
            (None, Mode::Content) => vec![CALL_OPEN, THINK_CLOSE],
            (None, Mode::Thinking) => vec![THINK_CLOSE, CALL_OPEN],
        }
    }

    fn text(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
        match (self.call.take(), self.mode) {
            (Some(mut call), _) => {
                call.add(text);
                self.send(&call, out);
                self.call = Some(call);
            }
            (None, Mode::Content) => self.runs.content(text, out),
            (None, Mode::Thinking) => self.held.reasoning(&mut self.runs, text, out),
        }
    }

    /// Sends on what is new in the call.
    fn send(&mut self, call: &C, out: &mut Vec<OutputEvent>) {
        let Some(SoFar { name, args, open }) = call.so_far().filter(|_| !call.in_reasoning())
        else {
            return;
        };
        let open = open.filter(|(key, text)| !text.is_empty() && self.tools.is_text(name, key));
        let begins = self.sent.is_none();
        if begins && open.is_none() {
            return;
        }
        let sent = self.sent.get_or_insert_default();
        let mut text = String::new();
        for (key, value) in &args[sent.args..] {
            match sent.value.take() {
                Some(at) => text += &format!("{}\"", escaped(&value[at..])),
                None => {
                    text.push(if sent.args == 0 { '{' } else { ',' });
                    text += &json_key(key);
                    text += &C::typed(&self.tools, name, key, value);
                }
            }
            sent.args += 1;
        }
        if let Some((key, value)) = open {
            let at = sent.value.unwrap_or_else(|| {
                text.push(if sent.args == 0 { '{' } else { ',' });
                text += &json_key(key);
                text.push('"');
                0
            });
            text += &escaped(&value[at..]);
            sent.value = Some(value.len());
        }
        if begins {
            self.runs.content_ws.clear(); // whitespace before a tool call is not content
            out.push(OutputEvent::ToolCall(ToolCall {
                name: name.to_string(),
                arguments: text,
            }));
        } else if !text.is_empty() {
            push_merged(out, OutputEvent::Arguments(text));
        }
    }

    fn end_reasoning(&mut self) {
        self.runs.reasoning_ws.clear();
        self.mode = Mode::Content;
        self.runs.trim_start = self.runs.reasoned || self.layout.trim_bare_answer;
    }

    fn close_call(&mut self, call: C, out: &mut Vec<OutputEvent>) {
        self.send(&call, out);
        if self.sent.take().is_some() {
            if call.so_far().is_some() {
                push_merged(out, OutputEvent::Arguments("}".into()));
            }
            self.runs.trim_start = true;
            return;
        }
        let in_reasoning = call.in_reasoning();
        let text = format!("{CALL_OPEN}{}{CALL_CLOSE}", call.raw());
        let parsed = call.done(&self.tools);
        if in_reasoning {
            self.held.hold(parsed, &text);
            return;
        }
        match parsed {
            Some(call) => {
                self.runs.content_ws.clear(); // whitespace before a tool call is not content
                out.push(OutputEvent::ToolCall(call));
            }
            // Not even a tool's name: show it as text rather than lose it.
            None => self.runs.content(&text, out),
        }
        self.runs.trim_start = true;
    }

    fn on_tag(&mut self, before: &str, tag: &'static str, out: &mut Vec<OutputEvent>) {
        let Some(mut call) = self.call.take() else {
            match (self.mode, tag) {
                (Mode::Content, THINK_CLOSE) => {
                    self.runs.content(before, out);
                    if self.runs.content_ws.ends_with('\n') {
                        // Goes the way of the whitespace between the blocks.
                        self.runs.content_ws.push_str(THINK_CLOSE);
                    } else {
                        self.runs.content(THINK_CLOSE, out);
                    }
                }
                (Mode::Content, _) => {
                    self.runs.content(before, out);
                    self.call = Some(C::new(false));
                }
                (Mode::Thinking, CALL_OPEN) => {
                    self.held.reasoning(&mut self.runs, before, out);
                    self.call = Some(C::new(true));
                }
                (Mode::Thinking, _) => {
                    self.held.release(&mut self.runs, out);
                    self.runs.reasoning(before, out);
                    self.end_reasoning();
                }
            }
            return;
        };
        call.add(before);
        self.send(&call, out);
        if tag == THINK_CLOSE {
            // The call was only mentioned in the reasoning.
            self.held.text.push_str(CALL_OPEN);
            self.held.text.push_str(call.raw());
            self.held.release(&mut self.runs, out);
            self.end_reasoning();
        } else if call.tag(tag) {
            self.close_call(call, out);
        } else {
            self.call = Some(call);
        }
    }
}

impl<C: CallBody> OutputParser for CallParser<C> {
    fn push(&mut self, text: &str) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        self.buf.push_str(text);
        loop {
            let tags = self.tags();
            let found = tags
                .iter()
                .filter_map(|t| self.buf.find(t).map(|at| (at, *t)))
                .min_by_key(|(at, _)| *at);
            let Some((at, tag)) = found else {
                // No complete tag: release everything except a possible partial tag.
                let keep = partial_tag_len(&self.buf, &tags);
                let ready: String = self.buf.drain(..self.buf.len() - keep).collect();
                self.text(&ready, &mut out);
                return out;
            };
            let before: String = self.buf.drain(..at).collect();
            self.buf.drain(..tag.len());
            self.on_tag(&before, tag, &mut out);
        }
    }

    fn finish(&mut self) -> Vec<OutputEvent> {
        let mut out = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        if let Some(mut call) = self.call.take() {
            call.add(&rest);
            if call.closed_at_end() {
                self.close_call(call, &mut out);
            } else if self.sent.is_some() {
                self.send(&call, &mut out);
                self.sent = None;
            } else {
                // Cut off (by the token limit, say): keep it visible, but never run it.
                let text = format!("{CALL_OPEN}{}", call.raw());
                if call.in_reasoning() {
                    self.held.text.push_str(&text);
                    self.held.release(&mut self.runs, &mut out);
                } else {
                    self.runs.content(&text, &mut out);
                }
            }
        } else {
            self.text(&rest, &mut out);
        }
        if self.mode == Mode::Thinking {
            // The turn ends in the reasoning: calls there were meant, if they are all calls.
            let calls: Option<Vec<_>> = self.held.calls.iter().cloned().collect();
            match calls {
                Some(calls) => out.extend(calls.into_iter().map(OutputEvent::ToolCall)),
                None => self.held.release(&mut self.runs, &mut out),
            }
        }
        self.mode = Mode::Content;
        out
    }
}
