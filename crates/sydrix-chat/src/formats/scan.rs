//! What the streaming parsers of different families share: holding back a possible partial tag,
//! and emitting reasoning and content runs without the whitespace that only separates blocks.

use super::OutputEvent;

/// Length of the longest suffix of `s` that is a proper prefix of one of `tags`.
pub(super) fn partial_tag_len(s: &str, tags: &[&str]) -> usize {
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

/// Appends `ev`, joining it to the last event when both are the same kind of text.
pub(super) fn push_merged(out: &mut Vec<OutputEvent>, ev: OutputEvent) {
    match (out.last_mut(), ev) {
        (Some(OutputEvent::Content(a)), OutputEvent::Content(b)) => a.push_str(&b),
        (Some(OutputEvent::Reasoning(a)), OutputEvent::Reasoning(b)) => a.push_str(&b),
        (_, ev) => out.push(ev),
    }
}

/// Reasoning and content emitters. Whitespace at the end of a run is held back and released only
/// if more text of the same run follows, so the blank lines around `</think>` and tool calls never
/// reach the client.
pub(super) struct Runs {
    /// Strip leading newlines of the next reasoning / content run.
    pub trim_start: bool,
    /// Whitespace-only content waiting to see whether real content follows.
    pub content_ws: String,
    /// Reasoning run's trailing newlines, released only if more reasoning follows.
    pub reasoning_ws: String,
    /// Some reasoning has been emitted.
    pub reasoned: bool,
}

impl Runs {
    pub fn new() -> Self {
        Self {
            trim_start: true,
            content_ws: String::new(),
            reasoning_ws: String::new(),
            reasoned: false,
        }
    }

    pub fn content(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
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
            self.content_ws.push_str(text);
            return;
        }
        let mut s = std::mem::take(&mut self.content_ws);
        s.push_str(body);
        self.content_ws.push_str(&text[body.len()..]);
        push_merged(out, OutputEvent::Content(s));
    }

    pub fn reasoning(&mut self, text: &str, out: &mut Vec<OutputEvent>) {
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
        self.reasoned = true;
        push_merged(out, OutputEvent::Reasoning(s));
    }
}

/// Calls met inside reasoning that has not been closed. If the turn ends there they were meant,
/// but any other text after them shows that they were only thought about.
pub(super) struct Held<T> {
    pub calls: Vec<T>,
    /// The calls (and the whitespace between them) as text, for when they turn out to be reasoning.
    pub text: String,
}

impl<T> Held<T> {
    pub fn new() -> Self {
        Self {
            calls: Vec::new(),
            text: String::new(),
        }
    }

    pub fn hold(&mut self, call: T, text: &str) {
        self.text.push_str(text);
        self.calls.push(call);
    }

    /// Reasoning text; after held calls anything but whitespace shows that they are reasoning too.
    pub fn reasoning(&mut self, runs: &mut Runs, text: &str, out: &mut Vec<OutputEvent>) {
        if !self.calls.is_empty() && text.trim().is_empty() {
            self.text.push_str(text);
            return;
        }
        self.release(runs, out);
        runs.reasoning(text, out);
    }

    /// The held calls were reasoning after all.
    pub fn release(&mut self, runs: &mut Runs, out: &mut Vec<OutputEvent>) {
        self.calls.clear();
        let text = std::mem::take(&mut self.text);
        runs.reasoning(&text, out);
    }
}
