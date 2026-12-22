//! Per-family output formats (development-plan.md §4.3 step 3), selected by the model card's
//! `chat_format`: stop tokens and a streaming parser that splits generated text into reasoning,
//! content and tool calls.

pub mod qwen3;

/// A complete tool call (OpenAI `tool_calls[i].function`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    /// JSON object text, as OpenAI sends `arguments`.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputEvent {
    /// Thinking text (OpenAI-compatible `reasoning_content`).
    Reasoning(String),
    /// Visible answer text.
    Content(String),
    ToolCall(ToolCall),
}

/// Incremental parser: feed decoded text pieces as they stream, then `finish`.
pub trait OutputParser: Send {
    fn push(&mut self, text: &str) -> Vec<OutputEvent>;
    /// Flushes held-back text at the end of generation.
    fn finish(&mut self) -> Vec<OutputEvent>;
}

/// One family's output format. Adding a format = one module + one row in [`ChatFormat::ALL`].
#[derive(Debug)]
pub struct ChatFormat {
    /// `chat_format` in the model card.
    pub name: &'static str,
    /// Tokens that end the assistant turn.
    pub stop_strings: &'static [&'static str],
    /// A parser for one reply.
    pub parser: fn() -> Box<dyn OutputParser>,
}

impl ChatFormat {
    pub const ALL: &'static [ChatFormat] = &[qwen3::FORMAT];

    pub fn from_name(name: &str) -> Option<&'static ChatFormat> {
        Self::ALL.iter().find(|f| f.name == name)
    }
}
