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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    /// Qwen3 (also Qwen2.5-style tool calls): `<think>…</think>`, `<tool_call>{json}</tool_call>`.
    Qwen3,
}

impl ChatFormat {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "qwen3" => Some(Self::Qwen3),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Qwen3 => "qwen3",
        }
    }

    /// Tokens that end the assistant turn.
    pub fn stop_strings(self) -> &'static [&'static str] {
        match self {
            Self::Qwen3 => &["<|im_end|>", "<|endoftext|>"],
        }
    }

    /// `thinking`: the prompt leaves the model to open `<think>` itself (Qwen3 with
    /// `enable_thinking` true, the template default).
    pub fn parser(self) -> Box<dyn OutputParser> {
        match self {
            Self::Qwen3 => Box::new(qwen3::Qwen3Parser::new()),
        }
    }
}
