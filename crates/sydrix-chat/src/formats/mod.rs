//! Per-family output formats (development-plan.md §4.3 step 3), selected by the model card's
//! `chat_format`: stop tokens and a streaming parser that splits generated text into reasoning,
//! content and tool calls.

mod arguments;
mod calls;
pub mod function_xml;
pub mod ling;
pub mod qwen3;
mod scan;

pub use arguments::ToolSchemas;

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

/// What a parser needs to know about the request that the reply answers.
#[derive(Debug, Clone, Default)]
pub struct ReplyContext {
    /// The prompt ends inside an open `<think>`, so the reply starts with reasoning.
    pub reasoning_open: bool,
    /// The request's tools, to type the arguments that the model writes as bare text.
    pub tools: ToolSchemas,
}

impl ReplyContext {
    /// From the rendered prompt and the tools it was rendered with.
    pub fn new(prompt: &str, tools: Option<&minijinja::Value>) -> Self {
        Self {
            // Only the very end counts: a `<think>` the user typed is no open block.
            reasoning_open: prompt.trim_end().ends_with("<think>"),
            tools: tools.map(ToolSchemas::from_value).unwrap_or_default(),
        }
    }
}

/// One family's output format. Adding a format = one module + one row in [`ChatFormat::ALL`].
#[derive(Debug)]
pub struct ChatFormat {
    /// `chat_format` in the model card.
    pub name: &'static str,
    /// Tokens that end the assistant turn.
    pub stop_strings: &'static [&'static str],
    /// A parser for one reply, told what the request knows ([`ReplyContext`]).
    pub parser: fn(&ReplyContext) -> Box<dyn OutputParser>,
}

impl ChatFormat {
    pub const ALL: &'static [ChatFormat] = &[qwen3::FORMAT, ling::FORMAT, function_xml::FORMAT];

    pub fn from_name(name: &str) -> Option<&'static ChatFormat> {
        Self::ALL.iter().find(|f| f.name == name)
    }
}
