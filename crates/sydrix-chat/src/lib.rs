//! Text-world adapters (development-plan.md §4.1 layer 3): everything between OpenAI-style chat
//! messages and engine token ids.
//!
//! - [`tokenizer`]: HF `tokenizers` (the `tokenizer.json` copied next to the `.sdx`) and
//!   [`tokenizer::Detokenizer`], UTF-8-safe incremental decoding for streaming
//! - [`template`]: the model's own Jinja chat template (`tokenizer_config.json` /
//!   `chat_template.jinja`) rendered with `minijinja`, matching transformers'
//!   `apply_chat_template` (Python string methods, `tojson` formatting)
//! - [`formats`]: one streaming output parser per `chat_format` (reasoning, content, tool calls)

pub mod formats;
pub mod template;
pub mod tokenizer;

pub use formats::{ChatFormat, OutputEvent, OutputParser, ReplyContext, ToolCall, ToolSchemas};
pub use template::{ChatTemplate, RenderOptions};
pub use tokenizer::{Detokenizer, Tokenizer};

#[derive(Debug, thiserror::Error)]
pub enum ChatError {
    #[error("io error on {path}: {source}")]
    Io {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    #[error("chat template: {0}")]
    Template(String),
    #[error("{0}")]
    Invalid(String),
}

pub type Result<T> = std::result::Result<T, ChatError>;

/// Everything the front end needs to talk to one model: tokenizer, chat template, and the output
/// format of its family. Loaded from the directory holding the `.sdx` (sdx-format.md §2.2:
/// tokenizer files are copied next to it).
pub struct ChatModel {
    pub tokenizer: Tokenizer,
    pub template: ChatTemplate,
    pub format: &'static ChatFormat,
    /// Token ids that end a turn (the format's stop tokens present in the vocabulary).
    pub stop_tokens: Vec<i32>,
}

impl ChatModel {
    pub fn load(dir: &std::path::Path, format: &'static ChatFormat) -> Result<Self> {
        let tokenizer = Tokenizer::from_dir(dir)?;
        let template = ChatTemplate::from_dir(dir)?;
        let stop_tokens = format
            .stop_strings
            .iter()
            .filter_map(|s| tokenizer.token_id(s))
            .collect::<Vec<_>>();
        if stop_tokens.is_empty() {
            return Err(ChatError::Invalid(format!(
                "none of the {} stop tokens {:?} is in the vocabulary",
                format.name, format.stop_strings
            )));
        }
        Ok(Self {
            tokenizer,
            template,
            format,
            stop_tokens,
        })
    }

    /// Renders the conversation and tokenizes it (as transformers'
    /// `apply_chat_template(..., tokenize=True)`: no extra special tokens).
    pub fn prompt_tokens(
        &self,
        messages: &minijinja::Value,
        options: &RenderOptions,
    ) -> Result<(String, Vec<i32>)> {
        let text = self.template.render(messages, options)?;
        let ids = self.tokenizer.encode(&text)?;
        Ok((text, ids))
    }

    /// The prompt tokens and the parser for the reply to them. The parser is told what only the
    /// request knows: the tools, and whether the prompt has opened the reasoning itself.
    pub fn start_reply(
        &self,
        messages: &minijinja::Value,
        options: &RenderOptions,
    ) -> Result<(Vec<i32>, Box<dyn OutputParser>)> {
        let (text, ids) = self.prompt_tokens(messages, options)?;
        let context = ReplyContext::new(&text, options.tools.as_ref());
        Ok((ids, (self.format.parser)(&context)))
    }
}
