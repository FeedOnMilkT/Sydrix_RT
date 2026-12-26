//! Text-world adapters: everything between OpenAI-style chat messages and
//! engine token ids.
//!
//! - [`tokenizer`]: HF `tokenizers` (the `tokenizer.json` copied next to the `.sdx`) and
//!   [`tokenizer::Detokenizer`], UTF-8-safe incremental decoding for streaming
//! - [`template`]: the model's own Jinja chat template (`tokenizer_config.json` /
//!   `chat_template.jinja`) rendered with `minijinja`, matching transformers'
//!   `apply_chat_template` (Python string methods, `tojson` formatting)
//! - [`formats`]: one streaming output parser per `chat_format` (reasoning, content, tool calls),
//!   and the grammar of its calls
//! - [`guide`]: holds the calls in a reply to that grammar and the tools' schemas

use std::sync::Arc;

use sydrix_guide::Vocabulary;

pub mod formats;
pub mod guide;
pub mod template;
pub mod tokenizer;

pub use formats::{
    ChatFormat, OutputEvent, OutputParser, ReplyContext, ToolCall, ToolSchemas, push_merged,
};
pub use guide::CallGuide;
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
    /// What the tokens are in bytes; `None` if the tokenizer does not say, and then tool calls are
    /// not held to anything.
    pub vocabulary: Option<Arc<Vocabulary>>,
}

/// What a reply needs.
pub struct Reply {
    pub prompt: Vec<i32>,
    pub parser: Box<dyn OutputParser>,
    /// If there are tools to call.
    pub guide: Option<CallGuide>,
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
        let vocabulary = tokenizer.vocabulary().map(Arc::new);
        Ok(Self {
            tokenizer,
            template,
            format,
            stop_tokens,
            vocabulary,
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

    /// How many tokens of `prompt` stay as they are when the next user turn comes: those up to the
    /// end of the last user message. What follows it, the start of the reply with its `<think>` and
    /// the replies and tool results of this turn, many templates write anew by then, without the
    /// reasoning. `None` if the template does not write the prompt so that it can be told.
    ///
    /// A model with a recurrent state can only go back to where the state was kept, so this is
    /// where to keep it.
    pub fn settled_tokens(
        &self,
        messages: &minijinja::Value,
        options: &RenderOptions,
        prompt: &[i32],
    ) -> Result<Option<usize>> {
        let all: Vec<minijinja::Value> = match messages.try_iter() {
            Ok(all) => all.collect(),
            Err(_) => return Ok(None),
        };
        let is_user = |m: &minijinja::Value| {
            (m.get_attr("role").ok()).is_some_and(|role| role.as_str() == Some("user"))
        };
        let Some(last) = all.iter().rposition(is_user) else {
            return Ok(None);
        };
        let head = RenderOptions {
            add_generation_prompt: false,
            ..options.clone()
        };
        let head = (self.template).render(&all[..=last].iter().cloned().collect(), &head)?;
        let text = self.template.render(messages, options)?;
        let Some(tail) = text.strip_prefix(head.as_str()) else {
            return Ok(None);
        };
        // The tokens of the tail alone, if they are the ones at the end of the prompt: then none
        // spans the place.
        let tail = self.tokenizer.encode(tail)?;
        Ok(prompt
            .ends_with(&tail)
            .then(|| prompt.len() - tail.len())
            .filter(|&n| n != 0))
    }

    /// The prompt tokens, the parser for the reply to them, and its guide. The parser is told what
    /// only the request knows: the tools, and whether the prompt has opened the reasoning itself.
    pub fn start_reply(
        &self,
        messages: &minijinja::Value,
        options: &RenderOptions,
    ) -> Result<Reply> {
        let (text, prompt) = self.prompt_tokens(messages, options)?;
        let context = ReplyContext::new(&text, options.tools.as_ref());
        let guide = (self.vocabulary.clone())
            .and_then(|words| CallGuide::new(words, &self.format.calls, &context.tools));
        Ok(Reply {
            prompt,
            parser: (self.format.parser)(&context),
            guide,
        })
    }
}
