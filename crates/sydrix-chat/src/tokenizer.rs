//! HF `tokenizers` wrapper and incremental detokenization.

use std::collections::HashMap;
use std::path::Path;

use sydrix_guide::Vocabulary;
use tokenizers::DecoderWrapper;

use crate::{ChatError, Result};

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    /// Loads `<dir>/tokenizer.json`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_file(&dir.join("tokenizer.json"))
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| ChatError::Tokenizer(format!("{}: {e}", path.display())))?;
        Ok(Self { inner })
    }

    /// Token ids of `text`. Added tokens written in the text (`<|im_start|>`, `<tool_call>` …)
    /// map to their ids; no BOS / EOS is added (the chat template writes what it needs).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .inner
            .encode_fast(text, false)
            .map_err(|e| ChatError::Tokenizer(e.to_string()))?;
        enc.get_ids()
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| ChatError::Tokenizer(format!("id {id}"))))
            .collect()
    }

    /// Text of `ids`, special tokens included (the output parser needs `<think>` etc.).
    pub fn decode(&self, ids: &[i32]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
        self.inner
            .decode(&ids, false)
            .map_err(|e| ChatError::Tokenizer(e.to_string()))
    }

    /// The bytes of every token, special ones aside: they are not text. `None` for a tokenizer
    /// that is not byte-level, whose tokens do not say which bytes they are.
    pub fn vocabulary(&self) -> Option<Vocabulary> {
        if !matches!(self.inner.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return None;
        }
        let bytes = byte_level();
        let added = self.inner.get_added_tokens_decoder();
        let known = self.inner.get_vocab(true);
        let count = known.values().max().map_or(0, |&id| id as usize + 1);
        let mut tokens = vec![None; count];
        for (token, id) in known {
            tokens[id as usize] = match added.get(&id) {
                Some(added) if added.special => None,
                Some(_) => Some(token.into_bytes()),
                None => token.chars().map(|c| bytes.get(&c).copied()).collect(),
            };
        }
        Some(Vocabulary::new(tokens))
    }

    pub fn token_id(&self, token: &str) -> Option<i32> {
        self.inner
            .token_to_id(token)
            .and_then(|id| i32::try_from(id).ok())
    }
}

/// How byte-level tokenizers write a byte as a character (GPT-2): the printable ones of Latin-1 as
/// they are, the others from U+0100 on.
fn byte_level() -> HashMap<char, u8> {
    let mut next = 0x100_u32;
    (0..=255_u8)
        .filter_map(|byte| {
            let as_it_is = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
            let c = if as_it_is {
                Some(char::from(byte))
            } else {
                next += 1;
                char::from_u32(next - 1)
            };
            c.map(|c| (c, byte))
        })
        .collect()
}

/// Turns a stream of token ids into text pieces. Byte-level BPE tokens can end in the middle of
/// a UTF-8 character, so a piece is only released once the text decodes cleanly (the same
/// prefix / read offset scheme as transformers' `TextStreamer` and TGI).
pub struct Detokenizer {
    ids: Vec<i32>,
    prefix_offset: usize,
    read_offset: usize,
}

impl Default for Detokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Detokenizer {
    pub fn new() -> Self {
        Self {
            ids: Vec::new(),
            prefix_offset: 0,
            read_offset: 0,
        }
    }

    /// Adds one token; returns the newly completed text (possibly empty).
    pub fn push(&mut self, tokenizer: &Tokenizer, id: i32) -> Result<String> {
        self.ids.push(id);
        let prefix = tokenizer.decode(&self.ids[self.prefix_offset..self.read_offset])?;
        let full = tokenizer.decode(&self.ids[self.prefix_offset..])?;
        if full.len() > prefix.len() && !full.ends_with('\u{FFFD}') && full.starts_with(&prefix) {
            let piece = full[prefix.len()..].to_string();
            self.prefix_offset = self.read_offset;
            self.read_offset = self.ids.len();
            Ok(piece)
        } else {
            Ok(String::new())
        }
    }

    /// Whatever is still held back (an incomplete character at the end of the stream).
    pub fn finish(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let prefix = tokenizer.decode(&self.ids[self.prefix_offset..self.read_offset])?;
        let full = tokenizer.decode(&self.ids[self.prefix_offset..])?;
        self.prefix_offset = self.ids.len();
        self.read_offset = self.ids.len();
        Ok(full.get(prefix.len()..).unwrap_or_default().to_string())
    }
}
