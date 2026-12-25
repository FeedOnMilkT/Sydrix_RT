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

    /// What is still held back and is text. A stream that stops at a limit can end in the middle of
    /// a character, of which nothing more will come: that is left out.
    pub fn finish(&mut self, tokenizer: &Tokenizer) -> Result<String> {
        let prefix = tokenizer.decode(&self.ids[self.prefix_offset..self.read_offset])?;
        let full = tokenizer.decode(&self.ids[self.prefix_offset..])?;
        self.prefix_offset = self.ids.len();
        self.read_offset = self.ids.len();
        let held = full.get(prefix.len()..).unwrap_or_default();
        Ok(held.trim_end_matches('\u{FFFD}').to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One token per byte, whose id is the byte.
    fn bytes_as_tokens() -> Result<Tokenizer> {
        let vocab: serde_json::Map<String, serde_json::Value> = byte_level()
            .into_iter()
            .map(|(c, byte)| (c.to_string(), byte.into()))
            .collect();
        let coder = serde_json::json!({"type": "ByteLevel", "add_prefix_space": false,
                                       "trim_offsets": false, "use_regex": false});
        let doc = serde_json::json!({"version": "1.0", "added_tokens": [], "decoder": coder,
                                     "pre_tokenizer": coder,
                                     "model": {"type": "BPE", "vocab": vocab, "merges": []}});
        let inner = tokenizers::Tokenizer::from_bytes(doc.to_string())
            .map_err(|e| ChatError::Tokenizer(e.to_string()))?;
        Ok(Tokenizer { inner })
    }

    #[test]
    fn a_character_that_was_cut_off_is_left_out() -> Result<()> {
        let tokenizer = bytes_as_tokens()?;
        let ids = tokenizer.encode("a响应")?;
        assert_eq!(ids.len(), 7);
        for (n, want) in [
            (1, "a"),
            (2, "a"),
            (3, "a"),
            (4, "a响"),
            (6, "a响"),
            (7, "a响应"),
        ] {
            let mut d = Detokenizer::new();
            let mut text = String::new();
            for &id in &ids[..n] {
                text.push_str(&d.push(&tokenizer, id)?);
            }
            text.push_str(&d.finish(&tokenizer)?);
            assert_eq!(text, want, "after {n} bytes");
        }
        Ok(())
    }
}
