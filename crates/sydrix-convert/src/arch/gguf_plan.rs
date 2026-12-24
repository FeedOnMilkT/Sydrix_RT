//! What a family module needs to plan straight from a GGUF file: its hyperparameters, and a list
//! of output tensors whose sources carry llama.cpp's names.

use super::{ArchError, OutTensor, f32_decimal};
use crate::gguf::{GgufFile, GgufValue};

/// The hyperparameters of a file, `<general.architecture>.<key>`.
pub(super) struct Hyperparameters<'a> {
    file: &'a GgufFile,
    arch: &'a str,
}

impl<'a> Hyperparameters<'a> {
    pub fn new(file: &'a GgufFile) -> Result<Self, ArchError> {
        let arch = file
            .architecture()
            .ok_or_else(|| ArchError::Config("GGUF has no general.architecture".into()))?;
        Ok(Self { file, arch })
    }

    pub fn get(&self, key: &str) -> Option<&'a GgufValue> {
        self.file.get(&format!("{}.{key}", self.arch))
    }

    fn missing(&self, what: &str, key: &str) -> ArchError {
        ArchError::Config(format!("GGUF missing {what} {}.{key}", self.arch))
    }

    pub fn int(&self, key: &str) -> Result<u64, ArchError> {
        self.get(key)
            .and_then(GgufValue::as_u64)
            .ok_or_else(|| self.missing("integer", key))
    }

    /// As config.json writes it: GGUF rounds to f32.
    pub fn float(&self, key: &str) -> Result<f64, ArchError> {
        self.get(key)
            .and_then(GgufValue::as_f64)
            .map(f32_decimal)
            .ok_or_else(|| self.missing("float", key))
    }

    /// One value per layer; a single one stands for all of them.
    pub fn per_layer(&self, key: &str, layers: u64) -> Result<Vec<u64>, ArchError> {
        let value = self.get(key).ok_or_else(|| self.missing("integers", key))?;
        if let Some(v) = value.as_u64() {
            return Ok(vec![v; layers as usize]);
        }
        value
            .as_ints()
            .filter(|v| v.len() as u64 == layers)
            .and_then(|v| v.iter().map(|&x| u64::try_from(x).ok()).collect())
            .ok_or_else(|| self.missing("integers, one per layer,", key))
    }

    /// A key that may be absent; present but not an integer counts as absent too.
    pub fn opt_int(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(GgufValue::as_u64)
    }

    pub fn flag(&self, key: &str) -> Result<bool, ArchError> {
        match self.get(key) {
            Some(&GgufValue::Bool(b)) => Ok(b),
            _ => Err(self.missing("flag", key)),
        }
    }

    pub fn text(&self, key: &str) -> Option<&'a str> {
        self.get(key).and_then(GgufValue::as_str)
    }

    /// The width of an attention head: `attention.key_length`, else the hidden size over the
    /// heads. Values as wide as keys only.
    pub fn head_dim(&self, hidden: u64, heads: u64) -> Result<u64, ArchError> {
        let head_dim = match self.get("attention.key_length") {
            Some(v) => v.as_u64().ok_or_else(|| {
                ArchError::Config("attention.key_length is not an integer".into())
            })?,
            None => hidden / heads.max(1),
        };
        if self
            .opt_int("attention.value_length")
            .is_some_and(|v| v != head_dim)
        {
            return Err(ArchError::Unsupported(
                "attention.value_length differs from key_length".into(),
            ));
        }
        Ok(head_dim)
    }

    /// `(layers of the trunk, MTP blocks after them)`: `block_count` counts both.
    pub fn trunk_layers(&self) -> Result<(u64, u64), ArchError> {
        let n_next = self.opt_int("nextn_predict_layers").unwrap_or(0);
        let n_main = self
            .int("block_count")?
            .checked_sub(n_next)
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                ArchError::Config("block_count is not above nextn_predict_layers".into())
            })?;
        Ok((n_main, n_next))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.file.tensors.iter().any(|t| t.name == name)
    }

    /// The rows of the embedding table.
    pub fn vocab_size(&self) -> Result<u64, ArchError> {
        self.file
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or_else(|| ArchError::Config("GGUF has no 2-D token_embd.weight".into()))
    }
}

/// Collects a plan's tensors in file order.
pub(super) struct TensorList {
    hidden: u64,
    pub tensors: Vec<OutTensor>,
}

impl TensorList {
    /// Starts with the embedding.
    pub fn new(vocab: u64, hidden: u64) -> Self {
        let embd = OutTensor::new(
            "tok_embd".into(),
            vec![vocab, hidden],
            vec!["token_embd.weight".into()],
        );
        Self {
            hidden,
            tensors: vec![embd],
        }
    }

    /// `layers.<i>.<name>` from the tensors `blk.<i>.<source>`.
    pub fn layer(&mut self, i: u64, name: &str, shape: &[u64], sources: &[&str]) -> &mut OutTensor {
        self.tensors.push(OutTensor::new(
            format!("layers.{i}.{name}"),
            shape.to_vec(),
            sources.iter().map(|s| format!("blk.{i}.{s}")).collect(),
        ));
        let at = self.tensors.len() - 1;
        &mut self.tensors[at]
    }

    /// Ends with the output norm and, unless it is the embedding, the output matrix.
    pub fn finish(mut self, vocab: u64, tied: bool) -> Vec<OutTensor> {
        self.tensors.push(OutTensor::new(
            "output_norm".into(),
            vec![self.hidden],
            vec!["output_norm.weight".into()],
        ));
        if !tied {
            self.tensors.push(OutTensor::new(
                "lm_head".into(),
                vec![vocab, self.hidden],
                vec!["output.weight".into()],
            ));
        }
        self.tensors
    }
}
