//! Tiny models with random weights that the real engine runs and one can chat with, so that the
//! tests of the server need no installed model. They have one token per byte, and what they answer
//! means nothing.

use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::Context;
use serde_json::json;
use sydrix::{ErrorKind, Runtime, RuntimeOptions};
use sydrix_convert::testing::{Hub, TensorDef, TinyLing, TinyQwen3, Value};

use crate::card::ResolvedModel;
use crate::worker::{Worker, WorkerOptions};

const SPECIAL: [&str; 3] = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
const VOCAB: u64 = 288;
const CONTEXT: u64 = 16384;

const TEMPLATE: &str = "\
{%- if not messages %}{{ raise_exception('there are no messages') }}{% endif %}
{%- for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}
{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

#[derive(Debug, Clone, Copy)]
pub enum Tiny {
    /// Attention only.
    Attention,
    /// With layers whose state can only go back to where it was kept.
    Recurrent,
}

/// False, with a line that marks the test as skipped, where the engine's kernels cannot run, as on
/// the GPU of a virtual machine. Every test that starts a worker asks first.
pub fn engine_runs() -> anyhow::Result<bool> {
    match Runtime::new(&RuntimeOptions::default())?.selftest() {
        Ok(()) => Ok(true),
        Err(e) if e.kind == ErrorKind::Unsupported => {
            eprintln!("skip (hardware): {e}");
            Ok(false)
        }
        Err(e) => Err(e.into()),
    }
}

/// Loads the model; at most `CONTEXT` tokens.
pub fn worker(tiny: Tiny) -> anyhow::Result<Worker> {
    Worker::start(model(tiny)?, &options())
}

pub fn options() -> WorkerOptions {
    WorkerOptions {
        max_context: CONTEXT as u32,
        memory_wait_seconds: 600,
        ..WorkerOptions::default()
    }
}

pub fn model(tiny: Tiny) -> anyhow::Result<ResolvedModel> {
    static DIRS: [OnceLock<Result<PathBuf, String>>; 2] = [OnceLock::new(), OnceLock::new()];
    let id = match tiny {
        Tiny::Attention => "tiny-attention",
        Tiny::Recurrent => "tiny-recurrent",
    };
    let dir = DIRS[tiny as usize].get_or_init(|| convert(tiny, id).map_err(|e| format!("{e:#}")));
    let dir = dir.clone().map_err(|e| anyhow::anyhow!("{id}: {e}"))?;
    ResolvedModel::in_dir(id, dir)
}

/// Writes the model as a GGUF file, converts that, and puts a tokenizer and a template next to it.
fn convert(tiny: Tiny, id: &str) -> anyhow::Result<PathBuf> {
    const Q8_0: u32 = 8; // GGML type id
    let root = std::env::temp_dir().join(format!("sydrix-server-{}-{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let (config, metadata, tensors): (_, Vec<(&str, Value)>, Vec<TensorDef>) = match tiny {
        Tiny::Attention => {
            let m = TinyQwen3 {
                vocab: VOCAB,
                hidden: 64,
                layers: 2,
                heads: 4,
                kv_heads: 2,
                head_dim: 32,
                ff: 96,
                context: CONTEXT,
            };
            (m.config(), m.metadata(7), m.tensors(&|_| Q8_0))
        }
        Tiny::Recurrent => {
            let m = TinyLing {
                vocab: VOCAB,
                heads: 4,
                context: CONTEXT,
                ..TinyLing::DEFAULT
            };
            (m.config(), m.metadata(15), m.tensors(&TinyLing::q4_k_m))
        }
    };
    let hub = Hub { root: &root };
    let (sha, sha_base) = ("89abcdef".repeat(5), "01234567".repeat(5));
    hub.write_base_repo("Test/Tiny", &sha_base, &config)?;
    hub.write_gguf_repo("Test/Tiny-GGUF", &sha, "Tiny.gguf", &metadata, &tensors)?;
    let resolve = |repo| {
        sydrix_convert::source::resolve(repo, None, &root).map_err(|e| anyhow::anyhow!("{e}"))
    };
    let dir = root.join("model");
    std::fs::create_dir_all(&dir)?;
    sydrix_convert::convert(&sydrix_convert::ConvertOptions {
        snapshot: resolve("Test/Tiny-GGUF")?,
        gguf_file: "Tiny.gguf".into(),
        tokenizer_from: Some(resolve("Test/Tiny")?),
        model_id: id.into(),
        out_path: dir.join("tiny.sdx"),
        max_layers: None,
    })
    .map_err(|e| anyhow::anyhow!("{e}"))
    .context("converting")?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer().to_string())?;
    let config = json!({"chat_template": TEMPLATE, "eos_token": "<|im_end|>"});
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string())?;
    Ok(dir)
}

/// Byte-level BPE without merges.
fn tokenizer() -> serde_json::Value {
    let mut beyond = 0x100_u32..;
    let vocab: serde_json::Map<String, serde_json::Value> = (0..=255_u8)
        .filter_map(|byte| {
            let c = match byte {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(byte),
                _ => beyond.next().and_then(char::from_u32)?,
            };
            Some((c.to_string(), byte.into()))
        })
        .collect();
    let added = SPECIAL.iter().enumerate().map(|(i, text)| {
        json!({
            "id": 256 + i, "content": text, "special": true, "single_word": false,
            "lstrip": false, "rstrip": false, "normalized": false,
        })
    });
    json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "added_tokens": added.collect::<Vec<_>>(),
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "vocab": vocab, "merges": [],
        },
    })
}
