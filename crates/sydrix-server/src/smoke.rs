//! The fixed smoke questions every converted model must answer (ADR-003 tier 1): raw
//! completions (no template) and chat turns (template + output parser), greedy, checked by a
//! substring of the answer. Seconds per model; a failure means "look deeper", not "quant bad".

use sydrix::Sampling;
use sydrix_chat::{OutputEvent, RenderOptions};
use tokio::sync::mpsc::unbounded_channel;

use crate::worker::{ChatRequest, GenEvent, GenParams, RawRequest, Worker};

pub enum Prompt {
    /// Plain text continuation.
    Raw(&'static str),
    /// One user message, thinking off.
    Chat(&'static str),
}

pub struct Case {
    pub name: &'static str,
    pub prompt: Prompt,
    /// Must appear in the answer.
    pub expect: &'static str,
    pub max_tokens: u32,
}

pub const CASES: &[Case] = &[
    Case {
        name: "en-fact",
        prompt: Prompt::Raw("The capital of France is"),
        expect: "Paris",
        max_tokens: 4,
    },
    // One-shot: the bare "中国的首都是" reads as a fill-in-the-blank to 0.6B ("____").
    Case {
        name: "zh-fact",
        prompt: Prompt::Raw("法国的首都是巴黎，中国的首都是"),
        expect: "北京",
        max_tokens: 4,
    },
    Case {
        name: "code",
        prompt: Prompt::Raw("def add(a, b):\n    return"),
        expect: "a + b",
        max_tokens: 4,
    },
    Case {
        name: "chat-en",
        prompt: Prompt::Chat("What is the capital of France? Answer with one word."),
        expect: "Paris",
        max_tokens: 16,
    },
    Case {
        name: "chat-zh",
        prompt: Prompt::Chat("中国的首都是哪座城市？只回答城市名。"),
        expect: "北京",
        max_tokens: 16,
    },
];

pub struct Outcome {
    pub name: &'static str,
    pub answer: String,
    pub ok: bool,
}

/// Runs every case on `worker` (greedy).
pub fn run(worker: &Worker) -> anyhow::Result<Vec<Outcome>> {
    let mut out = Vec::new();
    for case in CASES {
        let (tx, mut rx) = unbounded_channel();
        let params = GenParams {
            sampling: Sampling::default(),
            max_tokens: Some(case.max_tokens),
            stop: Vec::new(),
        };
        match case.prompt {
            Prompt::Raw(text) => worker.raw(RawRequest {
                prompt: text.to_string(),
                params,
                events: tx,
            })?,
            Prompt::Chat(text) => worker.chat(ChatRequest {
                messages: serde_json::from_value(serde_json::json!([
                    {"role": "user", "content": text}
                ]))?,
                render: RenderOptions {
                    tools: None,
                    add_generation_prompt: true,
                    extra: vec![("enable_thinking".into(), false.into())],
                },
                params,
                events: tx,
            })?,
        }
        let mut answer = String::new();
        while let Some(ev) = rx.blocking_recv() {
            match ev {
                GenEvent::Output(OutputEvent::Content(t)) => answer.push_str(&t),
                GenEvent::Started | GenEvent::Output(_) => {}
                GenEvent::Done { .. } => break,
                GenEvent::Error(e) => anyhow::bail!("{}: {e}", case.name),
            }
        }
        out.push(Outcome {
            name: case.name,
            ok: answer.contains(case.expect),
            answer,
        });
    }
    Ok(out)
}
