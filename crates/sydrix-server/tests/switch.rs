//! One server, two models, on real files: the next model starts only after the last one has answered
//! and has given back the GPU slot, which the machine has once. Skipped without both quants of the
//! converted 0.6B model.

use anyhow::{anyhow, ensure};
use sydrix::Sampling;
use sydrix_format::store::ModelStore;
use sydrix_server::host::ModelHost;
use sydrix_server::worker::{FinishReason, GenEvent, GenParams, RawRequest, WorkerOptions};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

const MODELS: [&str; 2] = ["qwen3-0.6b:q4_k_m", "qwen3-0.6b:q8_0"];

/// Starts a reply of `tokens` tokens and does not wait for it.
async fn ask(
    host: &ModelHost,
    model: &str,
    tokens: u32,
) -> anyhow::Result<UnboundedReceiver<GenEvent>> {
    let (events, replies) = unbounded_channel();
    let worker = host
        .model(Some(model))
        .await
        .map_err(|r| anyhow!("{model}: {r:?}"))?;
    ensure!(worker.model.name == model, "{} answers", worker.model.name);
    worker.raw(RawRequest {
        prompt: "One, two, three, four,".into(),
        params: GenParams {
            sampling: Sampling::default(),
            max_tokens: Some(tokens),
            stop: Vec::new(),
        },
        events,
    })?;
    Ok(replies)
}

async fn finished(mut replies: UnboundedReceiver<GenEvent>) -> anyhow::Result<u32> {
    while let Some(event) = replies.recv().await {
        match event {
            GenEvent::Done { finish, usage } => {
                ensure!(matches!(finish, FinishReason::Length | FinishReason::Stop));
                return Ok(usage.completion_tokens);
            }
            GenEvent::Error(e) => anyhow::bail!("{e}"),
            GenEvent::Started | GenEvent::Output(_) => {}
        }
    }
    anyhow::bail!("the engine thread left without an answer")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_request_for_another_model_waits_for_the_answer_of_the_last() -> anyhow::Result<()> {
    if ModelStore::open()?.quants("qwen3-0.6b").len() < 2 {
        eprintln!("skip: qwen3-0.6b is not converted in two quants");
        return Ok(());
    }
    let host = ModelHost::on_demand(WorkerOptions {
        max_context: 1024,
        memory_wait_seconds: 600,
        ..WorkerOptions::default()
    });
    let long = ask(&host, MODELS[0], 200).await?;
    // Asked for while the first model is still answering.
    let other = ask(&host, MODELS[1], 8).await?;
    ensure!(finished(long).await? > 8, "the first answer was cut short");
    finished(other).await?;
    finished(ask(&host, MODELS[0], 8).await?).await?;
    Ok(())
}
