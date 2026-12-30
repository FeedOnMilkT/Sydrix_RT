//! `sydrix run` (interactive chat), `sydrix smoke` (ADR-003 fixed questions) and `sydrix serve`.

use std::io::{BufRead, IsTerminal, Write};
use std::time::Duration;

use anyhow::Context;
use sydrix::Sampling;
use sydrix_chat::{OutputEvent, RenderOptions};
use sydrix_format::store::ModelStore;
use sydrix_server::card::{self, ModelCard};
use sydrix_server::host::{self, ModelHost};
use sydrix_server::worker::{
    ChatRequest, GenErrorKind, GenEvent, GenParams, Usage, Worker, WorkerOptions,
};
use tokio::sync::mpsc::unbounded_channel;

pub struct ModelArgs {
    pub model: String,
    pub quant: Option<String>,
    pub options: WorkerOptions,
}

pub fn start_worker(args: &ModelArgs) -> anyhow::Result<Worker> {
    let model = card::resolve(&args.model, args.quant.as_deref())?;
    host::load(model, &args.options)
}

/// The card's recommended sampling for the thinking mode, `temperature` overriding.
pub fn card_sampling(
    card: &ModelCard,
    thinking: bool,
    temperature: Option<f32>,
    seed: u64,
) -> Sampling {
    let s = if thinking {
        card.sampling.think
    } else {
        card.sampling.no_think.unwrap_or(card.sampling.think)
    };
    Sampling {
        temperature: temperature.unwrap_or(s.temperature),
        top_p: s.top_p,
        top_k: s.top_k,
        min_p: s.min_p,
        repetition_penalty: 1.0,
        seed,
    }
}

pub struct RunArgs {
    pub model: ModelArgs,
    pub no_think: bool,
    pub prompt: Option<String>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub seed: u64,
}

fn print_usage(usage: &Usage) {
    let rate = |n: u32, s: f64| if s > 0.0 { f64::from(n) / s } else { 0.0 };
    eprintln!(
        "\n[prompt {} tokens ({} cached), prefill {:.0} ms; {} tokens at {:.1} tok/s]",
        usage.prompt_tokens,
        usage.cached_tokens,
        usage.prefill_seconds * 1e3,
        usage.completion_tokens,
        rate(usage.completion_tokens, usage.decode_seconds)
    );
}

/// One chat turn: streams to stdout, returns the assistant message to append to the history.
fn turn(
    worker: &Worker,
    messages: &[serde_json::Value],
    thinking: bool,
    params: &GenParams,
) -> anyhow::Result<serde_json::Value> {
    let (tx, mut rx) = unbounded_channel();
    worker.chat(ChatRequest {
        messages: serde_json::from_value(serde_json::Value::Array(messages.to_vec()))?,
        render: RenderOptions {
            tools: None,
            add_generation_prompt: true,
            extra: vec![("enable_thinking".into(), thinking.into())],
        },
        params: params.clone(),
        events: tx,
    })?;
    let tty = std::io::stdout().is_terminal();
    let (dim, reset) = if tty {
        ("\x1b[2m", "\x1b[0m")
    } else {
        ("", "")
    };
    let mut out = std::io::stdout().lock();
    let mut content = String::new();
    let mut reasoning = String::new();
    while let Some(ev) = rx.blocking_recv() {
        match ev {
            GenEvent::Started => {}
            GenEvent::Output(OutputEvent::Reasoning(t)) => {
                if reasoning.is_empty() {
                    write!(out, "{dim}[thinking] ")?;
                }
                reasoning.push_str(&t);
                write!(out, "{dim}{t}{reset}")?;
            }
            GenEvent::Output(OutputEvent::Content(t)) => {
                if content.is_empty() && !reasoning.is_empty() {
                    writeln!(out, "{reset}\n")?;
                }
                content.push_str(&t);
                write!(out, "{t}")?;
            }
            GenEvent::Output(OutputEvent::ToolCall(c)) => {
                write!(out, "\n[tool call] {} {}", c.name, c.arguments)?;
            }
            GenEvent::Output(OutputEvent::Arguments(t)) => write!(out, "{t}")?,
            GenEvent::Done { finish, usage } => {
                writeln!(out, "{reset}")?;
                if finish.as_openai() == "length" {
                    eprintln!("[stopped: token limit]");
                } else if finish.as_openai() == "memory_pressure" {
                    eprintln!("[stopped: memory pressure]");
                }
                print_usage(&usage);
                break;
            }
            GenEvent::Error(e) if e.kind == GenErrorKind::ContextOverflow => {
                anyhow::bail!("{e} (raise --ctx)")
            }
            GenEvent::Error(e) => anyhow::bail!("{e}"),
        }
        out.flush()?;
    }
    let mut msg = serde_json::json!({"role": "assistant", "content": content});
    if !reasoning.is_empty() {
        msg["reasoning_content"] = reasoning.into();
    }
    Ok(msg)
}

pub fn run(args: RunArgs) -> anyhow::Result<()> {
    let worker = start_worker(&args.model)?;
    let mut thinking = !args.no_think;
    let params = |thinking: bool| GenParams {
        sampling: card_sampling(&worker.model.card, thinking, args.temperature, args.seed),
        max_tokens: args.max_tokens,
        stop: Vec::new(),
    };
    let mut messages: Vec<serde_json::Value> = Vec::new();
    if let Some(prompt) = args.prompt {
        messages.push(serde_json::json!({"role": "user", "content": prompt}));
        turn(&worker, &messages, thinking, &params(thinking))?;
        return Ok(());
    }
    eprintln!("commands: /think on|off, /reset, /exit");
    let stdin = std::io::stdin();
    loop {
        eprint!("> ");
        std::io::stderr().flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                messages.clear();
                eprintln!("[history cleared]");
                continue;
            }
            "/think on" | "/think off" => {
                thinking = line.ends_with("on");
                eprintln!("[thinking {}]", if thinking { "on" } else { "off" });
                continue;
            }
            _ => {}
        }
        messages.push(serde_json::json!({"role": "user", "content": line}));
        let reply = turn(&worker, &messages, thinking, &params(thinking))?;
        messages.push(reply);
    }
    Ok(())
}

/// Runs the fixed smoke questions on each model; fails if any answer is missing.
pub fn smoke(models: &[ModelArgs]) -> anyhow::Result<()> {
    let mut failed = 0;
    for m in models {
        let worker = start_worker(m)?;
        for o in sydrix_server::smoke::run(&worker)? {
            println!(
                "{:28} {:8} {:4}  {:?}",
                worker.model.name,
                o.name,
                if o.ok { "ok" } else { "FAIL" },
                o.answer
            );
            failed += usize::from(!o.ok);
        }
    }
    anyhow::ensure!(failed == 0, "{failed} smoke case(s) failed");
    Ok(())
}

/// Every converted model under `$SYDRIX_HOME/models` (for `smoke --all`).
/// The smoke questions are short, and wait for another program to leave the GPU.
pub fn smoke_options(profile: sydrix::Profile) -> WorkerOptions {
    WorkerOptions {
        profile,
        max_context: 512,
        memory_wait_seconds: 600,
        ..WorkerOptions::default()
    }
}

pub fn all_models(profile: sydrix::Profile) -> anyhow::Result<Vec<ModelArgs>> {
    let store = ModelStore::open()?;
    let out: Vec<ModelArgs> = store
        .models()
        .into_iter()
        .flat_map(|id| {
            store.quants(&id).into_iter().map(move |q| ModelArgs {
                model: id.clone(),
                quant: Some(q),
                options: smoke_options(profile),
            })
        })
        .collect();
    anyhow::ensure!(
        !out.is_empty(),
        "no converted models under {}",
        store.root().display()
    );
    Ok(out)
}

/// How long a model that a request loaded stays without another request.
const UNLOAD_AFTER: Duration = Duration::from_secs(5 * 60);

/// Serves `model`, or without one whatever the requests name, one model at a time. `names`: what
/// the server is called besides `address`.
pub fn serve(
    model: Option<String>,
    quant: Option<String>,
    mut options: WorkerOptions,
    address: &str,
    port: u16,
    names: &[String],
) -> anyhow::Result<()> {
    let models = match model {
        Some(model) => {
            let worker = start_worker(&ModelArgs {
                model,
                quant,
                options: options.clone(),
            })?;
            eprintln!(
                "serving  {} on http://{address}:{port}/v1",
                worker.model.name
            );
            ModelHost::fixed(worker, options)
        }
        None => {
            options.idle_release.get_or_insert(UNLOAD_AFTER);
            let models = ModelHost::on_demand(options);
            let ids: Vec<String> = models.list()?.into_iter().map(|m| m.id).collect();
            anyhow::ensure!(
                !ids.is_empty(),
                "no model is converted; see `sydrix convert`"
            );
            eprintln!(
                "serving  on http://{address}:{port}/v1, a model is loaded when it is asked for"
            );
            eprintln!("models   {}", ids.join(", "));
            models
        }
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("starting tokio")?;
    rt.block_on(sydrix_server::api::serve(models, address, port, names))
}
