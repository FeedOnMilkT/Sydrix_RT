//! A GGUF file checked before it is converted: what `sydrix convert --dry-run` and
//! `sydrix check <gguf>` show. The file may be only the beginning of a download (its metadata
//! and tensor table come first and say all this).

use std::path::Path;

use anyhow::Context;
use serde_json::Value;
use sydrix_chat::ChatTemplate;
use sydrix_convert::source::resolve;
use sydrix_convert::{ConvertOptions, DryRun};

use super::{CheckArgs, Item, Level, chat, engine, hub_cache, pick_gguf};
use crate::memory::size;

/// How many names a line lists before it says "and N more".
const SHOWN: usize = 6;

fn list(names: &[String]) -> String {
    let shown: Vec<&str> = names.iter().take(SHOWN).map(String::as_str).collect();
    match names.len().saturating_sub(SHOWN) {
        0 => shown.join(", "),
        more => format!("{}, and {more} more", shown.join(", ")),
    }
}

/// Everything a dry run finds out, one item per point.
pub fn items(run: &DryRun, opts: &ConvertOptions) -> Vec<Item> {
    let mut out = vec![file_item(run, opts)];
    out.push(architecture_item(run));
    out.push(dtype_item(run));
    out.extend(tensor_item(run));
    out.push(tokenizer_item(run, opts));
    out
}

fn file_item(run: &DryRun, opts: &ConvertOptions) -> Item {
    let name = &opts.gguf_file;
    let mut text = format!(
        "{name}: {} tensors, quant {}, {} when whole",
        run.tensors_in_file,
        run.quant,
        size(run.bytes_whole)
    );
    if run.is_whole() {
        return Item::ok("model file", text);
    }
    text += &format!(
        "\nonly the first {} are there: enough for this check, not for converting",
        size(run.bytes_there)
    );
    Item::todo(
        "model file",
        text,
        &[&format!(
            "before converting, fetch all of it: scripts/dev hf-fetch <repo> --include '{name}'"
        )],
    )
}

fn architecture_item(run: &DryRun) -> Item {
    let named = run.gguf_arch.as_deref().unwrap_or("none");
    if let Some(why) = &run.plan_error {
        let unknown = why.contains("unsupported model_type") || run.gguf_arch.is_none();
        let next: &[&str] = if unknown {
            &[
                "teach the converter this architecture: docs/dev/extending.md section 2.1, step 2 \
                 (a module in crates/sydrix-convert/src/arch/ and one row in FAMILIES); \
                 arch/qwen35.rs is a hybrid, arch/mellum.rs a mixture of experts",
                "if the model is a variant of a supported one, say which in the module instead",
            ]
        } else {
            &[
                "the family module reads its hyperparameters from this file's metadata \
                 (config_from_gguf in crates/sydrix-convert/src/arch/): the file lacks the key \
                 named above or spells it differently, or the model is configured in a way the \
                 module refuses",
            ]
        };
        return Item::fail(
            "architecture",
            format!("GGUF architecture '{named}' has no plan: {why}"),
            next,
        );
    }
    let arch = run.arch.as_ref().unwrap_or(&Value::Null);
    Item::ok(
        "architecture",
        format!(
            "GGUF '{named}' is known: {} layers, hidden {}, context {}",
            arch["n_layers"], arch["hidden"], arch["context_length"]
        ),
    )
}

fn dtype_item(run: &DryRun) -> Item {
    let histogram = run
        .types
        .iter()
        .map(|t| format!("{} x{} ({})", t.name, t.tensors, size(t.bytes)))
        .collect::<Vec<_>>()
        .join(", ");
    if run.unsupported.is_empty() {
        return Item::ok("dtypes", histogram);
    }
    let stored: Vec<String> = sydrix_convert::dtype::stored_sources()
        .map(|s| s.to_string())
        .collect();
    let mut text = format!("{histogram}\nthe engine does not store:");
    let mut next = Vec::new();
    for u in &run.unsupported {
        text += &format!(
            "\n{}: {} ({})",
            u.type_name,
            u.tensors.len(),
            list(&u.tensors)
        );
        if u.float {
            next.push(
                "this is a float model; only quantized GGUF files are converted (ADR-004): take \
                 a quantized file of the model"
                    .to_string(),
            );
        }
    }
    if run.unsupported.iter().any(|u| !u.float) {
        next.push(format!(
            "take another quant of the same model, one made of: {}",
            stored.join(", ")
        ));
        next.push(
            "or add the dtype: docs/dev/extending.md section 2, row 'weight dtype' (the table in \
             engine/src/format/dtype.hpp, sydrix_format::sdx::DTYPES, the GGUF table in \
             crates/sydrix-convert/src/dtype.rs, and the kernels)"
                .to_string(),
        );
    }
    next.dedup();
    Item {
        name: "dtypes",
        level: Level::Fail,
        text,
        next,
    }
}

/// The tensors against the plan: what is missing, does not fit, or has no place.
fn tensor_item(run: &DryRun) -> Option<Item> {
    run.arch.as_ref()?;
    let found = &run.findings;
    if found.faults.is_empty() && found.unmapped.is_empty() {
        let mut text = format!(
            "every tensor of the file has its place; {} tensors would be written ({})",
            run.out_tensors,
            size(run.stored_bytes)
        );
        if !found.not_compared.is_empty() {
            text += &format!(
                "\nnot compared with their twins (the bytes are not there yet): {}",
                list(&found.not_compared)
            );
        }
        return Some(Item::ok("tensors", text));
    }
    let mut text = String::new();
    let mut next = Vec::new();
    if !found.faults.is_empty() {
        text += &format!("the plan does not fit the file ({}):", found.faults.len());
        for fault in found.faults.iter().take(SHOWN) {
            text += &format!("\n{fault}");
        }
        next.push(
            "the plan and the file disagree on names or shapes; the plan of the family module \
             (crates/sydrix-convert/src/arch/) must read this file: canonical names are in \
             docs/specs/arch-descriptor.md section 5"
                .to_string(),
        );
    }
    if !found.unmapped.is_empty() {
        if !text.is_empty() {
            text.push('\n');
        }
        text += &format!(
            "{} tensors have no place in the plan: {}",
            found.unmapped.len(),
            list(&found.unmapped)
        );
        next.push(
            "give them a place in the family module's plan (extending.md section 2.1, step 2), or \
             if the engine does not need them, drop them there on purpose, as the MTP head is"
                .to_string(),
        );
    }
    Some(Item {
        name: "tensors",
        level: Level::Fail,
        text,
        next,
    })
}

fn tokenizer_item(run: &DryRun, opts: &ConvertOptions) -> Item {
    if let Some(why) = &run.base_mismatch {
        return Item::fail(
            "tokenizer",
            why.clone(),
            &["--tokenizer-from must be the repo of the model that this GGUF was made from"],
        );
    }
    let dir = opts
        .tokenizer_from
        .as_ref()
        .map_or(&opts.snapshot.dir, |s| &s.dir);
    if run.tokenizer_missing {
        return Item::fail(
            "tokenizer",
            format!("no tokenizer.json in {}", dir.display()),
            &["GGUF repos rarely have one: pass the model's original HF repo as --tokenizer-from"],
        );
    }
    Item::ok("tokenizer", format!("tokenizer.json in {}", dir.display()))
}

/// The chat template of the tokenizer directory (or of the GGUF file), which chat format its
/// turns belong to, and whether that format reads the tool calls that the template writes.
fn chat_items(run: &DryRun, dir: &Path) -> Vec<Item> {
    let (template, from) = match ChatTemplate::from_dir(dir) {
        Ok(t) => (t, dir.display().to_string()),
        Err(e) => match run
            .chat_template
            .as_ref()
            .map(|text| ChatTemplate::new(text.clone(), String::new(), String::new()))
        {
            Some(Ok(t)) => (t, "the GGUF file".to_string()),
            _ => {
                return vec![Item::fail(
                    "chat template",
                    format!("none that can be used: {e}"),
                    &[
                        "put tokenizer_config.json (or chat_template.jinja) of the model's HF repo \
                         next to the tokenizer: --tokenizer-from",
                    ],
                )];
            }
        },
    };
    let formats = chat::formats_of(&template);
    let mut out = Vec::new();
    if formats.is_empty() {
        out.push(Item::fail(
            "chat template",
            format!("from {from}: no chat format ends a turn the way this template does"),
            &[
                "add the format: docs/dev/extending.md section 2.1, step 6 (a module in \
                 crates/sydrix-chat/src/formats/ and one row in ChatFormat::ALL)",
            ],
        ));
        return out;
    }
    let names: Vec<&str> = formats.iter().map(|f| f.name).collect();
    out.push(Item::ok(
        "chat template",
        format!(
            "from {from}; turns end as in the chat format {}",
            names.join(" or ")
        ),
    ));
    out.push(chat::tool_format_item(&template, &formats));
    out
}

/// `sydrix check <gguf>`.
pub fn check(
    repo: &str,
    gguf: Option<&str>,
    args: &CheckArgs,
    profile: sydrix::Profile,
    options: &sydrix::RuntimeOptions,
) -> anyhow::Result<Vec<Item>> {
    let hub = hub_cache()?;
    let snapshot = resolve(repo, args.revision.as_deref(), &hub)
        .with_context(|| format!("resolving {repo}"))?;
    let file = pick_gguf(&snapshot.dir, gguf)?;
    let tokenizer_from = args
        .tokenizer_from
        .as_deref()
        .map(|t| resolve(t, None, &hub).with_context(|| format!("resolving {t}")))
        .transpose()?;
    let opts = ConvertOptions {
        model_id: file.trim_end_matches(".gguf").to_lowercase(),
        gguf_file: file,
        tokenizer_from,
        snapshot,
        out_path: Default::default(),
        max_layers: None,
    };
    let run = sydrix_convert::dry_run(&opts).with_context(|| format!("reading {repo}"))?;
    let mut out = items(&run, &opts);
    let tok_dir = opts
        .tokenizer_from
        .as_ref()
        .map_or(&opts.snapshot.dir, |s| &s.dir);
    out.extend(chat_items(&run, tok_dir));
    out.extend(engine_items(&run, args, profile, options)?);
    Ok(out)
}

/// Asks the engine about the model that the dry run planned, through a header-only stub.
fn engine_items(
    run: &DryRun,
    args: &CheckArgs,
    profile: sydrix::Profile,
    options: &sydrix::RuntimeOptions,
) -> anyhow::Result<Vec<Item>> {
    let Some(arch) = run.arch.as_ref() else {
        return Ok(vec![Item::todo(
            "blocks",
            "not asked: the architecture has no plan yet",
            &[],
        )]);
    };
    let dir = std::env::temp_dir().join(format!("sydrix-check-{}", std::process::id()));
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let stub = dir.join("stub.sdx");
    let written = run.write_stub(&stub);
    let result = match written {
        None => vec![Item::todo(
            "blocks",
            "not asked: the plan does not fit the file yet (see tensors and dtypes above)",
            &[],
        )],
        Some(Err(e)) => vec![Item::todo("blocks", format!("not asked: {e}"), &[])],
        Some(Ok(())) => {
            let (context, allow_clamp) = match args.ctx {
                0 => (
                    match profile {
                        sydrix::Profile::Dedicated => 16384,
                        sydrix::Profile::Companion => 8192,
                    },
                    true,
                ),
                n => (n, false),
            };
            engine::items(
                &engine::Ask {
                    sdx: &stub,
                    arch,
                    context,
                    allow_clamp,
                    squeeze_mib: 0,
                    ane: args.ane.into(),
                },
                options,
            )
        }
    };
    let _ = std::fs::remove_dir_all(&dir);
    Ok(result)
}
