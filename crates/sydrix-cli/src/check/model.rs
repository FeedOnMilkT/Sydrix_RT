//! A converted model checked as `sydrix serve` and `pi` would meet it: its file, card, chat
//! format, tokenizer, template and stop tokens, context limits, memory, and in a source checkout
//! the pi entries and golden case, besides the calibration for the Neural Engine.

use std::path::{Path, PathBuf};

use anyhow::Context;
use serde_json::Value;
use sydrix_chat::{ChatFormat, ChatTemplate};
use sydrix_format::store::ModelStore;
use sydrix_server::card::{CARD_FILE, ModelCard};

use super::{CheckArgs, Item, chat, engine, repo};
use crate::memory::gib;

/// What names the model.
pub enum Which {
    File(PathBuf),
    Id(String),
}

/// The quant to look at: the one asked for, else the card's default, else the only or first one.
fn pick_quant(
    have: &[String],
    wanted: Option<&str>,
    card_default: Option<&str>,
) -> Result<String, String> {
    if let Some(q) = wanted {
        return if have.iter().any(|h| h == q) {
            Ok(q.to_string())
        } else {
            Err(format!("no quant '{q}' (there are: {})", have.join(", ")))
        };
    }
    card_default
        .filter(|d| have.iter().any(|h| h == d))
        .or_else(|| have.first().map(String::as_str))
        .map(str::to_string)
        .ok_or_else(|| "no quant files".to_string())
}

fn not_found(name: &'static str, text: String, id: &str) -> Vec<Item> {
    vec![Item::fail(
        name,
        text,
        &[
            &format!(
                "convert it: sydrix convert <repo> --model-id {id} --gguf <file> \
                 --tokenizer-from <original repo>"
            ),
            "to find out what a model still needs before downloading it, check the GGUF file: \
             sydrix check <repo> --gguf <file>",
        ],
    )]
}

pub fn check(
    which: Which,
    args: &CheckArgs,
    profile: sydrix::Profile,
    options: &sydrix::RuntimeOptions,
) -> anyhow::Result<Vec<Item>> {
    let sdx = match which {
        Which::File(path) if !path.is_file() => {
            return Ok(not_found(
                "model file",
                format!("{} does not exist", path.display()),
                "<id>",
            ));
        }
        Which::File(path) => path,
        Which::Id(id) => {
            let store = ModelStore::open().context("opening the model store")?;
            let have = store.quants(&id);
            let card_default = ModelCard::of(&id, &store.model_dir(&id))
                .ok()
                .map(|c| c.model.default_quant);
            match pick_quant(&have, args.quant.as_deref(), card_default.as_deref()) {
                Ok(quant) => store.sdx_path(&id, &quant),
                Err(why) => {
                    let text = format!("{id}: {why} under {}", store.model_dir(&id).display());
                    return Ok(not_found("model file", text, &id));
                }
            }
        }
    };
    let header = match sydrix_format::sdx::read_header(&sdx) {
        Ok(h) => h,
        Err(e) => {
            return Ok(vec![Item::fail(
                "model file",
                e.to_string(),
                &["convert the model again; the file is not a complete .sdx"],
            )]);
        }
    };
    let Some(id) = header.model_id().map(str::to_string) else {
        return Ok(vec![Item::fail(
            "model file",
            "the header has no model_id",
            &[],
        )]);
    };
    let dir = sdx.parent().unwrap_or(Path::new(".")).to_path_buf();
    let mut out = vec![file_item(&sdx, &header.json)];
    if let Err(e) = sydrix::inspect_file(&sdx) {
        out.push(Item::fail(
            "model file",
            format!("the engine does not accept it: {e}"),
            &["convert the model again with this version of sydrix"],
        ));
        return Ok(out);
    }
    let arch = header.json["arch"].clone();

    let card = ModelCard::of(&id, &dir);
    let card_ref = card.as_ref().ok();
    out.push(card_item(&card, &id, &dir));
    let format = card_ref.and_then(|c| c.chat_format().ok());
    if let Some(Err(e)) = card_ref.map(ModelCard::chat_format) {
        let known: Vec<&str> = ChatFormat::ALL.iter().map(|f| f.name).collect();
        out.push(Item::fail(
            "chat format",
            format!("{e} (known: {})", known.join(", ")),
            &[
                "name one of them in the card, or add the format: docs/dev/extending.md section \
                 2.1, step 6",
            ],
        ));
    }
    out.extend(chat_items(&dir, format));

    let squeeze = |c: &ModelCard| c.profiles.get(profile).squeeze_mib;
    let headroom = |c: &ModelCard| c.profiles.get(profile).min_headroom_mib;
    out.extend(context_item(&arch, card_ref));
    let (context, allow_clamp) = match (args.ctx, card_ref) {
        (0, Some(c)) => (c.profiles.get(profile).max_context, true),
        (0, None) => (16384, true),
        (n, _) => (n, false),
    };
    out.extend(engine::items(
        &engine::Ask {
            sdx: &sdx,
            arch: &arch,
            context,
            allow_clamp,
            squeeze_mib: card_ref.map_or(0, squeeze),
            ane: args.ane.into(),
        },
        &sydrix::RuntimeOptions {
            min_headroom_mib: card_ref.map_or(0, headroom),
            ..options.clone()
        },
    ));

    let root = repo::checkout();
    if let Some(card) = card_ref {
        out.push(repo::pi_item(
            root.as_deref(),
            &id,
            card.profiles.dedicated.max_context,
        ));
    }
    out.push(repo::golden_item(
        root.as_deref(),
        header.json["source"]["id"].as_str(),
        format.map(|f| f.name),
    ));
    let stem = sdx
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let home = sydrix_format::store::sydrix_home().context("finding $SYDRIX_HOME")?;
    let calib_dir = repo::calibration_dir(&home, &sydrix::chip_id(), &id);
    out.push(repo::schedule_item(&calib_dir, &stem, &sdx));
    out.push(repo::calibration_item(&calib_dir, &stem, &id));
    Ok(out)
}

fn file_item(sdx: &Path, header: &Value) -> Item {
    let size = std::fs::metadata(sdx).map_or(0, |m| m.len());
    let tensors = header["tensors"].as_array().map_or(0, Vec::len);
    let from = header["source"]["id"]
        .as_str()
        .unwrap_or("an unknown source");
    Item::ok(
        "model file",
        format!(
            "{}: {:.2} GiB, {tensors} tensors, quant {}, from {from}",
            sdx.display(),
            gib(size),
            header["metadata"]["quant"].as_str().unwrap_or("?"),
        ),
    )
}

fn card_item(card: &anyhow::Result<ModelCard>, id: &str, dir: &Path) -> Item {
    match card {
        Ok(card) => {
            let own = dir.join(CARD_FILE);
            let place = if own.is_file() {
                own.display().to_string()
            } else {
                "built in".to_string()
            };
            Item::ok(
                "card",
                format!(
                    "{place}: chat_format {}, default quant {}, context {} (dedicated) and {} \
                     (companion)",
                    card.model.chat_format,
                    card.model.default_quant,
                    card.profiles.dedicated.max_context,
                    card.profiles.companion.max_context
                ),
            )
        }
        Err(e) => Item::fail(
            "card",
            format!("{e:#}"),
            &[&format!(
                "write configs/models/{id}.toml (copy the card of a model of the same family; it \
                 is embedded when sydrix is built), or card.toml next to the .sdx to try it \
                 without building"
            )],
        ),
    }
}

/// Template, chat format and stop tokens of the files in `dir`.
fn chat_items(dir: &Path, format: Option<&'static ChatFormat>) -> Vec<Item> {
    let template = match ChatTemplate::from_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            return vec![Item::fail(
                "chat template",
                e.to_string(),
                &[
                    "tokenizer_config.json or chat_template.jinja must be next to the .sdx \
                   (`convert` copies them from the tokenizer repo)",
                ],
            )];
        }
    };
    let mut out = Vec::new();
    let candidates = chat::formats_of(&template);
    let names: Vec<&str> = candidates.iter().map(|f| f.name).collect();
    match format {
        Some(f) if candidates.iter().any(|c| c.name == f.name) => {
            out.push(Item::ok(
                "chat template",
                format!("renders; its turns end as the chat format {} says", f.name),
            ));
        }
        Some(f) => out.push(Item::fail(
            "chat template",
            format!(
                "the card says chat_format {}, but the template does not end turns with {:?}{}",
                f.name,
                f.stop_strings.first().unwrap_or(&""),
                if names.is_empty() {
                    String::new()
                } else {
                    format!("; it looks like {}", names.join(" or "))
                }
            ),
            &["fix chat_format in the card, or add the format (extending.md section 2.1, step 6)"],
        )),
        None => out.push(Item::todo(
            "chat template",
            format!(
                "renders; it looks like the chat format {}",
                if names.is_empty() {
                    "none".into()
                } else {
                    names.join(" or ")
                }
            ),
            &[],
        )),
    }
    if let Some(f) = format {
        out.push(chat::stop_tokens_item(dir, f));
        out.push(chat::tool_format_item(&template, &[f]));
    } else if !candidates.is_empty() {
        out.push(chat::tool_format_item(&template, &candidates));
    }
    out
}

/// The card's contexts against what the model was made for.
fn context_item(arch: &Value, card: Option<&ModelCard>) -> Option<Item> {
    let limit = arch["context_length"].as_u64()?;
    let card = card?;
    let asked = u64::from(card.profiles.dedicated.max_context);
    if asked > limit {
        return Some(Item::fail(
            "context",
            format!("the card asks for {asked} tokens, the model supports {limit}"),
            &["lower [profiles.dedicated] max_context in the card (and the pi window with it)"],
        ));
    }
    Some(Item::ok(
        "context",
        format!(
            "the model supports {limit} tokens; the card uses {} (dedicated) and {} (companion)",
            card.profiles.dedicated.max_context, card.profiles.companion.max_context
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::Level;
    use super::*;

    /// A directory with the files `convert` leaves next to a model: ChatML, and a vocabulary that
    /// has Qwen3's turn-end token but not its other stop token.
    fn files(name: &str, template: &str) -> anyhow::Result<PathBuf> {
        let dir = std::env::temp_dir().join(format!("sydrix-model-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({"chat_template": template}).to_string(),
        )?;
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"version":"1.0","model":{"type":"WordLevel","unk_token":"[UNK]",
               "vocab":{"[UNK]":0,"<|im_end|>":1}}}"#,
        )?;
        Ok(dir)
    }

    fn levels(items: &[Item]) -> Vec<(&'static str, Level)> {
        items.iter().map(|i| (i.name, i.level)).collect()
    }

    #[test]
    fn a_model_whose_template_tokenizer_and_format_agree_passes() -> anyhow::Result<()> {
        let dir = files("good", chat::CHATML)?;
        let format = ChatFormat::from_name("qwen3");
        let items = chat_items(&dir, format);
        assert_eq!(
            levels(&items),
            [
                ("chat template", Level::Ok),
                ("stop tokens", Level::Ok),
                ("tool format", Level::Ok)
            ],
            "{items:?}"
        );
        assert!(
            items[1].text.contains("not in the vocabulary"),
            "{}",
            items[1].text
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn a_card_that_names_another_format_than_the_template_is_caught() -> anyhow::Result<()> {
        let dir = files("other", chat::CHATML)?;
        let items = chat_items(&dir, ChatFormat::from_name("ling"));
        assert_eq!(items[0].level, Level::Fail, "{items:?}");
        assert!(
            items[0].text.contains("looks like qwen3"),
            "{}",
            items[0].text
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn the_quant_is_asked_for_or_the_cards_or_the_first() {
        let have = ["q4_k_m".to_string(), "q8_0".to_string()];
        assert_eq!(
            pick_quant(&have, Some("q8_0"), Some("q4_k_m")),
            Ok("q8_0".into())
        );
        assert_eq!(pick_quant(&have, None, Some("q8_0")), Ok("q8_0".into()));
        assert_eq!(pick_quant(&have, None, Some("q2_k")), Ok("q4_k_m".into()));
        assert_eq!(pick_quant(&have, None, None), Ok("q4_k_m".into()));
        assert!(pick_quant(&have, Some("q2_k"), None).is_err_and(|e| e.contains("q4_k_m")));
        assert!(pick_quant(&[], None, None).is_err());
    }
}
