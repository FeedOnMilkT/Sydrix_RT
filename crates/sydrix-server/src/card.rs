//! Model cards (`configs/models/<id>.toml`, development-plan.md §4.3 step 2), embedded into the
//! binary, and resolving a model argument to a `.sdx` file plus its card.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde::Deserialize;
use sydrix_chat::ChatFormat;

const CARDS: &[(&str, &str)] = &[
    (
        "qwen3-0.6b",
        include_str!("../../../configs/models/qwen3-0.6b.toml"),
    ),
    (
        "qwen3-4b",
        include_str!("../../../configs/models/qwen3-4b.toml"),
    ),
];

#[derive(Debug, Clone, Deserialize)]
pub struct CardModel {
    pub id: String,
    pub family: String,
    pub chat_format: String,
    pub default_quant: String,
}

/// Recommended sampling; `no_think` applies when thinking is turned off.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq)]
pub struct CardSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    #[serde(default)]
    pub min_p: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CardSamplingSet {
    #[serde(flatten)]
    pub think: CardSampling,
    pub no_think: Option<CardSampling>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CardProfile {
    pub max_context: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CardProfiles {
    pub dedicated: CardProfile,
    pub companion: CardProfile,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelCard {
    pub model: CardModel,
    pub sampling: CardSamplingSet,
    pub profiles: CardProfiles,
}

impl ModelCard {
    pub fn get(id: &str) -> anyhow::Result<Self> {
        let (_, text) = CARDS
            .iter()
            .find(|(card_id, _)| *card_id == id)
            .with_context(|| {
                let known: Vec<&str> = CARDS.iter().map(|(i, _)| *i).collect();
                format!("no model card for '{id}' (known: {})", known.join(", "))
            })?;
        let card: Self = toml::from_str(text).with_context(|| format!("model card {id}"))?;
        if card.model.id != id {
            bail!("model card {id} declares id '{}'", card.model.id);
        }
        Ok(card)
    }

    pub fn chat_format(&self) -> anyhow::Result<ChatFormat> {
        ChatFormat::from_name(&self.model.chat_format)
            .with_context(|| format!("unknown chat_format '{}'", self.model.chat_format))
    }

    pub fn ids() -> impl Iterator<Item = &'static str> {
        CARDS.iter().map(|(id, _)| *id)
    }
}

/// `$SYDRIX_HOME`, default `~/.sydrix` (development-conventions.md §3).
pub fn sydrix_home() -> anyhow::Result<PathBuf> {
    if let Some(home) = std::env::var_os("SYDRIX_HOME") {
        return Ok(PathBuf::from(home));
    }
    let home = std::env::var_os("HOME").context("neither SYDRIX_HOME nor HOME is set")?;
    Ok(PathBuf::from(home).join(".sydrix"))
}

/// A model to serve: the `.sdx`, its directory (tokenizer files) and card.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub sdx: PathBuf,
    pub dir: PathBuf,
    pub card: ModelCard,
    /// `<model-id>` or `<model-id>:<quant>` as clients name it.
    pub name: String,
}

/// `model`: a `.sdx` path, or a model id (`qwen3-4b`) found under `$SYDRIX_HOME/models/<id>/`,
/// with `quant` (`q8_0`) or the card's default quant.
pub fn resolve(model: &str, quant: Option<&str>) -> anyhow::Result<ResolvedModel> {
    let as_path = Path::new(model);
    let sdx = if as_path.extension().is_some_and(|e| e == "sdx") {
        if !as_path.is_file() {
            bail!("{model} does not exist");
        }
        as_path.to_path_buf()
    } else {
        let card = ModelCard::get(model)?;
        let dir = sydrix_home()?.join("models").join(model);
        let quant = quant.unwrap_or(&card.model.default_quant);
        let sdx = dir.join(format!("{quant}.sdx"));
        if !sdx.is_file() {
            let available: Vec<String> = std::fs::read_dir(&dir)
                .map(|it| {
                    it.filter_map(|e| e.ok())
                        .filter_map(|e| {
                            let p = e.path();
                            if p.extension()? != "sdx" {
                                return None;
                            }
                            Some(p.file_stem()?.to_string_lossy().into_owned())
                        })
                        .collect()
                })
                .unwrap_or_default();
            bail!(
                "{} not found (available quants: {}); convert it with `sydrix convert`",
                sdx.display(),
                if available.is_empty() {
                    "none".into()
                } else {
                    available.join(", ")
                }
            );
        }
        sdx
    };
    sydrix::inspect_file(&sdx).with_context(|| format!("reading {}", sdx.display()))?;
    let model_id = model_id_of(&sdx)?;
    let card = ModelCard::get(&model_id)?;
    let quant = sdx
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let dir = sdx
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    Ok(ResolvedModel {
        name: format!("{model_id}:{quant}"),
        sdx,
        dir,
        card,
    })
}

/// The `.sdx` header's `model_id` (sdx-format.md §2.2) without loading weights.
fn model_id_of(sdx: &Path) -> anyhow::Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(sdx).with_context(|| format!("opening {}", sdx.display()))?;
    let mut pre = [0u8; 16];
    f.read_exact(&mut pre)?;
    let header_len = u64::from_le_bytes(pre[8..16].try_into()?);
    if header_len > 64 << 20 {
        bail!("{}: implausible header length {header_len}", sdx.display());
    }
    let mut header = vec![0u8; usize::try_from(header_len)?];
    f.read_exact(&mut header)?;
    let json: serde_json::Value = serde_json::from_slice(&header)
        .with_context(|| format!("{}: header is not JSON", sdx.display()))?;
    json["model_id"]
        .as_str()
        .map(str::to_string)
        .with_context(|| format!("{}: header has no model_id", sdx.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cards_parse() -> anyhow::Result<()> {
        for id in ModelCard::ids() {
            let card = ModelCard::get(id)?;
            assert_eq!(card.chat_format()?, ChatFormat::Qwen3);
            assert!(card.sampling.no_think.is_some());
            assert!(card.profiles.companion.max_context <= card.profiles.dedicated.max_context);
        }
        assert!(ModelCard::get("nope").is_err());
        Ok(())
    }
}
