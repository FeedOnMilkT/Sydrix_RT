//! Model cards: `card.toml` next to the model's files, or else the default from
//! `configs/models/<id>.toml`, embedded into the binary. And resolving a model argument to a `.sdx`
//! file plus its card.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use serde::Deserialize;
use sydrix_chat::ChatFormat;
use sydrix_format::store::ModelStore;

/// A model's own card in its directory, so that changing it or adding a model needs no new build.
pub const CARD_FILE: &str = "card.toml";

// CARDS: (id, text) of every file in configs/models/ (build.rs).
include!(concat!(env!("OUT_DIR"), "/cards.rs"));

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CardModel {
    pub id: String,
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
#[serde(deny_unknown_fields)]
pub struct CardProfile {
    pub max_context: u32,
    /// `RuntimeOptions::min_headroom_mib`, for a model that needs nearly the whole machine.
    #[serde(default)]
    pub min_headroom_mib: u32,
    /// `RuntimeOptions::squeeze_mib`, for a model that idle programs leave too little memory.
    #[serde(default)]
    pub squeeze_mib: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CardProfiles {
    pub dedicated: CardProfile,
    pub companion: CardProfile,
}

impl CardProfiles {
    /// The card's settings for a resource profile.
    pub fn get(&self, profile: sydrix::Profile) -> &CardProfile {
        match profile {
            sydrix::Profile::Dedicated => &self.dedicated,
            sydrix::Profile::Companion => &self.companion,
        }
    }

    /// `options` with what the card says about memory. Everything that runs a model starts the
    /// engine with this, so that a benchmark is not refused a model that `serve` loads.
    pub fn runtime_options(&self, options: sydrix::RuntimeOptions) -> sydrix::RuntimeOptions {
        let profile = self.get(options.profile);
        sydrix::RuntimeOptions {
            min_headroom_mib: profile.min_headroom_mib,
            squeeze_mib: profile.squeeze_mib,
            ..options
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCard {
    pub model: CardModel,
    pub sampling: CardSamplingSet,
    pub profiles: CardProfiles,
}

impl ModelCard {
    /// The card of model `id`, whose files are in `dir`: its own, else the built-in one.
    pub fn of(id: &str, dir: &Path) -> anyhow::Result<Self> {
        let own = dir.join(CARD_FILE);
        match std::fs::read_to_string(&own) {
            Ok(text) => Self::parse(id, &text, &own.display().to_string()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Self::built_in(id)
                .with_context(|| format!("neither {} nor a default", own.display())),
            Err(e) => Err(e).with_context(|| format!("reading {}", own.display())),
        }
    }

    fn built_in(id: &str) -> anyhow::Result<Self> {
        let (_, text) = CARDS
            .iter()
            .find(|(card_id, _)| *card_id == id)
            .with_context(|| {
                let known: Vec<&str> = CARDS.iter().map(|(i, _)| *i).collect();
                format!("no built-in card for '{id}' (known: {})", known.join(", "))
            })?;
        Self::parse(id, text, &format!("built-in card {id}"))
    }

    fn parse(id: &str, text: &str, source: &str) -> anyhow::Result<Self> {
        let card: Self = toml::from_str(text).with_context(|| source.to_string())?;
        if card.model.id != id {
            bail!("{source} declares id '{}', not '{id}'", card.model.id);
        }
        Ok(card)
    }

    pub fn chat_format(&self) -> anyhow::Result<&'static ChatFormat> {
        ChatFormat::from_name(&self.model.chat_format)
            .with_context(|| format!("unknown chat_format '{}'", self.model.chat_format))
    }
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

impl ResolvedModel {
    /// Whether a client that asks for `name` means this model: its id, or id and quant.
    pub fn is_called(&self, name: &str) -> bool {
        name == self.card.model.id || name == self.name
    }

    /// The files in `dir`, called `<id>:tiny`.
    #[cfg(test)]
    pub fn in_dir(id: &str, dir: PathBuf) -> anyhow::Result<Self> {
        Ok(Self {
            sdx: dir.join("tiny.sdx"),
            dir,
            name: format!("{id}:tiny"),
            ..Self::named(id)?
        })
    }

    /// A model without files.
    #[cfg(test)]
    pub fn named(id: &str) -> anyhow::Result<Self> {
        let mut card = ModelCard::built_in("qwen3-0.6b")?;
        card.model.id = id.into();
        Ok(Self {
            sdx: PathBuf::new(),
            dir: PathBuf::new(),
            card,
            name: format!("{id}:q4"),
        })
    }
}

/// The model of the store that a client calls `name` (`<id>` or `<id>:<quant>`). Unlike the
/// argument of [`resolve`], a name from a request is never taken for a path.
pub fn find(name: &str) -> anyhow::Result<Option<ResolvedModel>> {
    find_in(&ModelStore::open()?, name)
}

fn find_in(store: &ModelStore, name: &str) -> anyhow::Result<Option<ResolvedModel>> {
    let (id, quant) = match name.split_once(':') {
        Some((id, quant)) => (id, Some(quant)),
        None => (name, None),
    };
    let known = store.models().iter().any(|m| m == id)
        && quant.is_none_or(|q| store.quants(id).iter().any(|have| have == q));
    known.then(|| resolve_in(store, id, quant)).transpose()
}

/// Every model of the store that can be served by its id alone. One without a usable card or file
/// is left out: it must not keep the others from being served.
pub fn available() -> anyhow::Result<Vec<ResolvedModel>> {
    let store = ModelStore::open()?;
    let models = store.models();
    Ok(models
        .iter()
        .filter_map(|id| resolve_in(&store, id, None).ok())
        .collect())
}

/// `model`: a `.sdx` path, or a model id (`qwen3-4b`) found under `$SYDRIX_HOME/models/<id>/`,
/// with `quant` (`q8_0`) or the card's default quant. When that one is not installed and only one
/// other is, it is the other one.
pub fn resolve(model: &str, quant: Option<&str>) -> anyhow::Result<ResolvedModel> {
    let as_path = Path::new(model);
    if as_path.extension().is_some_and(|e| e == "sdx") {
        if !as_path.is_file() {
            bail!("{model} does not exist");
        }
        of_file(as_path.to_path_buf())
    } else {
        resolve_in(&ModelStore::open()?, model, quant)
    }
}

fn resolve_in(store: &ModelStore, id: &str, quant: Option<&str>) -> anyhow::Result<ResolvedModel> {
    let card = ModelCard::of(id, &store.model_dir(id))?;
    let mut sdx = store.sdx_path(id, quant.unwrap_or(&card.model.default_quant));
    if !sdx.is_file() {
        let available = store.quants(id);
        if let (None, [only]) = (quant, available.as_slice()) {
            sdx = store.sdx_path(id, only);
        }
    }
    if !sdx.is_file() {
        let available = store.quants(id);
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
    of_file(sdx)
}

fn of_file(sdx: PathBuf) -> anyhow::Result<ResolvedModel> {
    sydrix::inspect_file(&sdx).with_context(|| format!("reading {}", sdx.display()))?;
    let model_id = model_id_of(&sdx)?;
    let dir = sdx.parent().unwrap_or(Path::new(".")).to_path_buf();
    let card = ModelCard::of(&model_id, &dir)?;
    let quant = sdx
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(ResolvedModel {
        name: format!("{model_id}:{quant}"),
        sdx,
        dir,
        card,
    })
}

/// The `.sdx` header's `model_id` (sdx-format.md §2.2) without loading weights.
fn model_id_of(sdx: &Path) -> anyhow::Result<String> {
    sydrix_format::sdx::read_header(sdx)?
        .model_id()
        .map(str::to_string)
        .with_context(|| format!("{}: header has no model_id", sdx.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_cards_parse() -> anyhow::Result<()> {
        for (id, _) in CARDS {
            let card = ModelCard::built_in(id)?;
            assert_eq!(card.chat_format()?.name, card.model.chat_format);
            assert!(card.profiles.companion.max_context <= card.profiles.dedicated.max_context);
        }
        assert!(ModelCard::built_in("nope").is_err());
        Ok(())
    }

    #[test]
    fn a_name_from_a_request_is_not_a_path() -> anyhow::Result<()> {
        let root = std::env::temp_dir().join(format!("sydrix-find-{}", std::process::id()));
        let store = ModelStore::at(root.join("models"));
        std::fs::create_dir_all(store.model_dir("qwen3-0.6b"))?;
        std::fs::write(store.sdx_path("qwen3-0.6b", "q4_k_m"), b"not a model")?;
        std::fs::write(root.join("other.sdx"), b"not a model")?;
        for name in [
            "",
            "..",
            "../other.sdx",
            "qwen3-0.6b:../../other",
            "qwen3-0.6b:q8_0",
        ] {
            assert!(find_in(&store, name)?.is_none(), "{name}");
        }
        let path = root.join("other.sdx").display().to_string();
        assert!(find_in(&store, &path)?.is_none());
        // This one is found, and then it is no model.
        assert!(find_in(&store, "qwen3-0.6b").is_err());
        assert!(find_in(&store, "qwen3-0.6b:q4_k_m").is_err());
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn without_the_default_quant_the_only_one_is_taken() -> anyhow::Result<()> {
        let root = std::env::temp_dir().join(format!("sydrix-only-{}", std::process::id()));
        let store = ModelStore::at(root.join("models"));
        let id = "mellum2.1-12b-thinking";
        std::fs::create_dir_all(store.model_dir(id))?;
        // None of these files is a model, so the error says which one was opened.
        let taken = |quant: Option<&str>| match resolve_in(&store, id, quant) {
            Ok(_) => "a model".to_string(),
            Err(e) => format!("{e:#}"),
        };
        assert!(taken(None).contains("available quants: none"));
        std::fs::write(store.sdx_path(id, "q4_k_m"), b"not a model")?;
        assert!(taken(None).contains("q4_k_m.sdx"), "{}", taken(None));
        assert!(!taken(None).contains("not found"), "{}", taken(None));
        // One that was asked for is never replaced, and of several none is guessed.
        assert!(taken(Some("q8_0")).contains("not found"));
        std::fs::write(store.sdx_path(id, "q8_0"), b"not a model")?;
        assert!(taken(None).contains("not found"), "{}", taken(None));
        // The default wins as soon as it is there.
        std::fs::write(store.sdx_path(id, "q4_k_m_d5"), b"not a model")?;
        assert!(taken(None).contains("q4_k_m_d5.sdx"), "{}", taken(None));
        assert!(!taken(None).contains("not found"), "{}", taken(None));
        std::fs::remove_dir_all(&root)?;
        Ok(())
    }

    #[test]
    fn a_card_next_to_the_model_wins() -> anyhow::Result<()> {
        let id = "mellum2.1-12b-instruct";
        let dir = std::env::temp_dir().join(format!("sydrix-card-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let built_in = include_str!("../../../configs/models/mellum2.1-12b-instruct.toml");
        let write = |text: &str| std::fs::write(dir.join(CARD_FILE), text);

        assert_eq!(
            ModelCard::of(id, &dir)?.profiles.dedicated.min_headroom_mib,
            256
        );
        write(&built_in.replace("min_headroom_mib = 256", "min_headroom_mib = 512"))?;
        let own = ModelCard::of(id, &dir)?;
        assert_eq!(own.profiles.dedicated.min_headroom_mib, 512);
        assert_eq!(own.profiles.companion.min_headroom_mib, 0);
        assert!(own.profiles.dedicated.squeeze_mib > 0);
        assert_eq!(own.profiles.companion.squeeze_mib, 0); // it is there to leave room
        // Every command starts the engine with the settings of its profile.
        for profile in [sydrix::Profile::Dedicated, sydrix::Profile::Companion] {
            let options = own.profiles.runtime_options(sydrix::RuntimeOptions {
                profile,
                memory_wait_seconds: 7,
                ..Default::default()
            });
            let card = own.profiles.get(profile);
            assert_eq!(options.min_headroom_mib, card.min_headroom_mib);
            assert_eq!(options.squeeze_mib, card.squeeze_mib);
            assert_eq!(options.memory_wait_seconds, 7);
        }
        // A misspelt setting is an error, and so is the card of another model.
        write(&built_in.replace("min_headroom_mib = 256", "min_headrom_mib = 512"))?;
        assert!(ModelCard::of(id, &dir).is_err());
        write(built_in)?;
        assert!(ModelCard::of("another-model", &dir).is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
