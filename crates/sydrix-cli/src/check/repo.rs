//! What a model needs outside its own files: the entries for pi, a golden case, and the
//! calibration of the Neural Engine's graphs. The first two live in a source checkout of this
//! project; without one they cannot be looked at and are said to be unknown.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::Item;

/// The root of the source checkout that the command runs in or from, if any.
pub fn checkout() -> Option<PathBuf> {
    let starts = [
        std::env::current_dir().ok(),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf)),
    ];
    starts
        .into_iter()
        .flatten()
        .flat_map(|start| start.ancestors().map(Path::to_path_buf).collect::<Vec<_>>())
        .find(|dir| dir.join("configs/pi/models.json").is_file())
}

fn not_in_a_checkout(name: &'static str) -> Item {
    Item::todo(
        name,
        "not known: this is not run inside a source checkout of Sydrix_RT",
        &["run `sydrix check` from the checkout to see this"],
    )
}

fn read_json(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The entries of `configs/pi` for model `id`, whose card gives it a context of `window` tokens
/// (`tools/eval/test_pi_settings.py` holds the same rules, for every model at once).
pub fn pi_item(root: Option<&Path>, id: &str, window: u32) -> Item {
    let Some(root) = root else {
        return not_in_a_checkout("pi entries");
    };
    let models = read_json(&root.join("configs/pi/models.json"));
    let settings = read_json(&root.join("configs/pi/settings.json"));
    let (models, settings) = match (models, settings) {
        (Ok(m), Ok(s)) => (m, s),
        (Err(e), _) | (_, Err(e)) => return Item::fail("pi entries", e, &[]),
    };
    let entry = models["providers"]["sydrix"]["models"]
        .as_array()
        .and_then(|all| all.iter().find(|m| m["id"] == id));
    let compaction = &settings["compaction"]["modelOverrides"][format!("sydrix/{id}")];
    let add = [
        "add the model to configs/pi/models.json: id, name, contextWindow (the card's \
         max_context), maxTokens, reasoning",
        "add compaction.modelOverrides[\"sydrix/<id>\"] to configs/pi/settings.json (reserveTokens \
         above maxTokens, development-plan.md 3.3)",
    ];
    match entry {
        None => Item::todo(
            "pi entries",
            format!("no entry for {id} in configs/pi/models.json"),
            &add,
        ),
        Some(entry) if entry["contextWindow"] != window => Item::fail(
            "pi entries",
            format!(
                "pi's contextWindow for {id} is {}, the card gives {window}: pi would compact at \
                 the wrong point",
                entry["contextWindow"]
            ),
            &["make configs/pi/models.json and the card's [profiles.dedicated] max_context agree"],
        ),
        Some(_) if compaction.is_null() => Item::todo(
            "pi entries",
            format!("configs/pi/models.json has {id}, configs/pi/settings.json has no compaction"),
            &add[1..],
        ),
        Some(_) => Item::ok(
            "pi entries",
            format!("models.json and settings.json have {id} (window {window})"),
        ),
    }
}

/// The golden cases of a model: a file in `tests/golden` made from the same GGUF repo, and the
/// template parity cases of its chat format.
pub fn golden_item(
    root: Option<&Path>,
    gguf_repo: Option<&str>,
    chat_format: Option<&str>,
) -> Item {
    let Some(root) = root else {
        return not_in_a_checkout("golden case");
    };
    let dir = root.join("tests/golden");
    let model_cases: Vec<String> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "toml"))
        .filter(|e| {
            std::fs::read_to_string(e.path())
                .ok()
                .and_then(|t| t.parse::<toml::Table>().ok())
                .and_then(|t| {
                    t.get("model")?
                        .get("gguf")?
                        .get("hf")?
                        .as_str()
                        .map(str::to_string)
                })
                .zip(gguf_repo)
                .is_some_and(|(hf, repo)| hf == repo)
        })
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    // Template parity cases are per model; each file says which chat format it is for.
    let chat_cases: Vec<String> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.starts_with("chat-") && name.ends_with(".json")
        })
        .filter(|e| {
            std::fs::read_to_string(e.path())
                .ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .and_then(|v| v["chat_format"].as_str().map(str::to_string))
                .zip(chat_format)
                .is_some_and(|(has, wanted)| has == wanted)
        })
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    let chat = chat_format.filter(|_| !chat_cases.is_empty());
    match (model_cases.is_empty(), chat) {
        (false, Some(f)) => Item::ok(
            "golden case",
            format!(
                "{} and {} (chat format {f}) in tests/golden",
                model_cases.join(", "),
                chat_cases.join(", ")
            ),
        ),
        (false, None) => Item::todo(
            "golden case",
            format!(
                "{} in tests/golden, but no chat-*.json that says this chat_format",
                { model_cases.join(", ") }
            ),
            &["scripts/dev chat-golden tests/golden/chat-<model>.json (extending.md 2.1, step 6)"],
        ),
        (true, _) => Item::todo(
            "golden case",
            match gguf_repo {
                Some(repo) => format!("no file in tests/golden is made from {repo}"),
                None => "the model does not say which repo it comes from".to_string(),
            },
            &["scripts/dev golden tests/golden/<model>.toml (extending.md 2.1, step 5)"],
        ),
    }
}

/// Where the calibration of a model is.
pub fn calibration_dir(home: &Path, chip: &str, model_id: &str) -> PathBuf {
    home.join("calib").join(chip).join(model_id)
}

/// The schedule of the model's file `stem`.sdx (docs/specs/schedule.md); null if there is none.
fn schedule_of(calib_dir: &Path, stem: &str) -> (PathBuf, Value) {
    let file = calib_dir.join(format!("{stem}.schedule.json"));
    let schedule = std::fs::read(&file)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    (file, schedule.unwrap_or_default())
}

/// Whether somebody has measured on this machine how the GPU runs the model fastest.
pub fn schedule_item(calib_dir: &Path, stem: &str, sdx: &Path) -> Item {
    let (file, schedule) = schedule_of(calib_dir, stem);
    if schedule["sections"]
        .as_object()
        .is_some_and(|s| !s.is_empty())
    {
        return Item::ok("GPU schedule", file.display().to_string());
    }
    Item::todo(
        "GPU schedule",
        "none: the GPU runs the model by the engine's defaults, which suit other models",
        &[&format!(
            "scripts/dev tune-gpu {}  (some minutes, before ane-calibrate)",
            sdx.display()
        )],
    )
}

/// Whether the model has graphs for the Neural Engine on this machine: in its schedule, or as
/// before that in a folder for every framework and width of the weights, such as `coreml-8bit`.
pub fn calibration_item(calib_dir: &Path, stem: &str, model_id: &str) -> Item {
    let (file, schedule) = schedule_of(calib_dir, stem);
    if schedule["neural_engine"].is_object() {
        return Item::ok("calibration", format!("graphs by {}", file.display()));
    }
    let has_graphs = |set: &Path| {
        ["products.json", "manifest.json"]
            .iter()
            .any(|f| set.join(f).is_file())
    };
    let mut sets: Vec<PathBuf> = std::fs::read_dir(calib_dir.join("ane").join(stem))
        .into_iter()
        .flatten()
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|set| has_graphs(set))
        .collect();
    sets.sort();
    if let Some(set) = sets.first() {
        return Item::ok("calibration", format!("graphs in {}", set.display()));
    }
    Item::todo(
        "calibration",
        "no graphs for the Neural Engine: the GPU does all the work",
        &[&format!(
            "scripts/dev ane-calibrate {model_id}  (works for any model)"
        )],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::check::Level;

    fn checkout_with(name: &str, models: &str, settings: &str) -> anyhow::Result<PathBuf> {
        let root = std::env::temp_dir().join(format!("sydrix-repo-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("configs/pi"))?;
        std::fs::create_dir_all(root.join("tests/golden"))?;
        std::fs::write(root.join("configs/pi/models.json"), models)?;
        std::fs::write(root.join("configs/pi/settings.json"), settings)?;
        Ok(root)
    }

    const MODELS: &str = r#"{"providers":{"sydrix":{"models":[
        {"id":"a","contextWindow":16384},{"id":"b","contextWindow":8192}]}}}"#;
    const SETTINGS: &str = r#"{"compaction":{"modelOverrides":{"sydrix/a":{"reserveTokens":1}}}}"#;

    #[test]
    fn pi_entries_must_exist_and_agree_with_the_card() -> anyhow::Result<()> {
        let root = checkout_with("pi", MODELS, SETTINGS)?;
        let level = |id, window| pi_item(Some(&root), id, window).level;
        assert_eq!(level("a", 16384), Level::Ok);
        assert_eq!(level("a", 32768), Level::Fail);
        assert_eq!(level("b", 8192), Level::Todo); // no compaction entry
        assert_eq!(level("c", 8192), Level::Todo); // no entry at all
        assert_eq!(pi_item(None, "a", 1).level, Level::Todo);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn a_golden_case_is_found_by_the_repo_it_was_made_from() -> anyhow::Result<()> {
        let root = checkout_with("golden", MODELS, SETTINGS)?;
        let golden = root.join("tests/golden");
        std::fs::write(
            golden.join("a-q8_0.toml"),
            "[model]\nid = \"a-q8_0\"\n[model.gguf]\nhf = \"Org/A-GGUF\"\n",
        )?;
        let item = |repo, format| golden_item(Some(&root), repo, format);
        assert_eq!(item(Some("Org/A-GGUF"), Some("qwen3")).level, Level::Todo);
        // Cases are found by the format they say, not by their name.
        std::fs::write(
            golden.join("chat-other.json"),
            "{\"chat_format\": \"ling\"}",
        )?;
        assert_eq!(item(Some("Org/A-GGUF"), Some("qwen3")).level, Level::Todo);
        std::fs::write(golden.join("chat-a.json"), "{\"chat_format\": \"qwen3\"}")?;
        assert_eq!(item(Some("Org/A-GGUF"), Some("qwen3")).level, Level::Ok);
        assert_eq!(item(Some("Org/B-GGUF"), Some("qwen3")).level, Level::Todo);
        assert_eq!(item(None, None).level, Level::Todo);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn calibration_is_in_the_schedule_or_next_to_the_graphs() -> anyhow::Result<()> {
        let home = std::env::temp_dir().join(format!("sydrix-calib-{}", std::process::id()));
        let dir = calibration_dir(&home, "chip", "m");
        let sdx = Path::new("models/m/q4_k_m.sdx");
        let levels = || {
            (
                schedule_item(&dir, "q4_k_m", sdx).level,
                calibration_item(&dir, "q4_k_m", "m").level,
            )
        };
        assert_eq!(levels(), (Level::Todo, Level::Todo));
        // Where it was before schedules had room for it.
        let graphs = dir.join("ane/q4_k_m");
        let set = graphs.join("coreml-8bit");
        std::fs::create_dir_all(&set)?;
        std::fs::write(graphs.join("plan-products.json"), "{}")?; // the record, no graphs
        assert_eq!(levels(), (Level::Todo, Level::Todo));
        std::fs::write(set.join("products.json"), "{}")?;
        assert_eq!(levels(), (Level::Todo, Level::Ok));
        std::fs::remove_dir_all(graphs)?;

        let schedule = dir.join("q4_k_m.schedule.json");
        std::fs::write(&schedule, r#"{"sections": {}, "neural_engine": {}}"#)?;
        assert_eq!(levels(), (Level::Todo, Level::Ok));
        std::fs::write(
            &schedule,
            r#"{"sections": {"passes": {"side_by_side": 0}}}"#,
        )?;
        assert_eq!(levels(), (Level::Ok, Level::Todo));
        std::fs::write(&schedule, "{")?; // the engine ignores it as well
        assert_eq!(levels(), (Level::Todo, Level::Todo));
        std::fs::remove_dir_all(home)?;
        Ok(())
    }
}
