//! What the engine says about a `.sdx` file without loading it: whether it has a Block for every
//! layer, and how much memory loading the model and opening a session would take.

use std::path::Path;

use serde_json::Value;

use super::Item;
use crate::memory;

/// Every mixer and FFN kind the layers of an ArchDescriptor use, e.g.
/// `mixers gated_delta_net, gqa; ffns dense_swiglu`.
pub fn block_kinds(arch: &Value) -> String {
    let layers = match &arch["layers"] {
        Value::Object(o) => o.get("pattern").cloned().unwrap_or_default(),
        other => other.clone(),
    };
    let kinds = |role: &str| {
        let mut all: Vec<&str> = layers
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|l| l[role]["kind"].as_str())
            .collect();
        all.sort_unstable();
        all.dedup();
        all.join(", ")
    };
    format!("mixers {}; ffns {}", kinds("mixer"), kinds("ffn"))
}

/// The layers' Block kinds, said before the engine is asked about them.
pub fn kinds_item(arch: &Value) -> Item {
    Item::ok(
        "blocks",
        format!(
            "{}\n`sydrix check` asks the engine whether it has a Block for each",
            block_kinds(arch)
        ),
    )
}

/// What to ask for.
pub struct Ask<'a> {
    pub sdx: &'a Path,
    pub arch: &'a Value,
    /// Tokens of context to size the session for, and whether fewer may do (as `serve` has it).
    pub context: u32,
    pub allow_clamp: bool,
    /// The card's `squeeze_mib` for the profile, or 0.
    pub squeeze_mib: u32,
    pub ane: sydrix::AneWeights,
}

/// The engine's answer as `blocks` and `memory` items.
pub fn items(ask: &Ask, options: &sydrix::RuntimeOptions) -> Vec<Item> {
    let runtime = match sydrix::Runtime::new(options) {
        Ok(rt) => rt,
        Err(e) => {
            return vec![Item::todo(
                "blocks",
                format!("not asked: the engine cannot start here ({e})"),
                &["run this on an Apple silicon Mac, where the engine can ask its Blocks"],
            )];
        }
    };
    let plan = runtime.estimate_memory(
        ask.sdx,
        &sydrix_server::worker::load_options(ask.ane, false),
        &sydrix::SessionOptions {
            max_context: ask.context,
            allow_clamp_context: ask.allow_clamp,
            ..Default::default()
        },
    );
    match plan {
        Err(e) => vec![refusal(&e.to_string(), ask.arch)],
        Ok(plan) => vec![
            Item::ok(
                "blocks",
                format!(
                    "the engine has a Block for every layer ({})",
                    block_kinds(ask.arch)
                ),
            ),
            memory_item(&plan, ask),
        ],
    }
}

/// What the engine refused, and what to do about it.
fn refusal(message: &str, arch: &Value) -> Item {
    if message.contains("no Block implements") {
        return Item::fail(
            "blocks",
            format!("{message}\nthe model uses {}", block_kinds(arch)),
            &[
                "write the Block: docs/dev/extending.md section 2.1, steps 1 to 4 (the formula \
                 goes into docs/specs/arch-descriptor.md first; one row in kMixers / kFfns of \
                 engine/src/blocks/registry.cpp)",
                "the layers that use it are listed in the header's arch.layers",
            ],
        );
    }
    Item::fail(
        "blocks",
        format!("the engine refuses the model: {message}"),
        &[
            "the Blocks bind weights by the canonical names of docs/specs/arch-descriptor.md \
             section 5: the plan of the family module (crates/sydrix-convert/src/arch/) must \
             write those names and shapes",
        ],
    )
}

fn memory_item(plan: &sydrix::MemoryPlan, ask: &Ask) -> Item {
    memory_item_of(plan, ask.squeeze_mib)
}

fn memory_item_of(plan: &sydrix::MemoryPlan, squeeze_mib: u32) -> Item {
    let verdict = memory::verdict(plan, squeeze_mib);
    let engine = if plan.neural_engine_bytes == 0 {
        String::new()
    } else {
        format!(
            ", Neural Engine {:.1} MiB",
            memory::mib(plan.neural_engine_bytes)
        )
    };
    let text = if plan.fit_context == 0 {
        // No context fits, so the numbers of a context would only confuse.
        format!(
            "weights {:.2} GiB, activations {:.1} MiB{engine}\nwithout any context {:.2} GiB, \
             {:.2} GiB available now: {}\nnot even one token of context fits",
            memory::gib(plan.weight_bytes),
            memory::mib(plan.activations_bytes),
            memory::gib(plan.weight_bytes + plan.activations_bytes),
            memory::gib(plan.available_bytes),
            verdict.describe(),
        )
    } else {
        format!(
            "weights {:.2} GiB, activations {:.1} MiB, state {:.2} GiB for {} tokens \
             ({:.1} KiB per token){engine}\ntotal {:.2} GiB, {:.2} GiB available now: {}\n\
             {} of the model's {} tokens fit",
            memory::gib(plan.weight_bytes),
            memory::mib(plan.activations_bytes),
            memory::gib(plan.state_bytes),
            plan.max_context,
            plan.state_bytes_per_token as f64 / 1024.0,
            memory::gib(plan.total_bytes),
            memory::gib(plan.available_bytes),
            verdict.describe(),
            plan.fit_context,
            plan.model_context_length,
        )
    };
    match verdict {
        memory::Verdict::Fits => Item::ok("memory", text),
        memory::Verdict::Never { .. } => Item::fail(
            "memory",
            text,
            &[
                "take a smaller model or a smaller quant: more free memory cannot help, and the \
                 weights need not be downloaded",
            ],
        ),
        _ => Item::todo(
            "memory",
            text,
            &[
                "free memory (close programs), lower the context with --ctx, or take a smaller \
                 quant",
            ],
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::Level;
    use super::*;
    use serde_json::json;

    #[test]
    fn kinds_are_listed_once_for_a_pattern_or_a_list() {
        let layer = |m: &str| json!({"mixer": {"kind": m}, "ffn": {"kind": "dense_swiglu"}});
        let pattern = json!({"layers": {"pattern": [layer("gqa"), layer("kda")], "repeat": 3}});
        let list = json!({"layers": [layer("gqa"), layer("gqa")]});
        assert_eq!(block_kinds(&pattern), "mixers gqa, kda; ffns dense_swiglu");
        assert_eq!(block_kinds(&list), "mixers gqa; ffns dense_swiglu");
        // A layer without a mixer or without an FFN is allowed.
        let part = json!({"layers": [{"mixer": {"kind": "mamba2"}}, {"ffn": {"kind": "moe"}}]});
        assert_eq!(block_kinds(&part), "mixers mamba2; ffns moe");
    }

    fn plan(weights_gib: u64, budget_gib: u64, available_gib: u64, fit: u32) -> sydrix::MemoryPlan {
        sydrix::MemoryPlan {
            max_context: if fit == 0 { 0 } else { 16384 },
            fit_context: fit,
            model_context_length: 262_144,
            weight_bytes: weights_gib << 30,
            state_bytes: 200 << 20,
            state_bytes_per_token: 12_288,
            activations_bytes: 100 << 20,
            total_bytes: (weights_gib << 30) + (300 << 20),
            available_bytes: available_gib << 30,
            profile_budget_bytes: budget_gib << 30,
            system_reclaimable_bytes: 0,
            headroom_bytes: 0,
            fits: false,
            pressure: sydrix::MemoryPressure::Normal,
            neural_engine_bytes: 0,
        }
    }

    #[test]
    fn a_model_that_cannot_fit_here_fails_and_one_that_does_not_fit_now_is_a_todo() {
        // Weights above what a model may hold here: closing programs cannot help.
        let never = memory_item_of(&plan(5, 4, 3, 0), 2048);
        assert_eq!(never.level, Level::Fail);
        assert!(never.text.contains("CANNOT FIT on this Mac"));
        assert!(never.next[0].contains("smaller"));
        // The same weights in a budget that holds them, with little free now.
        let now = memory_item_of(&plan(5, 10, 3, 0), 2048);
        assert_eq!(now.level, Level::Todo);
        assert!(now.next[0].contains("close programs"));
    }

    #[test]
    fn when_nothing_fits_it_says_so_once_and_leaves_out_the_context() {
        let item = memory_item_of(&plan(5, 10, 3, 0), 0);
        assert!(item.text.contains("not even one token of context fits"));
        assert!(!item.text.contains("for 0 tokens"));
        assert!(!item.text.contains("0 of the model's"));
        let some = memory_item_of(&plan(5, 10, 3, 4096), 0);
        assert!(some.text.contains("4096 of the model's 262144 tokens fit"));
    }

    #[test]
    fn a_missing_block_says_what_to_write() {
        let arch = json!({"layers": [{"mixer": {"kind": "mamba2"}}]});
        let item = refusal(r#"no Block implements mixer kind "mamba2""#, &arch);
        assert_eq!(item.level, Level::Fail);
        assert!(item.text.contains("mixers mamba2"));
        assert!(item.next.iter().any(|n| n.contains("kMixers")));
    }
}
