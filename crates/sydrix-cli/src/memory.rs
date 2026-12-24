//! What a memory estimate means for starting a model: shared by `sydrix mem` and `sydrix check`,
//! so that both say the same about the same numbers.

/// Whether the model can be started with what the system has now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Fits,
    /// Not now; `serve` and `run` first try to squeeze `short` out of idle programs, which they
    /// may do up to `most`.
    Squeeze {
        short: u64,
        most: u64,
    },
    /// Not even then.
    Short {
        short: u64,
    },
    /// Never on this Mac: what the model cannot run without, even with no context at all, is more
    /// than a model may hold here (the profile's budget, which MemoryLedger admits against as
    /// `profile_remaining`, whatever else is closed).
    Never {
        needed: u64,
        budget: u64,
    },
}

/// The estimate's verdict. `squeeze_mib` is the card's `squeeze_mib` for the profile.
pub fn verdict(plan: &sydrix::MemoryPlan, squeeze_mib: u32) -> Verdict {
    let most = u64::from(squeeze_mib) << 20;
    // The Neural Engine's graphs are optional: they take what is left, and the verdict is about
    // what the model cannot run without.
    let essential = essential_bytes(plan);
    let short = essential.saturating_sub(plan.available_bytes);
    let fixed = plan.weight_bytes + plan.activations_bytes;
    if plan.fits {
        Verdict::Fits
    } else if fixed > plan.profile_budget_bytes {
        Verdict::Never {
            needed: fixed,
            budget: plan.profile_budget_bytes,
        }
    } else if short <= most && essential <= plan.profile_budget_bytes {
        Verdict::Squeeze { short, most }
    } else {
        Verdict::Short { short }
    }
}

/// What the model cannot run without: everything but the Neural Engine's graphs.
pub fn essential_bytes(plan: &sydrix::MemoryPlan) -> u64 {
    plan.total_bytes.saturating_sub(plan.neural_engine_bytes)
}

pub fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

pub fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// A size for a person: GiB, or MiB below one GiB.
pub fn size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.2} GiB", gib(bytes))
    } else {
        format!("{:.1} MiB", mib(bytes))
    }
}

impl Verdict {
    /// One line for a person.
    pub fn describe(self) -> String {
        match self {
            Self::Fits => "FITS".to_string(),
            Self::Squeeze { short, most } => format!(
                "SHORT BY {:.2} GiB; serve and run first try to squeeze that out of idle programs \
                 (at most {:.2} GiB)",
                gib(short),
                gib(most)
            ),
            Self::Short { short } => format!("DOES NOT FIT, short by {:.2} GiB", gib(short)),
            Self::Never { needed, budget } => format!(
                "CANNOT FIT on this Mac, however much is closed: the weights and activations \
                 alone take {:.2} GiB and a model may hold {:.2} GiB here",
                gib(needed),
                gib(budget)
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(fits: bool, total_gib: u64, ane_gib: u64, available_gib: u64) -> sydrix::MemoryPlan {
        sydrix::MemoryPlan {
            max_context: 0,
            fit_context: 0,
            model_context_length: 0,
            weight_bytes: 0,
            state_bytes: 0,
            state_bytes_per_token: 0,
            activations_bytes: 0,
            total_bytes: total_gib << 30,
            available_bytes: available_gib << 30,
            profile_budget_bytes: 10 << 30,
            system_reclaimable_bytes: 0,
            headroom_bytes: 0,
            fits,
            pressure: sydrix::MemoryPressure::Normal,
            neural_engine_bytes: ane_gib << 30,
        }
    }

    #[test]
    fn the_neural_engine_does_not_decide_and_squeezing_has_a_limit() {
        assert_eq!(verdict(&plan(true, 6, 1, 8), 0), Verdict::Fits);
        // 6 GiB without the Neural Engine, 4 available: 2 short, and 3 may be squeezed out.
        let squeeze = verdict(&plan(false, 7, 1, 4), 3072);
        assert_eq!(
            squeeze,
            Verdict::Squeeze {
                short: 2 << 30,
                most: 3 << 30
            }
        );
        assert_eq!(
            verdict(&plan(false, 7, 1, 4), 1024),
            Verdict::Short { short: 2 << 30 }
        );
        // More than the profile's budget cannot be squeezed into it.
        assert_eq!(
            verdict(&plan(false, 12, 0, 11), 4096),
            Verdict::Short { short: 1 << 30 }
        );
    }

    #[test]
    fn a_model_whose_weights_exceed_the_budget_never_fits() {
        // Weights above the budget: closing programs cannot help.
        let mut never = plan(false, 6, 0, 2);
        never.weight_bytes = 5 << 30;
        never.activations_bytes = 300 << 20;
        never.profile_budget_bytes = 4 << 30;
        assert!(matches!(verdict(&never, 4096), Verdict::Never { .. }));
        // The same weights with a budget that holds them are only short (the context may be to
        // blame: the state is not part of what makes it hopeless).
        never.profile_budget_bytes = 10 << 30;
        assert!(matches!(
            verdict(&never, 4096),
            Verdict::Squeeze { .. } | Verdict::Short { .. }
        ));
    }
}
