//! The tuning values this Provider declares to the Runtime
//! (`govern-provider-tuning-and-host-memory`, decisions P4 and P8; task 3.4).
//!
//! The migration goes one group at a time: the sizes first, then the counts,
//! then the modes and switches (`tuning-inventory.md`). This module declares the
//! sizes. Each value keeps its environment variable, with its present name and
//! meaning, as the override that comes after the Runtime's configuration.
//!
//! Each Device's kernels hold the values in force ([`TunedValues`]). Until the
//! Runtime hands its values over
//! ([`magnetar_provider_api::ProviderExecutionApi::apply_tuning`]), they are read
//! from the environment alone, as before the policy. A Provider used without a
//! Runtime (its own tests, a benchmark) keeps those. An environment text that
//! does not read as the value's kind is then the default, as it was. The
//! Runtime's resolution refuses that same text at load instead (P4), and the
//! error names the value and its source.

use std::collections::BTreeMap;

use magnetar_provider_api::{
    ProviderTuning, ProviderTuningDeclaration, ProviderTuningKind, ProviderTuningSource,
    ProviderTuningValue,
};

/// The bytes the expert arena (and the cache of the formats it does not hold)
/// may take on a Device: `MAGNETAR_CUDA_EXPERT_CACHE_BYTES`. With no value the
/// Provider computes it from the Device's free memory less a reserve.
pub(crate) const EXPERT_CACHE_BYTES: &str = "expert_cache_bytes";

/// The page-locked host tier of expert matrices, in MiB:
/// `MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB`. Zero, the default, is no tier.
pub(crate) const EXPERT_HOST_TIER_MIB: &str = "expert_host_tier_mib";

/// The sizes this Provider declares, with the bounds the code accepts today:
/// any byte count for the arena, and any MiB count that does not overflow
/// once shifted to bytes for the tier.
pub(crate) fn declarations() -> Vec<ProviderTuningDeclaration> {
    vec![
        ProviderTuningDeclaration {
            name: EXPERT_CACHE_BYTES,
            environment: Some("MAGNETAR_CUDA_EXPERT_CACHE_BYTES"),
            kind: ProviderTuningKind::Size {
                unit: "bytes",
                min: 0,
                max: u64::MAX,
            },
            default: None,
        },
        ProviderTuningDeclaration {
            name: EXPERT_HOST_TIER_MIB,
            environment: Some("MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB"),
            kind: ProviderTuningKind::Size {
                unit: "MiB",
                min: 0,
                max: u64::MAX >> 20,
            },
            default: Some(ProviderTuningValue::Integer(0)),
        },
    ]
}

/// The values in force on a Device, each with what set it.
#[derive(Clone, Debug)]
pub(crate) struct TunedValues {
    tuning: ProviderTuning,
    /// The variables whose text did not read as their value's kind, when the
    /// values come from the environment alone: those values are the default.
    unreadable: Vec<&'static str>,
}

impl TunedValues {
    /// The values the environment sets, as before the policy: a text that does
    /// not read as its kind, or that is out of bounds, gives the default.
    pub(crate) fn from_environment() -> Self {
        Self::from_variables(&|variable: &str| std::env::var(variable).ok())
    }

    fn from_variables(environment: &dyn Fn(&str) -> Option<String>) -> Self {
        let declarations = declarations();
        let none = BTreeMap::new();
        let unreadable: Vec<&'static str> = declarations
            .iter()
            .filter(|declared| {
                ProviderTuning::resolve("cuda", std::slice::from_ref(*declared), &none, environment)
                    .is_err()
            })
            .filter_map(|declared| declared.environment)
            .collect();
        let tuning = ProviderTuning::resolve("cuda", &declarations, &none, &|variable| {
            if unreadable.contains(&variable) {
                None
            } else {
                environment(variable)
            }
        })
        .expect("every value the environment cannot set was left to its default");
        Self { tuning, unreadable }
    }

    /// The values the Runtime resolved and handed over.
    pub(crate) fn from_runtime(tuning: &ProviderTuning) -> Self {
        Self {
            tuning: tuning.clone(),
            unreadable: Vec::new(),
        }
    }

    /// The arena's byte budget; `None` when the Provider computes it.
    pub(crate) fn expert_cache_bytes(&self) -> Option<u64> {
        self.tuning.integer(EXPERT_CACHE_BYTES)
    }

    /// The host tier asked for, in MiB.
    pub(crate) fn expert_host_tier_mib(&self) -> u64 {
        self.tuning.integer(EXPERT_HOST_TIER_MIB).unwrap_or(0)
    }

    /// What set `name`, as the load line prints it: `configuration`, the
    /// variable's name, `default`, or `default, <variable> unreadable`.
    pub(crate) fn source(&self, name: &str) -> String {
        let declared = declarations()
            .into_iter()
            .find(|declared| declared.name == name);
        match (self.tuning.source(name), declared) {
            (Some(ProviderTuningSource::Default), Some(declared))
                if declared
                    .environment
                    .is_some_and(|variable| self.unreadable.contains(&variable)) =>
            {
                format!(
                    "default, {} unreadable",
                    declared.environment.unwrap_or_default()
                )
            }
            (Some(source), _) => source.to_string(),
            (None, _) => "undeclared".to_owned(),
        }
    }

    /// One line with each value in force and its source (P6).
    pub(crate) fn line(&self) -> String {
        let cache = match self.expert_cache_bytes() {
            Some(bytes) => format!("{bytes} bytes"),
            None => "computed from the Device".to_owned(),
        };
        format!(
            "cuda tuning: {EXPERT_CACHE_BYTES} {cache} ({}), {EXPERT_HOST_TIER_MIB} {} MiB ({})",
            self.source(EXPERT_CACHE_BYTES),
            self.expert_host_tier_mib(),
            self.source(EXPERT_HOST_TIER_MIB),
        )
    }
}

#[cfg(test)]
mod tests;
