//! The tuning values this Provider declares to the Runtime
//! (`govern-provider-tuning-and-host-memory`, decisions P4 and P8; task 3.4).
//!
//! The migration goes one group at a time: the sizes first, then the counts,
//! then the modes and switches (`tuning-inventory.md`). This module declares the
//! sizes and the counts. Each value keeps its environment variable, with its
//! present name and meaning, as the override that comes after the Runtime's
//! configuration.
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

/// The buffers of the expert arena's ring: `MAGNETAR_CUDA_EXPERT_RING`. The arena
/// takes at least a wave of them.
pub(crate) const EXPERT_RING_SLOTS: &str = "expert_ring_slots";

/// The threads that read the misses of a decode step:
/// `MAGNETAR_CUDA_EXPERT_READERS`. With no value the Provider adapts them to the
/// storage; `0` is a thread for each miss of a wave.
pub(crate) const EXPERT_READERS: &str = "expert_readers";

/// The threads that read the experts of a prompt: `MAGNETAR_CUDA_PROMPT_READERS`.
/// Zero is the default.
pub(crate) const PROMPT_READERS: &str = "prompt_readers";

/// The rows up to which a matmul reads a packed weight as it is:
/// `MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS`. Zero is the default.
pub(crate) const PACKED_MATMUL_MAX_ROWS: &str = "packed_matmul_max_rows";

/// The seconds the executor waits for a routed stream to go idle before it takes
/// the wait as stuck: `MAGNETAR_CUDA_ROUTED_STUCK_SECONDS`. Zero is the default.
pub(crate) const ROUTED_STUCK_SECONDS: &str = "routed_stuck_seconds";

/// The routed layers the executor may queue beyond the waits the Device has
/// passed: `MAGNETAR_CUDA_ROUTED_LOOKAHEAD`. Zero leaves it unbounded.
pub(crate) const ROUTED_LOOKAHEAD: &str = "routed_lookahead";

/// The sizes and counts this Provider declares, with the bounds the code accepts
/// today: any byte count for the arena, any MiB count that does not overflow
/// once shifted to bytes for the tier, and any count for the others.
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
        count(
            EXPERT_RING_SLOTS,
            "MAGNETAR_CUDA_EXPERT_RING",
            "buffers",
            Some(crate::kernels::DEFAULT_RING as u64),
        ),
        count(
            EXPERT_READERS,
            "MAGNETAR_CUDA_EXPERT_READERS",
            "threads",
            None,
        ),
        count(
            PROMPT_READERS,
            "MAGNETAR_CUDA_PROMPT_READERS",
            "threads",
            Some(crate::kernels::DEFAULT_PROMPT_READERS as u64),
        ),
        count(
            PACKED_MATMUL_MAX_ROWS,
            "MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS",
            "rows",
            Some(crate::kernels::Q8_MATMUL_MAX_ROWS),
        ),
        count(
            ROUTED_STUCK_SECONDS,
            "MAGNETAR_CUDA_ROUTED_STUCK_SECONDS",
            "seconds",
            Some(crate::routed_server::STUCK_AFTER.as_secs()),
        ),
        count(
            ROUTED_LOOKAHEAD,
            "MAGNETAR_CUDA_ROUTED_LOOKAHEAD",
            "layers",
            Some(crate::routed_server::DEFAULT_LOOKAHEAD as u64),
        ),
    ]
}

/// A count of `unit` with any value from zero, and its default.
fn count(
    name: &'static str,
    environment: &'static str,
    unit: &'static str,
    default: Option<u64>,
) -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name,
        environment: Some(environment),
        kind: ProviderTuningKind::Count {
            unit,
            min: 0,
            max: u64::MAX,
        },
        default: default.map(ProviderTuningValue::Integer),
    }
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

    /// The buffers asked for the expert arena's ring, before the arena takes at
    /// least a wave of them.
    pub(crate) fn expert_ring_slots(&self) -> u64 {
        self.tuning
            .integer(EXPERT_RING_SLOTS)
            .unwrap_or(crate::kernels::DEFAULT_RING as u64)
    }

    /// The threads that read a decode step's misses; `None` when the Provider
    /// adapts them.
    pub(crate) fn expert_readers(&self) -> Option<u64> {
        self.tuning.integer(EXPERT_READERS)
    }

    /// The threads that read a prompt's experts; zero is the default.
    pub(crate) fn prompt_readers(&self) -> u64 {
        self.tuning
            .integer(PROMPT_READERS)
            .unwrap_or(crate::kernels::DEFAULT_PROMPT_READERS as u64)
    }

    /// The rows up to which a matmul reads a packed weight as it is; zero is the
    /// default.
    pub(crate) fn packed_matmul_max_rows(&self) -> u64 {
        self.tuning
            .integer(PACKED_MATMUL_MAX_ROWS)
            .unwrap_or(crate::kernels::Q8_MATMUL_MAX_ROWS)
    }

    /// The seconds before a routed stream's wait is taken as stuck; zero is the
    /// default.
    pub(crate) fn routed_stuck_seconds(&self) -> u64 {
        self.tuning
            .integer(ROUTED_STUCK_SECONDS)
            .unwrap_or(crate::routed_server::STUCK_AFTER.as_secs())
    }

    /// The routed layers the executor may queue ahead; zero is unbounded.
    pub(crate) fn routed_lookahead(&self) -> u64 {
        self.tuning
            .integer(ROUTED_LOOKAHEAD)
            .unwrap_or(crate::routed_server::DEFAULT_LOOKAHEAD as u64)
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
        let readers = match self.expert_readers() {
            Some(count) => count.to_string(),
            None => "adaptive".to_owned(),
        };
        format!(
            "cuda tuning: {EXPERT_CACHE_BYTES} {cache} ({}), {EXPERT_HOST_TIER_MIB} {} MiB ({}), \
             {EXPERT_RING_SLOTS} {} ({}), {EXPERT_READERS} {readers} ({}), \
             {PROMPT_READERS} {} ({}), {PACKED_MATMUL_MAX_ROWS} {} ({}), \
             {ROUTED_STUCK_SECONDS} {} ({}), {ROUTED_LOOKAHEAD} {} ({})",
            self.source(EXPERT_CACHE_BYTES),
            self.expert_host_tier_mib(),
            self.source(EXPERT_HOST_TIER_MIB),
            self.expert_ring_slots(),
            self.source(EXPERT_RING_SLOTS),
            self.source(EXPERT_READERS),
            self.prompt_readers(),
            self.source(PROMPT_READERS),
            self.packed_matmul_max_rows(),
            self.source(PACKED_MATMUL_MAX_ROWS),
            self.routed_stuck_seconds(),
            self.source(ROUTED_STUCK_SECONDS),
            self.routed_lookahead(),
            self.source(ROUTED_LOOKAHEAD),
        )
    }
}

#[cfg(test)]
mod tests;
