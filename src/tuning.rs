//! The tuning values this Provider declares to the Runtime
//! (`govern-provider-tuning-and-host-memory`, decisions P4 and P8; task 3.4).
//!
//! The migration goes one group at a time: the sizes first, then the counts,
//! then the modes and switches (`tuning-inventory.md`). This module declares all
//! three groups. Each value keeps its environment variable, with its present
//! name and meaning, as the override that comes after the Runtime's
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
//!
//! One difference from the readers that came before the shared parser, accepted
//! for the modes and the switches: the parser trims a text and matches a mode
//! without regard to case, so a padded or differently-cased text that names a
//! value (`MAGNETAR_CUDA_EXPERT_PRELOAD=" 1"`, `MAGNETAR_CUDA_EXPERT_TENSOR_CORES=1X2`)
//! now reads as that value, where the readers took it for off or for the default.
//! Every other text keeps its effective value: unset, blank, a text that names a
//! value exactly, and a text that names none (the default).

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

/// How a prompt hints the tables of the layers after its own, one of
/// `always`, `adaptive` and `off`: `MAGNETAR_CUDA_EXPERT_LOOKAHEAD`.
pub(crate) const EXPERT_LOOKAHEAD: &str = "expert_lookahead";

/// The tile of the experts' int8 Tensor Core matmuls, one of `0` (off), `1x1`,
/// `1x2` and `2x2`: `MAGNETAR_CUDA_EXPERT_TENSOR_CORES`. With no value the tile
/// is chosen by the size of the launch.
pub(crate) const EXPERT_TENSOR_CORES: &str = "expert_tensor_cores";

/// Whether a prompt's layers load their experts while the host waits for the
/// router: `MAGNETAR_CUDA_EXPERT_PRELOAD`. Off by default.
pub(crate) const EXPERT_PRELOAD: &str = "expert_preload";

/// Whether the packed projections of a long prompt run on int8 products:
/// `MAGNETAR_CUDA_INT8_PROJECTIONS`. Off by default.
pub(crate) const INT8_PROJECTIONS: &str = "int8_projections";

/// Whether the one-token grouped launch of a cache not told otherwise sends the
/// experts already on the Device first: `MAGNETAR_CUDA_HITS_FIRST`. Off by default.
pub(crate) const HITS_FIRST: &str = "hits_first";

/// Whether the expert ranking a Model Component serves, offered by the Runtime, seeds the expert
/// arena: `MAGNETAR_CUDA_EXPERT_PRIORS`. Off by default (the measured gain was under the rule's
/// threshold); a ranking set by a harness wins over it.
pub(crate) const EXPERT_PRIORS: &str = "expert_priors";

/// Whether the routed-decode mode is asked for: `MAGNETAR_CUDA_ROUTED_DECODE`.
/// Off by default; it also needs eager module loading to start.
pub(crate) const ROUTED_DECODE: &str = "routed_decode";

/// The sizes, counts, modes and switches this Provider declares, with the bounds
/// the code accepts today: any byte count for the arena, any MiB count that does
/// not overflow once shifted to bytes for the tier, any count for the others.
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
        mode(
            EXPERT_LOOKAHEAD,
            "MAGNETAR_CUDA_EXPERT_LOOKAHEAD",
            &["always", "adaptive", "off"],
            Some("adaptive"),
        ),
        mode(
            EXPERT_TENSOR_CORES,
            crate::kernels::EXPERT_TENSOR_CORES_ENV,
            &["0", "1x1", "1x2", "2x2"],
            None,
        ),
        switch(EXPERT_PRELOAD, "MAGNETAR_CUDA_EXPERT_PRELOAD"),
        switch(INT8_PROJECTIONS, "MAGNETAR_CUDA_INT8_PROJECTIONS"),
        switch(HITS_FIRST, "MAGNETAR_CUDA_HITS_FIRST"),
        switch(ROUTED_DECODE, "MAGNETAR_CUDA_ROUTED_DECODE"),
        switch(EXPERT_PRIORS, "MAGNETAR_CUDA_EXPERT_PRIORS"),
    ]
}

/// A mode among `modes` and its default.
fn mode(
    name: &'static str,
    environment: &'static str,
    modes: &'static [&'static str],
    default: Option<&'static str>,
) -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name,
        environment: Some(environment),
        kind: ProviderTuningKind::Mode { modes },
        default: default.map(|mode| ProviderTuningValue::Mode(mode.to_owned())),
    }
}

/// A switch, off by default.
fn switch(name: &'static str, environment: &'static str) -> ProviderTuningDeclaration {
    ProviderTuningDeclaration {
        name,
        environment: Some(environment),
        kind: ProviderTuningKind::Switch,
        default: Some(ProviderTuningValue::Switch(false)),
    }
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

    /// How a prompt hints the tables of the layers ahead: `always`, `adaptive`
    /// or `off`, in the declared spelling.
    pub(crate) fn expert_lookahead(&self) -> &str {
        self.tuning.mode(EXPERT_LOOKAHEAD).unwrap_or("adaptive")
    }

    /// The tile of the experts' Tensor Core matmuls (`0`, `1x1`, `1x2` or
    /// `2x2`); `None` when the launch's size chooses it.
    pub(crate) fn expert_tensor_cores(&self) -> Option<&str> {
        self.tuning.mode(EXPERT_TENSOR_CORES)
    }

    /// Whether a prompt's layers preload their experts.
    pub(crate) fn expert_preload(&self) -> bool {
        self.tuning.switch(EXPERT_PRELOAD).unwrap_or(false)
    }

    /// Whether a long prompt's packed projections run on int8 products.
    pub(crate) fn int8_projections(&self) -> bool {
        self.tuning.switch(INT8_PROJECTIONS).unwrap_or(false)
    }

    /// Whether a cache not told otherwise launches the resident experts first.
    pub(crate) fn hits_first(&self) -> bool {
        self.tuning.switch(HITS_FIRST).unwrap_or(false)
    }

    /// Whether the routed-decode mode is asked for.
    pub(crate) fn routed_decode(&self) -> bool {
        self.tuning.switch(ROUTED_DECODE).unwrap_or(false)
    }

    /// Whether an offered expert ranking seeds the expert arena.
    pub(crate) fn expert_priors(&self) -> bool {
        self.tuning.switch(EXPERT_PRIORS).unwrap_or(false)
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
        let tile = self.expert_tensor_cores().unwrap_or("by launch size");
        let on = |value: bool| if value { "on" } else { "off" };
        format!(
            "cuda tuning: {EXPERT_CACHE_BYTES} {cache} ({}), {EXPERT_HOST_TIER_MIB} {} MiB ({}), \
             {EXPERT_RING_SLOTS} {} ({}), {EXPERT_READERS} {readers} ({}), \
             {PROMPT_READERS} {} ({}), {PACKED_MATMUL_MAX_ROWS} {} ({}), \
             {ROUTED_STUCK_SECONDS} {} ({}), {ROUTED_LOOKAHEAD} {} ({}), \
             {EXPERT_LOOKAHEAD} {} ({}), {EXPERT_TENSOR_CORES} {tile} ({}), \
             {EXPERT_PRELOAD} {} ({}), {INT8_PROJECTIONS} {} ({}), {HITS_FIRST} {} ({}), \
             {ROUTED_DECODE} {} ({}), {EXPERT_PRIORS} {} ({})",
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
            self.expert_lookahead(),
            self.source(EXPERT_LOOKAHEAD),
            self.source(EXPERT_TENSOR_CORES),
            on(self.expert_preload()),
            self.source(EXPERT_PRELOAD),
            on(self.int8_projections()),
            self.source(INT8_PROJECTIONS),
            on(self.hits_first()),
            self.source(HITS_FIRST),
            on(self.routed_decode()),
            self.source(ROUTED_DECODE),
            on(self.expert_priors()),
            self.source(EXPERT_PRIORS),
        )
    }
}

#[cfg(test)]
mod tests;
