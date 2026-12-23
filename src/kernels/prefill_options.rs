//! The settings of the prefill that the 4K prompt is measured against, each the Device's tuning
//! value (`crate::tuning`, with its environment variable as the override) or set by a caller
//! between two runs of one process (a test that compares them in turn, in the
//! same job, on the same drive): how a prompt's experts reach the Device (the first two), and how
//! its mixers' packed projections are computed (the third).
//!
//! * **The preload** (the Device's `expert_preload`, which `MAGNETAR_CUDA_EXPERT_PRELOAD=1`
//!   overrides): while the host waits for the router's
//!   logits of a layer (the Device runs the mixer and the attention queued before it), the
//!   arena loads that layer's experts, all of them, from the loader's read-ahead buffers, on the
//!   copy stream. A prompt uses four experts in five of a layer, so the experts the router then
//!   chooses are on the Device already and the layer's own loop only launches. See
//!   [`super::ExpertCache::preload_layer`].
//! * **The readers a prompt's reads use** (the Device's `prompt_readers`, which
//!   `MAGNETAR_CUDA_PROMPT_READERS` overrides, 16 by default): the
//!   threads copying a layer's experts out of the loader's buffers into page-locked memory. The
//!   GPU runner's container is allowed three CPUs, and a copy of this kind is fastest at two or
//!   three threads and falls to 4 GB/s at eight (run 47452569289): sixteen readers at once are
//!   the pool's size, not what the memory gives.
//! * **The int8 projections** (the Device's `int8_projections`, which
//!   `MAGNETAR_CUDA_INT8_PROJECTIONS=1` overrides): a packed weight (the mixers'
//!   q/k/v, gate and output projections) over a long prompt is read as the int8 codes it is made
//!   of, one f32 scale a run of 32, against the prompt's activations quantized to int8 a run of 32
//!   as the decode step's are, on the Tensor Cores' `s8` products: the weight is the same value
//!   to the last bit, and the activations are rounded to 8 bits, where the two-bfloat16-term path
//!   rounds everything to 16. See [`super::CudaKernels::project_int8`].
//! * **The host tier** (`MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB`, off at zero): page-locked host
//!   memory that keeps the first expert matrices the arena reads, for good, and serves a later
//!   miss on them by a copy to the Device instead of a read of the drive. See
//!   [`super::host_tier`].
//! * **The rows up to which a matmul reads a packed weight as it is** (the Device's
//!   `packed_matmul_max_rows`, which `MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS` overrides, 64 by
//!   default): over it a matmul dequantizes the whole weight to f32 for the call (and
//!   transposes it), then multiplies on the Tensor Cores. That pays back over a long prompt and
//!   not over a short one: a prompt of 66 tokens spends 6.5 ms a layer in the mixer's projections
//!   on it, where one of 60 tokens spends none (run 48638046121). Read at each launch, so that a
//!   test can compare two values in one process.
//! * **Two terms for a long prompt's packed matmuls** (off by default;
//!   `MAGNETAR_CUDA_PACKED_PREFILL_TWO_TERMS=1` turns it on): over the rows above, a matmul (with
//!   no addend, a bias or a residual) and a gated matmul against packed weights of transposed
//!   `[k, n]` storage split each operand into two bfloat16 terms (`matmul_tcp_split2_kernel`,
//!   about 16 significant bits, three products) instead of three (`matmul_tcp_split3_kernel`,
//!   about 24 bits, six). Mistral 7B `Q4_K_M` on an RTX 3060 reaches its first token in 12.8 s
//!   instead of 22.9 s at 4,096 tokens, and in 2.39 s instead of 3.66 s at 512, with the same 64
//!   tokens and first-step logits within 2.1e-3 (run 51346478848). It is an option because it does
//!   not keep every greedy token, as a default must: over 48 texts of 600 tokens, the 128 tokens
//!   generated are the three-term ones on 39 with Mistral 7B `Q4_K_M`, 22 with Qwen2.5 0.5B
//!   `Q8_0` and 41 with Gemma 4 E2B `Q4_0`, the first one on all of them. The perplexity of the
//!   128 tokens that follow each text changes by -0.01 %, -0.16 % and +0.02 % (run 51367029693).
//!   `MAGNETAR_CUDA_PRECISE_PROJECTIONS=1` keeps three terms whatever this says. Read at
//!   each launch, so that a test can compare both in one process.
//! * **Int8 products for a long prompt's packed matmuls** (off by default;
//!   `MAGNETAR_CUDA_PACKED_PREFILL_INT8=1` turns it on): the same matmuls read the weight as its
//!   int8 codes against the prompt's activations rounded to int8, as the decode steps' and the
//!   short prompts' are ([`super::int8_prefill`]). It needs the int8 activations on, and
//!   `MAGNETAR_CUDA_PRECISE_PROJECTIONS=1` turns it off; what it does not take keeps the bfloat16
//!   terms above. Mistral 7B `Q4_K_M` reaches its first token in 6.8 s at 4,096 tokens and 0.79 s
//!   at 512. On the 48 texts above it keeps the 128 greedy tokens on 34 with Mistral, 15 with
//!   Qwen and 37 with Gemma, and the perplexity changes by -0.02 %, +0.45 % and +0.34 % (same
//!   run). Read at each launch.
//! * **The look-ahead** (the Device's `expert_lookahead`, which `MAGNETAR_CUDA_EXPERT_LOOKAHEAD`
//!   overrides: `adaptive`, the default, `always` or `off`): from a prompt of 64 tokens,
//!   `moe-experts` can hint every expert of the next two layers' tables to the loader, which reads
//!   them whole. That pays when a prompt uses most of them (a 4K one uses four in five); a prompt
//!   of 66 tokens uses a third, and the hint then reads the 35.6 GB of the tables at the drive's
//!   1.9 GB/s, 18.7 s, for the 9 GB it needs. `always` is that hint for every prompt of 64 tokens
//!   or more: 19.6 s to the first token at 74 tokens, 19.2 s at 135, 18.9 s at 260, against 2.4,
//!   7.2 and 11.7 s without it (run 48524658978); at 4K tokens the hint saves 10 s (19.1 s against
//!   29.5 s without). `adaptive` hints only when the previous layer of the prompt used
//!   [`LookAhead::COVERAGE_PERCENT`] percent of its experts, and, for a prompt's first layer, from
//!   [`LookAhead::PRIOR_TOKENS`] tokens: it took the better of the two at every size measured,
//!   from 60 to 4,019 tokens.

use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};

/// The readers a prompt's misses use when nothing says otherwise: a wave's worth.
pub(crate) const DEFAULT_PROMPT_READERS: usize = 16;

/// How a prompt's `moe-experts` decides to hint the tables of the layers after its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookAhead {
    /// Every prompt of 64 tokens or more hints every expert of the next layers.
    Always,
    /// Hints when the prompt's previous layer used most of its experts (the default).
    Adaptive,
    /// Never hints.
    Off,
}

impl LookAhead {
    /// The share of a layer's experts, in percent, the previous layer of a prompt must have used
    /// for [`LookAhead::Adaptive`] to hint the following ones. A whole-table read at the drive's
    /// sequential speed beats the reads of the experts a prompt needs, scattered, once the
    /// prompt needs about three in five of them.
    pub const COVERAGE_PERCENT: u64 = 60;
    /// The prompt tokens from which [`LookAhead::Adaptive`] hints a prompt's first layer, where
    /// no layer has shown the share yet: a 4K prompt uses 80 % of the experts and a prompt of
    /// 66 tokens 32 %.
    pub const PRIOR_TOKENS: u64 = 1024;

    /// Whether to hint the layers ahead of one whose prompt has `tokens` tokens (the caller has
    /// checked it is a prompt), given the percent of its experts the previous layer of the same
    /// prompt used (`None` for the prompt's first layer).
    pub(crate) fn hints(self, tokens: u64, previous_coverage: Option<u64>) -> bool {
        match self {
            LookAhead::Always => true,
            LookAhead::Off => false,
            LookAhead::Adaptive => match previous_coverage {
                Some(percent) => percent >= Self::COVERAGE_PERCENT,
                None => tokens >= Self::PRIOR_TOKENS,
            },
        }
    }

    /// The mode the Device's `expert_lookahead` value names (`always`, `adaptive`, `off`, without
    /// regard to case); anything else is the default, [`LookAhead::Adaptive`].
    pub(crate) fn from_mode(mode: &str) -> Self {
        match mode.trim().to_ascii_lowercase().as_str() {
            "always" => LookAhead::Always,
            "off" => LookAhead::Off,
            _ => LookAhead::Adaptive,
        }
    }

    pub(crate) fn code(self) -> u8 {
        match self {
            LookAhead::Always => 1,
            LookAhead::Adaptive => 2,
            LookAhead::Off => 3,
        }
    }

    /// The mode of a [`Self::code`]; any other code is the default.
    pub(crate) fn from_code(code: u8) -> Self {
        match code {
            1 => LookAhead::Always,
            3 => LookAhead::Off,
            _ => LookAhead::Adaptive,
        }
    }
}

/// The settings a caller made over the environment's.
struct Options {
    /// `0`: the environment decides; `1`: off; `2`: on.
    preload: AtomicU8,
    /// `0`: the environment decides.
    readers: AtomicUsize,
    /// `0`: the environment decides; `1`: off; `2`: on.
    int8: AtomicU8,
    /// `0`: the environment decides; `n + 1`: `n` MiB.
    host_tier: AtomicU64,
    /// `0`: the environment decides; else [`LookAhead::code`].
    look_ahead: AtomicU8,
    /// `0`: the environment decides; else the rows.
    packed_rows: AtomicU64,
    /// `0`: the environment decides; `1`: off; `2`: on.
    two_terms: AtomicU8,
    /// `0`: the environment decides; `1`: off; `2`: on.
    packed_int8: AtomicU8,
}

/// Stores a switch that `None` hands back to the environment.
fn set_switch(switch: &AtomicU8, on: Option<bool>) {
    let code = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    switch.store(code, Ordering::Relaxed);
}

/// A switch [`set_switch`] stored; `None` leaves the choice to the environment.
fn switch(switch: &AtomicU8) -> Option<bool> {
    match switch.load(Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

impl Options {
    const fn new() -> Self {
        Self {
            preload: AtomicU8::new(0),
            readers: AtomicUsize::new(0),
            int8: AtomicU8::new(0),
            host_tier: AtomicU64::new(0),
            look_ahead: AtomicU8::new(0),
            packed_rows: AtomicU64::new(0),
            two_terms: AtomicU8::new(0),
            packed_int8: AtomicU8::new(0),
        }
    }

    fn set(&self, preload: Option<bool>, readers: Option<usize>) {
        if let Some(on) = preload {
            self.preload
                .store(if on { 2 } else { 1 }, Ordering::Relaxed);
        }
        if let Some(count) = readers {
            self.readers.store(count, Ordering::Relaxed);
        }
    }

    fn set_int8(&self, on: Option<bool>) {
        if let Some(on) = on {
            self.int8.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        }
    }

    fn set_host_tier(&self, mib: Option<u64>) {
        if let Some(mib) = mib {
            self.host_tier
                .store(mib.saturating_add(1), Ordering::Relaxed);
        }
    }

    fn set_look_ahead(&self, mode: Option<LookAhead>) {
        if let Some(mode) = mode {
            self.look_ahead.store(mode.code(), Ordering::Relaxed);
        }
    }

    fn set_packed_rows(&self, rows: Option<u64>) {
        if let Some(rows) = rows {
            self.packed_rows.store(rows, Ordering::Relaxed);
        }
    }

    /// Unlike the other switches, `None` hands the choice back to the environment.
    fn set_two_terms(&self, on: Option<bool>) {
        set_switch(&self.two_terms, on);
    }

    /// `None` leaves the choice to the environment.
    fn two_terms(&self) -> Option<bool> {
        switch(&self.two_terms)
    }

    fn packed_rows(&self, environment: u64) -> u64 {
        match self.packed_rows.load(Ordering::Relaxed) {
            0 => environment,
            rows => rows,
        }
    }

    fn look_ahead(&self, environment: LookAhead) -> LookAhead {
        match self.look_ahead.load(Ordering::Relaxed) {
            1 => LookAhead::Always,
            2 => LookAhead::Adaptive,
            3 => LookAhead::Off,
            _ => environment,
        }
    }

    fn reset(&self) {
        self.look_ahead.store(0, Ordering::Relaxed);
        self.preload.store(0, Ordering::Relaxed);
        self.readers.store(0, Ordering::Relaxed);
        self.int8.store(0, Ordering::Relaxed);
        self.host_tier.store(0, Ordering::Relaxed);
        self.packed_rows.store(0, Ordering::Relaxed);
        self.two_terms.store(0, Ordering::Relaxed);
        self.packed_int8.store(0, Ordering::Relaxed);
    }

    fn host_tier(&self, environment: u64) -> u64 {
        match self.host_tier.load(Ordering::Relaxed) {
            0 => environment,
            mib => mib - 1,
        }
    }

    fn preload(&self, environment: bool) -> bool {
        match self.preload.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => environment,
        }
    }

    fn readers(&self, environment: usize) -> usize {
        match self.readers.load(Ordering::Relaxed) {
            0 => environment,
            count => count,
        }
    }

    fn int8(&self, environment: bool) -> bool {
        match self.int8.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => environment,
        }
    }
}

static OPTIONS: Options = Options::new();

/// Sets the prefill's options for the runs that follow, over the environment's: `None` leaves a
/// setting as it is, `Some` replaces it (`Some(0)` readers hands that choice back to the
/// environment).
pub fn set_prefill_options(preload: Option<bool>, readers: Option<usize>) {
    OPTIONS.set(preload, readers);
}

/// Sets whether the packed projections of a long prompt run on int8 products (the Device's
/// `int8_projections`, [`crate::tuning`]) for the runs that follow, over the Device's; `None`
/// leaves the setting as it is.
pub fn set_int8_projections(on: Option<bool>) {
    OPTIONS.set_int8(on);
}

/// Sets the host tier's size in MiB (`MAGNETAR_CUDA_EXPERT_HOST_TIER_MIB`) for the runs that
/// follow, over the environment's; `Some(0)` switches it off (what it holds stays allocated and
/// is served again when it is switched on), `None` leaves the setting as it is.
pub fn set_host_tier_mib(mib: Option<u64>) {
    OPTIONS.set_host_tier(mib);
}

/// Sets how a prompt hints the tables of the layers ahead (the Device's `expert_lookahead`,
/// [`crate::tuning`]) for the runs that follow, over the Device's; `None` leaves the setting as
/// it is.
pub fn set_look_ahead(mode: Option<LookAhead>) {
    OPTIONS.set_look_ahead(mode);
}

/// Sets the rows up to which a matmul reads a packed weight as it is
/// (`MAGNETAR_CUDA_PACKED_MATMUL_MAX_ROWS`) for the runs that follow, over the environment's;
/// `Some(0)` hands it back to the environment, `None` leaves the setting as it is.
pub fn set_packed_matmul_max_rows(rows: Option<u64>) {
    OPTIONS.set_packed_rows(rows);
}

/// Sets whether a long prompt's matmuls against packed weights take two bfloat16 terms of each
/// operand (`MAGNETAR_CUDA_PACKED_PREFILL_TWO_TERMS`) for the runs that follow, over the
/// environment's; `None` hands it back to the environment.
pub fn set_packed_prefill_two_terms(on: Option<bool>) {
    OPTIONS.set_two_terms(on);
}

/// Whether a long prompt's matmuls against packed weights take two bfloat16 terms:
/// [`set_packed_prefill_two_terms`]'s setting when it is set, else whether
/// `MAGNETAR_CUDA_PACKED_PREFILL_TWO_TERMS` is `1`.
pub(crate) fn packed_prefill_two_terms() -> bool {
    static ENVIRONMENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    OPTIONS.two_terms().unwrap_or_else(|| {
        *ENVIRONMENT.get_or_init(|| {
            std::env::var("MAGNETAR_CUDA_PACKED_PREFILL_TWO_TERMS").as_deref() == Ok("1")
        })
    })
}

/// Sets whether a long prompt's matmuls against packed weights run on int8 products
/// (`MAGNETAR_CUDA_PACKED_PREFILL_INT8`) for the runs that follow, over the environment's; `None`
/// hands it back to the environment.
pub fn set_packed_prefill_int8(on: Option<bool>) {
    set_switch(&OPTIONS.packed_int8, on);
}

/// Whether a long prompt's matmuls against packed weights run on int8 products:
/// [`set_packed_prefill_int8`]'s setting when it is set, else whether
/// `MAGNETAR_CUDA_PACKED_PREFILL_INT8` is `1`.
pub(crate) fn packed_prefill_int8() -> bool {
    static ENVIRONMENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    switch(&OPTIONS.packed_int8).unwrap_or_else(|| {
        *ENVIRONMENT.get_or_init(|| {
            std::env::var("MAGNETAR_CUDA_PACKED_PREFILL_INT8").as_deref() == Ok("1")
        })
    })
}

/// Hands every setting back to the environment.
pub fn reset_prefill_options() {
    OPTIONS.reset();
}

/// Whether a prompt's layers load their experts while the host waits for the router:
/// [`set_prefill_options`]'s preload when it is set, else `tuned`, the Device's `expert_preload`.
pub(crate) fn preload_enabled(tuned: bool) -> bool {
    OPTIONS.preload(tuned)
}

/// How a prompt hints the tables of the layers ahead of its own: [`set_look_ahead`]'s mode when
/// it is set, else `tuned`, the Device's `expert_lookahead` ([`LookAhead::from_mode`]).
pub(crate) fn look_ahead(tuned: LookAhead) -> LookAhead {
    OPTIONS.look_ahead(tuned)
}

/// Whether the packed projections of a long prompt run on int8 products:
/// [`set_int8_projections`]'s setting when it is set, else `tuned`, the Device's
/// `int8_projections`.
pub(crate) fn int8_projections_enabled(tuned: bool) -> bool {
    OPTIONS.int8(tuned)
}

/// The bytes of page-locked host memory the experts' tier may take (zero: no tier):
/// [`set_host_tier_mib`] when it is set, else `tuned_mib`, the Device's tuning value
/// (`expert_host_tier_mib`, [`crate::tuning`]).
pub(super) fn host_tier_bytes(tuned_mib: u64) -> u64 {
    OPTIONS.host_tier(tuned_mib) << 20
}

/// The host tier's size asked for now, in MiB, and what set it (for the load line of
/// `govern-provider-tuning-and-host-memory`, P6): [`set_host_tier_mib`], or the Device's tuning
/// value with its own source (the configuration, the environment, the default).
pub(crate) fn host_tier_setting(tuned: &crate::tuning::TunedValues) -> (u64, String) {
    match OPTIONS.host_tier.load(Ordering::Relaxed) {
        0 => (
            tuned.expert_host_tier_mib(),
            tuned.source(crate::tuning::EXPERT_HOST_TIER_MIB),
        ),
        mib => (mib - 1, "set_host_tier_mib".to_owned()),
    }
}

/// The threads a prompt's reads of the experts use, at least one: [`set_prefill_options`]'s
/// readers when they are set, else `tuned`, the Device's tuning value (`prompt_readers`,
/// [`crate::tuning`]) once zero is the default ([`prompt_readers_for`]).
pub(super) fn prompt_readers(tuned: usize) -> usize {
    OPTIONS.readers(tuned)
}

/// The threads a prompt reads with when the tuning value is `tuned`: zero is the default.
pub(crate) fn prompt_readers_for(tuned: u64) -> usize {
    if tuned == 0 {
        DEFAULT_PROMPT_READERS
    } else {
        usize::try_from(tuned).unwrap_or(usize::MAX)
    }
}

/// The rows up to which a matmul reads a packed weight as it is:
/// [`set_packed_matmul_max_rows`] when it is set, else `tuned`, the Device's tuning value
/// (`packed_matmul_max_rows`, [`crate::tuning`]) once zero is the default
/// ([`packed_rows_for`], [`super::Q8_MATMUL_MAX_ROWS`]).
pub(crate) fn packed_matmul_max_rows(tuned: u64) -> u64 {
    OPTIONS.packed_rows(tuned)
}

/// The rows a matmul reads a packed weight as it is when the tuning value is `tuned`: zero is
/// the default.
pub(crate) fn packed_rows_for(tuned: u64) -> u64 {
    if tuned == 0 {
        super::Q8_MATMUL_MAX_ROWS
    } else {
        tuned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_replaces_the_environments_until_it_is_handed_back() {
        let options = Options::new();
        assert!(!options.preload(false) && options.preload(true));
        assert_eq!(options.readers(16), 16);
        options.set(Some(true), Some(3));
        assert!(options.preload(false));
        assert_eq!(options.readers(16), 3);
        options.set(Some(false), None);
        assert!(!options.preload(true));
        assert_eq!(options.readers(16), 3, "None leaves a setting as it is");
        options.set(None, Some(0));
        assert_eq!(options.readers(16), 16, "0 hands the choice back");
        options.set(Some(true), Some(5));
        options.reset();
        assert!(!options.preload(false) && options.preload(true));
        assert_eq!(options.readers(16), 16);
    }

    #[test]
    fn the_packed_rows_follow_the_same_rule() {
        let options = Options::new();
        assert_eq!(options.packed_rows(64), 64);
        options.set_packed_rows(Some(1024));
        assert_eq!(options.packed_rows(64), 1024);
        options.set_packed_rows(None);
        assert_eq!(
            options.packed_rows(64),
            1024,
            "None leaves the setting as it is"
        );
        options.set_packed_rows(Some(0));
        assert_eq!(options.packed_rows(64), 64, "Some(0) hands it back");
        options.set_packed_rows(Some(256));
        options.reset();
        assert_eq!(options.packed_rows(64), 64);
    }

    #[test]
    fn the_two_term_prefill_is_the_environments_until_it_is_set() {
        let options = Options::new();
        assert_eq!(options.two_terms(), None);
        options.set_two_terms(Some(true));
        assert_eq!(options.two_terms(), Some(true));
        options.set_two_terms(Some(false));
        assert_eq!(options.two_terms(), Some(false));
        options.set_two_terms(None);
        assert_eq!(options.two_terms(), None, "None hands it back");
        options.set_two_terms(Some(true));
        options.reset();
        assert_eq!(options.two_terms(), None);
    }

    #[test]
    fn the_int8_prefill_is_the_environments_until_it_is_set() {
        let options = Options::new();
        assert_eq!(switch(&options.packed_int8), None);
        set_switch(&options.packed_int8, Some(true));
        assert_eq!(switch(&options.packed_int8), Some(true));
        assert_eq!(options.two_terms(), None, "a switch of its own");
        set_switch(&options.packed_int8, Some(false));
        assert_eq!(switch(&options.packed_int8), Some(false));
        options.reset();
        assert_eq!(switch(&options.packed_int8), None);
    }

    #[test]
    fn the_host_tier_follows_the_same_rule() {
        let options = Options::new();
        assert_eq!(options.host_tier(0), 0);
        assert_eq!(options.host_tier(512), 512);
        options.set_host_tier(Some(2048));
        assert_eq!(options.host_tier(512), 2048);
        options.set_host_tier(None);
        assert_eq!(
            options.host_tier(512),
            2048,
            "None leaves the setting as it is"
        );
        options.set_host_tier(Some(0));
        assert_eq!(options.host_tier(512), 0, "Some(0) switches it off");
        options.reset();
        assert_eq!(options.host_tier(512), 512);
    }

    #[test]
    fn the_int8_projections_follow_the_same_rule() {
        let options = Options::new();
        assert!(!options.int8(false) && options.int8(true));
        options.set_int8(Some(true));
        assert!(options.int8(false));
        options.set_int8(None);
        assert!(options.int8(false), "None leaves the setting as it is");
        options.set_int8(Some(false));
        assert!(!options.int8(true));
        options.reset();
        assert!(!options.int8(false) && options.int8(true));
    }

    #[test]
    fn the_look_ahead_follows_the_same_rule() {
        let options = Options::new();
        assert_eq!(options.look_ahead(LookAhead::Always), LookAhead::Always);
        assert_eq!(options.look_ahead(LookAhead::Off), LookAhead::Off);
        options.set_look_ahead(Some(LookAhead::Adaptive));
        assert_eq!(options.look_ahead(LookAhead::Always), LookAhead::Adaptive);
        options.set_look_ahead(None);
        assert_eq!(options.look_ahead(LookAhead::Always), LookAhead::Adaptive);
        options.reset();
        assert_eq!(options.look_ahead(LookAhead::Always), LookAhead::Always);
    }

    #[test]
    fn the_tuning_mode_names_the_look_ahead_and_anything_else_is_adaptive() {
        assert_eq!(LookAhead::from_mode("always"), LookAhead::Always);
        assert_eq!(LookAhead::from_mode("ALWAYS"), LookAhead::Always);
        assert_eq!(LookAhead::from_mode("off"), LookAhead::Off);
        assert_eq!(LookAhead::from_mode("adaptive"), LookAhead::Adaptive);
        assert_eq!(LookAhead::from_mode("never"), LookAhead::Adaptive);
        for mode in [LookAhead::Always, LookAhead::Adaptive, LookAhead::Off] {
            assert_eq!(LookAhead::from_code(mode.code()), mode);
        }
        assert_eq!(LookAhead::from_code(0), LookAhead::Adaptive);
    }

    #[test]
    fn the_adaptive_look_ahead_follows_the_share_of_experts_a_layer_used() {
        // A prompt's first layer has no share yet: only a long prompt hints.
        assert!(!LookAhead::Adaptive.hints(66, None));
        assert!(!LookAhead::Adaptive.hints(LookAhead::PRIOR_TOKENS - 1, None));
        assert!(LookAhead::Adaptive.hints(4_019, None));
        // Then the share decides, whatever the prompt's size: 32 % of a 66-token prompt's
        // experts is read as needed, 80 % of a 4K prompt's whole.
        assert!(!LookAhead::Adaptive.hints(66, Some(32)));
        assert!(!LookAhead::Adaptive.hints(4_019, Some(LookAhead::COVERAGE_PERCENT - 1)));
        assert!(LookAhead::Adaptive.hints(66, Some(LookAhead::COVERAGE_PERCENT)));
        assert!(LookAhead::Adaptive.hints(4_019, Some(80)));
        // The other two ignore both.
        assert!(LookAhead::Always.hints(66, Some(1)) && LookAhead::Always.hints(66, None));
        assert!(!LookAhead::Off.hints(4_019, Some(100)) && !LookAhead::Off.hints(4_019, None));
    }
}
