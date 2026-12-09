//! The settings of the prefill that the 4K prompt is measured against, each from the environment
//! or set by a caller between two runs of one process (a test that compares them in turn, in the
//! same job, on the same drive): how a prompt's experts reach the Device (the first two), and how
//! its mixers' packed projections are computed (the third).
//!
//! * **The preload** (`MAGNETAR_CUDA_EXPERT_PRELOAD=1`): while the host waits for the router's
//!   logits of a layer (the Device runs the mixer and the attention queued before it), the
//!   arena loads that layer's experts, all of them, from the loader's read-ahead buffers, on the
//!   copy stream. A prompt uses four experts in five of a layer, so the experts the router then
//!   chooses are on the Device already and the layer's own loop only launches. See
//!   [`super::ExpertCache::preload_layer`].
//! * **The readers a prompt's reads use** (`MAGNETAR_CUDA_PROMPT_READERS`, 16 by default): the
//!   threads copying a layer's experts out of the loader's buffers into page-locked memory. The
//!   GPU runner's container is allowed three CPUs, and a copy of this kind is fastest at two or
//!   three threads and falls to 4 GB/s at eight (run 47452569289): sixteen readers at once are
//!   the pool's size, not what the memory gives.
//! * **The int8 projections** (`MAGNETAR_CUDA_INT8_PROJECTIONS=1`): a packed weight (the mixers'
//!   q/k/v, gate and output projections) over a long prompt is read as the int8 codes it is made
//!   of, one f32 scale a run of 32, against the prompt's activations quantized to int8 a run of 32
//!   as the decode step's are, on the Tensor Cores' `s8` products: the weight is the same value
//!   to the last bit, and the activations are rounded to 8 bits, where the two-bfloat16-term path
//!   rounds everything to 16. See [`super::CudaKernels::project_int8`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// The readers a prompt's misses use when nothing says otherwise: a wave's worth.
pub(super) const DEFAULT_PROMPT_READERS: usize = 16;

/// The settings a caller made over the environment's.
struct Options {
    /// `0`: the environment decides; `1`: off; `2`: on.
    preload: AtomicU8,
    /// `0`: the environment decides.
    readers: AtomicUsize,
    /// `0`: the environment decides; `1`: off; `2`: on.
    int8: AtomicU8,
}

impl Options {
    const fn new() -> Self {
        Self {
            preload: AtomicU8::new(0),
            readers: AtomicUsize::new(0),
            int8: AtomicU8::new(0),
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

    fn reset(&self) {
        self.preload.store(0, Ordering::Relaxed);
        self.readers.store(0, Ordering::Relaxed);
        self.int8.store(0, Ordering::Relaxed);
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

/// Sets whether the packed projections of a long prompt run on int8 products
/// (`MAGNETAR_CUDA_INT8_PROJECTIONS`) for the runs that follow, over the environment's; `None`
/// leaves the setting as it is.
pub fn set_int8_projections(on: Option<bool>) {
    OPTIONS.set_int8(on);
}

/// Hands every setting back to the environment.
pub fn reset_prefill_options() {
    OPTIONS.reset();
}

/// Whether a prompt's layers load their experts while the host waits for the router.
pub(crate) fn preload_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    OPTIONS.preload(*ENV.get_or_init(|| {
        std::env::var("MAGNETAR_CUDA_EXPERT_PRELOAD").is_ok_and(|value| value == "1")
    }))
}

/// Whether the packed projections of a long prompt run on int8 products.
pub(crate) fn int8_projections_enabled() -> bool {
    static ENV: OnceLock<bool> = OnceLock::new();
    OPTIONS.int8(*ENV.get_or_init(|| {
        std::env::var("MAGNETAR_CUDA_INT8_PROJECTIONS").is_ok_and(|value| value == "1")
    }))
}

/// The threads a prompt's reads of the experts use, at least one.
pub(super) fn prompt_readers() -> usize {
    static ENV: OnceLock<usize> = OnceLock::new();
    OPTIONS.readers(*ENV.get_or_init(|| {
        std::env::var("MAGNETAR_CUDA_PROMPT_READERS")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|count| *count > 0)
            .unwrap_or(DEFAULT_PROMPT_READERS)
    }))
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
}
