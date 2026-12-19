//! The Device's tuning values that a launch reads: the prefill's look-ahead, preload and int8
//! projections, the expert Tensor Core tile and the order of a token's grouped experts. Each sits
//! in an atomic that the kernels write when they are built and when the Runtime hands its values
//! over ([`CudaKernels::set_tuned`]), so that a launch or a matmul reads it without the lock
//! that guards [`crate::tuning::TunedValues`] and without cloning them.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use super::CudaKernels;
use super::expert_arena::ExpertTileChoice;
use super::prefill_options::{self, LookAhead};
use crate::tuning::TunedValues;

/// The effective setting of each value of `tuned`, as the atomics keep it.
pub(super) struct HotTuning {
    /// A [`LookAhead::code`].
    look_ahead: AtomicU8,
    /// An [`ExpertTileChoice::code`].
    tile: AtomicU8,
    preload: AtomicBool,
    int8: AtomicBool,
    hits_first: AtomicBool,
}

impl HotTuning {
    pub(super) fn new(tuned: &TunedValues) -> Self {
        let hot = Self {
            look_ahead: AtomicU8::new(0),
            tile: AtomicU8::new(0),
            preload: AtomicBool::new(false),
            int8: AtomicBool::new(false),
            hits_first: AtomicBool::new(false),
        };
        hot.store(tuned);
        hot
    }

    pub(super) fn store(&self, tuned: &TunedValues) {
        self.look_ahead.store(
            LookAhead::from_mode(tuned.expert_lookahead()).code(),
            Ordering::Relaxed,
        );
        self.tile.store(
            ExpertTileChoice::for_mode(tuned.expert_tensor_cores()).code(),
            Ordering::Relaxed,
        );
        self.preload
            .store(tuned.expert_preload(), Ordering::Relaxed);
        self.int8.store(tuned.int8_projections(), Ordering::Relaxed);
        self.hits_first.store(tuned.hits_first(), Ordering::Relaxed);
    }
}

impl CudaKernels {
    /// How a prompt hints the tables of the layers ahead of its own: the caller's setting when
    /// it is set, else this Device's `expert_lookahead`.
    pub(crate) fn look_ahead(&self) -> LookAhead {
        prefill_options::look_ahead(LookAhead::from_code(
            self.hot.look_ahead.load(Ordering::Relaxed),
        ))
    }

    /// Whether a prompt's layers load their experts while the host waits for the router: the
    /// caller's setting when it is set, else this Device's `expert_preload`.
    pub(crate) fn preload_enabled(&self) -> bool {
        prefill_options::preload_enabled(self.hot.preload.load(Ordering::Relaxed))
    }

    /// Whether the packed projections of a long prompt run on int8 products: the caller's
    /// setting when it is set, else this Device's `int8_projections`.
    pub(crate) fn int8_projections_enabled(&self) -> bool {
        prefill_options::int8_projections_enabled(self.hot.int8.load(Ordering::Relaxed))
    }

    /// Whether the grouped launch of one token sends the experts already on the Device first,
    /// for a cache that was not told ([`super::ExpertCache::hits_first`] wins): the Device's
    /// `hits_first` value, which `MAGNETAR_CUDA_HITS_FIRST=1` switches on; off by default.
    ///
    /// Off, because on the GPU runner it did not pay: with the misses' reads on the persistent
    /// readers it took 5 ms (one GPU) and 2 ms (two) off the protocol's decode step, and added
    /// 8 ms and 4 ms to a warm one (a second launch group a layer on a host-bound step), and the
    /// experts then add into the output resident ones first, so the rounding of a layer, and from
    /// time to time the token a near-tie chooses, followed what the cache held (the cold pass of
    /// a run said "Germany" where the warm ones, and the CPU, said "France").
    pub(super) fn hits_first_by_default(&self) -> bool {
        self.hot.hits_first.load(Ordering::Relaxed)
    }

    /// What this Device's `expert_tensor_cores` value says about the experts' Tensor Core tile.
    pub(super) fn expert_tile_choice(&self) -> ExpertTileChoice {
        ExpertTileChoice::from_code(self.hot.tile.load(Ordering::Relaxed))
    }
}
