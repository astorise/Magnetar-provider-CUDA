//! `CudaProvider`: an optimized, GPU-executing Provider built on top of
//! `cudarc`'s dynamic-loading driver bindings.
//!
//! # Graceful unavailability
//!
//! `CudaProvider::new()` always constructs successfully, even on a host with
//! no CUDA driver, no compatible GPU, or a driver/runtime version mismatch --
//! it never fails Runtime initialization for the absence of hardware. When
//! driver discovery fails, this Provider reports zero Devices and
//! [`ProviderHealth::Unavailable`] instead of a [`magnetar_core::affinity::ProviderHealthState::Unhealthy`]/
//! failing outright: this is expected, policy-relevant absence of hardware,
//! not an internal fault (`cuda-provider`'s "Graceful Unavailability Without
//! Compatible Hardware" requirement). This is also what keeps this crate's
//! `cargo test` green on CI's GPU-less, CUDA-Toolkit-less
//! `submodule-integration` runner: `cudarc`'s `dynamic-loading` feature never
//! links against the CUDA driver/NVRTC at build time (see `Cargo.toml`), so
//! the only thing that can fail there is the runtime `dlopen` attempt this
//! module already treats as a normal, expected outcome.
//!
//! One real-hardware-vs-CI discrepancy this had to learn the hard way
//! (confirmed by CI's `submodule-integration`/`provider integration` jobs,
//! which run on a genuinely driver-less `ubuntu-latest`, unlike every
//! machine this crate had been manually verified on so far): `cudarc`'s
//! dynamic-loading mode does **not** turn "the shared library file does not
//! exist anywhere on this system" into a catchable [`DriverError`] --
//! `cudarc::panic_no_lib_found` unconditionally `panic!`s in that specific
//! case (a version-mismatch-but-library-present case, the only one this
//! module originally accounted for, *does* return a normal `Err`). Every
//! function that can trigger a fresh dlopen attempt is therefore wrapped in
//! [`std::panic::catch_unwind`] below, converting that panic into the same
//! graceful-unavailable outcome a `DriverError` would have produced. The
//! panic message still prints to stderr (Rust's default hook runs before
//! unwinding, and swapping the process-global hook here would risk
//! swallowing a genuinely different panic on another thread in the same
//! `cargo test` run) -- noisy but harmless, and still a normal test pass.

use cudarc::driver::sys::CUresult;
use cudarc::driver::{CudaContext, DriverError};
use magnetar_core::ProviderError;
use magnetar_core::ProviderHealth;
use magnetar_core::{device::Device, device::DeviceDescriptor, device::DeviceId};
use magnetar_kernel::kernel::KernelAdvertisement;
use magnetar_kernel::kernel_preparation::ProviderKernelPreparationApi;
use magnetar_provider_api::hardware::HardwareIdentity;
use magnetar_provider_api::{
    Provider, ProviderExecutionApi, ProviderExpertPopularityApi, ProviderMetadata, ProviderRegistry,
};
use std::sync::Arc;

use crate::advertisements::cuda_kernel_advertisements;
use crate::device::cuda_device_descriptor;
use crate::executor::CudaExecutor;
use crate::kernels::CudaKernels;

/// Stable, package-qualified CUDA Provider identity -- the default identity
/// [`CudaProvider::new`] (device ordinal 0) registers under. A second real
/// GPU (`CudaProvider::for_device`) registers under its own distinct name;
/// see that constructor's own doc comment for why one name cannot serve
/// both.
pub const CUDA_PROVIDER_NAME: &str = "magnetar:provider/cuda";
pub const CUDA_PROVIDER_VERSION: &str = "0.1.0";
pub const CUDA_PROVIDER_VENDOR: &str = "magnetar";

pub fn cuda_provider_metadata() -> ProviderMetadata {
    cuda_provider_metadata_for(CUDA_PROVIDER_NAME)
}

pub(crate) fn cuda_provider_metadata_for(provider_name: &str) -> ProviderMetadata {
    ProviderMetadata::new(
        provider_name,
        CUDA_PROVIDER_VERSION,
        CUDA_PROVIDER_VENDOR,
        "Optimized, GPU-executing Provider built on the CUDA driver API",
    )
}

/// The CUDA Provider itself. Registers as a built-in Provider (no dynamic-
/// library Provider ABI in this baseline -- see design.md's "Dynamic-library
/// Provider ABI loading" non-goal).
pub struct CudaProvider {
    metadata: ProviderMetadata,
    /// `Some` only when a compatible CUDA driver and device were found at
    /// construction time. Kept alive for the Provider's lifetime: dropping
    /// it would release the underlying primary context out from under any
    /// live device-resident resource.
    context: Option<Arc<CudaContext>>,
    device: Option<Arc<DeviceDescriptor>>,
    /// `Some` only when a device was found *and* this baseline's kernels
    /// compiled successfully through NVRTC (design.md: compiled once, here
    /// at construction rather than lazily on first use -- functionally
    /// equivalent for "not ahead of time, not per call", just simpler to
    /// reason about). A compile failure on a machine that does have a GPU
    /// is not the "no hardware" case [`ProviderHealth::Unavailable`]
    /// describes; it is treated narrowly here by leaving `devices()`/
    /// `health()` reporting the real hardware as found while
    /// `execution_api()` alone reports `None`, since no broader Provider
    /// Health state in this baseline's contract cleanly names "hardware
    /// present, own kernels broken".
    executor: Option<Arc<CudaExecutor>>,
}

impl CudaProvider {
    pub fn new() -> Self {
        Self::for_device(0, CUDA_PROVIDER_NAME)
    }

    /// The concrete executor, for the tests that set a mode only it knows.
    #[cfg(test)]
    pub(crate) fn cuda_executor(&self) -> Option<&Arc<CudaExecutor>> {
        self.executor.as_ref()
    }

    /// Builds a `CudaProvider` bound to a specific real GPU ordinal,
    /// registering under `provider_name` rather than the default
    /// [`CUDA_PROVIDER_NAME`] -- required for a second real GPU
    /// (`add-real-second-gpu-cuda-provider`): `Runtime`'s `ProviderLoader`
    /// rejects a second `register_provider` call under an
    /// already-registered name outright (`ProviderError::
    /// ProviderAlreadyRegistered`), so two `CudaProvider`s bound to two
    /// different real Devices in the same Runtime must carry two distinct
    /// names. `CudaProvider::new()` is exactly `for_device(0,
    /// CUDA_PROVIDER_NAME)` -- this constructor changes nothing about
    /// ordinal-0 behavior, it only adds the ability to ask for a different
    /// ordinal under a different name.
    ///
    /// Gracefully unavailable, exactly like `new()`, when `ordinal` has no
    /// real device behind it (including a genuinely single-GPU machine
    /// asked for ordinal 1) -- never a construction error or panic.
    pub fn for_device(ordinal: usize, provider_name: impl Into<String>) -> Self {
        let provider_name = provider_name.into();
        match Self::discover_device_catching_missing_library_panic(ordinal, &provider_name) {
            Ok((context, device)) => {
                let device = Arc::new(device);
                let provider_name_for_executor = provider_name.clone();
                let executor =
                    Self::compile_kernels_catching_missing_library_panic(&context).map(|kernels| {
                        Arc::new(CudaExecutor::new(
                            kernels,
                            device.metadata.id.clone(),
                            provider_name_for_executor,
                        ))
                    });
                Self {
                    metadata: cuda_provider_metadata_for(&provider_name),
                    context: Some(context),
                    device: Some(device),
                    executor,
                }
            }
            Err(_reason) => Self {
                metadata: cuda_provider_metadata_for(&provider_name),
                context: None,
                device: None,
                executor: None,
            },
        }
    }

    /// [`Self::discover_device`], but also converts a
    /// `cudarc::panic_no_lib_found` panic (the shared library is completely
    /// absent, not merely an incompatible version -- see this module's doc
    /// comment) into the same `Err` outcome the caller already handles.
    fn discover_device_catching_missing_library_panic(
        ordinal: usize,
        provider_name: &str,
    ) -> Result<(Arc<CudaContext>, DeviceDescriptor), DriverError> {
        match std::panic::catch_unwind(|| Self::discover_device(ordinal, provider_name)) {
            Ok(result) => result,
            Err(_panic) => Err(DriverError(CUresult::CUDA_ERROR_NO_DEVICE)),
        }
    }

    /// Attempts to load the CUDA driver and bind device `ordinal`. May
    /// panic via `cudarc` if the driver shared library is completely
    /// absent -- callers must go through
    /// [`Self::discover_device_catching_missing_library_panic`], never this
    /// directly.
    fn discover_device(
        ordinal: usize,
        provider_name: &str,
    ) -> Result<(Arc<CudaContext>, DeviceDescriptor), DriverError> {
        let device_count = CudaContext::device_count()?;
        if ordinal >= device_count.max(0) as usize {
            return Err(DriverError(CUresult::CUDA_ERROR_NO_DEVICE));
        }
        let context = CudaContext::new(ordinal)?;
        let device = cuda_device_descriptor(&context, provider_name)?;
        Ok((context, device))
    }

    /// [`CudaKernels::compile_and_load`], but also converts an NVRTC
    /// `cudarc::panic_no_lib_found` panic (the NVRTC shared library is
    /// completely absent -- same class of issue as the driver, in principle
    /// reachable even when the driver itself was found) into `None`, the
    /// same outcome a compile/load `Err` already produces here.
    fn compile_kernels_catching_missing_library_panic(
        context: &Arc<CudaContext>,
    ) -> Option<CudaKernels> {
        std::panic::catch_unwind(|| CudaKernels::compile_and_load(context))
            .ok()
            .and_then(Result::ok)
    }

    /// Whether this Provider found a usable CUDA driver and device.
    pub fn is_available(&self) -> bool {
        self.context.is_some()
    }

    /// This Provider's CUDA context, if a compatible driver/device was
    /// found. Runtime-internal: never exposed through the portable
    /// `Provider`/`Device` contract, only used by this crate's own
    /// [`crate::kernels::CudaKernels`] and tests.
    pub fn context(&self) -> Option<Arc<CudaContext>> {
        self.context.clone()
    }

    /// This Provider's own concrete `CudaExecutor`, if a compatible
    /// driver/device was found and its Kernels compiled successfully.
    /// [`Self::execution_api`] returns the same value type-erased behind
    /// `Arc<dyn ProviderExecutionApi>`; this accessor exists for callers
    /// that specifically need `CudaExecutor`'s own, non-trait methods
    /// (e.g. [`CudaExecutor::copy_tensor_from_peer_admitted`], a real
    /// cross-GPU peer copy no generic `ProviderExecutionApi` method
    /// exposes -- `add-real-peer-to-peer-gpu-movement`), mirroring
    /// `providers/cpu`'s own `ReferenceCpuProvider::executor()`.
    pub fn executor(&self) -> Option<Arc<CudaExecutor>> {
        self.executor.clone()
    }

    /// This Provider's Device, when one was discovered.
    pub fn device_descriptor(&self) -> Option<Arc<DeviceDescriptor>> {
        self.device.clone()
    }

    /// Test-only: builds a `CudaProvider` with a real, discovered Device
    /// but no Kernel executor, simulating the "Device found, this
    /// Provider's own Kernels failed to compile/load" case without
    /// actually needing to break NVRTC compilation on real hardware --
    /// see `health()`'s `Degraded` branch.
    #[cfg(test)]
    pub(crate) fn with_device_but_no_executor_for_test(
        context: Arc<CudaContext>,
        device: DeviceDescriptor,
    ) -> Self {
        Self {
            metadata: cuda_provider_metadata(),
            context: Some(context),
            device: Some(Arc::new(device)),
            executor: None,
        }
    }
}

impl Default for CudaProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Provider for CudaProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        // Device registration is performed by the Runtime/ProviderLoader via
        // `devices()`, matching `ReferenceCpuProvider`'s pattern -- registering
        // here too would double-register them.
        Ok(())
    }

    fn health(&self) -> ProviderHealth {
        if self.device.is_some() {
            if self.executor.is_some() {
                ProviderHealth::Available
            } else {
                // A compatible Device was found, but this Provider's own
                // Kernels failed to compile/load: real hardware is present
                // and usable in principle, but this Provider cannot
                // currently execute on it -- distinct from the "no
                // hardware" case `Unavailable` describes
                // (`enable-device-resident-kernel-chaining`'s health/
                // execution_api reconciliation decision).
                ProviderHealth::Degraded
            }
        } else {
            ProviderHealth::Unavailable
        }
    }

    fn devices(&self) -> Vec<Arc<dyn Device>> {
        match &self.device {
            Some(device) => vec![device.clone()],
            None => Vec::new(),
        }
    }

    fn kernel_advertisements(&self) -> Vec<KernelAdvertisement> {
        match &self.device {
            Some(device) => cuda_kernel_advertisements(&device.metadata.id, &self.metadata.name),
            // No Device discovered means no Kernel can execute anywhere;
            // advertising kernels bound to no real Device would be a false
            // claim of availability.
            None => Vec::new(),
        }
    }

    fn initialize(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn shutdown(&self) -> Result<(), ProviderError> {
        Ok(())
    }

    fn kernel_preparation_api(&self) -> Option<&dyn ProviderKernelPreparationApi> {
        self.executor
            .as_deref()
            .map(|executor| executor as &dyn ProviderKernelPreparationApi)
    }

    fn execution_api(&self) -> Option<Arc<dyn ProviderExecutionApi>> {
        self.executor
            .clone()
            .map(|executor| executor as Arc<dyn ProviderExecutionApi>)
    }

    fn expert_popularity_api(&self) -> Option<Arc<dyn ProviderExpertPopularityApi>> {
        self.executor
            .clone()
            .map(|executor| executor as Arc<dyn ProviderExpertPopularityApi>)
    }

    /// What an allocation on this Provider's Device can get: its executor's figure
    /// ([`CudaExecutor::free_memory_bytes`]), `None` for another Device and for a Provider with no
    /// executor.
    fn free_memory_bytes(&self, device: &DeviceId) -> Option<u64> {
        let executor = self.executor.as_ref()?;
        (executor.device_id() == device).then(|| executor.free_memory_bytes())?
    }

    fn hardware_identity(&self, device: &DeviceId) -> Option<HardwareIdentity> {
        let executor = self.executor.as_ref()?;
        (executor.device_id() == device).then(|| executor.hardware_identity())?
    }

    // `supports_multi_step_decode` reverts to the trait's `true` default
    // (`implement-device-resident-multi-step-cuda-decode`): historical KV
    // concatenation across decode steps now dispatches through the real,
    // device-resident "concat" Kernel (`CudaKernels::concat`) instead of
    // requiring `CudaExecutor::read_tensor_value` -- deliberately still
    // device-resident-only -- to produce host-visible bytes it never did.
    // `close-tachyon-scope-audit-gaps` task 4.2 previously overrode this to
    // `false`, making that then-real, then-fail-closed constraint an
    // explicit, checked-early `InferenceApiError::Unsupported` signal
    // instead of a deep `TensorError::ResidencyUnavailable`; this change
    // closes the constraint itself, so the override is removed rather than
    // kept as dead documentation of a limitation that no longer exists.
}
