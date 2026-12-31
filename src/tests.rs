//! `CudaProvider` unit tests. These are written to pass identically whether
//! or not a compatible CUDA driver/GPU is present, because `CudaProvider`'s
//! own contract branches on that (see `provider.rs`'s module doc): CI's
//! GPU-less `submodule-integration` runner exercises the "unavailable"
//! branch, this workstation and `arc-gpu-magnetar` exercise the "available"
//! branch, and both are asserted here rather than skipped.

use crate::error::{CudaError, CudaErrorCode};
use crate::provider::{CUDA_PROVIDER_NAME, CudaProvider};
use magnetar_core::ProviderHealth;
use magnetar_kernel::{kernel::KernelError, kernel::KernelErrorCode};
use magnetar_provider_api::Provider;

/// Every hardware test returns early without a Device, so where one must be
/// there (`MAGNETAR_REQUIRE_CUDA=1`, as on the GPU runner) this one fails.
#[test]
fn a_required_device_opens_and_its_kernels_load() {
    if std::env::var("MAGNETAR_REQUIRE_CUDA").as_deref() != Ok("1") {
        return;
    }
    let provider = CudaProvider::new();
    assert!(provider.context().is_some(), "no CUDA Device opens");
    assert!(
        provider.execution_api().is_some(),
        "the Kernels do not load"
    );
}

/// Whether a device test with no Device must fail rather than skip, given the
/// value of `MAGNETAR_REQUIRE_CUDA`. Only `1` requires one, as in the test above.
pub(crate) fn device_required(value: Option<&str>) -> bool {
    value == Some("1")
}

/// What a device test does when there is no Device: it skips, printing
/// `SKIPPED` so the log shows nothing was checked, unless
/// `MAGNETAR_REQUIRE_CUDA=1` (the GPU runner) requires a Device, in which case
/// it fails.
pub(crate) fn no_device_skip(test: &str) {
    skip_unless_required(test, "no CUDA device");
}

/// [`no_device_skip`] for any missing hardware, named by `missing`.
pub(crate) fn skip_unless_required(test: &str, missing: &str) {
    let value = std::env::var("MAGNETAR_REQUIRE_CUDA").ok();
    if device_required(value.as_deref()) {
        panic!("{test}: {missing}, but MAGNETAR_REQUIRE_CUDA=1 requires it");
    }
    eprintln!("SKIPPED {test}: {missing}, nothing was checked");
}

#[test]
fn a_device_is_required_only_by_the_value_one() {
    assert!(device_required(Some("1")));
    assert!(!device_required(Some("0")));
    assert!(!device_required(Some("true")));
    assert!(!device_required(None));
}

#[test]
fn out_of_device_memory_maps_to_dedicated_kernel_error_category() {
    let error = CudaError::new(
        CudaErrorCode::OutOfDeviceMemory,
        "requested 8GiB, 2GiB free",
    );
    let kernel_error: KernelError = error.into();
    assert_eq!(
        kernel_error.code(),
        KernelErrorCode::KernelOutOfDeviceMemory
    );
    match kernel_error {
        KernelError::KernelOutOfDeviceMemory { reason } => {
            assert!(reason.contains("8GiB"));
        }
        other => panic!("expected KernelOutOfDeviceMemory, got {other:?}"),
    }
}

/// `implement-cuda-provider-baseline` task 7.3: the test above only proves
/// the *mapping* once a `CudaErrorCode::OutOfDeviceMemory` already exists;
/// this one proves a genuine `cuMemAlloc` call actually fails and maps
/// through that same path end to end, deterministically -- without flaking
/// across GPUs with wildly different amounts of *free* VRAM at test time.
///
/// A request just modestly over the device's own *total* memory is not
/// enough: on Windows/WDDM (confirmed empirically against this
/// workstation's driver), `cuMemAlloc` can transparently page a small
/// excess out to system memory instead of failing -- over-subscription,
/// not a bug this test should punish. Requesting 64x the device's total
/// memory instead exceeds any realistic combination of VRAM, system RAM,
/// and page/swap file on real hardware, forcing a genuine allocation
/// failure regardless of the platform's over-subscription behavior.
#[test]
fn out_of_device_memory_is_triggered_by_a_real_over_capacity_allocation() {
    let provider = CudaProvider::new();
    let Some(context) = provider.context() else {
        // No compatible driver/device on this host at all -- nothing to
        // force an allocation failure against (GPU-less CI).
        return;
    };
    let total_bytes = context
        .total_mem()
        .expect("a discovered context must report its own total memory");
    let element_bytes = std::mem::size_of::<f32>();
    let impossible_len = total_bytes.saturating_mul(64) / element_bytes;
    let stream = context.default_stream();
    let driver_error = stream
        .alloc_zeros::<f32>(impossible_len)
        .expect_err("allocating 64x the device's total memory must fail on any real machine");
    let cuda_error: CudaError = driver_error.into();
    assert_eq!(cuda_error.code, CudaErrorCode::OutOfDeviceMemory);
    let kernel_error: KernelError = cuda_error.into();
    assert_eq!(
        kernel_error.code(),
        KernelErrorCode::KernelOutOfDeviceMemory
    );
}

#[test]
fn construction_never_panics_and_reports_stable_identity() {
    let provider = CudaProvider::new();
    let metadata = provider.metadata();
    assert_eq!(metadata.name, CUDA_PROVIDER_NAME);
}

#[test]
fn health_and_devices_agree_with_availability() {
    let provider = CudaProvider::new();
    let devices = provider.devices();

    if provider.is_available() {
        assert_eq!(provider.health(), ProviderHealth::Available);
        assert_eq!(
            devices.len(),
            1,
            "an available CudaProvider must expose exactly the one device it discovered"
        );
        let metadata = devices[0].metadata();
        assert!(!metadata.name.is_empty());
        assert!(
            metadata.memory_capacity > 0,
            "a real CUDA device always reports non-zero total memory"
        );
    } else {
        assert_eq!(
            provider.health(),
            ProviderHealth::Unavailable,
            "no compatible driver/device found must report Unavailable, not Failed/Unhealthy"
        );
        assert!(
            devices.is_empty(),
            "an unavailable CudaProvider must expose zero devices"
        );
    }
}

#[test]
fn kernel_advertisements_agree_with_availability() {
    let provider = CudaProvider::new();
    let advertisements = provider.kernel_advertisements();
    if provider.is_available() {
        assert_eq!(
            advertisements.len(),
            34,
            "expected exactly the required-now kernel set this baseline implements, plus the \
             add-half/mul-half native half-precision Kernels \
             (enable-native-cuda-half-precision-elementwise-compute), the Runtime's fused \
             matmul-bias, matmul-residual and silu-mul (cache-and-optimize-prepared-graphs C03), \
             gated-matmul and kv-write (append-kv-history-in-place), moe-experts, row-scale \
             and activation (execute-and-cache-moe-experts), gelu (layered models), \
             batched-matmul (cache-latent-attention-history), split and \
             gated-delta-mixer, and the seven Qwen4-Exp blocks gated-residual, \
             gated-residual-final, gated-residual-inject, repeat-features, qsa-select, \
             ngram-embedding and ngram-ple (support-qwen38-flash-next), and rope-by-row and \
             attention-by-row (decode-sessions-in-one-pass)"
        );
        let names: std::collections::BTreeSet<_> =
            advertisements.iter().map(|a| a.id.name.as_str()).collect();
        for expected in [
            "matmul",
            "matmul-bias",
            "matmul-residual",
            "silu-mul",
            "gated-matmul",
            "batched-matmul",
            "moe-experts",
            "row-scale",
            "activation",
            "kv-write",
            "embedding",
            "rmsnorm",
            "rope",
            "attention",
            "rope-by-row",
            "attention-by-row",
            "softmax",
            "silu",
            "gelu",
            "add",
            "mul",
            "concat",
            "residual-add",
            "add-half",
            "mul-half",
        ] {
            assert!(
                names.contains(expected),
                "missing advertisement: {expected}"
            );
        }
    } else {
        assert!(
            advertisements.is_empty(),
            "an unavailable CudaProvider must not advertise kernels bound to no real Device"
        );
    }
}

/// `add-real-second-gpu-cuda-provider`: `for_device(0, CUDA_PROVIDER_NAME)`
/// must be indistinguishable from `new()` -- same availability, same Device
/// identity, same advertised Kernel set -- since `new()` is defined as
/// exactly that call. Proves the refactor introducing `for_device` did not
/// change ordinal-0 behavior at all, on whichever of GPU-less CI/this
/// workstation/the real GPU runner actually executes this.
#[test]
fn for_device_zero_matches_new_exactly() {
    let via_new = CudaProvider::new();
    let via_for_device = CudaProvider::for_device(0, CUDA_PROVIDER_NAME);
    assert_eq!(via_new.is_available(), via_for_device.is_available());
    assert_eq!(via_new.health(), via_for_device.health());
    assert_eq!(via_new.devices().len(), via_for_device.devices().len());
    if via_new.is_available() {
        assert_eq!(
            via_new.devices()[0].metadata().id,
            via_for_device.devices()[0].metadata().id
        );
    }
}

/// `add-real-second-gpu-cuda-provider`'s real point: a `CudaProvider` bound
/// to ordinal 1, registered under its own distinct name, correctly reports
/// availability *against the real device count this exact host has* --
/// gracefully unavailable on a genuinely single-GPU host (this workstation,
/// most CI runners), and genuinely available with a real, distinct Device
/// identity from ordinal 0's once run somewhere with two or more real GPUs
/// (`arc-gpu-magnetar`, after `nvidia.com/gpu: 2` was requested for its real
/// job pods). Written to pass identically either way, checked against
/// `cudarc`'s own real device count rather than a hardcoded assumption --
/// the same "assert both branches, never skip" convention this file's own
/// module doc establishes for ordinal 0.
#[test]
fn for_device_one_reports_against_the_real_device_count() {
    // `cudarc::driver::CudaContext::device_count()` does not merely return
    // an `Err` when the CUDA shared library is completely absent (not just
    // an incompatible version) -- it panics, the exact same real behavior
    // `provider.rs`'s own `discover_device_catching_missing_library_panic`
    // exists to catch for `CudaProvider::new()`/`for_device` themselves
    // (confirmed the hard way: this test's first version called
    // `device_count()` unguarded and crashed outright on CI's genuinely
    // CUDA-library-less `provider-integration`/`submodule-integration`
    // runners, `cudarc-0.19.9/src/lib.rs:200`'s
    // `Unable to dynamically load the "cuda" shared library` panic). This
    // call needs the identical `catch_unwind` guard for the exact same
    // reason.
    let real_device_count =
        match std::panic::catch_unwind(cudarc::driver::CudaContext::device_count) {
            Ok(Ok(count)) => count,
            Ok(Err(_)) | Err(_) => {
                // No CUDA driver at all (or a version mismatch) -- for_device(1, ..)
                // must still construct successfully and report unavailable,
                // exactly like ordinal 0 does with no driver.
                let second = CudaProvider::for_device(1, "magnetar:provider/cuda:1");
                assert!(!second.is_available());
                assert_eq!(second.health(), ProviderHealth::Unavailable);
                return;
            }
        };
    let second_name = "magnetar:provider/cuda:1";
    let second = CudaProvider::for_device(1, second_name);
    assert_eq!(second.metadata().name, second_name);
    if real_device_count >= 2 {
        assert!(
            second.is_available(),
            "this host reports {real_device_count} real CUDA devices, so ordinal 1 must be found"
        );
        assert_eq!(second.health(), ProviderHealth::Available);
        assert_eq!(second.devices().len(), 1);
        let second_device_id = second.devices()[0].metadata().id.clone();
        assert_eq!(second_device_id.as_str(), "cuda:1");
        let primary = CudaProvider::new();
        if primary.is_available() {
            assert_ne!(
                primary.devices()[0].metadata().id,
                second_device_id,
                "ordinal 0 and ordinal 1 must be two genuinely distinct real Devices"
            );
        }
    } else {
        assert!(
            !second.is_available(),
            "this host reports only {real_device_count} real CUDA device(s), \
             so ordinal 1 must gracefully report unavailable, not construct a phantom Device"
        );
        assert_eq!(second.health(), ProviderHealth::Unavailable);
        assert!(second.devices().is_empty());
    }
}

/// Two `CudaProvider`s bound to two different real ordinals, each under
/// its own distinct name, can both register into one `Runtime`
/// simultaneously without a `ProviderAlreadyRegistered` collision -- the
/// real, load-bearing reason `for_device` takes a `provider_name` at all
/// (`ProviderLoader::register_provider` rejects a second registration
/// under an already-registered name outright). Gracefully proves nothing
/// on a single-GPU host (ordinal 1 registers as a real, distinct, merely
/// `Unavailable` Provider -- registration itself never depends on hardware
/// availability), and genuinely proves two-real-GPU concurrent
/// registration once run on a host with two or more real GPUs.
#[test]
fn two_distinct_ordinals_register_into_one_runtime_without_name_collision() {
    use magnetar_runtime::Runtime;
    use std::sync::Arc;

    let primary = CudaProvider::new();
    let second = CudaProvider::for_device(1, "magnetar:provider/cuda:1");
    let primary_available = primary.is_available();
    let second_available = second.is_available();

    let runtime = Runtime::builder()
        .register_provider(Arc::new(primary))
        .register_provider(Arc::new(second))
        .build()
        .expect("two CudaProviders under two distinct names must both register successfully");

    let mut expected_devices = 0;
    if primary_available {
        expected_devices += 1;
    }
    if second_available {
        expected_devices += 1;
    }
    assert_eq!(
        runtime.devices().count(),
        expected_devices,
        "the Runtime's shared Device registry must hold exactly the real Devices \
         each registered Provider actually found"
    );
}

#[test]
fn health_is_degraded_when_device_found_but_executor_missing() {
    let provider = CudaProvider::new();
    let Some(context) = provider.context() else {
        // No compatible driver/device on this host at all -- nothing to
        // simulate a partial failure against (GPU-less CI).
        return;
    };
    let device =
        crate::device::cuda_device_descriptor(&context, crate::provider::CUDA_PROVIDER_NAME)
            .expect("device discovery must succeed given a context already exists");
    let degraded = CudaProvider::with_device_but_no_executor_for_test(context, device);
    assert_eq!(
        degraded.health(),
        ProviderHealth::Degraded,
        "a Device found but no working executor must report Degraded, not Available"
    );
    assert!(degraded.execution_api().is_none());
    assert_eq!(
        degraded.devices().len(),
        1,
        "the Device itself is still real and should still be reported"
    );
}

#[test]
fn initialize_and_shutdown_are_infallible_regardless_of_hardware() {
    let provider = CudaProvider::new();
    provider.initialize().expect("initialize must not fail");
    provider.shutdown().expect("shutdown must not fail");
}

/// `docs/audits/cuda-provider-full-audit-2026-09-05.md`'s P1 finding: every
/// other hardware-gated test/conformance profile in this suite quietly
/// early-returns (`if !provider.is_available() { return; }`) when no GPU
/// is present, so a green report alone cannot distinguish "genuinely
/// exercised real hardware" from "silently skipped everywhere" -- the
/// audit's literal ask was an explicit `provider-hardware-cuda == Passed`
/// signal, not just "the report contains no Failed".
///
/// `#[ignore]`d by default for exactly that reason: it must never quietly
/// pass on a GPU-less machine the way the others correctly do. It exists
/// to be run explicitly, with `--include-ignored`, only by
/// `gpu-runner-smoke.yml` on `arc-gpu-magnetar`, which guarantees a real
/// GPU -- there, this test's failure means the self-hosted runner itself
/// lost GPU access (turning every other hardware-gated test in this suite
/// into a silent no-op pass), not "no GPU present" (never a valid state on
/// that specific job).
#[test]
#[ignore = "run explicitly via `cargo test -- --include-ignored` on a host guaranteed to have a GPU (arc-gpu-magnetar); every other test in this suite already covers the GPU-less path"]
fn hardware_conformance_actually_ran_not_silently_skipped() {
    let provider = CudaProvider::new();
    assert!(
        provider.is_available(),
        "this test only runs where a compatible CUDA driver/device is \
         guaranteed present -- if it fails, the runner lost GPU access"
    );
}

#[test]
fn a_resource_name_gives_its_decoder_layer() {
    use crate::executor::layer_of;
    assert_eq!(layer_of("layers.17.moe.experts_gate_proj"), Some(17));
    assert_eq!(
        layer_of("instance.weights.layers.3.moe.experts_up_proj"),
        Some(3)
    );
    assert_eq!(layer_of("lm_head"), None);
    assert_eq!(layer_of("layers.x.moe"), None);
}

/// An operation that runs out of Device memory runs again after each relief that gave something
/// back, until it fits; it is not run again when nothing was given back, nor for another error,
/// nor without end.
#[test]
fn an_operation_out_of_memory_runs_again_after_each_relief_until_it_fits() {
    use crate::executor::retry_while_relieved;
    let out_of_memory = |error: &&str| *error == "out of memory";

    // Fits after the second relief (the pool's idle memory was not enough, the arena was).
    let (mut runs, mut reliefs) = (0, 0);
    let result = retry_while_relieved(
        || {
            runs += 1;
            if runs < 3 {
                Err("out of memory")
            } else {
                Ok(runs)
            }
        },
        out_of_memory,
        || {
            reliefs += 1;
            true
        },
    );
    assert_eq!((result, reliefs), (Ok(3), 2));

    // Nothing left to give back: the error stays, after one run and no more.
    let mut runs = 0;
    let result: Result<u32, _> = retry_while_relieved(
        || {
            runs += 1;
            Err("out of memory")
        },
        out_of_memory,
        || false,
    );
    assert_eq!((result, runs), (Err("out of memory"), 1));

    // Another error is returned at once, with nothing given back.
    let mut relieved = false;
    let result: Result<u32, _> = retry_while_relieved(
        || Err("bad shape"),
        out_of_memory,
        || {
            relieved = true;
            true
        },
    );
    assert_eq!((result, relieved), (Err("bad shape"), false));

    // A relief that always gives something back and an operation that never fits end.
    let mut runs = 0;
    let result: Result<u32, _> = retry_while_relieved(
        || {
            runs += 1;
            Err("out of memory")
        },
        out_of_memory,
        || true,
    );
    assert_eq!(
        (result, runs),
        (Err("out of memory"), crate::executor::MEMORY_RELIEFS + 1)
    );
}

/// The reliefs of an operation that ran out of Device memory go in turn: each one but the last
/// gives back once, the last as often as it has something, and one with nothing to give is passed
/// over for the next.
#[test]
fn the_reliefs_of_an_operation_out_of_memory_go_in_turn() {
    use crate::executor::relieve_in_turn;
    let (mut pool, mut arena, mut matrices) = (0, 0, 0);
    let mut next = 0;
    let mut calls = Vec::new();
    for _ in 0..6 {
        let given = relieve_in_turn(
            &mut next,
            &mut [
                &mut || {
                    pool += 1;
                    true
                },
                &mut || {
                    arena += 1;
                    true
                },
                &mut || {
                    matrices += 1;
                    matrices <= 2
                },
            ],
        );
        calls.push(given);
    }
    // The pool once, the arena once, the matrices twice and then nothing, for ever.
    assert_eq!(calls, [true, true, true, true, false, false]);
    assert_eq!((pool, arena, matrices), (1, 1, 4));

    // A step with nothing to give is passed over in the same call.
    let (mut arena, mut matrices) = (0, 0);
    let mut next = 0;
    let given = relieve_in_turn(
        &mut next,
        &mut [
            &mut || false,
            &mut || {
                arena += 1;
                false
            },
            &mut || {
                matrices += 1;
                true
            },
        ],
    );
    assert_eq!((given, arena, matrices), (true, 1, 1));
}

/// The three parts of the free-memory figure add up (the driver's free bytes, the pool's idle
/// ones, the expert cache's), and a sum that overflows can only make the figure higher, never
/// lower than what an allocation can get.
#[test]
fn free_memory_adds_the_driver_the_idle_pool_and_the_expert_cache() {
    use crate::executor::{FreeMemory, PoolBytes};
    let total = |driver_free, [reserved, used]: [u64; 2], releasable| {
        FreeMemory {
            driver_free,
            pool: PoolBytes { reserved, used },
            releasable,
        }
        .total()
    };
    assert_eq!(total(100, [50, 20], 7), 137);
    // A pool with nothing idle, and no cache memory, leave the driver's figure.
    assert_eq!(total(100, [50, 50], 0), 100);
    // Used above reserved (the two attributes are read one after the other) is no idle memory,
    // not a negative one.
    assert_eq!(total(100, [50, 60], 7), 107);
    assert_eq!(total(u64::MAX - 1, [50, 20], 7), u64::MAX);
    assert_eq!(total(1, [u64::MAX, 0], u64::MAX), u64::MAX);
}

/// Each of the pool's bytes comes from its own attribute, and an attribute the driver does not
/// give leaves the pool unknown.
#[test]
fn the_pools_bytes_come_from_the_attributes_that_name_them() {
    use crate::executor::PoolBytes;
    use cudarc::driver::sys::CUmemPool_attribute::{
        CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT as RESERVED, CU_MEMPOOL_ATTR_USED_MEM_CURRENT as USED,
    };
    let given = [(RESERVED, 50), (USED, 20)];
    let from = |given: &[(_, u64)]| {
        PoolBytes::read(|asked| given.iter().find(|(name, _)| *name == asked).map(|p| p.1))
    };
    let pool = PoolBytes {
        reserved: 50,
        used: 20,
    };
    assert_eq!(from(&given), Some(pool));
    assert_eq!(pool.idle(), 30);
    assert_eq!(from(&given[..1]), None);
    assert_eq!(from(&given[1..]), None);
}

/// A Provider with no executor or no Device, and a Device that is not its own, report nothing.
#[test]
fn memory_and_hardware_are_unknown_for_a_device_that_is_not_this_providers() {
    use magnetar_core::device::DeviceId;
    let provider = CudaProvider::new();
    let other = DeviceId::new("cuda:not-a-device");
    assert_eq!(provider.free_memory_bytes(&other), None);
    assert_eq!(provider.hardware_identity(&other), None);
    // Not one of the multi-GPU Provider's members either; with no GPU it has no member at all.
    let multi = crate::multi::CudaMultiProvider::for_devices(&[0], "magnetar:provider/cuda-test");
    assert_eq!(multi.free_memory_bytes(&other), None);
    assert_eq!(multi.hardware_identity(&other), None);
}

/// The size of a KV store before it is created, spelled out: 8 rows of two 64-wide heads.
#[test]
fn a_kv_store_is_reported_with_everything_kept_beside_its_values() {
    use crate::kernels::kv_store_bytes;
    use magnetar_provider_api::KvStorePrecision::{Bf16, F32, Q2_0, Q4_0, Q8_0, Tq3, Tq4};
    let bytes = |precision, exact_rows| kv_store_bytes(precision, 8, 128, 64, exact_rows);
    assert_eq!(bytes(F32, 0), Some(8 * 128 * 4));
    // A compact store keeps one unused f32 element.
    assert_eq!(bytes(Bf16, 0), Some(8 * 128 * 2 + 4));
    assert_eq!(bytes(Q8_0, 0), Some(8 * 4 * 34 + 4));
    assert_eq!(bytes(Q4_0, 0), Some(8 * 4 * 18 + 4));
    // A TurboQuant one also keeps, in f32, 128 offsets, 64 signs, and 16 centroids with the 15
    // boundaries between them, or 8 with 7.
    let tq4 = 16 * (32 + 4) + 4 * (1 + 128 + 64 + 16 + 15);
    assert_eq!(bytes(Tq4, 0), Some(tq4));
    assert_eq!(bytes(Tq4, 3), Some(tq4 + 3 * 128 * 4));
    assert_eq!(
        bytes(Tq3, 0),
        Some(16 * (24 + 4) + 4 * (1 + 128 + 64 + 8 + 7))
    );
    // No creation path: `q2_0` has no Kernel, so no size either.
    assert_eq!(bytes(Q2_0, 0), None);
    // Shapes no store is created for: heads of 48 values, or wider than the Kernels read.
    assert_eq!(kv_store_bytes(Tq4, 8, 96, 48, 0), None);
    assert_eq!(kv_store_bytes(Tq4, 8, 1024, 1024, 0), None);
}

/// `quantize-kv-history`: a decode step has Kernels for K and V both in f32, in bfloat16 or in
/// `q8_0`, and for bfloat16 K beside `q8_0` or `q4_0` V. Any other pair is refused: the Kernel of
/// another one would read the rows as what they are not.
#[test]
fn a_decode_attention_kernel_is_chosen_by_the_precisions_of_both_k_and_v() {
    use crate::kernels::decode_attention_kernel;
    use magnetar_provider_api::KvStorePrecision::{self, Bf16, F32, Q4_0, Q8_0};
    let source = include_str!("kernels.cu");
    for (shape, name) in [
        ("", "attention_split_kernel"),
        ("gqa64_4_", "attention_split_gqa64_4_kernel"),
        ("gqa64_8_", "attention_split_gqa64_8_kernel"),
        ("gqa128_4_", "attention_split_gqa128_4_kernel"),
        ("gqa128_8_", "attention_split_gqa128_8_kernel"),
    ] {
        for of_k in KvStorePrecision::ALL {
            for of_v in KvStorePrecision::ALL {
                let rows = match (of_k, of_v) {
                    (F32, F32) => Some(""),
                    (Bf16, Bf16) => Some("bf16_"),
                    (Q8_0, Q8_0) => Some("q8_"),
                    (Bf16, Q8_0) => Some("bf16_q8_"),
                    (Bf16, Q4_0) => Some("bf16_q4_"),
                    _ => None,
                };
                let chosen = decode_attention_kernel(name, of_k, of_v, 128);
                let Some(rows) = rows else {
                    let error = chosen.expect_err("a pair without its Kernels");
                    assert_eq!(error.code, CudaErrorCode::DTypeUnsupported, "{error}");
                    continue;
                };
                let expected = format!("attention_split_{shape}{rows}kernel");
                assert_eq!(chosen.unwrap(), expected);
                assert!(
                    source.contains(&format!("{expected}("))
                        || source.contains(&format!("({expected},"))
                );
            }
        }
    }
}

/// `q8_attention_kernel` has no Kernel for a name it does not list: it answers an error, not a
/// panic, for a `q8_0` K and V pair.
#[test]
fn an_unlisted_decode_kernel_name_has_no_q8_variant_and_is_an_error() {
    use crate::kernels::decode_attention_kernel;
    use magnetar_provider_api::KvStorePrecision::Q8_0;
    let error = decode_attention_kernel("attention_unlisted_kernel", Q8_0, Q8_0, 64)
        .expect_err("a name with no q8_0 Kernel");
    assert_eq!(error.code, CudaErrorCode::DTypeUnsupported, "{error}");
}

/// `StagedBf16Q8` and `StagedBf16Q4` read each bfloat16 K row in 16-byte vectors: no grouped Kernel
/// of bfloat16 K beside `q8_0` or `q4_0` V is given for rows that are not a multiple of 8 values.
/// The other pairs, and the ungrouped Kernel, read one value at a time.
#[test]
fn a_bfloat16_k_beside_a_block_v_needs_a_row_width_of_whole_16_byte_vectors() {
    use crate::kernels::decode_attention_kernel;
    use magnetar_provider_api::KvStorePrecision::{Bf16, F32, Q4_0, Q8_0};
    let grouped = "attention_split_gqa64_4_kernel";
    for of_v in [Q8_0, Q4_0] {
        for width in [64, 128] {
            assert!(decode_attention_kernel(grouped, Bf16, of_v, width).is_ok());
        }
        for width in [4, 12] {
            let error = decode_attention_kernel(grouped, Bf16, of_v, width)
                .expect_err("not a multiple of 8");
            assert_eq!(error.code, CudaErrorCode::ShapeUnsupported, "{error}");
        }
        assert!(decode_attention_kernel("attention_split_kernel", Bf16, of_v, 12).is_ok());
    }
    for precision in [F32, Bf16, Q8_0] {
        assert!(decode_attention_kernel(grouped, precision, precision, 12).is_ok());
    }
}

/// A weight is as large as all its holders: each replica counts, a member
/// without it adds nothing, and nobody holding it is not zero bytes.
#[test]
fn a_weight_held_by_several_members_counts_every_copy() {
    use crate::multi::total_held;
    let of = |members: &[Option<u64>]| total_held(members.iter().copied());
    assert_eq!(of(&[Some(100), Some(100)]), Some(200));
    assert_eq!(of(&[None, Some(60), Some(40)]), Some(100));
    assert_eq!(of(&[Some(0)]), Some(0));
    assert_eq!(of(&[None, None]), None);
    assert_eq!(of(&[]), None);
}

#[test]
fn host_transfers_of_several_devices_add_up() {
    let transfers = |uploads, upload_bytes, downloads, download_bytes| crate::HostTransfers {
        uploads,
        upload_bytes,
        downloads,
        download_bytes,
    };
    let sum: crate::HostTransfers = [transfers(1, 20, 3, 400), transfers(5, 60, 7, 800)]
        .into_iter()
        .sum();
    assert_eq!(sum, transfers(6, 80, 10, 1200));
}
