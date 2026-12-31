//! Numerical conformance: `CudaKernels` output checked against
//! `providers/cpu`'s reference functions on the same small fixtures
//! (`provider-roadmap`'s "Reference CPU Remains Correctness Baseline" /
//! `cuda-provider`'s "CUDA Kernels Match Reference CPU Semantics").
//!
//! Every test here skips cleanly (returns without assertions) when no
//! compatible CUDA driver/device is present, rather than failing --
//! `cuda-provider`'s conformance scope is explicitly hardware-gated (see
//! `design.md`'s "graceful unavailability" decision and tasks.md 9.3).
//! These tests run only on the GPU runner: without a GPU, `kernels_or_skip`
//! returns first, so a pass on a machine with no GPU means every test
//! skipped, not that the kernels were checked.
//!
//! Each test uploads its `HostTensor` fixtures once via
//! [`CudaKernels::upload`] and downloads the kernel's output once via
//! [`CudaKernels::download`] -- the same two host/device crossing points
//! `CudaExecutor` itself uses, not an implicit per-kernel round trip.

use magnetar_core::operator::RopeYarnFrequencyScaling;
use magnetar_provider_api::operator_semantics::AttentionByRow;
use magnetar_provider_api::{HostTensor, KvStorePrecision};
use magnetar_provider_api::{
    RowSelection, RowSelectionRequest, SamplingCandidateRequest, SamplingCandidates,
};
use magnetar_provider_api::{packed_weight::PackedWeight, packed_weight::PackedWeightFormat};

use crate::half_precision;
use crate::kernels::{
    CudaDeviceBuffer, CudaHalfDType, CudaKernels, CudaRope, CudaRopePairing, HostTransfers,
    Int8Activations, PinnedStage, TqDecodeSchedule,
};
use crate::provider::CudaProvider;

const TOLERANCE: f32 = 1e-3;

/// Set, to the path of a marker file, in the environment of a process that runs one test of its
/// own with every kernel loaded at its start ([`ran_in_an_eager_child`]).
const EAGER_TEST_CHILD: &str = "MAGNETAR_EAGER_TEST_CHILD";

/// For a test whose Device waits for the host while the host launches kernels of its own (a
/// captured layer's wait, a routed layer's): the driver loads a kernel's code at its first
/// launch, that load does not go ahead while another kernel of the context runs, and a load
/// pending blocks the work behind it, so a first launch in the process (this test's server, or
/// any other test's) during the wait leaves the wait unended. Loading every kernel at the
/// process's start (`CUDA_MODULE_LOADING=EAGER`) is decided when CUDA starts, so the test runs
/// again in a process of its own that has the setting, and passes when that one does.
///
/// Returns `true` in the process that ran the child (the test is over: it passed or failed
/// here), `false` in the child itself, where the test goes on for real. A child that found no
/// test of that name would pass with nothing run, so it leaves a marker the parent looks for.
pub(crate) fn ran_in_an_eager_child(test: &str) -> bool {
    ran_in_an_eager_child_with(test, &[])
}

/// [`ran_in_an_eager_child`] with more variables in the child's environment, for a setting the
/// Provider reads once a process.
fn ran_in_an_eager_child_with(test: &str, variables: &[(&str, &str)]) -> bool {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};
    if let Some(marker) = std::env::var_os(EAGER_TEST_CHILD) {
        std::fs::write(marker, b"ran").expect("the marker is written");
        return false;
    }
    let marker = std::env::temp_dir().join(format!(
        "magnetar-eager-test-{}-{}",
        std::process::id(),
        test.replace("::", "-")
    ));
    let _ = std::fs::remove_file(&marker);
    let mut child = Command::new(std::env::current_exe().expect("the test binary's path"))
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env("CUDA_MODULE_LOADING", "EAGER")
        .envs(variables.iter().copied())
        .env(EAGER_TEST_CHILD, &marker)
        .stdin(Stdio::null())
        .spawn()
        .expect("the test binary starts again");
    let started = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("the child can be polled") {
            break status;
        }
        if started.elapsed() > Duration::from_secs(1000) {
            let _ = child.kill();
            panic!("{test}, run in a process of its own, did not end in 1000 s");
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    assert!(
        status.success(),
        "{test} failed in the process of its own: {status}"
    );
    assert!(
        marker.exists(),
        "the process of its own found no test named {test}"
    );
    let _ = std::fs::remove_file(&marker);
    true
}

/// Every packed product on int8 activations, or none.
fn int8_mode(on: bool) -> Int8Activations {
    if on {
        Int8Activations::Always
    } else {
        Int8Activations::Never
    }
}

fn kernels_or_skip() -> Option<CudaKernels> {
    let provider = CudaProvider::new();
    // Without a Device the test says so (`SKIPPED ...`), and fails under MAGNETAR_REQUIRE_CUDA=1,
    // instead of passing with nothing checked.
    let Some(context) = provider.context() else {
        let current = std::thread::current();
        crate::tests::no_device_skip(current.name().unwrap_or("a CUDA conformance test"));
        return None;
    };
    let kernels = CudaKernels::compile_and_load(&context).expect(
        "kernel compilation must succeed on a machine that already passed device discovery",
    );
    // The f32-activation Kernels, which these tests compare with the
    // Reference CPU tightly; the int8-activation test turns them on.
    kernels.set_int8_activations(int8_mode(false));
    // Three bfloat16 terms on long packed prefills, whatever the environment asks for, for the
    // same reason. The option is the process's: every test sets the same value, and the test of
    // two terms has its own process.
    crate::kernels::set_packed_prefill_two_terms(Some(false));
    Some(kernels)
}

fn upload(kernels: &CudaKernels, tensor: &HostTensor) -> CudaDeviceBuffer {
    kernels.upload(tensor).expect("upload must succeed")
}

fn download(kernels: &CudaKernels, buffer: &CudaDeviceBuffer) -> HostTensor {
    kernels.download(buffer).expect("download must succeed")
}

/// Asserts what crossed since `before`: `[uploads, upload_bytes, downloads, download_bytes]`.
fn assert_crossed(kernels: &CudaKernels, before: HostTransfers, crossed: [u64; 4]) {
    let now = kernels.host_transfers();
    assert_eq!(
        [
            now.uploads - before.uploads,
            now.upload_bytes - before.upload_bytes,
            now.downloads - before.downloads,
            now.download_bytes - before.download_bytes,
        ],
        crossed
    );
}

fn assert_close(actual: &HostTensor, expected: &HostTensor) {
    assert_eq!(
        actual.shape, expected.shape,
        "shape mismatch: {:?} vs {:?}",
        actual.shape, expected.shape
    );
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= TOLERANCE,
            "element {index}: cuda={a} reference-cpu={e} exceeds tolerance {TOLERANCE}"
        );
    }
}

#[test]
fn add_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::add(&a, &b).unwrap();
    let actual_dev = kernels
        .add(&upload(&kernels, &a), &upload(&kernels, &b))
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// Real Qwen2/2.5 QKV projection bias: `[rows, cols] + [cols]`, the bias
/// row broadcast across every row -- `providers/cpu::add`'s own broadcast
/// extension, dispatched here to CUDA's separate `bias_add_kernel`.
#[test]
fn add_broadcasts_a_bias_row_matching_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let bias = HostTensor::new([2], [100.0, 1000.0]).unwrap();
    let expected = magnetar_provider_cpu::add(&a, &bias).unwrap();
    let actual_dev = kernels
        .add(&upload(&kernels, &a), &upload(&kernels, &bias))
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// KV-history concatenation's exact contract
/// (`implement-device-resident-multi-step-cuda-decode`): stacking a
/// growing historical K/V (`a`) above this step's newly computed K/V
/// (`b`), both real Device-resident CUDA buffers, matching
/// `magnetar_provider_cpu::concat`'s output exactly.
#[test]
fn concat_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([1, 3], [7.0, 8.0, 9.0]).unwrap();
    let expected = magnetar_provider_cpu::concat(&a, &b).unwrap();
    let actual_dev = kernels
        .concat(&upload(&kernels, &a), &upload(&kernels, &b))
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn mul_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::mul(&a, &b).unwrap();
    let actual_dev = kernels
        .mul(&upload(&kernels, &a), &upload(&kernels, &b))
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn silu_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let input = HostTensor::new([2, 3], [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0]).unwrap();
    let expected = magnetar_provider_cpu::silu(&input);
    let actual_dev = kernels.silu(&upload(&kernels, &input)).unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn softmax_rows_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let input = HostTensor::new([2, 3], [1.0, 2.0, 3.0, -1.0, 0.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::softmax_rows(&input).unwrap();
    let actual_dev = kernels.softmax_rows(&upload(&kernels, &input)).unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn embedding_lookup_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let table = HostTensor::new(
        [4, 3],
        [0.0, 0.1, 0.2, 1.0, 1.1, 1.2, 2.0, 2.1, 2.2, 3.0, 3.1, 3.2],
    )
    .unwrap();
    let ids = HostTensor::new([3], [0.0, 2.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::embedding_lookup(&table, &ids).unwrap();
    let actual_dev = kernels
        .embedding_lookup(&upload(&kernels, &table), &upload(&kernels, &ids))
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn embedding_lookup_rejects_out_of_range_id_before_dispatch() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let table = HostTensor::new([2, 2], [0.0, 0.0, 0.0, 0.0]).unwrap();
    let ids = HostTensor::new([1], [5.0]).unwrap();
    assert!(
        kernels
            .embedding_lookup(&upload(&kernels, &table), &upload(&kernels, &ids))
            .is_err()
    );
}

#[test]
fn rmsnorm_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let input = HostTensor::new([2, 3], [1.0, 2.0, 3.0, -1.0, 0.5, 2.0]).unwrap();
    let weight = HostTensor::new([3], [1.0, 0.5, 2.0]).unwrap();
    let expected = magnetar_provider_cpu::rmsnorm(&input, &weight, 1e-5).unwrap();
    let actual_dev = kernels
        .rmsnorm(&upload(&kernels, &input), &upload(&kernels, &weight), 1e-5)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn rope_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let input = HostTensor::new([2, 4], [1.0, 0.0, 0.0, 1.0, 0.5, 0.5, -0.5, -0.5]).unwrap();
    let expected = magnetar_provider_cpu::rope(&input, 10000.0, 1.0, 4, 0, 1).unwrap();
    let actual_dev = kernels
        .rope(&upload(&kernels, &input), 10000.0, 1.0, 4, 0, 1)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// `make-first-native-cuda-hot-path-device-resident` task 3.8: a genuine
/// multi-head call (`head_count > 1`, `dimension == head_width`) must
/// match `providers/cpu`'s corrected implementation on real hardware, not
/// just the single-block case above.
#[test]
fn rope_multi_head_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 2 rows, head_count = 4, head_width = 2 -> cols = 8.
    let data: Vec<f32> = (0..16).map(|i| i as f32 * 0.25 - 2.0).collect();
    let input = HostTensor::new([2, 8], data).unwrap();
    let expected = magnetar_provider_cpu::rope(&input, 10000.0, 1.0, 2, 3, 4).unwrap();
    let actual_dev = kernels
        .rope(&upload(&kernels, &input), 10000.0, 1.0, 2, 3, 4)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// Partial RoPE on real hardware: `dimension < head_width` must rotate
/// only the first `dimension` columns of each head's block, matching
/// `providers/cpu`'s corrected implementation -- including the untouched
/// tail, which the kernel now preserves via a device-to-device copy seed
/// rather than a zero-allocation.
#[test]
fn rope_partial_rotation_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 2 rows, head_count = 2, head_width = 4, dimension = 2 (partial).
    let data: Vec<f32> = (0..16).map(|i| i as f32 * 0.1 - 0.8).collect();
    let input = HostTensor::new([2, 8], data).unwrap();
    let expected = magnetar_provider_cpu::rope(&input, 10000.0, 1.0, 2, 0, 2).unwrap();
    let actual_dev = kernels
        .rope(&upload(&kernels, &input), 10000.0, 1.0, 2, 0, 2)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// GQA-shaped case on real hardware: a smaller `head_count` (as K would
/// have relative to Q under grouped-query attention) must also match
/// `providers/cpu`'s corrected implementation, independently of any other
/// `head_count`.
#[test]
fn rope_gqa_shaped_head_count_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 2 rows, head_count = 2 (e.g. kv_head_count), head_width = 4.
    let data: Vec<f32> = (0..16).map(|i| i as f32 * 0.05).collect();
    let input = HostTensor::new([2, 8], data).unwrap();
    let expected = magnetar_provider_cpu::rope(&input, 10000.0, 1.0, 4, 1, 2).unwrap();
    let actual_dev = kernels
        .rope(&upload(&kernels, &input), 10000.0, 1.0, 4, 1, 2)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn matmul_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([3, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::matmul(&a, &b, false, false).unwrap();
    let actual_dev = kernels
        .matmul(&upload(&kernels, &a), &upload(&kernels, &b), false, false)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn matmul_transposed_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([3, 2], [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();
    let b = HostTensor::new([3, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::matmul(&a, &b, true, false).unwrap();
    let actual_dev = kernels
        .matmul(&upload(&kernels, &a), &upload(&kernels, &b), true, false)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// `matmul_bias` (the Runtime's fused `matmul-bias`) against providers/cpu,
/// and bit-identical to this Provider's own `matmul` followed by `add`, on
/// the split-K path and the transposed fallback path.
#[test]
fn matmul_bias_matches_reference_cpu_and_unfused_device_result() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1e-4)
            .collect()
    };
    for (m, k, n, transpose_a) in [(1, 1000, 70, false), (3, 129, 65, false), (4, 50, 40, true)] {
        let a = if transpose_a {
            HostTensor::new([k, m], values(m * k, 1)).unwrap()
        } else {
            HostTensor::new([m, k], values(m * k, 1)).unwrap()
        };
        let b = HostTensor::new([k, n], values(k * n, 2)).unwrap();
        let bias = HostTensor::new([n], values(n, 3)).unwrap();
        let expected = magnetar_provider_cpu::add(
            &magnetar_provider_cpu::matmul(&a, &b, transpose_a, false).unwrap(),
            &bias,
        )
        .unwrap();
        let (a_dev, b_dev, bias_dev) = (
            upload(&kernels, &a),
            upload(&kernels, &b),
            upload(&kernels, &bias),
        );
        let fused = download(
            &kernels,
            &kernels
                .matmul_bias(&a_dev, &b_dev, &bias_dev, transpose_a, false)
                .unwrap(),
        );
        assert_close(&fused, &expected);
        let unfused = download(
            &kernels,
            &kernels
                .add(
                    &kernels.matmul(&a_dev, &b_dev, transpose_a, false).unwrap(),
                    &bias_dev,
                )
                .unwrap(),
        );
        assert_eq!(
            fused.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            unfused.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}

/// `matmul_residual` and `silu_mul` (the Runtime's fused `matmul-residual`
/// and `silu-mul`) against providers/cpu, and bit-identical to this
/// Provider's own unfused pairs.
#[test]
fn matmul_residual_and_silu_mul_match_reference_cpu_and_unfused_device_results() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1e-4)
            .collect()
    };
    let bits = |tensor: &HostTensor| tensor.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (m, k, n, transpose_a) in [(1, 1000, 70, false), (3, 129, 65, false), (4, 50, 40, true)] {
        let a = if transpose_a {
            HostTensor::new([k, m], values(m * k, 1)).unwrap()
        } else {
            HostTensor::new([m, k], values(m * k, 1)).unwrap()
        };
        let b = HostTensor::new([k, n], values(k * n, 2)).unwrap();
        let residual = HostTensor::new([m, n], values(m * n, 3)).unwrap();
        let expected = magnetar_provider_cpu::residual_add(
            &residual,
            &magnetar_provider_cpu::matmul(&a, &b, transpose_a, false).unwrap(),
        )
        .unwrap();
        let (a_dev, b_dev, residual_dev) = (
            upload(&kernels, &a),
            upload(&kernels, &b),
            upload(&kernels, &residual),
        );
        let fused = download(
            &kernels,
            &kernels
                .matmul_residual(&a_dev, &b_dev, &residual_dev, transpose_a, false)
                .unwrap(),
        );
        assert_close(&fused, &expected);
        let unfused = download(
            &kernels,
            &kernels
                .residual_add(
                    &residual_dev,
                    &kernels.matmul(&a_dev, &b_dev, transpose_a, false).unwrap(),
                )
                .unwrap(),
        );
        assert_eq!(bits(&fused), bits(&unfused));
    }

    let gate = HostTensor::new([3, 70], values(210, 4)).unwrap();
    let up = HostTensor::new([3, 70], values(210, 5)).unwrap();
    let expected = magnetar_provider_cpu::mul(&magnetar_provider_cpu::silu(&gate), &up).unwrap();
    let (gate_dev, up_dev) = (upload(&kernels, &gate), upload(&kernels, &up));
    let fused = download(&kernels, &kernels.silu_mul(&gate_dev, &up_dev).unwrap());
    assert_close(&fused, &expected);
    let unfused = download(
        &kernels,
        &kernels
            .mul(&kernels.silu(&gate_dev).unwrap(), &up_dev)
            .unwrap(),
    );
    assert_eq!(bits(&fused), bits(&unfused));
}

/// The block-per-row `rmsnorm_kernel` on a width that is not a multiple of
/// its thread count, with a broadcast and a per-row weight.
#[test]
fn block_rmsnorm_matches_reference_cpu_on_wide_rows() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (rows, cols) = (3u64, 1000u64);
    let data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
        .collect();
    let input = HostTensor::new([rows, cols], data).unwrap();
    for weight in [
        HostTensor::new(
            [cols],
            (0..cols).map(|i| 0.5 + i as f32 * 1e-3).collect::<Vec<_>>(),
        )
        .unwrap(),
        HostTensor::new(
            [rows, cols],
            (0..rows * cols)
                .map(|i| 1.0 - (i % 17) as f32 * 0.01)
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    ] {
        let expected = magnetar_provider_cpu::rmsnorm(&input, &weight, 1e-6).unwrap();
        let actual_dev = kernels
            .rmsnorm(&upload(&kernels, &input), &upload(&kernels, &weight), 1e-6)
            .unwrap();
        assert_close(&download(&kernels, &actual_dev), &expected);
    }
}

/// A norm's weight is a rank-1 tensor. `upload_weight` keeps a vector dense even when it is long
/// enough and holds only bfloat16 values (only a matrix is compacted), and the rmsnorm that binds
/// it serves the Reference CPU result.
#[test]
fn a_rank_one_norm_weight_stays_dense_and_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let cols = crate::kernels::COMPACT_WEIGHT_MIN_ELEMENTS as u64;
    let rows = 2u64;
    let input = HostTensor::new(
        [rows, cols],
        (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let weight = HostTensor::new([cols], bf16_exact_values(cols as usize, 5)).unwrap();
    let dense = kernels.upload_weight(&weight).unwrap();
    assert!(!dense.is_compact());
    assert_eq!(bits(&download(&kernels, &dense)), bits(&weight));
    let expected = magnetar_provider_cpu::rmsnorm(&input, &weight, 1e-6).unwrap();
    let actual_dev = kernels
        .rmsnorm(&upload(&kernels, &input), &dense, 1e-6)
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// `matmul_split_k_kernel`: column counts that are not a multiple of 32,
/// an inner dimension that is not a multiple of the split, one-row (decode)
/// and multi-row (prefill) shapes, and a transposed `a`.
#[test]
fn split_k_matmul_matches_reference_cpu_on_uneven_shapes() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let values = |count: u64, seed: u64| -> Vec<f32> {
        (0..count)
            .map(|i| (((i * 7919 + seed * 104_729) % 2001) as f32 - 1000.0) * 1e-4)
            .collect()
    };
    for (m, k, n, transpose_a) in [
        (1, 1000, 70, false),
        (1, 37, 33, false),
        (3, 129, 65, false),
        (5, 64, 1, false),
        (4, 50, 40, true),
    ] {
        let a = if transpose_a {
            HostTensor::new([k, m], values(m * k, 1)).unwrap()
        } else {
            HostTensor::new([m, k], values(m * k, 1)).unwrap()
        };
        let b = HostTensor::new([k, n], values(k * n, 2)).unwrap();
        let expected = magnetar_provider_cpu::matmul(&a, &b, transpose_a, false).unwrap();
        let actual_dev = kernels
            .matmul(
                &upload(&kernels, &a),
                &upload(&kernels, &b),
                transpose_a,
                false,
            )
            .unwrap();
        assert_close(&download(&kernels, &actual_dev), &expected);
    }
}

/// `gated-matmul` (the Runtime's fused SwiGLU projection) is bit-identical
/// to its two matmuls followed by `silu-mul`, with full and compact
/// weights, one- and multi-row inputs, and on its transposed fallback.
#[test]
fn gated_matmul_is_bit_identical_to_two_matmuls_and_silu_mul() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let bits = |tensor: &HostTensor| tensor.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (m, k, n) in [(1u64, 896u64, 4864u64), (3, 96, 1000), (2, 37, 33)] {
        let a = upload(
            &kernels,
            &HostTensor::new([m, k], bf16_exact_values((m * k) as usize, 1)).unwrap(),
        );
        let gate = HostTensor::new([k, n], bf16_exact_values((k * n) as usize, 2)).unwrap();
        let up = HostTensor::new([k, n], bf16_exact_values((k * n) as usize, 3)).unwrap();
        let unfused = |gate: &CudaDeviceBuffer, up: &CudaDeviceBuffer| {
            let gate = kernels.matmul(&a, gate, false, false).unwrap();
            let up = kernels.matmul(&a, up, false, false).unwrap();
            download(&kernels, &kernels.silu_mul(&gate, &up).unwrap())
        };
        let (full_gate, full_up) = (upload(&kernels, &gate), upload(&kernels, &up));
        let fused = kernels
            .gated_matmul(&a, &full_gate, &full_up, false, false)
            .unwrap();
        assert_eq!(fused.shape, vec![m, n]);
        assert_eq!(
            bits(&download(&kernels, &fused)),
            bits(&unfused(&full_gate, &full_up)),
            "[{m}, {k}] x [{k}, {n}], f32 weights"
        );
        let (compact_gate, compact_up) = (
            kernels.upload_weight(&gate).unwrap(),
            kernels.upload_weight(&up).unwrap(),
        );
        let fused = kernels
            .gated_matmul(&a, &compact_gate, &compact_up, false, false)
            .unwrap();
        assert_eq!(
            bits(&download(&kernels, &fused)),
            bits(&unfused(&compact_gate, &compact_up)),
            "[{m}, {k}] x [{k}, {n}], compact weights"
        );
        // F16 weights, and an F16 one beside an f32 or a bfloat16 one.
        let f16_gate = HostTensor::new([k, n], f16_weight_values(k, n, 8)).unwrap();
        let f16_up = HostTensor::new([k, n], f16_weight_values(k, n, 9)).unwrap();
        // Below the threshold a weight stays f32.
        let compacted = (k * n) as usize >= crate::kernels::COMPACT_WEIGHT_MIN_ELEMENTS;
        let half_gate = kernels.upload_weight(&f16_gate).unwrap();
        let half_up = kernels.upload_weight(&f16_up).unwrap();
        assert_eq!(half_gate.is_f16() && half_up.is_f16(), compacted);
        let plain = unfused(&upload(&kernels, &f16_gate), &upload(&kernels, &f16_up));
        for (gate, up, expected) in [
            (&half_gate, &half_up, plain.clone()),
            (&half_gate, &upload(&kernels, &f16_up), plain.clone()),
            (&upload(&kernels, &f16_gate), &half_up, plain.clone()),
            (&half_gate, &compact_up, unfused(&half_gate, &compact_up)),
            (&compact_gate, &half_up, unfused(&compact_gate, &half_up)),
        ] {
            let fused = kernels.gated_matmul(&a, gate, up, false, false).unwrap();
            assert_eq!(
                bits(&download(&kernels, &fused)),
                bits(&expected),
                "[{m}, {k}] x [{k}, {n}], F16 weights"
            );
        }
    }
    // Transposed weights take the three-launch fallback.
    let a = upload(
        &kernels,
        &HostTensor::new([2, 8], bf16_exact_values(16, 4)).unwrap(),
    );
    let gate = upload(
        &kernels,
        &HostTensor::new([5, 8], bf16_exact_values(40, 5)).unwrap(),
    );
    let up = upload(
        &kernels,
        &HostTensor::new([5, 8], bf16_exact_values(40, 6)).unwrap(),
    );
    let fused = kernels.gated_matmul(&a, &gate, &up, false, true).unwrap();
    let expected = kernels
        .silu_mul(
            &kernels.matmul(&a, &gate, false, true).unwrap(),
            &kernels.matmul(&a, &up, false, true).unwrap(),
        )
        .unwrap();
    assert_eq!(
        bits(&download(&kernels, &fused)),
        bits(&download(&kernels, &expected))
    );
    // Weights of different shapes are refused.
    let other = upload(
        &kernels,
        &HostTensor::new([8, 4], bf16_exact_values(32, 7)).unwrap(),
    );
    assert!(
        kernels
            .gated_matmul(&a, &gate, &other, false, true)
            .is_err()
    );
}

/// Greedy selection on the Device picks the column host greedy selection
/// picks: the highest finite, non-excluded score after the temperature
/// division, ties (including -0 against +0) going to the lowest column.
#[test]
fn greedy_select_matches_host_greedy_selection() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let host = |scores: &[f32], excluded: &[std::ops::Range<u64>], temperature: f32| {
        let mut best: Option<(f32, u64)> = None;
        for (column, &score) in scores.iter().enumerate() {
            let column = column as u64;
            if !score.is_finite() || excluded.iter().any(|range| range.contains(&column)) {
                continue;
            }
            let score = if temperature == 0.0 {
                score
            } else {
                score / temperature
            };
            if best.is_none_or(|(value, _)| score > value) {
                best = Some((score, column));
            }
        }
        best.map(|(_, column)| column)
    };
    let mut state = 0x9e37_79b9_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for round in 0..40 {
        let cols = [151_936u64, 1000, 33, 7][round % 4];
        let rows = 1 + (round as u64 % 3);
        // Coarse values so ties are common.
        let mut data: Vec<f32> = (0..rows * cols)
            .map(|_| ((next() % 64) as f32 - 32.0) * 0.25)
            .collect();
        for _ in 0..4 {
            let index = (next() % (rows * cols)) as usize;
            data[index] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0][(next() % 4) as usize];
        }
        let excluded: Vec<std::ops::Range<u64>> = (0..(next() % 4))
            .map(|_| {
                let start = next() % cols;
                start..(start + 1 + next() % 5).min(cols)
            })
            .collect();
        let temperature = [0.0f32, 1.0, 0.7, 1.3][round % 4];
        let row = next() % rows;
        let logits = upload(
            &kernels,
            &HostTensor::new([rows, cols], data.clone()).unwrap(),
        );
        let row_scores = &data[(row * cols) as usize..((row + 1) * cols) as usize];
        assert_eq!(
            kernels
                .greedy_select(&logits, row, &excluded, temperature)
                .unwrap(),
            host(row_scores, &excluded, temperature),
            "round {round}: [{rows}, {cols}] row {row}, temperature {temperature}"
        );
    }
    // -0 and +0 compare equal: the lower column wins.
    let logits = upload(
        &kernels,
        &HostTensor::new([1, 3], vec![-1.0, 0.0, -0.0]).unwrap(),
    );
    assert_eq!(
        kernels.greedy_select(&logits, 0, &[], 0.0).unwrap(),
        Some(1)
    );
    let logits = upload(
        &kernels,
        &HostTensor::new([1, 3], vec![-1.0, -0.0, 0.0]).unwrap(),
    );
    assert_eq!(
        kernels.greedy_select(&logits, 0, &[], 0.0).unwrap(),
        Some(1)
    );
    // Nothing eligible.
    let logits = upload(
        &kernels,
        &HostTensor::new([1, 3], vec![1.0, f32::NAN, 2.0]).unwrap(),
    );
    assert_eq!(
        kernels
            .greedy_select(&logits, 0, &[0..1, 2..3], 0.0)
            .unwrap(),
        None
    );
    // A row past the logits is refused.
    assert!(kernels.greedy_select(&logits, 1, &[], 0.0).is_err());
}

/// What `ProviderExecutionApi::select_sampling_candidates` specifies, over
/// host scores, among the columns that `allowed` allows.
fn host_sampling_candidates(
    scores: &[f32],
    request: &SamplingCandidateRequest,
    allowed: Option<&[u64]>,
) -> Option<SamplingCandidates> {
    let mut skipped: Vec<bool> = (0..scores.len())
        .map(|column| !allows(allowed, column as u64))
        .collect();
    for range in &request.excluded {
        skipped[range.start as usize..range.end as usize].fill(true);
    }
    let excluded = skipped.clone();
    for column in &request.always {
        skipped[*column as usize] = true;
    }
    let ranked = |column: usize| scores[column].is_finite() && !skipped[column];
    let maximum = (0..scores.len())
        .filter(|column| ranked(*column))
        .map(|column| scores[column])
        .reduce(f32::max)?;
    let cut = maximum - request.margin;
    let near = |column: usize| ranked(column) && scores[column] >= cut;
    if (0..scores.len()).filter(|column| near(*column)).count() > request.limit as usize {
        return None;
    }
    let scores = (0..scores.len())
        .filter(|column| {
            near(*column) || (skipped[*column] && !excluded[*column] && scores[*column].is_finite())
        })
        .map(|column| (column as u32, scores[column]))
        .collect();
    Some(SamplingCandidates { cut, scores })
}

/// Whether `allowed` allows `column`.
fn allows(allowed: Option<&[u64]>, column: u64) -> bool {
    allowed.is_none_or(|words| words[column as usize / 64] >> (column % 64) & 1 == 1)
}

/// The Device returns exactly the columns, scores and cut a host pass over
/// the row gives, bit for bit, or nothing when the host pass gives nothing.
#[test]
fn sampling_candidates_match_a_host_selection() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let mut state = 0x51ed_270b_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let bits = |candidates: Option<SamplingCandidates>| {
        candidates.map(|candidates| {
            let scores: Vec<(u32, u32)> = candidates
                .scores
                .iter()
                .map(|(column, score)| (*column, score.to_bits()))
                .collect();
            (candidates.cut.to_bits(), scores)
        })
    };
    let (mut few, mut second_download, mut refused, mut empty) = (0, 0, 0, 0);
    for round in 0..60 {
        let cols = [151_936_u64, 1000, 33, 7, 65_537][round % 5];
        let rows = 1 + (round as u64 % 3);
        // Coarse values so ties at the cut are common.
        let mut data: Vec<f32> = (0..rows * cols)
            .map(|_| ((next() % 256) as f32 - 128.0) * 0.125)
            .collect();
        for _ in 0..6 {
            let index = (next() % (rows * cols)) as usize;
            data[index] =
                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 40.0][(next() % 5) as usize];
        }
        let row = next() % rows;
        if round % 12 == 7 {
            data[(row * cols) as usize..((row + 1) * cols) as usize].fill(f32::NAN);
        }
        let excluded: Vec<std::ops::Range<u64>> = (0..(next() % 4))
            .map(|_| {
                let start = next() % cols;
                start..(start + 1 + next() % 5).min(cols)
            })
            .collect();
        let always: std::collections::BTreeSet<u32> = (0..[0, 5, 700][round % 3])
            .map(|_| (next() % cols) as u32)
            .collect();
        let request = SamplingCandidateRequest {
            excluded,
            always: always.into_iter().collect(),
            margin: [0.0, 0.5, 4.0, 12.6][(next() % 4) as usize],
            limit: [16_384, 16_384, 64, 1 << 20][(next() % 4) as usize],
        };
        let logits = upload(
            &kernels,
            &HostTensor::new([rows, cols], data.clone()).unwrap(),
        );
        let expected = host_sampling_candidates(
            &data[(row * cols) as usize..][..cols as usize],
            &request,
            None,
        );
        match &expected {
            Some(found) if found.scores.len() > 512 + request.always.len() => second_download += 1,
            Some(_) => few += 1,
            None if round % 12 == 7 => empty += 1,
            None => refused += 1,
        }
        assert_eq!(
            bits(kernels.sampling_candidates(&logits, row, &request).unwrap()),
            bits(expected),
            "round {round}: [{rows}, {cols}] row {row}, margin {}, limit {}",
            request.margin,
            request.limit
        );
    }
    assert!(
        few > 0 && second_download > 0 && refused > 0 && empty > 0,
        "{few} short, {second_download} long, {refused} past the limit, {empty} empty"
    );
    // A row past the logits and columns out of order are refused.
    let logits = upload(
        &kernels,
        &HostTensor::new([1, 3], vec![1.0, 0.0, 2.0]).unwrap(),
    );
    let request = SamplingCandidateRequest {
        limit: 8,
        ..Default::default()
    };
    assert!(kernels.sampling_candidates(&logits, 1, &request).is_err());
    for always in [vec![1, 0], vec![1, 1], vec![3]] {
        let request = SamplingCandidateRequest {
            always,
            ..request.clone()
        };
        assert!(kernels.sampling_candidates(&logits, 0, &request).is_err());
    }
    // A negative or NaN margin answers None although the row has eligible
    // columns (1.0 and 2.0 here). The host selection over the same row would
    // answer Some, with a cut above the maximum (or a NaN cut) and no column
    // within it, so the Device refuses the step instead.
    let logits = upload(
        &kernels,
        &HostTensor::new([1, 3], vec![1.0, 0.5, 2.0]).unwrap(),
    );
    for margin in [-1.0, f32::NAN] {
        let request = SamplingCandidateRequest {
            margin,
            limit: 8,
            ..Default::default()
        };
        assert!(
            kernels
                .sampling_candidates(&logits, 0, &request)
                .unwrap()
                .is_none(),
            "margin {margin} on a row with eligible columns"
        );
    }
}

/// Rows asked for together, each for something else, get the answers that a
/// host pass over each gives, whichever of them has none, and whatever the
/// order they are asked in. Some allow any column, others a few or most.
#[test]
fn rows_selected_together_match_a_host_selection_of_each() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let mut state = 0x2f6e_2b1d_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let greedy = |scores: &[f32], request: &SamplingCandidateRequest, allowed: Option<&[u64]>| {
        let temperature = 0.7;
        (0..scores.len() as u64)
            .filter(|column| allows(allowed, *column))
            .filter(|column| !request.excluded.iter().any(|range| range.contains(column)))
            .filter(|column| scores[*column as usize].is_finite())
            .map(|column| (scores[column as usize] / temperature, column))
            .reduce(|best, other| if other.0 > best.0 { other } else { best })
            .map(|(_, column)| column)
    };
    let (mut longest, mut settled, mut unsettled, mut whole) = (0, 0, 0, 0);
    for round in 0..32 {
        let cols = [151_936_u64, 1000, 33, 65_537][round % 4];
        let rows = 1 + next() % 16;
        let mut data: Vec<f32> = (0..rows * cols)
            .map(|_| ((next() % 256) as f32 - 128.0) * 0.125)
            .collect();
        for _ in 0..3 * rows {
            let index = (next() % (rows * cols)) as usize;
            data[index] =
                [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 40.0][(next() % 5) as usize];
        }
        let empty = next() % (2 * rows);
        if empty < rows {
            data[(empty * cols) as usize..][..cols as usize].fill(f32::NAN);
        }
        // Some rows twice, some not at all.
        type Asked = (u64, bool, SamplingCandidateRequest, Option<Vec<u64>>);
        let requests: Vec<Asked> = (0..rows)
            .map(|_| {
                let words = cols.div_ceil(64) as usize;
                let last = u64::MAX >> (64 * words as u64 - cols);
                let mut allowed = match next() % 6 {
                    // Few columns.
                    0 | 1 => Some(vec![0; words]),
                    2 => Some((0..words).map(|_| next() | next()).collect()),
                    3 => Some(vec![u64::MAX; words]),
                    _ => None,
                };
                if let Some(words) = &mut allowed {
                    for _ in 0..next() % 200 {
                        let column = next() % cols;
                        words[column as usize / 64] |= 1 << (column % 64);
                    }
                    *words.last_mut().unwrap() &= last;
                }
                let excluded = (0..next() % 4)
                    .map(|_| {
                        let start = next() % cols;
                        start..(start + 1 + next() % 5).min(cols)
                    })
                    .collect();
                let always: std::collections::BTreeSet<u32> = (0..[0, 5, 300]
                    [(next() % 3) as usize])
                    .map(|_| (next() % cols) as u32)
                    .collect();
                let request = SamplingCandidateRequest {
                    excluded,
                    always: always.into_iter().collect(),
                    margin: [0.0, 0.5, 4.0, 12.6, f32::MAX][(next() % 5) as usize],
                    limit: [16_384, 64, 1 << 20][(next() % 3) as usize],
                };
                (next() % rows, next().is_multiple_of(3), request, allowed)
            })
            .collect();
        let asked: Vec<(u64, RowSelectionRequest<'_>)> = (requests.iter())
            .map(|(row, picks, request, allowed)| {
                let allowed = allowed.as_deref();
                let request = if *picks {
                    RowSelectionRequest::Greedy {
                        excluded: &request.excluded,
                        temperature: 0.7,
                        allowed,
                    }
                } else {
                    RowSelectionRequest::Candidates { request, allowed }
                };
                (*row, request)
            })
            .collect();
        let expected: Vec<Option<RowSelection>> = (requests.iter())
            .map(|(row, picks, request, allowed)| {
                let scores = &data[(row * cols) as usize..][..cols as usize];
                let allowed = allowed.as_deref();
                if *picks {
                    greedy(scores, request, allowed).map(RowSelection::Column)
                } else {
                    host_sampling_candidates(scores, request, allowed).map(RowSelection::Candidates)
                }
            })
            .collect();
        let logits = upload(&kernels, &HostTensor::new([rows, cols], data).unwrap());
        let found = kernels.select_rows(&logits, &asked).unwrap();
        // No score is NaN, and -0 is never the highest one.
        assert!(found == expected, "round {round}: [{rows}, {cols}]");
        for found in &found {
            match found {
                Some(RowSelection::Candidates(found)) => longest = longest.max(found.scores.len()),
                Some(RowSelection::Column(_)) => settled += 1,
                None => unsettled += 1,
            }
        }
        // Every column that is allowed, however low its score.
        whole += (requests.iter().zip(&found))
            .filter(|((_, picks, request, allowed), found)| {
                !picks && request.margin == f32::MAX && allowed.is_some() && found.is_some()
            })
            .count();
    }
    assert!(
        longest > 1500 && settled > 10 && unsettled > 5 && whole > 5,
        "{longest} candidates, {settled} columns, {unsettled} rows without an answer, {whole} whole"
    );
    let logits = upload(&kernels, &HostTensor::new([2, 2], vec![0.0; 4]).unwrap());
    assert_eq!(kernels.select_rows(&logits, &[]).unwrap(), []);
    let request = &SamplingCandidateRequest::default();
    let allowing = |allowed| RowSelectionRequest::Candidates { request, allowed };
    let any = allowing(None);
    // A row past the logits, or a mask of another width.
    for other in [
        (2, any),
        (0, allowing(Some(&[]))),
        (0, allowing(Some(&[3, 0]))),
    ] {
        for rows in [[(0, any), other], [other, (0, any)]] {
            assert!(kernels.select_rows(&logits, &rows).is_err());
        }
    }
}

/// The multi-row split-K Kernels (prefill: several rows of `a`) give each
/// row exactly the bits the one-row Kernel gives it alone, for matmul,
/// matmul-bias, matmul-residual and gated-matmul, with f32 and compact
/// weights, row counts that are and are not multiples of the row group,
/// and inner lengths that leave a tail. So does a pass of 16 rows, the most
/// that several sessions share; the Tensor Cores may take a longer one.
#[test]
fn multi_row_split_k_rows_are_bit_identical_to_single_row_matmuls() {
    check_multi_row_split_k(bf16_weight_values, false);
}

/// The same with weights stored as F16 bits, whose outputs are also those of
/// the f32 weights at every row count.
#[test]
fn multi_row_split_k_rows_over_f16_weights_are_bit_identical_too() {
    check_multi_row_split_k(f16_weight_values, true);
}

fn check_multi_row_split_k(values: fn(u64, u64, u32) -> Vec<f32>, f16: bool) {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let bits = |tensor: &HostTensor| tensor.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (m, k, n) in [
        (16u64, 896u64, 128u64),
        (3, 37, 33),
        (9, 130, 70),
        (8, 64, 32),
        // Two to eight rows of a weight large enough to be stored compact,
        // for each row group, with a partial last block of columns.
        (2, 520, 130),
        (3, 520, 130),
        (4, 700, 98),
        (5, 520, 130),
        // Inner lengths that leave a tail to each row group.
        (2, 37, 34),
        (4, 37, 34),
        (6, 37, 34),
        // The same past the width where a few rows run in halved groups.
        (3, 70, 1058),
        (4, 64, 1058),
        (7, 70, 1058),
        // An odd number of columns, stored compact.
        (4, 521, 129),
        // The most rows of a pass several sessions share, and more of them,
        // stored compact, which the Tensor Cores take.
        (16, 520, 128),
        (17, 520, 128),
        (63, 520, 128),
        // The tile Kernels: several 256-inner stages, a partial last stage,
        // a partial last column tile and a partial last row group.
        (64, 896, 256),
        (130, 600, 200),
    ] {
        let a = HostTensor::new([m, k], bf16_exact_values((m * k) as usize, 1)).unwrap();
        let weight = HostTensor::new([k, n], values(k, n, 2)).unwrap();
        let up = HostTensor::new([k, n], values(k, n, 3)).unwrap();
        let bias = upload(
            &kernels,
            &HostTensor::new([n], bf16_exact_values(n as usize, 4)).unwrap(),
        );
        let residual_host =
            HostTensor::new([m, n], bf16_exact_values((m * n) as usize, 5)).unwrap();
        let residual = upload(&kernels, &residual_host);
        let a_dev = upload(&kernels, &a);
        // The f32 weights' outputs, from the first pass.
        let mut plain = Vec::new();
        for compact in [false, true] {
            let place = |tensor: &HostTensor| {
                if compact {
                    kernels.upload_weight(tensor).unwrap()
                } else {
                    upload(&kernels, tensor)
                }
            };
            let (b, up_dev) = (place(&weight), place(&up));
            let compacted =
                compact && (k * n) as usize >= crate::kernels::COMPACT_WEIGHT_MIN_ELEMENTS;
            assert_eq!(b.is_compact(), compacted);
            assert_eq!(b.is_f16() && up_dev.is_f16(), compacted && f16);
            let outputs = [
                download(&kernels, &kernels.matmul(&a_dev, &b, false, false).unwrap()),
                download(
                    &kernels,
                    &kernels
                        .matmul_bias(&a_dev, &b, &bias, false, false)
                        .unwrap(),
                ),
                download(
                    &kernels,
                    &kernels
                        .matmul_residual(&a_dev, &b, &residual, false, false)
                        .unwrap(),
                ),
                download(
                    &kernels,
                    &kernels
                        .gated_matmul(&a_dev, &b, &up_dev, false, false)
                        .unwrap(),
                ),
            ];
            // A prompt against compact bfloat16 weights runs on the Tensor
            // Cores where the Device has them: same values to within the
            // f32 accumulation order, not the same bits.
            let tensor_cores = compacted && !f16 && m > 16 && kernels.has_tensor_cores();
            if !compact {
                plain = outputs.iter().map(&bits).collect();
            } else if !tensor_cores {
                for (operator, (output, expected)) in outputs.iter().zip(&plain).enumerate() {
                    assert_eq!(
                        &bits(output),
                        expected,
                        "operator {operator}, [{m}, {k}] x [{k}, {n}], compact against f32"
                    );
                }
            }
            for row in 0..m as usize {
                let a_row = upload(
                    &kernels,
                    &HostTensor::new(
                        [1, k],
                        a.data[row * k as usize..(row + 1) * k as usize].to_vec(),
                    )
                    .unwrap(),
                );
                let residual_row = upload(
                    &kernels,
                    &HostTensor::new(
                        [1, n],
                        residual_host.data[row * n as usize..(row + 1) * n as usize].to_vec(),
                    )
                    .unwrap(),
                );
                let singles = [
                    download(&kernels, &kernels.matmul(&a_row, &b, false, false).unwrap()),
                    download(
                        &kernels,
                        &kernels
                            .matmul_bias(&a_row, &b, &bias, false, false)
                            .unwrap(),
                    ),
                    download(
                        &kernels,
                        &kernels
                            .matmul_residual(&a_row, &b, &residual_row, false, false)
                            .unwrap(),
                    ),
                    download(
                        &kernels,
                        &kernels
                            .gated_matmul(&a_row, &b, &up_dev, false, false)
                            .unwrap(),
                    ),
                ];
                for (operator, (multi, single)) in outputs.iter().zip(&singles).enumerate() {
                    let range = row * n as usize..(row + 1) * n as usize;
                    if tensor_cores {
                        for (actual, expected) in multi.data[range].iter().zip(&single.data) {
                            assert!(
                                (actual - expected).abs()
                                    <= 1e-5 * k as f32 * expected.abs().max(1.0),
                                "operator {operator}, [{m}, {k}] x [{k}, {n}] row {row}: \
                                 tensor cores {actual} vs one row {expected}"
                            );
                        }
                        continue;
                    }
                    let row_bits = &bits(multi)[range];
                    assert_eq!(
                        row_bits,
                        bits(single).as_slice(),
                        "operator {operator}, [{m}, {k}] x [{k}, {n}] row {row}, compact {compact}"
                    );
                }
            }
        }
    }
}

/// A Device of compute capability 8.0 or later loads the Tensor Core
/// Kernels (unless they are turned off): a compilation failure must not
/// silently leave long prefills on the CUDA cores.
#[test]
fn tensor_cores_load_on_ampere_and_later() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (major, _) = kernels.stream().context().compute_capability().unwrap();
    let allowed = std::env::var(crate::kernels::TENSOR_CORES_ENV).as_deref() != Ok("0");
    assert_eq!(kernels.has_tensor_cores(), major >= 8 && allowed);
}

/// The Tensor Core matmul keeps f32 activations: each `a` value enters as
/// two bfloat16 terms, or three below 64 rows. With every `a` equal to 1 + 2^-12 (bfloat16 rounds
/// it to 1), dropping the low term would be off by 2^-12 of every sum.
/// [70, 900] x [900, 130] takes the plain Tensor Core Kernel (900 is not a
/// multiple of 8); the others take the pipelined ones, whose sums also stay
/// close over thousands of inners of one sign, where the Tensor Cores'
/// truncation would take 1e-4 of them.
#[test]
fn tensor_core_matmul_keeps_f32_activation_precision() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    if !kernels.has_tensor_cores() {
        return;
    }
    for (m, k, n, tolerance) in [
        (70u64, 900u64, 130u64, 5e-5),
        (200, 904, 136, 4e-6),
        (24, 10_240, 64, 4e-6),
        (24, 1_024, 2_048, 4e-6),
        (64, 10_240, 64, 4e-6),
        (96, 1_024, 1_024, 4e-6),
        (192, 1_024, 1_024, 4e-6),
        (256, 10_240, 1_024, 4e-6),
    ] {
        check_activation_precision(&kernels, m, k, n, tolerance);
    }
}

/// Prompt matmuls over bfloat16 weights against the Reference CPU: with and
/// without a bias or a residual, and gated, at shapes that take each of the
/// pipelined Tensor Core Kernels on a Device of 28 multiprocessors, and at
/// long ones whose inner lengths or columns leave a tail, which the plain
/// ones take. Each output is held to the sum of its terms' magnitudes, so a
/// term left out or added twice fails.
#[test]
fn prompt_matmuls_match_the_reference_cpu_aligned_or_not() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for (m, k, n, aligned) in [
        (17u64, 520u64, 136u64, true),
        (63, 136, 2056, true),
        (128, 904, 136, true),
        (70, 896, 256, true),
        (70, 136, 1032, true),
        (150, 136, 1032, true),
        (260, 136, 1032, true),
        (64, 900, 136, false),
        (70, 904, 131, false),
        (131, 397, 203, false),
    ] {
        let what = format!("[{m}, {k}] x [{k}, {n}]");
        // Two terms of `a` keep each product within 2^-18 of itself, and
        // three all of its bits. The plain Kernels add over all inners with
        // a truncation.
        let tolerance = match (aligned, m) {
            (true, ..64) => 2e-6,
            (true, _) => 6e-6,
            (false, _) => 3e-5,
        };
        let host = |rows: u64, cols: u64, step: f32| {
            let values = (0..rows * cols).map(|index| (index as f32 * step).sin());
            HostTensor::new([rows, cols], values.collect::<Vec<_>>()).unwrap()
        };
        let weight =
            |seed| HostTensor::new([k, n], bf16_exact_values((k * n) as usize, seed)).unwrap();
        // Activations of 24 significant bits.
        let a = host(m, k, 0.37);
        let (b, up) = (weight(31), weight(32));
        let residual = host(m, n, 0.73);
        let bias = HostTensor::new([n], host(1, n, 0.59).data).unwrap();
        let magnitudes = |tensor: &HostTensor| {
            let values = tensor.data.iter().map(|value| value.abs());
            HostTensor::new(tensor.shape.clone(), values.collect::<Vec<_>>()).unwrap()
        };
        let product = |a: &HostTensor, b: &HostTensor| {
            magnetar_provider_cpu::matmul(a, b, false, false).unwrap()
        };
        let close = |actual: &CudaDeviceBuffer, expected: &[f32], scale: &[f32], name: &str| {
            let actual = download(&kernels, actual);
            assert_eq!(actual.shape, vec![m, n]);
            for (index, value) in actual.data.iter().enumerate() {
                assert!(
                    (value - expected[index]).abs() <= tolerance * scale[index],
                    "{name}, {what}, element {index}: {value} vs {} (scale {})",
                    expected[index],
                    scale[index]
                );
            }
        };
        let (a_dev, bias_dev, residual_dev) = (
            upload(&kernels, &a),
            upload(&kernels, &bias),
            upload(&kernels, &residual),
        );
        let (b_dev, up_dev) = (
            kernels.upload_weight(&b).unwrap(),
            kernels.upload_weight(&up).unwrap(),
        );
        assert!(b_dev.is_compact() && !b_dev.is_f16());

        let sums = product(&a, &b).data;
        let scale = product(&magnitudes(&a), &magnitudes(&b)).data;
        close(
            &kernels.matmul(&a_dev, &b_dev, false, false).unwrap(),
            &sums,
            &scale,
            "matmul",
        );
        let plus = |addend: &dyn Fn(usize) -> f32| -> (Vec<f32>, Vec<f32>) {
            (0..sums.len())
                .map(|i| (sums[i] + addend(i), scale[i] + addend(i).abs()))
                .unzip()
        };
        let (expected, with_bias) = plus(&|i| bias.data[i % n as usize]);
        close(
            &kernels
                .matmul_bias(&a_dev, &b_dev, &bias_dev, false, false)
                .unwrap(),
            &expected,
            &with_bias,
            "matmul-bias",
        );
        let (expected, with_residual) = plus(&|i| residual.data[i]);
        close(
            &kernels
                .matmul_residual(&a_dev, &b_dev, &residual_dev, false, false)
                .unwrap(),
            &expected,
            &with_residual,
            "matmul-residual",
        );
        let ups = product(&a, &up).data;
        let up_scale = product(&magnitudes(&a), &magnitudes(&up)).data;
        let gates = magnetar_provider_cpu::silu(&product(&a, &b)).data;
        let expected: Vec<f32> = gates.iter().zip(&ups).map(|(g, u)| g * u).collect();
        // |silu'| stays under 1.1.
        let gated_scale: Vec<f32> = (0..ups.len())
            .map(|i| 1.1 * scale[i] * ups[i].abs() + (gates[i].abs() + 1e-3) * up_scale[i])
            .collect();
        close(
            &kernels
                .gated_matmul(&a_dev, &b_dev, &up_dev, false, false)
                .unwrap(),
            &expected,
            &gated_scale,
            "gated-matmul",
        );

        if kernels.has_tensor_cores() {
            let used = kernels.take_used_functions();
            let family = if aligned { "matmul_tcp" } else { "matmul_tc_" };
            let gated = format!("gated_{family}");
            assert!(
                [family, &gated]
                    .iter()
                    .all(|name| used.iter().any(|kernel| kernel.starts_with(name))),
                "{what}: {used:?}"
            );
        }
    }
}

/// Matmuls the Tensor Core Kernels do not read run on the CUDA cores even
/// where the Device has Tensor Cores: f32 and F16 weights, a transposed
/// weight, and the rows of a pass of several sessions.
#[test]
fn matmuls_tensor_cores_do_not_take_run_on_the_cuda_cores() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (904u64, 136u64);
    let activations = |rows: u64| {
        let values = bf16_exact_values((rows * k) as usize, 41);
        upload(&kernels, &HostTensor::new([rows, k], values).unwrap())
    };
    let (long, short, few) = (activations(128), activations(17), activations(16));
    let bf16 = HostTensor::new([k, n], bf16_exact_values((k * n) as usize, 42)).unwrap();
    let turned = HostTensor::new([n, k], bf16_exact_values((k * n) as usize, 43)).unwrap();
    let half = HostTensor::new([k, n], f16_weight_values(k, n, 44)).unwrap();
    let plain = upload(&kernels, &bf16);
    let [bf16, turned, half] =
        [&bf16, &turned, &half].map(|weight| kernels.upload_weight(weight).unwrap());
    assert!(half.is_f16() && bf16.is_compact() && turned.is_compact());
    for (a, weight, transposed) in [
        (&long, &plain, false),
        (&long, &half, false),
        (&long, &turned, true),
        (&few, &bf16, false),
    ] {
        kernels.matmul(a, weight, false, transposed).unwrap();
        kernels
            .gated_matmul(a, weight, weight, false, transposed)
            .unwrap();
    }
    let tensor_kernels = |kernels: &CudaKernels| {
        let used = kernels.take_used_functions().into_iter();
        used.filter(|name| name.contains("_tc") || name.starts_with("tc_"))
            .collect::<Vec<_>>()
    };
    assert_eq!(tensor_kernels(&kernels), Vec::<&str>::new());
    // Longer products over the bfloat16 weight do use them.
    for a in [&long, &short] {
        kernels.matmul(a, &bf16, false, false).unwrap();
        assert_eq!(
            !tensor_kernels(&kernels).is_empty(),
            kernels.has_tensor_cores()
        );
    }
}

fn check_activation_precision(kernels: &CudaKernels, m: u64, k: u64, n: u64, tolerance: f64) {
    let a_value = 1.0f32 + 2f32.powi(-12);
    let a = upload(
        kernels,
        &HostTensor::new([m, k], vec![a_value; (m * k) as usize]).unwrap(),
    );
    let weight: Vec<f32> = bf16_exact_values((k * n) as usize, 21)
        .into_iter()
        .map(f32::abs)
        .collect();
    let b = kernels
        .upload_weight(&HostTensor::new([k, n], weight.clone()).unwrap())
        .unwrap();
    assert!(b.is_compact());
    let actual = download(kernels, &kernels.matmul(&a, &b, false, false).unwrap());
    for col in 0..n as usize {
        let column_sum: f64 = (0..k as usize)
            .map(|inner| f64::from(weight[inner * n as usize + col]))
            .sum();
        let expected = f64::from(a_value) * column_sum;
        for row in 0..m as usize {
            let value = f64::from(actual.data[row * n as usize + col]);
            assert!(
                (value - expected).abs() <= tolerance * expected,
                "[{m}, {k}] x [{k}, {n}] row {row} col {col}: {value} vs {expected}"
            );
        }
    }
}

/// A finite activation that bfloat16 rounding would turn into infinity
/// stays finite on the Tensor Core path: `f32::MAX` times 2^-120, summed
/// over 256 inners, is about 65536 (Codex review on
/// astorise/Magnetar-provider-CUDA#25).
#[test]
fn tensor_core_matmul_keeps_activations_near_f32_max_finite() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    if !kernels.has_tensor_cores() {
        return;
    }
    let (m, k, n) = (64u64, 256u64, 256u64);
    let a = upload(
        &kernels,
        &HostTensor::new([m, k], vec![f32::MAX; (m * k) as usize]).unwrap(),
    );
    let small = 2f32.powi(-120);
    let b = kernels
        .upload_weight(&HostTensor::new([k, n], vec![small; (k * n) as usize]).unwrap())
        .unwrap();
    assert!(b.is_compact());
    let expected = f64::from(f32::MAX) * f64::from(small) * k as f64;
    let actual = download(&kernels, &kernels.matmul(&a, &b, false, false).unwrap());
    for value in &actual.data {
        assert!(
            value.is_finite() && ((f64::from(*value) - expected) / expected).abs() < 1e-4,
            "{value} vs {expected}"
        );
    }
}

/// The Tensor Core prefill attention (64-dimension heads) keeps large
/// finite V values finite: its output is a weighted mean of V rows.
#[test]
fn tensor_core_attention_keeps_large_finite_values_finite() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let rows = 70u64;
    let q = HostTensor::new([rows, 64], vec![0.0; 64 * rows as usize]).unwrap();
    let k = HostTensor::new([rows, 64], vec![0.0; 64 * rows as usize]).unwrap();
    let v = HostTensor::new([rows, 64], vec![1e38; 64 * rows as usize]).unwrap();
    let actual = download(
        &kernels,
        &kernels
            .attention(
                &upload(&kernels, &q),
                &upload(&kernels, &k),
                &upload(&kernels, &v),
                1,
                64,
                None,
                None,
                true,
            )
            .unwrap(),
    );
    for value in &actual.data {
        assert!(
            value.is_finite() && (value / 1e38 - 1.0).abs() < 1e-4,
            "{value}"
        );
    }
}

/// `download_rows` returns exactly the requested rows of a rank-2 buffer.
#[test]
fn download_rows_returns_only_the_requested_rows() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let tensor = HostTensor::new([4, 3], (0..12).map(|v| v as f32).collect::<Vec<_>>()).unwrap();
    let buffer = upload(&kernels, &tensor);
    let before = kernels.host_transfers();
    let last = kernels.download_rows(&buffer, 3, 1).unwrap().unwrap();
    assert_eq!(last.shape, vec![1, 3]);
    assert_eq!(last.data, vec![9.0, 10.0, 11.0]);
    let middle = kernels.download_rows(&buffer, 1, 2).unwrap().unwrap();
    assert_eq!(middle.data, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert!(kernels.download_rows(&buffer, 3, 2).unwrap().is_none());
    // One row of three f32, then two; the refused range brings nothing.
    assert_crossed(&kernels, before, [0, 0, 2, 12 + 24]);
}

#[test]
fn zeros_are_set_on_the_device_without_an_upload() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let uploads = kernels.upload_count();
    let buffer = kernels.zeros(&[5, 3]).unwrap();
    assert_eq!(kernels.upload_count(), uploads);
    let tensor = kernels.download(&buffer).unwrap();
    assert_eq!(tensor.shape, vec![5, 3]);
    assert_eq!(tensor.data, vec![0.0; 15]);
    assert!(kernels.zeros(&[u64::MAX, 2]).is_err());
}

#[test]
fn host_transfers_count_the_bytes_that_cross() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_compact_weights(true);
    let side = 256;
    let values = side * side;
    // Halves of small integers are exact bfloat16 values; 0.1 is neither a
    // bfloat16 nor an F16 value.
    for (fill, value_bytes) in [(0.5_f32, 2), (0.1_f32, 4)] {
        let tensor =
            HostTensor::new([side as u64, side as u64], vec![fill; values]).expect("shape");
        let before = kernels.host_transfers();
        let buffer = kernels.upload_weight(&tensor).unwrap();
        let uploaded = kernels.host_transfers();
        assert_eq!(uploaded.uploads, before.uploads + 1);
        assert_eq!(
            uploaded.upload_bytes,
            before.upload_bytes + value_bytes * values as u64
        );
        assert_eq!(uploaded.download_bytes, before.download_bytes);
        assert_eq!(kernels.download(&buffer).unwrap().data, tensor.data);
        let downloaded = kernels.host_transfers();
        assert_eq!(downloaded.downloads, uploaded.downloads + 1);
        assert_eq!(
            downloaded.download_bytes,
            uploaded.download_bytes + value_bytes * values as u64
        );
        assert_eq!(downloaded.upload_bytes, uploaded.upload_bytes);
    }

    // Six f32 written in place.
    let zeros = HostTensor::new([2, 3], vec![0.0; 6]).expect("shape");
    let mut buffer = upload(&kernels, &zeros);
    let before = kernels.host_transfers();
    kernels.write_into(&mut buffer, &[1.0; 6]).unwrap();
    assert_crossed(&kernels, before, [1, 24, 0, 0]);

    // The two halves of a copy between GPUs through the host, here both on one.
    let stage = PinnedStage::new(&kernels, 6).unwrap();
    let mut other = upload(&kernels, &zeros);
    let before = kernels.host_transfers();
    kernels.stage_out(&buffer.slice, &stage).unwrap();
    assert_crossed(&kernels, before, [0, 0, 1, 24]);
    let before = kernels.host_transfers();
    kernels.stage_in(&stage, &mut other.slice).unwrap();
    assert_crossed(&kernels, before, [1, 24, 0, 0]);
    assert_eq!(download(&kernels, &other).data, [1.0; 6]);
}

/// The multi-Device Provider answers the sum over its members: here two on one Device, which
/// transfer different amounts.
#[test]
fn a_multi_device_provider_sums_the_transfers_of_its_members() {
    if kernels_or_skip().is_none() {
        return;
    }
    let multi =
        crate::multi::CudaMultiProvider::for_devices(&[0, 0], "magnetar:provider/cuda-test");
    let multi = multi.executor().expect("two members");
    let before = multi.host_transfers();
    upload(
        multi.member_kernels(0),
        &HostTensor::new([6], vec![1.0; 6]).unwrap(),
    );
    let five = HostTensor::new([5], vec![1.0; 5]).unwrap();
    upload(multi.member_kernels(1), &five);
    let buffer = upload(multi.member_kernels(1), &five);
    download(multi.member_kernels(1), &buffer);
    let now = multi.host_transfers();
    assert_eq!(now.uploads - before.uploads, 3);
    assert_eq!(now.upload_bytes - before.upload_bytes, 24 + 20 + 20);
    assert_eq!(now.downloads - before.downloads, 1);
    assert_eq!(now.download_bytes - before.download_bytes, 20);
}

/// The bytes of greedy selection and of sampling candidates: the request up, the answer down.
#[test]
fn selection_counts_the_bytes_that_cross() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let logits = upload(
        &kernels,
        &HostTensor::new([1, 3], vec![1.0, 3.0, 2.0]).unwrap(),
    );
    // Twelve words for the row and two a range; the answer is a key of two words.
    for (excluded, sent) in [(vec![], 48), (vec![0..1, 2..3], 48 + 16)] {
        let before = kernels.host_transfers();
        kernels.greedy_select(&logits, 0, &excluded, 0.0).unwrap();
        assert_crossed(&kernels, before, [1, sent, 1, 8]);
    }

    let columns = 1000_u64;
    let ramp = HostTensor::new(
        [1, columns],
        (0..columns).map(|v| v as f32).collect::<Vec<_>>(),
    );
    let flat = HostTensor::new([1, columns], vec![1.0; columns as usize]);
    let ramp = upload(&kernels, &ramp.unwrap());
    let flat = upload(&kernels, &flat.unwrap());
    // Up: the row's twelve words and the `always` columns as u32. Down, in words: two of key, two of
    // header, one an `always` column, then two a pair for at most min(512, limit) pairs; a longer
    // list brings the rest in a second download. The flat row has every ranked column within the
    // margin.
    for (logits, always, limit, sent, downloads, received) in [
        (&ramp, vec![], 8, 48, 1, (4 + 2 * 8) * 4),
        (&ramp, vec![1, 5, 7], 8, 48 + 12, 1, (7 + 2 * 8) * 4),
        (&flat, vec![], 1000, 48, 2, (4 + 2 * 1000) * 4),
        (&flat, vec![1, 5, 7], 1000, 48 + 12, 2, (7 + 2 * 997) * 4),
    ] {
        let request = SamplingCandidateRequest {
            always,
            limit,
            margin: 0.0,
            ..Default::default()
        };
        let before = kernels.host_transfers();
        let found = kernels.sampling_candidates(logits, 0, &request).unwrap();
        assert!(found.is_some());
        assert_crossed(&kernels, before, [1, sent, downloads, received]);
    }

    // The rows of a pass cross together.
    let request = SamplingCandidateRequest {
        limit: 8,
        ..Default::default()
    };
    let greedy = RowSelectionRequest::Greedy {
        excluded: &[],
        temperature: 0.0,
        allowed: None,
    };
    // One of them with a bit for each column.
    let mut mask = vec![u64::MAX; (columns as usize).div_ceil(64)];
    *mask.last_mut().unwrap() >>= 64 * mask.len() as u64 - columns;
    let candidates = RowSelectionRequest::Candidates {
        request: &request,
        allowed: Some(&mask),
    };
    let rows = [(0, greedy), (0, candidates), (0, greedy)];
    let before = kernels.host_transfers();
    let found = kernels.select_rows(&ramp, &rows).unwrap();
    assert!(found.iter().all(Option::is_some));
    let received = (3 * 2 + 2 + 2 * 8) * 4;
    let sent = 3 * 48 + size_of_val(&mask[..]);
    assert_crossed(&kernels, before, [1, sent as u64, 1, received]);
}

/// Each packed format uploads the arrays of its block layout, and a refresh in place, where the
/// format has one, sends them again.
#[test]
fn packed_weight_uploads_count_their_device_arrays() {
    use PackedWeightFormat as Format;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // Stored [4, 512]: 64 blocks of 32 values, or 8 super-blocks of 256. Each sum is quant bytes,
    // then f32 scales.
    let (rows, cols) = (4, 512);
    let (runs, supers) = (64, 8);
    let iq = |format| packed_iq4(format, rows, cols, 5);
    for (weight, sent) in [
        (packed_q8(rows, cols, true, 5), runs * 32 + runs * 4),
        // Kept as stored, the scales inside the blocks.
        (packed_q4k(rows, cols, true, 5), supers * 144),
        (packed_q5k(rows, cols, 5), supers * 176),
        (packed_q6k(rows, cols, true, 5), supers * 208 + supers * 4),
        (
            packed_low_bit(Format::Q2K, rows, cols, 5),
            supers * 80 + supers * 2 * 4,
        ),
        (
            packed_low_bit(Format::Q3K, rows, cols, 5),
            supers * 112 + supers * 4,
        ),
        (iq(Format::Q4_0), runs * 16 + runs * 4),
        // Sent as the `Q4_0` it expands to.
        (iq(Format::Q2_0), runs * 16 + runs * 4),
        (iq(Format::Iq4Nl), runs * 16 + runs * 4),
        (iq(Format::Q4Zp), runs * 17 + runs * 4),
        (iq(Format::Iq4Xs), runs * 17 + supers * 4),
        (iq(Format::Iq2Xxs), supers * 64 + supers * 4),
        (iq(Format::Iq2Xs), supers * 72 + supers * 4),
        (iq(Format::Iq2S), supers * 80 + supers * 4),
        (iq(Format::Iq3Xxs), supers * 96 + supers * 4),
        (iq(Format::Iq3S), supers * 108 + supers * 4),
    ] {
        let format = weight.format();
        let before = kernels.host_transfers();
        let mut buffer = kernels.upload_packed_weight(&weight).unwrap();
        assert_crossed(&kernels, before, [1, sent, 0, 0]);
        let before = kernels.host_transfers();
        let refreshed = kernels
            .overwrite_packed_weight(&mut buffer, &weight)
            .unwrap();
        let in_place = matches!(
            format,
            Format::Q4_0
                | Format::Q2_0
                | Format::Iq4Nl
                | Format::Iq4Xs
                | Format::Q4Zp
                | Format::Iq2Xxs
                | Format::Iq2Xs
                | Format::Iq2S
                | Format::Iq3Xxs
                | Format::Iq3S
        );
        assert_eq!(refreshed, in_place, "{format:?}");
        let again = if in_place { [1, sent, 0, 0] } else { [0; 4] };
        assert_crossed(&kernels, before, again);
    }
}

/// The arena's expert copies and the upload of the routed tokens, on the launch that takes the
/// experts one by one.
#[test]
fn expert_copies_and_routing_uploads_are_counted() {
    use magnetar_provider_api::operator_semantics::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let h = upload(&kernels, &activations(1, hidden, 61));
    let mut logits = vec![0.0_f32; experts as usize];
    logits[0] = 5.0;
    logits[1] = 4.0;
    let logits = HostTensor::new([1, experts], logits).unwrap();
    let mut cache = crate::kernels::ExpertCache::with_arena_budget(1 << 30).per_expert();
    cache.plan_arena(tables.iter().map(|(_, table)| *table));
    // Gate and up are 64 IQ2_S blocks of 82 bytes, down 256 Q2_0 blocks of 18, copied as the
    // file holds them. The routed token sends an i32 and an f32 for each of its two experts.
    let (experts_bytes, routed_bytes) = (2 * (2 * 64 * 82 + 256 * 18), 2 * (4 + 4));
    // The second call finds every matrix resident.
    for crossed in [
        [1 + 6, routed_bytes + experts_bytes, 0, 0],
        [1, routed_bytes, 0, 0],
    ] {
        let before = kernels.host_transfers();
        kernels
            .moe_experts_tables(&mut cache, &h, &logits, tables, routing)
            .unwrap();
        assert_crossed(&kernels, before, crossed);
    }
    kernels.set_int8_activations(int8_mode(false));
}

#[test]
fn causal_attention_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let q = HostTensor::new([3, 2], [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
    let k = HostTensor::new([3, 2], [1.0, 0.0, 0.0, 1.0, 0.5, 0.5]).unwrap();
    let v = HostTensor::new([3, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let expected = magnetar_provider_cpu::attention(&q, &k, &v, 1, 2, None, None, true).unwrap();
    let actual_dev = kernels
        .attention(
            &upload(&kernels, &q),
            &upload(&kernels, &k),
            &upload(&kernels, &v),
            1,
            2,
            None,
            None,
            true,
        )
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

#[test]
fn back_to_back_kernels_do_not_round_trip_through_host() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2, 2], [1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = HostTensor::new([2, 2], [5.0, 6.0, 7.0, 8.0]).unwrap();
    let a_dev = upload(&kernels, &a);
    let b_dev = upload(&kernels, &b);
    let uploads_before = kernels.upload_count();
    let downloads_before = kernels.download_count();

    // `sum`'s output feeds directly into `mul` as an input, exactly like
    // two consecutive Kernels sharing a Provider/Device in the first-native
    // dispatch loop -- neither call should touch the host.
    let sum_dev = kernels.add(&a_dev, &b_dev).unwrap();
    let product_dev = kernels.mul(&sum_dev, &b_dev).unwrap();
    assert_eq!(
        kernels.upload_count(),
        uploads_before,
        "chaining two device-resident kernels must not trigger an upload"
    );
    assert_eq!(
        kernels.download_count(),
        downloads_before,
        "chaining two device-resident kernels must not trigger a download"
    );

    // Only the final, genuine host read crosses back.
    let product = download(&kernels, &product_dev);
    assert_eq!(kernels.download_count(), downloads_before + 1);
    let expected_sum = magnetar_provider_cpu::add(&a, &b).unwrap();
    let expected_product = magnetar_provider_cpu::mul(&expected_sum, &b).unwrap();
    assert_close(&product, &expected_product);
}

#[test]
fn grouped_query_sliding_window_attention_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // head_count=2, kv_head_count=1 (both query heads share one kv head),
    // head_dimension=2 -> q model dim 4, kv model dim 2.
    let q = HostTensor::new(
        [4, 4],
        [
            1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 0.5, -0.5, 1.0, 1.0, -0.5, 0.5, -1.0, 0.0, 0.5, 0.5,
        ],
    )
    .unwrap();
    let k = HostTensor::new([4, 2], [1.0, 0.0, 0.0, 1.0, 0.5, 0.5, -0.5, 0.5]).unwrap();
    let v = HostTensor::new([4, 2], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let expected =
        magnetar_provider_cpu::attention(&q, &k, &v, 2, 2, Some(1), Some(2), true).unwrap();
    let actual_dev = kernels
        .attention(
            &upload(&kernels, &q),
            &upload(&kernels, &k),
            &upload(&kernels, &v),
            2,
            2,
            Some(1),
            Some(2),
            true,
        )
        .unwrap();
    assert_close(&download(&kernels, &actual_dev), &expected);
}

/// An offered output buffer (the previous value of the resource being
/// overwritten) is reused by a Kernel of the same output length and fully
/// rewritten; one of another length is left unused.
#[test]
fn offered_output_buffer_is_reused_and_fully_rewritten() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2, 3], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let b = HostTensor::new([2, 3], [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]).unwrap();
    let expected = magnetar_provider_cpu::add(&a, &b).unwrap();
    let garbage = HostTensor::new([2, 3], [f32::NAN; 6]).unwrap();
    for (offered_shape, offered_len) in [([2u64, 3u64], 6usize), ([1, 4], 4)] {
        let offered = upload(
            &kernels,
            &HostTensor::new(offered_shape, garbage.data[..offered_len].to_vec()).unwrap(),
        );
        let _offer = kernels.offer_output(Some(offered.slice));
        let actual = kernels
            .add(&upload(&kernels, &a), &upload(&kernels, &b))
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
}

/// `append-kv-history-in-place`: `kv-write` writes rows into the store in
/// place and rejects overruns; attention bounded by `key_count` over a store
/// whose tail is NaN matches the CPU reference over exactly the history, on
/// both the block kernel and its long-history fallback.
#[test]
fn kv_write_and_key_count_attention_ignore_the_store_tail() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let mut store = upload(&kernels, &HostTensor::new([4, 2], vec![0.0; 8]).unwrap());
    let rows = upload(
        &kernels,
        &HostTensor::new([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
    );
    kernels.kv_write(&mut store, &rows, 1).unwrap();
    assert_eq!(
        download(&kernels, &store).data,
        vec![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0]
    );
    assert!(kernels.kv_write(&mut store, &rows, 3).is_err());

    // (history rows, heads, kv heads, head dimension): the block kernel, and
    // a history too long for its shared memory.
    for (case, (history, heads, kv_heads, dim)) in [(300u64, 14u64, 2u64, 64u64), (12_500, 2, 1, 4)]
        .into_iter()
        .enumerate()
    {
        let capacity = history + 7;
        let q = HostTensor::new(
            [1, heads * dim],
            attention_values((heads * dim) as usize, 10 * case + 1),
        )
        .unwrap();
        let k = HostTensor::new(
            [history, kv_heads * dim],
            attention_values((history * kv_heads * dim) as usize, 10 * case + 2),
        )
        .unwrap();
        let v = HostTensor::new(
            [history, kv_heads * dim],
            attention_values((history * kv_heads * dim) as usize, 10 * case + 3),
        )
        .unwrap();
        let expected =
            magnetar_provider_cpu::attention(&q, &k, &v, heads, dim, Some(kv_heads), None, true)
                .unwrap();
        let with_tail = |tensor: &HostTensor| {
            let mut data = vec![f32::NAN; (capacity * kv_heads * dim) as usize];
            data[..tensor.data.len()].copy_from_slice(&tensor.data);
            HostTensor::new([capacity, kv_heads * dim], data).unwrap()
        };
        let actual = kernels
            .attention_bounded(
                &upload(&kernels, &q),
                &upload(&kernels, &with_tail(&k)),
                &upload(&kernels, &with_tail(&v)),
                heads,
                dim,
                Some(kv_heads),
                None,
                true,
                Some(history),
            )
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
}

/// `turboquant-kv-history`: `kv-write` into a TurboQuant store keeps each
/// row as the CPU's store does (`TurboQuantStoreState`: offsets set by the
/// write at row 0, each row's difference from them quantized), and
/// attention over the store -- a decode step on the codes, a prefill
/// through dequantized scratch -- matches the CPU reference over those
/// values, for 4- and 3-bit codes, grouped-query heads 64 to 512 wide (one
/// block per KV head for up to 8 query heads, one per query head beyond)
/// and a sliding window.
#[test]
fn turboquant_kv_stores_round_trip_and_attend_like_the_cpu() {
    use magnetar_provider_api::TurboQuantStoreState;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for precision in [KvStorePrecision::Tq4, KvStorePrecision::Tq3] {
        for (case, (history, heads, kv_heads, dim, window)) in [
            (37u64, 8u64, 2u64, 64u64, None),
            (300, 4, 1, 128, None),
            (129, 8, 1, 256, Some(64u64)),
            (5, 2, 2, 512, None),
            // More query heads per KV head than one grouped block serves:
            // a block per query head.
            (70, 16, 1, 64, None),
            // Many chunks: several per block of the split schedule, some
            // blocks past the history.
            (4100, 8, 2, 128, None),
        ]
        .into_iter()
        .enumerate()
        {
            let label = format!("{} case {case}", precision.as_str());
            let width = kv_heads * dim;
            let capacity = history + 3;
            // Rows sharing a large per-column component, as keys with a
            // bias do: the store's offsets hold it. Hashed values: the
            // arithmetic sequence of `attention_values` puts rotated
            // coordinates exactly on codebook boundaries once the offsets
            // are subtracted, where any rounding difference picks the other
            // centroid.
            let values = |seed: usize| {
                let common = hashed_values(width as usize, 10 * case + seed + 5);
                let data: Vec<f32> = hashed_values((history * width) as usize, 10 * case + seed)
                    .into_iter()
                    .enumerate()
                    .map(|(i, value)| value + 8.0 * common[i % width as usize])
                    .collect();
                HostTensor::new([history, width], data).unwrap()
            };
            let (k, v) = (values(2), values(3));
            // Written as a prefill and then one appended row.
            let store_of = |tensor: &HostTensor| {
                let mut store = kernels
                    .tq_zeros(&[capacity, width], precision, dim)
                    .unwrap();
                let split = ((history - 1) * width) as usize;
                let prefix =
                    HostTensor::new([history - 1, width], tensor.data[..split].to_vec()).unwrap();
                let last = HostTensor::new([1, width], tensor.data[split..].to_vec()).unwrap();
                kernels
                    .kv_write(&mut store, &upload(&kernels, &prefix), 0)
                    .unwrap();
                kernels
                    .kv_write(&mut store, &upload(&kernels, &last), history - 1)
                    .unwrap();
                store
            };
            let (k_store, v_store) = (store_of(&k), store_of(&v));
            // The same writes into the CPU's store: offsets from the
            // prefill's rows.
            let round_trip = |tensor: &HostTensor| {
                let mut store = TurboQuantStoreState::new(precision, dim, width);
                let split = ((history - 1) * width) as usize;
                let mut data = store.write(&tensor.data[..split], 0).unwrap();
                data.extend(store.write(&tensor.data[split..], history - 1).unwrap());
                HostTensor::new([history, width], data).unwrap()
            };
            let (k_values, v_values) = (round_trip(&k), round_trip(&v));

            // Each head row reads back as its round trip: the offsets are
            // summed in the same order, but the norms in another, so a
            // coordinate on a centroid boundary may rarely take the other
            // centroid.
            let stored = download(&kernels, &k_store);
            assert_eq!(stored.shape, vec![capacity, width], "{label}");
            let head_rows = (history * kv_heads) as usize;
            let mut exact = 0;
            for (read, expected) in stored.data[..(history * width) as usize]
                .chunks(dim as usize)
                .zip(k_values.data.chunks(dim as usize))
            {
                let difference = read
                    .iter()
                    .zip(expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(difference < 0.05, "{label}: {difference}");
                if difference < 1e-4 {
                    exact += 1;
                }
            }
            assert!(
                exact * 100 >= head_rows * 99,
                "{label}: {exact}/{head_rows}"
            );
            // Unwritten rows read back as the offsets.
            let offsets = magnetar_provider_api::turboquant_store_offsets(
                &k.data[..((history - 1) * width) as usize],
                width as usize,
            );
            assert!(
                stored.data[(history * width) as usize..]
                    .chunks(width as usize)
                    .all(|row| row == offsets.as_slice()),
                "{label}: unwritten rows read back as the offsets"
            );

            // A decode step on the codes, and a four-query prefill.
            for queries in [1u64, 4] {
                let q = HostTensor::new(
                    [queries, heads * dim],
                    attention_values((queries * heads * dim) as usize, 10 * case + 1),
                )
                .unwrap();
                let expected = magnetar_provider_cpu::attention(
                    &q,
                    &k_values,
                    &v_values,
                    heads,
                    dim,
                    Some(kv_heads),
                    window,
                    true,
                )
                .unwrap();
                // A decode step under every schedule of the code Kernels
                // (`speed-up-decode-attention-on-codes`).
                for schedule in [
                    TqDecodeSchedule::Split,
                    TqDecodeSchedule::ChunkPerBlock,
                    TqDecodeSchedule::Unstaged,
                ] {
                    kernels.set_tq_decode_schedule(schedule);
                    let actual = kernels
                        .attention_valued(
                            &upload(&kernels, &q),
                            &k_store,
                            &v_store,
                            heads,
                            dim,
                            None,
                            Some(kv_heads),
                            window,
                            true,
                            Some(history),
                            None,
                        )
                        .unwrap();
                    assert_close(&download(&kernels, &actual), &expected);
                }
                kernels.set_tq_decode_schedule(TqDecodeSchedule::Unstaged);
            }
        }
    }
}

/// `keep-turboquant-kv-head-exact`: a TurboQuant store whose first rows
/// are kept exact holds them as written, and attention over it -- a
/// decode step and a four-query prefill -- matches the CPU reference over
/// the CPU store's values (`TurboQuantStoreState::with_exact_rows`): for a
/// history the head holds (attention on the head), and for longer ones
/// whose chunks start inside the head (100 and 40 rows: a chunk of exact
/// keys and codes), at a chunk boundary (128 rows), under a sliding window
/// starting inside the head, with grouped blocks and a block per query
/// head.
#[test]
fn turboquant_exact_heads_attend_like_the_cpu() {
    use magnetar_provider_api::TurboQuantStoreState;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for precision in [KvStorePrecision::Tq4, KvStorePrecision::Tq3] {
        for (case, (history, heads, kv_heads, dim, window, exact)) in [
            (37u64, 8u64, 2u64, 64u64, None, 64u64),
            (300, 4, 1, 128, None, 100),
            (300, 8, 2, 128, None, 128),
            (129, 8, 1, 256, Some(64u64), 100),
            (70, 16, 1, 64, None, 40),
            // Many chunks: the head inside the first block of the split
            // schedule, several chunks per block.
            (4100, 8, 2, 128, None, 1024),
            (2000, 7, 1, 64, Some(1500u64), 1024),
        ]
        .into_iter()
        .enumerate()
        {
            let label = format!("{} case {case}", precision.as_str());
            let width = kv_heads * dim;
            let capacity = history + 3;
            // Rows sharing a large per-column component, as keys with a
            // bias do: the store's offsets hold it.
            let values = |seed: usize| {
                let common = hashed_values(width as usize, 10 * case + seed + 5);
                let data: Vec<f32> = hashed_values((history * width) as usize, 10 * case + seed)
                    .into_iter()
                    .enumerate()
                    .map(|(i, value)| value + 8.0 * common[i % width as usize])
                    .collect();
                HostTensor::new([history, width], data).unwrap()
            };
            let (k, v) = (values(2), values(3));
            let split = ((history - 1) * width) as usize;
            // Written as a prefill and then one appended row.
            let store_of = |tensor: &HostTensor| {
                let mut store = kernels
                    .tq_zeros_with_exact_head(&[capacity, width], precision, dim, exact)
                    .unwrap();
                let prefix =
                    HostTensor::new([history - 1, width], tensor.data[..split].to_vec()).unwrap();
                let last = HostTensor::new([1, width], tensor.data[split..].to_vec()).unwrap();
                kernels
                    .kv_write(&mut store, &upload(&kernels, &prefix), 0)
                    .unwrap();
                kernels
                    .kv_write(&mut store, &upload(&kernels, &last), history - 1)
                    .unwrap();
                store
            };
            let (k_store, v_store) = (store_of(&k), store_of(&v));
            let cpu_values = |tensor: &HostTensor| {
                let mut store =
                    TurboQuantStoreState::new(precision, dim, width).with_exact_rows(exact);
                let mut data = store.write(&tensor.data[..split], 0).unwrap();
                data.extend(store.write(&tensor.data[split..], history - 1).unwrap());
                HostTensor::new([history, width], data).unwrap()
            };
            let (k_values, v_values) = (cpu_values(&k), cpu_values(&v));

            // The head's rows read back as written.
            let held = (exact.min(history) * width) as usize;
            for (store, written) in [(&k_store, &k), (&v_store, &v)] {
                let stored = download(&kernels, store);
                assert_eq!(stored.shape, vec![capacity, width], "{label}");
                assert_eq!(stored.data[..held], written.data[..held], "{label}");
            }

            for queries in [1u64, 4] {
                let q = HostTensor::new(
                    [queries, heads * dim],
                    attention_values((queries * heads * dim) as usize, 10 * case + 1),
                )
                .unwrap();
                let expected = magnetar_provider_cpu::attention(
                    &q,
                    &k_values,
                    &v_values,
                    heads,
                    dim,
                    Some(kv_heads),
                    window,
                    true,
                )
                .unwrap();
                // A decode step under every schedule of the code Kernels
                // (`speed-up-decode-attention-on-codes`).
                for schedule in [
                    TqDecodeSchedule::Split,
                    TqDecodeSchedule::ChunkPerBlock,
                    TqDecodeSchedule::Unstaged,
                ] {
                    kernels.set_tq_decode_schedule(schedule);
                    let actual = kernels
                        .attention_valued(
                            &upload(&kernels, &q),
                            &k_store,
                            &v_store,
                            heads,
                            dim,
                            None,
                            Some(kv_heads),
                            window,
                            true,
                            Some(history),
                            None,
                        )
                        .unwrap();
                    assert_close(&download(&kernels, &actual), &expected);
                }
                kernels.set_tq_decode_schedule(TqDecodeSchedule::Unstaged);
            }
        }
    }
}

/// `keep-turboquant-kv-head-exact`: a captured decode step (`kv-write` of
/// its row, then attention) over TurboQuant stores with exact heads
/// replays only within the regime it was captured in -- while the history
/// stays in the heads, its bound ends where they do; past them, it
/// replays on the codes up to the stores' capacity -- and every replay
/// matches the same step run eagerly on a copy of the history.
#[test]
fn captured_decode_steps_keep_their_exact_head_regime() {
    use std::collections::BTreeSet;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (heads, kv_heads, dim, capacity, exact, prefix) = (4u64, 1u64, 64u64, 24u64, 8u64, 6u64);
    let width = kv_heads * dim;
    let rows = |seed: u64, count: u64| {
        HostTensor::new(
            [count, width],
            hashed_values((count * width) as usize, seed as usize),
        )
        .unwrap()
    };
    let query = |position: u64| {
        HostTensor::new(
            [1, heads * dim],
            hashed_values((heads * dim) as usize, 300 + position as usize),
        )
        .unwrap()
    };
    let store = || {
        kernels
            .tq_zeros_with_exact_head(&[capacity, width], KvStorePrecision::Tq4, dim, exact)
            .unwrap()
    };
    // The same history twice: stepped by captured steps, and eagerly.
    let [mut k_captured, mut v_captured, mut k_eager, mut v_eager] =
        [store(), store(), store(), store()];
    for (store, seed) in [
        (&mut k_captured, 1),
        (&mut v_captured, 2),
        (&mut k_eager, 1),
        (&mut v_eager, 2),
    ] {
        kernels
            .kv_write(store, &upload(&kernels, &rows(seed, prefix)), 0)
            .unwrap();
    }
    let decode = |q: &CudaDeviceBuffer,
                  k: &mut CudaDeviceBuffer,
                  v: &mut CudaDeviceBuffer,
                  k_row: &CudaDeviceBuffer,
                  v_row: &CudaDeviceBuffer,
                  position: u64| {
        kernels.kv_write(k, k_row, position)?;
        kernels.kv_write(v, v_row, position)?;
        kernels.attention_valued(
            q,
            k,
            v,
            heads,
            dim,
            None,
            Some(kv_heads),
            None,
            true,
            Some(position + 1),
            None,
        )
    };
    let mut eager = |position: u64| {
        let out = decode(
            &upload(&kernels, &query(position)),
            &mut k_eager,
            &mut v_eager,
            &upload(&kernels, &rows(100 + position, 1)),
            &upload(&kernels, &rows(200 + position, 1)),
            position,
        )
        .unwrap();
        download(&kernels, &out)
    };
    // Captured at a history the heads hold (7 rows), then past them (9).
    for (captured_at, bound, replays) in [
        (prefix, exact - (prefix + 1), 0..=1u64),
        (exact, capacity - (exact + 1), 0..=3),
    ] {
        // Run eagerly first, over the same compact (Tq4) stores as the captured steps: the
        // Kernels are loaded on their first launch, which stays out of the capture, and the
        // attention scratch buffer grows to this step's partials (growing it is refused during a
        // capture, see `attention_split`).
        let mut expected = vec![eager(captured_at)];
        let mut q = upload(&kernels, &query(captured_at));
        let mut k_row = upload(&kernels, &rows(100 + captured_at, 1));
        let mut v_row = upload(&kernels, &rows(200 + captured_at, 1));
        let out = kernels
            .stream()
            .alloc_zeros::<f32>((heads * dim) as usize)
            .unwrap();
        kernels
            .begin_capture(BTreeSet::from(["key_count".into(), "row_offset".into()]))
            .unwrap();
        let offered = kernels.offer_output(Some(out));
        let captured = decode(
            &q,
            &mut k_captured,
            &mut v_captured,
            &k_row,
            &v_row,
            captured_at,
        )
        .unwrap();
        drop(offered);
        let mut step = kernels.end_capture().unwrap();
        assert_eq!(step.max_offset, bound, "captured at {captured_at}");
        for offset in replays {
            let position = captured_at + offset;
            if offset > 0 {
                expected.push(eager(position));
                kernels.write_into(&mut q, &query(position).data).unwrap();
                kernels
                    .write_into(&mut k_row, &rows(100 + position, 1).data)
                    .unwrap();
                kernels
                    .write_into(&mut v_row, &rows(200 + position, 1).data)
                    .unwrap();
            }
            kernels.launch_captured(&mut step, offset).unwrap();
            assert_eq!(
                download(&kernels, &captured).data,
                expected[offset as usize].data,
                "replayed at {position}"
            );
        }
    }
}

/// `speed-up-decode-attention-on-codes`, decision 4: the split count
/// fills the target with blocks, keeps at least two chunks per block and
/// at most 32 blocks per KV head, and fills whole waves.
#[test]
fn turboquant_decode_splits_follow_the_heuristic() {
    use crate::kernels::tq_split_count;
    // Qwen2.5-0.5B's 2 KV heads on 28 multiprocessors holding 4 blocks.
    assert_eq!(tq_split_count(112, 2, 256), 32);
    assert_eq!(tq_split_count(112, 2, 32), 16);
    assert_eq!(tq_split_count(112, 2, 5), 2);
    assert_eq!(tq_split_count(112, 2, 1), 1);
    // Mistral 7B's 8 KV heads: 14 blocks each fill the 112 exactly.
    assert_eq!(tq_split_count(112, 8, 256), 14);
    // 84 resident blocks: 11 per KV head would leave a second wave of 4
    // blocks; 10 fill one wave.
    assert_eq!(tq_split_count(84, 8, 256), 10);
    // As many KV heads as resident blocks: one block each.
    assert_eq!(tq_split_count(28, 32, 256), 1);
}

/// `speed-up-decode-attention-on-codes`: a decode step over TurboQuant
/// stores, captured with its history split over two blocks per KV head,
/// replays over histories up to 1,001 keys with the same blocks (four
/// chunks each), every replay matching the CPU reference over the stores'
/// values.
#[test]
fn captured_split_decode_steps_cover_longer_histories() {
    use magnetar_provider_api::TurboQuantStoreState;
    use std::collections::BTreeSet;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_tq_decode_schedule(TqDecodeSchedule::Split);
    let (heads, kv_heads, dim, capacity, prefix) = (8u64, 2u64, 64u64, 1200u64, 600u64);
    let width = kv_heads * dim;
    let all_k = hashed_values((capacity * width) as usize, 1);
    let all_v = hashed_values((capacity * width) as usize, 2);
    let rows = |all: &[f32], from: u64, count: u64| {
        HostTensor::new(
            [count, width],
            all[(from * width) as usize..((from + count) * width) as usize].to_vec(),
        )
        .unwrap()
    };
    let query = |position: u64| {
        HostTensor::new(
            [1, heads * dim],
            hashed_values((heads * dim) as usize, 300 + position as usize),
        )
        .unwrap()
    };
    let mut stores = [&all_k, &all_v].map(|all| {
        let mut store = kernels
            .tq_zeros(&[capacity, width], KvStorePrecision::Tq4, dim)
            .unwrap();
        kernels
            .kv_write(&mut store, &upload(&kernels, &rows(all, 0, prefix)), 0)
            .unwrap();
        store
    });
    let mut cpu = [&all_k, &all_v].map(|all| {
        let mut store = TurboQuantStoreState::new(KvStorePrecision::Tq4, dim, width);
        let values = store.write(&rows(all, 0, prefix).data, 0).unwrap();
        (store, values)
    });
    let mut q = upload(&kernels, &query(prefix));
    let mut k_row = upload(&kernels, &rows(&all_k, prefix, 1));
    let mut v_row = upload(&kernels, &rows(&all_v, prefix, 1));
    // An eager step first: Kernels compiled, scratch grown.
    {
        let [k_store, v_store] = &stores;
        kernels
            .attention_valued(
                &q,
                k_store,
                v_store,
                heads,
                dim,
                None,
                Some(kv_heads),
                None,
                true,
                Some(prefix),
                None,
            )
            .unwrap();
    }
    let out = kernels
        .stream()
        .alloc_zeros::<f32>((heads * dim) as usize)
        .unwrap();
    kernels
        .begin_capture(BTreeSet::from(["key_count".into(), "row_offset".into()]))
        .unwrap();
    let offered = kernels.offer_output(Some(out));
    let captured = {
        let [k_store, v_store] = &mut stores;
        kernels.kv_write(k_store, &k_row, prefix).unwrap();
        kernels.kv_write(v_store, &v_row, prefix).unwrap();
        kernels
            .attention_valued(
                &q,
                k_store,
                v_store,
                heads,
                dim,
                None,
                Some(kv_heads),
                None,
                true,
                Some(prefix + 1),
                None,
            )
            .unwrap()
    };
    drop(offered);
    let mut step = kernels.end_capture().unwrap();
    assert_eq!(step.max_offset, capacity - (prefix + 1));
    for offset in 0..=400u64 {
        let position = prefix + offset;
        kernels.write_into(&mut q, &query(position).data).unwrap();
        kernels
            .write_into(&mut k_row, &rows(&all_k, position, 1).data)
            .unwrap();
        kernels
            .write_into(&mut v_row, &rows(&all_v, position, 1).data)
            .unwrap();
        for ((store, values), all) in cpu.iter_mut().zip([&all_k, &all_v]) {
            values.extend(store.write(&rows(all, position, 1).data, position).unwrap());
        }
        kernels.launch_captured(&mut step, offset).unwrap();
        // Histories of 5 to 8 chunks: two blocks of three or four chunks.
        if offset % 100 == 0 || offset == 167 {
            let keys = position + 1;
            let history = |values: &Vec<f32>| {
                HostTensor::new([keys, width], values[..(keys * width) as usize].to_vec()).unwrap()
            };
            let expected = magnetar_provider_cpu::attention(
                &query(position),
                &history(&cpu[0].1),
                &history(&cpu[1].1),
                heads,
                dim,
                Some(kv_heads),
                None,
                true,
            )
            .unwrap();
            assert_close(&download(&kernels, &captured), &expected);
        }
    }
}

/// The precisions of KV stores that are not TurboQuant
/// (`quantize-kv-history`).
const COMPACT_PRECISIONS: [KvStorePrecision; 3] = [
    KvStorePrecision::Bf16,
    KvStorePrecision::Q8_0,
    KvStorePrecision::Q4_0,
];

/// The precisions of K and of V a decode step reads in place together.
const COMPACT_PAIRS: [[KvStorePrecision; 2]; 4] = [
    [KvStorePrecision::Bf16, KvStorePrecision::Bf16],
    [KvStorePrecision::Q8_0, KvStorePrecision::Q8_0],
    [KvStorePrecision::Bf16, KvStorePrecision::Q8_0],
    [KvStorePrecision::Bf16, KvStorePrecision::Q4_0],
];

/// `rows` as a KV store in `precision` reads them back, by the shared codec
/// (`quantize-kv-history`).
fn stored_rows(rows: &HostTensor, precision: KvStorePrecision) -> HostTensor {
    use magnetar_provider_api::kv_block_codec::{decode_kv_row, encode_kv_row};
    let bytes = encode_kv_row(&rows.data, precision).unwrap();
    HostTensor::new(
        rows.shape.clone(),
        decode_kv_row(&bytes, precision).unwrap(),
    )
    .unwrap()
}

/// A zeroed store of `shape` in `precision`, its heads `dim` wide.
fn zeroed_store(
    kernels: &CudaKernels,
    shape: &[u64],
    precision: KvStorePrecision,
    dim: u64,
) -> CudaDeviceBuffer {
    match precision {
        KvStorePrecision::Bf16 => kernels.bf16_zeros(shape),
        KvStorePrecision::Q8_0 | KvStorePrecision::Q4_0 => {
            kernels.kv_block_zeros(shape, precision, dim)
        }
        _ => kernels.tq_zeros(shape, precision, dim),
    }
    .unwrap()
}

/// `rows` followed by rows of NaN, `[capacity, width]`.
fn with_nan_tail(rows: &HostTensor, capacity: u64) -> HostTensor {
    let width = rows.shape[1];
    let mut data = rows.data.clone();
    data.resize((capacity * width) as usize, f32::NAN);
    HostTensor::new([capacity, width], data).unwrap()
}

/// A store of `capacity` rows in `precision` holding `rows`, heads `dim`
/// wide, written as a prefill then one appended row, and NaN past them.
fn store_of(
    kernels: &CudaKernels,
    rows: &HostTensor,
    capacity: u64,
    precision: KvStorePrecision,
    dim: u64,
) -> CudaDeviceBuffer {
    let (count, width) = (rows.shape[0], rows.shape[1]);
    let mut store = zeroed_store(kernels, &[capacity, width], precision, dim);
    let empty = HostTensor::new([0, width], vec![]).unwrap();
    let tail = with_nan_tail(&empty, capacity);
    kernels
        .kv_write(&mut store, &upload(kernels, &tail), 0)
        .unwrap();
    let split = ((count - 1) * width) as usize;
    if count > 1 {
        let prefix = HostTensor::new([count - 1, width], rows.data[..split].to_vec()).unwrap();
        kernels
            .kv_write(&mut store, &upload(kernels, &prefix), 0)
            .unwrap();
    }
    let last = HostTensor::new([1, width], rows.data[split..].to_vec()).unwrap();
    kernels
        .kv_write(&mut store, &upload(kernels, &last), count - 1)
        .unwrap();
    store
}

/// `quantize-kv-history`: `kv-write` into a bfloat16 store rounds each value
/// to nearest, ties to even, as the shared codec does -- ties both ways, a
/// value past bfloat16's range, subnormals, signed zeros, infinities and NaN
/// among them -- leaves the other rows as they were, takes two bytes a value
/// (the size the Provider reports) and refuses an overrun.
#[test]
fn a_bf16_kv_store_rounds_like_the_shared_codec() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let mut values = vec![
        1.0 + f32::powi(2.0, -8),
        1.0 + 3.0 * f32::powi(2.0, -8),
        -1.0 - f32::powi(2.0, -8),
        f32::MAX,
        f32::MIN,
        1e-40,
        -1e-45,
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    values.extend(hashed_values(20, 3).iter().map(|value| value * 1e3));
    let rows = HostTensor::new([2, 16], values).unwrap();
    let mut store = kernels.bf16_zeros(&[5, 16]).unwrap();
    assert_eq!(
        store.bf16.as_ref().unwrap().num_bytes() as u64,
        KvStorePrecision::Bf16
            .stored_bytes_with_head(5, 16, 16, 0)
            .unwrap()
    );
    kernels
        .kv_write(&mut store, &upload(&kernels, &rows), 2)
        .unwrap();
    let mut expected = vec![0.0; 32];
    expected.extend(stored_rows(&rows, KvStorePrecision::Bf16).data);
    expected.extend(vec![0.0; 16]);
    let bits = |values: &[f32]| {
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    let read = download(&kernels, &store);
    assert_eq!(read.shape, vec![5, 16]);
    assert_eq!(bits(&read.data), bits(&expected));
    let expanded = kernels.expand_kv(&store).unwrap();
    assert!(!expanded.is_compact());
    assert_eq!(bits(&download(&kernels, &expanded).data), bits(&expected));
    assert!(
        kernels
            .kv_write(&mut store, &upload(&kernels, &rows), 4)
            .is_err()
    );
}

/// The grouped decode attention over f32 rows gives the values of the Kernel it
/// replaced (`tests_replaced_attention.cu`), bit for bit: groups of one to eight
/// query heads, 64- and 128-wide heads, whole and partial chunks, windows, no
/// causality and a scale of the node's own. The rows past the history are NaN.
#[test]
fn grouped_decode_attention_equals_the_kernel_it_replaced_bit_for_bit() {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let ptx = cudarc::nvrtc::compile_ptx(include_str!("tests_replaced_attention.cu")).unwrap();
    let module = kernels.stream().context().load_module(ptx).unwrap();
    // (history, heads, kv heads, head width, window, causal, scale)
    for (case, (history, heads, kv_heads, dim, window, causal, scale)) in [
        (1_u64, 8_u64, 2_u64, 64_u64, None, true, None),
        (37, 8, 2, 64, None, true, None),
        (64, 3, 1, 64, None, true, None),
        (300, 14, 2, 64, None, true, None),
        (4096, 8, 1, 64, Some(1500_u64), true, None),
        (9000, 32, 8, 64, None, true, None),
        (130, 5, 5, 64, None, false, Some(0.5_f32)),
        (33, 8, 1, 128, None, true, None),
        (700, 6, 1, 128, Some(65), true, None),
        (4096, 32, 8, 128, None, true, None),
        (65, 4, 4, 128, None, false, Some(0.25)),
    ]
    .into_iter()
    .enumerate()
    {
        let label = format!("case {case}: {heads}/{kv_heads} heads {dim} wide, {history} keys");
        let capacity = history + 3;
        let width = kv_heads * dim;
        let rows = |seed: usize| {
            let values = hashed_values((history * width) as usize, 10 * case + seed);
            let rows = HostTensor::new([history, width], values).unwrap();
            upload(&kernels, &with_nan_tail(&rows, capacity))
        };
        let (k, v) = (rows(1), rows(2));
        let q = hashed_values((heads * dim) as usize, 10 * case + 3);
        let q = upload(&kernels, &HostTensor::new([1, heads * dim], q).unwrap());
        let actual = kernels
            .attention_valued(
                &q,
                &k,
                &v,
                heads,
                dim,
                None,
                Some(kv_heads),
                window,
                causal,
                Some(history),
                scale,
            )
            .unwrap_or_else(|error| panic!("{label}: {error}"));

        let (name, keys) = match dim {
            64 => ("replaced_split_gqa_kernel", 64),
            _ => ("replaced_split_gqa128_kernel", 32),
        };
        let chunks = capacity.div_ceil(keys);
        let stream = kernels.stream();
        let floats = |len: u64| stream.alloc_zeros::<f32>(len as usize).unwrap();
        let (mut partial, mut out) = (floats(heads * chunks * (dim + 2)), floats(heads * dim));
        let replaced = module.load_function(name).unwrap();
        let mut args = stream.launch_builder(&replaced);
        let (causal, window) = (i32::from(causal), window.map_or(-1, |window| window as i64));
        let (position, no_replay) = (history - 1, 0_u64);
        let scale = scale.unwrap_or(0.0);
        args.arg(&q.slice)
            .arg(&k.slice)
            .arg(&v.slice)
            .arg(&mut partial)
            .arg(&history)
            .arg(&heads)
            .arg(&kv_heads)
            .arg(&width)
            .arg(&causal)
            .arg(&window)
            .arg(&position)
            .arg(&chunks)
            .arg(&no_replay)
            .arg(&scale);
        // SAFETY: the arguments are the Kernel's, in its order, and every
        // buffer holds what `chunks` and the head counts make it touch.
        unsafe {
            args.launch(LaunchConfig {
                grid_dim: (chunks as u32, kv_heads as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .unwrap();
        kernels
            .combine_attention_partials(&partial, &mut out, heads, dim, chunks)
            .unwrap();
        let expected = stream.clone_dtoh(&out).unwrap();
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert!(expected.iter().all(|value| value.is_finite()), "{label}");
        assert_eq!(
            bits(&download(&kernels, &actual).data),
            bits(&expected),
            "{label}"
        );
    }
}

/// `quantize-kv-history`: `kv-write` into a `q8_0` or `q4_0` store gives the
/// codes and the scale of the shared codec, block by block -- codes half way
/// between two, a block of zeros, one too small for its scale, one whose scale
/// is subnormal, one whose scale binary16 cannot hold, an infinity and a NaN
/// (which read back as NaN, their block's other values too), and two values of
/// the largest magnitude and opposite signs among them -- leaves the other rows
/// as they were, takes 34 or 18 bytes a block (the size the Provider reports),
/// and refuses an overrun and heads that are not whole blocks.
#[test]
fn a_block_kv_store_holds_the_shared_codecs_blocks() {
    check_block_kv_store(KvStorePrecision::Q8_0, 127.0, 1.0);
    check_block_kv_store(KvStorePrecision::Q4_0, 8.0, 0.25);
}

/// `steps`: how many scales the value of largest magnitude is. `spread`: how
/// fast the ties go through the codes.
fn check_block_kv_store(precision: KvStorePrecision, steps: f32, spread: f32) {
    use magnetar_provider_api::kv_block_codec::{
        KV_BLOCK_ELEMENTS, decode_kv_row, encode_kv_row, kv_row_bytes,
    };
    let (capacity, width, dim) = (7_u64, 128_u64, 64_u64);
    let block_bytes = kv_row_bytes(precision, KV_BLOCK_ELEMENTS as u64).unwrap() as usize;
    let code_bytes = block_bytes - 2;
    let block = |scale: f32, seed: usize| -> Vec<f32> {
        let values = hashed_values(32, seed);
        values.iter().map(|value| value * scale).collect()
    };
    let with = |mut values: Vec<f32>, value: f32| {
        values[13] = value;
        values
    };
    // A scale of exactly 1/8, every value but the last half way between two
    // codes.
    let mut ties: Vec<f32> = (0..32)
        .map(|j| ((j as f32 - 15.5) * spread).trunc() / 8.0 + 1.0 / 16.0)
        .collect();
    ties[31] = -steps / 8.0;
    let mut opposite = block(1.0, 14);
    (opposite[4], opposite[21]) = (3.0, -3.0);
    let values = [
        ties,
        block(1.0, 5),
        [0.0, -0.0].repeat(16),
        block(1e-9, 6),
        block(1e-4, 7),
        block(6e4 * steps, 8),
        block(1e12, 9),
        with(block(1.0, 10), f32::INFINITY),
        with(block(1.0, 11), f32::NAN),
        with(block(1.0, 12), -40.0),
        block(300.0, 13),
        opposite,
    ]
    .concat();
    let rows = HostTensor::new([3, width], values).unwrap();
    let encoded = encode_kv_row(&rows.data, precision).unwrap();
    let blocks = encoded.chunks_exact(block_bytes);
    let nan_scales = blocks.clone().filter(|record| {
        let scale = u16::from_le_bytes([record[0], record[1]]);
        scale & 0x7C00 == 0x7C00
    });
    assert_eq!(nan_scales.count(), 3, "one scale too large, two values");

    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let mut store = zeroed_store(&kernels, &[capacity, width], precision, dim);
    let bytes = |store: &CudaDeviceBuffer| {
        let blocks = store.kv_blocks.as_ref().unwrap();
        kernels.stream().clone_dtoh(&blocks.bytes).unwrap()
    };
    let formula = precision.stored_bytes_with_head(capacity, width, dim, 0);
    assert_eq!(Some(bytes(&store).len() as u64), formula);
    kernels
        .kv_write(&mut store, &upload(&kernels, &rows), 2)
        .unwrap();

    // The codes of every block, then every scale: zeros but in rows 2..5.
    let all_blocks = (capacity * width) as usize / KV_BLOCK_ELEMENTS;
    let codes = all_blocks * code_bytes;
    let mut expected = vec![0_u8; all_blocks * block_bytes];
    for (index, record) in blocks.enumerate() {
        let block = 2 * (width as usize / 32) + index;
        expected[code_bytes * block..code_bytes * (block + 1)].copy_from_slice(&record[2..]);
        expected[codes + 2 * block..codes + 2 * (block + 1)].copy_from_slice(&record[..2]);
    }
    let name = precision.as_str();
    assert!(bytes(&store) == expected, "the stored {name} blocks");

    // Zeros too, but negative ones in `q4_0`: a zero scale times code 0's -8.
    let untouched = vec![0_u8; 2 * width as usize / KV_BLOCK_ELEMENTS * block_bytes];
    let untouched = decode_kv_row(&untouched, precision).unwrap();
    assert!(untouched.iter().all(|value| *value == 0.0));
    let mut read_back = untouched.clone();
    read_back.extend(stored_rows(&rows, precision).data);
    read_back.extend(untouched);
    let same = |values: &[f32]| {
        values.len() == read_back.len()
            && values
                .iter()
                .zip(&read_back)
                .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()))
    };
    let read = download(&kernels, &store);
    assert_eq!(read.shape, vec![capacity, width]);
    assert!(same(&read.data));
    let copy = kernels.clone_buffer(&store).unwrap();
    assert!(same(&download(&kernels, &copy).data), "a copied store");
    assert!(
        kernels
            .kv_write(&mut store, &upload(&kernels, &rows), 5)
            .is_err()
    );
    assert!(bytes(&store) == expected, "a refused write");
    for (width, dim) in [(96_u64, 48_u64), (128, 0), (64, 128)] {
        let refused = kernels.kv_block_zeros(&[4, width], precision, dim);
        assert!(refused.is_err());
    }
}

/// `quantize-kv-history`: a decode step whose heads are not whole blocks of its
/// `q8_0` stores, though the rows are as wide, goes through their values as f32:
/// read in place, a head would take another one's scales. The stores were made
/// for heads twice as wide as those asked for, or for as wide a K. So does a
/// `q8_0` or `q4_0` V of such heads beside bfloat16 K; under whole-block V heads, that K
/// is read in place at any width.
#[test]
fn q8_stores_read_with_heads_that_are_not_whole_blocks_give_their_f32_values() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let rows = |width: u64, seed| {
        let values = hashed_values((8 * width) as usize, seed);
        HostTensor::new([8, width], values).unwrap()
    };
    // ([K's row and head widths], [V's], [heads, head and value width asked for])
    for ([k_width, k_dim], [v_width, v_dim], [heads, dim, value]) in [
        (
            [256_u64, 64_u64],
            [192_u64, 96_u64],
            [4_u64, 64_u64, 48_u64],
        ),
        ([192, 96], [192, 96], [4, 48, 48]),
        ([192, 96], [128, 32], [4, 48, 32]),
    ] {
        let (k, v) = (rows(k_width, 1), rows(v_width, 2));
        let q =
            HostTensor::new([1, heads * dim], hashed_values((heads * dim) as usize, 3)).unwrap();
        let q = upload(&kernels, &q);
        let attend = |k: &CudaDeviceBuffer, v: &CudaDeviceBuffer| {
            let (value, history) = (Some(value), Some(8));
            let out = kernels
                .attention_valued(&q, k, v, heads, dim, value, None, None, true, history, None);
            download(&kernels, &out.unwrap()).data
        };
        let q8 = KvStorePrecision::Q8_0;
        for [of_k, of_v] in [
            [q8, q8],
            [KvStorePrecision::Bf16, q8],
            [KvStorePrecision::Bf16, KvStorePrecision::Q4_0],
        ] {
            let actual = attend(
                &store_of(&kernels, &k, 8, of_k, k_dim),
                &store_of(&kernels, &v, 8, of_v, v_dim),
            );
            let expected = attend(
                &upload(&kernels, &stored_rows(&k, of_k)),
                &upload(&kernels, &stored_rows(&v, of_v)),
            );
            let (of_k, of_v) = (of_k.as_str(), of_v.as_str());
            assert!(
                actual == expected,
                "{heads} heads {dim} and {value} wide, {of_k}/{of_v}"
            );
        }
    }
}

/// `quantize-kv-history`: attention over bfloat16 and `q8_0` K and V stores,
/// and over bfloat16 K beside `q8_0` or `q4_0` V, matches the CPU reference over the
/// values they hold, and equals, bit for bit, the f32 Kernels over those
/// values: every Kernel (grouped and split
/// decode, Tensor Core, tiled, block and one-thread prefills), 1 to 4,096
/// keys and past them, causal, windowed and not causal, V heads narrower
/// than K's. The rows past the history are NaN in both.
#[test]
fn attention_over_compact_kv_stores_equals_f32_attention_and_matches_the_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for name in [
        "attention_split_bf16_kernel",
        "attention_split_gqa64_4_bf16_kernel",
        "attention_split_gqa64_8_bf16_kernel",
        "attention_split_gqa128_4_bf16_kernel",
        "attention_split_gqa128_8_bf16_kernel",
        "attention_tiled_16_bf16_kernel",
        "attention_block_bf16_kernel",
        "attention_bf16_kernel",
        "attention_split_q8_kernel",
        "attention_split_gqa64_4_q8_kernel",
        "attention_split_gqa64_8_q8_kernel",
        "attention_split_gqa128_4_q8_kernel",
        "attention_split_gqa128_8_q8_kernel",
        "attention_split_bf16_q8_kernel",
        "attention_split_gqa64_4_bf16_q8_kernel",
        "attention_split_gqa64_8_bf16_q8_kernel",
        "attention_split_gqa128_4_bf16_q8_kernel",
        "attention_split_gqa128_8_bf16_q8_kernel",
        "attention_split_bf16_q4_kernel",
        "attention_split_gqa64_4_bf16_q4_kernel",
        "attention_split_gqa64_8_bf16_q4_kernel",
        "attention_split_gqa128_4_bf16_q4_kernel",
        "attention_split_gqa128_8_bf16_q4_kernel",
    ] {
        let [registers, local, shared] = kernels.kernel_resources(name).unwrap();
        eprintln!("{name}: {registers} registers, {local} bytes of local memory, {shared} shared");
    }
    // The grouped Kernels' speed is how many blocks run at once: two over f32
    // rows, four over bfloat16, five with V in `q8_0`, five to seven with V in
    // `q4_0`, in the 100 KB of shared memory of an RTX 3060's multiprocessor.
    // This is a proxy for occupancy, not an occupancy check: it counts shared
    // memory only, 1 KB a block reserved by the driver included, with the block
    // counts written here, and ignores registers.
    for (f32_rows, bf16_rows, bf16_q8_rows, (bf16_q4_rows, q4_blocks)) in [
        (
            "attention_split_gqa64_4_kernel",
            "attention_split_gqa64_4_bf16_kernel",
            "attention_split_gqa64_4_bf16_q8_kernel",
            ("attention_split_gqa64_4_bf16_q4_kernel", 7),
        ),
        (
            "attention_split_gqa64_8_kernel",
            "attention_split_gqa64_8_bf16_kernel",
            "attention_split_gqa64_8_bf16_q8_kernel",
            ("attention_split_gqa64_8_bf16_q4_kernel", 6),
        ),
        (
            "attention_split_gqa128_4_kernel",
            "attention_split_gqa128_4_bf16_kernel",
            "attention_split_gqa128_4_bf16_q8_kernel",
            ("attention_split_gqa128_4_bf16_q4_kernel", 7),
        ),
        (
            "attention_split_gqa128_8_kernel",
            "attention_split_gqa128_8_bf16_kernel",
            "attention_split_gqa128_8_bf16_q8_kernel",
            ("attention_split_gqa128_8_bf16_q4_kernel", 5),
        ),
    ] {
        for (name, blocks) in [
            (f32_rows, 2),
            (bf16_rows, 4),
            (bf16_q8_rows, 5),
            (bf16_q4_rows, q4_blocks),
        ] {
            let [_, _, shared] = kernels.kernel_resources(name).unwrap();
            assert!(
                blocks * (shared + 1024) <= 100 << 10,
                "{name}: {shared} bytes"
            );
        }
    }
    // Every pair of precisions must run its shapes: a width that is not whole blocks
    // leaves `q8_0` and `q4_0` out of a case, which would otherwise go unseen.
    let mut ran = [0; COMPACT_PAIRS.len()];
    // (history, queries, heads, kv heads, head width, value width, window,
    // causal)
    for (case, (history, queries, heads, kv_heads, dim, value, window, causal)) in [
        // Decode steps: 64- and 128-wide heads in groups of up to eight.
        (1_u64, 1_u64, 8_u64, 2_u64, 64_u64, 64_u64, None, true),
        (37, 1, 8, 2, 64, 64, None, true),
        (300, 1, 14, 2, 64, 64, None, true),
        (4096, 1, 8, 2, 64, 64, Some(1500_u64), true),
        (4096, 1, 16, 4, 128, 128, None, true),
        (65, 1, 4, 4, 128, 128, None, false),
        (129, 1, 6, 2, 64, 64, None, true),
        (300, 1, 14, 2, 128, 128, Some(65), true),
        (2049, 1, 8, 1, 128, 128, None, true),
        // Decode steps a query head a block: wider groups, other widths,
        // narrower values.
        (70, 1, 16, 1, 64, 64, None, true),
        (129, 1, 8, 1, 256, 256, Some(64), true),
        (5, 1, 2, 2, 512, 512, None, true),
        (300, 1, 4, 2, 48, 48, None, true),
        (300, 1, 4, 2, 64, 48, None, true),
        (300, 1, 4, 2, 96, 32, None, true),
        // Prefills of 16 queries and more on Tensor Cores.
        (64, 64, 8, 2, 64, 64, None, true),
        (200, 40, 8, 2, 128, 128, None, true),
        (4096, 70, 4, 2, 64, 64, Some(1000), true),
        (130, 33, 2, 2, 64, 64, None, false),
        // Tiled prefills.
        (37, 4, 8, 2, 64, 64, None, true),
        (40, 5, 4, 2, 4, 4, None, true),
        (40, 20, 4, 2, 8, 8, None, true),
        (90, 70, 4, 2, 16, 16, Some(20), true),
        (40, 20, 4, 1, 32, 32, None, false),
        (40, 20, 4, 2, 96, 96, None, true),
        (300, 12, 4, 2, 128, 128, None, true),
        (40, 20, 4, 2, 192, 128, None, true),
        // Prefills a block a query and head, and a thread each past what a
        // block's shared memory holds.
        (200, 5, 4, 2, 48, 48, None, true),
        (12_500, 3, 2, 1, 12, 12, None, true),
    ]
    .into_iter()
    .enumerate()
    {
        let label = format!("case {case}: {queries} queries over {history} keys, {dim}-wide heads");
        let capacity = history + 3;
        let rows = |width: u64, seed: usize| {
            let values = hashed_values((history * kv_heads * width) as usize, 10 * case + seed);
            HostTensor::new([history, kv_heads * width], values).unwrap()
        };
        let (k, v) = (rows(dim, 1), rows(value, 2));
        let q = HostTensor::new(
            [queries, heads * dim],
            hashed_values((queries * heads * dim) as usize, 10 * case + 3),
        )
        .unwrap();
        let dq = upload(&kernels, &q);
        let attend = |k: &CudaDeviceBuffer, v: &CudaDeviceBuffer| {
            let out = kernels
                .attention_valued(
                    &dq,
                    k,
                    v,
                    heads,
                    dim,
                    Some(value),
                    Some(kv_heads),
                    window,
                    causal,
                    Some(history),
                    None,
                )
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            download(&kernels, &out)
        };
        for (ran, [of_k, of_v]) in ran.iter_mut().zip(COMPACT_PAIRS) {
            if !of_k.supports_head_dimension(dim) || !of_v.supports_head_dimension(value) {
                continue;
            }
            *ran += 1;
            let label = format!("{label}, {}/{}", of_k.as_str(), of_v.as_str());
            let [k_values, v_values] =
                [(&k, of_k), (&v, of_v)].map(|(rows, precision)| stored_rows(rows, precision));
            assert_ne!(k.data, k_values.data, "{label}: the values must round");
            assert_ne!(v.data, v_values.data, "{label}: the values must round");
            let actual = attend(
                &store_of(&kernels, &k, capacity, of_k, dim),
                &store_of(&kernels, &v, capacity, of_v, value),
            );
            let f32_attention = attend(
                &upload(&kernels, &with_nan_tail(&k_values, capacity)),
                &upload(&kernels, &with_nan_tail(&v_values, capacity)),
            );
            assert_eq!(actual.shape, f32_attention.shape, "{label}");
            assert!(actual.data == f32_attention.data, "{label}: f32 differs");
            let expected = magnetar_provider_cpu::attention_with_value_width(
                &q,
                &k_values,
                &v_values,
                heads,
                dim,
                value,
                Some(kv_heads),
                window,
                causal,
                None,
            )
            .unwrap();
            assert_close(&actual, &expected);
        }
    }
    assert!(
        ran[0] >= 29 && ran[1..].iter().all(|ran| *ran >= 22),
        "bf16, q8_0, and bf16 beside q8_0 and q4_0 ran only {ran:?} cases"
    );
}

/// `quantize-kv-history`: a decode step over bfloat16 stores, over `q8_0`
/// ones, and over bfloat16 K beside `q8_0` or `q4_0` V -- `kv-write` of its K and V
/// rows, then attention, for a grouped and a split Kernel -- captured once,
/// replays at later rows of the stores: every replay's attention matches the
/// CPU reference over the stored history up to it. The stores are read in
/// place: nothing expanded them before the capture, and a step that expands
/// them allocates their f32 copies, which a capture refuses.
#[test]
fn captured_decode_steps_append_to_compact_stores() {
    use std::collections::BTreeSet;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for (precisions, (heads, kv_heads, dim)) in COMPACT_PAIRS.into_iter().flat_map(|precisions| {
        [(8_u64, 2_u64, 64_u64), (4, 2, 96)].map(|shape| (precisions, shape))
    }) {
        let (capacity, prefix) = (700_u64, 100_u64);
        let width = kv_heads * dim;
        let all = [1, 2].map(|seed| hashed_values((capacity * width) as usize, seed));
        let rows = |all: &[f32], from: u64, count: u64| {
            let values = all[(from * width) as usize..((from + count) * width) as usize].to_vec();
            HostTensor::new([count, width], values).unwrap()
        };
        let query = |position: u64| {
            let values = hashed_values((heads * dim) as usize, 300 + position as usize);
            HostTensor::new([1, heads * dim], values).unwrap()
        };
        let mut stores = [0, 1].map(|role| {
            let mut store = zeroed_store(&kernels, &[capacity, width], precisions[role], dim);
            let prefill = upload(&kernels, &rows(&all[role], 0, prefix));
            kernels.kv_write(&mut store, &prefill, 0).unwrap();
            store
        });
        let mut q = upload(&kernels, &query(prefix));
        let mut new_rows = [0, 1].map(|role| upload(&kernels, &rows(&all[role], prefix, 1)));
        let attend = |q: &CudaDeviceBuffer, [k, v]: &[CudaDeviceBuffer; 2], keys: u64| {
            let kv_heads = Some(kv_heads);
            kernels
                .attention_bounded(q, k, v, heads, dim, kv_heads, None, true, Some(keys))
                .unwrap()
        };
        // An eager step first, for the partials' scratch, and over f32 rows: one over the
        // compact stores, as in production, would hide a pair that lost its Kernels, whose
        // f32 copies it would allocate before the capture could refuse to. The capture then
        // looks the compact Kernels up for the first time: harder than production's order,
        // and no compilation, since one module holds every Kernel.
        let plain = [0, 1].map(|role| upload(&kernels, &rows(&all[role], 0, capacity)));
        attend(&q, &plain, prefix);
        let out = kernels
            .stream()
            .alloc_zeros::<f32>((heads * dim) as usize)
            .unwrap();
        kernels
            .begin_capture(BTreeSet::from(["key_count".into(), "row_offset".into()]))
            .unwrap();
        let offered = kernels.offer_output(Some(out));
        for (store, row) in stores.iter_mut().zip(&new_rows) {
            kernels.kv_write(store, row, prefix).unwrap();
        }
        let captured = attend(&q, &stores, prefix + 1);
        drop(offered);
        let mut step = kernels.end_capture().unwrap();
        assert_eq!(step.max_offset, capacity - (prefix + 1));
        for offset in 0..=500_u64 {
            let position = prefix + offset;
            kernels.write_into(&mut q, &query(position).data).unwrap();
            for (row, all) in new_rows.iter_mut().zip(&all) {
                kernels
                    .write_into(row, &rows(all, position, 1).data)
                    .unwrap();
            }
            kernels.launch_captured(&mut step, offset).unwrap();
            if offset % 125 == 0 {
                let history =
                    |role: usize| stored_rows(&rows(&all[role], 0, position + 1), precisions[role]);
                let expected = magnetar_provider_cpu::attention(
                    &query(position),
                    &history(0),
                    &history(1),
                    heads,
                    dim,
                    Some(kv_heads),
                    None,
                    true,
                )
                .unwrap();
                assert_close(&download(&kernels, &captured), &expected);
            }
        }
        // The replays wrote the stores' rows, and only theirs.
        for ((store, all), precision) in stores.iter().zip(&all).zip(precisions) {
            let written = prefix + 501;
            let mut expected = stored_rows(&rows(all, 0, written), precision).data;
            expected.resize((capacity * width) as usize, 0.0);
            assert!(download(&kernels, store).data == expected);
        }
    }
}

/// A captured pass over several rows of one history -- `kv-write` of their K
/// and V, then attention -- replays at later rows of the stores, whatever its
/// attention Kernel: every replay has the bits of the same pass run eagerly.
/// The Kernel for 16 rows and more has no replay offset, so its capture
/// replays where it was captured only.
#[test]
fn captured_passes_of_several_rows_replay_at_later_rows() {
    use std::collections::BTreeSet;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let shapes = [(8_u64, 2_u64, 64_u64), (4, 2, 96), (4, 2, 20)];
    let precisions = [KvStorePrecision::F32, KvStorePrecision::Bf16];
    for ((heads, kv_heads, dim), precision, count) in shapes.into_iter().flat_map(|shape| {
        precisions
            .into_iter()
            .flat_map(move |precision| [2_u64, 5, 8, 16].map(|count| (shape, precision, count)))
    }) {
        let case = format!("{heads} heads of {dim}, {precision:?}, {count} rows");
        let (capacity, prefix) = (300_u64, 37_u64);
        let width = kv_heads * dim;
        let all = [1, 2].map(|seed| hashed_values((capacity * width) as usize, seed));
        let rows = |all: &[f32], from: u64, count: u64| {
            let values = all[(from * width) as usize..((from + count) * width) as usize].to_vec();
            HostTensor::new([count, width], values).unwrap()
        };
        let query = |position: u64| {
            let values = hashed_values((count * heads * dim) as usize, 300 + position as usize);
            HostTensor::new([count, heads * dim], values).unwrap()
        };
        let stores = || {
            [0, 1].map(|role| {
                let mut store = match precision {
                    KvStorePrecision::Bf16 => kernels.bf16_zeros(&[capacity, width]).unwrap(),
                    _ => upload(
                        &kernels,
                        &HostTensor::new([capacity, width], vec![0.0; (capacity * width) as usize])
                            .unwrap(),
                    ),
                };
                let prefill = upload(&kernels, &rows(&all[role], 0, prefix));
                kernels.kv_write(&mut store, &prefill, 0).unwrap();
                store
            })
        };
        let pass = |q: &CudaDeviceBuffer,
                    stores: &mut [CudaDeviceBuffer; 2],
                    new_rows: &[CudaDeviceBuffer; 2],
                    position: u64| {
            for (store, rows) in stores.iter_mut().zip(new_rows) {
                kernels.kv_write(store, rows, position).unwrap();
            }
            let [k, v] = &*stores;
            let keys = Some(position + count);
            (kernels.attention_bounded(q, k, v, heads, dim, Some(kv_heads), None, true, keys))
                .unwrap()
        };
        let new_rows =
            |position: u64| [0, 1].map(|role| upload(&kernels, &rows(&all[role], position, count)));
        let mut eager_stores = stores();
        let mut eager = |position: u64| {
            let q = upload(&kernels, &query(position));
            let out = pass(&q, &mut eager_stores, &new_rows(position), position);
            download(&kernels, &out)
        };
        // Eagerly first: Kernels loaded and scratch grown before the capture.
        let first = eager(prefix);

        let mut captured_stores = stores();
        let mut q = upload(&kernels, &query(prefix));
        let mut inputs = new_rows(prefix);
        let out = kernels
            .stream()
            .alloc_zeros::<f32>((count * heads * dim) as usize)
            .unwrap();
        kernels
            .begin_capture(BTreeSet::from(["key_count".into(), "row_offset".into()]))
            .unwrap();
        let offered = kernels.offer_output(Some(out));
        let captured = pass(&q, &mut captured_stores, &inputs, prefix);
        drop(offered);
        let mut step = kernels.end_capture().unwrap();
        let room = capacity - (prefix + count);
        assert!(
            step.max_offset == room || (count >= 16 && step.max_offset == 0),
            "{case}: at most {}",
            step.max_offset
        );

        // As after passes that keep some of their rows, and at the last ones.
        for offset in [0, 1, count + 2, 100, room] {
            if offset > step.max_offset {
                continue;
            }
            let position = prefix + offset;
            // Rows no pass has written yet are zeros in both histories.
            let expected = match offset {
                0 => first.clone(),
                _ => eager(position),
            };
            kernels.write_into(&mut q, &query(position).data).unwrap();
            for (input, all) in inputs.iter_mut().zip(&all) {
                (kernels.write_into(input, &rows(all, position, count).data)).unwrap();
            }
            kernels.launch_captured(&mut step, offset).unwrap();
            let actual = download(&kernels, &captured);
            let bits = |tensor: &HostTensor| -> Vec<u32> {
                tensor.data.iter().map(|value| value.to_bits()).collect()
            };
            assert!(bits(&actual) == bits(&expected), "{case}: offset {offset}");
        }
    }
}

/// `quantize-kv-history`, `turboquant-kv-history`: the reads without a
/// Kernel for a compact store go through its values as f32, and so equal the
/// f32 path over them: a latent history read as K and V (a decode step and a
/// prefill), a store beside one in another precision (but a decode step over
/// bfloat16 K beside `q8_0` V, which has its Kernels), a token selection and
/// the QSA selection over a key history.
#[test]
fn other_reads_of_compact_kv_stores_equal_their_f32_values() {
    use magnetar_provider_api::operator_semantics::QsaSelect;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let tensor = |rows: u64, width: u64, seed: usize| {
        HostTensor::new(
            [rows, width],
            hashed_values((rows * width) as usize, 40 + seed),
        )
        .unwrap()
    };
    let (keys, capacity) = (150_u64, 156_u64);
    let store = |rows: &HostTensor, precision: KvStorePrecision, dim: u64| {
        store_of(&kernels, rows, capacity, precision, dim)
    };

    // A latent history, its values each row's leading 128 of 160.
    for precision in COMPACT_PRECISIONS {
        let latent = store(&tensor(keys, 160, 1), precision, 160);
        let latent_f32 = kernels.expand_kv(&latent).unwrap();
        for queries in [1_u64, 5] {
            let q = upload(&kernels, &tensor(queries, 4 * 160, 2));
            let [actual, expected] = [&latent, &latent_f32].map(|store| {
                let out = kernels
                    .attention_strided_values(
                        &q,
                        store,
                        store,
                        4,
                        160,
                        Some(128),
                        160,
                        Some(1),
                        None,
                        true,
                        Some(keys),
                        Some(0.1),
                    )
                    .unwrap();
                download(&kernels, &out)
            });
            assert!(expected.data.iter().all(|value| value.is_finite()));
            assert!(
                actual.data == expected.data,
                "latent, {}, {queries} queries",
                precision.as_str()
            );
        }
    }

    // K in one precision beside V in another.
    let (k, v) = (tensor(keys, 2 * 64, 3), tensor(keys, 2 * 64, 4));
    let plain = [&k, &v].map(|rows| upload(&kernels, &with_nan_tail(rows, capacity)));
    let compact =
        COMPACT_PRECISIONS.map(|precision| [&k, &v].map(|rows| store(rows, precision, 64)));
    let [bf16, q8, q4] = &compact;
    for (case, [k, v]) in [
        [&bf16[0], &plain[1]],
        [&plain[0], &bf16[1]],
        [&q8[0], &plain[1]],
        [&plain[0], &q8[1]],
        [&q8[0], &bf16[1]],
        [&bf16[0], &q8[1]],
        [&q4[0], &plain[1]],
        [&plain[0], &q4[1]],
        [&bf16[0], &q4[1]],
        [&q4[0], &bf16[1]],
        [&q8[0], &q4[1]],
        [&q4[0], &q8[1]],
        [&q4[0], &q4[1]],
    ]
    .into_iter()
    .enumerate()
    {
        let expanded = [k, v].map(|store| match store.is_compact() {
            true => kernels.expand_kv(store).unwrap(),
            false => kernels.clone_buffer(store).unwrap(),
        });
        for queries in [1_u64, 20] {
            let q = upload(&kernels, &tensor(queries, 8 * 64, 5));
            let attend = |k: &CudaDeviceBuffer, v: &CudaDeviceBuffer| {
                let out = kernels
                    .attention_bounded(&q, k, v, 8, 64, Some(2), None, true, Some(keys))
                    .unwrap();
                download(&kernels, &out).data
            };
            let expected = attend(&expanded[0], &expanded[1]);
            assert!(expected.iter().all(|value| value.is_finite()));
            assert!(attend(k, v) == expected, "pair {case}, {queries} queries");
        }
    }

    // A token selection: each query reads every third key and its own.
    let queries = 3_u64;
    let slots = keys.div_ceil(3) + 1;
    let selection: Vec<f32> = (0..queries)
        .flat_map(|row| {
            let position = keys - queries + row;
            let mut kept: Vec<f32> = (0..position).step_by(3).map(|key| key as f32).collect();
            kept.push(position as f32);
            kept.resize(slots as usize, -1.0);
            kept
        })
        .collect();
    let selection = upload(
        &kernels,
        &HostTensor::new([queries, slots], selection).unwrap(),
    );
    let q = upload(&kernels, &tensor(queries, 8 * 64, 6));
    let quantized = [&k, &v].map(|rows| store(rows, KvStorePrecision::Tq4, 64));
    for (label, stores) in [
        ("bf16", bf16),
        ("q8_0", q8),
        ("q4_0", q4),
        ("tq4", &quantized),
    ] {
        let values = [&stores[0], &stores[1]].map(|store| kernels.expand_kv(store).unwrap());
        let [actual, expected] = [stores, &values].map(|[k, v]| {
            let out = kernels
                .attention_selected(
                    &q,
                    k,
                    v,
                    &selection,
                    8,
                    64,
                    Some(2),
                    None,
                    true,
                    Some(keys),
                    None,
                )
                .unwrap();
            download(&kernels, &out).data
        });
        assert!(actual == expected, "a selection over {label} stores");
        assert!(expected.iter().all(|value| value.is_finite()));
    }

    // The QSA selection reads the whole key history it is given.
    let config = QsaSelect {
        head_count: 4,
        head_dim: 64,
        compress_ratio: 4,
        budget: 32,
        epsilon: 1e-6,
        weight_offset: 1.0,
        rope_base: 10_000.0,
        rotary_dim: 32,
    };
    let index = tensor(capacity, 64, 7);
    let norm = upload(
        &kernels,
        &HostTensor::new([64], hashed_values(64, 48)).unwrap(),
    );
    let q = upload(&kernels, &tensor(5, 4 * 64, 8));
    for precision in COMPACT_PRECISIONS
        .into_iter()
        .chain([KvStorePrecision::Tq4])
    {
        let index = store(&index, precision, 64);
        let values = kernels.expand_kv(&index).unwrap();
        let [actual, expected] = [&index, &values].map(|keys| {
            let kept = kernels
                .qsa_select([&q, keys, &norm], &config)
                .unwrap()
                .expect("the keys' blocks fit one block's shared memory");
            download(&kernels, &kept).data
        });
        assert_eq!(
            actual,
            expected,
            "a QSA selection over a {} index",
            precision.as_str()
        );
    }
}

/// `cache-latent-attention-history`: a decode step over an f32 latent
/// history read as both K and V (16 query heads over 576-value rows, the
/// values the leading 512; a block serving eight heads) matches the CPU's
/// attention, for short and longer histories and a sliding window.
#[test]
fn latent_decode_matches_the_cpu() {
    use magnetar_provider_api::value_heads;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (heads, width, latent) = (16u64, 576u64, 512u64);
    for (keys, window) in [
        (33u64, None),
        (300, None),
        (1100, None),
        (700, Some(300u64)),
    ] {
        let capacity = keys + 5;
        let data = hashed_values((capacity * width) as usize, 21 + keys as usize);
        let store = upload(
            &kernels,
            &HostTensor::new([capacity, width], data.clone()).unwrap(),
        );
        let history =
            HostTensor::new([keys, width], data[..(keys * width) as usize].to_vec()).unwrap();
        let history_values = value_heads(&history, 1, width, latent).unwrap();
        let q = HostTensor::new(
            [1, heads * width],
            attention_values((heads * width) as usize, 13),
        )
        .unwrap();
        let expected = magnetar_provider_cpu::attention_with_value_width(
            &q,
            &history,
            &history_values,
            heads,
            width,
            latent,
            Some(1),
            window,
            true,
            Some(0.1),
        )
        .unwrap();
        let actual = kernels
            .attention_strided_values(
                &upload(&kernels, &q),
                &store,
                &store,
                heads,
                width,
                Some(latent),
                width,
                Some(1),
                window,
                true,
                Some(keys),
                Some(0.1),
            )
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
}

/// `cache-latent-attention-history`: strided values over several KV heads
/// (two of them, V heads 64 values apart, each value its head's leading 32)
/// match the CPU's attention over the extracted values, both for one query
/// row, which the split Kernel reads in place, and for several, which
/// gather the values first: every KV head reads V at its own stride.
#[test]
fn strided_values_over_several_kv_heads_match_the_cpu() {
    use magnetar_provider_api::value_heads;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (heads, kv_heads, dim, stride, width) = (4u64, 2u64, 64u64, 64u64, 32u64);
    let (capacity, keys) = (40u64, 33u64);
    let k = HostTensor::new(
        [capacity, kv_heads * dim],
        hashed_values((capacity * kv_heads * dim) as usize, 31),
    )
    .unwrap();
    let v = HostTensor::new(
        [capacity, kv_heads * stride],
        hashed_values((capacity * kv_heads * stride) as usize, 32),
    )
    .unwrap();
    let leading = |tensor: &HostTensor| {
        HostTensor::new(
            [keys, tensor.shape[1]],
            tensor.data[..(keys * tensor.shape[1]) as usize].to_vec(),
        )
        .unwrap()
    };
    let values = value_heads(&leading(&v), kv_heads, stride, width).unwrap();
    let (k_store, v_store) = (upload(&kernels, &k), upload(&kernels, &v));
    for queries in [1u64, 3] {
        let q = HostTensor::new(
            [queries, heads * dim],
            hashed_values((queries * heads * dim) as usize, 33 + queries as usize),
        )
        .unwrap();
        let expected = magnetar_provider_cpu::attention_with_value_width(
            &q,
            &leading(&k),
            &values,
            heads,
            dim,
            width,
            Some(kv_heads),
            None,
            true,
            None,
        )
        .unwrap();
        let actual = kernels
            .attention_strided_values(
                &upload(&kernels, &q),
                &k_store,
                &v_store,
                heads,
                dim,
                Some(width),
                stride,
                Some(kv_heads),
                None,
                true,
                Some(keys),
                None,
            )
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
}

/// `cache-latent-attention-history`, `speed-up-decode-attention-on-codes`:
/// a decode step over a latent TurboQuant store read as both K and V (16
/// query heads over 576-value rows in groups of 64, the values the leading
/// 512) runs on its codes, and matches the CPU's attention over the CPU
/// store's values, as the path through dequantized scratch does: short and
/// longer histories, an exact head ending inside a chunk and one past
/// 1,024 rows, a sliding window starting inside the head, `tq4` and `tq3`.
#[test]
fn turboquant_latent_decode_on_codes_matches_the_cpu() {
    use magnetar_provider_api::{TurboQuantStoreState, value_heads};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (heads, width, latent, group) = (16u64, 576u64, 512u64, 64u64);
    for precision in [KvStorePrecision::Tq4, KvStorePrecision::Tq3] {
        for (keys, exact, window) in [
            (33u64, 0u64, None),
            (300, 0, None),
            (300, 100, None),
            (1100, 1024, None),
            (700, 600, Some(300u64)),
        ] {
            let label = format!("{} {keys} keys, head {exact}", precision.as_str());
            let capacity = keys + 7;
            let data = hashed_values((keys * width) as usize, 11 + keys as usize);
            let split = ((keys - 1) * width) as usize;
            let mut store = kernels
                .tq_zeros_with_exact_head(&[capacity, width], precision, group, exact)
                .unwrap();
            for (from, rows, offset) in [(0, keys - 1, 0), (split, 1, keys - 1)] {
                let tensor = HostTensor::new(
                    [rows, width],
                    data[from..from + (rows * width) as usize].to_vec(),
                )
                .unwrap();
                kernels
                    .kv_write(&mut store, &upload(&kernels, &tensor), offset)
                    .unwrap();
            }
            let mut cpu = TurboQuantStoreState::new(precision, group, width).with_exact_rows(exact);
            let mut values = cpu.write(&data[..split], 0).unwrap();
            values.extend(cpu.write(&data[split..], keys - 1).unwrap());
            let rounded = HostTensor::new([keys, width], values).unwrap();
            let rounded_values = value_heads(&rounded, 1, width, latent).unwrap();
            let q = HostTensor::new(
                [1, heads * width],
                attention_values((heads * width) as usize, 9),
            )
            .unwrap();
            let expected = magnetar_provider_cpu::attention_with_value_width(
                &q,
                &rounded,
                &rounded_values,
                heads,
                width,
                latent,
                Some(1),
                window,
                true,
                Some(0.1),
            )
            .unwrap();
            for on_codes in [true, false] {
                kernels.set_tq_latent_on_codes(on_codes);
                let actual = kernels
                    .attention_strided_values(
                        &upload(&kernels, &q),
                        &store,
                        &store,
                        heads,
                        width,
                        Some(latent),
                        width,
                        Some(1),
                        window,
                        true,
                        Some(keys),
                        Some(0.1),
                    )
                    .unwrap();
                let actual = download(&kernels, &actual);
                assert_eq!(actual.shape, expected.shape, "{label}");
                let difference = actual
                    .data
                    .iter()
                    .zip(&expected.data)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    difference <= TOLERANCE,
                    "{label}, on codes {on_codes}: {difference}"
                );
            }
            kernels.set_tq_latent_on_codes(true);
        }
    }
}

/// `cache-latent-attention-history`: `batched-matmul` matches the CPU's,
/// and attention over a latent history read as its own V
/// (`value_head_stride`) matches the CPU's attention over the extracted
/// values, for a decode step over a store and a prefill.
#[test]
fn batched_matmul_and_strided_values_match_the_cpu() {
    use magnetar_provider_api::{batched_matmul, value_heads};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (heads, nope, latent, rope) = (16u64, 128u64, 512u64, 64u64);
    for rows in [1u64, 5] {
        let a = HostTensor::new(
            [rows, heads * nope],
            attention_values((rows * heads * nope) as usize, 3),
        )
        .unwrap();
        let b = HostTensor::new(
            [heads * nope, latent],
            attention_values((heads * nope * latent) as usize, 4),
        )
        .unwrap();
        let actual = kernels
            .batched_matmul(&upload(&kernels, &a), &upload(&kernels, &b), heads, false)
            .unwrap();
        assert_close(
            &download(&kernels, &actual),
            &batched_matmul(&a, &b, heads, false).unwrap(),
        );
        // `transpose_b`: per-head `[n, k]` blocks, as the value rows of the
        // latent up-projection are stored.
        let latent_rows = HostTensor::new(
            [rows, heads * latent],
            attention_values((rows * heads * latent) as usize, 7),
        )
        .unwrap();
        let values = HostTensor::new(
            [heads * nope, latent],
            attention_values((heads * nope * latent) as usize, 8),
        )
        .unwrap();
        let actual = kernels
            .batched_matmul(
                &upload(&kernels, &latent_rows),
                &upload(&kernels, &values),
                heads,
                true,
            )
            .unwrap();
        assert_close(
            &download(&kernels, &actual),
            &batched_matmul(&latent_rows, &values, heads, true).unwrap(),
        );
    }
    let width = latent + rope;
    let (capacity, keys) = (40u64, 33u64);
    let history = HostTensor::new(
        [capacity, width],
        attention_values((capacity * width) as usize, 5),
    )
    .unwrap();
    let values = value_heads(&history, 1, width, latent).unwrap();
    let leading = |tensor: &HostTensor, rows: u64| {
        HostTensor::new(
            [rows, tensor.shape[1]],
            tensor.data[..(rows * tensor.shape[1]) as usize].to_vec(),
        )
        .unwrap()
    };
    for queries in [1u64, 4] {
        let q = HostTensor::new(
            [queries, heads * width],
            attention_values((queries * heads * width) as usize, 6),
        )
        .unwrap();
        let expected = magnetar_provider_cpu::attention_with_value_width(
            &q,
            &leading(&history, keys),
            &leading(&values, keys),
            heads,
            width,
            latent,
            Some(1),
            None,
            true,
            Some(0.1),
        )
        .unwrap();
        let store = upload(&kernels, &history);
        let actual = kernels
            .attention_strided_values(
                &upload(&kernels, &q),
                &store,
                &store,
                heads,
                width,
                Some(latent),
                width,
                Some(1),
                None,
                true,
                Some(keys),
                Some(0.1),
            )
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }

    // `turboquant-kv-history` on the latent history: a tq4 store of
    // 576-value rows in groups of 64, read as both K and V, against the
    // CPU's attention over the same rounded rows.
    use magnetar_provider_api::TurboQuantStoreState;
    let group = 64u64;
    // Hashed rows: no rotated coordinate on a codebook boundary.
    let latent_rows = hashed_values((keys * width) as usize, 11);
    let mut store = kernels
        .tq_zeros(&[capacity, width], KvStorePrecision::Tq4, group)
        .unwrap();
    kernels
        .kv_write(
            &mut store,
            &upload(
                &kernels,
                &HostTensor::new([keys, width], latent_rows.clone()).unwrap(),
            ),
            0,
        )
        .unwrap();
    let mut rounded = TurboQuantStoreState::new(KvStorePrecision::Tq4, group, width);
    let rounded = HostTensor::new([keys, width], rounded.write(&latent_rows, 0).unwrap()).unwrap();
    let rounded_values = value_heads(&rounded, 1, width, latent).unwrap();
    for queries in [1u64, 4] {
        let q = HostTensor::new(
            [queries, heads * width],
            attention_values((queries * heads * width) as usize, 9),
        )
        .unwrap();
        let expected = magnetar_provider_cpu::attention_with_value_width(
            &q,
            &rounded,
            &rounded_values,
            heads,
            width,
            latent,
            Some(1),
            None,
            true,
            Some(0.1),
        )
        .unwrap();
        let actual = kernels
            .attention_strided_values(
                &upload(&kernels, &q),
                &store,
                &store,
                heads,
                width,
                Some(latent),
                width,
                Some(1),
                None,
                true,
                Some(keys),
                Some(0.1),
            )
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
}

/// Pseudo-random values in [-0.5, 0.5) from splitmix64: no arithmetic
/// structure for a rotation to line up.
fn hashed_values(len: usize, seed: usize) -> Vec<f32> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ (seed as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        })
        .collect()
}

/// Deterministic pseudo-random values in [-0.5, 0.5).
fn attention_values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 7919 + seed * 104_729) % 2003) as f32) / 2003.0 - 0.5)
        .collect()
}

/// `attention_block_kernel` (one block per head and query) on Qwen2.5-like
/// shapes: a decode step over a long history, a causal prefill, a sliding
/// window over a GQA prefill, and a history too long for its shared memory,
/// which uses `attention_kernel` instead.
#[test]
fn block_attention_matches_reference_cpu_on_decode_prefill_and_long_histories() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // (seq_len, kv_seq_len, head_count, kv_head_count, head_dimension, window)
    let cases: [(u64, u64, u64, u64, u64, Option<u64>); 20] = [
        // 128-dimension heads (Qwen2.5-1.5B's 12 query / 2 KV heads): the
        // grouped decode Kernel's 32-key chunks, with and without a
        // window, and the Tensor Core prefill on its larger stages.
        (1, 300, 12, 2, 128, None),
        (1, 1000, 12, 2, 128, Some(300)),
        (130, 130, 12, 2, 128, None),
        (200, 1000, 12, 2, 128, Some(150)),
        (37, 37, 12, 2, 128, None),
        (1, 300, 14, 2, 64, None),
        // The grouped decode Kernel: one exact 64-key chunk, a long history
        // ending in a partial chunk, and one query head per KV head.
        (1, 64, 14, 2, 64, None),
        (1, 4100, 14, 2, 64, None),
        (1, 129, 2, 2, 64, Some(64)),
        (1, 1000, 14, 2, 64, Some(300)),
        (130, 130, 14, 2, 64, None),
        (200, 1000, 14, 2, 64, Some(150)),
        (16, 16, 2, 2, 64, None),
        (300, 300, 14, 2, 64, Some(100)),
        (40, 200, 4, 2, 16, None),
        (70, 70, 2, 1, 128, Some(9)),
        (37, 37, 14, 2, 64, None),
        (23, 23, 4, 2, 8, Some(5)),
        (1, 12_500, 2, 1, 4, None),
        // More chunks than the combine's shared memory holds weights for
        // (11,329 x 4 bytes > 44 KB): it recomputes each weight instead
        // (Codex review on astorise/Magnetar-provider-CUDA#29).
        (1, 1_450_000, 2, 1, 4, None),
    ];
    for (case, (seq_len, kv_seq_len, heads, kv_heads, dim, window)) in cases.into_iter().enumerate()
    {
        let q = HostTensor::new(
            [seq_len, heads * dim],
            attention_values((seq_len * heads * dim) as usize, 3 * case + 1),
        )
        .unwrap();
        let k = HostTensor::new(
            [kv_seq_len, kv_heads * dim],
            attention_values((kv_seq_len * kv_heads * dim) as usize, 3 * case + 2),
        )
        .unwrap();
        let v = HostTensor::new(
            [kv_seq_len, kv_heads * dim],
            attention_values((kv_seq_len * kv_heads * dim) as usize, 3 * case + 3),
        )
        .unwrap();
        let expected =
            magnetar_provider_cpu::attention(&q, &k, &v, heads, dim, Some(kv_heads), window, true)
                .unwrap();
        let actual_dev = kernels
            .attention(
                &upload(&kernels, &q),
                &upload(&kernels, &k),
                &upload(&kernels, &v),
                heads,
                dim,
                Some(kv_heads),
                window,
                true,
            )
            .unwrap();
        assert_close(&download(&kernels, &actual_dev), &expected);
    }
}

/// Large finite V values stay finite: weights are normalized before they
/// weight V (Codex review on astorise/Magnetar-provider-CUDA#13).
#[test]
fn block_attention_keeps_large_finite_values_finite() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let q = HostTensor::new([1, 2], vec![0.0; 2]).unwrap();
    let k = HostTensor::new([4, 2], vec![0.0; 8]).unwrap();
    let v = HostTensor::new([4, 2], vec![1e38; 8]).unwrap();
    let actual = download(
        &kernels,
        &kernels
            .attention(
                &upload(&kernels, &q),
                &upload(&kernels, &k),
                &upload(&kernels, &v),
                1,
                2,
                None,
                None,
                false,
            )
            .unwrap(),
    );
    for value in &actual.data {
        assert!(
            value.is_finite() && (value / 1e38 - 1.0).abs() < 1e-5,
            "{value}"
        );
    }
}

/// The same for the grouped decode Kernel (64-dimension heads sharing a KV
/// head): each chunk's output is a weighted mean of V rows.
#[test]
fn grouped_decode_attention_keeps_large_finite_values_finite() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let keys = 130u64;
    let q = HostTensor::new([1, 4 * 64], vec![0.0; 4 * 64]).unwrap();
    let k = HostTensor::new([keys, 64], vec![0.0; 64 * keys as usize]).unwrap();
    let v = HostTensor::new([keys, 64], vec![1e38; 64 * keys as usize]).unwrap();
    let actual = download(
        &kernels,
        &kernels
            .attention(
                &upload(&kernels, &q),
                &upload(&kernels, &k),
                &upload(&kernels, &v),
                4,
                64,
                Some(1),
                None,
                true,
            )
            .unwrap(),
    );
    for value in &actual.data {
        assert!(
            value.is_finite() && (value / 1e38 - 1.0).abs() < 1e-5,
            "{value}"
        );
    }
}

/// The same for a prefill (the tiled Kernel): each query's running
/// output is a weighted mean of V rows, never their weighted sum.
#[test]
fn tiled_prefill_attention_keeps_large_finite_values_finite() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let rows = 70u64;
    let q = HostTensor::new([rows, 8], vec![0.0; 8 * rows as usize]).unwrap();
    let k = HostTensor::new([rows, 8], vec![0.0; 8 * rows as usize]).unwrap();
    let v = HostTensor::new([rows, 8], vec![1e38; 8 * rows as usize]).unwrap();
    let actual = download(
        &kernels,
        &kernels
            .attention(
                &upload(&kernels, &q),
                &upload(&kernels, &k),
                &upload(&kernels, &v),
                2,
                4,
                None,
                None,
                true,
            )
            .unwrap(),
    );
    for value in &actual.data {
        assert!(
            value.is_finite() && (value / 1e38 - 1.0).abs() < 1e-5,
            "{value}"
        );
    }
}

// ---------------------------------------------------------------------------
// Native half-precision compute (`add-native-cuda-half-precision-compute`
// Phase 2)
// ---------------------------------------------------------------------------
//
// Rather than a fudge-factor tolerance against the f32 reference, the
// expected value is computed by faithfully modeling exactly what the real
// on-device kernel does: decode each already-half-precision-rounded input,
// perform the arithmetic in `f32`, then re-round the result to the same
// half-precision format -- using this crate's own `half_precision` module
// (the same functions `CudaKernels::upload_half`/`download_half`/the
// dispatched kernel use). This proves the actual GPU arithmetic instruction
// matches bit-for-bit, not merely "close enough" -- a genuinely strong
// correctness proof precisely because half-precision rounding is real,
// lossy, and would show up as a mismatch if the device kernel's bit
// manipulation diverged from this crate's Rust implementation in any way.

type Encoder = fn(f32) -> u16;
type Decoder = fn(u16) -> f32;

fn half_expected(a: &[f32], b: &[f32], dtype: CudaHalfDType, op: fn(f32, f32) -> f32) -> Vec<f32> {
    let (encode, decode): (Encoder, Decoder) = match dtype {
        CudaHalfDType::Float16 => (half_precision::f32_to_f16, half_precision::f16_to_f32),
        CudaHalfDType::BrainFloat16 => (half_precision::f32_to_bf16, half_precision::bf16_to_f32),
    };
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let x = decode(encode(x));
            let y = decode(encode(y));
            decode(encode(op(x, y)))
        })
        .collect()
}

#[test]
fn add_half_f16_matches_the_real_device_bit_manipulation_exactly() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a_data = vec![1.0, 2.5, 3.0, -4.25, 0.1, 100.0];
    let b_data = vec![6.0, 0.2, 4.0, 3.0, 0.2, -99.5];
    let a = HostTensor::new([2, 3], a_data.clone()).unwrap();
    let b = HostTensor::new([2, 3], b_data.clone()).unwrap();
    let expected = half_expected(&a_data, &b_data, CudaHalfDType::Float16, |x, y| x + y);
    let before = kernels.host_transfers();
    let a_dev = kernels.upload_half(&a, CudaHalfDType::Float16).unwrap();
    let b_dev = kernels.upload_half(&b, CudaHalfDType::Float16).unwrap();
    // Six values of two bytes each.
    assert_crossed(&kernels, before, [2, 24, 0, 0]);
    let actual_dev = kernels.add_half(&a_dev, &b_dev).unwrap();
    let before = kernels.host_transfers();
    let actual = kernels.download_half(&actual_dev).unwrap();
    assert_crossed(&kernels, before, [0, 0, 1, 12]);
    assert_eq!(actual.data, expected);
}

#[test]
fn mul_half_f16_matches_the_real_device_bit_manipulation_exactly() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a_data = vec![1.0, 2.5, 3.0, -4.25, 0.1, 100.0];
    let b_data = vec![6.0, 0.2, 4.0, 3.0, 0.2, -99.5];
    let a = HostTensor::new([2, 3], a_data.clone()).unwrap();
    let b = HostTensor::new([2, 3], b_data.clone()).unwrap();
    let expected = half_expected(&a_data, &b_data, CudaHalfDType::Float16, |x, y| x * y);
    let a_dev = kernels.upload_half(&a, CudaHalfDType::Float16).unwrap();
    let b_dev = kernels.upload_half(&b, CudaHalfDType::Float16).unwrap();
    let actual_dev = kernels.mul_half(&a_dev, &b_dev).unwrap();
    let actual = kernels.download_half(&actual_dev).unwrap();
    assert_eq!(actual.data, expected);
}

#[test]
fn add_half_bf16_matches_the_real_device_bit_manipulation_exactly() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a_data = vec![1.0, 2.5, 3.0, -4.25, 0.1, 100.0];
    let b_data = vec![6.0, 0.2, 4.0, 3.0, 0.2, -99.5];
    let a = HostTensor::new([2, 3], a_data.clone()).unwrap();
    let b = HostTensor::new([2, 3], b_data.clone()).unwrap();
    let expected = half_expected(&a_data, &b_data, CudaHalfDType::BrainFloat16, |x, y| x + y);
    let a_dev = kernels
        .upload_half(&a, CudaHalfDType::BrainFloat16)
        .unwrap();
    let b_dev = kernels
        .upload_half(&b, CudaHalfDType::BrainFloat16)
        .unwrap();
    let actual_dev = kernels.add_half(&a_dev, &b_dev).unwrap();
    let actual = kernels.download_half(&actual_dev).unwrap();
    assert_eq!(actual.data, expected);
}

#[test]
fn mul_half_bf16_matches_the_real_device_bit_manipulation_exactly() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a_data = vec![1.0, 2.5, 3.0, -4.25, 0.1, 100.0];
    let b_data = vec![6.0, 0.2, 4.0, 3.0, 0.2, -99.5];
    let a = HostTensor::new([2, 3], a_data.clone()).unwrap();
    let b = HostTensor::new([2, 3], b_data.clone()).unwrap();
    let expected = half_expected(&a_data, &b_data, CudaHalfDType::BrainFloat16, |x, y| x * y);
    let a_dev = kernels
        .upload_half(&a, CudaHalfDType::BrainFloat16)
        .unwrap();
    let b_dev = kernels
        .upload_half(&b, CudaHalfDType::BrainFloat16)
        .unwrap();
    let actual_dev = kernels.mul_half(&a_dev, &b_dev).unwrap();
    let actual = kernels.download_half(&actual_dev).unwrap();
    assert_eq!(actual.data, expected);
}

#[test]
fn add_half_rejects_shape_mismatch() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2], [1.0, 2.0]).unwrap();
    let b = HostTensor::new([3], [1.0, 2.0, 3.0]).unwrap();
    let a_dev = kernels.upload_half(&a, CudaHalfDType::Float16).unwrap();
    let b_dev = kernels.upload_half(&b, CudaHalfDType::Float16).unwrap();
    assert!(kernels.add_half(&a_dev, &b_dev).is_err());
}

#[test]
fn add_half_rejects_dtype_mismatch() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let a = HostTensor::new([2], [1.0, 2.0]).unwrap();
    let b = HostTensor::new([2], [1.0, 2.0]).unwrap();
    let a_dev = kernels.upload_half(&a, CudaHalfDType::Float16).unwrap();
    let b_dev = kernels
        .upload_half(&b, CudaHalfDType::BrainFloat16)
        .unwrap();
    assert!(kernels.add_half(&a_dev, &b_dev).is_err());
}

/// `fix-rope-rotation-pairing`: the half-split pairing (Hugging Face
/// `rotate_half`) on real hardware matches `providers/cpu`, multi-head and
/// partial RoPE included.
#[test]
fn rope_half_split_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 3 rows, head_count = 2, head_width = 6, dimension = 4 (partial).
    let data: Vec<f32> = (0..36).map(|i| i as f32 * 0.07 - 1.2).collect();
    let input = HostTensor::new([3, 12], data).unwrap();
    for (dimension, offset) in [(4, 5), (6, 0)] {
        let expected = magnetar_provider_cpu::rope_with_pairing(
            &input,
            10000.0,
            1.0,
            dimension,
            offset,
            2,
            magnetar_provider_cpu::RopePairing::HalfSplit,
        )
        .unwrap();
        let actual_dev = kernels
            .rope_with_pairing(
                &upload(&kernels, &input),
                10000.0,
                1.0,
                dimension,
                offset,
                2,
                crate::kernels::CudaRopePairing::HalfSplit,
            )
            .unwrap();
        assert_close(&download(&kernels, &actual_dev), &expected);
    }
}

/// Banded per-frequency scaling matches the CPU Provider, across the
/// kept, smoothed and divided frequency bands, interleaved and half-split.
#[test]
fn rope_banded_frequency_scaling_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let scaling = magnetar_core::operator::RopeBandedFrequencyScaling {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_context_length: 64,
    };
    // 2 rows, head_count = 2, head_width = 16: pairs span all three bands.
    let data: Vec<f32> = (0..64).map(|i| i as f32 * 0.031 - 1.0).collect();
    let input = HostTensor::new([2, 32], data).unwrap();
    for (pairing, cuda_pairing) in [
        (
            magnetar_provider_cpu::RopePairing::HalfSplit,
            crate::kernels::CudaRopePairing::HalfSplit,
        ),
        (
            magnetar_provider_cpu::RopePairing::Interleaved,
            crate::kernels::CudaRopePairing::Interleaved,
        ),
    ] {
        let expected = magnetar_provider_cpu::rope_with_frequency_scaling(
            &input,
            500_000.0,
            1.0,
            16,
            37,
            2,
            pairing,
            Some(&scaling),
        )
        .unwrap();
        let unscaled =
            magnetar_provider_cpu::rope_with_pairing(&input, 500_000.0, 1.0, 16, 37, 2, pairing)
                .unwrap();
        assert_ne!(
            expected.data, unscaled.data,
            "the scaling changes the rotation"
        );
        let actual_dev = kernels
            .rope_with_frequency_scaling(
                &upload(&kernels, &input),
                500_000.0,
                1.0,
                16,
                37,
                2,
                cuda_pairing,
                Some(&scaling),
            )
            .unwrap();
        assert_close(&download(&kernels, &actual_dev), &expected);
    }
}

/// Exactly bfloat16 values (`execute-native-half-precision`): f32 values
/// whose low 16 bits are zero.
fn bf16_exact_values(len: usize, seed: u32) -> Vec<f32> {
    (0..len as u32)
        .map(|index| {
            let value = ((index.wrapping_mul(2_654_435_761).wrapping_add(seed)) % 2001) as f32
                / 997.0
                - 1.0;
            f32::from_bits(value.to_bits() & 0xFFFF_0000)
        })
        .collect()
}

fn bf16_weight_values(rows: u64, cols: u64, seed: u32) -> Vec<f32> {
    bf16_exact_values((rows * cols) as usize, seed)
}

/// A `[rows, cols]` weight of F16 values, both signs, that are not all
/// bfloat16 values. By column: subnormals only (a conversion that flushed
/// them would zero the column's sum), the edges of the format (the largest
/// finite value, -0.0, the smallest and largest subnormals, the smallest
/// normal), and otherwise normal values of mixed magnitudes, whose sums
/// depend on the order of the additions.
fn f16_weight_values(rows: u64, cols: u64, seed: u32) -> Vec<f32> {
    const EDGES: [u16; 8] = [
        0x7BFF, 0xFBFF, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x0000,
    ];
    (0..rows * cols)
        .map(|index| {
            let hash = (index as u32)
                .wrapping_add(seed)
                .wrapping_mul(2_654_435_761);
            let hash = hash ^ (hash >> 15);
            let sign = (hash & 0x8000) as u16;
            let mantissa = ((hash >> 16) & 0x3FF) as u16;
            let bits = match (index % cols) % 5 {
                1 => sign | mantissa,
                2 => EDGES[(hash % 8) as usize],
                _ => sign | (((10 + (hash >> 26) % 8) as u16) << 10) | mantissa,
            };
            half_precision::f16_to_f32(bits)
        })
        .collect()
}

fn bits(tensor: &HostTensor) -> Vec<u32> {
    tensor.data.iter().map(|value| value.to_bits()).collect()
}

/// A compact weight gives bit-identical matmul, fused matmul and embedding
/// results to the same weight stored as f32, on the split-K, transposed
/// and row-tail paths; non-exact or small weights stay f32.
#[test]
fn compact_bf16_weights_give_bit_identical_results() {
    check_compact_weights(bf16_weight_values, false);
}

/// The same for a weight stored as F16 bits.
#[test]
fn compact_f16_weights_give_bit_identical_results() {
    check_compact_weights(f16_weight_values, true);
}

fn check_compact_weights(values: fn(u64, u64, u32) -> Vec<f32>, f16: bool) {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // [k, n] = [96, 1000]: n is not a multiple of the 32-column tiles.
    let (m, k, n) = (3u64, 96u64, 1000u64);
    let weight = HostTensor::new([k, n], values(k, n, 7)).unwrap();
    let compact = kernels.upload_weight(&weight).unwrap();
    assert!(compact.is_compact());
    assert_eq!(compact.is_f16(), f16);
    assert_eq!(compact.len() as u64, k * n);
    assert_eq!(compact.held_bytes(), 2 * k * n + 4);
    let full = upload(&kernels, &weight);
    assert_eq!(bits(&download(&kernels, &compact)), bits(&weight));
    let copy = kernels.clone_buffer(&compact).unwrap();
    assert_eq!(bits(&download(&kernels, &copy)), bits(&weight));
    // The control stores every dense weight as f32.
    kernels.set_compact_weights(false);
    assert!(!kernels.upload_weight(&weight).unwrap().is_compact());
    kernels.set_compact_weights(true);

    let a_host = HostTensor::new(
        [m, k],
        (0..m * k)
            .map(|index| (index as f32 * 0.37).sin())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let a = upload(&kernels, &a_host);
    let bias = upload(
        &kernels,
        &HostTensor::new(
            [n],
            (0..n).map(|index| index as f32 * 1e-3).collect::<Vec<_>>(),
        )
        .unwrap(),
    );
    let residual = upload(
        &kernels,
        &HostTensor::new([m, n], vec![0.5; (m * n) as usize]).unwrap(),
    );
    let same = |left: &CudaDeviceBuffer, right: &CudaDeviceBuffer| {
        assert_eq!(
            bits(&download(&kernels, left)),
            bits(&download(&kernels, right))
        );
    };
    same(
        &kernels.matmul(&a, &compact, false, false).unwrap(),
        &kernels.matmul(&a, &full, false, false).unwrap(),
    );
    same(
        &kernels
            .matmul_bias(&a, &compact, &bias, false, false)
            .unwrap(),
        &kernels.matmul_bias(&a, &full, &bias, false, false).unwrap(),
    );
    same(
        &kernels
            .matmul_residual(&a, &compact, &residual, false, false)
            .unwrap(),
        &kernels
            .matmul_residual(&a, &full, &residual, false, false)
            .unwrap(),
    );
    // Transposed `b` takes the one-thread-per-output Kernel.
    let transposed = HostTensor::new([n, k], values(n, k, 11)).unwrap();
    let compact_t = kernels.upload_weight(&transposed).unwrap();
    let full_t = upload(&kernels, &transposed);
    same(
        &kernels.matmul(&a, &compact_t, false, true).unwrap(),
        &kernels.matmul(&a, &full_t, false, true).unwrap(),
    );
    // A decode step's one row, transposed, and the mixer's projections of
    // one row and of a prompt.
    for rows in [1u64, 64] {
        let x = upload(
            &kernels,
            &HostTensor::new(
                [rows, k],
                (0..rows * k)
                    .map(|index| (index as f32 * 0.11).cos())
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        if rows == 1 {
            same(
                &kernels.matmul(&x, &compact_t, false, true).unwrap(),
                &kernels.matmul(&x, &full_t, false, true).unwrap(),
            );
        }
        // A bfloat16 weight's long projection takes other Tensor Core
        // products than an f32 one: not the same bits.
        if f16 || rows == 1 {
            same(
                &kernels.project(&x, &compact_t).unwrap(),
                &kernels.project(&x, &full_t).unwrap(),
            );
        }
    }
    // An embedding table: rows of `n` values.
    let ids = upload(
        &kernels,
        &HostTensor::new([3], vec![0.0, 95.0, 41.0]).unwrap(),
    );
    same(
        &kernels.embedding_lookup(&compact, &ids).unwrap(),
        &kernels.embedding_lookup(&full, &ids).unwrap(),
    );
    // A compact buffer is never an f32 operand.
    assert!(kernels.matmul(&compact, &full_t, false, false).is_err());
    assert!(kernels.add(&full, &compact).is_err());
    assert!(kernels.silu(&compact).is_err());
    let expanded = kernels.expand(&compact).unwrap();
    assert!(!expanded.is_compact());
    assert_eq!(bits(&download(&kernels, &expanded)), bits(&weight));

    // Values with low bits set, or a small tensor, stay f32.
    let mut inexact = weight.clone();
    inexact.data[17] = 0.1;
    assert!(!kernels.upload_weight(&inexact).unwrap().is_compact());
    // So does a weight with a value only bfloat16 holds (2^20) beside one
    // only F16 holds.
    let mut mixed = weight.clone();
    mixed.data[17] = 2f32.powi(20);
    mixed.data[18] = 1.0 + 2f32.powi(-10);
    assert!(!kernels.upload_weight(&mixed).unwrap().is_compact());
    let small = HostTensor::new([4, 4], values(4, 4, 3)).unwrap();
    assert!(!kernels.upload_weight(&small).unwrap().is_compact());
}

/// A lookup of every row of a table holding every finite F16 value returns
/// each one bit for bit: the Device's conversion is exact, subnormals and
/// -0.0 included.
#[test]
fn an_f16_table_gives_back_every_finite_f16_value() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (vocab, dim) = (2048u64, 32u64);
    let values: Vec<f32> = (0..=u16::MAX)
        .map(half_precision::f16_to_f32)
        .map(|value| if value.is_finite() { value } else { 1.0 })
        .collect();
    let table = HostTensor::new([vocab, dim], values).unwrap();
    let compact = kernels.upload_weight(&table).unwrap();
    assert!(compact.is_f16());
    let ids = upload(
        &kernels,
        &HostTensor::new([vocab], (0..vocab).map(|id| id as f32).collect::<Vec<_>>()).unwrap(),
    );
    let rows = kernels.embedding_lookup(&compact, &ids).unwrap();
    assert_eq!(bits(&download(&kernels, &rows)), bits(&table));
}

/// Device time of a Qwen2.5-0.5B layer's long-context work: each prefill
/// matmul shape and the attention, at 512 and 4096 rows, plus a decode
/// step's attention over that many keys. Not a conformance check: run it
/// with `--ignored --nocapture` on a GPU.
#[test]
#[ignore = "GPU timing diagnostic"]
fn long_context_kernel_times() {
    // Minutes of Device work in a debug build, which runs ignored tests too.
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time = |repeats: usize, run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / repeats as f32
    };
    let filled = |rows: u64, cols: u64, seed: u32| {
        upload(
            &kernels,
            &HostTensor::new(
                [rows, cols],
                bf16_exact_values((rows * cols) as usize, seed),
            )
            .unwrap(),
        )
    };
    for rows in [512u64, 4096] {
        let repeats = if rows > 1024 { 2 } else { 5 };
        for (k, n) in [
            (896u64, 896u64),
            (896, 128),
            (896, 4864),
            (4864, 896),
            (896, 151_936),
        ] {
            let a = filled(rows, k, 3);
            let weight = HostTensor::new([k, n], bf16_exact_values((k * n) as usize, 13)).unwrap();
            let b = kernels.upload_weight(&weight).unwrap();
            let ms = time(repeats, &|| {
                kernels.matmul(&a, &b, false, false).unwrap();
            });
            let tflops = 2.0 * (rows * k * n) as f32 / ms / 1e9;
            eprintln!(
                "prefill matmul [{rows}, {k}] x [{k}, {n}]: {ms:.2} ms ({tflops:.2} TFLOP/s)"
            );
        }
        let q = filled(rows, 896, 5);
        let kv_k = filled(rows, 128, 7);
        let kv_v = filled(rows, 128, 9);
        let ms = time(repeats, &|| {
            kernels
                .attention(&q, &kv_k, &kv_v, 14, 64, Some(2), None, true)
                .unwrap();
        });
        eprintln!("prefill attention, {rows} rows, 14 heads / 2 KV heads: {ms:.2} ms");
        let q1 = filled(1, 896, 11);
        let ms = time(20, &|| {
            kernels
                .attention(&q1, &kv_k, &kv_v, 14, 64, Some(2), None, false)
                .unwrap();
        });
        eprintln!("decode attention over {rows} keys: {:.1} us", ms * 1e3);
    }
}

/// `launch-shared-rows-together`: a row of each of several sessions, all in one
/// launch, has the bits of that row's own rotation, cache write and attention,
/// for every decode Kernel, stores of different capacities and positions from
/// the first row to the last. What the stores hold past each session is NaN.
#[test]
fn rows_of_several_sessions_have_the_bits_of_their_own_launches() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let filled = |rows: u64, cols: u64, seed: u32| {
        HostTensor::new(
            [rows, cols],
            bf16_exact_values((rows * cols) as usize, seed),
        )
        .unwrap()
    };
    let row_of = |tensor: &HostTensor, row: usize| {
        let cols = tensor.shape[1] as usize;
        let values = tensor.data[row * cols..(row + 1) * cols].to_vec();
        upload(
            &kernels,
            &HostTensor::new([1, cols as u64], values).unwrap(),
        )
    };
    let bits = |buffer: &CudaDeviceBuffer| -> Vec<u32> {
        let values = kernels.download(buffer).unwrap();
        values.data.iter().map(|value| value.to_bits()).collect()
    };
    // (heads, kv heads, head width): each grouped Kernel, then one block for
    // each query head.
    for (heads, kv_heads, dim) in [
        (4_u64, 1_u64, 64_u64),
        (14, 2, 64),
        (4, 4, 128),
        (16, 2, 128),
        (16, 1, 64),
        (6, 2, 48),
    ] {
        for (rows, window) in [(1_usize, None), (3, Some(70)), (16, None)] {
            let what = format!("{rows} rows, {heads}/{kv_heads} heads of {dim}, {window:?}");
            let width = kv_heads * dim;
            let config = AttentionByRow {
                rows: rows as u64,
                head_count: heads,
                kv_head_count: kv_heads,
                head_dimension: dim,
                window_size: window,
                scale: None,
            };
            let held: Vec<u64> = (0..rows)
                .map(|row| [130, 0, 63, 64, 499, 1, 31][row % 7])
                .collect();
            let [q, k, v] = [(heads * dim, 11), (width, 12), (width, 13)]
                .map(|(cols, seed)| filled(rows as u64, cols, seed));
            let stores = || -> Vec<CudaDeviceBuffer> {
                let pairs = held.iter().enumerate().flat_map(|(row, &held)| {
                    let capacity = held + 1 + 90 * (row as u64 % 3);
                    [20, 21].map(|seed| {
                        let mut store = filled(capacity, width, seed + 2 * row as u32);
                        store.data[(held * width) as usize..].fill(f32::NAN);
                        upload(&kernels, &store)
                    })
                });
                pairs.collect()
            };
            let [on_device_q, on_device_k, on_device_v] =
                [&q, &k, &v].map(|tensor| upload(&kernels, tensor));
            let mut together = stores();
            let attended = kernels
                .attention_by_row(
                    &config,
                    [&on_device_q, &on_device_k, &on_device_v],
                    &held,
                    &mut together,
                )
                .unwrap();
            let attended = bits(&attended);
            assert_eq!(attended.len() as u64, rows as u64 * heads * dim);
            let mut alone = stores();
            for (row, stores) in alone.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                for (store, new) in stores.iter_mut().zip([&k, &v]) {
                    kernels
                        .kv_write(store, &row_of(new, row), held[row])
                        .unwrap();
                }
                let own = kernels
                    .attention_bounded(
                        &row_of(&q, row),
                        &stores[0],
                        &stores[1],
                        heads,
                        dim,
                        Some(kv_heads),
                        window,
                        true,
                        Some(held[row] + 1),
                    )
                    .unwrap();
                let values = (heads * dim) as usize;
                assert!(
                    attended[row * values..(row + 1) * values] == bits(&own),
                    "{what}: row {row}"
                );
            }
            for (index, (together, alone)) in together.iter().zip(&alone).enumerate() {
                assert!(bits(together) == bits(alone), "{what}: store {index}");
            }
        }
    }
}

/// `launch-shared-rows-together`: rows rotated at positions of their own have
/// the bits of a rotation of each, past the rows of one launch too, whether the
/// rotation covers the heads or leaves columns as they are.
#[test]
fn rows_rotated_together_have_the_bits_of_their_own_rotation() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let yarn = RopeYarnFrequencyScaling {
        factor: 4.0,
        original_context_length: 2048,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: 1.1,
        truncate: true,
    };
    for rows in [1_u64, 5, 16, 17, 35] {
        for (dimension, yarn) in [(64, None), (32, None), (64, Some(&yarn))] {
            let rope = CudaRope {
                base: 1e6,
                scale: 1.0,
                dimension,
                head_count: 3,
                pairing: CudaRopePairing::HalfSplit,
                frequency_scaling: None,
                yarn,
                rotated_pairs: None,
            };
            let values = bf16_exact_values((rows * 192) as usize, 31);
            let input = HostTensor::new([rows, 192], values).unwrap();
            let positions: Vec<u64> = (0..rows).map(|row| row * row * 101 % 4099).collect();
            let together = kernels
                .rope_by_row(&upload(&kernels, &input), &positions, &rope)
                .unwrap();
            let together = kernels.download(&together).unwrap();
            for (row, &position) in positions.iter().enumerate() {
                let at = row * 192..(row + 1) * 192;
                let own = HostTensor::new([1, 192], input.data[at.clone()].to_vec()).unwrap();
                let own = kernels
                    .rope_scaled(
                        &upload(&kernels, &own),
                        rope.base,
                        rope.scale,
                        rope.dimension,
                        position,
                        rope.head_count,
                        rope.pairing,
                        None,
                        rope.yarn,
                        None,
                    )
                    .unwrap();
                let own = kernels.download(&own).unwrap();
                let [together, own] = [&together.data[at], &own.data]
                    .map(|row| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
                assert!(together == own, "row {row} of {rows}, {dimension} columns");
            }
        }
    }
}

/// Device time of each operator of a Qwen2.5-0.5B layer in a prompt of 16 to
/// 2,048 rows over bfloat16 weights, and their sum over the 24 layers. Not a
/// conformance check: run it with `--ignored --nocapture` on a GPU, as the
/// `Kernel timings` workflow does.
#[test]
#[ignore = "GPU timing diagnostic"]
fn prompt_pass_times() {
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time = |run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..20 {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / 20.0
    };
    let values = |rows: u64, cols: u64, seed: u32| {
        let values = bf16_exact_values((rows * cols) as usize, seed);
        HostTensor::new([rows, cols], values).unwrap()
    };
    let filled = |rows, cols, seed| upload(&kernels, &values(rows, cols, seed));
    let weight = |k, n, seed| kernels.upload_weight(&values(k, n, seed)).unwrap();
    let vector = |n: u64, seed| {
        upload(
            &kernels,
            &HostTensor::new([n], bf16_exact_values(n as usize, seed)).unwrap(),
        )
    };
    let (wide, narrow) = (weight(896, 896, 13), weight(896, 128, 14));
    let (gate, up, down) = (
        weight(896, 4864, 15),
        weight(896, 4864, 16),
        weight(4864, 896, 17),
    );
    let (norm, bias_wide, bias_narrow) = (vector(896, 18), vector(896, 19), vector(128, 20));
    for rows in [16u64, 32, 63, 64, 128, 256, 512, 2048] {
        let (x, kv) = (filled(rows, 896, 3), filled(rows, 128, 4));
        let hidden = filled(rows, 4864, 5);
        let capacity = rows.next_power_of_two().max(256);
        let keys = filled(capacity, 128, 7);
        let mut parts: Vec<(&str, f32)> = Vec::new();
        parts.push((
            "q",
            time(&|| {
                drop(
                    kernels
                        .matmul_bias(&x, &wide, &bias_wide, false, false)
                        .unwrap(),
                )
            }),
        ));
        parts.push((
            "k+v",
            2.0 * time(&|| {
                drop(
                    kernels
                        .matmul_bias(&x, &narrow, &bias_narrow, false, false)
                        .unwrap(),
                )
            }),
        ));
        parts.push((
            "rope",
            time(&|| {
                drop(kernels.rope(&x, 1e6, 1.0, 64, 0, 14).unwrap());
                drop(kernels.rope(&kv, 1e6, 1.0, 64, 0, 2).unwrap());
            }),
        ));
        let store = std::cell::RefCell::new(filled(capacity, 128, 8));
        parts.push((
            "kv-write",
            2.0 * time(&|| kernels.kv_write(&mut store.borrow_mut(), &kv, 0).unwrap()),
        ));
        let store = store.into_inner();
        parts.push((
            "attention",
            time(&|| {
                drop(
                    kernels
                        .attention_bounded(
                            &x,
                            &keys,
                            &store,
                            14,
                            64,
                            Some(2),
                            None,
                            true,
                            Some(rows),
                        )
                        .unwrap(),
                )
            }),
        ));
        parts.push((
            "o",
            time(&|| {
                drop(
                    kernels
                        .matmul_residual(&x, &wide, &x, false, false)
                        .unwrap(),
                )
            }),
        ));
        parts.push((
            "gate+up",
            time(&|| drop(kernels.gated_matmul(&x, &gate, &up, false, false).unwrap())),
        ));
        parts.push((
            "down",
            time(&|| {
                drop(
                    kernels
                        .matmul_residual(&hidden, &down, &x, false, false)
                        .unwrap(),
                )
            }),
        ));
        parts.push((
            "norms",
            2.0 * time(&|| drop(kernels.rmsnorm(&x, &norm, 1e-6).unwrap())),
        ));
        let layer: f32 = parts.iter().map(|(_, ms)| ms).sum();
        let shown: Vec<String> = parts
            .iter()
            .map(|(name, ms)| format!("{name} {:.0}", ms * 1e3))
            .collect();
        eprintln!(
            "prompt pass of {rows} rows, us a layer: {}; 24 layers {:.2} ms",
            shown.join(", "),
            24.0 * layer
        );
    }
}

/// Device time of one decode step's attention -- a query row over a
/// history of each length -- in f32, bfloat16 and `q8_0` stores and in
/// `tq4` and `tq3` stores with every row on codes and with an exact head of 1,024
/// rows (`keep-turboquant-kv-head-exact`), for Qwen2.5-0.5B's heads (14
/// query, 2 KV, 64 wide), Llama 3.2 1B's (32, 8, 64) and Mistral 7B's (32,
/// 8, 128), with the bandwidth each reaches on the bytes it must read. Not a
/// conformance check: run it with `--ignored --nocapture` on a GPU, as
/// `tests_conformance::decode_attention_times` (the bare name also starts
/// `latent_decode_attention_times`, on the same GPU at the same time).
#[test]
#[ignore = "GPU timing diagnostic"]
fn decode_attention_times() {
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time_us = |repeats: usize, run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() * 1e3 / repeats as f32
    };
    // Local memory per thread means an array left the registers.
    for name in [
        "attention_split_gqa64_4_kernel",
        "attention_split_gqa64_8_kernel",
        "attention_split_gqa128_4_kernel",
        "attention_split_gqa128_8_kernel",
        "attention_split_gqa64_8_bf16_kernel",
        "attention_split_gqa128_4_bf16_kernel",
        "attention_split_gqa64_8_q8_kernel",
        "attention_split_gqa128_4_q8_kernel",
        "attention_combine_kernel",
        "tq_attention_split_grouped_kernel",
        "tq_attention_split_staged_kernel",
        "tq_attention_split_kernel",
        "tq_rotate_back_kernel",
    ] {
        let [registers, local, shared] = kernels.kernel_resources(name).unwrap();
        eprintln!(
            "{name}: {registers} registers, {local} bytes of local memory per thread, \
             {shared} bytes of static shared memory"
        );
    }
    for (label, heads, kv_heads, dim) in [
        ("Qwen2.5-0.5B", 14u64, 2u64, 64u64),
        ("Llama 3.2 1B", 32, 8, 64),
        ("Mistral 7B", 32, 8, 128),
    ] {
        let width = kv_heads * dim;
        let q = upload(
            &kernels,
            &HostTensor::new([1, heads * dim], hashed_values((heads * dim) as usize, 11)).unwrap(),
        );
        for keys in [512u64, 1024, 4096, 16384, 32768] {
            let rows = |seed| {
                HostTensor::new([keys, width], hashed_values((keys * width) as usize, seed))
                    .unwrap()
            };
            let (k_rows, v_rows) = (rows(7), rows(9));
            let attend = |k: &CudaDeviceBuffer, v: &CudaDeviceBuffer| {
                time_us(50, &|| {
                    kernels
                        .attention_valued(
                            &q,
                            k,
                            v,
                            heads,
                            dim,
                            None,
                            Some(kv_heads),
                            None,
                            true,
                            Some(keys),
                            None,
                        )
                        .unwrap();
                })
            };
            let f32_us = attend(&upload(&kernels, &k_rows), &upload(&kernels, &v_rows));
            let tq = |precision: KvStorePrecision, exact: u64| {
                let store = |tensor: &HostTensor| {
                    let mut store = kernels
                        .tq_zeros_with_exact_head(&[keys, width], precision, dim, exact)
                        .unwrap();
                    kernels
                        .kv_write(&mut store, &upload(&kernels, tensor), 0)
                        .unwrap();
                    store
                };
                attend(&store(&k_rows), &store(&v_rows))
            };
            // The bytes read: K and V rows in f32; codes and a norm per
            // head row in TurboQuant, with the head's rows in f32.
            let f32_bytes = (2 * keys * width * 4) as f32;
            let tq_bytes = |bits: u64, exact: u64| {
                let exact = exact.min(keys);
                let codes = (keys - exact) * kv_heads * (dim * bits / 8 + 4);
                (2 * (codes + exact * width * 4)) as f32
            };
            let mut line = format!(
                "decode attention, {label}, {keys} keys: f32 {f32_us:.1} us ({:.0} GB/s)",
                f32_bytes / f32_us / 1e3
            );
            // `q8_0` takes 34 bytes per 32 values.
            for (precision, value_bytes) in [
                (KvStorePrecision::Bf16, 2.0_f32),
                (KvStorePrecision::Q8_0, 34.0 / 32.0),
            ] {
                let store = |rows| store_of(&kernels, rows, keys, precision, dim);
                let us = attend(&store(&k_rows), &store(&v_rows));
                line.push_str(&format!(
                    ", {} {us:.1} us ({:.0} GB/s)",
                    precision.as_str(),
                    f32_bytes / 4.0 * value_bytes / us / 1e3
                ));
            }
            // Every schedule of the code Kernels on codes alone
            // (`speed-up-decode-attention-on-codes`), and the default one
            // with an exact head.
            for (precision, bits) in [(KvStorePrecision::Tq4, 4), (KvStorePrecision::Tq3, 3)] {
                for (schedule, exact, name) in [
                    (TqDecodeSchedule::Unstaged, 0u64, "unstaged"),
                    (
                        TqDecodeSchedule::ChunkPerBlock,
                        0,
                        "staged, a chunk per block",
                    ),
                    (TqDecodeSchedule::Split, 0, "staged and split"),
                    (
                        TqDecodeSchedule::Unstaged,
                        1024,
                        "unstaged, a 1,024-row head",
                    ),
                ] {
                    kernels.set_tq_decode_schedule(schedule);
                    let us = tq(precision, exact);
                    line.push_str(&format!(
                        ", {} {name} {us:.1} us ({:.0} GB/s)",
                        precision.as_str(),
                        tq_bytes(bits, exact) / us / 1e3
                    ));
                }
            }
            kernels.set_tq_decode_schedule(TqDecodeSchedule::Unstaged);
            eprintln!("{line}");
        }
    }
}

/// Device time of DeepSeek-V2-Lite's absorbed decode attention
/// (`cache-latent-attention-history`): 16 query heads over one latent
/// history of 576-value rows (512 latent values and 64 rope ones), the
/// values each row's leading 512, scale 0.1; in an f32 store and in `tq4`
/// stores (groups of 64): through dequantized scratch, on the codes, and on
/// the codes with a 1,024-row exact head, over
/// 1,024 to 32,768 keys. Not a conformance check: run it with `--ignored
/// --nocapture` on a GPU.
#[test]
#[ignore = "GPU timing diagnostic"]
fn latent_decode_attention_times() {
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time_us = |repeats: usize, run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() * 1e3 / repeats as f32
    };
    for name in [
        "latent_attention_split_kernel",
        "tq_latent_attention_split_kernel",
    ] {
        let [registers, local, shared] = kernels.kernel_resources(name).unwrap();
        eprintln!(
            "{name}: {registers} registers, {local} bytes of local memory per thread, \
             {shared} bytes of static shared memory"
        );
    }
    let (heads, width, latent, group) = (16u64, 576u64, 512u64, 64u64);
    let q = upload(
        &kernels,
        &HostTensor::new(
            [1, heads * width],
            hashed_values((heads * width) as usize, 11),
        )
        .unwrap(),
    );
    for keys in [1024u64, 4096, 16384, 32768] {
        let rows =
            HostTensor::new([keys, width], hashed_values((keys * width) as usize, 7)).unwrap();
        let attend = |store: &CudaDeviceBuffer| {
            time_us(20, &|| {
                kernels
                    .attention_strided_values(
                        &q,
                        store,
                        store,
                        heads,
                        width,
                        Some(latent),
                        width,
                        Some(1),
                        None,
                        true,
                        Some(keys),
                        Some(0.1),
                    )
                    .unwrap();
            })
        };
        let f32_us = attend(&upload(&kernels, &rows));
        let tq = |exact: u64, on_codes: bool| {
            let mut store = kernels
                .tq_zeros_with_exact_head(&[keys, width], KvStorePrecision::Tq4, group, exact)
                .unwrap();
            kernels
                .kv_write(&mut store, &upload(&kernels, &rows), 0)
                .unwrap();
            kernels.set_tq_latent_on_codes(on_codes);
            let us = attend(&store);
            kernels.set_tq_latent_on_codes(true);
            us
        };
        let (scratch_us, codes_us, head_us) = (tq(0, false), tq(0, true), tq(1024, true));
        let f32_bytes = (keys * width * 4) as f32;
        let tq_bytes = (keys * (width / group) * (group / 2 + 4)) as f32;
        eprintln!(
            "latent decode attention, DeepSeek-V2-Lite, {keys} keys: f32 {f32_us:.1} us \
             ({:.0} GB/s), tq4 through dequantized scratch {scratch_us:.1} us, tq4 on codes \
             {codes_us:.1} us ({:.0} GB/s), tq4 on codes with a 1,024-row head {head_us:.1} us",
            f32_bytes / f32_us / 1e3,
            tq_bytes / codes_us / 1e3,
        );
    }
}

/// Diagnostic, not a gate: the Device time of one decode-step matmul of
/// each Qwen2.5-0.5B projection shape, f32 and compact, and the bandwidth
/// it reaches. 200 back-to-back launches are timed, so a shape whose
/// Kernel is shorter than its host launch cost reads as that cost. Run
/// with `--ignored --nocapture` on a GPU.
#[test]
#[ignore = "GPU timing diagnostic"]
fn decode_matmul_bandwidth() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let repeats = 200;
    for (k, n) in [
        (896u64, 896u64),
        (896, 128),
        (896, 4864),
        (4864, 896),
        (896, 151_936),
    ] {
        let weight = HostTensor::new([k, n], bf16_exact_values((k * n) as usize, 13)).unwrap();
        let a = upload(
            &kernels,
            &HostTensor::new([1, k], vec![0.25; k as usize]).unwrap(),
        );
        let full = upload(&kernels, &weight);
        let compact = kernels.upload_weight(&weight).unwrap();
        let time = |b: &CudaDeviceBuffer| -> f32 {
            // Warm the function cache and the allocation.
            kernels.matmul(&a, b, false, false).unwrap();
            let start = context.new_event(timing).unwrap();
            let end = context.new_event(timing).unwrap();
            start.record(kernels.stream()).unwrap();
            for _ in 0..repeats {
                kernels.matmul(&a, b, false, false).unwrap();
            }
            end.record(kernels.stream()).unwrap();
            start.elapsed_ms(&end).unwrap() / repeats as f32
        };
        let f32_ms = time(&full);
        let bf16_ms = time(&compact);
        let gb = |bytes: u64, ms: f32| bytes as f32 / ms / 1e6;
        eprintln!(
            "matmul [1, {k}] x [{k}, {n}]: f32 {:.1} us ({:.0} GB/s), bf16 {:.1} us ({:.0} GB/s)",
            f32_ms * 1e3,
            gb(k * n * 4, f32_ms),
            bf16_ms * 1e3,
            gb(k * n * 2, bf16_ms),
        );
    }
}

/// The Device time and transient bytes of an embedding lookup from a
/// packed table, one id (a decode step) and 512 (a prefill), at the shapes
/// of `gemma-4-E2B-it-qat-q4_0-gguf` (each of its 35 per-layer tables,
/// `[262144, 256]`, and its token table, `[262144, 1536]`, both `Q6_K`)
/// and of a `Q4_K` `[32000, 4096]` token table: the lookup reading the
/// looked-up rows against dequantizing the whole table first, as it did
/// before. Not a conformance check: run it with `--ignored --nocapture`
/// on a GPU.
#[test]
#[ignore = "GPU timing diagnostic"]
fn packed_embedding_lookup_times() {
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time = |repeats: usize, run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / repeats as f32
    };
    let gb = |bytes: u64| bytes as f64 / 1e9;
    for (name, table) in [
        (
            "Q6_K per-layer [262144, 256]",
            packed_q6k(262_144, 256, false, 81),
        ),
        (
            "Q6_K token [262144, 1536]",
            packed_q6k(262_144, 1536, false, 82),
        ),
        (
            "Q4_K token [32000, 4096]",
            packed_q4k(32_000, 4096, false, 83),
        ),
    ] {
        let [rows, cols] = table.logical_shape();
        let table_dev = kernels.upload_packed_weight(&table).unwrap();
        drop(table);
        for count in [1_u64, 512] {
            let ids = upload(
                &kernels,
                &HostTensor::new(
                    [count],
                    (0..count)
                        .map(|i| ((i * 7919) % rows) as f32)
                        .collect::<Vec<_>>(),
                )
                .unwrap(),
            );
            let rows_ms = time(20, &|| {
                kernels.embedding_lookup(&table_dev, &ids).unwrap();
            });
            let whole_ms = time(3, &|| {
                let dense = kernels.dequantize_q8(&table_dev).unwrap();
                kernels.embedding_lookup(&dense, &ids).unwrap();
            });
            eprintln!(
                "embedding lookup, {name}, {count} ids: looked-up rows {:.1} us \
                 ({:.6} GB written), whole table first {:.1} us ({:.3} GB written)",
                rows_ms * 1e3,
                gb(count * cols * 4),
                whole_ms * 1e3,
                gb((rows + count) * cols * 4),
            );
        }
    }
}

/// The Device time of a mixture-of-experts decode step's Kernels at
/// Qwen1.5-MoE-A2.7B's shapes (hidden 2048, 60 experts of 1408, top 4, a
/// 5632 shared expert, 2048-wide attention projections, a 151936-token
/// output head), packed `Q8_0`, one token: each Kernel's time and the
/// bandwidth of the weight bytes it must read. Also the routed experts
/// split in two (30 held), as each GPU runs them under tensor parallelism.
#[test]
#[ignore = "GPU timing diagnostic"]
fn moe_decode_kernel_times() {
    use magnetar_provider_api::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let repeats = 100;
    let time = |run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / repeats as f32
    };
    let q8_bytes = |elements: u64| elements / 32 * 34;
    let report = |what: &str, ms: f32, bytes: u64| {
        eprintln!(
            "{what}: {:.1} us ({:.0} GB/s over {:.1} MB)",
            ms * 1e3,
            bytes as f32 / ms / 1e6,
            bytes as f32 / 1e6
        );
    };
    let (hidden, inter, experts, top_k) = (2048_u64, 1408_u64, 60_u64, 4_u64);
    let h = upload(&kernels, &activations(1, hidden, 61));
    let logits = upload(&kernels, &activations(1, experts, 62));
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: false,
    };
    for held in [experts, experts / 2] {
        let gate = kernels
            .upload_packed_weight(&packed_q8(held * inter, hidden, true, 63))
            .unwrap();
        let up = kernels
            .upload_packed_weight(&packed_q8(held * inter, hidden, true, 64))
            .unwrap();
        let down = kernels
            .upload_packed_weight(&packed_q8(held * hidden, inter, true, 65))
            .unwrap();
        let ms = time(&|| {
            kernels
                .moe_experts(&h, &logits, [&gate, &up, &down], routing, (0, held))
                .unwrap();
        });
        // At most top_k experts' three matrices are read.
        let routed = top_k.min(held);
        report(
            &format!("moe-experts, {held} of {experts} experts held"),
            ms,
            routed * 3 * q8_bytes(hidden * inter),
        );
    }
    for (what, k, n) in [
        (
            "attention projection [1, 2048] x [2048, 2048]",
            hidden,
            hidden,
        ),
        ("shared expert up [1, 2048] x [2048, 5632]", hidden, 5632),
        ("shared expert down [1, 5632] x [5632, 2048]", 5632, hidden),
        ("router [1, 2048] x [2048, 60]", hidden, experts),
        ("output head [1, 2048] x [2048, 151936]", hidden, 151_936),
        ("Mistral 7B q/o [1, 4096] x [4096, 4096]", 4096, 4096),
        ("Mistral 7B k/v [1, 4096] x [4096, 1024]", 4096, 1024),
        ("Mistral 7B gate/up [1, 4096] x [4096, 14336]", 4096, 14_336),
        ("Mistral 7B down [1, 14336] x [14336, 4096]", 14_336, 4096),
    ] {
        let a = upload(&kernels, &activations(1, k, 66));
        let b = kernels
            .upload_packed_weight(&packed_q8(n, k, true, 67))
            .unwrap();
        let ms = time(&|| {
            kernels.matmul(&a, &b, false, false).unwrap();
        });
        report(what, ms, q8_bytes(k * n));
    }
    // The same projections packed `Q4_K` (144 bytes per 256 values).
    for (what, k, n) in [
        (
            "Q4_K attention projection [1, 2048] x [2048, 2048]",
            hidden,
            hidden,
        ),
        ("Q4_K Mistral 7B q/o [1, 4096] x [4096, 4096]", 4096, 4096),
        (
            "Q4_K Mistral 7B gate/up [1, 4096] x [4096, 14336]",
            4096,
            14_336,
        ),
        (
            "Q4_K Mistral 7B down [1, 14336] x [14336, 4096]",
            14_336,
            4096,
        ),
        (
            "Q4_K output head [1, 2048] x [2048, 151936]",
            hidden,
            151_936,
        ),
    ] {
        let a = upload(&kernels, &activations(1, k, 68));
        let b = kernels
            .upload_packed_weight(&packed_q4k(n, k, true, 69))
            .unwrap();
        let ms = time(&|| {
            kernels.matmul(&a, &b, false, false).unwrap();
        });
        report(what, ms, k * n / 256 * 144);
    }
    // `Q6_K` (210 bytes per 256 values): `Q4_K_M`'s output head, `attn_v`
    // and half of its `ffn_down`.
    for (what, k, n) in [
        ("Q6_K Mistral 7B v [1, 4096] x [4096, 1024]", 4096, 1024),
        (
            "Q6_K Mistral 7B down [1, 14336] x [14336, 4096]",
            14_336,
            4096,
        ),
        (
            "Q6_K Mistral 7B output head [1, 4096] x [4096, 32768]",
            4096,
            32_768,
        ),
    ] {
        let a = upload(&kernels, &activations(1, k, 70));
        let b = kernels
            .upload_packed_weight(&packed_q6k(n, k, true, 71))
            .unwrap();
        let ms = time(&|| {
            kernels.matmul(&a, &b, false, false).unwrap();
        });
        report(what, ms, k * n / 256 * 210);
    }
    // The Mistral shapes again with int8 activations (`__dp4a`), and beside
    // them the f32 ones of the formats that have such a Kernel.
    for (format, k, n) in [
        ("Q8_0", 4096, 4096),
        ("Q8_0", 4096, 14_336),
        ("Q8_0", 14_336, 4096),
        ("Q4_K", 4096, 4096),
        ("Q4_K", 4096, 14_336),
        ("Q4_K", 14_336, 4096),
        ("Q6_K", 4096, 1024),
        ("Q6_K", 14_336, 4096),
        ("Q6_K", 4096, 32_768),
        ("Q3_K", 4096, 4096),
        ("Q3_K", 4096, 14_336),
        ("Q3_K", 14_336, 4096),
        ("Q5_K", 4096, 14_336),
        ("Q5_K", 14_336, 4096),
        ("Q2_K", 4096, 4096),
        ("Q2_K", 4096, 14_336),
        ("Q2_K", 14_336, 4096),
        ("IQ4_XS", 4096, 4096),
        ("IQ4_XS", 4096, 14_336),
        ("IQ4_XS", 14_336, 4096),
        ("IQ4_NL", 4096, 14_336),
        ("Q4_0", 4096, 14_336),
        ("Q4_ZP", 4096, 14_336),
        ("IQ3_XXS", 4096, 14_336),
        ("IQ3_S", 4096, 14_336),
        ("IQ2_XXS", 4096, 14_336),
        ("IQ2_XS", 4096, 14_336),
        ("IQ2_S", 4096, 14_336),
    ] {
        let a = upload(&kernels, &activations(1, k, 72));
        let (packed, bytes) = match format {
            "Q8_0" => (packed_q8(n, k, true, 73), q8_bytes(k * n)),
            "Q4_K" => (packed_q4k(n, k, true, 73), k * n / 256 * 144),
            "Q6_K" => (packed_q6k(n, k, true, 73), k * n / 256 * 210),
            "Q5_K" => (packed_q5k(n, k, 73), k * n / 256 * 176),
            "Q3_K" => (
                packed_low_bit(PackedWeightFormat::Q3K, n, k, 73),
                k * n / 256 * 110,
            ),
            "Q2_K" => (
                packed_low_bit(PackedWeightFormat::Q2K, n, k, 73),
                k * n / 256 * 84,
            ),
            "IQ4_XS" => (
                packed_iq4(PackedWeightFormat::Iq4Xs, n, k, 73),
                k * n / 256 * 136,
            ),
            "IQ3_XXS" | "IQ3_S" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S" => {
                let format = match format {
                    "IQ3_XXS" => PackedWeightFormat::Iq3Xxs,
                    "IQ3_S" => PackedWeightFormat::Iq3S,
                    "IQ2_XXS" => PackedWeightFormat::Iq2Xxs,
                    "IQ2_XS" => PackedWeightFormat::Iq2Xs,
                    _ => PackedWeightFormat::Iq2S,
                };
                (
                    packed_iq4(format, n, k, 73),
                    k * n / 256 * format.block_bytes(),
                )
            }
            _ => {
                let format = match format {
                    "Q4_0" => PackedWeightFormat::Q4_0,
                    "Q4_ZP" => PackedWeightFormat::Q4Zp,
                    _ => PackedWeightFormat::Iq4Nl,
                };
                (
                    packed_iq4(format, n, k, 73),
                    k * n / 32 * format.block_bytes(),
                )
            }
        };
        let b = kernels.upload_packed_weight(&packed).unwrap();
        let int8_only = matches!(
            packed.format(),
            PackedWeightFormat::Q2K
                | PackedWeightFormat::Q3K
                | PackedWeightFormat::Iq2Xxs
                | PackedWeightFormat::Iq2Xs
                | PackedWeightFormat::Iq2S
                | PackedWeightFormat::Iq3Xxs
                | PackedWeightFormat::Iq3S
        );
        for int8 in [false, true] {
            if int8_only && !int8 {
                continue;
            }
            kernels.set_int8_activations(int8_mode(int8));
            let ms = time(&|| {
                kernels.matmul(&a, &b, false, false).unwrap();
            });
            let activations = if int8 { "int8" } else { "f32" };
            report(
                &format!("{activations} {format} [1, {k}] x [{k}, {n}]"),
                ms,
                bytes,
            );
            // A gated MLP's gate and up: two weights, since a second reading
            // of the same one would come from the cache.
            if n == 14_336 {
                let up = kernels.upload_packed_weight(&packed).unwrap();
                let ms = time(&|| {
                    kernels.gated_matmul(&a, &b, &up, false, false).unwrap();
                });
                report(
                    &format!("{activations} {format} gated [1, {k}] x 2 x [{k}, {n}]"),
                    ms,
                    2 * bytes,
                );
            }
        }
    }
    kernels.set_int8_activations(int8_mode(false));
}

/// A deterministic packed `Q8_0` matrix of `stored_rows` x `stored_cols`
/// (`execute-direct-quantized-weights`), with varied scales and quants
/// covering the full signed 8-bit range.
/// `IQ1_M` has no kernel on the Device yet: uploading one packed is refused
/// with a named error (the executor declines it before this, and the Runtime
/// hands the weight over dequantized). `Q2_0` is read as the `Q4_0` it
/// expands to (`iq_packed_matmuls_match_reference_cpu`).
#[test]
fn packed_formats_without_kernels_are_refused_at_upload() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let format = PackedWeightFormat::Iq1M;
    let blocks = (4 * 512 / format.block_elements()) as usize;
    let weight = PackedWeight::new(
        format,
        4,
        512,
        true,
        vec![0; blocks * format.block_bytes() as usize],
    )
    .unwrap();
    let Err(error) = kernels.upload_packed_weight(&weight) else {
        panic!("{format:?} was uploaded packed");
    };
    assert_eq!(
        error.code,
        crate::error::CudaErrorCode::DTypeUnsupported,
        "{format:?}"
    );
    assert!(error.detail.contains(format.as_str()), "{}", error.detail);
}

/// Each storage form reports the bytes of its Device allocations, worked out
/// here from the shape and the block layout.
#[test]
fn every_weight_form_reports_the_bytes_it_holds() {
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::{Provider, packed_weight::PackedWeightWrite};
    let Some(api) = CudaProvider::new().execution_api() else {
        crate::tests::no_device_skip("every_weight_form_reports_the_bytes_it_holds");
        return;
    };
    let id = TensorResourceId::new("weight");
    let held = || api.stored_weight_bytes(&id);
    assert_eq!(held(), None);

    // [256, 256] is large enough to be stored compact.
    let elements = 256 * 256;
    let dense = |values: Vec<f32>| HostTensor::new([256, 256], values).unwrap();
    api.write_tensor(id.clone(), dense(vec![0.5; 65_536]))
        .unwrap();
    assert_eq!(held(), Some(4 * elements));
    // Compact, two bytes a value and the one-element f32 placeholder.
    api.write_weight_tensor(id.clone(), dense(bf16_weight_values(256, 256, 3)))
        .unwrap();
    assert_eq!(held(), Some(2 * elements + 4));
    api.write_weight_tensor(id.clone(), dense(f16_weight_values(256, 256, 3)))
        .unwrap();
    assert_eq!(held(), Some(2 * elements + 4));

    // Stored as [4, 512]: 2,048 values, 64 runs of 32 or 8 super-blocks of
    // 256. Each sum is quants, then f32 scales, then the placeholder.
    let (rows, cols) = (4, 512);
    let (runs, supers) = (64, 8);
    let iq = |format| packed_iq4(format, rows, cols, 5);
    let packed = [
        (packed_q8(rows, cols, true, 5), runs * 32 + runs * 4 + 4),
        // Scales in the blocks: the f32 array is one unused element.
        (packed_q4k(rows, cols, true, 5), supers * 144 + 4 + 4),
        (packed_q5k(rows, cols, 5), supers * 176 + 4 + 4),
        (
            packed_q6k(rows, cols, true, 5),
            supers * 208 + supers * 4 + 4,
        ),
        // `d` and `dmin` apart, both f32.
        (
            packed_low_bit(PackedWeightFormat::Q2K, rows, cols, 5),
            supers * 80 + supers * 8 + 4,
        ),
        (
            packed_low_bit(PackedWeightFormat::Q3K, rows, cols, 5),
            supers * 112 + supers * 4 + 4,
        ),
        (iq(PackedWeightFormat::Q4_0), runs * 16 + runs * 4 + 4),
        // Kept as the `Q4_0` it expands to.
        (iq(PackedWeightFormat::Q2_0), runs * 16 + runs * 4 + 4),
        (iq(PackedWeightFormat::Iq4Nl), runs * 16 + runs * 4 + 4),
        // A zero point a run beside its indices.
        (iq(PackedWeightFormat::Q4Zp), runs * 17 + runs * 4 + 4),
        // A sub-block scale a run beside its indices.
        (iq(PackedWeightFormat::Iq4Xs), runs * 17 + supers * 4 + 4),
        (iq(PackedWeightFormat::Iq2Xxs), supers * 64 + supers * 4 + 4),
        (iq(PackedWeightFormat::Iq2Xs), supers * 72 + supers * 4 + 4),
        (iq(PackedWeightFormat::Iq2S), supers * 80 + supers * 4 + 4),
        (iq(PackedWeightFormat::Iq3Xxs), supers * 96 + supers * 4 + 4),
        (iq(PackedWeightFormat::Iq3S), supers * 108 + supers * 4 + 4),
    ];
    for (weight, expected) in packed {
        let format = weight.format();
        let written = api.write_packed_weight_tensor(id.clone(), weight).unwrap();
        assert_eq!(written, PackedWeightWrite::Stored, "{format:?}");
        assert_eq!(held(), Some(expected), "{format:?}");
    }

    assert!(api.release_tensor(&id).unwrap());
    assert_eq!(held(), None);
    let (_, _, _, _, [table, ..], _, ids) = moe_test_setup();
    api.write_expert_table(ids[0].clone(), table).unwrap();
    assert_eq!(api.stored_weight_bytes(&ids[0]), None);

    // Two members on one Device: a weight written without a placement is on
    // one of them only.
    let multi =
        crate::multi::CudaMultiProvider::for_devices(&[0, 0], "magnetar:provider/cuda-test");
    let multi = multi.execution_api().expect("the execution API");
    assert_eq!(multi.stored_weight_bytes(&id), None);
    multi
        .write_weight_tensor(id.clone(), dense(bf16_weight_values(256, 256, 3)))
        .unwrap();
    assert_eq!(multi.stored_weight_bytes(&id), Some(2 * elements + 4));
    assert!(multi.release_tensor(&id).unwrap());
    assert_eq!(multi.stored_weight_bytes(&id), None);
}

/// A weight no shard splits, on a tensor-parallel plan over two real Devices,
/// is replicated: each Device holds all of it, so the Provider reports both
/// copies. Skipped without two Devices; `MAGNETAR_REQUIRE_CUDA=1` fails instead.
#[test]
fn a_weight_replicated_on_two_devices_is_held_on_both() {
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::{
        Provider, tensor_parallel::TensorParallelPlan, tensor_parallel::WeightShard,
    };
    let first = CudaProvider::for_device(0, "first").executor();
    let second = CudaProvider::for_device(1, "second").executor();
    let (Some(first), Some(second)) = (first, second) else {
        crate::tests::skip_unless_required(
            "a_weight_replicated_on_two_devices_is_held_on_both",
            "fewer than two CUDA devices",
        );
        return;
    };
    let multi =
        crate::multi::CudaMultiProvider::for_devices(&[0, 1], "magnetar:provider/cuda-test");
    let api = multi.execution_api().expect("a multi-Device execution API");
    // Only `up` is split; `weight` is not, so it is replicated.
    let plan = TensorParallelPlan::new(
        vec![first.device_id().clone(), second.device_id().clone()],
        [("up".to_string(), WeightShard::Columns)],
    );
    api.apply_tensor_parallel(&plan).unwrap();
    let id = TensorResourceId::new("weight");
    let weight = HostTensor::new([256, 256], bf16_weight_values(256, 256, 3)).unwrap();
    api.write_weight_tensor(id.clone(), weight).unwrap();
    // Compact on each Device: two bytes a value and the one-element f32
    // placeholder, held once per Device.
    assert_eq!(api.stored_weight_bytes(&id), Some(2 * (2 * 256 * 256 + 4)));
}

fn packed_q8(stored_rows: u64, stored_cols: u64, transposed: bool, seed: u32) -> PackedWeight {
    let blocks = stored_rows * stored_cols / 32;
    let mut bytes = Vec::with_capacity(blocks as usize * 34);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        // f16 scales between about 2^-9 and 2^-5.
        let exponent = 6 + (next() % 5) as u16;
        let d_bits = (exponent << 10) | (next() % 1024) as u16;
        bytes.extend(d_bits.to_le_bytes());
        bytes.extend(
            (0..32)
                .map(|_| (next() % 255) as i32 - 127)
                .map(|q| q as i8 as u8),
        );
    }
    PackedWeight::new(
        PackedWeightFormat::Q8_0,
        stored_rows,
        stored_cols,
        transposed,
        bytes,
    )
    .unwrap()
}

fn activations(rows: u64, cols: u64, seed: u32) -> HostTensor {
    let data = (0..rows * cols)
        .map(|i| {
            (((i as u32).wrapping_mul(2_246_822_519).wrapping_add(seed) % 2001) as f32 - 1000.0)
                / 1000.0
        })
        .collect::<Vec<_>>();
    HostTensor::new([rows, cols], data).unwrap()
}

/// `actual` against `expected` with a tolerance scaled to the products'
/// magnitude: the packed kernels sum in another order than the Reference.
fn assert_close_scaled(actual: &HostTensor, expected: &HostTensor, scale: f32) {
    assert_eq!(actual.shape, expected.shape);
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= 1e-5 + 1e-5 * scale,
            "index {index}: {a} vs {e}"
        );
    }
}

/// The packed `Q8_0` matmul (decode rows read packed, longer ones
/// dequantized for the call) matches the Reference CPU matmul of the
/// dequantized weight, with and without a bias or residual addend, and
/// download/expand give back exactly the dequantized weight.
#[test]
fn q8_packed_matmul_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (256_u64, 96_u64);
    // Stored as n rows of k quants: the graph sees [k, n].
    let packed = packed_q8(n, k, true, 7);
    let dense = packed.dequantize();
    let weight = kernels.upload_packed_weight(&packed).unwrap();
    assert!(weight.is_q8() && weight.is_compact());
    assert_eq!(weight.shape, vec![k, n]);
    assert_eq!(download(&kernels, &weight).data, dense.data);
    assert_eq!(
        download(&kernels, &kernels.expand(&weight).unwrap()).data,
        dense.data
    );

    let bias = HostTensor::new([n], (0..n).map(|i| i as f32 * 0.01).collect::<Vec<_>>()).unwrap();
    for m in [1_u64, 3, 8, 64, 65] {
        let a = activations(m, k, m as u32);
        let expected = magnetar_provider_cpu::matmul(&a, &dense, false, false).unwrap();
        let a_dev = upload(&kernels, &a);
        let actual = download(
            &kernels,
            &kernels.matmul(&a_dev, &weight, false, false).unwrap(),
        );
        assert_close_scaled(&actual, &expected, k as f32);

        let with_bias = kernels
            .matmul_bias(&a_dev, &weight, &upload(&kernels, &bias), false, false)
            .unwrap();
        let expected_bias = magnetar_provider_cpu::add(&expected, &bias).unwrap();
        assert_close_scaled(&download(&kernels, &with_bias), &expected_bias, k as f32);

        let residual = activations(m, n, 99);
        let with_residual = kernels
            .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
            .unwrap();
        let expected_residual = magnetar_provider_cpu::add(&expected, &residual).unwrap();
        assert_close_scaled(
            &download(&kernels, &with_residual),
            &expected_residual,
            k as f32,
        );
    }
}

/// A deterministic packed `Q4_K` matrix of `stored_rows` x `stored_cols`
/// super-blocks: small positive `d`/`dmin`, every 6-bit scale and min, and
/// every nibble, exercised.
fn packed_q4k(stored_rows: u64, stored_cols: u64, transposed: bool, seed: u32) -> PackedWeight {
    let blocks = stored_rows * stored_cols / 256;
    let mut bytes = Vec::with_capacity(blocks as usize * 144);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        for _ in 0..2 {
            // f16 between about 2^-10 and 2^-6.
            let exponent = 5 + (next() % 5) as u16;
            let bits = (exponent << 10) | (next() % 1024) as u16;
            bytes.extend(bits.to_le_bytes());
        }
        bytes.extend((0..12).map(|_| (next() % 256) as u8));
        bytes.extend((0..128).map(|_| (next() % 256) as u8));
    }
    PackedWeight::new(
        PackedWeightFormat::Q4K,
        stored_rows,
        stored_cols,
        transposed,
        bytes,
    )
    .unwrap()
}

/// The packed `Q4_K` weight: downloading or expanding it gives back exactly
/// the Runtime's dequantization, and its decode matmul (rows read packed,
/// longer ones dequantized for the call), with and without a bias or
/// residual addend, and a gated matmul over two of them, match the
/// Reference CPU on the dequantized weights.
#[test]
fn q4k_packed_matmul_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64); // odd: a warp with one column left
    let packed = packed_q4k(n, k, true, 21);
    let dense = packed.dequantize();
    let weight = kernels.upload_packed_weight(&packed).unwrap();
    assert!(weight.is_q8() && weight.is_compact());
    assert_eq!(weight.shape, vec![k, n]);
    assert_eq!(weight.len(), (k * n) as usize);
    assert_eq!(download(&kernels, &weight).data, dense.data);
    assert_eq!(
        download(&kernels, &kernels.expand(&weight).unwrap()).data,
        dense.data
    );
    let bias = HostTensor::new([n], (0..n).map(|i| i as f32 * 0.01).collect::<Vec<_>>()).unwrap();
    for m in [1_u64, 3, 8, 9, 65] {
        let a = activations(m, k, m as u32 + 40);
        let expected = magnetar_provider_cpu::matmul(&a, &dense, false, false).unwrap();
        let a_dev = upload(&kernels, &a);
        let actual = download(
            &kernels,
            &kernels.matmul(&a_dev, &weight, false, false).unwrap(),
        );
        assert_close_relative(&actual, &expected);
        let with_bias = kernels
            .matmul_bias(&a_dev, &weight, &upload(&kernels, &bias), false, false)
            .unwrap();
        let expected_bias = magnetar_provider_cpu::add(&expected, &bias).unwrap();
        assert_close_relative(&download(&kernels, &with_bias), &expected_bias);
        let residual = activations(m, n, 98);
        let with_residual = kernels
            .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
            .unwrap();
        let expected_residual = magnetar_provider_cpu::add(&expected, &residual).unwrap();
        assert_close_relative(&download(&kernels, &with_residual), &expected_residual);
    }
    let up = packed_q4k(n, k, true, 22);
    let up_dense = up.dequantize();
    let up_weight = kernels.upload_packed_weight(&up).unwrap();
    for m in [1_u64, 5] {
        let a = activations(m, k, 7);
        let expected = magnetar_provider_cpu::mul(
            &magnetar_provider_cpu::silu(
                &magnetar_provider_cpu::matmul(&a, &dense, false, false).unwrap(),
            ),
            &magnetar_provider_cpu::matmul(&a, &up_dense, false, false).unwrap(),
        )
        .unwrap();
        let actual = kernels
            .gated_matmul(&upload(&kernels, &a), &weight, &up_weight, false, false)
            .unwrap();
        assert_close_relative(&download(&kernels, &actual), &expected);
    }
}

/// A deterministic packed `Q5_K` matrix, stored transposed: `Q4_K`'s
/// header and scales, then random high-bit planes and nibbles.
fn packed_q5k(stored_rows: u64, stored_cols: u64, seed: u32) -> PackedWeight {
    let blocks = stored_rows * stored_cols / 256;
    let mut bytes = Vec::with_capacity(blocks as usize * 176);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        for _ in 0..2 {
            // f16 between about 2^-11 and 2^-7.
            let exponent = 4 + (next() % 5) as u16;
            let bits = (exponent << 10) | (next() % 1024) as u16;
            bytes.extend(bits.to_le_bytes());
        }
        bytes.extend((0..172).map(|_| (next() % 256) as u8));
    }
    PackedWeight::new(
        PackedWeightFormat::Q5K,
        stored_rows,
        stored_cols,
        true,
        bytes,
    )
    .unwrap()
}

/// The packed `Q5_K` weight: downloading or expanding it gives back exactly
/// the Runtime's dequantization, and its decode matmul with a residual
/// addend matches the Reference CPU on the rounded activations with int8
/// activations, and on the f32 ones without (and for longer matmuls).
#[test]
fn q5k_packed_matmul_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64); // odd: a warp with one column left
    let packed = packed_q5k(n, k, 51);
    let dense = packed.dequantize();
    let weight = kernels.upload_packed_weight(&packed).unwrap();
    assert!(weight.is_q8() && weight.is_compact());
    assert_eq!(weight.shape, vec![k, n]);
    assert_eq!(download(&kernels, &weight).data, dense.data);
    assert_eq!(
        download(&kernels, &kernels.expand(&weight).unwrap()).data,
        dense.data
    );
    for int8 in [true, false] {
        kernels.set_int8_activations(int8_mode(int8));
        for m in [1_u64, 3, 9, 65] {
            let a = activations(m, k, m as u32 + 50);
            let seen = if int8 && m <= 64 {
                int8_rounded(&a)
            } else {
                a.clone()
            };
            let residual = activations(m, n, 52);
            let expected = magnetar_provider_cpu::add(
                &magnetar_provider_cpu::matmul(&seen, &dense, false, false).unwrap(),
                &residual,
            )
            .unwrap();
            let actual = kernels
                .matmul_residual(
                    &upload(&kernels, &a),
                    &weight,
                    &upload(&kernels, &residual),
                    false,
                    false,
                )
                .unwrap();
            assert_close_relative(&download(&kernels, &actual), &expected);
        }
    }
    kernels.set_int8_activations(int8_mode(false));
}

/// A deterministic packed `Q6_K` matrix of `stored_rows` x `stored_cols`
/// super-blocks: small positive `d`, signed sub-block scales, and every
/// 6-bit quant exercised.
fn packed_q6k(stored_rows: u64, stored_cols: u64, transposed: bool, seed: u32) -> PackedWeight {
    let blocks = stored_rows * stored_cols / 256;
    let mut bytes = Vec::with_capacity(blocks as usize * 210);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        bytes.extend((0..192).map(|_| (next() % 256) as u8));
        bytes.extend((0..16).map(|_| (next() % 256) as u8));
        // f16 between about 2^-12 and 2^-8.
        let exponent = 3 + (next() % 5) as u16;
        let bits = (exponent << 10) | (next() % 1024) as u16;
        bytes.extend(bits.to_le_bytes());
    }
    PackedWeight::new(
        PackedWeightFormat::Q6K,
        stored_rows,
        stored_cols,
        transposed,
        bytes,
    )
    .unwrap()
}

/// The packed `Q6_K` weight: downloading or expanding it gives back exactly
/// the Runtime's dequantization, and its decode matmul (rows read packed,
/// longer ones dequantized for the call), with and without a bias or
/// residual addend, matches the Reference CPU on the dequantized weight.
#[test]
fn q6k_packed_matmul_matches_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64); // odd: a warp with one column left
    let packed = packed_q6k(n, k, true, 31);
    let dense = packed.dequantize();
    let weight = kernels.upload_packed_weight(&packed).unwrap();
    assert!(weight.is_q8() && weight.is_compact());
    assert_eq!(weight.shape, vec![k, n]);
    assert_eq!(download(&kernels, &weight).data, dense.data);
    assert_eq!(
        download(&kernels, &kernels.expand(&weight).unwrap()).data,
        dense.data
    );
    let bias = HostTensor::new([n], (0..n).map(|i| i as f32 * 0.01).collect::<Vec<_>>()).unwrap();
    for m in [1_u64, 3, 8, 9, 65] {
        let a = activations(m, k, m as u32 + 50);
        let expected = magnetar_provider_cpu::matmul(&a, &dense, false, false).unwrap();
        let a_dev = upload(&kernels, &a);
        let actual = download(
            &kernels,
            &kernels.matmul(&a_dev, &weight, false, false).unwrap(),
        );
        assert_close_relative(&actual, &expected);
        let with_bias = kernels
            .matmul_bias(&a_dev, &weight, &upload(&kernels, &bias), false, false)
            .unwrap();
        let expected_bias = magnetar_provider_cpu::add(&expected, &bias).unwrap();
        assert_close_relative(&download(&kernels, &with_bias), &expected_bias);
        let residual = activations(m, n, 97);
        let with_residual = kernels
            .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
            .unwrap();
        let expected_residual = magnetar_provider_cpu::add(&expected, &residual).unwrap();
        assert_close_relative(&download(&kernels, &with_residual), &expected_residual);
    }
}

/// Long prefills against packed weights: more rows than the packed row
/// Kernels take, so the weight is dequantized for the call and, on a Device
/// with Tensor Cores, multiplied with both operands split into three
/// bfloat16 terms (`matmul_tcp_split3_kernel`); the f32 Kernels otherwise.
/// With and without a bias or residual, against the Reference CPU on the
/// dequantized weights, within 1e-5 of the largest output: a weight rounded
/// to bfloat16 alone would be off by about 5e-4.
#[test]
fn long_prefills_against_packed_weights_match_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 136 columns and 300 rows leave partial Tensor Core tiles.
    let (k, n) = (512_u64, 136_u64);
    let weights = [
        ("Q8_0", packed_q8(n, k, true, 61)),
        ("Q4_K", packed_q4k(n, k, true, 62)),
        ("Q6_K", packed_q6k(n, k, true, 63)),
    ];
    let bias = HostTensor::new([n], (0..n).map(|i| i as f32 * 0.01).collect::<Vec<_>>()).unwrap();
    for (label, packed) in weights {
        let dense = packed.dequantize();
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        for m in [64_u64, 200, 300] {
            let a = activations(m, k, m as u32 + 70);
            let expected = magnetar_provider_cpu::matmul(&a, &dense, false, false).unwrap();
            let a_dev = upload(&kernels, &a);
            let actual = kernels.matmul(&a_dev, &weight, false, false).unwrap();
            assert_eq!(actual.shape, vec![m, n], "{label} m={m}");
            assert_close_relative(&download(&kernels, &actual), &expected);
            let with_bias = kernels
                .matmul_bias(&a_dev, &weight, &upload(&kernels, &bias), false, false)
                .unwrap();
            let expected_bias = magnetar_provider_cpu::add(&expected, &bias).unwrap();
            assert_close_relative(&download(&kernels, &with_bias), &expected_bias);
            let residual = activations(m, n, 96);
            let with_residual = kernels
                .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
                .unwrap();
            let expected_residual = magnetar_provider_cpu::add(&expected, &residual).unwrap();
            assert_close_relative(&download(&kernels, &with_residual), &expected_residual);
        }
    }
}

/// Long prefills against packed weights on int8 products
/// ([`crate::kernels::set_packed_prefill_int8`]): the Reference CPU's product of the weight's
/// dequantization with the activations rounded to int8 a run of 32, with no addend, a bias and a
/// residual, and the gated matmul bit for bit what its two matmuls and `silu_mul` give. In a
/// process of its own, the option being the process's.
///
/// The bound is 1e-5 of the largest output, for the f32 accumulation. A `Q4_K` run also has a
/// constant of at most `63 * 2^-5` ([`packed_q4k`]'s largest `dmin` and min), which the sum of the
/// run's activations multiplies in two bfloat16 terms: at most 3 x 2^-16 of that product
/// ([`two_term_long_prefills_against_packed_weights_match_reference_cpu`]).
#[test]
fn int8_long_prefills_against_packed_weights_match_reference_cpu() {
    use crate::kernels::{set_packed_prefill_int8, set_packed_prefill_two_terms};
    if ran_in_an_eager_child(
        "tests_conformance::int8_long_prefills_against_packed_weights_match_reference_cpu",
    ) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // The Tensor Core module falls back to nothing when it does not compile: not here.
    let (major, _) = kernels.stream().context().compute_capability().unwrap();
    let allowed = std::env::var("MAGNETAR_CUDA_TENSOR_CORES").as_deref() != Ok("0");
    assert_eq!(kernels.has_tensor_cores(), major >= 8 && allowed);
    let reachable = kernels.has_tensor_cores()
        && std::env::var("MAGNETAR_CUDA_PRECISE_PROJECTIONS").as_deref() != Ok("1");
    if reachable {
        for name in [
            "int8_projection_tc4x4_kernel",
            "int8_projection_tc2x2_kernel",
            "int8_halves_tc4x2_kernel",
            "int8_halves_tc2x2_kernel",
        ] {
            let [registers, local, _] = kernels.kernel_resources(name).unwrap();
            eprintln!("{name}: {registers} registers, {local} bytes of local memory a thread");
        }
    }
    kernels.set_int8_activations(int8_mode(true));
    set_packed_prefill_two_terms(Some(true));
    // 1,024 values are four super-blocks of a column; 136 columns end inside a tile of any shape.
    let (k, n) = (1024_u64, 136_u64);
    let weights = [
        ("Q8_0", packed_q8(n, k, true, 71), packed_q8(n, k, true, 72)),
        (
            "Q4_K",
            packed_q4k(n, k, true, 73),
            packed_q4k(n, k, true, 74),
        ),
        (
            "Q6_K",
            packed_q6k(n, k, true, 75),
            packed_q6k(n, k, true, 76),
        ),
        (
            "Q4_K and Q6_K",
            packed_q6k(n, k, true, 77),
            packed_q4k(n, k, true, 78),
        ),
        (
            "IQ4_XS",
            packed_iq4_stored(PackedWeightFormat::Iq4Xs, n, k, 79, true),
            packed_iq4_stored(PackedWeightFormat::Iq4Xs, n, k, 80, true),
        ),
    ];
    let bias = HostTensor::new([n], (0..n).map(|i| i as f32 * 0.01).collect::<Vec<_>>()).unwrap();
    for (label, packed_gate, packed_up) in weights {
        let gate = kernels.upload_packed_weight(&packed_gate).unwrap();
        let up = kernels.upload_packed_weight(&packed_up).unwrap();
        // 2,100 rows are more than a block of them; one format shows it.
        let rows: &[u64] = match label {
            "Q4_K" => &[65, 300, 2100],
            _ => &[65, 300],
        };
        for &m in rows {
            let a = activations(m, k, m as u32 + 170);
            let rounded = int8_rounded(&a);
            let run_sums = rounded
                .data
                .chunks(k as usize)
                .map(|row| {
                    row.chunks(32)
                        .map(|run| run.iter().sum::<f32>().abs())
                        .sum()
                })
                .collect::<Vec<f32>>();
            let residual = activations(m, n, 196);
            let a_dev = upload(&kernels, &a);
            let bias_dev = upload(&kernels, &bias);
            let residual_dev = upload(&kernels, &residual);
            let run = |weight: &CudaDeviceBuffer, int8: Option<bool>| {
                set_packed_prefill_int8(int8);
                [
                    kernels.matmul(&a_dev, weight, false, false),
                    kernels.matmul_bias(&a_dev, weight, &bias_dev, false, false),
                    kernels.matmul_residual(&a_dev, weight, &residual_dev, false, false),
                ]
                .map(|out| download(&kernels, &out.unwrap()))
            };
            for (packed, weight) in [(&packed_gate, &gate), (&packed_up, &up)] {
                let product =
                    magnetar_provider_cpu::matmul(&rounded, &packed.dequantize(), false, false)
                        .unwrap();
                let expected = [
                    product.clone(),
                    magnetar_provider_cpu::add(&product, &bias).unwrap(),
                    magnetar_provider_cpu::add(&product, &residual).unwrap(),
                ];
                let off = run(weight, Some(false));
                let int8 = run(weight, Some(true));
                let default = run(weight, None);
                let default_is_int8 =
                    std::env::var("MAGNETAR_CUDA_PACKED_PREFILL_INT8").as_deref() == Ok("1");
                for (default, chosen) in default.iter().zip(match default_is_int8 {
                    true => &int8,
                    false => &off,
                }) {
                    assert_eq!(
                        default.data, chosen.data,
                        "{label} m={m}: off unless asked for"
                    );
                }
                let largest_constant = match packed.format() {
                    PackedWeightFormat::Q4K => 63.0 / 32.0,
                    _ => 0.0,
                };
                for ((int8, off), expected) in int8.iter().zip(&off).zip(&expected) {
                    if !reachable {
                        assert_eq!(int8.data, off.data, "{label} m={m}: nothing to turn on");
                        continue;
                    }
                    assert_ne!(int8.data, off.data, "{label} m={m}: the option is reached");
                    assert_eq!(int8.shape, expected.shape, "{label} m={m}");
                    let scale = expected.data.iter().fold(1.0_f32, |s, e| s.max(e.abs()));
                    for (index, (x, e)) in int8.data.iter().zip(&expected.data).enumerate() {
                        let bound = 1e-5 * scale
                            + 3.0 * largest_constant * run_sums[index / n as usize] / 65_536.0;
                        assert!(
                            (x - e).abs() <= bound,
                            "{label} m={m} index {index}: {x} vs {e} (bound {bound})"
                        );
                    }
                }
            }
            set_packed_prefill_int8(Some(true));
            let gated = kernels
                .gated_matmul(&a_dev, &gate, &up, false, false)
                .unwrap();
            let gate_out = kernels.matmul(&a_dev, &gate, false, false).unwrap();
            let up_out = kernels.matmul(&a_dev, &up, false, false).unwrap();
            let separate = kernels.silu_mul(&gate_out, &up_out).unwrap();
            assert_eq!(
                download(&kernels, &gated).data,
                download(&kernels, &separate).data,
                "{label} m={m}"
            );
        }
        // f32 activations keep the bfloat16 terms.
        let a_dev = upload(&kernels, &activations(300, k, 470));
        kernels.set_int8_activations(int8_mode(false));
        let on = kernels.matmul(&a_dev, &gate, false, false).unwrap();
        set_packed_prefill_int8(Some(false));
        let off = kernels.matmul(&a_dev, &gate, false, false).unwrap();
        assert_eq!(
            download(&kernels, &on).data,
            download(&kernels, &off).data,
            "{label}"
        );
        kernels.set_int8_activations(int8_mode(true));
    }
    // A format the int8 products do not read keeps the bfloat16 terms.
    let without_codes = kernels.upload_packed_weight(&packed_q5k(n, k, 81)).unwrap();
    let a_dev = upload(&kernels, &activations(300, k, 470));
    let [on, off] = [true, false].map(|int8| {
        set_packed_prefill_int8(Some(int8));
        let out = kernels.matmul(&a_dev, &without_codes, false, false);
        download(&kernels, &out.unwrap()).data
    });
    assert_eq!(on, off, "Q5_K");
    set_packed_prefill_int8(None);
    set_packed_prefill_two_terms(None);
}

/// Long prefills against packed weights with two bfloat16 terms of each operand
/// ([`crate::kernels::set_packed_prefill_two_terms`]). The option is the process's, and other
/// tests hold the three-term path to 1e-5, so this runs in a process of its own.
///
/// The bound: bfloat16 keeps 8 significant bits, so each of a term's roundings leaves at most
/// 2^-8 of what it rounds. Two terms leave a remainder of at most 2^-16 of the operand, and the
/// three products (hi.hi, hi.lo, lo.hi) also leave out lo.lo, at most 2^-16 of the operands'
/// product: 3 x 2^-16 of `|a| |b|` a product, so of `sum |a| |b|` over an output's inner
/// dimension. The 1e-5 of the largest output is what the three-term path is held to, for the
/// f32 accumulation. Each output is also required to differ somewhere from the three-term one,
/// so that the option is known to reach the Kernels. The default, three terms unless the
/// environment asks for two, gives the values of its own setting.
#[test]
fn two_term_long_prefills_against_packed_weights_match_reference_cpu() {
    use crate::kernels::set_packed_prefill_two_terms;
    if ran_in_an_eager_child(
        "tests_conformance::two_term_long_prefills_against_packed_weights_match_reference_cpu",
    ) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let magnitudes = |tensor: &HostTensor| {
        let data = tensor.data.iter().map(|x| x.abs()).collect::<Vec<_>>();
        HostTensor::new(tensor.shape.clone(), data).unwrap()
    };
    // Without Tensor Cores there is one path, and with
    // `MAGNETAR_CUDA_PRECISE_PROJECTIONS=1` three terms win: nothing to tell apart.
    let two_terms_reachable = kernels.has_tensor_cores()
        && std::env::var("MAGNETAR_CUDA_PRECISE_PROJECTIONS").as_deref() != Ok("1");
    let default_is_two_terms =
        std::env::var("MAGNETAR_CUDA_PACKED_PREFILL_TWO_TERMS").as_deref() == Ok("1");
    let (k, n) = (512_u64, 136_u64);
    let weights = [
        ("Q8_0", packed_q8(n, k, true, 61), packed_q8(n, k, true, 64)),
        (
            "Q4_K",
            packed_q4k(n, k, true, 62),
            packed_q4k(n, k, true, 65),
        ),
        (
            "Q6_K",
            packed_q6k(n, k, true, 63),
            packed_q6k(n, k, true, 66),
        ),
    ];
    let bias = HostTensor::new([n], (0..n).map(|i| i as f32 * 0.01).collect::<Vec<_>>()).unwrap();
    for (label, packed, packed_up) in weights {
        let dense = packed.dequantize();
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        let up = kernels.upload_packed_weight(&packed_up).unwrap();
        // 64 rows are read packed by default, whatever the option says.
        for m in [64_u64, 200, 300] {
            let a = activations(m, k, m as u32 + 70);
            let product = magnetar_provider_cpu::matmul(&a, &dense, false, false).unwrap();
            let sums =
                magnetar_provider_cpu::matmul(&magnitudes(&a), &magnitudes(&dense), false, false)
                    .unwrap();
            let residual = activations(m, n, 96);
            let expected = [
                product.clone(),
                magnetar_provider_cpu::add(&product, &bias).unwrap(),
                magnetar_provider_cpu::add(&product, &residual).unwrap(),
            ];
            let a_dev = upload(&kernels, &a);
            let bias_dev = upload(&kernels, &bias);
            let residual_dev = upload(&kernels, &residual);
            let run = |two_terms: Option<bool>| {
                set_packed_prefill_two_terms(two_terms);
                [
                    kernels.matmul(&a_dev, &weight, false, false),
                    kernels.matmul_bias(&a_dev, &weight, &bias_dev, false, false),
                    kernels.matmul_residual(&a_dev, &weight, &residual_dev, false, false),
                ]
                .map(|out| download(&kernels, &out.unwrap()))
            };
            let three = run(Some(false));
            let default = run(None);
            let two = run(Some(true));
            for (actual, expected) in two.iter().zip(&expected) {
                assert_eq!(actual.shape, expected.shape, "{label} m={m}");
                let scale = expected.data.iter().fold(1.0_f32, |s, e| s.max(e.abs()));
                for (index, ((a, e), sum)) in actual
                    .data
                    .iter()
                    .zip(&expected.data)
                    .zip(&sums.data)
                    .enumerate()
                {
                    let bound = 3.0 * sum / 65_536.0 + 1e-5 * scale;
                    assert!(
                        (a - e).abs() <= bound,
                        "{label} m={m} index {index}: {a} vs {e} (bound {bound})"
                    );
                }
            }
            let of_the_default = if default_is_two_terms { &two } else { &three };
            for (default, expected) in default.iter().zip(of_the_default) {
                assert_eq!(default.data, expected.data, "{label} m={m}: the default");
            }
            if two_terms_reachable && m > 64 {
                for (two, three) in two.iter().zip(&three) {
                    assert_ne!(two.data, three.data, "{label} m={m}");
                }
            }

            // Still with two terms, on the long prompts it applies to: the gated matmul is its
            // two matmuls and `silu_mul`.
            if m > 64 {
                let gated = kernels
                    .gated_matmul(&a_dev, &weight, &up, false, false)
                    .unwrap();
                let gate_out = kernels.matmul(&a_dev, &weight, false, false).unwrap();
                let up_out = kernels.matmul(&a_dev, &up, false, false).unwrap();
                let separate = kernels.silu_mul(&gate_out, &up_out).unwrap();
                assert_eq!(
                    download(&kernels, &gated).data,
                    download(&kernels, &separate).data,
                    "{label} m={m}"
                );
            }
        }
    }
    set_packed_prefill_two_terms(None);
}

/// `MAGNETAR_CUDA_PRECISE_PROJECTIONS=1` keeps three terms whatever else is asked for: with it,
/// neither two terms nor int8 products change a bit of a long prefill against packed weights,
/// where [`two_term_long_prefills_against_packed_weights_match_reference_cpu`] and
/// [`int8_long_prefills_against_packed_weights_match_reference_cpu`] require them to without it.
/// The variable is read once a process.
#[test]
fn precise_projections_win_over_the_faster_packed_prefills() {
    use crate::kernels::{set_packed_prefill_int8, set_packed_prefill_two_terms};
    if ran_in_an_eager_child_with(
        "tests_conformance::precise_projections_win_over_the_faster_packed_prefills",
        &[("MAGNETAR_CUDA_PRECISE_PROJECTIONS", "1")],
    ) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (m, k, n) = (200_u64, 512_u64, 136_u64);
    let a = upload(&kernels, &activations(m, k, 270));
    for (label, packed) in [
        ("Q8_0", packed_q8(n, k, true, 61)),
        ("Q4_K", packed_q4k(n, k, true, 62)),
        ("Q6_K", packed_q6k(n, k, true, 63)),
    ] {
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        let run = |two_terms: bool, int8: bool| {
            set_packed_prefill_two_terms(Some(two_terms));
            set_packed_prefill_int8(Some(int8));
            download(
                &kernels,
                &kernels.matmul(&a, &weight, false, false).unwrap(),
            )
            .data
        };
        let three = run(false, false);
        for (two_terms, int8) in [(true, false), (false, true), (true, true)] {
            assert!(
                run(two_terms, int8) == three,
                "{label}: two terms {two_terms}, int8 {int8}"
            );
        }
    }
    set_packed_prefill_int8(None);
    set_packed_prefill_two_terms(None);
}

/// A deterministic packed `Q2_K` or `Q3_K` matrix of `stored_rows` x
/// `stored_cols` super-blocks: random quants, masks and scales, small
/// positive f16 `d` (and `dmin`).
fn packed_low_bit(
    format: PackedWeightFormat,
    stored_rows: u64,
    stored_cols: u64,
    seed: u32,
) -> PackedWeight {
    let blocks = stored_rows * stored_cols / 256;
    let block_bytes = format.block_bytes() as usize;
    let halves = if format == PackedWeightFormat::Q2K {
        2
    } else {
        1
    };
    let mut bytes = Vec::with_capacity(blocks as usize * block_bytes);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        bytes.extend((0..block_bytes - 2 * halves).map(|_| (next() % 256) as u8));
        for _ in 0..halves {
            // f16 between about 2^-10 and 2^-6.
            let exponent = 5 + (next() % 5) as u16;
            let bits = (exponent << 10) | (next() % 1024) as u16;
            bytes.extend(bits.to_le_bytes());
        }
    }
    PackedWeight::new(format, stored_rows, stored_cols, true, bytes).unwrap()
}

/// A deterministic packed i-quant matrix (`IQ4_NL`, `IQ4_XS` or an
/// IQ2/IQ3 format): a small positive f16 `d` first in every block, random
/// scales, signs and indices after it.
fn packed_iq4(
    format: PackedWeightFormat,
    stored_rows: u64,
    stored_cols: u64,
    seed: u32,
) -> PackedWeight {
    packed_iq4_stored(format, stored_rows, stored_cols, seed, true)
}

/// [`packed_iq4`] with the weight's storage chosen: `transposed` for a
/// `[k, n]` matrix stored as `[n, k]`, else a `[n, k]` checkpoint-order one.
fn packed_iq4_stored(
    format: PackedWeightFormat,
    stored_rows: u64,
    stored_cols: u64,
    seed: u32,
    transposed: bool,
) -> PackedWeight {
    let block_elements = format.block_elements();
    let blocks = stored_rows * stored_cols / block_elements;
    let block_bytes = format.block_bytes() as usize;
    let mut bytes = Vec::with_capacity(blocks as usize * block_bytes);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        // f16 between about 2^-12 and 2^-8.
        let exponent = 3 + (next() % 5) as u16;
        let bits = (exponent << 10) | (next() % 1024) as u16;
        bytes.extend(bits.to_le_bytes());
        let first = bytes.len();
        bytes.extend((0..block_bytes - 2).map(|_| (next() % 256) as u8));
        if format == PackedWeightFormat::Q4Zp {
            // Every zero point it may hold, both ends included.
            bytes[first] %= magnetar_provider_api::Q4_ZP_MAX_ZERO_POINT + 1;
            bytes[first + 1] = 0;
        }
    }
    PackedWeight::new(format, stored_rows, stored_cols, transposed, bytes).unwrap()
}

/// The guard on a `Q4Zp` block's reserved byte, held here as well as in
/// `PackedWeight::new` (the Magnetar side, `check_q4_zp_blocks`): a block
/// with byte 3 set is refused before any Kernel reads it, and the same block
/// with that byte zero is accepted. If `check_q4_zp_blocks` stops testing the
/// reserved byte (for instance `|| block[3] != 0` removed), the refusal fails.
#[test]
fn q4_zp_guard_refuses_a_non_zero_reserved_byte() {
    let format = PackedWeightFormat::Q4Zp;
    let weight = packed_iq4(format, 1, 32, 7);
    let mut bytes = weight.bytes().to_vec();
    assert_eq!(bytes[3], 0);
    bytes[3] = 1;
    let Err(error) = PackedWeight::new(format, 1, 32, false, bytes) else {
        panic!("a Q4Zp block with a non-zero reserved byte was accepted");
    };
    assert!(error.contains("reserved"), "{error}");
    assert!(PackedWeight::new(format, 1, 32, false, weight.bytes().to_vec()).is_ok());
}

/// A deterministic packed `IQ1_M` matrix: random quants and sub-block scales,
/// and a small positive f16 `d` spread over the four scale words' top
/// nibbles, as the format stores it.
fn packed_iq1_m(stored_rows: u64, stored_cols: u64, seed: u32) -> PackedWeight {
    let blocks = stored_rows * stored_cols / 256;
    let mut bytes = Vec::with_capacity(blocks as usize * 56);
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..blocks {
        bytes.extend((0..48).map(|_| (next() % 256) as u8));
        // f16 between about 2^-10 and 2^-6.
        let exponent = 5 + (next() % 5) as u16;
        let d_bits = (exponent << 10) | (next() % 1024) as u16;
        for word in 0..4 {
            let low = (next() % 4096) as u16;
            let nibble = (d_bits >> (4 * word)) & 0xF;
            bytes.extend(((nibble << 12) | low).to_le_bytes());
        }
    }
    PackedWeight::new(
        PackedWeightFormat::Iq1M,
        stored_rows,
        stored_cols,
        true,
        bytes,
    )
    .unwrap()
}

/// Packed i-quant weights (`IQ4_NL`, `IQ4_XS` and the IQ2/IQ3 formats),
/// and `Q4_0` and `Q4Zp`, laid out like `IQ4_NL`:
/// downloading or expanding gives
/// back exactly the Runtime's dequantization; with int8 activations their
/// decode matmul (with a residual addend) and gated matmul match the
/// Reference CPU on the rounded activations; without, and for longer
/// matmuls, they match it on the f32 activations.
#[test]
fn iq_packed_matmuls_match_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64);
    for format in [
        PackedWeightFormat::Iq4Nl,
        PackedWeightFormat::Q4_0,
        PackedWeightFormat::Q4Zp,
        // Strata's `Q2_0`, read as the `Q4_0` it expands to.
        PackedWeightFormat::Q2_0,
        PackedWeightFormat::Iq4Xs,
        PackedWeightFormat::Iq2Xxs,
        PackedWeightFormat::Iq2Xs,
        PackedWeightFormat::Iq2S,
        PackedWeightFormat::Iq3Xxs,
        PackedWeightFormat::Iq3S,
    ] {
        let packed = packed_iq4(format, n, k, 61);
        let up = packed_iq4(format, n, k, 62);
        let dense = packed.dequantize();
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        let up_weight = kernels.upload_packed_weight(&up).unwrap();
        assert_eq!(weight.shape, vec![k, n]);
        assert_eq!(download(&kernels, &weight).data, dense.data, "{format:?}");
        assert_eq!(
            download(&kernels, &kernels.expand(&weight).unwrap()).data,
            dense.data
        );
        for int8 in [true, false] {
            kernels.set_int8_activations(int8_mode(int8));
            for m in [1_u64, 3, 9, 65] {
                let a = activations(m, k, m as u32 + 90);
                let seen = if int8 && m <= 64 {
                    int8_rounded(&a)
                } else {
                    a.clone()
                };
                let a_dev = upload(&kernels, &a);
                let residual = activations(m, n, 91);
                let expected = magnetar_provider_cpu::add(
                    &magnetar_provider_cpu::matmul(&seen, &dense, false, false).unwrap(),
                    &residual,
                )
                .unwrap();
                let actual = kernels
                    .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
                    .unwrap();
                assert_close_relative(&download(&kernels, &actual), &expected);
                let expected = magnetar_provider_cpu::mul(
                    &magnetar_provider_cpu::silu(
                        &magnetar_provider_cpu::matmul(&seen, &dense, false, false).unwrap(),
                    ),
                    &magnetar_provider_cpu::matmul(&seen, &up.dequantize(), false, false).unwrap(),
                )
                .unwrap();
                let actual = kernels
                    .gated_matmul(&a_dev, &weight, &up_weight, false, false)
                    .unwrap();
                assert_close_relative(&download(&kernels, &actual), &expected);
            }
        }
    }
    kernels.set_int8_activations(int8_mode(false));
}

/// A checkpoint-order `[n, k]` weight (stored untransposed, read as `bᵀ`, the
/// gated-delta mixer's projections) is read packed like its
/// transposed-storage twin: with int8 activations the projection matches
/// the Reference CPU on the rounded activations, without them (and for
/// longer matmuls) on the f32 activations.
#[test]
fn packed_checkpoint_order_projections_match_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 97 columns do not align for the Tensor Cores (the projection Kernel
    // takes the long prompts), 128 do (the weight is read transposed there).
    for (k, n) in [(1024_u64, 97_u64), (1024, 128)] {
        let mut weights = vec![
            ("Q8_0".to_string(), packed_q8(n, k, false, 81)),
            ("Q4_K".to_string(), packed_q4k(n, k, false, 82)),
            ("Q6_K".to_string(), packed_q6k(n, k, false, 83)),
        ];
        for format in [
            PackedWeightFormat::Iq4Nl,
            PackedWeightFormat::Q4_0,
            PackedWeightFormat::Q4Zp,
            PackedWeightFormat::Iq4Xs,
            PackedWeightFormat::Iq2S,
            PackedWeightFormat::Iq3S,
        ] {
            weights.push((
                format!("{format:?}"),
                packed_iq4_stored(format, n, k, 84, false),
            ));
        }
        for (name, packed) in weights {
            let dense = packed.dequantize();
            assert_eq!(dense.shape, vec![n, k], "{name}");
            let weight = kernels.upload_packed_weight(&packed).unwrap();
            assert!(weight.is_q8(), "{name}");
            assert_eq!(weight.shape, vec![n, k], "{name}");
            for int8 in [true, false] {
                kernels.set_int8_activations(int8_mode(int8));
                for m in [1_u64, 3, 9, 65] {
                    let a = activations(m, k, m as u32 + 190);
                    let seen = if int8 && m <= 64 {
                        int8_rounded(&a)
                    } else {
                        a.clone()
                    };
                    let expected =
                        magnetar_provider_cpu::matmul(&seen, &dense, false, true).unwrap();
                    let actual = kernels
                        .matmul(&upload(&kernels, &a), &weight, false, true)
                        .unwrap();
                    assert_close_relative(&download(&kernels, &actual), &expected);
                }
            }
        }
    }
    kernels.set_int8_activations(int8_mode(false));
}

/// A packed checkpoint-order weight over a long prompt read as the int8 codes it is made of
/// (`project_int8`): each format it takes gives the Reference CPU's product of the weight's
/// dequantization with the prompt's activations rounded to int8 a run of 32 (to float rounding),
/// on every tile, the tiles agreeing bit for bit; a weight it does not read (runs of several
/// scales, stored transposed), and a prompt too short for it, are declined with nothing launched.
#[test]
fn int8_projections_read_a_packed_weight_as_its_codes() {
    use crate::kernels::Int8Tile;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // 97 columns end inside a tile; 1,024 values are four super-blocks of a row.
    let (k, n) = (1024_u64, 97_u64);
    for format in [
        PackedWeightFormat::Iq4Nl,
        PackedWeightFormat::Q4_0,
        PackedWeightFormat::Q4Zp,
        PackedWeightFormat::Iq4Xs,
        PackedWeightFormat::Iq2Xxs,
        PackedWeightFormat::Iq3Xxs,
        PackedWeightFormat::Iq3S,
    ] {
        let packed = packed_iq4_stored(format, n, k, 95, false);
        let dense = packed.dequantize();
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        for m in [65_u64, 100, 300] {
            let a = activations(m, k, m as u32 + 195);
            let expected =
                magnetar_provider_cpu::matmul(&int8_rounded(&a), &dense, false, true).unwrap();
            let a_dev = upload(&kernels, &a);
            let mut first: Option<HostTensor> = None;
            for tile in Int8Tile::ALL {
                let out = kernels
                    .project_int8(&a_dev, &weight, Some(tile))
                    .unwrap()
                    .unwrap_or_else(|| panic!("{format:?} is read as int8 codes"));
                assert_eq!(out.shape, vec![m, n]);
                let out = download(&kernels, &out);
                assert_close_relative(&out, &expected);
                match &first {
                    Some(first) => assert_eq!(first.data, out.data, "{format:?} {tile:?} m {m}"),
                    None => first = Some(out),
                }
            }
        }
    }
    let a = upload(&kernels, &activations(100, k, 196));
    for format in [PackedWeightFormat::Iq2Xs, PackedWeightFormat::Iq2S] {
        let weight = kernels
            .upload_packed_weight(&packed_iq4_stored(format, n, k, 97, false))
            .unwrap();
        assert!(
            kernels
                .project_int8(&a, &weight, Some(Int8Tile::T2x2))
                .unwrap()
                .is_none(),
            "{format:?} has a scale to every 16 values"
        );
    }
    let stored_transposed = kernels
        .upload_packed_weight(&packed_iq4_stored(
            PackedWeightFormat::Iq4Xs,
            n,
            k,
            98,
            true,
        ))
        .unwrap();
    assert!(
        kernels
            .project_int8(&a, &stored_transposed, Some(Int8Tile::T2x2))
            .unwrap()
            .is_none(),
        "a transposed weight's runs lie along the other axis"
    );
    let weight = kernels
        .upload_packed_weight(&packed_iq4_stored(
            PackedWeightFormat::Iq4Xs,
            n,
            k,
            99,
            false,
        ))
        .unwrap();
    let short = upload(&kernels, &activations(64, k, 197));
    assert!(
        kernels
            .project_int8(&short, &weight, Some(Int8Tile::T2x2))
            .unwrap()
            .is_none(),
        "up to 64 rows the packed matmul reads the weight as it is"
    );
}

/// The Device time of the mixers' packed projections at the Qwen4-Exp export's geometry (hidden
/// 2,560, 48 value heads of 128, so a fused qkv of 10,240 channels) for a prompt of 4,032 tokens,
/// by path: the two-bfloat16-term products over the weight dequantized and transposed
/// (`project`), and `project_int8` on each shape of Kernel, with how far the int8 result is from the first
/// (its largest and its RMS difference, against the result's RMS). Not a conformance check: run
/// it with `--ignored --nocapture` on a GPU (the `Kernel timings` workflow does).
#[test]
#[ignore = "GPU timing diagnostic"]
fn int8_projection_prompt_times() {
    use crate::kernels::Int8Tile;
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, value_width, channels, tokens, repeats) =
        (2560_u64, 6144_u64, 10_240_u64, 4032_u64, 5_u32);
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time = |run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / repeats as f32
    };
    // The export's mixer weights: IQ4_XS for the fused q/k/v and the output, IQ3_S for the gate.
    for (name, format, n, k) in [
        ("qkv", PackedWeightFormat::Iq4Xs, channels, hidden),
        ("gate", PackedWeightFormat::Iq3S, value_width, hidden),
        ("output", PackedWeightFormat::Iq4Xs, hidden, value_width),
    ] {
        let weight = kernels
            .upload_packed_weight(&packed_iq4_stored(format, n, k, 401, false))
            .unwrap();
        let a = upload(&kernels, &activations(tokens, k, 402));
        let reference = download(&kernels, &kernels.project(&a, &weight).unwrap());
        let rms = |values: &[f32]| {
            (values.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / values.len() as f64).sqrt()
        };
        let base_ms = time(&|| {
            kernels.project(&a, &weight).unwrap();
        });
        eprintln!(
            "{name} [{tokens}, {k}] x [{n}, {k}] {format:?}: two bf16 terms {base_ms:.2} ms ({:.1} TFLOPs)",
            2.0 * (tokens * n * k) as f64 / f64::from(base_ms) / 1e9
        );
        for tile in Int8Tile::ALL {
            let ms = time(&|| {
                kernels
                    .project_int8(&a, &weight, Some(tile))
                    .unwrap()
                    .unwrap();
            });
            let out = download(
                &kernels,
                &kernels
                    .project_int8(&a, &weight, Some(tile))
                    .unwrap()
                    .unwrap(),
            );
            let differences: Vec<f32> = out
                .data
                .iter()
                .zip(&reference.data)
                .map(|(a, b)| a - b)
                .collect();
            let largest = differences.iter().fold(0.0_f32, |max, d| max.max(d.abs()));
            eprintln!(
                "  int8 {tile:?}: {ms:.2} ms ({:.1} TOPs), difference max {largest:.4} rms {:.5} of an rms {:.4}",
                2.0 * (tokens * n * k) as f64 / f64::from(ms) / 1e9,
                rms(&differences),
                rms(&reference.data)
            );
        }
    }
}

/// The bytes of a test expert table.
#[derive(Debug)]
struct TestExpertBytes(Vec<u8>);

impl magnetar_provider_api::ExpertBytes for TestExpertBytes {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let start = offset as usize;
        out.copy_from_slice(&self.0[start..start + out.len()]);
        Ok(())
    }

    fn prefetch(&self, _spans: &[(u64, u64)]) {}
}

/// The tables and dense stacks of the expert-table tests: `IQ2_S` gate and up
/// and `Q2_0` down experts, eight of width 64 over a hidden width of 256.
#[allow(clippy::type_complexity)]
pub(crate) fn moe_test_setup() -> (
    u64,
    u64,
    u64,
    u64,
    [magnetar_provider_api::ExpertTable; 3],
    [HostTensor; 3],
    [magnetar_core::TensorResourceId; 3],
) {
    moe_test_setup_with(PackedWeightFormat::Iq2S)
}

/// [`moe_test_setup`] with the gate and up experts in `gate_up`'s format
/// (`IQ2_S`, or `IQ1_M`, the export's third gate/up format).
#[allow(clippy::type_complexity)]
fn moe_test_setup_with(
    gate_up: PackedWeightFormat,
) -> (
    u64,
    u64,
    u64,
    u64,
    [magnetar_provider_api::ExpertTable; 3],
    [HostTensor; 3],
    [magnetar_core::TensorResourceId; 3],
) {
    moe_test_setup_shaped(gate_up, PackedWeightFormat::Q2_0, 64)
}

/// [`moe_test_setup_with`] with the down experts' format and the experts'
/// width chosen: a width of 256, the hidden width, makes the experts square,
/// and with one format for all three matrices they share one arena class.
#[allow(clippy::type_complexity)]
fn moe_test_setup_shaped(
    gate_up: PackedWeightFormat,
    down: PackedWeightFormat,
    inter: u64,
) -> (
    u64,
    u64,
    u64,
    u64,
    [magnetar_provider_api::ExpertTable; 3],
    [HostTensor; 3],
    [magnetar_core::TensorResourceId; 3],
) {
    moe_test_setup_sized(gate_up, down, inter, 8, 2)
}

/// [`moe_test_setup_shaped`] with `experts` experts and a `top_k` the layer routes to.
pub(crate) fn moe_test_setup_sized(
    gate_up: PackedWeightFormat,
    down: PackedWeightFormat,
    inter: u64,
    experts: u64,
    top_k: u64,
) -> (
    u64,
    u64,
    u64,
    u64,
    [magnetar_provider_api::ExpertTable; 3],
    [HostTensor; 3],
    [magnetar_core::TensorResourceId; 3],
) {
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::ExpertTable;
    let hidden = 256_u64;
    // The experts' matrices, packed: gate and up `[inter, hidden]` stored
    // (logically `[hidden, inter]`), down `[hidden, inter]` stored.
    let gate_up_weight = |seed: u32| {
        if gate_up == PackedWeightFormat::Iq1M {
            packed_iq1_m(inter, hidden, seed)
        } else {
            packed_iq4(gate_up, inter, hidden, seed)
        }
    };
    let gates: Vec<PackedWeight> = (0..experts)
        .map(|e| gate_up_weight(200 + e as u32))
        .collect();
    let ups: Vec<PackedWeight> = (0..experts)
        .map(|e| gate_up_weight(300 + e as u32))
        .collect();
    let downs: Vec<PackedWeight> = (0..experts)
        .map(|e| packed_iq4(down, hidden, inter, 400 + e as u32))
        .collect();
    let table = |weights: &[PackedWeight], format, rows, cols| {
        let bytes: Vec<u8> = weights.iter().flat_map(|w| w.bytes().to_vec()).collect();
        ExpertTable::new(
            std::sync::Arc::new(TestExpertBytes(bytes)),
            format,
            experts,
            rows,
            cols,
        )
        .unwrap()
    };
    let gate_table = table(&gates, gate_up, inter, hidden);
    let up_table = table(&ups, gate_up, inter, hidden);
    let down_table = table(&downs, down, hidden, inter);
    // The dense stacks: expert `e` owns columns `[e * width, (e + 1) * width)`.
    let stack = |weights: &[PackedWeight], rows: u64, width: u64| {
        let dense: Vec<HostTensor> = weights.iter().map(PackedWeight::dequantize).collect();
        let mut data = Vec::new();
        for row in 0..rows as usize {
            for matrix in &dense {
                data.extend_from_slice(&matrix.data[row * width as usize..][..width as usize]);
            }
        }
        HostTensor::new(vec![rows, experts * width], data).unwrap()
    };
    let (gate_dense, up_dense, down_dense) = (
        stack(&gates, hidden, inter),
        stack(&ups, hidden, inter),
        stack(&downs, inter, hidden),
    );
    let ids = [
        TensorResourceId::new("test-gate-table"),
        TensorResourceId::new("test-up-table"),
        TensorResourceId::new("test-down-table"),
    ];
    (
        hidden,
        inter,
        experts,
        top_k,
        [gate_table, up_table, down_table],
        [gate_dense, up_dense, down_dense],
        ids,
    )
}

/// A ring of 48 raw buffers (three waves in flight), one of 16 (a wave) and the default of 64 run the
/// arena alike: the
/// experts of every call, over an arena small enough to evict on each, match the shared semantics.
#[test]
fn a_longer_ring_runs_the_arena_the_same() {
    use magnetar_provider_api::operator_semantics::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let [gate_dense, up_dense, down_dense] = dense;
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    // `0` is the default ring (not set).
    for ring in [16_usize, 48, 7, 0] {
        let mut cache = crate::kernels::ExpertCache::with_arena_budget(1);
        if ring != 0 {
            cache = cache.with_ring(ring);
        }
        cache.plan_arena(tables.iter().map(|(_, table)| *table));
        for (tokens, normalize) in [(1_u64, true), (9, false), (3, true), (9, true)] {
            let h = activations(tokens, hidden, 81);
            let logits = activations(tokens, experts, 82);
            let routing = MoeRouting {
                experts,
                top_k,
                normalize,
            };
            let expected =
                moe_experts(&h, &logits, [&gate_dense, &up_dense, &down_dense], routing).unwrap();
            let actual = kernels
                .moe_experts_tables(&mut cache, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap();
            let actual = download(&kernels, &actual);
            let scale = expected
                .data
                .iter()
                .fold(1.0_f32, |max, value| max.max(value.abs()));
            for (a, e) in actual.data.iter().zip(&expected.data) {
                assert!(
                    (a - e).abs() <= 3e-2 * scale,
                    "ring {ring}, {tokens} tokens: {a} vs {e} (scale {scale})"
                );
            }
        }
        let stats = cache.stats();
        assert!(
            stats.misses > 0 && stats.evictions > 0,
            "ring {ring}: {stats:?}"
        );
    }
}

/// An offered ranking seeds the arena through the Provider, on the single-GPU Provider and on the
/// multi-GPU one: nothing before the tables are loaded or with the switch off (the default), the
/// three matrices of each ranked pair with it on, and nothing more when the same ranking is offered
/// again.
#[test]
fn an_offered_ranking_seeds_the_arena_only_with_the_switch_on() {
    use magnetar_provider_api::{ExpertRanking, Provider, ProviderTuning};
    use std::collections::BTreeMap;
    let single = CudaProvider::new();
    let multi = crate::multi::CudaMultiProvider::for_devices(&[0], "magnetar:provider/cuda-test");
    let (Some(one), Some(several)) = (single.cuda_executor(), multi.executor()) else {
        eprintln!("skipped: no CUDA-capable Device");
        return;
    };
    let check = |provider: &dyn Provider, seeded: &dyn Fn() -> u64| {
        let executor = provider.execution_api().unwrap();
        let api = provider
            .expert_popularity_api()
            .expect("an available CUDA Provider takes an expert ranking");
        let (_, _, experts, _, tables, _, _) = moe_test_setup();
        let experts = u32::try_from(experts).unwrap();
        let ids = ["gate", "up", "down"].map(|table| {
            let name = format!("model.layers.0.moe.experts_{table}_proj");
            magnetar_core::TensorResourceId::new(name)
        });
        // The tables are layer 0's; the ranking also names a layer with none.
        let pairs = vec![1, 1 << 16, 0];
        let ranking = ExpertRanking::new(2, experts, pairs, "test".to_owned()).unwrap();
        let apply = |on: &'static str| {
            let tuning = ProviderTuning::resolve(
                "cuda",
                &crate::tuning::declarations(),
                &BTreeMap::new(),
                &move |variable: &str| {
                    (variable == "MAGNETAR_CUDA_EXPERT_PRIORS").then(|| on.to_owned())
                },
            )
            .unwrap();
            executor.apply_tuning(&tuning).unwrap();
        };
        apply("1");
        api.offer_expert_ranking(&ranking).unwrap();
        assert_eq!(seeded(), 0, "no expert table is loaded yet");
        for (id, table) in ids.into_iter().zip(tables) {
            executor.write_expert_table(id, table).unwrap();
        }
        apply("0");
        api.offer_expert_ranking(&ranking).unwrap();
        assert_eq!(seeded(), 0, "the switch is off");
        apply("1");
        api.offer_expert_ranking(&ranking).unwrap();
        assert_eq!(seeded(), 6, "two pairs of the layer, three matrices each");
        api.offer_expert_ranking(&ranking).unwrap();
        assert_eq!(seeded(), 6, "the arena holds them already");
    };
    check(&single, &|| one.expert_cache_stats().seeded);
    check(&multi, &|| {
        several.expert_cache_stats().iter().map(|s| s.seeded).sum()
    });
}

/// An arena seeded by rank holds the pairs of the ranking within its free slots, evicts nothing to
/// do it, is seeded only once for a pair, and runs the experts to the same values, bit for bit, as
/// an arena that was not seeded: the ranking is a hint.
#[test]
fn an_arena_seeded_by_rank_holds_the_ranked_pairs_and_runs_the_same() {
    use crate::kernels::{ExpertCache, ExpertSeed};
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::operator_semantics::MoeRouting;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, _ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let (gate_table, up_table, down_table) = (
        Arc::new(gate_table),
        Arc::new(up_table),
        Arc::new(down_table),
    );
    let ids = |layer: u32| {
        [
            TensorResourceId::new(format!("model.layers.{layer}.moe.experts_gate_proj")),
            TensorResourceId::new(format!("model.layers.{layer}.moe.experts_up_proj")),
            TensorResourceId::new(format!("model.layers.{layer}.moe.experts_down_proj")),
        ]
    };
    let tables = |layer: u32| {
        let [gate, up, down] = ids(layer);
        [
            (gate, gate_table.clone()),
            (up, up_table.clone()),
            (down, down_table.clone()),
        ]
    };
    let layers: BTreeMap<u32, crate::kernels::LayerTables> =
        (0..3).map(|layer| (layer, tables(layer))).collect();
    let by_ref = |layer: u32| {
        let [gate, up, down] = &layers[&layer];
        [(&gate.0, &*gate.1), (&up.0, &*up.1), (&down.0, &*down.1)]
    };
    let plan = |cache: &mut ExpertCache, count: usize| {
        let all: Vec<&_> = (0..count)
            .flat_map(|_| [&*gate_table, &*up_table, &*down_table])
            .collect();
        cache.plan_arena(all.into_iter());
    };
    let pair = |layer: u32, expert: u32| layer << 16 | expert;

    // Room for three layers: every pair of the ranking fits, and none is evicted to make room.
    let experts_u32 = experts as u32;
    let ranking = vec![
        pair(1, 0),
        pair(0, 1),
        pair(2, 2 % experts_u32),
        pair(0, 3 % experts_u32),
    ];
    let seed = ExpertSeed::new(3, experts_u32, ranking).unwrap();
    let mut seeded = ExpertCache::with_arena_budget(1 << 30);
    plan(&mut seeded, 3);
    let report = seeded.seed_by_rank(&kernels, &seed, &layers).unwrap();
    assert_eq!(report.pairs, 4, "{report:?}");
    assert_eq!(report.matrices, 12, "{report:?}");
    assert_eq!(report.no_slot, 0, "{report:?}");
    assert_eq!(seeded.arena_resident(), 12);
    let stats = seeded.stats();
    assert_eq!((stats.seeded, stats.evictions), (12, 0), "{stats:?}");
    // A pair the arena holds is not read again.
    let again = seeded.seed_by_rank(&kernels, &seed, &layers).unwrap();
    assert_eq!(
        (again.pairs, again.matrices, again.held),
        (0, 0, 4),
        "{again:?}"
    );
    assert_eq!(seeded.stats().seeded, 12);

    // The same values as an arena that was not seeded.
    let mut plain = ExpertCache::with_arena_budget(1 << 30);
    plan(&mut plain, 3);
    for layer in 0..3u32 {
        let routing = MoeRouting {
            experts,
            top_k,
            normalize: layer % 2 == 0,
        };
        let h = activations(9, hidden, 91 + layer);
        let logits = activations(9, experts, 92 + layer);
        let run = |cache: &mut ExpertCache| {
            download(
                &kernels,
                &kernels
                    .moe_experts_tables(
                        cache,
                        &upload(&kernels, &h),
                        &logits,
                        by_ref(layer),
                        routing,
                    )
                    .unwrap(),
            )
        };
        let with = run(&mut seeded);
        let without = run(&mut plain);
        assert_eq!(with.data, without.data, "layer {layer}");
    }

    // An arena planned for one layer has slots for `experts` pairs of the large class: a ranking
    // of two layers' pairs fills them in rank order and leaves the rest out, evicting nothing.
    let mut small = ExpertCache::with_arena_budget(1 << 30);
    plan(&mut small, 1);
    let two_layers: Vec<u32> = (0..experts_u32)
        .flat_map(|expert| [pair(0, expert), pair(1, expert)])
        .collect();
    let seed = ExpertSeed::new(3, experts_u32, two_layers).unwrap();
    let report = small.seed_by_rank(&kernels, &seed, &layers).unwrap();
    assert_eq!(report.pairs, experts, "{report:?}");
    assert_eq!(report.no_slot, experts, "{report:?}");
    assert_eq!(small.stats().evictions, 0);
    kernels.set_int8_activations(int8_mode(false));
}

/// A layer loaded ahead of its router (while the host waits for the logits) is the layer the loop
/// would have read itself: the same values, bit for bit, over three layers of one arena that holds
/// two, so the third's load evicts the first's matrices and never the second's, which the call
/// before it may still be reading; its own call then finds every matrix on the Device.
#[test]
fn a_layer_loaded_ahead_of_its_router_runs_the_same() {
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::operator_semantics::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, _ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let layers: Vec<[TensorResourceId; 3]> = (0..3)
        .map(|layer| {
            [
                TensorResourceId::new(format!("model.layers.{layer}.gate")),
                TensorResourceId::new(format!("model.layers.{layer}.up")),
                TensorResourceId::new(format!("model.layers.{layer}.down")),
            ]
        })
        .collect();
    let tables_of = |layer: usize| {
        [
            (&layers[layer][0], &gate_table),
            (&layers[layer][1], &up_table),
            (&layers[layer][2], &down_table),
        ]
    };
    // An arena of two layers' matrices: planned from two layers' tables.
    let plan = |cache: &mut crate::kernels::ExpertCache| {
        cache.plan_arena(
            [
                &gate_table,
                &up_table,
                &down_table,
                &gate_table,
                &up_table,
                &down_table,
            ]
            .into_iter(),
        )
    };
    let mut ahead = crate::kernels::ExpertCache::with_arena_budget(1 << 30);
    let mut loop_only = crate::kernels::ExpertCache::with_arena_budget(1 << 30);
    plan(&mut ahead);
    plan(&mut loop_only);
    let matrices = experts * 3;
    for layer in 0..3 {
        let routing = MoeRouting {
            experts,
            top_k,
            normalize: layer % 2 == 0,
        };
        let h = activations(9, hidden, 71 + layer as u32);
        let logits = activations(9, experts, 72 + layer as u32);
        let loaded = ahead.preload_layer(&kernels, tables_of(layer)).unwrap();
        assert!(
            loaded,
            "layer {layer} was not loaded ahead: {:?}",
            ahead.stats()
        );
        let before = ahead.stats();
        assert_eq!(
            before.preloaded,
            matrices * (layer as u64 + 1),
            "{before:?}"
        );
        // The third layer's load made room by dropping the first's matrices, and only them.
        let evicted = if layer == 2 { matrices } else { 0 };
        assert_eq!(before.evictions, evicted, "layer {layer}: {before:?}");
        assert_eq!(ahead.arena_resident(), matrices * (layer as u64 + 1).min(2));
        let with = download(
            &kernels,
            &kernels
                .moe_experts_tables(
                    &mut ahead,
                    &upload(&kernels, &h),
                    &logits,
                    tables_of(layer),
                    routing,
                )
                .unwrap(),
        );
        let after = ahead.stats();
        // Its own call read nothing: every lookup of its loop found the matrix on the Device.
        assert_eq!(after.misses, before.misses, "layer {layer}: {after:?}");
        assert!(after.hits > before.hits, "layer {layer}: {after:?}");
        let without = download(
            &kernels,
            &kernels
                .moe_experts_tables(
                    &mut loop_only,
                    &upload(&kernels, &h),
                    &logits,
                    tables_of(layer),
                    routing,
                )
                .unwrap(),
        );
        assert_eq!(with.data, without.data, "layer {layer}");
    }
    // What is loaded again is not: every matrix of the third layer is on the Device.
    assert!(
        !ahead.preload_layer(&kernels, tables_of(2)).unwrap(),
        "a layer already on the Device is not loaded again"
    );
    kernels.set_int8_activations(int8_mode(false));
}

/// The host tier keeps the first matrices the arena reads, for good: an arena that holds two of
/// three layers reads the first layer anew every time round, and with a tier the second round's
/// misses are copies of the host's memory, with the same results as a cache without one.
#[test]
fn a_host_tier_serves_what_the_arena_evicted_with_the_same_results() {
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::operator_semantics::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, _ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let layers: Vec<[TensorResourceId; 3]> = (0..3)
        .map(|layer| {
            [
                TensorResourceId::new(format!("model.layers.{layer}.gate")),
                TensorResourceId::new(format!("model.layers.{layer}.up")),
                TensorResourceId::new(format!("model.layers.{layer}.down")),
            ]
        })
        .collect();
    let tables_of = |layer: usize| {
        [
            (&layers[layer][0], &gate_table),
            (&layers[layer][1], &up_table),
            (&layers[layer][2], &down_table),
        ]
    };
    let plan = |cache: &mut crate::kernels::ExpertCache| {
        cache.plan_arena(
            [
                &gate_table,
                &up_table,
                &down_table,
                &gate_table,
                &up_table,
                &down_table,
            ]
            .into_iter(),
        )
    };
    let mut tiered =
        crate::kernels::ExpertCache::with_arena_budget(1 << 30).with_host_tier(512 << 20);
    let mut plain = crate::kernels::ExpertCache::with_arena_budget(1 << 30).with_host_tier(0);
    plan(&mut tiered);
    plan(&mut plain);
    let matrices = experts * 3;
    let run = |cache: &mut crate::kernels::ExpertCache, layer: usize, round: u32| {
        let routing = MoeRouting {
            experts,
            top_k,
            normalize: layer.is_multiple_of(2),
        };
        let seed = 100 * round + layer as u32;
        let h = activations(9, hidden, 71 + seed);
        let logits = activations(9, experts, 72 + seed);
        download(
            &kernels,
            &kernels
                .moe_experts_tables(
                    cache,
                    &upload(&kernels, &h),
                    &logits,
                    tables_of(layer),
                    routing,
                )
                .unwrap(),
        )
    };
    for round in 0..2u32 {
        for layer in 0..3 {
            // A layer's experts, all of them, loaded ahead as a prompt's are: the arena holds
            // two layers of three and drops the least recently used, so every layer is missing
            // from it when the round comes back to it.
            let before = tiered.stats();
            assert!(
                tiered.preload_layer(&kernels, tables_of(layer)).unwrap(),
                "round {round}, layer {layer}: {:?}",
                tiered.stats()
            );
            let loaded = tiered.stats();
            assert_eq!(loaded.misses - before.misses, matrices, "{loaded:?}");
            if round == 0 {
                // The first round reads every matrix of the files, into the tier.
                assert_eq!(loaded.tier_hits, 0, "{loaded:?}");
                assert_eq!(
                    loaded.tier_admitted - before.tier_admitted,
                    matrices,
                    "{loaded:?}"
                );
                assert!(loaded.bytes_read > before.bytes_read, "{loaded:?}");
            } else {
                // The second finds them all in the tier: no read of the files.
                assert_eq!(
                    loaded.tier_hits - before.tier_hits,
                    matrices,
                    "round 1, layer {layer}: {loaded:?}"
                );
                assert_eq!(loaded.tier_admitted, before.tier_admitted, "{loaded:?}");
                assert_eq!(loaded.bytes_read, before.bytes_read, "{loaded:?}");
            }
            let with = run(&mut tiered, layer, round);
            let without = run(&mut plain, layer, round);
            assert_eq!(with.data, without.data, "round {round}, layer {layer}");
        }
    }
    let tier = tiered.stats();
    assert_eq!(tier.tier_resident, matrices * 3, "{tier:?}");
    assert!(tier.tier_allocated_bytes > 0 && tier.tier_resident_bytes > 0);
    assert_eq!(plain.stats().tier_resident, 0);
    assert_eq!(plain.stats().tier_hits, 0);
    kernels.set_int8_activations(int8_mode(false));
}

/// The arena's ring and the host tier draw their page-locked memory from the Device's budget
/// (`govern-provider-tuning-and-host-memory`, tasks 3.1 and 3.2): both are counted while they live
/// and given back when they go; under a quota with room for the ring and not for the tier, the
/// tier takes no table and the results are a tier-less cache's; under a quota with no room for
/// the ring, nothing is pinned (the arena is not allocated, as when a page-lock fails).
#[test]
fn the_pinned_quota_counts_the_ring_and_the_tier_and_refuses_the_tier_first() {
    use crate::pinned_host::{PinnedAccount, PinnedBudget};
    use magnetar_core::device::DeviceId;
    use magnetar_provider_api::HostMemoryQuota;
    use magnetar_provider_api::operator_semantics::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let device = DeviceId::new("cuda:0");
    let budget = PinnedBudget::new(vec![device.clone()]);
    kernels.set_pinned_account(PinnedAccount::new(std::sync::Arc::clone(&budget), device));
    let bounded = |bytes: u64| {
        budget
            .apply(
                &HostMemoryQuota::new(Some(bytes), std::collections::BTreeMap::new()).unwrap(),
                false,
            )
            .unwrap();
    };
    let cache = |tier: u64| {
        let mut cache =
            crate::kernels::ExpertCache::with_arena_budget(1 << 30).with_host_tier(tier);
        // Two layers' worth of slots: a layer is preloaded only when the arena holds two.
        cache.plan_arena(tables.iter().chain(tables.iter()).map(|(_, table)| *table));
        cache
    };
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let h = activations(9, hidden, 81);
    let logits = activations(9, experts, 82);
    let run = |cache: &mut crate::kernels::ExpertCache| {
        download(
            &kernels,
            &kernels
                .moe_experts_tables(cache, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap(),
        )
    };
    // Without a tier, the ring alone is counted, in whole pages of each of its buffers.
    let mut ringed = cache(0);
    assert!(ringed.preload_layer(&kernels, tables).unwrap());
    let ring = budget.pinned_total();
    assert!(ring > 0, "the ring is counted");
    assert_eq!(
        ring % crate::pinned_host::PAGE_BYTES,
        0,
        "whole pages: {ring}"
    );
    drop(ringed);
    assert_eq!(budget.pinned_total(), 0, "given back with the cache");
    // Unbounded: the ring and the tier are counted, and given back with the cache.
    let mut tiered = cache(512 << 20);
    assert!(tiered.preload_layer(&kernels, tables).unwrap());
    let want = run(&mut tiered);
    let stats = tiered.stats();
    assert!(stats.tier_allocated_bytes > 0, "{stats:?}");
    let both = budget.pinned_total();
    assert!(
        both >= ring + stats.tier_allocated_bytes,
        "the tier is counted beside the ring, in whole pages: {both} bytes, a {ring}-byte ring, \
         {stats:?}"
    );
    drop(tiered);
    assert_eq!(budget.pinned_total(), 0, "given back with the cache");
    // Room for the ring alone: the tier takes nothing, the results are the same.
    bounded(ring + 4096);
    let mut squeezed = cache(512 << 20);
    assert!(squeezed.preload_layer(&kernels, tables).unwrap());
    let got = run(&mut squeezed);
    let stats = squeezed.stats();
    assert_eq!(
        (stats.tier_admitted, stats.tier_allocated_bytes),
        (0, 0),
        "{stats:?}"
    );
    assert_eq!(budget.pinned_total(), ring);
    assert_eq!(got.data, want.data);
    drop(squeezed);
    assert_eq!(budget.pinned_total(), 0);
    // No room for the ring: nothing is pinned.
    bounded(4096);
    let mut starved = cache(512 << 20);
    let _ = starved.preload_layer(&kernels, tables);
    assert_eq!(budget.pinned_total(), 0);
    assert_eq!(starved.stats().tier_allocated_bytes, 0);
    kernels.set_int8_activations(int8_mode(false));
}

/// The routed mode's shared words take a page of the Device's budget, the page the quota
/// reserved first when the mode is on; a page the quota has no room for is refused with an error
/// that names the class, and a page is given back with its words.
#[test]
fn the_shared_words_take_the_page_the_quota_reserved_first() {
    use crate::error::CudaErrorCode;
    use crate::kernels::HostSignal;
    use crate::pinned_host::{PAGE_BYTES, PinnedAccount, PinnedBudget, SIGNAL_CLASS};
    use magnetar_core::device::DeviceId;
    use magnetar_provider_api::HostMemoryQuota;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let device = DeviceId::new("cuda:0");
    let budget = PinnedBudget::new(vec![device.clone()]);
    kernels.set_pinned_account(PinnedAccount::new(std::sync::Arc::clone(&budget), device));
    budget
        .apply(
            &HostMemoryQuota::new(Some(PAGE_BYTES), std::collections::BTreeMap::new()).unwrap(),
            true,
        )
        .unwrap();
    assert_eq!(budget.pinned_total(), PAGE_BYTES, "reserved first");
    let words = HostSignal::new(&kernels).expect("the page reserved for them");
    assert_eq!(budget.pinned_total(), PAGE_BYTES, "not counted twice");
    let refused = HostSignal::new(&kernels)
        .err()
        .expect("no room for a second page");
    assert_eq!(refused.code, CudaErrorCode::HostMemoryQuota);
    assert!(refused.detail.contains(SIGNAL_CLASS), "{}", refused.detail);
    drop(words);
    assert_eq!(budget.pinned_total(), 0);
}

/// The Device runs out of memory with the arena allocated (a long prompt's activations): the arena
/// is given back whole, and the next lookups allocate it again and read the experts anew, with the
/// results the shared semantics give.
#[test]
fn an_arena_given_back_under_memory_pressure_is_allocated_again() {
    use magnetar_provider_api::operator_semantics::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let [gate_dense, up_dense, down_dense] = dense;
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let mut cache = crate::kernels::ExpertCache::with_arena_budget(1 << 30);
    cache.plan_arena(tables.iter().map(|(_, table)| *table));
    assert_eq!(cache.release_arena("a test"), 0, "no arena yet");
    let run = |cache: &mut crate::kernels::ExpertCache, tokens: u64, seed: u32| {
        let h = activations(tokens, hidden, seed);
        let logits = activations(tokens, experts, seed + 1);
        let routing = MoeRouting {
            experts,
            top_k,
            normalize: true,
        };
        let expected =
            moe_experts(&h, &logits, [&gate_dense, &up_dense, &down_dense], routing).unwrap();
        let actual = kernels
            .moe_experts_tables(cache, &upload(&kernels, &h), &logits, tables, routing)
            .unwrap();
        let actual = download(&kernels, &actual);
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (a, e) in actual.data.iter().zip(&expected.data) {
            assert!(
                (a - e).abs() <= 3e-2 * scale,
                "{tokens} tokens: {a} vs {e} (scale {scale})"
            );
        }
    };
    run(&mut cache, 1, 91);
    run(&mut cache, 9, 93);
    assert!(cache.arena_resident() > 0);
    let held = cache.stats().resident_bytes;
    assert!(held > 0);
    assert_eq!(cache.release_arena("a test"), held);
    let stats = cache.stats();
    assert_eq!(stats.resident, 0, "{stats:?}");
    assert_eq!(stats.resident_bytes, 0, "{stats:?}");
    assert_eq!(stats.pressure_releases, 1, "{stats:?}");
    assert_eq!(stats.pressure_released_bytes, held, "{stats:?}");
    assert_eq!(cache.release_arena("a test"), 0, "given back once");
    // The next lookups allocate it again (with the larger reserve): the experts are read anew.
    let misses = cache.stats().misses;
    run(&mut cache, 1, 91);
    run(&mut cache, 9, 95);
    let stats = cache.stats();
    assert!(stats.misses > misses, "{stats:?}");
    assert!(cache.arena_resident() > 0);
}

/// The multi-GPU executor stores a layer's expert tables on the member that
/// holds the layer's weights, and reads each member's cache counts.
#[test]
fn the_multi_gpu_executor_stores_expert_tables_on_its_members() {
    use magnetar_provider_api::{ExpertTableWrite, Provider};
    let provider =
        crate::multi::CudaMultiProvider::for_devices(&[0], "magnetar:provider/cuda-test");
    let Some(executor) = provider.executor() else {
        eprintln!("skipped: no CUDA-capable Device");
        return;
    };
    let api = provider.execution_api().expect("the execution API");
    assert!(api.reads_expert_tables());
    let (_, _, _, _, [gate_table, ..], _, ids) = moe_test_setup();
    let written = api.write_expert_table(ids[0].clone(), gate_table).unwrap();
    assert_eq!(written, ExpertTableWrite::Stored);
    assert_eq!(executor.expert_cache_stats().len(), 1);
    executor.reset_expert_cache_stats();
}

/// `moe-experts` over expert tables (`support-qwen38-flash-next`, task 4.2):
/// the experts read from packed tables (`IQ2_S` gate and up, `Q2_0` down,
/// the formats of the export) through the cache match the dense Reference on
/// the dequantized weights, for one token and several, with a budget that
/// keeps every expert and one that holds hardly one (so every call evicts);
/// a second call over the same experts finds them on the Device.
#[test]
fn moe_experts_over_expert_tables_match_the_dense_reference() {
    use magnetar_provider_api::operator_semantics::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], dense, ids) =
        moe_test_setup();
    let [gate_dense, up_dense, down_dense] = dense;
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    for (budget, evicts) in [(1_u64 << 30, false), (20_000, true)] {
        let mut cache = crate::kernels::ExpertCache::with_budget(budget);
        for (tokens, normalize) in [(1_u64, true), (3, false), (9, true)] {
            let h = activations(tokens, hidden, 71);
            let logits = activations(tokens, experts, 72);
            let routing = MoeRouting {
                experts,
                top_k,
                normalize,
            };
            let expected =
                moe_experts(&h, &logits, [&gate_dense, &up_dense, &down_dense], routing).unwrap();
            let actual = kernels
                .moe_experts_tables(&mut cache, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap();
            assert_close_relative(&download(&kernels, &actual), &expected);
        }
        let stats = cache.stats();
        assert!(stats.misses > 0 && stats.experts_run > 0, "{stats:?}");
        assert_eq!(stats.evictions > 0, evicts, "budget {budget}: {stats:?}");
        // What was evicted lends its memory to the next miss of its geometry.
        assert_eq!(stats.recycled > 0, evicts, "budget {budget}: {stats:?}");
        if !evicts {
            // Every expert the calls chose is on the Device now.
            cache.reset_stats();
            let h = activations(9, hidden, 71);
            let logits = activations(9, experts, 72);
            let routing = MoeRouting {
                experts,
                top_k,
                normalize: true,
            };
            kernels
                .moe_experts_tables(&mut cache, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap();
            let stats = cache.stats();
            assert_eq!(stats.misses, 0, "{stats:?}");
            assert!(stats.hits > 0, "{stats:?}");
            // The Device runs out of memory: the cache gives it back (all of
            // it here, a release gives at least 512 MiB) and keeps nothing.
            let held = cache.stats().resident_bytes;
            assert!(held > 0);
            assert_eq!(cache.release(1, "a test"), held);
            let stats = cache.stats();
            assert_eq!(stats.resident, 0, "{stats:?}");
            assert_eq!(stats.pressure_releases, 1, "{stats:?}");
            assert_eq!(stats.budget_bytes, 0, "{stats:?}");
        }
    }
}

/// `moe-experts` over expert tables on the arena (`support-qwen38-flash-next`,
/// task 4.2): the experts of the same tables run through one allocation of
/// slots, filled by a page-locked copy and an unpacking Kernel, and read by the
/// int8 Kernels, against the dense Reference (the activations are quantized to
/// int8 twice, so the match is within the quantization's error), with an arena
/// that holds every matrix and one that holds a handful (so every call
/// evicts); a second call over the same experts finds them in their slots.
#[test]
fn moe_experts_over_expert_tables_run_on_the_arena() {
    moe_experts_run_on_the_arena(PackedWeightFormat::Iq2S);
}

/// The same with the gate and up experts in `IQ1_M` (the export's three
/// 1-bit layers): 56-byte blocks read as they are, their `d` assembled by the
/// unpacking Kernel, the sign of every group's `+-0.125` offset applied to
/// the sum of its activations.
#[test]
fn moe_experts_over_iq1_m_tables_run_on_the_arena() {
    moe_experts_run_on_the_arena(PackedWeightFormat::Iq1M);
}

fn moe_experts_run_on_the_arena(gate_up: PackedWeightFormat) {
    moe_experts_run_on_the_arena_shaped(gate_up, PackedWeightFormat::Q2_0, 64);
}

/// Square experts (the width is the hidden width) of one format share one
/// arena class between gate, up and down: three slots an expert, not two.
/// They are not run together (the Kernels group `Q2_0` downs only), and an
/// arena of the fewest slots must still hold a group of them.
#[test]
fn moe_experts_of_one_square_format_run_on_the_arena() {
    moe_experts_run_on_the_arena_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Iq2S, 256);
}

/// One token whose experts are some on the Device and some not: the resident ones launch first,
/// the host reads the others' matrices, and the two launches add into the same output. The
/// result is the Reference's and the experts-in-router-order launch's, whichever expert was
/// already there.
#[test]
fn moe_experts_with_resident_and_missing_experts_launch_the_resident_first() {
    use magnetar_provider_api::operator_semantics::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let [gate_dense, up_dense, down_dense] = dense;
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    // The experts the router picks: the two highest logits.
    let choosing = |first: usize, second: usize| {
        let mut logits = vec![0.0_f32; experts as usize];
        logits[first] = 5.0;
        logits[second] = 4.0;
        HostTensor::new([1, experts], logits).unwrap()
    };
    let h = activations(1, hidden, 91);
    let mut first = crate::kernels::ExpertCache::with_arena_budget(1 << 30).hits_first(true);
    first.plan_arena(tables.iter().map(|(_, table)| *table));
    let mut in_order = crate::kernels::ExpertCache::with_arena_budget(1 << 30).hits_first(false);
    in_order.plan_arena(tables.iter().map(|(_, table)| *table));
    // Experts 0 and 1 (all misses: one launch), then 1 and 2 (1 resident, 2 missing: two
    // launches), then 2 and 3 (2 resident), then 5 and 6 (none), then 1 and 6 (both resident).
    for (call, (a, b)) in [(0, 1), (1, 2), (2, 3), (5, 6), (1, 6)]
        .into_iter()
        .enumerate()
    {
        let logits = choosing(a, b);
        let expected =
            moe_experts(&h, &logits, [&gate_dense, &up_dense, &down_dense], routing).unwrap();
        let actual = download(
            &kernels,
            &kernels
                .moe_experts_tables(&mut first, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap(),
        );
        let apart = download(
            &kernels,
            &kernels
                .moe_experts_tables(
                    &mut in_order,
                    &upload(&kernels, &h),
                    &logits,
                    tables,
                    routing,
                )
                .unwrap(),
        );
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, ((got, same), want)) in actual
            .data
            .iter()
            .zip(&apart.data)
            .zip(&expected.data)
            .enumerate()
        {
            assert!(
                (got - want).abs() <= 3e-2 * scale,
                "call {call}, experts {a} and {b}, index {index}: {got} vs {want} (scale {scale})"
            );
            assert!(
                (got - same).abs() <= 1e-4 * scale,
                "call {call}, experts {a} and {b}, index {index}: {got} against the router's order {same}"
            );
        }
    }
    // Call 1 and call 2 had one resident and one missing expert each.
    let stats = first.stats();
    assert_eq!(stats.grouped_calls, 5, "{stats:?}");
    assert_eq!(stats.hits_first_calls, 2, "{stats:?}");
    assert_eq!(
        in_order.stats().hits_first_calls,
        0,
        "{:?}",
        in_order.stats()
    );
    assert_eq!(stats.experts_run, 10, "{stats:?}");
    kernels.set_int8_activations(int8_mode(false));
}

fn moe_experts_run_on_the_arena_shaped(
    gate_up: PackedWeightFormat,
    down: PackedWeightFormat,
    inter: u64,
) {
    let groupable = down == PackedWeightFormat::Q2_0;
    use magnetar_provider_api::operator_semantics::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], dense, ids) =
        moe_test_setup_shaped(gate_up, down, inter);
    let [gate_dense, up_dense, down_dense] = dense;
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let close = |actual: &HostTensor, expected: &HostTensor, what: &str| {
        assert_eq!(actual.shape, expected.shape, "{what}");
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (a - e).abs() <= 3e-2 * scale,
                "{what}, index {index}: {a} vs {e} (scale {scale})"
            );
        }
    };
    for (budget, evicts) in [(1_u64 << 30, false), (1, true)] {
        let mut cache = crate::kernels::ExpertCache::with_arena_budget(budget);
        cache.plan_arena(tables.iter().map(|(_, table)| *table));
        for (tokens, normalize) in [(1_u64, true), (3, false), (9, true)] {
            let h = activations(tokens, hidden, 71);
            let logits = activations(tokens, experts, 72);
            let routing = MoeRouting {
                experts,
                top_k,
                normalize,
            };
            let expected =
                moe_experts(&h, &logits, [&gate_dense, &up_dense, &down_dense], routing).unwrap();
            let actual = kernels
                .moe_experts_tables(&mut cache, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap();
            close(
                &download(&kernels, &actual),
                &expected,
                &format!("{gate_up:?}, {tokens} tokens, arena {budget}"),
            );
        }
        let stats = cache.stats();
        assert!(stats.misses > 0 && stats.experts_run > 0, "{stats:?}");
        assert_eq!(stats.evictions > 0, evicts, "arena {budget}: {stats:?}");
        // The one-token call ran its experts together, where the forms allow.
        assert_eq!(stats.grouped_calls > 0, groupable, "{gate_up:?}: {stats:?}");
        // Every matrix went through the arena's slots, none through the
        // cache of buffers.
        assert!(cache.arena_resident() > 0, "{gate_up:?}: {stats:?}");
        assert_eq!(cache.arena_resident(), stats.resident, "{stats:?}");
        if !evicts {
            cache.reset_stats();
            let h = activations(9, hidden, 71);
            let logits = activations(9, experts, 72);
            let routing = MoeRouting {
                experts,
                top_k,
                normalize: true,
            };
            kernels
                .moe_experts_tables(&mut cache, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap();
            let stats = cache.stats();
            assert_eq!(stats.misses, 0, "{stats:?}");
            assert!(stats.hits > 0, "{stats:?}");
        }
    }
    // One token's experts together, against the same experts one by one:
    // the same arithmetic, so the same values to rounding.
    for normalize in [true, false] {
        if !groupable {
            break;
        }
        let h = activations(1, hidden, 81);
        let logits = activations(1, experts, 82);
        let routing = MoeRouting {
            experts,
            top_k,
            normalize,
        };
        let mut grouped = crate::kernels::ExpertCache::with_arena_budget(1 << 30);
        grouped.plan_arena(tables.iter().map(|(_, table)| *table));
        let mut single = crate::kernels::ExpertCache::with_arena_budget(1 << 30).per_expert();
        single.plan_arena(tables.iter().map(|(_, table)| *table));
        let together = download(
            &kernels,
            &kernels
                .moe_experts_tables(
                    &mut grouped,
                    &upload(&kernels, &h),
                    &logits,
                    tables,
                    routing,
                )
                .unwrap(),
        );
        let apart = download(
            &kernels,
            &kernels
                .moe_experts_tables(&mut single, &upload(&kernels, &h), &logits, tables, routing)
                .unwrap(),
        );
        assert_eq!(grouped.stats().grouped_calls, 1, "{gate_up:?}");
        assert_eq!(single.stats().grouped_calls, 0, "{gate_up:?}");
        let scale = apart.data.iter().fold(1.0_f32, |max, v| max.max(v.abs()));
        for (index, (a, b)) in together.data.iter().zip(&apart.data).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * scale,
                "{gate_up:?}, normalize {normalize}, index {index}: {a} vs {b} (scale {scale})"
            );
        }
    }
    kernels.set_int8_activations(int8_mode(false));
}

/// Packed `Q2_K` and `Q3_K` weights: downloading or expanding gives back
/// exactly the Runtime's dequantization; with int8 activations their
/// decode matmul (with a residual addend) and gated matmul match the
/// Reference CPU on the rounded activations; without, and for longer
/// matmuls, they match it on the f32 activations.
#[test]
fn low_bit_packed_matmuls_match_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64);
    for format in [PackedWeightFormat::Q2K, PackedWeightFormat::Q3K] {
        let packed = packed_low_bit(format, n, k, 51);
        let up = packed_low_bit(format, n, k, 52);
        let dense = packed.dequantize();
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        let up_weight = kernels.upload_packed_weight(&up).unwrap();
        assert_eq!(weight.shape, vec![k, n]);
        assert_eq!(download(&kernels, &weight).data, dense.data, "{format:?}");
        assert_eq!(
            download(&kernels, &kernels.expand(&weight).unwrap()).data,
            dense.data
        );
        for int8 in [true, false] {
            kernels.set_int8_activations(int8_mode(int8));
            for m in [1_u64, 3, 9, 65] {
                let a = activations(m, k, m as u32 + 80);
                let seen = if int8 && m <= 64 {
                    int8_rounded(&a)
                } else {
                    a.clone()
                };
                let a_dev = upload(&kernels, &a);
                let residual = activations(m, n, 81);
                let expected = magnetar_provider_cpu::add(
                    &magnetar_provider_cpu::matmul(&seen, &dense, false, false).unwrap(),
                    &residual,
                )
                .unwrap();
                let actual = kernels
                    .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
                    .unwrap();
                assert_close_relative(&download(&kernels, &actual), &expected);
                let expected = magnetar_provider_cpu::mul(
                    &magnetar_provider_cpu::silu(
                        &magnetar_provider_cpu::matmul(&seen, &dense, false, false).unwrap(),
                    ),
                    &magnetar_provider_cpu::matmul(&seen, &up.dequantize(), false, false).unwrap(),
                )
                .unwrap();
                let actual = kernels
                    .gated_matmul(&a_dev, &weight, &up_weight, false, false)
                    .unwrap();
                assert_close_relative(&download(&kernels, &actual), &expected);
            }
        }
    }
    kernels.set_int8_activations(int8_mode(false));
}

/// `a` as the int8-activation Kernels see it: each 32-value block rounded
/// to `d * round(x / d)`, `d = max |x| / 127`.
fn int8_rounded(a: &HostTensor) -> HostTensor {
    let mut data = a.data.clone();
    for block in data.chunks_mut(32) {
        let amax = block.iter().fold(0.0_f32, |max, x| max.max(x.abs()));
        let d = amax / 127.0;
        for x in block {
            *x = if amax == 0.0 {
                0.0
            } else {
                (*x / d).round_ties_even() * d
            };
        }
    }
    HostTensor::new(a.shape.clone(), data).unwrap()
}

/// With int8 activations on, the packed `Q8_0`, `Q4_K` and `Q6_K` decode
/// matmuls (with a residual addend) and gated matmuls compute the Reference
/// CPU's result on the rounded activations, and longer matmuls are
/// unaffected.
#[test]
fn int8_activation_matmuls_match_reference_cpu_on_rounded_activations() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (k, n) = (1024_u64, 97_u64);
    let weights = [
        packed_q8(n, k, true, 41),
        packed_q4k(n, k, true, 42),
        packed_q6k(n, k, true, 43),
    ];
    let ups = [packed_q8(n, k, true, 44), packed_q4k(n, k, true, 45)];
    for (packed, up) in weights.iter().zip(ups.iter().map(Some).chain([None])) {
        let dense = packed.dequantize();
        let weight = kernels.upload_packed_weight(packed).unwrap();
        for m in [1_u64, 3, 9, 65] {
            let a = activations(m, k, m as u32 + 60);
            let rounded = if m <= 64 { int8_rounded(&a) } else { a.clone() };
            let a_dev = upload(&kernels, &a);
            let residual = activations(m, n, 61);
            let expected = magnetar_provider_cpu::add(
                &magnetar_provider_cpu::matmul(&rounded, &dense, false, false).unwrap(),
                &residual,
            )
            .unwrap();
            let actual = kernels
                .matmul_residual(&a_dev, &weight, &upload(&kernels, &residual), false, false)
                .unwrap();
            assert_close_relative(&download(&kernels, &actual), &expected);
            if let Some(up) = up
                && m <= 64
            {
                let up_weight = kernels.upload_packed_weight(up).unwrap();
                let expected = magnetar_provider_cpu::mul(
                    &magnetar_provider_cpu::silu(
                        &magnetar_provider_cpu::matmul(&rounded, &dense, false, false).unwrap(),
                    ),
                    &magnetar_provider_cpu::matmul(&rounded, &up.dequantize(), false, false)
                        .unwrap(),
                )
                .unwrap();
                let actual = kernels
                    .gated_matmul(&a_dev, &weight, &up_weight, false, false)
                    .unwrap();
                assert_close_relative(&download(&kernels, &actual), &expected);
            }
        }
    }
}

/// The f32-activation Kernels decode every weight without the hardware's
/// integer-to-float conversion. A row holding a single 1 reads one weight out,
/// so the rows of an identity must give the values the dequantizing Kernel
/// writes, bit for bit where a value is one product, else within the rounding
/// of its two terms.
///
/// Q4_K and Q5_K are the two formats compared within `1e-6 * max|value|`, not bit for bit: each
/// of their values is `d * scale * q - dmin * min`, the difference of two products, so the f32
/// Kernel's rounding of those terms can differ from the dequantizing Kernel's in the last bit.
/// That tolerance stays far below one step of the finest sub-block scale, so a misread weight
/// still fails.
#[test]
fn f32_activation_kernels_read_every_packed_value_exactly() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // One whole step of every Kernel (1,024 values) and part of the next.
    let (k, n) = (1280_u64, 33_u64);
    let iq4 = |format| packed_iq4(format, n, k, 321);
    for (packed, one_product) in [
        (packed_q8(n, k, true, 322), true),
        (packed_q6k(n, k, true, 323), true),
        (packed_q4k(n, k, true, 324), false),
        (packed_q5k(n, k, 325), false),
        (iq4(PackedWeightFormat::Q4_0), true),
        (iq4(PackedWeightFormat::Q4Zp), true),
        (iq4(PackedWeightFormat::Iq4Nl), true),
        (iq4(PackedWeightFormat::Iq4Xs), true),
    ] {
        let format = packed.format();
        let weight = kernels.upload_packed_weight(&packed).unwrap();
        // Logical `[k, n]`, as the rows of the identity read it.
        let expected = download(&kernels, &kernels.dequantize_q8(&weight).unwrap()).data;
        // Far below one step of the finest sub-block scale.
        let rounding = 1e-6 * expected.iter().fold(0.0_f32, |max, v| max.max(v.abs()));
        // Eight rows a launch, the counts either side of the eight-row template (3, and 11, which
        // is not a multiple of 8), then the Kernels of a single one.
        let blocks = [8_u64, 3, 11]
            .into_iter()
            .flat_map(|m| (0..=k - m).step_by(m as usize).map(move |first| (first, m)));
        for (first, m) in blocks.chain((0..k).map(|first| (first, 1))) {
            let mut rows = vec![0.0_f32; (m * k) as usize];
            for r in 0..m {
                rows[(r * k + first + r) as usize] = 1.0;
            }
            let a = upload(&kernels, &HostTensor::new([m, k], rows).unwrap());
            let out = download(
                &kernels,
                &kernels.matmul(&a, &weight, false, false).unwrap(),
            )
            .data;
            let from = (first * n) as usize;
            for (i, (got, want)) in out.iter().zip(&expected[from..]).enumerate() {
                let close = if one_product {
                    got == want
                } else {
                    (got - want).abs() <= rounding
                };
                assert!(
                    close,
                    "{format:?}, {m} rows, value {} of column {}: {got} against {want}",
                    first as usize + i / n as usize,
                    i % n as usize,
                );
            }
        }
    }
}

/// Owner decision A3: by default a format with an f32-activation Kernel reads
/// f32 activations, and only the others int8 ones, bit for bit what the two
/// explicit settings give.
#[test]
fn by_default_only_formats_without_an_f32_kernel_read_int8_activations() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64);
    let iq4 = |format| packed_iq4(format, n, k, 305);
    let on_f32 = [
        packed_q8(n, k, true, 301),
        packed_q4k(n, k, true, 302),
        packed_q5k(n, k, 303),
        packed_q6k(n, k, true, 304),
        iq4(PackedWeightFormat::Q4_0),
        iq4(PackedWeightFormat::Q4Zp),
        iq4(PackedWeightFormat::Iq4Nl),
        iq4(PackedWeightFormat::Iq4Xs),
    ];
    let on_int8 = [
        packed_low_bit(PackedWeightFormat::Q2K, n, k, 306),
        packed_low_bit(PackedWeightFormat::Q3K, n, k, 307),
        iq4(PackedWeightFormat::Iq2Xxs),
        iq4(PackedWeightFormat::Iq2S),
        iq4(PackedWeightFormat::Iq3S),
    ];
    for m in [1_u64, 9] {
        let a = upload(&kernels, &activations(m, k, m as u32 + 310));
        for (packed, default) in on_f32
            .iter()
            .map(|packed| (packed, Int8Activations::Never))
            .chain(
                on_int8
                    .iter()
                    .map(|packed| (packed, Int8Activations::Always)),
            )
        {
            let weight = kernels.upload_packed_weight(packed).unwrap();
            let run = |int8| {
                kernels.set_int8_activations(int8);
                [
                    kernels.matmul(&a, &weight, false, false).unwrap(),
                    kernels
                        .gated_matmul(&a, &weight, &weight, false, false)
                        .unwrap(),
                ]
                .map(|out| download(&kernels, &out).data)
            };
            let label = format!("{:?}, {m} rows", packed.format());
            let [never, by_default, always] = [
                Int8Activations::Never,
                Int8Activations::WhereRequired,
                Int8Activations::Always,
            ]
            .map(run);
            assert_ne!(never, always, "{label}");
            let expected = if default == Int8Activations::Never {
                &never
            } else {
                &always
            };
            assert_eq!(&by_default, expected, "{label}");
        }
    }
}

/// `gated-matmul` against packed gate and up weights, and an embedding
/// lookup from a packed (untransposed) table, match the Reference CPU on
/// the dequantized weights.
#[test]
fn q8_packed_gated_matmul_and_embedding_match_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (128_u64, 64_u64);
    let gate = packed_q8(n, k, true, 11);
    let up = packed_q8(n, k, true, 12);
    for m in [1_u64, 70] {
        let a = activations(m, k, 5);
        let expected = magnetar_provider_cpu::mul(
            &magnetar_provider_cpu::silu(
                &magnetar_provider_cpu::matmul(&a, &gate.dequantize(), false, false).unwrap(),
            ),
            &magnetar_provider_cpu::matmul(&a, &up.dequantize(), false, false).unwrap(),
        )
        .unwrap();
        let actual = kernels
            .gated_matmul(
                &upload(&kernels, &a),
                &kernels.upload_packed_weight(&gate).unwrap(),
                &kernels.upload_packed_weight(&up).unwrap(),
                false,
                false,
            )
            .unwrap();
        assert_close_scaled(&download(&kernels, &actual), &expected, k as f32);
    }

    // A [vocab = 6, hidden = 64] table, rows read packed.
    let table = packed_q8(6, 64, false, 13);
    let ids = HostTensor::new([4], vec![5.0, 0.0, 3.0, 5.0]).unwrap();
    let expected = magnetar_provider_cpu::embedding_lookup(&table.dequantize(), &ids).unwrap();
    let actual = kernels
        .embedding_lookup(
            &kernels.upload_packed_weight(&table).unwrap(),
            &upload(&kernels, &ids),
        )
        .unwrap();
    assert_eq!(download(&kernels, &actual).data, expected.data);
}

/// An embedding lookup from a packed table stored untransposed, in every
/// packed format: the looked-up rows equal the same rows of the
/// dequantized table (other formats than `Q8_0` dequantize the looked-up
/// rows only), and an id that is not a row of the table fails the lookup.
#[test]
fn packed_embedding_tables_read_only_the_looked_up_rows() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (vocab, dim) = (7_u64, 512_u64);
    let untransposed = |weight: PackedWeight| {
        PackedWeight::new(
            weight.format(),
            weight.stored_rows(),
            weight.stored_cols(),
            false,
            weight.bytes().to_vec(),
        )
        .unwrap()
    };
    let mut tables = vec![
        packed_q8(vocab, dim, false, 71),
        packed_q4k(vocab, dim, false, 72),
        untransposed(packed_q5k(vocab, dim, 73)),
        packed_q6k(vocab, dim, false, 74),
    ];
    for format in [PackedWeightFormat::Q2K, PackedWeightFormat::Q3K] {
        tables.push(untransposed(packed_low_bit(format, vocab, dim, 75)));
    }
    for format in [
        PackedWeightFormat::Q4_0,
        PackedWeightFormat::Q4Zp,
        PackedWeightFormat::Iq4Nl,
        PackedWeightFormat::Iq4Xs,
        PackedWeightFormat::Iq2Xxs,
        PackedWeightFormat::Iq2Xs,
        PackedWeightFormat::Iq2S,
        PackedWeightFormat::Iq3Xxs,
        PackedWeightFormat::Iq3S,
    ] {
        tables.push(untransposed(packed_iq4(format, vocab, dim, 76)));
    }
    let ids = HostTensor::new([5], vec![6.0, 0.0, 3.0, 6.0, 1.0]).unwrap();
    for table in &tables {
        let format = table.format();
        assert!(!table.transposed(), "{format:?}");
        let expected = magnetar_provider_cpu::embedding_lookup(&table.dequantize(), &ids).unwrap();
        let table_dev = kernels.upload_packed_weight(table).unwrap();
        let actual = kernels
            .embedding_lookup(&table_dev, &upload(&kernels, &ids))
            .unwrap();
        assert_eq!(actual.shape, vec![5, dim], "{format:?}");
        assert_eq!(
            download(&kernels, &actual).data,
            expected.data,
            "{format:?}"
        );
        for invalid in [vocab as f32, -1.0, 2.5] {
            let ids = HostTensor::new([2], vec![1.0, invalid]).unwrap();
            assert!(
                kernels
                    .embedding_lookup(&table_dev, &upload(&kernels, &ids))
                    .is_err(),
                "{format:?} id {invalid}"
            );
        }
        // The flag is reset for the next lookup.
        let actual = kernels
            .embedding_lookup(&table_dev, &upload(&kernels, &ids))
            .unwrap();
        assert_eq!(
            download(&kernels, &actual).data,
            expected.data,
            "{format:?}"
        );
    }
}

/// The real Qwen2.5-0.5B shapes (`execute-direct-quantized-weights`): a
/// packed `[151936, 896]` embedding table read row by row, and the tied
/// lm_head as the same bytes in transposed storage (`[896, 151936]`
/// logically) through the decode matmul, checked against the dequantized
/// values on sampled rows and columns.
#[test]
fn q8_packed_weights_at_real_checkpoint_sizes() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (vocab, hidden) = (151_936_u64, 896_u64);
    let blocks = (vocab * hidden / 32) as usize;
    let mut bytes = Vec::with_capacity(blocks * 34);
    for block in 0..blocks {
        // d = 2^-7 * (1 + (block % 7) / 8), exactly an f16.
        let d_bits: u16 = (8 << 10) | (((block % 7) as u16) << 7);
        bytes.extend(d_bits.to_le_bytes());
        bytes.extend((0..32).map(|i| (((block * 31 + i * 7) % 255) as i32 - 127) as i8 as u8));
    }
    let value = |row: u64, col: u64| {
        let index = (row * hidden + col) as usize;
        let block = index / 32;
        let d = (1.0 + (block % 7) as f32 / 8.0) / 128.0;
        let q = ((block * 31 + (index % 32) * 7) % 255) as i32 - 127;
        d * q as f32
    };
    let table = PackedWeight::new(
        PackedWeightFormat::Q8_0,
        vocab,
        hidden,
        false,
        bytes.clone(),
    )
    .unwrap();
    let lm_head = PackedWeight::new(PackedWeightFormat::Q8_0, vocab, hidden, true, bytes).unwrap();

    let table_dev = kernels.upload_packed_weight(&table).unwrap();
    let ids = [0_u64, 1, 77_777, vocab - 1, 4242];
    let ids_tensor = HostTensor::new(
        [ids.len() as u64],
        ids.iter().map(|&id| id as f32).collect::<Vec<_>>(),
    )
    .unwrap();
    let rows = download(
        &kernels,
        &kernels
            .embedding_lookup(&table_dev, &upload(&kernels, &ids_tensor))
            .unwrap(),
    );
    for (r, &id) in ids.iter().enumerate() {
        for col in 0..hidden {
            assert_eq!(
                rows.data[r * hidden as usize + col as usize],
                value(id, col)
            );
        }
    }

    let lm_head_dev = kernels.upload_packed_weight(&lm_head).unwrap();
    let a = activations(5, hidden, 3);
    let logits = download(
        &kernels,
        &kernels
            .matmul(&upload(&kernels, &a), &lm_head_dev, false, false)
            .unwrap(),
    );
    assert_eq!(logits.shape, vec![5, vocab]);
    for r in 0..5_u64 {
        for col in [0_u64, 1, 31, 32, 99_999, vocab - 1] {
            let expected: f32 = (0..hidden)
                .map(|k| a.data[(r * hidden + k) as usize] * value(col, k))
                .sum();
            let actual = logits.data[(r * vocab + col) as usize];
            assert!(
                (actual - expected).abs() <= 1e-3,
                "[{r}, {col}]: {actual} vs {expected}"
            );
        }
    }
}

/// A decode step over packed weights (`execute-direct-quantized-weights`)
/// captures into a CUDA graph -- the packed gated matmul allocates no
/// intermediate -- and its replay matches the uncaptured step. A capture
/// failed after a device buffer was dropped while capturing leaves the
/// stream usable: the driver error that free recorded does not outlive the
/// aborted capture.
#[test]
fn q8_packed_decode_step_captures_and_a_failed_capture_leaves_the_stream_usable() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (128_u64, 64_u64);
    let gate = kernels
        .upload_packed_weight(&packed_q8(n, k, true, 21))
        .unwrap();
    let up = kernels
        .upload_packed_weight(&packed_q8(n, k, true, 22))
        .unwrap();
    let table = kernels
        .upload_packed_weight(&packed_q8(6, k, false, 23))
        .unwrap();
    let ids = upload(&kernels, &HostTensor::new([1], vec![4.0]).unwrap());
    // Outputs are allocated before and offered, as the executor does:
    // nothing allocates or frees while capturing.
    let outputs = || {
        let alloc = |len| kernels.stream().alloc_zeros::<f32>(len).unwrap();
        (alloc(k as usize), alloc(n as usize))
    };
    let step = |(hidden_out, gated_out)| {
        let offered = kernels.offer_output(Some(hidden_out));
        let hidden = kernels.embedding_lookup(&table, &ids)?;
        drop(offered);
        let offered = kernels.offer_output(Some(gated_out));
        let out = kernels.gated_matmul(&hidden, &gate, &up, false, false)?;
        drop(offered);
        Ok::<_, crate::error::CudaError>((hidden, out))
    };
    let (_, eager) = step(outputs()).unwrap();
    let expected = download(&kernels, &eager);

    let buffers = outputs();
    kernels.begin_capture(Default::default()).unwrap();
    let (_hidden, captured) = step(buffers).unwrap();
    let mut graph = kernels.end_capture().unwrap();
    kernels.launch_captured(&mut graph, 0).unwrap();
    assert_eq!(download(&kernels, &captured).data, expected.data);

    let dropped = upload(&kernels, &activations(1, k, 7));
    kernels.begin_capture(Default::default()).unwrap();
    drop(dropped);
    assert!(
        kernels.upload(&activations(1, k, 8)).is_err(),
        "a host upload cannot be captured"
    );
    kernels.abort_capture();
    let (_, again) = step(outputs()).unwrap();
    assert_eq!(download(&kernels, &again).data, expected.data);
}

/// Every pair of formats a file may give a gated MLP's two projections,
/// those no gated Kernel reads together included (`Q5_K`, `Q6_K`, a gate and
/// an up of two formats): the fused product matches the Reference CPU, has
/// the bits of its three separate operations where it is made of them, and
/// a decode step holding it captures -- it allocates nothing -- and replays.
/// A `Q5_K_M` file's decode step ran node by node before
/// (run 51583923653: 15.6 ms a token on a 1.5B model).
#[test]
fn gated_products_of_any_packed_formats_match_and_capture() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (k, n) = (1024_u64, 97_u64); // odd: a warp with one column left
    let formats = |seed: u32| {
        [
            ("Q8_0", packed_q8(n, k, true, seed)),
            ("Q4_K", packed_q4k(n, k, true, seed + 1)),
            ("Q5_K", packed_q5k(n, k, seed + 2)),
            ("Q6_K", packed_q6k(n, k, true, seed + 3)),
            ("Q4_0", packed_iq4(PackedWeightFormat::Q4_0, n, k, seed + 4)),
            ("Q4Zp", packed_iq4(PackedWeightFormat::Q4Zp, n, k, seed + 5)),
        ]
    };
    let gates = formats(210);
    let ups = formats(220);
    // By default all of them read f32 activations.
    for int8 in [Int8Activations::Always, Int8Activations::WhereRequired] {
        kernels.set_int8_activations(int8);
        for (gate_format, gate) in &gates {
            for (up_format, up) in &ups {
                let label = format!("{gate_format} x {up_format}, {int8:?}");
                let gate_dev = kernels.upload_packed_weight(gate).unwrap();
                let up_dev = kernels.upload_packed_weight(up).unwrap();
                for m in [1_u64, 9] {
                    let a = activations(m, k, m as u32 + 230);
                    let a_dev = upload(&kernels, &a);
                    let fused = kernels
                        .gated_matmul(&a_dev, &gate_dev, &up_dev, false, false)
                        .unwrap();
                    assert_eq!(fused.shape, vec![m, n], "{label}");
                    let fused = download(&kernels, &fused);
                    let gate_out = kernels.matmul(&a_dev, &gate_dev, false, false).unwrap();
                    let up_out = kernels.matmul(&a_dev, &up_dev, false, false).unwrap();
                    let separate =
                        download(&kernels, &kernels.silu_mul(&gate_out, &up_out).unwrap());
                    // The bitwise comparison with the separate operations is made
                    // only for pairs of different formats and for Q5_K and Q6_K
                    // pairs. Same-format Q8_0, Q4_K and Q4_0 pairs use the
                    // previous fused kernel and are not compared bitwise; they are
                    // checked against the Reference CPU below.
                    if gate_format != up_format || ["Q5_K", "Q6_K"].contains(gate_format) {
                        assert_eq!(fused.data, separate.data, "{label}, {m} rows");
                    }
                    let seen = if int8 == Int8Activations::Always {
                        int8_rounded(&a)
                    } else {
                        a.clone()
                    };
                    let product = |weight: &PackedWeight| {
                        magnetar_provider_cpu::matmul(&seen, &weight.dequantize(), false, false)
                            .unwrap()
                    };
                    let expected = magnetar_provider_cpu::mul(
                        &magnetar_provider_cpu::silu(&product(gate)),
                        &product(up),
                    )
                    .unwrap();
                    assert_close_relative(&fused, &expected);

                    // The output is allocated before and offered, as the
                    // executor does.
                    let output = kernels
                        .stream()
                        .alloc_zeros::<f32>((m * n) as usize)
                        .unwrap();
                    kernels.begin_capture(Default::default()).unwrap();
                    let offered = kernels.offer_output(Some(output));
                    let captured = kernels
                        .gated_matmul(&a_dev, &gate_dev, &up_dev, false, false)
                        .unwrap_or_else(|error| panic!("{label}, {m} rows: {error:?}"));
                    drop(offered);
                    let mut graph = kernels.end_capture().unwrap();
                    // Twice: the second replay writes the gate's product again
                    // over what the first one stored.
                    for _ in 0..2 {
                        kernels.launch_captured(&mut graph, 0).unwrap();
                    }
                    assert_eq!(download(&kernels, &captured).data, fused.data, "{label}");
                }
            }
        }
    }
    // Without int8 activations `Q2_K` has no packed Kernel: a `Q2_K` up is
    // read as f32 beside the gate's product.
    let low_bit = packed_low_bit(PackedWeightFormat::Q2K, n, k, 231);
    kernels.set_int8_activations(int8_mode(false));
    let a = activations(1, k, 240);
    let a_dev = upload(&kernels, &a);
    for (gate, up) in [
        (&gates[2].1, &low_bit),
        (&low_bit, &ups[2].1),
        (&gates[3].1, &ups[3].1),
    ] {
        let product = |weight: &PackedWeight| {
            magnetar_provider_cpu::matmul(&a, &weight.dequantize(), false, false).unwrap()
        };
        let expected =
            magnetar_provider_cpu::mul(&magnetar_provider_cpu::silu(&product(gate)), &product(up))
                .unwrap();
        let actual = kernels
            .gated_matmul(
                &a_dev,
                &kernels.upload_packed_weight(gate).unwrap(),
                &kernels.upload_packed_weight(up).unwrap(),
                false,
                false,
            )
            .unwrap();
        assert_close_relative(&download(&kernels, &actual), &expected);
    }
}

/// `execute-and-cache-moe-experts` F02: the CUDA `moe-experts` against the
/// Reference CPU for f32 and packed `Q8_0` experts, for a decode-sized
/// step (persistent scratch) and a prefill-sized one (temporaries); a
/// decode-sized step captures and replays exactly.
#[test]
fn moe_experts_match_reference_cpu_for_f32_and_packed_experts() {
    use magnetar_provider_api::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, inter, experts, top_k) = (64_u64, 32_u64, 5_u64, 2_u64);
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: false,
    };
    // Stored as each expert's rows: gate/up [E*I, H], down [E*H, I].
    let gate = packed_q8(experts * inter, hidden, true, 31);
    let up = packed_q8(experts * inter, hidden, true, 32);
    let down = packed_q8(experts * hidden, inter, true, 33);
    let (gate_f32, up_f32, down_f32) = (gate.dequantize(), up.dequantize(), down.dequantize());
    for tokens in [1_u64, 70] {
        let h = activations(tokens, hidden, 34);
        let logits = activations(tokens, experts, 35);
        for normalize in [false, true] {
            let routing = MoeRouting {
                normalize,
                ..routing
            };
            let expected =
                moe_experts(&h, &logits, [&gate_f32, &up_f32, &down_f32], routing).unwrap();
            let f32_experts = [&gate_f32, &up_f32, &down_f32].map(|w| upload(&kernels, w));
            let actual = kernels
                .moe_experts(
                    &upload(&kernels, &h),
                    &upload(&kernels, &logits),
                    [&f32_experts[0], &f32_experts[1], &f32_experts[2]],
                    routing,
                    (0, experts),
                )
                .unwrap();
            assert_close_relative(&download(&kernels, &actual), &expected);
            let packed_experts =
                [&gate, &up, &down].map(|w| kernels.upload_packed_weight(w).unwrap());
            let actual = kernels
                .moe_experts(
                    &upload(&kernels, &h),
                    &upload(&kernels, &logits),
                    [&packed_experts[0], &packed_experts[1], &packed_experts[2]],
                    routing,
                    (0, experts),
                )
                .unwrap();
            assert_close_relative(&download(&kernels, &actual), &expected);
        }
    }

    // A decode step captures (its output offered ahead) and replays.
    let packed_experts = [&gate, &up, &down].map(|w| kernels.upload_packed_weight(w).unwrap());
    let h = upload(&kernels, &activations(1, hidden, 36));
    let logits = upload(&kernels, &activations(1, experts, 37));
    let step = |out| {
        let offered = kernels.offer_output(Some(out));
        let result = kernels.moe_experts(
            &h,
            &logits,
            [&packed_experts[0], &packed_experts[1], &packed_experts[2]],
            routing,
            (0, experts),
        );
        drop(offered);
        result
    };
    let alloc = || {
        kernels
            .stream()
            .alloc_zeros::<f32>(hidden as usize)
            .unwrap()
    };
    let eager = download(&kernels, &step(alloc()).unwrap());
    let out = alloc();
    kernels.begin_capture(Default::default()).unwrap();
    let captured = step(out).unwrap();
    let mut graph = kernels.end_capture().unwrap();
    kernels.launch_captured(&mut graph, 0).unwrap();
    assert_eq!(download(&kernels, &captured).data, eager.data);
}

/// A long prefill's matmul against a packed weight runs on Tensor Cores
/// 2,048 rows of A at a time (`SPLIT_TCP_BLOCK_ROWS`): each output row is
/// the one a matmul over fewer rows gives, bit for bit, in the first
/// block, across a block boundary and in the last; with a full addend
/// (`matmul-residual`); and `gated-matmul` holds the gate's and up's
/// products a block at a time, its values `silu_mul` of both matmuls'.
#[test]
fn long_prefill_matmuls_run_in_row_blocks() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    if !kernels.has_tensor_cores() {
        eprintln!("skipped: no Tensor Cores");
        return;
    }
    let (m, k, n) = (4500_u64, 256_u64, 512_u64);
    let a = activations(m, k, 81);
    let residual = activations(m, n, 82);
    let weight = kernels
        .upload_packed_weight(&packed_q8(n, k, true, 83))
        .unwrap();
    let gate = kernels
        .upload_packed_weight(&packed_q8(n, k, true, 84))
        .unwrap();
    let up = kernels
        .upload_packed_weight(&packed_q8(n, k, true, 85))
        .unwrap();
    let rows_of = |tensor: &HostTensor, width: u64, first: u64, count: u64| {
        HostTensor::new(
            [count, width],
            tensor.data[(first * width) as usize..((first + count) * width) as usize].to_vec(),
        )
        .unwrap()
    };
    let (da, dresidual) = (upload(&kernels, &a), upload(&kernels, &residual));
    let full = download(
        &kernels,
        &kernels.matmul(&da, &weight, false, false).unwrap(),
    );
    let full_residual = download(
        &kernels,
        &kernels
            .matmul_residual(&da, &weight, &dresidual, false, false)
            .unwrap(),
    );
    let gated = download(
        &kernels,
        &kernels.gated_matmul(&da, &gate, &up, false, false).unwrap(),
    );
    let separate = download(
        &kernels,
        &kernels
            .silu_mul(
                &kernels.matmul(&da, &gate, false, false).unwrap(),
                &kernels.matmul(&da, &up, false, false).unwrap(),
            )
            .unwrap(),
    );
    assert_eq!(gated.shape, vec![m, n]);
    for (index, (g, s)) in gated.data.iter().zip(&separate.data).enumerate() {
        assert_eq!(
            g.to_bits(),
            s.to_bits(),
            "gated element {index}: {g} against {s}"
        );
    }
    for (first, count) in [(0_u64, 100_u64), (2000, 100), (4400, 100)] {
        let sub = upload(&kernels, &rows_of(&a, k, first, count));
        let sub_residual = upload(&kernels, &rows_of(&residual, n, first, count));
        let checks = [
            (
                "matmul",
                &full,
                download(
                    &kernels,
                    &kernels.matmul(&sub, &weight, false, false).unwrap(),
                ),
            ),
            (
                "matmul-residual",
                &full_residual,
                download(
                    &kernels,
                    &kernels
                        .matmul_residual(&sub, &weight, &sub_residual, false, false)
                        .unwrap(),
                ),
            ),
            (
                "gated-matmul",
                &gated,
                download(
                    &kernels,
                    &kernels
                        .gated_matmul(&sub, &gate, &up, false, false)
                        .unwrap(),
                ),
            ),
        ];
        for (what, whole, part) in checks {
            let expected = &whole.data[(first * n) as usize..((first + count) * n) as usize];
            for (index, (p, w)) in part.data.iter().zip(expected).enumerate() {
                assert_eq!(
                    p.to_bits(),
                    w.to_bits(),
                    "{what}, rows {first}..{}, element {index}: {p} against {w}",
                    first + count
                );
            }
        }
    }
    // Against the Reference CPU's product of the expanded weight.
    let expected = magnetar_runtime::reference_cpu::matmul(
        &a,
        &packed_q8(n, k, true, 83).dequantize(),
        false,
        false,
    )
    .unwrap();
    assert_close_relative(&full, &expected);
}

/// A `moe-experts` prefill over packed `Q8_0` experts, its pairs grouped by
/// expert (`moe_q8_gated_grouped_kernel`), gives the per-pair Kernels' own
/// values: for prompts served in one and in several token chunks, a share
/// of the experts (pairs held elsewhere skipped), SiLU and GELU gates with
/// a per-expert scale; and matches the Reference CPU.
#[test]
fn grouped_moe_prefill_matches_the_per_pair_kernels() {
    use crate::kernels::CudaMoeOptions;
    use magnetar_provider_api::{MoeRouting, moe_experts};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, inter, experts, top_k) = (64_u64, 32_u64, 16_u64, 4_u64);
    for (tokens, held) in [(65_u64, (0, experts)), (300, (5, 6)), (2500, (0, experts))] {
        let count = held.1;
        let gate = packed_q8(count * inter, hidden, true, 71);
        let up = packed_q8(count * inter, hidden, true, 72);
        let down = packed_q8(count * hidden, inter, true, 73);
        let packed = [&gate, &up, &down].map(|w| kernels.upload_packed_weight(w).unwrap());
        let h = activations(tokens, hidden, 74);
        let logits = activations(tokens, experts, 75);
        let (dh, dlogits) = (upload(&kernels, &h), upload(&kernels, &logits));
        let scale = upload(
            &kernels,
            &HostTensor::new(
                [experts],
                (0..experts)
                    .map(|e| 0.5 + e as f32 / 16.0)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        for (normalize, gelu_tanh) in [(true, false), (false, true)] {
            let routing = MoeRouting {
                experts,
                top_k,
                normalize,
            };
            let options = CudaMoeOptions {
                gelu_tanh,
                per_expert_scale: gelu_tanh.then_some(&scale),
            };
            let run = |grouped: bool| {
                kernels.set_moe_grouped(grouped);
                let out = kernels
                    .moe_experts_with(
                        &dh,
                        &dlogits,
                        [&packed[0], &packed[1], &packed[2]],
                        routing,
                        held,
                        options,
                    )
                    .unwrap();
                download(&kernels, &out)
            };
            let per_pair = run(false);
            let grouped = run(true);
            assert_eq!(grouped.shape, per_pair.shape);
            for (index, (g, p)) in grouped.data.iter().zip(&per_pair.data).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    p.to_bits(),
                    "{tokens} tokens, experts {held:?}, normalize {normalize}, gelu \
                     {gelu_tanh}, element {index}: grouped {g} per-pair {p}"
                );
            }
            if held == (0, experts) && !gelu_tanh {
                let expected = moe_experts(
                    &h,
                    &logits,
                    [&gate.dequantize(), &up.dequantize(), &down.dequantize()],
                    routing,
                )
                .unwrap();
                assert_close_relative(&grouped, &expected);
            }
        }
    }
    kernels.set_moe_grouped(true);
}

/// The Device time of one `moe-experts` prefill at DeepSeek-V2-Lite's
/// routed experts (2048 hidden, 1408 intermediate, 64 experts, top 6),
/// packed `Q8_0`, over 1,024 and 4,096 tokens: the pairs grouped by expert
/// against one pair at a time; diagnostic only.
#[test]
#[ignore = "GPU timing diagnostic"]
fn moe_prefill_kernel_times() {
    use magnetar_provider_api::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time = |run: &dyn Fn(), repeats: u32| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / repeats as f32
    };
    let (hidden, inter, experts, top_k) = (2048_u64, 1408_u64, 64_u64, 6_u64);
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: false,
    };
    let gate = kernels
        .upload_packed_weight(&packed_q8(experts * inter, hidden, true, 76))
        .unwrap();
    let up = kernels
        .upload_packed_weight(&packed_q8(experts * inter, hidden, true, 77))
        .unwrap();
    let down = kernels
        .upload_packed_weight(&packed_q8(experts * hidden, inter, true, 78))
        .unwrap();
    for tokens in [1024_u64, 4096] {
        let h = upload(&kernels, &activations(tokens, hidden, 79));
        let logits = upload(&kernels, &activations(tokens, experts, 80));
        for grouped in [false, true] {
            kernels.set_moe_grouped(grouped);
            let ms = time(
                &|| {
                    kernels
                        .moe_experts(&h, &logits, [&gate, &up, &down], routing, (0, experts))
                        .unwrap();
                },
                3,
            );
            eprintln!(
                "moe-experts prefill, {tokens} tokens, {}: {:.2} ms",
                if grouped {
                    "pairs grouped by expert"
                } else {
                    "one pair at a time"
                },
                ms
            );
        }
    }
    kernels.set_moe_grouped(true);
}

/// Tensor parallelism splits a `moe-experts` layer's experts whole across
/// GPUs: each share, f32 or packed `Q8_0`, matches the Reference CPU's
/// share (routing over every expert, summing only those held), and the
/// shares add up to the whole layer.
#[test]
fn moe_expert_shares_match_reference_cpu_and_add_up() {
    use magnetar_provider_api::{MoeRouting, moe_experts, moe_experts_local};
    use magnetar_provider_api::{packed_weight::PackedWeight, packed_weight::PackedWeightFormat};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, inter, experts, top_k, tokens) = (64_u64, 32_u64, 5_u64, 3_u64, 4_u64);
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let gate = packed_q8(experts * inter, hidden, true, 51);
    let up = packed_q8(experts * inter, hidden, true, 52);
    let down = packed_q8(experts * hidden, inter, true, 53);
    // Stored rows of experts [first, first + count).
    let rows = |weight: &PackedWeight, per_expert: u64, first: u64, count: u64| {
        let row_bytes = (weight.stored_cols() / 32 * 34) as usize;
        let start = (first * per_expert) as usize * row_bytes;
        let end = ((first + count) * per_expert) as usize * row_bytes;
        PackedWeight::new(
            PackedWeightFormat::Q8_0,
            count * per_expert,
            weight.stored_cols(),
            true,
            weight.bytes()[start..end].to_vec(),
        )
        .unwrap()
    };
    let h = activations(tokens, hidden, 54);
    let logits = activations(tokens, experts, 55);
    let whole = moe_experts(
        &h,
        &logits,
        [&gate.dequantize(), &up.dequantize(), &down.dequantize()],
        routing,
    )
    .unwrap();
    let mut summed = vec![0.0_f32; whole.data.len()];
    for (first, count) in [(0_u64, 2_u64), (2, 3)] {
        let share = [
            rows(&gate, inter, first, count),
            rows(&up, inter, first, count),
            rows(&down, hidden, first, count),
        ];
        let dense = share.each_ref().map(PackedWeight::dequantize);
        let expected = moe_experts_local(
            &h,
            &logits,
            [&dense[0], &dense[1], &dense[2]],
            routing,
            first,
            count,
        )
        .unwrap();
        let f32_share = dense.each_ref().map(|w| upload(&kernels, w));
        let actual = kernels
            .moe_experts(
                &upload(&kernels, &h),
                &upload(&kernels, &logits),
                [&f32_share[0], &f32_share[1], &f32_share[2]],
                routing,
                (first, count),
            )
            .unwrap();
        assert_close_relative(&download(&kernels, &actual), &expected);
        let packed_share = share
            .each_ref()
            .map(|w| kernels.upload_packed_weight(w).unwrap());
        let actual = download(
            &kernels,
            &kernels
                .moe_experts(
                    &upload(&kernels, &h),
                    &upload(&kernels, &logits),
                    [&packed_share[0], &packed_share[1], &packed_share[2]],
                    routing,
                    (first, count),
                )
                .unwrap(),
        );
        assert_close_relative(&actual, &expected);
        for (slot, value) in summed.iter_mut().zip(&actual.data) {
            *slot += value;
        }
    }
    assert_close_relative(
        &HostTensor::new(whole.shape.clone(), summed).unwrap(),
        &whole,
    );
}

/// `row-scale` and the `sigmoid` activation against the Reference CPU.
#[test]
fn row_scale_and_sigmoid_match_reference_cpu() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let x = activations(3, 40, 41);
    let scale = activations(3, 1, 42);
    let expected = magnetar_provider_api::row_scale(&x, &scale).unwrap();
    let actual = kernels
        .row_scale(&upload(&kernels, &x), &upload(&kernels, &scale))
        .unwrap();
    assert_close_scaled(&download(&kernels, &actual), &expected, 1.0);
    let expected = magnetar_provider_api::sigmoid(&x);
    let actual = kernels.sigmoid(&upload(&kernels, &x)).unwrap();
    assert_close_scaled(&download(&kernels, &actual), &expected, 1.0);
}

/// `actual` within f32 summation error of `expected`, measured against the
/// largest expected magnitude: an output is a difference of terms that
/// large, so cancellation leaves an error of their size, not its own (a
/// wrong expert or weight changes outputs by that whole magnitude).
fn assert_close_relative(actual: &HostTensor, expected: &HostTensor) {
    assert_eq!(actual.shape, expected.shape);
    let scale = expected
        .data
        .iter()
        .fold(1.0_f32, |max, e| max.max(e.abs()));
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= 1e-5 * scale,
            "index {index}: {a} vs {e} (scale {scale})"
        );
    }
}

/// A tensor-parallel step captured as one graph across two GPUs: the
/// second GPU joins the first's capture, runs a Kernel, and the first sums
/// the second's buffer into its own by reading it directly; the second
/// then copies the sum back. The graph, launched twice, gives the same
/// result as the same work run eagerly. Skipped without two GPUs with
/// peer access.
#[test]
fn a_step_captured_across_two_gpus_replays_its_reduction() {
    let first = CudaProvider::for_device(0, "first");
    let second = CudaProvider::for_device(1, "second");
    let (Some(context0), Some(context1)) = (first.context(), second.context()) else {
        eprintln!("skipping: fewer than two CUDA devices");
        return;
    };
    let reachable = crate::peer::device_can_access_peer(&context0, &context1).unwrap_or(false)
        && crate::peer::device_can_access_peer(&context1, &context0).unwrap_or(false);
    if !reachable {
        eprintln!("skipping: the two GPUs have no peer access");
        return;
    }
    crate::peer::enable_peer_access(&context0, &context1).unwrap();
    crate::peer::enable_peer_access(&context1, &context0).unwrap();
    let host = CudaKernels::compile_and_load(&context0).unwrap();
    let joined = CudaKernels::compile_and_load(&context1).unwrap();
    for kernels in [&host, &joined] {
        kernels.set_peer_access(true);
        kernels.set_relaxed_capture(true);
    }
    let values = HostTensor::new([1, 64], (0..64).map(|v| v as f32).collect::<Vec<_>>()).unwrap();
    let mut a = upload(&host, &values);
    let mut b = upload(&joined, &values);
    let c = upload(&joined, &values);
    // b += c on the second GPU, a += b read from it by the first, then b = a
    // copied back. Eagerly once, which also loads every Kernel: b = 2v,
    // a = 3v, b = 3v.
    let step = |a: &mut CudaDeviceBuffer, b: &mut CudaDeviceBuffer| {
        joined.accumulate(b, &c).unwrap();
        host.accumulate_from_peer(a, &joined, b).unwrap();
        joined
            .copy_from_peer(&host, &a.slice, &mut b.slice)
            .unwrap();
        host.follow(&joined).unwrap();
    };
    step(&mut a, &mut b);
    assert_eq!(
        download(&host, &a).data,
        (0..64).map(|v| 3.0 * v as f32).collect::<Vec<_>>()
    );
    for kernels in [&host, &joined] {
        kernels.prepare_capture().unwrap();
    }
    host.begin_capture(Default::default()).unwrap();
    joined.join_capture(&host, Default::default()).unwrap();
    assert!(
        format!("{:?}", joined.stream().capture_status().unwrap()).contains("ACTIVE"),
        "the second GPU's stream joined the capture"
    );
    step(&mut a, &mut b);
    let mut joined_part = joined.leave_capture(&host).unwrap();
    let mut graph = host.end_capture().unwrap();
    joined
        .write_joined_offset(&mut joined_part, 0, &host)
        .unwrap();
    host.launch_captured(&mut graph, 0).unwrap();
    joined.follow(&host).unwrap();
    // end_capture only instantiates: two launches after the eager run take
    // a from 3v to 7v, then 15v.
    joined
        .write_joined_offset(&mut joined_part, 0, &host)
        .unwrap();
    host.launch_captured(&mut graph, 0).unwrap();
    joined.follow(&host).unwrap();
    assert_eq!(
        download(&host, &a).data,
        (0..64).map(|v| 15.0 * v as f32).collect::<Vec<_>>()
    );
    assert_eq!(
        download(&joined, &b).data,
        (0..64).map(|v| 15.0 * v as f32).collect::<Vec<_>>()
    );
}

/// `replay-bucketed-prefill`: a packed row matmul captured with the
/// `padding_rows` attribute skips a replay's trailing padding rows. Its
/// real rows match an uncaptured matmul exactly, its skipped rows keep
/// what they held, and the capture allows at most `m - 1` skipped rows.
/// With f32 and with int8 activations.
#[test]
fn a_captured_packed_matmul_skips_a_replays_padding_rows() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (m, k, n) = (8_u64, 512_u64, 256_u64);
    let weight = kernels
        .upload_packed_weight(&packed_q4k(n, k, true, 81))
        .unwrap();
    for int8 in [false, true] {
        kernels.set_int8_activations(int8_mode(int8));
        let first = activations(m, k, 82);
        let second = activations(m, k, 83);
        let expected = |values: &HostTensor| {
            let a = upload(&kernels, values);
            download(
                &kernels,
                &kernels.matmul(&a, &weight, false, false).unwrap(),
            )
        };
        let (expected_first, expected_second) = (expected(&first), expected(&second));
        let mut a = upload(&kernels, &first);
        let out = kernels
            .stream()
            .alloc_zeros::<f32>((m * n) as usize)
            .unwrap();
        let offered = kernels.offer_output(Some(out));
        kernels
            .begin_capture(std::collections::BTreeSet::from([
                crate::kernels::PADDING_ROWS_ATTRIBUTE.to_string(),
            ]))
            .unwrap();
        let captured = kernels.matmul(&a, &weight, false, false).unwrap();
        drop(offered);
        let mut graph = kernels.end_capture().unwrap();
        assert_eq!(graph.max_offset, m - 1, "int8 {int8}");
        kernels.launch_captured(&mut graph, 0).unwrap();
        assert_eq!(
            download(&kernels, &captured).data,
            expected_first.data,
            "int8 {int8}"
        );

        // Three padding rows: the five real rows are the second input's,
        // the last three still the first's.
        let skipped = 3;
        kernels
            .stream()
            .memcpy_htod(&second.data, &mut a.slice)
            .unwrap();
        kernels.launch_captured(&mut graph, skipped).unwrap();
        let replayed = download(&kernels, &captured).data;
        let real = ((m - skipped) * n) as usize;
        assert_eq!(
            replayed[..real],
            expected_second.data[..real],
            "int8 {int8}"
        );
        assert_eq!(replayed[real..], expected_first.data[real..], "int8 {int8}");

        // A one-row launch in the same capture skips nothing and leaves
        // the bound to the many-row ones.
        let row = upload(&kernels, &activations(1, k, 84));
        let expected_row = download(
            &kernels,
            &kernels.matmul(&row, &weight, false, false).unwrap(),
        );
        let rows_out = kernels
            .stream()
            .alloc_zeros::<f32>((m * n) as usize)
            .unwrap();
        let row_out = kernels.stream().alloc_zeros::<f32>(n as usize).unwrap();
        kernels
            .begin_capture(std::collections::BTreeSet::from([
                crate::kernels::PADDING_ROWS_ATTRIBUTE.to_string(),
            ]))
            .unwrap();
        let offered = kernels.offer_output(Some(rows_out));
        let captured_rows = kernels.matmul(&a, &weight, false, false).unwrap();
        drop(offered);
        let offered = kernels.offer_output(Some(row_out));
        let captured_row = kernels.matmul(&row, &weight, false, false).unwrap();
        drop(offered);
        let mut graph = kernels.end_capture().unwrap();
        assert_eq!(graph.max_offset, m - 1, "int8 {int8}");
        kernels.launch_captured(&mut graph, skipped).unwrap();
        assert_eq!(
            download(&kernels, &captured_row).data,
            expected_row.data,
            "int8 {int8}"
        );
        let replayed = download(&kernels, &captured_rows).data;
        assert_eq!(
            replayed[..real],
            expected_second.data[..real],
            "int8 {int8}"
        );
    }
}

// ---------------------------------------------------------------------------
// Layered models' optional operator forms (`dispatch-layered-model-forms`),
// against the Reference CPU and the shared `operator_semantics`.
// ---------------------------------------------------------------------------

/// GELU (tanh), `scale`, `softcap` and the `[1]`-broadcast `mul`.
#[test]
fn layered_elementwise_forms_match_reference_cpu() {
    use magnetar_provider_api::operator_semantics;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let x = activations(3, 70, 81);
    let mut scaled = x.clone();
    for value in &mut scaled.data {
        *value *= 4.0;
    }
    let device = upload(&kernels, &scaled);
    let gelu = HostTensor::new(
        scaled.shape.clone(),
        scaled
            .data
            .iter()
            .map(|value| operator_semantics::gelu_tanh(*value))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_close(
        &download(&kernels, &kernels.gelu_tanh(&device).unwrap()),
        &gelu,
    );
    assert_close(
        &download(&kernels, &kernels.scale(&device, 0.25).unwrap()),
        &operator_semantics::scale(&scaled, 0.25).unwrap(),
    );
    assert_close(
        &download(&kernels, &kernels.softcap(&device, 1.5).unwrap()),
        &operator_semantics::softcap(&scaled, 1.5).unwrap(),
    );
    let scalar = HostTensor::new([1], vec![-0.75]).unwrap();
    assert_close(
        &download(
            &kernels,
            &kernels
                .mul_scalar(&device, &upload(&kernels, &scalar))
                .unwrap(),
        ),
        &operator_semantics::mul_broadcast(&scaled, &scalar).unwrap(),
    );
    assert!(kernels.softcap(&device, 0.0).is_err());
    let mut in_place = upload(&kernels, &scaled);
    kernels.scale_in_place(&mut in_place, 0.25).unwrap();
    assert_close(
        &download(&kernels, &in_place),
        &operator_semantics::scale(&scaled, 0.25).unwrap(),
    );
}

/// Per-head RMSNorm with a `[head_dimension]` weight, and without a weight
/// (per row and per head).
#[test]
fn per_head_and_weightless_rmsnorm_match_reference_cpu() {
    use magnetar_provider_api::operator_semantics::rmsnorm_blocks;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let input = activations(5, 4 * 16, 82);
    let weight = activations(1, 16, 83);
    let weight = HostTensor::new([16], weight.data).unwrap();
    let device = upload(&kernels, &input);
    let device_weight = upload(&kernels, &weight);
    for (weight_host, weight_device, heads) in [
        (Some(&weight), Some(&device_weight), Some((4, 16))),
        (None, None, Some((4, 16))),
        (None, None, None),
    ] {
        let expected = rmsnorm_blocks(&input, weight_host, 1e-6, heads).unwrap();
        let actual = kernels
            .rmsnorm_with(&device, weight_device, 1e-6, heads, 0.0)
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
    // Heads that do not tile the row are refused.
    assert!(
        kernels
            .rmsnorm_with(&device, None, 1e-6, Some((3, 16)), 0.0)
            .is_err()
    );
}

/// Partial rotation: only the first `floor(factor * dimension / 2)` pairs
/// rotate, the frequencies still dividing by the whole dimension.
#[test]
fn partial_rope_matches_reference_cpu() {
    use crate::kernels::CudaRopePairing;
    use magnetar_runtime::RopePairing;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let input = activations(6, 2 * 32, 84);
    let device = upload(&kernels, &input);
    for (pairing, cuda_pairing) in [
        (RopePairing::HalfSplit, CudaRopePairing::HalfSplit),
        (RopePairing::Interleaved, CudaRopePairing::Interleaved),
    ] {
        for factor in [0.25_f32, 0.5, 1.0] {
            let expected = magnetar_runtime::reference_cpu::rope_partial(
                &input,
                4.0,
                1.0,
                32,
                3,
                2,
                pairing,
                None,
                Some(factor),
            )
            .unwrap();
            let rotated = (factor as f64 * 32.0 / 2.0).floor() as u64;
            let actual = kernels
                .rope_partial(
                    &device,
                    4.0,
                    1.0,
                    32,
                    3,
                    2,
                    cuda_pairing,
                    None,
                    Some(rotated),
                )
                .unwrap();
            assert_close(&download(&kernels, &actual), &expected);
        }
    }
}

/// `attention.scale` replaces 1/sqrt(head_dimension) in every attention
/// Kernel: decode (split and grouped), the tiled and Tensor Core prefills,
/// and the block Kernel for heads wider than those handle; `None` keeps
/// today's scale exactly.
#[test]
fn scaled_attention_matches_reference_cpu_in_every_kernel() {
    use magnetar_runtime::reference_cpu::attention_scaled;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // (query rows, key rows, heads, kv heads, head dimension, window).
    let shapes = [
        (1_u64, 40_u64, 4_u64, 1_u64, 64_u64, None),
        (1, 40, 4, 1, 256, Some(16_u64)),
        (24, 24, 2, 1, 64, None),
        (24, 24, 2, 2, 128, Some(8)),
        (6, 9, 2, 1, 256, None),
        (5, 5, 2, 1, 512, Some(3)),
    ];
    for (seq, kv_seq, heads, kv_heads, dim, window) in shapes {
        let q = activations(seq, heads * dim, 85);
        let k = activations(kv_seq, kv_heads * dim, 86);
        let v = activations(kv_seq, kv_heads * dim, 87);
        let (dq, dk, dv) = (
            upload(&kernels, &q),
            upload(&kernels, &k),
            upload(&kernels, &v),
        );
        for scale in [None, Some(1.0_f32), Some(0.03)] {
            let expected =
                attention_scaled(&q, &k, &v, heads, dim, Some(kv_heads), window, true, scale)
                    .unwrap();
            let actual = kernels
                .attention_scaled(
                    &dq,
                    &dk,
                    &dv,
                    heads,
                    dim,
                    Some(kv_heads),
                    window,
                    true,
                    None,
                    scale,
                )
                .unwrap();
            let actual = download(&kernels, &actual);
            assert_eq!(actual.shape, expected.shape);
            for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
                assert!(
                    (a - e).abs() <= 2e-3,
                    "shape {:?}, scale {scale:?}, element {index}: cuda={a} reference={e}",
                    (seq, kv_seq, heads, kv_heads, dim, window)
                );
            }
        }
    }
    let q = upload(&kernels, &activations(1, 64, 88));
    assert!(
        kernels
            .attention_scaled(&q, &q, &q, 1, 64, None, None, true, None, Some(f32::NAN))
            .is_err()
    );
}

/// Routed experts with a GELU (tanh) gate and a per-expert output scale,
/// f32 and packed `Q8_0`, prefill and decode.
#[test]
fn moe_experts_with_gelu_and_per_expert_scale_match_reference_cpu() {
    use crate::kernels::CudaMoeOptions;
    use magnetar_provider_api::MoeRouting;
    use magnetar_provider_api::operator_semantics::{
        MoeExpertActivation, MoeExpertOptions, moe_experts_local_with,
    };
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (experts, top_k, hidden, inter) = (6_u64, 2_u64, 64_u64, 32_u64);
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let gate = packed_q8(experts * inter, hidden, true, 91);
    let up = packed_q8(experts * inter, hidden, true, 92);
    let down = packed_q8(experts * hidden, inter, true, 93);
    let (gate_f32, up_f32, down_f32) = (gate.dequantize(), up.dequantize(), down.dequantize());
    let scale = HostTensor::new(
        [experts],
        (0..experts)
            .map(|e| 0.5 + e as f32 * 0.25)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let device_scale = upload(&kernels, &scale);
    for tokens in [1_u64, 9] {
        let h = activations(tokens, hidden, 94);
        let logits = activations(tokens, experts, 95);
        let expected = moe_experts_local_with(
            &h,
            &logits,
            [&gate_f32, &up_f32, &down_f32],
            routing,
            0,
            experts,
            MoeExpertOptions {
                activation: MoeExpertActivation::GeluTanh,
                per_expert_scale: Some(&scale),
            },
        )
        .unwrap();
        let options = CudaMoeOptions {
            gelu_tanh: true,
            per_expert_scale: Some(&device_scale),
        };
        let f32_experts = [&gate_f32, &up_f32, &down_f32].map(|w| upload(&kernels, w));
        let packed_experts = [&gate, &up, &down].map(|w| kernels.upload_packed_weight(w).unwrap());
        for weights in [&f32_experts, &packed_experts] {
            let actual = kernels
                .moe_experts_with(
                    &upload(&kernels, &h),
                    &upload(&kernels, &logits),
                    [&weights[0], &weights[1], &weights[2]],
                    routing,
                    (0, experts),
                    options,
                )
                .unwrap();
            assert_close_relative(&download(&kernels, &actual), &expected);
        }
    }
}

/// YaRN (`express-latent-attention-forms`): DeepSeek-V2-Lite's rotated
/// width and scaling, with an `attention_factor` on `cos` and `sin`, whole
/// and partial rotation, both pairings.
#[test]
fn yarn_rope_matches_reference_cpu() {
    use crate::kernels::CudaRopePairing;
    use magnetar_core::operator::RopeYarnFrequencyScaling;
    use magnetar_runtime::RopePairing;
    use magnetar_runtime::reference_cpu::{RopeFrequencies, rope_scaled};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let scaling = RopeYarnFrequencyScaling {
        factor: 40.0,
        original_context_length: 4096,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: 1.25,
        truncate: true,
    };
    let input = activations(5, 2 * 64, 91);
    let device = upload(&kernels, &input);
    for (pairing, cuda_pairing) in [
        (RopePairing::HalfSplit, CudaRopePairing::HalfSplit),
        (RopePairing::Interleaved, CudaRopePairing::Interleaved),
    ] {
        for position_offset in [0_u64, 300] {
            for factor in [None, Some(0.5_f32)] {
                let expected = rope_scaled(
                    &input,
                    10_000.0,
                    1.0,
                    64,
                    position_offset,
                    2,
                    pairing,
                    RopeFrequencies::Yarn(&scaling),
                    factor,
                )
                .unwrap();
                let rotated = factor.map(|factor| (factor as f64 * 64.0 / 2.0).floor() as u64);
                let actual = kernels
                    .rope_scaled(
                        &device,
                        10_000.0,
                        1.0,
                        64,
                        position_offset,
                        2,
                        cuda_pairing,
                        None,
                        Some(&scaling),
                        rotated,
                    )
                    .unwrap();
                assert_close(&download(&kernels, &actual), &expected);
            }
        }
    }
    // Banded and YaRN together are refused.
    let banded = magnetar_core::operator::RopeBandedFrequencyScaling {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_context_length: 8192,
    };
    assert!(
        kernels
            .rope_scaled(
                &device,
                10_000.0,
                1.0,
                64,
                0,
                2,
                CudaRopePairing::HalfSplit,
                Some(&banded),
                Some(&scaling),
                None,
            )
            .is_err()
    );
}

/// Attention over latent K and V (`latent_kv_width`,
/// `chunk-latent-prefills`): the key rows a pass reads (`key_count`, the
/// queries the last of them) expanded per head by packed projections, from
/// an f32 history and from `tq4` histories with and without an exact head,
/// against the Reference CPU's expansion and attention.
#[test]
fn attention_over_latent_keys_and_values_matches_the_cpu() {
    use magnetar_provider_api::TurboQuantStoreState;
    use magnetar_provider_api::operator_semantics::{latent_keys, latent_values};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // Four heads of 16 + 8 key values and 16 values, 32 latent values.
    let (heads, nope, rope, latent, value) = (4u64, 16u64, 8u64, 32u64, 16u64);
    let (width, head_dimension) = (latent + rope, nope + rope);
    let w_k = packed_q8(heads * nope, latent, true, 86);
    let w_v = packed_q8(heads * value, latent, true, 87);
    let (dw_k, dw_v) = (
        kernels.upload_packed_weight(&w_k).unwrap(),
        kernels.upload_packed_weight(&w_v).unwrap(),
    );
    let (w_k, w_v) = (w_k.dequantize(), w_v.dequantize());
    for (queries, keys, exact, precision) in [
        (70_u64, 260_u64, 0_u64, None),
        (40, 40, 0, None),
        (70, 260, 0, Some(KvStorePrecision::Tq4)),
        (70, 260, 100, Some(KvStorePrecision::Tq4)),
    ] {
        let label = format!("{queries} queries over {keys} keys, {precision:?}, head {exact}");
        let capacity = keys + 9;
        let data = hashed_values((keys * width) as usize, 31 + keys as usize);
        let (store, rows) = match precision {
            None => {
                let mut padded = data.clone();
                padded.resize((capacity * width) as usize, 0.5);
                (
                    upload(
                        &kernels,
                        &HostTensor::new([capacity, width], padded).unwrap(),
                    ),
                    HostTensor::new([keys, width], data.clone()).unwrap(),
                )
            }
            Some(precision) => {
                let mut store = kernels
                    .tq_zeros_with_exact_head(&[capacity, width], precision, 8, exact)
                    .unwrap();
                kernels
                    .kv_write(
                        &mut store,
                        &upload(
                            &kernels,
                            &HostTensor::new([keys, width], data.clone()).unwrap(),
                        ),
                        0,
                    )
                    .unwrap();
                let mut cpu = TurboQuantStoreState::new(precision, 8, width).with_exact_rows(exact);
                let values = cpu.write(&data, 0).unwrap();
                (store, HostTensor::new([keys, width], values).unwrap())
            }
        };
        let q = activations(queries, heads * head_dimension, 88);
        let expected = magnetar_provider_cpu::attention_with_value_width(
            &q,
            &latent_keys(&rows, &w_k, latent, heads).unwrap(),
            &latent_values(&rows, &w_v, latent).unwrap(),
            heads,
            head_dimension,
            value,
            Some(heads),
            None,
            true,
            Some(0.2),
        )
        .unwrap();
        let actual = kernels
            .attention_latent_kv(
                [&upload(&kernels, &q), &store, &store],
                [&dw_k, &dw_v],
                latent,
                [heads, head_dimension],
                Some(value),
                Some(heads),
                None,
                true,
                Some(keys),
                Some(0.2),
            )
            .unwrap();
        let actual = download(&kernels, &actual);
        assert_eq!(actual.shape, expected.shape, "{label}");
        for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (a - e).abs() <= 2e-3,
                "{label}, element {index}: cuda={a} reference={e}"
            );
        }
    }
}

/// The Device time of one latent prefill attention pass
/// (`attention_latent_kv`) at DeepSeek-V2-Lite's shapes (16 heads, 512
/// latent and 64 rope values, 128-wide keys and values, packed `Q8_0`
/// projections): 2,048 queries after 2,048 to 16,384 keys of an f32 and a
/// `tq4` history (with and without a 1,024-row exact head), and of its
/// first step alone (the rows split, a `tq4` history dequantized);
/// diagnostic only.
#[test]
#[ignore = "GPU timing diagnostic"]
fn latent_prefill_attention_times() {
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let context = kernels.stream().context().clone();
    let timing = Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT);
    let time_ms = |repeats: usize, run: &dyn Fn()| -> f32 {
        run();
        let start = context.new_event(timing).unwrap();
        let end = context.new_event(timing).unwrap();
        start.record(kernels.stream()).unwrap();
        for _ in 0..repeats {
            run();
        }
        end.record(kernels.stream()).unwrap();
        start.elapsed_ms(&end).unwrap() / repeats as f32
    };
    let (heads, nope, rope, latent, value) = (16u64, 128u64, 64u64, 512u64, 128u64);
    let width = latent + rope;
    let w_k = kernels
        .upload_packed_weight(&packed_q8(heads * nope, latent, true, 89))
        .unwrap();
    let w_v = kernels
        .upload_packed_weight(&packed_q8(heads * value, latent, true, 90))
        .unwrap();
    let queries = 2048u64;
    let q = upload(&kernels, &activations(queries, heads * (nope + rope), 91));
    for keys in [2048u64, 8192, 16384] {
        let capacity = keys + 64;
        let data = activations(capacity, width, 92);
        let f32_store = upload(&kernels, &data);
        let mut stores = vec![("f32".to_string(), f32_store)];
        for exact in [0u64, 1024] {
            let mut store = kernels
                .tq_zeros_with_exact_head(&[capacity, width], KvStorePrecision::Tq4, 64, exact)
                .unwrap();
            kernels
                .kv_write(&mut store, &upload(&kernels, &data), 0)
                .unwrap();
            stores.push((format!("tq4, head {exact}"), store));
        }
        for (label, store) in &stores {
            let pass = time_ms(3, &|| {
                kernels
                    .attention_latent_kv(
                        [&q, store, store],
                        [&w_k, &w_v],
                        latent,
                        [heads, nope + rope],
                        Some(value),
                        Some(heads),
                        None,
                        true,
                        Some(keys),
                        None,
                    )
                    .unwrap();
            });
            let split = time_ms(3, &|| {
                kernels.latent_split(store, Some(keys), latent).unwrap();
            });
            eprintln!(
                "latent prefill attention, {queries} queries after {keys} keys, {label}: \
                 {pass:.2} ms, of which the split {split:.2} ms"
            );
        }
    }
}

/// Attention over a token selection (`attention.token_selection`,
/// `support-qwen38-flash-next`) against the shared semantics: grouped
/// heads, a window, queries after a longer history (`key_count`), rows of
/// different lengths padded with `-1`, selections that name positions the
/// query may not read (skipped, as the Reference does), and a selection of
/// every causal key, which is dense attention.
#[test]
fn attention_over_a_token_selection_matches_reference_cpu() {
    use magnetar_provider_api::operator_semantics::attention_over_selection;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // (query rows, key rows, heads, kv heads, head dimension, window, how
    // the rows are chosen: 0 every causal key, 1 a sparse stride with the
    // query's own token, 2 sparse and including keys after the query).
    let shapes = [
        (1_u64, 40_u64, 4_u64, 4_u64, 16_u64, None, 0_u32),
        (1, 300, 4, 2, 64, None, 1),
        (5, 5, 2, 2, 8, None, 1),
        (7, 30, 4, 2, 32, None, 1),
        (6, 40, 4, 1, 24, Some(12_u64), 1),
        (3, 50, 2, 2, 16, None, 2),
        (2, 2500, 2, 1, 128, None, 1),
        // Groups of 3, 6, 12 and 16 query heads (a block a KV head), heads wider
        // than a block (288), a window and keys after the query among them.
        (40, 70, 3, 1, 24, None, 1),
        (20, 120, 12, 2, 32, None, 1),
        (36, 300, 24, 2, 256, None, 1),
        (18, 400, 24, 2, 64, Some(100_u64), 2),
        (17, 150, 8, 2, 288, None, 1),
        (33, 130, 16, 1, 16, None, 2),
        (40, 100, 4, 2, 64, None, 1),
        (32, 80, 4, 1, 16, Some(20_u64), 1),
        (32, 90, 6, 1, 32, None, 1),
        (33, 100, 8, 1, 64, None, 2),
        // A decode step's single query, grouped over 12 heads; then a group of 5 and
        // heads wider than 512, which run the block a head.
        (1, 300, 24, 2, 256, None, 1),
        (1, 90, 5, 1, 16, None, 1),
        (2, 60, 3, 1, 600, None, 1),
    ];
    for name in [
        "attention_selected_kernel",
        "attention_selected_group4_kernel",
        "attention_selected_group12_kernel",
        "attention_selected_group16_kernel",
    ] {
        // Local memory per thread means an array left the registers.
        let [registers, local, shared] = kernels.kernel_resources(name).unwrap();
        eprintln!(
            "{name}: {registers} registers, {local} bytes of local memory per thread, \
             {shared} bytes of static shared memory"
        );
    }
    for (seq, kv_seq, heads, kv_heads, dim, window, mode) in shapes {
        let q = activations(seq, heads * dim, 101);
        let k = activations(kv_seq, kv_heads * dim, 102);
        let v = activations(kv_seq, kv_heads * dim, 103);
        // The rows: ascending positions, then -1.
        let offset = kv_seq - seq;
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for row in 0..seq {
            let position = offset + row;
            let mut positions: Vec<u64> = match mode {
                0 => (0..=position).collect(),
                1 => (0..=position)
                    .filter(|key| key % 7 == 0 || *key == position)
                    .collect(),
                _ => (0..kv_seq)
                    .filter(|key| key % 5 == 0 || *key == position)
                    .collect(),
            };
            positions.sort_unstable();
            positions.dedup();
            rows.push(positions.iter().map(|&key| key as f32).collect());
        }
        let slots = rows.iter().map(Vec::len).max().unwrap() as u64;
        let mut data = Vec::with_capacity((seq * slots) as usize);
        for row in &rows {
            data.extend(row);
            data.extend(std::iter::repeat_n(-1.0_f32, slots as usize - row.len()));
        }
        let selection = HostTensor::new(vec![seq, slots], data).unwrap();
        let (dq, dk, dv, ds) = (
            upload(&kernels, &q),
            upload(&kernels, &k),
            upload(&kernels, &v),
            upload(&kernels, &selection),
        );
        for scale in [None, Some(0.07_f32)] {
            let expected = attention_over_selection(
                &q,
                &k,
                &v,
                &selection,
                heads,
                dim,
                Some(kv_heads),
                window,
                true,
                scale,
            )
            .unwrap();
            let actual = kernels
                .attention_selected(
                    &dq,
                    &dk,
                    &dv,
                    &ds,
                    heads,
                    dim,
                    Some(kv_heads),
                    window,
                    true,
                    None,
                    scale,
                )
                .unwrap();
            let actual = download(&kernels, &actual);
            assert_eq!(actual.shape, expected.shape);
            for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
                assert!(
                    (a - e).abs() <= 2e-3,
                    "shape {:?}, scale {scale:?}, element {index}: cuda={a} reference={e}",
                    (seq, kv_seq, heads, kv_heads, dim, window, mode)
                );
            }
        }
    }
    // Dense attention is the selection of every causal key.
    let (q, k, v) = (
        activations(4, 32, 111),
        activations(4, 32, 112),
        activations(4, 32, 113),
    );
    let rows: Vec<f32> = (0..4_u64)
        .flat_map(|row| (0..4).map(move |key| if key <= row { key as f32 } else { -1.0 }))
        .collect();
    let selection = HostTensor::new(vec![4, 4], rows).unwrap();
    let selected = kernels
        .attention_selected(
            &upload(&kernels, &q),
            &upload(&kernels, &k),
            &upload(&kernels, &v),
            &upload(&kernels, &selection),
            4,
            8,
            None,
            None,
            true,
            None,
            None,
        )
        .unwrap();
    let dense = kernels
        .attention_valued(
            &upload(&kernels, &q),
            &upload(&kernels, &k),
            &upload(&kernels, &v),
            4,
            8,
            None,
            None,
            None,
            true,
            None,
            None,
        )
        .unwrap();
    assert_close(&download(&kernels, &selected), &download(&kernels, &dense));
}

/// Attention with V rows narrower than Q and K (`value_head_dimension`,
/// `express-latent-attention-forms`) in the Kernels that serve it: split-key
/// decode (one chunk and several), the tiled prefill Kernel (192-dimension
/// keys, 128-dimension values: several query tiles, a window, grouped
/// heads, queries after a longer history), the block Kernel and the
/// one-thread Kernel (a history too long for the block Kernel's shared
/// memory); equal widths unchanged.
#[test]
fn attention_with_a_value_width_matches_reference_cpu() {
    use magnetar_runtime::reference_cpu::attention_with_value_width;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // (query rows, key rows, heads, kv heads, head dimension, value
    // dimension, window).
    let shapes = [
        (1_u64, 40_u64, 4_u64, 4_u64, 192_u64, 128_u64, None),
        (1, 300, 2, 2, 192, 128, None),
        (1, 300, 4, 2, 24, 16, Some(64_u64)),
        (7, 7, 2, 2, 192, 128, None),
        (130, 130, 3, 3, 192, 128, None),
        (70, 300, 4, 2, 192, 128, None),
        (100, 100, 2, 1, 192, 128, Some(40)),
        (24, 24, 4, 1, 12, 20, Some(8)),
        (3, 13_000, 1, 1, 16, 8, None),
        (6, 9, 2, 2, 64, 64, None),
    ];
    for (seq, kv_seq, heads, kv_heads, dim, value_dim, window) in shapes {
        let q = activations(seq, heads * dim, 92);
        let k = activations(kv_seq, kv_heads * dim, 93);
        let v = activations(kv_seq, kv_heads * value_dim, 94);
        let (dq, dk, dv) = (
            upload(&kernels, &q),
            upload(&kernels, &k),
            upload(&kernels, &v),
        );
        for scale in [None, Some(0.05_f32)] {
            let expected = attention_with_value_width(
                &q,
                &k,
                &v,
                heads,
                dim,
                value_dim,
                Some(kv_heads),
                window,
                true,
                scale,
            )
            .unwrap();
            let actual = kernels
                .attention_valued(
                    &dq,
                    &dk,
                    &dv,
                    heads,
                    dim,
                    Some(value_dim),
                    Some(kv_heads),
                    window,
                    true,
                    None,
                    scale,
                )
                .unwrap();
            let actual = download(&kernels, &actual);
            assert_eq!(actual.shape, expected.shape);
            for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
                assert!(
                    (a - e).abs() <= 2e-3,
                    "shape {:?}, scale {scale:?}, element {index}: cuda={a} reference={e}",
                    (seq, kv_seq, heads, kv_heads, dim, value_dim, window)
                );
            }
        }
    }
    // A decode step over the first rows of a larger store (`key_count`).
    let (heads, dim, value_dim, rows, keys) = (2_u64, 192_u64, 128_u64, 256_u64, 150_u64);
    let q = activations(1, heads * dim, 95);
    let k = activations(rows, heads * dim, 96);
    let v = activations(rows, heads * value_dim, 97);
    let first = |tensor: &HostTensor, width: u64| {
        HostTensor::new(
            [keys, width],
            tensor.data[..(keys * width) as usize].to_vec(),
        )
        .unwrap()
    };
    let expected = attention_with_value_width(
        &q,
        &first(&k, heads * dim),
        &first(&v, heads * value_dim),
        heads,
        dim,
        value_dim,
        None,
        None,
        true,
        None,
    )
    .unwrap();
    let actual = kernels
        .attention_valued(
            &upload(&kernels, &q),
            &upload(&kernels, &k),
            &upload(&kernels, &v),
            heads,
            dim,
            Some(value_dim),
            None,
            None,
            true,
            Some(keys),
            None,
        )
        .unwrap();
    let actual = download(&kernels, &actual);
    assert_eq!(actual.shape, expected.shape);
    for (a, e) in actual.data.iter().zip(&expected.data) {
        assert!((a - e).abs() <= 2e-3, "key_count: cuda={a} reference={e}");
    }
    // V rows of the wrong width are refused.
    let q = upload(&kernels, &activations(1, 2 * 16, 98));
    let k = upload(&kernels, &activations(4, 2 * 16, 99));
    let v = upload(&kernels, &activations(4, 2 * 12, 100));
    assert!(
        kernels
            .attention_valued(&q, &k, &v, 2, 16, Some(8), None, None, true, None, None)
            .is_err()
    );
}

/// Head-wise `concat` (`axis = "heads"`), per head and with the second
/// input's one head given to every head; mismatched shapes refused.
#[test]
fn concat_heads_matches_reference_cpu() {
    use magnetar_provider_api::operator_semantics::concat_heads;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for (heads, a_width, second_heads, b_width) in [(4_u64, 6_u64, 4_u64, 2_u64), (16, 128, 1, 64)]
    {
        let a = activations(5, heads * a_width, 101);
        let b = activations(5, second_heads * b_width, 102);
        let expected = concat_heads(&a, &b, heads, second_heads).unwrap();
        let actual = kernels
            .concat_heads(
                &upload(&kernels, &a),
                &upload(&kernels, &b),
                heads,
                second_heads,
            )
            .unwrap();
        let actual = download(&kernels, &actual);
        assert_eq!(actual.shape, expected.shape);
        assert_eq!(actual.data, expected.data, "{heads} heads");
    }
    let a = upload(&kernels, &activations(5, 12, 103));
    assert!(
        kernels
            .concat_heads(&a, &upload(&kernels, &activations(4, 3, 104)), 4, 1)
            .is_err()
    );
    assert!(
        kernels
            .concat_heads(&a, &upload(&kernels, &activations(5, 6, 105)), 4, 2)
            .is_err()
    );
}

/// `values` (from [`activations`]) reshaped to `shape` and scaled.
fn shaped(shape: &[u64], seed: u32, scale: f32) -> HostTensor {
    let count = shape.iter().product::<u64>();
    let data: Vec<f32> = activations(1, count, seed)
        .data
        .into_iter()
        .map(|value| value * scale)
        .collect();
    HostTensor::new(shape.to_vec(), data).unwrap()
}

/// Qwen4-Exp's four-stream gated residual on the Device
/// (`support-qwen38-flash-next`): `gated-residual` with and without the
/// injection projection, `gated-residual-inject` and `repeat-features` against
/// the shared semantics, on a small geometry and on the export's (4 streams of
/// 2,560 features, rank 320, one token and six), with f32 weights and with
/// bfloat16 ones, which the Device keeps compact.
#[test]
fn the_gated_residual_on_the_device_matches_the_shared_semantics() {
    use magnetar_provider_api::operator_semantics::{
        GatedResidual, gated_residual, gated_residual_inject, repeat_features,
    };
    use magnetar_provider_api::quantization::{bf16_to_f32, f32_to_bf16};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let close = |actual: &HostTensor, expected: &HostTensor, what: &str| {
        assert_eq!(actual.shape, expected.shape, "{what}");
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (a - e).abs() <= 1e-4 * scale,
                "{what}, index {index}: {a} vs {e} (scale {scale})"
            );
        }
    };
    let hc = 4_u64;
    // 70 rows: past the 64 from which the projections run on the Tensor Cores.
    for (hidden, rank, tokens_list) in [
        (16_u64, 8_u64, vec![1_u64, 3, 70]),
        (2560, 320, vec![1, 6, 70]),
        // Four streams of 3072: 48 KiB of dynamic shared memory with nothing left
        // for the static one, so one token takes the separate Kernels.
        (3072, 320, vec![1, 6]),
    ] {
        let width = hc * hidden;
        for bf16 in [false, true] {
            let weight = |shape: &[u64], seed: u32| {
                let mut tensor = shaped(shape, seed, 0.1);
                if bf16 {
                    for value in &mut tensor.data {
                        *value = bf16_to_f32(f32_to_bf16(*value));
                    }
                }
                tensor
            };
            // The norm weight stays what a checkpoint has: small and f32.
            let norm = shaped(&[width], 301, 0.5);
            let (down, up, inject) = (
                weight(&[rank, width], 302),
                weight(&[width, rank], 303),
                weight(&[hc, width], 304),
            );
            let config = GatedResidual {
                hc_count: hc as usize,
                epsilon: 1e-6,
                weight_offset: 1.0,
            };
            for &tokens in &tokens_list {
                let residual = activations(tokens, width, 300);
                let inputs = [
                    residual.clone(),
                    norm.clone(),
                    down.clone(),
                    up.clone(),
                    inject.clone(),
                ];
                let expected = gated_residual(&inputs, config).unwrap();
                let buffers: Vec<CudaDeviceBuffer> = inputs
                    .iter()
                    .enumerate()
                    .map(|(index, tensor)| {
                        if index >= 2 {
                            kernels.upload_weight(tensor).unwrap()
                        } else {
                            upload(&kernels, tensor)
                        }
                    })
                    .collect();
                let (mixed, write) = kernels
                    .gated_residual(
                        [&buffers[0], &buffers[1], &buffers[2], &buffers[3]],
                        Some(&buffers[4]),
                        hc,
                        config.epsilon,
                        config.weight_offset,
                    )
                    .unwrap();
                let label = format!("hidden {hidden}, {tokens} tokens, bf16 {bf16}");
                close(
                    &download(&kernels, &mixed),
                    &expected[0],
                    &format!("mixed, {label}"),
                );
                close(
                    &download(&kernels, &write.expect("write weights")),
                    &expected[1],
                    &format!("write weights, {label}"),
                );
                // The final mixer has no injection projection.
                let (final_mixed, none) = kernels
                    .gated_residual(
                        [&buffers[0], &buffers[1], &buffers[2], &buffers[3]],
                        None,
                        hc,
                        config.epsilon,
                        config.weight_offset,
                    )
                    .unwrap();
                assert!(none.is_none());
                close(
                    &download(&kernels, &final_mixed),
                    &gated_residual(&inputs[..4], config).unwrap()[0],
                    &format!("final, {label}"),
                );
                // The block's output goes back into the streams.
                let block = activations(tokens, hidden, 305);
                let injected =
                    gated_residual_inject(&[residual.clone(), block.clone(), expected[1].clone()])
                        .unwrap();
                let device = kernels
                    .gated_residual_inject(
                        &buffers[0],
                        &upload(&kernels, &block),
                        &upload(&kernels, &expected[1]),
                    )
                    .unwrap();
                close(
                    &download(&kernels, &device),
                    &injected,
                    &format!("inject, {label}"),
                );
                // The embedding becomes the streams.
                let embedding = activations(tokens, hidden, 306);
                let repeated = repeat_features(&embedding, hc as usize).unwrap();
                let device = kernels
                    .repeat_features(&upload(&kernels, &embedding), hc)
                    .unwrap();
                close(
                    &download(&kernels, &device),
                    &repeated,
                    &format!("repeat, {label}"),
                );
            }
        }
    }
}

/// Qwen4-Exp's n-gram PLE on the Device (`support-qwen38-flash-next`) against
/// the shared semantics: a small geometry and the export's streams (4 of
/// 2,560 features, a convolution of 4 taps at a dilation of 3), one token and
/// six, f32 and bfloat16 projections, from a zero history and from the history
/// a first call left, which must equal running the tokens in one call.
#[test]
fn the_ngram_ple_on_the_device_matches_the_shared_semantics() {
    use crate::kernels::NgramPleGeometry;
    use magnetar_provider_api::operator_semantics::{NgramPle, ngram_ple};
    use magnetar_provider_api::quantization::{bf16_to_f32, f32_to_bf16};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let close = |actual: &HostTensor, expected: &HostTensor, what: &str| {
        assert_eq!(actual.shape, expected.shape, "{what}");
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (a - e).abs() <= 1e-4 * scale,
                "{what}, index {index}: {a} vs {e} (scale {scale})"
            );
        }
    };
    let (hc, kernel, dilation) = (4_u64, 4_u64, 3_u64);
    let state_len = (kernel - 1) * dilation;
    for (hidden, embed, tokens_list) in [(16_u64, 24_u64, vec![1_u64, 5]), (2560, 1024, vec![1, 6])]
    {
        let width = hc * hidden;
        for bf16 in [false, true] {
            let weight = |shape: &[u64], seed: u32| {
                let mut tensor = shaped(shape, seed, 0.1);
                if bf16 {
                    for value in &mut tensor.data {
                        *value = bf16_to_f32(f32_to_bf16(*value));
                    }
                }
                tensor
            };
            let (key_proj, value_proj) =
                (weight(&[width, embed], 401), weight(&[hidden, embed], 402));
            let (norm_key, norm_query, norm_conv) = (
                shaped(&[width], 403, 0.5),
                shaped(&[width], 404, 0.5),
                shaped(&[width], 405, 0.5),
            );
            let conv = shaped(&[width, kernel], 406, 0.5);
            let config = NgramPle {
                hc_count: hc as usize,
                epsilon: 1e-6,
                weight_offset: 1.0,
                conv_kernel: kernel as usize,
                conv_dilation: dilation as usize,
            };
            let geometry = NgramPleGeometry {
                hc,
                epsilon: 1e-6,
                weight_offset: 1.0,
                conv_kernel: kernel,
                conv_dilation: dilation,
            };
            for &tokens in &tokens_list {
                let label = format!("hidden {hidden}, {tokens} tokens, bf16 {bf16}");
                let residual = activations(tokens, width, 410);
                let embeddings = activations(tokens, embed, 411);
                let zero = HostTensor::new(
                    vec![width, state_len],
                    vec![0.0; (width * state_len) as usize],
                )
                .unwrap();
                let history = shaped(&[width, state_len], 412, 1.0);
                for (state, state_label) in [(zero, "zero history"), (history, "a history")] {
                    let inputs = [
                        residual.clone(),
                        embeddings.clone(),
                        key_proj.clone(),
                        value_proj.clone(),
                        norm_key.clone(),
                        norm_query.clone(),
                        norm_conv.clone(),
                        conv.clone(),
                        state.clone(),
                    ];
                    let expected = ngram_ple(&inputs, config).unwrap();
                    let buffers: Vec<CudaDeviceBuffer> = inputs
                        .iter()
                        .enumerate()
                        .map(|(index, tensor)| {
                            if index == 2 || index == 3 {
                                kernels.upload_weight(tensor).unwrap()
                            } else {
                                upload(&kernels, tensor)
                            }
                        })
                        .collect();
                    let [out, next] = kernels
                        .ngram_ple(
                            [
                                &buffers[0],
                                &buffers[1],
                                &buffers[2],
                                &buffers[3],
                                &buffers[4],
                                &buffers[5],
                                &buffers[6],
                                &buffers[7],
                                &buffers[8],
                            ],
                            geometry,
                        )
                        .unwrap();
                    close(
                        &download(&kernels, &out),
                        &expected[0],
                        &format!("output, {state_label}, {label}"),
                    );
                    close(
                        &download(&kernels, &next),
                        &expected[1],
                        &format!("history, {state_label}, {label}"),
                    );
                }
            }
        }
    }
}

/// Qwen3.5's forms (`support-qwen38-flash-next`): the zero-centered
/// RMSNorm (`weight_offset`) and the per-head `split` of the query
/// projection.
#[test]
fn qwen3_5_norm_offset_and_per_head_split_match_reference_cpu() {
    use magnetar_provider_api::operator_semantics::rmsnorm_blocks;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    // Per head (a [16] weight over 4 heads) and per row (a [64] weight).
    let input = activations(5, 4 * 16, 106);
    let device = upload(&kernels, &input);
    for (width, heads) in [(16, Some((4, 16))), (64, None)] {
        let weight = shaped(&[width], 107, 0.1);
        let shifted = HostTensor::new(
            [width],
            weight.data.iter().map(|w| w + 1.0).collect::<Vec<_>>(),
        )
        .unwrap();
        let expected = rmsnorm_blocks(&input, Some(&shifted), 1e-6, heads).unwrap();
        let actual = kernels
            .rmsnorm_with(&device, Some(&upload(&kernels, &weight)), 1e-6, heads, 1.0)
            .unwrap();
        assert_close(&download(&kernels, &actual), &expected);
    }
    // Rows of 4 heads of [query (8) | gate (8)].
    let rows = activations(3, 4 * 16, 108);
    let [query, gate] = kernels.split_halves(&upload(&kernels, &rows), 4).unwrap();
    let mut expected = (Vec::new(), Vec::new());
    for block in rows.data.as_chunks::<16>().0 {
        expected.0.extend_from_slice(&block[..8]);
        expected.1.extend_from_slice(&block[8..]);
    }
    assert_close(
        &download(&kernels, &query),
        &HostTensor::new([3, 32], expected.0).unwrap(),
    );
    assert_close(
        &download(&kernels, &gate),
        &HostTensor::new([3, 32], expected.1).unwrap(),
    );
    assert!(kernels.split_halves(&upload(&kernels, &rows), 3).is_err());
}

/// The gated-delta mixer against the shared f32 semantics at one
/// geometry `(key_heads, value_heads, key_dim, value_dim, conv_kernel,
/// hidden)`: a masked five-token prefill from non-zero states, then a
/// one-token decode from the states it returned, then a masked prefill of 37
/// tokens (more than a convolution run of 32), every output compared (the two
/// next states included). `compact` rounds the weights to
/// bfloat16 and uploads them as the loader does, so the large projections
/// are read compact.
fn check_gated_delta_mixer(
    kernels: &CudaKernels,
    (key_heads, value_heads, key_dim, value_dim, conv_kernel, hidden): (
        u64,
        u64,
        u64,
        u64,
        u64,
        u64,
    ),
    compact: bool,
    tolerance: f32,
    sigmoid_gate: bool,
    tiled_value_heads: bool,
) {
    use crate::kernels::GatedDeltaGeometry;
    use magnetar_provider_api::operator_semantics::{
        GatedDeltaMixer, MixerOutputGate, ValueHeadOrder, gated_delta_mixer,
    };
    let channels = 2 * key_heads * key_dim + value_heads * value_dim;
    let value_width = value_heads * value_dim;
    let reference = GatedDeltaMixer {
        key_heads: key_heads as usize,
        value_heads: value_heads as usize,
        key_dim: key_dim as usize,
        value_dim: value_dim as usize,
        conv_kernel: conv_kernel as usize,
        epsilon: 1e-6,
        output_gate: if sigmoid_gate {
            MixerOutputGate::Sigmoid
        } else {
            MixerOutputGate::Silu
        },
        value_head_order: if tiled_value_heads {
            ValueHeadOrder::Tiled
        } else {
            ValueHeadOrder::Grouped
        },
    };
    let geometry = GatedDeltaGeometry {
        key_heads,
        value_heads,
        key_dim,
        value_dim,
        conv_kernel,
        epsilon: 1e-6,
        sigmoid_gate,
        tiled_value_heads,
    };
    let bf16 = |tensor: HostTensor| {
        if !compact {
            return tensor;
        }
        let data: Vec<f32> = tensor
            .data
            .iter()
            .map(|value| f32::from_bits(value.to_bits() & 0xFFFF_0000))
            .collect();
        HostTensor::new(tensor.shape.clone(), data).unwrap()
    };
    // Inputs 3..=11: the projections, convolution, A_log, dt_bias, norm
    // and output projection.
    let weights = [
        shaped(&[channels, hidden], 110, 0.3),
        shaped(&[value_width, hidden], 111, 0.3),
        shaped(&[value_heads, hidden], 112, 0.3),
        shaped(&[value_heads, hidden], 113, 0.3),
        shaped(&[channels, conv_kernel], 114, 0.5),
        shaped(&[value_heads], 115, 0.5),
        shaped(&[value_heads], 116, 0.5),
        shaped(&[value_dim], 117, 0.2),
        shaped(&[hidden, value_width], 118, 0.3),
    ]
    .map(bf16);
    let device_weights = weights
        .iter()
        .map(|tensor| {
            if compact {
                kernels.upload_weight(tensor).unwrap()
            } else {
                upload(kernels, tensor)
            }
        })
        .collect::<Vec<_>>();
    if compact {
        assert!(
            device_weights[0].is_compact() && device_weights[8].is_compact(),
            "the large projections are stored compact"
        );
    }
    let mut states = [
        shaped(&[channels, conv_kernel], 119, 0.5),
        shaped(&[value_heads, key_dim, value_dim], 120, 0.2),
    ];
    let long_mask: Vec<f32> = (0..37)
        .map(|i| if i % 7 == 3 { 0.0 } else { 1.0 })
        .collect();
    for (tokens, mask) in [
        (5u64, Some(vec![1.0, 1.0, 0.0, 1.0, 1.0])),
        (1, None),
        (37, Some(long_mask)),
    ] {
        let hidden_states = shaped(&[tokens, hidden], 121 + tokens as u32, 1.0);
        let mut host = vec![hidden_states, states[0].clone(), states[1].clone()];
        host.extend(weights.iter().cloned());
        if let Some(mask) = &mask {
            host.push(HostTensor::new([tokens], mask.clone()).unwrap());
        }
        let expected = gated_delta_mixer(&host, reference).unwrap();
        let mut device = vec![
            upload(kernels, &host[0]),
            upload(kernels, &states[0]),
            upload(kernels, &states[1]),
        ];
        if let Some(mask) = host.get(12) {
            device.push(upload(kernels, mask));
        }
        let mut inputs: Vec<&CudaDeviceBuffer> = device[..3].iter().collect();
        inputs.extend(&device_weights);
        inputs.extend(device.get(3));
        let actual = kernels.gated_delta_mixer(&inputs, geometry).unwrap();
        for (output, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let actual = download(kernels, actual);
            assert_eq!(actual.shape, expected.shape, "output {output}");
            for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
                assert!(
                    (a - e).abs() <= tolerance * (1.0 + e.abs()),
                    "hidden {hidden}, {tokens} token(s), output {output}, element {index}: \
                     cuda={a} reference={e}"
                );
            }
        }
        states = [expected[1].clone(), expected[2].clone()];
    }
}

/// The gated-delta mixer against the shared f32 semantics across a
/// prefill and a decode step: a small geometry with f32 weights, and a
/// larger one whose projections are read compact (bfloat16), as the
/// checkpoint's are.
#[test]
fn gated_delta_mixer_matches_reference_cpu_across_steps() {
    use crate::kernels::GatedDeltaGeometry;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    check_gated_delta_mixer(&kernels, (2, 4, 16, 8, 4, 24), false, 1e-4, false, false);
    // 512-wide projections: the sums run in another order than the
    // Reference's (strided lanes, then a shuffle tree).
    check_gated_delta_mixer(&kernels, (4, 8, 32, 32, 4, 512), true, 2e-4, false, false);
    // Qwen4-Exp's sigmoid output gate (`output_gate_type`).
    check_gated_delta_mixer(&kernels, (2, 4, 16, 8, 4, 24), false, 1e-4, true, false);
    check_gated_delta_mixer(&kernels, (4, 8, 32, 32, 4, 512), true, 2e-4, true, false);
    // The llama.cpp export's tiled value heads (`value_head_order`), where
    // the value heads outnumber the key heads by more than two.
    check_gated_delta_mixer(&kernels, (2, 6, 16, 8, 4, 24), false, 1e-4, false, true);
    check_gated_delta_mixer(&kernels, (4, 12, 32, 32, 4, 512), true, 2e-4, true, true);
    // The export's key heads of 128 rows (four rows to a load, every lane of four holding rows
    // in every slot), tiled and grouped.
    check_gated_delta_mixer(&kernels, (2, 4, 128, 40, 4, 64), false, 2e-4, true, true);
    check_gated_delta_mixer(&kernels, (2, 4, 128, 24, 4, 32), false, 2e-4, false, false);
    // Any other width reads a row to a load, some lanes without rows in some slots: 48 and 10
    // rows. 24 columns of state in blocks of 32 leave a group of lanes past the last column; the
    // convolutions run from 1 to 8 taps.
    check_gated_delta_mixer(&kernels, (2, 4, 48, 8, 8, 24), false, 1e-4, false, false);
    check_gated_delta_mixer(&kernels, (2, 4, 10, 6, 3, 24), false, 1e-4, false, false);
    check_gated_delta_mixer(&kernels, (1, 2, 4, 4, 1, 8), false, 1e-4, true, false);
    check_gated_delta_mixer(&kernels, (2, 6, 3, 130, 2, 24), false, 1e-4, false, true);
    // Wider key heads than the registers hold are refused.
    let wide = GatedDeltaGeometry {
        key_heads: 2,
        value_heads: 4,
        key_dim: 256,
        value_dim: 8,
        conv_kernel: 4,
        epsilon: 1e-6,
        sigmoid_gate: false,
        tiled_value_heads: false,
    };
    let weight = upload(&kernels, &shaped(&[4, 4], 122, 1.0));
    let inputs = vec![&weight; 12];
    assert!(kernels.gated_delta_mixer(&inputs, wide).is_err());
}

/// The Device time of one gated-delta mixer at the Qwen4-Exp export's geometry (2,560 hidden, 16
/// key heads and 48 value heads of 128, a convolution of 4 taps, the projections' weights
/// compact), by phase, for a decode step and for prompts of 1,024 and 4,032 tokens: the 4K
/// prompt runs the mixer 36 times. Not a conformance check: run it with `--ignored --nocapture`
/// on a GPU (the `Kernel timings` workflow does).
#[test]
#[ignore = "GPU timing diagnostic"]
fn gated_delta_mixer_phase_times() {
    use crate::kernels::GatedDeltaGeometry;
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, key_heads, value_heads, head_dim, conv_kernel) =
        (2560_u64, 16_u64, 48_u64, 128, 4);
    let value_width = value_heads * head_dim;
    let channels = 2 * key_heads * head_dim + value_width;
    let geometry = GatedDeltaGeometry {
        key_heads,
        value_heads,
        key_dim: head_dim,
        value_dim: head_dim,
        conv_kernel,
        epsilon: 1e-6,
        sigmoid_gate: true,
        tiled_value_heads: true,
    };
    // A power of two keeps a value exactly bfloat16, so the large weights are stored compact.
    let compact = |shape: &[u64], seed: u32| {
        let count = shape.iter().product::<u64>() as usize;
        let data: Vec<f32> = bf16_exact_values(count, seed)
            .into_iter()
            .map(|value| value * 0.03125)
            .collect();
        kernels
            .upload_weight(&HostTensor::new(shape.to_vec(), data).unwrap())
            .unwrap()
    };
    let f32_weight =
        |shape: &[u64], seed: u32, scale: f32| upload(&kernels, &shaped(shape, seed, scale));
    let qkv = compact(&[channels, hidden], 1);
    let gate = compact(&[value_width, hidden], 2);
    let alpha = compact(&[value_heads, hidden], 3);
    let beta = compact(&[value_heads, hidden], 4);
    let output = compact(&[hidden, value_width], 5);
    let convolution = f32_weight(&[channels, conv_kernel], 6, 0.5);
    let a_log = f32_weight(&[value_heads], 7, 0.5);
    let dt_bias = f32_weight(&[value_heads], 8, 0.5);
    let norm = f32_weight(&[head_dim], 9, 0.2);
    let conv_state = f32_weight(&[channels, conv_kernel], 10, 0.5);
    let recurrent_state = f32_weight(&[value_heads, head_dim, head_dim], 11, 0.05);
    kernels.time_phases(true);
    for (tokens, repeats) in [(1_u64, 20_u32), (1024, 3), (4032, 3)] {
        let hidden_states = upload(&kernels, &activations(tokens, hidden, 12));
        let inputs = [
            &hidden_states,
            &conv_state,
            &recurrent_state,
            &qkv,
            &gate,
            &alpha,
            &beta,
            &convolution,
            &a_log,
            &dt_bias,
            &norm,
            &output,
        ];
        kernels.gated_delta_mixer(&inputs, geometry).unwrap();
        kernels.reset_phase_timings();
        for _ in 0..repeats {
            kernels.gated_delta_mixer(&inputs, geometry).unwrap();
        }
        let mut phases = kernels.phase_timings();
        phases.sort_by(|a, b| b.2.total_cmp(&a.2));
        let total: f64 = phases.iter().map(|(_, _, seconds)| seconds).sum();
        eprintln!(
            "gated-delta mixer, {tokens} token(s): {:.3} ms a call",
            total * 1e3 / f64::from(repeats)
        );
        for (name, calls, seconds) in phases {
            eprintln!(
                "  {name:<30} {:8.3} ms ({calls} calls)",
                seconds * 1e3 / calls as f64
            );
        }
    }
    kernels.time_phases(false);
}

/// The Device time of one gated residual at the Qwen4-Exp export's geometry (4 streams of 2,560
/// features, rank 320) for a prompt of 4,032 tokens, by phase, with the weights compact (the
/// export keeps them bfloat16: `project_compact`, two products an inner) and the
/// same values stored f32 (`transpose_to_f32` and the three products of
/// `matmul_tcp_split2_kernel`), and the largest difference between the two results. The 4K prompt
/// runs the gated residual 96 times. Not a conformance check: run it with `--ignored --nocapture`
/// on a GPU (the `Kernel timings` workflow does).
#[test]
#[ignore = "GPU timing diagnostic"]
fn gated_residual_prompt_times() {
    if cfg!(debug_assertions) {
        return;
    }
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let (hidden, hc, rank, tokens, repeats) = (2560_u64, 4_u64, 320_u64, 4032_u64, 5_u32);
    let width = hc * hidden;
    let values = |shape: &[u64], seed: u32| {
        let count = shape.iter().product::<u64>() as usize;
        let data: Vec<f32> = bf16_exact_values(count, seed)
            .into_iter()
            .map(|value| value * 0.0625)
            .collect();
        HostTensor::new(shape.to_vec(), data).unwrap()
    };
    let norm = upload(&kernels, &shaped(&[width], 301, 0.5));
    let residual = upload(&kernels, &activations(tokens, width, 300));
    let (down, up, inject) = (
        values(&[rank, width], 302),
        values(&[width, rank], 303),
        values(&[hc, width], 304),
    );
    kernels.time_phases(true);
    let mut results = Vec::new();
    for compact in [false, true] {
        let weights: Vec<CudaDeviceBuffer> = [&down, &up, &inject]
            .into_iter()
            .map(|tensor| {
                if compact {
                    // The injection projection (4 rows) is too small to stay compact.
                    let buffer = kernels.upload_weight(tensor).unwrap();
                    assert!(buffer.is_compact() || tensor.shape[0] < rank);
                    buffer
                } else {
                    upload(&kernels, tensor)
                }
            })
            .collect();
        let run = || {
            kernels
                .gated_residual(
                    [&residual, &norm, &weights[0], &weights[1]],
                    Some(&weights[2]),
                    hc,
                    1e-6,
                    1.0,
                )
                .unwrap()
        };
        run();
        kernels.reset_phase_timings();
        for _ in 0..repeats {
            run();
        }
        let mut phases = kernels.phase_timings();
        phases.sort_by(|a, b| b.2.total_cmp(&a.2));
        let total: f64 = phases.iter().map(|(_, _, seconds)| seconds).sum();
        eprintln!(
            "gated residual, {tokens} tokens, weights {}: {:.3} ms a call",
            if compact { "compact" } else { "f32" },
            total * 1e3 / f64::from(repeats)
        );
        for (name, calls, seconds) in phases {
            eprintln!(
                "  {name:<34} {:8.3} ms ({calls} calls)",
                seconds * 1e3 / calls as f64
            );
        }
        // The same calls with no clock between the phases, as a prompt runs them: the allocation
        // and release of their 165 MB buffers are not waited for, and the stream is drained once
        // at the end (the small write weights' download).
        kernels.time_phases(false);
        let calls = repeats * 4;
        let started = std::time::Instant::now();
        let mut last = None;
        for _ in 0..calls {
            last = Some(run());
        }
        let _ = download(&kernels, &last.unwrap().1.unwrap());
        eprintln!(
            "gated residual, {tokens} tokens, weights {}, no clock between the phases: {:.3} ms a call",
            if compact { "compact" } else { "f32" },
            started.elapsed().as_secs_f64() * 1e3 / f64::from(calls)
        );
        kernels.time_phases(true);
        let (mixed, write) = run();
        results.push((
            download(&kernels, &mixed),
            download(&kernels, &write.unwrap()),
        ));
    }
    kernels.time_phases(false);
    for (what, [f32_result, compact_result]) in [
        ("mixed", [&results[0].0, &results[1].0]),
        ("write weights", [&results[0].1, &results[1].1]),
    ] {
        let scale = f32_result
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        let largest = f32_result
            .data
            .iter()
            .zip(&compact_result.data)
            .fold(0.0_f32, |max, (a, b)| max.max((a - b).abs()));
        let identical = bits(f32_result) == bits(compact_result);
        eprintln!(
            "{what}: compact against f32 weights, largest difference {largest:e} (scale {scale}), bit-identical {identical}"
        );
        assert!(
            largest <= 1e-4 * scale,
            "{what}: {largest} against scale {scale}"
        );
    }
}

/// Qwen4-Exp's QSA selection on the Device (`support-qwen38-flash-next`): the
/// kept token positions of every query equal the shared semantics', for a
/// prompt (queries as many as keys), a decode step (one query, a long
/// history), a chunk that continues a history, and geometries where the
/// budget prunes (and a zero score ties many blocks: the lower block wins).
#[test]
fn the_qsa_selection_on_the_device_matches_the_shared_semantics() {
    use magnetar_provider_api::operator_semantics::{QsaSelect, qsa_select};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    for (heads, dim, ratio, budget, rotary, shapes) in [
        (
            2_usize,
            8_usize,
            4_usize,
            8_usize,
            4_usize,
            vec![(20_u64, 20_u64), (1, 37), (6, 33)],
        ),
        (
            4,
            128,
            4,
            64,
            64,
            vec![(48, 48), (48, 300), (1, 301), (7, 100)],
        ),
    ] {
        let config = QsaSelect {
            head_count: heads,
            head_dim: dim,
            compress_ratio: ratio,
            budget,
            epsilon: 1e-6,
            weight_offset: 1.0,
            rope_base: 10_000.0,
            rotary_dim: rotary,
        };
        for (tokens, key_count) in shapes {
            let seed = (tokens * 7 + key_count) as u32;
            let queries = shaped(&[tokens, (heads * dim) as u64], 500 + seed, 1.0);
            let keys = shaped(&[key_count, dim as u64], 600 + seed, 1.0);
            let norm = shaped(&[dim as u64], 700 + seed, 0.5);
            let expected =
                qsa_select(&[queries.clone(), keys.clone(), norm.clone()], config).unwrap();
            let actual = kernels
                .qsa_select(
                    [
                        &upload(&kernels, &queries),
                        &upload(&kernels, &keys),
                        &upload(&kernels, &norm),
                    ],
                    &config,
                )
                .unwrap()
                .expect("the keys' blocks fit one block's shared memory");
            let actual = download(&kernels, &actual);
            assert_eq!(
                actual.shape, expected.shape,
                "{heads} heads, {tokens} x {key_count}"
            );
            assert_eq!(
                actual.data, expected.data,
                "{heads} heads, {tokens} queries over {key_count} keys"
            );
        }
    }
}

/// One token's layer routed and resolved on the Device (`explore-component-kernel-ir-and-device-routing`,
/// task 2.5): `moe_route_kernel` chooses the experts, a lookup of the arena's slot tables on
/// the Device finds their places, and the grouped Kernels read the places from there. The
/// router chooses the experts the host's router does (ties included), an expert the arena does
/// not hold is listed and adds nothing, and once the host-resolved launch has made the experts
/// resident the routed layer's output is that launch's.
#[test]
fn a_layer_routed_and_resolved_on_the_device_matches_the_host_resolved_launch() {
    use magnetar_provider_api::operator_semantics::{MoeRouting, moe_route};
    use std::collections::BTreeSet;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let h = activations(1, hidden, 61);
    let h_device = upload(&kernels, &h);
    let mut cache = crate::kernels::ExpertCache::with_arena_budget(1 << 30);
    cache.plan_arena(tables.iter().map(|(_, table)| *table));
    // The experts the host-resolved launch has made resident so far.
    let mut held: BTreeSet<u64> = BTreeSet::new();
    let choosing = |first: usize, second: usize| {
        let mut logits = vec![0.0_f32; experts as usize];
        logits[first] = 5.0;
        logits[second] = 4.0;
        logits
    };
    let mut tied_second = vec![0.0_f32; experts as usize];
    tied_second[1] = 5.0;
    tied_second[4] = 4.0;
    tied_second[6] = 4.0;
    let cases: Vec<(&str, Vec<f32>)> = vec![
        ("0 and 1", choosing(0, 1)),
        ("1 and 2", choosing(1, 2)),
        ("5 and 3", choosing(5, 3)),
        ("a tie for the second place", tied_second),
        ("all tied", vec![1.5_f32; experts as usize]),
        ("random", activations(1, experts, 62).data),
        ("1 and 6", choosing(1, 6)),
    ];
    for (case, logits) in cases {
        let logits_host = HostTensor::new([1, experts], logits.clone()).unwrap();
        let logits_device = upload(&kernels, &logits_host);
        let expected = moe_route(&logits, top_k as usize, true);
        let chosen: Vec<u64> = expected.iter().map(|(expert, _)| *expert as u64).collect();
        let routed = |cache: &mut crate::kernels::ExpertCache| {
            let before = kernels.host_transfers();
            let routed = kernels
                .moe_experts_tables_routed(cache, &h_device, &logits_device, tables, routing)
                .unwrap()
                .expect("the forms allow the routed layer");
            // The report: an i32 and an f32 an expert, then the lookup's `ExpertSlots` of 16
            // places (six u64 and an f32 each), two u32 and three lists of 16 words.
            let report = top_k * 8 + 16 * (6 * 8 + 4) + 2 * 4 + 3 * 16 * 4;
            assert_crossed(&kernels, before, [0, 0, 1, report]);
            routed
        };

        // With what the arena holds now: the router's choice, the missing ones listed.
        let first = routed(&mut cache);
        let ids_chosen: Vec<i32> = chosen.iter().map(|&expert| expert as i32).collect();
        assert_eq!(first.routed, ids_chosen, "{case}: the chosen experts");
        for ((_, want), got) in expected.iter().zip(&first.weights) {
            assert!((want - got).abs() <= 1e-5, "{case}: weight {got} vs {want}");
        }
        let mut missing: Vec<u64> = first.missing.iter().map(|(expert, _)| *expert).collect();
        missing.sort_unstable();
        let mut expected_missing: Vec<u64> = chosen
            .iter()
            .copied()
            .filter(|expert| !held.contains(expert))
            .collect();
        expected_missing.sort_unstable();
        assert_eq!(missing, expected_missing, "{case}: the missing experts");
        let ran = first
            .placed
            .iter()
            .filter(|&&offset| offset != u64::MAX)
            .count();
        assert_eq!(ran, chosen.len() - missing.len(), "{case}: the experts run");
        if held.is_empty() {
            // Nothing resident: nothing added, and no value of a slot never filled read.
            assert!(
                download(&kernels, &first.output)
                    .data
                    .iter()
                    .all(|&value| value == 0.0),
                "{case}: an empty arena adds nothing"
            );
        }

        // The host-resolved launch makes the chosen experts resident and is the expected output.
        let expected_output = download(
            &kernels,
            &kernels
                .moe_experts_tables(&mut cache, &h_device, &logits_host, tables, routing)
                .unwrap(),
        );
        held.extend(chosen.iter().copied());

        // Now every chosen expert is held: the routed layer gives the same output.
        let again = routed(&mut cache);
        assert!(again.missing.is_empty(), "{case}: {:?}", again.missing);
        assert_eq!(again.routed, ids_chosen, "{case}: the chosen experts again");
        let actual = download(&kernels, &again.output);
        let scale = expected_output
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, (got, want)) in actual.data.iter().zip(&expected_output.data).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * scale,
                "{case}, index {index}: {got} vs {want} (scale {scale})"
            );
        }
    }
    // What the host spent queueing the layer, for the record (no threshold: the number is read
    // from the log of a run on the runner).
    let logits = HostTensor::new([1, experts], choosing(1, 6)).unwrap();
    let logits_device = upload(&kernels, &logits);
    let mut routed_seconds = Vec::new();
    for _ in 0..50 {
        routed_seconds.push(
            kernels
                .moe_experts_tables_routed(&mut cache, &h_device, &logits_device, tables, routing)
                .unwrap()
                .expect("the forms allow the routed layer")
                .host_seconds,
        );
    }
    routed_seconds.sort_by(f64::total_cmp);
    let mut host_seconds = Vec::new();
    for _ in 0..50 {
        let started = std::time::Instant::now();
        let _ = kernels
            .moe_experts_tables(&mut cache, &h_device, &logits, tables, routing)
            .unwrap();
        host_seconds.push(started.elapsed().as_secs_f64());
    }
    host_seconds.sort_by(f64::total_cmp);
    // Written to the process's stderr directly: the test harness captures what `eprintln!` prints
    // from a test that passes, and this number is meant to be read from the runner's log.
    use std::io::Write as _;
    let _ = writeln!(
        std::io::stderr(),
        "routed layer host time (median of 50, experts held): {:.1} us (min {:.1}, max {:.1}); host-resolved layer: {:.1} us (min {:.1}, max {:.1})",
        routed_seconds[25] * 1e6,
        routed_seconds[0] * 1e6,
        routed_seconds[49] * 1e6,
        host_seconds[25] * 1e6,
        host_seconds[0] * 1e6,
        host_seconds[49] * 1e6
    );
}

/// A stream held by a wait nobody answers (`explore-component-kernel-ir-and-device-routing`, the
/// routed decode mode): the executor's wait for the stream is bounded, tells the caller when it
/// gives up, lets the wait through and closes the signal, so that the next wait is held again and
/// a hang is an error with a state. A wait answered beforehand ends by itself and nothing is let
/// through. The wait is a kernel that spins on mapped host memory, so the test runs in a process
/// that loaded every kernel at its start, and every wait it makes is bounded.
#[test]
fn a_wait_nobody_answers_is_let_through_and_the_stream_goes_idle() {
    if ran_in_an_eager_child(
        "tests_conformance::a_wait_nobody_answers_is_let_through_and_the_stream_goes_idle",
    ) {
        return;
    }
    use crate::kernels::HostSignal;
    use crate::routed_server::{IdleWait, wait_until_idle};
    use std::time::{Duration, Instant};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let signal = HostSignal::new(&kernels).expect("the shared words");
    let patient = Duration::from_secs(30);
    // Answered before it is asked: the wait ends by itself and closes the flag.
    signal.release();
    signal.enqueue_wait(&kernels).expect("queue the wait");
    let mut called = false;
    let outcome = wait_until_idle(&kernels, &signal, patient, patient, || called = true);
    assert_eq!(outcome, IdleWait::Idle);
    assert!(!called, "an answered wait was reported as stuck");
    assert_eq!(signal.snapshot().1, 0, "the wait closes the flag it passed");
    // Not answered: reported once the limit passed, let through, the stream then idle and the
    // words closed.
    signal.enqueue_wait(&kernels).expect("queue the wait");
    let started = Instant::now();
    let mut called = false;
    let outcome = wait_until_idle(
        &kernels,
        &signal,
        Duration::from_millis(300),
        patient,
        || called = true,
    );
    assert_eq!(outcome, IdleWait::Unstuck);
    assert!(called, "the stuck wait was not reported");
    assert!(
        started.elapsed() >= Duration::from_millis(300),
        "the wait was cut short before its limit"
    );
    assert!(kernels.stream_idle().expect("query the stream"));
    let (request, flag, _) = signal.snapshot();
    assert_eq!((request, flag), (0, 0), "the words were not closed");
    // The next wait is held again: no flag was left set to pass it.
    signal.enqueue_wait(&kernels).expect("queue the wait");
    std::thread::sleep(Duration::from_millis(300));
    assert!(
        !kernels.stream_idle().expect("query the stream"),
        "a flag left set let the next wait through"
    );
    signal.release();
    let outcome = wait_until_idle(&kernels, &signal, patient, patient, || {});
    assert_eq!(outcome, IdleWait::Idle);
}

/// A routed server whose wait did not end (`explore-component-kernel-ir-and-device-routing`, the
/// routed decode mode): the executor's wait for the stream reports it once with a state, lets
/// the wait through, and gives the server up, so that no later layer is queued behind a thread
/// that may still be in a serve and release a wait it was not asked to; the executor takes the
/// host's way from then on.
#[test]
fn a_stuck_wait_gives_the_routed_server_up_and_is_reported_once() {
    if ran_in_an_eager_child(
        "tests_conformance::a_stuck_wait_gives_the_routed_server_up_and_is_reported_once",
    ) {
        return;
    }
    use crate::kernels::ExpertCache;
    use crate::routed_server::RoutedServer;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let kernels = Arc::new(kernels);
    let server = RoutedServer::start(
        Arc::clone(&kernels),
        Arc::new(Mutex::new(ExpertCache::default())),
    )
    .expect("start the server");
    assert!(!server.ended(), "a new server is given up");
    // A wait nothing answers: the thread sleeps, since nothing was queued for it.
    server
        .signal()
        .enqueue_wait(&kernels)
        .expect("queue the wait");
    assert!(
        server.wait_idle_for(Duration::from_millis(300), Duration::from_secs(30)),
        "the stream was not brought to rest"
    );
    assert!(kernels.stream_idle().expect("query the stream"));
    assert!(server.ended(), "a stuck wait left the server in use");
    let reason = server.check().expect_err("the stuck wait was not recorded");
    assert!(
        reason.contains("routed layer's wait for the host"),
        "the reason does not say what happened: {reason}"
    );
    assert!(server.check().is_ok(), "the failure was reported twice");
    assert!(server.wait_idle(), "an idle stream was taken as stuck");
}

/// The routed servers alive in the process can be read from outside, without waiting for any
/// lock (a harness that finds the process silent asks for them before it ends it), and a server
/// that was dropped is no longer listed.
#[test]
fn the_routed_servers_alive_can_be_read_from_outside() {
    if ran_in_an_eager_child("tests_conformance::the_routed_servers_alive_can_be_read_from_outside")
    {
        return;
    }
    use crate::kernels::ExpertCache;
    use crate::routed_server::RoutedServer;
    use std::sync::{Arc, Mutex};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let kernels = Arc::new(kernels);
    let before = crate::routed_debug_states().len();
    let server = RoutedServer::start(
        Arc::clone(&kernels),
        Arc::new(Mutex::new(ExpertCache::default())),
    )
    .expect("start the server");
    let states = crate::routed_debug_states();
    assert_eq!(states.len(), before + 1, "{states:?}");
    assert!(
        states.iter().any(|state| state.contains("Some((0, 0))")
            && state.contains("the expert cache's lock is free")),
        "{states:?}"
    );
    drop(server);
    assert_eq!(crate::routed_debug_states().len(), before);
}

/// The Device counts the waits it passes in the words it shares with the host, which the host
/// reads without a call into the driver: the executor's bound on how far ahead of the Device it
/// queues is made of it.
#[test]
fn the_device_counts_the_waits_it_passes_for_the_host_to_read() {
    if ran_in_an_eager_child(
        "tests_conformance::the_device_counts_the_waits_it_passes_for_the_host_to_read",
    ) {
        return;
    }
    use crate::kernels::HostSignal;
    use std::time::{Duration, Instant};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let signal = HostSignal::new(&kernels).expect("allocate the words");
    assert_eq!(signal.passed(), 0, "a new set of words has passed waits");
    for expected in 1..=3_u32 {
        signal.enqueue_wait(&kernels).expect("queue the wait");
        signal.release();
        let started = Instant::now();
        while signal.passed() != expected {
            assert!(
                started.elapsed() < Duration::from_secs(30),
                "the Device did not pass wait {expected}: it counts {}",
                signal.passed()
            );
            std::thread::sleep(Duration::from_micros(100));
        }
        assert_eq!(
            signal.snapshot().1,
            0,
            "the count was visible before the wait closed its flag"
        );
    }
    let started = Instant::now();
    while !kernels.stream_idle().expect("query the stream") {
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the stream stayed busy"
        );
        std::thread::sleep(Duration::from_micros(100));
    }
}

/// The executor is held back while it is as far ahead of the Device as the server allows, and
/// let go as soon as the Device has passed one layer: the bound that keeps a launch from
/// blocking on a full queue of the driver while the Device waits for the thread that serves it.
#[test]
fn the_executor_waits_for_the_device_when_it_is_too_far_ahead() {
    if ran_in_an_eager_child(
        "tests_conformance::the_executor_waits_for_the_device_when_it_is_too_far_ahead",
    ) {
        return;
    }
    use crate::kernels::ExpertCache;
    use crate::routed_server::RoutedServer;
    use std::sync::mpsc::RecvTimeoutError;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    let kernels = Arc::new(kernels);
    let server = RoutedServer::start(
        Arc::clone(&kernels),
        Arc::new(Mutex::new(ExpertCache::default())),
    )
    .expect("start the server");
    let limit = server.lookahead_limit();
    if limit == 0 {
        // The bound is off in this environment: nothing to hold back.
        assert!(server.wait_for_room().is_ok());
        return;
    }
    // Room while fewer layers are queued than the bound.
    for _ in 1..limit {
        server
            .signal()
            .enqueue_wait(&kernels)
            .expect("queue the wait");
        server.queued();
        assert!(server.wait_for_room().is_ok());
    }
    // The last layer the bound allows: nothing is passed, so the next one has to wait.
    server
        .signal()
        .enqueue_wait(&kernels)
        .expect("queue the wait");
    server.queued();
    let (returned, hears) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let outcome = server.wait_for_room();
            let _ = returned.send(outcome);
        });
        assert_eq!(
            hears.recv_timeout(Duration::from_millis(300)),
            Err(RecvTimeoutError::Timeout),
            "the executor was not held back at the bound"
        );
        // The Device passes one wait, and the executor goes on.
        server.signal().release();
        let outcome = hears
            .recv_timeout(Duration::from_secs(30))
            .expect("the executor was not let go once the Device passed a layer");
        assert!(outcome.is_ok(), "{outcome:?}");
    });
    // Let the rest of the waits through, so that the stream is left at rest.
    let started = Instant::now();
    while !kernels.stream_idle().expect("query the stream") {
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the stream stayed busy"
        );
        server.signal().release();
        std::thread::sleep(Duration::from_micros(200));
    }
    server.signal().reset();
}

/// The routed layer captured into one graph that waits for the host (`explore-component-kernel-ir-
/// and-device-routing`, task 2.6): with the arena empty every chosen expert is missed and a host
/// thread serves them through the arena's own stream while the graph waits on the Kernels'; with
/// them held the layer releases itself and the host is not asked; with a window of ten moved by
/// three it asks for three. Each launch's output is the host-resolved layer's. A watchdog releases
/// a wait that nothing ended, so a defect fails the test and does not hold the runner.
#[test]
fn a_captured_layer_waits_for_the_host_to_serve_its_misses() {
    if ran_in_an_eager_child(
        "tests_conformance::a_captured_layer_waits_for_the_host_to_serve_its_misses",
    ) {
        return;
    }
    use crate::kernels::{ExpertCache, HostSignal};
    use magnetar_provider_api::operator_semantics::MoeRouting;
    use std::io::Write as _;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
    use std::time::{Duration, Instant};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, ids) =
        moe_test_setup_sized(
            PackedWeightFormat::Iq2S,
            PackedWeightFormat::Q2_0,
            64,
            64,
            10,
        );
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let h = activations(1, hidden, 71);
    let h_device = upload(&kernels, &h);
    // Logits choosing the `top_k` experts from `first` on, with distinct values.
    let choosing = |first: usize| {
        let mut logits = vec![-1.0_f32; experts as usize];
        for at in 0..top_k as usize {
            logits[first + at] = 5.0 - 0.1 * at as f32;
        }
        logits
    };
    let mut logits_device = upload(
        &kernels,
        &HostTensor::new([1, experts], choosing(0)).unwrap(),
    );
    let mut cache = ExpertCache::with_arena_budget(1 << 30);
    cache.plan_arena(tables.iter().map(|(_, table)| *table));
    let mut reference = ExpertCache::with_arena_budget(1 << 30);
    reference.plan_arena(tables.iter().map(|(_, table)| *table));
    let signal = HostSignal::new(&kernels).expect("the shared words allocate");
    let captured = kernels
        .capture_routed_layer(
            &mut cache,
            &h_device,
            &logits_device,
            tables,
            routing,
            &signal,
        )
        .unwrap()
        .expect("the forms allow the captured layer");

    let mut report = Vec::new();
    let mut run = |label: &str, first: usize, cache: &mut ExpertCache| {
        let logits = choosing(first);
        kernels.write_into(&mut logits_device, &logits).unwrap();
        let logits_host = HostTensor::new([1, experts], logits).unwrap();
        let expected = download(
            &kernels,
            &kernels
                .moe_experts_tables(&mut reference, &h_device, &logits_host, tables, routing)
                .unwrap(),
        );
        let done = AtomicBool::new(false);
        let fired = AtomicBool::new(false);
        // What the server was doing, for the line the watchdog writes: 0 looking for a request,
        // 1 serving one, 2 released it.
        let phase = AtomicU32::new(0);
        let started = Instant::now();
        let (served, actual, wall) = std::thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !done.load(Ordering::Acquire) {
                    if Instant::now() > deadline {
                        fired.store(true, Ordering::Release);
                        let (request, flag, missed) = signal.snapshot();
                        let _ = writeln!(
                            std::io::stderr(),
                            "captured routed layer, {label}: the watchdog fired with request {request}, flag {flag}, missed {missed}, the server's phase {}",
                            phase.load(Ordering::Acquire)
                        );
                        signal.release();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
            let server = scope.spawn(|| {
                let (mut matrices, mut seconds, mut requests) = (0_u64, 0.0_f64, 0_u32);
                while !done.load(Ordering::Acquire) {
                    if !signal.requested() {
                        std::hint::spin_loop();
                        continue;
                    }
                    phase.store(1, Ordering::Release);
                    let chosen = signal.chosen();
                    signal.take_request();
                    let (loaded, took) = kernels
                        .serve_routed_misses(cache, tables, routing, &chosen)
                        .expect("the misses are served");
                    signal.release();
                    phase.store(2, Ordering::Release);
                    matrices += loaded;
                    seconds += took;
                    requests += 1;
                }
                (matrices, seconds, requests)
            });
            captured.launch().unwrap();
            let actual = download(&kernels, captured.output());
            let wall = started.elapsed().as_secs_f64();
            done.store(true, Ordering::Release);
            (server.join().unwrap(), actual, wall)
        });
        assert!(
            !fired.load(Ordering::Acquire),
            "{label}: nothing ended the layer's wait before the watchdog did"
        );
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, (got, want)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * scale,
                "{label}, index {index}: {got} vs {want} (scale {scale})"
            );
        }
        // The graph has finished: nothing waits for a load, so the retired events can go.
        cache.reap_retired_events();
        let (chosen, run) = captured.chosen_and_run(&kernels).unwrap();
        let want: Vec<i32> = (first as i32..first as i32 + top_k as i32).collect();
        let mut chosen_sorted = chosen.clone();
        chosen_sorted.sort_unstable();
        assert_eq!(chosen_sorted, want, "{label}: the chosen experts");
        assert_eq!(
            run, top_k as usize,
            "{label}: every expert ran after the wait"
        );
        (served, wall)
    };
    // Ten missed experts, then none, then windows moved by three, then ten new ones.
    let line = |label: &str, ((matrices, seconds, requests), wall): ((u64, f64, u32), f64)| {
        format!(
            "{label}: layer {:.0} us, the host served {requests} request(s) of {matrices} matrices in {:.0} us",
            wall * 1e6,
            seconds * 1e6
        )
    };
    let first = run("10 missed (cold)", 0, &mut cache);
    assert_eq!(
        (first.0.0, first.0.2),
        (30, 1),
        "ten experts of three matrices, one request"
    );
    report.push(line("10 missed (cold)", first));
    let none = run("0 missed", 0, &mut cache);
    assert_eq!(
        (none.0.0, none.0.2),
        (0, 0),
        "nothing missed asks the host for nothing"
    );
    report.push(line("0 missed", none));
    let mut quiet = Vec::new();
    for _ in 0..20 {
        let sample = run("0 missed (again)", 0, &mut cache);
        assert_eq!(sample.0.2, 0, "no request when every expert is held");
        quiet.push(sample.1);
    }
    quiet.sort_by(f64::total_cmp);
    report.push(format!(
        "0 missed, median of 20: layer {:.0} us (min {:.0}, max {:.0})",
        quiet[10] * 1e6,
        quiet[0] * 1e6,
        quiet[19] * 1e6
    ));
    for start in [3_usize, 6, 9, 12, 15] {
        let moved = run("3 missed", start, &mut cache);
        assert_eq!(
            (moved.0.0, moved.0.2),
            (9, 1),
            "three experts of three matrices, one request"
        );
        report.push(line(&format!("3 missed (window at {start})"), moved));
    }
    // The window at 15 held up to expert 24: these start past it and past one another.
    for start in [25_usize, 35, 45] {
        let fresh = run("10 missed", start, &mut cache);
        assert_eq!(
            (fresh.0.0, fresh.0.2),
            (30, 1),
            "ten experts of three matrices, one request"
        );
        report.push(line(&format!("10 missed (window at {start})"), fresh));
    }
    // Written to the process's stderr directly: the test harness captures what `eprintln!`
    // prints from a test that passes, and these numbers are meant to be read from the runner's log.
    let mut stderr = std::io::stderr();
    for entry in &report {
        let _ = writeln!(stderr, "captured routed layer, {entry}");
    }
}

/// A captured layer served from an arena too small for its windows (eight slots a class, three
/// experts a window): each window's misses evict what the layer does not read and never what it
/// holds and reads after the wait, even when those experts are the arena's least recently used
/// (the windows `[2, 3, 60]` after `[3, 4, 5]` hold 2 and 3 as the oldest). Each output is the
/// host-resolved layer's, and every expert runs.
#[test]
fn a_captured_layer_served_from_a_full_arena_evicts_only_what_it_does_not_read() {
    if ran_in_an_eager_child(
        "tests_conformance::a_captured_layer_served_from_a_full_arena_evicts_only_what_it_does_not_read",
    ) {
        return;
    }
    use crate::kernels::{ExpertCache, HostSignal};
    use magnetar_provider_api::operator_semantics::MoeRouting;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, ids) =
        moe_test_setup_sized(
            PackedWeightFormat::Iq2S,
            PackedWeightFormat::Q2_0,
            64,
            64,
            3,
        );
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let h = activations(1, hidden, 73);
    let h_device = upload(&kernels, &h);
    // Logits choosing exactly `chosen`, with distinct values.
    let choosing = |chosen: &[usize]| {
        let mut logits = vec![-1.0_f32; experts as usize];
        for (at, &expert) in chosen.iter().enumerate() {
            logits[expert] = 5.0 - 0.1 * at as f32;
        }
        logits
    };
    let mut logits_device = upload(
        &kernels,
        &HostTensor::new([1, experts], choosing(&[0, 1, 2])).unwrap(),
    );
    // One byte of budget: the arena's smallest, eight slots a class.
    let mut cache = ExpertCache::with_arena_budget(1);
    cache.plan_arena(tables.iter().map(|(_, table)| *table));
    let mut reference = ExpertCache::with_arena_budget(1 << 30);
    reference.plan_arena(tables.iter().map(|(_, table)| *table));
    let signal = HostSignal::new(&kernels).expect("the shared words allocate");
    let captured = kernels
        .capture_routed_layer(
            &mut cache,
            &h_device,
            &logits_device,
            tables,
            routing,
            &signal,
        )
        .unwrap()
        .expect("the forms allow the captured layer");
    let windows: [[usize; 3]; 6] = [
        [0, 1, 2],
        [3, 4, 5],
        [2, 3, 60],
        [4, 5, 61],
        [0, 60, 62],
        [3, 61, 63],
    ];
    for window in windows {
        let logits = choosing(&window);
        kernels.write_into(&mut logits_device, &logits).unwrap();
        let logits_host = HostTensor::new([1, experts], logits).unwrap();
        let expected = download(
            &kernels,
            &kernels
                .moe_experts_tables(&mut reference, &h_device, &logits_host, tables, routing)
                .unwrap(),
        );
        let done = AtomicBool::new(false);
        let fired = AtomicBool::new(false);
        let actual = std::thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = Instant::now() + Duration::from_secs(10);
                while !done.load(Ordering::Acquire) {
                    if Instant::now() > deadline {
                        fired.store(true, Ordering::Release);
                        signal.release();
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
            let server = scope.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    if !signal.requested() {
                        std::hint::spin_loop();
                        continue;
                    }
                    let chosen = signal.chosen();
                    signal.take_request();
                    kernels
                        .serve_routed_misses(&mut cache, tables, routing, &chosen)
                        .expect("the misses are served");
                    signal.release();
                }
            });
            captured.launch().unwrap();
            let actual = download(&kernels, captured.output());
            done.store(true, Ordering::Release);
            server.join().unwrap();
            actual
        });
        cache.reap_retired_events();
        assert!(
            !fired.load(Ordering::Acquire),
            "{window:?}: nothing ended the layer's wait before the watchdog did"
        );
        let scale = expected
            .data
            .iter()
            .fold(1.0_f32, |max, value| max.max(value.abs()));
        for (index, (got, want)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * scale,
                "{window:?}, index {index}: {got} vs {want} (scale {scale})"
            );
        }
        let (chosen, run) = captured.chosen_and_run(&kernels).unwrap();
        let mut chosen_sorted = chosen.clone();
        chosen_sorted.sort_unstable();
        let want: Vec<i32> = window.iter().map(|&expert| expert as i32).collect();
        let mut want_sorted = want.clone();
        want_sorted.sort_unstable();
        assert_eq!(chosen_sorted, want_sorted, "{window:?}: the chosen experts");
        assert_eq!(
            run, top_k as usize,
            "{window:?}: every expert ran after the wait"
        );
    }
    assert!(
        cache.stats().evictions > 0,
        "the arena never filled, so the test checked nothing: {:?}",
        cache.stats()
    );
}

/// What one round of a captured step cost the host: the requests it served, the matrices it
/// loaded, and the seconds from the launch to the first output.
struct StepRound {
    requests: u32,
    matrices: u64,
    wall: f64,
}

/// A captured step of `count` routed layers over tables of their own (the same bytes under
/// distinct ids, `top_k` experts each) in an arena of `budget` bytes, launched once for each of
/// `rounds` (`rounds[r][layer]` is the experts that layer's router chooses in round `r`). A host
/// thread serves each request for the layer the signal names. Every layer's output is checked
/// against the host-resolved layer's; a watchdog releases the waits when nothing ended them, so a
/// defect fails the test and does not hold the runner. Returns each round's cost and the arena's
/// evictions.
fn run_captured_step(
    kernels: &crate::kernels::CudaKernels,
    count: usize,
    top_k: u64,
    budget: u64,
    rounds: &[Vec<Vec<usize>>],
) -> (Vec<StepRound>, u64) {
    use crate::kernels::{ExpertCache, HostSignal, RoutedStepLayer};
    use magnetar_core::TensorResourceId;
    use magnetar_provider_api::operator_semantics::MoeRouting;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    let (hidden, _inter, experts, _, [gate, up, down], _dense, _ids) = moe_test_setup_sized(
        PackedWeightFormat::Iq2S,
        PackedWeightFormat::Q2_0,
        64,
        64,
        top_k,
    );
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let ids: Vec<[TensorResourceId; 3]> = (0..count)
        .map(|at| {
            [
                TensorResourceId::new(format!("step-{at}-gate")),
                TensorResourceId::new(format!("step-{at}-up")),
                TensorResourceId::new(format!("step-{at}-down")),
            ]
        })
        .collect();
    let tables_of = |at: usize| {
        [
            (&ids[at][0], &gate),
            (&ids[at][1], &up),
            (&ids[at][2], &down),
        ]
    };
    let hs: Vec<HostTensor> = (0..count)
        .map(|at| activations(1, hidden, 90 + at as u32))
        .collect();
    let h_devices: Vec<_> = hs.iter().map(|h| upload(kernels, h)).collect();
    // Logits choosing exactly `chosen`, with distinct values.
    let choosing = |chosen: &[usize]| {
        let mut logits = vec![-1.0_f32; experts as usize];
        for (at, &expert) in chosen.iter().enumerate() {
            logits[expert] = 5.0 - 0.01 * at as f32;
        }
        logits
    };
    let mut logits_devices: Vec<_> = (0..count)
        .map(|at| {
            upload(
                kernels,
                &HostTensor::new([1, experts], choosing(&rounds[0][at])).unwrap(),
            )
        })
        .collect();
    let mut cache = ExpertCache::with_arena_budget(budget);
    cache.plan_arena((0..count).flat_map(tables_of).map(|(_, table)| table));
    let mut reference = ExpertCache::with_arena_budget(1 << 30);
    reference.plan_arena((0..count).flat_map(tables_of).map(|(_, table)| table));
    let signal = HostSignal::new(kernels).expect("the shared words allocate");
    let captured = {
        let layers: Vec<RoutedStepLayer<'_>> = (0..count)
            .map(|at| RoutedStepLayer {
                h: &h_devices[at],
                logits: &logits_devices[at],
                tables: tables_of(at),
            })
            .collect();
        kernels
            .capture_routed_step(&mut cache, &layers, routing, &signal)
            .unwrap()
            .expect("the forms allow the captured step")
    };
    let mut costs = Vec::new();
    for (round, chosen) in rounds.iter().enumerate() {
        let mut expected = Vec::new();
        for (at, window) in chosen.iter().enumerate() {
            let logits = choosing(window);
            kernels
                .write_into(&mut logits_devices[at], &logits)
                .unwrap();
            let logits_host = HostTensor::new([1, experts], logits).unwrap();
            expected.push(download(
                kernels,
                &kernels
                    .moe_experts_tables(
                        &mut reference,
                        &h_devices[at],
                        &logits_host,
                        tables_of(at),
                        routing,
                    )
                    .unwrap(),
            ));
        }
        let done = AtomicBool::new(false);
        let fired = AtomicBool::new(false);
        let started = Instant::now();
        let ((requests, matrices), actual, wall) = std::thread::scope(|scope| {
            scope.spawn(|| {
                let deadline = Instant::now() + Duration::from_secs(20);
                while !done.load(Ordering::Acquire) {
                    if Instant::now() > deadline {
                        // Release every wait that is left, so that the graph ends.
                        fired.store(true, Ordering::Release);
                        signal.release();
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            });
            let server = scope.spawn(|| {
                let (mut requests, mut matrices) = (0_u32, 0_u64);
                while !done.load(Ordering::Acquire) {
                    if !signal.requested() {
                        std::hint::spin_loop();
                        continue;
                    }
                    let layer = signal.layer();
                    let chosen = signal.chosen();
                    signal.take_request();
                    let (loaded, _) = kernels
                        .serve_routed_misses(&mut cache, tables_of(layer), routing, &chosen)
                        .expect("the misses are served");
                    signal.release();
                    requests += 1;
                    matrices += loaded;
                }
                (requests, matrices)
            });
            captured.launch().unwrap();
            let first = download(kernels, &captured.outputs()[0]);
            let wall = started.elapsed().as_secs_f64();
            let mut actual = vec![first];
            actual.extend(
                captured.outputs()[1..]
                    .iter()
                    .map(|out| download(kernels, out)),
            );
            done.store(true, Ordering::Release);
            (server.join().unwrap(), actual, wall)
        });
        assert!(
            !fired.load(Ordering::Acquire),
            "round {round}: nothing ended a wait of the step before the watchdog did"
        );
        for (at, (got, want)) in actual.iter().zip(&expected).enumerate() {
            let scale = want
                .data
                .iter()
                .fold(1.0_f32, |max, value| max.max(value.abs()));
            for (index, (g, w)) in got.data.iter().zip(&want.data).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * scale,
                    "round {round}, layer {at}, index {index}: {g} vs {w} (scale {scale})"
                );
            }
        }
        // The graph has finished: nothing waits for a load, so the retired events can go.
        cache.reap_retired_events();
        costs.push(StepRound {
            requests,
            matrices,
            wall,
        });
    }
    (costs, cache.stats().evictions)
}

/// The first increment of task 2.7: several routed layers in one graph, each waiting for the
/// host, one host thread serving each request for the layer the signal names. Six layers with
/// tables of their own, cold, hot and moved by three; six layers in an arena of eight slots a
/// class, which each layer's request evicts from; and forty-eight layers (the decode step's
/// number of waits), whose wall time is written for the runner's log.
#[test]
fn a_captured_step_waits_for_the_host_at_each_of_its_layers() {
    if ran_in_an_eager_child(
        "tests_conformance::a_captured_step_waits_for_the_host_at_each_of_its_layers",
    ) {
        return;
    }
    use std::io::Write as _;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let window = |layer: usize, shift: usize, width: usize| -> Vec<usize> {
        let first = (layer * 5 + shift) % (64 - width);
        (first..first + width).collect()
    };
    // Six layers, ten experts each: all missed, none missed, three missed.
    let rounds: Vec<Vec<Vec<usize>>> = [0, 0, 3, 3, 6]
        .iter()
        .map(|&shift| (0..6).map(|layer| window(layer, shift, 10)).collect())
        .collect();
    let (costs, _) = run_captured_step(&kernels, 6, 10, 1 << 30, &rounds);
    let wanted = [6, 0, 6, 0, 6];
    for (round, (cost, want)) in costs.iter().zip(wanted).enumerate() {
        assert_eq!(cost.requests, want, "round {round}: the host's requests");
    }
    assert_eq!(
        costs[0].matrices,
        6 * 10 * 3,
        "the cold round loads every matrix"
    );
    assert_eq!(
        costs[2].matrices,
        6 * 3 * 3,
        "three experts a layer are new"
    );
    // Six layers of three experts in eight slots a class: each request evicts.
    let rounds: Vec<Vec<Vec<usize>>> = (0..4)
        .map(|round| (0..6).map(|layer| window(layer, 11 * round, 3)).collect())
        .collect();
    let (_, evictions) = run_captured_step(&kernels, 6, 3, 1, &rounds);
    assert!(evictions > 0, "the arena was too small to hold every layer");
    // Forty-eight layers: the number of waits of a decode step.
    let shifts = [0, 0, 0, 0, 0, 0, 3, 6, 9, 12, 15];
    let rounds: Vec<Vec<Vec<usize>>> = shifts
        .iter()
        .map(|&shift| (0..48).map(|layer| window(layer, shift, 10)).collect())
        .collect();
    let (costs, _) = run_captured_step(&kernels, 48, 10, 1 << 30, &rounds);
    let median = |rows: &[&StepRound]| {
        let mut walls: Vec<f64> = rows.iter().map(|cost| cost.wall).collect();
        walls.sort_by(f64::total_cmp);
        walls[walls.len() / 2]
    };
    let cold = &costs[0];
    let hot: Vec<&StepRound> = costs[1..6].iter().collect();
    let moved: Vec<&StepRound> = costs[6..].iter().collect();
    let _ = writeln!(
        std::io::stderr(),
        "captured step of 48 layers (experts from host memory, one run): cold {:.1} ms, {} requests, {} matrices; hot, median of 5: {:.2} ms, {} requests; moved by three, median of 5: {:.2} ms, {} requests, {} matrices a step",
        cold.wall * 1e3,
        cold.requests,
        cold.matrices,
        median(&hot) * 1e3,
        hot.iter().map(|cost| cost.requests).max().unwrap_or(0),
        median(&moved) * 1e3,
        moved[0].requests,
        moved[0].matrices
    );
    for cost in &hot {
        assert_eq!(cost.requests, 0, "a step of held experts asks nothing");
    }
    for cost in &moved {
        assert_eq!(cost.requests, 48, "every layer misses three experts");
    }
}

/// An arena that holds a handful of matrices evicts the experts it chose least recently: the
/// Device's slot table follows (the evicted experts are listed as missing and add nothing, the
/// ones that stayed still run), and an arena given an expert again finds it in its table.
#[test]
fn the_device_slot_table_follows_the_arena_through_evictions() {
    use magnetar_provider_api::operator_semantics::MoeRouting;
    let Some(kernels) = kernels_or_skip() else {
        return;
    };
    kernels.set_int8_activations(int8_mode(true));
    let (hidden, _inter, experts, top_k, [gate_table, up_table, down_table], _dense, ids) =
        moe_test_setup_shaped(PackedWeightFormat::Iq2S, PackedWeightFormat::Q2_0, 64);
    let tables = [
        (&ids[0], &gate_table),
        (&ids[1], &up_table),
        (&ids[2], &down_table),
    ];
    let routing = MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let h = activations(1, hidden, 63);
    let h_device = upload(&kernels, &h);
    // The fewest slots a geometry gets (eight) hold the gate and up matrices of four experts:
    // the fifth expert chosen evicts the least recently used.
    let mut cache = crate::kernels::ExpertCache::with_arena_budget(1);
    cache.plan_arena(tables.iter().map(|(_, table)| *table));
    let choosing = |first: usize, second: usize| {
        let mut logits = vec![0.0_f32; experts as usize];
        logits[first] = 5.0;
        logits[second] = 4.0;
        HostTensor::new([1, experts], logits).unwrap()
    };
    let missing_of = |cache: &mut crate::kernels::ExpertCache, logits: &HostTensor| {
        let device = upload(&kernels, logits);
        let routed = kernels
            .moe_experts_tables_routed(cache, &h_device, &device, tables, routing)
            .unwrap()
            .expect("the forms allow the routed layer");
        let mut missing: Vec<u64> = routed.missing.iter().map(|(expert, _)| *expert).collect();
        missing.sort_unstable();
        missing
    };
    // Experts 0 and 1, then 2 and 3, then 4 and 5, each made resident by the host-resolved launch.
    for (first, second) in [(0, 1), (2, 3), (4, 5)] {
        let logits = choosing(first, second);
        kernels
            .moe_experts_tables(&mut cache, &h_device, &logits, tables, routing)
            .unwrap();
    }
    let evicted = cache.stats().evictions;
    assert!(
        evicted > 0,
        "the arena must have evicted: {:?}",
        cache.stats()
    );
    // The least recently used experts (0 and 1) left; the last ones chosen (4 and 5) are held.
    assert_eq!(missing_of(&mut cache, &choosing(4, 5)), Vec::<u64>::new());
    assert_eq!(missing_of(&mut cache, &choosing(0, 1)), vec![0, 1]);
    // The host-resolved launch brings them back (evicting 2 and 3), and the table follows.
    kernels
        .moe_experts_tables(&mut cache, &h_device, &choosing(0, 1), tables, routing)
        .unwrap();
    assert_eq!(missing_of(&mut cache, &choosing(0, 1)), Vec::<u64>::new());
    assert_eq!(missing_of(&mut cache, &choosing(2, 3)), vec![2, 3]);
}
