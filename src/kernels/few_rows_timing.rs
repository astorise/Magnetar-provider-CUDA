//! Diagnostic: the Device time of the candidate kernels for a matmul of a few
//! rows, whose bits are first checked against the one-row kernel's.

use cudarc::driver::{LaunchConfig, PushKernelArg, sys::CUevent_flags::CU_EVENT_DEFAULT};
use magnetar_provider_api::HostTensor;

use super::{CudaDeviceBuffer, CudaKernels};

/// A candidate: its matmul and gated-matmul kernels, rows of a block, lanes.
type Candidate = (&'static str, &'static str, u64, u32);

const CANDIDATES: [Candidate; 12] = [
    (
        "matmul_split_k_kernel",
        "gated_matmul_split_k_kernel",
        1,
        32,
    ),
    (
        "matmul_split_k_2_rows_kernel",
        "gated_matmul_split_k_2_rows_kernel",
        2,
        32,
    ),
    (
        "matmul_split_k_4_rows_kernel",
        "gated_matmul_split_k_4_rows_kernel",
        4,
        32,
    ),
    (
        "matmul_split_k_rows_kernel",
        "gated_matmul_split_k_rows_kernel",
        8,
        32,
    ),
    (
        "matmul_pair_1_4_kernel",
        "gated_matmul_pair_1_4_kernel",
        1,
        16,
    ),
    (
        "matmul_pair_1_8_kernel",
        "gated_matmul_pair_1_8_kernel",
        1,
        16,
    ),
    (
        "matmul_pair_2_4_kernel",
        "gated_matmul_pair_2_4_kernel",
        2,
        16,
    ),
    (
        "matmul_pair_2_8_kernel",
        "gated_matmul_pair_2_8_kernel",
        2,
        16,
    ),
    (
        "matmul_pair_4_4_kernel",
        "gated_matmul_pair_4_4_kernel",
        4,
        16,
    ),
    (
        "matmul_pair_4_8_kernel",
        "gated_matmul_pair_4_8_kernel",
        4,
        16,
    ),
    (
        "matmul_pair_8_2_kernel",
        "gated_matmul_pair_8_2_kernel",
        8,
        16,
    ),
    (
        "matmul_pair_8_4_kernel",
        "gated_matmul_pair_8_4_kernel",
        8,
        16,
    ),
];

fn values(count: u64, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let bits = ((state >> 33) as u32 & 0x807F_0000) | 0x3E00_0000;
            f32::from_bits(bits)
        })
        .collect()
}

/// One launch of `candidate` over `m` rows; `up` makes it a gated-matmul.
fn run(
    kernels: &CudaKernels,
    candidate: &Candidate,
    a: &CudaDeviceBuffer,
    b: &CudaDeviceBuffer,
    up: Option<&CudaDeviceBuffer>,
) -> CudaDeviceBuffer {
    let (matmul, gated, rows, lanes) = *candidate;
    let (m, k, n) = (a.shape[0], b.shape[0], b.shape[1]);
    let (one, mode) = (1u64, 0i32);
    let mut out = kernels.alloc_output((m * n) as usize).unwrap();
    let func = kernels
        .function(if up.is_some() { gated } else { matmul })
        .unwrap();
    let b16 = kernels.bf16_address(b);
    let up16 = up.map(|up| kernels.bf16_address(up));
    let mut args = kernels.stream.launch_builder(&func);
    args.arg(&a.slice).arg(&b.slice);
    if let (Some(up), Some(up16)) = (up, &up16) {
        args.arg(&b16).arg(&up.slice).arg(up16);
    }
    args.arg(&mut out)
        .arg(&m)
        .arg(&k)
        .arg(&n)
        .arg(&k)
        .arg(&one)
        .arg(&n);
    if up.is_none() {
        args.arg(&a.slice).arg(&mode).arg(&b16);
    }
    let config = LaunchConfig {
        grid_dim: (n.div_ceil(32) as u32, m.div_ceil(rows) as u32, 1),
        block_dim: (lanes, super::MATMUL_SPLIT_K, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: the arguments are those of the two entry points, over buffers
    // of the shapes given.
    unsafe { args.launch(config) }.unwrap();
    CudaDeviceBuffer {
        slice: out,
        shape: vec![m, n],
        bf16: None,
        f16: None,
        q8: None,
        tq: None,
        kv_blocks: None,
    }
}

#[test]
#[ignore = "GPU timing diagnostic"]
fn few_row_matmul_times() {
    let Ok(context) = cudarc::driver::CudaContext::new(0) else {
        return;
    };
    let kernels = CudaKernels::compile_and_load(&context).unwrap();
    let bits = |buffer: &CudaDeviceBuffer| -> Vec<u32> {
        let host = kernels.download(buffer).unwrap();
        host.data.iter().map(|value| value.to_bits()).collect()
    };
    let shapes = [
        ("query, output", 896u64, 896u64, false),
        ("key, value", 896, 128, false),
        ("gate and up", 896, 4864, true),
        ("down", 4864, 896, false),
        ("head", 896, 151_936, false),
    ];
    for compact in [true, false] {
        for (name, k, n, gated) in shapes {
            let place = |seed| {
                let tensor = HostTensor::new([k, n], values(k * n, seed)).unwrap();
                if compact {
                    kernels.upload_weight(&tensor).unwrap()
                } else {
                    kernels.upload(&tensor).unwrap()
                }
            };
            let b = place(11);
            assert_eq!(b.is_compact(), compact);
            let up = gated.then(|| place(12));
            let bytes = k * n * if compact { 2 } else { 4 } * if gated { 2 } else { 1 };
            for m in [1u64, 2, 3, 4, 8, 16, 32] {
                let a = HostTensor::new([m, k], values(m * k, 13 + m)).unwrap();
                let a = kernels.upload(&a).unwrap();
                let expected = bits(&run(&kernels, &CANDIDATES[0], &a, &b, up.as_ref()));
                let mut line = String::new();
                for candidate in &CANDIDATES {
                    let rows = candidate.2;
                    // A block of more rows than there are has nothing to gain,
                    // but for the 8-row kernel, which is today's.
                    if rows > m
                        && !(m == 3 && rows == 4)
                        && candidate.0 != "matmul_split_k_rows_kernel"
                    {
                        continue;
                    }
                    let once = run(&kernels, candidate, &a, &b, up.as_ref());
                    assert!(
                        bits(&once) == expected,
                        "{} at {m} rows of {name}",
                        candidate.0
                    );
                    let repeats = 100;
                    let mut times = Vec::new();
                    for _ in 0..3 {
                        let start = context.new_event(Some(CU_EVENT_DEFAULT)).unwrap();
                        let end = context.new_event(Some(CU_EVENT_DEFAULT)).unwrap();
                        start.record(kernels.stream()).unwrap();
                        for _ in 0..repeats {
                            run(&kernels, candidate, &a, &b, up.as_ref());
                        }
                        end.record(kernels.stream()).unwrap();
                        times.push(start.elapsed_ms(&end).unwrap() * 1e3 / repeats as f32);
                    }
                    times.sort_by(f32::total_cmp);
                    let label = candidate
                        .0
                        .trim_start_matches("matmul_")
                        .trim_end_matches("_kernel");
                    line += &format!(" | {label} {:.1}", times[1]);
                }
                eprintln!(
                    "FEW {} {name} [{k}, {n}] {:.2} MB, {m} rows, us{line}",
                    if compact { "bf16" } else { "f32" },
                    bytes as f64 / 1e6,
                );
            }
        }
    }
}
