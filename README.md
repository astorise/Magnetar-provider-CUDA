# magnetar-provider-cuda

## Purpose

A CUDA Provider for the [Magnetar](https://github.com/astorise/Magnetar)
local AI Runtime: an optimized, GPU-executing Kernel execution backend
implementing `ProviderExecutionApi` and Magnetar's Provider contract for
NVIDIA Devices. Implements the `operator-scope` required-now Kernel set
(matmul, embedding, rmsnorm, rope, attention, softmax, silu, add, mul,
residual-add) as real CUDA C++ compiled via NVRTC, checked for numerical
conformance against [`providers/cpu`](https://github.com/astorise/Magnetar-provider-CPU)'s
reference implementation on real hardware.

## Precompiled images

Besides its built-in kernels, the single-Device Provider can load an already
compiled `nvidia:cubin` image for its Device's exact SM architecture and
launch it from a `magnetar:cuda-launch@1` descriptor
(`Provider::kernel_preparation_api`). The image is loaded from memory, never
compiled, and only when it is a complete CUDA ELF image: PTX text and fat
binaries are refused. The multi-Device Provider exposes no preparation.

A prepared kernel is foreign machine code on the Device. The Provider decides
no trust: its caller must first verify publisher trust, execution permission
for this Provider and format, and qualification for the operator and target.
A matching architecture alone grants no permission.

This first slice accepts:

- `silu-mul`, and `rmsnorm` without its weight or, when the specialization
  binds input 1, with it: a kernel serves one of the two forms;
- contiguous row-major `f32` operands, not `bf16`, of the one `[rows, width]`
  shape the specialization declares (`[width]` for the weight);
- one preparation of a bundle and entry at a time.

The descriptor's parameters must match the kernel's own in number, size and
offset, as the driver reads them in the image (`cuFuncGetParamInfo`, in
drivers since CUDA 12.4; preparation fails without it). Their types are not
known to the driver: qualification has to catch two exchanged pointers.

A step capture that launched a prepared kernel keeps it loaded: release
reports it in use until the capture is released, and while any capture is
being recorded. Built-in advertisements are unchanged.

Two kernels compiled to CUBIN match the Reference CPU over six shapes on an
RTX 3060, and replay in a step capture (run 51723652914).

Still pending: no Runtime path calls preparation yet, so nothing registers or
selects a prepared kernel.

## Status

**Real baseline implementation**, not a template: `CudaProvider` discovers a
CUDA Device through `cudarc`'s dynamic-loading driver bindings, compiles and
runs all ten required-now kernels through NVRTC, and implements
`ProviderExecutionApi` (`CudaExecutor`) end-to-end through
`magnetar-runtime`'s real `Runtime`/`ProviderConformanceSuite` -- both the
`provider-core` and `provider-compute` conformance profiles pass on real
hardware (an RTX 3070 Ti Laptop GPU during development).

**Explicit non-goals for this baseline** (see the governing OpenSpec change
below for the reasoning):

- **No dynamic-library Provider ABI.** `CudaProvider` is built-in only.
- **No async Execution Stream extension.** Every Kernel call is synchronous:
  it launches on one CUDA stream and the call does not return until the
  stream has been synchronized.
- **No persistent cross-call device residency.** Tensors live in this
  Provider's own host-side storage (`CudaExecutor`, mirroring
  `ReferenceCpuExecutor`'s pattern) between separate Kernel invocations; each
  Kernel call uploads its inputs and downloads its output internally. Real
  `cuMemAlloc`/`cuMemFree` happen and Memory Manager residency is reported as
  genuine `MemoryPlacement::Device`, but two back-to-back kernels round-trip
  through host memory rather than chaining device-resident results, and
  `TensorValue::Opaque` (declining host materialization) is never returned.
- **No Device Memory Pool.** Direct per-buffer allocate/free, no pooling.
- **No quantization or flash/paged attention.**
- **Binding to a specific real GPU ordinal is real, Runtime-level
  multi-GPU placement policy is not.** `CudaProvider::for_device(ordinal,
  provider_name)` (`add-real-second-gpu-cuda-provider`) lets more than one
  `CudaProvider` instance -- each bound to a different real GPU ordinal
  under its own distinct Provider name, required because `Runtime`'s
  `ProviderLoader` rejects a second `register_provider` call under an
  already-registered name -- coexist in one `Runtime`, verified against two
  real, physically distinct GPUs
  (`integration-tests/multi-device-cpu-cuda`). Real peer-to-peer
  device-to-device movement between two such Devices is now real too:
  `peer::device_can_access_peer`/`enable_peer_access` (real
  `cuDeviceCanAccessPeer`/`cuCtxEnablePeerAccess` wrappers -- `cudarc`
  itself has no safe wrapper for either) and
  `CudaExecutor::copy_tensor_from_peer_admitted` (a real cross-context
  `cuMemcpyPeerAsync`, never touching host memory)
  (`add-real-peer-to-peer-gpu-movement`), verified genuinely executing on
  the real two-GPU CI node. Nothing in this crate itself decides *when* to
  use peer copy versus an explicit host round trip, or ranks placement by
  per-Device memory feasibility -- that policy layer is
  `multi-device-placement`'s own, separate scope.
- **f32, contiguous layout only, for the `matmul`/`embedding`/`rmsnorm`/
  `rope`/`attention`/`softmax`/`silu`/`concat`/`residual-add` Kernels.**
  `add`/`mul` additionally have a real, on-device native half-precision
  (`F16`/`bfloat16`) path: genuine 2-byte device-resident buffers and a
  real on-device kernel (`CudaKernels::upload_half`/`download_half`/
  `add_half`/`mul_half`), advertised as `add-half`/`mul-half` and
  selectable through the same Kernel Registry/dispatch contract every
  other Kernel uses (a `Float16`/`BrainFloat16` `KernelSelectionRequest`
  selects it in preference to the `f32`-only `add`/`mul`) -- verified on
  real hardware against an exact reference conversion model, both by
  calling `CudaKernels` directly and through the full generic dispatch
  path (`enable-native-cuda-half-precision-elementwise-compute`,
  `wire-cuda-half-precision-into-kernel-registry-dispatch`). Not yet
  device-resident between separate Kernel invocations the way `f32`
  resources are (a half-precision resource round-trips through the host
  once per invocation), not requested by any production graph, and not
  extended beyond `add`/`mul`.
- **Compact dense weights.** A weight matrix of at least 65,536 values that
  are all exactly bfloat16 values, or all exactly F16 values, is stored as
  those two-byte bits (`execute-native-half-precision`). The matmul family's
  `b`, the gated matmul's two weights and the embedding table are read in that
  form and give the bits the f32 weight gives, except on Tensor Cores, where the
  results match within f32 accumulation order. Those take the products of 17
  rows or more over a bfloat16 weight whose dimensions are multiples of 8, and
  of 64 rows or more over any. A pass of up to 16 rows, which several sessions
  may share, never takes them. Every other operand that reads a compact weight
  stores it as f32 first.
  F16 weights never take the Tensor Core Kernels. Set
  `MAGNETAR_CUDA_COMPACT_WEIGHTS=0` to store every dense weight as f32.
- **Packed weights against f32 activations.** A decode step or a short prompt
  (64 rows at most by default) reads `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`,
  `Q4Zp`, `IQ4_NL` and `IQ4_XS` weights packed, against its activations in
  f32. `MAGNETAR_CUDA_INT8_ACTIVATIONS=1` rounds the activations to 8 bits, a
  run of 32 values at a time, for faster matmuls: it is an option because it
  changes greedy tokens. `Q2_K`, `Q3_K`, the IQ2 and IQ3 formats and the expert
  arena have Kernels for rounded activations only and use them by default;
  `MAGNETAR_CUDA_INT8_ACTIVATIONS=0` turns those off too, which dequantizes such
  a weight for each call and runs experts one at a time.
- **KV histories in f32, bfloat16, `q8_0`, `q4_0` or TurboQuant.** `kv-write`
  rounds or quantizes into the store the Runtime asked for, and `attention`
  gives the results the f32 Kernels give on the values it holds
  (`quantize-kv-history`): it reads bfloat16 K and V in place, and in a decode
  step `q8_0` V in place beside `q8_0` or bfloat16 K, and `q4_0` V beside
  bfloat16 K; a prefill expands `q8_0` and `q4_0` stores to f32 first, a layer
  at a time. So does any step whose `q8_0` or `q4_0` heads or values are not
  whole 32-value blocks wide, or whose K and V are in any other two precisions:
  the results are the same, for an f32 copy of the layer's history. The Runtime
  asks for no such store at such a width. f32 is what it asks for by default.
  A block has one binary16 scale: in `q8_0` its largest absolute value over
  127, in `q4_0` its value of largest magnitude over -8. A `q8_0` block with a
  value above about 8.3e6 reads back as NaN, and one with none above about
  3.8e-6 as zeros; a `q4_0` one, above about 5.2e5 and with none above about
  2.4e-7.

**Graceful unavailability**: `CudaProvider::new()` always constructs
successfully, even with no CUDA driver, no compatible GPU, or a
driver/runtime version mismatch. It reports zero Devices and
`ProviderHealth::Unavailable` rather than failing -- this is what keeps
`cargo test` passing on CI's GPU-less, CUDA-Toolkit-less
`submodule-integration` runner: `cudarc`'s `dynamic-loading` feature has no
link-time or build-time dependency on the CUDA driver/Toolkit at all (see
`Cargo.toml`'s comments for exactly which `cudarc` features and why), so
nothing can fail there except the runtime `dlopen` attempt this crate already
treats as a normal, expected outcome. The same test suite exercises the
opposite, hardware-present branch on any machine that does have a compatible
GPU, including the self-hosted `arc-gpu-magnetar` CI runner. Set
`MAGNETAR_REQUIRE_CUDA=1` where a GPU must be there: a test then fails when no
Device opens, instead of every hardware test returning early.

## Governing contract

[`cuda-provider`](https://github.com/astorise/Magnetar/blob/main/openspec/specs/cuda-provider/spec.md)
in the main Magnetar repository's OpenSpec capability set defines this
Provider's baseline requirements, introduced and implemented by the
`implement-cuda-provider-baseline` change (see that change's `design.md` for
the full rationale behind every decision above, including the two hardware
bugs found only by actually running on real GPUs: a `cudarc` CUDA-version
feature that produced a nonexistent NVRTC library filename, and NVRTC's
minimal preprocessor not predefining the `INFINITY` macro). The broader
`provider` and `provider-roadmap` capability specs govern the general
`ProviderExecutionApi`/`Provider` contract and this Provider's place in
Magnetar's post-baseline optimized-Provider roadmap, respectively.

## Relationship to magnetar-runtime

This crate depends only on the Provider/Device/Kernel/Tensor/Memory contracts
of the Magnetar layer crates (`magnetar-provider-api`, `magnetar-kernel`,
`magnetar-graph` and `magnetar-core`), never the reverse. `magnetar-runtime`
is a dev-dependency only, for the real `Runtime` and the conformance suite. `magnetar-runtime` compiles and tests cleanly without this
crate present. It is pinned into the main
[Magnetar](https://github.com/astorise/Magnetar) repository as a git
submodule at `providers/cuda`.

Like [`providers/cpu`](https://github.com/astorise/Magnetar-provider-CPU),
`HostTensor` is imported from `magnetar_provider_api` rather than redefined here,
for the same reason documented in that crate's README: `ProviderExecutionApi`
is still typed directly against it as a provisional transport ahead of a
fully Resource-based rewrite.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. It calls the Module CI workflow that the main
[Magnetar](https://github.com/astorise/Magnetar) repository defines once for
all module repositories
([`submodule-ci.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-ci.yml)):
formatting, Clippy with warnings denied, tests with the committed `Cargo.lock`, and `cargo-deny`.

The crate is built inside a Magnetar checkout, at `providers/cuda`, with the Rust
toolchain Magnetar pins. The Magnetar revision is the branch named like this
repository's branch when Magnetar has one, otherwise Magnetar's `main`; the
first step of each run prints which one was used. A change that spans both
repositories is validated by pushing the Magnetar branch first, then a branch
of the same name here.

`providers/cpu`, which this crate depends on by relative path, is checked out at
the commit that Magnetar revision pins.

A second job, `gpu`, runs the same tests on the self-hosted runner
`arc-gpu-magnetar-provider-cuda`, in an `nvidia/cuda` container, with
`--include-ignored` so the hardware-gated tests execute. It fails when no GPU
is visible. It runs for pushes to `main` and for pull requests from branches
of this repository, not for pull requests from forks.

`.github/workflows/kernel-timings.yml`, dispatched by hand, prints the Device
time of this Provider's kernels on the same runner: each is an ignored test of
this crate (`decode_matmul_bandwidth`, `moe_decode_kernel_times`,
`decode_attention_times`...), run in release mode with `--nocapture`. They
measure and do not gate. The workflow is Magnetar's reusable
[`submodule-gpu-timings.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-gpu-timings.yml);
the timings used to be steps of Magnetar's `gpu-runner-smoke.yml`, which keeps
what needs the whole pinned combination.

A test failure that names `Cargo.lock` means the Runtime's dependency set
changed in Magnetar; refresh the lockfile with `cargo update -w` from this
crate's directory inside a Magnetar checkout.

To reproduce the checks locally, from a Magnetar checkout with this
repository at its submodule path:

```bash
cargo fmt --manifest-path providers/cuda/Cargo.toml -- --check
cargo clippy --locked --manifest-path providers/cuda/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path providers/cuda/Cargo.toml
cargo deny --manifest-path providers/cuda/Cargo.toml check
```
