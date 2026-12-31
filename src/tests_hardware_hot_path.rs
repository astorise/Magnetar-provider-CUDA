//! Task group 7 (`make-first-native-cuda-hot-path-device-resident`'s
//! Decision 8): a required exit criterion, unlike `tests_conformance.rs`'s
//! per-kernel checks, which bypass the Runtime/Memory Manager/Kernel
//! Registry machinery entirely and call `CudaKernels` directly. This test
//! drives one representative forward-pass-shaped chain -- weight -> MatMul
//! -> RMSNorm -> RoPE -> a projection (MatMul again -- the same Kernel this
//! Runtime uses for every linear projection, `lm_head` included) -- through
//! the exact generic, Provider-agnostic Kernel dispatch contract Qwen's own
//! first-native dispatch uses: `KernelSelectionRequest` ->
//! `KernelRegistry::select` -> `KernelDispatchPlan::from_selection` ->
//! `KernelDispatcher::revalidate` -> `ProviderExecutionApi::submit_kernel`/
//! `complete_kernel`. Reimplemented here at the minimum necessary level
//! because Qwen's own dispatch functions
//! (`magnetar_runtime::first_native_runtime`'s `dispatch_qwen_*`) are
//! private to that crate -- only the generic primitives they are built from
//! are public, and this test uses nothing else.
//!
//! Every intermediate output stays Device-resident (`TensorValue::Opaque`)
//! between steps -- read back and reused by resource id directly, never
//! downloaded -- and only the chain's final output is materialized
//! host-side, to check against an independently-computed Reference CPU
//! expectation.
//!
//! Skips cleanly (returns without assertions) when no compatible CUDA
//! driver/device is present, matching every other hardware-gated test in
//! this crate.

use std::collections::BTreeMap;
use std::sync::Arc;

use magnetar_core::{
    ComputeDType, DTypeDescriptor, DeviceBinding, FallbackClass, KernelMemoryClass,
    LayoutDescriptor, OperatorAttributeValue, OperatorFamily, OperatorId, ProviderBinding,
    ResourceAffinity, ShapeDescriptor, TensorDescriptor, TensorResourceDescriptor,
    TensorResourceId, initial_operator_catalog,
};
use magnetar_graph::{MemoryAllocationOwner, MemoryAllocationState, MemoryPlacement};
use magnetar_kernel::{
    KernelDispatchPlan, KernelDispatchPlanId, KernelInvocationId, KernelResource,
    KernelResultStatus, KernelSelectionRequest,
};
use magnetar_provider_api::{HostTensor, ProviderExecutionApi, TensorValue};
use magnetar_provider_api::{Provider, StepCaptureId, StepCaptureRequest, StepReplayError};
use magnetar_runtime::Runtime;

use crate::provider::{CUDA_PROVIDER_NAME, CudaProvider};

const TOLERANCE: f32 = 1e-3;

struct ChainFixture {
    runtime: Runtime,
    executor: Arc<dyn ProviderExecutionApi>,
    affinity: ResourceAffinity,
}

fn chain_fixture_or_skip() -> Option<ChainFixture> {
    let provider = CudaProvider::new();
    if !provider.is_available() {
        return None;
    }
    let device_binding = DeviceBinding::new(provider.devices()[0].id().clone());
    let affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new(CUDA_PROVIDER_NAME))
        .with_device(device_binding);
    let executor = provider
        .execution_api()
        .expect("an available CudaProvider always exposes its execution API");
    let runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .expect("Runtime construction never fails");
    Some(ChainFixture {
        runtime,
        executor,
        affinity,
    })
}

/// [`chain_fixture_or_skip`] with the routed-decode mode decided (the Device's `routed_decode`
/// value, which `MAGNETAR_CUDA_ROUTED_DECODE` overrides, decides it for every executor of the
/// process, which a test cannot use).
/// The routed executor of the test below, for the watchdog's report.
static ROUTED_TEST_EXECUTOR: std::sync::Mutex<Option<Arc<crate::executor::CudaExecutor>>> =
    std::sync::Mutex::new(None);

/// The stack of the thread that gets the signal, printed from its own signal handler: what the
/// watchdog asks of the threads of a hung test, to name the call each one is in.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
extern "C" fn print_own_stack(_signal: i32) {
    use std::io::Write as _;
    let name = std::thread::current().name().map(str::to_string);
    let _ = writeln!(
        std::io::stderr(),
        "--- stack of {name:?}:\n{}",
        std::backtrace::Backtrace::force_capture()
    );
}

/// Asks the thread of the routed server and the test's own threads for their stacks, and gives
/// them a moment to print.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn print_thread_stacks() {
    unsafe extern "C" {
        fn signal(signal: i32, handler: usize) -> usize;
        fn getpid() -> i32;
        fn syscall(number: i64, ...) -> i64;
    }
    const SIGUSR2: i32 = 12;
    const TGKILL: i64 = 234;
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return;
    };
    // SAFETY: a handler that only prints; the process ends right after.
    unsafe { signal(SIGUSR2, print_own_stack as *const () as usize) };
    let pid = unsafe { getpid() };
    for task in tasks.flatten() {
        let name = std::fs::read_to_string(task.path().join("comm")).unwrap_or_default();
        let wanted = name.starts_with("magnetar-routed") || name.starts_with("tests_hardware_");
        if let (true, Ok(tid)) = (wanted, task.file_name().to_string_lossy().parse::<i64>()) {
            // SAFETY: tgkill on a thread of this process.
            unsafe { syscall(TGKILL, i64::from(pid), tid, i64::from(SIGUSR2)) };
            std::thread::sleep(std::time::Duration::from_millis(1500));
        }
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn print_thread_stacks() {}

/// What each thread of the process is doing, from `/proc`: a thread that sleeps on a lock shows
/// a futex, one that spins is running.
fn thread_states() -> String {
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else {
        return "no /proc".into();
    };
    let mut lines = Vec::new();
    for task in tasks.flatten() {
        let path = task.path();
        let read = |name: &str| {
            std::fs::read_to_string(path.join(name))
                .map(|text| text.trim().to_string())
                .unwrap_or_else(|_| "?".into())
        };
        let state = read("stat")
            .rsplit(')')
            .next()
            .and_then(|rest| rest.split_whitespace().next().map(str::to_string))
            .unwrap_or_default();
        lines.push(format!(
            "  {} [{}] state {state}, waiting in {}",
            read("comm"),
            task.file_name().to_string_lossy(),
            read("wchan")
        ));
    }
    lines.join("\n")
}

fn chain_fixture_routed_or_skip(routed: bool) -> Option<ChainFixture> {
    let provider = CudaProvider::new();
    if !provider.is_available() {
        return None;
    }
    let cuda = provider
        .cuda_executor()
        .expect("an available CudaProvider has an executor");
    cuda.set_routed_decode(routed);
    if routed {
        assert!(
            cuda.routed_server_stats().is_some(),
            "the routed mode did not start: it needs CUDA_MODULE_LOADING=EAGER"
        );
        *ROUTED_TEST_EXECUTOR.lock().unwrap() = Some(Arc::clone(cuda));
    }
    let device_binding = DeviceBinding::new(provider.devices()[0].id().clone());
    let affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new(CUDA_PROVIDER_NAME))
        .with_device(device_binding);
    let executor = provider
        .execution_api()
        .expect("an available CudaProvider always exposes its execution API");
    let runtime = Runtime::builder()
        .register_provider(Arc::new(provider))
        .build()
        .expect("Runtime construction never fails");
    Some(ChainFixture {
        runtime,
        executor,
        affinity,
    })
}

fn descriptor(rows: u64, cols: u64) -> TensorDescriptor {
    TensorDescriptor::new(
        ShapeDescriptor::new([rows, cols]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    )
}

fn descriptor_1d(len: u64) -> TensorDescriptor {
    TensorDescriptor::new(
        ShapeDescriptor::new([len]),
        DTypeDescriptor::portable(ComputeDType::Float32),
        LayoutDescriptor::Contiguous,
    )
}

/// A 1D descriptor declaring a non-`Float32` `ComputeDType` -- used only to
/// select the `add-half`/`mul-half` Kernel Registry candidate
/// (`enable-native-cuda-half-precision-elementwise-compute` Phase 3):
/// `dispatch`'s Kernel Selection Request carries this dtype, independent of
/// what `stage_weight` actually uploaded (always real `f32` host bytes --
/// `run_invocation`'s `"add-half"`/`"mul-half"` arm converts internally).
fn descriptor_half(len: u64, dtype: ComputeDType) -> TensorDescriptor {
    TensorDescriptor::new(
        ShapeDescriptor::new([len]),
        DTypeDescriptor::portable(dtype),
        LayoutDescriptor::Contiguous,
    )
}

/// Writes `tensor` Device-resident under `id`, exactly as
/// `WeightMaterializationTransaction::stage_weight` stages a real Model
/// Instance's weights -- the "weight ->" half of this chain's name.
fn stage_weight(fixture: &mut ChainFixture, id: &TensorResourceId, tensor: HostTensor) {
    fixture
        .executor
        .write_tensor_value_admitted(
            fixture.runtime.memory_mut(),
            id.clone(),
            TensorValue::Host(tensor),
            magnetar_graph::MemoryAllocationClass::Tensor,
            MemoryAllocationOwner::Runtime,
        )
        .expect("staging a small weight Device-resident must succeed");
}

/// Dispatches one Operator through the full generic Kernel dispatch
/// contract: pre-admits `output_id` (mirroring
/// `first_native_runtime::resolve_output_target`'s pre-admission of a
/// caller-named output, the mechanism task group 6 added rollback for),
/// selects and revalidates a real Kernel candidate from the Runtime's
/// Kernel Registry, submits and completes it against the real
/// `CudaExecutor`, and returns the resulting `TensorValue` -- expected to be
/// `Opaque` for every step in this chain (never `ResidencyUnavailable`).
#[allow(clippy::too_many_arguments)]
fn dispatch(
    fixture: &mut ChainFixture,
    step_name: &str,
    operator_name: &str,
    inputs: Vec<(TensorResourceId, TensorDescriptor)>,
    output_id: TensorResourceId,
    output_descriptor: TensorDescriptor,
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> TensorValue {
    let kernel_result = try_dispatch(
        fixture,
        step_name,
        operator_name,
        inputs,
        output_id.clone(),
        output_descriptor,
        attributes,
    );
    assert_eq!(
        kernel_result.status,
        KernelResultStatus::Succeeded,
        "{step_name}: Kernel execution did not succeed: {:?}",
        kernel_result.error
    );

    fixture
        .executor
        .read_tensor_value(&output_id)
        .unwrap_or_else(|| panic!("{step_name}: produced no readable output for '{output_id}'"))
}

/// [`dispatch`] up to the Kernel's result, which may be a failure.
#[allow(clippy::too_many_arguments)]
fn try_dispatch(
    fixture: &mut ChainFixture,
    step_name: &str,
    operator_name: &str,
    inputs: Vec<(TensorResourceId, TensorDescriptor)>,
    output_id: TensorResourceId,
    output_descriptor: TensorDescriptor,
    attributes: BTreeMap<String, OperatorAttributeValue>,
) -> magnetar_kernel::KernelResult {
    fixture
        .runtime
        .memory_mut()
        .admit_kernel_output(
            output_id.clone(),
            &output_descriptor,
            MemoryPlacement::ProviderOwnedOpaque(ProviderBinding::new(CUDA_PROVIDER_NAME)),
            MemoryAllocationOwner::Runtime,
            fixture.affinity.clone(),
        )
        .unwrap_or_else(|error| panic!("{step_name}: failed to pre-admit its output: {error:?}"));

    let family = match operator_name {
        "matmul" => OperatorFamily::LinearAlgebra,
        "rmsnorm" => OperatorFamily::Normalization,
        "rope" | "rope-by-row" => OperatorFamily::PositionEncoding,
        "add" | "mul" | "embedding" | "kv-write" | "qsa-select" => OperatorFamily::Tensor,
        "attention" | "attention-by-row" => OperatorFamily::Attention,
        "activation" | "gelu" => OperatorFamily::Activation,
        "moe-experts" => OperatorFamily::LinearAlgebra,
        other => panic!("{step_name}: no OperatorFamily mapping for '{other}'"),
    };
    let operator = OperatorId::magnetar(operator_name, 1, family);
    let mut request = KernelSelectionRequest::new(
        format!("hot-path-{step_name}"),
        operator,
        fixture.affinity.clone(),
    );
    for (id, tensor_descriptor) in &inputs {
        // Selection matches each input's dtype, as the engine's
        // `merge_graph_edge_requirements` does: without it an `f32` `mul`
        // ties with `mul-half`, whose stable key sorts first.
        if let DTypeDescriptor::Portable(dtype) = &tensor_descriptor.dtype {
            request.dtype_requirements.insert(*dtype);
        }
        request = request.with_input(KernelResource::new(
            TensorResourceDescriptor::new(
                id.clone(),
                tensor_descriptor.clone(),
                fixture.affinity.clone(),
            ),
            KernelMemoryClass::Device,
        ));
    }
    request = request.with_output(KernelResource::new(
        TensorResourceDescriptor::new(
            output_id.clone(),
            output_descriptor,
            fixture.affinity.clone(),
        ),
        KernelMemoryClass::Device,
    ));

    let selection = fixture
        .runtime
        .kernel_registry()
        .select(&request)
        .unwrap_or_else(|error| panic!("{step_name}: Kernel Registry selection failed: {error}"));
    let candidate = selection
        .selected
        .unwrap_or_else(|| panic!("{step_name}: Kernel Registry selected no candidate"));
    let advertisement = fixture
        .runtime
        .kernel_registry()
        .active_advertisement(&candidate.kernel)
        .unwrap_or_else(|| panic!("{step_name}: selected advertisement is no longer active"))
        .clone();

    let mut plan = KernelDispatchPlan::from_selection(
        KernelDispatchPlanId::new(format!("hot-path-{step_name}-dispatch")),
        &request,
        &candidate,
        &advertisement,
        KernelInvocationId::new(format!("hot-path-{step_name}-invocation")),
    )
    .unwrap_or_else(|error| panic!("{step_name}: dispatch plan construction failed: {error:?}"));
    plan.invocation.attributes = attributes;

    let mut dispatcher = magnetar_kernel::KernelDispatcher::new();
    dispatcher
        .revalidate(fixture.runtime.kernel_registry(), &mut plan)
        .unwrap_or_else(|error| panic!("{step_name}: revalidation failed: {error:?}"));

    let operator_catalog = initial_operator_catalog();
    let operator_spec = operator_catalog
        .get(&advertisement.implemented_operator)
        .unwrap_or_else(|error| panic!("{step_name}: unknown Operator: {error}"));

    let handle = fixture
        .executor
        .submit_kernel(
            &advertisement,
            operator_spec,
            &plan.invocation,
            fixture.runtime.memory_mut(),
        )
        .unwrap_or_else(|error| panic!("{step_name}: submit_kernel failed: {error}"));
    fixture
        .executor
        .complete_kernel(&handle)
        .unwrap_or_else(|error| panic!("{step_name}: complete_kernel failed: {error}"))
}

/// A dispatch that fails before its Kernel runs (here an input that was
/// never materialized) leaves the resource it would have overwritten with
/// its previous value: the executor offers that resource's buffer to the
/// Kernel as its output allocation, and puts it back when no Kernel took it.
#[test]
fn failed_dispatch_keeps_the_overwritten_resource_value_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let a = TensorResourceId::new("offer.a");
    let missing = TensorResourceId::new("offer.missing");
    let out = TensorResourceId::new("offer.out");
    let previous = HostTensor::new([1, 3], [7.0, 8.0, 9.0]).unwrap();
    stage_weight(
        &mut fixture,
        &a,
        HostTensor::new([1, 3], [1.0, 2.0, 3.0]).unwrap(),
    );
    stage_weight(&mut fixture, &out, previous.clone());

    let mut request = KernelSelectionRequest::new(
        "offer-add",
        OperatorId::magnetar("add", 1, OperatorFamily::Tensor),
        fixture.affinity.clone(),
    );
    for id in [&a, &missing] {
        request = request.with_input(KernelResource::new(
            TensorResourceDescriptor::new(id.clone(), descriptor(1, 3), fixture.affinity.clone()),
            KernelMemoryClass::Device,
        ));
    }
    request = request.with_output(KernelResource::new(
        TensorResourceDescriptor::new(out.clone(), descriptor(1, 3), fixture.affinity.clone()),
        KernelMemoryClass::Device,
    ));
    let candidate = fixture
        .runtime
        .kernel_registry()
        .select(&request)
        .unwrap()
        .selected
        .unwrap();
    let advertisement = fixture
        .runtime
        .kernel_registry()
        .active_advertisement(&candidate.kernel)
        .unwrap()
        .clone();
    let plan = KernelDispatchPlan::from_selection(
        KernelDispatchPlanId::new("offer-add-dispatch"),
        &request,
        &candidate,
        &advertisement,
        KernelInvocationId::new("offer-add-invocation"),
    )
    .unwrap();
    let catalog = initial_operator_catalog();
    let handle = fixture
        .executor
        .submit_kernel(
            &advertisement,
            catalog.get(&advertisement.implemented_operator).unwrap(),
            &plan.invocation,
            fixture.runtime.memory_mut(),
        )
        .unwrap();
    let result = fixture.executor.complete_kernel(&handle).unwrap();
    assert_ne!(result.status, KernelResultStatus::Succeeded);
    let kept = fixture
        .executor
        .read_tensor(&out)
        .expect("the previous value is still stored");
    assert_eq!(kept.data, previous.data);
}

/// The full chain, run entirely on real CUDA hardware: `weight -> MatMul ->
/// RMSNorm -> RoPE -> a projection`. Every step's `ResourceAffinity` is the
/// same CUDA/GPU0 affinity throughout (`fixture.affinity`, reused
/// unmodified for every `admit_kernel_output`/`KernelSelectionRequest`
/// call) -- task group 1's production `validate_invocation_provider_
/// matches_affinity` check (exercised on every dispatch here through the
/// real `KernelDispatchPlan`) never has anything to reject.
#[test]
fn weight_matmul_rmsnorm_rope_projection_chain_runs_device_resident_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };

    // Small, hand-computable shapes: 2 "tokens", hidden size 4.
    let activation = HostTensor::new([2, 4], [1.0, 0.5, -0.5, 2.0, 0.25, -1.0, 1.5, 0.75]).unwrap();
    let projection_weight = HostTensor::new(
        [4, 4],
        (0..16).map(|i| (i as f32) * 0.05 - 0.4).collect::<Vec<_>>(),
    )
    .unwrap();
    let rmsnorm_weight = HostTensor::new([4], [1.0, 1.0, 1.0, 1.0]).unwrap();
    let output_projection_weight = HostTensor::new(
        [4, 3],
        (0..12).map(|i| (i as f32) * 0.1 - 0.5).collect::<Vec<_>>(),
    )
    .unwrap();

    let activation_id = TensorResourceId::new("hot-path.activation");
    let projection_weight_id = TensorResourceId::new("hot-path.weight.matmul");
    let rmsnorm_weight_id = TensorResourceId::new("hot-path.weight.rmsnorm");
    let output_projection_weight_id = TensorResourceId::new("hot-path.weight.output-projection");

    stage_weight(&mut fixture, &activation_id, activation.clone());
    stage_weight(
        &mut fixture,
        &projection_weight_id,
        projection_weight.clone(),
    );
    stage_weight(&mut fixture, &rmsnorm_weight_id, rmsnorm_weight.clone());
    stage_weight(
        &mut fixture,
        &output_projection_weight_id,
        output_projection_weight.clone(),
    );

    // Step 1: weight -> MatMul. [2,4] x [4,4] -> [2,4].
    let matmul_output_id = TensorResourceId::new("hot-path.matmul.out");
    let matmul_output = dispatch(
        &mut fixture,
        "matmul",
        "matmul",
        vec![
            (activation_id.clone(), descriptor(2, 4)),
            (projection_weight_id.clone(), descriptor(4, 4)),
        ],
        matmul_output_id.clone(),
        descriptor(2, 4),
        BTreeMap::new(),
    );
    assert!(
        matches!(matmul_output, TensorValue::Opaque),
        "matmul: output must stay Device-resident (Opaque), not be forced host-visible"
    );

    // Step 2: RMSNorm. [2,4] with a [4] weight -> [2,4], read back directly
    // by resource id -- no download/reupload between MatMul and RMSNorm.
    let rmsnorm_output_id = TensorResourceId::new("hot-path.rmsnorm.out");
    let rmsnorm_output = dispatch(
        &mut fixture,
        "rmsnorm",
        "rmsnorm",
        vec![
            (matmul_output_id.clone(), descriptor(2, 4)),
            (rmsnorm_weight_id.clone(), descriptor_1d(4)),
        ],
        rmsnorm_output_id.clone(),
        descriptor(2, 4),
        BTreeMap::from([("epsilon".to_string(), OperatorAttributeValue::Float(1e-6))]),
    );
    assert!(
        matches!(rmsnorm_output, TensorValue::Opaque),
        "rmsnorm: output must stay Device-resident (Opaque)"
    );

    // Step 3: RoPE. Single-block (no `head_count` attribute, defaulting to
    // 1 -- `make-first-native-cuda-hot-path-device-resident` task group 3's
    // GQA-correct semantics), full rotation across all 4 columns.
    let rope_output_id = TensorResourceId::new("hot-path.rope.out");
    let rope_output = dispatch(
        &mut fixture,
        "rope",
        "rope",
        vec![(rmsnorm_output_id.clone(), descriptor(2, 4))],
        rope_output_id.clone(),
        descriptor(2, 4),
        BTreeMap::from([
            ("base".to_string(), OperatorAttributeValue::Float(10000.0)),
            ("dimension".to_string(), OperatorAttributeValue::Integer(4)),
        ]),
    );
    assert!(
        matches!(rope_output, TensorValue::Opaque),
        "rope: output must stay Device-resident (Opaque)"
    );

    // Step 4: a projection -- MatMul again, [2,4] x [4,3] -> [2,3], the
    // chain's final output. Downloaded once here, its only host crossing.
    let final_output_id = TensorResourceId::new("hot-path.projection.out");
    let final_output = dispatch(
        &mut fixture,
        "projection",
        "matmul",
        vec![
            (rope_output_id.clone(), descriptor(2, 4)),
            (output_projection_weight_id.clone(), descriptor(4, 3)),
        ],
        final_output_id.clone(),
        descriptor(2, 3),
        BTreeMap::new(),
    );
    assert!(
        matches!(final_output, TensorValue::Opaque),
        "projection: output stays Device-resident like every other step; the explicit \
         `read_tensor` call below (not `read_tensor_value`/`into_host`) is this chain's \
         one deliberate, final host crossing -- `CudaExecutor::read_tensor_value` always \
         answers Opaque by design (`define-provider-prepared-kernel-execution-contract`), \
         only the HostTensor-typed `read_tensor` actually downloads"
    );
    let actual = fixture
        .executor
        .read_tensor(&final_output_id)
        .expect("the chain's final output must be downloadable on request");

    // Independent Reference CPU oracle for the exact same four steps.
    let expected_matmul =
        magnetar_provider_cpu::matmul(&activation, &projection_weight, false, false).unwrap();
    let expected_rmsnorm =
        magnetar_provider_cpu::rmsnorm(&expected_matmul, &rmsnorm_weight, 1e-6).unwrap();
    let expected_rope =
        magnetar_provider_cpu::rope(&expected_rmsnorm, 10000.0, 1.0, 4, 0, 1).unwrap();
    let expected =
        magnetar_provider_cpu::matmul(&expected_rope, &output_projection_weight, false, false)
            .unwrap();
    assert_eq!(actual.shape, expected.shape);
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= TOLERANCE,
            "element {index}: cuda={a} reference-cpu={e} exceeds tolerance {TOLERANCE}"
        );
    }

    // task 7.4: ResourceAffinity/MemoryPlacement correctly reflect
    // CUDA/GPU0 throughout -- checked directly against the Memory
    // Manager's own residency ledger for every resource this chain
    // produced, not just assumed from the dispatch succeeding.
    for id in [
        &matmul_output_id,
        &rmsnorm_output_id,
        &rope_output_id,
        &final_output_id,
    ] {
        let residency = fixture
            .runtime
            .memory()
            .tensor_residency(id)
            .unwrap_or_else(|| panic!("'{id}' must have a recorded residency"));
        assert_eq!(
            residency.affinity.provider(),
            Some(&ProviderBinding::new(CUDA_PROVIDER_NAME)),
            "'{id}': ResourceAffinity must name the CUDA Provider"
        );
        assert!(
            matches!(
                residency.placement,
                MemoryPlacement::ProviderOwnedOpaque(ref binding) if binding.as_str() == CUDA_PROVIDER_NAME
            ),
            "'{id}': MemoryPlacement must be CUDA-Provider-owned, got {:?}",
            residency.placement
        );
    }

    // No leak after a successful run: every allocation this chain admitted
    // is present and Active (nothing was silently dropped or double-freed).
    let active_count = fixture
        .runtime
        .memory()
        .allocations()
        .filter(|allocation| allocation.state == MemoryAllocationState::Active)
        .count();
    assert_eq!(
        active_count, 8,
        "expected exactly the 4 staged weights/activation plus the 4 chain outputs to be \
         Active after a successful run"
    );
}

/// `enable-native-cuda-half-precision-elementwise-compute` Phase 3: proves
/// `add_half`/`mul_half` (real and hardware-verified against an exact
/// reference model since Phase 2, but previously reachable only by calling
/// `CudaKernels` methods directly) are now selectable and dispatchable
/// through the *exact same* generic Kernel Registry/dispatch contract this
/// file's other tests already prove for the `f32`-only path: a
/// `KernelSelectionRequest` declaring `Float16`/`BrainFloat16` resources
/// must cause the Kernel Registry to select the new `add-half`/`mul-half`
/// advertisement over the existing `f32`-only `add`/`mul` one, and the
/// resulting dispatch must produce the same bit-exact result Phase 2's
/// direct-call tests already established.
#[test]
fn half_precision_add_and_mul_dispatch_through_the_real_kernel_registry_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };

    let a_data = vec![1.0, 2.5, 3.0, -4.25];
    let b_data = vec![6.0, 0.2, 4.0, 3.0];
    let a = HostTensor::new([4], a_data.clone()).unwrap();
    let b = HostTensor::new([4], b_data.clone()).unwrap();

    for (dtype, op_name, op) in [
        (
            ComputeDType::Float16,
            "add",
            (|x: f32, y: f32| x + y) as fn(f32, f32) -> f32,
        ),
        (ComputeDType::Float16, "mul", |x, y| x * y),
        (ComputeDType::BrainFloat16, "add", |x, y| x + y),
        (ComputeDType::BrainFloat16, "mul", |x, y| x * y),
    ] {
        let a_id = TensorResourceId::new(format!("half-dispatch.{op_name}.{dtype:?}.a"));
        let b_id = TensorResourceId::new(format!("half-dispatch.{op_name}.{dtype:?}.b"));
        stage_weight(&mut fixture, &a_id, a.clone());
        stage_weight(&mut fixture, &b_id, b.clone());

        let output_id = TensorResourceId::new(format!("half-dispatch.{op_name}.{dtype:?}.out"));
        let output = dispatch(
            &mut fixture,
            &format!("{op_name}-half-{dtype:?}"),
            op_name,
            vec![
                (a_id.clone(), descriptor_half(4, dtype)),
                (b_id.clone(), descriptor_half(4, dtype)),
            ],
            output_id.clone(),
            descriptor_half(4, dtype),
            BTreeMap::new(),
        );
        assert!(
            matches!(output, TensorValue::Opaque),
            "{op_name}-half ({dtype:?}): output must stay Device-resident (Opaque)"
        );

        let actual = fixture
            .executor
            .read_tensor(&output_id)
            .expect("the half-precision result must be downloadable on request");

        let expected = half_reference(&a_data, &b_data, dtype, op);
        assert_eq!(
            actual.data, expected,
            "{op_name}-half ({dtype:?}): dispatched-through-the-registry result must match \
             the exact reference conversion model, same as Phase 2's direct-call tests"
        );
    }
}

/// Same exact-reference-model technique as `tests_conformance.rs`'s
/// `half_expected`: the mathematically correct answer for an `op` on
/// already-half-precision-rounded inputs is
/// `decode(encode(decode(encode(a)) op decode(encode(b))))`, computed here
/// via this crate's own `half_precision` module (the same one
/// `CudaKernels::upload_half`/`download_half` use).
type HalfEncoder = fn(f32) -> u16;
type HalfDecoder = fn(u16) -> f32;

fn half_reference(a: &[f32], b: &[f32], dtype: ComputeDType, op: fn(f32, f32) -> f32) -> Vec<f32> {
    let (encode, decode): (HalfEncoder, HalfDecoder) = match dtype {
        ComputeDType::Float16 => (
            crate::half_precision::f32_to_f16,
            crate::half_precision::f16_to_f32,
        ),
        ComputeDType::BrainFloat16 => (
            crate::half_precision::f32_to_bf16,
            crate::half_precision::bf16_to_f32,
        ),
        other => panic!("half_reference: unsupported dtype {other:?}"),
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

/// `capture-and-replay-cuda-graphs`: a captured `rope -> rmsnorm` step replays
/// with its RoPE position advanced by the replay offset and its input
/// rewritten in place, matching uncaptured dispatches exactly; a replaced
/// input invalidates the capture, and a host upload while capturing fails
/// the capture without leaving the stream capturing.
#[test]
fn a_captured_step_replays_with_an_advanced_position_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let x = TensorResourceId::new("replay.x");
    let bias = TensorResourceId::new("replay.norm.weight");
    let rotated = TensorResourceId::new("replay.rope.out");
    let sum = TensorResourceId::new("replay.sum.out");
    let first = HostTensor::new([2, 4], vec![0.5, -1.0, 2.0, 0.25, 1.5, 3.0, -0.75, 1.0]).unwrap();
    let second = HostTensor::new([2, 4], vec![-2.0, 0.5, 1.0, 4.0, 0.0, -1.5, 2.5, 0.75]).unwrap();
    stage_weight(
        &mut fixture,
        &bias,
        HostTensor::new([4], vec![0.5, 1.0, 1.5, 2.0]).unwrap(),
    );
    let step = |fixture: &mut ChainFixture, position: i64| {
        dispatch(
            fixture,
            "replay-rope",
            "rope",
            vec![(x.clone(), descriptor(2, 4))],
            rotated.clone(),
            descriptor(2, 4),
            BTreeMap::from([
                ("base".to_string(), OperatorAttributeValue::Float(10000.0)),
                ("dimension".to_string(), OperatorAttributeValue::Integer(4)),
                (
                    "position_offset".to_string(),
                    OperatorAttributeValue::Integer(position),
                ),
            ]),
        );
        dispatch(
            fixture,
            "replay-rmsnorm",
            "rmsnorm",
            vec![
                (rotated.clone(), descriptor(2, 4)),
                (bias.clone(), descriptor_1d(4)),
            ],
            sum.clone(),
            descriptor(2, 4),
            BTreeMap::from([("epsilon".to_string(), OperatorAttributeValue::Float(1e-6))]),
        );
        fixture.executor.read_tensor(&sum).unwrap().data
    };
    stage_weight(&mut fixture, &x, second.clone());
    let second_at_7 = step(&mut fixture, 7);
    stage_weight(&mut fixture, &x, first.clone());
    let first_at_3 = step(&mut fixture, 3);
    assert_ne!(first_at_3, second_at_7);

    let request = StepCaptureRequest {
        advancing_attributes: vec!["position_offset".into()],
    };
    fixture.executor.begin_step_capture(&request).unwrap();
    step_without_reading(&mut fixture, &x, &rotated, &bias, &sum, 3);
    let capture = fixture.executor.end_step_capture().unwrap();
    assert_eq!(fixture.executor.read_tensor(&sum).unwrap().data, first_at_3);

    fixture
        .executor
        .replay_step(&capture, 4, vec![(x.clone(), second.clone())])
        .unwrap();
    assert_eq!(
        fixture.executor.read_tensor(&sum).unwrap().data,
        second_at_7
    );
    fixture
        .executor
        .replay_step(&capture, 0, vec![(x.clone(), first.clone())])
        .unwrap();
    assert_eq!(fixture.executor.read_tensor(&sum).unwrap().data, first_at_3);

    // A fresh upload gives the input another buffer.
    stage_weight(&mut fixture, &x, first.clone());
    assert!(matches!(
        fixture
            .executor
            .replay_step(&capture, 0, vec![(x.clone(), first.clone())]),
        Err(StepReplayError::Invalidated { .. })
    ));
    fixture.executor.release_step_capture(&capture);

    fixture.executor.begin_step_capture(&request).unwrap();
    assert!(
        fixture
            .executor
            .write_tensor_value(x.clone(), TensorValue::Host(first.clone()))
            .is_err(),
        "a host upload cannot be captured"
    );
    assert!(fixture.executor.end_step_capture().is_err());
    // The stream is usable again.
    assert_eq!(step(&mut fixture, 3), first_at_3);
}

/// `replay-bucketed-prefill`: a captured multi-row (prefill) attention
/// over the first `key_count` rows of a larger store replays with new
/// queries exactly like an uncaptured dispatch, for each head width with a
/// Tensor Core path (and its tiled fallback below 16 rows). The Tensor Core
/// Kernels have no replay offset, so a replay at any other offset is refused;
/// the tiled one replays there as an uncaptured dispatch does.
#[test]
fn a_captured_prefill_attention_replays_at_its_captured_key_count_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    for (rows, head_dimension) in [(16_u64, 64_u64), (32, 128), (8, 64)] {
        let width = 2 * head_dimension;
        let capacity = 4 * rows;
        let prefix = format!("prefill-attention.{rows}.{head_dimension}");
        let q = TensorResourceId::new(format!("{prefix}.q"));
        let k = TensorResourceId::new(format!("{prefix}.k"));
        let v = TensorResourceId::new(format!("{prefix}.v"));
        let out = TensorResourceId::new(format!("{prefix}.out"));
        let values = |count: u64, seed: u64| {
            (0..count)
                .map(|index| (((index * 37 + seed * 11) % 97) as f32 - 48.0) / 64.0)
                .collect::<Vec<f32>>()
        };
        let first = HostTensor::new([rows, width], values(rows * width, 1)).unwrap();
        let second = HostTensor::new([rows, width], values(rows * width, 2)).unwrap();
        stage_weight(
            &mut fixture,
            &k,
            HostTensor::new([capacity, width], values(capacity * width, 3)).unwrap(),
        );
        stage_weight(
            &mut fixture,
            &v,
            HostTensor::new([capacity, width], values(capacity * width, 4)).unwrap(),
        );
        let attention = |fixture: &mut ChainFixture, key_count: u64| {
            dispatch(
                fixture,
                "prefill-attention",
                "attention",
                vec![
                    (q.clone(), descriptor(rows, width)),
                    (k.clone(), descriptor(capacity, width)),
                    (v.clone(), descriptor(capacity, width)),
                ],
                out.clone(),
                descriptor(rows, width),
                BTreeMap::from([
                    ("head_count".to_string(), OperatorAttributeValue::Integer(2)),
                    (
                        "head_dimension".to_string(),
                        OperatorAttributeValue::Integer(head_dimension as i64),
                    ),
                    ("causal".to_string(), OperatorAttributeValue::Boolean(true)),
                    (
                        "key_count".to_string(),
                        OperatorAttributeValue::Integer(key_count as i64),
                    ),
                ]),
            );
        };
        stage_weight(&mut fixture, &q, second.clone());
        attention(&mut fixture, rows);
        let expected_second = fixture.executor.read_tensor(&out).unwrap().data;
        stage_weight(&mut fixture, &q, first.clone());
        attention(&mut fixture, rows + 1);
        let expected_later = fixture.executor.read_tensor(&out).unwrap().data;
        attention(&mut fixture, rows);
        let expected_first = fixture.executor.read_tensor(&out).unwrap().data;
        assert_ne!(expected_first, expected_second);
        assert_ne!(expected_first, expected_later);

        let request = StepCaptureRequest {
            advancing_attributes: vec!["key_count".into()],
        };
        fixture.executor.begin_step_capture(&request).unwrap();
        attention(&mut fixture, rows);
        let capture = fixture
            .executor
            .end_step_capture()
            .unwrap_or_else(|error| panic!("{rows} rows of {head_dimension}: {error:?}"));
        assert_eq!(
            fixture.executor.read_tensor(&out).unwrap().data,
            expected_first
        );
        fixture
            .executor
            .replay_step(&capture, 0, vec![(q.clone(), second.clone())])
            .unwrap();
        assert_eq!(
            fixture.executor.read_tensor(&out).unwrap().data,
            expected_second,
            "{rows} rows of {head_dimension}"
        );
        match fixture
            .executor
            .replay_step(&capture, 1, vec![(q.clone(), first.clone())])
        {
            Ok(()) => assert_eq!(
                fixture.executor.read_tensor(&out).unwrap().data,
                expected_later,
                "{rows} rows of {head_dimension}, one row later"
            ),
            Err(StepReplayError::Invalidated { .. }) if rows >= 16 => {}
            Err(error) => panic!("{rows} rows of {head_dimension}: {error:?}"),
        }
        fixture.executor.release_step_capture(&capture);
    }
}

/// `quantize-kv-history`: the executor creates a bfloat16, `q8_0` or `q4_0` KV
/// store of the size the Provider reports for it, `kv-write` appends to it in
/// place and `read_tensor` gives its rows as the shared codec does. A QSA
/// selection too large for the Device, which reads its inputs on the host and
/// keeps the compact weights there, reads the key history anew at every call:
/// after a write it selects from the rows the store then holds.
#[test]
fn a_compact_kv_store_is_written_in_place_and_read_anew_on_real_hardware() {
    use magnetar_provider_api::KvStorePrecision;
    for precision in [
        KvStorePrecision::Bf16,
        KvStorePrecision::Q8_0,
        KvStorePrecision::Q4_0,
    ] {
        check_compact_kv_store(precision);
    }
}

/// A store that the Device has no room for is a lack of memory to the Runtime,
/// which can then have the request wait. 64 times the Device's memory, for the
/// reason `out_of_device_memory_is_triggered_by_a_real_over_capacity_allocation`
/// gives.
#[test]
fn a_store_too_large_for_the_device_is_a_lack_of_memory() {
    use magnetar_core::ProviderExecutionErrorCode;
    use magnetar_provider_api::KvStorePrecision;
    let Some(fixture) = chain_fixture_or_skip() else {
        return;
    };
    let provider = CudaProvider::new();
    let total = provider.context().unwrap().total_mem().unwrap() as u64;
    let shape = [total.div_ceil(1024) * 64, 1024];
    let store = TensorResourceId::new("no-room");
    let executor = &fixture.executor;
    let refused = [
        executor.write_zeroed_tensor(&store, &shape).err(),
        executor
            .write_zeroed_kv_store(&store, &shape, KvStorePrecision::F32, 64)
            .err(),
        executor
            .write_zeroed_kv_store(&store, &shape, KvStorePrecision::Bf16, 64)
            .err(),
        executor
            .write_zeroed_kv_store(&store, &shape, KvStorePrecision::Q8_0, 64)
            .err(),
    ];
    for error in refused {
        let error = error.expect("no Device holds this store");
        assert_eq!(
            error.code,
            ProviderExecutionErrorCode::OutOfMemory,
            "{error}"
        );
    }
    assert!(executor.resident_shape(&store).is_none());
}

fn check_compact_kv_store(precision: magnetar_provider_api::KvStorePrecision) {
    use magnetar_provider_api::kv_block_codec::{decode_kv_row, encode_kv_row};
    use magnetar_provider_api::operator_semantics::{qsa_select, qsa_select_from_attributes};
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let values = |rows: u64, width: u64, seed: u64| {
        let data = (0..rows * width)
            .map(|index| (((index * 37 + index / 97 * 5 + seed * 11) % 97) as f32 - 48.0) / 64.0)
            .collect::<Vec<f32>>();
        HostTensor::new([rows, width], data).unwrap()
    };
    let stored = |rows: &HostTensor| {
        let bytes = encode_kv_row(&rows.data, precision).unwrap();
        let values = decode_kv_row(&bytes, precision).unwrap();
        HostTensor::new(rows.shape.clone(), values).unwrap()
    };
    // Blocks of four keys, more than one Device block's shared memory holds.
    let (capacity, width) = (16_800_u64, 32_u64);
    let [store, rows, q, norm, out] = ["store", "rows", "q", "norm", "out"]
        .map(|name| TensorResourceId::new(format!("{}-kv.{name}", precision.as_str())));
    assert!(
        fixture
            .executor
            .write_zeroed_kv_store(&store, &[capacity, width], precision, width)
            .unwrap()
    );
    let write = |fixture: &mut ChainFixture, tensor: &HostTensor, offset: u64| {
        stage_weight(fixture, &rows, tensor.clone());
        dispatch(
            fixture,
            "compact-kv-write",
            "kv-write",
            vec![
                (store.clone(), descriptor(capacity, width)),
                (rows.clone(), descriptor(tensor.shape[0], width)),
            ],
            store.clone(),
            descriptor(capacity, width),
            BTreeMap::from([(
                "row_offset".to_string(),
                OperatorAttributeValue::Integer(offset as i64),
            )]),
        );
    };
    let appended = values(2, width, 9);
    write(&mut fixture, &appended, 3);
    let mut expected = vec![0.0; (capacity * width) as usize];
    expected[(3 * width) as usize..(5 * width) as usize].copy_from_slice(&stored(&appended).data);
    assert!(fixture.executor.read_tensor(&store).unwrap().data == expected);

    let queries = values(3, 2 * width, 1);
    let weight = HostTensor::new([width], values(1, width, 2).data).unwrap();
    stage_weight(&mut fixture, &q, queries.clone());
    stage_weight(&mut fixture, &norm, weight.clone());
    let integer =
        |name: &str, value: i64| (name.to_string(), OperatorAttributeValue::Integer(value));
    let float = |name: &str, value: f64| (name.to_string(), OperatorAttributeValue::Float(value));
    let attributes = BTreeMap::from([
        integer("head_count", 2),
        integer("head_dim", width as i64),
        integer("compress_ratio", 4),
        integer("budget", 8),
        integer("rotary_dim", 4),
        float("epsilon", 1e-6),
        float("weight_offset", 1.0),
        float("rope_base", 10_000.0),
    ]);
    let config = qsa_select_from_attributes(&attributes).unwrap();
    let mut selections = Vec::new();
    for seed in [3, 4] {
        let keys = values(capacity, width, seed);
        write(&mut fixture, &keys, 0);
        let expected =
            qsa_select(&[queries.clone(), stored(&keys), weight.clone()], config).unwrap();
        dispatch(
            &mut fixture,
            "compact-qsa-select",
            "qsa-select",
            vec![
                (q.clone(), descriptor(3, 2 * width)),
                (store.clone(), descriptor(capacity, width)),
                (norm.clone(), descriptor_1d(width)),
            ],
            out.clone(),
            descriptor(expected.shape[0], expected.shape[1]),
            attributes.clone(),
        );
        let actual = fixture.executor.read_tensor(&out).unwrap();
        assert_eq!(
            actual.data,
            expected.data,
            "{} keys of seed {seed}",
            precision.as_str()
        );
        selections.push(actual.data);
    }
    assert_ne!(selections[0], selections[1]);
}

/// The captured dispatches of [`a_captured_step_replays_with_an_advanced_position_on_real_hardware`]:
/// nothing may be downloaded while capturing.
fn step_without_reading(
    fixture: &mut ChainFixture,
    x: &TensorResourceId,
    rotated: &TensorResourceId,
    bias: &TensorResourceId,
    sum: &TensorResourceId,
    position: i64,
) {
    dispatch(
        fixture,
        "replay-rope",
        "rope",
        vec![(x.clone(), descriptor(2, 4))],
        rotated.clone(),
        descriptor(2, 4),
        BTreeMap::from([
            ("base".to_string(), OperatorAttributeValue::Float(10000.0)),
            ("dimension".to_string(), OperatorAttributeValue::Integer(4)),
            (
                "position_offset".to_string(),
                OperatorAttributeValue::Integer(position),
            ),
        ]),
    );
    dispatch(
        fixture,
        "replay-rmsnorm",
        "rmsnorm",
        vec![
            (rotated.clone(), descriptor(2, 4)),
            (bias.clone(), descriptor_1d(4)),
        ],
        sum.clone(),
        descriptor(2, 4),
        BTreeMap::from([("epsilon".to_string(), OperatorAttributeValue::Float(1e-6))]),
    );
}

/// A captured `rope -> rmsnorm` step over `rows x width` values, as the
/// retirement and memory tests of a capture run it.
fn large_step(
    fixture: &mut ChainFixture,
    x: &TensorResourceId,
    rotated: &TensorResourceId,
    weight: &TensorResourceId,
    sum: &TensorResourceId,
    (rows, width): (u64, u64),
) {
    dispatch(
        fixture,
        "large-rope",
        "rope",
        vec![(x.clone(), descriptor(rows, width))],
        rotated.clone(),
        descriptor(rows, width),
        BTreeMap::from([
            ("base".to_string(), OperatorAttributeValue::Float(10000.0)),
            (
                "dimension".to_string(),
                OperatorAttributeValue::Integer(width as i64),
            ),
            (
                "position_offset".to_string(),
                OperatorAttributeValue::Integer(3),
            ),
        ]),
    );
    dispatch(
        fixture,
        "large-rmsnorm",
        "rmsnorm",
        vec![
            (rotated.clone(), descriptor(rows, width)),
            (weight.clone(), descriptor_1d(width)),
        ],
        sum.clone(),
        descriptor(rows, width),
        BTreeMap::from([("epsilon".to_string(), OperatorAttributeValue::Float(1e-6))]),
    );
}

fn large_values(count: u64, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|index| (((index * 37 + seed * 11) % 97) as f32 - 48.0) / 64.0)
        .collect()
}

/// `capture-and-replay-cuda-graphs` 3.3, lease retirement: the buffers a
/// replay reads can be retired, and their memory reused, the moment the
/// replay is launched, before it completes. The Provider frees in stream
/// order, so the replay still computes what it was captured to compute, and
/// a capture whose resources are gone refuses to replay.
#[test]
fn a_replay_in_flight_survives_the_retirement_of_its_resources_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let shape = (1024_u64, 2048_u64);
    let (rows, width) = shape;
    let input = HostTensor::new([rows, width], large_values(rows * width, 1)).unwrap();
    let garbage = HostTensor::new([rows, width], large_values(rows * width, 2)).unwrap();
    let weight = TensorResourceId::new("retire.norm.weight");
    stage_weight(
        &mut fixture,
        &weight,
        HostTensor::new([width], large_values(width, 3)).unwrap(),
    );
    for iteration in 0..8 {
        let id = |name: &str| TensorResourceId::new(format!("retire.{iteration}.{name}"));
        let (x, rotated, sum) = (id("x"), id("rotated"), id("sum"));
        stage_weight(&mut fixture, &x, input.clone());
        large_step(&mut fixture, &x, &rotated, &weight, &sum, shape);
        let expected = fixture.executor.read_tensor(&sum).unwrap().data;

        let request = StepCaptureRequest {
            advancing_attributes: vec!["position_offset".into()],
        };
        fixture.executor.begin_step_capture(&request).unwrap();
        large_step(&mut fixture, &x, &rotated, &weight, &sum, shape);
        let capture = fixture.executor.end_step_capture().unwrap();

        // Launch, then retire what the replay reads at once, and reuse its
        // memory before anything waits for the replay.
        fixture
            .executor
            .replay_step(&capture, 0, vec![(x.clone(), input.clone())])
            .unwrap();
        let memory = fixture.runtime.memory_mut();
        assert!(
            fixture
                .executor
                .release_admitted_tensor(memory, &x)
                .unwrap()
        );
        assert!(
            fixture
                .executor
                .release_admitted_tensor(memory, &rotated)
                .unwrap()
        );
        let reused: Vec<TensorResourceId> = (0..4).map(|k| id(&format!("garbage.{k}"))).collect();
        for resource in &reused {
            stage_weight(&mut fixture, resource, garbage.clone());
        }
        assert_eq!(
            fixture.executor.read_tensor(&sum).unwrap().data,
            expected,
            "iteration {iteration}: the replay's result changed after its inputs were retired"
        );
        assert!(
            matches!(
                fixture.executor.replay_step(&capture, 0, vec![]),
                Err(StepReplayError::Invalidated { .. })
            ),
            "iteration {iteration}: a capture replayed against resources that are gone"
        );
        fixture.executor.release_step_capture(&capture);
        let memory = fixture.runtime.memory_mut();
        for resource in reused.iter().chain([&sum]) {
            fixture
                .executor
                .release_admitted_tensor(memory, resource)
                .unwrap();
        }
    }
}

/// `capture-and-replay-cuda-graphs` 1.2: the Device memory a captured step
/// retains (its graph executable), and what releasing the capture gives
/// back. One `rope -> rmsnorm` step is two Kernels, below the granularity
/// the driver allocates in, so the same step is also captured 128 and 1,024
/// times in one graph (a whole-model decode step is about 315 launches).
/// Diagnostic: the free memory of a Device other processes also use is not
/// exact, so it reports and only bounds the retained bytes.
#[test]
#[ignore = "diagnostic: reports the Device memory a captured step holds"]
fn captured_step_device_memory() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let context = cudarc::driver::CudaContext::new(0).expect("the first CUDA Device");
    let free = || context.mem_get_info().expect("Device memory info").0 as i64;
    let shape = (1024_u64, 2048_u64);
    let (rows, width) = shape;
    let (x, rotated, sum, weight) = (
        TensorResourceId::new("memory.x"),
        TensorResourceId::new("memory.rotated"),
        TensorResourceId::new("memory.sum"),
        TensorResourceId::new("memory.norm.weight"),
    );
    stage_weight(
        &mut fixture,
        &x,
        HostTensor::new([rows, width], large_values(rows * width, 1)).unwrap(),
    );
    stage_weight(
        &mut fixture,
        &weight,
        HostTensor::new([width], large_values(width, 3)).unwrap(),
    );
    // One uncaptured step first: its kernels are loaded and its buffers
    // allocated, so the capture's own cost is what the difference shows.
    large_step(&mut fixture, &x, &rotated, &weight, &sum, shape);
    let kib = |bytes: i64| bytes as f64 / 1024.0;
    for repeats in [1_u32, 128, 1024] {
        let before = free();
        let request = StepCaptureRequest {
            advancing_attributes: vec!["position_offset".into()],
        };
        fixture.executor.begin_step_capture(&request).unwrap();
        for _ in 0..repeats {
            large_step(&mut fixture, &x, &rotated, &weight, &sum, shape);
        }
        let capture = fixture.executor.end_step_capture().unwrap();
        let held = free();
        fixture.executor.release_step_capture(&capture);
        let released = free();
        eprintln!(
            "captured rope -> rmsnorm x {repeats} ({} Kernels, {rows} x {width}): {:.0} KiB of Device \
             memory retained by the capture (free {:.1} -> {:.1} MiB), {:.0} KiB given back by its release",
            repeats * 2,
            kib(before - held),
            before as f64 / 1048576.0,
            held as f64 / 1048576.0,
            kib(released - held),
        );
        // The Device's free memory moves in the driver's 32 MiB chunks, and the
        // module's other hardware tests run on it at the same time (one
        // reading went up by 32 MiB over a capture, another down by 76 MiB):
        // a bound of six chunks still catches a capture that holds a
        // gigabyte, which is what it is for.
        assert!(
            before - held < 192 * 1024 * 1024,
            "a {repeats}-step capture retains {} bytes of Device memory",
            before - held
        );
    }
    // A request releases its capture when it ends: whether the next capture
    // reuses what the release gave back, or the memory accumulates (run
    // 45576847703: a 2,048-Kernel capture retained 12 MiB and its release
    // gave nothing back).
    let baseline = free();
    // The test binary runs other hardware tests on this Device meanwhile, and
    // each can take or give back a few tens of MiB of the allocation pool
    // (the free memory below moved by up to 160 MiB between two cycles): a
    // leak lowers every cycle's reading, so the best of the last three is
    // what the end is compared with.
    let mut last_readings = Vec::new();
    for cycle in 0..8 {
        let request = StepCaptureRequest {
            advancing_attributes: vec!["position_offset".into()],
        };
        fixture.executor.begin_step_capture(&request).unwrap();
        for _ in 0..1024 {
            large_step(&mut fixture, &x, &rotated, &weight, &sum, shape);
        }
        let capture = fixture.executor.end_step_capture().unwrap();
        fixture.executor.release_step_capture(&capture);
        let reading = free();
        eprintln!(
            "capture and release cycle {cycle} (2,048 Kernels): free {:.1} MiB, {:.0} KiB below the start",
            reading as f64 / 1048576.0,
            kib(baseline - reading),
        );
        last_readings.push(reading);
        if last_readings.len() > 3 {
            last_readings.remove(0);
        }
    }
    let best = last_readings
        .iter()
        .copied()
        .max()
        .expect("eight cycles ran");
    assert!(
        baseline - best < 64 * 1024 * 1024,
        "eight capture and release cycles hold {} bytes of Device memory",
        baseline - best
    );
}

/// `execute-native-half-precision`: a weight written as one is stored
/// compact, and a Kernel argument that only reads f32 gets it expanded,
/// with the same result as the weight written as an ordinary tensor.
#[test]
fn a_compact_weight_read_as_f32_is_expanded_on_real_hardware() {
    check_expansion(|index| f32::from_bits(((index as f32 * 0.01).sin()).to_bits() & 0xFFFF_0000));
}

/// The same for a weight stored as F16 bits, which the embedding lookup reads
/// as it is before the matmul's `a` expands it.
#[test]
fn an_f16_weight_read_as_f32_is_expanded_on_real_hardware() {
    // Multiples of 2^-9 below 2: F16 values, most of them not bfloat16 ones.
    check_expansion(|index| ((index % 2047) as f32 - 1023.0) / 512.0);
}

fn check_expansion(value: fn(u64) -> f32) {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let (rows, cols) = (256u64, 256u64);
    let values: Vec<f32> = (0..rows * cols).map(value).collect();
    let weight = HostTensor::new([rows, cols], values).unwrap();
    let compact = TensorResourceId::new("compact.weight");
    let plain = TensorResourceId::new("plain.weight");
    let x = TensorResourceId::new("compact.x");
    fixture
        .executor
        .write_weight_tensor(compact.clone(), weight.clone())
        .unwrap();
    stage_weight(&mut fixture, &plain, weight);
    stage_weight(
        &mut fixture,
        &x,
        HostTensor::new(
            [cols, 2],
            (0..cols * 2).map(|i| i as f32 * 1e-3).collect::<Vec<_>>(),
        )
        .unwrap(),
    );
    let ids = TensorResourceId::new("compact.ids");
    stage_weight(
        &mut fixture,
        &ids,
        HostTensor::new([1, 2], vec![0.0, 255.0]).unwrap(),
    );
    let mut lookup = |table: &TensorResourceId, out: &str| {
        let out = TensorResourceId::new(out);
        dispatch(
            &mut fixture,
            out.as_str(),
            "embedding",
            vec![
                (table.clone(), descriptor(rows, cols)),
                (ids.clone(), descriptor(1, 2)),
            ],
            out.clone(),
            descriptor(2, cols),
            BTreeMap::new(),
        );
        fixture.executor.read_tensor(&out).unwrap().data
    };
    assert_eq!(
        lookup(&compact, "compact.rows"),
        lookup(&plain, "plain.rows")
    );
    let elements = rows * cols;
    // Two bytes a value and the one-element f32 placeholder, until a Kernel
    // that only reads f32 has it expanded for good.
    assert_eq!(
        fixture.executor.stored_weight_bytes(&compact),
        Some(2 * elements + 4)
    );
    let mut product = |a: &TensorResourceId, out: &str| {
        let out = TensorResourceId::new(out);
        dispatch(
            &mut fixture,
            out.as_str(),
            "matmul",
            vec![
                (a.clone(), descriptor(rows, cols)),
                (x.clone(), descriptor(cols, 2)),
            ],
            out.clone(),
            descriptor(rows, 2),
            BTreeMap::new(),
        );
        fixture.executor.read_tensor(&out).unwrap().data
    };
    // The weight is matmul's `a`, which only reads f32.
    assert_eq!(
        product(&compact, "compact.out"),
        product(&plain, "plain.out")
    );
    assert_eq!(
        fixture.executor.stored_weight_bytes(&compact),
        Some(4 * elements)
    );
}

/// B02: a weight stored as F16 takes the CUDA-core matmul, and its product
/// matches the Reference CPU computed from the same values, not only the
/// product of the same weight stored as f32.
#[test]
fn an_f16_weight_matmul_matches_the_reference_cpu_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    // 256 x 256 values, enough to be stored compact. Every value is a multiple
    // of 2^-9 below 2 in magnitude, so each one is an exact F16 value.
    let (batch, rows, cols) = (3u64, 256u64, 256u64);
    let weight = HostTensor::new(
        [rows, cols],
        (0..rows * cols)
            .map(|index| ((index % 2047) as f32 - 1023.0) / 512.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let activation = HostTensor::new(
        [batch, rows],
        (0..batch * rows)
            .map(|index| ((index % 7) as f32 - 3.0) / 8.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let activation_id = TensorResourceId::new("f16-matmul.activation");
    let weight_id = TensorResourceId::new("f16-matmul.weight");
    stage_weight(&mut fixture, &activation_id, activation.clone());
    fixture
        .executor
        .write_weight_tensor(weight_id.clone(), weight.clone())
        .unwrap();
    // Two bytes a value and the one-element f32 placeholder: the weight is
    // stored as F16 before the matmul runs.
    let stored = Some(2 * rows * cols + 4);
    assert_eq!(fixture.executor.stored_weight_bytes(&weight_id), stored);

    let output_id = TensorResourceId::new("f16-matmul.out");
    let output = dispatch(
        &mut fixture,
        "f16-matmul",
        "matmul",
        vec![
            (activation_id.clone(), descriptor(batch, rows)),
            (weight_id.clone(), descriptor(rows, cols)),
        ],
        output_id.clone(),
        descriptor(batch, cols),
        BTreeMap::new(),
    );
    assert!(
        matches!(output, TensorValue::Opaque),
        "f16 matmul: output must stay Device-resident (Opaque)"
    );
    // The matmul reads its `b` (input 1) as F16: the weight is not expanded.
    assert_eq!(fixture.executor.stored_weight_bytes(&weight_id), stored);

    let actual = fixture
        .executor
        .read_tensor(&output_id)
        .expect("the f16 matmul's output must be downloadable on request");
    let expected = magnetar_provider_cpu::matmul(&activation, &weight, false, false).unwrap();
    assert_eq!(actual.shape, expected.shape);
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= TOLERANCE * e.abs().max(1.0),
            "element {index}: cuda={a} reference-cpu={e} exceeds tolerance {TOLERANCE}"
        );
    }
}

/// `dispatch-layered-model-forms`: every optional form of the layered
/// models' Operators, dispatched through the Kernel Registry and the real
/// `CudaExecutor` with its node attributes, matches the Reference CPU.
#[test]
fn layered_operator_forms_dispatch_through_the_executor_on_real_hardware() {
    use magnetar_provider_api::operator_semantics;
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let tensor = |rows: u64, cols: u64, seed: u32| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| {
                (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32) / 500.0
                    - 1.0
            })
            .collect();
        HostTensor::new([rows, cols], data).unwrap()
    };
    let float = |value: f64| OperatorAttributeValue::Float(value);
    let int = |value: i64| OperatorAttributeValue::Integer(value);
    let text = |value: &str| OperatorAttributeValue::String(value.into());
    let check = |fixture: &mut ChainFixture,
                 name: &str,
                 operator: &str,
                 inputs: Vec<(&str, HostTensor)>,
                 attributes: Vec<(&str, OperatorAttributeValue)>,
                 expected: HostTensor| {
        let mut resources = Vec::new();
        for (input, value) in inputs {
            let id = TensorResourceId::new(format!("layered-{name}-{input}"));
            let descriptor = match value.shape.as_slice() {
                [len] => descriptor_1d(*len),
                [rows, cols] => descriptor(*rows, *cols),
                other => panic!("{name}: unexpected shape {other:?}"),
            };
            stage_weight(fixture, &id, value);
            resources.push((id, descriptor));
        }
        let output = TensorResourceId::new(format!("layered-{name}-out"));
        let [rows, cols] = expected.shape[..] else {
            panic!("{name}: rank-2 output expected");
        };
        dispatch(
            fixture,
            name,
            operator,
            resources,
            output.clone(),
            descriptor(rows, cols),
            attributes
                .into_iter()
                .map(|(key, value)| (key.to_string(), value))
                .collect(),
        );
        let actual = fixture.executor.read_tensor(&output).unwrap();
        assert_eq!(actual.shape, expected.shape, "{name}");
        for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
            assert!(
                (a - e).abs() <= TOLERANCE,
                "{name}, element {index}: cuda={a} reference={e}"
            );
        }
    };

    // embedding, scaled.
    let table = tensor(6, 8, 1);
    let ids = HostTensor::new([3], vec![4.0, 0.0, 5.0]).unwrap();
    let gathered = magnetar_provider_cpu::embedding_lookup(&table, &ids).unwrap();
    check(
        &mut fixture,
        "embedding",
        "embedding",
        vec![("table", table), ("ids", ids)],
        vec![("scale", float(2.0))],
        operator_semantics::scale(&gathered, 2.0).unwrap(),
    );
    // rmsnorm per head, without a weight.
    let x = tensor(3, 8, 2);
    check(
        &mut fixture,
        "rmsnorm",
        "rmsnorm",
        vec![("input", x.clone())],
        vec![
            ("epsilon", float(1e-6)),
            ("head_count", int(2)),
            ("head_dimension", int(4)),
            ("with_scale", OperatorAttributeValue::Boolean(false)),
        ],
        operator_semantics::rmsnorm_blocks(&x, None, 1e-6, Some((2, 4))).unwrap(),
    );
    // rope, half of each head rotated.
    check(
        &mut fixture,
        "rope",
        "rope",
        vec![("input", x.clone())],
        vec![
            ("base", float(4.0)),
            ("dimension", int(4)),
            ("head_count", int(2)),
            ("position_offset", int(1)),
            ("rotation_pairing", text("half_split")),
            ("partial_rotary_factor", float(0.5)),
        ],
        magnetar_runtime::reference_cpu::rope_partial(
            &x,
            4.0,
            1.0,
            4,
            1,
            2,
            magnetar_runtime::RopePairing::HalfSplit,
            None,
            Some(0.5),
        )
        .unwrap(),
    );
    // rope with YaRN (`express-latent-attention-forms`), its attributes
    // as the Runtime forwards them.
    let yarn = magnetar_core::operator::RopeYarnFrequencyScaling {
        factor: 4.0,
        original_context_length: 16,
        beta_fast: 32.0,
        beta_slow: 1.0,
        attention_factor: 1.25,
        truncate: true,
    };
    let mut yarn_attributes = BTreeMap::new();
    yarn.insert_attributes(&mut yarn_attributes);
    let mut attributes = vec![
        ("base", float(100.0)),
        ("dimension", int(4)),
        ("head_count", int(2)),
        ("position_offset", int(30)),
        ("rotation_pairing", text("interleaved")),
    ];
    attributes.extend(
        yarn_attributes
            .iter()
            .map(|(key, value)| (key.as_str(), value.clone())),
    );
    check(
        &mut fixture,
        "rope-yarn",
        "rope",
        vec![("input", x.clone())],
        attributes,
        magnetar_runtime::reference_cpu::rope_scaled(
            &x,
            100.0,
            1.0,
            4,
            30,
            2,
            magnetar_runtime::RopePairing::Interleaved,
            magnetar_runtime::reference_cpu::RopeFrequencies::Yarn(&yarn),
            None,
        )
        .unwrap(),
    );
    // attention with its own score scale.
    let (q, k, v) = (tensor(3, 8, 3), tensor(3, 4, 4), tensor(3, 4, 5));
    check(
        &mut fixture,
        "attention",
        "attention",
        vec![("q", q.clone()), ("k", k.clone()), ("v", v.clone())],
        vec![
            ("causal", OperatorAttributeValue::Boolean(true)),
            ("head_count", int(2)),
            ("kv_head_count", int(1)),
            ("head_dimension", int(4)),
            ("attention_mask_kind", text("causal")),
            ("scale", float(1.0)),
        ],
        magnetar_runtime::reference_cpu::attention_scaled(
            &q,
            &k,
            &v,
            2,
            4,
            Some(1),
            None,
            true,
            Some(1.0),
        )
        .unwrap(),
    );
    // activation softcap and scale, gelu (tanh), mul by a [1] operand.
    check(
        &mut fixture,
        "softcap",
        "activation",
        vec![("input", x.clone())],
        vec![("kind", text("softcap")), ("cap", float(0.5))],
        operator_semantics::softcap(&x, 0.5).unwrap(),
    );
    check(
        &mut fixture,
        "scale",
        "activation",
        vec![("input", x.clone())],
        vec![("kind", text("scale")), ("factor", float(-1.5))],
        operator_semantics::scale(&x, -1.5).unwrap(),
    );
    check(
        &mut fixture,
        "gelu",
        "gelu",
        vec![("input", x.clone())],
        vec![("approximate", text("tanh"))],
        HostTensor::new(
            x.shape.clone(),
            x.data
                .iter()
                .map(|value| operator_semantics::gelu_tanh(*value))
                .collect::<Vec<_>>(),
        )
        .unwrap(),
    );
    let scalar = HostTensor::new([1], vec![0.375]).unwrap();
    check(
        &mut fixture,
        "mul",
        "mul",
        vec![("a", x.clone()), ("b", scalar.clone())],
        vec![],
        operator_semantics::mul_broadcast(&x, &scalar).unwrap(),
    );
    // moe-experts with a GELU gate and per-expert scales.
    let (h, logits) = (tensor(2, 8, 6), tensor(2, 3, 7));
    let (gate, up, down) = (tensor(8, 12, 8), tensor(8, 12, 9), tensor(4, 24, 10));
    let per_expert = HostTensor::new([3], vec![0.5, 1.25, 2.0]).unwrap();
    let routing = magnetar_provider_api::MoeRouting {
        experts: 3,
        top_k: 2,
        normalize: true,
    };
    let expected = operator_semantics::moe_experts_local_with(
        &h,
        &logits,
        [&gate, &up, &down],
        routing,
        0,
        3,
        operator_semantics::MoeExpertOptions {
            activation: operator_semantics::MoeExpertActivation::GeluTanh,
            per_expert_scale: Some(&per_expert),
        },
    )
    .unwrap();
    check(
        &mut fixture,
        "moe",
        "moe-experts",
        vec![
            ("h", h),
            ("logits", logits),
            ("gate", gate),
            ("up", up),
            ("down", down),
            ("per_expert_scale", per_expert),
        ],
        vec![
            ("experts", int(3)),
            ("top_k", int(2)),
            ("normalize_top_k", OperatorAttributeValue::Boolean(true)),
            ("activation", text("gelu_tanh")),
        ],
        expected,
    );
}

/// A GELU `moe-experts` with per-expert scales whose gate and up experts are
/// staged whole and whose down experts are an expert table: Gemma 4's GGUF
/// files restack the fused gate and up experts (so Model Loading stages them
/// whole) while the down experts, stored as they are, are read by expert. The
/// Kernels read whole weights: the table the node reads joins them, and the
/// node matches the Reference (it failed with "no materialized data for input
/// resource" for the down experts).
#[test]
fn a_moe_experts_over_whole_and_table_experts_runs_on_real_hardware() {
    use magnetar_provider_api::operator_semantics;
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let (hidden, inter, experts, top_k, [_, _, down_table], [gate, up, down], ids) =
        crate::tests_conformance::moe_test_setup();
    let tokens = 3_u64;
    let values = |count: u64, seed: u32| -> Vec<f32> {
        (0..count)
            .map(|i| {
                (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32) / 500.0
                    - 1.0
            })
            .collect()
    };
    let h = HostTensor::new([tokens, hidden], values(tokens * hidden, 6)).unwrap();
    let logits = HostTensor::new([tokens, experts], values(tokens * experts, 7)).unwrap();
    let per_expert = HostTensor::new(
        [experts],
        (0..experts)
            .map(|e| 0.5 + 0.25 * e as f32)
            .collect::<Vec<f32>>(),
    )
    .unwrap();
    let routing = magnetar_provider_api::MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let expected = operator_semantics::moe_experts_local_with(
        &h,
        &logits,
        [&gate, &up, &down],
        routing,
        0,
        experts,
        operator_semantics::MoeExpertOptions {
            activation: operator_semantics::MoeExpertActivation::GeluTanh,
            per_expert_scale: Some(&per_expert),
        },
    )
    .unwrap();

    let id = |name: &str| TensorResourceId::new(format!("mixed-moe-{name}"));
    let [gate_shape, up_shape, down_shape] =
        [&gate, &up, &down].map(|w| descriptor(w.shape[0], w.shape[1]));
    let mut resources = Vec::new();
    for (name, value, shape) in [
        ("h", h, descriptor(tokens, hidden)),
        ("logits", logits, descriptor(tokens, experts)),
        ("gate", gate.clone(), gate_shape),
        ("up", up.clone(), up_shape),
    ] {
        stage_weight(&mut fixture, &id(name), value);
        resources.push((id(name), shape));
    }
    let table_id = ids[2].clone();
    let written = fixture
        .executor
        .write_expert_table(table_id.clone(), down_table)
        .unwrap();
    assert_eq!(written, magnetar_provider_api::ExpertTableWrite::Stored);
    resources.push((table_id.clone(), down_shape));
    stage_weight(&mut fixture, &id("per_expert_scale"), per_expert);
    resources.push((id("per_expert_scale"), descriptor_1d(experts)));
    assert!(
        inter > 0 && gate.shape == [hidden, experts * inter],
        "the setup's stacks"
    );

    let output = id("out");
    let attributes: BTreeMap<String, OperatorAttributeValue> = [
        ("experts", OperatorAttributeValue::Integer(experts as i64)),
        ("top_k", OperatorAttributeValue::Integer(top_k as i64)),
        ("normalize_top_k", OperatorAttributeValue::Boolean(true)),
        (
            "activation",
            OperatorAttributeValue::String("gelu_tanh".into()),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect();
    dispatch(
        &mut fixture,
        "mixed-moe",
        "moe-experts",
        resources,
        output.clone(),
        descriptor(tokens, hidden),
        attributes,
    );
    let actual = fixture.executor.read_tensor(&output).unwrap();
    assert_eq!(actual.shape, expected.shape);
    let scale = expected
        .data
        .iter()
        .fold(1.0_f32, |max, value| max.max(value.abs()));
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= 3e-2 * scale,
            "element {index}: cuda={a} reference={e} (scale {scale})"
        );
    }
}

/// `execute-native-half-precision`: the stacked expert weights of `moe-experts`
/// can be stored as F16 (a dense matrix of at least 65,536 exact F16 values
/// is, whatever it holds). The Kernel reads them as f32, so the executor
/// expands each one for good before the node runs, and the node matches the
/// Reference CPU computed from the same values.
#[test]
fn an_f16_expert_stack_is_expanded_before_the_experts_run_on_real_hardware() {
    use magnetar_provider_api::operator_semantics;
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let (hidden, _inter, experts, top_k, _, [gate_shape, up_shape, down_shape], _) =
        crate::tests_conformance::moe_test_setup();
    let dims = |w: &HostTensor| [w.shape[0], w.shape[1]];
    // Multiples of 2^-13 with magnitude below 2^-3: exact F16 values, and small
    // enough that the expert products stay in a comfortable range.
    let exact_f16 = |count: u64, seed: u32| -> Vec<f32> {
        (0..count)
            .map(|i| {
                let hash = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
                ((hash % 2047) as f32 - 1023.0) / 8192.0
            })
            .collect()
    };
    let weight = |source: &HostTensor, seed: u32| {
        let [rows, cols] = dims(source);
        HostTensor::new([rows, cols], exact_f16(rows * cols, seed)).unwrap()
    };
    let (gate, up, down) = (
        weight(&gate_shape, 11),
        weight(&up_shape, 12),
        weight(&down_shape, 13),
    );
    let tokens = 3_u64;
    let values = |count: u64, seed: u32| -> Vec<f32> {
        (0..count)
            .map(|i| {
                (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32) / 500.0
                    - 1.0
            })
            .collect()
    };
    let h = HostTensor::new([tokens, hidden], values(tokens * hidden, 6)).unwrap();
    let logits = HostTensor::new([tokens, experts], values(tokens * experts, 7)).unwrap();
    let per_expert = HostTensor::new(
        [experts],
        (0..experts)
            .map(|e| 0.5 + 0.25 * e as f32)
            .collect::<Vec<f32>>(),
    )
    .unwrap();
    let routing = magnetar_provider_api::MoeRouting {
        experts,
        top_k,
        normalize: true,
    };
    let expected = operator_semantics::moe_experts_local_with(
        &h,
        &logits,
        [&gate, &up, &down],
        routing,
        0,
        experts,
        operator_semantics::MoeExpertOptions {
            activation: operator_semantics::MoeExpertActivation::GeluTanh,
            per_expert_scale: Some(&per_expert),
        },
    )
    .unwrap();

    let id = |name: &str| TensorResourceId::new(format!("f16-moe-{name}"));
    let mut resources = Vec::new();
    for (name, value) in [("h", h), ("logits", logits)] {
        let shape = descriptor(value.shape[0], value.shape[1]);
        stage_weight(&mut fixture, &id(name), value);
        resources.push((id(name), shape));
    }
    // The three expert stacks are stored as F16: two bytes a value and the
    // one-element f32 placeholder.
    for (name, value) in [("gate", &gate), ("up", &up), ("down", &down)] {
        let [rows, cols] = dims(value);
        fixture
            .executor
            .write_weight_tensor(id(name), value.clone())
            .unwrap();
        assert_eq!(
            fixture.executor.stored_weight_bytes(&id(name)),
            Some(2 * rows * cols + 4),
            "{name} must be stored as F16 before the node runs"
        );
        resources.push((id(name), descriptor(rows, cols)));
    }
    stage_weight(&mut fixture, &id("per_expert_scale"), per_expert);
    resources.push((id("per_expert_scale"), descriptor_1d(experts)));

    let output = id("out");
    let attributes: BTreeMap<String, OperatorAttributeValue> = [
        ("experts", OperatorAttributeValue::Integer(experts as i64)),
        ("top_k", OperatorAttributeValue::Integer(top_k as i64)),
        ("normalize_top_k", OperatorAttributeValue::Boolean(true)),
        (
            "activation",
            OperatorAttributeValue::String("gelu_tanh".into()),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect();
    dispatch(
        &mut fixture,
        "f16-moe",
        "moe-experts",
        resources,
        output.clone(),
        descriptor(tokens, hidden),
        attributes,
    );
    // `moe-experts` reads its stacks as f32 (executor.rs `reads_f16`): each one
    // is expanded for good, so it now holds four bytes a value.
    for (name, value) in [("gate", &gate), ("up", &up), ("down", &down)] {
        let [rows, cols] = dims(value);
        assert_eq!(
            fixture.executor.stored_weight_bytes(&id(name)),
            Some(4 * rows * cols),
            "{name} must be expanded to f32 by the executor"
        );
    }
    let actual = fixture.executor.read_tensor(&output).unwrap();
    assert_eq!(actual.shape, expected.shape);
    let scale = expected
        .data
        .iter()
        .fold(1.0_f32, |max, value| max.max(value.abs()));
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= 3e-2 * scale,
            "element {index}: cuda={a} reference={e} (scale {scale})"
        );
    }
}

/// Routed decode (`explore-component-kernel-ir-and-device-routing`, task 2.7): several one-token
/// `moe-experts` nodes over expert tables of their own are dispatched back to back on an
/// executor in the routed mode, each returning as soon as its layer is queued (the Device routes
/// and waits for the executor's thread to serve its misses), and read afterwards. Each output is
/// the host-resolved executor's. Rounds: all experts missed, none missed, windows moved by three,
/// then a host-resolved node in the routed executor (a prompt's way), after which the next
/// routed layers find their slot tables out of date and have them uploaded with nothing queued.
#[test]
fn routed_moe_experts_nodes_queued_back_to_back_match_the_host_path_on_real_hardware() {
    // The routed mode needs the driver to load every kernel at the start (see
    // `RoutedServer::start`): the test runs again in a process of its own that has the setting.
    if crate::tests_conformance::ran_in_an_eager_child(
        "tests_hardware_hot_path::routed_moe_experts_nodes_queued_back_to_back_match_the_host_path_on_real_hardware",
    ) {
        return;
    }
    // A wait nothing ends would hold the runner: the test body runs on its own thread, and a
    // test that has not finished in fifteen minutes (loading every kernel takes a while) ends
    // the process.
    let (done, finished) = std::sync::mpsc::channel();
    let body = std::thread::spawn(move || {
        use std::io::Write as _;
        // A failure of the body is printed here: the harness keeps the output of a thread it
        // did not start, and the watchdog below must tell a failure from a hang.
        let outcome = std::panic::catch_unwind(routed_nodes_body);
        if let Err(panic) = &outcome {
            let reason = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    panic
                        .downcast_ref::<&str>()
                        .map(|reason| (*reason).to_string())
                })
                .unwrap_or_else(|| "a panic of an unknown kind".into());
            let _ = writeln!(std::io::stderr(), "routed nodes test: failed: {reason}");
        }
        let _ = done.send(outcome.is_ok());
    });
    match finished.recv_timeout(std::time::Duration::from_secs(900)) {
        Ok(true) => {}
        Ok(false) => {
            let _ = body.join();
            panic!("the routed nodes test failed: the message is printed above");
        }
        Err(_) => {
            use std::io::Write as _;
            let _ = writeln!(
                std::io::stderr(),
                "the routed nodes test did not finish in fifteen minutes: a wait of the stream was not ended"
            );
            let state = ROUTED_TEST_EXECUTOR
                .try_lock()
                .ok()
                .and_then(|executor| executor.as_ref().and_then(|e| e.routed_server_debug()));
            let _ = writeln!(std::io::stderr(), "routed server: {state:?}");
            let _ = writeln!(std::io::stderr(), "threads:\n{}", thread_states());
            print_thread_stacks();
            std::process::exit(2);
        }
    }
    body.join().unwrap();
}

/// A line the harness prints even for a test that passes: where the routed nodes test is.
fn routed_mark(what: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr(), "routed nodes test: {what}");
}

fn routed_nodes_body() {
    let (Some(mut routed), Some(mut host)) = (
        chain_fixture_routed_or_skip(true),
        chain_fixture_routed_or_skip(false),
    ) else {
        return;
    };
    let layers = 6_usize;
    let top_k = 10_u64;
    let (hidden, _inter, experts, _, [gate_table, up_table, down_table], dense, _ids) =
        crate::tests_conformance::moe_test_setup_sized(
            magnetar_provider_api::PackedWeightFormat::Iq2S,
            magnetar_provider_api::PackedWeightFormat::Q2_0,
            64,
            64,
            top_k,
        );
    let shapes = dense.each_ref().map(|w| descriptor(w.shape[0], w.shape[1]));
    let id = |layer: usize, name: &str| TensorResourceId::new(format!("routed-{layer}-{name}"));
    let attributes = |top_k: u64| -> BTreeMap<String, OperatorAttributeValue> {
        [
            ("experts", OperatorAttributeValue::Integer(experts as i64)),
            ("top_k", OperatorAttributeValue::Integer(top_k as i64)),
            ("normalize_top_k", OperatorAttributeValue::Boolean(true)),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
    };
    for fixture in [&mut routed, &mut host] {
        for layer in 0..layers {
            for (name, table) in [
                ("gate", &gate_table),
                ("up", &up_table),
                ("down", &down_table),
            ] {
                let written = fixture
                    .executor
                    .write_expert_table(id(layer, name), table.clone())
                    .unwrap();
                assert_eq!(written, magnetar_provider_api::ExpertTableWrite::Stored);
            }
        }
    }
    let values = |count: u64, seed: u32| -> Vec<f32> {
        (0..count)
            .map(|i| {
                (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32) / 500.0
                    - 1.0
            })
            .collect()
    };
    // Logits choosing `top_k` experts from `first` on, with distinct values.
    let choosing = |first: usize| {
        let mut logits = vec![-1.0_f32; experts as usize];
        for at in 0..top_k as usize {
            logits[(first + at) % experts as usize] = 5.0 - 0.01 * at as f32;
        }
        logits
    };
    let run_round = |fixture: &mut ChainFixture, round: usize, shift: usize| -> Vec<HostTensor> {
        let outputs: Vec<TensorResourceId> = (0..layers)
            .map(|layer| id(layer, &format!("out-{round}")))
            .collect();
        for layer in 0..layers {
            stage_weight(
                fixture,
                &id(layer, "h"),
                HostTensor::new([1, hidden], values(hidden, 40 + layer as u32)).unwrap(),
            );
            stage_weight(
                fixture,
                &id(layer, "logits"),
                HostTensor::new([1, experts], choosing(layer * 5 + shift)).unwrap(),
            );
        }
        // Back to back: in the routed mode each returns once its layer is queued.
        for (layer, output) in outputs.iter().enumerate() {
            routed_mark(&format!("round {round}, layer {layer}: dispatching"));
            dispatch(
                fixture,
                &format!("routed-{layer}-{round}"),
                "moe-experts",
                vec![
                    (id(layer, "h"), descriptor(1, hidden)),
                    (id(layer, "logits"), descriptor(1, experts)),
                    (id(layer, "gate"), shapes[0].clone()),
                    (id(layer, "up"), shapes[1].clone()),
                    (id(layer, "down"), shapes[2].clone()),
                ],
                output.clone(),
                descriptor(1, hidden),
                attributes(top_k),
            );
        }
        routed_mark(&format!("round {round}: reading the outputs"));
        outputs
            .iter()
            .map(|output| fixture.executor.read_tensor(output).unwrap())
            .collect()
    };
    let compare = |round: usize, got: &[HostTensor], want: &[HostTensor]| {
        for (layer, (got, want)) in got.iter().zip(want).enumerate() {
            let scale = want
                .data
                .iter()
                .fold(1.0_f32, |max, value| max.max(value.abs()));
            for (index, (g, w)) in got.data.iter().zip(&want.data).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-4 * scale,
                    "round {round}, layer {layer}, element {index}: routed {g} vs host {w} (scale {scale})"
                );
            }
        }
    };
    for (round, shift) in [0, 0, 3, 3, 6].into_iter().enumerate() {
        routed_mark(&format!(
            "round {round} (shift {shift}): the routed executor"
        ));
        let got = run_round(&mut routed, round, shift);
        routed_mark(&format!("round {round}: the host executor"));
        let want = run_round(&mut host, round, shift);
        compare(round, &got, &want);
        routed_mark(&format!("round {round}: compared"));
    }
    // A prompt's node (three tokens) is resolved on the host in either executor: it drains the
    // queue, changes what the arena holds and so the slot tables.
    routed_mark("the prompt's node");
    for fixture in [&mut routed, &mut host] {
        stage_weight(
            fixture,
            &id(0, "prompt-h"),
            HostTensor::new([3, hidden], values(3 * hidden, 90)).unwrap(),
        );
        stage_weight(
            fixture,
            &id(0, "prompt-logits"),
            HostTensor::new([3, experts], values(3 * experts, 91)).unwrap(),
        );
        dispatch(
            fixture,
            "routed-prompt",
            "moe-experts",
            vec![
                (id(0, "prompt-h"), descriptor(3, hidden)),
                (id(0, "prompt-logits"), descriptor(3, experts)),
                (id(0, "gate"), shapes[0].clone()),
                (id(0, "up"), shapes[1].clone()),
                (id(0, "down"), shapes[2].clone()),
            ],
            id(0, "prompt-out"),
            descriptor(3, hidden),
            attributes(top_k),
        );
    }
    let got = fixture_read(&routed, &id(0, "prompt-out"));
    let want = fixture_read(&host, &id(0, "prompt-out"));
    compare(5, &[got], &[want]);
    // The routed layers after it find slot tables out of date and have them uploaded.
    let before = run_round(&mut routed, 6, 12);
    let want = run_round(&mut host, 6, 12);
    compare(6, &before, &want);
    // Tables replaced under the same resource ids (the up table written as every layer's gate):
    // the experts the next round misses are served from the replacements, not from the tables
    // the layers were first registered with.
    for fixture in [&mut routed, &mut host] {
        for layer in 0..layers {
            let written = fixture
                .executor
                .write_expert_table(id(layer, "gate"), up_table.clone())
                .unwrap();
            assert_eq!(written, magnetar_provider_api::ExpertTableWrite::Stored);
        }
    }
    let after = run_round(&mut routed, 7, 12);
    let want = run_round(&mut host, 7, 12);
    compare(7, &after, &want);
    let moved = before
        .iter()
        .zip(&after)
        .flat_map(|(before, after)| before.data.iter().zip(&after.data))
        .any(|(before, after)| (before - after).abs() > 1e-3);
    assert!(
        moved,
        "the replaced gate tables changed nothing of the outputs: the round proves nothing"
    );
}

/// The figure the Provider reports counts the experts its cache holds, which a failed allocation
/// gets back: left out, a cache that fills the Device would have the Runtime refuse a prefill the
/// Provider can serve. The other tests allocate on the same Device meanwhile, so the driver's and
/// the pool's parts move between two reads: only the parts of one reading are compared.
#[test]
fn free_memory_counts_what_the_expert_arena_gives_back_on_real_hardware() {
    use magnetar_core::device::DeviceId;
    let provider = Arc::new(CudaProvider::new());
    if !provider.is_available() {
        return;
    }
    let cuda = provider
        .cuda_executor()
        .expect("an available CudaProvider has an executor")
        .clone();
    let device = provider.devices()[0].id().clone();
    let affinity = ResourceAffinity::new(FallbackClass::Transparent)
        .with_provider(ProviderBinding::new(CUDA_PROVIDER_NAME))
        .with_device(DeviceBinding::new(device.clone()));
    let executor = provider
        .execution_api()
        .expect("an available CudaProvider always exposes its execution API");
    let runtime = Runtime::builder()
        .register_provider(provider.clone())
        .build()
        .expect("Runtime construction never fails");
    let mut fixture = ChainFixture {
        runtime,
        executor,
        affinity,
    };
    assert_eq!(
        provider.free_memory_bytes(&DeviceId::new("cuda:not-a-device")),
        None
    );

    let (hidden, _inter, experts, top_k, tables, dense, ids) =
        crate::tests_conformance::moe_test_setup();
    let tokens = 3_u64;
    let shapes = dense.each_ref().map(|w| descriptor(w.shape[0], w.shape[1]));
    let id = |name: &str| TensorResourceId::new(format!("free-memory-{name}"));
    for (table_id, table) in ids.iter().zip(tables) {
        let written = fixture
            .executor
            .write_expert_table(table_id.clone(), table)
            .unwrap();
        assert_eq!(written, magnetar_provider_api::ExpertTableWrite::Stored);
    }
    let values = |count: u64, seed: u32| -> Vec<f32> {
        (0..count)
            .map(|i| {
                (((i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed) % 1000) as f32) / 500.0
                    - 1.0
            })
            .collect()
    };
    stage_weight(
        &mut fixture,
        &id("h"),
        HostTensor::new([tokens, hidden], values(tokens * hidden, 3)).unwrap(),
    );
    stage_weight(
        &mut fixture,
        &id("logits"),
        HostTensor::new([tokens, experts], values(tokens * experts, 4)).unwrap(),
    );
    let attributes: BTreeMap<String, OperatorAttributeValue> = [
        ("experts", OperatorAttributeValue::Integer(experts as i64)),
        ("top_k", OperatorAttributeValue::Integer(top_k as i64)),
        ("normalize_top_k", OperatorAttributeValue::Boolean(true)),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect();
    dispatch(
        &mut fixture,
        "free-memory",
        "moe-experts",
        vec![
            (id("h"), descriptor(tokens, hidden)),
            (id("logits"), descriptor(tokens, experts)),
            (ids[0].clone(), shapes[0].clone()),
            (ids[1].clone(), shapes[1].clone()),
            (ids[2].clone(), shapes[2].clone()),
        ],
        id("out"),
        descriptor(tokens, hidden),
        attributes,
    );

    let stats = cuda.expert_cache_stats();
    assert!(
        stats.resident > 0 && stats.resident_bytes > 0,
        "the node left no expert resident: {stats:?}"
    );
    let releasable = cuda
        .releasable_expert_bytes()
        .expect("nothing holds the cache's lock");
    assert!(
        releasable >= stats.resident_bytes,
        "the cache holds {} B and says it gives {releasable} B back",
        stats.resident_bytes
    );
    // One reading, whose parts are compared with each other: over the driver's and the pool's
    // bytes, the figure counts the cache's, all of them.
    let parts = cuda
        .free_memory()
        .expect("nothing holds the cache's lock and the pool is readable");
    let without_the_cache = parts.driver_free + parts.pool.idle();
    assert_eq!(parts.total() - without_the_cache, releasable, "{parts:?}");
    assert!(parts.driver_free > 0, "{parts:?}");
    // The arena is an allocation of the pool, and not of its idle bytes.
    assert!(parts.pool.used >= releasable, "{parts:?}");
    let reported = provider
        .free_memory_bytes(&device)
        .expect("nothing holds the cache's lock and the pool is readable");
    assert!(
        reported >= releasable,
        "reported {reported} B, less than the {releasable} B of the expert cache alone"
    );
}

/// The figure is read once the stream has done what was launched on it: a free it still held
/// behind that work might be in no part of the figure. The stream is held by a wait that only
/// this test ends, so nothing here depends on how fast the Device or the host is.
#[test]
fn free_memory_waits_for_the_frees_already_launched_on_real_hardware() {
    use std::sync::atomic::{AtomicBool, Ordering};
    if crate::tests_conformance::ran_in_an_eager_child(
        "tests_hardware_hot_path::free_memory_waits_for_the_frees_already_launched_on_real_hardware",
    ) {
        return;
    }
    let provider = CudaProvider::new();
    let Some(cuda) = provider.cuda_executor() else {
        return;
    };
    let kernels = cuda.kernels();
    let freed = kernels
        .upload(&HostTensor::new([1024, 1024], vec![1.0; 1024 * 1024]).unwrap())
        .unwrap();
    let signal = crate::kernels::HostSignal::new(kernels).unwrap();
    let let_through = AtomicBool::new(false);
    signal.enqueue_wait(kernels).unwrap();
    // On the stream, behind the wait.
    drop(freed);
    let idle = kernels.stream_idle();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            // Long enough for a figure that does not wait to be answered before.
            std::thread::sleep(std::time::Duration::from_millis(500));
            let_through.store(true, Ordering::SeqCst);
            signal.release();
        });
        let figure = cuda.free_memory_bytes();
        // Read before anything can fail: the wait must be let through in every case.
        let waited = let_through.load(Ordering::SeqCst);
        assert!(!idle.unwrap(), "the wait does not hold the stream");
        assert!(figure.is_some());
        assert!(waited, "the figure was read while the stream was held");
    });
    assert!(kernels.stream_idle().unwrap());
}

/// The multi-GPU Provider reports the figure of the member asked for, none for another Device,
/// and none while any member captures: one thread captures a step on all of them. Two members on
/// one GPU stand for two GPUs.
#[test]
fn free_memory_is_unknown_while_any_member_captures_on_real_hardware() {
    use magnetar_core::device::DeviceId;
    let multi =
        crate::multi::CudaMultiProvider::for_devices(&[0, 0], "magnetar:provider/cuda-test");
    let Some(executor) = multi.executor() else {
        return;
    };
    let own = crate::device::cuda_device_id(0);
    assert!(multi.free_memory_bytes(&own).is_some());
    assert_eq!(multi.free_memory_bytes(&DeviceId::new("cuda:99")), None);
    // The first member has the Device's name, and answers for it; the second captures.
    let second = executor.member_kernels(1);
    second.begin_capture(Default::default()).unwrap();
    let asked = multi.free_memory_bytes(&own);
    second.abort_capture();
    assert_eq!(asked, None);
    assert!(multi.free_memory_bytes(&own).is_some());
}

fn fixture_read(fixture: &ChainFixture, id: &TensorResourceId) -> HostTensor {
    fixture.executor.read_tensor(id).unwrap()
}

/// `decode-sessions-in-one-pass`: the shapes of Qwen2.5-0.5B's attention,
/// 14 heads sharing 2 KV heads of 64 values.
const BY_ROW_HEADS: u64 = 14;
const BY_ROW_KV_HEADS: u64 = 2;
const BY_ROW_DIM: u64 = 64;
const BY_ROW_QUERY: u64 = BY_ROW_HEADS * BY_ROW_DIM;
const BY_ROW_KV: u64 = BY_ROW_KV_HEADS * BY_ROW_DIM;

fn by_row_values(rows: u64, width: u64, seed: u64) -> HostTensor {
    let data: Vec<f32> = (0..rows * width)
        .map(|index| (((index * 37 + index / 101 * 7 + seed * 11) % 97) as f32 - 48.0) / 64.0)
        .collect();
    HostTensor::new([rows, width], data).unwrap()
}

fn by_row_positions(held: &[u64]) -> HostTensor {
    let data: Vec<f32> = held.iter().map(|&rows| rows as f32).collect();
    HostTensor::new([held.len() as u64], data).unwrap()
}

fn row_of(tensor: &HostTensor, row: usize) -> HostTensor {
    let width = tensor.shape[1] as usize;
    let data = tensor.data[row * width..(row + 1) * width].to_vec();
    HostTensor::new([1, width as u64], data).unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn integers(values: &[(&str, u64)]) -> BTreeMap<String, OperatorAttributeValue> {
    values
        .iter()
        .map(|&(name, value)| {
            let value = OperatorAttributeValue::Integer(value as i64);
            (name.to_string(), value)
        })
        .collect()
}

fn by_row_rope_attributes() -> BTreeMap<String, OperatorAttributeValue> {
    let mut attributes = integers(&[("dimension", BY_ROW_DIM), ("head_count", BY_ROW_HEADS)]);
    attributes.insert("base".into(), OperatorAttributeValue::Float(1_000_000.0));
    attributes.insert(
        "rotation_pairing".into(),
        OperatorAttributeValue::String("half_split".into()),
    );
    attributes
}

fn by_row_attention_attributes(window: Option<u64>) -> BTreeMap<String, OperatorAttributeValue> {
    let mut attributes = integers(&[
        ("head_count", BY_ROW_HEADS),
        ("kv_head_count", BY_ROW_KV_HEADS),
        ("head_dimension", BY_ROW_DIM),
    ]);
    if let Some(window) = window {
        attributes.extend(integers(&[("window_size", window)]));
    }
    attributes
}

/// One pass of `rows` sessions: the resources of its activations, positions,
/// stores and outputs.
struct ByRowPass {
    x: TensorResourceId,
    k: TensorResourceId,
    v: TensorResourceId,
    positions: TensorResourceId,
    rotated: TensorResourceId,
    attended: TensorResourceId,
    stores: Vec<(TensorResourceId, u64)>,
}

impl ByRowPass {
    /// Names the resources and stages the K and V stores, the store of a row
    /// with the capacity given and values of its own.
    fn new(fixture: &mut ChainFixture, prefix: &str, capacities: &[u64]) -> Self {
        let id = |name: &str| TensorResourceId::new(format!("{prefix}.{name}"));
        let stores: Vec<(TensorResourceId, u64)> = capacities
            .iter()
            .enumerate()
            .flat_map(|(row, &capacity)| {
                [
                    (id(&format!("k{row}")), capacity),
                    (id(&format!("v{row}")), capacity),
                ]
            })
            .collect();
        for (index, (store, capacity)) in stores.iter().enumerate() {
            let values = by_row_values(*capacity, BY_ROW_KV, 100 + index as u64);
            stage_weight(fixture, store, values);
        }
        Self {
            x: id("x"),
            k: id("k"),
            v: id("v"),
            positions: id("positions"),
            rotated: id("rotated"),
            attended: id("attended"),
            stores,
        }
    }

    /// A pass over copies of `stores`.
    fn over_copies(
        fixture: &mut ChainFixture,
        prefix: &str,
        stores: &[(TensorResourceId, u64)],
    ) -> Self {
        let capacities: Vec<u64> = stores.iter().step_by(2).map(|(_, rows)| *rows).collect();
        let pass = Self::new(fixture, prefix, &capacities);
        for ((copy, _), (store, _)) in pass.stores.iter().zip(stores) {
            let values = fixture_read(fixture, store);
            stage_weight(fixture, copy, values);
        }
        pass
    }

    fn stage(&self, fixture: &mut ChainFixture, held: &[u64], seed: u64) {
        let rows = held.len() as u64;
        stage_weight(fixture, &self.x, by_row_values(rows, BY_ROW_QUERY, seed));
        stage_weight(fixture, &self.k, by_row_values(rows, BY_ROW_KV, seed + 1));
        stage_weight(fixture, &self.v, by_row_values(rows, BY_ROW_KV, seed + 2));
        stage_weight(fixture, &self.positions, by_row_positions(held));
    }

    fn rope(&self, fixture: &mut ChainFixture, rows: u64) {
        dispatch(
            fixture,
            "by-row-rope",
            "rope-by-row",
            vec![
                (self.x.clone(), descriptor(rows, BY_ROW_QUERY)),
                (self.positions.clone(), descriptor_1d(rows)),
            ],
            self.rotated.clone(),
            descriptor(rows, BY_ROW_QUERY),
            by_row_rope_attributes(),
        );
    }

    /// `attention-by-row` with `query` as Q.
    fn attention(
        &self,
        fixture: &mut ChainFixture,
        rows: u64,
        query: &TensorResourceId,
        window: Option<u64>,
    ) -> magnetar_kernel::KernelResult {
        let mut inputs = vec![
            (query.clone(), descriptor(rows, BY_ROW_QUERY)),
            (self.k.clone(), descriptor(rows, BY_ROW_KV)),
            (self.v.clone(), descriptor(rows, BY_ROW_KV)),
            (self.positions.clone(), descriptor_1d(rows)),
        ];
        for (store, capacity) in &self.stores {
            inputs.push((store.clone(), descriptor(*capacity, BY_ROW_KV)));
        }
        try_dispatch(
            fixture,
            "by-row-attention",
            "attention-by-row",
            inputs,
            self.attended.clone(),
            descriptor(rows, BY_ROW_QUERY),
            by_row_attention_attributes(window),
        )
    }

    /// Both operators of the step, the attention reading the rotated rows.
    fn step(&self, fixture: &mut ChainFixture, rows: u64) {
        self.rope(fixture, rows);
        let result = self.attention(fixture, rows, &self.rotated, None);
        assert_eq!(
            result.status,
            KernelResultStatus::Succeeded,
            "{:?}",
            result.error
        );
    }

    /// Runs the staged step, which allocates the outputs and the scratch
    /// buffers that a capture cannot, then captures it.
    fn captured_step(&self, fixture: &mut ChainFixture, rows: u64) -> StepCaptureId {
        self.step(fixture, rows);
        let request = StepCaptureRequest {
            advancing_attributes: ["position_offset", "key_count", "row_offset"]
                .map(String::from)
                .to_vec(),
        };
        fixture.executor.begin_step_capture(&request).unwrap();
        // Nothing is read back while capturing.
        self.step(fixture, rows);
        fixture.executor.end_step_capture().unwrap()
    }

    /// What a replay of the step gives it.
    fn inputs(&self, positions: &[u64], seed: u64) -> Vec<(TensorResourceId, HostTensor)> {
        let rows = positions.len() as u64;
        vec![
            (self.x.clone(), by_row_values(rows, BY_ROW_QUERY, seed)),
            (self.k.clone(), by_row_values(rows, BY_ROW_KV, seed + 1)),
            (self.v.clone(), by_row_values(rows, BY_ROW_KV, seed + 2)),
            (self.positions.clone(), by_row_positions(positions)),
        ]
    }

    fn read_stores(&self, fixture: &ChainFixture) -> Vec<Vec<u32>> {
        self.stores
            .iter()
            .map(|(store, _)| bits(&fixture_read(fixture, store).data))
            .collect()
    }
}

/// Row `row` of a pass, run as its session's own step: `rope`, the two
/// `kv-write` and `attention`, over the stores of `reference`. Returns the
/// rotated row and the attended one.
fn lone_step(
    fixture: &mut ChainFixture,
    reference: &ByRowPass,
    [x, k, v]: [&HostTensor; 3],
    row: usize,
    held: u64,
    window: Option<u64>,
) -> (HostTensor, HostTensor) {
    for (name, rows) in [("x", x), ("k", k), ("v", v)] {
        stage_weight(fixture, &lone_resource("lone", name), row_of(rows, row));
    }
    run_lone_step(fixture, "lone", reference, row, held, window);
    ["rotated", "attended"]
        .map(|name| fixture_read(fixture, &lone_resource("lone", name)))
        .into()
}

fn lone_resource(prefix: &str, name: &str) -> TensorResourceId {
    TensorResourceId::new(format!("{prefix}.{name}"))
}

/// The dispatches of [`lone_step`], over the staged resources of `prefix`.
fn run_lone_step(
    fixture: &mut ChainFixture,
    prefix: &str,
    reference: &ByRowPass,
    row: usize,
    held: u64,
    window: Option<u64>,
) {
    let [x_row, k_row, v_row, rotated, attended] =
        ["x", "k", "v", "rotated", "attended"].map(|name| lone_resource(prefix, name));
    let mut rope = by_row_rope_attributes();
    rope.extend(integers(&[("position_offset", held)]));
    dispatch(
        fixture,
        "lone-rope",
        "rope",
        vec![(x_row, descriptor(1, BY_ROW_QUERY))],
        rotated.clone(),
        descriptor(1, BY_ROW_QUERY),
        rope,
    );
    let (k_store, capacity) = reference.stores[2 * row].clone();
    let (v_store, _) = reference.stores[2 * row + 1].clone();
    for (store, rows) in [(&k_store, &k_row), (&v_store, &v_row)] {
        dispatch(
            fixture,
            "lone-kv-write",
            "kv-write",
            vec![
                (store.clone(), descriptor(capacity, BY_ROW_KV)),
                (rows.clone(), descriptor(1, BY_ROW_KV)),
            ],
            store.clone(),
            descriptor(capacity, BY_ROW_KV),
            integers(&[("row_offset", held)]),
        );
    }
    let mut attention = by_row_attention_attributes(window);
    attention.extend(integers(&[("key_count", held + 1)]));
    attention.insert("causal".into(), OperatorAttributeValue::Boolean(true));
    dispatch(
        fixture,
        "lone-attention",
        "attention",
        vec![
            (rotated, descriptor(1, BY_ROW_QUERY)),
            (k_store, descriptor(capacity, BY_ROW_KV)),
            (v_store, descriptor(capacity, BY_ROW_KV)),
        ],
        attended,
        descriptor(1, BY_ROW_QUERY),
        attention,
    );
}

fn assert_close(actual: &[f32], expected: &[f32], what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "{what}[{index}]: {actual} vs {expected}"
        );
    }
}

/// `decode-sessions-in-one-pass`: each row of `rope-by-row` and
/// `attention-by-row` has the bits of its session's own `rope`, `kv-write`
/// and `attention`, leaves the same stores, and agrees with the Reference CPU.
#[test]
fn each_row_of_the_by_row_operators_has_the_bits_of_its_own_step_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        crate::tests::no_device_skip("the by-row bits test");
        return;
    };
    for rows in [1_usize, 2, 4, 16] {
        for window in [None, Some(100)] {
            let held: Vec<u64> = (0..rows)
                .map(|row| [0, 1, 127, 128, 300][(row + rows / 4) % 5])
                .collect();
            let capacities: Vec<u64> = held
                .iter()
                .enumerate()
                .map(|(row, &held)| held + 1 + 70 * (row as u64 % 3))
                .collect();
            let case = format!("{rows}.{}", window.unwrap_or(0));
            let pass = ByRowPass::new(&mut fixture, &format!("pass.{case}"), &capacities);
            // The same stores, written one session at a time.
            let reference = ByRowPass::new(&mut fixture, &format!("alone.{case}"), &capacities);
            pass.stage(&mut fixture, &held, 7);
            let [x, k, v] = [&pass.x, &pass.k, &pass.v].map(|id| fixture_read(&fixture, id));
            let before: Vec<HostTensor> = pass
                .stores
                .iter()
                .map(|(store, _)| fixture_read(&fixture, store))
                .collect();

            let count = rows as u64;
            pass.rope(&mut fixture, count);
            let result = pass.attention(&mut fixture, count, &pass.rotated, window);
            assert_eq!(
                result.status,
                KernelResultStatus::Succeeded,
                "{:?}",
                result.error
            );
            let rotated = fixture_read(&fixture, &pass.rotated);
            let attended = fixture_read(&fixture, &pass.attended);

            for (row, &row_held) in held.iter().enumerate() {
                let what = format!("row {row} of {rows}, window {window:?}");
                let (lone_rotated, lone_attended) = lone_step(
                    &mut fixture,
                    &reference,
                    [&x, &k, &v],
                    row,
                    row_held,
                    window,
                );
                assert_eq!(
                    bits(&row_of(&rotated, row).data),
                    bits(&lone_rotated.data),
                    "{what}: rope"
                );
                assert_eq!(
                    bits(&row_of(&attended, row).data),
                    bits(&lone_attended.data),
                    "{what}: attention"
                );

                let cpu_rotated = magnetar_provider_cpu::rope_with_pairing(
                    &row_of(&x, row),
                    1_000_000.0,
                    1.0,
                    BY_ROW_DIM,
                    row_held,
                    BY_ROW_HEADS,
                    magnetar_provider_cpu::RopePairing::HalfSplit,
                )
                .unwrap();
                assert_close(&row_of(&rotated, row).data, &cpu_rotated.data, &what);
                let visible = |store: usize| {
                    let after = fixture_read(&fixture, &pass.stores[store].0);
                    let end = ((row_held + 1) * BY_ROW_KV) as usize;
                    HostTensor::new([row_held + 1, BY_ROW_KV], after.data[..end].to_vec()).unwrap()
                };
                let cpu_attended = magnetar_provider_cpu::attention(
                    &cpu_rotated,
                    &visible(2 * row),
                    &visible(2 * row + 1),
                    BY_ROW_HEADS,
                    BY_ROW_DIM,
                    Some(BY_ROW_KV_HEADS),
                    window,
                    true,
                )
                .unwrap();
                assert_close(&row_of(&attended, row).data, &cpu_attended.data, &what);
            }

            assert!(pass.read_stores(&fixture) == reference.read_stores(&fixture));
            // Only the row after those held changed, to the new K or V row.
            for (index, ((store, _), before)) in pass.stores.iter().zip(&before).enumerate() {
                let mut expected = before.data.clone();
                let new = row_of(if index % 2 == 0 { &k } else { &v }, index / 2);
                let at = (held[index / 2] * BY_ROW_KV) as usize;
                expected[at..at + new.data.len()].copy_from_slice(&new.data);
                assert!(bits(&fixture_read(&fixture, store).data) == bits(&expected));
            }
        }
    }
}

/// Device time of the rotation, the cache writes and the attention of 1 to 16
/// sessions in the 24 layers of a captured pass, all the sessions in each launch
/// (`launch-shared-rows-together`) and each in launches of its own. Not a check:
/// run it with `--ignored --nocapture` on a GPU, as the `Kernel timings`
/// workflow does.
#[test]
#[ignore = "GPU timing diagnostic"]
fn shared_rows_times() {
    if cfg!(debug_assertions) {
        return;
    }
    const LAYERS: usize = 24;
    let Some(mut fixture) = chain_fixture_or_skip() else {
        return;
    };
    let request = StepCaptureRequest {
        advancing_attributes: Vec::new(),
    };
    for (capacity, held) in [(256, 100), (2048, 1500)] {
        for rows in [1_usize, 2, 4, 8, 16] {
            let case = format!("{capacity}.{rows}");
            let held = vec![held; rows];
            let pass = ByRowPass::new(
                &mut fixture,
                &format!("timed.{case}"),
                &vec![capacity; rows],
            );
            pass.stage(&mut fixture, &held, 7);
            let prefixes: Vec<String> = (0..rows).map(|row| format!("own.{case}.{row}")).collect();
            for (name, id) in [("x", &pass.x), ("k", &pass.k), ("v", &pass.v)] {
                let values = fixture_read(&fixture, id);
                for (row, prefix) in prefixes.iter().enumerate() {
                    stage_weight(
                        &mut fixture,
                        &lone_resource(prefix, name),
                        row_of(&values, row),
                    );
                }
            }
            let mut time = |run: &dyn Fn(&mut ChainFixture)| {
                run(&mut fixture);
                fixture.executor.begin_step_capture(&request).unwrap();
                for _ in 0..LAYERS {
                    run(&mut fixture);
                }
                let capture = fixture.executor.end_step_capture().unwrap();
                let replays = |count: u32| {
                    let start = std::time::Instant::now();
                    for _ in 0..count {
                        fixture
                            .executor
                            .replay_step(&capture, 0, Vec::new())
                            .unwrap();
                    }
                    // Waits for them all.
                    fixture_read(&fixture, &pass.stores[0].0);
                    start.elapsed().as_secs_f64() * 1e3 / f64::from(count)
                };
                replays(20);
                let ms = [replays(200), replays(200), replays(200)];
                fixture.executor.release_step_capture(&capture);
                ms
            };
            let together = time(&|fixture| pass.step(fixture, rows as u64));
            let each = time(&|fixture| {
                for (row, prefix) in prefixes.iter().enumerate() {
                    run_lone_step(fixture, prefix, &pass, row, held[row], None);
                }
            });
            eprintln!(
                "{rows} sessions of {capacity} rows, ms a pass of {LAYERS} layers: \
                 together {together:.3?}, each alone {each:.3?}"
            );
        }
    }
}

/// A full store, a shared one, a position that is not a whole number and a
/// wrong shape are refused before any store is written.
#[test]
fn a_refused_attention_by_row_leaves_every_store_unchanged_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        crate::tests::no_device_skip("the by-row refusal test");
        return;
    };
    let mut pass = ByRowPass::new(&mut fixture, "refused", &[8, 8]);
    pass.stage(&mut fixture, &[2, 3], 1);
    let unchanged = pass.read_stores(&fixture);
    let refused = |fixture: &mut ChainFixture, pass: &ByRowPass, what: &str| {
        let result = pass.attention(fixture, 2, &pass.x, None);
        assert_ne!(result.status, KernelResultStatus::Succeeded, "{what}");
        assert!(pass.read_stores(fixture) == unchanged, "{what}");
    };

    // The second row is the one that cannot be served: the first is not
    // written either.
    stage_weight(&mut fixture, &pass.positions, by_row_positions(&[2, 8]));
    refused(&mut fixture, &pass, "a full store");
    let fraction = HostTensor::new([2], vec![2.0, 3.5]).unwrap();
    stage_weight(&mut fixture, &pass.positions, fraction);
    refused(&mut fixture, &pass, "a fractional position");
    stage_weight(&mut fixture, &pass.positions, by_row_positions(&[2, 3]));
    stage_weight(&mut fixture, &pass.k, by_row_values(2, BY_ROW_DIM, 2));
    refused(&mut fixture, &pass, "a narrow K");
    pass.stage(&mut fixture, &[2, 3], 1);
    let own = pass.stores[2].clone();
    pass.stores[2] = pass.stores[0].clone();
    let result = pass.attention(&mut fixture, 2, &pass.x, None);
    assert_ne!(result.status, KernelResultStatus::Succeeded);
    pass.stores[2] = own;
    assert!(pass.read_stores(&fixture) == unchanged, "a shared store");
}

/// `capture-and-replay-cuda-graphs` over `decode-sessions-in-one-pass`: a
/// captured pass replayed with every position advanced gives the bits of the
/// uncaptured passes; other positions are refused before anything is written.
#[test]
fn a_captured_by_row_pass_replays_with_advanced_positions_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        crate::tests::no_device_skip("the by-row replay test");
        return;
    };
    let held = [1_u64, 127, 5];
    let capacities = [8_u64, 200, 70];
    let rows = held.len() as u64;
    let advanced = |offset: u64| held.map(|held| held + offset);

    let plain = ByRowPass::new(&mut fixture, "uncaptured", &capacities);
    let mut expected = Vec::new();
    for offset in 0..4 {
        plain.stage(&mut fixture, &advanced(offset), 10 * offset);
        plain.step(&mut fixture, rows);
        expected.push(bits(&fixture_read(&fixture, &plain.attended).data));
    }

    let pass = ByRowPass::new(&mut fixture, "captured", &capacities);
    pass.stage(&mut fixture, &held, 0);
    let capture = pass.captured_step(&mut fixture, rows);
    assert_eq!(
        bits(&fixture_read(&fixture, &pass.attended).data),
        expected[0]
    );

    let inputs = |positions: &[u64], seed: u64| pass.inputs(positions, seed);
    for offset in 1..4 {
        fixture
            .executor
            .replay_step(&capture, offset, inputs(&advanced(offset), 10 * offset))
            .unwrap();
        assert_eq!(
            bits(&fixture_read(&fixture, &pass.attended).data),
            expected[offset as usize],
            "offset {offset}"
        );
    }
    let stores = pass.read_stores(&fixture);
    assert!(stores == plain.read_stores(&fixture));

    let mut other = advanced(2);
    other[1] += 1;
    for replay in [
        inputs(&other, 50),
        inputs(&advanced(1), 50),
        inputs(&advanced(2), 50)[..3].to_vec(),
    ] {
        assert!(matches!(
            fixture.executor.replay_step(&capture, 2, replay),
            Err(StepReplayError::Invalidated { .. })
        ));
        assert!(pass.read_stores(&fixture) == stores);
    }
    fixture.executor.release_step_capture(&capture);
}

/// `replay-passes-over-any-stores`: a captured pass replayed over the stores
/// of other sessions, no larger, each row at any position, gives the bits of
/// the pass run on them, and leaves the captured stores alone; the captured
/// ones serve again after. Stores that do not fit are refused before anything
/// is written.
#[test]
fn a_captured_by_row_pass_replays_over_other_stores_on_real_hardware() {
    let Some(mut fixture) = chain_fixture_or_skip() else {
        crate::tests::no_device_skip("the by-row replay test over other stores");
        return;
    };
    let rows = 3;
    let pass = ByRowPass::new(&mut fixture, "taken", &[300, 200, 70]);
    pass.stage(&mut fixture, &[1, 127, 5], 0);
    let capture = pass.captured_step(&mut fixture, rows);
    let captured_stores = pass.read_stores(&fixture);

    // Each store of `others` in the place of the captured one of its rank.
    let instead = |others: &ByRowPass| -> Vec<(TensorResourceId, TensorResourceId)> {
        let pairs = pass.stores.iter().zip(&others.stores);
        pairs
            .map(|((own, _), (other, _))| (own.clone(), other.clone()))
            .collect()
    };
    let smaller = ByRowPass::new(&mut fixture, "smaller", &[4, 131, 70]);
    let same = ByRowPass::new(&mut fixture, "same", &[300, 200, 70]);
    let expected = ByRowPass::new(&mut fixture, "expected", &[4, 131, 70]);
    let expected_same = ByRowPass::new(&mut fixture, "expected-same", &[300, 200, 70]);
    // Before and after the captured positions, and in the last row of a store.
    for (seed, others, run, positions) in [
        (10, &smaller, &expected, [0, 129, 69]),
        (20, &same, &expected_same, [299, 0, 6]),
        (30, &smaller, &expected, [3, 130, 0]),
    ] {
        run.stage(&mut fixture, &positions, seed);
        run.step(&mut fixture, rows);
        fixture
            .executor
            .replay_step_on(&capture, pass.inputs(&positions, seed), &instead(others))
            .unwrap();
        let what = format!("positions {positions:?}");
        for (got, want) in [
            (&pass.rotated, &run.rotated),
            (&pass.attended, &run.attended),
        ] {
            let [got, want] = [got, want].map(|id| bits(&fixture_read(&fixture, id).data));
            assert!(got == want, "{what}: {}", run.attended);
        }
        assert!(
            others.read_stores(&fixture) == run.read_stores(&fixture),
            "{what}"
        );
        assert!(pass.read_stores(&fixture) == captured_stores, "{what}");
    }

    // Three in a row with nothing else in between, the last one after a store
    // got another buffer.
    let steps = [(70, [1, 60, 5]), (80, [2, 61, 6]), (90, [3, 62, 7])];
    // The largest value of each row.
    let selected = |fixture: &ChainFixture, pass: &ByRowPass| -> Vec<Option<u64>> {
        let column = |row| (fixture.executor).select_greedy_column(&pass.attended, row, &[], 0.0);
        (0..rows).map(column).collect()
    };
    let mut largest = Vec::new();
    for (seed, positions) in &steps {
        expected.stage(&mut fixture, positions, *seed);
        expected.step(&mut fixture, rows);
        largest.push(selected(&fixture, &expected));
    }
    assert!(largest.iter().flatten().all(Option::is_some));
    let moving = &smaller.stores[2].0;
    for (index, (seed, positions)) in steps.iter().enumerate() {
        if index == 2 {
            let values = fixture_read(&fixture, moving);
            stage_weight(&mut fixture, moving, values);
        }
        fixture
            .executor
            .replay_step_on(&capture, pass.inputs(positions, *seed), &instead(&smaller))
            .unwrap();
    }
    let [got, want] =
        [&pass, &expected].map(|pass| bits(&fixture_read(&fixture, &pass.attended).data));
    assert!(got == want);
    assert!(smaller.read_stores(&fixture) == expected.read_stores(&fixture));

    // A replay returns before the Device ran it: a selection waits for it.
    assert!(fixture.executor.replays_in_background());
    for ((seed, positions), largest) in steps.iter().zip(&largest) {
        fixture
            .executor
            .replay_step_on(&capture, pass.inputs(positions, *seed), &instead(&smaller))
            .unwrap();
        assert_eq!(&selected(&fixture, &pass), largest, "{positions:?}");
    }

    // One session replaced, the captured stores serving the others.
    let of = |pass: &ByRowPass, row: usize| pass.stores[2 * row..2 * row + 2].to_vec();
    let mixed = [of(&pass, 0), of(&smaller, 1), of(&pass, 2)].concat();
    let run = ByRowPass::over_copies(&mut fixture, "mixed", &mixed);
    let positions = [2, 64, 6];
    run.stage(&mut fixture, &positions, 40);
    run.step(&mut fixture, rows);
    fixture
        .executor
        .replay_step_on(
            &capture,
            pass.inputs(&positions, 40),
            &instead(&smaller)[2..4],
        )
        .unwrap();
    let attended = |fixture: &ChainFixture, pass: &ByRowPass| {
        bits(&fixture_read(fixture, &pass.attended).data)
    };
    assert!(attended(&fixture, &pass) == attended(&fixture, &run));
    for ((store, _), (copy, _)) in mixed.iter().zip(&run.stores) {
        let [got, want] = [store, copy].map(|id| bits(&fixture_read(&fixture, id).data));
        assert!(got == want, "{store}");
    }

    // The offset form, over the captured stores again.
    let run = ByRowPass::over_copies(&mut fixture, "again", &pass.stores);
    let positions = [3, 129, 7];
    run.stage(&mut fixture, &positions, 50);
    run.step(&mut fixture, rows);
    fixture
        .executor
        .replay_step(&capture, 2, pass.inputs(&positions, 50))
        .unwrap();
    assert!(attended(&fixture, &pass) == attended(&fixture, &run));
    assert!(pass.read_stores(&fixture) == run.read_stores(&fixture));

    let larger = ByRowPass::new(&mut fixture, "larger", &[301, 200, 70]);
    let mut twice = instead(&smaller);
    twice[2].1 = twice[0].1.clone();
    let unchanged = [&pass, &smaller].map(|pass| pass.read_stores(&fixture));
    for (positions, stores) in [
        ([0, 0, 0], instead(&larger)),
        ([4, 0, 0], instead(&smaller)),
        ([0, 0, 0], twice),
    ] {
        let refused =
            (fixture.executor).replay_step_on(&capture, pass.inputs(&positions, 60), &stores);
        assert!(
            matches!(refused, Err(StepReplayError::Invalidated { .. })),
            "{refused:?}"
        );
        assert!(unchanged == [&pass, &smaller].map(|pass| pass.read_stores(&fixture)));
    }
    fixture.executor.release_step_capture(&capture);
    let gone = fixture.executor.replay_step_on(&capture, Vec::new(), &[]);
    assert!(matches!(gone, Err(StepReplayError::Invalidated { .. })));
}
