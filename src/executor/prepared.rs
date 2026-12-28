//! Kernels prepared from precompiled `nvidia:cubin` images: loaded from
//! memory, launched from a `magnetar:cuda-launch@1` descriptor, unloaded on
//! release or with the executor.
//!
//! # Security
//!
//! A prepared kernel is foreign machine code running on the Device with this
//! Provider's context: it can read and write any memory of that context. The
//! checks here protect the launch (format, target, geometry, argument shapes),
//! not against a hostile image. This Provider does not decide trust: the
//! Runtime must have admitted the artifact (publisher trust, execution
//! permission, qualification) before it asks for preparation. Nothing here
//! reads an environment variable or a path, or discovers artifacts.
//!
//! # What this first slice accepts
//!
//! The `silu-mul` operator, and `rmsnorm` without its weight or, when the
//! specialization binds input 1, with it: a kernel serves one of the two
//! forms. Operands are contiguous row-major `f32`, of the one `[rows, width]`
//! shape the specialization declares; the weight is `[width]`. The
//! descriptor's parameters are compared with the kernel's own, as the driver
//! reads them in the image: their number, sizes and offsets. Not their types:
//! two pointers exchanged, or an `i32` where the kernel reads an `f32`, are
//! for qualification to find.

use std::collections::BTreeMap;
use std::sync::Arc;

use cudarc::driver::sys::{self, CUdevice_attribute, CUresult};
use cudarc::driver::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg, result};
use cudarc::nvrtc::Ptx;
use magnetar_core::operator::{
    OperatorAttributeKind, OperatorAttributeValue, OperatorId, OperatorSpec,
    RMSNORM_WITHOUT_WEIGHT_FEATURE, TensorLayoutKind, TensorRole, shared_initial_operator_catalog,
};
use magnetar_core::{
    ComputeDType, DTypeDescriptor, DeviceBinding, LayoutDescriptor, ProviderBinding,
    capability::CapabilityVersion,
};
use magnetar_kernel::kernel::{
    KernelAdvertisement, KernelCancellationSupport, KernelError, KernelId,
    KernelImplementationFamily, KernelInvocation, KernelMemoryClass, KernelOperandShapes,
    KernelOperatorVersionRange, KernelResource, KernelResult,
};
use magnetar_kernel::kernel_preparation::{
    KernelPreparationCapability, KernelPreparationError, KernelPreparationRequest,
    KernelPreparationTarget, PreparedKernelHandle, ProviderKernelPreparationApi,
    specialized_operand_shapes,
};
use magnetar_kernel::{
    AttributeKind, CompiledKernelArtifactId, CudaLaunchLimits, GridAxis, KernelArtifactBinding,
    KernelArtifactFormat, KernelBlobDigest, KernelBundleIdentity, KernelManifestSpecialization,
    LaunchDescriptor, LaunchDescriptorError, LaunchParameter, PreparedKernelId,
    PreparedKernelIdAllocator, signed_digest_string,
};

use magnetar_provider_api::hardware::{DeviceTarget, HardwareIdentity};

use super::CudaExecutor;
use crate::cubin::check_cubin_image;
use crate::error::CudaError;
use crate::kernels::CudaDeviceBuffer;

#[cfg(test)]
mod tests;

/// Starts every prepared kernel's name; no built-in name holds a `:`.
pub(super) const NAME_PREFIX: &str = "prepared:";

/// The major version in what `cuDriverGetVersion` writes: 1000 times the major, plus 10 times
/// the minor. It is the latest CUDA the driver supports, not the number of its own release.
fn driver_major(version: i32) -> Option<u32> {
    u32::try_from(version / 1000)
        .ok()
        .filter(|major| *major > 0)
}

/// What preparation established and every launch is checked against.
#[derive(Debug)]
struct Contract {
    operator: OperatorId,
    parameters: Vec<LaunchParameter>,
    inputs: Vec<Vec<u64>>,
    output: Vec<u64>,
    block: [u32; 3],
    /// Constant because the operand shapes are.
    grid: [u32; 3],
    dynamic_shared_bytes: u32,
}

/// One kernel argument, in the descriptor's order.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Argument {
    Input(usize),
    Output,
    I32(i32),
    I64(i64),
    F32(f32),
}

pub(super) struct PreparedKernel {
    kernel: KernelId,
    contract: Contract,
    /// Keeps the module loaded: dropping the last reference unloads it.
    function: CudaFunction,
}

impl Drop for CudaExecutor {
    /// Queued launches of a prepared kernel must have run before the fields
    /// drop and unload its module. Not done when a kernel itself drops: that
    /// also happens to a refused duplicate, while a capture may be recording.
    fn drop(&mut self) {
        let prepared = self.prepared.get_mut();
        if prepared.is_ok_and(|table| !table.entries.is_empty()) {
            let _ = self.synchronize();
        }
    }
}

/// The prepared kernels by name. A reference held outside the table (a
/// launch being issued, a step capture) is what keeps one from release.
pub(super) struct PreparedTable<K> {
    ids: PreparedKernelIdAllocator,
    entries: BTreeMap<String, (PreparedKernelId, Arc<K>)>,
}

impl<K> Default for PreparedTable<K> {
    fn default() -> Self {
        Self {
            ids: PreparedKernelIdAllocator::default(),
            entries: BTreeMap::new(),
        }
    }
}

impl<K> PreparedTable<K> {
    /// Registers `kernel` under `name`. A name is prepared once: a second
    /// preparation is refused rather than sharing one handle that a single
    /// release would free for both callers.
    fn insert(
        &mut self,
        name: &str,
        kernel: K,
    ) -> Result<PreparedKernelId, KernelPreparationError> {
        if let Some((id, _)) = self.entries.get(name) {
            return Err(KernelPreparationError::ProviderFailure(format!(
                "this bundle and entry are already prepared as {id}"
            )));
        }
        let id = self.ids.allocate();
        self.entries.insert(name.to_owned(), (id, Arc::new(kernel)));
        Ok(id)
    }

    fn get(&self, name: &str) -> Option<Arc<K>> {
        self.entries.get(name).map(|(_, kernel)| kernel.clone())
    }

    /// The name of `id`, if nothing refers to it. While a capture is being
    /// recorded nothing is releasable: release synchronizes the stream,
    /// which a capture in progress does not allow.
    fn releasable(
        &self,
        id: &PreparedKernelId,
        capturing: bool,
    ) -> Result<String, KernelPreparationError> {
        let (name, (_, kernel)) = self
            .entries
            .iter()
            .find(|(_, (entry, _))| entry == id)
            .ok_or_else(|| {
                KernelPreparationError::ProviderFailure(format!("no prepared kernel {id}"))
            })?;
        if capturing || Arc::strong_count(kernel) > 1 {
            return Err(KernelPreparationError::InUse);
        }
        Ok(name.clone())
    }

    fn remove(&mut self, name: &str) {
        self.entries.remove(name);
    }
}

fn invalid(error: LaunchDescriptorError) -> KernelPreparationError {
    KernelPreparationError::InvalidLaunchDescriptor(error)
}

/// The one `[rows, width]` shape the specialization declares. Anything it
/// states that a launch could not check is refused.
fn declared_shape(
    specialization: &KernelManifestSpecialization,
) -> Result<[u64; 2], KernelPreparationError> {
    let refused = |reason| Err(invalid(LaunchDescriptorError::Specialization(reason)));
    if specialization.validate().is_err() {
        return refused("invalid declared range");
    }
    if specialization.dtype.as_deref() != Some("f32") {
        return refused("only f32 operands are supported");
    }
    if !matches!(
        specialization.layout.as_deref(),
        Some("contiguous" | "row_major_contiguous")
    ) {
        return refused("only contiguous row-major operands are supported");
    }
    if specialization.batch_range.is_some()
        || specialization.sequence_range.is_some()
        || specialization.head_count.is_some()
        || specialization.head_dimension.is_some()
        || specialization.alignment.is_some()
        || specialization.quantization_profile.is_some()
        || !specialization.device_features.is_empty()
    {
        return refused("a constraint this Provider cannot check at launch");
    }
    let dimensions = &specialization.exact_dimensions;
    match (dimensions.get("rows"), dimensions.get("width")) {
        (Some(&rows), Some(&width)) if dimensions.len() == 2 && rows > 0 && width > 0 => {
            // Also bounds the byte size of every operand.
            if rows
                .checked_mul(width)
                .is_none_or(|n| n > u64::from(u32::MAX))
            {
                return refused("element count overflow");
            }
            Ok([rows, width])
        }
        _ => refused("exactly the dimensions rows and width must be declared"),
    }
}

/// Checks a descriptor again: its fields are public, so it may not come from
/// the parser.
fn check_descriptor(
    launch: &LaunchDescriptor,
    operator: &OperatorSpec,
    inputs: &[Vec<u64>],
    limits: &CudaLaunchLimits,
) -> Result<[u32; 3], LaunchDescriptorError> {
    use LaunchDescriptorError::{Limit, Malformed, SemanticBinding, Specialization};
    let entry = launch.entry.as_bytes();
    if entry.is_empty()
        || entry.len() > 256
        || !entry
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || *b == b'_')
        || entry[0].is_ascii_digit()
    {
        return Err(Malformed("entry must be a bounded C identifier"));
    }
    if launch.parameters.is_empty() || launch.parameters.len() > 64 {
        return Err(Limit("parameter count must be 1..=64"));
    }
    let threads = launch
        .block
        .iter()
        .try_fold(1u32, |a, b| a.checked_mul(*b))
        .ok_or(Limit("block product overflow"))?;
    if threads == 0
        || threads > limits.max_threads_per_block
        || launch
            .block
            .iter()
            .zip(limits.max_block_dimensions)
            .any(|(a, b)| *a > b)
    {
        return Err(Limit("block exceeds device limits"));
    }
    if launch.dynamic_shared_bytes > limits.max_dynamic_shared_bytes {
        return Err(Limit("dynamic shared memory exceeds device limit"));
    }
    let shape = |input: usize| {
        inputs
            .get(input)
            .ok_or(SemanticBinding("input is missing or optional"))
    };
    let dimension = |input: usize, axis: usize| {
        shape(input)?
            .get(axis)
            .copied()
            .ok_or(Specialization("axis outside input rank"))
    };
    let elements = |input: usize| Ok(shape(input)?.iter().product::<u64>());
    let to_i32 = |value: u64| {
        i32::try_from(value).map_err(|_| Specialization("derived parameter exceeds i32"))
    };
    let mut outputs = 0;
    for parameter in &launch.parameters {
        match parameter {
            LaunchParameter::Input(input) => {
                shape(*input)?;
            }
            LaunchParameter::Output(0) => outputs += 1,
            LaunchParameter::Output(_) => {
                return Err(SemanticBinding("output index out of range"));
            }
            LaunchParameter::Attribute { name, kind } => {
                let rule = operator
                    .attributes
                    .rules
                    .get(name)
                    .filter(|rule| rule.required)
                    .ok_or(SemanticBinding("unknown or optional attribute"))?;
                match (kind, rule.kind) {
                    (AttributeKind::I64, OperatorAttributeKind::Integer)
                    | (AttributeKind::F32, OperatorAttributeKind::Float) => {}
                    (AttributeKind::I32, _) => {
                        return Err(Specialization("unbounded i32 attribute"));
                    }
                    _ => return Err(SemanticBinding("incompatible attribute")),
                }
            }
            LaunchParameter::Dimension { input, axis } => {
                to_i32(dimension(*input, *axis)?)?;
            }
            LaunchParameter::ElementCount { input } => {
                to_i32(elements(*input)?)?;
            }
            LaunchParameter::ConstantI32(_) => {}
            LaunchParameter::ConstantF32(value) => {
                if !value.is_finite() {
                    return Err(Malformed("constant must be finite"));
                }
            }
        }
    }
    if outputs != 1 {
        return Err(SemanticBinding("the output must be passed exactly once"));
    }
    // Selection gives the kernel every node with this input: one it does not
    // read would be silently ignored.
    if (operator.min_inputs..inputs.len())
        .any(|input| !launch.parameters.contains(&LaunchParameter::Input(input)))
    {
        return Err(SemanticBinding("a bound input is not passed"));
    }
    // An attribute the kernel does not take would be silently ignored.
    let passed = |wanted: &str| {
        launch
            .parameters
            .iter()
            .any(|p| matches!(p, LaunchParameter::Attribute { name, .. } if name == wanted))
    };
    if operator
        .attributes
        .rules
        .iter()
        .any(|(name, rule)| rule.required && !passed(name))
    {
        return Err(SemanticBinding("a required attribute is not passed"));
    }
    let mut grid = [0u32; 3];
    for ((axis, limit), size) in launch
        .grid
        .iter()
        .zip(limits.max_grid_dimensions)
        .zip(&mut grid)
    {
        let ceil = |value: u64, divisor: u32| match divisor {
            0 => Err(Malformed("ceil divisor is zero")),
            _ => Ok(value.div_ceil(u64::from(divisor))),
        };
        let blocks = match axis {
            GridAxis::Constant(value) => u64::from(*value),
            GridAxis::CeilDiv {
                input,
                axis,
                divisor,
            } => ceil(dimension(*input, *axis)?, *divisor)?,
            GridAxis::CeilDivElements { input, divisor } => ceil(elements(*input)?, *divisor)?,
        };
        *size = u32::try_from(blocks)
            .ok()
            .filter(|n| (1..=limit).contains(n))
            .ok_or(Limit("grid exceeds device limits"))?;
    }
    Ok(grid)
}

/// Compares the descriptor's parameters with the `(offset, size)` of each of
/// the kernel's own. A kernel launched with fewer or narrower arguments than
/// it reads takes what follows them for a pointer.
fn check_signature(
    parameters: &[LaunchParameter],
    signature: &[(usize, usize)],
) -> Result<(), LaunchDescriptorError> {
    if signature.len() != parameters.len() {
        return Err(LaunchDescriptorError::SemanticBinding(
            "the kernel takes another number of parameters",
        ));
    }
    let mut end = 0usize;
    for (parameter, found) in parameters.iter().zip(signature) {
        let size = match parameter {
            LaunchParameter::Input(_)
            | LaunchParameter::Output(_)
            | LaunchParameter::Attribute {
                kind: AttributeKind::I64,
                ..
            } => 8,
            LaunchParameter::Attribute {
                kind: AttributeKind::I32 | AttributeKind::F32,
                ..
            }
            | LaunchParameter::Dimension { .. }
            | LaunchParameter::ElementCount { .. }
            | LaunchParameter::ConstantI32(_)
            | LaunchParameter::ConstantF32(_) => 4,
        };
        // Every argument is aligned to its own size.
        let offset = end.next_multiple_of(size);
        if *found != (offset, size) {
            return Err(LaunchDescriptorError::SemanticBinding(
                "a parameter has another size or place in the kernel",
            ));
        }
        end = offset + size;
    }
    Ok(())
}

/// Everything preparation decides before any driver call.
fn check_request(
    request: &KernelPreparationRequest,
    capability: &KernelPreparationCapability,
) -> Result<(Contract, CudaLaunchLimits), KernelPreparationError> {
    let limits = request.check_target(capability)?;
    check_cubin_image(&request.bytes).map_err(|reason| {
        KernelPreparationError::ProviderFailure(format!("not a CUDA image: {reason}"))
    })?;
    let binding = |reason| invalid(LaunchDescriptorError::SemanticBinding(reason));
    request
        .semantic
        .validate()
        .map_err(|_| binding("invalid binding"))?;
    let [operator] = request.semantic.operators.as_slice() else {
        return Err(binding("CUDA descriptor requires one non-fused operator"));
    };
    let spec = shared_initial_operator_catalog()
        .get(operator)
        .map_err(|_| binding("operator is absent from the shared catalog"))?;
    let [rows, width] = declared_shape(&request.specialization)?;
    let inputs = specialized_operand_shapes(operator, &request.specialization)
        .ok_or_else(|| binding("no shape rule for this operator and its bound inputs"))?
        .inputs;
    let launch = &request.launch;
    let grid = check_descriptor(launch, spec, &inputs, &limits).map_err(invalid)?;
    let contract = Contract {
        operator: operator.clone(),
        parameters: launch.parameters.clone(),
        inputs,
        output: vec![rows, width],
        block: launch.block,
        grid,
        dynamic_shared_bytes: launch.dynamic_shared_bytes,
    };
    Ok((contract, limits))
}

impl Contract {
    /// Whether this is an `rmsnorm` built to read its weight.
    fn scales_by_weight(&self) -> bool {
        self.operator.name() == "rmsnorm" && self.inputs.len() == 2
    }

    /// The arguments of one launch over operands of these shapes, or why
    /// this kernel must not run on them.
    fn arguments(
        &self,
        inputs: &[&[u64]],
        outputs: &[&[u64]],
        attributes: &BTreeMap<String, OperatorAttributeValue>,
    ) -> Result<Vec<Argument>, KernelError> {
        let same = inputs.len() == self.inputs.len()
            && inputs.iter().zip(&self.inputs).all(|(a, b)| *a == b)
            && outputs.len() == 1
            && outputs[0] == self.output;
        if !same {
            return Err(KernelError::KernelShapeUnsupported {
                reason: format!(
                    "prepared for inputs {:?} and output {:?}, got {inputs:?} and {outputs:?}",
                    self.inputs, self.output
                ),
            });
        }
        let refused = |name: &str, why: &str| KernelError::KernelAttributeUnsupported {
            attribute: format!("{name} {why}"),
        };
        let taken = |wanted: &str| {
            self.parameters
                .iter()
                .any(|p| matches!(p, LaunchParameter::Attribute { name, .. } if name == wanted))
        };
        // An attribute the kernel is not passed is accepted only when its
        // value asks for what the prepared form already does.
        for (name, value) in attributes {
            let neutral = match (name.as_str(), value) {
                ("normalized_dimension", OperatorAttributeValue::Integer(n)) => {
                    u64::try_from(*n).ok() == self.output.last().copied()
                }
                ("accumulation_dtype", OperatorAttributeValue::DType(dtype)) => {
                    *dtype == ComputeDType::Float32
                }
                ("with_scale", OperatorAttributeValue::Boolean(scale)) => {
                    *scale == self.scales_by_weight()
                }
                ("weight_offset", OperatorAttributeValue::Float(offset)) => *offset == 0.0,
                _ => false,
            };
            if !neutral && !taken(name) {
                return Err(refused(name, "is not honoured by the prepared kernel"));
            }
        }
        let shape = |input: usize| {
            self.inputs
                .get(input)
                .ok_or_else(|| KernelError::KernelShapeUnsupported {
                    reason: format!("no input {input}"),
                })
        };
        let to_i32 = |value: u64| {
            i32::try_from(value).map(Argument::I32).map_err(|_| {
                KernelError::KernelShapeUnsupported {
                    reason: format!("{value} does not fit the kernel's i32 parameter"),
                }
            })
        };
        self.parameters
            .iter()
            .map(|parameter| match parameter {
                LaunchParameter::Input(input) => shape(*input).map(|_| Argument::Input(*input)),
                LaunchParameter::Output(_) => Ok(Argument::Output),
                LaunchParameter::Dimension { input, axis } => {
                    let dimension = shape(*input)?.get(*axis).copied().ok_or_else(|| {
                        KernelError::KernelShapeUnsupported {
                            reason: format!("no axis {axis}"),
                        }
                    })?;
                    to_i32(dimension)
                }
                LaunchParameter::ElementCount { input } => to_i32(shape(*input)?.iter().product()),
                LaunchParameter::ConstantI32(value) => Ok(Argument::I32(*value)),
                LaunchParameter::ConstantF32(value) => Ok(Argument::F32(*value)),
                LaunchParameter::Attribute { name, kind } => match (kind, attributes.get(name)) {
                    (AttributeKind::I64, Some(OperatorAttributeValue::Integer(value))) => {
                        Ok(Argument::I64(*value))
                    }
                    (AttributeKind::F32, Some(OperatorAttributeValue::Float(value)))
                        if (*value as f32).is_finite() =>
                    {
                        Ok(Argument::F32(*value as f32))
                    }
                    _ => Err(refused(name, "is missing or of another type")),
                },
            })
            .collect()
    }
}

/// Derived from the bundle and the entry, so the same artifact keeps its
/// identity; the blob digest tells two builds of it apart.
fn kernel_identity(
    provider_name: &str,
    bundle: &KernelBundleIdentity,
    blob: &KernelBlobDigest,
    contract: &Contract,
    entry: &str,
) -> KernelId {
    let operator = &contract.operator;
    let bundle = KernelBlobDigest::of_bytes(bundle.key().as_bytes()).value;
    let id = KernelId::new(
        ProviderBinding::new(provider_name),
        format!("{NAME_PREFIX}{bundle}:{entry}"),
        CapabilityVersion::new(1, 0, 0),
        operator.clone(),
        KernelOperatorVersionRange::exact(operator.version()),
        KernelImplementationFamily::Cuda,
    )
    .with_build_fingerprint(signed_digest_string(blob));
    match operator.name() {
        // Selection asks for it on a node with no weight.
        "rmsnorm" if !contract.scales_by_weight() => {
            id.with_features([RMSNORM_WITHOUT_WEIGHT_FEATURE])
        }
        _ => id,
    }
}

fn advertisement(
    kernel: KernelId,
    device: DeviceBinding,
    contract: &Contract,
    request: &KernelPreparationRequest,
) -> KernelAdvertisement {
    let mut advertisement = KernelAdvertisement::new(kernel)
        .with_dtypes(TensorRole::Input, [ComputeDType::Float32])
        .with_dtypes(TensorRole::Output, [ComputeDType::Float32])
        .with_layouts([TensorLayoutKind::Contiguous])
        .with_memory_classes([KernelMemoryClass::Device])
        .with_devices([device])
        .with_artifact(KernelArtifactBinding {
            compiled_artifact: CompiledKernelArtifactId::from_digest(signed_digest_string(
                &request.blob,
            )),
            source_artifact: None,
            build_fingerprint: Some(request.bundle.key()),
        });
    advertisement.cancellation = KernelCancellationSupport::TimeoutOnly;
    // By operand: a norm's weight does not have the rank of its rows.
    advertisement.shape.operands = Some(KernelOperandShapes {
        inputs: contract.inputs.clone(),
        outputs: vec![contract.output.clone()],
    });
    advertisement
}

/// The driver's refusal of an image.
fn load_error(error: cudarc::driver::DriverError) -> KernelPreparationError {
    match error.0 {
        CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU => KernelPreparationError::IncompatibleTarget,
        // The code only: its text comes from the driver library.
        code => KernelPreparationError::ProviderFailure(format!("loading the image: {code:?}")),
    }
}

/// The driver's refusal of an entry symbol.
fn symbol_error(entry: &str, error: cudarc::driver::DriverError) -> KernelPreparationError {
    match error.0 {
        CUresult::CUDA_ERROR_NOT_FOUND => KernelPreparationError::MissingSymbol(entry.to_owned()),
        code => KernelPreparationError::ProviderFailure(format!("resolving {entry}: {code:?}")),
    }
}

/// A module loaded only to read an entry's signature.
struct InspectedModule(sys::CUmodule);

impl Drop for InspectedModule {
    fn drop(&mut self) {
        // SAFETY: loaded by `signature`, unloaded once, and nothing launched
        // from it.
        let _ = unsafe { result::module::unload(self.0) };
    }
}

impl CudaExecutor {
    /// The `(offset, size)` of each parameter of `entry`, as the driver reads
    /// them in `image`. The safe binding keeps its function handle private,
    /// so the image is loaded a second time, for this only.
    fn signature(
        &self,
        image: &[u8],
        entry: &str,
    ) -> Result<Vec<(usize, usize)>, KernelPreparationError> {
        type GetParamInfo =
            unsafe extern "C" fn(sys::CUfunction, usize, *mut usize, *mut usize) -> CUresult;
        // Looked up here: the binding panics on a driver older than 12.4.
        // SAFETY: the type is the driver's documented prototype.
        let get =
            unsafe { sys::culib().get::<GetParamInfo>(b"cuFuncGetParamInfo\0") }.map_err(|_| {
                KernelPreparationError::ProviderFailure(
                    "this driver does not report a kernel's parameters (12.4 does)".into(),
                )
            })?;
        let name = std::ffi::CString::new(entry)
            .map_err(|_| KernelPreparationError::MissingSymbol(entry.to_owned()))?;
        self.kernels
            .stream()
            .context()
            .bind_to_thread()
            .map_err(load_error)?;
        // SAFETY: `check_cubin_image` found every part of the image inside
        // `image`, and the module outlives the function read from it.
        let module = InspectedModule(
            unsafe { result::module::load_data(image.as_ptr().cast()) }.map_err(load_error)?,
        );
        let function = unsafe { result::module::get_function(module.0, name) }
            .map_err(|error| symbol_error(entry, error))?;
        let mut signature = Vec::new();
        // One more than a descriptor may declare is enough to refuse it.
        while signature.len() <= 64 {
            let (mut offset, mut size) = (0, 0);
            // SAFETY: a live function and two places to write to.
            match unsafe { get(function, signature.len(), &mut offset, &mut size) } {
                CUresult::CUDA_SUCCESS => signature.push((offset, size)),
                // Past the last parameter.
                CUresult::CUDA_ERROR_INVALID_VALUE => break,
                code => {
                    return Err(KernelPreparationError::ProviderFailure(format!(
                        "reading the parameters of {entry}: {code:?}"
                    )));
                }
            }
        }
        Ok(signature)
    }

    /// What NVIDIA's compilers call this Device, `sm_86` for instance.
    fn architecture(&self) -> Result<String, CudaError> {
        let (major, minor) = self.kernels.stream().context().compute_capability()?;
        Ok(format!("sm_{major}{minor}"))
    }

    /// This Device's architecture and its driver. `None` when either cannot be read.
    pub(crate) fn hardware_identity(&self) -> Option<HardwareIdentity> {
        let mut version = 0;
        // SAFETY: a place to write to. The call needs no context.
        let read = unsafe { sys::cuDriverGetVersion(&mut version) };
        read.result().ok()?;
        Some(HardwareIdentity {
            device: DeviceTarget::Accelerator {
                architecture: self.architecture().ok()?,
            },
            driver_major: driver_major(version)?,
        })
    }

    /// The one target this Device loads images for, from its own attributes.
    fn preparation_target(&self) -> Result<KernelPreparationTarget, CudaError> {
        use CUdevice_attribute as Attribute;
        let context = self.kernels.stream().context();
        // A negative attribute would be a driver fault: nothing fits it.
        let read = |attribute| {
            context
                .attribute(attribute)
                .map(|value| u32::try_from(value).unwrap_or(0))
        };
        let limits = CudaLaunchLimits {
            max_block_dimensions: [
                read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X)?,
                read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y)?,
                read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z)?,
            ],
            max_threads_per_block: read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            max_grid_dimensions: [
                read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?,
                read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)?,
                read(Attribute::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)?,
            ],
            max_dynamic_shared_bytes: read(
                Attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
            )?,
        };
        Ok(KernelPreparationTarget {
            device: self.device_binding(),
            format: KernelArtifactFormat::new("nvidia", "cubin"),
            architecture: self.architecture()?,
            limits,
        })
    }

    /// Launches the prepared kernel `invocation` names, on the Provider's
    /// stream. Checks everything itself: the advertisement the invocation
    /// was validated against is the caller's.
    pub(super) fn run_prepared(
        &self,
        invocation: &KernelInvocation,
    ) -> Result<KernelResult, KernelError> {
        let prepared = self
            .prepared
            .lock()
            .unwrap()
            .get(&invocation.kernel.name)
            .filter(|prepared| prepared.kernel == invocation.kernel)
            .ok_or_else(|| KernelError::KernelNotFound {
                kernel: invocation.kernel.stable_key(),
            })?;
        let contract = &prepared.contract;
        if invocation.operator != contract.operator {
            return Err(KernelError::KernelOperatorMismatch {
                expected: contract.operator.to_string(),
                found: invocation.operator.to_string(),
            });
        }
        for resource in invocation.inputs.iter().chain(&invocation.outputs) {
            check_descriptor_type(resource)?;
        }
        fn shapes(resources: &[KernelResource]) -> Vec<&[u64]> {
            resources
                .iter()
                .map(|r| r.resource.descriptor.shape.dimensions.as_slice())
                .collect()
        }
        let arguments = contract.arguments(
            &shapes(&invocation.inputs),
            &shapes(&invocation.outputs),
            &invocation.attributes,
        )?;
        let failed = |error: cudarc::driver::DriverError| KernelError::from(CudaError::from(error));
        let stream = self.kernels.stream();
        let output = {
            let storage = self.storage.lock().unwrap();
            let buffers = (0..contract.inputs.len())
                .map(|index| {
                    let id = Self::input_resource_id(invocation, index)?;
                    let buffer =
                        storage
                            .get(id)
                            .ok_or_else(|| KernelError::KernelExecutionFailed {
                                reason: format!("no materialized data for input resource {id}"),
                            })?;
                    check_buffer(buffer, &contract.inputs[index])?;
                    Ok(buffer)
                })
                .collect::<Result<Vec<_>, KernelError>>()?;
            let elements = contract.output.iter().product::<u64>() as usize;
            let mut output = self.kernels.alloc_output(elements)?;
            // A foreign kernel may leave elements unwritten: they must not
            // be what an earlier tensor left in this memory.
            stream.memset_zeros(&mut output).map_err(failed)?;
            let output_address = output.device_ptr(stream).0;
            let addresses: Vec<u64> = buffers
                .iter()
                .map(|buffer| self.kernels.address(buffer))
                .collect();
            let mut launch = stream.launch_builder(&prepared.function);
            for argument in &arguments {
                match argument {
                    Argument::Input(index) => launch.arg(&addresses[*index]),
                    Argument::Output => launch.arg(&output_address),
                    Argument::I32(value) => launch.arg(value),
                    Argument::I64(value) => launch.arg(value),
                    Argument::F32(value) => launch.arg(value),
                };
            }
            let [x, y, z] = contract.grid;
            let [a, b, c] = contract.block;
            // SAFETY: the operands have the shapes preparation checked the
            // geometry against; what the image does with them is what the
            // Runtime admitted it for (see the module's documentation).
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (x, y, z),
                    block_dim: (a, b, c),
                    shared_mem_bytes: contract.dynamic_shared_bytes,
                })
            }
            .map_err(failed)?;
            CudaDeviceBuffer {
                slice: output,
                shape: contract.output.clone(),
                bf16: None,
                f16: None,
                q8: None,
                tq: None,
                kv_blocks: None,
            }
        };
        if let Some(recording) = self.step_capture.lock().unwrap().recording.as_mut() {
            recording.prepared.push(prepared);
        }
        let mut result = KernelResult::success(invocation.id.clone());
        let descriptor = self.store_output(invocation, 0, output)?;
        result
            .output_readiness
            .insert(descriptor.id.to_string(), true);
        result.updated_resources.push(descriptor);
        Ok(result)
    }
}

/// An operand's declared type must be what the kernel reads.
fn check_descriptor_type(resource: &KernelResource) -> Result<(), KernelError> {
    let descriptor = &resource.resource.descriptor;
    if descriptor.dtype != DTypeDescriptor::portable(ComputeDType::Float32) {
        return Err(KernelError::KernelDTypeUnsupported {
            dtype: format!("{:?}", descriptor.dtype),
        });
    }
    if descriptor.layout != LayoutDescriptor::Contiguous {
        return Err(KernelError::KernelLayoutUnsupported {
            layout: format!("{:?}", descriptor.layout),
        });
    }
    Ok(())
}

/// A compact buffer holds no f32 values, and a shorter one than the geometry
/// was checked for would be read past its end.
fn check_buffer(buffer: &CudaDeviceBuffer, shape: &[u64]) -> Result<(), KernelError> {
    if buffer.is_compact() {
        return Err(KernelError::KernelDTypeUnsupported {
            dtype: "a compact operand where a prepared kernel reads f32".into(),
        });
    }
    let elements = shape.iter().product::<u64>();
    if buffer.shape != shape || buffer.slice.len() as u64 != elements {
        return Err(KernelError::KernelShapeUnsupported {
            reason: format!("resident shape {:?}, expected {shape:?}", buffer.shape),
        });
    }
    Ok(())
}

impl ProviderKernelPreparationApi for CudaExecutor {
    /// No target when the Device cannot be described.
    fn capability(&self) -> KernelPreparationCapability {
        KernelPreparationCapability {
            targets: self.preparation_target().ok().into_iter().collect(),
        }
    }

    /// Cold path. A failure registers nothing, and dropping the module
    /// unloads it.
    fn prepare(
        &self,
        request: KernelPreparationRequest,
    ) -> Result<PreparedKernelHandle, KernelPreparationError> {
        let (contract, limits) = check_request(&request, &self.capability())?;
        let entry = &request.launch.entry;
        check_signature(
            &contract.parameters,
            &self.signature(&request.bytes, entry)?,
        )
        .map_err(invalid)?;
        let module = self
            .kernels
            .stream()
            .context()
            .load_module(Ptx::from_binary(request.bytes.to_vec()))
            .map_err(load_error)?;
        #[cfg(test)]
        self.prepared_modules
            .lock()
            .unwrap()
            .push(Arc::downgrade(&module));
        let function = module
            .load_function(entry)
            .map_err(|error| symbol_error(entry, error))?;
        // A kernel's registers and its own shared memory leave it less than
        // the Device's limits, which the descriptor was checked against.
        let query = |value: Result<i32, cudarc::driver::DriverError>| {
            value.map(i64::from).map_err(|error| {
                KernelPreparationError::ProviderFailure(format!("querying {entry}: {error}"))
            })
        };
        let threads = contract.block.iter().product::<u32>();
        let most = query(function.max_threads_per_block())?;
        if i64::from(threads) > most {
            return Err(KernelPreparationError::ResourceLimit(format!(
                "{entry} runs at most {most} threads a block, not {threads}"
            )));
        }
        let shared =
            query(function.shared_size_bytes())? + i64::from(contract.dynamic_shared_bytes);
        if shared > i64::from(limits.max_dynamic_shared_bytes) {
            return Err(KernelPreparationError::ResourceLimit(format!(
                "a block of {entry} takes {shared} bytes of shared memory"
            )));
        }
        let kernel = kernel_identity(
            &self.provider_name,
            &request.bundle,
            &request.blob,
            &contract,
            entry,
        );
        let advertisement =
            advertisement(kernel.clone(), self.device_binding(), &contract, &request);
        let prepared = PreparedKernel {
            kernel,
            contract,
            function,
        };
        let name = prepared.kernel.name.clone();
        let id = self.prepared.lock().unwrap().insert(&name, prepared)?;
        Ok(PreparedKernelHandle { id, advertisement })
    }

    fn release(&self, id: &PreparedKernelId) -> Result<(), KernelPreparationError> {
        // Held to the end so that no capture begins meanwhile.
        let captures = self.step_capture.lock().unwrap();
        let mut table = self.prepared.lock().unwrap();
        let name = table.releasable(id, captures.recording.is_some())?;
        self.synchronize().map_err(|error| {
            KernelPreparationError::ProviderFailure(format!("waiting for the stream: {error}"))
        })?;
        table.remove(&name);
        // The unload runs when the kernel drops, and the driver's answer to it
        // goes to the context's one error slot, where any later record would
        // replace it. Read it here, under the table lock that keeps a launch
        // from recording meanwhile, so that a failed unload is reported
        // instead of being left for whoever reads the slot next.
        self.kernels.take_deferred_error().map_err(|error| {
            KernelPreparationError::ProviderFailure(format!(
                "the driver recorded an error by the time the module was unloaded: {error:?}"
            ))
        })
    }
}
