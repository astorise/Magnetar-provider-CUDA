//! The first block of tests needs no Device. The second skips itself without
//! one, so a pass on a machine with no GPU says nothing about launches.

use magnetar_core::device::DeviceId;
use magnetar_core::operator::OperatorFamily;
use magnetar_core::{
    FallbackClass, LayoutDescriptor, ResourceAffinity, ShapeDescriptor, TensorDescriptor,
    TensorResourceDescriptor, TensorResourceId,
};
use magnetar_graph::memory::{MemoryManager, MemoryManagerConfig};
use magnetar_kernel::kernel::KernelInvocationId;
use magnetar_kernel::{
    KernelBlobDescriptor, KernelBlobRole, KernelManifestArtifact, KernelManifestV1,
    KernelSemanticBinding,
};
use magnetar_provider_api::{HostTensor, Provider, ProviderExecutionApi, StepCaptureRequest};

use super::*;
use crate::advertisements::cuda_kernel_advertisements;
use crate::cubin::tests::elf_fixture;
use crate::provider::{CUDA_PROVIDER_NAME, CudaProvider};

const SILU_MUL: &str = include_str!("silu_mul.cu");
const RMSNORM: &str = include_str!("rmsnorm.cu");

fn operator(name: &str) -> OperatorId {
    let family = match name {
        "rmsnorm" => OperatorFamily::Normalization,
        "matmul" => OperatorFamily::LinearAlgebra,
        _ => OperatorFamily::Activation,
    };
    OperatorId::magnetar(name, 1, family)
}

fn silu_mul_launch() -> LaunchDescriptor {
    LaunchDescriptor {
        entry: "silu_mul_f32".into(),
        parameters: vec![
            LaunchParameter::Input(0),
            LaunchParameter::Input(1),
            LaunchParameter::Output(0),
            LaunchParameter::ElementCount { input: 0 },
        ],
        block: [256, 1, 1],
        grid: [
            GridAxis::CeilDivElements {
                input: 0,
                divisor: 256,
            },
            GridAxis::Constant(1),
            GridAxis::Constant(1),
        ],
        dynamic_shared_bytes: 0,
    }
}

fn rmsnorm_launch() -> LaunchDescriptor {
    LaunchDescriptor {
        entry: "rmsnorm_f32".into(),
        parameters: vec![
            LaunchParameter::Input(0),
            LaunchParameter::Output(0),
            LaunchParameter::Dimension { input: 0, axis: 1 },
            LaunchParameter::Attribute {
                name: "epsilon".into(),
                kind: AttributeKind::F32,
            },
        ],
        // A power of two: `rmsnorm.cu`'s tree reduction halves the block down to one thread.
        block: [64, 1, 1],
        grid: [
            GridAxis::CeilDiv {
                input: 0,
                axis: 0,
                divisor: 1,
            },
            GridAxis::Constant(1),
            GridAxis::Constant(1),
        ],
        dynamic_shared_bytes: 256,
    }
}

/// The form that reads the weight, input 1.
fn weighted_rmsnorm_launch() -> LaunchDescriptor {
    let mut launch = rmsnorm_launch();
    launch.entry = "weighted_rmsnorm_f32".into();
    launch.parameters.insert(1, LaunchParameter::Input(1));
    launch
}

fn specialization(rows: u64, width: u64) -> KernelManifestSpecialization {
    KernelManifestSpecialization {
        exact_dimensions: BTreeMap::from([("rows".into(), rows), ("width".into(), width)]),
        dtype: Some("f32".into()),
        layout: Some("contiguous".into()),
        ..Default::default()
    }
}

fn request(
    bytes: &[u8],
    name: &str,
    launch: LaunchDescriptor,
    shape: [u64; 2],
    target: &KernelPreparationTarget,
) -> KernelPreparationRequest {
    let blob = KernelBlobDigest::of_bytes(bytes);
    let mut manifest = KernelManifestV1::new();
    manifest
        .artifacts
        .push(KernelManifestArtifact::new(KernelBlobDescriptor::new(
            KernelBlobRole::new(KernelBlobRole::COMPILED_KERNEL),
            target.format.clone(),
            blob.clone(),
            bytes.len() as u64,
        )));
    KernelPreparationRequest {
        bundle: KernelBundleIdentity::from_manifest(&manifest),
        blob,
        bytes: Arc::from(bytes),
        format: target.format.clone(),
        architecture: target.architecture.clone(),
        launch,
        semantic: KernelSemanticBinding::single(operator(name)),
        specialization: specialization(shape[0], shape[1]),
        device: target.device.clone(),
    }
}

fn host_target() -> KernelPreparationTarget {
    KernelPreparationTarget {
        device: DeviceBinding::new(DeviceId::new("cuda:0")),
        format: KernelArtifactFormat::new("nvidia", "cubin"),
        architecture: "sm_86".into(),
        limits: CudaLaunchLimits::default(),
    }
}

fn check(request: &KernelPreparationRequest) -> Result<Contract, KernelPreparationError> {
    check_request(
        request,
        &KernelPreparationCapability {
            targets: vec![host_target()],
        },
    )
    .map(|(contract, _)| contract)
}

fn silu_request(shape: [u64; 2]) -> KernelPreparationRequest {
    request(
        &elf_fixture(),
        "silu-mul",
        silu_mul_launch(),
        shape,
        &host_target(),
    )
}

fn rmsnorm_request(shape: [u64; 2]) -> KernelPreparationRequest {
    request(
        &elf_fixture(),
        "rmsnorm",
        rmsnorm_launch(),
        shape,
        &host_target(),
    )
}

fn weighted_rmsnorm_request(shape: [u64; 2]) -> KernelPreparationRequest {
    let mut request = rmsnorm_request(shape);
    request.launch = weighted_rmsnorm_launch();
    request.specialization.bound_inputs = [1].into();
    request
}

#[test]
fn a_checked_request_carries_the_shapes_and_grid_of_its_specialization() {
    let silu = check(&silu_request([3, 171])).unwrap();
    assert_eq!(silu.inputs, vec![vec![3, 171]; 2]);
    assert_eq!(silu.output, vec![3, 171]);
    // 513 elements in blocks of 256.
    assert_eq!(silu.grid, [3, 1, 1]);
    assert_eq!(check(&silu_request([2, 256])).unwrap().grid, [2, 1, 1]);
    let rmsnorm = check(&rmsnorm_request([5, 257])).unwrap();
    assert_eq!(rmsnorm.inputs, vec![vec![5, 257]]);
    assert_eq!(rmsnorm.grid, [5, 1, 1]);
    let weighted = check(&weighted_rmsnorm_request([5, 257])).unwrap();
    assert_eq!(weighted.inputs, vec![vec![5, 257], vec![257]]);
    assert_eq!(weighted.output, vec![5, 257]);
    assert_eq!(weighted.grid, [5, 1, 1]);
}

/// The weight is bound and read, or neither.
#[test]
fn preparation_refuses_a_bound_input_the_kernel_does_not_read_and_the_reverse() {
    let mut unread = weighted_rmsnorm_request([2, 8]);
    unread.launch = rmsnorm_launch();
    let mut unbound = weighted_rmsnorm_request([2, 8]);
    unbound.specialization.bound_inputs.clear();
    let mut required = weighted_rmsnorm_request([2, 8]);
    required.specialization.bound_inputs = [0].into();
    let mut absent = weighted_rmsnorm_request([2, 8]);
    absent.specialization.bound_inputs = [1, 2].into();
    let mut no_optional = silu_request([2, 8]);
    no_optional.specialization.bound_inputs = [2].into();
    for (name, request) in [
        ("unread", unread),
        ("unbound", unbound),
        ("required", required),
        ("absent", absent),
        ("no optional input", no_optional),
    ] {
        assert!(
            matches!(
                check(&request),
                Err(KernelPreparationError::InvalidLaunchDescriptor(
                    LaunchDescriptorError::SemanticBinding(_)
                ))
            ),
            "{name}"
        );
    }
}

#[test]
fn preparation_refuses_an_image_that_is_not_a_cuda_elf_and_other_bytes() {
    let target = host_target();
    let with = |bytes: &[u8]| {
        check(&request(
            bytes,
            "silu-mul",
            silu_mul_launch(),
            [1, 1],
            &target,
        ))
        .map(|_| ())
    };
    let ptx = b".version 8.0\n.target sm_86\n.address_size 64\n                                  ";
    assert!(matches!(
        with(ptx),
        Err(KernelPreparationError::ProviderFailure(_))
    ));
    assert!(matches!(
        with(&elf_fixture()[..100]),
        Err(KernelPreparationError::ProviderFailure(_))
    ));
    assert_eq!(with(b""), Err(KernelPreparationError::BlobMismatch));
    let mut changed = silu_request([1, 1]);
    changed.bytes = Arc::from(&elf_fixture()[..100]);
    assert_eq!(
        check(&changed).unwrap_err(),
        KernelPreparationError::BlobMismatch
    );
    let mut other = silu_request([1, 1]);
    other.architecture = "sm_90".into();
    assert_eq!(
        check(&other).unwrap_err(),
        KernelPreparationError::IncompatibleTarget
    );
}

#[test]
fn a_hand_built_descriptor_is_checked_again() {
    type Change = (&'static str, fn(&mut LaunchDescriptor));
    let silu: &[Change] = &[
        ("empty entry", |d| d.entry.clear()),
        ("NUL in entry", |d| d.entry = "a\0b".into()),
        ("digit first", |d| d.entry = "1a".into()),
        ("long entry", |d| d.entry = "a".repeat(257)),
        ("no parameter", |d| d.parameters.clear()),
        ("too many", |d| {
            d.parameters.resize(65, LaunchParameter::ConstantI32(0))
        }),
        ("input index", |d| {
            d.parameters[0] = LaunchParameter::Input(2)
        }),
        ("output index", |d| {
            d.parameters[2] = LaunchParameter::Output(1)
        }),
        ("no output", |d| d.parameters[2] = LaunchParameter::Input(0)),
        ("two outputs", |d| {
            d.parameters.push(LaunchParameter::Output(0))
        }),
        ("dimension input", |d| {
            d.parameters[3] = LaunchParameter::Dimension { input: 7, axis: 0 }
        }),
        ("dimension axis", |d| {
            d.parameters[3] = LaunchParameter::Dimension {
                input: 0,
                axis: usize::MAX,
            }
        }),
        ("element input", |d| {
            d.parameters[3] = LaunchParameter::ElementCount { input: 2 }
        }),
        ("unknown attribute", |d| {
            d.parameters.push(LaunchParameter::Attribute {
                name: "epsilon".into(),
                kind: AttributeKind::F32,
            })
        }),
        ("NaN constant", |d| {
            d.parameters.push(LaunchParameter::ConstantF32(f32::NAN))
        }),
        ("zero block", |d| d.block = [0, 1, 1]),
        ("block axis", |d| d.block = [1, 1, 65]),
        ("block threads", |d| d.block = [1024, 2, 1]),
        ("block overflow", |d| d.block = [u32::MAX, u32::MAX, 1]),
        ("zero grid", |d| d.grid[1] = GridAxis::Constant(0)),
        ("grid limit", |d| d.grid[1] = GridAxis::Constant(65536)),
        ("zero divisor", |d| {
            d.grid[0] = GridAxis::CeilDivElements {
                input: 0,
                divisor: 0,
            }
        }),
        ("grid input", |d| {
            d.grid[0] = GridAxis::CeilDivElements {
                input: 9,
                divisor: 1,
            }
        }),
        ("grid axis", |d| {
            d.grid[0] = GridAxis::CeilDiv {
                input: 0,
                axis: 2,
                divisor: 1,
            }
        }),
        ("shared memory", |d| d.dynamic_shared_bytes = 48 * 1024 + 1),
    ];
    let rmsnorm: &[Change] = &[
        ("optional weight", |d| {
            d.parameters.push(LaunchParameter::Input(1))
        }),
        ("epsilon not passed", |d| {
            d.parameters.pop();
        }),
        ("i32 attribute", |d| {
            d.parameters[3] = LaunchParameter::Attribute {
                name: "epsilon".into(),
                kind: AttributeKind::I32,
            }
        }),
        ("attribute type", |d| {
            d.parameters[3] = LaunchParameter::Attribute {
                name: "epsilon".into(),
                kind: AttributeKind::I64,
            }
        }),
        ("optional attribute", |d| {
            d.parameters.push(LaunchParameter::Attribute {
                name: "weight_offset".into(),
                kind: AttributeKind::F32,
            })
        }),
    ];
    for (name, changes) in [("silu-mul", silu), ("rmsnorm", rmsnorm)] {
        for (what, change) in changes {
            let mut request = match name {
                "rmsnorm" => rmsnorm_request([2, 8]),
                _ => silu_request([2, 8]),
            };
            change(&mut request.launch);
            assert!(
                matches!(
                    check(&request),
                    Err(KernelPreparationError::InvalidLaunchDescriptor(_))
                ),
                "{name}: {what}"
            );
        }
    }
    // An element count past i32, of a shape the specialization may declare.
    assert_eq!(
        check(&silu_request([1 << 16, 1 << 15])).unwrap_err(),
        invalid(LaunchDescriptorError::Specialization(
            "derived parameter exceeds i32"
        ))
    );
}

#[test]
fn a_descriptor_must_match_the_kernels_own_parameters() {
    let silu = silu_mul_launch().parameters;
    // Three pointers and an int, as `silu_mul_f32` declares them.
    let kernel = [(0, 8), (8, 8), (16, 8), (24, 4)];
    assert_eq!(check_signature(&silu, &kernel), Ok(()));
    // Two pointers, then two 4-byte values with no gap.
    let rmsnorm = rmsnorm_launch().parameters;
    let two = [(0, 8), (8, 8), (16, 4), (20, 4)];
    assert_eq!(check_signature(&rmsnorm, &two), Ok(()));
    for refused in [
        // The kernel reads one parameter fewer, one more, or none.
        &kernel[..3],
        &[(0, 8), (8, 8), (16, 8), (24, 4), (28, 4)],
        &[],
        // A wider count, a narrower pointer, a pointer elsewhere.
        &[(0, 8), (8, 8), (16, 8), (24, 8)],
        &[(0, 8), (8, 4), (16, 8), (24, 4)],
        &[(0, 8), (16, 8), (24, 8), (32, 4)],
    ] {
        assert!(
            matches!(
                check_signature(&silu, refused),
                Err(LaunchDescriptorError::SemanticBinding(_))
            ),
            "{refused:?}"
        );
    }
    // A 4-byte value before a pointer leaves a gap of 4 bytes.
    let padded = [LaunchParameter::ConstantI32(1), LaunchParameter::Output(0)];
    assert_eq!(check_signature(&padded, &[(0, 4), (8, 8)]), Ok(()));
    assert!(check_signature(&padded, &[(0, 4), (4, 8)]).is_err());
    let wide = [LaunchParameter::Attribute {
        name: "n".into(),
        kind: AttributeKind::I64,
    }];
    assert_eq!(check_signature(&wide, &[(0, 8)]), Ok(()));
}

#[test]
fn preparation_refuses_what_a_launch_could_not_check() {
    type Change = fn(&mut KernelPreparationRequest);
    let changes: &[Change] = &[
        |r| r.specialization.dtype = Some("bf16".into()),
        |r| r.specialization.dtype = None,
        |r| r.specialization.layout = Some("block".into()),
        |r| r.specialization.batch_range = Some((1, 2)),
        |r| r.specialization.alignment = Some(8),
        |r| {
            r.specialization.exact_dimensions.remove("rows");
        },
        |r| {
            r.specialization.exact_dimensions.insert("width".into(), 0);
        },
        |r| {
            r.specialization.exact_dimensions.insert("n".into(), 1);
        },
        |r| {
            r.specialization
                .exact_dimensions
                .insert("rows".into(), u64::MAX);
        },
        |r| r.semantic = KernelSemanticBinding::single(operator("matmul")),
        |r| r.semantic = KernelSemanticBinding::fused([operator("silu-mul"), operator("rmsnorm")]),
        |r| r.semantic.operators.clear(),
    ];
    for (index, change) in changes.iter().enumerate() {
        let mut request = silu_request([2, 8]);
        change(&mut request);
        assert!(
            matches!(
                check(&request),
                Err(KernelPreparationError::InvalidLaunchDescriptor(_))
            ),
            "change {index}"
        );
    }
}

#[test]
fn preparation_refuses_an_image_for_another_target_or_bytes_before_any_driver_call() {
    type Change = fn(&mut KernelPreparationRequest);
    let changes: &[Change] = &[
        |r| r.architecture = "sm_90".into(),
        |r| r.architecture.clear(),
        |r| r.format = KernelArtifactFormat::new("nvidia", "ptx"),
        |r| r.device = DeviceBinding::new(DeviceId::new("cuda:1")),
    ];
    for (index, change) in changes.iter().enumerate() {
        let mut request = silu_request([2, 8]);
        change(&mut request);
        assert!(
            matches!(
                check(&request),
                Err(KernelPreparationError::IncompatibleTarget)
            ),
            "change {index}"
        );
    }
    // The Device offers no target at all.
    assert!(matches!(
        check_request(
            &silu_request([2, 8]),
            &KernelPreparationCapability { targets: vec![] },
        ),
        Err(KernelPreparationError::IncompatibleTarget)
    ));
    // Bytes that no longer match the digest the request names.
    let mut request = silu_request([2, 8]);
    request.bytes = Arc::from(&b"changed"[..]);
    assert!(matches!(
        check(&request),
        Err(KernelPreparationError::BlobMismatch)
    ));
}

fn epsilon(value: f64) -> BTreeMap<String, OperatorAttributeValue> {
    BTreeMap::from([("epsilon".into(), OperatorAttributeValue::Float(value))])
}

#[test]
fn arguments_follow_the_descriptor_order() {
    let silu = check(&silu_request([3, 5])).unwrap();
    let shape: &[u64] = &[3, 5];
    assert_eq!(
        silu.arguments(&[shape, shape], &[shape], &BTreeMap::new())
            .unwrap(),
        [
            Argument::Input(0),
            Argument::Input(1),
            Argument::Output,
            Argument::I32(15)
        ]
    );
    let mut request = rmsnorm_request([3, 5]);
    request.launch.parameters.extend([
        LaunchParameter::ConstantI32(-7),
        LaunchParameter::ConstantF32(0.5),
        LaunchParameter::ElementCount { input: 0 },
    ]);
    let rmsnorm = check(&request).unwrap();
    assert_eq!(
        rmsnorm
            .arguments(&[shape], &[shape], &epsilon(0.25))
            .unwrap(),
        [
            Argument::Input(0),
            Argument::Output,
            Argument::I32(5),
            Argument::F32(0.25),
            Argument::I32(-7),
            Argument::F32(0.5),
            Argument::I32(15)
        ]
    );
}

#[test]
fn a_launch_is_refused_for_other_shapes_and_attributes() {
    let silu = check(&silu_request([3, 5])).unwrap();
    let shape: &[u64] = &[3, 5];
    let other: &[u64] = &[5, 3];
    let none = BTreeMap::new();
    for (inputs, outputs) in [
        (vec![shape, other], vec![shape]),
        (vec![other, other], vec![other]),
        (vec![shape], vec![shape]),
        (vec![shape, shape], vec![other]),
        (vec![shape, shape], vec![]),
        (vec![shape, shape], vec![shape, shape]),
    ] {
        assert!(matches!(
            silu.arguments(&inputs, &outputs, &none),
            Err(KernelError::KernelShapeUnsupported { .. })
        ));
    }
    let rmsnorm = check(&rmsnorm_request([3, 5])).unwrap();
    let launch = |attributes: &BTreeMap<String, OperatorAttributeValue>| {
        rmsnorm.arguments(&[shape], &[shape], attributes)
    };
    let with = |name: &str, value| {
        let mut attributes = epsilon(1e-6);
        attributes.insert(name.into(), value);
        launch(&attributes)
    };
    use OperatorAttributeValue::{Boolean, DType, Float, Integer};
    assert!(with("normalized_dimension", Integer(5)).is_ok());
    assert!(with("accumulation_dtype", DType(ComputeDType::Float32)).is_ok());
    assert!(with("with_scale", Boolean(false)).is_ok());
    assert!(with("weight_offset", Float(0.0)).is_ok());
    for (name, value) in [
        ("normalized_dimension", Integer(3)),
        ("accumulation_dtype", DType(ComputeDType::Float64)),
        ("with_scale", Boolean(true)),
        ("weight_offset", Float(1.0)),
        ("head_count", Integer(1)),
        ("epsilon", Integer(1)),
        ("epsilon", Float(1e300)),
    ] {
        assert!(
            matches!(
                with(name, value),
                Err(KernelError::KernelAttributeUnsupported { .. })
            ),
            "{name}"
        );
    }
    assert!(launch(&BTreeMap::new()).is_err(), "no epsilon");

    let weighted = check(&weighted_rmsnorm_request([3, 5])).unwrap();
    let weight: &[u64] = &[5];
    for inputs in [
        vec![shape],
        vec![weight, shape],
        vec![shape, shape],
        vec![shape, &[3]],
        vec![shape, weight, weight],
    ] {
        assert!(
            matches!(
                weighted.arguments(&inputs, &[shape], &epsilon(1e-6)),
                Err(KernelError::KernelShapeUnsupported { .. })
            ),
            "{inputs:?}"
        );
    }
    let with = |name: &str, value| {
        let mut attributes = epsilon(1e-6);
        attributes.insert(name.into(), value);
        weighted.arguments(&[shape, weight], &[shape], &attributes)
    };
    assert!(with("with_scale", Boolean(true)).is_ok());
    assert!(with("weight_offset", Float(0.0)).is_ok());
    for (name, value) in [
        ("with_scale", Boolean(false)),
        ("weight_offset", Float(1.0)),
        ("head_count", Integer(1)),
    ] {
        assert!(
            matches!(
                with(name, value),
                Err(KernelError::KernelAttributeUnsupported { .. })
            ),
            "{name}"
        );
    }
}

#[test]
fn an_identity_follows_bundle_and_entry_and_is_never_a_built_in_one() {
    let identity = |request: &KernelPreparationRequest, entry: &str| {
        kernel_identity(
            CUDA_PROVIDER_NAME,
            &request.bundle,
            &request.blob,
            &check(request).unwrap(),
            entry,
        )
    };
    let first = silu_request([1, 1]);
    let second = request(
        &{
            let mut image = elf_fixture();
            image.push(0);
            image
        },
        "silu-mul",
        silu_mul_launch(),
        [1, 1],
        &host_target(),
    );
    assert_eq!(identity(&first, "a"), identity(&first, "a"));
    assert_ne!(identity(&first, "a").name, identity(&first, "b").name);
    assert_ne!(identity(&first, "a").name, identity(&second, "a").name);
    let built_in = cuda_kernel_advertisements(&DeviceId::new("cuda:0"), CUDA_PROVIDER_NAME);
    assert!(!built_in.is_empty());
    for advertisement in built_in {
        assert!(!advertisement.id.name.starts_with(NAME_PREFIX));
        assert!(!advertisement.id.name.contains(':'));
    }

    let contract = check(&first).unwrap();
    let advertised = super::advertisement(
        identity(&first, "a"),
        host_target().device,
        &contract,
        &first,
    );
    let artifact = advertised.artifact.unwrap();
    assert_eq!(artifact.build_fingerprint, Some(first.bundle.key()));
    assert_eq!(
        artifact.compiled_artifact,
        CompiledKernelArtifactId::from_digest(signed_digest_string(&first.blob))
    );
    assert_eq!(
        advertised.shape.operands,
        Some(KernelOperandShapes {
            inputs: vec![vec![1, 1]; 2],
            outputs: vec![vec![1, 1]],
        })
    );
}

/// Selection asks a node with no weight for the feature, and must not send it
/// to a kernel that reads one.
#[test]
fn only_a_norm_without_its_weight_claims_to_serve_without_it() {
    for (request, claims) in [
        (rmsnorm_request([3, 5]), true),
        (weighted_rmsnorm_request([3, 5]), false),
        (silu_request([3, 5]), false),
    ] {
        let contract = check(&request).unwrap();
        let kernel = kernel_identity(
            CUDA_PROVIDER_NAME,
            &request.bundle,
            &request.blob,
            &contract,
            &request.launch.entry,
        );
        assert_eq!(
            kernel.features.contains(RMSNORM_WITHOUT_WEIGHT_FEATURE),
            claims,
            "{}",
            request.launch.entry
        );
    }
}

#[test]
fn a_referenced_or_unknown_kernel_is_not_released() {
    let mut table = PreparedTable::default();
    let id = table.insert("prepared:a", ()).unwrap();
    assert!(matches!(
        table.insert("prepared:a", ()),
        Err(KernelPreparationError::ProviderFailure(_))
    ));
    let in_use = Err(KernelPreparationError::InUse);
    // A capture being recorded, then one that kept a reference.
    assert_eq!(table.releasable(&id, true), in_use);
    let capture = vec![table.get("prepared:a").unwrap()];
    assert_eq!(table.releasable(&id, false), in_use);
    drop(capture);
    let name = table.releasable(&id, false).unwrap();
    table.remove(&name);
    assert!(table.get(&name).is_none());
    assert!(matches!(
        table.releasable(&id, false),
        Err(KernelPreparationError::ProviderFailure(_))
    ));
    // The name is free again, under a new id.
    assert_ne!(table.insert("prepared:a", ()).unwrap(), id);
}

#[test]
fn driver_refusals_map_to_preparation_errors() {
    use cudarc::driver::DriverError;
    let error = DriverError;
    assert_eq!(
        load_error(error(CUresult::CUDA_ERROR_NO_BINARY_FOR_GPU)),
        KernelPreparationError::IncompatibleTarget
    );
    assert!(matches!(
        load_error(error(CUresult::CUDA_ERROR_INVALID_IMAGE)),
        KernelPreparationError::ProviderFailure(_)
    ));
    assert_eq!(
        symbol_error("f", error(CUresult::CUDA_ERROR_NOT_FOUND)),
        KernelPreparationError::MissingSymbol("f".into())
    );
}

/// `source` as a CUBIN for `architecture`; `None` when NVRTC is not on this
/// machine.
fn compile_cubin(source: &str, architecture: &str) -> Option<Vec<u8>> {
    use cudarc::nvrtc::sys;
    use std::ffi::CString;
    let source = CString::new(source).unwrap();
    let option = CString::new(format!("--gpu-architecture={architecture}")).unwrap();
    let ok = |result: sys::nvrtcResult| assert_eq!(result, sys::nvrtcResult::NVRTC_SUCCESS);
    // cudarc panics when the library is absent.
    let mut program = std::panic::catch_unwind(|| {
        let mut program = std::ptr::null_mut();
        // SAFETY: a NUL-terminated source and no headers.
        ok(unsafe {
            sys::nvrtcCreateProgram(
                &mut program,
                source.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        });
        program as usize
    })
    .ok()? as sys::nvrtcProgram;
    let options = [option.as_ptr()];
    let mut size = 0;
    // SAFETY: `program` is live, `options` outlives the call, and the image
    // buffer has the size NVRTC reported.
    unsafe {
        ok(sys::nvrtcCompileProgram(program, 1, options.as_ptr()));
        ok(sys::nvrtcGetCUBINSize(program, &mut size));
        let mut image = vec![0u8; size];
        ok(sys::nvrtcGetCUBIN(program, image.as_mut_ptr().cast()));
        ok(sys::nvrtcDestroyProgram(&mut program));
        Some(image)
    }
}

#[test]
fn a_cubin_from_nvrtc_passes_the_image_check() {
    for source in [SILU_MUL, RMSNORM] {
        let Some(image) = compile_cubin(source, "sm_86") else {
            eprintln!("skipped: no NVRTC library");
            return;
        };
        assert_eq!(check_cubin_image(&image), Ok(()));
        // Cut anywhere in its second half, it no longer passes.
        for length in (image.len() / 2..image.len()).step_by(97) {
            assert!(check_cubin_image(&image[..length]).is_err(), "{length}");
        }
    }
}

// With a Device.

struct Bench {
    provider: CudaProvider,
    executor: Arc<CudaExecutor>,
    memory: MemoryManager,
    target: KernelPreparationTarget,
    next: u32,
}

fn bench() -> Option<Bench> {
    let provider = CudaProvider::new();
    provider.context()?;
    let executor = provider.executor().expect("a Device has an executor");
    let capability = provider
        .kernel_preparation_api()
        .expect("a Device can prepare")
        .capability();
    let [target] = capability.targets.as_slice() else {
        panic!("one target, got {:?}", capability.targets);
    };
    Some(Bench {
        target: target.clone(),
        provider,
        executor,
        memory: MemoryManager::new(MemoryManagerConfig::default()),
        next: 0,
    })
}

fn affinity() -> ResourceAffinity {
    ResourceAffinity::new(FallbackClass::Transparent)
}

fn resource(id: &TensorResourceId, shape: &[u64]) -> KernelResource {
    KernelResource::new(
        TensorResourceDescriptor::new(
            id.clone(),
            TensorDescriptor::new(
                ShapeDescriptor::new(shape),
                DTypeDescriptor::portable(ComputeDType::Float32),
                LayoutDescriptor::Contiguous,
            ),
            affinity(),
        ),
        KernelMemoryClass::Device,
    )
}

fn values(count: u64, seed: u64) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 37 + seed * 11) % 101) as f32 / 13.0 - 3.5)
        .collect()
}

/// The tolerance of the spec for the prepared kernels: `1e-4`, checked here as an absolute difference.
fn assert_close(actual: &HostTensor, expected: &HostTensor) {
    assert_eq!(actual.shape, expected.shape);
    for (index, (a, e)) in actual.data.iter().zip(&expected.data).enumerate() {
        assert!(
            (a - e).abs() <= 1e-4,
            "element {index}: cuda={a} reference-cpu={e}"
        );
    }
}

impl Bench {
    fn api(&self) -> &dyn ProviderKernelPreparationApi {
        self.provider.kernel_preparation_api().unwrap()
    }

    fn request(
        &self,
        name: &str,
        shape: [u64; 2],
        change: impl FnOnce(&mut LaunchDescriptor),
    ) -> KernelPreparationRequest {
        let (source, mut launch) = match name {
            "rmsnorm" => (RMSNORM, rmsnorm_launch()),
            _ => (SILU_MUL, silu_mul_launch()),
        };
        change(&mut launch);
        let image = compile_cubin(source, &self.target.architecture)
            .expect("a machine with a Device has NVRTC");
        request(&image, name, launch, shape, &self.target)
    }

    fn weighted_rmsnorm_request(&self, shape: [u64; 2]) -> KernelPreparationRequest {
        let mut request = self.request("rmsnorm", shape, |launch| {
            *launch = weighted_rmsnorm_launch();
        });
        request.specialization.bound_inputs = [1].into();
        request
    }

    fn write(&self, id: &TensorResourceId, shape: [u64; 2], data: Vec<f32>) {
        self.executor
            .write_tensor(id.clone(), HostTensor::new(shape, data).unwrap())
            .unwrap();
    }

    fn launch(
        &mut self,
        handle: &PreparedKernelHandle,
        inputs: &[TensorResourceId],
        output: &TensorResourceId,
        shape: [u64; 2],
        attributes: BTreeMap<String, OperatorAttributeValue>,
    ) -> KernelResult {
        let inputs: Vec<_> = inputs.iter().map(|id| resource(id, &shape)).collect();
        self.launch_on(handle, inputs, output, shape, attributes)
    }

    fn launch_on(
        &mut self,
        handle: &PreparedKernelHandle,
        inputs: Vec<KernelResource>,
        output: &TensorResourceId,
        shape: [u64; 2],
        attributes: BTreeMap<String, OperatorAttributeValue>,
    ) -> KernelResult {
        let advertisement = &handle.advertisement;
        let name = advertisement.id.operator.name().to_string();
        let spec = shared_initial_operator_catalog()
            .get(&operator(&name))
            .unwrap();
        self.next += 1;
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new(format!("prepared-{}", self.next)),
            advertisement.id.operator.clone(),
            advertisement.id.clone(),
            advertisement.id.provider.clone(),
            affinity(),
        )
        .with_output(resource(output, &shape))
        .with_attributes(attributes);
        invocation.inputs = inputs;
        let handle = self
            .executor
            .submit_kernel(advertisement, spec, &invocation, &mut self.memory)
            .unwrap();
        self.executor.complete_kernel(&handle).unwrap()
    }

    fn read(&self, id: &TensorResourceId) -> HostTensor {
        self.executor.read_tensor(id).unwrap()
    }
}

fn succeeded(result: &KernelResult) {
    assert_eq!(result.error, None);
}

fn silu_mul_reference(shape: [u64; 2], gate: &[f32], up: &[f32]) -> HostTensor {
    let tensor = |data: &[f32]| HostTensor::new(shape, data.to_vec()).unwrap();
    magnetar_provider_cpu::mul(&magnetar_provider_cpu::silu(&tensor(gate)), &tensor(up)).unwrap()
}

#[test]
fn prepared_kernels_match_the_reference_cpu_on_real_hardware() {
    let Some(mut bench) = bench() else {
        return;
    };
    let id = TensorResourceId::new;
    let (a, b, out) = (id("a"), id("b"), id("out"));
    let weight = id("weight");
    // Lengths below, at and past a block.
    for shape in [[1, 1], [3, 7], [1, 256], [2, 255], [5, 257], [4, 1000]] {
        let count = shape[0] * shape[1];
        let (gate, up) = (values(count, 1), values(count, 2));
        bench.write(&a, shape, gate.clone());
        bench.write(&b, shape, up.clone());

        let silu = bench
            .api()
            .prepare(bench.request("silu-mul", shape, |_| {}))
            .unwrap();
        let inputs = [a.clone(), b.clone()];
        succeeded(&bench.launch(&silu, &inputs, &out, shape, BTreeMap::new()));
        assert_close(&bench.read(&out), &silu_mul_reference(shape, &gate, &up));
        bench.api().release(&silu.id).unwrap();

        let rmsnorm = bench
            .api()
            .prepare(bench.request("rmsnorm", shape, |_| {}))
            .unwrap();
        succeeded(&bench.launch(&rmsnorm, &inputs[..1], &out, shape, epsilon(1e-5)));
        let rows = HostTensor::new(shape, gate).unwrap();
        let ones = HostTensor::new([shape[1]], vec![1.0; shape[1] as usize]).unwrap();
        let expected = magnetar_provider_cpu::rmsnorm(&rows, &ones, 1e-5).unwrap();
        assert_close(&bench.read(&out), &expected);

        // Both forms are prepared at once, and each serves its own nodes.
        let weighted = bench
            .api()
            .prepare(bench.weighted_rmsnorm_request(shape))
            .unwrap();
        let scales = HostTensor::new([shape[1]], values(shape[1], 3)).unwrap();
        // As the model's weights are uploaded.
        bench
            .executor
            .write_weight_tensor(weight.clone(), scales.clone())
            .unwrap();
        let nodes = vec![resource(&a, &shape), resource(&weight, &[shape[1]])];
        succeeded(&bench.launch_on(&weighted, nodes, &out, shape, epsilon(1e-5)));
        let expected = magnetar_provider_cpu::rmsnorm(&rows, &scales, 1e-5).unwrap();
        assert_close(&bench.read(&out), &expected);
        bench.api().release(&weighted.id).unwrap();
        bench.api().release(&rmsnorm.id).unwrap();
    }
}

#[test]
fn refused_preparations_leave_the_built_in_serving_on_real_hardware() {
    let Some(bench) = bench() else {
        return;
    };
    let built_in = bench.provider.kernel_advertisements();
    let refused = |request| bench.api().prepare(request).unwrap_err();
    assert_eq!(
        refused(bench.request("silu-mul", [2, 8], |d| d.entry = "absent".into())),
        KernelPreparationError::MissingSymbol("absent".into())
    );
    let mut wrong = bench.request("silu-mul", [2, 8], |_| {});
    wrong.architecture = "sm_10".into();
    assert_eq!(refused(wrong), KernelPreparationError::IncompatibleTarget);
    let mut tampered = bench.request("silu-mul", [2, 8], |_| {});
    let mut bytes = tampered.bytes.to_vec();
    bytes.push(0);
    tampered.bytes = bytes.into();
    assert_eq!(refused(tampered), KernelPreparationError::BlobMismatch);
    let block = bench.target.limits.max_threads_per_block + 1;
    assert!(matches!(
        refused(bench.request("silu-mul", [2, 8], |d| d.block = [block, 1, 1])),
        KernelPreparationError::InvalidLaunchDescriptor(LaunchDescriptorError::Limit(_))
    ));
    // The descriptor against the kernel's own parameters: a count it does not
    // pass, one the kernel does not take, a pointer it takes for an int.
    type Change = fn(&mut LaunchDescriptor);
    let changes: [Change; 3] = [
        |d| {
            d.parameters.pop();
        },
        |d| d.parameters.push(LaunchParameter::ConstantI32(0)),
        |d| d.parameters[1] = LaunchParameter::ConstantI32(0),
    ];
    for (index, change) in changes.into_iter().enumerate() {
        assert!(
            matches!(
                refused(bench.request("silu-mul", [2, 8], change)),
                KernelPreparationError::InvalidLaunchDescriptor(
                    LaunchDescriptorError::SemanticBinding(_)
                )
            ),
            "change {index}"
        );
    }
    // A descriptor within the Device's limits, whose kernel's own shared
    // memory (40 KiB) leaves too little for it.
    let source = r#"extern "C" __global__ void silu_mul_f32(
        const float* gate, const float* up, float* out, int n) {
        __shared__ float held[10240];
        held[threadIdx.x] = gate[0];
        __syncthreads();
        if (threadIdx.x < n) out[threadIdx.x] = held[n - 1 - threadIdx.x] * up[0];
    }"#;
    let image = compile_cubin(source, &bench.target.architecture).unwrap();
    let mut launch = silu_mul_launch();
    launch.dynamic_shared_bytes = 16 * 1024;
    assert!(matches!(
        refused(request(&image, "silu-mul", launch, [2, 8], &bench.target)),
        KernelPreparationError::ResourceLimit(_)
    ));
    // Nothing stayed registered: the same artifact prepares, once.
    let good = bench.request("silu-mul", [2, 8], |_| {});
    let handle = bench.api().prepare(good.clone()).unwrap();
    assert!(matches!(
        refused(good),
        KernelPreparationError::ProviderFailure(_)
    ));
    bench.api().release(&handle.id).unwrap();
    assert_eq!(bench.provider.kernel_advertisements(), built_in);
}

/// A compact weight has two bytes a value: a kernel that reads f32 would run
/// past its end.
#[test]
fn a_prepared_kernel_refuses_a_compact_weight_on_real_hardware() {
    let Some(mut bench) = bench() else {
        return;
    };
    let id = TensorResourceId::new;
    let (a, b, out) = (id("a"), id("b"), id("out"));
    let shape = [64, 1024];
    assert_eq!(64 * 1024, crate::kernels::COMPACT_WEIGHT_MIN_ELEMENTS);
    let silu = bench
        .api()
        .prepare(bench.request("silu-mul", shape, |_| {}))
        .unwrap();
    bench.write(&b, shape, vec![1.0; 64 * 1024]);
    // Exact in bfloat16, then in F16 alone.
    for (value, f16) in [(1.5, false), (1.0 + 1.0 / 1024.0, true)] {
        let weight = HostTensor::new(shape, vec![value; 64 * 1024]).unwrap();
        bench
            .executor
            .write_weight_tensor(a.clone(), weight)
            .unwrap();
        {
            let storage = bench.executor.storage.lock().unwrap();
            let buffer = storage.get(&a).unwrap();
            assert!(buffer.is_compact(), "{value}");
            assert_eq!(buffer.is_f16(), f16, "{value}");
        }
        let inputs = [a.clone(), b.clone()];
        let result = bench.launch(&silu, &inputs, &out, shape, BTreeMap::new());
        assert!(
            matches!(
                result.error,
                Some(KernelError::KernelDTypeUnsupported { .. })
            ),
            "{value}: {:?}",
            result.error
        );
        let storage = bench.executor.storage.lock().unwrap();
        assert!(storage[&a].is_compact(), "{value}: expanded by the refusal");
    }
}

#[test]
fn a_capture_keeps_its_prepared_kernel_and_replays_it_on_real_hardware() {
    let Some(mut bench) = bench() else {
        return;
    };
    let shape = [3, 171];
    let id = TensorResourceId::new;
    let (a, b, out) = (id("a"), id("b"), id("out"));
    let (gate, up) = (values(513, 1), values(513, 2));
    bench.write(&a, shape, gate);
    bench.write(&b, shape, up.clone());
    let handle = bench
        .api()
        .prepare(bench.request("silu-mul", shape, |_| {}))
        .unwrap();
    let inputs = [a.clone(), b.clone()];
    // The output exists before the capture, which may not allocate.
    succeeded(&bench.launch(&handle, &inputs, &out, shape, BTreeMap::new()));
    let request = StepCaptureRequest {
        advancing_attributes: Vec::new(),
    };
    bench.executor.begin_step_capture(&request).unwrap();
    assert_eq!(
        bench.api().release(&handle.id),
        Err(KernelPreparationError::InUse)
    );
    succeeded(&bench.launch(&handle, &inputs, &out, shape, BTreeMap::new()));
    let capture = bench.executor.end_step_capture().unwrap();
    assert_eq!(
        bench.api().release(&handle.id),
        Err(KernelPreparationError::InUse)
    );

    let second = values(513, 3);
    let tensor = HostTensor::new(shape, second.clone()).unwrap();
    bench
        .executor
        .replay_step(&capture, 0, vec![(a.clone(), tensor)])
        .unwrap();
    assert_close(&bench.read(&out), &silu_mul_reference(shape, &second, &up));

    bench.executor.release_step_capture(&capture);
    bench.api().release(&handle.id).unwrap();
    let after = bench.launch(&handle, &inputs, &out, shape, BTreeMap::new());
    assert!(matches!(
        after.error,
        Some(KernelError::KernelNotFound { .. })
    ));
}

#[test]
fn the_major_version_is_read_from_the_drivers_number() {
    for (version, major) in [
        (13_050, Some(13)),
        (12_000, Some(12)),
        (999, None),
        (-1, None),
    ] {
        assert_eq!(driver_major(version), major, "{version}");
    }
}

/// The architecture kernels are prepared for, and a driver, of its own Device only.
#[test]
fn a_device_reports_what_it_is_on_real_hardware() {
    let Some(bench) = bench() else {
        crate::tests::no_device_skip("a_device_reports_what_it_is_on_real_hardware");
        return;
    };
    let device = bench.executor.device_id();
    let identity = bench.provider.hardware_identity(device).expect("reported");
    println!("[hardware] {identity:?}");
    // Read from the driver again, not from the capability the Provider reports.
    let context = bench.provider.context().expect("a Device has a context");
    let major = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .expect("the compute capability major");
    let minor = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .expect("the compute capability minor");
    assert_eq!(
        identity.device,
        DeviceTarget::Accelerator {
            architecture: format!("sm_{major}{minor}"),
        }
    );
    let mut version = 0;
    // SAFETY: a place to write to. The call needs no context.
    let read = unsafe { sys::cuDriverGetVersion(&mut version) };
    assert_eq!(read, CUresult::CUDA_SUCCESS);
    assert!(identity.driver_major > 0, "a driver has a major version");
    assert_eq!(
        identity.driver_major,
        u32::try_from(version / 1000).expect("a major version"),
    );
    let other = DeviceId::new("cuda:not-a-device");
    assert_eq!(bench.provider.hardware_identity(&other), None);

    let multi = crate::multi::CudaMultiProvider::for_devices(&[0], "magnetar:provider/cuda-test");
    assert_eq!(multi.hardware_identity(device), Some(identity));
}

#[test]
fn a_module_is_unloaded_by_release_a_refusal_or_the_executor_on_real_hardware() {
    let Some(mut bench) = bench() else {
        return;
    };
    let context = bench.provider.context().unwrap();
    let shape = [3, 171];
    let id = TensorResourceId::new;
    let (a, b, out) = (id("a"), id("b"), id("out"));
    bench.write(&a, shape, values(513, 1));
    bench.write(&b, shape, values(513, 2));
    let inputs = [a, b];
    let module = |bench: &Bench| {
        let modules = bench.executor.prepared_modules.lock().unwrap();
        modules.last().expect("a module was loaded").clone()
    };

    let request = bench.request("silu-mul", shape, |_| {});
    let handle = bench.api().prepare(request.clone()).unwrap();
    let released = module(&bench);
    succeeded(&bench.launch(&handle, &inputs, &out, shape, BTreeMap::new()));
    let capture = StepCaptureRequest {
        advancing_attributes: Vec::new(),
    };
    bench.executor.begin_step_capture(&capture).unwrap();
    succeeded(&bench.launch(&handle, &inputs, &out, shape, BTreeMap::new()));
    let capture = bench.executor.end_step_capture().unwrap();
    // The capture holds the prepared kernel, so the refusal is InUse. The
    // module's strong count cannot tell the holders apart: its one reference
    // is the prepared kernel's, however many Arcs point at that kernel.
    assert_eq!(
        bench.api().release(&handle.id),
        Err(KernelPreparationError::InUse)
    );
    assert_eq!(released.strong_count(), 1, "one module, held by the kernel");
    bench.executor.release_step_capture(&capture);
    assert_eq!(released.strong_count(), 1, "still prepared");

    // Loaded a second time, then refused: only that copy goes.
    bench.api().prepare(request.clone()).unwrap_err();
    assert_eq!(module(&bench).strong_count(), 0, "a refusal unloads");
    assert_eq!(released.strong_count(), 1);
    bench.api().release(&handle.id).unwrap();
    assert_eq!(released.strong_count(), 0, "a release unloads");

    let handle = bench.api().prepare(request).unwrap();
    succeeded(&bench.launch(&handle, &inputs, &out, shape, BTreeMap::new()));
    let dropped = module(&bench);
    assert_eq!(dropped.strong_count(), 1);
    drop(bench);
    assert_eq!(dropped.strong_count(), 0, "dropping the executor unloads");
    // `release` reads the error slot right after its unload, under the table
    // lock, so a later record cannot replace it; the unload of a dropped
    // executor has no caller to tell, and this shows only that nothing was
    // recorded after the unloads.
    context.check_err().unwrap();
}

/// The generic checks a submission runs before the launch's own.
#[test]
fn an_advertisement_accepts_the_invocation_it_was_prepared_for() {
    let rows: &[u64] = &[3, 5];
    for (request, inputs, attributes) in [
        (silu_request([3, 5]), vec![rows, rows], BTreeMap::new()),
        (rmsnorm_request([3, 5]), vec![rows], epsilon(1e-6)),
        (
            weighted_rmsnorm_request([3, 5]),
            vec![rows, &[5]],
            epsilon(1e-6),
        ),
    ] {
        let operator = request.semantic.operators[0].clone();
        let contract = check(&request).unwrap();
        let kernel = kernel_identity(
            CUDA_PROVIDER_NAME,
            &request.bundle,
            &request.blob,
            &contract,
            &request.launch.entry,
        );
        let advertised =
            super::advertisement(kernel.clone(), request.device.clone(), &contract, &request);
        let spec = shared_initial_operator_catalog().get(&operator).unwrap();
        let mut invocation = KernelInvocation::new(
            KernelInvocationId::new("host"),
            operator,
            kernel.clone(),
            kernel.provider.clone(),
            affinity(),
        )
        .with_output(resource(&TensorResourceId::new("out"), &[3, 5]))
        .with_attributes(attributes);
        for (index, shape) in inputs.into_iter().enumerate() {
            let id = TensorResourceId::new(format!("in-{index}"));
            invocation = invocation.with_input(resource(&id, shape));
        }
        advertised.validate_invocation(spec, &invocation).unwrap();
        // Selection sees the one shape too.
        invocation.inputs[0] = resource(&TensorResourceId::new("in-0"), &[5, 3]);
        assert!(matches!(
            advertised.validate_invocation(spec, &invocation),
            Err(KernelError::KernelShapeUnsupported { .. })
        ));
    }
}
