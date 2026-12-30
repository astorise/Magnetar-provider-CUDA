//! CUDA Kernel advertisements for the `operator-scope` required-now tier
//! this baseline implements. Mirrors `providers/cpu`'s
//! `reference_cpu_kernel_advertisements()` pattern -- same portable Operator
//! identities (`matmul`, `embedding`, `rmsnorm`, `rope`, `attention`,
//! `softmax`, `silu`, `add`, `mul`, `residual-add`), so Runtime Kernel
//! Registry validation treats CUDA and Reference CPU kernels as
//! alternative implementations of the *same* Operator -- but only ever
//! advertising what [`crate::kernels::CudaKernels`] actually implements
//! (`cuda-provider`'s "CUDA Provider Kernel Advertisements" requirement:
//! gelu/activation/dtype-conversion/layout-conversion are not implemented
//! here and so are never advertised).

/// The `attention` Kernel feature advertised when it honours the `key_count`
/// attribute (`append-kv-history-in-place`).
pub const KEY_COUNT_FEATURE: &str = "key-count";

use magnetar_core::ComputeDType;
use magnetar_core::capability::CapabilityVersion;
use magnetar_core::device::DeviceId;
use magnetar_core::operator::{
    ATTENTION_BF16_KV_FEATURE, ATTENTION_Q4_0_KV_FEATURE, ATTENTION_Q8_0_KV_FEATURE,
    ATTENTION_TURBOQUANT_KV_FEATURE, KV_WRITE_BF16_FEATURE, KV_WRITE_Q4_0_FEATURE,
    KV_WRITE_Q8_0_FEATURE, KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE, KV_WRITE_TURBOQUANT_FEATURE,
};
use magnetar_core::{DeviceBinding, ProviderBinding};
use magnetar_core::{
    operator::ATTENTION_LATENT_KV_FEATURE, operator::ATTENTION_SCALE_FEATURE,
    operator::ATTENTION_TOKEN_SELECTION_FEATURE, operator::ATTENTION_VALUE_HEAD_DIMENSION_FEATURE,
    operator::ATTENTION_VALUE_HEAD_STRIDE_FEATURE, operator::CONCAT_HEADS_FEATURE,
    operator::EMBEDDING_SCALE_FEATURE, operator::GATED_DELTA_SIGMOID_GATE_FEATURE,
    operator::GATED_DELTA_TILED_VALUE_HEADS_FEATURE, operator::MOE_EXPERTS_ACTIVATION_FEATURE,
    operator::MOE_PER_EXPERT_SCALE_FEATURE, operator::NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE,
    operator::OperatorFamily, operator::OperatorId, operator::RMSNORM_PER_HEAD_FEATURE,
    operator::RMSNORM_WEIGHT_OFFSET_FEATURE, operator::RMSNORM_WITHOUT_WEIGHT_FEATURE,
    operator::ROPE_BANDED_FREQUENCY_SCALING_FEATURE, operator::ROPE_PARTIAL_ROTARY_FEATURE,
    operator::ROPE_YARN_FREQUENCY_SCALING_FEATURE, operator::SPLIT_PER_HEAD_FEATURE,
    operator::TensorLayoutKind, operator::TensorRole,
};
use magnetar_kernel::{
    kernel::KernelAdvertisement, kernel::KernelCancellationSupport, kernel::KernelId,
    kernel::KernelImplementationFamily, kernel::KernelMemoryClass,
    kernel::KernelOperatorVersionRange,
};

pub const CUDA_KERNEL_FAMILY: KernelImplementationFamily = KernelImplementationFamily::Cuda;
pub const CUDA_CONFORMANCE_PROFILE: &str = "cuda-conformance-v1";

fn cuda_kernel_id(operator: OperatorId, name: &str, provider_name: &str) -> KernelId {
    KernelId::new(
        ProviderBinding::new(provider_name),
        name,
        CapabilityVersion::new(1, 0, 0),
        operator,
        KernelOperatorVersionRange::exact(1),
        CUDA_KERNEL_FAMILY,
    )
    .with_conformance_profile(CUDA_CONFORMANCE_PROFILE)
}

fn baseline_advertisement(
    name: &str,
    family: OperatorFamily,
    device_id: &DeviceId,
    provider_name: &str,
) -> KernelAdvertisement {
    let operator = OperatorId::magnetar(name, 1, family);
    let id = cuda_kernel_id(operator, name, provider_name);
    let mut advertisement = KernelAdvertisement::new(id)
        .with_dtypes(TensorRole::Input, [ComputeDType::Float32])
        .with_dtypes(TensorRole::Output, [ComputeDType::Float32])
        .with_layouts([TensorLayoutKind::Contiguous])
        .with_memory_classes([KernelMemoryClass::Device])
        .with_devices([DeviceBinding::new(device_id.clone())]);
    // This baseline executes synchronously per call (no Execution Stream
    // extension yet -- design.md's "no async streams yet" decision) and
    // cannot cooperatively cancel mid-kernel.
    advertisement.cancellation = KernelCancellationSupport::TimeoutOnly;
    if matches!(name, "matmul" | "rope" | "attention" | "softmax") {
        advertisement.shape.rank = Some(2);
    }
    advertisement
}

/// An alternative implementation of the same `add`/`mul` Operator as
/// [`baseline_advertisement`], advertising `Float16`/`BrainFloat16` instead
/// of `Float32` -- a distinct `KernelId.name` (`"add-half"`/`"mul-half"`)
/// under the identical `OperatorId`, exactly the same "same Operator,
/// multiple candidate Kernels" shape this Provider and Reference CPU
/// already form for every other Operator (`enable-native-cuda-half-
/// precision-elementwise-compute`'s Phase 3: making
/// [`crate::kernels::CudaKernels::add_half`]/`mul_half` -- real and
/// hardware-verified since Phase 2, but previously reachable only by
/// calling those methods directly -- selectable through the Runtime's
/// actual Kernel Registry/dispatch contract for the first time).
/// [`baseline_advertisement`] declaring `features`: the optional operator
/// forms its Kernel honours (`required_kernel_features`).
fn advertisement_with_features(
    name: &str,
    family: OperatorFamily,
    device_id: &DeviceId,
    provider_name: &str,
    features: &[&str],
) -> KernelAdvertisement {
    let mut advertisement = baseline_advertisement(name, family, device_id, provider_name);
    advertisement
        .id
        .features
        .extend(features.iter().map(|feature| feature.to_string()));
    advertisement
}

fn half_precision_advertisement(
    base_name: &str,
    family: OperatorFamily,
    device_id: &DeviceId,
    provider_name: &str,
) -> KernelAdvertisement {
    let operator = OperatorId::magnetar(base_name, 1, family);
    let name = format!("{base_name}-half");
    let id = cuda_kernel_id(operator, &name, provider_name);
    let mut advertisement = KernelAdvertisement::new(id)
        .with_dtypes(
            TensorRole::Input,
            [ComputeDType::Float16, ComputeDType::BrainFloat16],
        )
        .with_dtypes(
            TensorRole::Output,
            [ComputeDType::Float16, ComputeDType::BrainFloat16],
        )
        .with_layouts([TensorLayoutKind::Contiguous])
        .with_memory_classes([KernelMemoryClass::Device])
        .with_devices([DeviceBinding::new(device_id.clone())]);
    advertisement.cancellation = KernelCancellationSupport::TimeoutOnly;
    advertisement
}

/// The CUDA Provider's implemented kernel set for one discovered Device.
///
/// `provider_name` is a real parameter (see `device::cuda_device_descriptor`'s
/// own doc comment): a second `CudaProvider` bound to a different real GPU
/// ordinal advertises its Kernels under its own distinct Provider name, not
/// the default `provider::CUDA_PROVIDER_NAME`.
pub fn cuda_kernel_advertisements(
    device_id: &DeviceId,
    provider_name: &str,
) -> Vec<KernelAdvertisement> {
    vec![
        baseline_advertisement(
            "matmul",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "matmul-bias",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "matmul-residual",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "silu-mul",
            OperatorFamily::Activation,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "gated-matmul",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        // `cache-latent-attention-history`: f32 weights.
        baseline_advertisement(
            "batched-matmul",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        // Honours `activation` and the sixth input, `per_expert_scale`.
        advertisement_with_features(
            "moe-experts",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
            &[MOE_EXPERTS_ACTIVATION_FEATURE, MOE_PER_EXPERT_SCALE_FEATURE],
        ),
        baseline_advertisement(
            "row-scale",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "activation",
            OperatorFamily::Activation,
            device_id,
            provider_name,
        ),
        // Honours `scale`.
        advertisement_with_features(
            "embedding",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
            &[EMBEDDING_SCALE_FEATURE],
        ),
        // Honours per-head normalization, a missing weight and a weight
        // offset (Qwen3.5's zero-centered norms).
        advertisement_with_features(
            "rmsnorm",
            OperatorFamily::Normalization,
            device_id,
            provider_name,
            &[
                RMSNORM_PER_HEAD_FEATURE,
                RMSNORM_WITHOUT_WEIGHT_FEATURE,
                RMSNORM_WEIGHT_OFFSET_FEATURE,
            ],
        ),
        // Halves each head's block (`head_count`): Qwen3.5's query and gate.
        advertisement_with_features(
            "split",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
            &[SPLIT_PER_HEAD_FEATURE],
        ),
        // Qwen3.5's linear attention, with its two recurrent states as
        // explicit inputs and outputs (`support-qwen38-flash-next`).
        // Honours `output_gate_type` (Qwen4-Exp's sigmoid gate) and
        // `value_head_order` (the llama.cpp export's tiled value heads).
        advertisement_with_features(
            "gated-delta-mixer",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
            &[
                GATED_DELTA_SIGMOID_GATE_FEATURE,
                GATED_DELTA_TILED_VALUE_HEADS_FEATURE,
            ],
        ),
        // Honours the banded and YaRN frequency-scaling attributes and
        // partial rotation.
        advertisement_with_features(
            "rope",
            OperatorFamily::PositionEncoding,
            device_id,
            provider_name,
            &[
                ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
                ROPE_PARTIAL_ROTARY_FEATURE,
                ROPE_YARN_FREQUENCY_SCALING_FEATURE,
            ],
        ),
        // The decode step of several sessions in one pass
        // (`decode-sessions-in-one-pass`): `rope-by-row` takes the forms
        // `rope` does.
        advertisement_with_features(
            "rope-by-row",
            OperatorFamily::PositionEncoding,
            device_id,
            provider_name,
            &[
                ROPE_BANDED_FREQUENCY_SCALING_FEATURE,
                ROPE_PARTIAL_ROTARY_FEATURE,
                ROPE_YARN_FREQUENCY_SCALING_FEATURE,
            ],
        ),
        baseline_advertisement(
            "attention-by-row",
            OperatorFamily::Attention,
            device_id,
            provider_name,
        ),
        // Honours `key_count` (`append-kv-history-in-place`), `scale`,
        // `value_head_dimension` and `value_head_stride`
        // (`cache-latent-attention-history`) and `latent_kv_width`
        // (`chunk-latent-prefills`).
        advertisement_with_features(
            "attention",
            OperatorFamily::Attention,
            device_id,
            provider_name,
            &[
                KEY_COUNT_FEATURE,
                ATTENTION_SCALE_FEATURE,
                ATTENTION_VALUE_HEAD_DIMENSION_FEATURE,
                ATTENTION_VALUE_HEAD_STRIDE_FEATURE,
                ATTENTION_LATENT_KV_FEATURE,
                ATTENTION_TURBOQUANT_KV_FEATURE,
                // bfloat16, `q8_0` and `q4_0` K and V stores
                // (`quantize-kv-history`).
                ATTENTION_BF16_KV_FEATURE,
                ATTENTION_Q8_0_KV_FEATURE,
                ATTENTION_Q4_0_KV_FEATURE,
                // The keys each query reads (`token_selection`).
                ATTENTION_TOKEN_SELECTION_FEATURE,
            ],
        ),
        // Qwen4-Exp's blocks (`support-qwen38-flash-next`): the four-stream
        // gated residual, the QSA selection and the n-gram embedding and
        // PLE, through the shared semantics on the host
        // (`CudaExecutor::run_hyper_stream_on_host`).
        baseline_advertisement(
            "gated-residual",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "gated-residual-final",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "gated-residual-inject",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "repeat-features",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "qsa-select",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
        ),
        // Honours `gathered_rows` (the n-gram table is read by row).
        advertisement_with_features(
            "ngram-embedding",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
            &[NGRAM_EMBEDDING_GATHERED_ROWS_FEATURE],
        ),
        baseline_advertisement(
            "ngram-ple",
            OperatorFamily::LinearAlgebra,
            device_id,
            provider_name,
        ),
        baseline_advertisement(
            "softmax",
            OperatorFamily::Activation,
            device_id,
            provider_name,
        ),
        baseline_advertisement("silu", OperatorFamily::Activation, device_id, provider_name),
        // The tanh approximation.
        baseline_advertisement("gelu", OperatorFamily::Activation, device_id, provider_name),
        baseline_advertisement("add", OperatorFamily::Tensor, device_id, provider_name),
        baseline_advertisement("mul", OperatorFamily::Tensor, device_id, provider_name),
        // Joins rows, or heads (`axis = "heads"`).
        advertisement_with_features(
            "concat",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
            &[CONCAT_HEADS_FEATURE],
        ),
        // Creates and writes TurboQuant stores (`turboquant-kv-history`),
        // with an exact head (`keep-turboquant-kv-head-exact`), and
        // bfloat16, `q8_0` and `q4_0` ones (`quantize-kv-history`).
        advertisement_with_features(
            "kv-write",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
            &[
                KV_WRITE_TURBOQUANT_FEATURE,
                KV_WRITE_TURBOQUANT_EXACT_HEAD_FEATURE,
                KV_WRITE_BF16_FEATURE,
                KV_WRITE_Q8_0_FEATURE,
                KV_WRITE_Q4_0_FEATURE,
            ],
        ),
        baseline_advertisement(
            "residual-add",
            OperatorFamily::Tensor,
            device_id,
            provider_name,
        ),
        half_precision_advertisement("add", OperatorFamily::Tensor, device_id, provider_name),
        half_precision_advertisement("mul", OperatorFamily::Tensor, device_id, provider_name),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnetar_core::operator::{OperatorAttributeValue, required_kernel_features};
    use std::collections::BTreeMap;

    /// The Runtime shares a decode step only with Kernels that declare what
    /// its attributes ask.
    #[test]
    fn the_by_row_kernels_declare_the_forms_of_rope_and_attention_they_take() {
        let advertisements =
            cuda_kernel_advertisements(&DeviceId::new("cuda:0"), "magnetar:provider/cuda");
        let features = |name: &str| {
            let advertisement = advertisements
                .iter()
                .find(|advertisement| advertisement.id.name == name)
                .unwrap_or_else(|| panic!("missing advertisement: {name}"));
            advertisement.id.features.clone()
        };
        let text = |value: &str| OperatorAttributeValue::String(value.to_string());
        for scaling in ["banded", "yarn"] {
            let attributes = BTreeMap::from([
                ("frequency_scaling".to_string(), text(scaling)),
                (
                    "partial_rotary_factor".to_string(),
                    OperatorAttributeValue::Float(0.5),
                ),
            ]);
            for feature in required_kernel_features("rope-by-row", &attributes, 2) {
                assert!(features("rope-by-row").iter().any(|have| have == feature));
            }
        }
        assert!(required_kernel_features("attention-by-row", &BTreeMap::new(), 6).is_empty());
        assert!(features("attention-by-row").is_empty());
    }
}
