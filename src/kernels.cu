// CUDA Provider baseline kernels: correctness-first, unfused, f32-only,
// contiguous-only ports of providers/cpu's reference numeric kernels
// (matmul, embedding_lookup, rmsnorm, rope, attention, softmax_rows, silu,
// add, mul). One thread per output row/element/query throughout -- no block
// tiling, no shared memory, no fusion. See design.md's "NVRTC-compiled
// kernels are unfused, non-tuned CUDA C++" risk entry: this baseline
// optimizes for matching providers/cpu's semantics, not for speed.
//
// `extern "C"` on every kernel keeps its symbol name unmangled so the Rust
// side can load it by the plain name via CudaModule::load_function.
//
// NVRTC's minimal preprocessor environment does not predefine the
// `INFINITY` macro (unlike nvcc with a full host toolchain), even though it
// does accept `isfinite`/`fmaxf`/etc. as device builtins. `neg_inf()`
// reconstructs real IEEE-754 negative infinity from its bit pattern via the
// `__int_as_float` intrinsic -- needed for genuine equality with `isfinite`,
// not just a very-negative sentinel: a fully-masked row's real `-inf`
// entries must still reduce to a non-finite max for the "no finite entry"
// check below to match providers/cpu::softmax_rows exactly.
__device__ __forceinline__ float neg_inf() {
    return __int_as_float(0xff800000);
}

// A compact weight's value (`execute-native-half-precision`): bfloat16
// bits are the high half of the f32 they encode, so this is exact.
__device__ __forceinline__ float bf16_bits_to_float(unsigned short bits) {
    return __int_as_float((int)(((unsigned int)bits) << 16));
}

// Rows of a KV history (`quantize-kv-history`), as an attention Kernel reads
// them: `const float*` for an f32 store, `Bf16Rows` for a bfloat16 one. Both
// index and offset alike, and give each value as the f32 it encodes.
struct Bf16Rows {
    const unsigned short* bits;
    __device__ __forceinline__ float operator[](unsigned long long i) const {
        return bf16_bits_to_float(bits[i]);
    }
    __device__ __forceinline__ Bf16Rows operator+(unsigned long long n) const {
        return Bf16Rows{bits + n};
    }
};

// A binary16's value, converted by the hardware (exact, one instruction).
__device__ __forceinline__ float half_value(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

// A compact weight's F16 bits, a type of their own so that `matmul_weight`
// tells them from bfloat16 ones. The `..._f16_kernel` entry points take the
// same arguments as their bfloat16 twins, with these bits behind `b16`.
struct HalfWeight {
    unsigned short bits;
};

// A weight's value, whatever it is stored as.
__device__ __forceinline__ float matmul_weight(const float* b, unsigned long long i) {
    return b[i];
}
__device__ __forceinline__ float matmul_weight(const unsigned short* b16, unsigned long long i) {
    return bf16_bits_to_float(b16[i]);
}
__device__ __forceinline__ float matmul_weight(const HalfWeight* b16, unsigned long long i) {
    return half_value(b16[i].bits);
}

// A `q8_0` KV store as a Kernel argument (`quantize-kv-history`): the signed
// 8-bit codes of its values, and the binary16 scale of every 32 of them. A
// value is `scale * code`, as in the shared codec.
struct Q8Store {
    const signed char* codes;
    const unsigned short* scales;
};
// Its rows. Heads are whole blocks, so every offset is a multiple of 32.
struct Q8Rows {
    Q8Store at;
    __device__ __forceinline__ float operator[](unsigned long long i) const {
        return half_value(at.scales[i >> 5]) * (float)at.codes[i];
    }
    // `n` must be a multiple of 32 (a whole block): the scales advance by
    // `n >> 5`, so any other offset reads the wrong block's scale without an
    // error. Store creation refuses widths that are not whole blocks
    // (`q8_zeros`), and `attention_valued` reads a `q8_0` store in place only
    // when its heads are whole blocks, expanding it to f32 otherwise.
    __device__ __forceinline__ Q8Rows operator+(unsigned long long n) const {
        return Q8Rows{{at.codes + n, at.scales + (n >> 5)}};
    }
};

// A `q4_0` KV store as a Kernel argument (`quantize-kv-history`): sixteen
// bytes of 4-bit codes every 32 values, value `j` in the low half of byte `j`
// and value `j + 16` in its high half, and their binary16 scale. A value is
// `scale * (code - 8)`, as in the shared codec.
struct Q4Store {
    const unsigned char* codes;
    const unsigned short* scales;
};
// Its rows. Heads are whole blocks, so every offset is a multiple of 32.
struct Q4Rows {
    Q4Store at;
    __device__ __forceinline__ float operator[](unsigned long long i) const {
        unsigned int byte = at.codes[(i >> 5) * 16 + (i & 15)];
        int code = (int)((i & 16) ? byte >> 4 : byte & 15u);
        return half_value(at.scales[i >> 5]) * (float)(code - 8);
    }
    __device__ __forceinline__ Q4Rows operator+(unsigned long long n) const {
        return Q4Rows{{at.codes + n / 2, at.scales + (n >> 5)}};
    }
};

extern "C" __global__ void add_kernel(const float* a, const float* b, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}

// a[i] += b[i]: a tensor-parallel reduction's in-place sum, which
// allocates nothing and so can be captured.
extern "C" __global__ void accumulate_kernel(float* a, const float* b, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

// dst[i] = src[i], `src` possibly another GPU's memory (peer access
// enabled): a copy between GPUs that a step capture records as a Kernel.
extern "C" __global__ void copy_kernel(float* dst, const float* src, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void mul_kernel(const float* a, const float* b, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * b[i];
    }
}

// `silu_kernel` followed by `mul_kernel`, in one pass: the Runtime's fused
// `silu-mul` (SwiGLU). Same expression, same order, so bit-identical.
extern "C" __global__ void silu_mul_kernel(const float* gate, const float* up, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = gate[i];
        float activated = v * (1.0f / (1.0f + expf(-v)));
        out[i] = activated * up[i];
    }
}

extern "C" __global__ void silu_kernel(const float* x, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = v * (1.0f / (1.0f + expf(-v)));
    }
}

// The tanh approximation of GELU, in the Reference CPU's order of
// operations (`gelu`, `operator_semantics::gelu_tanh`).
__device__ __forceinline__ float gelu_tanh(float x) {
    const float sqrt_2_over_pi = 0.7978846f;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

extern "C" __global__ void gelu_tanh_kernel(const float* x, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = gelu_tanh(x[i]);
    }
}

// `activation` with `kind = "scale"` (and a scaled `embedding`): x * factor.
extern "C" __global__ void scale_kernel(const float* x, float* out, float factor, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * factor;
    }
}

// `activation` with `kind = "softcap"`: cap * tanh(x / cap).
extern "C" __global__ void softcap_kernel(const float* x, float* out, float cap, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = cap * tanhf(x[i] / cap);
    }
}

// `mul` by a `[1]` operand, read on the Device: out[i] = a[i] * b[0].
extern "C" __global__ void mul_scalar_kernel(const float* a, const float* b, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] * b[0];
    }
}

// One thread per output row. `ids` are validated device-side (in-range,
// non-negative integers) rather than pre-checked on the host: `table` and
// `ids` may both already be device-resident outputs of a prior Kernel
// (`enable-device-resident-kernel-chaining`'s explicit-data-movement
// decision), so no host-visible copy of `ids` is assumed to exist here.
// An out-of-range or non-integer id sets `invalid_id_flag` and the row is
// left unwritten, matching `softmax_rows_kernel`'s device-computed-flag
// pattern below for a data-dependent failure the host must still observe.
template <typename Half>
__device__ __forceinline__ void embedding_lookup_body(
    const float* table,
    const float* ids,
    float* out,
    unsigned long long dim,
    unsigned long long num_ids,
    unsigned long long vocab,
    int* invalid_id_flag,
    // The table's bfloat16 bits when it is compact; `table` is then unused.
    const Half* table16,
    // A packed Q8_0 table (`execute-direct-quantized-weights`), stored
    // untransposed: its quants and per-32-value scales; `table` is then
    // unused.
    const signed char* table_q8,
    const float* table_q8_scales
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_ids) {
        return;
    }
    float raw_id = ids[row];
    if (raw_id < 0.0f || raw_id != floorf(raw_id)) {
        atomicExch(invalid_id_flag, 1);
        return;
    }
    unsigned long long id = (unsigned long long)raw_id;
    if (id >= vocab) {
        atomicExch(invalid_id_flag, 1);
        return;
    }
    float* dst = out + row * dim;
    if (table_q8) {
        unsigned long long base = id * dim;
        for (unsigned long long i = 0; i < dim; i++) {
            dst[i] = (float)table_q8[base + i] * table_q8_scales[(base + i) >> 5];
        }
        return;
    }
    if (table16) {
        const Half* src16 = table16 + id * dim;
        for (unsigned long long i = 0; i < dim; i++) {
            dst[i] = matmul_weight(src16, i);
        }
        return;
    }
    const float* src = table + id * dim;
    for (unsigned long long i = 0; i < dim; i++) {
        dst[i] = src[i];
    }
}

#define EMBEDDING_LOOKUP_ENTRY(NAME, WEIGHT) \
extern "C" __global__ void NAME( \
    const float* table, \
    const float* ids, \
    float* out, \
    unsigned long long dim, \
    unsigned long long num_ids, \
    unsigned long long vocab, \
    int* invalid_id_flag, \
    const unsigned short* table16, \
    const signed char* table_q8, \
    const float* table_q8_scales \
) { \
    embedding_lookup_body( \
        table, ids, out, dim, num_ids, vocab, invalid_id_flag, \
        reinterpret_cast<const WEIGHT*>(table16), table_q8, table_q8_scales); \
}
EMBEDDING_LOOKUP_ENTRY(embedding_lookup_kernel, unsigned short)
EMBEDDING_LOOKUP_ENTRY(embedding_lookup_f16_kernel, HalfWeight)

// Packed Q8_0 weights (`execute-direct-quantized-weights`): signed 8-bit
// quants in stored row-major order, one f32 scale per 32 consecutive
// quants (a row is a whole number of blocks).

// The stored element a dequantization thread reads. Without `row_ids`,
// thread `idx` reads stored element `idx`. With them (an embedding lookup
// of a table stored untransposed), thread `idx` reads column
// `idx % stored_cols` of the stored row id `idx / stored_cols` names, so
// only the looked-up rows are dequantized; an id that is negative, not an
// integer or not below `stored_rows` sets `invalid_id_flag` and its output
// row is left unwritten (as `embedding_lookup_kernel`).
__device__ __forceinline__ bool packed_element(
    unsigned long long idx,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag,
    unsigned long long* r,
    unsigned long long* c
) {
    if (!row_ids) {
        if (idx >= stored_rows * stored_cols) {
            return false;
        }
        *r = idx / stored_cols;
        *c = idx % stored_cols;
        return true;
    }
    if (idx >= id_count * stored_cols) {
        return false;
    }
    float raw_id = row_ids[idx / stored_cols];
    if (raw_id < 0.0f || raw_id != floorf(raw_id)
        || (unsigned long long)raw_id >= stored_rows) {
        atomicExch(invalid_id_flag, 1);
        return false;
    }
    *r = (unsigned long long)raw_id;
    *c = idx % stored_cols;
    return true;
}

// One thread per stored value: the logical matrix as f32, the stored one
// or (`transposed`) its transpose.
extern "C" __global__ void q8_dequantize_kernel(
    const signed char* quants,
    const float* scales,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    unsigned long long stored = r * stored_cols + c;
    float value = (float)quants[stored] * scales[stored >> 5];
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// Small unsigned integers as f32, exactly, without the integer-to-float
// conversion: compute capability 8.6 converts 16 values per clock and SM,
// against 64 bitwise operations and 128 float adds (CUDA C++ Programming
// Guide, "Throughput of Native Arithmetic Instructions"). The field of
// `word` at bit P is ORed where it stands into the mantissa of 2^(23 - P),
// whose lowest bit at that position weighs 1: the float is 2^(23 - P) plus
// the field, and one subtraction leaves the field. The field must end below
// bit 23.
template <int P>
__device__ __forceinline__ float field_base(unsigned int zero) {
    return __int_as_float((int)(((unsigned int)(150 - P) << 23) | (zero << P)));
}

template <int P, unsigned int MASK>
__device__ __forceinline__ float field_plus_base(unsigned int word) {
    return __int_as_float((int)(((unsigned int)(150 - P) << 23) | (word & (MASK << P))));
}

template <int P, unsigned int MASK>
__device__ __forceinline__ float field_f32(unsigned int word) {
    return field_plus_base<P, MASK>(word) - field_base<P>(0);
}

// The four bytes of `word`, of which only the bits in MASK (at most 0x7F)
// are read, as f32.
template <unsigned int MASK>
__device__ __forceinline__ float4 low_bits_f32(unsigned int word) {
    return make_float4(
        field_f32<0, MASK>(word),
        field_f32<8, MASK>(word),
        field_f32<16, MASK>(word),
        field_f32<12, MASK>(word >> 12)
    );
}

// The four signed bytes of `word` as f32.
__device__ __forceinline__ float4 signed_bytes_f32(unsigned int word) {
    unsigned int biased = word ^ 0x80808080u;
    unsigned int upper = biased >> 16;
    return make_float4(
        field_plus_base<0, 0xFFu>(biased) - field_base<0>(128u),
        field_plus_base<8, 0xFFu>(biased) - field_base<8>(128u),
        field_plus_base<0, 0xFFu>(upper) - field_base<0>(128u),
        field_plus_base<8, 0xFFu>(upper) - field_base<8>(128u)
    );
}

// The dot product of 16 consecutive quants (`q`, one 16-byte load: half a
// `Q8_0` block, so one scale applies) with 16 consecutive floats of `x`
// (16-byte aligned), summed in f32 in index order. Every decode-step
// `Q8_0` Kernel reads its weights through it: 16 bytes per lane per step
// keeps four times more weight bytes in flight than 4-byte loads, which
// left the RTX 3060 at about half its bandwidth.
__device__ __forceinline__ float q8_dot16(int4 q, const float* x) {
    const unsigned int* w = reinterpret_cast<const unsigned int*>(&q);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float4 v = *reinterpret_cast<const float4*>(x + 4 * i);
        float4 b = signed_bytes_f32(w[i]);
        s += v.x * b.x + v.y * b.y + v.z * b.z + v.w * b.w;
    }
    return s;
}

// Quants per lane per step of the decode-step `Q8_0` Kernels, and per warp.
#define Q8_LANE_QUANTS 16
#define Q8_WARP_QUANTS 512

// Rows of `a` one block of `q8_matmul_rows_kernel` serves.
#define Q8_MATMUL_ROWS 8
// Output columns (one warp each) per block of `q8_matmul_rows_kernel`.
#define Q8_MATMUL_WARPS 4

// Stores one output of a packed row matmul from its complete `sum`, by
// `addend_mode`: 0, the sum; 1, plus the bias row `addend`; 2, plus the
// `[m, n]` `addend`; 3, `silu(gate) * sum` where `out` already holds the
// gate's product -- `silu_mul_kernel`'s operations in its order, so a gated
// MLP in two launches gives the bits of its three separate operations.
__device__ __forceinline__ void store_packed_sum(
    float* out,
    unsigned long long row,
    unsigned long long col,
    unsigned long long n,
    float sum,
    const float* addend,
    int addend_mode
) {
    unsigned long long at = row * n + col;
    if (addend_mode == 1) {
        sum += addend[col];
    } else if (addend_mode == 2) {
        sum += addend[at];
    } else if (addend_mode == 3) {
        float gate = out[at];
        float activated = gate * (1.0f / (1.0f + expf(-gate)));
        sum = activated * sum;
    }
    out[at] = sum;
}

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a contiguous `a` of
// `k` columns and a packed weight W stored transposed: stored row c holds
// column c's `k` quants. One warp per output column reads that row once,
// sixteen consecutive quants per lane per step (contiguous across the warp),
// for up to Q8_MATMUL_ROWS rows of `a`; each lane's four products are
// summed in f32 and scaled by their block's scale. The decode-step matmul:
// the weight is read packed, at about half the bytes of bfloat16.
extern "C" __global__ void q8_matmul_rows_kernel(
    const float* a,
    const signed char* quants,
    const float* scales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    const signed char* w = quants + col * k;
    const float* w_scales = scales + col * (k >> 5);
    float acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        acc[r] = 0.0f;
    }
    // Each step covers 512 quants: sixteen blocks, two lanes per block.
    for (unsigned long long i = (unsigned long long)lane * Q8_LANE_QUANTS; i < k;
         i += Q8_WARP_QUANTS) {
        int4 q = *reinterpret_cast<const int4*>(w + i);
        float d = w_scales[i >> 5];
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                acc[r] += d * q8_dot16(q, a + (first_row + r) * k + i);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float sum = acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0 && r < (int)rows) {
            unsigned long long row = first_row + r;
            store_packed_sum(out, row, col, n, sum, addend, addend_mode);
        }
    }
}

// `silu(gate) * up` for a contiguous `a` and two packed weights stored
// transposed, as `q8_matmul_rows_kernel` computes each projection: one warp
// per output column reads both weights' rows, so the gated MLP's decode
// step writes one output and allocates no intermediate. The arithmetic is
// `q8_matmul_rows_kernel`'s per projection followed by `silu_mul_kernel`'s.
extern "C" __global__ void q8_gated_matmul_rows_kernel(
    const float* a,
    const signed char* gate_quants,
    const float* gate_scales,
    const signed char* up_quants,
    const float* up_scales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    const signed char* wg = gate_quants + col * k;
    const signed char* wu = up_quants + col * k;
    const float* g_scales = gate_scales + col * (k >> 5);
    const float* u_scales = up_scales + col * (k >> 5);
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long i = (unsigned long long)lane * Q8_LANE_QUANTS; i < k;
         i += Q8_WARP_QUANTS) {
        int4 qg = *reinterpret_cast<const int4*>(wg + i);
        int4 qu = *reinterpret_cast<const int4*>(wu + i);
        float dg = g_scales[i >> 5];
        float du = u_scales[i >> 5];
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + i;
                gate_acc[r] += dg * q8_dot16(qg, x);
                up_acc[r] += du * q8_dot16(qu, x);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset);
            u += __shfl_xor_sync(0xffffffffu, u, offset);
        }
        if (lane == 0 && r < (int)rows) {
            float activated = g * (1.0f / (1.0f + expf(-g)));
            out[(first_row + r) * n + col] = activated * u;
        }
    }
}

// The most routed experts `moe_route_kernel` handles: 32 lanes of 16 (the export's layers have 512).
#define MOE_ROUTE_EXPERTS_PER_LANE 16

// `execute-and-cache-moe-experts` F02. One warp per token row: softmax
// of its `experts` router logits in f32, the `top_k` largest probabilities
// (ties to the lower expert), divided by their sum when `normalize` --
// `magnetar_runtime::reference_cpu::moe_route`'s order of operations.
// Writes `indices`/`weights[t * top_k + k]`; the routing never leaves the
// Device, so a decode step that routes stays capturable. Only experts
// `[expert_first, expert_first + expert_count)` are held here (a Device's
// share of an expert-split layer): `indices` holds each chosen expert's
// index among those, or -1 for an expert held elsewhere, whose pair the
// two kernels below skip.
extern "C" __global__ void moe_route_kernel(
    const float* logits,
    int* indices,
    float* weights,
    unsigned long long tokens,
    unsigned long long experts,
    unsigned long long top_k,
    int normalize,
    unsigned long long expert_first,
    unsigned long long expert_count,
    // `[experts]`: each chosen expert's weight is multiplied by its entry,
    // after the renormalization (`moe-experts`' sixth input); null for none.
    const float* per_expert_scale
) {
    // One warp per token row: lane l owns experts l, l + 32, ... (at most
    // MOE_ROUTE_EXPERTS_PER_LANE of them).
    unsigned long long t = (unsigned long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned int lane = threadIdx.x % 32;
    if (t >= tokens) {
        return;
    }
    const float* row = logits + t * experts;
    float max_logit = -__int_as_float(0x7f800000);
    for (unsigned long long e = lane; e < experts; e += 32) {
        max_logit = fmaxf(max_logit, row[e]);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        max_logit = fmaxf(max_logit, __shfl_xor_sync(0xffffffffu, max_logit, offset));
    }
    float p[MOE_ROUTE_EXPERTS_PER_LANE];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < MOE_ROUTE_EXPERTS_PER_LANE; j++) {
        unsigned long long e = lane + 32ull * j;
        p[j] = e < experts ? expf(row[e] - max_logit) : -1.0f;
        if (e < experts) {
            sum += p[j];
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    float chosen_total = 0.0f;
    for (unsigned long long k = 0; k < top_k; k++) {
        // This lane's best remaining expert (ties to the lower index), then
        // the warp's.
        float best_p = -1.0f;
        long long best = -1;
#pragma unroll
        for (int j = 0; j < MOE_ROUTE_EXPERTS_PER_LANE; j++) {
            if (p[j] > best_p) {
                best_p = p[j];
                best = (long long)(lane + 32ull * j);
            }
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_p = __shfl_xor_sync(0xffffffffu, best_p, offset);
            long long other = __shfl_xor_sync(0xffffffffu, best, offset);
            if (other_p > best_p || (other_p == best_p && other >= 0 && (best < 0 || other < best))) {
                best_p = other_p;
                best = other;
            }
        }
        // The owning lane retires the chosen expert.
        if (best >= 0 && (unsigned long long)best % 32 == lane) {
            p[(unsigned long long)best / 32] = -1.0f;
        }
        if (lane == 0) {
            unsigned long long chosen = (unsigned long long)best;
            indices[t * top_k + k] = chosen >= expert_first && chosen - expert_first < expert_count
                ? (int)(chosen - expert_first)
                : -1;
            weights[t * top_k + k] = best_p / sum;
        }
        chosen_total += best_p / sum;
    }
    if (normalize && lane == 0) {
        for (unsigned long long k = 0; k < top_k; k++) {
            weights[t * top_k + k] /= chosen_total;
        }
    }
    if (per_expert_scale && lane == 0) {
        for (unsigned long long k = 0; k < top_k; k++) {
            int local = indices[t * top_k + k];
            if (local >= 0) {
                weights[t * top_k + k] *= per_expert_scale[expert_first + (unsigned long long)local];
            }
        }
    }
}

// act[tk, j] = silu(h[t] . gate_e[:, j]) * (h[t] . up_e[:, j]) for the
// routed pair tk = t * top_k + k and its expert e = indices[tk], with the
// stacked experts packed `Q8_0` in transposed storage: expert e's column j
// is stored row e * inter + j, `hidden` quants long. One warp per (tk, j),
// `q8_matmul_rows_kernel`'s reading pattern.
extern "C" __global__ void moe_q8_gated_kernel(
    const float* h,
    const int* indices,
    const signed char* gate_quants,
    const float* gate_scales,
    const signed char* up_quants,
    const float* up_scales,
    float* act,
    unsigned long long top_k,
    unsigned long long hidden,
    unsigned long long inter,
    // 1: the gate takes GELU (tanh) instead of SiLU (`moe-experts.activation`).
    int gelu
) {
    unsigned long long j = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long tk = blockIdx.y;
    if (j >= inter) {
        return;
    }
    if (indices[tk] < 0) {
        return;
    }
    unsigned long long t = tk / top_k;
    unsigned long long row = (unsigned long long)indices[tk] * inter + j;
    const signed char* wg = gate_quants + row * hidden;
    const signed char* wu = up_quants + row * hidden;
    const float* sg = gate_scales + row * (hidden >> 5);
    const float* su = up_scales + row * (hidden >> 5);
    const float* x = h + t * hidden;
    float g = 0.0f;
    float u = 0.0f;
    for (unsigned long long i = (unsigned long long)threadIdx.x * Q8_LANE_QUANTS; i < hidden;
         i += Q8_WARP_QUANTS) {
        int4 qg = *reinterpret_cast<const int4*>(wg + i);
        int4 qu = *reinterpret_cast<const int4*>(wu + i);
        g += sg[i >> 5] * q8_dot16(qg, x + i);
        u += su[i >> 5] * q8_dot16(qu, x + i);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, offset);
        u += __shfl_xor_sync(0xffffffffu, u, offset);
    }
    if (threadIdx.x == 0) {
        act[tk * inter + j] = (gelu ? gelu_tanh(g) : g * (1.0f / (1.0f + expf(-g)))) * u;
    }
}

// Chosen experts `moe_q8_down_kernel` reads at once.
#define MOE_DOWN_EXPERTS 4

// out[t, c] = sum_k weights[tk] * (act[tk] . down_e[:, c]) with the stacked
// down projections packed `Q8_0` in transposed storage: expert e's column c
// is stored row e * hidden + c, `inter` quants long. One warp per (t, c);
// the experts add in routing order.
extern "C" __global__ void moe_q8_down_kernel(
    const float* act,
    const int* indices,
    const float* weights,
    const signed char* down_quants,
    const float* down_scales,
    float* out,
    unsigned long long top_k,
    unsigned long long hidden,
    unsigned long long inter
) {
    unsigned long long c = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long t = blockIdx.y;
    if (c >= hidden) {
        return;
    }
    // Up to MOE_DOWN_EXPERTS chosen experts read at once (their loads in
    // flight together); each expert's sum, and the experts' total, in the
    // same order as one at a time.
    float total = 0.0f;
    for (unsigned long long k0 = 0; k0 < top_k; k0 += MOE_DOWN_EXPERTS) {
        const signed char* w[MOE_DOWN_EXPERTS];
        const float* scales[MOE_DOWN_EXPERTS];
        const float* a[MOE_DOWN_EXPERTS];
        float sum[MOE_DOWN_EXPERTS];
        bool held[MOE_DOWN_EXPERTS];
#pragma unroll
        for (int k = 0; k < MOE_DOWN_EXPERTS; k++) {
            unsigned long long tk = t * top_k + k0 + k;
            held[k] = k0 + k < top_k && indices[tk] >= 0;
            unsigned long long row = held[k] ? (unsigned long long)indices[tk] * hidden + c : 0;
            w[k] = down_quants + row * inter;
            scales[k] = down_scales + row * (inter >> 5);
            a[k] = act + (held[k] ? tk : 0) * inter;
            sum[k] = 0.0f;
        }
        for (unsigned long long i = (unsigned long long)threadIdx.x * Q8_LANE_QUANTS; i < inter;
             i += Q8_WARP_QUANTS) {
#pragma unroll
            for (int k = 0; k < MOE_DOWN_EXPERTS; k++) {
                if (held[k]) {
                    int4 q = *reinterpret_cast<const int4*>(w[k] + i);
                    sum[k] += scales[k][i >> 5] * q8_dot16(q, a[k] + i);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < MOE_DOWN_EXPERTS; k++) {
            float value = sum[k];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                value += __shfl_xor_sync(0xffffffffu, value, offset);
            }
            if (held[k]) {
                total += weights[t * top_k + k0 + k] * value;
            }
        }
    }
    if (threadIdx.x == 0) {
        out[t * hidden + c] = total;
    }
}

// The grouped form of the two kernels above, for several tokens (a
// prefill): the chosen pairs `[pair_first, pair_first + pairs)` are grouped
// by expert (`order`: each expert's pairs in a run, `offsets[e]` its first
// slot, `tiles[e]` its first tile of MOE_GROUP_ROWS pairs, `tiles[experts]`
// their count), and a block serves one tile: it reads its expert's weights
// once for every pair of the tile instead of once per pair. Each pair's
// value takes the same lane partition, order and reduction as in the
// per-pair kernels, so the results are theirs; the order of the pairs
// within an expert's run does not matter.
#define MOE_GROUP_ROWS 8

// counts[e] = the pairs choosing local expert e (zeroed beforehand).
extern "C" __global__ void moe_group_count_kernel(
    const int* indices,
    unsigned int* counts,
    unsigned long long pair_first,
    unsigned long long pairs
) {
    unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) {
        return;
    }
    int e = indices[pair_first + p];
    if (e >= 0) {
        atomicAdd(&counts[e], 1u);
    }
}

// One thread: each expert's first slot and first tile (and a cursor at its
// first slot), then the slots' and tiles' totals at index `experts`.
extern "C" __global__ void moe_group_offsets_kernel(
    const unsigned int* counts,
    unsigned int* offsets,
    unsigned int* tiles,
    unsigned int* cursor,
    unsigned long long experts
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    unsigned int offset = 0;
    unsigned int tile = 0;
    for (unsigned long long e = 0; e < experts; e++) {
        offsets[e] = offset;
        cursor[e] = offset;
        tiles[e] = tile;
        offset += counts[e];
        tile += (counts[e] + MOE_GROUP_ROWS - 1) / MOE_GROUP_ROWS;
    }
    offsets[experts] = offset;
    tiles[experts] = tile;
}

// order[slot] = a pair's index (among every token's pairs), each pair in
// its expert's run.
extern "C" __global__ void moe_group_scatter_kernel(
    const int* indices,
    unsigned int* cursor,
    unsigned int* order,
    unsigned long long pair_first,
    unsigned long long pairs
) {
    unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) {
        return;
    }
    int e = indices[pair_first + p];
    if (e >= 0) {
        unsigned int slot = atomicAdd(&cursor[e], 1u);
        order[slot] = (unsigned int)(pair_first + p);
    }
}

// Tile `tile`'s expert, first slot and pair count; false past the last
// tile. The expert is the last whose first tile is at most `tile` (it has
// pairs: the next expert's first tile is past `tile`).
__device__ __forceinline__ bool moe_group_tile(
    const unsigned int* offsets,
    const unsigned int* tiles,
    unsigned long long experts,
    unsigned int tile,
    unsigned int* expert,
    unsigned int* first,
    unsigned int* rows
) {
    if (tile >= tiles[experts]) {
        return false;
    }
    unsigned int low = 0;
    unsigned int high = (unsigned int)experts;
    while (high - low > 1) {
        unsigned int middle = (low + high) / 2;
        if (tiles[middle] <= tile) {
            low = middle;
        } else {
            high = middle;
        }
    }
    *expert = low;
    *first = offsets[low] + (tile - tiles[low]) * MOE_GROUP_ROWS;
    unsigned int end = offsets[low + 1];
    *rows = end - *first < MOE_GROUP_ROWS ? end - *first : MOE_GROUP_ROWS;
    return true;
}

// Output columns one warp of the grouped kernels below serves: each lane
// converts its quants of every column once per step and reads its x values
// of a pair once for every column.
#define MOE_GROUP_COLS 2

// `q8_dot16` over quants already converted to floats, and x values already
// loaded: the same products added in the same order (each quant converts
// exactly).
__device__ __forceinline__ float moe_dot16(const float* w, const float* x) {
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
        s += x[j] * w[j] + x[j + 1] * w[j + 1] + x[j + 2] * w[j + 2] + x[j + 3] * w[j + 3];
    }
    return s;
}

__device__ __forceinline__ void moe_quants16(const signed char* quants, float* w) {
    int4 q = *reinterpret_cast<const int4*>(quants);
    const signed char* b = reinterpret_cast<const signed char*>(&q);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        w[j] = (float)b[j];
    }
}

__device__ __forceinline__ void moe_values16(const float* source, float* x) {
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
        float4 v = *reinterpret_cast<const float4*>(source + j);
        x[j] = v.x;
        x[j + 1] = v.y;
        x[j + 2] = v.z;
        x[j + 3] = v.w;
    }
}

// `moe_q8_gated_kernel` over a tile, MOE_GROUP_COLS columns per warp:
// act[(tk - pair_first) * inter + j].
extern "C" __global__ void moe_q8_gated_grouped_kernel(
    const float* h,
    const unsigned int* order,
    const unsigned int* offsets,
    const unsigned int* tiles,
    unsigned long long experts,
    const signed char* gate_quants,
    const float* gate_scales,
    const signed char* up_quants,
    const float* up_scales,
    float* act,
    unsigned long long pair_first,
    unsigned long long top_k,
    unsigned long long hidden,
    unsigned long long inter,
    int gelu
) {
    unsigned long long j0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * MOE_GROUP_COLS;
    unsigned int expert, first, rows;
    if (j0 >= inter || !moe_group_tile(offsets, tiles, experts, blockIdx.y, &expert, &first, &rows)) {
        return;
    }
    const signed char* wg[MOE_GROUP_COLS];
    const signed char* wu[MOE_GROUP_COLS];
    const float* sg[MOE_GROUP_COLS];
    const float* su[MOE_GROUP_COLS];
#pragma unroll
    for (int c = 0; c < MOE_GROUP_COLS; c++) {
        // A column past the last reads the first's weights, unwritten.
        unsigned long long j = j0 + c < inter ? j0 + c : j0;
        unsigned long long row = (unsigned long long)expert * inter + j;
        wg[c] = gate_quants + row * hidden;
        wu[c] = up_quants + row * hidden;
        sg[c] = gate_scales + row * (hidden >> 5);
        su[c] = up_scales + row * (hidden >> 5);
    }
    unsigned int tk[MOE_GROUP_ROWS];
    float g[MOE_GROUP_COLS][MOE_GROUP_ROWS];
    float u[MOE_GROUP_COLS][MOE_GROUP_ROWS];
#pragma unroll
    for (int r = 0; r < MOE_GROUP_ROWS; r++) {
        tk[r] = order[first + (r < rows ? r : 0)];
#pragma unroll
        for (int c = 0; c < MOE_GROUP_COLS; c++) {
            g[c][r] = 0.0f;
            u[c][r] = 0.0f;
        }
    }
    for (unsigned long long i = (unsigned long long)threadIdx.x * Q8_LANE_QUANTS; i < hidden;
         i += Q8_WARP_QUANTS) {
        float gate_w[MOE_GROUP_COLS][16];
        float up_w[MOE_GROUP_COLS][16];
        float gate_scale[MOE_GROUP_COLS];
        float up_scale[MOE_GROUP_COLS];
#pragma unroll
        for (int c = 0; c < MOE_GROUP_COLS; c++) {
            moe_quants16(wg[c] + i, gate_w[c]);
            moe_quants16(wu[c] + i, up_w[c]);
            gate_scale[c] = sg[c][i >> 5];
            up_scale[c] = su[c][i >> 5];
        }
#pragma unroll
        for (int r = 0; r < MOE_GROUP_ROWS; r++) {
            if (r < rows) {
                float x[16];
                moe_values16(h + (unsigned long long)(tk[r] / top_k) * hidden + i, x);
#pragma unroll
                for (int c = 0; c < MOE_GROUP_COLS; c++) {
                    g[c][r] += gate_scale[c] * moe_dot16(gate_w[c], x);
                    u[c][r] += up_scale[c] * moe_dot16(up_w[c], x);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MOE_GROUP_COLS; c++) {
#pragma unroll
        for (int r = 0; r < MOE_GROUP_ROWS; r++) {
            float gr = g[c][r];
            float ur = u[c][r];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                gr += __shfl_xor_sync(0xffffffffu, gr, offset);
                ur += __shfl_xor_sync(0xffffffffu, ur, offset);
            }
            if (threadIdx.x == 0 && r < rows && j0 + c < inter) {
                act[((unsigned long long)tk[r] - pair_first) * inter + j0 + c] =
                    (gelu ? gelu_tanh(gr) : gr * (1.0f / (1.0f + expf(-gr)))) * ur;
            }
        }
    }
}

// `moe_q8_down_kernel`'s per-pair sums over a tile, MOE_GROUP_COLS columns
// per warp, before their weighted total:
// partial[(tk - pair_first) * hidden + c] = act[tk] . down_e[:, c].
extern "C" __global__ void moe_q8_down_grouped_kernel(
    const float* act,
    const unsigned int* order,
    const unsigned int* offsets,
    const unsigned int* tiles,
    unsigned long long experts,
    const signed char* down_quants,
    const float* down_scales,
    float* partial,
    unsigned long long pair_first,
    unsigned long long hidden,
    unsigned long long inter
) {
    unsigned long long c0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * MOE_GROUP_COLS;
    unsigned int expert, first, rows;
    if (c0 >= hidden || !moe_group_tile(offsets, tiles, experts, blockIdx.y, &expert, &first, &rows)) {
        return;
    }
    const signed char* w[MOE_GROUP_COLS];
    const float* scales[MOE_GROUP_COLS];
#pragma unroll
    for (int c = 0; c < MOE_GROUP_COLS; c++) {
        unsigned long long column = c0 + c < hidden ? c0 + c : c0;
        unsigned long long row = (unsigned long long)expert * hidden + column;
        w[c] = down_quants + row * inter;
        scales[c] = down_scales + row * (inter >> 5);
    }
    unsigned int tk[MOE_GROUP_ROWS];
    float sum[MOE_GROUP_COLS][MOE_GROUP_ROWS];
#pragma unroll
    for (int r = 0; r < MOE_GROUP_ROWS; r++) {
        tk[r] = order[first + (r < rows ? r : 0)];
#pragma unroll
        for (int c = 0; c < MOE_GROUP_COLS; c++) {
            sum[c][r] = 0.0f;
        }
    }
    for (unsigned long long i = (unsigned long long)threadIdx.x * Q8_LANE_QUANTS; i < inter;
         i += Q8_WARP_QUANTS) {
        float weights[MOE_GROUP_COLS][16];
        float scale[MOE_GROUP_COLS];
#pragma unroll
        for (int c = 0; c < MOE_GROUP_COLS; c++) {
            moe_quants16(w[c] + i, weights[c]);
            scale[c] = scales[c][i >> 5];
        }
#pragma unroll
        for (int r = 0; r < MOE_GROUP_ROWS; r++) {
            if (r < rows) {
                float a[16];
                moe_values16(act + ((unsigned long long)tk[r] - pair_first) * inter + i, a);
#pragma unroll
                for (int c = 0; c < MOE_GROUP_COLS; c++) {
                    sum[c][r] += scale[c] * moe_dot16(weights[c], a);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MOE_GROUP_COLS; c++) {
#pragma unroll
        for (int r = 0; r < MOE_GROUP_ROWS; r++) {
            float value = sum[c][r];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                value += __shfl_xor_sync(0xffffffffu, value, offset);
            }
            if (threadIdx.x == 0 && r < rows && c0 + c < hidden) {
                partial[((unsigned long long)tk[r] - pair_first) * hidden + c0 + c] = value;
            }
        }
    }
}

// out[t, c] for the tokens `[token_first, token_first + tokens)`: the
// chosen experts' partial sums weighted and added in routing order, as
// `moe_q8_down_kernel` adds them.
extern "C" __global__ void moe_down_combine_kernel(
    const float* partial,
    const int* indices,
    const float* weights,
    float* out,
    unsigned long long token_first,
    unsigned long long tokens,
    unsigned long long top_k,
    unsigned long long hidden
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * hidden) {
        return;
    }
    unsigned long long local = index / hidden;
    unsigned long long c = index % hidden;
    unsigned long long t = token_first + local;
    float total = 0.0f;
    for (unsigned long long k = 0; k < top_k; k++) {
        unsigned long long tk = t * top_k + k;
        if (indices[tk] >= 0) {
            total += weights[tk] * partial[(local * top_k + k) * hidden + c];
        }
    }
    out[t * hidden + c] = total;
}

// The f32 forms of the two kernels above, for experts stored as plain f32
// logical matrices: `gate`/`up` `[hidden, experts * inter]` and `down`
// `[inter, experts * hidden]`, row-major. One thread per output element.
extern "C" __global__ void moe_f32_gated_kernel(
    const float* h,
    const int* indices,
    const float* gate,
    const float* up,
    float* act,
    unsigned long long pairs,
    unsigned long long top_k,
    unsigned long long hidden,
    unsigned long long inter,
    unsigned long long experts,
    int gelu
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= pairs * inter) {
        return;
    }
    unsigned long long tk = index / inter;
    unsigned long long j = index % inter;
    if (indices[tk] < 0) {
        return;
    }
    unsigned long long column = (unsigned long long)indices[tk] * inter + j;
    unsigned long long stride = experts * inter;
    const float* x = h + (tk / top_k) * hidden;
    float g = 0.0f;
    float u = 0.0f;
    for (unsigned long long i = 0; i < hidden; i++) {
        g += x[i] * gate[i * stride + column];
        u += x[i] * up[i * stride + column];
    }
    act[index] = (gelu ? gelu_tanh(g) : g * (1.0f / (1.0f + expf(-g)))) * u;
}

extern "C" __global__ void moe_f32_down_kernel(
    const float* act,
    const int* indices,
    const float* weights,
    const float* down,
    float* out,
    unsigned long long tokens,
    unsigned long long top_k,
    unsigned long long hidden,
    unsigned long long inter,
    unsigned long long experts
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * hidden) {
        return;
    }
    unsigned long long t = index / hidden;
    unsigned long long c = index % hidden;
    unsigned long long stride = experts * hidden;
    float total = 0.0f;
    for (unsigned long long k = 0; k < top_k; k++) {
        unsigned long long tk = t * top_k + k;
        if (indices[tk] < 0) {
            continue;
        }
        unsigned long long column = (unsigned long long)indices[tk] * hidden + c;
        const float* a = act + tk * inter;
        float sum = 0.0f;
        for (unsigned long long j = 0; j < inter; j++) {
            sum += a[j] * down[j * stride + column];
        }
        total += weights[tk] * sum;
    }
    out[index] = total;
}

// out[i] = x[i] * scale[i / cols]: each row scaled by its own scalar.
extern "C" __global__ void row_scale_kernel(
    const float* x,
    const float* scale,
    float* out,
    unsigned long long cols,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = x[i] * scale[i / cols];
    }
}

extern "C" __global__ void sigmoid_kernel(const float* x, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = 1.0f / (1.0f + expf(-x[i]));
    }
}

// One thread per output element. `bias` is a single row of `cols` values,
// broadcast across every row of `a` (real Qwen2/2.5 QKV projection bias:
// `[rows, cols] + [cols] -> [rows, cols]`) -- mirrors `rmsnorm_kernel`'s
// broadcast-row convention below, and `providers/cpu::add`'s own broadcast
// case.
extern "C" __global__ void bias_add_kernel(const float* a, const float* bias, float* out, unsigned long long cols, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + bias[i % cols];
    }
}

// One block of RMSNORM_THREADS threads per row. `weight_row_stride` is 0
// for a single broadcast weight row, or `cols` for a per-row weight --
// mirrors providers/cpu::rmsnorm's `row_weight_stride` exactly. Each thread
// sums a strided slice of the row's squares, then a fixed-order tree sum
// combines the slices, so the result is deterministic.
#define RMSNORM_THREADS 256
// `weight_offset` is added to every weight value: 1 for Qwen3.5's
// zero-centered norms (`rmsnorm.weight_offset`), 0 otherwise.
extern "C" __global__ void rmsnorm_kernel(
    const float* input,
    const float* weight,
    float* out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long weight_row_stride,
    float epsilon,
    float weight_offset
) {
    __shared__ float partial[RMSNORM_THREADS];
    unsigned long long row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float* in_row = input + row * cols;
    // A null `weight` is a scale-less RMSNorm (scale 1).
    const float* w_row = weight ? weight + row * weight_row_stride : nullptr;
    float sum = 0.0f;
    for (unsigned long long i = threadIdx.x; i < cols; i += RMSNORM_THREADS) {
        sum += in_row[i] * in_row[i];
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = RMSNORM_THREADS / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float scale = 1.0f / sqrtf(partial[0] / (float)cols + epsilon);
    float* out_row = out + row * cols;
    for (unsigned long long i = threadIdx.x; i < cols; i += RMSNORM_THREADS) {
        out_row[i] = w_row ? in_row[i] * scale * (w_row[i] + weight_offset) : in_row[i] * scale;
    }
}

// One thread per (row, head, pair). `half = dimension / 2`, `head_width =
// cols / head_count`. `out` is pre-seeded (device-to-device copy of
// `input`, done Rust-side) so columns this kernel never touches -- a
// partial-RoPE block's untouched tail -- keep their original values.
// `half_split` selects the element pairing (`fix-rope-rotation-pairing`):
// 0 rotates (2i, 2i+1), 1 rotates (i, i + half) as Hugging Face
// `rotate_half` does.
extern "C" __global__ void rope_kernel(
    const float* input,
    float* out,
    unsigned long long rows,
    unsigned long long cols,
    unsigned long long half,
    float base,
    float scale,
    unsigned long long dimension,
    unsigned long long position_offset,
    unsigned long long head_count,
    unsigned int half_split,
    // A captured step's replay offset (`capture-and-replay-cuda-graphs`),
    // added to `position_offset`; null outside a capture.
    const unsigned long long* step_offset,
    // Banded per-frequency scaling (`frequency_scaling = "banded"`);
    // `banded_factor == 0` leaves the frequencies unscaled. Same f32
    // operations, in the same order, as `RopeBandedFrequencyScaling::scale_frequency`.
    float banded_factor,
    float low_freq_factor,
    float high_freq_factor,
    float original_context_length,
    // Partial rotation (`partial_rotary_factor`): pairs from this one on
    // keep frequency zero, so they pass through unchanged.
    unsigned long long rotated_pairs,
    // YaRN (`frequency_scaling = "yarn"`); `yarn_factor == 0` leaves the
    // frequencies unscaled. `yarn_low` and `yarn_high` are the correction
    // range `RopeYarnFrequencyScaling::correction_range` computes, and the
    // blend is the f32 operations of its `scale_frequency`. `amplitude`
    // multiplies the rotated pairs' cos and sin (`attention_factor`, 1
    // otherwise).
    float yarn_factor,
    float yarn_low,
    float yarn_high,
    float amplitude
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long per_row = head_count * half;
    unsigned long long total = rows * per_row;
    if (idx >= total) {
        return;
    }
    unsigned long long head_width = cols / head_count;
    unsigned long long row = idx / per_row;
    unsigned long long rem = idx % per_row;
    unsigned long long head = rem / half;
    unsigned long long pair = rem % half;
    if (step_offset) {
        position_offset += *step_offset;
    }
    float position = (float)(position_offset + row) * scale;
    float frequency = powf(base, -2.0f * (float)pair / (float)dimension);
    if (banded_factor > 0.0f) {
        float wavelength = 6.283185307179586f / frequency;
        if (wavelength < original_context_length / high_freq_factor) {
            // High frequencies are kept.
        } else if (wavelength > original_context_length / low_freq_factor) {
            frequency = frequency / banded_factor;
        } else {
            float smooth = (original_context_length / wavelength - low_freq_factor)
                / (high_freq_factor - low_freq_factor);
            frequency = (1.0f - smooth) * frequency / banded_factor + smooth * frequency;
        }
    }
    if (yarn_factor > 0.0f) {
        float high = yarn_low == yarn_high ? yarn_high + 0.001f : yarn_high;
        float ramp = ((float)pair - yarn_low) / (high - yarn_low);
        ramp = fminf(fmaxf(ramp, 0.0f), 1.0f);
        float interpolated = frequency / yarn_factor;
        frequency = interpolated * ramp + frequency * (1.0f - ramp);
    }
    float angle = pair < rotated_pairs ? position * frequency : 0.0f;
    float pair_amplitude = pair < rotated_pairs ? amplitude : 1.0f;
    float s = sinf(angle) * pair_amplitude;
    float c = cosf(angle) * pair_amplitude;
    unsigned long long col_base = row * cols + head * head_width;
    unsigned long long first = half_split ? col_base + pair : col_base + 2 * pair;
    unsigned long long second = half_split ? col_base + pair + half : col_base + 2 * pair + 1;
    float a = input[first];
    float b = input[second];
    out[first] = a * c - b * s;
    out[second] = a * s + b * c;
}

// One thread per row.
extern "C" __global__ void softmax_rows_kernel(
    const float* input,
    float* out,
    unsigned long long rows,
    unsigned long long cols,
    int* had_non_finite_max
) {
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float* in_row = input + row * cols;
    float max_value = neg_inf();
    for (unsigned long long i = 0; i < cols; i++) {
        max_value = fmaxf(max_value, in_row[i]);
    }
    if (!isfinite(max_value)) {
        atomicExch(had_non_finite_max, 1);
        return;
    }
    float sum = 0.0f;
    for (unsigned long long i = 0; i < cols; i++) {
        sum += expf(in_row[i] - max_value);
    }
    float* out_row = out + row * cols;
    for (unsigned long long i = 0; i < cols; i++) {
        out_row[i] = expf(in_row[i] - max_value) / sum;
    }
}

// One thread per output element (row, col). Accumulates over `k` in the same
// ascending order providers/cpu::matmul uses, so floating-point rounding
// matches as closely as two independent implementations can.
template <typename Half>
__device__ __forceinline__ void matmul_body(
    const float* a,
    const float* b,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride,
    unsigned long long b_col_stride,
    // `b`'s bfloat16 bits when it is compact; `b` is then unused.
    const Half* b16
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = m * n;
    if (idx >= total) {
        return;
    }
    unsigned long long row = idx / n;
    unsigned long long col = idx % n;
    float acc = 0.0f;
    for (unsigned long long inner = 0; inner < k; inner++) {
        float a_value = a[row * a_row_stride + inner * a_inner_stride];
        unsigned long long b_index = inner * b_inner_stride + col * b_col_stride;
        float b_value = b16 ? matmul_weight(b16, b_index) : b[b_index];
        acc += a_value * b_value;
    }
    out[row * n + col] = acc;
}

#define MATMUL_ENTRY(NAME, WEIGHT) \
extern "C" __global__ void NAME( \
    const float* a, \
    const float* b, \
    float* out, \
    unsigned long long m, \
    unsigned long long k, \
    unsigned long long n, \
    unsigned long long a_row_stride, \
    unsigned long long a_inner_stride, \
    unsigned long long b_inner_stride, \
    unsigned long long b_col_stride, \
    const unsigned short* b16 \
) { \
    matmul_body( \
        a, b, out, m, k, n, a_row_stride, a_inner_stride, b_inner_stride, b_col_stride, \
        reinterpret_cast<const WEIGHT*>(b16)); \
}
MATMUL_ENTRY(matmul_kernel, unsigned short)
MATMUL_ENTRY(matmul_f16_kernel, HalfWeight)

// Split-K matmul for a `b` whose columns are contiguous (not transposed):
// one block per (row, 32-column tile), MATMUL_SPLIT_K warps each summing an
// interleaved slice of `k`, then a fixed-order sum of the slices, so the
// result is deterministic. Every warp reads 32 consecutive columns of `b`
// at a time (coalesced), and a decode step's one-row projections get
// MATMUL_SPLIT_K times more threads than `matmul_kernel` gives them.
// `addend_mode` 1 adds `addend[col]` (a bias row) and 2 adds
// `addend[row * n + col]` (a residual) to the finished sum: the same
// operations as this kernel followed by `bias_add_kernel` or `add_kernel`
// (float addition of two operands is commutative), so a fused
// `matmul-bias` or `matmul-residual` is bit-identical to them.
#define MATMUL_SPLIT_K 16
// Loads of one slice issued before their products are added.
#define MATMUL_UNROLL 8
// One split-K slice's sum: `a[inner] * b[inner]` for inner = slice,
// slice + MATMUL_SPLIT_K, ... < k, added in that order. The loads of
// MATMUL_UNROLL consecutive terms are all issued before the first add, so
// each warp keeps that many weight loads in flight instead of one; the
// adds, and so the result, are those of the one-term-at-a-time loop.
template <typename W>
__device__ __forceinline__ float matmul_slice_sum(
    const float* a_row,
    unsigned long long a_inner_stride,
    const W* b_col,
    unsigned long long b_inner_stride,
    unsigned int slice,
    unsigned long long k
) {
    float acc = 0.0f;
    unsigned long long inner = slice;
    const unsigned long long step = MATMUL_SPLIT_K;
    for (; inner + (MATMUL_UNROLL - 1) * step < k; inner += MATMUL_UNROLL * step) {
        float av[MATMUL_UNROLL];
        float bv[MATMUL_UNROLL];
#pragma unroll
        for (int u = 0; u < MATMUL_UNROLL; u++) {
            av[u] = a_row[(inner + u * step) * a_inner_stride];
            bv[u] = matmul_weight(b_col, (inner + u * step) * b_inner_stride);
        }
#pragma unroll
        for (int u = 0; u < MATMUL_UNROLL; u++) {
            acc += av[u] * bv[u];
        }
    }
    for (; inner < k; inner += step) {
        acc += a_row[inner * a_inner_stride] * matmul_weight(b_col, inner * b_inner_stride);
    }
    return acc;
}
// The split-K matmul entry points: `BODY` over `b16` bits of type `WEIGHT`.
#define MATMUL_SPLIT_K_ENTRY(NAME, BODY, WEIGHT) \
extern "C" __global__ void NAME( \
    const float* a, \
    const float* b, \
    float* out, \
    unsigned long long m, \
    unsigned long long k, \
    unsigned long long n, \
    unsigned long long a_row_stride, \
    unsigned long long a_inner_stride, \
    unsigned long long b_inner_stride, \
    const float* addend, \
    int addend_mode, \
    const unsigned short* b16 \
) { \
    BODY( \
        a, b, out, m, k, n, a_row_stride, a_inner_stride, b_inner_stride, addend, addend_mode, \
        reinterpret_cast<const WEIGHT*>(b16)); \
}

template <typename Half>
__device__ __forceinline__ void matmul_split_k_body(
    const float* a,
    const float* b,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride,
    const float* addend,
    int addend_mode,
    // `b`'s bfloat16 bits when it is compact; `b` is then unused.
    const Half* b16
) {
    __shared__ float partial[MATMUL_SPLIT_K][32];
    unsigned long long row = blockIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * 32 + threadIdx.x;
    unsigned int slice = threadIdx.y;
    float acc = 0.0f;
    if (row < m && col < n) {
        const float* a_row = a + row * a_row_stride;
        acc = b16
            ? matmul_slice_sum(a_row, a_inner_stride, b16 + col, b_inner_stride, slice, k)
            : matmul_slice_sum(a_row, a_inner_stride, b + col, b_inner_stride, slice, k);
    }
    partial[slice][threadIdx.x] = acc;
    __syncthreads();
    if (slice == 0 && row < m && col < n) {
        float sum = 0.0f;
        for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
            sum += partial[s][threadIdx.x];
        }
        if (addend_mode == 1) {
            sum += addend[col];
        } else if (addend_mode == 2) {
            sum += addend[row * n + col];
        }
        out[row * n + col] = sum;
    }
}

MATMUL_SPLIT_K_ENTRY(matmul_split_k_kernel, matmul_split_k_body, unsigned short)
MATMUL_SPLIT_K_ENTRY(matmul_split_k_f16_kernel, matmul_split_k_body, HalfWeight)

// Rows of `a` one block of the multi-row split-K kernels serves: each
// weight they load is used for every one of these rows (prefill), instead
// of being loaded once per row.
#define MATMUL_ROWS 8
// Weight loads a multi-row slice issues before adding, fewer than
// MATMUL_UNROLL to keep MATMUL_ROWS rows of `a` values in registers.
#define MATMUL_ROWS_UNROLL 4
// `matmul_slice_sum` for the `rows` (at most MATMUL_ROWS) consecutive rows
// of `a` from `a_rows`: each weight is loaded once for all of them, and
// each row's products are added in exactly `matmul_slice_sum`'s order
// (inner ascending), so each row's sum is bit-identical to it.
template <typename W>
__device__ __forceinline__ void matmul_slice_sums(
    const float* a_rows,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned int rows,
    const W* b_col,
    unsigned long long b_inner_stride,
    unsigned int slice,
    unsigned long long k,
    float acc[MATMUL_ROWS]
) {
#pragma unroll
    for (int r = 0; r < MATMUL_ROWS; r++) {
        acc[r] = 0.0f;
    }
    unsigned long long inner = slice;
    const unsigned long long step = MATMUL_SPLIT_K;
    for (; inner + (MATMUL_ROWS_UNROLL - 1) * step < k; inner += MATMUL_ROWS_UNROLL * step) {
        float bv[MATMUL_ROWS_UNROLL];
        float av[MATMUL_ROWS][MATMUL_ROWS_UNROLL];
#pragma unroll
        for (int u = 0; u < MATMUL_ROWS_UNROLL; u++) {
            bv[u] = matmul_weight(b_col, (inner + u * step) * b_inner_stride);
        }
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
#pragma unroll
            for (int u = 0; u < MATMUL_ROWS_UNROLL; u++) {
                av[r][u] = r < rows
                    ? a_rows[r * a_row_stride + (inner + u * step) * a_inner_stride]
                    : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
#pragma unroll
            for (int u = 0; u < MATMUL_ROWS_UNROLL; u++) {
                acc[r] += av[r][u] * bv[u];
            }
        }
    }
    for (; inner < k; inner += step) {
        float w = matmul_weight(b_col, inner * b_inner_stride);
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
            float a_value = r < rows ? a_rows[r * a_row_stride + inner * a_inner_stride] : 0.0f;
            acc[r] += a_value * w;
        }
    }
}

// `matmul_split_k_kernel` for up to MATMUL_ROWS rows per block (blockIdx.y
// selects the row group): the same per-row sums, slice order and addend,
// so each output is bit-identical to it, with each weight read once per
// row group instead of once per row.
template <typename Half>
__device__ __forceinline__ void matmul_split_k_rows_body(
    const float* a,
    const float* b,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride,
    const float* addend,
    int addend_mode,
    const Half* b16
) {
    __shared__ float partial[MATMUL_ROWS][MATMUL_SPLIT_K][32];
    unsigned long long first_row = (unsigned long long)blockIdx.y * MATMUL_ROWS;
    unsigned int rows = (unsigned int)min((unsigned long long)MATMUL_ROWS, m - first_row);
    unsigned long long col = (unsigned long long)blockIdx.x * 32 + threadIdx.x;
    unsigned int slice = threadIdx.y;
    float acc[MATMUL_ROWS];
    const float* a_rows = a + first_row * a_row_stride;
    if (col < n) {
        if (b16) {
            matmul_slice_sums(a_rows, a_row_stride, a_inner_stride, rows, b16 + col, b_inner_stride, slice, k, acc);
        } else {
            matmul_slice_sums(a_rows, a_row_stride, a_inner_stride, rows, b + col, b_inner_stride, slice, k, acc);
        }
    } else {
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
            acc[r] = 0.0f;
        }
    }
#pragma unroll
    for (int r = 0; r < MATMUL_ROWS; r++) {
        partial[r][slice][threadIdx.x] = acc[r];
    }
    __syncthreads();
    // Slice-0 threads finish rows 0, 8, ...; every slice finishes the row
    // it is numbered after, so the MATMUL_ROWS rows finish in parallel.
    if (slice < rows && col < n) {
        unsigned long long row = first_row + slice;
        float sum = 0.0f;
        for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
            sum += partial[slice][s][threadIdx.x];
        }
        if (addend_mode == 1) {
            sum += addend[col];
        } else if (addend_mode == 2) {
            sum += addend[row * n + col];
        }
        out[row * n + col] = sum;
    }
}

MATMUL_SPLIT_K_ENTRY(matmul_split_k_rows_kernel, matmul_split_k_rows_body, unsigned short)
MATMUL_SPLIT_K_ENTRY(matmul_split_k_rows_f16_kernel, matmul_split_k_rows_body, HalfWeight)

// The split-K gated-matmul entry points: `BODY` over `b16` bits of type `WEIGHT`.
#define GATED_SPLIT_K_ENTRY(NAME, BODY, WEIGHT) \
extern "C" __global__ void NAME( \
    const float* a, \
    const float* gate, \
    const unsigned short* gate16, \
    const float* up, \
    const unsigned short* up16, \
    float* out, \
    unsigned long long m, \
    unsigned long long k, \
    unsigned long long n, \
    unsigned long long a_row_stride, \
    unsigned long long a_inner_stride, \
    unsigned long long b_inner_stride \
) { \
    BODY( \
        a, gate, reinterpret_cast<const WEIGHT*>(gate16), up, \
        reinterpret_cast<const WEIGHT*>(up16), out, m, k, n, a_row_stride, a_inner_stride, \
        b_inner_stride); \
}

// `gated_matmul_split_k_kernel` for up to MATMUL_ROWS rows per block,
// bit-identical to it row by row.
template <typename Half>
__device__ __forceinline__ void gated_matmul_split_k_rows_body(
    const float* a,
    const float* gate,
    const Half* gate16,
    const float* up,
    const Half* up16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride
) {
    __shared__ float gate_partial[MATMUL_ROWS][MATMUL_SPLIT_K][32];
    __shared__ float up_partial[MATMUL_ROWS][MATMUL_SPLIT_K][32];
    unsigned long long first_row = (unsigned long long)blockIdx.y * MATMUL_ROWS;
    unsigned int rows = (unsigned int)min((unsigned long long)MATMUL_ROWS, m - first_row);
    unsigned long long col = (unsigned long long)blockIdx.x * 32 + threadIdx.x;
    unsigned int slice = threadIdx.y;
    float gate_acc[MATMUL_ROWS];
    float up_acc[MATMUL_ROWS];
    const float* a_rows = a + first_row * a_row_stride;
    if (col < n) {
        if (gate16) {
            matmul_slice_sums(a_rows, a_row_stride, a_inner_stride, rows, gate16 + col, b_inner_stride, slice, k, gate_acc);
        } else {
            matmul_slice_sums(a_rows, a_row_stride, a_inner_stride, rows, gate + col, b_inner_stride, slice, k, gate_acc);
        }
        if (up16) {
            matmul_slice_sums(a_rows, a_row_stride, a_inner_stride, rows, up16 + col, b_inner_stride, slice, k, up_acc);
        } else {
            matmul_slice_sums(a_rows, a_row_stride, a_inner_stride, rows, up + col, b_inner_stride, slice, k, up_acc);
        }
    } else {
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
            gate_acc[r] = 0.0f;
            up_acc[r] = 0.0f;
        }
    }
#pragma unroll
    for (int r = 0; r < MATMUL_ROWS; r++) {
        gate_partial[r][slice][threadIdx.x] = gate_acc[r];
        up_partial[r][slice][threadIdx.x] = up_acc[r];
    }
    __syncthreads();
    if (slice < rows && col < n) {
        unsigned long long row = first_row + slice;
        float gate_sum = 0.0f;
        float up_sum = 0.0f;
        for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
            gate_sum += gate_partial[slice][s][threadIdx.x];
        }
        for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
            up_sum += up_partial[slice][s][threadIdx.x];
        }
        float activated = gate_sum * (1.0f / (1.0f + expf(-gate_sum)));
        out[row * n + col] = activated * up_sum;
    }
}

GATED_SPLIT_K_ENTRY(gated_matmul_split_k_rows_kernel, gated_matmul_split_k_rows_body, unsigned short)
GATED_SPLIT_K_ENTRY(gated_matmul_split_k_rows_f16_kernel, gated_matmul_split_k_rows_body, HalfWeight)

// Prefill matmul tiles: each thread computes MATMUL_ROWS rows times
// MATMUL_TILE_COLUMNS columns (lane, lane + 32, ...) of one split-K slice,
// so each weight it loads serves MATMUL_ROWS rows and each `a` value
// MATMUL_TILE_COLUMNS columns. The block's `a` rows are staged through
// shared memory MATMUL_TILE_INNER inners at a time (a multiple of
// MATMUL_SPLIT_K, so every slice keeps its own inners). Each output's slice
// sums still add inner ascending, and the slices are added in slice order,
// so every output is bit-identical to `matmul_split_k_kernel`'s.
#define MATMUL_TILE_COLUMNS 4
#define MATMUL_TILE_INNER 256
template <typename W>
__device__ __forceinline__ void matmul_tile_sums(
    const float* a_rows,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned int rows,
    const W* b,
    unsigned long long b_inner_stride,
    unsigned long long first_col,
    unsigned long long n,
    unsigned int slice,
    unsigned long long k,
    float (*a_shared)[MATMUL_TILE_INNER],
    float acc[MATMUL_ROWS][MATMUL_TILE_COLUMNS]
) {
    unsigned int tid = threadIdx.y * 32 + threadIdx.x;
    unsigned int threads = 32 * MATMUL_SPLIT_K;
#pragma unroll
    for (int r = 0; r < MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < MATMUL_TILE_COLUMNS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long base = 0; base < k; base += MATMUL_TILE_INNER) {
        __syncthreads();
        for (unsigned int e = tid; e < MATMUL_ROWS * MATMUL_TILE_INNER; e += threads) {
            unsigned int r = e / MATMUL_TILE_INNER;
            unsigned int i = e % MATMUL_TILE_INNER;
            a_shared[r][i] = r < rows && base + i < k
                ? a_rows[r * a_row_stride + (base + i) * a_inner_stride]
                : 0.0f;
        }
        __syncthreads();
        unsigned long long end = base + MATMUL_TILE_INNER < k ? base + MATMUL_TILE_INNER : k;
        for (unsigned long long inner = base + slice; inner < end; inner += MATMUL_SPLIT_K) {
            float w[MATMUL_TILE_COLUMNS];
#pragma unroll
            for (int c = 0; c < MATMUL_TILE_COLUMNS; c++) {
                unsigned long long col = first_col + c * 32;
                w[c] = col < n ? matmul_weight(b, inner * b_inner_stride + col) : 0.0f;
            }
#pragma unroll
            for (int r = 0; r < MATMUL_ROWS; r++) {
                float a_value = a_shared[r][inner - base];
#pragma unroll
                for (int c = 0; c < MATMUL_TILE_COLUMNS; c++) {
                    acc[r][c] += a_value * w[c];
                }
            }
        }
    }
}

template <typename Half>
__device__ __forceinline__ void matmul_split_k_tile_body(
    const float* a,
    const float* b,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride,
    const float* addend,
    int addend_mode,
    const Half* b16
) {
    __shared__ float a_shared[MATMUL_ROWS][MATMUL_TILE_INNER];
    __shared__ float partial[MATMUL_ROWS][MATMUL_SPLIT_K][32];
    unsigned long long first_row = (unsigned long long)blockIdx.y * MATMUL_ROWS;
    unsigned int rows = (unsigned int)min((unsigned long long)MATMUL_ROWS, m - first_row);
    unsigned long long first_col = (unsigned long long)blockIdx.x * 32 * MATMUL_TILE_COLUMNS + threadIdx.x;
    unsigned int slice = threadIdx.y;
    float acc[MATMUL_ROWS][MATMUL_TILE_COLUMNS];
    const float* a_rows = a + first_row * a_row_stride;
    if (b16) {
        matmul_tile_sums(a_rows, a_row_stride, a_inner_stride, rows, b16, b_inner_stride, first_col, n, slice, k, a_shared, acc);
    } else {
        matmul_tile_sums(a_rows, a_row_stride, a_inner_stride, rows, b, b_inner_stride, first_col, n, slice, k, a_shared, acc);
    }
#pragma unroll
    for (int c = 0; c < MATMUL_TILE_COLUMNS; c++) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
            partial[r][slice][threadIdx.x] = acc[r][c];
        }
        __syncthreads();
        unsigned long long col = first_col + c * 32;
        if (slice < rows && col < n) {
            unsigned long long row = first_row + slice;
            float sum = 0.0f;
            for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
                sum += partial[slice][s][threadIdx.x];
            }
            if (addend_mode == 1) {
                sum += addend[col];
            } else if (addend_mode == 2) {
                sum += addend[row * n + col];
            }
            out[row * n + col] = sum;
        }
    }
}

MATMUL_SPLIT_K_ENTRY(matmul_split_k_tile_kernel, matmul_split_k_tile_body, unsigned short)
MATMUL_SPLIT_K_ENTRY(matmul_split_k_tile_f16_kernel, matmul_split_k_tile_body, HalfWeight)

// `gated_matmul_split_k_rows_kernel` in tiles, bit-identical to it.
template <typename Half>
__device__ __forceinline__ void gated_matmul_split_k_tile_body(
    const float* a,
    const float* gate,
    const Half* gate16,
    const float* up,
    const Half* up16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride
) {
    __shared__ float a_shared[MATMUL_ROWS][MATMUL_TILE_INNER];
    __shared__ float gate_partial[MATMUL_ROWS][MATMUL_SPLIT_K][32];
    __shared__ float up_partial[MATMUL_ROWS][MATMUL_SPLIT_K][32];
    unsigned long long first_row = (unsigned long long)blockIdx.y * MATMUL_ROWS;
    unsigned int rows = (unsigned int)min((unsigned long long)MATMUL_ROWS, m - first_row);
    unsigned long long first_col = (unsigned long long)blockIdx.x * 32 * MATMUL_TILE_COLUMNS + threadIdx.x;
    unsigned int slice = threadIdx.y;
    float gate_acc[MATMUL_ROWS][MATMUL_TILE_COLUMNS];
    float up_acc[MATMUL_ROWS][MATMUL_TILE_COLUMNS];
    const float* a_rows = a + first_row * a_row_stride;
    if (gate16) {
        matmul_tile_sums(a_rows, a_row_stride, a_inner_stride, rows, gate16, b_inner_stride, first_col, n, slice, k, a_shared, gate_acc);
    } else {
        matmul_tile_sums(a_rows, a_row_stride, a_inner_stride, rows, gate, b_inner_stride, first_col, n, slice, k, a_shared, gate_acc);
    }
    if (up16) {
        matmul_tile_sums(a_rows, a_row_stride, a_inner_stride, rows, up16, b_inner_stride, first_col, n, slice, k, a_shared, up_acc);
    } else {
        matmul_tile_sums(a_rows, a_row_stride, a_inner_stride, rows, up, b_inner_stride, first_col, n, slice, k, a_shared, up_acc);
    }
#pragma unroll
    for (int c = 0; c < MATMUL_TILE_COLUMNS; c++) {
        __syncthreads();
#pragma unroll
        for (int r = 0; r < MATMUL_ROWS; r++) {
            gate_partial[r][slice][threadIdx.x] = gate_acc[r][c];
            up_partial[r][slice][threadIdx.x] = up_acc[r][c];
        }
        __syncthreads();
        unsigned long long col = first_col + c * 32;
        if (slice < rows && col < n) {
            unsigned long long row = first_row + slice;
            float gate_sum = 0.0f;
            float up_sum = 0.0f;
            for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
                gate_sum += gate_partial[slice][s][threadIdx.x];
            }
            for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
                up_sum += up_partial[slice][s][threadIdx.x];
            }
            float activated = gate_sum * (1.0f / (1.0f + expf(-gate_sum)));
            out[row * n + col] = activated * up_sum;
        }
    }
}

GATED_SPLIT_K_ENTRY(gated_matmul_split_k_tile_kernel, gated_matmul_split_k_tile_body, unsigned short)
GATED_SPLIT_K_ENTRY(gated_matmul_split_k_tile_f16_kernel, gated_matmul_split_k_tile_body, HalfWeight)

// `silu(a x gate) * (a x up)` for the Runtime's fused `gated-matmul`: the
// split-K matmul's sums for both weights, in its order, then
// `silu_mul_kernel`'s arithmetic, so the result is bit-identical to two
// `matmul_split_k_kernel` launches and a `silu_mul_kernel` one. Reading
// both weights in one launch gives each block twice the work.
template <typename Half>
__device__ __forceinline__ void gated_matmul_split_k_body(
    const float* a,
    const float* gate,
    const Half* gate16,
    const float* up,
    const Half* up16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long a_row_stride,
    unsigned long long a_inner_stride,
    unsigned long long b_inner_stride
) {
    __shared__ float gate_partial[MATMUL_SPLIT_K][32];
    __shared__ float up_partial[MATMUL_SPLIT_K][32];
    unsigned long long row = blockIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * 32 + threadIdx.x;
    unsigned int slice = threadIdx.y;
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    if (row < m && col < n) {
        const float* a_row = a + row * a_row_stride;
        gate_acc = gate16
            ? matmul_slice_sum(a_row, a_inner_stride, gate16 + col, b_inner_stride, slice, k)
            : matmul_slice_sum(a_row, a_inner_stride, gate + col, b_inner_stride, slice, k);
        up_acc = up16
            ? matmul_slice_sum(a_row, a_inner_stride, up16 + col, b_inner_stride, slice, k)
            : matmul_slice_sum(a_row, a_inner_stride, up + col, b_inner_stride, slice, k);
    }
    gate_partial[slice][threadIdx.x] = gate_acc;
    up_partial[slice][threadIdx.x] = up_acc;
    __syncthreads();
    if (slice == 0 && row < m && col < n) {
        float gate_sum = 0.0f;
        float up_sum = 0.0f;
        for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
            gate_sum += gate_partial[s][threadIdx.x];
        }
        for (unsigned int s = 0; s < MATMUL_SPLIT_K; s++) {
            up_sum += up_partial[s][threadIdx.x];
        }
        float activated = gate_sum * (1.0f / (1.0f + expf(-gate_sum)));
        out[row * n + col] = activated * up_sum;
    }
}

GATED_SPLIT_K_ENTRY(gated_matmul_split_k_kernel, gated_matmul_split_k_body, unsigned short)
GATED_SPLIT_K_ENTRY(gated_matmul_split_k_f16_kernel, gated_matmul_split_k_body, HalfWeight)

// Greedy next-token selection (`keep-sampling-on-device`): the column of
// one logits row with the highest score divided by `temperature` (as is
// when 0), among columns outside the `range_count` [start, end) pairs in
// `ranges` whose raw score is finite, ties going to the lowest column, as
// the Runtime's host greedy selection picks it. Each eligible column is
// one 64-bit key: the score's bits, mapped so unsigned order is float
// order (with -0 as +0, which compare equal), above the column's
// complement; the largest key is the answer whatever order threads and
// blocks run in. `best` must start at 0, which no eligible column yields.
extern "C" __global__ void greedy_select_kernel(
    const float* logits,
    unsigned long long cols,
    const unsigned long long* ranges,
    unsigned int range_count,
    float temperature,
    unsigned long long* best
) {
    unsigned long long key = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < cols;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        float value = logits[i];
        if (!isfinite(value)) {
            continue;
        }
        bool excluded = false;
        for (unsigned int r = 0; r < range_count; r++) {
            if (i >= ranges[2 * r] && i < ranges[2 * r + 1]) {
                excluded = true;
                break;
            }
        }
        if (excluded) {
            continue;
        }
        if (temperature != 0.0f) {
            value = value / temperature;
        }
        if (value == 0.0f) {
            value = 0.0f;
        }
        unsigned int bits = __float_as_uint(value);
        unsigned int ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        unsigned long long candidate =
            ((unsigned long long)ordered << 32) | (0xFFFFFFFFull - (i & 0xFFFFFFFFull));
        if (candidate > key) {
            key = candidate;
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        unsigned long long other = __shfl_down_sync(0xFFFFFFFFu, key, offset);
        if (other > key) {
            key = other;
        }
    }
    if ((threadIdx.x & 31) == 0 && key != 0) {
        atomicMax(best, key);
    }
}

// Sampling candidates (`keep-sampling-on-device`): the columns of one logits
// row a sampling step can still choose from, in two launches. `skip` has one
// bit per column, set for those excluded and for the `always` columns.
//
// The first launch finds the highest finite score among the other columns, as
// its bits mapped so that unsigned order is float order; `best` must start at
// 0, which no finite score maps to.
__device__ __forceinline__ bool sampling_skipped(const unsigned int* skip, unsigned int column) {
    return (skip[column >> 5] >> (column & 31)) & 1u;
}

extern "C" __global__ void sampling_maximum_kernel(
    const float* logits,
    unsigned int cols,
    const unsigned int* skip,
    unsigned int* best
) {
    unsigned int key = 0;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < cols;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        float value = logits[i];
        if (!isfinite(value) || sampling_skipped(skip, (unsigned int)i)) {
            continue;
        }
        unsigned int bits = __float_as_uint(value);
        unsigned int ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        if (ordered > key) {
            key = ordered;
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        unsigned int other = __shfl_down_sync(0xFFFFFFFFu, key, offset);
        if (other > key) {
            key = other;
        }
    }
    if ((threadIdx.x & 31) == 0 && key != 0) {
        atomicMax(best, key);
    }
}

// The second launch writes `out`, whose first word must start at 0:
//   [0]              how many columns outside `skip` score at least the cut,
//                    those past `limit` counted but not written;
//   [1]              the bits of the cut, `maximum - margin`;
//   [2 ..]           the bits of the `always` columns' scores, in their order,
//                    finite or not (the host returns only the finite ones:
//                    an `always` column whose score is not finite is not
//                    returned, every other `always` column is, whatever its
//                    score);
//   [2 + always_count ..]  one (column, score bits) pair per counted column,
//                    in the order threads reach them.
// When no column outside `skip` is finite, nothing but zeros is written.
extern "C" __global__ void sampling_candidates_kernel(
    const float* logits,
    unsigned int cols,
    const unsigned int* skip,
    const unsigned int* always,
    unsigned int always_count,
    const unsigned int* best,
    float margin,
    unsigned int limit,
    unsigned int* out
) {
    unsigned int ordered = *best;
    if (ordered == 0) {
        return;
    }
    float maximum =
        __uint_as_float((ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered);
    float cut = maximum - margin;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[1] = __float_as_uint(cut);
    }
    unsigned int* pairs = out + 2 + always_count;
    // `always` holds distinct columns, so it is no longer than the row.
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < cols;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        if (i < always_count) {
            out[2 + i] = __float_as_uint(logits[always[i]]);
        }
        float value = logits[i];
        if (!isfinite(value) || !(value >= cut) || sampling_skipped(skip, (unsigned int)i)) {
            continue;
        }
        unsigned int at = atomicAdd(out, 1u);
        if (at < limit) {
            pairs[2 * at] = (unsigned int)i;
            pairs[2 * at + 1] = __float_as_uint(value);
        }
    }
}

// One thread per (head, query_index). Recomputes each query/key dot product
// up to three times (max pass, sum-of-exp pass, output pass) instead of
// materializing a per-thread scores buffer -- correctness-first, matching
// providers/cpu::attention's masking/GQA/sliding-window semantics exactly,
// not an optimized flash-attention-style single pass.
template <typename Rows>
__device__ __forceinline__ void attention_body(
    const float* q,
    Rows k,
    Rows v,
    float* out,
    unsigned long long seq_len,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    unsigned long long q_model_dim,
    unsigned long long kv_model_dim,
    int causal,
    long long window_size, // -1 means "no window"
    unsigned long long query_position_offset,
    float score_scale,
    // Each head's V and output width (`attention.value_head_dimension`,
    // `head_dimension` otherwise) and the V row width.
    unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = head_count * seq_len;
    if (idx >= total) {
        return;
    }
    unsigned long long head = idx / seq_len;
    unsigned long long query_index = idx % seq_len;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long kv_head = head / group_size;
    unsigned long long q_offset = head * head_dimension;
    unsigned long long kv_offset = kv_head * head_dimension;
    // The factor on QK^T: `score_scale` when the node sets one
    // (`attention.scale`), else 1/sqrt(head_dimension).
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset + query_index;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }

    const float* q_row = q + query_index * q_model_dim + q_offset;

    float max_value = neg_inf();
    for (unsigned long long key_index = key_lower; key_index < key_upper; key_index++) {
        Rows k_row = k + key_index * kv_model_dim + kv_offset;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dimension; d++) {
            dot += q_row[d] * k_row[d];
        }
        max_value = fmaxf(max_value, dot * scale);
    }

    float sum = 0.0f;
    for (unsigned long long key_index = key_lower; key_index < key_upper; key_index++) {
        Rows k_row = k + key_index * kv_model_dim + kv_offset;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dimension; d++) {
            dot += q_row[d] * k_row[d];
        }
        sum += expf(dot * scale - max_value);
    }

    float* out_row = out + (query_index * head_count + head) * value_dimension;
    for (unsigned long long d = 0; d < value_dimension; d++) {
        out_row[d] = 0.0f;
    }
    for (unsigned long long key_index = key_lower; key_index < key_upper; key_index++) {
        Rows k_row = k + key_index * kv_model_dim + kv_offset;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dimension; d++) {
            dot += q_row[d] * k_row[d];
        }
        float weight = expf(dot * scale - max_value) / sum;
        Rows v_row = v + key_index * v_model_dim + kv_head * value_dimension;
        for (unsigned long long d = 0; d < value_dimension; d++) {
            out_row[d] += weight * v_row[d];
        }
    }
}

extern "C" __global__ void attention_kernel(
    const float* q, const float* k, const float* v, float* out,
    unsigned long long seq_len, unsigned long long kv_seq_len,
    unsigned long long head_count, unsigned long long kv_head_count,
    unsigned long long head_dimension, unsigned long long q_model_dim,
    unsigned long long kv_model_dim, int causal, long long window_size,
    unsigned long long query_position_offset, float score_scale,
    unsigned long long value_dimension, unsigned long long v_model_dim
) {
    attention_body(
        q, k, v, out, seq_len, kv_seq_len, head_count, kv_head_count,
        head_dimension, q_model_dim, kv_model_dim, causal, window_size,
        query_position_offset, score_scale, value_dimension, v_model_dim);
}
// Over bfloat16 K and V.
extern "C" __global__ void attention_bf16_kernel(
    const float* q, const unsigned short* k, const unsigned short* v, float* out,
    unsigned long long seq_len, unsigned long long kv_seq_len,
    unsigned long long head_count, unsigned long long kv_head_count,
    unsigned long long head_dimension, unsigned long long q_model_dim,
    unsigned long long kv_model_dim, int causal, long long window_size,
    unsigned long long query_position_offset, float score_scale,
    unsigned long long value_dimension, unsigned long long v_model_dim
) {
    attention_body(
        q, Bf16Rows{k}, Bf16Rows{v}, out, seq_len, kv_seq_len, head_count,
        kv_head_count, head_dimension, q_model_dim, kv_model_dim, causal,
        window_size, query_position_offset, score_scale, value_dimension,
        v_model_dim);
}

// One block of ATTENTION_THREADS threads per (head, query): the same
// masking, scaling and softmax as `attention_kernel`, with each q.k score
// computed once (keys spread over the threads) and kept in dynamic shared
// memory, the softmax max and sum combined by fixed-order tree reductions
// (deterministic), and each output dimension accumulated by its own thread
// over coalesced V reads. Shared memory holds `head_dimension` floats of
// q, ATTENTION_THREADS reduction slots and `kv_seq_len` scores; callers
// fall back to `attention_kernel` when that does not fit.
#define ATTENTION_THREADS 128
template <typename Rows>
__device__ __forceinline__ void attention_block_body(
    const float* q,
    Rows k,
    Rows v,
    float* out,
    unsigned long long seq_len,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    unsigned long long q_model_dim,
    unsigned long long kv_model_dim,
    int causal,
    long long window_size, // -1 means "no window"
    unsigned long long query_position_offset,
    // A captured step's replay offset, added to the key count and the
    // query position; null outside a capture.
    const unsigned long long* step_offset,
    float score_scale,
    // As `attention_kernel`.
    unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    extern __shared__ float block_shared[];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    float* q_shared = block_shared;
    float* reduce = block_shared + head_dimension;
    float* scores = reduce + ATTENTION_THREADS;
    unsigned long long idx = blockIdx.x;
    if (idx >= head_count * seq_len) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned long long head = idx / seq_len;
    unsigned long long query_index = idx % seq_len;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long kv_head = head / group_size;
    unsigned long long q_offset = head * head_dimension;
    unsigned long long kv_offset = kv_head * head_dimension;
    // The factor on QK^T: `score_scale` when the node sets one
    // (`attention.scale`), else 1/sqrt(head_dimension).
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset + query_index;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long key_count = key_upper - key_lower;

    const float* q_row = q + query_index * q_model_dim + q_offset;
    for (unsigned long long d = tid; d < head_dimension; d += ATTENTION_THREADS) {
        q_shared[d] = q_row[d];
    }
    __syncthreads();

    float local_max = neg_inf();
    for (unsigned long long j = tid; j < key_count; j += ATTENTION_THREADS) {
        Rows k_row = k + (key_lower + j) * kv_model_dim + kv_offset;
        float dot = 0.0f;
        for (unsigned long long d = 0; d < head_dimension; d++) {
            dot += q_shared[d] * k_row[d];
        }
        float score = dot * scale;
        scores[j] = score;
        local_max = fmaxf(local_max, score);
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = ATTENTION_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    float max_value = reduce[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (unsigned long long j = tid; j < key_count; j += ATTENTION_THREADS) {
        float weight = expf(scores[j] - max_value);
        scores[j] = weight;
        local_sum += weight;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = ATTENTION_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        __syncthreads();
    }
    float sum = reduce[0];
    // Normalized before weighting V, as `attention_kernel` does: summing
    // unnormalized weights times large finite V values could overflow
    // where the normalized result is representable.
    for (unsigned long long j = tid; j < key_count; j += ATTENTION_THREADS) {
        scores[j] = scores[j] / sum;
    }
    __syncthreads();

    // No key admitted (an empty window) leaves every output zero, as
    // `attention_kernel`.
    float* out_row = out + (query_index * head_count + head) * value_dimension;
    unsigned long long v_offset = kv_head * value_dimension;
    for (unsigned long long d = tid; d < value_dimension; d += ATTENTION_THREADS) {
        float acc = 0.0f;
        for (unsigned long long j = 0; j < key_count; j++) {
            acc += scores[j] * v[(key_lower + j) * v_model_dim + v_offset + d];
        }
        out_row[d] = acc;
    }
}

extern "C" __global__ void attention_block_kernel(
    const float* q, const float* k, const float* v, float* out,
    unsigned long long seq_len, unsigned long long kv_seq_len,
    unsigned long long head_count, unsigned long long kv_head_count,
    unsigned long long head_dimension, unsigned long long q_model_dim,
    unsigned long long kv_model_dim, int causal, long long window_size,
    unsigned long long query_position_offset,
    const unsigned long long* step_offset, float score_scale,
    unsigned long long value_dimension, unsigned long long v_model_dim
) {
    attention_block_body(
        q, k, v, out, seq_len, kv_seq_len, head_count, kv_head_count,
        head_dimension, q_model_dim, kv_model_dim, causal, window_size,
        query_position_offset, step_offset, score_scale, value_dimension,
        v_model_dim);
}
// Over bfloat16 K and V.
extern "C" __global__ void attention_block_bf16_kernel(
    const float* q, const unsigned short* k, const unsigned short* v, float* out,
    unsigned long long seq_len, unsigned long long kv_seq_len,
    unsigned long long head_count, unsigned long long kv_head_count,
    unsigned long long head_dimension, unsigned long long q_model_dim,
    unsigned long long kv_model_dim, int causal, long long window_size,
    unsigned long long query_position_offset,
    const unsigned long long* step_offset, float score_scale,
    unsigned long long value_dimension, unsigned long long v_model_dim
) {
    attention_block_body(
        q, Bf16Rows{k}, Bf16Rows{v}, out, seq_len, kv_seq_len, head_count,
        kv_head_count, head_dimension, q_model_dim, kv_model_dim, causal,
        window_size, query_position_offset, step_offset, score_scale,
        value_dimension, v_model_dim);
}

// Prefill attention, tiled: block (query tile, head) serves
// ATTENTION_TILE_QUERIES queries of one head with 4 threads each (thread
// `part` of a query owns head dimensions part, part + 4, ...: PART of them,
// a compile-time count so a query's q and output stay in registers). K and
// V rows are staged through shared memory one tile of `key_tile` keys at a
// time, so every tile is read once per query tile. Keys are taken
// ATTENTION_SUB_KEYS at a time: their scores, their max and their
// normalized weighted mean of V are computed together, then merged into the
// query's running max, sum and mean of V, each weighted by its share of the
// softmax mass. The mean never leaves the V rows' range (large finite values
// stay finite). A query's 4 partial dot products are added with a fixed
// butterfly and its keys are visited in order: deterministic.
// V rows may be narrower than K's (`value_head_dimension`,
// `express-latent-attention-forms`): a thread then owns VPART value
// dimensions, and V rows and the output are `4 * VPART` wide per head.
#define ATTENTION_TILE_QUERIES 64
#define ATTENTION_SUB_KEYS 16
template <int PART, int VPART, typename Rows>
__device__ __forceinline__ void attention_tiled(
    const float* q,
    Rows k,
    Rows v,
    float* out,
    unsigned long long seq_len,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long q_model_dim,
    unsigned long long kv_model_dim,
    int causal,
    long long window_size,
    unsigned long long query_position_offset,
    unsigned int key_tile,
    float score_scale
) {
    extern __shared__ float tiles[];
    const unsigned int head_dimension = 4 * PART;
    const unsigned int value_dimension = 4 * VPART;
    float* k_tile = tiles;
    float* v_tile = tiles + key_tile * head_dimension;
    unsigned int tid = threadIdx.x;
    unsigned int part = tid & 3;
    unsigned long long head = blockIdx.y;
    unsigned long long tile_first = (unsigned long long)blockIdx.x * ATTENTION_TILE_QUERIES;
    unsigned long long query_index = tile_first + (tid >> 2);
    bool active = query_index < seq_len;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long q_offset = head * head_dimension;
    unsigned long long kv_offset = (head / group_size) * head_dimension;
    // V rows hold kv_head_count heads of value_dimension, output rows
    // head_count of them (q_model_dim and kv_model_dim when they match).
    unsigned long long v_model_dim = kv_head_count * value_dimension;
    unsigned long long v_offset = (head / group_size) * value_dimension;
    unsigned long long out_model_dim = head_count * value_dimension;
    unsigned long long out_offset = head * value_dimension;
    // The factor on QK^T: `score_scale` when the node sets one
    // (`attention.scale`), else 1/sqrt(head_dimension).
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long last_query = tile_first + ATTENTION_TILE_QUERIES - 1;
    if (last_query >= seq_len) {
        last_query = seq_len - 1;
    }
    unsigned long long tile_upper = causal ? (query_position_offset + last_query + 1) : kv_seq_len;
    unsigned long long tile_lower = 0;
    unsigned long long key_lower = 0;
    unsigned long long query_position = query_position_offset + (active ? query_index : last_query);
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
        unsigned long long first_position = query_position_offset + tile_first;
        tile_lower = first_position > back ? first_position - back : 0;
    }

    float q_part[PART];
    float acc[VPART];
#pragma unroll
    for (int i = 0; i < PART; i++) {
        q_part[i] = active ? q[query_index * q_model_dim + q_offset + part + 4 * i] * scale : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < VPART; i++) {
        acc[i] = 0.0f;
    }
    float max_value = neg_inf();
    float sum = 0.0f;

    for (unsigned long long tile = tile_lower; tile < tile_upper; tile += key_tile) {
        unsigned int tile_keys = (unsigned int)(tile_upper - tile < key_tile ? tile_upper - tile : key_tile);
        __syncthreads();
        for (unsigned int index = tid; index < tile_keys * head_dimension; index += blockDim.x) {
            unsigned int row = index / head_dimension;
            unsigned int d = index % head_dimension;
            k_tile[index] = k[(tile + row) * kv_model_dim + kv_offset + d];
        }
        for (unsigned int index = tid; index < tile_keys * value_dimension; index += blockDim.x) {
            unsigned int row = index / value_dimension;
            unsigned int d = index % value_dimension;
            v_tile[index] = v[(tile + row) * v_model_dim + v_offset + d];
        }
        __syncthreads();
        for (unsigned int sub = 0; sub < tile_keys; sub += ATTENTION_SUB_KEYS) {
            float scores[ATTENTION_SUB_KEYS];
            float sub_max = neg_inf();
#pragma unroll
            for (int j = 0; j < ATTENTION_SUB_KEYS; j++) {
                unsigned int row = sub + j;
                float dot = 0.0f;
                if (row < tile_keys) {
                    const float* k_row = k_tile + row * head_dimension + part;
#pragma unroll
                    for (int i = 0; i < PART; i++) {
                        dot += q_part[i] * k_row[4 * i];
                    }
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                unsigned long long key = tile + row;
                bool admitted = active && row < tile_keys && key >= key_lower && key < key_upper;
                scores[j] = admitted ? dot : neg_inf();
                sub_max = fmaxf(sub_max, scores[j]);
            }
            if (sub_max == neg_inf()) {
                continue;
            }
            float sub_sum = 0.0f;
#pragma unroll
            for (int j = 0; j < ATTENTION_SUB_KEYS; j++) {
                scores[j] = expf(scores[j] - sub_max);
                sub_sum += scores[j];
            }
            float sub_mean[VPART];
#pragma unroll
            for (int i = 0; i < VPART; i++) {
                sub_mean[i] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < ATTENTION_SUB_KEYS; j++) {
                float weight = scores[j] / sub_sum;
                if (weight != 0.0f) {
                    const float* v_row = v_tile + (sub + j) * value_dimension + part;
#pragma unroll
                    for (int i = 0; i < VPART; i++) {
                        sub_mean[i] += weight * v_row[4 * i];
                    }
                }
            }
            float new_max = fmaxf(max_value, sub_max);
            float kept = sum > 0.0f ? sum * expf(max_value - new_max) : 0.0f;
            float added = sub_sum * expf(sub_max - new_max);
            sum = kept + added;
            float keep = kept / sum;
            float take = added / sum;
#pragma unroll
            for (int i = 0; i < VPART; i++) {
                acc[i] = acc[i] * keep + sub_mean[i] * take;
            }
            max_value = new_max;
        }
    }
    if (active) {
        // No key admitted (an empty window) leaves the output zero.
#pragma unroll
        for (int i = 0; i < VPART; i++) {
            out[query_index * out_model_dim + out_offset + part + 4 * i] = sum > 0.0f ? acc[i] : 0.0f;
        }
    }
}

#define ATTENTION_TILED_KERNEL(PART) ATTENTION_TILED_VALUED_KERNEL(PART, PART, PART)
#define ATTENTION_TILED_VALUED_KERNEL(NAME, PART, VPART)                          \
    ATTENTION_TILED_ROWS_KERNEL(attention_tiled_##NAME##_kernel, PART, VPART,     \
        const float*, const float*)                                               \
    ATTENTION_TILED_ROWS_KERNEL(attention_tiled_##NAME##_bf16_kernel, PART, VPART, \
        const unsigned short*, Bf16Rows)
#define ATTENTION_TILED_ROWS_KERNEL(KERNEL, PART, VPART, STORED, ROWS)            \
extern "C" __global__ void KERNEL(                                                \
    const float* q, STORED k, STORED v, float* out,                               \
    unsigned long long seq_len, unsigned long long kv_seq_len,                    \
    unsigned long long head_count, unsigned long long kv_head_count,              \
    unsigned long long q_model_dim, unsigned long long kv_model_dim,              \
    int causal, long long window_size,                                            \
    unsigned long long query_position_offset, unsigned int key_tile,             \
    float score_scale) {                                                          \
    typedef ROWS Rows;                                                            \
    attention_tiled<PART, VPART>(q, Rows{k}, Rows{v}, out, seq_len, kv_seq_len,   \
        head_count, kv_head_count, q_model_dim, kv_model_dim, causal,             \
        window_size, query_position_offset, key_tile, score_scale);               \
}
ATTENTION_TILED_KERNEL(1)
ATTENTION_TILED_KERNEL(2)
ATTENTION_TILED_KERNEL(4)
ATTENTION_TILED_KERNEL(8)
ATTENTION_TILED_KERNEL(16)
ATTENTION_TILED_KERNEL(24)
ATTENTION_TILED_KERNEL(32)
// 192-dimension keys, 128-dimension values (an expanded latent attention).
ATTENTION_TILED_VALUED_KERNEL(48_32, 48, 32)

// Split-key attention for one query row (a decode step). The keys a query
// admits are cut into chunks of ATTENTION_CHUNK_KEYS from its first admitted
// key; block (chunk, head) computes that chunk's softmax max, its sum of
// exponentials and its normalized weighted sum of V into `partial`
// (head_dimension + 2 floats per (head, chunk)). A chunk past the admitted
// keys writes an empty partial. `attention_combine_kernel` then merges the
// chunks of each head in chunk order, so the result does not depend on
// block scheduling. Each warp scores one key at a time, its lanes reading
// consecutive elements of the K row and adding their products with a
// fixed butterfly.
#define ATTENTION_CHUNK_KEYS 128
#define ATTENTION_SPLIT_THREADS 128
template <typename KRows, typename VRows>
__device__ __forceinline__ void attention_split_body(
    const float* q,
    KRows k,
    VRows v,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    unsigned long long q_model_dim,
    unsigned long long kv_model_dim,
    int causal,
    long long window_size, // -1 means "no window"
    unsigned long long query_position_offset,
    unsigned long long chunks,
    const unsigned long long* step_offset,
    float score_scale,
    // Each head's V width (its partial holds `value_dimension + 2` floats)
    // and the V row width, as `attention_kernel`.
    unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    __shared__ float scores[ATTENTION_CHUNK_KEYS];
    __shared__ float reduce[ATTENTION_SPLIT_THREADS];
    extern __shared__ float q_shared[];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long chunk = blockIdx.x;
    unsigned long long head = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long kv_offset = (head / group_size) * head_dimension;
    // The factor on QK^T: `score_scale` when the node sets one
    // (`attention.scale`), else 1/sqrt(head_dimension).
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long first = key_lower + chunk * ATTENTION_CHUNK_KEYS;
    unsigned long long last = first + ATTENTION_CHUNK_KEYS;
    if (last > key_upper) {
        last = key_upper;
    }
    float* out = partial + (head * chunks + chunk) * (value_dimension + 2);
    if (first >= last) {
        for (unsigned long long d = tid; d < value_dimension; d += ATTENTION_SPLIT_THREADS) {
            out[d] = 0.0f;
        }
        if (tid == 0) {
            out[value_dimension] = neg_inf();
            out[value_dimension + 1] = 0.0f;
        }
        return;
    }
    unsigned long long count = last - first;

    const float* q_row = q + head * head_dimension;
    for (unsigned long long d = tid; d < head_dimension; d += ATTENTION_SPLIT_THREADS) {
        q_shared[d] = q_row[d];
    }
    __syncthreads();

    for (unsigned long long j = warp; j < count; j += ATTENTION_SPLIT_THREADS / 32) {
        KRows k_row = k + (first + j) * kv_model_dim + kv_offset;
        float dot = 0.0f;
        for (unsigned long long d = lane; d < head_dimension; d += 32) {
            dot += q_shared[d] * k_row[d];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        }
        if (lane == 0) {
            scores[j] = dot * scale;
        }
    }
    __syncthreads();

    float local_max = neg_inf();
    for (unsigned long long j = tid; j < count; j += ATTENTION_SPLIT_THREADS) {
        local_max = fmaxf(local_max, scores[j]);
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = ATTENTION_SPLIT_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    float max_value = reduce[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (unsigned long long j = tid; j < count; j += ATTENTION_SPLIT_THREADS) {
        float weight = expf(scores[j] - max_value);
        scores[j] = weight;
        local_sum += weight;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = ATTENTION_SPLIT_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        __syncthreads();
    }
    float sum = reduce[0];
    // Weights normalized before they weight V, as `attention_block_kernel`:
    // a chunk's output is then a weighted mean of V rows, which cannot
    // overflow where the result is representable.
    for (unsigned long long j = tid; j < count; j += ATTENTION_SPLIT_THREADS) {
        scores[j] = scores[j] / sum;
    }
    __syncthreads();

    // Each KV head's V starts `v_model_dim / kv_head_count` values after the
    // last: its value width, or its stride when the values are each head's
    // leading `value_dimension` of a wider V head (`value_head_stride`).
    unsigned long long v_offset = (head / group_size) * (v_model_dim / kv_head_count);
    for (unsigned long long d = tid; d < value_dimension; d += ATTENTION_SPLIT_THREADS) {
        float acc = 0.0f;
        for (unsigned long long j = 0; j < count; j++) {
            acc += scores[j] * v[(first + j) * v_model_dim + v_offset + d];
        }
        out[d] = acc;
    }
    if (tid == 0) {
        out[value_dimension] = max_value;
        out[value_dimension + 1] = sum;
    }
}

extern "C" __global__ void attention_split_kernel(
    const float* q, const float* k, const float* v, float* partial,
    unsigned long long kv_seq_len, unsigned long long head_count,
    unsigned long long kv_head_count, unsigned long long head_dimension,
    unsigned long long q_model_dim, unsigned long long kv_model_dim, int causal,
    long long window_size, unsigned long long query_position_offset,
    unsigned long long chunks, const unsigned long long* step_offset,
    float score_scale, unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    attention_split_body(
        q, k, v, partial, kv_seq_len, head_count, kv_head_count, head_dimension,
        q_model_dim, kv_model_dim, causal, window_size, query_position_offset,
        chunks, step_offset, score_scale, value_dimension, v_model_dim);
}
// Over bfloat16 K and V.
extern "C" __global__ void attention_split_bf16_kernel(
    const float* q, const unsigned short* k, const unsigned short* v,
    float* partial, unsigned long long kv_seq_len, unsigned long long head_count,
    unsigned long long kv_head_count, unsigned long long head_dimension,
    unsigned long long q_model_dim, unsigned long long kv_model_dim, int causal,
    long long window_size, unsigned long long query_position_offset,
    unsigned long long chunks, const unsigned long long* step_offset,
    float score_scale, unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    attention_split_body(
        q, Bf16Rows{k}, Bf16Rows{v}, partial, kv_seq_len, head_count,
        kv_head_count, head_dimension, q_model_dim, kv_model_dim, causal,
        window_size, query_position_offset, chunks, step_offset, score_scale,
        value_dimension, v_model_dim);
}
// Over `q8_0` K and V.
extern "C" __global__ void attention_split_q8_kernel(
    const float* q, Q8Store k, Q8Store v,
    float* partial, unsigned long long kv_seq_len, unsigned long long head_count,
    unsigned long long kv_head_count, unsigned long long head_dimension,
    unsigned long long q_model_dim, unsigned long long kv_model_dim, int causal,
    long long window_size, unsigned long long query_position_offset,
    unsigned long long chunks, const unsigned long long* step_offset,
    float score_scale, unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    attention_split_body(
        q, Q8Rows{k}, Q8Rows{v}, partial, kv_seq_len, head_count,
        kv_head_count, head_dimension, q_model_dim, kv_model_dim, causal,
        window_size, query_position_offset, chunks, step_offset, score_scale,
        value_dimension, v_model_dim);
}
// Over bfloat16 K and `q8_0` V.
extern "C" __global__ void attention_split_bf16_q8_kernel(
    const float* q, const unsigned short* k, Q8Store v,
    float* partial, unsigned long long kv_seq_len, unsigned long long head_count,
    unsigned long long kv_head_count, unsigned long long head_dimension,
    unsigned long long q_model_dim, unsigned long long kv_model_dim, int causal,
    long long window_size, unsigned long long query_position_offset,
    unsigned long long chunks, const unsigned long long* step_offset,
    float score_scale, unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    attention_split_body(
        q, Bf16Rows{k}, Q8Rows{v}, partial, kv_seq_len, head_count,
        kv_head_count, head_dimension, q_model_dim, kv_model_dim, causal,
        window_size, query_position_offset, chunks, step_offset, score_scale,
        value_dimension, v_model_dim);
}
// Over bfloat16 K and `q4_0` V.
extern "C" __global__ void attention_split_bf16_q4_kernel(
    const float* q, const unsigned short* k, Q4Store v,
    float* partial, unsigned long long kv_seq_len, unsigned long long head_count,
    unsigned long long kv_head_count, unsigned long long head_dimension,
    unsigned long long q_model_dim, unsigned long long kv_model_dim, int causal,
    long long window_size, unsigned long long query_position_offset,
    unsigned long long chunks, const unsigned long long* step_offset,
    float score_scale, unsigned long long value_dimension,
    unsigned long long v_model_dim
) {
    attention_split_body(
        q, Bf16Rows{k}, Q4Rows{v}, partial, kv_seq_len, head_count,
        kv_head_count, head_dimension, q_model_dim, kv_model_dim, causal,
        window_size, query_position_offset, chunks, step_offset, score_scale,
        value_dimension, v_model_dim);
}

// Split-key attention for one query row, all query heads of one KV head
// together (grouped-query attention, 64- or 128-dimension heads, at most
// ATTENTION_GQA_MAX_GROUP query heads per KV head). Block (chunk, kv_head)
// stages one chunk of K and V rows once, scores them for every query head of
// the group, and writes each head's partial in `attention_split_kernel`'s
// layout, so `attention_combine_kernel` merges them unchanged. Weights are
// normalized within the chunk before they weight V, as there.
#define ATTENTION_GQA_MAX_GROUP 8
#define ATTENTION_GQA_THREADS 128

// One chunk's K and V rows as a block keeps them in shared memory: in the
// store's own format. A block waits on its loads longer than it computes, so
// what counts is how many run at once, and a multiprocessor of an RTX 3060
// has 100 KB of shared memory for them all. Each thread loads eight or
// sixteen bytes at a time. Rows past `count` are zeros.
//
// K rows are padded, so that a warp's keys spread over the banks.
template <int D, int KEYS> struct StagedF32 {
    typedef const float* KRows;
    typedef const float* VRows;
    float k[KEYS][D + 4];
    float v[KEYS][D];
    __device__ __forceinline__ void load(
        KRows k_rows, VRows v_rows, unsigned long long width, unsigned int count
    ) {
        float4 zero;
        zero.x = zero.y = zero.z = zero.w = 0.0f;
#pragma unroll 4
        for (unsigned int it = 0; it < KEYS * D / 4 / ATTENTION_GQA_THREADS; it++) {
            unsigned int e = threadIdx.x + it * ATTENTION_GQA_THREADS;
            unsigned int r = e / (D / 4);
            unsigned int d = e % (D / 4) * 4;
            unsigned long long index = (unsigned long long)r * width + d;
            *(float4*)&k[r][d] = r < count ? *(const float4*)(k_rows + index) : zero;
            *(float4*)&v[r][d] = r < count ? *(const float4*)(v_rows + index) : zero;
        }
    }
    // Values `4 * c..4 * c + 4` of key `j`.
    __device__ __forceinline__ float4 key(unsigned int j, int c) const {
        return ((const float4*)k[j])[c];
    }
    __device__ __forceinline__ float value(int j, unsigned int d) const { return v[j][d]; }
};
// Four bfloat16 values.
__device__ __forceinline__ float4 staged_bf16_four(uint2 bits) {
    float4 values;
    values.x = __uint_as_float(bits.x << 16);
    values.y = __uint_as_float(bits.x & 0xffff0000u);
    values.z = __uint_as_float(bits.y << 16);
    values.w = __uint_as_float(bits.y & 0xffff0000u);
    return values;
}
template <int D, int KEYS> struct StagedBf16 {
    typedef Bf16Rows KRows;
    typedef Bf16Rows VRows;
    unsigned short k[KEYS][D + 4];
    unsigned short v[KEYS][D];
    __device__ __forceinline__ void load(
        KRows k_rows, VRows v_rows, unsigned long long width, unsigned int count
    ) {
        uint2 zero;
        zero.x = zero.y = 0u;
#pragma unroll 8
        for (unsigned int it = 0; it < KEYS * D / 4 / ATTENTION_GQA_THREADS; it++) {
            unsigned int e = threadIdx.x + it * ATTENTION_GQA_THREADS;
            unsigned int r = e / (D / 4);
            unsigned int d = e % (D / 4) * 4;
            unsigned long long index = (unsigned long long)r * width + d;
            *(uint2*)&k[r][d] = r < count ? *(const uint2*)(k_rows.bits + index) : zero;
            *(uint2*)&v[r][d] = r < count ? *(const uint2*)(v_rows.bits + index) : zero;
        }
    }
    __device__ __forceinline__ float4 key(unsigned int j, int c) const {
        return staged_bf16_four(((const uint2*)k[j])[c]);
    }
    __device__ __forceinline__ float value(int j, unsigned int d) const {
        return __uint_as_float((unsigned int)v[j][d] << 16);
    }
};
// A code is kept as `code + 128`: with those bits as the low byte of 2^23, a
// subtraction gives the code exactly, where an integer conversion runs at an
// eighth of a multiply-add's rate.
__device__ __forceinline__ float staged_q8_code(unsigned int code) {
    return __uint_as_float(0x4b000000u | code) - 8388736.0f;
}
template <int D, int KEYS> struct StagedQ8 {
    typedef Q8Rows KRows;
    typedef Q8Rows VRows;
    unsigned int k[KEYS][D / 4 + 1];
    unsigned int v[KEYS][D / 4];
    float k_scale[KEYS][D / 32];
    float v_scale[KEYS][D / 32];
    __device__ __forceinline__ void load(
        KRows k_rows, VRows v_rows, unsigned long long width, unsigned int count
    ) {
        uint2 zero;
        zero.x = zero.y = 0u;
#pragma unroll 4
        for (unsigned int it = 0; it < KEYS * D / 8 / ATTENTION_GQA_THREADS; it++) {
            unsigned int e = threadIdx.x + it * ATTENTION_GQA_THREADS;
            unsigned int r = e / (D / 8);
            unsigned int w = e % (D / 8) * 2;
            unsigned long long index = (unsigned long long)r * width + w * 4;
            uint2 key = r < count ? *(const uint2*)(k_rows.at.codes + index) : zero;
            uint2 value = r < count ? *(const uint2*)(v_rows.at.codes + index) : zero;
            k[r][w] = key.x ^ 0x80808080u;
            k[r][w + 1] = key.y ^ 0x80808080u;
            v[r][w] = value.x ^ 0x80808080u;
            v[r][w + 1] = value.y ^ 0x80808080u;
        }
        for (unsigned int s = threadIdx.x; s < KEYS * D / 32; s += ATTENTION_GQA_THREADS) {
            unsigned int r = s / (D / 32);
            unsigned int b = s % (D / 32);
            unsigned long long index = (unsigned long long)r * (width >> 5) + b;
            k_scale[r][b] = r < count ? half_value(k_rows.at.scales[index]) : 0.0f;
            v_scale[r][b] = r < count ? half_value(v_rows.at.scales[index]) : 0.0f;
        }
    }
    __device__ __forceinline__ float4 key(unsigned int j, int c) const {
        unsigned int word = k[j][c];
        float scale = k_scale[j][c >> 3];
        float4 values;
        values.x = scale * (__uint_as_float(__byte_perm(word, 0x4b000000u, 0x7650)) - 8388736.0f);
        values.y = scale * (__uint_as_float(__byte_perm(word, 0x4b000000u, 0x7651)) - 8388736.0f);
        values.z = scale * (__uint_as_float(__byte_perm(word, 0x4b000000u, 0x7652)) - 8388736.0f);
        values.w = scale * (__uint_as_float(__byte_perm(word, 0x4b000000u, 0x7653)) - 8388736.0f);
        return values;
    }
    __device__ __forceinline__ float value(int j, unsigned int d) const {
        float code = staged_q8_code(((const unsigned char*)v[j])[d]);
        return v_scale[j][d >> 5] * code;
    }
};

// bfloat16 K beside `q8_0` V: K takes the bits it needs, V the fewest.
template <int D, int KEYS> struct StagedBf16Q8 {
    typedef Bf16Rows KRows;
    typedef Q8Rows VRows;
    unsigned short k[KEYS][D + 4];
    unsigned int v[KEYS][D / 4];
    float v_scale[KEYS][D / 32];
    __device__ __forceinline__ void load(
        KRows k_rows, VRows v_rows, unsigned long long width, unsigned int count
    ) {
        uint4 zeros;
        zeros.x = zeros.y = zeros.z = zeros.w = 0u;
        uint2 zero;
        zero.x = zero.y = 0u;
#pragma unroll 4
        for (unsigned int it = 0; it < KEYS * D / 8 / ATTENTION_GQA_THREADS; it++) {
            unsigned int e = threadIdx.x + it * ATTENTION_GQA_THREADS;
            unsigned int r = e / (D / 8);
            unsigned int d = e % (D / 8) * 8;
            unsigned long long index = (unsigned long long)r * width + d;
            uint4 key = r < count ? *(const uint4*)(k_rows.bits + index) : zeros;
            uint2 value = r < count ? *(const uint2*)(v_rows.at.codes + index) : zero;
            // A padded K row starts at a multiple of eight bytes, not of sixteen.
            uint2 half;
            half.x = key.x;
            half.y = key.y;
            *(uint2*)&k[r][d] = half;
            half.x = key.z;
            half.y = key.w;
            *(uint2*)&k[r][d + 4] = half;
            v[r][d / 4] = value.x ^ 0x80808080u;
            v[r][d / 4 + 1] = value.y ^ 0x80808080u;
        }
        for (unsigned int s = threadIdx.x; s < KEYS * D / 32; s += ATTENTION_GQA_THREADS) {
            unsigned int r = s / (D / 32);
            unsigned int b = s % (D / 32);
            v_scale[r][b] = r < count
                ? half_value(v_rows.at.scales[(unsigned long long)r * (width >> 5) + b])
                : 0.0f;
        }
    }
    __device__ __forceinline__ float4 key(unsigned int j, int c) const {
        return staged_bf16_four(((const uint2*)k[j])[c]);
    }
    __device__ __forceinline__ float value(int j, unsigned int d) const {
        float code = staged_q8_code(((const unsigned char*)v[j])[d]);
        return v_scale[j][d >> 5] * code;
    }
};

// bfloat16 K beside `q4_0` V: half the bytes of a `q8_0` V.
template <int D, int KEYS> struct StagedBf16Q4 {
    typedef Bf16Rows KRows;
    typedef Q4Rows VRows;
    unsigned short k[KEYS][D + 4];
    unsigned int v[KEYS][D / 8];
    float v_scale[KEYS][D / 32];
    __device__ __forceinline__ void load(
        KRows k_rows, VRows v_rows, unsigned long long width, unsigned int count
    ) {
        uint2 zero;
        zero.x = zero.y = 0u;
#pragma unroll 8
        for (unsigned int it = 0; it < KEYS * D / 4 / ATTENTION_GQA_THREADS; it++) {
            unsigned int e = threadIdx.x + it * ATTENTION_GQA_THREADS;
            unsigned int r = e / (D / 4);
            unsigned int d = e % (D / 4) * 4;
            unsigned long long index = (unsigned long long)r * width + d;
            *(uint2*)&k[r][d] = r < count ? *(const uint2*)(k_rows.bits + index) : zero;
        }
        // Sixteen codes at a time. A code of 8 is a zero.
        zero.x = zero.y = 0x88888888u;
#pragma unroll 2
        for (unsigned int it = 0; it < KEYS * D / 16 / ATTENTION_GQA_THREADS; it++) {
            unsigned int e = threadIdx.x + it * ATTENTION_GQA_THREADS;
            unsigned int r = e / (D / 16);
            unsigned int w = e % (D / 16) * 2;
            unsigned long long index = (unsigned long long)r * (width / 2) + w * 4;
            *(uint2*)&v[r][w] = r < count ? *(const uint2*)(v_rows.at.codes + index) : zero;
        }
        for (unsigned int s = threadIdx.x; s < KEYS * D / 32; s += ATTENTION_GQA_THREADS) {
            unsigned int r = s / (D / 32);
            unsigned int b = s % (D / 32);
            v_scale[r][b] = r < count
                ? half_value(v_rows.at.scales[(unsigned long long)r * (width >> 5) + b])
                : 0.0f;
        }
    }
    __device__ __forceinline__ float4 key(unsigned int j, int c) const {
        return staged_bf16_four(((const uint2*)k[j])[c]);
    }
    __device__ __forceinline__ float value(int j, unsigned int d) const {
        // Values `b` and `b + 16` of a block of 32 share its byte `b`.
        unsigned int byte = ((const unsigned char*)v[j])[(d >> 5) * 16 + (d & 15u)];
        unsigned int code = (byte >> ((d & 16u) >> 2)) & 15u;
        // `code - 8`, exactly, as `staged_q8_code` subtracts 128.
        return v_scale[j][d >> 5] * (__uint_as_float(0x4b000000u | code) - 8388616.0f);
    }
};

// GROUP (4 or 8) is the most query heads a KV head may have: with 4, no thread
// works for a head that is not there.
template <int D, int KEYS, int GROUP, typename Staged>
__device__ __forceinline__ void attention_split_gqa_body(
    const float* q,
    typename Staged::KRows k,
    typename Staged::VRows v,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long kv_model_dim,
    int causal,
    long long window_size, // -1 means "no window"
    unsigned long long query_position_offset,
    unsigned long long chunks,
    const unsigned long long* step_offset,
    float score_scale
) {
    // The weights are key-major, the group's heads contiguous, so a thread
    // loads several heads' weights of a key at once
    // (`speed-up-decode-attention-on-codes`, decision 5).
    __shared__ __align__(16) Staged rows;
    __shared__ __align__(16) float q_s[GROUP][D];
    __shared__ __align__(16) float p_s[KEYS][GROUP];
    __shared__ float stats[GROUP][2];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long chunk = blockIdx.x;
    unsigned long long kv_head = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned int group = (unsigned int)(head_count / kv_head_count);
    unsigned long long first_head = kv_head * group;
    unsigned long long kv_offset = kv_head * D;
    // The factor on QK^T: `score_scale` when the node sets one
    // (`attention.scale`), else 1/sqrt(D).
    // 1/sqrt(D) is correctly rounded (exact for 64 dimensions).
    const float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)D);

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long first = key_lower + chunk * KEYS;
    unsigned long long last = first + KEYS;
    if (last > key_upper) {
        last = key_upper;
    }
    if (first >= last) {
        for (unsigned int e = tid; e < group * (D + 2); e += ATTENTION_GQA_THREADS) {
            unsigned int g = e / (D + 2);
            unsigned int d = e % (D + 2);
            float* out = partial + ((first_head + g) * chunks + chunk) * (D + 2);
            out[d] = d == D ? neg_inf() : 0.0f;
        }
        return;
    }
    unsigned int count = (unsigned int)(last - first);

    rows.load(
        k + (first * kv_model_dim + kv_offset), v + (first * kv_model_dim + kv_offset),
        kv_model_dim, count);
    for (unsigned int e = tid; e < group * D; e += ATTENTION_GQA_THREADS) {
        q_s[e / D][e % D] = q[first_head * D + e];
    }
    __syncthreads();

    // Scores: thread (j, h) takes key j against SCORE_HEADS heads from
    // h * SCORE_HEADS on, each float4 of the key's row feeding every head
    // (a warp's threads share their heads, so the queries' loads are
    // broadcasts). Each dot product is summed in the order of the
    // dimensions, as one thread per (head, key) did.
    constexpr int SCORE_HEADS = GROUP * KEYS / ATTENTION_GQA_THREADS;
    {
        unsigned int j = tid % KEYS;
        unsigned int first_score_head = (tid / KEYS) * SCORE_HEADS;
        float dot[SCORE_HEADS];
#pragma unroll
        for (int h = 0; h < SCORE_HEADS; h++) {
            dot[h] = 0.0f;
        }
#pragma unroll 8
        for (int c = 0; c < D / 4; c++) {
            float4 key = rows.key(j, c);
#pragma unroll
            for (int h = 0; h < SCORE_HEADS; h++) {
                float4 query = ((const float4*)q_s[first_score_head + h])[c];
                dot[h] = fmaf(query.x, key.x, dot[h]);
                dot[h] = fmaf(query.y, key.y, dot[h]);
                dot[h] = fmaf(query.z, key.z, dot[h]);
                dot[h] = fmaf(query.w, key.w, dot[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < SCORE_HEADS; h++) {
            unsigned int g = first_score_head + h;
            if (g < group) {
                p_s[j][g] = j < count ? dot[h] * scale : neg_inf();
            }
        }
    }
    __syncthreads();

    // Softmax per head: a warp per head, KEYS / 32 keys per lane.
    for (unsigned int g = warp; g < group; g += ATTENTION_GQA_THREADS / 32) {
        float score[KEYS / 32];
        float max_value = neg_inf();
#pragma unroll
        for (int i = 0; i < KEYS / 32; i++) {
            score[i] = p_s[lane + 32 * i][g];
            max_value = fmaxf(max_value, score[i]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_value = fmaxf(max_value, __shfl_xor_sync(0xffffffffu, max_value, offset));
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KEYS / 32; i++) {
            score[i] = expf(score[i] - max_value);
            sum += score[i];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
#pragma unroll
        for (int i = 0; i < KEYS / 32; i++) {
            p_s[lane + 32 * i][g] = score[i] / sum;
        }
        if (lane == 0) {
            stats[g][0] = max_value;
            stats[g][1] = sum;
        }
    }
    __syncthreads();

    // Weighted sums of V: thread (d, h) takes coordinate d of VALUE_HEADS
    // heads from h * VALUE_HEADS on, each V value feeding every head. Summed
    // in key order, as one thread per (head, coordinate) did.
    constexpr int VALUE_HEADS = GROUP * D / ATTENTION_GQA_THREADS;
    {
        unsigned int d = tid % D;
        unsigned int first_value_head = (tid / D) * VALUE_HEADS;
        float acc[VALUE_HEADS];
#pragma unroll
        for (int h = 0; h < VALUE_HEADS; h++) {
            acc[h] = 0.0f;
        }
#pragma unroll 8
        for (int j = 0; j < KEYS; j++) {
            float value = rows.value(j, d);
#pragma unroll
            for (int h2 = 0; h2 < VALUE_HEADS / 2; h2++) {
                float2 weight = ((const float2*)p_s[j])[first_value_head / 2 + h2];
                acc[2 * h2] = fmaf(weight.x, value, acc[2 * h2]);
                acc[2 * h2 + 1] = fmaf(weight.y, value, acc[2 * h2 + 1]);
            }
        }
#pragma unroll
        for (int h = 0; h < VALUE_HEADS; h++) {
            unsigned int g = first_value_head + h;
            if (g < group) {
                float* out = partial + ((first_head + g) * chunks + chunk) * (D + 2);
                out[d] = acc[h];
                if (d == 0) {
                    out[D] = stats[g][0];
                    out[D + 1] = stats[g][1];
                }
            }
        }
    }
}

#define ATTENTION_GQA_KERNEL(KERNEL, D, KEYS, GROUP, KEY_ROWS, VALUE_ROWS, STAGED) \
extern "C" __global__ void KERNEL(                                                \
    const float* q, KEY_ROWS k, VALUE_ROWS v, float* partial,                     \
    unsigned long long kv_seq_len, unsigned long long head_count,                \
    unsigned long long kv_head_count, unsigned long long kv_model_dim,           \
    int causal, long long window_size, unsigned long long query_position_offset, \
    unsigned long long chunks, const unsigned long long* step_offset,            \
    float score_scale) {                                                          \
    typedef STAGED<D, KEYS> Staged;                                               \
    typedef typename Staged::KRows KRows;                                         \
    typedef typename Staged::VRows VRows;                                         \
    attention_split_gqa_body<D, KEYS, GROUP, Staged>(q, KRows{k}, VRows{v},       \
        partial, kv_seq_len, head_count, kv_head_count, kv_model_dim, causal,     \
        window_size, query_position_offset, chunks, step_offset, score_scale);    \
}

// 64-dimension heads, 64-key chunks, and 128-dimension heads, 32-key chunks,
// in groups of at most 4 and of at most 8. A block takes 36 to 38 KB of shared
// memory over f32 rows, two of them to a multiprocessor of an RTX 3060, and 19
// to 22 KB over bfloat16 ones, four or five of them, 12 to 15 KB over `q8_0`
// ones, seven or eight. Over bfloat16 K, 15 to 18 KB beside `q8_0` V, five or
// six of them, and 13 to 16 KB beside `q4_0` V, five to seven.
ATTENTION_GQA_KERNEL(attention_split_gqa64_4_kernel, 64, 64, 4, const float*, const float*, StagedF32)
ATTENTION_GQA_KERNEL(attention_split_gqa64_8_kernel, 64, 64, 8, const float*, const float*, StagedF32)
ATTENTION_GQA_KERNEL(attention_split_gqa128_4_kernel, 128, 32, 4, const float*, const float*, StagedF32)
ATTENTION_GQA_KERNEL(attention_split_gqa128_8_kernel, 128, 32, 8, const float*, const float*, StagedF32)
ATTENTION_GQA_KERNEL(attention_split_gqa64_4_bf16_kernel, 64, 64, 4, const unsigned short*, const unsigned short*, StagedBf16)
ATTENTION_GQA_KERNEL(attention_split_gqa64_8_bf16_kernel, 64, 64, 8, const unsigned short*, const unsigned short*, StagedBf16)
ATTENTION_GQA_KERNEL(attention_split_gqa128_4_bf16_kernel, 128, 32, 4, const unsigned short*, const unsigned short*, StagedBf16)
ATTENTION_GQA_KERNEL(attention_split_gqa128_8_bf16_kernel, 128, 32, 8, const unsigned short*, const unsigned short*, StagedBf16)
ATTENTION_GQA_KERNEL(attention_split_gqa64_4_q8_kernel, 64, 64, 4, Q8Store, Q8Store, StagedQ8)
ATTENTION_GQA_KERNEL(attention_split_gqa64_8_q8_kernel, 64, 64, 8, Q8Store, Q8Store, StagedQ8)
ATTENTION_GQA_KERNEL(attention_split_gqa128_4_q8_kernel, 128, 32, 4, Q8Store, Q8Store, StagedQ8)
ATTENTION_GQA_KERNEL(attention_split_gqa128_8_q8_kernel, 128, 32, 8, Q8Store, Q8Store, StagedQ8)
ATTENTION_GQA_KERNEL(attention_split_gqa64_4_bf16_q8_kernel, 64, 64, 4, const unsigned short*, Q8Store, StagedBf16Q8)
ATTENTION_GQA_KERNEL(attention_split_gqa64_8_bf16_q8_kernel, 64, 64, 8, const unsigned short*, Q8Store, StagedBf16Q8)
ATTENTION_GQA_KERNEL(attention_split_gqa128_4_bf16_q8_kernel, 128, 32, 4, const unsigned short*, Q8Store, StagedBf16Q8)
ATTENTION_GQA_KERNEL(attention_split_gqa128_8_bf16_q8_kernel, 128, 32, 8, const unsigned short*, Q8Store, StagedBf16Q8)
ATTENTION_GQA_KERNEL(attention_split_gqa64_4_bf16_q4_kernel, 64, 64, 4, const unsigned short*, Q4Store, StagedBf16Q4)
ATTENTION_GQA_KERNEL(attention_split_gqa64_8_bf16_q4_kernel, 64, 64, 8, const unsigned short*, Q4Store, StagedBf16Q4)
ATTENTION_GQA_KERNEL(attention_split_gqa128_4_bf16_q4_kernel, 128, 32, 4, const unsigned short*, Q4Store, StagedBf16Q4)
ATTENTION_GQA_KERNEL(attention_split_gqa128_8_bf16_q4_kernel, 128, 32, 8, const unsigned short*, Q4Store, StagedBf16Q4)

// Merges each head's chunks from `attention_split_kernel` (or the grouped
// `attention_split_gqa*_kernel`), in chunk order:
// out = sum_c o_c * (s_c * exp(m_c - M) / sum_c' s_c' * exp(m_c' - M)), with M the
// largest chunk max. Empty chunks are skipped; a head with no admitted key
// gets zeros. The block shares the per-chunk work: the maximum and the
// chunk weights are computed once per chunk (into dynamic shared memory,
// `chunks` floats, when they fit) instead of once per output dimension,
// and the weighted sum of each dimension is split across lanes of chunks.
extern "C" __global__ void attention_combine_kernel(
    const float* partial,
    float* out,
    unsigned long long head_count,
    unsigned long long head_dimension,
    unsigned long long chunks,
    int cache_weights
) {
    // `chunks` floats when `cache_weights`; otherwise (too many chunks for
    // shared memory) each weight is recomputed from its partial.
    extern __shared__ float chunk_weight[];
    __shared__ float reduce[1024];
    unsigned long long head = blockIdx.x;
    if (head >= head_count) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int threads = blockDim.x;
    const float* head_partial = partial + head * chunks * (head_dimension + 2);
    float local_max = neg_inf();
    for (unsigned long long c = tid; c < chunks; c += threads) {
        const float* p = head_partial + c * (head_dimension + 2);
        if (p[head_dimension + 1] > 0.0f) {
            local_max = fmaxf(local_max, p[head_dimension]);
        }
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = 1; stride < threads; stride <<= 1) {
        if (tid % (2 * stride) == 0 && tid + stride < threads) {
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    float max_value = reduce[0];
    __syncthreads();
    auto weight_of = [&](unsigned long long c) -> float {
        if (cache_weights) {
            return chunk_weight[c];
        }
        const float* p = head_partial + c * (head_dimension + 2);
        return p[head_dimension + 1] > 0.0f
            ? p[head_dimension + 1] * expf(p[head_dimension] - max_value)
            : 0.0f;
    };
    if (cache_weights) {
        for (unsigned long long c = tid; c < chunks; c += threads) {
            const float* p = head_partial + c * (head_dimension + 2);
            chunk_weight[c] = p[head_dimension + 1] > 0.0f
                ? p[head_dimension + 1] * expf(p[head_dimension] - max_value)
                : 0.0f;
        }
        __syncthreads();
    }
    // The total in chunk order (one thread: `chunks` is small next to the
    // dimensions' work).
    if (tid == 0) {
        float total = 0.0f;
        for (unsigned long long c = 0; c < chunks; c++) {
            total += weight_of(c);
        }
        reduce[0] = total;
    }
    __syncthreads();
    float total = reduce[0];
    // Thread t sums dimension t % width over every `lanes`-th chunk from
    // t / width, several loads in flight; the lanes' sums are then added in
    // lane order, so the result does not depend on scheduling.
    unsigned int lanes = threads / (unsigned int)head_dimension;
    if (lanes == 0) {
        lanes = 1;
    }
    unsigned int width = threads / lanes;
    __syncthreads();
    for (unsigned long long d0 = 0; d0 < head_dimension; d0 += width) {
        unsigned long long d = d0 + tid % width;
        unsigned int lane = tid / width;
        float acc = 0.0f;
        if (d < head_dimension && lane < lanes) {
#pragma unroll 4
            for (unsigned long long c = lane; c < chunks; c += lanes) {
                float w = weight_of(c);
                if (w > 0.0f) {
                    // Each chunk's share of the softmax mass, at most 1:
                    // the sum stays a weighted mean of V rows.
                    acc += head_partial[c * (head_dimension + 2) + d] * (w / total);
                }
            }
        }
        reduce[tid] = acc;
        __syncthreads();
        if (lane == 0 && d < head_dimension) {
            float sum = 0.0f;
            for (unsigned int l = 0; l < lanes; l++) {
                sum += reduce[l * width + tid % width];
            }
            out[head * head_dimension + d] = sum;
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Native half-precision (F16/BF16) elementwise compute
// (`add-native-cuda-half-precision-compute` Phase 2)
// ---------------------------------------------------------------------------
//
// Device-resident buffers hold real 2-byte `unsigned short` bit patterns,
// not `f32` promoted to 4 bytes -- genuine memory savings and genuine
// half-precision rounding behavior on-device, not merely a storage-format
// label. Conversion to/from `float` happens per-element inside the kernel
// via manual IEEE 754 bit manipulation (the same algorithm as this crate's
// own `half_precision.rs`, itself ported from `magnetar-runtime`'s
// exhaustively round-trip-tested original) rather than `cuda_fp16.h`/
// `cuda_bf16.h`'s `__half`/`nv_bfloat16` types and intrinsics: NVRTC's
// minimal preprocessor environment (see this file's own header comment)
// does not reliably expose those headers, and `__int_as_float`/
// `__float_as_int` are already proven to work here (`neg_inf()` above).

__device__ __forceinline__ float half_bits_to_float(unsigned short bits) {
    unsigned int sign = ((unsigned int)(bits >> 15)) << 31;
    unsigned int exponent = (unsigned int)((bits >> 10) & 0x1F);
    unsigned int mantissa = (unsigned int)(bits & 0x3FF);
    unsigned int magnitude_bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            magnitude_bits = 0;
        } else {
            unsigned int m = mantissa;
            unsigned int shift = 0;
            while ((m & 0x400) == 0) {
                m <<= 1;
                shift += 1;
            }
            m &= 0x3FF;
            unsigned int f32_exponent = 127 - 15 - shift + 1;
            magnitude_bits = (f32_exponent << 23) | (m << 13);
        }
    } else if (exponent == 0x1F) {
        magnitude_bits = (0xFFu << 23) | (mantissa << 13);
    } else {
        int f32_exponent = (int)exponent - 15 + 127;
        magnitude_bits = ((unsigned int)f32_exponent << 23) | (mantissa << 13);
    }
    return __int_as_float((int)(sign | magnitude_bits));
}

__device__ __forceinline__ unsigned short float_to_half_bits(float value) {
    unsigned int bits = (unsigned int)__float_as_int(value);
    unsigned short sign = (unsigned short)((bits >> 16) & 0x8000);
    unsigned int mantissa_f32 = bits & 0x007FFFFF;
    int exp_f32 = (int)((bits >> 23) & 0xFF);

    if (exp_f32 == 0xFF) {
        if (mantissa_f32 == 0) {
            return sign | 0x7C00;
        }
        unsigned short payload = (unsigned short)(mantissa_f32 >> 13);
        if (payload == 0) {
            payload = 1;
        }
        return sign | 0x7C00 | payload;
    }

    int unbiased = exp_f32 - 127;

    if (unbiased > 15) {
        return sign | 0x7C00;
    }

    if (unbiased < -14) {
        unsigned int significand = (exp_f32 == 0) ? mantissa_f32 : (mantissa_f32 | 0x00800000u);
        if (significand == 0) {
            return sign;
        }
        unsigned int shift = (unsigned int)(-(unbiased + 1));
        if (shift >= 32) {
            return sign;
        }
        unsigned int half = 1u << (shift - 1);
        unsigned int mask = (1u << shift) - 1;
        unsigned int truncated = significand >> shift;
        unsigned int remainder = significand & mask;
        unsigned int result = truncated;
        if (remainder > half || (remainder == half && (result & 1u) == 1u)) {
            result += 1;
        }
        return sign | (unsigned short)result;
    }

    unsigned int half = 1u << 12;
    unsigned int mask = (1u << 13) - 1;
    unsigned int truncated = mantissa_f32 >> 13;
    unsigned int remainder = mantissa_f32 & mask;
    unsigned int mantissa10 = truncated;
    if (remainder > half || (remainder == half && (mantissa10 & 1u) == 1u)) {
        mantissa10 += 1;
    }
    unsigned int exp16 = (unsigned int)(unbiased + 15);
    if (mantissa10 == 0x400) {
        unsigned int new_exp = exp16 + 1;
        if (new_exp >= 0x1F) {
            return sign | 0x7C00;
        }
        return sign | (unsigned short)(new_exp << 10);
    }
    return sign | (unsigned short)((exp16 << 10) | mantissa10);
}

__device__ __forceinline__ unsigned short float_to_bf16_bits(float value) {
    unsigned int bits = (unsigned int)__float_as_int(value);
    unsigned int exp_f32 = (bits >> 23) & 0xFF;
    unsigned int mantissa_f32 = bits & 0x007FFFFF;
    if (exp_f32 == 0xFF && mantissa_f32 != 0) {
        unsigned short sign = (unsigned short)((bits >> 16) & 0x8000);
        unsigned short mantissa7 = (unsigned short)((bits >> 16) & 0x7F);
        if (mantissa7 == 0) {
            mantissa7 = 0x40;
        }
        return sign | 0x7F80 | mantissa7;
    }
    unsigned int rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    unsigned int rounded = bits + rounding_bias;
    return (unsigned short)(rounded >> 16);
}

extern "C" __global__ void add_f16_kernel(const unsigned short* a, const unsigned short* b, unsigned short* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = float_to_half_bits(half_bits_to_float(a[i]) + half_bits_to_float(b[i]));
    }
}

extern "C" __global__ void mul_f16_kernel(const unsigned short* a, const unsigned short* b, unsigned short* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = float_to_half_bits(half_bits_to_float(a[i]) * half_bits_to_float(b[i]));
    }
}

extern "C" __global__ void add_bf16_kernel(const unsigned short* a, const unsigned short* b, unsigned short* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = float_to_bf16_bits(bf16_bits_to_float(a[i]) + bf16_bits_to_float(b[i]));
    }
}

extern "C" __global__ void mul_bf16_kernel(const unsigned short* a, const unsigned short* b, unsigned short* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = float_to_bf16_bits(bf16_bits_to_float(a[i]) * bf16_bits_to_float(b[i]));
    }
}

// `kv-write` (`append-kv-history-in-place`): copies `n` floats of new rows
// into the store at `row_offset` rows of `width`, plus a captured step's
// replay offset when `step_offset` is not null.
extern "C" __global__ void kv_write_kernel(
    const float* rows,
    float* store,
    unsigned long long n,
    unsigned long long width,
    unsigned long long row_offset,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    unsigned long long offset = row_offset + (step_offset ? *step_offset : 0);
    store[offset * width + i] = rows[i];
}

// `kv_write_kernel` into a bfloat16 store (`quantize-kv-history`): each
// value rounded to nearest, ties to even.
extern "C" __global__ void kv_write_bf16_kernel(
    const float* rows,
    unsigned short* store,
    unsigned long long n,
    unsigned long long width,
    unsigned long long row_offset,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    unsigned long long offset = row_offset + (step_offset ? *step_offset : 0);
    store[offset * width + i] = float_to_bf16_bits(rows[i]);
}

// The first `rows` rows of a bfloat16 store, plus a captured step's offset
// when `step_offset` is not null, as f32: for a reader with no bfloat16
// Kernel. `n` covers the whole store; rows past the count are left as they
// are.
extern "C" __global__ void kv_expand_bf16_kernel(
    const unsigned short* store,
    float* out,
    unsigned long long n,
    unsigned long long width,
    unsigned long long rows,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long count = (rows + (step_offset ? *step_offset : 0)) * width;
    if (i < n && i < count) {
        out[i] = bf16_bits_to_float(store[i]);
    }
}

// `kv_write_kernel` into a `q8_0` store (`quantize-kv-history`), a thread a
// block of 32 values (`blocks` of them in `rows`), as the shared codec
// encodes it: `scale = max|x| / 127` rounded to binary16, codes
// `round(x / scale)`. A block with a value or a scale that is not finite
// stores a NaN scale, and reads back as NaN.
extern "C" __global__ void kv_write_q8_kernel(
    const float* rows,
    signed char* codes,
    unsigned short* scales,
    unsigned long long blocks,
    unsigned long long width,
    unsigned long long row_offset,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks) {
        return;
    }
    float x[32];
    float largest = 0.0f;
    bool finite = true;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        x[j] = rows[i * 32 + j];
        finite = finite && isfinite(x[j]);
        largest = fmaxf(largest, fabsf(x[j]));
    }
    unsigned short scale = 0x7E00;
    float inverse = 0.0f;
    if (finite) {
        unsigned short bits = float_to_half_bits(largest / 127.0f);
        float stored = half_value(bits);
        if (isfinite(stored)) {
            scale = bits;
            inverse = stored == 0.0f ? 0.0f : 1.0f / stored;
        } else {
            finite = false;
        }
    }
    unsigned long long offset = row_offset + (step_offset ? *step_offset : 0);
    unsigned long long block = offset * (width / 32) + i;
    scales[block] = scale;
    unsigned int* words = (unsigned int*)(codes + block * 32);
#pragma unroll
    for (int w = 0; w < 8; w++) {
        unsigned int word = 0;
#pragma unroll
        for (int b = 0; b < 4; b++) {
            float scaled = finite ? roundf(x[4 * w + b] * inverse) : 0.0f;
            int code = (int)fminf(fmaxf(scaled, -127.0f), 127.0f);
            word |= ((unsigned int)code & 0xFFu) << (8 * b);
        }
        words[w] = word;
    }
}

// `kv_write_q8_kernel` into a `q4_0` store: `scale = m / -8` rounded to
// binary16, `m` the first value of the largest magnitude, codes
// `round(x / scale + 8)`.
extern "C" __global__ void kv_write_q4_kernel(
    const float* rows,
    unsigned char* codes,
    unsigned short* scales,
    unsigned long long blocks,
    unsigned long long width,
    unsigned long long row_offset,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks) {
        return;
    }
    float x[32];
    float largest = 0.0f;
    bool finite = true;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        x[j] = rows[i * 32 + j];
        finite = finite && isfinite(x[j]);
        largest = fabsf(x[j]) > fabsf(largest) ? x[j] : largest;
    }
    unsigned short scale = 0x7E00;
    float inverse = 0.0f;
    if (finite) {
        unsigned short bits = float_to_half_bits(largest / -8.0f);
        float stored = half_value(bits);
        if (isfinite(stored)) {
            scale = bits;
            inverse = stored == 0.0f ? 0.0f : 1.0f / stored;
        }
    }
    unsigned long long offset = row_offset + (step_offset ? *step_offset : 0);
    unsigned long long block = offset * (width / 32) + i;
    scales[block] = scale;
    unsigned int* words = (unsigned int*)(codes + block * 16);
#pragma unroll
    for (int w = 0; w < 4; w++) {
        unsigned int word = 0;
#pragma unroll
        for (int b = 0; b < 8; b++) {
            // Bits 8 * j .. 8 * j + 4 hold value `4 * w + j`, the next four
            // the value sixteen further. The product and the sum round
            // apart, as the shared codec's do.
            float value = x[4 * w + b / 2 + (b & 1) * 16];
            float shifted = __fadd_rn(__fmul_rn(value, inverse), 8.0f);
            float code = finite ? fminf(fmaxf(roundf(shifted), 0.0f), 15.0f) : 0.0f;
            word |= (unsigned int)code << (4 * b);
        }
        words[w] = word;
    }
}

// `kv_expand_bf16_kernel` for a `q4_0` store.
extern "C" __global__ void kv_expand_q4_kernel(
    Q4Store store,
    float* out,
    unsigned long long n,
    unsigned long long width,
    unsigned long long rows,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long count = (rows + (step_offset ? *step_offset : 0)) * width;
    if (i < n && i < count) {
        out[i] = Q4Rows{store}[i];
    }
}

// `kv_expand_bf16_kernel` for a `q8_0` store.
extern "C" __global__ void kv_expand_q8_kernel(
    Q8Store store,
    float* out,
    unsigned long long n,
    unsigned long long width,
    unsigned long long rows,
    const unsigned long long* step_offset
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long count = (rows + (step_offset ? *step_offset : 0)) * width;
    if (i < n && i < count) {
        out[i] = Q8Rows{store}[i];
    }
}

// ---------------------------------------------------------------------------
// Packed `Q4_K` weights (`execute-direct-quantized-weights`): GGUF
// `block_q4_K` super-blocks kept as stored, 144 bytes for 256 values --
// `f16` `d` and `dmin`, twelve bytes packing eight 6-bit sub-block scales
// and mins, then 128 bytes of 4-bit quants. Within a super-block, quant
// byte `32 * c + i` (c = 0..3, i = 0..31) holds value `64 * c + i` in its
// low nibble (sub-block `2c`) and value `64 * c + 32 + i` in its high
// nibble (sub-block `2c + 1`); `value = d * scale * q - dmin * min`
// (`ggml-quants.c`'s `dequantize_row_q4_K`).

#define Q4K_BLOCK_VALUES 256
#define Q4K_BLOCK_BYTES 144

// The value of an `f16` stored at any alignment.
__device__ __forceinline__ float q4k_half(const unsigned char* bytes) {
    return half_value((unsigned short)(bytes[0] | (bytes[1] << 8)));
}

// The low (`lo`) and high (`hi`) nibbles of `word`'s four bytes as f32.
__device__ __forceinline__ void nibbles_f32(unsigned int word, float4* lo, float4* hi) {
    unsigned int upper = word >> 12;
    *lo = make_float4(
        field_f32<0, 0xFu>(word),
        field_f32<8, 0xFu>(word),
        field_f32<16, 0xFu>(word),
        field_f32<12, 0xFu>(upper)
    );
    *hi = make_float4(
        field_f32<4, 0xFu>(word),
        field_f32<12, 0xFu>(word),
        field_f32<8, 0xFu>(upper),
        field_f32<16, 0xFu>(upper)
    );
}

// Per bit: `nibbles` where `mask` is set, `high` elsewhere.
__device__ __forceinline__ unsigned int nibble_and_high(
    unsigned int nibbles, unsigned int high, unsigned int mask
) {
    return (nibbles & mask) | (high & ~mask);
}

// Adds four products to `dot` one after the other.
__device__ __forceinline__ void add_products(float& dot, const float* x, float4 q) {
    dot += x[0] * q.x;
    dot += x[1] * q.y;
    dot += x[2] * q.z;
    dot += x[3] * q.w;
}

// Sub-block `j`'s 6-bit scale and min (`ggml-quants.c`'s
// `get_scale_min_k4`).
__device__ __forceinline__ void q4k_scale_min(
    int j,
    const unsigned char* q,
    float* scale,
    float* min
) {
    if (j < 4) {
        *scale = (float)(q[j] & 63);
        *min = (float)(q[j + 4] & 63);
    } else {
        *scale = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *min = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// What a lane reading chunk `chunk` of a `Q4_K` or `Q5_K` super-block (64
// values: sub-block `2 * chunk`, then the next) applies to its two dot
// products and sums of activations.
struct Q4kScales {
    float d_lo, m_lo, d_hi, m_hi;
};

// `q4k_scale_min`'s values for both sub-blocks, times `d` and `dmin`, from one
// load of the 16-byte header. A load costs a warp one cache lookup per line
// it touches, here one per super-block of the step: byte by byte, the header
// took as many lookups as the activations.
__device__ __forceinline__ Q4kScales q4k_chunk_scales(
    const unsigned char* block, unsigned int chunk
) {
    uint4 header = *reinterpret_cast<const uint4*>(block);
    unsigned int at = 16 * (chunk & 1);
    unsigned int a = header.y >> at, b = header.z >> at, c = header.w >> at;
    bool upper = chunk >= 2;
    unsigned int scales = upper ? (c & 0x0F0Fu) | ((a >> 2) & 0x3030u) : a;
    unsigned int mins = upper ? ((c >> 4) & 0x0F0Fu) | ((b >> 2) & 0x3030u) : b;
    float d = half_value((unsigned short)(header.x & 0xFFFFu));
    float dmin = half_value((unsigned short)(header.x >> 16));
    Q4kScales result;
    result.d_lo = d * field_f32<0, 0x3Fu>(scales);
    result.m_lo = dmin * field_f32<0, 0x3Fu>(mins);
    result.d_hi = d * field_f32<8, 0x3Fu>(scales);
    result.m_hi = dmin * field_f32<8, 0x3Fu>(mins);
    return result;
}

// The logical matrix as f32, one thread per stored element: stored row r,
// stored column c, written to `out[c * stored_rows + r]` when transposed.
extern "C" __global__ void q4k_dequantize_kernel(
    const unsigned char* blocks,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    const unsigned char* block = blocks
        + (r * (stored_cols / Q4K_BLOCK_VALUES) + c / Q4K_BLOCK_VALUES) * Q4K_BLOCK_BYTES;
    unsigned int w = (unsigned int)(c % Q4K_BLOCK_VALUES);
    unsigned int chunk = w / 64;
    unsigned int within = w % 64;
    unsigned char byte = block[16 + 32 * chunk + (within % 32)];
    int sub = 2 * chunk + (within >= 32 ? 1 : 0);
    unsigned int q = within >= 32 ? (byte >> 4) : (byte & 0xF);
    float d = half_bits_to_float((unsigned short)(block[0] | (block[1] << 8)));
    float dmin = half_bits_to_float((unsigned short)(block[2] | (block[3] << 8)));
    float scale, min;
    q4k_scale_min(sub, block + 4, &scale, &min);
    float value = (d * scale) * (float)q - dmin * min;
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// Output columns one warp of `q4k_matmul_rows_kernel` computes: each
// activation load serves all of them.
#define Q4K_COLS 2

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `Q4_K` weight
// stored transposed (stored row c holds column c's `k` values, `k / 256`
// super-blocks). One warp per Q4K_COLS output columns, up to
// Q8_MATMUL_ROWS rows of `a`: each step covers four super-blocks, eight
// lanes each; a lane loads 16 quant bytes per column (32 values: 16 of
// sub-block 2c in the low nibbles, 16 of sub-block 2c + 1 in the high
// ones), the matching 32 activations once for all its columns, and
// applies each column's sub-block scales and mins.
extern "C" __global__ void q4k_matmul_rows_kernel(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * Q4K_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)Q4K_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[Q8_MATMUL_ROWS][Q4K_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        int4 packed[Q4K_COLS];
        Q4kScales scales[Q4K_COLS];
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            const unsigned char* block =
                blocks + ((col0 + column) * super_blocks + sb) * Q4K_BLOCK_BYTES;
            packed[c] = *reinterpret_cast<const int4*>(block + 16 + 32 * chunk + offset);
            scales[c] = q4k_chunk_scales(block, chunk);
        }
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float dot_lo[Q4K_COLS], dot_hi[Q4K_COLS];
#pragma unroll
                for (int c = 0; c < Q4K_COLS; c++) {
                    dot_lo[c] = 0.0f;
                    dot_hi[c] = 0.0f;
                }
                float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    float4 lo = *reinterpret_cast<const float4*>(x + j);
                    float4 hi = *reinterpret_cast<const float4*>(x + 32 + j);
                    sum_lo += lo.x + lo.y + lo.z + lo.w;
                    sum_hi += hi.x + hi.y + hi.z + hi.w;
#pragma unroll
                    for (int c = 0; c < Q4K_COLS; c++) {
                        float4 ql, qh;
                        nibbles_f32(reinterpret_cast<const unsigned int*>(&packed[c])[j / 4], &ql, &qh);
                        dot_lo[c] += lo.x * ql.x + lo.y * ql.y + lo.z * ql.z + lo.w * ql.w;
                        dot_hi[c] += hi.x * qh.x + hi.y * qh.y + hi.z * qh.z + hi.w * qh.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < Q4K_COLS; c++) {
                    acc[r][c] += scales[c].d_lo * dot_lo[c] - scales[c].m_lo * sum_lo
                        + scales[c].d_hi * dot_hi[c] - scales[c].m_hi * sum_hi;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// One packed `Q4_K` column's partial dot products for this lane's 32
// values of super-block `block` against `x` (the row of `a` at the lane's
// first value): its low-nibble half scaled by sub-block `2c`, its high one
// by `2c + 1`.
__device__ __forceinline__ float q4k_lane_dot(
    const unsigned char* block,
    unsigned int chunk,
    unsigned int offset,
    const float* x
) {
    int4 packed = *reinterpret_cast<const int4*>(block + 16 + 32 * chunk + offset);
    const unsigned int* w = reinterpret_cast<const unsigned int*>(&packed);
    Q4kScales scales = q4k_chunk_scales(block, chunk);
    float dot_lo = 0.0f, sum_lo = 0.0f, dot_hi = 0.0f, sum_hi = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
        float4 lo = *reinterpret_cast<const float4*>(x + j);
        float4 hi = *reinterpret_cast<const float4*>(x + 32 + j);
        float4 ql, qh;
        nibbles_f32(w[j / 4], &ql, &qh);
        dot_lo += lo.x * ql.x + lo.y * ql.y + lo.z * ql.z + lo.w * ql.w;
        dot_hi += hi.x * qh.x + hi.y * qh.y + hi.z * qh.z + hi.w * qh.w;
        sum_lo += lo.x + lo.y + lo.z + lo.w;
        sum_hi += hi.x + hi.y + hi.z + hi.w;
    }
    return scales.d_lo * dot_lo - scales.m_lo * sum_lo
        + scales.d_hi * dot_hi - scales.m_hi * sum_hi;
}

// `silu(a x gate) * (a x up)` for two packed `Q4_K` weights stored
// transposed: `q4k_matmul_rows_kernel`'s reading pattern over both, so a
// gated MLP's decode step writes one output and allocates nothing.
extern "C" __global__ void q4k_gated_matmul_rows_kernel(
    const float* a,
    const unsigned char* gate_blocks,
    const unsigned char* up_blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    const unsigned char* wg = gate_blocks + col * super_blocks * Q4K_BLOCK_BYTES;
    const unsigned char* wu = up_blocks + col * super_blocks * Q4K_BLOCK_BYTES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                gate_acc[r] += q4k_lane_dot(wg + sb * Q4K_BLOCK_BYTES, chunk, offset, x);
                up_acc[r] += q4k_lane_dot(wu + sb * Q4K_BLOCK_BYTES, chunk, offset, x);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset_);
            u += __shfl_xor_sync(0xffffffffu, u, offset_);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// ---------------------------------------------------------------------------
// Packed `Q6_K` weights (`execute-direct-quantized-weights`): GGUF
// `block_q6_K` super-blocks without their trailing `f16` `d`, which is
// kept as an f32 per super-block in a separate array -- 208 bytes per 256
// values, so every super-block stays 16-byte aligned: 128 bytes of low
// nibbles (`ql`), 64 bytes of high bit pairs (`qh`), sixteen signed 8-bit
// sub-block scales. In half `h` (values `128 h ..`), for `l` = 0..31,
// `ql[64 h + l]` holds values `l` (low nibble) and `l + 64` (high),
// `ql[64 h + 32 + l]` values `l + 32` and `l + 96`, and `qh[32 h + l]`
// their high bits in pairs 0-1, 2-3, 4-5, 6-7 for `l`, `l + 32`, `l + 64`,
// `l + 96`; value `l + 32 g` (g = 0..3) uses scale `8 h + l / 16 + 2 g`;
// `value = d * scale * (q - 32)` (`ggml-quants.c`'s `dequantize_row_q6_K`).

#define Q6K_BLOCK_VALUES 256
#define Q6K_BLOCK_BYTES 208

// The logical matrix as f32, one thread per stored element: stored row r,
// stored column c, written to `out[c * stored_rows + r]` when transposed.
extern "C" __global__ void q6k_dequantize_kernel(
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    unsigned long long super_block = r * (stored_cols / Q6K_BLOCK_VALUES) + c / Q6K_BLOCK_VALUES;
    const unsigned char* block = blocks + super_block * Q6K_BLOCK_BYTES;
    unsigned int w = (unsigned int)(c % Q6K_BLOCK_VALUES);
    unsigned int h = w / 128;
    unsigned int g = (w % 128) / 32;
    unsigned int l = w % 32;
    unsigned char low = block[64 * h + 32 * (g % 2) + l];
    unsigned int nibble = g < 2 ? (low & 0xF) : (low >> 4);
    unsigned int high = (block[128 + 32 * h + l] >> (2 * g)) & 3;
    int q = (int)(nibble | (high << 4)) - 32;
    float scale = (float)(signed char)block[192 + 8 * h + l / 16 + 2 * g];
    float value = (d[super_block] * scale) * (float)q;
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// Output columns one warp of `q6k_matmul_rows_kernel` computes: each
// activation load serves all of them.
#define Q6K_COLS 2

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `Q6_K` weight
// stored transposed (stored row c holds column c's `k` values, `k / 256`
// super-blocks). One warp per Q6K_COLS output columns, up to
// Q8_MATMUL_ROWS rows of `a`: each step covers four super-blocks, eight
// lanes each; a lane takes half `h` = part / 4 and `l` = 8 (part % 4) ..
// + 8, loading eight bytes each of `ql` (twice) and `qh` per column --
// 32 values in four runs of eight, each run under one sub-block scale.
extern "C" __global__ void q6k_matmul_rows_kernel(
    const float* a,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * Q6K_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)Q6K_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q6K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int l0 = 8 * (part % 4);
    float acc[Q8_MATMUL_ROWS][Q6K_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q6K_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        uint2 low_a[Q6K_COLS], low_b[Q6K_COLS], high[Q6K_COLS];
        float scale[Q6K_COLS][4];
#pragma unroll
        for (int c = 0; c < Q6K_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            const unsigned char* block = blocks + index * Q6K_BLOCK_BYTES;
            low_a[c] = *reinterpret_cast<const uint2*>(block + 64 * h + l0);
            low_b[c] = *reinterpret_cast<const uint2*>(block + 64 * h + 32 + l0);
            high[c] = *reinterpret_cast<const uint2*>(block + 128 + 32 * h + l0);
            float block_d = d[index];
            const signed char* sc =
                reinterpret_cast<const signed char*>(block + 192 + 8 * h + l0 / 16);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                scale[c][g] = block_d * (float)sc[2 * g];
            }
        }
        unsigned long long base = sb * Q6K_BLOCK_VALUES + 128 * h + l0;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float xs[4][8];
                float sums[4];
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    float4 v0 = *reinterpret_cast<const float4*>(x + 32 * g);
                    float4 v1 = *reinterpret_cast<const float4*>(x + 32 * g + 4);
                    xs[g][0] = v0.x; xs[g][1] = v0.y; xs[g][2] = v0.z; xs[g][3] = v0.w;
                    xs[g][4] = v1.x; xs[g][5] = v1.y; xs[g][6] = v1.z; xs[g][7] = v1.w;
                    sums[g] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
                }
#pragma unroll
                for (int c = 0; c < Q6K_COLS; c++) {
                    const unsigned int* wa = reinterpret_cast<const unsigned int*>(&low_a[c]);
                    const unsigned int* wb = reinterpret_cast<const unsigned int*>(&low_b[c]);
                    const unsigned int* wh = reinterpret_cast<const unsigned int*>(&high[c]);
                    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        // Each byte's bit pair for run `g` moved to its bits 4-5
                        // (a pair that leaves its byte is masked off).
                        unsigned int a4 = wa[i / 4], b4 = wb[i / 4], h4 = wh[i / 4];
                        float4 q0 = low_bits_f32<0x3Fu>(nibble_and_high(a4, h4 << 4, 0x0F0F0F0Fu));
                        float4 q1 = low_bits_f32<0x3Fu>(nibble_and_high(b4, h4 << 2, 0x0F0F0F0Fu));
                        float4 q2 = low_bits_f32<0x3Fu>(nibble_and_high(a4 >> 4, h4, 0x0F0F0F0Fu));
                        float4 q3 = low_bits_f32<0x3Fu>(nibble_and_high(b4 >> 4, h4 >> 2, 0x0F0F0F0Fu));
                        add_products(dot[0], xs[0] + i, q0);
                        add_products(dot[1], xs[1] + i, q1);
                        add_products(dot[2], xs[2] + i, q2);
                        add_products(dot[3], xs[3] + i, q3);
                    }
                    float total = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        total += scale[c][g] * (dot[g] - 32.0f * sums[g]);
                    }
                    acc[r][c] += total;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q6K_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Int8 activations (`MAGNETAR_CUDA_INT8_ACTIVATIONS=1`; by default only what
// has no f32-activation Kernel): the
// decode-step packed matmuls read `a` quantized per 32-value block to
// signed 8-bit values and one f32 scale (`ggml`'s `block_q8_1` without its
// sum), and multiply with `__dp4a` (`i8_dot4`), four byte products per
// instruction, instead of converting every weight value to f32. This
// rounds the activations, which changes greedy tokens; the f32-activation
// Kernels above are the default.

// Quantizes `blocks` consecutive 32-value blocks of `a`: one warp per
// block, `aq = round(a / d)` with `d = max |a| / 127` (0 for an all-zero
// block).
extern "C" __global__ void quantize_activations_q8_kernel(
    const float* a,
    signed char* aq,
    float* ad,
    unsigned long long blocks
) {
    unsigned long long block = (unsigned long long)blockIdx.x * blockDim.y + threadIdx.y;
    if (block >= blocks) {
        return;
    }
    unsigned int lane = threadIdx.x;
    float x = a[block * 32 + lane];
    float amax = fabsf(x);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    float d = amax / 127.0f;
    aq[block * 32 + lane] = (signed char)(amax == 0.0f ? 0 : __float2int_rn(x / d));
    if (lane == 0) {
        ad[block] = d;
    }
}

// Four signed byte products of `a` and `b` added to `c`: `__dp4a` from
// compute capability 6.1 (the module is compiled for the NVRTC default
// architecture, which may be older), else the same sum byte by byte.
__device__ __forceinline__ int i8_dot4(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
        c += (int)(signed char)(a >> i) * (int)(signed char)(b >> i);
    }
    return c;
#endif
}

// The sum of `x`'s four signed bytes.
__device__ __forceinline__ int i8_sum4(int x) {
    return i8_dot4(x, 0x01010101, 0);
}

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) as `q8_matmul_rows_kernel`
// lays it out, with `a` quantized (`aq`, one scale per 32 values in `ad`):
// each lane's sixteen weight quants meet sixteen activation bytes in four
// `__dp4a`.
extern "C" __global__ void q8_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const signed char* quants,
    const float* scales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    const signed char* w = quants + col * k;
    const float* w_scales = scales + col * (k >> 5);
    float acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        acc[r] = 0.0f;
    }
    for (unsigned long long i = (unsigned long long)lane * Q8_LANE_QUANTS; i < k;
         i += Q8_WARP_QUANTS) {
        int4 q = *reinterpret_cast<const int4*>(w + i);
        float d = w_scales[i >> 5];
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + i;
                int4 x = *reinterpret_cast<const int4*>(aq + at);
                int dot = i8_dot4(q.x, x.x, i8_dot4(q.y, x.y, i8_dot4(q.z, x.z, i8_dot4(q.w, x.w, 0))));
                acc[r] += d * ad[at >> 5] * (float)dot;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float sum = acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0 && r < (int)rows) {
            unsigned long long row = first_row + r;
            store_packed_sum(out, row, col, n, sum, addend, addend_mode);
        }
    }
}

// `q8_gated_matmul_rows_kernel` over int8 activations.
extern "C" __global__ void q8_gated_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const signed char* gate_quants,
    const float* gate_scales,
    const signed char* up_quants,
    const float* up_scales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    const signed char* wg = gate_quants + col * k;
    const signed char* wu = up_quants + col * k;
    const float* g_scales = gate_scales + col * (k >> 5);
    const float* u_scales = up_scales + col * (k >> 5);
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long i = (unsigned long long)lane * Q8_LANE_QUANTS; i < k;
         i += Q8_WARP_QUANTS) {
        int4 qg = *reinterpret_cast<const int4*>(wg + i);
        int4 qu = *reinterpret_cast<const int4*>(wu + i);
        float dg = g_scales[i >> 5];
        float du = u_scales[i >> 5];
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + i;
                int4 x = *reinterpret_cast<const int4*>(aq + at);
                float da = ad[at >> 5];
                int g = i8_dot4(qg.x, x.x, i8_dot4(qg.y, x.y, i8_dot4(qg.z, x.z, i8_dot4(qg.w, x.w, 0))));
                int u = i8_dot4(qu.x, x.x, i8_dot4(qu.y, x.y, i8_dot4(qu.z, x.z, i8_dot4(qu.w, x.w, 0))));
                gate_acc[r] += dg * da * (float)g;
                up_acc[r] += du * da * (float)u;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset);
            u += __shfl_xor_sync(0xffffffffu, u, offset);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// One packed `Q4_K` column's contribution for this lane's 32 values of a
// super-block (`q4k_matmul_rows_kernel`'s lane mapping) against int8
// activations: `xlo`/`xhi` the sixteen activation bytes of the low- and
// high-nibble values, `dlo`/`dhi` their block scales.
__device__ __forceinline__ float q4k_lane_dot_int8(
    const unsigned char* block,
    unsigned int chunk,
    int4 packed,
    int4 xlo,
    int4 xhi,
    float dlo,
    float dhi
) {
    Q4kScales scales = q4k_chunk_scales(block, chunk);
    const int* q = reinterpret_cast<const int*>(&packed);
    const int* lo = reinterpret_cast<const int*>(&xlo);
    const int* hi = reinterpret_cast<const int*>(&xhi);
    int dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        dot_lo = i8_dot4(q[j] & 0x0F0F0F0F, lo[j], dot_lo);
        dot_hi = i8_dot4((q[j] >> 4) & 0x0F0F0F0F, hi[j], dot_hi);
        sum_lo += i8_sum4(lo[j]);
        sum_hi += i8_sum4(hi[j]);
    }
    return dlo * (scales.d_lo * (float)dot_lo - scales.m_lo * (float)sum_lo)
        + dhi * (scales.d_hi * (float)dot_hi - scales.m_hi * (float)sum_hi);
}

// `q4k_matmul_rows_kernel` over int8 activations.
extern "C" __global__ void q4k_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * Q4K_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)Q4K_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[Q8_MATMUL_ROWS][Q4K_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        const unsigned char* block[Q4K_COLS];
        int4 packed[Q4K_COLS];
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            block[c] = blocks + ((col0 + column) * super_blocks + sb) * Q4K_BLOCK_BYTES;
            packed[c] = *reinterpret_cast<const int4*>(block[c] + 16 + 32 * chunk + offset);
        }
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 xlo = *reinterpret_cast<const int4*>(aq + at);
                int4 xhi = *reinterpret_cast<const int4*>(aq + at + 32);
                float dlo = ad[at >> 5];
                float dhi = ad[(at + 32) >> 5];
#pragma unroll
                for (int c = 0; c < Q4K_COLS; c++) {
                    acc[r][c] +=
                        q4k_lane_dot_int8(block[c], chunk, packed[c], xlo, xhi, dlo, dhi);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// `q4k_gated_matmul_rows_kernel` over int8 activations.
extern "C" __global__ void q4k_gated_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* gate_blocks,
    const unsigned char* up_blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    const unsigned char* wg = gate_blocks + col * super_blocks * Q4K_BLOCK_BYTES;
    const unsigned char* wu = up_blocks + col * super_blocks * Q4K_BLOCK_BYTES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        const unsigned char* bg = wg + sb * Q4K_BLOCK_BYTES;
        const unsigned char* bu = wu + sb * Q4K_BLOCK_BYTES;
        int4 pg = *reinterpret_cast<const int4*>(bg + 16 + 32 * chunk + offset);
        int4 pu = *reinterpret_cast<const int4*>(bu + 16 + 32 * chunk + offset);
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 xlo = *reinterpret_cast<const int4*>(aq + at);
                int4 xhi = *reinterpret_cast<const int4*>(aq + at + 32);
                float dlo = ad[at >> 5];
                float dhi = ad[(at + 32) >> 5];
                gate_acc[r] += q4k_lane_dot_int8(bg, chunk, pg, xlo, xhi, dlo, dhi);
                up_acc[r] += q4k_lane_dot_int8(bu, chunk, pu, xlo, xhi, dlo, dhi);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset_);
            u += __shfl_xor_sync(0xffffffffu, u, offset_);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// `q6k_matmul_rows_kernel` over int8 activations: each of the lane's four
// runs of eight values is two `__dp4a` against its eight activation bytes,
// the -32 offset applied through their sum.
extern "C" __global__ void q6k_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * Q6K_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)Q6K_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q6K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int l0 = 8 * (part % 4);
    float acc[Q8_MATMUL_ROWS][Q6K_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q6K_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        // Each column's 32 six-bit quants as eight words of four bytes:
        // run g in words 2g and 2g + 1.
        int q[Q6K_COLS][8];
        float scale[Q6K_COLS][4];
#pragma unroll
        for (int c = 0; c < Q6K_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            const unsigned char* block = blocks + index * Q6K_BLOCK_BYTES;
            uint2 la = *reinterpret_cast<const uint2*>(block + 64 * h + l0);
            uint2 lb = *reinterpret_cast<const uint2*>(block + 64 * h + 32 + l0);
            uint2 hb = *reinterpret_cast<const uint2*>(block + 128 + 32 * h + l0);
            unsigned int a_w[2] = {la.x, la.y};
            unsigned int b_w[2] = {lb.x, lb.y};
            unsigned int h_w[2] = {hb.x, hb.y};
#pragma unroll
            for (int j = 0; j < 2; j++) {
                q[c][j] = (int)((a_w[j] & 0x0F0F0F0Fu) | ((h_w[j] & 0x03030303u) << 4));
                q[c][2 + j] = (int)((b_w[j] & 0x0F0F0F0Fu) | (((h_w[j] >> 2) & 0x03030303u) << 4));
                q[c][4 + j] = (int)(((a_w[j] >> 4) & 0x0F0F0F0Fu) | (((h_w[j] >> 4) & 0x03030303u) << 4));
                q[c][6 + j] = (int)(((b_w[j] >> 4) & 0x0F0F0F0Fu) | (((h_w[j] >> 6) & 0x03030303u) << 4));
            }
            float block_d = d[index];
            const signed char* sc =
                reinterpret_cast<const signed char*>(block + 192 + 8 * h + l0 / 16);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                scale[c][g] = block_d * (float)sc[2 * g];
            }
        }
        unsigned long long base = sb * Q6K_BLOCK_VALUES + 128 * h + l0;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int x[8];
                float da[4];
                int sums[4];
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    int2 v = *reinterpret_cast<const int2*>(aq + at + 32 * g);
                    x[2 * g] = v.x;
                    x[2 * g + 1] = v.y;
                    da[g] = ad[(at + 32 * g) >> 5];
                    sums[g] = i8_sum4(v.x) + i8_sum4(v.y);
                }
#pragma unroll
                for (int c = 0; c < Q6K_COLS; c++) {
                    float total = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        int dot = i8_dot4(q[c][2 * g], x[2 * g], i8_dot4(q[c][2 * g + 1], x[2 * g + 1], 0));
                        total += scale[c][g] * da[g] * (float)(dot - 32 * sums[g]);
                    }
                    acc[r][c] += total;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q6K_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Packed `Q2_K` and `Q3_K` weights (`execute-direct-quantized-weights`),
// read with int8 activations only (a matmul that cannot quantize its
// activations dequantizes the weight for the call). Within a super-block,
// value `128 h + 32 j + 16 p + l` (h = 0..1, j = 0..3, p = 0..1,
// l = 0..15) is bits `2 j` of quant byte `32 h + 16 p + l`, under
// sub-block `8 h + 2 j + p`.
//
// `Q2_K` (format 0) on the Device: 80 bytes per super-block -- sixteen
// scale bytes (4-bit scale low, 4-bit min high) then 64 quant bytes -- and
// its `d` and `dmin` as two f32 apart; `value = d * scale * q - dmin * min`.
// `Q3_K` (format 1): 112 bytes -- 32 high-bit mask bytes, 64 quant bytes,
// then the sixteen 6-bit scales unpacked to signed bytes with their -32
// applied -- and `d` as an f32 apart; `value = d * scale * (q - 4)` with
// `q` taking bit `4 h + j` of mask byte `16 p + l` as its third bit.

#define LOWK_Q2K 0
#define LOWK_Q3K 1

__device__ __forceinline__ unsigned int lowk_block_bytes(int format) {
    return format == LOWK_Q2K ? 80u : 112u;
}

__device__ __forceinline__ unsigned int lowk_scale_floats(int format) {
    return format == LOWK_Q2K ? 2u : 1u;
}

// The logical matrix as f32, one thread per stored element.
extern "C" __global__ void lowk_dequantize_kernel(
    int format,
    const unsigned char* blocks,
    const float* dscales,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    unsigned long long super_block = r * (stored_cols / 256) + c / 256;
    const unsigned char* block = blocks + super_block * lowk_block_bytes(format);
    const float* ds = dscales + super_block * lowk_scale_floats(format);
    unsigned int w = (unsigned int)(c % 256);
    unsigned int h = w / 128, j = (w % 128) / 32, p = (w % 32) / 16, l = w % 16;
    float value;
    if (format == LOWK_Q2K) {
        unsigned int q = (block[16 + 32 * h + 16 * p + l] >> (2 * j)) & 3;
        unsigned char sc = block[8 * h + 2 * j + p];
        value = ds[0] * (float)(sc & 0xF) * (float)q - ds[1] * (float)(sc >> 4);
    } else {
        unsigned int q = (block[32 + 32 * h + 16 * p + l] >> (2 * j)) & 3;
        unsigned int high = (block[16 * p + l] >> (4 * h + j)) & 1;
        int scale = (int)(signed char)block[96 + 8 * h + 2 * j + p];
        value = ds[0] * (float)scale * (float)((int)(q | (high << 2)) - 4);
    }
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// One packed column's contribution for this lane's 32 values (`h`, `j`:
// values `128 h + 32 j ..`, one activation block) against their int8
// activations `x0` (first 16) and `x1`, scale `da`.
__device__ __forceinline__ float lowk_lane_dot_int8(
    int format,
    const unsigned char* block,
    const float* ds,
    unsigned int h,
    unsigned int j,
    int4 x0,
    int4 x1,
    float da
) {
    const int* xa = reinterpret_cast<const int*>(&x0);
    const int* xb = reinterpret_cast<const int*>(&x1);
    int sum0 = 0, sum1 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        sum0 += i8_sum4(xa[i]);
        sum1 += i8_sum4(xb[i]);
    }
    if (format == LOWK_Q2K) {
        int4 qa = *reinterpret_cast<const int4*>(block + 16 + 32 * h);
        int4 qb = *reinterpret_cast<const int4*>(block + 16 + 32 * h + 16);
        const int* wa = reinterpret_cast<const int*>(&qa);
        const int* wb = reinterpret_cast<const int*>(&qb);
        int dot0 = 0, dot1 = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            dot0 = i8_dot4((wa[i] >> (2 * j)) & 0x03030303, xa[i], dot0);
            dot1 = i8_dot4((wb[i] >> (2 * j)) & 0x03030303, xb[i], dot1);
        }
        unsigned char sc0 = block[8 * h + 2 * j];
        unsigned char sc1 = block[8 * h + 2 * j + 1];
        return da * (ds[0] * ((float)(sc0 & 0xF) * (float)dot0 + (float)(sc1 & 0xF) * (float)dot1)
            - ds[1] * ((float)(sc0 >> 4) * (float)sum0 + (float)(sc1 >> 4) * (float)sum1));
    }
    int4 qa = *reinterpret_cast<const int4*>(block + 32 + 32 * h);
    int4 qb = *reinterpret_cast<const int4*>(block + 32 + 32 * h + 16);
    int4 ma = *reinterpret_cast<const int4*>(block);
    int4 mb = *reinterpret_cast<const int4*>(block + 16);
    const int* wa = reinterpret_cast<const int*>(&qa);
    const int* wb = reinterpret_cast<const int*>(&qb);
    const int* ha = reinterpret_cast<const int*>(&ma);
    const int* hb = reinterpret_cast<const int*>(&mb);
    unsigned int bit = 4 * h + j;
    int dot0 = 0, dot1 = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int va = ((wa[i] >> (2 * j)) & 0x03030303) | ((((unsigned int)ha[i] >> bit) & 0x01010101) << 2);
        int vb = ((wb[i] >> (2 * j)) & 0x03030303) | ((((unsigned int)hb[i] >> bit) & 0x01010101) << 2);
        dot0 = i8_dot4(va, xa[i], dot0);
        dot1 = i8_dot4(vb, xb[i], dot1);
    }
    float sc0 = (float)(signed char)block[96 + 8 * h + 2 * j];
    float sc1 = (float)(signed char)block[96 + 8 * h + 2 * j + 1];
    return da * ds[0] * (sc0 * (float)(dot0 - 4 * sum0) + sc1 * (float)(dot1 - 4 * sum1));
}

// Output columns one warp of `lowk_matmul_rows_int8_kernel` computes.
#define LOWK_COLS 2

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `Q2_K` or
// `Q3_K` weight stored transposed, over int8 activations: one warp per
// LOWK_COLS columns, eight lanes per super-block, a lane's 32 values one
// activation block.
extern "C" __global__ void lowk_matmul_rows_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * LOWK_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)LOWK_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / 256;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int j = part % 4;
    unsigned int bytes = lowk_block_bytes(format);
    unsigned int floats = lowk_scale_floats(format);
    float acc[Q8_MATMUL_ROWS][LOWK_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < LOWK_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * 256 + 128 * h + 32 * j;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                float da = ad[at >> 5];
#pragma unroll
                for (int c = 0; c < LOWK_COLS; c++) {
                    unsigned int column = (unsigned int)c < cols ? c : 0;
                    unsigned long long index = (col0 + column) * super_blocks + sb;
                    acc[r][c] += lowk_lane_dot_int8(
                        format, blocks + index * bytes, dscales + index * floats, h, j, x0, x1, da);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < LOWK_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// `silu(a x gate) * (a x up)` for two packed `Q2_K`/`Q3_K` weights of one
// format, stored transposed, over int8 activations.
extern "C" __global__ void lowk_gated_matmul_rows_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* gate_blocks,
    const float* gate_dscales,
    const unsigned char* up_blocks,
    const float* up_dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / 256;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int j = part % 4;
    unsigned int bytes = lowk_block_bytes(format);
    unsigned int floats = lowk_scale_floats(format);
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long index = col * super_blocks + sb;
        unsigned long long base = sb * 256 + 128 * h + 32 * j;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                float da = ad[at >> 5];
                gate_acc[r] += lowk_lane_dot_int8(format, gate_blocks + index * bytes,
                    gate_dscales + index * floats, h, j, x0, x1, da);
                up_acc[r] += lowk_lane_dot_int8(format, up_blocks + index * bytes,
                    up_dscales + index * floats, h, j, x0, x1, da);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset_);
            u += __shfl_xor_sync(0xffffffffu, u, offset_);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// ---------------------------------------------------------------------------
// Packed `IQ4_NL` and `IQ4_XS` weights (`execute-direct-quantized-weights`),
// read with f32 or int8 activations. Both are runs of 32 values: 16 bytes
// whose low nibbles index values 0..15 and high nibbles values 16..31 in the
// non-linear table below. On the Device every run's
// 16 bytes are contiguous in stored order; `IQ4_NL` (format 0) keeps one
// f32 scale per run, `IQ4_XS` (format 1) one f32 `d` per super-block of
// eight runs and, after all runs' bytes, one signed byte per run: its
// 6-bit sub-block scale minus 32. `Q4_0` (format 2) is laid out like
// `IQ4_NL`, its 4-bit quants standing for `q - 8` instead of table values.
// So is `Q4_ZP` (format 3), its quants standing for `q - z`, with one byte per
// run where `IQ4_XS` keeps its sub-block scales: the run's zero point `z`.

#define IQ4_NL_FORMAT 0
#define IQ4_XS_FORMAT 1
#define Q4_0_FORMAT 2
#define Q4_ZP_FORMAT 3

__constant__ signed char IQ4_VALUES[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Four table values for the four nibbles in the low halves of `nibbles`'
// bytes (each byte 0..15), from registers: `__byte_perm` picks each byte
// from the first eight table entries and from the last eight by the
// index's low three bits, and its bit 3 chooses between the two. A
// lookup in `IQ4_VALUES` instead serializes the warp whenever its lanes
// read different entries.
__device__ __forceinline__ int iq4_lookup4(unsigned int nibbles) {
    unsigned int selector = (nibbles & 0x7u) | ((nibbles >> 4) & 0x70u)
        | ((nibbles >> 8) & 0x700u) | ((nibbles >> 12) & 0x7000u);
    unsigned int low = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, selector);
    unsigned int high = __byte_perm(0x26190D01u, 0x71594535u, selector);
    unsigned int upper = ((nibbles >> 3) & 0x01010101u) * 0xFFu;
    return (int)((low & ~upper) | (high & upper));
}

// Run `run`'s scale (`run` counted over the whole stored matrix).
__device__ __forceinline__ float iq4_run_scale(
    int format,
    const float* dscales,
    const signed char* subscales,
    unsigned long long run
) {
    return format == IQ4_XS_FORMAT ? dscales[run / 8] * (float)subscales[run] : dscales[run];
}

// What run `run`'s 4-bit quants are counted from, in each of four bytes: 8 for
// `Q4_0`, the run's zero point for `Q4_ZP`. The IQ4 formats do not use it.
__device__ __forceinline__ unsigned int iq4_run_zeros(
    int format,
    const signed char* subscales,
    unsigned long long run
) {
    return format == Q4_ZP_FORMAT ? (unsigned int)subscales[run] * 0x01010101u : 0x08080808u;
}

// Four values for the four nibbles in the low halves of `nibbles`' bytes:
// `q - zero` per byte (`iq4_run_zeros`) for `Q4_0` and `Q4_ZP`, else the IQ4
// table's.
__device__ __forceinline__ int iq4_values4(int format, unsigned int zeros, unsigned int nibbles) {
    return format >= Q4_0_FORMAT ? (int)__vsub4(nibbles, zeros) : iq4_lookup4(nibbles);
}

// The logical matrix as f32, one thread per stored element.
extern "C" __global__ void iq4_dequantize_kernel(
    int format,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    unsigned long long run = (r * stored_cols + c) / 32;
    unsigned int w = (unsigned int)(c % 32);
    unsigned char byte = qs[run * 16 + (w % 16)];
    unsigned int index = w < 16 ? (byte & 0xF) : (byte >> 4);
    int zero = (int)(iq4_run_zeros(format, subscales, run) & 0xFFu);
    float quant = format >= Q4_0_FORMAT ? (float)((int)index - zero) : (float)IQ4_VALUES[index];
    float value = iq4_run_scale(format, dscales, subscales, run) * quant;
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// The weight as int8 codes and one f32 scale a run (`project_int8`): the codes of the
// stored matrix's 32-value runs in stored order, the run's scale beside them, so that
// `code * scale` is the very value `iq4_dequantize_kernel` writes. One thread a run.
// `IQ4_NL`, `IQ4_XS`, `Q4_0` and `Q4_ZP` (the formats' own scales, as `iq4_run_scale`).
extern "C" __global__ void iq4_int8_codes_kernel(
    int format,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    signed char* codes,
    float* run_scales,
    unsigned long long runs
) {
    unsigned long long run = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= runs) {
        return;
    }
    uint4 packed = *reinterpret_cast<const uint4*>(qs + run * 16);
    unsigned int zeros = iq4_run_zeros(format, subscales, run);
    uint4 low, high;
    low.x = (unsigned int)iq4_values4(format, zeros, packed.x & 0x0F0F0F0Fu);
    low.y = (unsigned int)iq4_values4(format, zeros, packed.y & 0x0F0F0F0Fu);
    low.z = (unsigned int)iq4_values4(format, zeros, packed.z & 0x0F0F0F0Fu);
    low.w = (unsigned int)iq4_values4(format, zeros, packed.w & 0x0F0F0F0Fu);
    high.x = (unsigned int)iq4_values4(format, zeros, (packed.x >> 4) & 0x0F0F0F0Fu);
    high.y = (unsigned int)iq4_values4(format, zeros, (packed.y >> 4) & 0x0F0F0F0Fu);
    high.z = (unsigned int)iq4_values4(format, zeros, (packed.z >> 4) & 0x0F0F0F0Fu);
    high.w = (unsigned int)iq4_values4(format, zeros, (packed.w >> 4) & 0x0F0F0F0Fu);
    uint4* out = reinterpret_cast<uint4*>(codes + run * 32);
    out[0] = low;
    out[1] = high;
    run_scales[run] = iq4_run_scale(format, dscales, subscales, run);
}

// One run's dot product with its 32 int8 activations (`x0` the first 16).
__device__ __forceinline__ int iq4_run_dot(
    int format, unsigned int zeros, int4 q, int4 x0, int4 x1
) {
    const unsigned int* w = reinterpret_cast<const unsigned int*>(&q);
    const int* xa = reinterpret_cast<const int*>(&x0);
    const int* xb = reinterpret_cast<const int*>(&x1);
    int dot = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        dot = i8_dot4(iq4_values4(format, zeros, w[i] & 0x0F0F0F0Fu), xa[i], dot);
        dot = i8_dot4(iq4_values4(format, zeros, (w[i] >> 4) & 0x0F0F0F0Fu), xb[i], dot);
    }
    return dot;
}

// What a run's 4-bit quants are counted from, added to each position's
// 2^(23 - P) (`field_base`).
struct Iq4Zero {
    float p0, p4, p8, p12, p16;
};

__device__ __forceinline__ Iq4Zero iq4_zero(unsigned int zero) {
    Iq4Zero z;
    z.p0 = field_base<0>(zero);
    z.p4 = field_base<4>(zero);
    z.p8 = field_base<8>(zero);
    z.p12 = field_base<12>(zero);
    z.p16 = field_base<16>(zero);
    return z;
}

// 113 - v for the IQ4 table values `v` of the nibbles in `selector`'s low 16
// bits, one per byte (113 is the table's largest value). `inverted` is
// `selector` with every nibble's bit 3 flipped. PTX `prmt` picks a source byte
// by a nibble's low three bits, and with bit 3 set copies that byte's sign
// instead, 0 for all the bytes here: of the three terms, the entries of the
// table's half that the nibble is not in are 0. The first half's differences
// exceed 127, so they are stored less 123 and the third term adds it back.
__device__ __forceinline__ unsigned int iq4_differences(
    unsigned int selector, unsigned int inverted
) {
    unsigned int first, second, offset;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(first) : "r"(0x37495E75u), "r"(0x000C1927u), "r"(selector));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(second) : "r"(0x4B586470u), "r"(0x00182C3Cu), "r"(inverted));
    asm("prmt.b32 %0, %1, %1, %2;" : "=r"(offset) : "r"(0x7B7B7B7Bu), "r"(selector));
    return first + second + offset;
}

// The eight f32 values, before the scale, of one word of a run: `lo` those of the
// low nibbles of its four bytes, `hi` those of the high ones. TABLE: the IQ4
// formats' values; else the nibbles less `zero`.
template <bool TABLE>
__device__ __forceinline__ void iq4_word_f32(
    unsigned int word, const Iq4Zero& zero, float4* lo, float4* hi
) {
    if (TABLE) {
        unsigned int inverted = word ^ 0x88888888u;
        unsigned int d0 = iq4_differences(word, inverted);
        unsigned int d1 = iq4_differences(word >> 16, inverted >> 16);
        unsigned int e0 = d0 >> 16;
        unsigned int e1 = d1 >> 16;
        *lo = make_float4(
            field_base<0>(113u) - field_plus_base<0, 0xFFu>(d0),
            field_base<0>(113u) - field_plus_base<0, 0xFFu>(e0),
            field_base<0>(113u) - field_plus_base<0, 0xFFu>(d1),
            field_base<0>(113u) - field_plus_base<0, 0xFFu>(e1)
        );
        *hi = make_float4(
            field_base<8>(113u) - field_plus_base<8, 0xFFu>(d0),
            field_base<8>(113u) - field_plus_base<8, 0xFFu>(e0),
            field_base<8>(113u) - field_plus_base<8, 0xFFu>(d1),
            field_base<8>(113u) - field_plus_base<8, 0xFFu>(e1)
        );
    } else {
        unsigned int upper = word >> 12;
        *lo = make_float4(
            field_plus_base<0, 0xFu>(word) - zero.p0,
            field_plus_base<8, 0xFu>(word) - zero.p8,
            field_plus_base<16, 0xFu>(word) - zero.p16,
            field_plus_base<12, 0xFu>(upper) - zero.p12
        );
        *hi = make_float4(
            field_plus_base<4, 0xFu>(word) - zero.p4,
            field_plus_base<12, 0xFu>(word) - zero.p12,
            field_plus_base<8, 0xFu>(upper) - zero.p8,
            field_plus_base<16, 0xFu>(upper) - zero.p16
        );
    }
}

// What a lane reads of one column in a step of 32 runs: one word of four runs,
// eight runs apart, each with its run's scale and zero.
//
// A load costs a warp one cache lookup per 128-byte line it touches. With a
// whole run per lane, every load of the activations touched 32 lines, and
// those lookups took longer than reading the weight. Here the lanes of a warp
// read neighbouring words, so it touches 8.
#define IQ4_LANE_WORDS 4
struct Iq4Words {
    unsigned int word[IQ4_LANE_WORDS];
    unsigned int zero[IQ4_LANE_WORDS];
    float scale[IQ4_LANE_WORDS];
};

// The run of a lane's word `i`, counted in the step; `left`: runs the column
// still has from the step's first one. Past them the lane reads that first
// run again and adds nothing.
__device__ __forceinline__ unsigned int iq4_word_run(int i, unsigned int lane, unsigned long long left) {
    unsigned int run = 8 * i + lane / 4;
    return run < left ? run : 0;
}

__device__ __forceinline__ bool iq4_word_inside(int i, unsigned int lane, unsigned long long left) {
    return 8 * i + lane / 4 < left;
}

// `first`: the step's first run, counted over the whole stored matrix.
__device__ __forceinline__ Iq4Words iq4_read_words(
    int format,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    unsigned long long first,
    unsigned int lane,
    unsigned long long left
) {
    Iq4Words words;
#pragma unroll
    for (int i = 0; i < IQ4_LANE_WORDS; i++) {
        unsigned long long run = first + iq4_word_run(i, lane, left);
        words.word[i] = reinterpret_cast<const unsigned int*>(qs + run * 16)[lane % 4];
        words.zero[i] = iq4_run_zeros(format, subscales, run) & 0xFFu;
        words.scale[i] = iq4_run_scale(format, dscales, subscales, run);
    }
    return words;
}

// The lane's words times their activations, `x` those of the step's first run.
// A word holds values `4 w` to `4 w + 3` of its run in the low nibbles and
// the values 16 further in the high ones.
template <bool TABLE>
__device__ __forceinline__ float iq4_words_dot(
    const Iq4Words& words, const float* x, unsigned int lane, unsigned long long left
) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < IQ4_LANE_WORDS; i++) {
        const float* at = x + 32 * iq4_word_run(i, lane, left) + 4 * (lane % 4);
        float4 xa = *reinterpret_cast<const float4*>(at);
        float4 xb = *reinterpret_cast<const float4*>(at + 16);
        float4 lo, hi;
        iq4_word_f32<TABLE>(words.word[i], iq4_zero(words.zero[i]), &lo, &hi);
        float dot = xa.x * lo.x + xa.y * lo.y + xa.z * lo.z + xa.w * lo.w;
        dot += xb.x * hi.x + xb.y * hi.y + xb.z * hi.z + xb.w * hi.w;
        sum += iq4_word_inside(i, lane, left) ? words.scale[i] * dot : 0.0f;
    }
    return sum;
}

// Output columns one warp of `iq4_matmul_rows_kernel` computes: each
// activation load serves all of them.
#define IQ4_COLS 2

template <bool TABLE>
__device__ __forceinline__ void iq4_matmul_rows(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * IQ4_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)IQ4_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc[Q8_MATMUL_ROWS][IQ4_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < IQ4_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long u = 0; u < runs; u += 32) {
        Iq4Words words[IQ4_COLS];
#pragma unroll
        for (int c = 0; c < IQ4_COLS; c++) {
            unsigned long long first = (col0 + ((unsigned int)c < cols ? c : 0)) * runs + u;
            words[c] = iq4_read_words(format, qs, subscales, dscales, first, lane, runs - u);
        }
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + u * 32;
#pragma unroll
                for (int c = 0; c < IQ4_COLS; c++) {
                    acc[r][c] += iq4_words_dot<TABLE>(words[c], x, lane, runs - u);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < IQ4_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                store_packed_sum(out, first_row + r, col0 + c, n, sum, addend, addend_mode);
            }
        }
    }
}

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `IQ4_NL`,
// `IQ4_XS`, `Q4_0` or `Q4_ZP` weight stored transposed: one warp per IQ4_COLS
// columns, 32 runs of each per step (`Iq4Words`).
extern "C" __global__ void iq4_matmul_rows_kernel(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    if (format >= Q4_0_FORMAT) {
        iq4_matmul_rows<false>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    } else {
        iq4_matmul_rows<true>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    }
}

template <bool TABLE>
__device__ __forceinline__ void iq4_gated_matmul_rows(
    int format,
    const float* a,
    const unsigned char* gate_qs,
    const signed char* gate_subscales,
    const float* gate_dscales,
    const unsigned char* up_qs,
    const signed char* up_subscales,
    const float* up_dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long u = 0; u < runs; u += 32) {
        unsigned long long first = col * runs + u;
        Iq4Words gate =
            iq4_read_words(format, gate_qs, gate_subscales, gate_dscales, first, lane, runs - u);
        Iq4Words up = iq4_read_words(format, up_qs, up_subscales, up_dscales, first, lane, runs - u);
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + u * 32;
                gate_acc[r] += iq4_words_dot<TABLE>(gate, x, lane, runs - u);
                up_acc[r] += iq4_words_dot<TABLE>(up, x, lane, runs - u);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset);
            u += __shfl_xor_sync(0xffffffffu, u, offset);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// `silu(a x gate) * (a x up)` for two packed `IQ4_NL`/`IQ4_XS`/`Q4_0` weights of
// one format, stored transposed.
extern "C" __global__ void iq4_gated_matmul_rows_kernel(
    int format,
    const float* a,
    const unsigned char* gate_qs,
    const signed char* gate_subscales,
    const float* gate_dscales,
    const unsigned char* up_qs,
    const signed char* up_subscales,
    const float* up_dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    if (format >= Q4_0_FORMAT) {
        iq4_gated_matmul_rows<false>(
            format, a, gate_qs, gate_subscales, gate_dscales, up_qs, up_subscales, up_dscales,
            out, m, k, n);
    } else {
        iq4_gated_matmul_rows<true>(
            format, a, gate_qs, gate_subscales, gate_dscales, up_qs, up_subscales, up_dscales,
            out, m, k, n);
    }
}

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `IQ4_NL`,
// `IQ4_XS`, `Q4_0` or `Q4_ZP` weight stored transposed, over int8 activations: one warp per
// column, one 32-value run (one activation block) per lane per step.
extern "C" __global__ void iq4_matmul_rows_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        acc[r] = 0.0f;
    }
    for (unsigned long long u = lane; u < runs; u += 32) {
        unsigned long long run = col * runs + u;
        int4 q = *reinterpret_cast<const int4*>(qs + run * 16);
        float scale = iq4_run_scale(format, dscales, subscales, run);
        unsigned int zeros = iq4_run_zeros(format, subscales, run);
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + u * 32;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                acc[r] += scale * ad[at >> 5] * (float)iq4_run_dot(format, zeros, q, x0, x1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float sum = acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0 && r < (int)rows) {
            unsigned long long row = first_row + r;
            store_packed_sum(out, row, col, n, sum, addend, addend_mode);
        }
    }
}

// `silu(a x gate) * (a x up)` for two packed `IQ4_NL`/`IQ4_XS`/`Q4_0` weights of
// one format, stored transposed, over int8 activations.
extern "C" __global__ void iq4_gated_matmul_rows_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* gate_qs,
    const signed char* gate_subscales,
    const float* gate_dscales,
    const unsigned char* up_qs,
    const signed char* up_subscales,
    const float* up_dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long u = lane; u < runs; u += 32) {
        unsigned long long run = col * runs + u;
        int4 qg = *reinterpret_cast<const int4*>(gate_qs + run * 16);
        int4 qu = *reinterpret_cast<const int4*>(up_qs + run * 16);
        float sg = iq4_run_scale(format, gate_dscales, gate_subscales, run);
        float su = iq4_run_scale(format, up_dscales, up_subscales, run);
        unsigned int zg = iq4_run_zeros(format, gate_subscales, run);
        unsigned int zu = iq4_run_zeros(format, up_subscales, run);
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + u * 32;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                float da = ad[at >> 5];
                gate_acc[r] += sg * da * (float)iq4_run_dot(format, zg, qg, x0, x1);
                up_acc[r] += su * da * (float)iq4_run_dot(format, zu, qu, x0, x1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset);
            u += __shfl_xor_sync(0xffffffffu, u, offset);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// ---------------------------------------------------------------------------
// Packed IQ2 and IQ3 weights (`execute-direct-quantized-weights`): GGUF
// `IQ2_XXS` (format 0), `IQ2_XS` (1), `IQ2_S` (2), `IQ3_XXS` (3) and
// `IQ3_S` (4), read with int8 activations only. Values come in groups of
// eight from a fixed grid (one 8-value entry for IQ2, two 4-value entries
// for IQ3, values 1..62 one per byte), each group with a sign byte and a
// scale. On the Device each super-block keeps its bytes after the leading
// `f16` `d` (64, 72, 80, 96 and 108 bytes), `d` an f32 apart. The grids,
// generated from gguf-py's tables:
__device__ const unsigned long long IQ2XXS_GRID[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

__device__ const unsigned long long IQ2XS_GRID[512] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x080808082b080808ull,
    0x080808082b08082bull, 0x080808082b081919ull, 0x080808082b082b08ull, 0x080808082b190819ull,
    0x080808082b191908ull, 0x080808082b192b19ull, 0x080808082b2b0808ull, 0x0808081908080819ull,
    0x0808081908081908ull, 0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull,
    0x080808190819082bull, 0x0808081908191919ull, 0x0808081908192b08ull, 0x0808081908192b2bull,
    0x08080819082b0819ull, 0x08080819082b1908ull, 0x0808081919080808ull, 0x080808191908082bull,
    0x0808081919081919ull, 0x0808081919082b08ull, 0x0808081919190819ull, 0x0808081919191908ull,
    0x08080819192b0808ull, 0x08080819192b2b08ull, 0x080808192b080819ull, 0x080808192b081908ull,
    0x080808192b190808ull, 0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b08081919ull,
    0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull, 0x0808082b082b0808ull,
    0x0808082b19080819ull, 0x0808082b19081908ull, 0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b082b2bull, 0x0808190808080819ull, 0x0808190808081908ull,
    0x080819080808192bull, 0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull,
    0x0808190808191919ull, 0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull,
    0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull, 0x0808190819082b08ull,
    0x0808190819190819ull, 0x0808190819191908ull, 0x080819081919192bull, 0x08081908192b0808ull,
    0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull, 0x0808191908080808ull,
    0x080819190808082bull, 0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x08081919082b0808ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x0808191919190808ull, 0x08081919192b0819ull, 0x080819192b080808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b08190808ull, 0x0808192b082b192bull, 0x0808192b19080808ull,
    0x0808192b1908082bull, 0x0808192b2b081908ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808082b2bull, 0x08082b0808190819ull,
    0x08082b0808191908ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b0819192b08ull, 0x08082b082b080808ull,
    0x08082b082b2b0808ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull, 0x08082b1908081908ull,
    0x08082b1908190808ull, 0x08082b1919080808ull, 0x08082b192b080819ull, 0x08082b192b082b19ull,
    0x08082b2b08080808ull, 0x08082b2b082b0808ull, 0x08082b2b082b2b08ull, 0x08082b2b2b19192bull,
    0x08082b2b2b2b0808ull, 0x0819080808080819ull, 0x0819080808081908ull, 0x081908080808192bull,
    0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull, 0x0819080808191919ull,
    0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull, 0x0819080819080808ull,
    0x081908081908082bull, 0x0819080819081919ull, 0x0819080819082b08ull, 0x0819080819190819ull,
    0x0819080819191908ull, 0x08190808192b0808ull, 0x08190808192b2b2bull, 0x081908082b080819ull,
    0x081908082b081908ull, 0x081908082b190808ull, 0x0819081908080808ull, 0x081908190808082bull,
    0x0819081908081919ull, 0x0819081908082b08ull, 0x0819081908190819ull, 0x0819081908191908ull,
    0x08190819082b0808ull, 0x0819081919080819ull, 0x0819081919081908ull, 0x0819081919190808ull,
    0x081908192b080808ull, 0x081908192b191908ull, 0x081908192b19192bull, 0x0819082b08080819ull,
    0x0819082b08081908ull, 0x0819082b0808192bull, 0x0819082b08190808ull, 0x0819082b19080808ull,
    0x0819082b192b0808ull, 0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull,
    0x0819190808082b08ull, 0x0819190808190819ull, 0x0819190808191908ull, 0x08191908082b0808ull,
    0x0819190819080819ull, 0x0819190819081908ull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x08191908192b1908ull, 0x081919082b080808ull, 0x0819191908080819ull, 0x0819191908081908ull,
    0x0819191908190808ull, 0x0819191919080808ull, 0x0819192b08080808ull, 0x0819192b08191908ull,
    0x0819192b19082b19ull, 0x08192b0808080819ull, 0x08192b0808081908ull, 0x08192b0808190808ull,
    0x08192b080819082bull, 0x08192b0819080808ull, 0x08192b0819191908ull, 0x08192b082b08192bull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b19192b192bull, 0x08192b2b19190819ull,
    0x08192b2b2b2b2b19ull, 0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull,
    0x082b080808082b08ull, 0x082b080808082b2bull, 0x082b080808190819ull, 0x082b080808191908ull,
    0x082b0808082b0808ull, 0x082b080819080819ull, 0x082b080819081908ull, 0x082b080819190808ull,
    0x082b08082b080808ull, 0x082b08082b2b0808ull, 0x082b081908080819ull, 0x082b081908081908ull,
    0x082b081908190808ull, 0x082b081919080808ull, 0x082b081919082b08ull, 0x082b0819192b1919ull,
    0x082b082b08080808ull, 0x082b082b082b082bull, 0x082b082b2b080808ull, 0x082b082b2b2b2b08ull,
    0x082b190808080819ull, 0x082b190808081908ull, 0x082b190808190808ull, 0x082b1908082b2b19ull,
    0x082b190819080808ull, 0x082b191908080808ull, 0x082b191919080819ull, 0x082b19191919082bull,
    0x082b19192b192b19ull, 0x082b192b08080819ull, 0x082b192b08192b2bull, 0x082b192b2b2b192bull,
    0x082b2b0808080808ull, 0x082b2b0808082b08ull, 0x082b2b0808082b2bull, 0x082b2b08082b0808ull,
    0x082b2b0819191919ull, 0x082b2b082b082b08ull, 0x082b2b082b2b082bull, 0x082b2b19192b2b08ull,
    0x082b2b192b190808ull, 0x082b2b2b08082b08ull, 0x082b2b2b082b0808ull, 0x082b2b2b2b08082bull,
    0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull, 0x1908080808081908ull,
    0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull, 0x190808080819082bull,
    0x1908080808191919ull, 0x1908080808192b08ull, 0x19080808082b0819ull, 0x19080808082b1908ull,
    0x1908080819080808ull, 0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull,
    0x1908080819082b2bull, 0x1908080819190819ull, 0x1908080819191908ull, 0x19080808192b0808ull,
    0x19080808192b1919ull, 0x190808082b080819ull, 0x190808082b081908ull, 0x190808082b190808ull,
    0x1908081908080808ull, 0x190808190808082bull, 0x1908081908081919ull, 0x1908081908082b08ull,
    0x1908081908190819ull, 0x1908081908191908ull, 0x19080819082b0808ull, 0x1908081919080819ull,
    0x1908081919081908ull, 0x1908081919190808ull, 0x190808192b080808ull, 0x190808192b081919ull,
    0x190808192b2b082bull, 0x1908082b08080819ull, 0x1908082b08081908ull, 0x1908082b08190808ull,
    0x1908082b0819082bull, 0x1908082b082b2b19ull, 0x1908082b19080808ull, 0x1908190808080808ull,
    0x190819080808082bull, 0x1908190808081919ull, 0x1908190808082b08ull, 0x1908190808190819ull,
    0x1908190808191908ull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x1908190819080819ull,
    0x1908190819081908ull, 0x1908190819190808ull, 0x190819082b080808ull, 0x190819082b191908ull,
    0x1908191908080819ull, 0x1908191908081908ull, 0x1908191908190808ull, 0x19081919082b1908ull,
    0x1908191919080808ull, 0x190819192b192b2bull, 0x1908192b08080808ull, 0x1908192b08082b2bull,
    0x1908192b19081908ull, 0x1908192b19190808ull, 0x19082b0808080819ull, 0x19082b0808081908ull,
    0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull, 0x19082b0819191908ull,
    0x19082b08192b082bull, 0x19082b1908080808ull, 0x19082b1908190819ull, 0x19082b1919081908ull,
    0x19082b1919190808ull, 0x19082b19192b2b19ull, 0x19082b2b08081908ull, 0x1919080808080808ull,
    0x191908080808082bull, 0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull,
    0x1919080808191908ull, 0x19190808082b0808ull, 0x19190808082b2b08ull, 0x1919080819080819ull,
    0x1919080819081908ull, 0x1919080819190808ull, 0x191908082b080808ull, 0x1919081908080819ull,
    0x1919081908081908ull, 0x1919081908190808ull, 0x1919081908191919ull, 0x1919081919080808ull,
    0x191908191908082bull, 0x1919082b08080808ull, 0x1919082b19081908ull, 0x1919082b2b2b2b2bull,
    0x1919190808080819ull, 0x1919190808081908ull, 0x1919190808190808ull, 0x19191908082b0819ull,
    0x1919190819080808ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b2b0819ull,
    0x1919191908080808ull, 0x1919191908082b08ull, 0x191919192b080808ull, 0x191919192b082b08ull,
    0x1919192b082b0819ull, 0x1919192b192b2b08ull, 0x1919192b2b2b0819ull, 0x19192b0808080808ull,
    0x19192b0808191908ull, 0x19192b0819080819ull, 0x19192b0819190808ull, 0x19192b082b192b19ull,
    0x19192b1908192b2bull, 0x19192b1919080808ull, 0x19192b191908082bull, 0x19192b2b2b081919ull,
    0x192b080808080819ull, 0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull,
    0x192b080819191908ull, 0x192b0808192b082bull, 0x192b08082b08192bull, 0x192b08082b2b2b19ull,
    0x192b081908080808ull, 0x192b082b082b1908ull, 0x192b082b19082b2bull, 0x192b082b2b19082bull,
    0x192b190808080808ull, 0x192b19080819192bull, 0x192b191908190808ull, 0x192b191919080808ull,
    0x192b191919081919ull, 0x192b19192b2b1908ull, 0x192b2b0808080819ull, 0x192b2b08192b2b2bull,
    0x192b2b19082b1919ull, 0x192b2b2b0808192bull, 0x192b2b2b19191908ull, 0x192b2b2b192b082bull,
    0x2b08080808080808ull, 0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull,
    0x2b08080808190819ull, 0x2b08080808191908ull, 0x2b080808082b0808ull, 0x2b080808082b2b2bull,
    0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808082b080808ull,
    0x2b0808082b08082bull, 0x2b0808082b2b2b08ull, 0x2b0808082b2b2b2bull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b0808190808192bull, 0x2b08081908190808ull, 0x2b08081919080808ull,
    0x2b08081919190819ull, 0x2b08081919192b19ull, 0x2b08082b08080808ull, 0x2b08082b082b0808ull,
    0x2b08082b2b080808ull, 0x2b08082b2b08082bull, 0x2b08082b2b2b0808ull, 0x2b08082b2b2b2b08ull,
    0x2b08190808080819ull, 0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190819080808ull, 0x2b081908192b0808ull, 0x2b0819082b082b19ull,
    0x2b08191908080808ull, 0x2b08191919081908ull, 0x2b0819192b2b1919ull, 0x2b08192b08192b08ull,
    0x2b08192b192b2b2bull, 0x2b082b0808080808ull, 0x2b082b0808082b08ull, 0x2b082b08082b1919ull,
    0x2b082b0819192b2bull, 0x2b082b082b080808ull, 0x2b082b082b08082bull, 0x2b082b082b2b2b08ull,
    0x2b082b190808192bull, 0x2b082b2b082b082bull, 0x2b082b2b2b080808ull, 0x2b082b2b2b082b08ull,
    0x2b082b2b2b19192bull, 0x2b082b2b2b2b2b08ull, 0x2b19080808080819ull, 0x2b19080808081908ull,
    0x2b19080808190808ull, 0x2b19080819080808ull, 0x2b1908081919192bull, 0x2b1908082b081908ull,
    0x2b19081908080808ull, 0x2b190819082b082bull, 0x2b190819192b1908ull, 0x2b19082b1919192bull,
    0x2b19082b2b082b19ull, 0x2b19190808080808ull, 0x2b19190808081919ull, 0x2b19190819081908ull,
    0x2b19190819190808ull, 0x2b19190819192b08ull, 0x2b191919082b2b19ull, 0x2b1919192b190808ull,
    0x2b1919192b19082bull, 0x2b19192b19080819ull, 0x2b192b0819190819ull, 0x2b192b082b2b192bull,
    0x2b192b1919082b19ull, 0x2b192b2b08191919ull, 0x2b192b2b192b0808ull, 0x2b2b080808080808ull,
    0x2b2b08080808082bull, 0x2b2b080808082b08ull, 0x2b2b080808082b2bull, 0x2b2b0808082b0808ull,
    0x2b2b0808082b2b2bull, 0x2b2b08082b2b0808ull, 0x2b2b081919190819ull, 0x2b2b081919192b19ull,
    0x2b2b08192b2b192bull, 0x2b2b082b08080808ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b08ull,
    0x2b2b082b082b2b2bull, 0x2b2b082b2b080808ull, 0x2b2b082b2b2b0808ull, 0x2b2b190819080808ull,
    0x2b2b19082b191919ull, 0x2b2b192b192b1919ull, 0x2b2b192b2b192b08ull, 0x2b2b2b0808082b2bull,
    0x2b2b2b08082b0808ull, 0x2b2b2b08082b082bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b0808ull,
    0x2b2b2b082b2b2b08ull, 0x2b2b2b1908081908ull, 0x2b2b2b192b081908ull, 0x2b2b2b192b08192bull,
    0x2b2b2b2b082b2b08ull, 0x2b2b2b2b082b2b2bull, 0x2b2b2b2b2b190819ull, 0x2b2b2b2b2b2b2b2bull,
};

__device__ const unsigned long long IQ2S_GRID[1024] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x08080808192b192bull,
    0x08080808192b2b19ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b081919ull,
    0x080808082b082b08ull, 0x080808082b190819ull, 0x080808082b191908ull, 0x080808082b2b0808ull,
    0x080808082b2b1919ull, 0x080808082b2b2b2bull, 0x0808081908080819ull, 0x0808081908081908ull,
    0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull, 0x080808190819082bull,
    0x0808081908191919ull, 0x0808081908192b08ull, 0x08080819082b0819ull, 0x08080819082b1908ull,
    0x0808081919080808ull, 0x080808191908082bull, 0x0808081919081919ull, 0x0808081919082b08ull,
    0x0808081919190819ull, 0x0808081919191908ull, 0x080808191919192bull, 0x0808081919192b19ull,
    0x08080819192b0808ull, 0x08080819192b1919ull, 0x08080819192b2b08ull, 0x080808192b080819ull,
    0x080808192b081908ull, 0x080808192b190808ull, 0x080808192b19082bull, 0x080808192b191919ull,
    0x080808192b2b0819ull, 0x080808192b2b1908ull, 0x0808082b08080808ull, 0x0808082b0808082bull,
    0x0808082b08081919ull, 0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull,
    0x0808082b082b0808ull, 0x0808082b082b2b2bull, 0x0808082b19080819ull, 0x0808082b19081908ull,
    0x0808082b1908192bull, 0x0808082b19082b19ull, 0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b081919ull, 0x0808082b2b082b2bull, 0x0808082b2b191908ull,
    0x0808082b2b2b082bull, 0x0808190808080819ull, 0x0808190808081908ull, 0x080819080808192bull,
    0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull, 0x0808190808191919ull,
    0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull, 0x08081908082b192bull,
    0x08081908082b2b19ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull,
    0x0808190819082b08ull, 0x0808190819082b2bull, 0x0808190819190819ull, 0x0808190819191908ull,
    0x080819081919192bull, 0x0808190819192b19ull, 0x08081908192b0808ull, 0x08081908192b082bull,
    0x08081908192b1919ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b08192bull,
    0x080819082b082b19ull, 0x080819082b190808ull, 0x080819082b191919ull, 0x080819082b192b08ull,
    0x080819082b2b0819ull, 0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull,
    0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908082b2bull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x080819190819192bull, 0x0808191908192b19ull, 0x08081919082b0808ull,
    0x08081919082b1919ull, 0x08081919082b2b08ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x080819191908192bull, 0x0808191919082b19ull, 0x0808191919190808ull, 0x080819191919082bull,
    0x0808191919191919ull, 0x0808191919192b08ull, 0x08081919192b0819ull, 0x08081919192b1908ull,
    0x080819192b080808ull, 0x080819192b08082bull, 0x080819192b081919ull, 0x080819192b082b08ull,
    0x080819192b190819ull, 0x080819192b191908ull, 0x080819192b2b0808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b0808192bull, 0x0808192b08082b19ull, 0x0808192b08190808ull,
    0x0808192b08191919ull, 0x0808192b19080808ull, 0x0808192b19081919ull, 0x0808192b19082b08ull,
    0x0808192b19190819ull, 0x0808192b19191908ull, 0x0808192b192b0808ull, 0x0808192b2b080819ull,
    0x0808192b2b081908ull, 0x0808192b2b190808ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808190819ull, 0x08082b0808191908ull,
    0x08082b080819192bull, 0x08082b0808192b19ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull,
    0x08082b08082b2b2bull, 0x08082b0819080819ull, 0x08082b0819081908ull, 0x08082b081908192bull,
    0x08082b0819082b19ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b0819191919ull,
    0x08082b0819192b08ull, 0x08082b08192b0819ull, 0x08082b08192b1908ull, 0x08082b082b080808ull,
    0x08082b082b081919ull, 0x08082b082b191908ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull,
    0x08082b1908081908ull, 0x08082b1908190808ull, 0x08082b190819082bull, 0x08082b1908191919ull,
    0x08082b1908192b08ull, 0x08082b19082b0819ull, 0x08082b1919080808ull, 0x08082b1919081919ull,
    0x08082b1919082b08ull, 0x08082b1919190819ull, 0x08082b1919191908ull, 0x08082b19192b0808ull,
    0x08082b192b080819ull, 0x08082b192b190808ull, 0x08082b2b08080808ull, 0x08082b2b08190819ull,
    0x08082b2b08191908ull, 0x08082b2b082b082bull, 0x08082b2b082b2b08ull, 0x08082b2b082b2b2bull,
    0x08082b2b19190808ull, 0x08082b2b2b192b19ull, 0x0819080808080819ull, 0x0819080808081908ull,
    0x081908080808192bull, 0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull,
    0x0819080808191919ull, 0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull,
    0x08190808082b192bull, 0x0819080819080808ull, 0x081908081908082bull, 0x0819080819081919ull,
    0x0819080819082b08ull, 0x0819080819190819ull, 0x0819080819191908ull, 0x081908081919192bull,
    0x0819080819192b19ull, 0x08190808192b0808ull, 0x08190808192b082bull, 0x08190808192b1919ull,
    0x08190808192b2b08ull, 0x081908082b080819ull, 0x081908082b081908ull, 0x081908082b08192bull,
    0x081908082b190808ull, 0x081908082b191919ull, 0x081908082b192b08ull, 0x081908082b2b0819ull,
    0x081908082b2b1908ull, 0x0819081908080808ull, 0x081908190808082bull, 0x0819081908081919ull,
    0x0819081908082b08ull, 0x0819081908082b2bull, 0x0819081908190819ull, 0x0819081908191908ull,
    0x081908190819192bull, 0x0819081908192b19ull, 0x08190819082b0808ull, 0x08190819082b082bull,
    0x08190819082b1919ull, 0x08190819082b2b08ull, 0x0819081919080819ull, 0x0819081919081908ull,
    0x081908191908192bull, 0x0819081919082b19ull, 0x0819081919190808ull, 0x081908191919082bull,
    0x0819081919191919ull, 0x0819081919192b08ull, 0x08190819192b0819ull, 0x08190819192b1908ull,
    0x081908192b080808ull, 0x081908192b08082bull, 0x081908192b081919ull, 0x081908192b082b08ull,
    0x081908192b190819ull, 0x081908192b191908ull, 0x0819082b08080819ull, 0x0819082b08081908ull,
    0x0819082b08082b19ull, 0x0819082b08190808ull, 0x0819082b08191919ull, 0x0819082b082b0819ull,
    0x0819082b082b1908ull, 0x0819082b19080808ull, 0x0819082b19081919ull, 0x0819082b19190819ull,
    0x0819082b19191908ull, 0x0819082b2b080819ull, 0x0819082b2b081908ull, 0x0819082b2b190808ull,
    0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull, 0x0819190808082b08ull,
    0x0819190808190819ull, 0x0819190808191908ull, 0x081919080819192bull, 0x0819190808192b19ull,
    0x08191908082b0808ull, 0x08191908082b1919ull, 0x08191908082b2b08ull, 0x0819190819080819ull,
    0x0819190819081908ull, 0x081919081908192bull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x081919081919082bull, 0x0819190819191919ull, 0x0819190819192b08ull, 0x08191908192b0819ull,
    0x08191908192b1908ull, 0x081919082b080808ull, 0x081919082b08082bull, 0x081919082b081919ull,
    0x081919082b082b08ull, 0x081919082b190819ull, 0x081919082b191908ull, 0x081919082b2b0808ull,
    0x0819191908080819ull, 0x0819191908081908ull, 0x081919190808192bull, 0x0819191908082b19ull,
    0x0819191908190808ull, 0x081919190819082bull, 0x0819191908191919ull, 0x0819191908192b08ull,
    0x08191919082b0819ull, 0x08191919082b1908ull, 0x0819191919080808ull, 0x081919191908082bull,
    0x0819191919081919ull, 0x0819191919082b08ull, 0x0819191919190819ull, 0x0819191919191908ull,
    0x08191919192b0808ull, 0x081919192b080819ull, 0x081919192b081908ull, 0x081919192b190808ull,
    0x0819192b08080808ull, 0x0819192b08081919ull, 0x0819192b08082b08ull, 0x0819192b08190819ull,
    0x0819192b08191908ull, 0x0819192b082b0808ull, 0x0819192b19080819ull, 0x0819192b19081908ull,
    0x0819192b19190808ull, 0x0819192b2b080808ull, 0x0819192b2b2b2b2bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b080808192bull, 0x08192b0808082b19ull, 0x08192b0808190808ull,
    0x08192b0808191919ull, 0x08192b0808192b08ull, 0x08192b08082b0819ull, 0x08192b0819080808ull,
    0x08192b081908082bull, 0x08192b0819081919ull, 0x08192b0819082b08ull, 0x08192b0819190819ull,
    0x08192b0819191908ull, 0x08192b08192b0808ull, 0x08192b082b080819ull, 0x08192b082b081908ull,
    0x08192b1908080808ull, 0x08192b190808082bull, 0x08192b1908081919ull, 0x08192b1908082b08ull,
    0x08192b1908190819ull, 0x08192b1908191908ull, 0x08192b19082b0808ull, 0x08192b1919080819ull,
    0x08192b1919081908ull, 0x08192b1919190808ull, 0x08192b19192b2b19ull, 0x08192b192b2b082bull,
    0x08192b2b08081908ull, 0x08192b2b08190808ull, 0x08192b2b19080808ull, 0x08192b2b1919192bull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull, 0x082b080808082b08ull,
    0x082b080808190819ull, 0x082b080808191908ull, 0x082b08080819192bull, 0x082b080808192b19ull,
    0x082b0808082b0808ull, 0x082b0808082b1919ull, 0x082b0808082b2b2bull, 0x082b080819080819ull,
    0x082b080819081908ull, 0x082b080819190808ull, 0x082b08081919082bull, 0x082b080819191919ull,
    0x082b0808192b1908ull, 0x082b08082b080808ull, 0x082b08082b082b2bull, 0x082b08082b191908ull,
    0x082b08082b2b2b2bull, 0x082b081908080819ull, 0x082b081908081908ull, 0x082b081908190808ull,
    0x082b08190819082bull, 0x082b081908191919ull, 0x082b0819082b0819ull, 0x082b081919080808ull,
    0x082b08191908082bull, 0x082b081919081919ull, 0x082b081919190819ull, 0x082b081919191908ull,
    0x082b0819192b0808ull, 0x082b08192b080819ull, 0x082b08192b081908ull, 0x082b08192b190808ull,
    0x082b082b08080808ull, 0x082b082b08082b2bull, 0x082b082b082b082bull, 0x082b082b082b2b08ull,
    0x082b082b082b2b2bull, 0x082b082b19081908ull, 0x082b082b19190808ull, 0x082b082b2b082b08ull,
    0x082b082b2b082b2bull, 0x082b082b2b2b2b08ull, 0x082b190808080819ull, 0x082b190808081908ull,
    0x082b19080808192bull, 0x082b190808082b19ull, 0x082b190808190808ull, 0x082b190808191919ull,
    0x082b190808192b08ull, 0x082b1908082b0819ull, 0x082b1908082b1908ull, 0x082b190819080808ull,
    0x082b19081908082bull, 0x082b190819081919ull, 0x082b190819082b08ull, 0x082b190819190819ull,
    0x082b190819191908ull, 0x082b1908192b0808ull, 0x082b19082b080819ull, 0x082b19082b081908ull,
    0x082b19082b190808ull, 0x082b191908080808ull, 0x082b191908081919ull, 0x082b191908082b08ull,
    0x082b191908190819ull, 0x082b191908191908ull, 0x082b1919082b0808ull, 0x082b191919080819ull,
    0x082b191919081908ull, 0x082b191919190808ull, 0x082b1919192b192bull, 0x082b19192b080808ull,
    0x082b192b08080819ull, 0x082b192b08081908ull, 0x082b192b08190808ull, 0x082b192b19080808ull,
    0x082b192b19192b19ull, 0x082b2b0808080808ull, 0x082b2b0808081919ull, 0x082b2b0808190819ull,
    0x082b2b0808191908ull, 0x082b2b0819080819ull, 0x082b2b0819081908ull, 0x082b2b0819190808ull,
    0x082b2b082b082b2bull, 0x082b2b082b2b2b2bull, 0x082b2b1908080819ull, 0x082b2b1908081908ull,
    0x082b2b1908190808ull, 0x082b2b192b191919ull, 0x082b2b2b08082b2bull, 0x082b2b2b082b082bull,
    0x082b2b2b192b1908ull, 0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull,
    0x1908080808081908ull, 0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull,
    0x190808080819082bull, 0x1908080808191919ull, 0x1908080808192b08ull, 0x1908080808192b2bull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x19080808082b192bull, 0x1908080819080808ull,
    0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull, 0x1908080819082b2bull,
    0x1908080819190819ull, 0x1908080819191908ull, 0x190808081919192bull, 0x1908080819192b19ull,
    0x19080808192b0808ull, 0x19080808192b082bull, 0x19080808192b1919ull, 0x190808082b080819ull,
    0x190808082b081908ull, 0x190808082b190808ull, 0x190808082b191919ull, 0x190808082b192b08ull,
    0x190808082b2b0819ull, 0x190808082b2b1908ull, 0x1908081908080808ull, 0x190808190808082bull,
    0x1908081908081919ull, 0x1908081908082b08ull, 0x1908081908190819ull, 0x1908081908191908ull,
    0x190808190819192bull, 0x1908081908192b19ull, 0x19080819082b0808ull, 0x19080819082b082bull,
    0x19080819082b1919ull, 0x1908081919080819ull, 0x1908081919081908ull, 0x190808191908192bull,
    0x1908081919082b19ull, 0x1908081919190808ull, 0x190808191919082bull, 0x1908081919191919ull,
    0x1908081919192b08ull, 0x19080819192b0819ull, 0x19080819192b1908ull, 0x190808192b080808ull,
    0x190808192b08082bull, 0x190808192b081919ull, 0x190808192b082b08ull, 0x190808192b190819ull,
    0x190808192b191908ull, 0x190808192b2b0808ull, 0x1908082b08080819ull, 0x1908082b08081908ull,
    0x1908082b08190808ull, 0x1908082b0819082bull, 0x1908082b08191919ull, 0x1908082b08192b08ull,
    0x1908082b082b1908ull, 0x1908082b19080808ull, 0x1908082b19081919ull, 0x1908082b19082b08ull,
    0x1908082b19190819ull, 0x1908082b19191908ull, 0x1908082b192b0808ull, 0x1908082b2b080819ull,
    0x1908082b2b081908ull, 0x1908190808080808ull, 0x190819080808082bull, 0x1908190808081919ull,
    0x1908190808082b08ull, 0x1908190808082b2bull, 0x1908190808190819ull, 0x1908190808191908ull,
    0x190819080819192bull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x19081908082b082bull,
    0x19081908082b1919ull, 0x19081908082b2b08ull, 0x1908190819080819ull, 0x1908190819081908ull,
    0x190819081908192bull, 0x1908190819082b19ull, 0x1908190819190808ull, 0x190819081919082bull,
    0x1908190819191919ull, 0x1908190819192b08ull, 0x19081908192b0819ull, 0x19081908192b1908ull,
    0x190819082b080808ull, 0x190819082b08082bull, 0x190819082b081919ull, 0x190819082b082b08ull,
    0x190819082b190819ull, 0x190819082b191908ull, 0x190819082b2b0808ull, 0x1908191908080819ull,
    0x1908191908081908ull, 0x190819190808192bull, 0x1908191908082b19ull, 0x1908191908190808ull,
    0x190819190819082bull, 0x1908191908191919ull, 0x1908191908192b08ull, 0x19081919082b0819ull,
    0x19081919082b1908ull, 0x1908191919080808ull, 0x190819191908082bull, 0x1908191919081919ull,
    0x1908191919082b08ull, 0x1908191919190819ull, 0x1908191919191908ull, 0x19081919192b0808ull,
    0x19081919192b2b2bull, 0x190819192b080819ull, 0x190819192b081908ull, 0x190819192b190808ull,
    0x1908192b08080808ull, 0x1908192b0808082bull, 0x1908192b08081919ull, 0x1908192b08082b08ull,
    0x1908192b08190819ull, 0x1908192b08191908ull, 0x1908192b082b0808ull, 0x1908192b19080819ull,
    0x1908192b19081908ull, 0x1908192b19190808ull, 0x1908192b2b080808ull, 0x1908192b2b2b1919ull,
    0x19082b0808080819ull, 0x19082b0808081908ull, 0x19082b0808082b19ull, 0x19082b0808190808ull,
    0x19082b080819082bull, 0x19082b0808191919ull, 0x19082b0808192b08ull, 0x19082b08082b0819ull,
    0x19082b08082b1908ull, 0x19082b0819080808ull, 0x19082b081908082bull, 0x19082b0819081919ull,
    0x19082b0819082b08ull, 0x19082b0819190819ull, 0x19082b0819191908ull, 0x19082b08192b0808ull,
    0x19082b082b081908ull, 0x19082b082b190808ull, 0x19082b1908080808ull, 0x19082b190808082bull,
    0x19082b1908081919ull, 0x19082b1908082b08ull, 0x19082b1908190819ull, 0x19082b1908191908ull,
    0x19082b19082b0808ull, 0x19082b1919080819ull, 0x19082b1919081908ull, 0x19082b1919190808ull,
    0x19082b192b080808ull, 0x19082b192b19192bull, 0x19082b2b08080819ull, 0x19082b2b08081908ull,
    0x19082b2b08190808ull, 0x19082b2b19080808ull, 0x1919080808080808ull, 0x191908080808082bull,
    0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull, 0x1919080808191908ull,
    0x191908080819192bull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x19190808082b082bull,
    0x19190808082b1919ull, 0x19190808082b2b08ull, 0x1919080819080819ull, 0x1919080819081908ull,
    0x191908081908192bull, 0x1919080819082b19ull, 0x1919080819190808ull, 0x191908081919082bull,
    0x1919080819191919ull, 0x1919080819192b08ull, 0x19190808192b0819ull, 0x19190808192b1908ull,
    0x191908082b080808ull, 0x191908082b08082bull, 0x191908082b081919ull, 0x191908082b082b08ull,
    0x191908082b190819ull, 0x191908082b191908ull, 0x1919081908080819ull, 0x1919081908081908ull,
    0x191908190808192bull, 0x1919081908082b19ull, 0x1919081908190808ull, 0x191908190819082bull,
    0x1919081908191919ull, 0x1919081908192b08ull, 0x19190819082b0819ull, 0x19190819082b1908ull,
    0x1919081919080808ull, 0x191908191908082bull, 0x1919081919081919ull, 0x1919081919082b08ull,
    0x1919081919190819ull, 0x1919081919191908ull, 0x19190819192b0808ull, 0x191908192b080819ull,
    0x191908192b081908ull, 0x191908192b190808ull, 0x1919082b08080808ull, 0x1919082b08081919ull,
    0x1919082b08082b08ull, 0x1919082b08190819ull, 0x1919082b08191908ull, 0x1919082b082b0808ull,
    0x1919082b19080819ull, 0x1919082b19081908ull, 0x1919082b19190808ull, 0x1919082b192b2b19ull,
    0x1919082b2b080808ull, 0x1919190808080819ull, 0x1919190808081908ull, 0x191919080808192bull,
    0x1919190808082b19ull, 0x1919190808190808ull, 0x191919080819082bull, 0x1919190808191919ull,
    0x1919190808192b08ull, 0x19191908082b0819ull, 0x19191908082b1908ull, 0x1919190819080808ull,
    0x191919081908082bull, 0x1919190819081919ull, 0x1919190819082b08ull, 0x1919190819190819ull,
    0x1919190819191908ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b081908ull,
    0x191919082b190808ull, 0x1919191908080808ull, 0x191919190808082bull, 0x1919191908081919ull,
    0x1919191908082b08ull, 0x1919191908190819ull, 0x1919191908191908ull, 0x19191919082b0808ull,
    0x1919191919080819ull, 0x1919191919081908ull, 0x1919191919190808ull, 0x191919192b080808ull,
    0x1919192b08080819ull, 0x1919192b08081908ull, 0x1919192b08190808ull, 0x1919192b082b192bull,
    0x1919192b19080808ull, 0x19192b0808080808ull, 0x19192b080808082bull, 0x19192b0808081919ull,
    0x19192b0808082b08ull, 0x19192b0808190819ull, 0x19192b0808191908ull, 0x19192b08082b0808ull,
    0x19192b0819080819ull, 0x19192b0819081908ull, 0x19192b0819190808ull, 0x19192b0819192b2bull,
    0x19192b082b080808ull, 0x19192b1908080819ull, 0x19192b1908081908ull, 0x19192b1908190808ull,
    0x19192b1919080808ull, 0x19192b2b08080808ull, 0x19192b2b08192b19ull, 0x19192b2b2b081919ull,
    0x19192b2b2b2b2b08ull, 0x192b080808080819ull, 0x192b080808081908ull, 0x192b08080808192bull,
    0x192b080808190808ull, 0x192b08080819082bull, 0x192b080808191919ull, 0x192b080808192b08ull,
    0x192b0808082b0819ull, 0x192b0808082b1908ull, 0x192b080819080808ull, 0x192b080819081919ull,
    0x192b080819082b08ull, 0x192b080819190819ull, 0x192b080819191908ull, 0x192b0808192b0808ull,
    0x192b08082b081908ull, 0x192b08082b190808ull, 0x192b081908080808ull, 0x192b08190808082bull,
    0x192b081908081919ull, 0x192b081908082b08ull, 0x192b081908190819ull, 0x192b081908191908ull,
    0x192b0819082b0808ull, 0x192b081919080819ull, 0x192b081919081908ull, 0x192b081919190808ull,
    0x192b08192b080808ull, 0x192b08192b192b19ull, 0x192b082b08081908ull, 0x192b082b08190808ull,
    0x192b082b19080808ull, 0x192b082b1919192bull, 0x192b082b2b2b0819ull, 0x192b190808080808ull,
    0x192b190808081919ull, 0x192b190808082b08ull, 0x192b190808190819ull, 0x192b190808191908ull,
    0x192b1908082b0808ull, 0x192b190819080819ull, 0x192b190819081908ull, 0x192b190819190808ull,
    0x192b19082b080808ull, 0x192b191908080819ull, 0x192b191908081908ull, 0x192b191908190808ull,
    0x192b191919080808ull, 0x192b191919082b2bull, 0x192b1919192b2b08ull, 0x192b19192b19082bull,
    0x192b192b08080808ull, 0x192b192b2b191908ull, 0x192b2b0808080819ull, 0x192b2b0808081908ull,
    0x192b2b0808190808ull, 0x192b2b08192b1919ull, 0x192b2b082b192b08ull, 0x192b2b1908080808ull,
    0x192b2b19082b2b2bull, 0x192b2b2b1908082bull, 0x192b2b2b2b2b0819ull, 0x2b08080808080808ull,
    0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull, 0x2b08080808190819ull,
    0x2b08080808191908ull, 0x2b08080808192b19ull, 0x2b080808082b0808ull, 0x2b080808082b1919ull,
    0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808081919082bull,
    0x2b08080819191919ull, 0x2b08080819192b08ull, 0x2b080808192b0819ull, 0x2b0808082b080808ull,
    0x2b0808082b081919ull, 0x2b0808082b190819ull, 0x2b0808082b191908ull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b08081908082b19ull, 0x2b08081908190808ull, 0x2b0808190819082bull,
    0x2b08081908191919ull, 0x2b08081908192b08ull, 0x2b080819082b0819ull, 0x2b080819082b1908ull,
    0x2b08081919080808ull, 0x2b0808191908082bull, 0x2b08081919081919ull, 0x2b08081919082b08ull,
    0x2b08081919190819ull, 0x2b08081919191908ull, 0x2b0808192b080819ull, 0x2b0808192b081908ull,
    0x2b0808192b190808ull, 0x2b0808192b2b2b19ull, 0x2b08082b08080808ull, 0x2b08082b08081919ull,
    0x2b08082b08082b2bull, 0x2b08082b08190819ull, 0x2b08082b08191908ull, 0x2b08082b19080819ull,
    0x2b08082b19081908ull, 0x2b08082b19190808ull, 0x2b08190808080819ull, 0x2b08190808081908ull,
    0x2b0819080808192bull, 0x2b08190808082b19ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190808192b08ull, 0x2b081908082b0819ull, 0x2b08190819080808ull,
    0x2b0819081908082bull, 0x2b08190819081919ull, 0x2b08190819082b08ull, 0x2b08190819190819ull,
    0x2b08190819191908ull, 0x2b081908192b0808ull, 0x2b0819082b080819ull, 0x2b0819082b081908ull,
    0x2b0819082b190808ull, 0x2b08191908080808ull, 0x2b0819190808082bull, 0x2b08191908081919ull,
    0x2b08191908082b08ull, 0x2b08191908190819ull, 0x2b08191908191908ull, 0x2b081919082b0808ull,
    0x2b08191919080819ull, 0x2b08191919081908ull, 0x2b08191919190808ull, 0x2b0819192b080808ull,
    0x2b0819192b082b2bull, 0x2b08192b08080819ull, 0x2b08192b08081908ull, 0x2b08192b08190808ull,
    0x2b08192b082b2b19ull, 0x2b08192b19080808ull, 0x2b082b0808080808ull, 0x2b082b0808081919ull,
    0x2b082b0808190819ull, 0x2b082b0808191908ull, 0x2b082b0819080819ull, 0x2b082b0819081908ull,
    0x2b082b0819190808ull, 0x2b082b082b2b082bull, 0x2b082b1908080819ull, 0x2b082b1908081908ull,
    0x2b082b1919080808ull, 0x2b082b19192b1919ull, 0x2b082b2b082b082bull, 0x2b082b2b19192b08ull,
    0x2b082b2b19192b2bull, 0x2b082b2b2b08082bull, 0x2b082b2b2b2b082bull, 0x2b19080808080819ull,
    0x2b19080808081908ull, 0x2b19080808082b19ull, 0x2b19080808190808ull, 0x2b1908080819082bull,
    0x2b19080808191919ull, 0x2b19080808192b08ull, 0x2b190808082b1908ull, 0x2b19080819080808ull,
    0x2b1908081908082bull, 0x2b19080819081919ull, 0x2b19080819082b08ull, 0x2b19080819190819ull,
    0x2b19080819191908ull, 0x2b190808192b0808ull, 0x2b1908082b080819ull, 0x2b1908082b081908ull,
    0x2b1908082b190808ull, 0x2b19081908080808ull, 0x2b19081908081919ull, 0x2b19081908190819ull,
    0x2b19081908191908ull, 0x2b19081919080819ull, 0x2b19081919081908ull, 0x2b19081919190808ull,
    0x2b19081919192b2bull, 0x2b19082b08080819ull, 0x2b19082b08081908ull, 0x2b19082b08190808ull,
    0x2b19082b19080808ull, 0x2b19082b2b2b192bull, 0x2b19190808080808ull, 0x2b1919080808082bull,
    0x2b19190808081919ull, 0x2b19190808082b08ull, 0x2b19190808190819ull, 0x2b19190808191908ull,
    0x2b191908082b0808ull, 0x2b19190819080819ull, 0x2b19190819081908ull, 0x2b19190819190808ull,
    0x2b1919082b080808ull, 0x2b1919082b19192bull, 0x2b19191908080819ull, 0x2b19191908081908ull,
    0x2b19191908190808ull, 0x2b19191919080808ull, 0x2b1919192b192b08ull, 0x2b1919192b2b0819ull,
    0x2b19192b08080808ull, 0x2b19192b1908192bull, 0x2b19192b192b1908ull, 0x2b192b0808080819ull,
    0x2b192b0808081908ull, 0x2b192b0808190808ull, 0x2b192b08082b192bull, 0x2b192b0819080808ull,
    0x2b192b082b2b2b19ull, 0x2b192b1908080808ull, 0x2b192b1919082b19ull, 0x2b192b191919082bull,
    0x2b192b2b2b190808ull, 0x2b2b080808080808ull, 0x2b2b080808081919ull, 0x2b2b080808082b2bull,
    0x2b2b080808191908ull, 0x2b2b0808082b082bull, 0x2b2b0808082b2b2bull, 0x2b2b080819080819ull,
    0x2b2b080819081908ull, 0x2b2b080819190808ull, 0x2b2b08082b2b082bull, 0x2b2b08082b2b2b2bull,
    0x2b2b081919080808ull, 0x2b2b0819192b1919ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b2bull,
    0x2b2b082b082b082bull, 0x2b2b082b082b2b08ull, 0x2b2b082b082b2b2bull, 0x2b2b082b2b08082bull,
    0x2b2b082b2b082b08ull, 0x2b2b082b2b082b2bull, 0x2b2b082b2b2b2b08ull, 0x2b2b190808080819ull,
    0x2b2b190808081908ull, 0x2b2b190808190808ull, 0x2b2b190819080808ull, 0x2b2b19082b082b19ull,
    0x2b2b19082b2b1908ull, 0x2b2b191908080808ull, 0x2b2b191908192b19ull, 0x2b2b192b19190819ull,
    0x2b2b2b0808082b2bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b082bull, 0x2b2b2b1919191908ull,
    0x2b2b2b192b08192bull, 0x2b2b2b2b08082b08ull, 0x2b2b2b2b08082b2bull, 0x2b2b2b2b082b0808ull,
    0x2b2b2b2b082b082bull, 0x2b2b2b2b082b2b08ull, 0x2b2b2b2b2b082b08ull, 0x2b2b2b2b2b2b2b2bull,
};

__device__ const unsigned int IQ3XXS_GRID[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu,
    0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu,
    0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u,
    0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u,
    0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu,
    0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u,
    0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu,
    0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu,
    0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu,
    0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu,
    0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u,
    0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u,
    0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu,
    0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu,
    0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u,
    0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u,
    0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu,
    0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu,
    0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u,
    0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu,
    0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu,
    0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu,
    0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu,
    0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu,
    0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u,
    0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u,
    0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu,
    0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u,
    0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u,
    0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu,
    0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u,
    0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu,
    0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

__device__ const unsigned int IQ3S_GRID[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu,
    0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u,
    0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u,
    0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u,
    0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u,
    0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu,
    0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u,
    0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u,
    0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u,
    0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu,
    0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u,
    0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu,
    0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u,
    0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u,
    0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u,
    0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u,
    0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u,
    0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u,
    0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u,
    0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu,
    0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u,
    0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u,
    0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u,
    0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u,
    0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u,
    0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u,
    0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u,
    0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u,
    0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u,
    0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u,
    0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u,
    0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u,
    0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u,
    0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u,
    0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu,
    0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u,
    0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u,
    0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u,
    0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u,
    0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u,
    0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u,
    0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u,
    0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u,
    0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u,
    0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u,
    0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu,
    0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u,
    0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u,
    0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu,
    0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u,
    0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u,
    0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u,
    0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u,
    0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u,
    0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u,
    0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u,
    0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u,
    0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu,
    0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u,
    0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u,
    0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u,
    0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u,
    0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u,
    0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u,
    0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

#define IQ_IQ2_XXS 0
#define IQ_IQ2_XS 1
#define IQ_IQ2_S 2
#define IQ_IQ3_XXS 3
#define IQ_IQ3_S 4

__device__ __forceinline__ unsigned int iq_block_bytes(int format) {
    switch (format) {
        case IQ_IQ2_XXS: return 64u;
        case IQ_IQ2_XS: return 72u;
        case IQ_IQ2_S: return 80u;
        case IQ_IQ3_XXS: return 96u;
        default: return 108u;
    }
}

// `ksigns_iq2xs`: a 7-bit sign pattern plus the bit making the count of
// negatives even.
__device__ __forceinline__ unsigned int iq_signs(unsigned int index) {
    index &= 0x7Fu;
    return index | ((__popc(index) & 1u) << 7);
}

__device__ __forceinline__ unsigned int iq_word(const unsigned char* block, unsigned int offset) {
    return *reinterpret_cast<const unsigned int*>(block + offset);
}

// Group `l` (values 8 l .. 8 l + 7) of run `ib` of a super-block: its grid
// values as two words, its sign byte and its scale factor (before `d`).
__device__ __forceinline__ void iq_group(
    int format,
    const unsigned int* grid,
    const unsigned char* block,
    unsigned int ib,
    unsigned int l,
    unsigned int* w0,
    unsigned int* w1,
    unsigned int* signs,
    float* scale
) {
    switch (format) {
        case IQ_IQ2_XXS: {
            unsigned int index = (iq_word(block, 8 * ib) >> (8 * l)) & 0xFFu;
            unsigned int aux = iq_word(block, 8 * ib + 4);
            *w0 = grid[2 * index];
            *w1 = grid[2 * index + 1];
            *signs = iq_signs(aux >> (7 * l));
            *scale = (0.5f + (float)(aux >> 28)) * 0.25f;
            break;
        }
        case IQ_IQ2_XS: {
            unsigned int code = (iq_word(block, 8 * ib + 4 * (l / 2)) >> (16 * (l % 2))) & 0xFFFFu;
            unsigned int index = code & 511u;
            *w0 = grid[2 * index];
            *w1 = grid[2 * index + 1];
            *signs = iq_signs(code >> 9);
            *scale = (0.5f + (float)((block[64 + ib] >> (4 * (l / 2))) & 0xF)) * 0.25f;
            break;
        }
        case IQ_IQ2_S: {
            unsigned int index = block[4 * ib + l] | (((block[64 + ib] >> (2 * l)) & 3u) << 8);
            *w0 = grid[2 * index];
            *w1 = grid[2 * index + 1];
            *signs = block[32 + 4 * ib + l];
            *scale = (0.5f + (float)((block[72 + ib] >> (4 * (l / 2))) & 0xF)) * 0.25f;
            break;
        }
        case IQ_IQ3_XXS: {
            unsigned int aux = iq_word(block, 64 + 4 * ib);
            *w0 = grid[block[8 * ib + 2 * l]];
            *w1 = grid[block[8 * ib + 2 * l + 1]];
            *signs = iq_signs(aux >> (7 * l));
            *scale = (0.5f + (float)(aux >> 28)) * 0.5f;
            break;
        }
        default: {
            unsigned int high = block[64 + ib];
            unsigned int i0 = block[8 * ib + 2 * l] | (((high >> (2 * l)) & 1u) << 8);
            unsigned int i1 = block[8 * ib + 2 * l + 1] | (((high >> (2 * l + 1)) & 1u) << 8);
            *w0 = grid[i0];
            *w1 = grid[i1];
            *signs = block[72 + 4 * ib + l];
            *scale = (float)(1 + 2 * ((block[104 + ib / 2] >> (4 * (ib % 2))) & 0xF));
            break;
        }
    }
}

// The grid of `format` as words: two per 8-value IQ2 entry, one per
// 4-value IQ3 entry.
__device__ __forceinline__ const unsigned int* iq_global_grid(int format, unsigned int* words) {
    switch (format) {
        case IQ_IQ2_XXS: *words = 512; return reinterpret_cast<const unsigned int*>(IQ2XXS_GRID);
        case IQ_IQ2_XS: *words = 1024; return reinterpret_cast<const unsigned int*>(IQ2XS_GRID);
        case IQ_IQ2_S: *words = 2048; return reinterpret_cast<const unsigned int*>(IQ2S_GRID);
        case IQ_IQ3_XXS: *words = 256; return IQ3XXS_GRID;
        default: *words = 512; return IQ3S_GRID;
    }
}

// The grids of IQ2_XXS (512 words), IQ2_XS (1024) and IQ2_S (2048), one after
// the other, for the Tensor Core module: it is compiled apart and cannot see
// these tables, so its Kernels read them from a buffer this fills once.
extern "C" __global__ void iq2_grids_export_kernel(unsigned int* out) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int offset = 0;
    for (int format = IQ_IQ2_XXS; format <= IQ_IQ2_S; format++) {
        unsigned int words;
        const unsigned int* grid = iq_global_grid(format, &words);
        if (idx >= offset && idx < offset + words) {
            out[idx] = grid[idx - offset];
        }
        offset += words;
    }
}

// Bytes 0xFF where the four low bits of `bits` are set.
__device__ __forceinline__ unsigned int iq_sign_mask(unsigned int bits) {
    return (((bits & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// Group values with their signs applied, as signed bytes.
__device__ __forceinline__ int iq_signed(unsigned int values, unsigned int mask) {
    return (int)__vsub4(values ^ mask, mask);
}

// The logical matrix as f32, one thread per stored element.
extern "C" __global__ void iq_dequantize_kernel(
    int format,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    unsigned long long super_block = (r * stored_cols + c) / 256;
    unsigned int w = (unsigned int)(c % 256);
    unsigned int words;
    const unsigned int* grid = iq_global_grid(format, &words);
    unsigned int w0, w1, signs;
    float scale;
    iq_group(format, grid, blocks + super_block * iq_block_bytes(format), w / 32, (w % 32) / 8,
        &w0, &w1, &signs, &scale);
    unsigned int j = w % 8;
    unsigned int byte = ((j < 4 ? w0 : w1) >> (8 * (j % 4))) & 0xFFu;
    float value = d[super_block] * scale * (float)byte;
    if ((signs >> j) & 1u) {
        value = -value;
    }
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// `iq4_int8_codes_kernel` for `Q4_K` (`matmul_int8_rows`): `value = (d * scale) * q - dmin * min`,
// so the codes are the quants themselves (0 to 15) with the run's scale `d * scale`, and the
// offset `-(dmin * min)` of a run is kept apart, as the `[runs_per_row, n]` matrix that the sums of
// the activations' runs multiply. A run of 32 values is a sub-block: one nibble of 32 bytes.
extern "C" __global__ void q4k_int8_codes_kernel(
    const unsigned char* blocks,
    signed char* codes,
    float* run_scales,
    float* run_offsets,
    unsigned long long n,
    unsigned long long runs_per_row
) {
    unsigned long long run = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= n * runs_per_row) {
        return;
    }
    const unsigned char* block = blocks + run / 8 * Q4K_BLOCK_BYTES;
    int sub = (int)(run % 8);
    const uint4* packed = reinterpret_cast<const uint4*>(block + 16 + 32 * (sub / 2));
    unsigned int shift = 4 * (sub & 1);
    uint4* out = reinterpret_cast<uint4*>(codes + run * 32);
#pragma unroll
    for (int half = 0; half < 2; half++) {
        uint4 bytes = packed[half];
        bytes.x = (bytes.x >> shift) & 0x0F0F0F0Fu;
        bytes.y = (bytes.y >> shift) & 0x0F0F0F0Fu;
        bytes.z = (bytes.z >> shift) & 0x0F0F0F0Fu;
        bytes.w = (bytes.w >> shift) & 0x0F0F0F0Fu;
        out[half] = bytes;
    }
    float scale, min;
    q4k_scale_min(sub, block + 4, &scale, &min);
    run_scales[run] = q4k_half(block) * scale;
    run_offsets[run % runs_per_row * n + run / runs_per_row] = -(q4k_half(block + 2) * min);
}

// `iq4_int8_codes_kernel` for `Q6_K` (`matmul_int8_rows`): `value = (d * scale) * (q - 32)` with a
// scale to every 16 values, so the codes are `q - 32` and a run of 32 has two scales.
extern "C" __global__ void q6k_int8_codes_kernel(
    const unsigned char* blocks,
    const float* d,
    signed char* codes,
    float* half_run_scales,
    unsigned long long runs
) {
    unsigned long long run = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= runs) {
        return;
    }
    unsigned long long super_block = run / 8;
    unsigned int ib = (unsigned int)(run % 8);
    unsigned int h = ib / 4;
    unsigned int g = ib % 4;
    const unsigned char* block = blocks + super_block * Q6K_BLOCK_BYTES;
    const unsigned int* low =
        reinterpret_cast<const unsigned int*>(block + 64 * h + 32 * (g % 2));
    const unsigned int* high = reinterpret_cast<const unsigned int*>(block + 128 + 32 * h);
    unsigned int* out = reinterpret_cast<unsigned int*>(codes + run * 32);
#pragma unroll
    for (int word = 0; word < 8; word++) {
        unsigned int nibbles = (low[word] >> (g < 2 ? 0 : 4)) & 0x0F0F0F0Fu;
        unsigned int tops = (high[word] >> (2 * g)) & 0x03030303u;
        // `q - 32` in each byte: six bits with the top one flipped, extended to eight.
        unsigned int flipped = (nibbles | (tops << 4)) ^ 0x20202020u;
        unsigned int sign = flipped & 0x20202020u;
        out[word] = flipped | (sign << 1) | (sign << 2);
    }
#pragma unroll
    for (unsigned int half = 0; half < 2; half++) {
        half_run_scales[2 * run + half] =
            d[super_block] * (float)(signed char)block[192 + 2 * ib + half];
    }
}

// The sum of each run of 32 int8 activations times the run's scale: what a run's constant offset
// (`q4k_int8_codes_kernel`) multiplies.
extern "C" __global__ void int8_run_sums_kernel(
    const signed char* aq,
    const float* ad,
    float* sums,
    unsigned long long runs
) {
    unsigned long long run = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= runs) {
        return;
    }
    const int* words = reinterpret_cast<const int*>(aq + run * 32);
    int sum = 0;
#pragma unroll
    for (int word = 0; word < 8; word++) {
        sum += i8_sum4(words[word]);
    }
    sums[run] = (float)sum * ad[run];
}

// `iq4_int8_codes_kernel` for the IQ2/IQ3 formats whose four groups of a run share one scale
// (`IQ2_XXS`, `IQ3_XXS`, `IQ3_S`: `iq_group`'s `scale` does not depend on the group): a grid
// entry's bytes are at most 62, so the codes, signs applied, are int8; the run's scale is
// `d * scale`, the product `iq_dequantize_kernel` forms.
extern "C" __global__ void iq_int8_codes_kernel(
    int format,
    const unsigned char* blocks,
    const float* d,
    signed char* codes,
    float* run_scales,
    unsigned long long runs
) {
    unsigned long long run = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (run >= runs) {
        return;
    }
    unsigned long long super_block = run / 8;
    unsigned int ib = (unsigned int)(run % 8);
    unsigned int words;
    const unsigned int* grid = iq_global_grid(format, &words);
    const unsigned char* block = blocks + super_block * iq_block_bytes(format);
    unsigned int values[8];
    float scale = 0.0f;
#pragma unroll
    for (unsigned int l = 0; l < 4; l++) {
        unsigned int w0, w1, signs;
        float group_scale;
        iq_group(format, grid, block, ib, l, &w0, &w1, &signs, &group_scale);
        if (l == 0) {
            scale = group_scale;
        }
        values[2 * l] = (unsigned int)iq_signed(w0, iq_sign_mask(signs));
        values[2 * l + 1] = (unsigned int)iq_signed(w1, iq_sign_mask(signs >> 4));
    }
    uint4* out = reinterpret_cast<uint4*>(codes + run * 32);
    out[0] = make_uint4(values[0], values[1], values[2], values[3]);
    out[1] = make_uint4(values[4], values[5], values[6], values[7]);
    run_scales[run] = d[super_block] * scale;
}

// One run's (32 values) contribution against its int8 activations `x`
// (eight words), before `d` and the activation scale.
__device__ __forceinline__ float iq_run_dot(
    int format,
    const unsigned int* grid,
    const unsigned char* block,
    unsigned int ib,
    const int* x
) {
    float total = 0.0f;
#pragma unroll
    for (unsigned int l = 0; l < 4; l++) {
        unsigned int w0, w1, signs;
        float scale;
        iq_group(format, grid, block, ib, l, &w0, &w1, &signs, &scale);
        int dot = i8_dot4(iq_signed(w0, iq_sign_mask(signs)), x[2 * l],
            i8_dot4(iq_signed(w1, iq_sign_mask(signs >> 4)), x[2 * l + 1], 0));
        total += scale * (float)dot;
    }
    return total;
}

// Loads `format`'s grid into `shared` (every thread of the block takes
// part, so call it before any early return).
__device__ __forceinline__ void iq_load_grid(int format, unsigned int* shared) {
    unsigned int words;
    const unsigned int* grid = iq_global_grid(format, &words);
    unsigned int threads = blockDim.x * blockDim.y;
    for (unsigned int i = threadIdx.y * blockDim.x + threadIdx.x; i < words; i += threads) {
        shared[i] = grid[i];
    }
    __syncthreads();
}

#define IQ_COLS 2

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed IQ2/IQ3
// weight stored transposed, over int8 activations: one warp per IQ_COLS
// columns, eight lanes per super-block, a lane's 32 values one activation
// block; the grid read from shared memory.
extern "C" __global__ void iq_matmul_rows_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    __shared__ unsigned int grid[2048];
    iq_load_grid(format, grid);
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * IQ_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)IQ_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / 256;
    unsigned int ib = lane % 8;
    unsigned int bytes = iq_block_bytes(format);
    float acc[Q8_MATMUL_ROWS][IQ_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < IQ_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * 256 + 32 * ib;
        // The columns' run decoded once, for every row of the block: the grid
        // lookups, signs and scales were repeated for each of the eight rows.
        int wq[IQ_COLS][8];
        float scale[IQ_COLS][4];
        float block_d[IQ_COLS];
#pragma unroll
        for (int c = 0; c < IQ_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            const unsigned char* block = blocks + index * bytes;
            block_d[c] = d[index];
#pragma unroll
            for (unsigned int l = 0; l < 4; l++) {
                unsigned int w0, w1, signs;
                iq_group(format, grid, block, ib, l, &w0, &w1, &signs, &scale[c][l]);
                wq[c][2 * l] = iq_signed(w0, iq_sign_mask(signs));
                wq[c][2 * l + 1] = iq_signed(w1, iq_sign_mask(signs >> 4));
            }
        }
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                int x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float da = ad[at >> 5];
#pragma unroll
                for (int c = 0; c < IQ_COLS; c++) {
                    float total = 0.0f;
#pragma unroll
                    for (unsigned int l = 0; l < 4; l++) {
                        int dot = i8_dot4(wq[c][2 * l], x[2 * l],
                            i8_dot4(wq[c][2 * l + 1], x[2 * l + 1], 0));
                        total += scale[c][l] * (float)dot;
                    }
                    acc[r][c] += da * block_d[c] * total;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < IQ_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// `silu(a x gate) * (a x up)` for two packed IQ2/IQ3 weights of one
// format, stored transposed, over int8 activations.
extern "C" __global__ void iq_gated_matmul_rows_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* gate_blocks,
    const float* gate_d,
    const unsigned char* up_blocks,
    const float* up_d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    __shared__ unsigned int grid[2048];
    iq_load_grid(format, grid);
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / 256;
    unsigned int ib = lane % 8;
    unsigned int bytes = iq_block_bytes(format);
    float gate_acc[Q8_MATMUL_ROWS];
    float up_acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        gate_acc[r] = 0.0f;
        up_acc[r] = 0.0f;
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long index = col * super_blocks + sb;
        unsigned long long base = sb * 256 + 32 * ib;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                int x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float da = ad[at >> 5];
                gate_acc[r] += da * gate_d[index]
                    * iq_run_dot(format, grid, gate_blocks + index * bytes, ib, x);
                up_acc[r] += da * up_d[index]
                    * iq_run_dot(format, grid, up_blocks + index * bytes, ib, x);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float g = gate_acc[r];
        float u = up_acc[r];
#pragma unroll
        for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
            g += __shfl_xor_sync(0xffffffffu, g, offset_);
            u += __shfl_xor_sync(0xffffffffu, u, offset_);
        }
        if (lane == 0 && r < (int)rows) {
            out[(first_row + r) * n + col] = g * (1.0f / (1.0f + expf(-g))) * u;
        }
    }
}

// ---------------------------------------------------------------------------
// Packed `Q5_K` weights (`execute-direct-quantized-weights`): GGUF
// `block_q5_K` super-blocks kept as stored, 176 bytes each -- `f16` `d`
// and `dmin`, the twelve `Q4_K` scale/min bytes, a 32-byte high-bit plane
// `qh`, then the 128 bytes of low nibbles laid out as `Q4_K`'s. Value `64 c
// + i` (c = 0..3, i = 0..31) is `(qs[32 c + i] & 0xF) | (bit 2c of qh[i]) <<
// 4`, value `64 c + 32 + i` is `(qs[32 c + i] >> 4) | (bit 2c + 1 of qh[i])
// << 4`; `value = d * scale * q - dmin * min` (`ggml-quants.c`'s
// `dequantize_row_q5_K`). Every super-block stays 16-byte aligned.

#define Q5K_BLOCK_BYTES 176

// The logical matrix as f32, one thread per stored element (as
// `q4k_dequantize_kernel`).
extern "C" __global__ void q5k_dequantize_kernel(
    const unsigned char* blocks,
    float* out,
    unsigned long long stored_rows,
    unsigned long long stored_cols,
    unsigned int transposed,
    // An embedding lookup's ids, or null (`packed_element`).
    const float* row_ids,
    unsigned long long id_count,
    int* invalid_id_flag
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long r, c;
    if (!packed_element(idx, stored_rows, stored_cols, row_ids, id_count, invalid_id_flag, &r, &c)) {
        return;
    }
    const unsigned char* block = blocks
        + (r * (stored_cols / Q4K_BLOCK_VALUES) + c / Q4K_BLOCK_VALUES) * Q5K_BLOCK_BYTES;
    unsigned int w = (unsigned int)(c % Q4K_BLOCK_VALUES);
    unsigned int chunk = w / 64;
    unsigned int within = w % 64;
    unsigned char byte = block[48 + 32 * chunk + (within % 32)];
    unsigned char high = block[16 + (within % 32)];
    int sub = 2 * chunk + (within >= 32 ? 1 : 0);
    unsigned int q = (within >= 32 ? (byte >> 4) : (byte & 0xF)) | (((high >> sub) & 1) << 4);
    float d = half_bits_to_float((unsigned short)(block[0] | (block[1] << 8)));
    float dmin = half_bits_to_float((unsigned short)(block[2] | (block[3] << 8)));
    float scale, min;
    q4k_scale_min(sub, block + 4, &scale, &min);
    float value = (d * scale) * (float)q - dmin * min;
    if (transposed) {
        out[c * stored_rows + r] = value;
    } else {
        out[idx] = value;
    }
}

// One packed `Q5_K` column's partial dot products for this lane's 32 values
// (16 of sub-block 2c, 16 of 2c + 1) against f32 activations `x`.
__device__ __forceinline__ float q5k_lane_dot(
    const unsigned char* block,
    unsigned int chunk,
    unsigned int offset,
    const float* x
) {
    int4 packed = *reinterpret_cast<const int4*>(block + 48 + 32 * chunk + offset);
    int4 packed_high = *reinterpret_cast<const int4*>(block + 16 + offset);
    const unsigned int* q = reinterpret_cast<const unsigned int*>(&packed);
    const unsigned int* h = reinterpret_cast<const unsigned int*>(&packed_high);
    // Rotations left that bring a sub-block's bit of each byte to its bit 4
    // (the count is taken modulo 32).
    unsigned int turn_lo = 4 - 2 * chunk, turn_hi = 3 - 2 * chunk;
    Q4kScales scales = q4k_chunk_scales(block, chunk);
    float dot_lo = 0.0f, sum_lo = 0.0f, dot_hi = 0.0f, sum_hi = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j += 4) {
        float4 vl = *reinterpret_cast<const float4*>(x + j);
        float4 vh = *reinterpret_cast<const float4*>(x + 32 + j);
        const float lo[4] = {vl.x, vl.y, vl.z, vl.w};
        const float hi[4] = {vh.x, vh.y, vh.z, vh.w};
        unsigned int q4 = q[j / 4], h4 = h[j / 4];
        unsigned int high_lo = __funnelshift_l(h4, h4, turn_lo);
        unsigned int high_hi = __funnelshift_l(h4, h4, turn_hi);
        add_products(dot_lo, lo, low_bits_f32<0x1Fu>(nibble_and_high(q4, high_lo, 0x0F0F0F0Fu)));
        add_products(dot_hi, hi, low_bits_f32<0x1Fu>(nibble_and_high(q4 >> 4, high_hi, 0x0F0F0F0Fu)));
#pragma unroll
        for (int i = 0; i < 4; i++) {
            sum_lo += lo[i];
            sum_hi += hi[i];
        }
    }
    return scales.d_lo * dot_lo - scales.m_lo * sum_lo
        + scales.d_hi * dot_hi - scales.m_hi * sum_hi;
}

// [`q5k_lane_dot`] over int8 activations (`xlo`, `xhi` with block scales
// `dlo`, `dhi`): the 5-bit values built four at a time and multiplied with
// `__dp4a`.
__device__ __forceinline__ float q5k_lane_dot_int8(
    const unsigned char* block,
    unsigned int chunk,
    unsigned int offset,
    int4 xlo,
    int4 xhi,
    float dlo,
    float dhi
) {
    int4 packed = *reinterpret_cast<const int4*>(block + 48 + 32 * chunk + offset);
    int4 packed_high = *reinterpret_cast<const int4*>(block + 16 + offset);
    Q4kScales scales = q4k_chunk_scales(block, chunk);
    const int* q = reinterpret_cast<const int*>(&packed);
    const int* h = reinterpret_cast<const int*>(&packed_high);
    const int* lo = reinterpret_cast<const int*>(&xlo);
    const int* hi = reinterpret_cast<const int*>(&xhi);
    unsigned int bit_lo = 2 * chunk, bit_hi = 2 * chunk + 1;
    int dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned int high = (unsigned int)h[j];
        int qlo = (q[j] & 0x0F0F0F0F) | (int)(((high >> bit_lo) & 0x01010101u) << 4);
        int qhi = ((q[j] >> 4) & 0x0F0F0F0F) | (int)(((high >> bit_hi) & 0x01010101u) << 4);
        dot_lo = i8_dot4(qlo, lo[j], dot_lo);
        dot_hi = i8_dot4(qhi, hi[j], dot_hi);
        sum_lo += i8_sum4(lo[j]);
        sum_hi += i8_sum4(hi[j]);
    }
    return dlo * (scales.d_lo * (float)dot_lo - scales.m_lo * (float)sum_lo)
        + dhi * (scales.d_hi * (float)dot_hi - scales.m_hi * (float)sum_hi);
}

// The final warp reduction and store shared by the `Q5_K` matmuls.
__device__ __forceinline__ void q5k_store(
    float (*acc)[Q4K_COLS],
    float* out,
    unsigned long long first_row,
    unsigned long long col0,
    unsigned int rows,
    unsigned int cols,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (threadIdx.x == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `Q5_K`
// weight stored transposed: `q4k_matmul_rows_kernel`'s layout of warps,
// lanes and columns.
extern "C" __global__ void q5k_matmul_rows_kernel(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * Q4K_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)Q4K_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[Q8_MATMUL_ROWS][Q4K_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
#pragma unroll
                for (int c = 0; c < Q4K_COLS; c++) {
                    unsigned int column = (unsigned int)c < cols ? c : 0;
                    const unsigned char* block =
                        blocks + ((col0 + column) * super_blocks + sb) * Q5K_BLOCK_BYTES;
                    acc[r][c] += q5k_lane_dot(block, chunk, offset, x);
                }
            }
        }
    }
    q5k_store(acc, out, first_row, col0, rows, cols, n, addend, addend_mode);
}

// `q5k_matmul_rows_kernel` over int8 activations.
extern "C" __global__ void q5k_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * Q4K_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)Q4K_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[Q8_MATMUL_ROWS][Q4K_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        const unsigned char* block[Q4K_COLS];
#pragma unroll
        for (int c = 0; c < Q4K_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            block[c] = blocks + ((col0 + column) * super_blocks + sb) * Q5K_BLOCK_BYTES;
        }
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 xlo = *reinterpret_cast<const int4*>(aq + at);
                int4 xhi = *reinterpret_cast<const int4*>(aq + at + 32);
                float dlo = ad[at >> 5];
                float dhi = ad[(at + 32) >> 5];
#pragma unroll
                for (int c = 0; c < Q4K_COLS; c++) {
                    acc[r][c] += q5k_lane_dot_int8(block[c], chunk, offset, xlo, xhi, dlo, dhi);
                }
            }
        }
    }
    q5k_store(acc, out, first_row, col0, rows, cols, n, addend, addend_mode);
}

// Head-wise concatenation (`concat` with `axis = "heads"`,
// `express-latent-attention-forms`): each output row holds `heads` heads,
// head `h` being the first input's head `h` (`a_width` values) followed by
// the second input's head `h`, or its only head when `b_heads == 1`
// (`b_width` values). One thread per output element.
extern "C" __global__ void concat_heads_kernel(
    const float* a,
    const float* b,
    float* out,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long a_width,
    unsigned long long b_width,
    unsigned long long b_heads
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long width = a_width + b_width;
    if (idx >= rows * heads * width) {
        return;
    }
    unsigned long long row = idx / (heads * width);
    unsigned long long rem = idx % (heads * width);
    unsigned long long head = rem / width;
    unsigned long long j = rem % width;
    out[idx] = j < a_width
        ? a[(row * heads + head) * a_width + j]
        : b[(row * b_heads + (b_heads == 1 ? 0 : head)) * b_width + (j - a_width)];
}

// ---------------------------------------------------------------------------
// TurboQuant KV stores (`turboquant-kv-history`): each head's row is stored
// as its f32 norm and, per coordinate of the rotated unit vector
// `y = Pi x / |x|` (`Pi = H D / sqrt(d)`: the Walsh-Hadamard transform `H`
// after the fixed signs `D`), the index of its nearest Lloyd-Max centroid
// (`magnetar_provider_api::turboquant`). A (row, head)'s codes are
// contiguous: `bits` (3 or 4) per coordinate, little-endian bit order (two
// 4-bit codes per byte, low nibble first). The store also keeps one f32
// offset per column of its rows: the mean of the rows of the write that
// starts its history (`tq_offsets_kernel`). A row is quantized as its
// difference from the offsets, and the store reads back as
// `offsets + |x - offsets| * Pi^T c[idx]`.

#define TQ_MAX_DIM 512
#define TQ_MAX_THREADS 256

// Code `i` of one (row, head)'s packed codes.
__device__ __forceinline__ unsigned int tq_code(
    const unsigned char* codes,
    unsigned int bits,
    unsigned int i
) {
    unsigned int bit = i * bits;
    unsigned int low = codes[bit >> 3];
    unsigned int high = ((bit & 7u) + bits > 8u) ? codes[(bit >> 3) + 1] : 0u;
    return ((low | (high << 8)) >> (bit & 7u)) & ((1u << bits) - 1u);
}

// The unnormalized Walsh-Hadamard transform of `d` (a power of two) values
// in shared memory, in place, by the whole block: the butterflies of
// `walsh_hadamard_in_place`, stride 1 first, so the sums are the same.
__device__ __forceinline__ void tq_hadamard(float* values, unsigned int d) {
    for (unsigned int half = 1; half < d; half <<= 1) {
        for (unsigned int t = threadIdx.x; t < d / 2; t += blockDim.x) {
            unsigned int i = (t / half) * 2 * half + (t % half);
            float a = values[i];
            float b = values[i + half];
            values[i] = a + b;
            values[i + half] = a - b;
        }
        __syncthreads();
    }
}

// A TurboQuant store's offsets, set by the write at row 0: per column of
// the `width`-wide rows, the mean of the first `count - *padding` of its
// `count` rows (a replayed bucketed prefill does not compute its trailing
// padding rows), summed in row order as `turboquant_store_offsets` sums
// them. One thread per column.
extern "C" __global__ void tq_offsets_kernel(
    const float* rows,
    float* offsets,
    unsigned long long width,
    unsigned long long count,
    const unsigned long long* padding
) {
    unsigned long long column = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= width) {
        return;
    }
    unsigned long long skipped = padding ? *padding : 0ull;
    unsigned long long read = count > skipped ? count - skipped : 0ull;
    float sum = 0.0f;
    for (unsigned long long r = 0; r < read; r++) {
        sum += rows[r * width + column];
    }
    offsets[column] = read > 0 ? sum / (float)read : 0.0f;
}

// `kv-write` into a TurboQuant store: block (r, h) quantizes head `h` of
// written row `r`, less the store's offsets, into store row
// `row_offset + step_offset + r`; a store row below `exact_rows` is copied
// as it is into the exact head (`keep-turboquant-kv-head-exact`) instead,
// its codes left unwritten (nothing reads them). The block has a
// power-of-two thread count of at most TQ_MAX_THREADS.
extern "C" __global__ void tq_kv_write_kernel(
    const float* rows,
    const float* offsets,
    unsigned char* codes,
    float* norms,
    const float* signs,
    const float* boundaries,
    unsigned long long heads,
    unsigned long long d,
    unsigned int bits,
    unsigned long long row_offset,
    const unsigned long long* step_offset,
    float* exact,
    unsigned long long exact_rows
) {
    __shared__ float values[TQ_MAX_DIM];
    __shared__ unsigned char indices[TQ_MAX_DIM];
    __shared__ float reduce[TQ_MAX_THREADS];
    unsigned long long r = blockIdx.x;
    unsigned long long h = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int dim = (unsigned int)d;
    const float* x = rows + (r * heads + h) * d;
    unsigned long long row = row_offset + (step_offset ? *step_offset : 0ull) + r;
    if (row < exact_rows) {
        float* out = exact + (row * heads + h) * d;
        for (unsigned int i = tid; i < dim; i += blockDim.x) {
            out[i] = x[i];
        }
        return;
    }
    const float* offset = offsets + h * d;
    float local = 0.0f;
    for (unsigned int i = tid; i < dim; i += blockDim.x) {
        float value = x[i] - offset[i];
        values[i] = value;
        local += value * value;
    }
    reduce[tid] = local;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        __syncthreads();
    }
    float norm = sqrtf(reduce[0]);
    // A zero row stores zero codes and norm; a non-finite one keeps its
    // norm, so it reads back non-finite.
    bool live = norm > 0.0f && isfinite(norm);
    for (unsigned int i = tid; i < dim; i += blockDim.x) {
        values[i] = live ? values[i] / norm * signs[i] : 0.0f;
    }
    __syncthreads();
    tq_hadamard(values, dim);
    float scale = 1.0f / sqrtf((float)dim);
    unsigned int boundary_count = (1u << bits) - 1u;
    for (unsigned int i = tid; i < dim; i += blockDim.x) {
        float y = values[i] * scale;
        unsigned int index = 0;
        for (unsigned int b = 0; b < boundary_count; b++) {
            index += boundaries[b] < y ? 1u : 0u;
        }
        indices[i] = live ? (unsigned char)index : (unsigned char)0;
    }
    __syncthreads();
    unsigned int code_bytes = dim * bits / 8u;
    unsigned char* out = codes + (row * heads + h) * code_bytes;
    for (unsigned int byte = tid; byte < code_bytes; byte += blockDim.x) {
        unsigned int first_bit = byte * 8u;
        unsigned int first = first_bit / bits;
        unsigned int last = (first_bit + 7u) / bits;
        unsigned int packed = 0;
        for (unsigned int i = first; i <= last && i < dim; i++) {
            int shift = (int)(i * bits) - (int)first_bit;
            unsigned int index = indices[i];
            packed |= shift >= 0 ? (index << shift) : (index >> (-shift));
        }
        out[byte] = (unsigned char)(packed & 0xFFu);
    }
    if (tid == 0) {
        norms[row * heads + h] = norm;
    }
}

// The f32 values of a TurboQuant store's first `rows + step_offset` rows,
// as `[rows, heads * d]`: block (r, h) reads back head `h` of row `r`, from
// the exact head below `exact_rows` (`keep-turboquant-kv-head-exact`).
// Blocks past those rows return at once, so one launch over the store's
// capacity serves every replay.
extern "C" __global__ void tq_dequantize_kernel(
    const unsigned char* codes,
    const float* norms,
    const float* signs,
    const float* centroids,
    const float* offsets,
    float* out,
    unsigned long long heads,
    unsigned long long d,
    unsigned int bits,
    unsigned long long rows,
    const unsigned long long* step_offset,
    const float* exact,
    unsigned long long exact_rows
) {
    __shared__ float values[TQ_MAX_DIM];
    unsigned long long r = blockIdx.x;
    unsigned long long h = blockIdx.y;
    if (r >= rows + (step_offset ? *step_offset : 0ull)) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int dim = (unsigned int)d;
    if (r < exact_rows) {
        const float* row = exact + (r * heads + h) * d;
        float* out_row = out + (r * heads + h) * d;
        for (unsigned int i = tid; i < dim; i += blockDim.x) {
            out_row[i] = row[i];
        }
        return;
    }
    unsigned int code_bytes = dim * bits / 8u;
    const unsigned char* row_codes = codes + (r * heads + h) * code_bytes;
    float norm = norms[r * heads + h];
    for (unsigned int i = tid; i < dim; i += blockDim.x) {
        values[i] = centroids[tq_code(row_codes, bits, i)];
    }
    __syncthreads();
    tq_hadamard(values, dim);
    float scale = 1.0f / sqrtf((float)dim);
    float* out_row = out + (r * heads + h) * d;
    const float* offset = offsets + h * d;
    for (unsigned int i = tid; i < dim; i += blockDim.x) {
        out_row[i] = (norm == 0.0f ? 0.0f : values[i] * (signs[i] * scale) * norm) + offset[i];
    }
}

// `out[h] <- Pi^T out[h] + offsets[h / group_size]` for each of `heads`
// rows of `d` values: the decode attention's rotated value sums back to
// values, plus the value offsets of the query head's KV head (the weights
// sum to one). Block `h`.
extern "C" __global__ void tq_rotate_back_kernel(
    float* out,
    const float* signs,
    const float* offsets,
    unsigned long long d,
    unsigned long long group_size
) {
    __shared__ float values[TQ_MAX_DIM];
    unsigned int dim = (unsigned int)d;
    float* row = out + blockIdx.x * d;
    const float* offset = offsets + (blockIdx.x / group_size) * d;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        values[i] = row[i];
    }
    __syncthreads();
    tq_hadamard(values, dim);
    float scale = 1.0f / sqrtf((float)dim);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        row[i] = values[i] * (signs[i] * scale) + offset[i];
    }
}

// Split-key decode attention over TurboQuant K and V stores, one query row:
// `attention_split_kernel`'s blocks, chunks and partial layout, computed on
// the codes. The block rotates its query head (`q' = Pi q`), scores a key
// as `q . k_offsets + |k - k_offsets| * sum_i q'_i c_k[idx_i]`, and
// accumulates `p * |v - v_offsets| * c_v[idx_i]`: values in the rotated
// domain, which `attention_combine_kernel` merges and
// `tq_rotate_back_kernel` rotates back and adds the value offsets to.
extern "C" __global__ void tq_attention_split_kernel(
    const float* q,
    const unsigned char* k_codes,
    const float* k_norms,
    const float* k_centroids,
    const float* k_signs,
    const float* k_offsets,
    unsigned int k_bits,
    const unsigned char* v_codes,
    const float* v_norms,
    const float* v_centroids,
    unsigned int v_bits,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    int causal,
    long long window_size,
    unsigned long long query_position_offset,
    unsigned long long chunks,
    const unsigned long long* step_offset,
    float score_scale,
    unsigned long long value_dimension,
    const float* k_exact,
    const float* v_exact,
    unsigned long long exact_rows,
    const float* v_signs,
    const float* v_offsets
) {
    __shared__ float scores[ATTENTION_CHUNK_KEYS];
    __shared__ float reduce[ATTENTION_SPLIT_THREADS];
    __shared__ float q_shared[TQ_MAX_DIM];
    __shared__ float k_book[16];
    __shared__ float v_book[16];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long chunk = blockIdx.x;
    unsigned long long head = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long kv_head = head / group_size;
    unsigned int dim = (unsigned int)head_dimension;
    unsigned int v_dim = (unsigned int)value_dimension;
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long first = key_lower + chunk * ATTENTION_CHUNK_KEYS;
    unsigned long long last = first + ATTENTION_CHUNK_KEYS;
    if (last > key_upper) {
        last = key_upper;
    }
    float* out = partial + (head * chunks + chunk) * (value_dimension + 2);
    if (first >= last) {
        for (unsigned int d = tid; d < v_dim; d += ATTENTION_SPLIT_THREADS) {
            out[d] = 0.0f;
        }
        if (tid == 0) {
            out[value_dimension] = neg_inf();
            out[value_dimension + 1] = 0.0f;
        }
        return;
    }
    unsigned long long count = last - first;
    // The chunk's keys below `exact_rows` (a prefix) are read from the
    // exact head (`keep-turboquant-kv-head-exact`).
    unsigned long long exact_end = exact_rows < last ? exact_rows : last;
    unsigned long long exact_count = first < exact_end ? exact_end - first : 0ull;

    if (tid < (1u << k_bits)) {
        k_book[tid] = k_centroids[tid];
    }
    if (tid < (1u << v_bits)) {
        v_book[tid] = v_centroids[tid];
    }
    const float* q_row = q + head * head_dimension;
    // Every key's score has `q . k_offsets` of its KV head.
    const float* k_offset = k_offsets + kv_head * head_dimension;
    float offset_part = 0.0f;
    for (unsigned int d = tid; d < dim; d += ATTENTION_SPLIT_THREADS) {
        q_shared[d] = q_row[d] * k_signs[d];
        offset_part += q_row[d] * k_offset[d];
    }
    reduce[tid] = offset_part;
    __syncthreads();
    for (unsigned int stride = ATTENTION_SPLIT_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        __syncthreads();
    }
    float q_offset = reduce[0];
    __syncthreads();
    tq_hadamard(q_shared, dim);
    float rotate_scale = 1.0f / sqrtf((float)dim);
    for (unsigned int d = tid; d < dim; d += ATTENTION_SPLIT_THREADS) {
        q_shared[d] *= rotate_scale;
    }
    __syncthreads();

    unsigned int k_code_bytes = dim * k_bits / 8u;
    for (unsigned long long j = warp; j < count; j += ATTENTION_SPLIT_THREADS / 32) {
        unsigned long long cell = (first + j) * kv_head_count + kv_head;
        float dot = 0.0f;
        if (j < exact_count) {
            // An exact key against the query as it is.
            const float* k_row = k_exact + cell * head_dimension;
            for (unsigned int d = lane; d < dim; d += 32) {
                dot += q_row[d] * k_row[d];
            }
        } else {
            const unsigned char* k_row = k_codes + cell * k_code_bytes;
            for (unsigned int d = lane; d < dim; d += 32) {
                dot += q_shared[d] * k_book[tq_code(k_row, k_bits, d)];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        }
        if (lane == 0) {
            scores[j] = j < exact_count ? dot * scale : (q_offset + dot * k_norms[cell]) * scale;
        }
    }
    __syncthreads();

    float local_max = neg_inf();
    for (unsigned long long j = tid; j < count; j += ATTENTION_SPLIT_THREADS) {
        local_max = fmaxf(local_max, scores[j]);
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = ATTENTION_SPLIT_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    float max_value = reduce[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (unsigned long long j = tid; j < count; j += ATTENTION_SPLIT_THREADS) {
        float weight = expf(scores[j] - max_value);
        scores[j] = weight;
        local_sum += weight;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = ATTENTION_SPLIT_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        __syncthreads();
    }
    float sum = reduce[0];
    __syncthreads();
    // Each weight normalized and, for a key on codes, times its value's
    // norm, so the sum below is a weighted mean of rotated values; the
    // exact keys' weights are summed.
    float local_exact = 0.0f;
    for (unsigned long long j = tid; j < count; j += ATTENTION_SPLIT_THREADS) {
        float weight = scores[j] / sum;
        if (j < exact_count) {
            local_exact += weight;
            scores[j] = weight;
        } else {
            scores[j] = weight * v_norms[(first + j) * kv_head_count + kv_head];
        }
    }
    float exact_weight = 0.0f;
    if (exact_count > 0) {
        reduce[tid] = local_exact;
        __syncthreads();
        for (unsigned int stride = ATTENTION_SPLIT_THREADS / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                reduce[tid] += reduce[tid + stride];
            }
            __syncthreads();
        }
        exact_weight = reduce[0];
    }
    __syncthreads();

    unsigned int v_code_bytes = v_dim * v_bits / 8u;
    const float* v_offset = v_offsets + kv_head * value_dimension;
    for (unsigned int d = tid; d < v_dim; d += ATTENTION_SPLIT_THREADS) {
        float acc = 0.0f;
        for (unsigned long long j = exact_count; j < count; j++) {
            const unsigned char* v_row =
                v_codes + ((first + j) * kv_head_count + kv_head) * v_code_bytes;
            acc += scores[j] * v_book[tq_code(v_row, v_bits, d)];
        }
        out[d] = acc;
        if (exact_count > 0) {
            // The exact values' weighted sum, less the value offsets they
            // carry, rotated below into the codes' domain.
            float exact_acc = 0.0f;
            for (unsigned long long j = 0; j < exact_count; j++) {
                exact_acc += scores[j]
                    * v_exact[((first + j) * kv_head_count + kv_head) * value_dimension + d];
            }
            q_shared[d] = (exact_acc - exact_weight * v_offset[d]) * v_signs[d];
        }
    }
    if (exact_count > 0) {
        __syncthreads();
        tq_hadamard(q_shared, v_dim);
        float v_scale = 1.0f / sqrtf((float)v_dim);
        for (unsigned int d = tid; d < v_dim; d += ATTENTION_SPLIT_THREADS) {
            out[d] += q_shared[d] * v_scale;
        }
    }
    if (tid == 0) {
        out[value_dimension] = max_value;
        out[value_dimension + 1] = sum;
    }
}

// ---------------------------------------------------------------------------
// `cache-latent-attention-history`.

// `batched-matmul`: `out [rows, groups * n]`, group `g` of row `r` being
// `a[r, g*k..(g+1)*k]` times `b[g*k..(g+1)*k, :]` or, with `transpose_b`,
// times `b[g*n..(g+1)*n, :]` transposed. One thread per output value,
// summing in index order as `magnetar_provider_api::batched_matmul`.
extern "C" __global__ void batched_matmul_kernel(
    const float* a,
    const float* b,
    float* out,
    unsigned long long rows,
    unsigned long long groups,
    unsigned long long k,
    unsigned long long n,
    int transpose_b
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long width = groups * n;
    if (index >= rows * width) {
        return;
    }
    unsigned long long r = index / width;
    unsigned long long column = index % width;
    unsigned long long g = column / n;
    unsigned long long j = column % n;
    const float* input = a + r * groups * k + g * k;
    float sum = 0.0f;
    if (transpose_b) {
        const float* weight = b + (g * n + j) * k;
        for (unsigned long long i = 0; i < k; i++) {
            sum += input[i] * weight[i];
        }
    } else {
        const float* weight = b + g * k * n + j;
        for (unsigned long long i = 0; i < k; i++) {
            sum += input[i] * weight[i * n];
        }
    }
    out[index] = sum;
}

// `batched-matmul` with `transpose_b`, one warp per output value: its lanes
// read the input row and the weight row (group `g`'s row `j`, `k` values)
// together, so every load is coalesced. Blocks of `blockDim.x / 32` outputs.
extern "C" __global__ void batched_matmul_t_kernel(
    const float* a,
    const float* b,
    float* out,
    unsigned long long rows,
    unsigned long long groups,
    unsigned long long k,
    unsigned long long n
) {
    unsigned long long index =
        (unsigned long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    unsigned int lane = threadIdx.x & 31;
    unsigned long long width = groups * n;
    if (index >= rows * width) {
        return;
    }
    unsigned long long r = index / width;
    unsigned long long column = index % width;
    unsigned long long g = column / n;
    unsigned long long j = column % n;
    const float* input = a + r * groups * k + g * k;
    const float* weight = b + (g * n + j) * k;
    float sum = 0.0f;
    for (unsigned long long i = lane; i < k; i += 32) {
        sum += input[i] * weight[i];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) {
        out[index] = sum;
    }
}

// The values `attention` reads under `value_head_stride`: of `rows` rows of
// `heads` heads of `stride` values, each head's leading `width`, as
// `out [rows, heads * width]`. One thread per output value.
extern "C" __global__ void value_heads_kernel(
    const float* v,
    float* out,
    unsigned long long rows,
    unsigned long long heads,
    unsigned long long stride,
    unsigned long long width
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long row_width = heads * width;
    if (index >= rows * row_width) {
        return;
    }
    unsigned long long r = index / row_width;
    unsigned long long h = (index % row_width) / width;
    unsigned long long j = index % width;
    out[index] = v[r * heads * stride + h * stride + j];
}

// ---------------------------------------------------------------------------
// TurboQuant decode attention, grouped (`turboquant-kv-history` task 5.4).

#define TQ_MAX_GROUP 8

// `dot[g] += q[g][d + e] * centroid[e]` for e = 0..7 and every head g of
// the group, in that order, the queries read as float4s
// (`speed-up-decode-attention-on-codes`, decision 5). `q` is 16-byte
// aligned, `dim` and `d` multiples of 8.
__device__ __forceinline__ void tq_dot8(
    float* dot,
    const float* q,
    unsigned int group,
    unsigned int dim,
    unsigned int d,
    const float* centroid
) {
#pragma unroll
    for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
        if (g < group) {
            const float4* row = (const float4*)(q + g * dim + d);
            float4 a = row[0];
            float4 b = row[1];
            dot[g] = fmaf(a.x, centroid[0], dot[g]);
            dot[g] = fmaf(a.y, centroid[1], dot[g]);
            dot[g] = fmaf(a.z, centroid[2], dot[g]);
            dot[g] = fmaf(a.w, centroid[3], dot[g]);
            dot[g] = fmaf(b.x, centroid[4], dot[g]);
            dot[g] = fmaf(b.y, centroid[5], dot[g]);
            dot[g] = fmaf(b.z, centroid[6], dot[g]);
            dot[g] = fmaf(b.w, centroid[7], dot[g]);
        }
    }
}

// `acc[i] += weights[h0 + i] * value` for the `heads` (4 or 8) heads from
// `h0` on, the weights read as float4s; `weights` is a key's row of the
// group's weights, 16-byte aligned.
__device__ __forceinline__ void tq_weigh8(
    float* acc,
    const float* weights,
    unsigned int h0,
    unsigned int heads,
    float value
) {
#pragma unroll
    for (unsigned int i4 = 0; i4 < TQ_MAX_GROUP / 4; i4++) {
        if (i4 * 4 < heads) {
            float4 w = ((const float4*)weights)[h0 / 4 + i4];
            acc[4 * i4] = fmaf(w.x, value, acc[4 * i4]);
            acc[4 * i4 + 1] = fmaf(w.y, value, acc[4 * i4 + 1]);
            acc[4 * i4 + 2] = fmaf(w.z, value, acc[4 * i4 + 2]);
            acc[4 * i4 + 3] = fmaf(w.w, value, acc[4 * i4 + 3]);
        }
    }
}

// `tq_attention_split_kernel` with block (chunk, kv_head) serving the
// `head_count / kv_head_count` (at most TQ_MAX_GROUP) query heads of its KV
// head, so every key and value code is decoded once for them all:
// - the prologue rotates every query head and computes its `q . k_offsets`;
// - one thread per key scores it against every query head (4-bit codes
//   read eight at a time);
// - one warp per query head takes the chunk's softmax, each weight times
//   its value's norm;
// - one thread per value coordinate accumulates every query head.
// The partials are laid out as `tq_attention_split_kernel`'s, per query
// head, for `attention_combine_kernel` and `tq_rotate_back_kernel`.
extern "C" __global__ void tq_attention_split_grouped_kernel(
    const float* q,
    const unsigned char* k_codes,
    const float* k_norms,
    const float* k_centroids,
    const float* k_signs,
    const float* k_offsets,
    unsigned int k_bits,
    const unsigned char* v_codes,
    const float* v_norms,
    const float* v_centroids,
    unsigned int v_bits,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    int causal,
    long long window_size,
    unsigned long long query_position_offset,
    unsigned long long chunks,
    const unsigned long long* step_offset,
    float score_scale,
    unsigned long long value_dimension,
    const float* k_exact,
    const float* v_exact,
    unsigned long long exact_rows,
    const float* v_signs,
    const float* v_offsets
) {
    // Key-major weights, the group's heads contiguous: a thread loads four
    // heads' weights of a key at once (`speed-up-decode-attention-on-codes`,
    // decision 5).
    __shared__ __align__(16) float scores[ATTENTION_CHUNK_KEYS][TQ_MAX_GROUP];
    __shared__ __align__(16) float q_shared[TQ_MAX_GROUP * TQ_MAX_DIM];
    __shared__ float q_offsets[TQ_MAX_GROUP];
    __shared__ float row_max[TQ_MAX_GROUP];
    __shared__ float row_sum[TQ_MAX_GROUP];
    __shared__ float exact_sum[TQ_MAX_GROUP];
    __shared__ float k_book[16];
    __shared__ float v_book[16];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long chunk = blockIdx.x;
    unsigned long long kv_head = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned int warps = blockDim.x >> 5;
    unsigned int group = (unsigned int)(head_count / kv_head_count);
    unsigned int dim = (unsigned int)head_dimension;
    unsigned int v_dim = (unsigned int)value_dimension;
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long first = key_lower + chunk * ATTENTION_CHUNK_KEYS;
    unsigned long long last = first + ATTENTION_CHUNK_KEYS;
    if (last > key_upper) {
        last = key_upper;
    }
    unsigned long long head0 = kv_head * group;
    if (first >= last) {
        for (unsigned int g = 0; g < group; g++) {
            float* out = partial + ((head0 + g) * chunks + chunk) * (value_dimension + 2);
            for (unsigned int d = tid; d < v_dim; d += blockDim.x) {
                out[d] = 0.0f;
            }
            if (tid == 0) {
                out[value_dimension] = neg_inf();
                out[value_dimension + 1] = 0.0f;
            }
        }
        return;
    }
    unsigned int count = (unsigned int)(last - first);
    // The chunk's keys below `exact_rows` (a prefix) are read from the
    // exact head (`keep-turboquant-kv-head-exact`).
    unsigned long long exact_end = exact_rows < last ? exact_rows : last;
    unsigned int exact_count = first < exact_end ? (unsigned int)(exact_end - first) : 0u;

    if (tid < (1u << k_bits)) {
        k_book[tid] = k_centroids[tid];
    }
    if (tid < (1u << v_bits)) {
        v_book[tid] = v_centroids[tid];
    }
    // Every query head after the signs, and its `q . k_offsets`.
    const float* k_offset = k_offsets + kv_head * head_dimension;
    for (unsigned int i = tid; i < group * dim; i += blockDim.x) {
        unsigned int d = i % dim;
        q_shared[i] = q[(head0 + i / dim) * head_dimension + d] * k_signs[d];
    }
    for (unsigned int g = warp; g < group; g += warps) {
        const float* q_row = q + (head0 + g) * head_dimension;
        float part = 0.0f;
        for (unsigned int d = lane; d < dim; d += 32) {
            part += q_row[d] * k_offset[d];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            part += __shfl_xor_sync(0xffffffffu, part, offset);
        }
        if (lane == 0) {
            q_offsets[g] = part;
        }
    }
    __syncthreads();
    // The Walsh-Hadamard transform of every head at once (the butterflies
    // of `tq_hadamard`, stride 1 first), then the scale.
    for (unsigned int half = 1; half < dim; half <<= 1) {
        for (unsigned int t = tid; t < group * (dim / 2); t += blockDim.x) {
            unsigned int base = (t / (dim / 2)) * dim;
            unsigned int u = t % (dim / 2);
            unsigned int i = base + (u / half) * 2 * half + (u % half);
            float a = q_shared[i];
            float b = q_shared[i + half];
            q_shared[i] = a + b;
            q_shared[i + half] = a - b;
        }
        __syncthreads();
    }
    float rotate_scale = 1.0f / sqrtf((float)dim);
    for (unsigned int i = tid; i < group * dim; i += blockDim.x) {
        q_shared[i] *= rotate_scale;
    }
    __syncthreads();

    // Scores: one thread per key, every query head.
    unsigned int k_code_bytes = dim * k_bits / 8u;
    for (unsigned int j = tid; j < count; j += blockDim.x) {
        unsigned long long cell = (first + j) * kv_head_count + kv_head;
        const unsigned char* k_row = k_codes + cell * k_code_bytes;
        float dot[TQ_MAX_GROUP];
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            dot[g] = 0.0f;
        }
        if (j < exact_count) {
            // An exact key against every query head as it is.
            const float* exact_row = k_exact + cell * head_dimension;
            for (unsigned int d = 0; d < dim; d++) {
                float key = exact_row[d];
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    if (g < group) {
                        dot[g] += q[(head0 + g) * head_dimension + d] * key;
                    }
                }
            }
#pragma unroll
            for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                if (g < group) {
                    scores[j][g] = dot[g] * scale;
                }
            }
            continue;
        }
        if (k_bits == 4u) {
            const unsigned int* words = (const unsigned int*)k_row;
            for (unsigned int d = 0; d < dim; d += 8) {
                unsigned int word = words[d >> 3];
                float centroid[8];
#pragma unroll
                for (unsigned int e = 0; e < 8; e++) {
                    centroid[e] = k_book[(word >> (4u * e)) & 15u];
                }
                tq_dot8(dot, q_shared, group, dim, d, centroid);
            }
        } else if (k_bits == 3u) {
            // Eight 3-bit codes in every three bytes, little-endian.
            for (unsigned int d = 0; d < dim; d += 8) {
                const unsigned char* bytes = k_row + (d >> 3) * 3u;
                unsigned int word = (unsigned int)bytes[0] | ((unsigned int)bytes[1] << 8)
                    | ((unsigned int)bytes[2] << 16);
                float centroid[8];
#pragma unroll
                for (unsigned int e = 0; e < 8; e++) {
                    centroid[e] = k_book[(word >> (3u * e)) & 7u];
                }
                tq_dot8(dot, q_shared, group, dim, d, centroid);
            }
        } else {
            for (unsigned int d = 0; d < dim; d++) {
                float centroid = k_book[tq_code(k_row, k_bits, d)];
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    if (g < group) {
                        dot[g] += q_shared[g * dim + d] * centroid;
                    }
                }
            }
        }
        float norm = k_norms[cell];
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            if (g < group) {
                scores[j][g] = (q_offsets[g] + dot[g] * norm) * scale;
            }
        }
    }
    __syncthreads();

    // Softmax: one warp per query head; each weight normalized and times
    // its value's norm, so the sums below are weighted means of rotated
    // values.
    for (unsigned int g = warp; g < group; g += warps) {
        float local_max = neg_inf();
        for (unsigned int j = lane; j < count; j += 32) {
            local_max = fmaxf(local_max, scores[j][g]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
        }
        float local_sum = 0.0f;
        for (unsigned int j = lane; j < count; j += 32) {
            float weight = expf(scores[j][g] - local_max);
            scores[j][g] = weight;
            local_sum += weight;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
        }
        float exact_part = 0.0f;
        for (unsigned int j = lane; j < count; j += 32) {
            float weight = scores[j][g] / local_sum;
            if (j < exact_count) {
                exact_part += weight;
                scores[j][g] = weight;
            } else {
                scores[j][g] = weight * v_norms[(first + j) * kv_head_count + kv_head];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            exact_part += __shfl_xor_sync(0xffffffffu, exact_part, offset);
        }
        if (lane == 0) {
            row_max[g] = local_max;
            row_sum[g] = local_sum;
            exact_sum[g] = exact_part;
        }
    }
    __syncthreads();

    // Values: thread (d, h) sums coordinate d of `value_heads` query heads
    // from h * value_heads on (four for heads up to 64 wide, so every
    // thread works; all eight otherwise), each code's centroid feeding
    // every head and each float4 of weights four heads. Summed in key
    // order, as one thread per coordinate did.
    unsigned int v_code_bytes = v_dim * v_bits / 8u;
    unsigned int value_heads = v_dim * 2u <= blockDim.x ? 4u : TQ_MAX_GROUP;
    unsigned int head_slices = TQ_MAX_GROUP / value_heads;
    for (unsigned int e = tid; e < v_dim * head_slices; e += blockDim.x) {
        unsigned int d = e % v_dim;
        unsigned int h0 = (e / v_dim) * value_heads;
        if (h0 >= group) {
            continue;
        }
        // The group's heads from h0 on, in whole float4s.
        unsigned int remaining = (group - h0 + 3u) & ~3u;
        unsigned int heads = remaining < value_heads ? remaining : value_heads;
        float acc[TQ_MAX_GROUP];
#pragma unroll
        for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
            acc[i] = 0.0f;
        }
        for (unsigned int j = exact_count; j < count; j++) {
            const unsigned char* v_row =
                v_codes + ((first + j) * kv_head_count + kv_head) * v_code_bytes;
            unsigned int code = v_bits == 4u
                ? (v_row[d >> 1] >> ((d & 1u) << 2)) & 15u
                : tq_code(v_row, v_bits, d);
            tq_weigh8(acc, scores[j], h0, heads, v_book[code]);
        }
#pragma unroll
        for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
            unsigned int g = h0 + i;
            if (i < value_heads && g < group) {
                partial[((head0 + g) * chunks + chunk) * (value_dimension + 2) + d] = acc[i];
            }
        }
        if (exact_count > 0) {
            // The exact values' weighted sums, less the value offsets they
            // carry, rotated below into the codes' domain.
#pragma unroll
            for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                acc[i] = 0.0f;
            }
            for (unsigned int j = 0; j < exact_count; j++) {
                float value =
                    v_exact[((first + j) * kv_head_count + kv_head) * value_dimension + d];
                tq_weigh8(acc, scores[j], h0, heads, value);
            }
            float offset = v_offsets[kv_head * value_dimension + d];
            // Constant indices into `acc`: indexed at run time, the array
            // would leave the registers for local memory, in every loop.
#pragma unroll
            for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                unsigned int g = h0 + i;
                if (i < value_heads && g < group) {
                    q_shared[g * v_dim + d] = (acc[i] - exact_sum[g] * offset) * v_signs[d];
                }
            }
        }
    }
    if (exact_count > 0) {
        __syncthreads();
        // The Walsh-Hadamard transform of every head's exact sum at once,
        // as the queries' above, then the scale, added to the partials.
        for (unsigned int half = 1; half < v_dim; half <<= 1) {
            for (unsigned int t = tid; t < group * (v_dim / 2); t += blockDim.x) {
                unsigned int base = (t / (v_dim / 2)) * v_dim;
                unsigned int u = t % (v_dim / 2);
                unsigned int i = base + (u / half) * 2 * half + (u % half);
                float a = q_shared[i];
                float b = q_shared[i + half];
                q_shared[i] = a + b;
                q_shared[i + half] = a - b;
            }
            __syncthreads();
        }
        float v_scale = 1.0f / sqrtf((float)v_dim);
        for (unsigned int d = tid; d < v_dim; d += blockDim.x) {
            for (unsigned int g = 0; g < group; g++) {
                partial[((head0 + g) * chunks + chunk) * (value_dimension + 2) + d] +=
                    q_shared[g * v_dim + d] * v_scale;
            }
        }
    }
    if (tid < group) {
        float* out = partial + ((head0 + tid) * chunks + chunk) * (value_dimension + 2);
        out[value_dimension] = row_max[tid];
        out[value_dimension + 1] = row_sum[tid];
    }
}

// ---------------------------------------------------------------------------
// TurboQuant decode attention, staged and split
// (`speed-up-decode-attention-on-codes`).

// `tq_attention_split_grouped_kernel`'s attention for 64- to 128-wide (at
// most) heads, scheduled differently. Block (split, kv_head) serves the
// group's query heads over its share of the admitted keys' chunks of
// ATTENTION_CHUNK_KEYS: `splits` blocks per KV head share the `n` chunks
// computed here from the key count, so a captured step's replays spread
// their longer histories over the same blocks. The block
// - rotates its query heads once (dynamic shared memory sized to the
//   group);
// - per chunk, stages the chunk's K and V codes and norms in shared memory
//   with coalesced loads (rows padded by a word, so a thread per key reads
//   distinct banks), scores the keys one thread per key, and takes an
//   online softmax per query head (running maximum and sum; the
//   accumulators rescaled when the maximum grows);
// - sums the values with every thread: thread `t` owns value coordinate
//   `t % v_dim` of the query heads `t / v_dim + i * (blockDim.x / v_dim)`;
// - keeps an exact head's (`keep-turboquant-kv-head-exact`) keys scored
//   against the query as it is and their values summed unrotated, rotated
//   once at the end into the codes' domain;
// - writes one partial per query head in `attention_split_kernel`'s layout
//   (`splits` partials per head), for `attention_combine_kernel` and
//   `tq_rotate_back_kernel`.
// Dynamic shared memory: `group * head_dimension + group * value_dimension
// + 2 * ATTENTION_CHUNK_KEYS` floats, then ATTENTION_CHUNK_KEYS rows of K
// codes and of V codes, each `code bytes` rounded up to a word plus a word.
extern "C" __global__ void tq_attention_split_staged_kernel(
    const float* q,
    const unsigned char* k_codes,
    const float* k_norms,
    const float* k_centroids,
    const float* k_signs,
    const float* k_offsets,
    unsigned int k_bits,
    const unsigned char* v_codes,
    const float* v_norms,
    const float* v_centroids,
    unsigned int v_bits,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    int causal,
    long long window_size,
    unsigned long long query_position_offset,
    unsigned long long splits,
    const unsigned long long* step_offset,
    float score_scale,
    unsigned long long value_dimension,
    const float* k_exact,
    const float* v_exact,
    unsigned long long exact_rows,
    const float* v_signs,
    const float* v_offsets
) {
    extern __shared__ float tq_staged[];
    __shared__ float scores[TQ_MAX_GROUP][ATTENTION_CHUNK_KEYS];
    __shared__ float q_offsets[TQ_MAX_GROUP];
    __shared__ float run_max[TQ_MAX_GROUP];
    __shared__ float run_sum[TQ_MAX_GROUP];
    __shared__ float exact_weight[TQ_MAX_GROUP];
    __shared__ float chunk_scale[TQ_MAX_GROUP];
    __shared__ float k_book[16];
    __shared__ float v_book[16];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long split = blockIdx.x;
    unsigned long long kv_head = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned int warps = blockDim.x >> 5;
    unsigned int group = (unsigned int)(head_count / kv_head_count);
    unsigned int dim = (unsigned int)head_dimension;
    unsigned int v_dim = (unsigned int)value_dimension;
    unsigned long long head0 = kv_head * group;
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long chunk_count =
        (key_upper - key_lower + ATTENTION_CHUNK_KEYS - 1) / ATTENTION_CHUNK_KEYS;
    unsigned long long per_split = (chunk_count + splits - 1) / splits;
    unsigned long long chunk_begin = split * per_split;
    unsigned long long chunk_end = chunk_begin + per_split;
    if (chunk_end > chunk_count) {
        chunk_end = chunk_count;
    }
    if (chunk_begin >= chunk_end) {
        for (unsigned int g = 0; g < group; g++) {
            float* out = partial + ((head0 + g) * splits + split) * (value_dimension + 2);
            for (unsigned int d = tid; d < v_dim; d += blockDim.x) {
                out[d] = 0.0f;
            }
            if (tid == 0) {
                out[value_dimension] = neg_inf();
                out[value_dimension + 1] = 0.0f;
            }
        }
        return;
    }

    unsigned int k_code_bytes = dim * k_bits / 8u;
    unsigned int v_code_bytes = v_dim * v_bits / 8u;
    unsigned int k_row = ((k_code_bytes + 3u) & ~3u) + 4u;
    unsigned int v_row = ((v_code_bytes + 3u) & ~3u) + 4u;
    float* q_rot = tq_staged;
    float* exact_rotated = q_rot + group * dim;
    float* k_norm_s = exact_rotated + group * v_dim;
    float* v_norm_s = k_norm_s + ATTENTION_CHUNK_KEYS;
    unsigned char* k_stage = (unsigned char*)(v_norm_s + ATTENTION_CHUNK_KEYS);
    unsigned char* v_stage = k_stage + ATTENTION_CHUNK_KEYS * k_row;

    // The value coordinate and query heads this thread owns.
    unsigned int slices = v_dim < blockDim.x ? blockDim.x / v_dim : 1u;
    unsigned int own_d = tid % v_dim;
    unsigned int slice = tid / v_dim;
    bool owns = tid < slices * v_dim;

    if (tid < (1u << k_bits)) {
        k_book[tid] = k_centroids[tid];
    }
    if (tid < (1u << v_bits)) {
        v_book[tid] = v_centroids[tid];
    }
    // Every query head after the signs, and its `q . k_offsets`.
    const float* k_offset = k_offsets + kv_head * head_dimension;
    for (unsigned int i = tid; i < group * dim; i += blockDim.x) {
        unsigned int d = i % dim;
        q_rot[i] = q[(head0 + i / dim) * head_dimension + d] * k_signs[d];
    }
    for (unsigned int g = warp; g < group; g += warps) {
        const float* q_row = q + (head0 + g) * head_dimension;
        float part = 0.0f;
        for (unsigned int d = lane; d < dim; d += 32) {
            part += q_row[d] * k_offset[d];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            part += __shfl_xor_sync(0xffffffffu, part, offset);
        }
        if (lane == 0) {
            q_offsets[g] = part;
            run_max[g] = neg_inf();
            run_sum[g] = 0.0f;
            exact_weight[g] = 0.0f;
        }
    }
    __syncthreads();
    for (unsigned int half = 1; half < dim; half <<= 1) {
        for (unsigned int t = tid; t < group * (dim / 2); t += blockDim.x) {
            unsigned int base = (t / (dim / 2)) * dim;
            unsigned int u = t % (dim / 2);
            unsigned int i = base + (u / half) * 2 * half + (u % half);
            float a = q_rot[i];
            float b = q_rot[i + half];
            q_rot[i] = a + b;
            q_rot[i + half] = a - b;
        }
        __syncthreads();
    }
    float rotate_scale = 1.0f / sqrtf((float)dim);
    for (unsigned int i = tid; i < group * dim; i += blockDim.x) {
        q_rot[i] *= rotate_scale;
    }
    __syncthreads();

    // The running sums of the owned coordinate: of rotated values (codes)
    // and of unrotated ones (the exact head), relative to `run_max`.
    float acc[TQ_MAX_GROUP];
    float acc_exact[TQ_MAX_GROUP];
#pragma unroll
    for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
        acc[i] = 0.0f;
        acc_exact[i] = 0.0f;
    }
    bool any_exact = false;
    bool word_rows = (k_code_bytes & 3u) == 0 && (v_code_bytes & 3u) == 0;

    for (unsigned long long c = chunk_begin; c < chunk_end; c++) {
        unsigned long long first = key_lower + c * ATTENTION_CHUNK_KEYS;
        unsigned long long last = first + ATTENTION_CHUNK_KEYS;
        if (last > key_upper) {
            last = key_upper;
        }
        unsigned int count = (unsigned int)(last - first);
        unsigned long long exact_end = exact_rows < last ? exact_rows : last;
        unsigned int exact_count = first < exact_end ? (unsigned int)(exact_end - first) : 0u;
        any_exact = any_exact || exact_count > 0;

        // Stage the coded keys' codes and norms, consecutive threads
        // reading consecutive words (or bytes) of a row.
        unsigned int coded = count - exact_count;
        if (word_rows) {
            unsigned int k_words = k_code_bytes / 4u;
            unsigned int v_words = v_code_bytes / 4u;
            const unsigned int* k_src = (const unsigned int*)k_codes;
            const unsigned int* v_src = (const unsigned int*)v_codes;
            for (unsigned int e = tid; e < coded * k_words; e += blockDim.x) {
                unsigned int j = exact_count + e / k_words;
                unsigned long long cell = (first + j) * kv_head_count + kv_head;
                ((unsigned int*)(k_stage + j * k_row))[e % k_words] =
                    k_src[cell * k_words + e % k_words];
            }
            for (unsigned int e = tid; e < coded * v_words; e += blockDim.x) {
                unsigned int j = exact_count + e / v_words;
                unsigned long long cell = (first + j) * kv_head_count + kv_head;
                ((unsigned int*)(v_stage + j * v_row))[e % v_words] =
                    v_src[cell * v_words + e % v_words];
            }
        } else {
            for (unsigned int e = tid; e < coded * k_code_bytes; e += blockDim.x) {
                unsigned int j = exact_count + e / k_code_bytes;
                unsigned long long cell = (first + j) * kv_head_count + kv_head;
                k_stage[j * k_row + e % k_code_bytes] =
                    k_codes[cell * k_code_bytes + e % k_code_bytes];
            }
            for (unsigned int e = tid; e < coded * v_code_bytes; e += blockDim.x) {
                unsigned int j = exact_count + e / v_code_bytes;
                unsigned long long cell = (first + j) * kv_head_count + kv_head;
                v_stage[j * v_row + e % v_code_bytes] =
                    v_codes[cell * v_code_bytes + e % v_code_bytes];
            }
        }
        for (unsigned int j = exact_count + tid; j < count; j += blockDim.x) {
            unsigned long long cell = (first + j) * kv_head_count + kv_head;
            k_norm_s[j] = k_norms[cell];
            v_norm_s[j] = v_norms[cell];
        }
        __syncthreads();

        // Scores: one thread per key, every query head.
        for (unsigned int j = tid; j < count; j += blockDim.x) {
            float dot[TQ_MAX_GROUP];
#pragma unroll
            for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                dot[g] = 0.0f;
            }
            if (j < exact_count) {
                // An exact key against every query head as it is.
                const float* exact_row =
                    k_exact + ((first + j) * kv_head_count + kv_head) * head_dimension;
                for (unsigned int d = 0; d < dim; d++) {
                    float key = exact_row[d];
#pragma unroll
                    for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                        if (g < group) {
                            dot[g] += q[(head0 + g) * head_dimension + d] * key;
                        }
                    }
                }
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    if (g < group) {
                        scores[g][j] = dot[g] * scale;
                    }
                }
                continue;
            }
            const unsigned char* k_row_codes = k_stage + j * k_row;
            if (k_bits == 4u && word_rows) {
                const unsigned int* words = (const unsigned int*)k_row_codes;
                for (unsigned int d = 0; d < dim; d += 8) {
                    unsigned int word = words[d >> 3];
#pragma unroll
                    for (unsigned int e = 0; e < 8; e++) {
                        float centroid = k_book[(word >> (4u * e)) & 15u];
#pragma unroll
                        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                            if (g < group) {
                                dot[g] += q_rot[g * dim + d + e] * centroid;
                            }
                        }
                    }
                }
            } else if (k_bits == 3u && (dim & 7u) == 0) {
                // Eight 3-bit codes in every three bytes, little-endian.
                for (unsigned int d = 0; d < dim; d += 8) {
                    const unsigned char* bytes = k_row_codes + (d >> 3) * 3u;
                    unsigned int word = (unsigned int)bytes[0] | ((unsigned int)bytes[1] << 8)
                        | ((unsigned int)bytes[2] << 16);
#pragma unroll
                    for (unsigned int e = 0; e < 8; e++) {
                        float centroid = k_book[(word >> (3u * e)) & 7u];
#pragma unroll
                        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                            if (g < group) {
                                dot[g] += q_rot[g * dim + d + e] * centroid;
                            }
                        }
                    }
                }
            } else {
                for (unsigned int d = 0; d < dim; d++) {
                    float centroid = k_book[tq_code(k_row_codes, k_bits, d)];
#pragma unroll
                    for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                        if (g < group) {
                            dot[g] += q_rot[g * dim + d] * centroid;
                        }
                    }
                }
            }
            float norm = k_norm_s[j];
#pragma unroll
            for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                if (g < group) {
                    scores[g][j] = (q_offsets[g] + dot[g] * norm) * scale;
                }
            }
        }
        __syncthreads();

        // Online softmax: a warp per query head. The chunk's weights are
        // taken against the new running maximum; the running sums and the
        // owned accumulators are rescaled by `chunk_scale`. A key on codes
        // weighs with its value's norm.
        for (unsigned int g = warp; g < group; g += warps) {
            float chunk_max = neg_inf();
            for (unsigned int j = lane; j < count; j += 32) {
                chunk_max = fmaxf(chunk_max, scores[g][j]);
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                chunk_max = fmaxf(chunk_max, __shfl_xor_sync(0xffffffffu, chunk_max, offset));
            }
            float old_max = run_max[g];
            float new_max = fmaxf(old_max, chunk_max);
            float rescale = old_max == neg_inf() ? 0.0f : expf(old_max - new_max);
            float sum = 0.0f;
            float exact_part = 0.0f;
            for (unsigned int j = lane; j < count; j += 32) {
                float weight = expf(scores[g][j] - new_max);
                sum += weight;
                if (j < exact_count) {
                    exact_part += weight;
                    scores[g][j] = weight;
                } else {
                    scores[g][j] = weight * v_norm_s[j];
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
                exact_part += __shfl_xor_sync(0xffffffffu, exact_part, offset);
            }
            if (lane == 0) {
                run_max[g] = new_max;
                run_sum[g] = run_sum[g] * rescale + sum;
                exact_weight[g] = exact_weight[g] * rescale + exact_part;
                chunk_scale[g] = rescale;
            }
        }
        __syncthreads();

        // Values: every thread its coordinate of its query heads.
        if (owns) {
#pragma unroll
            for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                unsigned int g = slice + i * slices;
                if (g < group) {
                    acc[i] *= chunk_scale[g];
                    acc_exact[i] *= chunk_scale[g];
                }
            }
            for (unsigned int j = exact_count; j < count; j++) {
                const unsigned char* row = v_stage + j * v_row;
                unsigned int code = v_bits == 4u
                    ? (row[own_d >> 1] >> ((own_d & 1u) << 2)) & 15u
                    : tq_code(row, v_bits, own_d);
                float centroid = v_book[code];
#pragma unroll
                for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                    unsigned int g = slice + i * slices;
                    if (g < group) {
                        acc[i] += scores[g][j] * centroid;
                    }
                }
            }
            for (unsigned int j = 0; j < exact_count; j++) {
                float value =
                    v_exact[((first + j) * kv_head_count + kv_head) * value_dimension + own_d];
#pragma unroll
                for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                    unsigned int g = slice + i * slices;
                    if (g < group) {
                        acc_exact[i] += scores[g][j] * value;
                    }
                }
            }
        }
        // The next chunk restages the codes and rewrites the scores.
        __syncthreads();
    }

    if (any_exact) {
        // The exact sums, less the value offsets they carry, rotated into
        // the codes' domain, every query head at once.
        if (owns) {
            float offset = v_offsets[kv_head * value_dimension + own_d];
            float sign = v_signs[own_d];
#pragma unroll
            for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                unsigned int g = slice + i * slices;
                if (g < group) {
                    exact_rotated[g * v_dim + own_d] =
                        (acc_exact[i] - exact_weight[g] * offset) * sign;
                }
            }
        }
        __syncthreads();
        for (unsigned int half = 1; half < v_dim; half <<= 1) {
            for (unsigned int t = tid; t < group * (v_dim / 2); t += blockDim.x) {
                unsigned int base = (t / (v_dim / 2)) * v_dim;
                unsigned int u = t % (v_dim / 2);
                unsigned int i = base + (u / half) * 2 * half + (u % half);
                float a = exact_rotated[i];
                float b = exact_rotated[i + half];
                exact_rotated[i] = a + b;
                exact_rotated[i + half] = a - b;
            }
            __syncthreads();
        }
        if (owns) {
            float v_scale = 1.0f / sqrtf((float)v_dim);
#pragma unroll
            for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
                unsigned int g = slice + i * slices;
                if (g < group) {
                    acc[i] += exact_rotated[g * v_dim + own_d] * v_scale;
                }
            }
        }
    }

    // The block's partials: weighted means and their statistics.
    if (owns) {
#pragma unroll
        for (unsigned int i = 0; i < TQ_MAX_GROUP; i++) {
            unsigned int g = slice + i * slices;
            if (g < group) {
                partial[((head0 + g) * splits + split) * (value_dimension + 2) + own_d] =
                    acc[i] / run_sum[g];
            }
        }
    }
    if (tid < group) {
        float* out = partial + ((head0 + tid) * splits + split) * (value_dimension + 2);
        out[value_dimension] = run_max[tid];
        out[value_dimension + 1] = run_sum[tid];
    }
}

// ---------------------------------------------------------------------------
// TurboQuant decode attention over a latent history
// (`cache-latent-attention-history`, `speed-up-decode-attention-on-codes`).

// One query row against a latent TurboQuant store read as both K and V: a
// row of `k_groups` groups of `d` values (each group quantized on its own:
// codes, a norm, the store's offsets, the signs of `d`), each query head
// `k_groups * d` wide, the values each row's leading `v_groups` groups.
// Block (chunk, head block) serves up to TQ_MAX_GROUP query heads over a
// chunk of ATTENTION_CHUNK_KEYS keys, so every code is decoded once for
// them all:
// - the prologue rotates every group of every query head (`q' = Pi q`, a
//   transform per group) and computes each head's `q . offsets`;
// - one thread per key scores it against every query head, a group at a
//   time (`q . k = q . offsets + sum_g |k_g - o_g| q'_g . c_g`);
// - one warp per query head takes the chunk's softmax;
// - thread (d, h) sums value coordinate d of `value_heads` heads, each
//   value `|v_g - o_g| c_g[d]` in its group's rotated domain;
// - an exact head's (`keep-turboquant-kv-head-exact`) keys are scored as
//   they are and their values summed unrotated, less the offsets, then
//   rotated group by group into the codes' domain.
// The partials are laid out as `attention_split_kernel`'s
// (`v_groups * d + 2` floats per head and chunk), for
// `attention_combine_kernel` and `tq_latent_rotate_back_kernel`.
extern "C" __global__ void tq_latent_attention_split_kernel(
    const float* q,
    const unsigned char* codes,
    const float* norms,
    const float* centroids,
    const float* signs,
    const float* offsets,
    unsigned int bits,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long k_groups,
    unsigned long long v_groups,
    unsigned long long d,
    int causal,
    long long window_size,
    unsigned long long query_position_offset,
    unsigned long long chunks,
    const unsigned long long* step_offset,
    float score_scale,
    const float* exact,
    unsigned long long exact_rows
) {
    extern __shared__ __align__(16) float latent_shared[];
    __shared__ __align__(16) float scores[ATTENTION_CHUNK_KEYS][TQ_MAX_GROUP];
    __shared__ float q_offsets[TQ_MAX_GROUP];
    __shared__ float row_max[TQ_MAX_GROUP];
    __shared__ float row_sum[TQ_MAX_GROUP];
    __shared__ float exact_sum[TQ_MAX_GROUP];
    __shared__ float book[16];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long chunk = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned int warps = blockDim.x >> 5;
    unsigned int dim = (unsigned int)d;
    unsigned int k_width = (unsigned int)(k_groups * d);
    unsigned int v_width = (unsigned int)(v_groups * d);
    unsigned long long head0 = (unsigned long long)blockIdx.y * TQ_MAX_GROUP;
    unsigned int group = (unsigned int)(head_count - head0 < TQ_MAX_GROUP
        ? head_count - head0 : TQ_MAX_GROUP);
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)k_width);
    // The rotated queries, `group` rows of `k_width`; later the exact
    // values' sums, `group` rows of `v_width`.
    float* q_rot = latent_shared;

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long first = key_lower + chunk * ATTENTION_CHUNK_KEYS;
    unsigned long long last = first + ATTENTION_CHUNK_KEYS;
    if (last > key_upper) {
        last = key_upper;
    }
    if (first >= last) {
        for (unsigned int g = 0; g < group; g++) {
            float* out = partial + ((head0 + g) * chunks + chunk) * (v_width + 2);
            for (unsigned int i = tid; i < v_width; i += blockDim.x) {
                out[i] = 0.0f;
            }
            if (tid == 0) {
                out[v_width] = neg_inf();
                out[v_width + 1] = 0.0f;
            }
        }
        return;
    }
    unsigned int count = (unsigned int)(last - first);
    unsigned long long exact_end = exact_rows < last ? exact_rows : last;
    unsigned int exact_count = first < exact_end ? (unsigned int)(exact_end - first) : 0u;

    if (tid < (1u << bits)) {
        book[tid] = centroids[tid];
    }
    // Every query head after the signs (group by group), and its
    // `q . offsets`.
    for (unsigned int i = tid; i < group * k_width; i += blockDim.x) {
        q_rot[i] = q[(head0 + i / k_width) * k_width + i % k_width] * signs[i % dim];
    }
    for (unsigned int g = warp; g < group; g += warps) {
        const float* q_row = q + (head0 + g) * k_width;
        float part = 0.0f;
        for (unsigned int i = lane; i < k_width; i += 32) {
            part += q_row[i] * offsets[i];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            part += __shfl_xor_sync(0xffffffffu, part, offset);
        }
        if (lane == 0) {
            q_offsets[g] = part;
        }
    }
    __syncthreads();
    // The Walsh-Hadamard transform of every group of every head at once.
    unsigned int transforms = group * (unsigned int)k_groups;
    for (unsigned int half = 1; half < dim; half <<= 1) {
        for (unsigned int t = tid; t < transforms * (dim / 2); t += blockDim.x) {
            unsigned int base = (t / (dim / 2)) * dim;
            unsigned int u = t % (dim / 2);
            unsigned int i = base + (u / half) * 2 * half + (u % half);
            float a = q_rot[i];
            float b = q_rot[i + half];
            q_rot[i] = a + b;
            q_rot[i + half] = a - b;
        }
        __syncthreads();
    }
    float rotate_scale = 1.0f / sqrtf((float)dim);
    for (unsigned int i = tid; i < group * k_width; i += blockDim.x) {
        q_rot[i] *= rotate_scale;
    }
    __syncthreads();

    // Scores: four threads per key (LATENT_THREADS = 4 *
    // ATTENTION_CHUNK_KEYS), thread `part` of a key taking the eight-value
    // blocks part, part + 4, ... of every group (an exact key: its float4s
    // part, part + 4, ...) against every query head, so the four read
    // rotated queries in different shared-memory banks; the four sums are
    // added by a fixed butterfly.
    unsigned int code_bytes = dim * bits / 8u;
    {
        unsigned int j = tid >> 2;
        unsigned int part = tid & 3u;
        unsigned long long row = first + j;
        float dot[TQ_MAX_GROUP];
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            dot[g] = 0.0f;
        }
        if (j < exact_count) {
            // An exact key against every query head as it is, from float4s
            // of its row and of the queries (every thread reads the same
            // query values, which the cache serves).
            const float4* exact_row = (const float4*)(exact + row * k_width);
            for (unsigned int c = part; c < k_width / 4; c += 4) {
                float4 key = exact_row[c];
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    if (g < group) {
                        float4 query = ((const float4*)(q + (head0 + g) * k_width))[c];
                        dot[g] = fmaf(query.x, key.x, dot[g]);
                        dot[g] = fmaf(query.y, key.y, dot[g]);
                        dot[g] = fmaf(query.z, key.z, dot[g]);
                        dot[g] = fmaf(query.w, key.w, dot[g]);
                    }
                }
            }
        } else if (j < count) {
            for (unsigned int kg = 0; kg < (unsigned int)k_groups; kg++) {
                unsigned long long cell = row * k_groups + kg;
                const unsigned char* row_codes = codes + cell * code_bytes;
                float code_part[TQ_MAX_GROUP];
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    code_part[g] = 0.0f;
                }
                for (unsigned int e8 = 8u * part; e8 < dim; e8 += 32u) {
                    float centroid[8];
                    if (bits == 4u) {
                        unsigned int word = ((const unsigned int*)row_codes)[e8 >> 3];
#pragma unroll
                        for (unsigned int e = 0; e < 8; e++) {
                            centroid[e] = book[(word >> (4u * e)) & 15u];
                        }
                    } else {
#pragma unroll
                        for (unsigned int e = 0; e < 8; e++) {
                            centroid[e] = book[tq_code(row_codes, bits, e8 + e)];
                        }
                    }
                    tq_dot8(code_part, q_rot, group, k_width, kg * dim + e8, centroid);
                }
                float norm = norms[cell];
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    dot[g] = fmaf(norm, code_part[g], dot[g]);
                }
            }
        }
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], 1);
            dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], 2);
        }
        if (j < count && part == 0) {
            // An exact key's score has no offsets term.
            bool exact_key = j < exact_count;
#pragma unroll
            for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                if (g < group) {
                    scores[j][g] = exact_key ? dot[g] * scale : (q_offsets[g] + dot[g]) * scale;
                }
            }
        }
    }
    __syncthreads();

    // Softmax: one warp per query head, the weights normalized; the exact
    // keys' weights summed.
    for (unsigned int g = warp; g < group; g += warps) {
        float local_max = neg_inf();
        for (unsigned int j = lane; j < count; j += 32) {
            local_max = fmaxf(local_max, scores[j][g]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
        }
        float local_sum = 0.0f;
        for (unsigned int j = lane; j < count; j += 32) {
            float weight = expf(scores[j][g] - local_max);
            scores[j][g] = weight;
            local_sum += weight;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
        }
        float exact_part = 0.0f;
        for (unsigned int j = lane; j < count; j += 32) {
            float weight = scores[j][g] / local_sum;
            scores[j][g] = weight;
            if (j < exact_count) {
                exact_part += weight;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            exact_part += __shfl_xor_sync(0xffffffffu, exact_part, offset);
        }
        if (lane == 0) {
            row_max[g] = local_max;
            row_sum[g] = local_sum;
            exact_sum[g] = exact_part;
        }
    }
    __syncthreads();

    // Values: thread (i, h) sums coordinate i of the heads from h *
    // value_heads on, each code's value (its group's norm times the
    // centroid) feeding every head and each float4 of weights four heads.
    unsigned int value_heads = v_width * 2u <= blockDim.x ? 4u : TQ_MAX_GROUP;
    unsigned int head_slices = TQ_MAX_GROUP / value_heads;
    float* exact_rotated = q_rot;
    for (unsigned int e = tid; e < v_width * head_slices; e += blockDim.x) {
        unsigned int i = e % v_width;
        unsigned int h0 = (e / v_width) * value_heads;
        if (h0 >= group) {
            continue;
        }
        unsigned int remaining = (group - h0 + 3u) & ~3u;
        unsigned int heads = remaining < value_heads ? remaining : value_heads;
        unsigned int vg = i / dim;
        unsigned int di = i % dim;
        float acc[TQ_MAX_GROUP];
#pragma unroll
        for (unsigned int a = 0; a < TQ_MAX_GROUP; a++) {
            acc[a] = 0.0f;
        }
#pragma unroll 4
        for (unsigned int j = exact_count; j < count; j++) {
            unsigned long long cell = (first + j) * k_groups + vg;
            const unsigned char* row_codes = codes + cell * code_bytes;
            unsigned int code = bits == 4u
                ? (row_codes[di >> 1] >> ((di & 1u) << 2)) & 15u
                : tq_code(row_codes, bits, di);
            tq_weigh8(acc, scores[j], h0, heads, norms[cell] * book[code]);
        }
#pragma unroll
        for (unsigned int a = 0; a < TQ_MAX_GROUP; a++) {
            unsigned int g = h0 + a;
            if (a < value_heads && g < group) {
                partial[((head0 + g) * chunks + chunk) * (v_width + 2) + i] = acc[a];
            }
        }
        if (exact_count > 0) {
#pragma unroll
            for (unsigned int a = 0; a < TQ_MAX_GROUP; a++) {
                acc[a] = 0.0f;
            }
            for (unsigned int j = 0; j < exact_count; j++) {
                tq_weigh8(acc, scores[j], h0, heads, exact[(first + j) * k_width + i]);
            }
            float offset = offsets[i];
            float sign = signs[di];
#pragma unroll
            for (unsigned int a = 0; a < TQ_MAX_GROUP; a++) {
                unsigned int g = h0 + a;
                if (a < value_heads && g < group) {
                    exact_rotated[g * v_width + i] = (acc[a] - exact_sum[g] * offset) * sign;
                }
            }
        }
    }
    if (exact_count > 0) {
        __syncthreads();
        // The exact sums' transform, every group of every head at once,
        // then the scale, added to the partials.
        unsigned int value_transforms = group * (unsigned int)v_groups;
        for (unsigned int half = 1; half < dim; half <<= 1) {
            for (unsigned int t = tid; t < value_transforms * (dim / 2); t += blockDim.x) {
                unsigned int base = (t / (dim / 2)) * dim;
                unsigned int u = t % (dim / 2);
                unsigned int i = base + (u / half) * 2 * half + (u % half);
                float a = exact_rotated[i];
                float b = exact_rotated[i + half];
                exact_rotated[i] = a + b;
                exact_rotated[i + half] = a - b;
            }
            __syncthreads();
        }
        float v_scale = 1.0f / sqrtf((float)dim);
        for (unsigned int i = tid; i < v_width; i += blockDim.x) {
            for (unsigned int g = 0; g < group; g++) {
                partial[((head0 + g) * chunks + chunk) * (v_width + 2) + i] +=
                    exact_rotated[g * v_width + i] * v_scale;
            }
        }
    }
    if (tid < group) {
        float* out = partial + ((head0 + tid) * chunks + chunk) * (v_width + 2);
        out[v_width] = row_max[tid];
        out[v_width + 1] = row_sum[tid];
    }
}

// `out[h][g] <- Pi^T out[h][g] + offsets[g]` for every `d`-wide group `g`
// of every head's `groups * d` values: the latent decode's rotated value
// sums back to values (the weights sum to one). Block (h * groups + g).
extern "C" __global__ void tq_latent_rotate_back_kernel(
    float* out,
    const float* signs,
    const float* offsets,
    unsigned long long d,
    unsigned long long groups
) {
    __shared__ float values[TQ_MAX_DIM];
    unsigned int dim = (unsigned int)d;
    float* row = out + blockIdx.x * d;
    const float* offset = offsets + (blockIdx.x % groups) * d;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        values[i] = row[i];
    }
    __syncthreads();
    tq_hadamard(values, dim);
    float scale = 1.0f / sqrtf((float)dim);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        row[i] = values[i] * (signs[i] * scale) + offset[i];
    }
}

// `attention`'s latent K and V (`chunk-latent-prefills`): the first `rows`
// rows of `latent` (rows of `width` values) split into their leading
// `latent_width` values `c` and the rest, the rope key every head shares.
extern "C" __global__ void latent_split_kernel(
    const float* latent,
    float* c,
    float* rope,
    unsigned long long rows,
    unsigned long long width,
    unsigned long long latent_width
) {
    unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rows * width) {
        return;
    }
    unsigned long long row = index / width;
    unsigned long long col = index % width;
    float value = latent[index];
    if (col < latent_width) {
        c[row * latent_width + col] = value;
    } else {
        rope[row * (width - latent_width) + (col - latent_width)] = value;
    }
}

// One query row against an f32 latent history read as both K and V
// (`cache-latent-attention-history`): rows of `k_width` values, each query
// head `k_width` wide, the values each row's leading `v_width`. Block
// (chunk, head block) serves up to TQ_MAX_GROUP query heads over a chunk
// of ATTENTION_CHUNK_KEYS keys, so each row is read once for them all
// (`speed-up-decode-attention-on-codes`): one thread per key scores it
// against every head from float4s of the row and of the queries (in
// dynamic shared memory), one warp per head takes the chunk's softmax, and
// thread i sums value coordinate i of every head from float4s of
// key-major weights. Partials as `attention_split_kernel`'s
// (`v_width + 2` floats per head and chunk), for `attention_combine_kernel`.
// `k_width` is a multiple of 4.
extern "C" __global__ void latent_attention_split_kernel(
    const float* q,
    const float* kv,
    float* partial,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long k_width,
    unsigned long long v_width,
    int causal,
    long long window_size,
    unsigned long long query_position_offset,
    unsigned long long chunks,
    const unsigned long long* step_offset,
    float score_scale
) {
    extern __shared__ __align__(16) float latent_queries[];
    __shared__ __align__(16) float scores[ATTENTION_CHUNK_KEYS][TQ_MAX_GROUP];
    __shared__ float row_max[TQ_MAX_GROUP];
    __shared__ float row_sum[TQ_MAX_GROUP];
    if (step_offset) {
        kv_seq_len += *step_offset;
        query_position_offset += *step_offset;
    }
    unsigned long long chunk = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31;
    unsigned int warp = tid >> 5;
    unsigned int warps = blockDim.x >> 5;
    unsigned int width = (unsigned int)k_width;
    unsigned int values = (unsigned int)v_width;
    unsigned long long head0 = (unsigned long long)blockIdx.y * TQ_MAX_GROUP;
    unsigned int group = (unsigned int)(head_count - head0 < TQ_MAX_GROUP
        ? head_count - head0 : TQ_MAX_GROUP);
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)k_width);

    unsigned long long query_position = query_position_offset;
    unsigned long long key_upper = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long key_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        key_lower = query_position > back ? query_position - back : 0;
        if (key_lower > key_upper) {
            key_lower = key_upper;
        }
    }
    unsigned long long first = key_lower + chunk * ATTENTION_CHUNK_KEYS;
    unsigned long long last = first + ATTENTION_CHUNK_KEYS;
    if (last > key_upper) {
        last = key_upper;
    }
    if (first >= last) {
        for (unsigned int g = 0; g < group; g++) {
            float* out = partial + ((head0 + g) * chunks + chunk) * (v_width + 2);
            for (unsigned int i = tid; i < values; i += blockDim.x) {
                out[i] = 0.0f;
            }
            if (tid == 0) {
                out[v_width] = neg_inf();
                out[v_width + 1] = 0.0f;
            }
        }
        return;
    }
    unsigned int count = (unsigned int)(last - first);

    for (unsigned int i = tid; i < group * width; i += blockDim.x) {
        latent_queries[i] = q[head0 * k_width + i];
    }
    __syncthreads();

    // Scores: four threads per key (LATENT_THREADS = 4 *
    // ATTENTION_CHUNK_KEYS), thread `part` of a key taking its float4s part,
    // part + 4, ..., against every query head; the four sums are added by
    // a fixed butterfly.
    {
        unsigned int j = tid >> 2;
        unsigned int part = tid & 3u;
        float dot[TQ_MAX_GROUP];
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            dot[g] = 0.0f;
        }
        if (j < count) {
            const float4* row = (const float4*)(kv + (first + j) * k_width);
            for (unsigned int c = part; c < width / 4; c += 4) {
                float4 key = row[c];
#pragma unroll
                for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                    if (g < group) {
                        float4 query = ((const float4*)(latent_queries + g * width))[c];
                        dot[g] = fmaf(query.x, key.x, dot[g]);
                        dot[g] = fmaf(query.y, key.y, dot[g]);
                        dot[g] = fmaf(query.z, key.z, dot[g]);
                        dot[g] = fmaf(query.w, key.w, dot[g]);
                    }
                }
            }
        }
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], 1);
            dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], 2);
        }
        if (j < count && part == 0) {
#pragma unroll
            for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
                if (g < group) {
                    scores[j][g] = dot[g] * scale;
                }
            }
        }
    }
    __syncthreads();

    // Softmax: one warp per query head, the weights normalized.
    for (unsigned int g = warp; g < group; g += warps) {
        float local_max = neg_inf();
        for (unsigned int j = lane; j < count; j += 32) {
            local_max = fmaxf(local_max, scores[j][g]);
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, offset));
        }
        float local_sum = 0.0f;
        for (unsigned int j = lane; j < count; j += 32) {
            float weight = expf(scores[j][g] - local_max);
            scores[j][g] = weight;
            local_sum += weight;
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, offset);
        }
        for (unsigned int j = lane; j < count; j += 32) {
            scores[j][g] = scores[j][g] / local_sum;
        }
        if (lane == 0) {
            row_max[g] = local_max;
            row_sum[g] = local_sum;
        }
    }
    __syncthreads();

    // Values: thread i sums coordinate i of every query head, in key order.
    unsigned int heads = (group + 3u) & ~3u;
    for (unsigned int i = tid; i < values; i += blockDim.x) {
        float acc[TQ_MAX_GROUP];
#pragma unroll
        for (unsigned int a = 0; a < TQ_MAX_GROUP; a++) {
            acc[a] = 0.0f;
        }
#pragma unroll 4
        for (unsigned int j = 0; j < count; j++) {
            tq_weigh8(acc, scores[j], 0u, heads, kv[(first + j) * k_width + i]);
        }
#pragma unroll
        for (unsigned int g = 0; g < TQ_MAX_GROUP; g++) {
            if (g < group) {
                partial[((head0 + g) * chunks + chunk) * (v_width + 2) + i] = acc[g];
            }
        }
    }
    if (tid < group) {
        float* out = partial + ((head0 + tid) * chunks + chunk) * (v_width + 2);
        out[v_width] = row_max[tid];
        out[v_width + 1] = row_sum[tid];
    }
}


// ---------------------------------------------------------------------------
// Qwen3.5 (`support-qwen38-flash-next`).
// ---------------------------------------------------------------------------

// `split` with `head_count`: the input is `blocks` contiguous blocks of
// `2 * half` values; the first half of each block goes to `left`, the
// second to `right`, block after block. One thread per output element.
extern "C" __global__ void split_halves_kernel(
    const float* input,
    float* left,
    float* right,
    unsigned long long blocks,
    unsigned long long half
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= blocks * half) {
        return;
    }
    unsigned long long block = i / half;
    unsigned long long j = i % half;
    left[i] = input[block * 2 * half + j];
    right[i] = input[block * 2 * half + half + j];
}

__device__ __forceinline__ float gdn_sigmoid(float value) {
    if (value >= 0.0f) {
        return 1.0f / (1.0f + expf(-value));
    }
    float e = expf(value);
    return e / (1.0f + e);
}

__device__ __forceinline__ float gdn_silu(float value) {
    return value * gdn_sigmoid(value);
}

// The gated-delta mixer's causal depthwise convolution. A channel's history
// (`state_in`, `[channels, kernel]`, oldest first) followed by the tokens'
// projected values is one sequence `e`: token `t`'s output is `silu(sum(e[t + 1
// + i] * weight[i]))` (the history after the token shifted in), and the next
// convolution state is the last `kernel` entries of `e`. No token waits for
// another, so a thread takes one channel and a run of GDN_CONV_TOKENS tokens
// (the channels are the fast index: each load and store of a warp is one
// line), its window sliding through registers; a run starts from the entries
// of `e` before it. The terms of each sum are added in the same order as the
// sequential form's. Mirrors `operator_semantics::mixer_f32` term by term.
#define GDN_MAX_KERNEL 8
#define GDN_CONV_TOKENS 32
extern "C" __global__ void gdn_conv_kernel(
    const float* projected,
    const float* state_in,
    const float* weight,
    float* state_out,
    float* convolved,
    unsigned long long tokens,
    unsigned long long channels,
    unsigned long long kernel
) {
    unsigned long long c = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long first = (unsigned long long)blockIdx.y * GDN_CONV_TOKENS;
    if (c >= channels || first >= tokens) {
        return;
    }
    unsigned long long end = first + GDN_CONV_TOKENS < tokens ? first + GDN_CONV_TOKENS : tokens;
    float taps[GDN_MAX_KERNEL];
    float window[GDN_MAX_KERNEL];
#pragma unroll
    for (int i = 0; i < GDN_MAX_KERNEL; ++i) {
        float tap = 0.0f;
        float entry = 0.0f;
        if (i < (int)kernel) {
            tap = weight[c * kernel + i];
            // `e[first + i]`: the history, then the projected values.
            unsigned long long j = first + i;
            entry = j < kernel ? state_in[c * kernel + j] : projected[(j - kernel) * channels + c];
        }
        taps[i] = tap;
        window[i] = entry;
    }
    for (unsigned long long t = first; t < end; ++t) {
        float next = projected[t * channels + c];
#pragma unroll
        for (int i = 0; i + 1 < GDN_MAX_KERNEL; ++i) {
            if (i + 1 < (int)kernel) {
                window[i] = window[i + 1];
            }
        }
#pragma unroll
        for (int i = 0; i < GDN_MAX_KERNEL; ++i) {
            if (i + 1 == (int)kernel) {
                window[i] = next;
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < GDN_MAX_KERNEL; ++i) {
            if (i < (int)kernel) {
                sum += window[i] * taps[i];
            }
        }
        convolved[t * channels + c] = gdn_silu(sum);
    }
    if (end == tokens) {
#pragma unroll
        for (int i = 0; i < GDN_MAX_KERNEL; ++i) {
            if (i < (int)kernel) {
                state_out[c * kernel + i] = window[i];
            }
        }
    }
}

// Each token's per-value-head log decay `-exp(A_log) * softplus(a +
// dt_bias)` and `beta = sigmoid(b)`. One thread per (token, head).
extern "C" __global__ void gdn_gates_kernel(
    const float* a,
    const float* b,
    const float* a_log,
    const float* dt_bias,
    float* decay,
    float* beta,
    unsigned long long tokens,
    unsigned long long heads
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * heads) {
        return;
    }
    unsigned long long head = i % heads;
    float time = a[i] + dt_bias[head];
    // Stable softplus, as the reference computes it.
    float softplus = time > 20.0f ? time : log1pf(expf(time));
    decay[i] = -expf(a_log[head]) * softplus;
    beta[i] = gdn_sigmoid(b[i]);
}

// The L2-normalized queries (also scaled by `1/sqrt(key_dim)`) and keys. One
// warp per (token, key head): its lanes read the head's `key_dim` values
// together (a line each), sum the squares in strided partial sums and a
// shuffle tree, and write the normalized values the same way.
extern "C" __global__ void gdn_qk_norm_kernel(
    const float* convolved,
    float* query,
    float* key,
    unsigned long long tokens,
    unsigned long long channels,
    unsigned long long key_heads,
    unsigned long long key_dim
) {
    unsigned long long i = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned int lane = threadIdx.x % 32;
    if (i >= tokens * key_heads) {
        return;
    }
    unsigned long long t = i / key_heads;
    unsigned long long h = i % key_heads;
    unsigned long long key_width = key_heads * key_dim;
    const float* q = convolved + t * channels + h * key_dim;
    const float* k = convolved + t * channels + key_width + h * key_dim;
    float q_sum = 0.0f;
    float k_sum = 0.0f;
    for (unsigned long long r = lane; r < key_dim; r += 32) {
        q_sum += q[r] * q[r];
        k_sum += k[r] * k[r];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        q_sum += __shfl_xor_sync(0xffffffffu, q_sum, offset);
        k_sum += __shfl_xor_sync(0xffffffffu, k_sum, offset);
    }
    float q_norm = (1.0f / sqrtf(q_sum + 1e-6f)) * (1.0f / sqrtf((float)key_dim));
    float k_norm = 1.0f / sqrtf(k_sum + 1e-6f);
    float* q_out = query + i * key_dim;
    float* k_out = key + i * key_dim;
    for (unsigned long long r = lane; r < key_dim; r += 32) {
        q_out[r] = q[r] * q_norm;
        k_out[r] = k[r] * k_norm;
    }
}

// The gated delta rule. Every column of a value head's `[key_dim, value_dim]`
// state evolves alone, one token after the other: decay the column, read
// `memory = sum(state * key)`, write `state += key * (value - memory) * beta`
// and output `sum(state * query)`. `state_in` is the initial state; `state_out`
// takes the next one.
//
// GDN_DELTA_SPLIT threads share a column; a thread keeps in registers the
// chunks of rows `slot * GDN_DELTA_SPLIT + lane` (`key_dim <= GDN_MAX_KEY_DIM`:
// 32 registers for 128 rows, where a thread to a column needs 128, and the
// 6,144 columns of a 48-head layer are 192 warps, seven for each of 28
// multiprocessors, against 768 split four ways). A thread sums its own rows in
// per-row-of-chunk partial sums; those and the partial sums of its group add
// as pairs of pairs (every lane of a group ends with the same bits). A block
// advances GDN_DELTA_COLUMNS columns, which may belong to several heads.
//
// A key head's rows are read `chunk` at a time. `gdn_delta_kernel` is for a
// `key_dim` of GDN_MAX_KEY_DIM (the models' 128), where every slot of every
// lane holds rows: four rows to a 16-byte load, and no test of a slot that
// would split the unrolled code into a block for each (the compiler then
// issues a token's loads ahead of the arithmetic that needs them).
// `gdn_delta_rows_kernel` takes any other `key_dim`, a row to a load, a lane
// without rows in some slots. The keys are read again for the update rather
// than held across the token: 40 registers fewer, and the second read is a
// cache hit.
#define GDN_MAX_KEY_DIM 128
#define GDN_DELTA_SPLIT 4
#define GDN_DELTA_COLUMNS 32
#define GDN_DELTA_THREADS (GDN_DELTA_SPLIT * GDN_DELTA_COLUMNS)

template <int CHUNK>
struct GdnRows;

template <>
struct GdnRows<1> {
    static __device__ __forceinline__ void load(const float* from, float (&to)[1]) {
        to[0] = from[0];
    }
};

template <>
struct GdnRows<4> {
    static __device__ __forceinline__ void load(const float* from, float (&to)[4]) {
        float4 rows = *reinterpret_cast<const float4*>(from);
        to[0] = rows.x;
        to[1] = rows.y;
        to[2] = rows.z;
        to[3] = rows.w;
    }
};

// `FULL`: every slot of every lane holds rows (`key_dim == GDN_MAX_KEY_DIM`).
template <int CHUNK, bool FULL>
__device__ __forceinline__ void gdn_delta_run(
    const float* query,
    const float* key,
    const float* convolved,
    const float* decay,
    const float* beta,
    const float* state_in,
    float* state_out,
    float* out,
    unsigned long long tokens,
    unsigned long long channels,
    unsigned long long key_heads,
    unsigned long long value_heads,
    unsigned long long key_dim,
    unsigned long long value_dim,
    int tiled_value_heads
) {
    const int SLOTS = GDN_MAX_KEY_DIM / (GDN_DELTA_SPLIT * CHUNK);
    unsigned int lane = threadIdx.x % GDN_DELTA_SPLIT;
    unsigned long long i =
        (unsigned long long)blockIdx.x * GDN_DELTA_COLUMNS + threadIdx.x / GDN_DELTA_SPLIT;
    // A group past the last column still takes part in the shuffles, on column 0 and
    // zeros, and writes nothing.
    bool active = i < value_heads * value_dim;
    unsigned long long vh = active ? i / value_dim : 0;
    unsigned long long column = active ? i % value_dim : 0;
    // The key head this value head reads: consecutive value heads share one
    // (`grouped`), or the value heads repeat the key heads in turn (`tiled`,
    // `value_head_order`).
    unsigned long long kh =
        tiled_value_heads ? vh % key_heads : vh / (value_heads / key_heads);
    unsigned long long value_offset = 2 * key_heads * key_dim;
    unsigned long long base = vh * key_dim * value_dim + column;
    float cells[SLOTS][CHUNK];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
        unsigned long long row = (unsigned long long)(s * GDN_DELTA_SPLIT + lane) * CHUNK;
#pragma unroll
        for (int j = 0; j < CHUNK; ++j) {
            cells[s][j] =
                active && (FULL || row < key_dim) ? state_in[base + (row + j) * value_dim] : 0.0f;
        }
    }
    for (unsigned long long t = 0; t < tokens; ++t) {
        unsigned long long gate = t * value_heads + vh;
        float d = expf(decay[gate]);
        float b = beta[gate];
        const float* q = query + (t * key_heads + kh) * key_dim;
        const float* k = key + (t * key_heads + kh) * key_dim;
        float v = convolved[t * channels + value_offset + vh * value_dim + column];
        float parts[CHUNK];
#pragma unroll
        for (int j = 0; j < CHUNK; ++j) {
            parts[j] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            unsigned long long row = (unsigned long long)(s * GDN_DELTA_SPLIT + lane) * CHUNK;
            if (FULL || row < key_dim) {
                float keys[CHUNK];
                GdnRows<CHUNK>::load(k + row, keys);
#pragma unroll
                for (int j = 0; j < CHUNK; ++j) {
                    cells[s][j] *= d;
                    parts[j] += cells[s][j] * keys[j];
                }
            }
        }
        float memory = parts[0];
#pragma unroll
        for (int j = 1; j < CHUNK; ++j) {
            memory += parts[j];
        }
        memory += __shfl_xor_sync(0xffffffffu, memory, 1);
        memory += __shfl_xor_sync(0xffffffffu, memory, 2);
        float delta = (v - memory) * b;
#pragma unroll
        for (int j = 0; j < CHUNK; ++j) {
            parts[j] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            unsigned long long row = (unsigned long long)(s * GDN_DELTA_SPLIT + lane) * CHUNK;
            if (FULL || row < key_dim) {
                float keys[CHUNK];
                float queries[CHUNK];
                GdnRows<CHUNK>::load(k + row, keys);
                GdnRows<CHUNK>::load(q + row, queries);
#pragma unroll
                for (int j = 0; j < CHUNK; ++j) {
                    cells[s][j] += keys[j] * delta;
                    parts[j] += cells[s][j] * queries[j];
                }
            }
        }
        float result = parts[0];
#pragma unroll
        for (int j = 1; j < CHUNK; ++j) {
            result += parts[j];
        }
        result += __shfl_xor_sync(0xffffffffu, result, 1);
        result += __shfl_xor_sync(0xffffffffu, result, 2);
        if (active && lane == 0) {
            out[(t * value_heads + vh) * value_dim + column] = result;
        }
    }
    if (active) {
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
            unsigned long long row = (unsigned long long)(s * GDN_DELTA_SPLIT + lane) * CHUNK;
#pragma unroll
            for (int j = 0; j < CHUNK; ++j) {
                if (FULL || row < key_dim) {
                    state_out[base + (row + j) * value_dim] = cells[s][j];
                }
            }
        }
    }
}

#define GDN_DELTA_ARGUMENTS \
    const float* query, \
    const float* key, \
    const float* convolved, \
    const float* decay, \
    const float* beta, \
    const float* state_in, \
    float* state_out, \
    float* out, \
    unsigned long long tokens, \
    unsigned long long channels, \
    unsigned long long key_heads, \
    unsigned long long value_heads, \
    unsigned long long key_dim, \
    unsigned long long value_dim, \
    int tiled_value_heads
#define GDN_DELTA_CALL \
    query, key, convolved, decay, beta, state_in, state_out, out, tokens, channels, key_heads, \
    value_heads, key_dim, value_dim, tiled_value_heads

// `key_dim` of GDN_MAX_KEY_DIM (the models' 128): four rows to a load.
extern "C" __global__ void __launch_bounds__(GDN_DELTA_THREADS) gdn_delta_kernel(
    GDN_DELTA_ARGUMENTS
) {
    gdn_delta_run<4, true>(GDN_DELTA_CALL);
}

// Any other `key_dim`: one row to a load.
extern "C" __global__ void __launch_bounds__(GDN_DELTA_THREADS) gdn_delta_rows_kernel(
    GDN_DELTA_ARGUMENTS
) {
    gdn_delta_run<1, false>(GDN_DELTA_CALL);
}

// The gated RMSNorm of each (token, value head) row: `row / rms * weight *
// silu(gate)`, or `sigmoid(gate)` with `sigmoid_gate` (`output_gate_type`).
// One warp per row: its lanes read the row together (a line each) and sum the
// squares in strided partial sums and a shuffle tree.
extern "C" __global__ void gdn_gated_norm_kernel(
    const float* values,
    const float* gates,
    const float* weight,
    float* out,
    unsigned long long rows,
    unsigned long long value_dim,
    float epsilon,
    int sigmoid_gate
) {
    unsigned long long row = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned int lane = threadIdx.x % 32;
    if (row >= rows) {
        return;
    }
    const float* x = values + row * value_dim;
    const float* g = gates + row * value_dim;
    float sum = 0.0f;
    for (unsigned long long c = lane; c < value_dim; c += 32) {
        sum += x[c] * x[c];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    float inverse = 1.0f / sqrtf(sum / (float)value_dim + epsilon);
    for (unsigned long long c = lane; c < value_dim; c += 32) {
        float gate = sigmoid_gate ? gdn_sigmoid(g[c]) : gdn_silu(g[c]);
        out[row * value_dim + c] = x[c] * inverse * weight[c] * gate;
    }
}

// Zeroes the rows whose mask entry is 0 (a 0/1 token mask).
extern "C" __global__ void mask_rows_kernel(
    const float* input,
    const float* mask,
    float* out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) {
        return;
    }
    out[i] = mask[i / cols] == 0.0f ? 0.0f : input[i];
}

// `out = a · wᵀ` for a weight stored `[n, k]` row-major (the checkpoint's
// `[out, in]` order the gated-delta mixer's projections keep): one warp
// per output column, its 32 lanes reading that column's contiguous weight
// row together, for up to GDN_PROJECT_ROWS rows of `a` per block (each
// weight loaded once for all of them). A warp's lanes hold strided partial
// sums, combined by a fixed shuffle tree. `w16` holds the weight's
// bfloat16 bits when it is compact (`w` is then unused).
#define GDN_PROJECT_WARPS 8
#define GDN_PROJECT_ROWS 8
extern "C" __global__ void gdn_project_kernel(
    const float* a,
    const float* w,
    const unsigned short* w16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    unsigned long long column = (unsigned long long)blockIdx.x * GDN_PROJECT_WARPS + threadIdx.y;
    unsigned long long first = (unsigned long long)blockIdx.y * GDN_PROJECT_ROWS;
    if (column >= n || first >= m) {
        return;
    }
    unsigned long long remaining = m - first;
    int rows = remaining < GDN_PROJECT_ROWS ? (int)remaining : GDN_PROJECT_ROWS;
    float acc[GDN_PROJECT_ROWS];
#pragma unroll
    for (int r = 0; r < GDN_PROJECT_ROWS; ++r) {
        acc[r] = 0.0f;
    }
    for (unsigned long long inner = threadIdx.x; inner < k; inner += 32) {
        float weight = w16 ? bf16_bits_to_float(w16[column * k + inner]) : w[column * k + inner];
#pragma unroll
        for (int r = 0; r < GDN_PROJECT_ROWS; ++r) {
            if (r < rows) {
                acc[r] += a[(first + r) * k + inner] * weight;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < GDN_PROJECT_ROWS; ++r) {
        float sum = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (threadIdx.x == 0 && r < rows) {
            out[(first + r) * n + column] = sum;
        }
    }
}

// Attention over a token selection (`attention.token_selection`,
// `support-qwen38-flash-next`): one block of ATTENTION_THREADS threads per
// (head, query), the masking, scaling and softmax of `attention_block_kernel`
// over the key positions that row of `selection` lists (ascending, `-1`
// after the last) instead of every key before the query. A listed position
// the query may not read (past the keys, past its own position when
// `causal`, outside the window) is skipped, as in the Reference
// (`attention_over_selection`). Shared memory holds `head_dimension` floats
// of q, ATTENTION_THREADS reduction slots and one score per slot; the
// positions are kept in the scores' place. A row that admits no key leaves
// its output zero (the Reference refuses such a row; `qsa-select` always
// keeps the query's own token). The scores and sums are reduced in a fixed
// order: deterministic.
extern "C" __global__ void attention_selected_kernel(
    const float* q,
    const float* k,
    const float* v,
    const float* selection,
    float* out,
    unsigned long long seq_len,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    unsigned long long q_model_dim,
    unsigned long long kv_model_dim,
    unsigned long long slots,
    int causal,
    long long window_size, // -1 means "no window"
    unsigned long long query_position_offset,
    float score_scale
) {
    extern __shared__ float shared[];
    float* q_shared = shared;
    float* reduce = shared + head_dimension;
    float* scores = reduce + ATTENTION_THREADS;
    unsigned long long idx = blockIdx.x;
    if (idx >= head_count * seq_len) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned long long head = idx / seq_len;
    unsigned long long query_index = idx % seq_len;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long kv_head = head / group_size;
    unsigned long long q_offset = head * head_dimension;
    unsigned long long kv_offset = kv_head * head_dimension;
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset + query_index;
    unsigned long long window_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        window_lower = query_position > back ? query_position - back : 0;
    }
    const float* row = selection + query_index * slots;

    const float* q_row = q + query_index * q_model_dim + q_offset;
    for (unsigned long long d = tid; d < head_dimension; d += ATTENTION_THREADS) {
        q_shared[d] = q_row[d];
    }
    __syncthreads();

    // The score of each readable slot; an unreadable one takes -inf and so
    // weighs nothing.
    // A warp a slot: its lanes read the key row together (coalesced) and add
    // their partial dot products by a fixed shuffle tree. A thread a slot read
    // a whole row of 128 floats alone, 4,032 queries of a prompt over, and took
    // 1.2 s a layer (run 46837749987).
    float local_max = neg_inf();
    unsigned int lane = tid % 32;
    for (unsigned long long slot = tid / 32; slot < slots; slot += ATTENTION_THREADS / 32) {
        float listed = row[slot];
        float score = neg_inf();
        if (listed >= 0.0f) {
            unsigned long long position = (unsigned long long)listed;
            if (position < kv_seq_len && (!causal || position <= query_position)
                && position >= window_lower) {
                const float* k_row = k + position * kv_model_dim + kv_offset;
                float dot = 0.0f;
                for (unsigned long long d = lane; d < head_dimension; d += 32) {
                    dot += q_shared[d] * k_row[d];
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                score = dot * scale;
            }
        }
        if (lane == 0) {
            scores[slot] = score;
            local_max = fmaxf(local_max, score);
        }
    }
    reduce[tid] = local_max;
    __syncthreads();
    for (unsigned int stride = ATTENTION_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    float max_value = reduce[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (unsigned long long slot = tid; slot < slots; slot += ATTENTION_THREADS) {
        // exp(-inf - max) is zero for an unreadable slot; with no readable
        // slot at all the maximum is -inf and every weight is zero below.
        float weight = max_value == neg_inf() ? 0.0f : expf(scores[slot] - max_value);
        scores[slot] = weight;
        local_sum += weight;
    }
    reduce[tid] = local_sum;
    __syncthreads();
    for (unsigned int stride = ATTENTION_THREADS / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            reduce[tid] += reduce[tid + stride];
        }
        __syncthreads();
    }
    float sum = reduce[0];
    float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (unsigned long long slot = tid; slot < slots; slot += ATTENTION_THREADS) {
        scores[slot] = scores[slot] * inverse;
    }
    __syncthreads();

    float* out_row = out + (query_index * head_count + head) * head_dimension;
    for (unsigned long long d = tid; d < head_dimension; d += ATTENTION_THREADS) {
        // Branch-free so that the loop unrolls and its loads overlap: a slot
        // whose weight is zero (unreadable, or padding) reads row 0 and adds
        // nothing. The branch made every slot a dependent load, 2,051 of them
        // a thread (0.65 s a layer over the 4,032 queries of a prompt).
        float acc = 0.0f;
#pragma unroll 8
        for (unsigned long long slot = 0; slot < slots; slot++) {
            float weight = scores[slot];
            unsigned long long position = weight != 0.0f ? (unsigned long long)row[slot] : 0;
            acc += weight * v[position * kv_model_dim + kv_offset + d];
        }
        out_row[d] = acc;
    }
}

// `attention_selected_kernel` for every query head of one KV head together
// (grouped-query attention): one block of ATTENTION_SELECTED_GROUP_THREADS
// threads per (KV head, query), so that a key and a value row, read once, serve
// the G heads of the group. One block a (head, query) read each row G times
// (12 for the Qwen 3.8 Flash Next attention layers), 406 GB a layer over the
// 4,032 queries of a prompt, and the kernel was bound by that traffic
// (0.65 s a layer, run 46861274306).
// The slots go by tiles of ATTENTION_SELECTED_GROUP_TILE through an online
// softmax (the running maximum and sum of each head, the accumulators scaled
// when the maximum grows), so that the scores of a tile are all that is kept
// and the shared memory does not grow with the number of slots. A tile
// without a readable position is skipped. The masking, the scaling, the
// empty row (zeros) and the reduction orders (fixed: deterministic) are those
// of the per-head kernel; only the order the weights are summed in differs.
#define ATTENTION_SELECTED_GROUP_THREADS 256
#define ATTENTION_SELECTED_GROUP_TILE 64
#define ATTENTION_SELECTED_GROUP_MAX_DIM 512
template <int G>
__device__ __forceinline__ void attention_selected_group_body(
    const float* q,
    const float* k,
    const float* v,
    const float* selection,
    float* out,
    unsigned long long seq_len,
    unsigned long long kv_seq_len,
    unsigned long long head_count,
    unsigned long long kv_head_count,
    unsigned long long head_dimension,
    unsigned long long q_model_dim,
    unsigned long long kv_model_dim,
    unsigned long long slots,
    int causal,
    long long window_size, // -1 means "no window"
    unsigned long long query_position_offset,
    float score_scale
) {
    constexpr int THREADS = ATTENTION_SELECTED_GROUP_THREADS;
    constexpr int WARPS = THREADS / 32;
    constexpr int TILE = ATTENTION_SELECTED_GROUP_TILE;
    static_assert(TILE == 64, "the softmax keeps two scores a lane");
    extern __shared__ float group_shared[];
    float* q_shared = group_shared;                        // G heads of head_dimension
    float* tile = q_shared + G * head_dimension;           // [slot][head]: scores, then weights
    int* tile_position = (int*)(tile + TILE * G);          // the readable position, or -1
    float* state_max = (float*)(tile_position + TILE);     // per head
    float* state_sum = state_max + G;
    float* state_correction = state_sum + G;
    unsigned long long idx = blockIdx.x;
    if (idx >= kv_head_count * seq_len) {
        return;
    }
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid % 32;
    unsigned int warp = tid / 32;
    unsigned long long kv_head = idx / seq_len;
    unsigned long long query_index = idx % seq_len;
    unsigned long long first_head = kv_head * G;
    unsigned long long kv_offset = kv_head * head_dimension;
    float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)head_dimension);

    unsigned long long query_position = query_position_offset + query_index;
    unsigned long long window_lower = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        window_lower = query_position > back ? query_position - back : 0;
    }
    const float* row = selection + query_index * slots;

    // The heads of the group are adjacent in a row of q.
    const float* q_rows = q + query_index * q_model_dim + first_head * head_dimension;
    for (unsigned long long i = tid; i < G * head_dimension; i += THREADS) {
        q_shared[i] = q_rows[i];
    }
    if (tid < G) {
        state_max[tid] = neg_inf();
        state_sum[tid] = 0.0f;
    }

    // A thread owns the value dimensions tid and tid + THREADS (when the
    // heads are wider than the block) of every head of the group.
    unsigned long long d0 = tid;
    unsigned long long d1 = tid + THREADS;
    bool two_chunks = head_dimension > THREADS;
    float acc0[G];
    float acc1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        acc0[g] = 0.0f;
        acc1[g] = 0.0f;
    }

    for (unsigned long long base = 0; base < slots; base += TILE) {
        // The positions of the tile this query may read.
        int readable = 0;
        if (tid < TILE) {
            unsigned long long slot = base + tid;
            int position = -1;
            if (slot < slots) {
                float listed = row[slot];
                if (listed >= 0.0f) {
                    unsigned long long p = (unsigned long long)listed;
                    if (p < kv_seq_len && (!causal || p <= query_position)
                        && p >= window_lower) {
                        position = (int)p;
                    }
                }
            }
            tile_position[tid] = position;
            readable = position >= 0;
        }
        // Also the barrier that publishes the positions (and q at the start).
        if (!__syncthreads_or(readable)) {
            continue;
        }

        // The scores: a warp a slot, its lanes read the key row together
        // (coalesced), and each adds its partial dot products for the G heads
        // by a fixed shuffle tree.
        for (int s = warp; s < TILE; s += WARPS) {
            int position = tile_position[s];
            float dot[G];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                dot[g] = 0.0f;
            }
            if (position >= 0) {
                const float* k_row = k + (unsigned long long)position * kv_model_dim + kv_offset;
#pragma unroll 4
                for (unsigned long long d = lane; d < head_dimension; d += 32) {
                    float key = k_row[d];
#pragma unroll
                    for (int g = 0; g < G; ++g) {
                        dot[g] += q_shared[g * head_dimension + d] * key;
                    }
                }
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    for (int offset = 16; offset > 0; offset >>= 1) {
                        dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], offset);
                    }
                }
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                if (lane == (unsigned int)g) {
                    tile[s * G + g] = position >= 0 ? dot[g] * scale : neg_inf();
                }
            }
        }
        __syncthreads();

        // The online softmax of each head over the tile: a warp a head.
        for (int g = warp; g < G; g += WARPS) {
            float s0 = tile[lane * G + g];
            float s1 = tile[(lane + 32) * G + g];
            float tile_max = fmaxf(s0, s1);
            for (int offset = 16; offset > 0; offset >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
            }
            float old_max = state_max[g];
            float new_max = fmaxf(old_max, tile_max);
            // No readable slot yet: nothing weighs, nothing is scaled.
            bool none = new_max == neg_inf();
            float correction = none ? 1.0f : expf(old_max - new_max);
            float w0 = none ? 0.0f : expf(s0 - new_max);
            float w1 = none ? 0.0f : expf(s1 - new_max);
            float tile_sum = w0 + w1;
            for (int offset = 16; offset > 0; offset >>= 1) {
                tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, offset);
            }
            tile[lane * G + g] = w0;
            tile[(lane + 32) * G + g] = w1;
            if (lane == 0) {
                state_sum[g] = state_sum[g] * correction + tile_sum;
                state_max[g] = new_max;
                state_correction[g] = correction;
            }
        }
        __syncthreads();

        // The weighted values. A padding or unreadable slot weighs zero and
        // reads row 0, so that the loop unrolls and its loads overlap.
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float correction = state_correction[g];
            acc0[g] *= correction;
            acc1[g] *= correction;
        }
        if (two_chunks) {
#pragma unroll 4
            for (int s = 0; s < TILE; ++s) {
                int position = tile_position[s];
                const float* v_row = v + (unsigned long long)(position > 0 ? position : 0)
                    * kv_model_dim + kv_offset;
                float value0 = d0 < head_dimension ? v_row[d0] : 0.0f;
                float value1 = d1 < head_dimension ? v_row[d1] : 0.0f;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    float weight = tile[s * G + g];
                    acc0[g] += weight * value0;
                    acc1[g] += weight * value1;
                }
            }
        } else {
#pragma unroll 4
            for (int s = 0; s < TILE; ++s) {
                int position = tile_position[s];
                const float* v_row = v + (unsigned long long)(position > 0 ? position : 0)
                    * kv_model_dim + kv_offset;
                float value0 = d0 < head_dimension ? v_row[d0] : 0.0f;
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    acc0[g] += tile[s * G + g] * value0;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int g = 0; g < G; ++g) {
        float sum = state_sum[g];
        float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
        float* out_row = out + (query_index * head_count + first_head + g) * head_dimension;
        if (d0 < head_dimension) {
            out_row[d0] = acc0[g] * inverse;
        }
        if (two_chunks && d1 < head_dimension) {
            out_row[d1] = acc1[g] * inverse;
        }
    }
}

#define ATTENTION_SELECTED_GROUP_ARGS                                              \
    const float* q, const float* k, const float* v, const float* selection,       \
    float* out, unsigned long long seq_len, unsigned long long kv_seq_len,        \
    unsigned long long head_count, unsigned long long kv_head_count,              \
    unsigned long long head_dimension, unsigned long long q_model_dim,            \
    unsigned long long kv_model_dim, unsigned long long slots, int causal,        \
    long long window_size, unsigned long long query_position_offset,              \
    float score_scale
#define ATTENTION_SELECTED_GROUP_PASS                                              \
    q, k, v, selection, out, seq_len, kv_seq_len, head_count, kv_head_count,      \
    head_dimension, q_model_dim, kv_model_dim, slots, causal, window_size,        \
    query_position_offset, score_scale
#define ATTENTION_SELECTED_GROUP_KERNEL(G)                                         \
    extern "C" __global__ void attention_selected_group##G##_kernel(              \
        ATTENTION_SELECTED_GROUP_ARGS) {                                           \
        attention_selected_group_body<G>(ATTENTION_SELECTED_GROUP_PASS);           \
    }
// The group sizes the launcher serves (`ATTENTION_SELECTED_GROUPS` in
// `kernels.rs`); any other runs `attention_selected_kernel`.
ATTENTION_SELECTED_GROUP_KERNEL(2)
ATTENTION_SELECTED_GROUP_KERNEL(3)
ATTENTION_SELECTED_GROUP_KERNEL(4)
ATTENTION_SELECTED_GROUP_KERNEL(6)
ATTENTION_SELECTED_GROUP_KERNEL(8)
ATTENTION_SELECTED_GROUP_KERNEL(12)
ATTENTION_SELECTED_GROUP_KERNEL(16)

// Rows `token_ids[i]` of `h` ([tokens, hidden]) gathered into `out`
// ([count, hidden]): the tokens one expert serves (`moe-experts` over expert
// tables).
extern "C" __global__ void moe_gather_rows_kernel(
    const float* h,
    const int* token_ids,
    float* out,
    unsigned long long count,
    unsigned long long hidden
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * hidden) {
        return;
    }
    unsigned long long row = idx / hidden;
    unsigned long long column = idx % hidden;
    out[idx] = h[(unsigned long long)token_ids[row] * hidden + column];
}

// `out[token_ids[i]] += weights[i] * partial[i]` row by row. One expert's
// tokens are distinct, so no two threads of a launch write one value; the
// launches of one call run in order on one stream, so the sum over experts
// is in the order of the experts (deterministic).
extern "C" __global__ void moe_scatter_add_kernel(
    const float* partial,
    const int* token_ids,
    const float* weights,
    float* out,
    unsigned long long count,
    unsigned long long hidden
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * hidden) {
        return;
    }
    unsigned long long row = idx / hidden;
    unsigned long long column = idx % hidden;
    out[(unsigned long long)token_ids[row] * hidden + column] += weights[row] * partial[idx];
}

// ---- Qwen4-Exp's four-stream gated residual (`support-qwen38-flash-next`) ----
// The Reference is `magnetar_provider_api::operator_semantics::gated_residual`:
// the residual [tokens, hc * hidden] normalized per stream, the low-rank
// projections, and the mixed block input and write weights. The projections
// are the generic `gdn_project_kernel`; these are the elementwise parts.

// `1 / (1 + exp(-value))` for a value of zero or more and `e / (1 + e)` with
// `e = exp(value)` below it: the same two expressions, as one `expf` of
// `-|value|` and one division whose numerator the sign selects, so a warp
// holding both signs runs one path and not both.
__device__ __forceinline__ float gr_sigmoid(float value) {
    float e = expf(-fabsf(value));
    return (value >= 0.0f ? 1.0f : e) / (1.0f + e);
}

#define GR_THREADS 256

// One block per (token, stream): the stream's `hidden` values, scaled by the
// reciprocal of their root mean square and `offset + weight`. The sum of
// squares is reduced in a fixed order.
extern "C" __global__ void gr_normalize_kernel(
    const float* x,
    const float* weight,
    float* out,
    unsigned long long hc,
    unsigned long long hidden,
    float epsilon,
    float offset
) {
    __shared__ float partial[GR_THREADS];
    unsigned long long token = blockIdx.x / hc;
    unsigned long long stream = blockIdx.x % hc;
    unsigned long long base = token * hc * hidden + stream * hidden;
    float sum = 0.0f;
    for (unsigned long long i = threadIdx.x; i < hidden; i += GR_THREADS) {
        float value = x[base + i];
        sum += value * value;
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = GR_THREADS / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float mean = partial[0] / (float)hidden;
    float scale = 1.0f / sqrtf(mean + epsilon);
    for (unsigned long long i = threadIdx.x; i < hidden; i += GR_THREADS) {
        out[base + i] = x[base + i] * scale * (offset + weight[stream * hidden + i]);
    }
}

// `silu(value / hc)`, in place.
extern "C" __global__ void gr_activate_kernel(
    float* values,
    unsigned long long count,
    float hc
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    float v = values[idx] / hc;
    values[idx] = v * gr_sigmoid(v);
}

// The mixed block input: the mean over the streams of `sigmoid(up) * n`.
// A thread a feature of a token, the tokens over the grid's second dimension
// (a loop when they exceed it): the neighbouring threads read neighbouring
// floats of each stream, and no index is divided.
extern "C" __global__ void gr_mix_kernel(
    const float* normed,
    const float* up,
    float* mixed,
    unsigned long long tokens,
    unsigned long long hc,
    unsigned long long hidden
) {
    unsigned long long feature = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (feature >= hidden) {
        return;
    }
    for (unsigned long long token = blockIdx.y; token < tokens; token += gridDim.y) {
        unsigned long long base = token * hc * hidden + feature;
        float sum = 0.0f;
        #pragma unroll 4
        for (unsigned long long stream = 0; stream < hc; stream++) {
            unsigned long long at = base + stream * hidden;
            sum += gr_sigmoid(up[at]) * normed[at];
        }
        mixed[token * hidden + feature] = sum / (float)hc;
    }
}

// `2 * sigmoid(value / hc)`: the per-stream write weights.
extern "C" __global__ void gr_write_weights_kernel(
    const float* injected,
    float* write,
    unsigned long long count,
    float hc
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    write[idx] = 2.0f * gr_sigmoid(injected[idx] / hc);
}

// ---- A gated residual of one token in two launches ----
// A decode step runs 96 gated residuals, and each was seven launches (the norm,
// the down projection, the activation, the up projection, the mix, the injection
// projection, the write weights) of a few warps each: the node took 114 us for
// 13 MB of weights. `gr_fused_down_kernel` normalizes the token's residual in
// every block (80 KB read from the cache a block, the norm weights' and the
// residual's), then each warp takes one weight row: a column of `down`
// (`silu(dot / hc)`) or, past `rank`, a row of the injection projection (`2 *
// sigmoid(dot / hc)`). `gr_fused_up_mix_kernel` gives each warp one feature of
// the mixed input: its `hc` rows of `up` against the low-rank vector and the
// mean over the streams of `sigmoid(row) * normed`. The sums are in another
// order than the separate Kernels': the same values to rounding.

#define GRF_WARPS 8
#define GRF_THREADS 256
#define GRF_MAX_HC 8

// Eight consecutive weights of a row, from bfloat16 bits when `w16` is set, else f32.
__device__ __forceinline__ void grf_load8(
    const float* w,
    const unsigned short* w16,
    unsigned long long at,
    float v[8]
) {
    if (w16) {
        uint4 raw = *reinterpret_cast<const uint4*>(w16 + at);
        v[0] = __uint_as_float(raw.x << 16);
        v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        v[2] = __uint_as_float(raw.y << 16);
        v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        v[4] = __uint_as_float(raw.z << 16);
        v[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        v[6] = __uint_as_float(raw.w << 16);
        v[7] = __uint_as_float(raw.w & 0xFFFF0000u);
    } else {
        float4 lo = *reinterpret_cast<const float4*>(w + at);
        float4 hi = *reinterpret_cast<const float4*>(w + at + 4);
        v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
        v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    }
}

// Dynamic shared memory: `hc * hidden` floats (the normalized residual).
// `columns` is `rank`, plus `hc` when the node has an injection projection.
extern "C" __global__ void gr_fused_down_kernel(
    const float* x,
    const float* norm_weight,
    const float* down,
    const unsigned short* down16,
    const float* inject,
    const unsigned short* inject16,
    float* normed,
    float* low,
    float* write,
    unsigned long long hc,
    unsigned long long hidden,
    unsigned long long rank,
    unsigned long long columns,
    float epsilon,
    float offset
) {
    extern __shared__ __align__(16) float shared_normed[];
    __shared__ float partial[GRF_WARPS][GRF_MAX_HC];
    __shared__ float scale[GRF_MAX_HC];
    unsigned long long width = hc * hidden;
    unsigned int lane = threadIdx.x;
    unsigned int warp = threadIdx.y;
    unsigned int tid = warp * 32 + lane;
    for (unsigned long long stream = 0; stream < hc; stream++) {
        float sum = 0.0f;
        for (unsigned long long i = tid; i < hidden; i += GRF_THREADS) {
            float value = x[stream * hidden + i];
            sum += value * value;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if (lane == 0) {
            partial[warp][stream] = sum;
        }
    }
    __syncthreads();
    if (tid < hc) {
        float total = 0.0f;
        for (int w = 0; w < GRF_WARPS; w++) {
            total += partial[w][tid];
        }
        scale[tid] = 1.0f / sqrtf(total / (float)hidden + epsilon);
    }
    __syncthreads();
    for (unsigned long long i = tid; i < width; i += GRF_THREADS) {
        float value = x[i] * scale[i / hidden] * (offset + norm_weight[i]);
        shared_normed[i] = value;
        if (blockIdx.x == 0) {
            normed[i] = value;
        }
    }
    __syncthreads();
    unsigned long long column = (unsigned long long)blockIdx.x * GRF_WARPS + warp;
    if (column >= columns) {
        return;
    }
    bool is_down = column < rank;
    unsigned long long row = is_down ? column : column - rank;
    const float* w = is_down ? down : inject;
    const unsigned short* w16 = is_down ? down16 : inject16;
    unsigned long long chunks = width / 8;
    float acc = 0.0f;
#pragma unroll 4
    for (unsigned long long c = lane; c < chunks; c += 32) {
        float v[8];
        grf_load8(w, w16, row * width + c * 8, v);
        float4 a0 = *reinterpret_cast<const float4*>(shared_normed + c * 8);
        float4 a1 = *reinterpret_cast<const float4*>(shared_normed + c * 8 + 4);
        acc += a0.x * v[0] + a0.y * v[1] + a0.z * v[2] + a0.w * v[3]
            + a1.x * v[4] + a1.y * v[5] + a1.z * v[6] + a1.w * v[7];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
    }
    if (lane == 0) {
        float value = acc / (float)hc;
        if (is_down) {
            low[column] = value * gr_sigmoid(value);
        } else {
            write[row] = 2.0f * gr_sigmoid(value);
        }
    }
}

// Dynamic shared memory: `rank` floats (the activated low-rank vector).
extern "C" __global__ void gr_fused_up_mix_kernel(
    const float* normed,
    const float* low,
    const float* up,
    const unsigned short* up16,
    float* mixed,
    unsigned long long hc,
    unsigned long long hidden,
    unsigned long long rank
) {
    extern __shared__ __align__(16) float shared_low[];
    unsigned int lane = threadIdx.x;
    unsigned int tid = threadIdx.y * 32 + lane;
    for (unsigned long long i = tid; i < rank; i += GRF_THREADS) {
        shared_low[i] = low[i];
    }
    __syncthreads();
    unsigned long long feature = (unsigned long long)blockIdx.x * GRF_WARPS + threadIdx.y;
    if (feature >= hidden) {
        return;
    }
    float acc[GRF_MAX_HC];
#pragma unroll
    for (int s = 0; s < GRF_MAX_HC; s++) {
        acc[s] = 0.0f;
    }
    unsigned long long chunks = rank / 8;
    for (unsigned long long c = lane; c < chunks; c += 32) {
        float4 l0 = *reinterpret_cast<const float4*>(shared_low + c * 8);
        float4 l1 = *reinterpret_cast<const float4*>(shared_low + c * 8 + 4);
#pragma unroll
        for (int s = 0; s < GRF_MAX_HC; s++) {
            if ((unsigned long long)s < hc) {
                float v[8];
                grf_load8(up, up16, (s * hidden + feature) * rank + c * 8, v);
                acc[s] += l0.x * v[0] + l0.y * v[1] + l0.z * v[2] + l0.w * v[3]
                    + l1.x * v[4] + l1.y * v[5] + l1.z * v[6] + l1.w * v[7];
            }
        }
    }
    float mix = 0.0f;
#pragma unroll
    for (int s = 0; s < GRF_MAX_HC; s++) {
        float sum = acc[s];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        if ((unsigned long long)s < hc) {
            mix += gr_sigmoid(sum) * normed[s * hidden + feature];
        }
    }
    if (lane == 0) {
        mixed[feature] = mix / (float)hc;
    }
}

// `residual + block * write` for every stream.
extern "C" __global__ void gr_inject_kernel(
    const float* residual,
    const float* block,
    const float* write,
    float* out,
    unsigned long long tokens,
    unsigned long long hc,
    unsigned long long hidden
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * hc * hidden) {
        return;
    }
    unsigned long long token = idx / (hc * hidden);
    unsigned long long rest = idx % (hc * hidden);
    unsigned long long stream = rest / hidden;
    unsigned long long feature = rest % hidden;
    out[idx] = residual[idx] + block[token * hidden + feature] * write[token * hc + stream];
}

// `[tokens, width]` repeated `count` times along the features.
extern "C" __global__ void gr_repeat_kernel(
    const float* input,
    float* out,
    unsigned long long tokens,
    unsigned long long width,
    unsigned long long count
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * count * width) {
        return;
    }
    unsigned long long token = idx / (count * width);
    unsigned long long feature = (idx % (count * width)) % width;
    out[idx] = input[token * width + feature];
}

// ---- Qwen4-Exp's n-gram PLE (`support-qwen38-flash-next`) ----
// The Reference is `magnetar_provider_api::operator_semantics::ngram_ple`. Its
// per-stream norms are `gr_normalize_kernel`, its two projections the
// generic `gdn_project_kernel`; these are the gate, the dilated convolution
// and the next history.

// One block per (token, stream): the gate `dot(key, query) / sqrt(hidden)`,
// `sigmoid(sqrt(max(|gate|, 1e-6)) * sign(gate))`, and the stream's gated
// value `weight * value`.
extern "C" __global__ void ngram_gate_kernel(
    const float* key_normed,
    const float* query_normed,
    const float* value,
    float* gated,
    unsigned long long hc,
    unsigned long long hidden
) {
    __shared__ float partial[GR_THREADS];
    unsigned long long token = blockIdx.x / hc;
    unsigned long long stream = blockIdx.x % hc;
    unsigned long long width = hc * hidden;
    unsigned long long base = token * width + stream * hidden;
    float sum = 0.0f;
    for (unsigned long long i = threadIdx.x; i < hidden; i += GR_THREADS) {
        sum += key_normed[base + i] * query_normed[base + i];
    }
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int stride = GR_THREADS / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float gate = partial[0] / sqrtf((float)hidden);
    float signed_gate = gate == 0.0f
        ? 0.0f
        : sqrtf(fmaxf(fabsf(gate), 1e-6f)) * (gate > 0.0f ? 1.0f : -1.0f);
    float weight = gr_sigmoid(signed_gate);
    for (unsigned long long i = threadIdx.x; i < hidden; i += GR_THREADS) {
        gated[base + i] = weight * value[token * hidden + i];
    }
}

// The channel's history then every token's normed value, as one time axis.
__device__ __forceinline__ float ngram_at(
    const float* state,
    const float* normed,
    unsigned long long channel,
    unsigned long long time,
    unsigned long long width,
    unsigned long long state_len
) {
    return time < state_len
        ? state[channel * state_len + time]
        : normed[(time - state_len) * width + channel];
}

// `gated + silu(sum over the taps of conv * the axis at token + tap * dilation)`.
extern "C" __global__ void ngram_conv_kernel(
    const float* gated,
    const float* normed,
    const float* conv,
    const float* state,
    float* out,
    unsigned long long tokens,
    unsigned long long width,
    unsigned long long kernel,
    unsigned long long dilation,
    unsigned long long state_len
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * width) {
        return;
    }
    unsigned long long token = idx / width;
    unsigned long long channel = idx % width;
    float sum = 0.0f;
    for (unsigned long long tap = 0; tap < kernel; tap++) {
        sum += conv[channel * kernel + tap]
            * ngram_at(state, normed, channel, token + tap * dilation, width, state_len);
    }
    out[idx] = gated[idx] + sum * gr_sigmoid(sum);
}

// The last `state_len` columns of the time axis, per channel.
extern "C" __global__ void ngram_state_kernel(
    const float* normed,
    const float* state,
    float* next,
    unsigned long long tokens,
    unsigned long long width,
    unsigned long long state_len
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * state_len) {
        return;
    }
    unsigned long long channel = idx / state_len;
    unsigned long long column = idx % state_len;
    next[idx] = ngram_at(state, normed, channel, tokens + column, width, state_len);
}

// ---- The expert arena's miss path (`support-qwen38-flash-next`) ----
// An expert's matrix comes off the artifact's mapping as the file's blocks; the
// Kernels read it as the quant bytes of every block and its `f16` `d` as an
// f32 apart (`upload_iq_weight`, `upload_iq4_weight`). The split is done here,
// on the Device, from the raw bytes a page-locked copy brought: the host only
// reads the file.

// `block_bytes`-byte blocks (an `f16` `d` then `block_bytes - 2` bytes) split
// into the bytes and the `d`s: one thread per quant byte, then per block.
extern "C" __global__ void expert_split_blocks_kernel(
    const unsigned char* raw,
    signed char* quants,
    float* scales,
    unsigned long long blocks,
    unsigned long long block_bytes
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long per_block = block_bytes - 2;
    unsigned long long quant_count = blocks * per_block;
    if (idx < quant_count) {
        unsigned long long block = idx / per_block;
        quants[idx] = (signed char)raw[block * block_bytes + 2 + idx % per_block];
    } else if (idx < quant_count + blocks) {
        unsigned long long block = idx - quant_count;
        unsigned short bits = (unsigned short)raw[block * block_bytes]
            | ((unsigned short)raw[block * block_bytes + 1] << 8);
        scales[block] = half_bits_to_float(bits);
    }
}

// ---- IQ1_M (`support-qwen38-flash-next`) ----
// The `iq1s_grid` entries as 2-bit codes (`value + 1`, eight to a 16-bit
// entry, value 0 lowest), two entries to a word: 4 KiB where the signed
// bytes would take 16.
__device__ const unsigned int IQ1S_GRID2[1024] = {
    0x00020000u, 0x00080005u, 0x0011000au, 0x00200015u, 0x00280022u, 0x0045002au, 0x00540051u, 0x00650056u,
    0x00820080u, 0x008a0088u, 0x00a00095u, 0x00a800a2u, 0x010400aau, 0x01110105u, 0x01160114u, 0x011a0119u,
    0x01410125u, 0x01490146u, 0x01550152u, 0x0161015au, 0x01660164u, 0x01850168u, 0x01940191u, 0x01a50196u,
    0x02020200u, 0x020a0208u, 0x02200215u, 0x02280222u, 0x0245022au, 0x02590251u, 0x02690264u, 0x02820280u,
    0x028a0288u, 0x02950291u, 0x02a00299u, 0x02a802a2u, 0x041102aau, 0x04160414u, 0x04410425u, 0x04550449u,
    0x0464045au, 0x04910465u, 0x04a50499u, 0x05040501u, 0x05060505u, 0x05180515u, 0x0529051au, 0x05450540u,
    0x0550054au, 0x05540551u, 0x05560555u, 0x05600559u, 0x05650562u, 0x056a0568u, 0x05910581u, 0x05980595u,
    0x05a1059au, 0x05a505a4u, 0x05a905a6u, 0x06190614u, 0x06440641u, 0x06520650u, 0x06580655u, 0x06610660u,
    0x06690666u, 0x06910685u, 0x06990694u, 0x08020800u, 0x080a0808u, 0x08200815u, 0x08280822u, 0x0845082au,
    0x08560851u, 0x08800865u, 0x08880882u, 0x0895088au, 0x08a208a0u, 0x08aa08a8u, 0x09110905u, 0x09190914u,
    0x09250924u, 0x09500941u, 0x09550951u, 0x09640961u, 0x09910969u, 0x09960994u, 0x09a50999u, 0x0a020a00u,
    0x0a0a0a08u, 0x0a200a15u, 0x0a280a22u, 0x0a450a2au, 0x0a590a51u, 0x0a650a61u, 0x0a820a80u, 0x0a880a85u,
    0x0a950a8au, 0x0aa20aa0u, 0x0aaa0aa8u, 0x10111010u, 0x10191014u, 0x10251024u, 0x10441041u, 0x10551050u,
    0x10611058u, 0x10651064u, 0x10911069u, 0x10961094u, 0x10a510a1u, 0x11041101u, 0x11091106u, 0x11121110u,
    0x11181115u, 0x11241121u, 0x11451129u, 0x1150114au, 0x11521151u, 0x11551154u, 0x11591156u, 0x11651160u,
    0x11921184u, 0x11a11195u, 0x121111a4u, 0x12161214u, 0x12401225u, 0x12491246u, 0x12551252u, 0x125a1258u,
    0x12661264u, 0x12911285u, 0x12961294u, 0x140112a5u, 0x14091406u, 0x14151414u, 0x14191418u, 0x14261421u,
    0x14451441u, 0x14481446u, 0x1451144au, 0x14551454u, 0x14591456u, 0x14651462u, 0x14841468u, 0x14901489u,
    0x14951494u, 0x14991498u, 0x14a1149au, 0x14a514a4u, 0x150214a9u, 0x150a1505u, 0x15141511u, 0x15161515u,
    0x15201519u, 0x15251522u, 0x152a1528u, 0x15441541u, 0x15461545u, 0x15521551u, 0x15551554u, 0x15591556u,
    0x1561155au, 0x15651564u, 0x15691566u, 0x15821580u, 0x15851584u, 0x158a1588u, 0x15911590u, 0x15951594u,
    0x15991596u, 0x15a0159au, 0x15a515a2u, 0x16041601u, 0x16061605u, 0x16161615u, 0x161a1618u, 0x16261621u,
    0x16421640u, 0x16451644u, 0x164a1648u, 0x16551651u, 0x16581656u, 0x16611659u, 0x16651664u, 0x16691668u,
    0x1686166au, 0x1692168au, 0x16a41695u, 0x181116a9u, 0x18251816u, 0x18441841u, 0x18491846u, 0x18551850u,
    0x185a1858u, 0x18611860u, 0x18661864u, 0x18851869u, 0x18941891u, 0x191018a5u, 0x19151912u, 0x1921191au,
    0x19421925u, 0x19451944u, 0x19511948u, 0x19551954u, 0x19591956u, 0x1960195au, 0x196a1965u, 0x19911989u,
    0x19951992u, 0x19a11998u, 0x19a919a6u, 0x1a161a09u, 0x1a261a24u, 0x1a461a44u, 0x1a501a49u, 0x1a551a52u,
    0x1a611a58u, 0x1a691a66u, 0x1a911a85u, 0x1a9a1a96u, 0x20022000u, 0x200a2008u, 0x20202015u, 0x20252022u,
    0x202a2028u, 0x20512045u, 0x20612059u, 0x20802065u, 0x20882082u, 0x2095208au, 0x20a220a0u, 0x20a820a5u,
    0x210520aau, 0x21142111u, 0x21252119u, 0x21442142u, 0x21552149u, 0x215a2158u, 0x21642161u, 0x21662165u,
    0x21902185u, 0x21992196u, 0x220121a5u, 0x220a2208u, 0x22152211u, 0x22222220u, 0x222a2228u, 0x22512245u,
    0x22592256u, 0x22812265u, 0x228a2288u, 0x22952291u, 0x22a222a0u, 0x22aa22a8u, 0x24142405u, 0x24192416u,
    0x24442425u, 0x24462445u, 0x24522449u, 0x24582455u, 0x2466245au, 0x24912485u, 0x24992494u, 0x24a524a1u,
    0x25152509u, 0x25292521u, 0x25452540u, 0x25512548u, 0x25552554u, 0x25622559u, 0x25682565u, 0x25902589u,
    0x25952594u, 0x259a2598u, 0x25a425a1u, 0x25a925a6u, 0x26102605u, 0x26192612u, 0x26412625u, 0x26552649u,
    0x26612660u, 0x26842669u, 0x26902686u, 0x2800269au, 0x28082802u, 0x2815280au, 0x28222820u, 0x282a2828u,
    0x28512845u, 0x28652854u, 0x28822880u, 0x288a2888u, 0x28a228a0u, 0x28aa28a8u, 0x29112909u, 0x29192914u,
    0x29462925u, 0x29522949u, 0x29612955u, 0x29662964u, 0x29852969u, 0x29962990u, 0x29a42999u, 0x2a0029a5u,
    0x2a082a02u, 0x2a202a0au, 0x2a282a22u, 0x2a452a2au, 0x2a562a51u, 0x2a652a59u, 0x2a822a80u, 0x2a8a2a88u,
    0x2aa02a95u, 0x2aa82aa2u, 0x40052aaau, 0x40164011u, 0x40494025u, 0x40554052u, 0x405a4058u, 0x40644061u,
    0x40944066u, 0x40a14099u, 0x410040a6u, 0x41044101u, 0x41094106u, 0x41154112u, 0x41184116u, 0x4121411au,
    0x41294126u, 0x41484145u, 0x4151414au, 0x41554154u, 0x41594156u, 0x4165415au, 0x416a4168u, 0x41844181u,
    0x41904186u, 0x41954192u, 0x41a141a0u, 0x420541a2u, 0x42144211u, 0x42254216u, 0x42524241u, 0x425a4255u,
    0x42694264u, 0x42944289u, 0x440142a5u, 0x44194415u, 0x44454429u, 0x444a4448u, 0x44544451u, 0x44564455u,
    0x44624461u, 0x44684465u, 0x4481446au, 0x44894486u, 0x44924490u, 0x44a04495u, 0x44a944a1u, 0x45024501u,
    0x450a4505u, 0x45144511u, 0x45164515u, 0x45204519u, 0x452a4525u, 0x45444541u, 0x45464545u, 0x45504549u,
    0x45544551u, 0x45564555u, 0x45594558u, 0x45644561u, 0x45664565u, 0x45824569u, 0x45854584u, 0x45914588u,
    0x45954594u, 0x45994596u, 0x45a5459au, 0x45aa45a8u, 0x46054601u, 0x46144609u, 0x46184615u, 0x4621461au,
    0x46294624u, 0x46424640u, 0x46484645u, 0x46514650u, 0x46554652u, 0x46594656u, 0x46654662u, 0x46814668u,
    0x468a4685u, 0x46954694u, 0x46a446a1u, 0x480546a6u, 0x48154811u, 0x4825481au, 0x48494842u, 0x48554850u,
    0x48614858u, 0x48664864u, 0x48854869u, 0x48944891u, 0x48994896u, 0x490148a5u, 0x49064905u, 0x4910490au,
    0x49154914u, 0x49214918u, 0x49264924u, 0x49454940u, 0x4951494au, 0x49544952u, 0x49564955u, 0x49604959u,
    0x49654962u, 0x496a4966u, 0x49894986u, 0x49954992u, 0x49984996u, 0x49a449a1u, 0x49a949a6u, 0x4a444a16u,
    0x4a494a46u, 0x4a584a55u, 0x4a644a5au, 0x4a944a69u, 0x50014aa5u, 0x50055004u, 0x50095006u, 0x50155012u,
    0x5021501au, 0x50295024u, 0x50455040u, 0x50515048u, 0x50555054u, 0x50595056u, 0x50685065u, 0x50895086u,
    0x50985095u, 0x50a150a0u, 0x50a950a6u, 0x51085105u, 0x510a5109u, 0x51145111u, 0x51165115u, 0x51195118u,
    0x51255120u, 0x51285126u, 0x5141512au, 0x51455144u, 0x51495146u, 0x51515150u, 0x51545152u, 0x51565155u,
    0x51595158u, 0x5161515au, 0x51655164u, 0x51695166u, 0x51855182u, 0x51945191u, 0x51965195u, 0x51a05199u,
    0x51aa51a5u, 0x52065201u, 0x52155212u, 0x5221521au, 0x52425224u, 0x524a5245u, 0x52545251u, 0x52565255u,
    0x52625259u, 0x52855265u, 0x52925290u, 0x52995295u, 0x52a4529au, 0x54055404u, 0x54145411u, 0x54165415u,
    0x54195418u, 0x54255421u, 0x542a5428u, 0x54445441u, 0x54465445u, 0x544a5449u, 0x54515450u, 0x54555454u,
    0x54585456u, 0x545a5459u, 0x54625461u, 0x54655464u, 0x54695466u, 0x54885480u, 0x5491548au, 0x54955494u,
    0x54995496u, 0x54a454a1u, 0x54aa54a5u, 0x55025501u, 0x55055504u, 0x55095506u, 0x55115510u, 0x55145512u,
    0x55165515u, 0x551a5519u, 0x55245521u, 0x55265525u, 0x55405529u, 0x55425541u, 0x55455544u, 0x55485546u,
    0x55505549u, 0x55525551u, 0x55555554u, 0x55585556u, 0x555a5559u, 0x55615560u, 0x55655564u, 0x55685566u,
    0x556a5569u, 0x55845581u, 0x55895585u, 0x5590558au, 0x55945591u, 0x55965595u, 0x55995598u, 0x55a455a1u,
    0x55a655a5u, 0x560055a9u, 0x56025601u, 0x56065604u, 0x56095608u, 0x56145611u, 0x56185615u, 0x56205619u,
    0x56225621u, 0x56255624u, 0x56285626u, 0x56415629u, 0x56465645u, 0x56495648u, 0x5650564au, 0x56525651u,
    0x56555654u, 0x56585656u, 0x565a5659u, 0x56645661u, 0x56695665u, 0x56855682u, 0x56885686u, 0x568a5689u,
    0x56955691u, 0x56a2569au, 0x56a656a5u, 0x56a956a8u, 0x58055804u, 0x58095806u, 0x58155810u, 0x58215818u,
    0x5845582au, 0x584a5848u, 0x58545851u, 0x58565855u, 0x58595858u, 0x58625860u, 0x58655864u, 0x58895882u,
    0x58925890u, 0x58985895u, 0x58a958a1u, 0x59025901u, 0x590a5905u, 0x59145911u, 0x59165915u, 0x59255919u,
    0x59445941u, 0x59465945u, 0x59505949u, 0x59525951u, 0x59555954u, 0x59585956u, 0x595a5959u, 0x59645961u,
    0x59665965u, 0x59815969u, 0x59895985u, 0x59945991u, 0x59965995u, 0x59995998u, 0x5a0459a5u, 0x5a155a08u,
    0x5a205a1au, 0x5a265a25u, 0x5a455a29u, 0x5a495a48u, 0x5a555a51u, 0x5a585a56u, 0x5a625a59u, 0x5a685a65u,
    0x5a815a6au, 0x5a925a8au, 0x5a965a95u, 0x5a9a5a98u, 0x60055aa1u, 0x60166014u, 0x60256019u, 0x60506044u,
    0x60566055u, 0x605a6058u, 0x60646061u, 0x60696066u, 0x60966081u, 0x610160a5u, 0x61066104u, 0x61126109u,
    0x61216115u, 0x61266122u, 0x61456129u, 0x61516149u, 0x61566155u, 0x61656159u, 0x616a6166u, 0x618a6184u,
    0x61956192u, 0x61a661a1u, 0x621161a9u, 0x62196216u, 0x62416240u, 0x62556246u, 0x62586256u, 0x62856260u,
    0x62966291u, 0x641162a5u, 0x64156412u, 0x641a6416u, 0x64266421u, 0x64406429u, 0x64456442u, 0x644a6448u,
    0x64546451u, 0x64566455u, 0x645a6459u, 0x64626460u, 0x64846465u, 0x64896485u, 0x64926490u, 0x64956494u,
    0x64986496u, 0x64a1649au, 0x64a964a4u, 0x65086505u, 0x6511650au, 0x65166515u, 0x65446519u, 0x65466545u,
    0x65506549u, 0x65546551u, 0x65566555u, 0x65616559u, 0x65656564u, 0x65696566u, 0x65896586u, 0x6591658au,
    0x65966595u, 0x659a6599u, 0x65a565a2u, 0x65a865a6u, 0x66096602u, 0x66206615u, 0x66286626u, 0x66406629u,
    0x66486645u, 0x6651664au, 0x66556654u, 0x66586656u, 0x6660665au, 0x66686665u, 0x66826680u, 0x668a6685u,
    0x66966694u, 0x66996698u, 0x66a466a0u, 0x66aa66a6u, 0x68196816u, 0x68416825u, 0x68556852u, 0x6861685au,
    0x68856869u, 0x68986891u, 0x690168a6u, 0x69106904u, 0x69216915u, 0x69266924u, 0x69406929u, 0x69456941u,
    0x69486946u, 0x69546951u, 0x69566955u, 0x69606959u, 0x696a6965u, 0x69846982u, 0x6995698au, 0x69a469a1u,
    0x69a969a5u, 0x6a166a11u, 0x6a416a18u, 0x6a496a44u, 0x6a556a50u, 0x6a5a6a58u, 0x6a656a64u, 0x6a866a69u,
    0x6a986a94u, 0x6aa66a9au, 0x80028000u, 0x800a8008u, 0x80228020u, 0x802a8028u, 0x80508045u, 0x80548051u,
    0x80598056u, 0x80808065u, 0x80888082u, 0x8095808au, 0x80a280a0u, 0x80aa80a8u, 0x81118105u, 0x81168114u,
    0x81258119u, 0x81448141u, 0x81508149u, 0x81558152u, 0x81588156u, 0x81648159u, 0x81698166u, 0x81898185u,
    0x81968194u, 0x81a58199u, 0x82028200u, 0x820a8208u, 0x82208215u, 0x82288222u, 0x8251822au, 0x82598254u,
    0x82808265u, 0x82888282u, 0x8295828au, 0x82a282a0u, 0x82aa82a8u, 0x84198414u, 0x84448441u, 0x84558451u,
    0x8461845au, 0x84698464u, 0x84998494u, 0x85098501u, 0x85158512u, 0x8526851au, 0x85408529u, 0x85458541u,
    0x85518548u, 0x85558554u, 0x85598556u, 0x8565855au, 0x85688566u, 0x8581856au, 0x85868584u, 0x85908589u,
    0x85958592u, 0x85a68598u, 0x86168611u, 0x86258619u, 0x86448641u, 0x864a8649u, 0x86558650u, 0x865a8659u,
    0x86668661u, 0x8685866au, 0x869a8691u, 0x880086a4u, 0x88088802u, 0x8815880au, 0x88228820u, 0x882a8828u,
    0x88458841u, 0x88548851u, 0x88658859u, 0x88808869u, 0x88888882u, 0x8895888au, 0x88a288a0u, 0x88aa88a8u,
    0x89068905u, 0x89148911u, 0x89258916u, 0x89448941u, 0x89498946u, 0x89528950u, 0x895a8955u, 0x89648961u,
    0x89968985u, 0x89a58999u, 0x8a028a00u, 0x8a0a8a08u, 0x8a208a15u, 0x8a288a22u, 0x8a458a2au, 0x8a548a51u,
    0x8a808a56u, 0x8a888a82u, 0x8a958a8au, 0x8aa28aa0u, 0x8aaa8aa8u, 0x90119005u, 0x90189016u, 0x90259019u,
    0x90469041u, 0x90559049u, 0x905a9058u, 0x906a9069u, 0x90919085u, 0x90969094u, 0x90a59099u, 0x91049101u,
    0x91099106u, 0x91159110u, 0x911a9118u, 0x91249121u, 0x91299126u, 0x91459140u, 0x91519150u, 0x91559154u,
    0x91599156u, 0x91659162u, 0x91869184u, 0x91959192u, 0x91a19198u, 0x91a691a4u, 0x920591a9u, 0x92149211u,
    0x92259219u, 0x92469244u, 0x92509249u, 0x92559252u, 0x92669258u, 0x92859269u, 0x92969294u, 0x940192a9u,
    0x94069404u, 0x94159410u, 0x94269418u, 0x944a9440u, 0x94549451u, 0x94569455u, 0x94599458u, 0x94619460u,
    0x94659462u, 0x94869484u, 0x94949492u, 0x94989495u, 0x94a994a1u, 0x95059500u, 0x950a9508u, 0x95119510u,
    0x95159514u, 0x95199516u, 0x95259521u, 0x952a9529u, 0x95449541u, 0x95469545u, 0x95509549u, 0x95529551u,
    0x95559554u, 0x95589556u, 0x955a9559u, 0x95649561u, 0x95669565u, 0x95819569u, 0x95889585u, 0x95929591u,
    0x95959594u, 0x95999596u, 0x95a0959au, 0x95a595a2u, 0x95aa95a8u, 0x96049601u, 0x96159610u, 0x96209619u,
    0x96299626u, 0x96489645u, 0x96519649u, 0x96559652u, 0x96599656u, 0x96689665u, 0x96849682u, 0x968a9689u,
    0x96949692u, 0x96a49695u, 0x96a996a6u, 0x98169805u, 0x98259819u, 0x98469841u, 0x98529850u, 0x98569855u,
    0x9864985au, 0x98859865u, 0x98969891u, 0x98a59899u, 0x99069904u, 0x99109909u, 0x99159912u, 0x991a9918u,
    0x99219920u, 0x99269924u, 0x99429940u, 0x99489945u, 0x9951994au, 0x99559954u, 0x99599956u, 0x99659962u,
    0x996a9966u, 0x99849981u, 0x99929990u, 0x999a9995u, 0x99a699a1u, 0x9a159a05u, 0x9a449a25u, 0x9a499a46u,
    0x9a559a50u, 0x9a619a58u, 0x9a919a85u, 0x9a959a94u, 0xa0009a96u, 0xa008a002u, 0xa015a00au, 0xa022a020u,
    0xa02aa028u, 0xa051a045u, 0xa056a054u, 0xa080a059u, 0xa088a082u, 0xa095a08au, 0xa0a2a0a0u, 0xa0aaa0a8u,
    0xa109a105u, 0xa114a111u, 0xa119a116u, 0xa146a11au, 0xa151a149u, 0xa158a155u, 0xa161a15au, 0xa185a164u,
    0xa192a190u, 0xa199a196u, 0xa208a202u, 0xa210a20au, 0xa222a219u, 0xa22aa228u, 0xa251a245u, 0xa259a256u,
    0xa280a265u, 0xa288a282u, 0xa295a28au, 0xa2a2a2a0u, 0xa2aaa2a8u, 0xa425a419u, 0xa444a441u, 0xa454a450u,
    0xa458a455u, 0xa461a45au, 0xa466a465u, 0xa469a468u, 0xa506a485u, 0xa510a509u, 0xa515a512u, 0xa526a518u,
    0xa542a529u, 0xa551a545u, 0xa555a554u, 0xa559a556u, 0xa56aa565u, 0xa584a581u, 0xa586a585u, 0xa592a589u,
    0xa598a595u, 0xa611a605u, 0xa61aa616u, 0xa625a621u, 0xa646a644u, 0xa652a64au, 0xa656a655u, 0xa660a658u,
    0xa686a662u, 0xa695a690u, 0xa699a696u, 0xa6a4a6a1u, 0xa800a6a6u, 0xa808a802u, 0xa820a80au, 0xa828a822u,
    0xa851a82au, 0xa856a854u, 0xa880a859u, 0xa888a882u, 0xa895a88au, 0xa8a2a8a0u, 0xa8aaa8a8u, 0xa914a905u,
    0xa921a919u, 0xa941a925u, 0xa955a950u, 0xa961a95au, 0xa969a966u, 0xa996a990u, 0xaa02aa00u, 0xaa0aaa08u,
    0xaa22aa20u, 0xaa2aaa28u, 0xaa54aa51u, 0xaa80aa56u, 0xaa88aa82u, 0xaa95aa8au, 0xaaa2aaa0u, 0xaaaaaaa8u,
};

// One run (32 values: four 8-value groups) of an `IQ1_M` super-block against
// its int8 activations `x` (eight words), before the block's `d` and the
// activation scale. `block` is the 56 bytes `qs[32] qh[16] scales[8]`; a
// group's value is `scale * (grid + delta)` with `delta = +-0.125` for all
// eight, so its dot is `scale * (grid . x + delta * sum(x))`.
struct Iq1mRun {
    int w[8];
    float scale[2];
    float delta[4];
};

// A run's weights decoded: the eight signed-byte words of its four groups, the
// two scales and the four deltas (the rows of a block share them).
__device__ __forceinline__ void iq1m_decode_run(
    const unsigned int* grid,
    const unsigned char* block,
    unsigned int ib,
    Iq1mRun* run
) {
    const unsigned char* qs = block + 4 * ib;
    unsigned int h0 = block[32 + 2 * ib];
    unsigned int h1 = block[32 + 2 * ib + 1];
    unsigned int scale_word = (unsigned int)block[48 + 2 * (ib / 2)]
        | ((unsigned int)block[48 + 2 * (ib / 2) + 1] << 8);
    scale_word >>= 6 * (ib % 2);
    run->scale[0] = (float)(2u * (scale_word & 7u) + 1u);
    run->scale[1] = (float)(2u * ((scale_word >> 3) & 7u) + 1u);
    unsigned int index[4] = {
        qs[0] | ((h0 << 8) & 0x700u),
        qs[1] | ((h0 << 4) & 0x700u),
        qs[2] | ((h1 << 8) & 0x700u),
        qs[3] | ((h1 << 4) & 0x700u),
    };
    run->delta[0] = (h0 & 0x08u) ? -0.125f : 0.125f;
    run->delta[1] = (h0 & 0x80u) ? -0.125f : 0.125f;
    run->delta[2] = (h1 & 0x08u) ? -0.125f : 0.125f;
    run->delta[3] = (h1 & 0x80u) ? -0.125f : 0.125f;
#pragma unroll
    for (unsigned int l = 0; l < 4; l++) {
        unsigned int entry = (grid[index[l] >> 1] >> (16 * (index[l] & 1u))) & 0xFFFFu;
        unsigned int lo = entry & 0xFFu;
        unsigned int hi = entry >> 8;
        // Spread four 2-bit codes into the low bits of four bytes, then
        // subtract one from each: values -1, 0, 1 as signed bytes.
        unsigned int spread_lo = (lo | (lo << 6) | (lo << 12) | (lo << 18)) & 0x03030303u;
        unsigned int spread_hi = (hi | (hi << 6) | (hi << 12) | (hi << 18)) & 0x03030303u;
        run->w[2 * l] = (int)__vsub4(spread_lo, 0x01010101u);
        run->w[2 * l + 1] = (int)__vsub4(spread_hi, 0x01010101u);
    }
}

// A decoded run against its int8 activations `x` (eight words).
__device__ __forceinline__ float iq1m_run_apply(const Iq1mRun& run, const int* x) {
    float total = 0.0f;
#pragma unroll
    for (unsigned int l = 0; l < 4; l++) {
        int dot = i8_dot4(run.w[2 * l], x[2 * l], i8_dot4(run.w[2 * l + 1], x[2 * l + 1], 0));
        int sum = i8_dot4(0x01010101, x[2 * l], i8_dot4(0x01010101, x[2 * l + 1], 0));
        total += run.scale[l / 2] * ((float)dot + run.delta[l] * (float)sum);
    }
    return total;
}

__device__ __forceinline__ float iq1m_run_dot(
    const unsigned int* grid,
    const unsigned char* block,
    unsigned int ib,
    const int* x
) {
    Iq1mRun run;
    iq1m_decode_run(grid, block, ib, &run);
    return iq1m_run_apply(run, x);
}

// out[r, c] = sum_k a[r, k] * W[k, c] for a packed IQ1_M weight stored
// transposed, over int8 activations: `iq_matmul_rows_int8_kernel`'s layout
// (a warp per IQ_COLS columns, eight lanes per super-block, a lane's 32
// values one activation block), blocks of 56 bytes and the `f32` `d` of every
// block in `d` (assembled from the scale words' top nibbles).
extern "C" __global__ void iq1m_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode,
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    __shared__ unsigned int grid[1024];
    {
        unsigned int threads = blockDim.x * blockDim.y;
        for (unsigned int i = threadIdx.y * blockDim.x + threadIdx.x; i < 1024; i += threads) {
            grid[i] = IQ1S_GRID2[i];
        }
        __syncthreads();
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y) * IQ_COLS;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)IQ_COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / 256;
    unsigned int ib = lane % 8;
    float acc[Q8_MATMUL_ROWS][IQ_COLS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < IQ_COLS; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * 256 + 32 * ib;
        Iq1mRun runs[IQ_COLS];
        float block_d[IQ_COLS];
#pragma unroll
        for (int c = 0; c < IQ_COLS; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            block_d[c] = d[index];
            iq1m_decode_run(grid, blocks + index * 56, ib, &runs[c]);
        }
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + base;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                int x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float da = ad[at >> 5];
#pragma unroll
                for (int c = 0; c < IQ_COLS; c++) {
                    acc[r][c] += da * block_d[c] * iq1m_run_apply(runs[c], x);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
#pragma unroll
        for (int c = 0; c < IQ_COLS; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                if (addend_mode == 1) {
                    sum += addend[col];
                } else if (addend_mode == 2) {
                    sum += addend[row * n + col];
                }
                out[row * n + col] = sum;
            }
        }
    }
}

// `IQ1_M` blocks (56 bytes: `qs[32] qh[16] scales[8]`, the `f16` `d` spread
// over the four scale words' top nibbles) as the bytes the Kernel reads and
// the `d` of every block as an f32: one thread per byte, then per block.
extern "C" __global__ void expert_iq1m_kernel(
    const unsigned char* raw,
    signed char* quants,
    float* scales,
    unsigned long long blocks
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long quant_count = blocks * 56;
    if (idx < quant_count) {
        quants[idx] = (signed char)raw[idx];
    } else if (idx < quant_count + blocks) {
        const unsigned char* block = raw + (idx - quant_count) * 56;
        unsigned int w0 = (unsigned int)block[48] | ((unsigned int)block[49] << 8);
        unsigned int w1 = (unsigned int)block[50] | ((unsigned int)block[51] << 8);
        unsigned int w2 = (unsigned int)block[52] | ((unsigned int)block[53] << 8);
        unsigned int w3 = (unsigned int)block[54] | ((unsigned int)block[55] << 8);
        unsigned int bits = (w0 >> 12) | ((w1 >> 8) & 0x00f0u) | ((w2 >> 4) & 0x0f00u)
            | (w3 & 0xf000u);
        scales[idx - quant_count] = half_bits_to_float((unsigned short)bits);
    }
}

// ---- Q2_0 (`support-qwen38-flash-next`) ----
// Strata's `Q2_0`: blocks of 64 values, an `f16` `d` and 16 bytes of two-bit
// codes, value `j` in byte `j / 4` at bit `2 (j % 4)`, `value = d (code - 1)`.
// The Kernel reads the codes where the arena put them (16 bytes a block, `d`
// as an f32 apart) and spreads the four codes of a byte into four signed
// bytes for one dp4a with the four activations they multiply.

// One run (32 values, 8 bytes) against its int8 activations, before `d` and
// the activation scale.
__device__ __forceinline__ void q2_0_decode_run(const unsigned char* codes, int w[8]) {
    uint2 packed = *reinterpret_cast<const uint2*>(codes);
#pragma unroll
    for (int j = 0; j < 8; j++) {
        unsigned int byte = ((j < 4 ? packed.x : packed.y) >> (8 * (j % 4))) & 0xFFu;
        unsigned int spread = (byte | (byte << 6) | (byte << 12) | (byte << 18)) & 0x03030303u;
        w[j] = (int)__vsub4(spread, 0x01010101u);
    }
}

// A decoded run against its int8 activations.
__device__ __forceinline__ int q2_0_run_apply(const int* w, int4 x0, int4 x1) {
    int x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    int total = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        total = i8_dot4(w[j], x[j], total);
    }
    return total;
}

__device__ __forceinline__ int q2_0_run_dot(const unsigned char* codes, int4 x0, int4 x1) {
    int w[8];
    q2_0_decode_run(codes, w);
    return q2_0_run_apply(w, x0, x1);
}

// out[r, c] = sum_k a[r, k] * W[k, c] (+ addend) for a packed `Q2_0` weight
// stored transposed, over int8 activations: `iq4_matmul_rows_int8_kernel`'s
// layout (a warp a column, a lane a run of 32 values), eight bytes a run.
extern "C" __global__ void q2_0_matmul_rows_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* qs,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode,
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * Q8_MATMUL_ROWS;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)Q8_MATMUL_ROWS, m - first_row);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc[Q8_MATMUL_ROWS];
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        acc[r] = 0.0f;
    }
    for (unsigned long long u = lane; u < runs; u += 32) {
        unsigned long long run = col * runs + u;
        const unsigned char* codes = qs + run * 8;
        float scale = dscales[run >> 1];
        int w[8];
        q2_0_decode_run(codes, w);
#pragma unroll
        for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
            if (r < (int)rows) {
                unsigned long long at = (first_row + r) * k + u * 32;
                int4 x0 = *reinterpret_cast<const int4*>(aq + at);
                int4 x1 = *reinterpret_cast<const int4*>(aq + at + 16);
                acc[r] += scale * ad[at >> 5] * (float)q2_0_run_apply(w, x0, x1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q8_MATMUL_ROWS; r++) {
        float sum = acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0 && r < (int)rows) {
            unsigned long long row = first_row + r;
            if (addend_mode == 1) {
                sum += addend[col];
            } else if (addend_mode == 2) {
                sum += addend[row * n + col];
            }
            out[row * n + col] = sum;
        }
    }
}

// ---- Grouped experts (`support-qwen38-flash-next`, design D12) ----
// A decode step's token goes through the 10 experts a layer chose: gate and
// up (with the activation) of every expert in one launch, the down
// projections in a second, and one more adds them up. The experts' matrices
// are slots of the arena; `offsets` names them, six numbers an expert: the
// quants and scales of its gate, up and down matrix (quants in bytes into the
// arena's quant array, scales in floats into its scale array).

#define EXPERTS_IQ1_M 5
#define EXPERTS_MAX 16

// What the grouped Kernels read about their experts, passed by value (the
// host's `ExpertRefs`): six offsets an expert and its routing weight.
struct ExpertRefs {
    unsigned long long offsets[6 * EXPERTS_MAX];
    float weights[EXPERTS_MAX];
};

// A matrix of the arena the Device's slot table does not hold: its quants' offset in that
// table, which no real offset equals.
#define EXPERT_ABSENT 0xffffffffffffffffull

// What `experts_lookup_kernel` leaves for the grouped Kernels (the host's `ExpertSlots`): the
// places of the experts a token's router chose, in expert order and padded with absent ones to
// `top_k`, and the experts the arena does not hold yet, in the router's order, with their
// weights, for whoever serves them.
struct ExpertSlots {
    ExpertRefs refs;
    unsigned int chosen;
    unsigned int missed;
    int miss_expert[EXPERTS_MAX];
    float miss_weight[EXPERTS_MAX];
    int chosen_expert[EXPERTS_MAX];
};

// The words a captured layer shares with the host while it waits for its missed experts
// (mapped host memory; the host's `SignalWords` is laid out the same).
struct HostSignal {
    volatile unsigned int request;
    volatile unsigned int flag;
    volatile unsigned int missed;
    unsigned int chosen;
    // Which layer of a captured step asked (the host serves that layer's tables).
    volatile unsigned int layer;
    // How many layers' waits the stream has passed, counted by the wait kernel and read by the
    // host without any driver call: how far the Device is, which bounds how far ahead of it the
    // host queues launches.
    volatile unsigned int passed;
    volatile int miss_expert[EXPERTS_MAX];
    volatile int chosen_expert[EXPERTS_MAX];
};

// After the lookup: hands the missed experts to the host (it sets `request`, which the host clears
// when it takes the request, so the Device never reads host memory it changes), or, when there are
// none, releases the wait that follows by itself (`flag` is what the stream's wait polls). The writes are fenced to
// the host before the word the host looks at changes.
extern "C" __global__ void experts_signal_kernel(const ExpertSlots* slots, HostSignal* signal, int layer) {
    if (threadIdx.x != 0) {
        return;
    }
    signal->layer = (unsigned int)layer;
    unsigned int missed = slots->missed;
    for (unsigned int at = 0; at < missed; ++at) {
        signal->miss_expert[at] = slots->miss_expert[at];
    }
    signal->missed = missed;
    unsigned int chosen = slots->chosen;
    for (unsigned int at = 0; at < chosen; ++at) {
        signal->chosen_expert[at] = slots->chosen_expert[at];
    }
    signal->chosen = chosen;
    __threadfence_system();
    if (missed == 0) {
        signal->flag = 1u;
    } else {
        signal->request = 1u;
    }
    __threadfence_system();
}

// The layer's wait for the host, as a kernel of the stream: one thread polls `flag` (mapped host
// memory the host sets once it has served the missed experts), then closes it again for the next
// layer's. It is a kernel, not a stream wait on the memory: CUDA cannot see what a stream wait on
// host memory orders, and the copy stream's work that ends the wait did not run behind it. One
// block of one active thread leaves the rest of the Device to that work.
extern "C" __global__ void experts_wait_reset_kernel(HostSignal* signal) {
    if (threadIdx.x != 0) {
        return;
    }
    while (signal->flag != 1u) {
    }
    __threadfence_system();
    signal->flag = 0u;
    // The host that reads the count sees the flag closed before it.
    __threadfence_system();
    signal->passed = signal->passed + 1u;
    __threadfence_system();
}

__device__ __forceinline__ void experts_load_grid(int format, unsigned int* shared) {
    unsigned int threads = blockDim.x * blockDim.y;
    if (format == EXPERTS_IQ1_M) {
        for (unsigned int i = threadIdx.y * blockDim.x + threadIdx.x; i < 1024; i += threads) {
            shared[i] = IQ1S_GRID2[i];
        }
        __syncthreads();
    } else {
        iq_load_grid(format, shared);
    }
}

// `silu(a x gate) * (a x up)` of every expert for one int8-quantized row `a`
// (`k` values): `out` is `[experts, n]`; the grid's `y` is the expert.
__device__ __forceinline__ void experts_gated_body(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* d,
    const ExpertRefs& refs,
    float* out,
    unsigned long long k,
    unsigned long long n
) {
    __shared__ unsigned int grid[2048];
    experts_load_grid(format, grid);
    unsigned long long z = blockIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    if (col >= n) {
        return;
    }
    const unsigned long long* at = refs.offsets + 6 * z;
    if (at[0] == EXPERT_ABSENT) {
        // A position the Device's lookup left empty (an expert held elsewhere or not
        // resident): it adds nothing.
        if (threadIdx.x == 0) {
            out[z * n + col] = 0.0f;
        }
        return;
    }
    const unsigned char* gate_blocks = blocks + at[0];
    const float* gate_d = d + at[1];
    const unsigned char* up_blocks = blocks + at[2];
    const float* up_d = d + at[3];
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / 256;
    unsigned int ib = lane % 8;
    unsigned int bytes = format == EXPERTS_IQ1_M ? 56u : iq_block_bytes(format);
    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long index = col * super_blocks + sb;
        unsigned long long base = sb * 256 + 32 * ib;
        int4 x0 = *reinterpret_cast<const int4*>(aq + base);
        int4 x1 = *reinterpret_cast<const int4*>(aq + base + 16);
        int x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float da = ad[base >> 5];
        const unsigned char* gate_block = gate_blocks + index * bytes;
        const unsigned char* up_block = up_blocks + index * bytes;
        if (format == EXPERTS_IQ1_M) {
            gate_acc += da * gate_d[index] * iq1m_run_dot(grid, gate_block, ib, x);
            up_acc += da * up_d[index] * iq1m_run_dot(grid, up_block, ib, x);
        } else {
            gate_acc += da * gate_d[index] * iq_run_dot(format, grid, gate_block, ib, x);
            up_acc += da * up_d[index] * iq_run_dot(format, grid, up_block, ib, x);
        }
    }
#pragma unroll
    for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
        gate_acc += __shfl_xor_sync(0xffffffffu, gate_acc, offset_);
        up_acc += __shfl_xor_sync(0xffffffffu, up_acc, offset_);
    }
    if (lane == 0) {
        out[z * n + col] = gate_acc * (1.0f / (1.0f + expf(-gate_acc))) * up_acc;
    }
}

extern "C" __global__ void experts_gated_int8_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* d,
    const ExpertRefs refs,
    float* out,
    unsigned long long k,
    unsigned long long n
) {
    experts_gated_body(format, aq, ad, blocks, d, refs, out, k, n);
}

// The same with the experts' places read from the Device (`experts_lookup_kernel`'s output).
extern "C" __global__ void experts_gated_int8_dev_kernel(
    int format,
    const signed char* aq,
    const float* ad,
    const unsigned char* blocks,
    const float* d,
    const ExpertSlots* slots,
    float* out,
    unsigned long long k,
    unsigned long long n
) {
    experts_gated_body(format, aq, ad, blocks, d, slots->refs, out, k, n);
}

// The down projection of every expert for its own int8-quantized row
// (`aq` is `[experts, k]`, `ad` its scales): `out` is `[experts, n]`.
__device__ __forceinline__ void experts_down_body(
    const signed char* aq,
    const float* ad,
    const unsigned char* qs,
    const float* dscales,
    const ExpertRefs& refs,
    float* out,
    unsigned long long k,
    unsigned long long n
) {
    unsigned long long z = blockIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * Q8_MATMUL_WARPS + threadIdx.y;
    if (col >= n) {
        return;
    }
    const unsigned long long* at = refs.offsets + 6 * z;
    if (at[4] == EXPERT_ABSENT) {
        if (threadIdx.x == 0) {
            out[z * n + col] = 0.0f;
        }
        return;
    }
    const unsigned char* weight = qs + at[4];
    const float* scales = dscales + at[5];
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc = 0.0f;
    for (unsigned long long u = lane; u < runs; u += 32) {
        unsigned long long run = col * runs + u;
        unsigned long long row_at = z * k + u * 32;
        int4 x0 = *reinterpret_cast<const int4*>(aq + row_at);
        int4 x1 = *reinterpret_cast<const int4*>(aq + row_at + 16);
        acc += scales[run >> 1] * ad[row_at >> 5]
            * (float)q2_0_run_dot(weight + run * 8, x0, x1);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        out[z * n + col] = acc;
    }
}

extern "C" __global__ void experts_down_q2_0_int8_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* qs,
    const float* dscales,
    const ExpertRefs refs,
    float* out,
    unsigned long long k,
    unsigned long long n
) {
    experts_down_body(aq, ad, qs, dscales, refs, out, k, n);
}

extern "C" __global__ void experts_down_q2_0_int8_dev_kernel(
    const signed char* aq,
    const float* ad,
    const unsigned char* qs,
    const float* dscales,
    const ExpertSlots* slots,
    float* out,
    unsigned long long k,
    unsigned long long n
) {
    experts_down_body(aq, ad, qs, dscales, slots->refs, out, k, n);
}

// `out[col] += sum_e weights[e] * proj[e, col]`, the experts in order.
__device__ __forceinline__ void experts_combine_body(
    const float* proj,
    const ExpertRefs& refs,
    float* out,
    unsigned long long experts,
    unsigned long long hidden
) {
    unsigned long long col = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden) {
        return;
    }
    float sum = out[col];
    for (unsigned long long e = 0; e < experts; e++) {
        sum += refs.weights[e] * proj[e * hidden + col];
    }
    out[col] = sum;
}

extern "C" __global__ void experts_combine_kernel(
    const float* proj,
    const ExpertRefs refs,
    float* out,
    unsigned long long experts,
    unsigned long long hidden
) {
    experts_combine_body(proj, refs, out, experts, hidden);
}

extern "C" __global__ void experts_combine_dev_kernel(
    const float* proj,
    const ExpertSlots* slots,
    float* out,
    unsigned long long experts,
    unsigned long long hidden
) {
    experts_combine_body(proj, slots->refs, out, experts, hidden);
}

// One token's experts from the router's output (`moe_route_kernel`'s indices and weights, `top_k`
// of them, at most `EXPERTS_MAX`) and the slot tables of the three matrices (`[experts][2]`: the
// quants' byte offset and the scales' float offset of the matrix's slot, or `EXPERT_ABSENT`):
// the six offsets and the weight of each expert the Device holds, in expert order, which is
// the order the host's launch adds them in, and the list of those it does not hold. One warp.
extern "C" __global__ void experts_lookup_kernel(
    const int* indices,
    const float* weights,
    unsigned long long top_k,
    const unsigned long long* gate_slots,
    const unsigned long long* up_slots,
    const unsigned long long* down_slots,
    ExpertSlots* out
) {
    unsigned int lane = threadIdx.x;
    int expert = lane < top_k ? indices[lane] : -1;
    float weight = lane < top_k ? weights[lane] : 0.0f;
    bool routed = expert >= 0;
    // Every position of the launch starts empty.
    if (lane < top_k) {
        for (int i = 0; i < 6; i++) {
            out->refs.offsets[6 * lane + i] = EXPERT_ABSENT;
        }
        out->refs.weights[lane] = 0.0f;
    }
    __syncwarp();
    unsigned int place = 0;
    for (unsigned int j = 0; j < top_k; j++) {
        int other = __shfl_sync(0xffffffffu, expert, j);
        if (routed && other >= 0 && other < expert) {
            place++;
        }
    }
    bool missing = false;
    if (routed) {
        unsigned long long g0 = gate_slots[2 * (unsigned long long)expert];
        unsigned long long g1 = gate_slots[2 * (unsigned long long)expert + 1];
        unsigned long long u0 = up_slots[2 * (unsigned long long)expert];
        unsigned long long u1 = up_slots[2 * (unsigned long long)expert + 1];
        unsigned long long d0 = down_slots[2 * (unsigned long long)expert];
        unsigned long long d1 = down_slots[2 * (unsigned long long)expert + 1];
        if (g0 != EXPERT_ABSENT && u0 != EXPERT_ABSENT && d0 != EXPERT_ABSENT) {
            unsigned long long* at = out->refs.offsets + 6 * place;
            at[0] = g0;
            at[1] = g1;
            at[2] = u0;
            at[3] = u1;
            at[4] = d0;
            at[5] = d1;
            out->refs.weights[place] = weight;
        } else {
            missing = true;
        }
    }
    unsigned int below = (1u << lane) - 1u;
    unsigned int missed = __ballot_sync(0xffffffffu, missing);
    unsigned int routed_mask = __ballot_sync(0xffffffffu, routed);
    if (missing) {
        unsigned int at = __popc(missed & below);
        out->miss_expert[at] = expert;
        out->miss_weight[at] = weight;
    }
    if (routed) {
        out->chosen_expert[__popc(routed_mask & below)] = expert;
    }
    if (lane == 0) {
        out->chosen = __popc(routed_mask);
        out->missed = __popc(missed);
    }
}

// `gdn_project_kernel` for a weight row of a multiple of 8 values (`k`): a
// lane takes 8 weights at once (one 16-byte load, bf16 or f32) with their 8
// activations per row, and the loop is unrolled so that several loads are in
// flight. The scalar kernel reads 2 bytes a lane and waits for each, which a
// projection of one row over few columns (a gated residual's `[rank, 10240]`
// and `[4, 10240]` weights: a handful of warps in all) turned into 85 us of
// latency per projection, 33 ms a decode step over the 96 gated residuals.
extern "C" __global__ void gdn_project_wide_kernel(
    const float* __restrict__ a,
    const float* __restrict__ w,
    const unsigned short* __restrict__ w16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n
) {
    unsigned long long column = (unsigned long long)blockIdx.x * GDN_PROJECT_WARPS + threadIdx.y;
    unsigned long long first = (unsigned long long)blockIdx.y * GDN_PROJECT_ROWS;
    if (column >= n || first >= m) {
        return;
    }
    unsigned long long remaining = m - first;
    int rows = remaining < GDN_PROJECT_ROWS ? (int)remaining : GDN_PROJECT_ROWS;
    float acc[GDN_PROJECT_ROWS];
#pragma unroll
    for (int r = 0; r < GDN_PROJECT_ROWS; ++r) {
        acc[r] = 0.0f;
    }
    unsigned long long chunks = k / 8;
#pragma unroll 4
    for (unsigned long long c = threadIdx.x; c < chunks; c += 32) {
        float v[8];
        if (w16) {
            uint4 raw = *reinterpret_cast<const uint4*>(w16 + column * k + c * 8);
            v[0] = __uint_as_float(raw.x << 16);
            v[1] = __uint_as_float(raw.x & 0xFFFF0000u);
            v[2] = __uint_as_float(raw.y << 16);
            v[3] = __uint_as_float(raw.y & 0xFFFF0000u);
            v[4] = __uint_as_float(raw.z << 16);
            v[5] = __uint_as_float(raw.z & 0xFFFF0000u);
            v[6] = __uint_as_float(raw.w << 16);
            v[7] = __uint_as_float(raw.w & 0xFFFF0000u);
        } else {
            float4 lo = *reinterpret_cast<const float4*>(w + column * k + c * 8);
            float4 hi = *reinterpret_cast<const float4*>(w + column * k + c * 8 + 4);
            v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w;
            v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
        }
#pragma unroll
        for (int r = 0; r < GDN_PROJECT_ROWS; ++r) {
            if (r < rows) {
                const float4* row = reinterpret_cast<const float4*>(a + (first + r) * k + c * 8);
                float4 a0 = row[0];
                float4 a1 = row[1];
                acc[r] += a0.x * v[0] + a0.y * v[1] + a0.z * v[2] + a0.w * v[3]
                    + a1.x * v[4] + a1.y * v[5] + a1.z * v[6] + a1.w * v[7];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < GDN_PROJECT_ROWS; ++r) {
        float sum = acc[r];
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (threadIdx.x == 0 && r < rows) {
            out[(first + r) * n + column] = sum;
        }
    }
}

// ---- QSA token selection (`support-qwen38-flash-next`, design D7) ----
// The Reference is `magnetar_provider_api::operator_semantics::qsa_select`.
// Roundings follow its sequential f32 sums (`__fadd_rn`, `__fmul_rn`: no fused
// multiply-add), but `powf` and `sincosf` are the Device's, so the pooled
// keys can differ from the Reference's in the last bits: a selection can
// differ only between blocks whose scores agree that closely.

#define QSA_THREADS 256

// One block per complete block of `ratio` keys: their mean, normalized by its
// root mean square and `weight_offset + norm`, the first `rotary_dim` values
// rotated at the block's first position (pairs `(j, j + rotary_dim / 2)`).
extern "C" __global__ void qsa_block_keys_kernel(
    const float* keys,
    const float* norm,
    float* block_keys,
    unsigned long long ratio,
    unsigned long long dim,
    float epsilon,
    float weight_offset,
    float rope_base,
    unsigned long long rotary_dim
) {
    extern __shared__ float pooled[];
    __shared__ float inverse;
    unsigned long long block = blockIdx.x;
    for (unsigned long long d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned long long token = block * ratio; token < (block + 1) * ratio; token++) {
            sum = __fadd_rn(sum, keys[token * dim + d]);
        }
        pooled[d] = __fdiv_rn(sum, (float)ratio);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float squares = 0.0f;
        for (unsigned long long d = 0; d < dim; d++) {
            squares = __fadd_rn(squares, __fmul_rn(pooled[d], pooled[d]));
        }
        float mean = __fdiv_rn(squares, (float)dim);
        inverse = __frcp_rn(__fsqrt_rn(__fadd_rn(mean, epsilon)));
    }
    __syncthreads();
    for (unsigned long long d = threadIdx.x; d < dim; d += blockDim.x) {
        pooled[d] = __fmul_rn(pooled[d], __fmul_rn(inverse, __fadd_rn(weight_offset, norm[d])));
    }
    __syncthreads();
    unsigned long long half = rotary_dim / 2;
    float position = (float)(block * ratio);
    for (unsigned long long j = threadIdx.x; j < dim; j += blockDim.x) {
        float value = pooled[j];
        if (j < rotary_dim) {
            unsigned long long pair = j < half ? j : j - half;
            float step = 1.0f / powf(rope_base, (float)(2 * pair) / (float)rotary_dim);
            float sine, cosine;
            sincosf(__fmul_rn(position, step), &sine, &cosine);
            float first = pooled[pair];
            float second = pooled[pair + half];
            value = j < half ? __fsub_rn(__fmul_rn(first, cosine), __fmul_rn(second, sine))
                             : __fadd_rn(__fmul_rn(second, cosine), __fmul_rn(first, sine));
        }
        block_keys[block * dim + j] = value;
    }
}

// One block per query: the score of every complete block it sees (the sum
// over heads of `relu(q . key)`, times `scale`), the `kept_blocks` best (the
// lower block on a tie) and the tail's tokens, as ascending token positions
// padded with -1 to `slots`. Dynamic shared memory: the query row (`heads *
// dim` floats), then `max_blocks` scores, flags and offsets.
extern "C" __global__ void qsa_select_kernel(
    const float* queries,
    const float* block_keys,
    float* out,
    unsigned long long tokens,
    unsigned long long key_count,
    unsigned long long heads,
    unsigned long long dim,
    unsigned long long ratio,
    unsigned long long kept_blocks,
    unsigned long long slots,
    float scale,
    unsigned long long max_blocks
) {
    extern __shared__ float shared[];
    float* q = shared;
    float* scores = q + heads * dim;
    int* flags = reinterpret_cast<int*>(scores + max_blocks);
    int* offsets = flags + max_blocks;
    unsigned long long query = blockIdx.x;
    unsigned long long visible = key_count - tokens + query + 1;
    unsigned long long complete = visible / ratio;
    for (unsigned long long i = threadIdx.x; i < heads * dim; i += blockDim.x) {
        q[i] = queries[query * heads * dim + i];
    }
    __syncthreads();
    for (unsigned long long b = threadIdx.x; b < complete; b += blockDim.x) {
        const float* key = block_keys + b * dim;
        float score = 0.0f;
        for (unsigned long long h = 0; h < heads; h++) {
            float dot = 0.0f;
            for (unsigned long long d = 0; d < dim; d++) {
                dot = __fadd_rn(dot, __fmul_rn(q[h * dim + d], key[d]));
            }
            score = __fadd_rn(score, fmaxf(dot, 0.0f));
        }
        scores[b] = __fmul_rn(score, scale);
    }
    __syncthreads();
    for (unsigned long long b = threadIdx.x; b < complete; b += blockDim.x) {
        float mine = scores[b];
        unsigned long long rank = 0;
        for (unsigned long long other = 0; other < complete; other++) {
            float theirs = scores[other];
            rank += (theirs > mine || (theirs == mine && other < b)) ? 1 : 0;
        }
        flags[b] = rank < kept_blocks ? 1 : 0;
    }
    __syncthreads();
    __shared__ int kept;
    if (threadIdx.x == 0) {
        int count = 0;
        for (unsigned long long b = 0; b < complete; b++) {
            offsets[b] = count;
            count += flags[b];
        }
        kept = count;
    }
    __syncthreads();
    float* row = out + query * slots;
    for (unsigned long long b = threadIdx.x; b < complete; b += blockDim.x) {
        if (flags[b]) {
            for (unsigned long long t = 0; t < ratio; t++) {
                row[(unsigned long long)offsets[b] * ratio + t] = (float)(b * ratio + t);
            }
        }
    }
    unsigned long long used = (unsigned long long)kept * ratio;
    for (unsigned long long t = complete * ratio + threadIdx.x; t < visible; t += blockDim.x) {
        row[used + (t - complete * ratio)] = (float)t;
    }
    unsigned long long total = used + (visible - complete * ratio);
    for (unsigned long long i = total + threadIdx.x; i < slots; i += blockDim.x) {
        row[i] = -1.0f;
    }
}

// `out[c, r] = w[r, c]` for a `[rows, cols]` weight, f32 or bfloat16 bits
// (`w16`): the `[k, n]` layout a Tensor Core matmul reads, from the `[n, k]`
// checkpoint order of a projection. One thread an element; the weights it
// serves are a few MB, so the strided write costs microseconds.
extern "C" __global__ void transpose_to_f32_kernel(
    const float* w,
    const unsigned short* w16,
    float* out,
    unsigned long long rows,
    unsigned long long cols
) {
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) {
        return;
    }
    unsigned long long row = idx / cols;
    unsigned long long col = idx % cols;
    out[col * rows + row] = w16 ? bf16_bits_to_float(w16[idx]) : w[idx];
}

// `transpose_to_f32_kernel` for a compact weight that stays bfloat16: `w`
// (`rows x cols`) as `out` (`cols x rows`), through a 32 x 32 tile so both the
// read and the write are coalesced. Launched as a grid of
// (ceil(cols / 32), ceil(rows / 32)) blocks of 32 x 8 threads.
extern "C" __global__ void transpose_bf16_kernel(
    const unsigned short* w,
    unsigned short* out,
    unsigned long long rows,
    unsigned long long cols
) {
    __shared__ unsigned short tile[32][33];
    unsigned long long col0 = (unsigned long long)blockIdx.x * 32;
    unsigned long long row0 = (unsigned long long)blockIdx.y * 32;
    for (int i = threadIdx.y; i < 32; i += 8) {
        unsigned long long r = row0 + i;
        unsigned long long c = col0 + threadIdx.x;
        if (r < rows && c < cols) {
            tile[i][threadIdx.x] = w[r * cols + c];
        }
    }
    __syncthreads();
    for (int i = threadIdx.y; i < 32; i += 8) {
        unsigned long long c = col0 + i;
        unsigned long long r = row0 + threadIdx.x;
        if (c < cols && r < rows) {
            out[c * rows + r] = tile[threadIdx.x][i];
        }
    }
}

// ONE_ROW_MEASURE: copies for a timing, not for use.
extern "C" __global__ void q8_matmul_rows_r1c1(
    const float* a,
    const signed char* quants,
    const float* scales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col = (unsigned long long)blockIdx.x * blockDim.y + threadIdx.y;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int lane = threadIdx.x;
    const signed char* w = quants + col * k;
    const float* w_scales = scales + col * (k >> 5);
    float acc[1];
#pragma unroll
    for (int r = 0; r < 1; r++) {
        acc[r] = 0.0f;
    }
    // Each step covers 512 quants: sixteen blocks, two lanes per block.
    for (unsigned long long i = (unsigned long long)lane * Q8_LANE_QUANTS; i < k;
         i += Q8_WARP_QUANTS) {
        int4 q = *reinterpret_cast<const int4*>(w + i);
        float d = w_scales[i >> 5];
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                acc[r] += d * q8_dot16(q, a + (first_row + r) * k + i);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
        float sum = acc[r];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0 && r < (int)rows) {
            unsigned long long row = first_row + r;
            store_packed_sum(out, row, col, n, sum, addend, addend_mode);
        }
    }
}

extern "C" __global__ void q4k_matmul_rows_r1c1(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 1;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)1, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[1][1];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        int4 packed[1];
        Q4kScales scales[1];
#pragma unroll
        for (int c = 0; c < 1; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            const unsigned char* block =
                blocks + ((col0 + column) * super_blocks + sb) * Q4K_BLOCK_BYTES;
            packed[c] = *reinterpret_cast<const int4*>(block + 16 + 32 * chunk + offset);
            scales[c] = q4k_chunk_scales(block, chunk);
        }
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float dot_lo[1], dot_hi[1];
#pragma unroll
                for (int c = 0; c < 1; c++) {
                    dot_lo[c] = 0.0f;
                    dot_hi[c] = 0.0f;
                }
                float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    float4 lo = *reinterpret_cast<const float4*>(x + j);
                    float4 hi = *reinterpret_cast<const float4*>(x + 32 + j);
                    sum_lo += lo.x + lo.y + lo.z + lo.w;
                    sum_hi += hi.x + hi.y + hi.z + hi.w;
#pragma unroll
                    for (int c = 0; c < 1; c++) {
                        float4 ql, qh;
                        nibbles_f32(reinterpret_cast<const unsigned int*>(&packed[c])[j / 4], &ql, &qh);
                        dot_lo[c] += lo.x * ql.x + lo.y * ql.y + lo.z * ql.z + lo.w * ql.w;
                        dot_hi[c] += hi.x * qh.x + hi.y * qh.y + hi.z * qh.z + hi.w * qh.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < 1; c++) {
                    acc[r][c] += scales[c].d_lo * dot_lo[c] - scales[c].m_lo * sum_lo
                        + scales[c].d_hi * dot_hi[c] - scales[c].m_hi * sum_hi;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void q6k_matmul_rows_r1c1(
    const float* a,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 1;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)1, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q6K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int l0 = 8 * (part % 4);
    float acc[1][1];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        uint2 low_a[1], low_b[1], high[1];
        float scale[1][4];
#pragma unroll
        for (int c = 0; c < 1; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            const unsigned char* block = blocks + index * Q6K_BLOCK_BYTES;
            low_a[c] = *reinterpret_cast<const uint2*>(block + 64 * h + l0);
            low_b[c] = *reinterpret_cast<const uint2*>(block + 64 * h + 32 + l0);
            high[c] = *reinterpret_cast<const uint2*>(block + 128 + 32 * h + l0);
            float block_d = d[index];
            const signed char* sc =
                reinterpret_cast<const signed char*>(block + 192 + 8 * h + l0 / 16);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                scale[c][g] = block_d * (float)sc[2 * g];
            }
        }
        unsigned long long base = sb * Q6K_BLOCK_VALUES + 128 * h + l0;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float xs[4][8];
                float sums[4];
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    float4 v0 = *reinterpret_cast<const float4*>(x + 32 * g);
                    float4 v1 = *reinterpret_cast<const float4*>(x + 32 * g + 4);
                    xs[g][0] = v0.x; xs[g][1] = v0.y; xs[g][2] = v0.z; xs[g][3] = v0.w;
                    xs[g][4] = v1.x; xs[g][5] = v1.y; xs[g][6] = v1.z; xs[g][7] = v1.w;
                    sums[g] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
                }
#pragma unroll
                for (int c = 0; c < 1; c++) {
                    const unsigned int* wa = reinterpret_cast<const unsigned int*>(&low_a[c]);
                    const unsigned int* wb = reinterpret_cast<const unsigned int*>(&low_b[c]);
                    const unsigned int* wh = reinterpret_cast<const unsigned int*>(&high[c]);
                    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        // Each byte's bit pair for run `g` moved to its bits 4-5
                        // (a pair that leaves its byte is masked off).
                        unsigned int a4 = wa[i / 4], b4 = wb[i / 4], h4 = wh[i / 4];
                        float4 q0 = low_bits_f32<0x3Fu>(nibble_and_high(a4, h4 << 4, 0x0F0F0F0Fu));
                        float4 q1 = low_bits_f32<0x3Fu>(nibble_and_high(b4, h4 << 2, 0x0F0F0F0Fu));
                        float4 q2 = low_bits_f32<0x3Fu>(nibble_and_high(a4 >> 4, h4, 0x0F0F0F0Fu));
                        float4 q3 = low_bits_f32<0x3Fu>(nibble_and_high(b4 >> 4, h4 >> 2, 0x0F0F0F0Fu));
                        add_products(dot[0], xs[0] + i, q0);
                        add_products(dot[1], xs[1] + i, q1);
                        add_products(dot[2], xs[2] + i, q2);
                        add_products(dot[3], xs[3] + i, q3);
                    }
                    float total = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        total += scale[c][g] * (dot[g] - 32.0f * sums[g]);
                    }
                    acc[r][c] += total;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

__device__ __forceinline__ void q5k_store_r1c1(
    float (*acc)[1],
    float* out,
    unsigned long long first_row,
    unsigned long long col0,
    unsigned int rows,
    unsigned int cols,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (threadIdx.x == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void q5k_matmul_rows_r1c1(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 1;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)1, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[1][1];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
#pragma unroll
                for (int c = 0; c < 1; c++) {
                    unsigned int column = (unsigned int)c < cols ? c : 0;
                    const unsigned char* block =
                        blocks + ((col0 + column) * super_blocks + sb) * Q5K_BLOCK_BYTES;
                    acc[r][c] += q5k_lane_dot(block, chunk, offset, x);
                }
            }
        }
    }
    q5k_store_r1c1(acc, out, first_row, col0, rows, cols, n, addend, addend_mode);
}

template <bool TABLE>
__device__ __forceinline__ void iq4_matmul_rows_r1c1_body(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 1;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)1, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc[1][1];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long u = 0; u < runs; u += 32) {
        Iq4Words words[1];
#pragma unroll
        for (int c = 0; c < 1; c++) {
            unsigned long long first = (col0 + ((unsigned int)c < cols ? c : 0)) * runs + u;
            words[c] = iq4_read_words(format, qs, subscales, dscales, first, lane, runs - u);
        }
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + u * 32;
#pragma unroll
                for (int c = 0; c < 1; c++) {
                    acc[r][c] += iq4_words_dot<TABLE>(words[c], x, lane, runs - u);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 1; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                store_packed_sum(out, first_row + r, col0 + c, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void iq4_matmul_rows_r1c1(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    if (format >= Q4_0_FORMAT) {
        iq4_matmul_rows_r1c1_body<false>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    } else {
        iq4_matmul_rows_r1c1_body<true>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    }
}

extern "C" __global__ void q4k_matmul_rows_r1c2(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 2;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)2, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[1][2];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        int4 packed[2];
        Q4kScales scales[2];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            const unsigned char* block =
                blocks + ((col0 + column) * super_blocks + sb) * Q4K_BLOCK_BYTES;
            packed[c] = *reinterpret_cast<const int4*>(block + 16 + 32 * chunk + offset);
            scales[c] = q4k_chunk_scales(block, chunk);
        }
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float dot_lo[2], dot_hi[2];
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    dot_lo[c] = 0.0f;
                    dot_hi[c] = 0.0f;
                }
                float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    float4 lo = *reinterpret_cast<const float4*>(x + j);
                    float4 hi = *reinterpret_cast<const float4*>(x + 32 + j);
                    sum_lo += lo.x + lo.y + lo.z + lo.w;
                    sum_hi += hi.x + hi.y + hi.z + hi.w;
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        float4 ql, qh;
                        nibbles_f32(reinterpret_cast<const unsigned int*>(&packed[c])[j / 4], &ql, &qh);
                        dot_lo[c] += lo.x * ql.x + lo.y * ql.y + lo.z * ql.z + lo.w * ql.w;
                        dot_hi[c] += hi.x * qh.x + hi.y * qh.y + hi.z * qh.z + hi.w * qh.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    acc[r][c] += scales[c].d_lo * dot_lo[c] - scales[c].m_lo * sum_lo
                        + scales[c].d_hi * dot_hi[c] - scales[c].m_hi * sum_hi;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void q6k_matmul_rows_r1c2(
    const float* a,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 2;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)2, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q6K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int l0 = 8 * (part % 4);
    float acc[1][2];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        uint2 low_a[2], low_b[2], high[2];
        float scale[2][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            const unsigned char* block = blocks + index * Q6K_BLOCK_BYTES;
            low_a[c] = *reinterpret_cast<const uint2*>(block + 64 * h + l0);
            low_b[c] = *reinterpret_cast<const uint2*>(block + 64 * h + 32 + l0);
            high[c] = *reinterpret_cast<const uint2*>(block + 128 + 32 * h + l0);
            float block_d = d[index];
            const signed char* sc =
                reinterpret_cast<const signed char*>(block + 192 + 8 * h + l0 / 16);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                scale[c][g] = block_d * (float)sc[2 * g];
            }
        }
        unsigned long long base = sb * Q6K_BLOCK_VALUES + 128 * h + l0;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float xs[4][8];
                float sums[4];
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    float4 v0 = *reinterpret_cast<const float4*>(x + 32 * g);
                    float4 v1 = *reinterpret_cast<const float4*>(x + 32 * g + 4);
                    xs[g][0] = v0.x; xs[g][1] = v0.y; xs[g][2] = v0.z; xs[g][3] = v0.w;
                    xs[g][4] = v1.x; xs[g][5] = v1.y; xs[g][6] = v1.z; xs[g][7] = v1.w;
                    sums[g] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
                }
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const unsigned int* wa = reinterpret_cast<const unsigned int*>(&low_a[c]);
                    const unsigned int* wb = reinterpret_cast<const unsigned int*>(&low_b[c]);
                    const unsigned int* wh = reinterpret_cast<const unsigned int*>(&high[c]);
                    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        // Each byte's bit pair for run `g` moved to its bits 4-5
                        // (a pair that leaves its byte is masked off).
                        unsigned int a4 = wa[i / 4], b4 = wb[i / 4], h4 = wh[i / 4];
                        float4 q0 = low_bits_f32<0x3Fu>(nibble_and_high(a4, h4 << 4, 0x0F0F0F0Fu));
                        float4 q1 = low_bits_f32<0x3Fu>(nibble_and_high(b4, h4 << 2, 0x0F0F0F0Fu));
                        float4 q2 = low_bits_f32<0x3Fu>(nibble_and_high(a4 >> 4, h4, 0x0F0F0F0Fu));
                        float4 q3 = low_bits_f32<0x3Fu>(nibble_and_high(b4 >> 4, h4 >> 2, 0x0F0F0F0Fu));
                        add_products(dot[0], xs[0] + i, q0);
                        add_products(dot[1], xs[1] + i, q1);
                        add_products(dot[2], xs[2] + i, q2);
                        add_products(dot[3], xs[3] + i, q3);
                    }
                    float total = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        total += scale[c][g] * (dot[g] - 32.0f * sums[g]);
                    }
                    acc[r][c] += total;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

__device__ __forceinline__ void q5k_store_r1c2(
    float (*acc)[2],
    float* out,
    unsigned long long first_row,
    unsigned long long col0,
    unsigned int rows,
    unsigned int cols,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (threadIdx.x == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void q5k_matmul_rows_r1c2(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 2;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)2, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[1][2];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    unsigned int column = (unsigned int)c < cols ? c : 0;
                    const unsigned char* block =
                        blocks + ((col0 + column) * super_blocks + sb) * Q5K_BLOCK_BYTES;
                    acc[r][c] += q5k_lane_dot(block, chunk, offset, x);
                }
            }
        }
    }
    q5k_store_r1c2(acc, out, first_row, col0, rows, cols, n, addend, addend_mode);
}

template <bool TABLE>
__device__ __forceinline__ void iq4_matmul_rows_r1c2_body(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 2;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)2, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc[1][2];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long u = 0; u < runs; u += 32) {
        Iq4Words words[2];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            unsigned long long first = (col0 + ((unsigned int)c < cols ? c : 0)) * runs + u;
            words[c] = iq4_read_words(format, qs, subscales, dscales, first, lane, runs - u);
        }
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + u * 32;
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    acc[r][c] += iq4_words_dot<TABLE>(words[c], x, lane, runs - u);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 2; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                store_packed_sum(out, first_row + r, col0 + c, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void iq4_matmul_rows_r1c2(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    if (format >= Q4_0_FORMAT) {
        iq4_matmul_rows_r1c2_body<false>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    } else {
        iq4_matmul_rows_r1c2_body<true>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    }
}

extern "C" __global__ void q4k_matmul_rows_r1c4(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 4;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)4, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[1][4];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        int4 packed[4];
        Q4kScales scales[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            const unsigned char* block =
                blocks + ((col0 + column) * super_blocks + sb) * Q4K_BLOCK_BYTES;
            packed[c] = *reinterpret_cast<const int4*>(block + 16 + 32 * chunk + offset);
            scales[c] = q4k_chunk_scales(block, chunk);
        }
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float dot_lo[4], dot_hi[4];
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    dot_lo[c] = 0.0f;
                    dot_hi[c] = 0.0f;
                }
                float sum_lo = 0.0f, sum_hi = 0.0f;
#pragma unroll
                for (int j = 0; j < 16; j += 4) {
                    float4 lo = *reinterpret_cast<const float4*>(x + j);
                    float4 hi = *reinterpret_cast<const float4*>(x + 32 + j);
                    sum_lo += lo.x + lo.y + lo.z + lo.w;
                    sum_hi += hi.x + hi.y + hi.z + hi.w;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        float4 ql, qh;
                        nibbles_f32(reinterpret_cast<const unsigned int*>(&packed[c])[j / 4], &ql, &qh);
                        dot_lo[c] += lo.x * ql.x + lo.y * ql.y + lo.z * ql.z + lo.w * ql.w;
                        dot_hi[c] += hi.x * qh.x + hi.y * qh.y + hi.z * qh.z + hi.w * qh.w;
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    acc[r][c] += scales[c].d_lo * dot_lo[c] - scales[c].m_lo * sum_lo
                        + scales[c].d_hi * dot_hi[c] - scales[c].m_hi * sum_hi;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void q6k_matmul_rows_r1c4(
    const float* a,
    const unsigned char* blocks,
    const float* d,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 4;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)4, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q6K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int h = part / 4;
    unsigned int l0 = 8 * (part % 4);
    float acc[1][4];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        uint2 low_a[4], low_b[4], high[4];
        float scale[4][4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            unsigned int column = (unsigned int)c < cols ? c : 0;
            unsigned long long index = (col0 + column) * super_blocks + sb;
            const unsigned char* block = blocks + index * Q6K_BLOCK_BYTES;
            low_a[c] = *reinterpret_cast<const uint2*>(block + 64 * h + l0);
            low_b[c] = *reinterpret_cast<const uint2*>(block + 64 * h + 32 + l0);
            high[c] = *reinterpret_cast<const uint2*>(block + 128 + 32 * h + l0);
            float block_d = d[index];
            const signed char* sc =
                reinterpret_cast<const signed char*>(block + 192 + 8 * h + l0 / 16);
#pragma unroll
            for (int g = 0; g < 4; g++) {
                scale[c][g] = block_d * (float)sc[2 * g];
            }
        }
        unsigned long long base = sb * Q6K_BLOCK_VALUES + 128 * h + l0;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
                float xs[4][8];
                float sums[4];
#pragma unroll
                for (int g = 0; g < 4; g++) {
                    float4 v0 = *reinterpret_cast<const float4*>(x + 32 * g);
                    float4 v1 = *reinterpret_cast<const float4*>(x + 32 * g + 4);
                    xs[g][0] = v0.x; xs[g][1] = v0.y; xs[g][2] = v0.z; xs[g][3] = v0.w;
                    xs[g][4] = v1.x; xs[g][5] = v1.y; xs[g][6] = v1.z; xs[g][7] = v1.w;
                    sums[g] = (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w);
                }
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const unsigned int* wa = reinterpret_cast<const unsigned int*>(&low_a[c]);
                    const unsigned int* wb = reinterpret_cast<const unsigned int*>(&low_b[c]);
                    const unsigned int* wh = reinterpret_cast<const unsigned int*>(&high[c]);
                    float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        // Each byte's bit pair for run `g` moved to its bits 4-5
                        // (a pair that leaves its byte is masked off).
                        unsigned int a4 = wa[i / 4], b4 = wb[i / 4], h4 = wh[i / 4];
                        float4 q0 = low_bits_f32<0x3Fu>(nibble_and_high(a4, h4 << 4, 0x0F0F0F0Fu));
                        float4 q1 = low_bits_f32<0x3Fu>(nibble_and_high(b4, h4 << 2, 0x0F0F0F0Fu));
                        float4 q2 = low_bits_f32<0x3Fu>(nibble_and_high(a4 >> 4, h4, 0x0F0F0F0Fu));
                        float4 q3 = low_bits_f32<0x3Fu>(nibble_and_high(b4 >> 4, h4 >> 2, 0x0F0F0F0Fu));
                        add_products(dot[0], xs[0] + i, q0);
                        add_products(dot[1], xs[1] + i, q1);
                        add_products(dot[2], xs[2] + i, q2);
                        add_products(dot[3], xs[3] + i, q3);
                    }
                    float total = 0.0f;
#pragma unroll
                    for (int g = 0; g < 4; g++) {
                        total += scale[c][g] * (dot[g] - 32.0f * sums[g]);
                    }
                    acc[r][c] += total;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

__device__ __forceinline__ void q5k_store_r1c4(
    float (*acc)[4],
    float* out,
    unsigned long long first_row,
    unsigned long long col0,
    unsigned int rows,
    unsigned int cols,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset_ = 16; offset_ > 0; offset_ >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
            }
            if (threadIdx.x == 0 && r < (int)rows && (unsigned int)c < cols) {
                unsigned long long row = first_row + r;
                unsigned long long col = col0 + c;
                store_packed_sum(out, row, col, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void q5k_matmul_rows_r1c4(
    const float* a,
    const unsigned char* blocks,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 4;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)4, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    unsigned int part = lane % 8;
    unsigned int chunk = part / 2;
    unsigned int offset = 16 * (part % 2);
    float acc[1][4];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long sb = lane / 8; sb < super_blocks; sb += 4) {
        unsigned long long base = sb * Q4K_BLOCK_VALUES + 64 * chunk + offset;
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + base;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    unsigned int column = (unsigned int)c < cols ? c : 0;
                    const unsigned char* block =
                        blocks + ((col0 + column) * super_blocks + sb) * Q5K_BLOCK_BYTES;
                    acc[r][c] += q5k_lane_dot(block, chunk, offset, x);
                }
            }
        }
    }
    q5k_store_r1c4(acc, out, first_row, col0, rows, cols, n, addend, addend_mode);
}

template <bool TABLE>
__device__ __forceinline__ void iq4_matmul_rows_r1c4_body(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
    unsigned long long col0 =
        ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * 4;
    unsigned long long first_row = (unsigned long long)blockIdx.y * 1;
    if (col0 >= n || first_row >= m) {
        return;
    }
    unsigned int rows = (unsigned int)min((unsigned long long)1, m - first_row);
    unsigned int cols = (unsigned int)min((unsigned long long)4, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long runs = k / 32;
    float acc[1][4];
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            acc[r][c] = 0.0f;
        }
    }
    for (unsigned long long u = 0; u < runs; u += 32) {
        Iq4Words words[4];
#pragma unroll
        for (int c = 0; c < 4; c++) {
            unsigned long long first = (col0 + ((unsigned int)c < cols ? c : 0)) * runs + u;
            words[c] = iq4_read_words(format, qs, subscales, dscales, first, lane, runs - u);
        }
#pragma unroll
        for (int r = 0; r < 1; r++) {
            if (r < (int)rows) {
                const float* x = a + (first_row + r) * k + u * 32;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    acc[r][c] += iq4_words_dot<TABLE>(words[c], x, lane, runs - u);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 1; r++) {
#pragma unroll
        for (int c = 0; c < 4; c++) {
            float sum = acc[r][c];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0 && r < (int)rows && (unsigned int)c < cols) {
                store_packed_sum(out, first_row + r, col0 + c, n, sum, addend, addend_mode);
            }
        }
    }
}

extern "C" __global__ void iq4_matmul_rows_r1c4(
    int format,
    const float* a,
    const unsigned char* qs,
    const signed char* subscales,
    const float* dscales,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
,
    // replay-bucketed-prefill: trailing padding rows a replayed prefill
    // skips (null outside such a capture).
    const unsigned long long* skipped_rows) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    if (format >= Q4_0_FORMAT) {
        iq4_matmul_rows_r1c4_body<false>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    } else {
        iq4_matmul_rows_r1c4_body<true>(
            format, a, qs, subscales, dscales, out, m, k, n, addend, addend_mode);
    }
}


// `Q4_K`, one row, a lane's four words taken from SPREAD chunks.
template <int COLS, int SPREAD>
__device__ __forceinline__ void q4k_spread(
    const float* a, const unsigned char* blocks, float* out, unsigned long long k,
    unsigned long long n, const float* addend, int addend_mode
) {
    unsigned long long col0 = ((unsigned long long)blockIdx.x * blockDim.y + threadIdx.y) * COLS;
    if (col0 >= n) return;
    unsigned int cols = (unsigned int)min((unsigned long long)COLS, n - col0);
    unsigned int lane = threadIdx.x;
    unsigned long long super_blocks = k / Q4K_BLOCK_VALUES;
    float acc[COLS];
#pragma unroll
    for (int c = 0; c < COLS; c++) acc[c] = 0.0f;
    for (unsigned long long s0 = 0; s0 < super_blocks; s0 += 4) {
        unsigned int word[COLS][4];
        Q4kScales scales[COLS][SPREAD];
#pragma unroll
        for (int c = 0; c < COLS; c++) {
            const unsigned char* column =
                blocks + (col0 + ((unsigned int)c < cols ? c : 0)) * super_blocks * Q4K_BLOCK_BYTES;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned long long sb = s0 + (SPREAD == 4 ? i : lane / 8);
                unsigned int chunk = SPREAD == 4 ? lane / 8 : 2 * ((lane % 8) / 4) + i / 2;
                unsigned int w = SPREAD == 4 ? lane % 8 : lane % 4 + 4 * (i % 2);
                if (sb >= super_blocks) sb = 0;
                const unsigned char* block = column + sb * Q4K_BLOCK_BYTES;
                word[c][i] = reinterpret_cast<const unsigned int*>(block + 16 + 32 * chunk)[w];
                if (SPREAD == 4 || i % 2 == 0) {
                    scales[c][SPREAD == 4 ? i : i / 2] = q4k_chunk_scales(block, chunk);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned long long sb = s0 + (SPREAD == 4 ? i : lane / 8);
            unsigned int chunk = SPREAD == 4 ? lane / 8 : 2 * ((lane % 8) / 4) + i / 2;
            unsigned int w = SPREAD == 4 ? lane % 8 : lane % 4 + 4 * (i % 2);
            bool inside = sb < super_blocks;
            const float* x = a + (inside ? sb : 0) * Q4K_BLOCK_VALUES + 64 * chunk + 4 * w;
            float4 lo = *reinterpret_cast<const float4*>(x);
            float4 hi = *reinterpret_cast<const float4*>(x + 32);
            float sum_lo = lo.x + lo.y + lo.z + lo.w, sum_hi = hi.x + hi.y + hi.z + hi.w;
#pragma unroll
            for (int c = 0; c < COLS; c++) {
                float4 ql, qh;
                nibbles_f32(word[c][i], &ql, &qh);
                const Q4kScales& t = scales[c][SPREAD == 4 ? i : i / 2];
                float dot_lo = lo.x * ql.x + lo.y * ql.y + lo.z * ql.z + lo.w * ql.w;
                float dot_hi = hi.x * qh.x + hi.y * qh.y + hi.z * qh.z + hi.w * qh.w;
                float v = t.d_lo * dot_lo - t.m_lo * sum_lo + t.d_hi * dot_hi - t.m_hi * sum_hi;
                acc[c] += inside ? v : 0.0f;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < COLS; c++) {
        float sum = acc[c];
#pragma unroll
        for (int offset_ = 16; offset_ > 0; offset_ >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, offset_);
        if (lane == 0 && (unsigned int)c < cols) store_packed_sum(out, 0, col0 + c, n, sum, addend, addend_mode);
    }
}
extern "C" __global__ void q4k_matmul_rows_r1c1s2(
    const float* a, const unsigned char* blocks, float* out, unsigned long long m,
    unsigned long long k, unsigned long long n, const float* addend, int addend_mode,
    const unsigned long long* skipped_rows
) {
    q4k_spread<1, 2>(a, blocks, out, k, n, addend, addend_mode);
}

extern "C" __global__ void q4k_matmul_rows_r1c1s4(
    const float* a, const unsigned char* blocks, float* out, unsigned long long m,
    unsigned long long k, unsigned long long n, const float* addend, int addend_mode,
    const unsigned long long* skipped_rows
) {
    q4k_spread<1, 4>(a, blocks, out, k, n, addend, addend_mode);
}

extern "C" __global__ void q4k_matmul_rows_r1c2s2(
    const float* a, const unsigned char* blocks, float* out, unsigned long long m,
    unsigned long long k, unsigned long long n, const float* addend, int addend_mode,
    const unsigned long long* skipped_rows
) {
    q4k_spread<2, 2>(a, blocks, out, k, n, addend, addend_mode);
}

extern "C" __global__ void q4k_matmul_rows_r1c2s4(
    const float* a, const unsigned char* blocks, float* out, unsigned long long m,
    unsigned long long k, unsigned long long n, const float* addend, int addend_mode,
    const unsigned long long* skipped_rows
) {
    q4k_spread<2, 4>(a, blocks, out, k, n, addend, addend_mode);
}

extern "C" __global__ void q4k_matmul_rows_r1c4s2(
    const float* a, const unsigned char* blocks, float* out, unsigned long long m,
    unsigned long long k, unsigned long long n, const float* addend, int addend_mode,
    const unsigned long long* skipped_rows
) {
    q4k_spread<4, 2>(a, blocks, out, k, n, addend, addend_mode);
}

extern "C" __global__ void q4k_matmul_rows_r1c4s4(
    const float* a, const unsigned char* blocks, float* out, unsigned long long m,
    unsigned long long k, unsigned long long n, const float* addend, int addend_mode,
    const unsigned long long* skipped_rows
) {
    q4k_spread<4, 4>(a, blocks, out, k, n, addend, addend_mode);
}

