// The grouped decode attention over f32 rows as it was before its chunks were
// staged as stored (`attention_split_gqa_body` at commit 2738eea, unchanged).
// Compiled by the tests only: the Kernels that replaced it must give its values
// bit for bit
// (`grouped_decode_attention_equals_the_kernel_it_replaced_bit_for_bit`).
__device__ __forceinline__ float neg_inf() {
    return __int_as_float(0xff800000);
}

#define ATTENTION_GQA_MAX_GROUP 8
#define ATTENTION_GQA_THREADS 128
template <int D, int KEYS>
__device__ __forceinline__ void attention_split_gqa_body(
    const float* q,
    const float* k,
    const float* v,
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
    // K rows padded to D + 4 floats: whole float4s, and the eight threads
    // of each quarter-warp phase of a float4 load read distinct banks.
    // The weights are key-major, the group's heads contiguous, so a thread
    // loads four heads' weights of a key at once
    // (`speed-up-decode-attention-on-codes`, decision 5).
    __shared__ __align__(16) float k_s[KEYS][D + 4];
    __shared__ __align__(16) float v_s[KEYS][D];
    __shared__ __align__(16) float q_s[ATTENTION_GQA_MAX_GROUP][D];
    __shared__ __align__(16) float p_s[KEYS][ATTENTION_GQA_MAX_GROUP];
    __shared__ float stats[ATTENTION_GQA_MAX_GROUP][2];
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

    // Stage K, V (rows past `count` as zeros) and the group's queries. The
    // loop has a fixed trip count and is unrolled in batches, so each
    // thread has several loads in flight instead of one at a time.
    const float* k_base = k + first * kv_model_dim + kv_offset;
    const float* v_base = v + first * kv_model_dim + kv_offset;
#pragma unroll 8
    for (unsigned int it = 0; it < KEYS * D / ATTENTION_GQA_THREADS; it++) {
        unsigned int e = tid + it * ATTENTION_GQA_THREADS;
        unsigned int r = e / D;
        unsigned int d = e % D;
        bool present = r < count;
        unsigned long long index = (unsigned long long)r * kv_model_dim + d;
        k_s[r][d] = present ? k_base[index] : 0.0f;
        v_s[r][d] = present ? v_base[index] : 0.0f;
    }
    for (unsigned int e = tid; e < group * D; e += ATTENTION_GQA_THREADS) {
        q_s[e / D][e % D] = q[first_head * D + e];
    }
    __syncthreads();

    // Scores: thread (j, h) takes key j against SCORE_HEADS heads from
    // h * SCORE_HEADS on, each float4 of the key's row feeding every head
    // (a warp's threads share their heads, so the queries' loads are
    // broadcasts). Each dot product is summed in the order of the
    // dimensions, as one thread per (head, key) did.
    constexpr int SCORE_HEADS = ATTENTION_GQA_MAX_GROUP * KEYS / ATTENTION_GQA_THREADS;
    {
        unsigned int j = tid % KEYS;
        unsigned int first_score_head = (tid / KEYS) * SCORE_HEADS;
        float dot[SCORE_HEADS];
#pragma unroll
        for (int h = 0; h < SCORE_HEADS; h++) {
            dot[h] = 0.0f;
        }
        const float4* k_row = (const float4*)k_s[j];
#pragma unroll 4
        for (int c = 0; c < D / 4; c++) {
            float4 key = k_row[c];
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
    // heads from h * VALUE_HEADS on, each V value feeding every head and
    // each float4 of weights four heads. Summed in key order, as one thread
    // per (head, coordinate) did.
    constexpr int VALUE_HEADS = ATTENTION_GQA_MAX_GROUP * D / ATTENTION_GQA_THREADS;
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
            float value = v_s[j][d];
#pragma unroll
            for (int h4 = 0; h4 < VALUE_HEADS / 4; h4++) {
                float4 weight = ((const float4*)p_s[j])[first_value_head / 4 + h4];
                acc[4 * h4] = fmaf(weight.x, value, acc[4 * h4]);
                acc[4 * h4 + 1] = fmaf(weight.y, value, acc[4 * h4 + 1]);
                acc[4 * h4 + 2] = fmaf(weight.z, value, acc[4 * h4 + 2]);
                acc[4 * h4 + 3] = fmaf(weight.w, value, acc[4 * h4 + 3]);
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

#define REPLACED_KERNEL(KERNEL, D, KEYS)                                          \
extern "C" __global__ void KERNEL(                                                \
    const float* q, const float* k, const float* v, float* partial,               \
    unsigned long long kv_seq_len, unsigned long long head_count,                \
    unsigned long long kv_head_count, unsigned long long kv_model_dim,           \
    int causal, long long window_size, unsigned long long query_position_offset, \
    unsigned long long chunks, const unsigned long long* step_offset,            \
    float score_scale) {                                                          \
    attention_split_gqa_body<D, KEYS>(q, k, v, partial, kv_seq_len, head_count,   \
        kv_head_count, kv_model_dim, causal, window_size, query_position_offset,  \
        chunks, step_offset, score_scale);                                        \
}
REPLACED_KERNEL(replaced_split_gqa_kernel, 64, 64)
REPLACED_KERNEL(replaced_split_gqa128_kernel, 128, 32)
