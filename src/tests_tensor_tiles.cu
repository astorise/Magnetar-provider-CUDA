// Tensor Core matmuls for prompts of few rows (`mma.sync` bfloat16, f32
// accumulation), in one of several shapes: blocks of TT_ROWS x TT_COLUMNS
// outputs whose inners are shared between TT_SLICES groups of warps, each
// tile loaded TT_STAGES - 1 steps ahead. Compiled once per shape.
//
// `a` comes as TERMS bfloat16 terms (hi, [mid,] lo) of `count = m * k` values
// each. Slice s takes the tiles of 16 inners s, s + TT_SLICES, ...; its sums
// are added in slice order.

#define TT_A_PITCH 24
#define TT_B_PITCH (TT_COLUMNS + 8)
#define TT_WARPS_M (TT_ROWS / 32)
#define TT_WARPS_N (TT_COLUMNS / 32)
#define TT_WARPS (TT_WARPS_M * TT_WARPS_N * TT_SLICES)
#define TT_THREADS (32 * TT_WARPS)

__device__ __forceinline__ void tt_mma(float c[4], const unsigned int a[4], unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned int tt_smem(const void* pointer) {
    unsigned int address;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }\n"
                 : "=r"(address) : "l"(pointer));
    return address;
}

__device__ __forceinline__ void tt_copy16(void* destination, const void* source, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(tt_smem(destination)), "l"(source), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void tt_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int PENDING>
__device__ __forceinline__ void tt_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(PENDING)); }

__device__ __forceinline__ void tt_ldmatrix(unsigned int r[4], const void* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(tt_smem(pointer)));
}

__device__ __forceinline__ void tt_ldmatrix_trans(unsigned int r[4], const void* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(tt_smem(pointer)));
}

template <int WEIGHTS, int TERMS>
struct TtStage {
    unsigned short a[TT_SLICES][TERMS][TT_ROWS][TT_A_PITCH];
    unsigned short b[TT_SLICES][WEIGHTS][16][TT_B_PITCH];
};

template <int WEIGHTS, int TERMS>
union TtShared {
    TtStage<WEIGHTS, TERMS> stage[TT_STAGES];
#if TT_SLICES > 1
    float sums[TT_SLICES][TT_WARPS_M * TT_WARPS_N][32][32];
#endif
};

extern __shared__ __align__(16) unsigned char tt_shared[];

// The tiles of step `step`: 16 inners of `a`'s block of rows and of each
// weight's block of columns, for every slice. Neighbouring slices take
// neighbouring inners, so a warp's copies are contiguous.
template <int WEIGHTS, int TERMS>
__device__ __forceinline__ void tt_load(
    TtStage<WEIGHTS, TERMS>& stage, const unsigned short* const* a, const unsigned short* const* b,
    unsigned long long m, unsigned long long k, unsigned long long n,
    unsigned long long m0, unsigned long long n0, unsigned long long k0
) {
#pragma unroll
    for (int t = 0; t < TERMS; t++) {
#pragma unroll
        for (unsigned int c = threadIdx.x; c < TT_ROWS * TT_SLICES * 2; c += TT_THREADS) {
            unsigned int row = c / (TT_SLICES * 2);
            unsigned int part = c % (TT_SLICES * 2);
            bool valid = m0 + row < m && k0 + part * 8 < k;
            unsigned long long offset = valid ? (m0 + row) * k + k0 + part * 8 : 0;
            tt_copy16(&stage.a[part >> 1][t][row][(part & 1) * 8], a[t] + offset, valid);
        }
    }
#pragma unroll
    for (int w = 0; w < WEIGHTS; w++) {
#pragma unroll
        for (unsigned int c = threadIdx.x; c < TT_SLICES * 16 * (TT_COLUMNS / 8); c += TT_THREADS) {
            unsigned int inner = c / (TT_COLUMNS / 8);
            unsigned int column = c % (TT_COLUMNS / 8) * 8;
            bool valid = k0 + inner < k && n0 + column < n;
            unsigned long long offset = valid ? (k0 + inner) * n + n0 + column : 0;
            tt_copy16(&stage.b[inner >> 4][w][inner & 15][column], b[w] + offset, valid);
        }
    }
}

// `finish(row, column, sums)` for each output of this block, `sums` being each
// weight's product there.
template <int WEIGHTS, int TERMS, typename Finish>
__device__ __forceinline__ void tt_matmul(
    const unsigned short* const* a, const unsigned short* const* b,
    unsigned long long m, unsigned long long k, unsigned long long n, Finish finish
) {
    TtShared<WEIGHTS, TERMS>& shared = *(TtShared<WEIGHTS, TERMS>*)tt_shared;
    unsigned long long m0 = (unsigned long long)blockIdx.y * TT_ROWS;
    unsigned long long n0 = (unsigned long long)blockIdx.x * TT_COLUMNS;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int slice = warp / (TT_WARPS_M * TT_WARPS_N);
    unsigned int tile = warp % (TT_WARPS_M * TT_WARPS_N);
    unsigned int warp_m = tile / TT_WARPS_N * 32;
    unsigned int warp_n = tile % TT_WARPS_N * 32;
    float acc[WEIGHTS][2][4][4];
#pragma unroll
    for (int w = 0; w < WEIGHTS; w++)
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[w][mt][nt][i] = 0.0f;

    const unsigned int span = 16 * TT_SLICES;
    unsigned int steps = (unsigned int)((k + span - 1) / span);
#pragma unroll
    for (unsigned int s = 0; s + 1 < TT_STAGES; s++) {
        if (s < steps) tt_load<WEIGHTS, TERMS>(shared.stage[s], a, b, m, k, n, m0, n0, (unsigned long long)s * span);
        tt_commit();
    }
    unsigned int now = 0;
    for (unsigned int step = 0; step < steps; step++) {
        unsigned int ahead = step + TT_STAGES - 1;
        unsigned int last = now == 0 ? TT_STAGES - 1 : now - 1;
        if (ahead < steps) tt_load<WEIGHTS, TERMS>(shared.stage[last], a, b, m, k, n, m0, n0, (unsigned long long)ahead * span);
        tt_commit();
        tt_wait<TT_STAGES - 1>();
        __syncthreads();
        unsigned int fa[TERMS][2][4];
        unsigned int fb[WEIGHTS][2][4];
        TtStage<WEIGHTS, TERMS>& stage = shared.stage[now];
#pragma unroll
        for (int t = 0; t < TERMS; t++)
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
                tt_ldmatrix(fa[t][mt], &stage.a[slice][t][warp_m + mt * 16 + (lane & 15)][(lane >> 4) * 8]);
#pragma unroll
        for (int w = 0; w < WEIGHTS; w++)
#pragma unroll
            for (int np = 0; np < 2; np++)
                tt_ldmatrix_trans(fb[w][np], &stage.b[slice][w][lane & 15][warp_n + np * 16 + (lane >> 4) * 8]);
        __syncthreads();
        // The smallest term first; the products of one term are independent.
#pragma unroll
        for (int t = TERMS - 1; t >= 0; t--)
#pragma unroll
            for (int w = 0; w < WEIGHTS; w++)
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
                        tt_mma(acc[w][mt][nt], fa[t][mt], fb[w][nt >> 1][(nt & 1) * 2], fb[w][nt >> 1][(nt & 1) * 2 + 1]);
        now = now + 1 == TT_STAGES ? 0 : now + 1;
    }
    // The slices' sums, one weight at a time: each slice's threads finish the
    // outputs numbered after it.
    float sums[32 / TT_SLICES][WEIGHTS];
#pragma unroll
    for (int w = 0; w < WEIGHTS; w++) {
#if TT_SLICES > 1
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 32; e++) shared.sums[slice][tile][e][lane] = acc[w][e >> 4][(e >> 2) & 3][e & 3];
        __syncthreads();
#pragma unroll
        for (int o = 0; o < 32 / TT_SLICES; o++) {
            sums[o][w] = 0.0f;
#pragma unroll
            for (int s = 0; s < TT_SLICES; s++) sums[o][w] += shared.sums[s][tile][o * TT_SLICES + slice][lane];
        }
#else
#pragma unroll
        for (int e = 0; e < 32; e++) sums[e][w] = acc[w][e >> 4][(e >> 2) & 3][e & 3];
#endif
    }
    unsigned int group = lane >> 2;
    unsigned int pair = lane & 3;
#pragma unroll
    for (int o = 0; o < 32 / TT_SLICES; o++) {
        unsigned int output = o * TT_SLICES + slice;
        unsigned long long row = m0 + warp_m + (output >> 4) * 16 + group + (output & 2) * 4;
        unsigned long long col = n0 + warp_n + ((output >> 2) & 3) * 8 + 2 * pair + (output & 1);
        if (row < m && col < n) finish(row, col, sums[o]);
    }
}

struct TtPlain {
    float* out;
    const float* addend;
    int mode;
    unsigned long long n;
    __device__ __forceinline__ void operator()(unsigned long long row, unsigned long long col, const float* sums) const {
        float value = sums[0];
        if (mode == 1) {
            value += addend[col];
        } else if (mode == 2) {
            value += addend[row * n + col];
        }
        out[row * n + col] = value;
    }
};

struct TtGated {
    float* out;
    unsigned long long n;
    __device__ __forceinline__ void operator()(unsigned long long row, unsigned long long col, const float* sums) const {
        float activated = sums[0] * (1.0f / (1.0f + expf(-sums[0])));
        out[row * n + col] = activated * sums[1];
    }
};

#define TT_MATMUL(NAME, TERMS) \
extern "C" __global__ void NAME( \
    const unsigned short* a, const unsigned short* b16, float* out, \
    unsigned long long m, unsigned long long k, unsigned long long n, \
    const float* addend, int addend_mode \
) { \
    const unsigned short* terms[3] = {a, a + m * k, a + 2 * m * k}; \
    const unsigned short* weights[1] = {b16}; \
    TtPlain finish = {out, addend, addend_mode, n}; \
    tt_matmul<1, TERMS>(terms, weights, m, k, n, finish); \
}

#define TT_GATED(NAME, TERMS) \
extern "C" __global__ void NAME( \
    const unsigned short* a, const unsigned short* gate16, const unsigned short* up16, float* out, \
    unsigned long long m, unsigned long long k, unsigned long long n \
) { \
    const unsigned short* terms[3] = {a, a + m * k, a + 2 * m * k}; \
    const unsigned short* weights[2] = {gate16, up16}; \
    TtGated finish = {out, n}; \
    tt_matmul<2, TERMS>(terms, weights, m, k, n, finish); \
}

TT_MATMUL(tt_matmul_2_kernel, 2)
TT_MATMUL(tt_matmul_3_kernel, 3)
TT_GATED(tt_gated_2_kernel, 2)
TT_GATED(tt_gated_3_kernel, 3)
