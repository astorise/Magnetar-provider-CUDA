// Candidates for `tensor_kernels.cu`, compiled after it by `tile_sum_times`.

// ---------------------------------------------------------------------------
// Tensor Core tiles for prompts of few rows
// ---------------------------------------------------------------------------
//
// A block computes ROWS x COLUMNS outputs. The inners, 16 at a time, go to
// PARTS sums in turn, and SLICES groups of warps share the sums: few rows make
// few blocks, which fill the Device only when each has more warps, and many
// rows need none of it. A sum's own products wait for each other in the Tensor
// Cores, those of two sums do not.
//
// The bits of an output depend on PARTS and TERMS, never on the block's shape.
// `a` comes as TERMS bfloat16 terms (hi, [mid,] lo) of m * k values each, one
// after the other. As above, k and n are multiples of 8.

template <int ROWS_, int COLUMNS_, int SLICES_, int PARTS_, bool ROUNDED_, int WEIGHTS_, int TERMS_>
struct TctShape {
    static const int ROWS = ROWS_;
    static const int COLUMNS = COLUMNS_;
    static const int SLICES = SLICES_;
    static const int PARTS = PARTS_;
    static const bool ROUNDED = ROUNDED_;
    /// The sums each slice holds.
    static const int OWN = PARTS / SLICES;
    static const int WEIGHTS = WEIGHTS_;
    static const int TERMS = TERMS_;
    /// Warps of a slice, 32 x 32 outputs each.
    static const int WARPS_N = COLUMNS / 32;
    static const int WARPS = ROWS / 32 * WARPS_N;
    static const int THREADS = 32 * WARPS * SLICES;
};

template <typename S>
struct TctStage {
    unsigned short a[S::SLICES][S::TERMS][S::ROWS][TCP_A_PITCH];
    unsigned short b[S::SLICES][S::WEIGHTS][TCP_BLOCK_K][S::COLUMNS + 8];
};

template <typename S>
union TctShared {
    /// One is read while the other loads.
    TctStage<S> stage[2];
    float sums[S::SLICES][S::WARPS][S::SLICES > 1 ? 32 : 1][32];
};

// The sum of 1, 2 or 4 values, pairs of every other one first: the same over
// all PARTS as over each slice's own, then over the slices.
template <int COUNT, typename At>
__device__ __forceinline__ float tct_sum(At at) {
    if (COUNT == 1) {
        return at(0);
    }
    if (COUNT == 2) {
        return at(0) + at(1);
    }
    return (at(0) + at(2)) + (at(1) + at(3));
}

// The tiles of the inners from `k0` on, one per slice: neighbouring slices
// take neighbouring inners, so that a warp's copies are contiguous.
template <typename S>
__device__ __forceinline__ void tct_load(
    TctStage<S>& stage, const unsigned short* a, const unsigned short* const* b,
    unsigned long long m, unsigned long long k, unsigned long long n,
    unsigned long long m0, unsigned long long n0, unsigned long long k0
) {
#pragma unroll
    for (int t = 0; t < S::TERMS; t++) {
#pragma unroll
        for (unsigned int c = threadIdx.x; c < S::ROWS * S::SLICES * 2; c += S::THREADS) {
            unsigned int row = c / (S::SLICES * 2);
            unsigned int part = c % (S::SLICES * 2);
            bool valid = m0 + row < m && k0 + part * 8 < k;
            unsigned long long offset = valid ? (m0 + row) * k + k0 + part * 8 : 0;
            tcp_copy16(&stage.a[part >> 1][t][row][(part & 1) * 8], a + t * m * k + offset, valid);
        }
    }
#pragma unroll
    for (int w = 0; w < S::WEIGHTS; w++) {
#pragma unroll
        for (unsigned int c = threadIdx.x; c < S::SLICES * TCP_BLOCK_K * (S::COLUMNS / 8); c += S::THREADS) {
            unsigned int inner = c / (S::COLUMNS / 8);
            unsigned int column = c % (S::COLUMNS / 8) * 8;
            bool valid = k0 + inner < k && n0 + column < n;
            unsigned long long offset = valid ? (k0 + inner) * n + n0 + column : 0;
            tcp_copy16(&stage.b[inner / TCP_BLOCK_K][w][inner % TCP_BLOCK_K][column], b[w] + offset, valid);
        }
    }
}

// `finish(row, column, sums)` for each output of this block, `sums` being each
// weight's product there.
template <typename S, typename Finish>
__device__ __forceinline__ void tct_matmul(
    TctShared<S>& shared, const unsigned short* a, const unsigned short* const* b,
    unsigned long long m, unsigned long long k, unsigned long long n, Finish finish
) {
    unsigned long long m0 = (unsigned long long)blockIdx.y * S::ROWS;
    unsigned long long n0 = (unsigned long long)blockIdx.x * S::COLUMNS;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int slice = warp / S::WARPS;
    unsigned int tile = warp % S::WARPS;
    unsigned int warp_m = tile / S::WARPS_N * 32;
    unsigned int warp_n = tile % S::WARPS_N * 32;
    float acc[S::OWN][S::WEIGHTS][2][4][4];
#pragma unroll
    for (int e = 0; e < S::OWN * S::WEIGHTS * 32; e++) {
        acc[e / 32 / S::WEIGHTS][e / 32 % S::WEIGHTS][(e >> 4) & 1][(e >> 2) & 3][e & 3] = 0.0f;
    }

    // Tiles past the last inner are zeros.
    const unsigned int span = TCP_BLOCK_K * S::SLICES;
    unsigned int steps = (unsigned int)((k + TCP_BLOCK_K * S::PARTS - 1) / (TCP_BLOCK_K * S::PARTS)) * S::OWN;
    tct_load<S>(shared.stage[0], a, b, m, k, n, m0, n0, 0);
    tcp_commit();
    for (unsigned int first = 0; first < steps; first += S::OWN) {
#pragma unroll
        for (int own = 0; own < S::OWN; own++) {
            unsigned int step = first + own;
            if (step + 1 < steps) {
                tct_load<S>(shared.stage[(step + 1) & 1], a, b, m, k, n, m0, n0, (unsigned long long)(step + 1) * span);
            }
            tcp_commit();
            tcp_wait_all_but_one();
            __syncthreads();
            TctStage<S>& stage = shared.stage[step & 1];
            unsigned int fa[S::TERMS][2][4];
            unsigned int fb[S::WEIGHTS][2][4];
#pragma unroll
            for (int t = 0; t < S::TERMS; t++)
#pragma unroll
                for (int mt = 0; mt < 2; mt++) {
                    tcp_ldmatrix_x4(fa[t][mt], &stage.a[slice][t][warp_m + mt * 16 + (lane & 15)][(lane >> 4) * 8]);
                }
#pragma unroll
            for (int w = 0; w < S::WEIGHTS; w++)
#pragma unroll
                for (int np = 0; np < 2; np++) {
                    tcp_ldmatrix_x4_trans(fb[w][np], &stage.b[slice][w][lane & 15][warp_n + np * 16 + (lane >> 4) * 8]);
                }
            // The fragments are in registers: the next step may load over the tile.
            __syncthreads();
            float products[S::ROUNDED ? S::WEIGHTS : 1][2][4][4];
            if (S::ROUNDED) {
#pragma unroll
                for (int e = 0; e < (S::ROUNDED ? S::WEIGHTS : 1) * 32; e++) {
                    products[e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3] = 0.0f;
                }
            }
            // The smallest term first, whose products are independent.
#pragma unroll
            for (int t = S::TERMS - 1; t >= 0; t--)
#pragma unroll
                for (int w = 0; w < S::WEIGHTS; w++)
#pragma unroll
                    for (int mt = 0; mt < 2; mt++)
#pragma unroll
                        for (int nt = 0; nt < 4; nt++) {
                            const unsigned int* half = &fb[w][nt >> 1][(nt & 1) * 2];
                            tc_mma(S::ROUNDED ? products[S::ROUNDED ? w : 0][mt][nt] : acc[own][w][mt][nt], fa[t][mt], half[0], half[1]);
                        }
            if (S::ROUNDED) {
#pragma unroll
                for (int e = 0; e < (S::ROUNDED ? S::WEIGHTS : 1) * 32; e++) {
                    acc[own][e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3] += products[e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3];
                }
            }
        }
    }

    // Each slice's threads finish the outputs numbered after it, one weight at
    // a time.
    const int finished = 32 / S::SLICES;
    float sums[finished][S::WEIGHTS];
#pragma unroll
    for (int w = 0; w < S::WEIGHTS; w++) {
        float mine[32];
#pragma unroll
        for (int e = 0; e < 32; e++) {
            mine[e] = tct_sum<S::OWN>([&](int own) { return acc[own][w][e >> 4][(e >> 2) & 3][e & 3]; });
        }
        if (S::SLICES == 1) {
#pragma unroll
            for (int o = 0; o < finished; o++) sums[o][w] = mine[o];
        } else {
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 32; e++) shared.sums[slice][tile][e][lane] = mine[e];
            __syncthreads();
#pragma unroll
            for (int o = 0; o < finished; o++) {
                sums[o][w] = tct_sum<S::SLICES>([&](int from) {
                    return shared.sums[from][tile][o * S::SLICES + slice][lane];
                });
            }
        }
    }
#pragma unroll
    for (int o = 0; o < finished; o++) {
        unsigned int output = o * S::SLICES + slice;
        unsigned long long row = m0 + warp_m + (output >> 4) * 16 + (lane >> 2) + (output & 2) * 4;
        unsigned long long col = n0 + warp_n + ((output >> 2) & 3) * 8 + (lane & 3) * 2 + (output & 1);
        if (row < m && col < n) {
            finish(row, col, sums[o]);
        }
    }
}

// A product plus nothing (mode 0), `addend[col]` (mode 1) or
// `addend[row * n + col]` (mode 2).
struct TctPlain {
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

// `silu(gate) * up`.
struct TctGated {
    float* out;
    unsigned long long n;
    __device__ __forceinline__ void operator()(unsigned long long row, unsigned long long col, const float* sums) const {
        float activated = sums[0] * (1.0f / (1.0f + expf(-sums[0])));
        out[row * n + col] = activated * sums[1];
    }
};

#define TRIED_PLAIN(NAME, ...) \
extern "C" __global__ void NAME( \
    const unsigned short* a, const unsigned short* b16, float* out, \
    unsigned long long m, unsigned long long k, unsigned long long n, \
    const float* addend, int addend_mode \
) { \
    typedef TctShape<__VA_ARGS__> Shape; \
    __shared__ __align__(16) TctShared<Shape> shared; \
    const unsigned short* weights[1] = {b16}; \
    TctPlain finish = {out, addend, addend_mode, n}; \
    tct_matmul<Shape>(shared, a, weights, m, k, n, finish); \
}
#define TRIED_GATED(NAME, ...) \
extern "C" __global__ void NAME( \
    const unsigned short* a, const unsigned short* gate16, const unsigned short* up16, float* out, \
    unsigned long long m, unsigned long long k, unsigned long long n \
) { \
    typedef TctShape<__VA_ARGS__> Shape; \
    __shared__ __align__(16) TctShared<Shape> shared; \
    const unsigned short* weights[2] = {gate16, up16}; \
    TctGated finish = {out, n}; \
    tct_matmul<Shape>(shared, a, weights, m, k, n, finish); \
}
TRIED_PLAIN(tried_1_32x32_4_4_c_2, 32, 32, 4, 4, false, 1, 2)
TRIED_PLAIN(tried_1_32x64_4_4_c_2, 32, 64, 4, 4, false, 1, 2)
TRIED_PLAIN(tried_1_32x64_2_2_c_2, 32, 64, 2, 2, false, 1, 2)
TRIED_PLAIN(tried_1_32x64_2_4_c_2, 32, 64, 2, 4, false, 1, 2)
TRIED_PLAIN(tried_1_64x64_1_1_c_2, 64, 64, 1, 1, false, 1, 2)
TRIED_PLAIN(tried_1_64x64_1_2_c_2, 64, 64, 1, 2, false, 1, 2)
TRIED_PLAIN(tried_1_64x64_1_4_c_2, 64, 64, 1, 4, false, 1, 2)
TRIED_GATED(tried_2_32x64_2_2_c_2, 32, 64, 2, 2, false, 2, 2)
TRIED_GATED(tried_2_32x64_2_4_c_2, 32, 64, 2, 4, false, 2, 2)
TRIED_GATED(tried_2_64x64_1_1_c_2, 64, 64, 1, 1, false, 2, 2)
TRIED_GATED(tried_2_64x64_1_2_c_2, 64, 64, 1, 2, false, 2, 2)
TRIED_PLAIN(tried_1_32x32_4_4_r_2, 32, 32, 4, 4, true, 1, 2)
TRIED_PLAIN(tried_1_32x64_4_4_r_2, 32, 64, 4, 4, true, 1, 2)
TRIED_PLAIN(tried_1_32x64_2_2_r_2, 32, 64, 2, 2, true, 1, 2)
TRIED_PLAIN(tried_1_32x64_2_4_r_2, 32, 64, 2, 4, true, 1, 2)
TRIED_PLAIN(tried_1_64x64_1_1_r_2, 64, 64, 1, 1, true, 1, 2)
TRIED_PLAIN(tried_1_64x64_1_2_r_2, 64, 64, 1, 2, true, 1, 2)
TRIED_PLAIN(tried_1_64x64_1_4_r_2, 64, 64, 1, 4, true, 1, 2)
TRIED_GATED(tried_2_32x64_2_2_r_2, 32, 64, 2, 2, true, 2, 2)
TRIED_GATED(tried_2_32x64_2_4_r_2, 32, 64, 2, 4, true, 2, 2)
TRIED_GATED(tried_2_64x64_1_1_r_2, 64, 64, 1, 1, true, 2, 2)
TRIED_GATED(tried_2_64x64_1_2_r_2, 64, 64, 1, 2, true, 2, 2)
TRIED_PLAIN(tried_1_32x32_4_4_c_3, 32, 32, 4, 4, false, 1, 3)
TRIED_PLAIN(tried_1_32x64_2_2_c_3, 32, 64, 2, 2, false, 1, 3)
TRIED_PLAIN(tried_1_32x64_2_4_c_3, 32, 64, 2, 4, false, 1, 3)
TRIED_PLAIN(tried_1_64x64_1_1_c_3, 64, 64, 1, 1, false, 1, 3)
TRIED_PLAIN(tried_1_64x64_1_2_c_3, 64, 64, 1, 2, false, 1, 3)
TRIED_PLAIN(tried_1_64x64_1_4_c_3, 64, 64, 1, 4, false, 1, 3)
TRIED_GATED(tried_2_32x64_2_2_c_3, 32, 64, 2, 2, false, 2, 3)
TRIED_GATED(tried_2_32x64_2_4_c_3, 32, 64, 2, 4, false, 2, 3)
TRIED_GATED(tried_2_64x64_1_1_c_3, 64, 64, 1, 1, false, 2, 3)
TRIED_GATED(tried_2_64x64_1_2_c_3, 64, 64, 1, 2, false, 2, 3)
TRIED_PLAIN(tried_1_32x32_4_4_r_3, 32, 32, 4, 4, true, 1, 3)
TRIED_PLAIN(tried_1_32x64_2_2_r_3, 32, 64, 2, 2, true, 1, 3)
TRIED_PLAIN(tried_1_32x64_2_4_r_3, 32, 64, 2, 4, true, 1, 3)
TRIED_PLAIN(tried_1_64x64_1_1_r_3, 64, 64, 1, 1, true, 1, 3)
TRIED_PLAIN(tried_1_64x64_1_2_r_3, 64, 64, 1, 2, true, 1, 3)
TRIED_PLAIN(tried_1_64x64_1_4_r_3, 64, 64, 1, 4, true, 1, 3)
TRIED_GATED(tried_2_32x64_2_2_r_3, 32, 64, 2, 2, true, 2, 3)
TRIED_GATED(tried_2_32x64_2_4_r_3, 32, 64, 2, 4, true, 2, 3)
TRIED_GATED(tried_2_64x64_1_1_r_3, 64, 64, 1, 1, true, 2, 3)
TRIED_GATED(tried_2_64x64_1_2_r_3, 64, 64, 1, 2, true, 2, 3)
