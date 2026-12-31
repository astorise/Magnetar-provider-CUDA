// Tensor Core matmuls for long prefills (`mma.sync` bfloat16, f32
// accumulation). Compiled separately, for compute capability 8.0 and
// later, and only loaded on such a Device: the main Kernel source keeps
// building for every Device.
//
// `b` is a compact weight (its bfloat16 bits, `[k, n]` row-major), so it
// enters the Tensor Cores exactly. Each `a` value (f32) is split into two
// bfloat16 terms, hi = bf16(a) and lo = bf16(a - hi), and both are
// multiplied by `b`: the product keeps about 16 significant bits of `a`,
// close to f32, at twice the Tensor Core work. Accumulation is f32.
//
// Block tile: TC_BLOCK_M x TC_BLOCK_N outputs, 4 warps of 32 x 32, each
// warp 2 x 4 `m16n8k16` tiles. `a` and `b` are staged through shared
// memory TC_BLOCK_K inners at a time, `a` as hi/lo bfloat16 pairs and `b`
// transposed (`[n][k]`), so every fragment register is one 32-bit load.

#define TC_BLOCK_M 64
#define TC_BLOCK_N 64
#define TC_BLOCK_K 16
// Row pitch of the staged tiles, in bfloat16 elements (padded against bank
// conflicts).
#define TC_PITCH (TC_BLOCK_K + 8)
#define TC_THREADS 128

__device__ __forceinline__ unsigned short tc_float_to_bf16(float value) {
    unsigned int bits = (unsigned int)__float_as_int(value);
    if (((bits >> 23) & 0xFF) == 0xFF && (bits & 0x007FFFFF) != 0) {
        return (unsigned short)((bits >> 16) | 0x40);
    }
    unsigned int rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + rounding_bias) >> 16);
}

__device__ __forceinline__ float tc_bf16_to_float(unsigned short bits) {
    return __int_as_float((int)(((unsigned int)bits) << 16));
}

__device__ __forceinline__ void tc_mma(float c[4], const unsigned int a[4], unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Stages `a`'s tile (rows m0.., inners k0..) as hi/lo bfloat16.
__device__ __forceinline__ void tc_stage_a(
    const float* a, unsigned long long m, unsigned long long k, unsigned long long lda,
    unsigned long long m0, unsigned long long k0,
    unsigned short (*a_hi)[TC_PITCH], unsigned short (*a_lo)[TC_PITCH]
) {
    for (unsigned int e = threadIdx.x; e < TC_BLOCK_M * TC_BLOCK_K; e += TC_THREADS) {
        unsigned int r = e / TC_BLOCK_K;
        unsigned int c = e % TC_BLOCK_K;
        float value = (m0 + r < m && k0 + c < k) ? a[(m0 + r) * lda + k0 + c] : 0.0f;
        unsigned short hi = tc_float_to_bf16(value);
        if ((hi & 0x7FFF) == 0x7F80 && isfinite(value)) {
            // A finite value that rounds past bfloat16's largest finite
            // value: truncate instead (still finite), and let the low
            // term carry the remainder.
            hi = (unsigned short)(((unsigned int)__float_as_int(value)) >> 16);
        }
        a_hi[r][c] = hi;
        a_lo[r][c] = tc_float_to_bf16(value - tc_bf16_to_float(hi));
    }
}

// Stages a compact weight's tile (inners k0.., columns n0..), transposed.
__device__ __forceinline__ void tc_stage_b(
    const unsigned short* b16, unsigned long long k, unsigned long long n,
    unsigned long long k0, unsigned long long n0, unsigned short (*b_t)[TC_PITCH]
) {
    for (unsigned int e = threadIdx.x; e < TC_BLOCK_K * TC_BLOCK_N; e += TC_THREADS) {
        unsigned int kk = e / TC_BLOCK_N;
        unsigned int nn = e % TC_BLOCK_N;
        b_t[nn][kk] = (k0 + kk < k && n0 + nn < n) ? b16[(k0 + kk) * n + n0 + nn] : (unsigned short)0;
    }
}

// One warp's 2 x 4 tiles for the staged inners: hi and lo terms of `a`.
__device__ __forceinline__ void tc_warp_tiles(
    unsigned short (*a_hi)[TC_PITCH], unsigned short (*a_lo)[TC_PITCH],
    unsigned short (*b_t)[TC_PITCH], unsigned int warp_m, unsigned int warp_n,
    unsigned int group, unsigned int pair, float acc[2][4][4]
) {
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        unsigned int r = warp_m + mt * 16 + group;
        unsigned int hi[4];
        unsigned int lo[4];
        hi[0] = *(const unsigned int*)&a_hi[r][2 * pair];
        hi[1] = *(const unsigned int*)&a_hi[r + 8][2 * pair];
        hi[2] = *(const unsigned int*)&a_hi[r][2 * pair + 8];
        hi[3] = *(const unsigned int*)&a_hi[r + 8][2 * pair + 8];
        lo[0] = *(const unsigned int*)&a_lo[r][2 * pair];
        lo[1] = *(const unsigned int*)&a_lo[r + 8][2 * pair];
        lo[2] = *(const unsigned int*)&a_lo[r][2 * pair + 8];
        lo[3] = *(const unsigned int*)&a_lo[r + 8][2 * pair + 8];
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            unsigned int col = warp_n + nt * 8 + group;
            unsigned int b0 = *(const unsigned int*)&b_t[col][2 * pair];
            unsigned int b1 = *(const unsigned int*)&b_t[col][2 * pair + 8];
            tc_mma(acc[mt][nt], lo, b0, b1);
            tc_mma(acc[mt][nt], hi, b0, b1);
        }
    }
}

// `a [m, k] x b16 [k, n]`, plus `addend[col]` (mode 1) or
// `addend[row * n + col]` (mode 2).
extern "C" __global__ void matmul_tc_kernel(
    const float* a,
    const unsigned short* b16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long lda,
    const float* addend,
    int addend_mode
) {
    __shared__ __align__(16) unsigned short a_hi[TC_BLOCK_M][TC_PITCH];
    __shared__ __align__(16) unsigned short a_lo[TC_BLOCK_M][TC_PITCH];
    __shared__ __align__(16) unsigned short b_t[TC_BLOCK_N][TC_PITCH];
    unsigned long long m0 = (unsigned long long)blockIdx.y * TC_BLOCK_M;
    unsigned long long n0 = (unsigned long long)blockIdx.x * TC_BLOCK_N;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int group = lane >> 2;
    unsigned int pair = lane & 3;
    unsigned int warp_m = (warp >> 1) * 32;
    unsigned int warp_n = (warp & 1) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = 0.0f;

    for (unsigned long long k0 = 0; k0 < k; k0 += TC_BLOCK_K) {
        __syncthreads();
        tc_stage_a(a, m, k, lda, m0, k0, a_hi, a_lo);
        tc_stage_b(b16, k, n, k0, n0, b_t);
        __syncthreads();
        tc_warp_tiles(a_hi, a_lo, b_t, warp_m, warp_n, group, pair, acc);
    }

#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned long long row = m0 + warp_m + mt * 16 + group + (i >= 2 ? 8 : 0);
                unsigned long long col = n0 + warp_n + nt * 8 + 2 * pair + (i & 1);
                if (row < m && col < n) {
                    float value = acc[mt][nt][i];
                    if (addend_mode == 1) {
                        value += addend[col];
                    } else if (addend_mode == 2) {
                        value += addend[row * n + col];
                    }
                    out[row * n + col] = value;
                }
            }
        }
    }
}

// `silu(a x gate16) * (a x up16)`.
extern "C" __global__ void gated_matmul_tc_kernel(
    const float* a,
    const unsigned short* gate16,
    const unsigned short* up16,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    unsigned long long lda
) {
    __shared__ __align__(16) unsigned short a_hi[TC_BLOCK_M][TC_PITCH];
    __shared__ __align__(16) unsigned short a_lo[TC_BLOCK_M][TC_PITCH];
    __shared__ __align__(16) unsigned short gate_t[TC_BLOCK_N][TC_PITCH];
    __shared__ __align__(16) unsigned short up_t[TC_BLOCK_N][TC_PITCH];
    unsigned long long m0 = (unsigned long long)blockIdx.y * TC_BLOCK_M;
    unsigned long long n0 = (unsigned long long)blockIdx.x * TC_BLOCK_N;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int group = lane >> 2;
    unsigned int pair = lane & 3;
    unsigned int warp_m = (warp >> 1) * 32;
    unsigned int warp_n = (warp & 1) * 32;
    float gate_acc[2][4][4];
    float up_acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                gate_acc[mt][nt][i] = 0.0f;
                up_acc[mt][nt][i] = 0.0f;
            }

    for (unsigned long long k0 = 0; k0 < k; k0 += TC_BLOCK_K) {
        __syncthreads();
        tc_stage_a(a, m, k, lda, m0, k0, a_hi, a_lo);
        tc_stage_b(gate16, k, n, k0, n0, gate_t);
        tc_stage_b(up16, k, n, k0, n0, up_t);
        __syncthreads();
        tc_warp_tiles(a_hi, a_lo, gate_t, warp_m, warp_n, group, pair, gate_acc);
        tc_warp_tiles(a_hi, a_lo, up_t, warp_m, warp_n, group, pair, up_acc);
    }

#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
#pragma unroll
        for (int nt = 0; nt < 4; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned long long row = m0 + warp_m + mt * 16 + group + (i >= 2 ? 8 : 0);
                unsigned long long col = n0 + warp_n + nt * 8 + 2 * pair + (i & 1);
                if (row < m && col < n) {
                    float gate = gate_acc[mt][nt][i];
                    float activated = gate * (1.0f / (1.0f + expf(-gate)));
                    out[row * n + col] = activated * up_acc[mt][nt][i];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill attention on the Tensor Cores (head dimension 64)
// ---------------------------------------------------------------------------
//
// Block (query tile, head) serves TCA_QUERIES queries with 4 warps of 16.
// Keys are taken a tile at a time: S = Q K^T and the block's share of P V
// run as `m16n8k16` bfloat16 `mma` with f32 accumulation. Every f32 operand
// enters as two bfloat16 terms (hi, lo) and each product as hi*hi + hi*lo +
// lo*hi, which keeps about 16 significant bits. Softmax is online per query
// row; each key tile's probabilities are divided by the new running sum
// before they weight V, so the output stays a weighted mean of V rows.
// The scale 1/8 (exact for 64 dimensions) is folded into Q.

__device__ __forceinline__ float neg_inf() {
    return __int_as_float(0xff800000);
}

#define TCA_QUERIES 64
#define TCA_D 64

__device__ __forceinline__ void tca_split(float value, unsigned short* hi, unsigned short* lo) {
    unsigned short h = tc_float_to_bf16(value);
    if ((h & 0x7FFF) == 0x7F80 && isfinite(value)) {
        h = (unsigned short)(((unsigned int)__float_as_int(value)) >> 16);
    }
    *hi = h;
    *lo = tc_float_to_bf16(value - tc_bf16_to_float(h));
}

__device__ __forceinline__ void tca_split_pair(float first, float second, unsigned int* hi, unsigned int* lo) {
    unsigned short h0, l0, h1, l1;
    tca_split(first, &h0, &l0);
    tca_split(second, &h1, &l1);
    *hi = (unsigned int)h0 | ((unsigned int)h1 << 16);
    *lo = (unsigned int)l0 | ((unsigned int)l1 << 16);
}

__device__ __forceinline__ unsigned int tca_u32(const unsigned short* p) {
    return *(const unsigned int*)p;
}

__device__ __forceinline__ void tca_keys_of(
    unsigned long long query_position, int causal, long long window_size,
    unsigned long long kv_seq_len, unsigned long long* lower, unsigned long long* upper
) {
    unsigned long long up = causal ? (query_position + 1) : kv_seq_len;
    unsigned long long low = 0;
    if (window_size >= 0) {
        unsigned long long window = (unsigned long long)window_size;
        unsigned long long back = window > 0 ? window - 1 : 0;
        low = query_position > back ? query_position - back : 0;
        if (low > up) {
            low = up;
        }
    }
    *lower = low;
    *upper = up;
}

// ---------------------------------------------------------------------------
// Pipelined Tensor Core matmuls
// ---------------------------------------------------------------------------
//
// `a` is first split, once per matmul, into bfloat16 terms (`tc_split_kernel`,
// `tc_split3_kernel`), so no block converts it again. Blocks then stream
// TCP_BLOCK_K inners at a time through two shared-memory stages filled by
// `cp.async`, so the next stage loads while this one computes. Fragments are
// read with `ldmatrix` (the weight with `.trans`, from its natural [k][n]
// layout). Requires k and n to be multiples of 8 (16-byte rows) and a
// contiguous `a`.

// TCP_BLOCK_M x TCP_BLOCK_N outputs (8 warps of 32 x 32) are the block of the
// products of split weights; those of bfloat16 ones have `TcpShape`'s.
#define TCP_BLOCK_M 128
#define TCP_BLOCK_N 64
#define TCP_BLOCK_K 16
#define TCP_A_PITCH (TCP_BLOCK_K + 8)
#define TCP_B_PITCH (TCP_BLOCK_N + 8)
#define TCP_THREADS 256

// `a` as three bfloat16 terms, `hi + mid + lo`, each the rounding of what
// the terms before it leave (about 24 significant bits in all). A finite
// value past bfloat16's range keeps a finite, truncated hi term.
extern "C" __global__ void tc_split3_kernel(
    const float* a,
    unsigned short* hi,
    unsigned short* mid,
    unsigned short* lo,
    unsigned long long count
) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        float value = a[i];
        unsigned short h = tc_float_to_bf16(value);
        if ((h & 0x7FFF) == 0x7F80 && isfinite(value)) {
            h = (unsigned short)(((unsigned int)__float_as_int(value)) >> 16);
        }
        float rest = value - tc_bf16_to_float(h);
        unsigned short md = tc_float_to_bf16(rest);
        hi[i] = h;
        mid[i] = md;
        lo[i] = tc_float_to_bf16(rest - tc_bf16_to_float(md));
    }
}

extern "C" __global__ void tc_split_kernel(
    const float* a,
    unsigned short* hi,
    unsigned short* lo,
    unsigned long long count
) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (unsigned long long)gridDim.x * blockDim.x) {
        float value = a[i];
        unsigned short h = tc_float_to_bf16(value);
        if ((h & 0x7FFF) == 0x7F80 && isfinite(value)) {
            h = (unsigned short)(((unsigned int)__float_as_int(value)) >> 16);
        }
        hi[i] = h;
        lo[i] = tc_float_to_bf16(value - tc_bf16_to_float(h));
    }
}

__device__ __forceinline__ unsigned int tcp_smem(const void* pointer) {
    unsigned int address;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }\n"
                 : "=r"(address) : "l"(pointer));
    return address;
}

// 16 bytes from `source` into shared `destination`, or zeros when `valid` is
// false.
__device__ __forceinline__ void tcp_copy16(void* destination, const void* source, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(tcp_smem(destination)), "l"(source), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void tcp_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void tcp_wait_all_but_one() {
    asm volatile("cp.async.wait_group 1;\n" ::);
}

__device__ __forceinline__ void tcp_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::);
}

__device__ __forceinline__ void tcp_ldmatrix_x4(unsigned int r[4], const void* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(tcp_smem(pointer)));
}

__device__ __forceinline__ void tcp_ldmatrix_x4_trans(unsigned int r[4], const void* pointer) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(tcp_smem(pointer)));
}

// The products of bfloat16 weights. A block computes ROWS x COLUMNS outputs, 32
// x 32 of them to a warp. SLICES groups of warps share the inners and add
// their sums at the end: few rows make few blocks, which leave most of the
// Device idle unless each has more warps, and many rows need none of it.
//
// `a` comes as TERMS bfloat16 terms (hi, [mid,] lo) of m * k values each, one
// after the other in memory. `mma` adds the products to what it is given with
// a truncation, which over thousands of inners takes every sum down. So a tile
// of products starts from zero and an f32 addition, which rounds, takes it
// into the output's sum every FLUSH tiles.

template <int ROWS_, int COLUMNS_, int SLICES_, int FLUSH_, int WEIGHTS_, int TERMS_>
struct TcpShape {
    static const int ROWS = ROWS_;
    static const int COLUMNS = COLUMNS_;
    static const int SLICES = SLICES_;
    static const int FLUSH = FLUSH_;
    static const int WEIGHTS = WEIGHTS_;
    static const int TERMS = TERMS_;
    /// Warps of a slice, 32 x 32 outputs each.
    static const int WARPS_N = COLUMNS / 32;
    static const int WARPS = ROWS / 32 * WARPS_N;
    static const int THREADS = 32 * WARPS * SLICES;
};

template <typename S>
struct TcpStage {
    unsigned short a[S::SLICES][S::TERMS][S::ROWS][TCP_A_PITCH];
    unsigned short b[S::SLICES][S::WEIGHTS][TCP_BLOCK_K][S::COLUMNS + 8];
};

template <typename S>
union TcpShared {
    /// One is read while the other loads.
    TcpStage<S> stage[2];
    float sums[S::SLICES][S::WARPS][S::SLICES > 1 ? 32 : 1][32];
};

// The tiles of the inners from `k0` on, one per slice: neighbouring slices
// take neighbouring inners, so that a warp's copies are contiguous.
template <typename S>
__device__ __forceinline__ void tcp_load(
    TcpStage<S>& stage, const unsigned short* a, const unsigned short* const* b,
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
__device__ __forceinline__ void tcp_matmul(
    TcpShared<S>& shared, const unsigned short* a, const unsigned short* const* b,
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
    float sums[S::WEIGHTS][2][4][4];
    float part[S::WEIGHTS][2][4][4];
#pragma unroll
    for (int e = 0; e < S::WEIGHTS * 32; e++) {
        sums[e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3] = 0.0f;
        part[e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3] = 0.0f;
    }

    const unsigned int span = TCP_BLOCK_K * S::SLICES;
    unsigned int steps = (unsigned int)((k + span - 1) / span);
    tcp_load<S>(shared.stage[0], a, b, m, k, n, m0, n0, 0);
    tcp_commit();
    for (unsigned int step = 0; step < steps; step++) {
        bool last = step + 1 == steps;
        if (!last) {
            tcp_load<S>(shared.stage[(step + 1) & 1], a, b, m, k, n, m0, n0, (unsigned long long)(step + 1) * span);
        }
        tcp_commit();
        tcp_wait_all_but_one();
        __syncthreads();
        TcpStage<S>& stage = shared.stage[step & 1];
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
        // The smallest term first. The products of one term are independent, so
        // none waits for the one before it.
#pragma unroll
        for (int t = S::TERMS - 1; t >= 0; t--)
#pragma unroll
            for (int w = 0; w < S::WEIGHTS; w++)
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        const unsigned int* half = &fb[w][nt >> 1][(nt & 1) * 2];
                        tc_mma(part[w][mt][nt], fa[t][mt], half[0], half[1]);
                    }
        if (S::FLUSH == 1 || last || (step + 1) % S::FLUSH == 0) {
#pragma unroll
            for (int e = 0; e < S::WEIGHTS * 32; e++) {
                float& of = part[e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3];
                sums[e / 32][(e >> 4) & 1][(e >> 2) & 3][e & 3] += of;
                of = 0.0f;
            }
        }
    }

    // Each slice's threads finish the outputs numbered after it, one weight at
    // a time.
    const int finished = 32 / S::SLICES;
    float done[finished][S::WEIGHTS];
#pragma unroll
    for (int w = 0; w < S::WEIGHTS; w++) {
        if (S::SLICES == 1) {
#pragma unroll
            for (int o = 0; o < finished; o++) done[o][w] = sums[w][o >> 4][(o >> 2) & 3][o & 3];
        } else {
            __syncthreads();
#pragma unroll
            for (int e = 0; e < 32; e++) shared.sums[slice][tile][e][lane] = sums[w][e >> 4][(e >> 2) & 3][e & 3];
            __syncthreads();
#pragma unroll
            for (int o = 0; o < finished; o++) {
                const unsigned int e = o * S::SLICES + slice;
                float sum = shared.sums[0][tile][e][lane];
#pragma unroll
                for (int from = 1; from < S::SLICES; from++) sum += shared.sums[from][tile][e][lane];
                done[o][w] = sum;
            }
        }
    }
#pragma unroll
    for (int o = 0; o < finished; o++) {
        unsigned int output = o * S::SLICES + slice;
        unsigned long long row = m0 + warp_m + (output >> 4) * 16 + (lane >> 2) + (output & 2) * 4;
        unsigned long long col = n0 + warp_n + ((output >> 2) & 3) * 8 + (lane & 3) * 2 + (output & 1);
        if (row < m && col < n) {
            finish(row, col, done[o]);
        }
    }
}

// A product plus nothing (mode 0), `addend[col]` (mode 1) or
// `addend[row * n + col]` (mode 2).
struct TcpPlain {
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
struct TcpGated {
    float* out;
    unsigned long long n;
    __device__ __forceinline__ void operator()(unsigned long long row, unsigned long long col, const float* sums) const {
        float activated = sums[0] * (1.0f / (1.0f + expf(-sums[0])));
        out[row * n + col] = activated * sums[1];
    }
};

#define TCP_MATMUL_KERNEL(NAME, ROWS, COLUMNS, SLICES, FLUSH, TERMS) \
extern "C" __global__ void NAME( \
    const unsigned short* a, const unsigned short* b16, float* out, \
    unsigned long long m, unsigned long long k, unsigned long long n, \
    const float* addend, int addend_mode \
) { \
    typedef TcpShape<ROWS, COLUMNS, SLICES, FLUSH, 1, TERMS> Shape; \
    __shared__ __align__(16) TcpShared<Shape> shared; \
    const unsigned short* weights[1] = {b16}; \
    TcpPlain finish = {out, addend, addend_mode, n}; \
    tcp_matmul<Shape>(shared, a, weights, m, k, n, finish); \
}
#define TCP_GATED_MATMUL_KERNEL(NAME, ROWS, COLUMNS, SLICES, FLUSH, TERMS) \
extern "C" __global__ void NAME( \
    const unsigned short* a, const unsigned short* gate16, const unsigned short* up16, float* out, \
    unsigned long long m, unsigned long long k, unsigned long long n \
) { \
    typedef TcpShape<ROWS, COLUMNS, SLICES, FLUSH, 2, TERMS> Shape; \
    __shared__ __align__(16) TcpShared<Shape> shared; \
    const unsigned short* weights[2] = {gate16, up16}; \
    TcpGated finish = {out, n}; \
    tcp_matmul<Shape>(shared, a, weights, m, k, n, finish); \
}
// `TcpBlock` in `kernels.rs` names them and says which one a product takes:
// `<rows>x<columns>` of the block, then its slices when it has several.
TCP_MATMUL_KERNEL(matmul_tcp_32x32_4_kernel, 32, 32, 4, 1, 2)
TCP_MATMUL_KERNEL(matmul_tcp_32x64_4_kernel, 32, 64, 4, 1, 2)
TCP_MATMUL_KERNEL(matmul_tcp_32x64_2_kernel, 32, 64, 2, 1, 2)
TCP_MATMUL_KERNEL(matmul_tcp_64x64_kernel, 64, 64, 1, 4, 2)
TCP_MATMUL_KERNEL(matmul_tcp3_32x32_4_kernel, 32, 32, 4, 1, 3)
TCP_MATMUL_KERNEL(matmul_tcp3_32x64_2_kernel, 32, 64, 2, 1, 3)
TCP_GATED_MATMUL_KERNEL(gated_matmul_tcp_32x64_2_kernel, 32, 64, 2, 1, 2)
TCP_GATED_MATMUL_KERNEL(gated_matmul_tcp_64x64_kernel, 64, 64, 1, 4, 2)
TCP_GATED_MATMUL_KERNEL(gated_matmul_tcp3_32x64_2_kernel, 32, 64, 2, 1, 3)

// `a x b` for f32 operands that are not exactly bfloat16 (a dequantized
// packed weight), each given as three bfloat16 terms (`tc_split3_kernel`:
// hi + mid + lo keeps about 24 significant bits), plus `addend[col]` (mode
// 1) or `addend[row * n + col]` (mode 2). Every product of terms down to
// 2^-24 of the whole is accumulated in f32, smallest first: lo.hi, mid.mid,
// hi.lo, mid.hi, hi.mid, hi.hi, into a partial per 16-inner tile that an
// f32 add (round to nearest) takes into the output. The pipeline is
// `tcp_matmul`'s; the six terms' two stages take 2 * TCP3_STAGE halves
// (50,688 bytes) of dynamic shared memory.
#define TCP3_A_TILE (TCP_BLOCK_M * TCP_A_PITCH)
#define TCP3_B_TILE (TCP_BLOCK_K * TCP_B_PITCH)
#define TCP3_STAGE (3 * TCP3_A_TILE + 3 * TCP3_B_TILE)

__device__ __forceinline__ void tcp3_load_stage(
    const unsigned short* const* a_terms, const unsigned short* const* b_terms,
    unsigned long long m, unsigned long long k, unsigned long long n,
    unsigned long long m0, unsigned long long n0, unsigned long long k0,
    unsigned short* stage
) {
    unsigned int tid = threadIdx.x;
#pragma unroll
    for (int t = 0; t < 3; t++) {
        unsigned short (*s_a)[TCP_A_PITCH] =
            reinterpret_cast<unsigned short (*)[TCP_A_PITCH]>(stage + t * TCP3_A_TILE);
        for (unsigned int c = tid; c < TCP_BLOCK_M * 2; c += TCP_THREADS) {
            unsigned int r = c >> 1;
            unsigned int col = (c & 1) * 8;
            bool valid = m0 + r < m && k0 + col < k;
            unsigned long long offset = valid ? (m0 + r) * k + k0 + col : 0;
            tcp_copy16(&s_a[r][col], a_terms[t] + offset, valid);
        }
    }
#pragma unroll
    for (int t = 0; t < 3; t++) {
        unsigned short (*s_b)[TCP_B_PITCH] = reinterpret_cast<unsigned short (*)[TCP_B_PITCH]>(
            stage + 3 * TCP3_A_TILE + t * TCP3_B_TILE);
        for (unsigned int c = tid; c < TCP_BLOCK_K * (TCP_BLOCK_N / 8); c += TCP_THREADS) {
            unsigned int r = c / (TCP_BLOCK_N / 8);
            unsigned int col = (c % (TCP_BLOCK_N / 8)) * 8;
            bool valid = k0 + r < k && n0 + col < n;
            unsigned long long offset = valid ? (k0 + r) * n + n0 + col : 0;
            tcp_copy16(&s_b[r][col], b_terms[t] + offset, valid);
        }
    }
}

extern "C" __global__ void matmul_tcp_split3_kernel(
    const unsigned short* a_hi,
    const unsigned short* a_mid,
    const unsigned short* a_lo,
    const unsigned short* b_hi,
    const unsigned short* b_mid,
    const unsigned short* b_lo,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
    extern __shared__ __align__(16) unsigned short tcp3_shared[];
    const unsigned short* a_terms[3] = {a_hi, a_mid, a_lo};
    const unsigned short* b_terms[3] = {b_hi, b_mid, b_lo};
    unsigned long long m0 = (unsigned long long)blockIdx.y * TCP_BLOCK_M;
    unsigned long long n0 = (unsigned long long)blockIdx.x * TCP_BLOCK_N;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp_m = (warp >> 1) * 32;
    unsigned int warp_n = (warp & 1) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = 0.0f;

    unsigned long long tiles = (k + TCP_BLOCK_K - 1) / TCP_BLOCK_K;
    tcp3_load_stage(a_terms, b_terms, m, k, n, m0, n0, 0, tcp3_shared);
    tcp_commit();
    for (unsigned long long tile = 0; tile < tiles; tile++) {
        unsigned int stage = tile & 1;
        if (tile + 1 < tiles) {
            tcp3_load_stage(a_terms, b_terms, m, k, n, m0, n0, (tile + 1) * TCP_BLOCK_K,
                            tcp3_shared + (stage ^ 1) * TCP3_STAGE);
            tcp_commit();
            tcp_wait_all_but_one();
        } else {
            tcp_wait_all();
        }
        __syncthreads();
        unsigned short* base = tcp3_shared + stage * TCP3_STAGE;
        // This tile's products start from zero and are added to `acc` with
        // an f32 add (round to nearest): the Tensor Cores' accumulation
        // truncates relative to the largest term, which in one chain over
        // every tile would be the running sum.
        float part[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) part[mt][nt][i] = 0.0f;
        unsigned int af[3][2][4];
#pragma unroll
        for (int t = 0; t < 3; t++) {
            unsigned short (*s_a)[TCP_A_PITCH] =
                reinterpret_cast<unsigned short (*)[TCP_A_PITCH]>(base + t * TCP3_A_TILE);
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                unsigned int row = warp_m + mt * 16 + (lane & 15);
                unsigned int col = (lane >> 4) * 8;
                tcp_ldmatrix_x4(af[t][mt], &s_a[row][col]);
            }
        }
#pragma unroll
        for (int np = 0; np < 2; np++) {
            unsigned int bf[3][4];
            unsigned int krow = (lane & 7) + ((lane >> 3) & 1) * 8;
            unsigned int ncol = warp_n + np * 16 + (lane >> 4) * 8;
#pragma unroll
            for (int t = 0; t < 3; t++) {
                unsigned short (*s_b)[TCP_B_PITCH] = reinterpret_cast<unsigned short (*)[TCP_B_PITCH]>(
                    base + 3 * TCP3_A_TILE + t * TCP3_B_TILE);
                tcp_ldmatrix_x4_trans(bf[t], &s_b[krow][ncol]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                // Smallest first: lo.hi, mid.mid, hi.lo, mid.hi, hi.mid, hi.hi.
                tc_mma(part[mt][2 * np], af[2][mt], bf[0][0], bf[0][1]);
                tc_mma(part[mt][2 * np + 1], af[2][mt], bf[0][2], bf[0][3]);
                tc_mma(part[mt][2 * np], af[1][mt], bf[1][0], bf[1][1]);
                tc_mma(part[mt][2 * np + 1], af[1][mt], bf[1][2], bf[1][3]);
                tc_mma(part[mt][2 * np], af[0][mt], bf[2][0], bf[2][1]);
                tc_mma(part[mt][2 * np + 1], af[0][mt], bf[2][2], bf[2][3]);
                tc_mma(part[mt][2 * np], af[1][mt], bf[0][0], bf[0][1]);
                tc_mma(part[mt][2 * np + 1], af[1][mt], bf[0][2], bf[0][3]);
                tc_mma(part[mt][2 * np], af[0][mt], bf[1][0], bf[1][1]);
                tc_mma(part[mt][2 * np + 1], af[0][mt], bf[1][2], bf[1][3]);
                tc_mma(part[mt][2 * np], af[0][mt], bf[0][0], bf[0][1]);
                tc_mma(part[mt][2 * np + 1], af[0][mt], bf[0][2], bf[0][3]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[mt][nt][i] += part[mt][nt][i];
        __syncthreads();
    }
    unsigned int group = lane >> 2;
    unsigned int pair = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned long long row = m0 + warp_m + mt * 16 + group + (i >= 2 ? 8 : 0);
                unsigned long long col = n0 + warp_n + nt * 8 + 2 * pair + (i & 1);
                if (row < m && col < n) {
                    float value = acc[mt][nt][i];
                    if (addend_mode == 1) {
                        value += addend[col];
                    } else if (addend_mode == 2) {
                        value += addend[row * n + col];
                    }
                    out[row * n + col] = value;
                }
            }
}

// `matmul_tcp_split3_kernel` with two bfloat16 terms of each operand, `hi + lo`
// (about 16 significant bits: the terms `tc_split3_kernel` calls hi and mid):
// three products a tile, lo.hi, hi.lo and hi.hi, accumulated in f32 as there. Half
// the Tensor Core work and the shared memory traffic of the six, for the
// projections of a long prompt, whose operands carry less than 16 bits of
// information (a quantized weight, an activation the experts will take as int8).
#define TCP2_A_TILE (TCP_BLOCK_M * TCP_A_PITCH)
#define TCP2_B_TILE (TCP_BLOCK_K * TCP_B_PITCH)
#define TCP2_STAGE (2 * TCP2_A_TILE + 2 * TCP2_B_TILE)

__device__ __forceinline__ void tcp2_load_stage(
    const unsigned short* const* a_terms, const unsigned short* const* b_terms,
    unsigned long long m, unsigned long long k, unsigned long long n,
    unsigned long long m0, unsigned long long n0, unsigned long long k0,
    unsigned short* stage
) {
    unsigned int tid = threadIdx.x;
#pragma unroll
    for (int t = 0; t < 2; t++) {
        unsigned short (*s_a)[TCP_A_PITCH] =
            reinterpret_cast<unsigned short (*)[TCP_A_PITCH]>(stage + t * TCP2_A_TILE);
        for (unsigned int c = tid; c < TCP_BLOCK_M * 2; c += TCP_THREADS) {
            unsigned int r = c >> 1;
            unsigned int col = (c & 1) * 8;
            bool valid = m0 + r < m && k0 + col < k;
            unsigned long long offset = valid ? (m0 + r) * k + k0 + col : 0;
            tcp_copy16(&s_a[r][col], a_terms[t] + offset, valid);
        }
    }
#pragma unroll
    for (int t = 0; t < 2; t++) {
        unsigned short (*s_b)[TCP_B_PITCH] = reinterpret_cast<unsigned short (*)[TCP_B_PITCH]>(
            stage + 2 * TCP2_A_TILE + t * TCP2_B_TILE);
        for (unsigned int c = tid; c < TCP_BLOCK_K * (TCP_BLOCK_N / 8); c += TCP_THREADS) {
            unsigned int r = c / (TCP_BLOCK_N / 8);
            unsigned int col = (c % (TCP_BLOCK_N / 8)) * 8;
            bool valid = k0 + r < k && n0 + col < n;
            unsigned long long offset = valid ? (k0 + r) * n + n0 + col : 0;
            tcp_copy16(&s_b[r][col], b_terms[t] + offset, valid);
        }
    }
}

extern "C" __global__ void matmul_tcp_split2_kernel(
    const unsigned short* a_hi,
    const unsigned short* a_lo,
    const unsigned short* b_hi,
    const unsigned short* b_lo,
    float* out,
    unsigned long long m,
    unsigned long long k,
    unsigned long long n,
    const float* addend,
    int addend_mode
) {
    extern __shared__ __align__(16) unsigned short tcp2_shared[];
    const unsigned short* a_terms[2] = {a_hi, a_lo};
    const unsigned short* b_terms[2] = {b_hi, b_lo};
    unsigned long long m0 = (unsigned long long)blockIdx.y * TCP_BLOCK_M;
    unsigned long long n0 = (unsigned long long)blockIdx.x * TCP_BLOCK_N;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp_m = (warp >> 1) * 32;
    unsigned int warp_n = (warp & 1) * 32;
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = 0.0f;

    unsigned long long tiles = (k + TCP_BLOCK_K - 1) / TCP_BLOCK_K;
    tcp2_load_stage(a_terms, b_terms, m, k, n, m0, n0, 0, tcp2_shared);
    tcp_commit();
    for (unsigned long long tile = 0; tile < tiles; tile++) {
        unsigned int stage = tile & 1;
        if (tile + 1 < tiles) {
            tcp2_load_stage(a_terms, b_terms, m, k, n, m0, n0, (tile + 1) * TCP_BLOCK_K,
                            tcp2_shared + (stage ^ 1) * TCP2_STAGE);
            tcp_commit();
            tcp_wait_all_but_one();
        } else {
            tcp_wait_all();
        }
        __syncthreads();
        unsigned short* base = tcp2_shared + stage * TCP2_STAGE;
        // As in `matmul_tcp_split3_kernel`: a tile's products start from zero and an
        // f32 add (round to nearest) takes them into `acc`.
        float part[2][4][4];
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) part[mt][nt][i] = 0.0f;
        unsigned int af[2][2][4];
#pragma unroll
        for (int t = 0; t < 2; t++) {
            unsigned short (*s_a)[TCP_A_PITCH] =
                reinterpret_cast<unsigned short (*)[TCP_A_PITCH]>(base + t * TCP2_A_TILE);
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                unsigned int row = warp_m + mt * 16 + (lane & 15);
                unsigned int col = (lane >> 4) * 8;
                tcp_ldmatrix_x4(af[t][mt], &s_a[row][col]);
            }
        }
#pragma unroll
        for (int np = 0; np < 2; np++) {
            unsigned int bf[2][4];
            unsigned int krow = (lane & 7) + ((lane >> 3) & 1) * 8;
            unsigned int ncol = warp_n + np * 16 + (lane >> 4) * 8;
#pragma unroll
            for (int t = 0; t < 2; t++) {
                unsigned short (*s_b)[TCP_B_PITCH] = reinterpret_cast<unsigned short (*)[TCP_B_PITCH]>(
                    base + 2 * TCP2_A_TILE + t * TCP2_B_TILE);
                tcp_ldmatrix_x4_trans(bf[t], &s_b[krow][ncol]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                // Smallest first: lo.hi, hi.lo, hi.hi.
                tc_mma(part[mt][2 * np], af[1][mt], bf[0][0], bf[0][1]);
                tc_mma(part[mt][2 * np + 1], af[1][mt], bf[0][2], bf[0][3]);
                tc_mma(part[mt][2 * np], af[0][mt], bf[1][0], bf[1][1]);
                tc_mma(part[mt][2 * np + 1], af[0][mt], bf[1][2], bf[1][3]);
                tc_mma(part[mt][2 * np], af[0][mt], bf[0][0], bf[0][1]);
                tc_mma(part[mt][2 * np + 1], af[0][mt], bf[0][2], bf[0][3]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[mt][nt][i] += part[mt][nt][i];
        __syncthreads();
    }
    unsigned int group = lane >> 2;
    unsigned int pair = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                unsigned long long row = m0 + warp_m + mt * 16 + group + (i >= 2 ? 8 : 0);
                unsigned long long col = n0 + warp_n + nt * 8 + 2 * pair + (i & 1);
                if (row < m && col < n) {
                    float value = acc[mt][nt][i];
                    if (addend_mode == 1) {
                        value += addend[col];
                    } else if (addend_mode == 2) {
                        value += addend[row * n + col];
                    }
                    out[row * n + col] = value;
                }
            }
}

// ---------------------------------------------------------------------------
// Pipelined Tensor Core prefill attention (head dimension 64)
// ---------------------------------------------------------------------------
//
// K and V are given as their bfloat16 hi and lo terms, split once per
// attention by `tc_split_kernel` rather than once per query block. Key tiles of TCAP_KEYS stream through two
// shared-memory stages filled by `cp.async`; fragments are read with
// `ldmatrix` (V with `.trans`, from its natural [key][d] layout). Requires
// `kv_model_dim` to be a multiple of 8.
//
// A bfloat16 KV history (`quantize-kv-history`) is its own hi term and has
// no lo one: without `LO` the body reads the stores themselves, stages hi
// terms only and takes two products per term of K and V instead of three.

#define TCAP_KEYS 32

template <int D, bool LO>
__device__ __forceinline__ void attention_tcp_body(
    const float* q,
    const unsigned short* k_hi,
    const unsigned short* k_lo,
    const unsigned short* v_hi,
    const unsigned short* v_lo,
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
    float score_scale
) {
    // Dynamic shared memory: K hi, K lo, V hi, V lo stages of
    // 2 * TCAP_KEYS rows of D + 8 halves each (K hi and V hi only without
    // `LO`). Q is staged in the first two (64 rows), then each key tile.
    extern __shared__ __align__(16) unsigned short tcap_shared[];
    constexpr int P = D + 8;
    typedef unsigned short Row[P];
    Row* s_khi = reinterpret_cast<Row*>(tcap_shared);
    Row* s_klo = s_khi + 2 * TCAP_KEYS;
    Row* s_vhi = LO ? s_klo + 2 * TCAP_KEYS : s_klo;
    Row* s_vlo = s_vhi + 2 * TCAP_KEYS;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3;
    unsigned long long head = blockIdx.y;
    unsigned long long tile_first = (unsigned long long)blockIdx.x * TCA_QUERIES;
    unsigned long long group_size = head_count / kv_head_count;
    unsigned long long q_offset = head * D;
    unsigned long long kv_offset = (head / group_size) * D;
    // The factor on QK^T, folded into Q: `score_scale` when the node sets
    // one (`attention.scale`), else 1/sqrt(D) (exact for 64 dimensions).
    const float scale = score_scale > 0.0f ? score_scale : 1.0f / sqrtf((float)D);

    for (unsigned int e = tid; e < TCA_QUERIES * D; e += 128) {
        unsigned int r = e / D;
        unsigned int c = e % D;
        unsigned long long qi = tile_first + r;
        float value = qi < seq_len ? q[qi * q_model_dim + q_offset + c] * scale : 0.0f;
        tca_split(value, &s_khi[r][c], &s_klo[r][c]);
    }
    __syncthreads();
    unsigned int qh[D / 16][4];
    unsigned int ql[D / 16][4];
    unsigned int wr = warp * 16 + g;
#pragma unroll
    for (int ks = 0; ks < D / 16; ks++) {
        unsigned int c0 = ks * 16 + 2 * t;
        qh[ks][0] = tca_u32(&s_khi[wr][c0]);
        qh[ks][1] = tca_u32(&s_khi[wr + 8][c0]);
        qh[ks][2] = tca_u32(&s_khi[wr][c0 + 8]);
        qh[ks][3] = tca_u32(&s_khi[wr + 8][c0 + 8]);
        ql[ks][0] = tca_u32(&s_klo[wr][c0]);
        ql[ks][1] = tca_u32(&s_klo[wr + 8][c0]);
        ql[ks][2] = tca_u32(&s_klo[wr][c0 + 8]);
        ql[ks][3] = tca_u32(&s_klo[wr + 8][c0 + 8]);
    }
    __syncthreads();

    unsigned long long last_query = tile_first + TCA_QUERIES - 1;
    if (last_query >= seq_len) {
        last_query = seq_len - 1;
    }
    unsigned long long row[2] = {tile_first + wr, tile_first + wr + 8};
    unsigned long long lower[2];
    unsigned long long upper[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        unsigned long long position = query_position_offset + (row[h] < seq_len ? row[h] : last_query);
        tca_keys_of(position, causal, window_size, kv_seq_len, &lower[h], &upper[h]);
    }
    unsigned long long block_lower;
    unsigned long long block_upper;
    {
        unsigned long long unused;
        tca_keys_of(query_position_offset + tile_first, causal, window_size, kv_seq_len, &block_lower, &unused);
        tca_keys_of(query_position_offset + last_query, causal, window_size, kv_seq_len, &unused, &block_upper);
    }

    float max_value[2] = {neg_inf(), neg_inf()};
    float sum[2] = {0.0f, 0.0f};
    float o[D / 8][4];
#pragma unroll
    for (int dt = 0; dt < D / 8; dt++)
#pragma unroll
        for (int i = 0; i < 4; i++) o[dt][i] = 0.0f;

    // One stage: TCAP_KEYS keys of D dimensions, D / 8 chunks of 16 bytes
    // per row, for each term of K and V.
    auto load_stage = [&](unsigned long long tile, unsigned int stage) {
        for (unsigned int c = tid; c < TCAP_KEYS * (D / 8); c += 128) {
            unsigned int r = c / (D / 8);
            unsigned int col = (c % (D / 8)) * 8;
            unsigned long long key = tile + r;
            bool valid = key < kv_seq_len;
            unsigned long long offset = valid ? key * kv_model_dim + kv_offset + col : 0;
            unsigned int sr = stage * TCAP_KEYS + r;
            tcp_copy16(&s_khi[sr][col], k_hi + offset, valid);
            if (LO) tcp_copy16(&s_klo[sr][col], k_lo + offset, valid);
            tcp_copy16(&s_vhi[sr][col], v_hi + offset, valid);
            if (LO) tcp_copy16(&s_vlo[sr][col], v_lo + offset, valid);
        }
    };

    if (block_lower < block_upper) {
        load_stage(block_lower, 0);
        tcp_commit();
    }
    unsigned int stage = 0;
    for (unsigned long long tile = block_lower; tile < block_upper; tile += TCAP_KEYS) {
        if (tile + TCAP_KEYS < block_upper) {
            load_stage(tile + TCAP_KEYS, stage ^ 1);
            tcp_commit();
            tcp_wait_all_but_one();
        } else {
            tcp_wait_all();
        }
        __syncthreads();
        unsigned int base = stage * TCAP_KEYS;

        float s[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) s[nt][i] = 0.0f;
#pragma unroll
        for (int ks = 0; ks < D / 16; ks++) {
#pragma unroll
            for (int np = 0; np < 2; np++) {
                // Keys np*16 .. np*16+15: b0/b1 of n-tile 2np, then 2np+1.
                unsigned int kr = base + np * 16 + (lane & 7) + (lane >> 4) * 8;
                unsigned int kc = ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned int bh[4];
                unsigned int bl[4];
                tcp_ldmatrix_x4(bh, &s_khi[kr][kc]);
                if (LO) tcp_ldmatrix_x4(bl, &s_klo[kr][kc]);
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    int nt = 2 * np + half;
                    tc_mma(s[nt], ql[ks], bh[2 * half], bh[2 * half + 1]);
                    if (LO) tc_mma(s[nt], qh[ks], bl[2 * half], bl[2 * half + 1]);
                    tc_mma(s[nt], qh[ks], bh[2 * half], bh[2 * half + 1]);
                }
            }
        }

        float tile_max[2] = {neg_inf(), neg_inf()};
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int h = i >> 1;
                unsigned long long key = tile + nt * 8 + 2 * t + (i & 1);
                bool admitted = key >= lower[h] && key < upper[h] && key < kv_seq_len;
                s[nt][i] = admitted ? s[nt][i] : neg_inf();
                tile_max[h] = fmaxf(tile_max[h], s[nt][i]);
            }
        float keep[2];
        float take[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 1));
            tile_max[h] = fmaxf(tile_max[h], __shfl_xor_sync(0xffffffffu, tile_max[h], 2));
        }
        float new_max[2];
        float tile_sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; h++) {
            new_max[h] = fmaxf(max_value[h], tile_max[h]);
        }
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                int h = i >> 1;
                float p = new_max[h] == neg_inf() ? 0.0f : expf(s[nt][i] - new_max[h]);
                s[nt][i] = p;
                tile_sum[h] += p;
            }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            tile_sum[h] += __shfl_xor_sync(0xffffffffu, tile_sum[h], 1);
            tile_sum[h] += __shfl_xor_sync(0xffffffffu, tile_sum[h], 2);
            float kept = sum[h] > 0.0f ? sum[h] * expf(max_value[h] - new_max[h]) : 0.0f;
            float total = kept + tile_sum[h];
            keep[h] = total > 0.0f ? kept / total : 0.0f;
            take[h] = total > 0.0f ? 1.0f / total : 0.0f;
            sum[h] = total;
            max_value[h] = new_max[h];
        }
#pragma unroll
        for (int dt = 0; dt < D / 8; dt++)
#pragma unroll
            for (int i = 0; i < 4; i++) o[dt][i] *= keep[i >> 1];

#pragma unroll
        for (int j = 0; j < 2; j++) {
            unsigned int ph[4];
            unsigned int pl[4];
            tca_split_pair(s[2 * j][0] * take[0], s[2 * j][1] * take[0], &ph[0], &pl[0]);
            tca_split_pair(s[2 * j][2] * take[1], s[2 * j][3] * take[1], &ph[1], &pl[1]);
            tca_split_pair(s[2 * j + 1][0] * take[0], s[2 * j + 1][1] * take[0], &ph[2], &pl[2]);
            tca_split_pair(s[2 * j + 1][2] * take[1], s[2 * j + 1][3] * take[1], &ph[3], &pl[3]);
            unsigned int vr = base + j * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int dp = 0; dp < D / 16; dp++) {
                unsigned int vc = dp * 16 + (lane >> 4) * 8;
                unsigned int bh[4];
                unsigned int bl[4];
                tcp_ldmatrix_x4_trans(bh, &s_vhi[vr][vc]);
                if (LO) tcp_ldmatrix_x4_trans(bl, &s_vlo[vr][vc]);
#pragma unroll
                for (int half = 0; half < 2; half++) {
                    int dt = 2 * dp + half;
                    tc_mma(o[dt], pl, bh[2 * half], bh[2 * half + 1]);
                    if (LO) tc_mma(o[dt], ph, bl[2 * half], bl[2 * half + 1]);
                    tc_mma(o[dt], ph, bh[2 * half], bh[2 * half + 1]);
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }

#pragma unroll
    for (int dt = 0; dt < D / 8; dt++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int h = i >> 1;
            if (row[h] < seq_len) {
                out[row[h] * q_model_dim + q_offset + dt * 8 + 2 * t + (i & 1)] =
                    sum[h] > 0.0f ? o[dt][i] : 0.0f;
            }
        }
}

#define ATTENTION_TCP_ARGS                                                        \
    const float* q, const unsigned short* k_hi, const unsigned short* k_lo,      \
    const unsigned short* v_hi, const unsigned short* v_lo, float* out,          \
    unsigned long long seq_len, unsigned long long kv_seq_len,                   \
    unsigned long long head_count, unsigned long long kv_head_count,             \
    unsigned long long q_model_dim, unsigned long long kv_model_dim, int causal, \
    long long window_size, unsigned long long query_position_offset,             \
    float score_scale
#define ATTENTION_TCP_PASS                                                        \
    q, k_hi, k_lo, v_hi, v_lo, out, seq_len, kv_seq_len, head_count,             \
    kv_head_count, q_model_dim, kv_model_dim, causal, window_size,               \
    query_position_offset, score_scale

// 64-dimension heads: 36 KB of dynamic shared memory per block.
extern "C" __global__ void attention_tcp_kernel(ATTENTION_TCP_ARGS) {
    attention_tcp_body<64, true>(ATTENTION_TCP_PASS);
}

// 128-dimension heads: 68 KB of dynamic shared memory per block, past the
// 48 KB default (the launcher raises the function's limit).
extern "C" __global__ void attention_tcp128_kernel(ATTENTION_TCP_ARGS) {
    attention_tcp_body<128, true>(ATTENTION_TCP_PASS);
}

// Over bfloat16 K and V, given as the hi terms (the lo ones are not read):
// half the shared memory of the f32 Kernels, 18 KB and 34 KB.
extern "C" __global__ void attention_tcp_bf16_kernel(ATTENTION_TCP_ARGS) {
    attention_tcp_body<64, false>(ATTENTION_TCP_PASS);
}
extern "C" __global__ void attention_tcp128_bf16_kernel(ATTENTION_TCP_ARGS) {
    attention_tcp_body<128, false>(ATTENTION_TCP_PASS);
}

// ---- int8 Tensor Core matmuls for an expert's rows (`support-qwen38-flash-next`) ----
// The packed expert matmuls of a prefill (`iq_matmul_rows_int8_kernel`,
// `q2_0_matmul_rows_int8_kernel`) read `m` int8-quantized rows against one
// expert's matrix, `m` about 96 for a 4K-token prompt. They multiply with
// `dp4a`, a warp a column and a lane a run of the column: each weight is
// decoded once per eight rows, and the decoding and the scaling, not the
// multiply-adds, take the time (about a tenth of the dp4a peak). Here the
// decoded weight goes straight into an `mma.sync` `s8` fragment and meets
// 16 rows of the activations at a time, and each warp holds MT x NT tiles of
// 16 rows x 8 columns, so a weight is decoded once per 16 x MT rows.
//
// The product of a run is exact in int32 (int8 x int8 over at most 32
// values); what is float is the scaling of the run: the row's activation
// scale `ad`, the weight's scale, and the sub-block scales of an IQ weight,
// which are small odd integers times a power of two and enter the int32
// sum as integers. The sum over runs is f32 in a different order from the
// dp4a Kernels': the results agree to float rounding, not bit for bit.
//
// Fragments (PTX ISA, `mma.m16n8k16` and `m16n8k32` with `s8`; lane = 4 g + t):
//   A (16 x K, row): a0 = A[g][4t..4t+3], a1 = A[g+8][4t..4t+3], and for
//       `k32` a2 = A[g][16+4t..], a3 = A[g+8][16+4t..];
//   B (K x 8, col): b0 = B[4t..4t+3][g], and for `k32` b1 = B[16+4t..][g];
//   C (16 x 8): c0, c1 = C[g][2t], C[g][2t+1]; c2, c3 = C[g+8][2t], C[g+8][2t+1].
// The inner index of a product is free so long as A and B agree on it, which
// lets a `Q2_0` lane read the eight codes of its run as two bytes and its
// activations as eight contiguous bytes.

#define TCI_WARPS 4

__device__ __forceinline__ void tc_mma_s8_k16(
    int c[4], unsigned int a0, unsigned int a1, unsigned int b
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ void tc_mma_s8_k32(
    int c[4], unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// The epilogue of a tile: the result at `(row, col)`, plus the addend.
__device__ __forceinline__ void tci_store(
    float* out, const float* addend, int addend_mode, float sum,
    unsigned long long row, unsigned long long col, unsigned long long m, unsigned long long n
) {
    if (row >= m || col >= n) {
        return;
    }
    if (addend_mode == 1) {
        sum += addend[col];
    } else if (addend_mode == 2) {
        sum += addend[row * n + col];
    }
    out[row * n + col] = sum;
}

// ---- Q2_0 ----
// `qs`: eight bytes of 2-bit codes a run of 32 values (value `j` of a byte
// pair at bit `2 (j % 4)` of byte `j / 4`, meaning `code - 1`), `dscales`: an
// f32 a block of 64 values, both for the column's `k` values in order.
// A `k32` product a run: the lane `t` of a column reads the run's bytes `2t`
// and `2t + 1` (values `8t .. 8t + 7`) and the activations' bytes `8t .. 8t + 7`.

// Four codes of a byte as four signed bytes, `code - 1`.
__device__ __forceinline__ unsigned int tci_q2_0_expand(unsigned int byte) {
    unsigned int spread = (byte | (byte << 6) | (byte << 12) | (byte << 18)) & 0x03030303u;
    return __vsub4(spread, 0x01010101u);
}

template <int MT, int NT>
__device__ __forceinline__ void q2_0_matmul_rows_tc_body(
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
    const unsigned long long* skipped_rows
) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    unsigned long long col_base =
        ((unsigned long long)blockIdx.x * TCI_WARPS + threadIdx.y) * (8 * NT);
    unsigned long long row_base = (unsigned long long)blockIdx.y * (16 * MT);
    if (col_base >= n || row_base >= m) {
        return;
    }
    unsigned int lane = threadIdx.x;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3;
    unsigned long long runs = k / 32;
    // The rows this lane's A fragments read and its results land in, and
    // the columns its B fragment reads (g) and its results land in (2t, 2t + 1);
    // reads past the edge repeat the last row or column, stores skip them.
    unsigned long long a_row[MT][2];
    unsigned long long b_col[NT];
    unsigned long long c_col[NT][2];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        a_row[mt][0] = min(row_base + mt * 16 + g, m - 1);
        a_row[mt][1] = min(row_base + mt * 16 + g + 8, m - 1);
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        b_col[nt] = min(col_base + nt * 8 + g, n - 1);
        c_col[nt][0] = min(col_base + nt * 8 + 2 * t, n - 1);
        c_col[nt][1] = min(col_base + nt * 8 + 2 * t + 1, n - 1);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[mt][nt][i] = 0.0f;
            }
        }
    }
#pragma unroll 2
    for (unsigned long long run = 0; run < runs; run++) {
        unsigned int b0[NT];
        unsigned int b1[NT];
        float scale[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            unsigned int pair = *reinterpret_cast<const unsigned short*>(
                qs + (b_col[nt] * runs + run) * 8 + 2 * t);
            b0[nt] = tci_q2_0_expand(pair & 0xFFu);
            b1[nt] = tci_q2_0_expand(pair >> 8);
            scale[nt][0] = dscales[(c_col[nt][0] * runs + run) >> 1];
            scale[nt][1] = dscales[(c_col[nt][1] * runs + run) >> 1];
        }
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            uint2 x_lo = *reinterpret_cast<const uint2*>(aq + a_row[mt][0] * k + run * 32 + 8 * t);
            uint2 x_hi = *reinterpret_cast<const uint2*>(aq + a_row[mt][1] * k + run * 32 + 8 * t);
            float da_lo = ad[a_row[mt][0] * runs + run];
            float da_hi = ad[a_row[mt][1] * runs + run];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                int c[4] = {0, 0, 0, 0};
                tc_mma_s8_k32(c, x_lo.x, x_hi.x, x_lo.y, x_hi.y, b0[nt], b1[nt]);
                acc[mt][nt][0] += (float)c[0] * (da_lo * scale[nt][0]);
                acc[mt][nt][1] += (float)c[1] * (da_lo * scale[nt][1]);
                acc[mt][nt][2] += (float)c[2] * (da_hi * scale[nt][0]);
                acc[mt][nt][3] += (float)c[3] * (da_hi * scale[nt][1]);
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                tci_store(out, addend, addend_mode, acc[mt][nt][i],
                    row_base + mt * 16 + g + 8 * (i >> 1),
                    col_base + nt * 8 + 2 * t + (i & 1), m, n);
            }
        }
    }
}

#define Q2_0_TC_ARGS                                                              \
    const signed char* aq, const float* ad, const unsigned char* qs,             \
    const float* dscales, float* out, unsigned long long m, unsigned long long k, \
    unsigned long long n, const float* addend, int addend_mode,                  \
    const unsigned long long* skipped_rows
#define Q2_0_TC_PASS aq, ad, qs, dscales, out, m, k, n, addend, addend_mode, skipped_rows

extern "C" __global__ void q2_0_matmul_rows_tc2x2_kernel(Q2_0_TC_ARGS) {
    q2_0_matmul_rows_tc_body<2, 2>(Q2_0_TC_PASS);
}
extern "C" __global__ void q2_0_matmul_rows_tc1x2_kernel(Q2_0_TC_ARGS) {
    q2_0_matmul_rows_tc_body<1, 2>(Q2_0_TC_PASS);
}
extern "C" __global__ void q2_0_matmul_rows_tc1x1_kernel(Q2_0_TC_ARGS) {
    q2_0_matmul_rows_tc_body<1, 1>(Q2_0_TC_PASS);
}

// ---- A packed weight read as int8 codes (`project_int8`) ----
// The projections of a long prompt (the mixers' q/k/v, gate and output weights, 4,032 rows a
// call): `wq` holds the weight's codes, `[n, k]` in checkpoint order, and `wd` one f32 scale to
// each run of 32 of a column (`[n, k / 32]`), so that `code * scale` is the value the weight
// dequantizes to; `aq` and `ad` are the activations' int8 values and scales, as
// `quantize_activations_q8_kernel` makes them. Each warp holds MT x NT tiles of 16 rows x 8
// columns, the lane `t` of a column's B fragment reading the codes `8t .. 8t + 7` of the run
// and its A fragments the same activations (the inner index is free so long as both agree).
// The product of a run is exact in int32; the scales are what is float, and the sum over runs
// is f32.
//
// With HALVES 2 (`Q6_K`, a scale to every 16 values) `wd` holds two scales a run
// (`[n, k / 32, 2]`), and the run is two `m16n8k16` products, one a half, each scaled by its own:
// there the lane `t` reads the codes `4t .. 4t + 3` of each half, since a product may only see
// the values of its own scale.
//
// `addend` is added to the result (`tci_store`), and may be `out` itself: each element is read
// and then written by the one thread that holds it.

// Offsets are 32-bit (the Rust side takes a shape whose `m * k` and `n * k` fit): 64-bit ones
// of every tile's rows and columns do not fit a thread's registers at 4 x 4 tiles.
//
// The loads of the next run are issued before the products of this one, into a second set of
// registers, so that the latency of the memory (every operand comes from global memory, about
// 20 sectors a run for a 4 x 4 tile) is covered by the Tensor Cores' work instead of stalling a
// warp each run. It costs about 40 registers (248 at 4 x 4 tiles, 155 at 4 x 2, 96 at 2 x 2),
// and took a 4,032-row projection from 20.8 to 16.0 ms (qkv), 11.1 to 9.2 (gate) and 11.9 to
// 7.3 (output) at 4 x 4 tiles (kernel timings, run 48161577369).
template <int MT, int NT, int HALVES>
struct Int8Stage {
    uint2 codes[NT];
    float scale[NT][2][HALVES];
    uint2 x[MT][2];
    float da[MT][2];
};

// The lane's eight values of a run of 32 bytes, `run_of_lane` being the run plus the lane's own
// offset (`8 t`, or `4 t` with two halves): contiguous, or four of each half.
template <int HALVES>
__device__ __forceinline__ uint2 int8_lane_values(const signed char* run_of_lane) {
    if (HALVES == 1) {
        return *reinterpret_cast<const uint2*>(run_of_lane);
    }
    return make_uint2(
        *reinterpret_cast<const unsigned int*>(run_of_lane),
        *reinterpret_cast<const unsigned int*>(run_of_lane + 16));
}

template <int MT, int NT, int HALVES>
__device__ __forceinline__ void int8_projection_load(
    Int8Stage<MT, NT, HALVES>& stage,
    const signed char* aq,
    const float* ad,
    const signed char* wq,
    const float* wd,
    const unsigned int (&a_at)[MT][2],
    const unsigned int (&a_scale_at)[MT][2],
    const unsigned int (&b_at)[NT],
    const unsigned int (&c_scale_at)[NT][2],
    unsigned int run
) {
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        stage.codes[nt] = int8_lane_values<HALVES>(wq + b_at[nt] + run * 32);
#pragma unroll
        for (int half = 0; half < HALVES; half++) {
            stage.scale[nt][0][half] = wd[(c_scale_at[nt][0] + run) * HALVES + half];
            stage.scale[nt][1][half] = wd[(c_scale_at[nt][1] + run) * HALVES + half];
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        stage.x[mt][0] = int8_lane_values<HALVES>(aq + a_at[mt][0] + run * 32);
        stage.x[mt][1] = int8_lane_values<HALVES>(aq + a_at[mt][1] + run * 32);
        stage.da[mt][0] = ad[a_scale_at[mt][0] + run];
        stage.da[mt][1] = ad[a_scale_at[mt][1] + run];
    }
}

template <int MT, int NT, int HALVES>
__device__ __forceinline__ void int8_projection_run(
    float (&acc)[MT][NT][4], const Int8Stage<MT, NT, HALVES>& stage
) {
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            if (HALVES == 2) {
                int first[4] = {0, 0, 0, 0};
                int second[4] = {0, 0, 0, 0};
                tc_mma_s8_k16(first, stage.x[mt][0].x, stage.x[mt][1].x, stage.codes[nt].x);
                tc_mma_s8_k16(second, stage.x[mt][0].y, stage.x[mt][1].y, stage.codes[nt].y);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float (&scale)[HALVES] = stage.scale[nt][i & 1];
                    acc[mt][nt][i] += ((float)first[i] * scale[0]
                        + (float)second[i] * scale[HALVES - 1]) * stage.da[mt][i >> 1];
                }
                continue;
            }
            int c[4] = {0, 0, 0, 0};
            tc_mma_s8_k32(c, stage.x[mt][0].x, stage.x[mt][1].x, stage.x[mt][0].y,
                stage.x[mt][1].y, stage.codes[nt].x, stage.codes[nt].y);
            acc[mt][nt][0] += (float)c[0] * (stage.da[mt][0] * stage.scale[nt][0][0]);
            acc[mt][nt][1] += (float)c[1] * (stage.da[mt][0] * stage.scale[nt][1][0]);
            acc[mt][nt][2] += (float)c[2] * (stage.da[mt][1] * stage.scale[nt][0][0]);
            acc[mt][nt][3] += (float)c[3] * (stage.da[mt][1] * stage.scale[nt][1][0]);
        }
    }
}

template <int MT, int NT, int HALVES>
__device__ __forceinline__ void int8_projection_tc_body(
    const signed char* aq,
    const float* ad,
    const signed char* wq,
    const float* wd,
    float* out,
    unsigned int m,
    unsigned int k,
    unsigned int n,
    const float* addend,
    int addend_mode
) {
    unsigned int col_base = (blockIdx.x * TCI_WARPS + threadIdx.y) * (8 * NT);
    unsigned int row_base = blockIdx.y * (16 * MT);
    if (col_base >= n || row_base >= m) {
        return;
    }
    unsigned int lane = threadIdx.x;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3;
    unsigned int runs = k / 32;
    // The offsets this lane's fragments read (`8 t` into a run's codes and activations, or `4 t`
    // into each half) and
    // the scales of its rows and of its two result columns; reads past the edge repeat the
    // last row or column, stores skip them.
    unsigned int a_at[MT][2];
    unsigned int a_scale_at[MT][2];
    unsigned int b_at[NT];
    unsigned int c_scale_at[NT][2];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            unsigned int row = min(row_base + mt * 16 + g + 8 * half, m - 1);
            a_at[mt][half] = row * k + 8 / HALVES * t;
            a_scale_at[mt][half] = row * runs;
        }
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        b_at[nt] = min(col_base + nt * 8 + g, n - 1) * k + 8 / HALVES * t;
        c_scale_at[nt][0] = min(col_base + nt * 8 + 2 * t, n - 1) * runs;
        c_scale_at[nt][1] = min(col_base + nt * 8 + 2 * t + 1, n - 1) * runs;
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[mt][nt][i] = 0.0f;
            }
        }
    }
    Int8Stage<MT, NT, HALVES> current;
    int8_projection_load<MT, NT, HALVES>(
        current, aq, ad, wq, wd, a_at, a_scale_at, b_at, c_scale_at, 0);
#pragma unroll 1
    for (unsigned int run = 1; run < runs; run++) {
        Int8Stage<MT, NT, HALVES> next;
        int8_projection_load<MT, NT, HALVES>(
            next, aq, ad, wq, wd, a_at, a_scale_at, b_at, c_scale_at, run);
        int8_projection_run<MT, NT, HALVES>(acc, current);
        current = next;
    }
    int8_projection_run<MT, NT, HALVES>(acc, current);
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                tci_store(out, addend, addend_mode, acc[mt][nt][i],
                    row_base + mt * 16 + g + 8 * (i >> 1),
                    col_base + nt * 8 + 2 * t + (i & 1), m, n);
            }
        }
    }
}

#define INT8_PROJECTION_TC_ARGS                                                   \
    const signed char* aq, const float* ad, const signed char* wq,               \
    const float* wd, float* out, unsigned int m, unsigned int k, unsigned int n, \
    const float* addend, int addend_mode
#define INT8_PROJECTION_TC_PASS aq, ad, wq, wd, out, m, k, n, addend, addend_mode

extern "C" __global__ void int8_projection_tc4x4_kernel(INT8_PROJECTION_TC_ARGS) {
    int8_projection_tc_body<4, 4, 1>(INT8_PROJECTION_TC_PASS);
}
extern "C" __global__ void int8_projection_tc4x2_kernel(INT8_PROJECTION_TC_ARGS) {
    int8_projection_tc_body<4, 2, 1>(INT8_PROJECTION_TC_PASS);
}
extern "C" __global__ void int8_projection_tc2x2_kernel(INT8_PROJECTION_TC_ARGS) {
    int8_projection_tc_body<2, 2, 1>(INT8_PROJECTION_TC_PASS);
}
extern "C" __global__ void int8_halves_tc4x2_kernel(INT8_PROJECTION_TC_ARGS) {
    int8_projection_tc_body<4, 2, 2>(INT8_PROJECTION_TC_PASS);
}
extern "C" __global__ void int8_halves_tc2x2_kernel(INT8_PROJECTION_TC_ARGS) {
    int8_projection_tc_body<2, 2, 2>(INT8_PROJECTION_TC_PASS);
}

// ---- IQ2_XXS, IQ2_XS, IQ2_S ----
// A super-block of 256 values is eight runs of 32; a run is four groups of
// eight, each a grid entry (two words of four values), a sign byte and a
// sub-block scale: `(2 nib + 1) / 8` (`nib` four bits), one scale to a run for
// IQ2_XXS and one to two groups (16 values) for the others, hence `k16`
// products: the lane `t` of a column decodes the word `t & 1` of the group
// `2 h + (t >> 1)` for half `h` of the run, which is the values `16 h + 4 t ..`
// the A fragment reads. `grids` holds the three grids as words, in the order
// IQ2_XXS (512), IQ2_XS (1024), IQ2_S (2048) (`iq2_grids_export_kernel`).

#define TCI_FORMAT_XXS 0
#define TCI_FORMAT_XS 1
#define TCI_FORMAT_S 2

__device__ __forceinline__ unsigned int tci_word(const unsigned char* block, unsigned int offset) {
    return *reinterpret_cast<const unsigned int*>(block + offset);
}

// `ksigns_iq2xs`: a 7-bit sign pattern plus the bit making the count of
// negatives even.
__device__ __forceinline__ unsigned int tci_signs(unsigned int index) {
    index &= 0x7Fu;
    return index | ((__popc(index) & 1u) << 7);
}

// Bytes 0xFF where the four low bits of `bits` are set.
__device__ __forceinline__ unsigned int tci_sign_mask(unsigned int bits) {
    return (((bits & 0xFu) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// The four signed values of word `half` of group `l` of run `ib`. `qh` is IQ2_S's byte of
// high index bits of the run (`tci_run_byte` of the super-block's eight), unused otherwise.
__device__ __forceinline__ unsigned int tci_iq2_word(
    int format, const unsigned int* grid, const unsigned char* block,
    unsigned int ib, unsigned int l, unsigned int half, unsigned int qh
) {
    unsigned int index;
    unsigned int signs;
    if (format == TCI_FORMAT_XXS) {
        index = (tci_word(block, 8 * ib) >> (8 * l)) & 0xFFu;
        signs = tci_signs(tci_word(block, 8 * ib + 4) >> (7 * l));
    } else if (format == TCI_FORMAT_XS) {
        unsigned int code = (tci_word(block, 8 * ib + 4 * (l / 2)) >> (16 * (l % 2))) & 0xFFFFu;
        index = code & 511u;
        signs = tci_signs(code >> 9);
    } else {
        index = ((tci_word(block, 4 * ib) >> (8 * l)) & 0xFFu) | (((qh >> (2 * l)) & 3u) << 8);
        signs = (tci_word(block, 32 + 4 * ib) >> (8 * l)) & 0xFFu;
    }
    unsigned int mask = tci_sign_mask(signs >> (4 * half));
    return __vsub4(grid[2 * index + half] ^ mask, mask);
}

// Byte `ib` of the eight bytes `low`, `high` of a super-block (IQ2_XS and IQ2_S keep one
// byte a run of scales, IQ2_S one of high index bits).
__device__ __forceinline__ unsigned int tci_run_byte(unsigned int low, unsigned int high, unsigned int ib) {
    return ((ib < 4 ? low : high) >> (8 * (ib & 3))) & 0xFFu;
}

// The odd integer scale `2 nib + 1` of half `h` of run `ib`: IQ2_XXS keeps one `nib` to the run
// in the top four bits of its second word, the others `scale_byte` (a nibble a half).
__device__ __forceinline__ int tci_iq2_scale(
    int format, const unsigned char* block, unsigned int ib, unsigned int h, unsigned int scale_byte
) {
    unsigned int nib = format == TCI_FORMAT_XXS
        ? tci_word(block, 8 * ib + 4) >> 28
        : (scale_byte >> (4 * h)) & 0xFu;
    return (int)(2 * nib + 1);
}

template <int MT, int NT>
__device__ __forceinline__ void iq2_matmul_rows_tc_body(
    int format,
    const unsigned int* grids,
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
    const unsigned long long* skipped_rows
) {
    if (skipped_rows) {
        m -= *skipped_rows;
    }
    __shared__ unsigned int grid[2048];
    unsigned int words = format == TCI_FORMAT_XXS ? 512u : (format == TCI_FORMAT_XS ? 1024u : 2048u);
    const unsigned int* source =
        grids + (format == TCI_FORMAT_XXS ? 0u : (format == TCI_FORMAT_XS ? 512u : 1536u));
    for (unsigned int i = threadIdx.y * blockDim.x + threadIdx.x; i < words; i += blockDim.x * blockDim.y) {
        grid[i] = source[i];
    }
    __syncthreads();
    unsigned int block_bytes = format == TCI_FORMAT_XXS ? 64u : (format == TCI_FORMAT_XS ? 72u : 80u);
    unsigned long long col_base =
        ((unsigned long long)blockIdx.x * TCI_WARPS + threadIdx.y) * (8 * NT);
    unsigned long long row_base = (unsigned long long)blockIdx.y * (16 * MT);
    if (col_base >= n || row_base >= m) {
        return;
    }
    unsigned int lane = threadIdx.x;
    unsigned int g = lane >> 2;
    unsigned int t = lane & 3;
    unsigned long long runs = k / 32;
    unsigned long long super_blocks = k / 256;
    unsigned long long a_row[MT][2];
    unsigned long long b_col[NT];
    unsigned long long c_col[NT][2];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        a_row[mt][0] = min(row_base + mt * 16 + g, m - 1);
        a_row[mt][1] = min(row_base + mt * 16 + g + 8, m - 1);
    }
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
        b_col[nt] = min(col_base + nt * 8 + g, n - 1);
        c_col[nt][0] = min(col_base + nt * 8 + 2 * t, n - 1);
        c_col[nt][1] = min(col_base + nt * 8 + 2 * t + 1, n - 1);
    }
    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                acc[mt][nt][i] = 0.0f;
            }
        }
    }
    // The scale bytes of IQ2_XS (at 64) and IQ2_S (at 72) and IQ2_S's high index bits (at 64):
    // eight bytes a super-block, read once for its eight runs.
    unsigned int scale_at = format == TCI_FORMAT_XS ? 64u : 72u;
    for (unsigned long long sb = 0; sb < super_blocks; sb++) {
        unsigned int scale_low[NT][2];
        unsigned int scale_high[NT][2];
        float column_d[NT][2];
        unsigned int qh_low[NT];
        unsigned int qh_high[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned long long index = c_col[nt][j] * super_blocks + sb;
                const unsigned char* own = blocks + index * block_bytes;
                column_d[nt][j] = d[index] * 0.125f;
                scale_low[nt][j] = 0;
                scale_high[nt][j] = 0;
                if (format != TCI_FORMAT_XXS) {
                    scale_low[nt][j] = tci_word(own, scale_at);
                    scale_high[nt][j] = tci_word(own, scale_at + 4);
                }
            }
            qh_low[nt] = 0;
            qh_high[nt] = 0;
            if (format == TCI_FORMAT_S) {
                const unsigned char* block = blocks + (b_col[nt] * super_blocks + sb) * block_bytes;
                qh_low[nt] = tci_word(block, 64);
                qh_high[nt] = tci_word(block, 68);
            }
        }
#pragma unroll
        for (unsigned int ib = 0; ib < 8; ib++) {
            unsigned long long run = sb * 8 + ib;
            unsigned int b[NT][2];
            int scale[NT][2][2];
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const unsigned char* block = blocks + (b_col[nt] * super_blocks + sb) * block_bytes;
                unsigned int qh = tci_run_byte(qh_low[nt], qh_high[nt], ib);
#pragma unroll
                for (unsigned int h = 0; h < 2; h++) {
                    b[nt][h] = tci_iq2_word(format, grid, block, ib, 2 * h + (t >> 1), t & 1, qh);
                }
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const unsigned char* own =
                        blocks + (c_col[nt][j] * super_blocks + sb) * block_bytes;
                    unsigned int scale_byte = tci_run_byte(scale_low[nt][j], scale_high[nt][j], ib);
                    scale[nt][j][0] = tci_iq2_scale(format, own, ib, 0, scale_byte);
                    scale[nt][j][1] = tci_iq2_scale(format, own, ib, 1, scale_byte);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                unsigned int x_lo[2];
                unsigned int x_hi[2];
#pragma unroll
                for (unsigned int h = 0; h < 2; h++) {
                    x_lo[h] = *reinterpret_cast<const unsigned int*>(
                        aq + a_row[mt][0] * k + run * 32 + 16 * h + 4 * t);
                    x_hi[h] = *reinterpret_cast<const unsigned int*>(
                        aq + a_row[mt][1] * k + run * 32 + 16 * h + 4 * t);
                }
                float da_lo = ad[a_row[mt][0] * runs + run];
                float da_hi = ad[a_row[mt][1] * runs + run];
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    int first[4] = {0, 0, 0, 0};
                    int second[4] = {0, 0, 0, 0};
                    tc_mma_s8_k16(first, x_lo[0], x_hi[0], b[nt][0]);
                    tc_mma_s8_k16(second, x_lo[1], x_hi[1], b[nt][1]);
                    int total[4];
                    total[0] = scale[nt][0][0] * first[0] + scale[nt][0][1] * second[0];
                    total[1] = scale[nt][1][0] * first[1] + scale[nt][1][1] * second[1];
                    total[2] = scale[nt][0][0] * first[2] + scale[nt][0][1] * second[2];
                    total[3] = scale[nt][1][0] * first[3] + scale[nt][1][1] * second[3];
                    acc[mt][nt][0] += (float)total[0] * (da_lo * column_d[nt][0]);
                    acc[mt][nt][1] += (float)total[1] * (da_lo * column_d[nt][1]);
                    acc[mt][nt][2] += (float)total[2] * (da_hi * column_d[nt][0]);
                    acc[mt][nt][3] += (float)total[3] * (da_hi * column_d[nt][1]);
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                tci_store(out, addend, addend_mode, acc[mt][nt][i],
                    row_base + mt * 16 + g + 8 * (i >> 1),
                    col_base + nt * 8 + 2 * t + (i & 1), m, n);
            }
        }
    }
}

#define IQ2_TC_ARGS                                                               \
    int format, const unsigned int* grids, const signed char* aq, const float* ad, \
    const unsigned char* blocks, const float* d, float* out, unsigned long long m, \
    unsigned long long k, unsigned long long n, const float* addend,             \
    int addend_mode, const unsigned long long* skipped_rows
#define IQ2_TC_PASS format, grids, aq, ad, blocks, d, out, m, k, n, addend, addend_mode, skipped_rows

extern "C" __global__ void iq2_matmul_rows_tc2x2_kernel(IQ2_TC_ARGS) {
    iq2_matmul_rows_tc_body<2, 2>(IQ2_TC_PASS);
}
extern "C" __global__ void iq2_matmul_rows_tc1x2_kernel(IQ2_TC_ARGS) {
    iq2_matmul_rows_tc_body<1, 2>(IQ2_TC_PASS);
}
extern "C" __global__ void iq2_matmul_rows_tc1x1_kernel(IQ2_TC_ARGS) {
    iq2_matmul_rows_tc_body<1, 1>(IQ2_TC_PASS);
}
