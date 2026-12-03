// Tessera int8 tensor-core kernels (mma.sync s8, compute 8.0+: RTX 30 series and newer): prompt products straight
// from the quantised weights, the way llama.cpp's MMQ works. The tokens are rounded to 8 bits per 32 values
// (scale and sum kept); the weights are unpacked to int8 in shared memory with their scales (and mins); every
// 32 values of k give one integer tensor-core product per 16 x 8 tile, scaled per (row, token).
// Compiled to its own PTX (compute_80); older GPUs keep the f16 tensor-core path.
#include <cuda_fp16.h>
#include <stdint.h>

typedef unsigned char u8;

__device__ __forceinline__ float h2f(const u8* b, int o) {
    unsigned short u = (unsigned short)b[o] | ((unsigned short)b[o + 1] << 8);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}
// 4 bytes from a 2-aligned address
__device__ __forceinline__ uint32_t ld2x2(const u8* p) {
    const unsigned short* h = (const unsigned short*)p;
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

// Tokens to 8 bits per 32 values: xq, scale xd, and xs = xd * sum(xq) (for the K-quant minimums). One warp per block.
extern "C" __global__ void quantize_q8_1(const float* x, signed char* xq, float* xd, float* xs, int n) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 32 >= n) return;
    const float v = x[blk * 32 + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float d = a / 127.f;
    const int q = d == 0.f ? 0 : __float2int_rn(v / d);
    xq[blk * 32 + lane] = (signed char)q;
    int s = q;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) {
        xd[blk] = d;
        xs[blk] = d * s;
    }
}

// ---- one stage = 128 values of k = 4 blocks of 32, for 128 weight rows; two threads per row, each unpacks 64
// values (2 blocks) into the int8 tile and writes their scales: sc[q] = (scale of values 0..15, of 16..31, min) so
// that w = scale * q - min ----
#define BM 128
#define BN 64
#define AST 144  // bytes per tile row: 128 + 16 (no bank conflicts on the fragment loads)

struct Sc {
    float lo, hi, o;
};

struct MQ8_0 {
    static constexpr int TS = 34, QK = 32, KS = 32;
    // blocks 2h, 2h+1 of the stage
    static __device__ __forceinline__ void unpack(const u8* row, int stage, int h, signed char* dst, Sc* sc) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int q = 2 * h + k;
            const u8* b = row + (size_t)(stage * 4 + q) * 34;
            uint32_t w[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) w[i] = ld2x2(b + 2 + 4 * i);
            *(uint4*)(dst + 32 * q) = make_uint4(w[0], w[1], w[2], w[3]);
            *(uint4*)(dst + 32 * q + 16) = make_uint4(w[4], w[5], w[6], w[7]);
            const float d = h2f(b, 0);
            sc[q] = {d, d, 0.f};
        }
    }
};
struct MQ4_0 {
    static constexpr int TS = 18, QK = 32, KS = 32;
    static __device__ __forceinline__ void unpack(const u8* row, int stage, int h, signed char* dst, Sc* sc) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int q = 2 * h + k;
            const u8* b = row + (size_t)(stage * 4 + q) * 18;
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t w = ld2x2(b + 2 + 4 * i);
                // nibble - 8 per byte (wraps to the signed value)
                lo[i] = __vsub4(w & 0x0f0f0f0f, 0x08080808);
                hi[i] = __vsub4((w >> 4) & 0x0f0f0f0f, 0x08080808);
            }
            *(uint4*)(dst + 32 * q) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            *(uint4*)(dst + 32 * q + 16) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            const float d = h2f(b, 0);
            sc[q] = {d, d, 0.f};
        }
    }
};
struct MQ4_K {
    static constexpr int TS = 144, QK = 256, KS = 32;
    // stage s: blocks 4s..4s+3 of the superblock (stage / 2); thread h: quant bytes 32 * (2 * (s & 1) + h) hold
    // block 2p (low nibbles) and 2p+1 (high nibbles), p = 2 * (s & 1) + h
    static __device__ __forceinline__ void unpack(const u8* row, int stage, int h, signed char* dst, Sc* sc) {
        const u8* b = row + (size_t)(stage >> 1) * 144;
        const int p = 2 * (stage & 1) + h;
        const uint4* src = (const uint4*)(b + 16 + 32 * p);
        const uint4 v0 = src[0], v1 = src[1];
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        uint32_t lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo[i] = w[i] & 0x0f0f0f0f;
            hi[i] = (w[i] >> 4) & 0x0f0f0f0f;
        }
        *(uint4*)(dst + 64 * h) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        *(uint4*)(dst + 64 * h + 16) = make_uint4(lo[4], lo[5], lo[6], lo[7]);
        *(uint4*)(dst + 64 * h + 32) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        *(uint4*)(dst + 64 * h + 48) = make_uint4(hi[4], hi[5], hi[6], hi[7]);
        const float d = h2f(b, 0), dm = h2f(b, 2);
        int s0, m0, s1, m1;
        scale_min_k4(2 * p, b + 4, s0, m0);
        scale_min_k4(2 * p + 1, b + 4, s1, m1);
        sc[2 * h] = {d * s0, d * s0, dm * m0};
        sc[2 * h + 1] = {d * s1, d * s1, dm * m1};
    }
};
struct MQ5_K {
    static constexpr int TS = 176, QK = 256, KS = 32;
    static __device__ __forceinline__ void unpack(const u8* row, int stage, int h, signed char* dst, Sc* sc) {
        const u8* b = row + (size_t)(stage >> 1) * 176;
        const int p = 2 * (stage & 1) + h;
        const uint4* src = (const uint4*)(b + 48 + 32 * p);
        const uint4* qh = (const uint4*)(b + 16);
        const uint4 v0 = src[0], v1 = src[1], h0 = qh[0], h1 = qh[1];
        const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        const uint32_t hb[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        uint32_t lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo[i] = (w[i] & 0x0f0f0f0f) | (((hb[i] >> (2 * p)) & 0x01010101) << 4);
            hi[i] = ((w[i] >> 4) & 0x0f0f0f0f) | (((hb[i] >> (2 * p + 1)) & 0x01010101) << 4);
        }
        *(uint4*)(dst + 64 * h) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
        *(uint4*)(dst + 64 * h + 16) = make_uint4(lo[4], lo[5], lo[6], lo[7]);
        *(uint4*)(dst + 64 * h + 32) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        *(uint4*)(dst + 64 * h + 48) = make_uint4(hi[4], hi[5], hi[6], hi[7]);
        const float d = h2f(b, 0), dm = h2f(b, 2);
        int s0, m0, s1, m1;
        scale_min_k4(2 * p, b + 4, s0, m0);
        scale_min_k4(2 * p + 1, b + 4, s1, m1);
        sc[2 * h] = {d * s0, d * s0, dm * m0};
        sc[2 * h + 1] = {d * s1, d * s1, dm * m1};
    }
};
struct MQ6_K {
    static constexpr int TS = 210, QK = 256, KS = 16;
    // stage s = half n of the superblock: values l + 32 g (g = 0..3) from ql[l] / ql[l + 32] (low / high nibble) and
    // 2 bits of qh[l]; thread h takes l = 16 h .. 16 h + 15 of every g. Superblocks are only 2-aligned.
    static __device__ __forceinline__ void unpack(const u8* row, int stage, int h, signed char* dst, Sc* sc) {
        const u8* b = row + (size_t)(stage >> 1) * 210;
        const int n = stage & 1;
        const u8* ql = b + 64 * n + 16 * h;
        const u8* qh = b + 128 + 32 * n + 16 * h;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = ld2x2(ql + 4 * i), c = ld2x2(ql + 32 + 4 * i), hh = ld2x2(qh + 4 * i);
            const uint32_t v0 = (a & 0x0f0f0f0f) | ((hh & 0x03030303) << 4);
            const uint32_t v1 = (c & 0x0f0f0f0f) | (((hh >> 2) & 0x03030303) << 4);
            const uint32_t v2 = ((a >> 4) & 0x0f0f0f0f) | (((hh >> 4) & 0x03030303) << 4);
            const uint32_t v3 = ((c >> 4) & 0x0f0f0f0f) | (((hh >> 6) & 0x03030303) << 4);
            *(uint32_t*)(dst + 0 + 16 * h + 4 * i) = __vsub4(v0, 0x20202020);
            *(uint32_t*)(dst + 32 + 16 * h + 4 * i) = __vsub4(v1, 0x20202020);
            *(uint32_t*)(dst + 64 + 16 * h + 4 * i) = __vsub4(v2, 0x20202020);
            *(uint32_t*)(dst + 96 + 16 * h + 4 * i) = __vsub4(v3, 0x20202020);
        }
        const float d = h2f(b, 208);
        const signed char* s = (const signed char*)(b + 192 + 8 * n);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int g = 2 * h + k;
            sc[g] = {d * (float)s[2 * g], d * (float)s[2 * g + 1], 0.f};
        }
    }
};

__device__ __forceinline__ void mma_k32(int& d0, int& d1, int& d2, int& d3, int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void mma_k16(int& d0, int& d1, int& d2, int& d3, int a0, int a1, int b0) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

// y[t * rows + r] = sum_k W[r][k] x[t][k] for a 128 x 64 tile per block: 8 warps (4 x 2), each 32 x 32 = 2 x 4 tiles
// of 16 x 8. k goes in stages of 128 (4 blocks of 32); the tokens of the next stage are loaded into registers while
// this one is multiplied. cols % 128 == 0.
template <class T>
__device__ __forceinline__ void mmq_body(const u8* w, const signed char* xq, const float* xd, const float* xs, float* y, int rows,
                                         int cols, int nb) {
    __shared__ __align__(16) signed char as[BM * AST];
    __shared__ __align__(16) signed char bs[BN * AST];
    __shared__ Sc asc[BM][4];
    __shared__ float2 bsc[BN][4];  // (scale, scale * sum)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    const size_t row_bytes = (size_t)(cols / T::QK) * T::TS;
    const int nkb = cols / 32, stages = cols / 128;
    // weights: thread -> (row, half); tokens: thread -> 2 pieces of 16 bytes
    const int ar = tid >> 1, ah = tid & 1;
    const u8* wrow = w + (size_t)min(m0 + ar, rows - 1) * row_bytes;
    const bool aok = m0 + ar < rows;
    const int br = tid >> 2, bc = (tid & 3) * 32;
    const bool bok = n0 + br < nb;
    const signed char* xrow = xq + (size_t)min(n0 + br, nb - 1) * cols;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    uint4 xb0 = make_uint4(0, 0, 0, 0), xb1 = xb0;
    if (bok) {
        xb0 = *(const uint4*)(xrow + bc);
        xb1 = *(const uint4*)(xrow + bc + 16);
    }
    for (int st = 0; st < stages; ++st) {
        __syncthreads();
        // this stage's weights straight into the tile, the tokens from the registers
        if (aok) {
            T::unpack(wrow, st, ah, as + ar * AST, asc[ar]);
        } else {
            *(uint4*)(as + ar * AST + 64 * ah) = make_uint4(0, 0, 0, 0);
            *(uint4*)(as + ar * AST + 64 * ah + 16) = make_uint4(0, 0, 0, 0);
            *(uint4*)(as + ar * AST + 64 * ah + 32) = make_uint4(0, 0, 0, 0);
            *(uint4*)(as + ar * AST + 64 * ah + 48) = make_uint4(0, 0, 0, 0);
            asc[ar][2 * ah] = {0.f, 0.f, 0.f};
            asc[ar][2 * ah + 1] = {0.f, 0.f, 0.f};
        }
        *(uint4*)(bs + br * AST + bc) = xb0;
        *(uint4*)(bs + br * AST + bc + 16) = xb1;
        {
            const int r = tid >> 2, q = tid & 3;
            const bool ok = n0 + r < nb;
            const size_t o = (size_t)(n0 + r) * nkb + st * 4 + q;
            bsc[r][q] = ok ? make_float2(xd[o], xs[o]) : make_float2(0.f, 0.f);
        }
        if (st + 1 < stages && bok) {
            xb0 = *(const uint4*)(xrow + (st + 1) * 128 + bc);
            xb1 = *(const uint4*)(xrow + (st + 1) * 128 + bc + 16);
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const signed char* p = as + (wm + 16 * i + g) * AST + 32 * q + 4 * t;
                a[i][0] = *(const int*)p;
                a[i][1] = *(const int*)(p + 8 * AST);
                a[i][2] = *(const int*)(p + 16);
                a[i][3] = *(const int*)(p + 8 * AST + 16);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const signed char* p = bs + (wn + 8 * j + g) * AST + 32 * q + 4 * t;
                b[j][0] = *(const int*)p;
                b[j][1] = *(const int*)(p + 16);
            }
            float2 tb[4][2];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                tb[j][0] = bsc[wn + 8 * j + 2 * t][q];
                tb[j][1] = bsc[wn + 8 * j + 2 * t + 1][q];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const Sc s0 = asc[wm + 16 * i + g][q], s1 = asc[wm + 16 * i + g + 8][q];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 c0 = tb[j][0], c1 = tb[j][1];
                    if (T::KS == 32) {
                        int x0, x1, x2, x3;
                        mma_k32(x0, x1, x2, x3, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                        acc[i][j][0] += s0.lo * c0.x * (float)x0 - s0.o * c0.y;
                        acc[i][j][1] += s0.lo * c1.x * (float)x1 - s0.o * c1.y;
                        acc[i][j][2] += s1.lo * c0.x * (float)x2 - s1.o * c0.y;
                        acc[i][j][3] += s1.lo * c1.x * (float)x3 - s1.o * c1.y;
                    } else {
                        int x0, x1, x2, x3, z0, z1, z2, z3;
                        mma_k16(x0, x1, x2, x3, a[i][0], a[i][1], b[j][0]);
                        mma_k16(z0, z1, z2, z3, a[i][2], a[i][3], b[j][1]);
                        acc[i][j][0] += c0.x * (s0.lo * (float)x0 + s0.hi * (float)z0);
                        acc[i][j][1] += c1.x * (s0.lo * (float)x1 + s0.hi * (float)z1);
                        acc[i][j][2] += c0.x * (s1.lo * (float)x2 + s1.hi * (float)z2);
                        acc[i][j][3] += c1.x * (s1.lo * (float)x3 + s1.hi * (float)z3);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = m0 + wm + 16 * i + g, c0 = n0 + wn + 8 * j + 2 * t;
            if (r0 < rows && c0 < nb) y[(size_t)c0 * rows + r0] = acc[i][j][0];
            if (r0 < rows && c0 + 1 < nb) y[(size_t)(c0 + 1) * rows + r0] = acc[i][j][1];
            if (r0 + 8 < rows && c0 < nb) y[(size_t)c0 * rows + r0 + 8] = acc[i][j][2];
            if (r0 + 8 < rows && c0 + 1 < nb) y[(size_t)(c0 + 1) * rows + r0 + 8] = acc[i][j][3];
        }
}

#define MMQ(name, T)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256) mmq_##name(const u8* w, const signed char* xq, const float* xd,  \
                                                                 const float* xs, float* y, int rows, int cols, int nb) { \
        mmq_body<T>(w, xq, xd, xs, y, rows, cols, nb);                                                                  \
    }
MMQ(q8_0, MQ8_0)
MMQ(q4_0, MQ4_0)
MMQ(q4_k, MQ4_K)
MMQ(q5_k, MQ5_K)
MMQ(q6_k, MQ6_K)
