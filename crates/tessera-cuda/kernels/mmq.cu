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

// ---- one stage = 128 values of k = 4 blocks of 32, for 128 weight rows; two threads per row. `fetch` reads the
// raw words of a stage into registers (issued a stage early, so the loads overlap the products), `store` unpacks
// them into the int8 tile and writes the scales: sc[q] = (scale of values 0..15, of 16..31, min), w = s * q - min ----
#define BM 128
#define BN 128
#define AST 144  // bytes per tile row: 128 + 16 (no bank conflicts on the fragment loads)

struct Sc {
    float lo, hi, o;
};

__device__ __forceinline__ float lo_half(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w & 0xffff))); }
__device__ __forceinline__ float hi_half(uint32_t w) { return __half2float(__ushort_as_half((unsigned short)(w >> 16))); }
// byte k (0..11) of the K-quant scale bytes held in three words
__device__ __forceinline__ int kbyte(uint32_t s0, uint32_t s1, uint32_t s2, int k) {
    const uint32_t w = k < 4 ? s0 : (k < 8 ? s1 : s2);
    return (int)((w >> (8 * (k & 3))) & 0xff);
}
__device__ __forceinline__ void scale_min_w(int j, uint32_t s0, uint32_t s1, uint32_t s2, int& d, int& m) {
    if (j < 4) {
        d = kbyte(s0, s1, s2, j) & 63;
        m = kbyte(s0, s1, s2, j + 4) & 63;
    } else {
        d = (kbyte(s0, s1, s2, j + 4) & 15) | ((kbyte(s0, s1, s2, j - 4) >> 6) << 4);
        m = (kbyte(s0, s1, s2, j + 4) >> 4) | ((kbyte(s0, s1, s2, j) >> 6) << 4);
    }
}
__device__ __forceinline__ void st4(signed char* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) { *(uint4*)p = make_uint4(a, b, c, d); }

struct MQ8_0 {
    static constexpr int TS = 34, QK = 32, KS = 32, NR = 18;
    // blocks 2h, 2h+1 of the stage: 8 quant words + the scale each
    static __device__ __forceinline__ void fetch(const u8* row, int stage, int h, uint32_t* r) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const u8* b = row + (size_t)(stage * 4 + 2 * h + k) * 34;
#pragma unroll
            for (int i = 0; i < 8; ++i) r[9 * k + i] = ld2x2(b + 2 + 4 * i);
            r[9 * k + 8] = *(const unsigned short*)b;
        }
    }
    static __device__ __forceinline__ void store(const uint32_t* r, int stage, int h, signed char* dst, Sc* sc) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int q = 2 * h + k;
            st4(dst + 32 * q, r[9 * k], r[9 * k + 1], r[9 * k + 2], r[9 * k + 3]);
            st4(dst + 32 * q + 16, r[9 * k + 4], r[9 * k + 5], r[9 * k + 6], r[9 * k + 7]);
            const float d = lo_half(r[9 * k + 8]);
            sc[q] = {d, d, 0.f};
        }
    }
};
struct MQ4_0 {
    static constexpr int TS = 18, QK = 32, KS = 32, NR = 10;
    static __device__ __forceinline__ void fetch(const u8* row, int stage, int h, uint32_t* r) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const u8* b = row + (size_t)(stage * 4 + 2 * h + k) * 18;
#pragma unroll
            for (int i = 0; i < 4; ++i) r[5 * k + i] = ld2x2(b + 2 + 4 * i);
            r[5 * k + 4] = *(const unsigned short*)b;
        }
    }
    static __device__ __forceinline__ void store(const uint32_t* r, int stage, int h, signed char* dst, Sc* sc) {
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int q = 2 * h + k;
            uint32_t lo[4], hi[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                // nibble - 8 per byte (wraps to the signed value)
                lo[i] = __vsub4(r[5 * k + i] & 0x0f0f0f0f, 0x08080808);
                hi[i] = __vsub4((r[5 * k + i] >> 4) & 0x0f0f0f0f, 0x08080808);
            }
            st4(dst + 32 * q, lo[0], lo[1], lo[2], lo[3]);
            st4(dst + 32 * q + 16, hi[0], hi[1], hi[2], hi[3]);
            const float d = lo_half(r[5 * k + 4]);
            sc[q] = {d, d, 0.f};
        }
    }
};
struct MQ4_K {
    static constexpr int TS = 144, QK = 256, KS = 32, NR = 12;
    // stage s: blocks 4s..4s+3 of superblock s / 2; thread h: quant bytes 32 p (p = 2 (s & 1) + h) hold block 2p (low
    // nibbles) and 2p + 1 (high nibbles). Words: 8 quant, d|dmin, 3 scale words.
    static __device__ __forceinline__ void fetch(const u8* row, int stage, int h, uint32_t* r) {
        const u8* b = row + (size_t)(stage >> 1) * 144;
        const int p = 2 * (stage & 1) + h;
        const uint4* src = (const uint4*)(b + 16 + 32 * p);
        const uint4 v0 = src[0], v1 = src[1], hd = *(const uint4*)b;
        r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
        r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
        r[8] = hd.x; r[9] = hd.y; r[10] = hd.z; r[11] = hd.w;
    }
    static __device__ __forceinline__ void store(const uint32_t* r, int stage, int h, signed char* dst, Sc* sc) {
        const int p = 2 * (stage & 1) + h;
        uint32_t lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo[i] = r[i] & 0x0f0f0f0f;
            hi[i] = (r[i] >> 4) & 0x0f0f0f0f;
        }
        st4(dst + 64 * h, lo[0], lo[1], lo[2], lo[3]);
        st4(dst + 64 * h + 16, lo[4], lo[5], lo[6], lo[7]);
        st4(dst + 64 * h + 32, hi[0], hi[1], hi[2], hi[3]);
        st4(dst + 64 * h + 48, hi[4], hi[5], hi[6], hi[7]);
        const float d = lo_half(r[8]), dm = hi_half(r[8]);
        int s0, m0, s1, m1;
        scale_min_w(2 * p, r[9], r[10], r[11], s0, m0);
        scale_min_w(2 * p + 1, r[9], r[10], r[11], s1, m1);
        sc[2 * h] = {d * s0, d * s0, dm * m0};
        sc[2 * h + 1] = {d * s1, d * s1, dm * m1};
    }
};
struct MQ5_K {
    static constexpr int TS = 176, QK = 256, KS = 32, NR = 20;
    // as Q4_K plus the fifth bits (qh, 32 bytes at 16): words 8 quant, 8 qh, d|dmin, 3 scale words
    static __device__ __forceinline__ void fetch(const u8* row, int stage, int h, uint32_t* r) {
        const u8* b = row + (size_t)(stage >> 1) * 176;
        const int p = 2 * (stage & 1) + h;
        const uint4* src = (const uint4*)(b + 48 + 32 * p);
        const uint4 v0 = src[0], v1 = src[1], q0 = *(const uint4*)(b + 16), q1 = *(const uint4*)(b + 32), hd = *(const uint4*)b;
        r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
        r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
        r[8] = q0.x; r[9] = q0.y; r[10] = q0.z; r[11] = q0.w;
        r[12] = q1.x; r[13] = q1.y; r[14] = q1.z; r[15] = q1.w;
        r[16] = hd.x; r[17] = hd.y; r[18] = hd.z; r[19] = hd.w;
    }
    static __device__ __forceinline__ void store(const uint32_t* r, int stage, int h, signed char* dst, Sc* sc) {
        const int p = 2 * (stage & 1) + h;
        uint32_t lo[8], hi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            lo[i] = (r[i] & 0x0f0f0f0f) | (((r[8 + i] >> (2 * p)) & 0x01010101) << 4);
            hi[i] = ((r[i] >> 4) & 0x0f0f0f0f) | (((r[8 + i] >> (2 * p + 1)) & 0x01010101) << 4);
        }
        st4(dst + 64 * h, lo[0], lo[1], lo[2], lo[3]);
        st4(dst + 64 * h + 16, lo[4], lo[5], lo[6], lo[7]);
        st4(dst + 64 * h + 32, hi[0], hi[1], hi[2], hi[3]);
        st4(dst + 64 * h + 48, hi[4], hi[5], hi[6], hi[7]);
        const float d = lo_half(r[16]), dm = hi_half(r[16]);
        int s0, m0, s1, m1;
        scale_min_w(2 * p, r[17], r[18], r[19], s0, m0);
        scale_min_w(2 * p + 1, r[17], r[18], r[19], s1, m1);
        sc[2 * h] = {d * s0, d * s0, dm * m0};
        sc[2 * h + 1] = {d * s1, d * s1, dm * m1};
    }
};
struct MQ6_K {
    static constexpr int TS = 210, QK = 256, KS = 16, NR = 14;
    // stage s = half n of the superblock: values l + 32 g (g = 0..3) from ql[l] / ql[l + 32] (low / high nibble) and 2
    // bits of qh[l]; thread h takes l = 16 h .. 16 h + 15 of every g. Superblocks are only 2-aligned.
    // Words: 4 ql, 4 ql+32, 4 qh, the 4 scale bytes of g = 2h, 2h+1, d.
    static __device__ __forceinline__ void fetch(const u8* row, int stage, int h, uint32_t* r) {
        const u8* b = row + (size_t)(stage >> 1) * 210;
        const int n = stage & 1;
        const u8* ql = b + 64 * n + 16 * h;
        const u8* qh = b + 128 + 32 * n + 16 * h;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r[i] = ld2x2(ql + 4 * i);
            r[4 + i] = ld2x2(ql + 32 + 4 * i);
            r[8 + i] = ld2x2(qh + 4 * i);
        }
        r[12] = ld2x2(b + 192 + 8 * n + 4 * h);
        r[13] = *(const unsigned short*)(b + 208);
    }
    static __device__ __forceinline__ void store(const uint32_t* r, int stage, int h, signed char* dst, Sc* sc) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = r[i], c = r[4 + i], hh = r[8 + i];
            *(uint32_t*)(dst + 0 + 16 * h + 4 * i) = __vsub4((a & 0x0f0f0f0f) | ((hh & 0x03030303) << 4), 0x20202020);
            *(uint32_t*)(dst + 32 + 16 * h + 4 * i) = __vsub4((c & 0x0f0f0f0f) | (((hh >> 2) & 0x03030303) << 4), 0x20202020);
            *(uint32_t*)(dst + 64 + 16 * h + 4 * i) = __vsub4(((a >> 4) & 0x0f0f0f0f) | (((hh >> 4) & 0x03030303) << 4), 0x20202020);
            *(uint32_t*)(dst + 96 + 16 * h + 4 * i) = __vsub4(((c >> 4) & 0x0f0f0f0f) | (((hh >> 6) & 0x03030303) << 4), 0x20202020);
        }
        const float d = lo_half(r[13]);
        const uint32_t s = r[12];
        sc[2 * h] = {d * (float)(signed char)(s & 0xff), d * (float)(signed char)((s >> 8) & 0xff), 0.f};
        sc[2 * h + 1] = {d * (float)(signed char)((s >> 16) & 0xff), d * (float)(signed char)(s >> 24), 0.f};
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

// y[t * rows + r] = sum_k W[r][k] x[t][k] for a 128 x 128 tile per block: 8 warps (4 x 2), each 32 rows x 64 tokens
// = 2 x 8 tiles of 16 x 8. k goes in stages of 128 (4 blocks of 32); the next stage's raw weights and tokens are
// read into registers while this one is multiplied. cols % 128 == 0.
template <class T>
__device__ __forceinline__ void mmq_body(const u8* w, const signed char* xq, const float* xd, const float* xs, float* y, int rows,
                                         int cols, int nb) {
    __shared__ __align__(16) signed char as[BM * AST];
    __shared__ __align__(16) signed char bs[BN * AST];
    __shared__ Sc asc[BM][4];
    __shared__ float2 bsc[BN][4];  // (scale, scale * sum)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 64;
    const size_t row_bytes = (size_t)(cols / T::QK) * T::TS;
    const int nkb = cols / 32, stages = cols / 128;
    // weights: thread -> (row, half); tokens: thread -> (token, 64-byte half); token scales: 2 per thread
    const int ar = tid >> 1, ah = tid & 1;
    const bool aok = m0 + ar < rows;
    const u8* wrow = w + (size_t)min(m0 + ar, rows - 1) * row_bytes;
    const bool bok = n0 + ar < nb;
    const signed char* xrow = xq + (size_t)min(n0 + ar, nb - 1) * cols + 64 * ah;
    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    uint32_t raw[T::NR];
    uint4 xv[4];
    float2 xs2[2];
    auto fetch = [&](int st) {
        T::fetch(wrow, st, ah, raw);
        const uint4* xp = (const uint4*)(xrow + st * 128);
#pragma unroll
        for (int k = 0; k < 4; ++k) xv[k] = xp[k];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int e = tid + 256 * k, r = e >> 2, q = e & 3;
            const size_t o = (size_t)min(n0 + r, nb - 1) * nkb + st * 4 + q;
            xs2[k] = make_float2(xd[o], xs[o]);
        }
    };
    fetch(0);
    for (int st = 0; st < stages; ++st) {
        __syncthreads();
        if (aok) {
            T::store(raw, st, ah, as + ar * AST, asc[ar]);
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) st4(as + ar * AST + 64 * ah + 16 * k, 0, 0, 0, 0);
            asc[ar][2 * ah] = {0.f, 0.f, 0.f};
            asc[ar][2 * ah + 1] = {0.f, 0.f, 0.f};
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) *(uint4*)(bs + ar * AST + 64 * ah + 16 * k) = bok ? xv[k] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int e = tid + 256 * k, r = e >> 2, q = e & 3;
            bsc[r][q] = n0 + r < nb ? xs2[k] : make_float2(0.f, 0.f);
        }
        __syncthreads();
        if (st + 1 < stages) fetch(st + 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int a[2][4];
            Sc sa[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const signed char* p = as + (wm + 16 * i + g) * AST + 32 * q + 4 * t;
                a[i][0] = *(const int*)p;
                a[i][1] = *(const int*)(p + 8 * AST);
                a[i][2] = *(const int*)(p + 16);
                a[i][3] = *(const int*)(p + 8 * AST + 16);
                sa[i][0] = asc[wm + 16 * i + g][q];
                sa[i][1] = asc[wm + 16 * i + g + 8][q];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const signed char* p = bs + (wn + 8 * j + g) * AST + 32 * q + 4 * t;
                const int b0 = *(const int*)p, b1 = *(const int*)(p + 16);
                const float2 c0 = bsc[wn + 8 * j + 2 * t][q], c1 = bsc[wn + 8 * j + 2 * t + 1][q];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const Sc s0 = sa[i][0], s1 = sa[i][1];
                    if (T::KS == 32) {
                        int x0, x1, x2, x3;
                        mma_k32(x0, x1, x2, x3, a[i][0], a[i][1], a[i][2], a[i][3], b0, b1);
                        acc[i][j][0] += s0.lo * c0.x * (float)x0 - s0.o * c0.y;
                        acc[i][j][1] += s0.lo * c1.x * (float)x1 - s0.o * c1.y;
                        acc[i][j][2] += s1.lo * c0.x * (float)x2 - s1.o * c0.y;
                        acc[i][j][3] += s1.lo * c1.x * (float)x3 - s1.o * c1.y;
                    } else {
                        int x0, x1, x2, x3, z0, z1, z2, z3;
                        mma_k16(x0, x1, x2, x3, a[i][0], a[i][1], b0);
                        mma_k16(z0, z1, z2, z3, a[i][2], a[i][3], b1);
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
        for (int j = 0; j < 8; ++j) {
            const int r0 = m0 + wm + 16 * i + g, c0 = n0 + wn + 8 * j + 2 * t;
            if (r0 < rows && c0 < nb) y[(size_t)c0 * rows + r0] = acc[i][j][0];
            if (r0 < rows && c0 + 1 < nb) y[(size_t)(c0 + 1) * rows + r0] = acc[i][j][1];
            if (r0 + 8 < rows && c0 < nb) y[(size_t)c0 * rows + r0 + 8] = acc[i][j][2];
            if (r0 + 8 < rows && c0 + 1 < nb) y[(size_t)(c0 + 1) * rows + r0 + 8] = acc[i][j][3];
        }
}

#define MMQ(name, T)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(256, 1) mmq_##name(const u8* w, const signed char* xq, const float* xd, \
                                                                    const float* xs, float* y, int rows, int cols, int nb) { \
        mmq_body<T>(w, xq, xd, xs, y, rows, cols, nb);                                                                  \
    }
MMQ(q8_0, MQ8_0)
MMQ(q4_0, MQ4_0)
MMQ(q4_k, MQ4_K)
MMQ(q5_k, MQ5_K)
MMQ(q6_k, MQ6_K)


// ---- flash attention for prompts in one pass (FlashAttention-2 style, f16 key/value cache) ----
// Same blocks as flash_tc (one per KV head and 64 rows, 4 warps of 16 rows; a row is a (token, query head) pair) but
// one pass over the keys in tiles of 64: the scaled queries stay in registers as mma operands, each tile's scores
// update a running max and sum per row (the output accumulators are rescaled in registers), and the probabilities
// go straight from the score registers into the P.V products; V comes in through ldmatrix.trans.
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *(uint32_t*)&h;
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const __half* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}

template <int HD>
__device__ __forceinline__ void flash2_body(const float* q, const __half* kc, const __half* vc, float* out, int nb, int n_head,
                                            int group, int hd, int kv_dim, int pos0, int window, float scale) {
    constexpr int BK = 64, LQ = HD + 8, NT = HD / 8, KC = HD / 16;
    __shared__ __align__(16) __half ks[BK * LQ];
    __shared__ __align__(16) __half vs[BK * LQ];
    const int n_kv = n_head / group, kh = blockIdx.x % n_kv;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = blockIdx.y * 64, nr = min(64, nb * group - r0);
    if (nr <= 0) return;
    // this thread's two rows: g and g + 8 of the warp's 16
    const int ra = warp * 16 + g, rb = ra + 8;
    const bool liva = ra < nr, livb = rb < nr;
    const int posa = pos0 + (r0 + min(ra, nr - 1)) / group, posb = pos0 + (r0 + min(rb, nr - 1)) / group;
    const int loa = window > 0 ? posa + 1 - window : 0, lob = window > 0 ? posb + 1 - window : 0;
    auto qrow = [&](int i) -> const float* {
        const int r = r0 + i, b = r / group, h = kh * group + r % group;
        return q + ((size_t)b * n_head + h) * hd;
    };
    const float* qa = qrow(min(ra, nr - 1));
    const float* qb = qrow(min(rb, nr - 1));
    // scaled queries as A fragments (row g / g+8, dims 16 kc + 2t (+1) and + 8)
    uint32_t qf[KC][4];
#pragma unroll
    for (int c = 0; c < KC; ++c) {
        const int d = 16 * c + 2 * t;
        auto v = [&](const float* r, bool live, int dd) { return live && dd < hd ? r[dd] * scale : 0.f; };
        qf[c][0] = pack_h2(v(qa, liva, d), v(qa, liva, d + 1));
        qf[c][1] = pack_h2(v(qb, livb, d), v(qb, livb, d + 1));
        qf[c][2] = pack_h2(v(qa, liva, d + 8), v(qa, liva, d + 9));
        qf[c][3] = pack_h2(v(qb, livb, d + 8), v(qb, livb, d + 9));
    }
    float o[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float ma = -1e30f, mb = -1e30f, sa = 0.f, sb = 0.f;
    const int b_first = r0 / group, b_last = (r0 + nr - 1) / group;
    const int k0 = window > 0 ? max(0, pos0 + b_first + 1 - window) : 0, k1 = pos0 + b_last + 1;
    for (int t0 = k0; t0 < k1; t0 += BK) {
        const int nk = min(BK, k1 - t0);
        __syncthreads();
        for (int e = tid; e < BK * (HD / 8); e += 128) {
            const int k = e / (HD / 8), c = (e % (HD / 8)) * 8;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (k < nk && c < hd) {
                const size_t off = (size_t)(t0 + k) * kv_dim + (size_t)kh * hd + c;
                kv = *(const uint4*)(kc + off);
                vv = *(const uint4*)(vc + off);
            }
            *(uint4*)(ks + k * LQ + c) = kv;
            *(uint4*)(vs + k * LQ + c) = vv;
        }
        __syncthreads();
        // scores: 16 rows x 64 keys per warp, 8 tiles of 16 x 8
        float s[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
            for (int c = 0; c < KC; ++c) {
                const __half* kp = ks + (8 * n + g) * LQ + 16 * c + 2 * t;
                mma_f16(s[n], qf[c][0], qf[c][1], qf[c][2], qf[c][3], *(const uint32_t*)kp, *(const uint32_t*)(kp + 8));
            }
        }
        // mask, running max (over the 4 threads of a row group), probabilities
        float mxa = -1e30f, mxb = -1e30f;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int kk = 8 * n + 2 * t + e, key = t0 + kk;
                const bool oka = liva && kk < nk && key <= posa && key >= loa;
                const bool okb = livb && kk < nk && key <= posb && key >= lob;
                s[n][e] = oka ? s[n][e] : -1e30f;
                s[n][2 + e] = okb ? s[n][2 + e] : -1e30f;
                mxa = fmaxf(mxa, s[n][e]);
                mxb = fmaxf(mxb, s[n][2 + e]);
            }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffff, mxa, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffff, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffff, mxb, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffff, mxb, 2));
        const float na = fmaxf(ma, mxa), nb2 = fmaxf(mb, mxb);
        const float ca = __expf(ma - na), cb = __expf(mb - nb2);
        ma = na;
        mb = nb2;
        float ta = 0.f, tb = 0.f;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float pa = s[n][e] > -1e29f ? __expf(s[n][e] - ma) : 0.f;
                const float pb = s[n][2 + e] > -1e29f ? __expf(s[n][2 + e] - mb) : 0.f;
                s[n][e] = pa;
                s[n][2 + e] = pb;
                ta += pa;
                tb += pb;
            }
        sa = sa * ca + ta;
        sb = sb * cb + tb;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            o[n][0] *= ca;
            o[n][1] *= ca;
            o[n][2] *= cb;
            o[n][3] *= cb;
        }
        // O += P V over the 64 keys in 4 steps of 16
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t a0 = pack_h2(s[2 * c][0], s[2 * c][1]), a1 = pack_h2(s[2 * c][2], s[2 * c][3]);
            const uint32_t a2 = pack_h2(s[2 * c + 1][0], s[2 * c + 1][1]), a3 = pack_h2(s[2 * c + 1][2], s[2 * c + 1][3]);
            const int m = lane >> 3, i = lane & 7;
#pragma unroll
            for (int n = 0; n < NT; n += 2) {
                uint32_t b0, b1, b2, b3;
                ldm_x4_t(b0, b1, b2, b3, vs + (16 * c + (m & 1) * 8 + i) * LQ + 8 * (n + (m >> 1)));
                mma_f16(o[n], a0, a1, a2, a3, b0, b1);
                mma_f16(o[n + 1], a0, a1, a2, a3, b2, b3);
            }
        }
    }
    sa += __shfl_xor_sync(0xffffffff, sa, 1);
    sa += __shfl_xor_sync(0xffffffff, sa, 2);
    sb += __shfl_xor_sync(0xffffffff, sb, 1);
    sb += __shfl_xor_sync(0xffffffff, sb, 2);
    const float ia = sa > 0.f ? 1.f / sa : 0.f, ib = sb > 0.f ? 1.f / sb : 0.f;
    if (liva) {
        const int r = r0 + ra, b = r / group, h = kh * group + r % group;
        float* dst = out + ((size_t)b * n_head + h) * hd;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int d = 8 * n + 2 * t;
            if (d < hd) dst[d] = o[n][0] * ia;
            if (d + 1 < hd) dst[d + 1] = o[n][1] * ia;
        }
    }
    if (livb) {
        const int r = r0 + rb, b = r / group, h = kh * group + r % group;
        float* dst = out + ((size_t)b * n_head + h) * hd;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int d = 8 * n + 2 * t;
            if (d < hd) dst[d] = o[n][2] * ib;
            if (d + 1 < hd) dst[d + 1] = o[n][3] * ib;
        }
    }
}

#define FLASH2(HD)                                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) flash2_##HD(const float* q, const __half* kc, const __half* vc,     \
                                                                  float* out, int nb, int n_head, int group, int hd,      \
                                                                  int kv_dim, int pos0, const int* pp, int window,        \
                                                                  float scale) {                                          \
        flash2_body<HD>(q, kc, vc, out, nb, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, scale);                   \
    }
FLASH2(64)
FLASH2(128)
