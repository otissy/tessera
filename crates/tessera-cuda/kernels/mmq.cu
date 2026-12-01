// Tessera int8 tensor-core kernels (mma.sync s8, compute 8.0+: RTX 30 series and newer): prompt products straight
// from the quantised weights, the way llama.cpp's MMQ works. The tokens are rounded to 8 bits per 32 values
// (scale and sum kept); each weight block is unpacked to int8 in shared memory with its scale (and min); every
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

// ---- weight blocks of 32 to int8: dst[32], scale for values 0..15 and 16..31, and the min (w = s * q - o) ----
struct MQ8_0 {
    static constexpr int QK = 32, TS = 34, KS = 32;
    static __device__ __forceinline__ void unpack(const u8* r, int kb, signed char* dst, float& slo, float& shi, float& o) {
        const u8* b = r + kb * 34;
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = (signed char)b[2 + i];
        slo = shi = h2f(b, 0);
        o = 0.f;
    }
};
struct MQ4_0 {
    static constexpr int QK = 32, TS = 18, KS = 32;
    static __device__ __forceinline__ void unpack(const u8* r, int kb, signed char* dst, float& slo, float& shi, float& o) {
        const u8* b = r + kb * 18;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[i] = (signed char)((b[2 + i] & 15) - 8);
            dst[i + 16] = (signed char)((b[2 + i] >> 4) - 8);
        }
        slo = shi = h2f(b, 0);
        o = 0.f;
    }
};
struct MQ4_K {
    static constexpr int QK = 256, TS = 144, KS = 32;
    static __device__ __forceinline__ void unpack(const u8* r, int kb, signed char* dst, float& slo, float& shi, float& o) {
        const u8* b = r + (kb >> 3) * 144;
        const int j = kb & 7;
        int sc, mn;
        scale_min_k4(j, b + 4, sc, mn);
        const u8* q = b + 16 + 32 * (j >> 1);
        const bool hi = j & 1;
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = (signed char)(hi ? (q[i] >> 4) : (q[i] & 15));
        slo = shi = h2f(b, 0) * sc;
        o = h2f(b, 2) * mn;
    }
};
struct MQ5_K {
    static constexpr int QK = 256, TS = 176, KS = 32;
    static __device__ __forceinline__ void unpack(const u8* r, int kb, signed char* dst, float& slo, float& shi, float& o) {
        const u8* b = r + (kb >> 3) * 176;
        const int j = kb & 7;
        int sc, mn;
        scale_min_k4(j, b + 4, sc, mn);
        const u8* q = b + 48 + 32 * (j >> 1);
        const bool hi = j & 1;
        const int bit = 1 << j;
#pragma unroll
        for (int i = 0; i < 32; ++i) dst[i] = (signed char)((hi ? (q[i] >> 4) : (q[i] & 15)) + ((b[16 + i] & bit) ? 16 : 0));
        slo = shi = h2f(b, 0) * sc;
        o = h2f(b, 2) * mn;
    }
};
struct MQ6_K {
    static constexpr int QK = 256, TS = 210, KS = 16;
    static __device__ __forceinline__ void unpack(const u8* r, int kb, signed char* dst, float& slo, float& shi, float& o) {
        const u8* b = r + (kb >> 3) * 210;
        const int i0 = (kb & 7) * 32, n = i0 >> 7, g = (i0 & 127) >> 5;
        const u8* ql = b + 64 * n + ((g & 1) ? 32 : 0);
        const u8* qh = b + 128 + 32 * n;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int lo = (g & 2) ? (ql[l] >> 4) : (ql[l] & 15);
            dst[l] = (signed char)((lo | (((qh[l] >> (2 * g)) & 3) << 4)) - 32);
        }
        const float d = h2f(b, 208);
        slo = d * (float)(signed char)b[192 + 8 * n + 2 * g];
        shi = d * (float)(signed char)b[192 + 8 * n + 2 * g + 1];
        o = 0.f;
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

// y[t * rows + r] = sum_k W[r][k] x[t][k] for a 64 x 64 tile per block (4 warps, 2 x 2, each 32 x 32: 2 x 4 tiles of
// 16 x 8). k goes in stages of 128 (4 blocks of 32). cols % 128 == 0.
#define MM 64
#define MN 64
#define MSTR 144  // bytes per row in shared memory: 128 + 16 (no bank conflicts on the fragment loads)
template <class T>
__device__ __forceinline__ void mmq_body(const u8* w, const signed char* xq, const float* xd, const float* xs, float* y, int rows,
                                         int cols, int nb) {
    __shared__ __align__(16) signed char as[MM * MSTR];
    __shared__ __align__(16) signed char bs[MN * MSTR];
    __shared__ float asl[MM][4], ash[MM][4], ao[MM][4];
    __shared__ float bd[MN][4], bsm[MN][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.x * MM, n0 = blockIdx.y * MN;
    const int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    const size_t row_bytes = (size_t)(cols / T::QK) * T::TS;
    const int nkb = cols / 32;
    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;
    for (int kb0 = 0; kb0 < nkb; kb0 += 4) {
        __syncthreads();
        // weights: 64 rows x 4 blocks, two per thread
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int item = tid + it * 128, r = item >> 2, q = item & 3;
            float slo = 0.f, shi = 0.f, o = 0.f;
            signed char* dst = as + r * MSTR + 32 * q;
            if (m0 + r < rows) {
                T::unpack(w + (size_t)(m0 + r) * row_bytes, kb0 + q, dst, slo, shi, o);
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) dst[i] = 0;
            }
            asl[r][q] = slo;
            ash[r][q] = shi;
            ao[r][q] = o;
        }
        // tokens: 64 x 128 bytes in 16-byte pieces (4 per thread), and their scales
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int p = tid + it * 128, r = p >> 3, c = (p & 7) * 16;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (n0 + r < nb) v = *(const uint4*)(xq + (size_t)(n0 + r) * cols + kb0 * 32 + c);
            *(uint4*)(bs + r * MSTR + c) = v;
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int item = tid + it * 128, r = item >> 2, q = item & 3;
            const bool ok = n0 + r < nb;
            bd[r][q] = ok ? xd[(size_t)(n0 + r) * nkb + kb0 + q] : 0.f;
            bsm[r][q] = ok ? xs[(size_t)(n0 + r) * nkb + kb0 + q] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int a[2][4], b[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const signed char* ar = as + (wm + 16 * i + g) * MSTR + 32 * q + 4 * t;
                a[i][0] = *(const int*)ar;
                a[i][1] = *(const int*)(ar + 8 * MSTR);
                a[i][2] = *(const int*)(ar + 16);
                a[i][3] = *(const int*)(ar + 8 * MSTR + 16);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const signed char* br = bs + (wn + 8 * j + g) * MSTR + 32 * q + 4 * t;
                b[j][0] = *(const int*)br;
                b[j][1] = *(const int*)(br + 16);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r0 = wm + 16 * i + g, r1 = r0 + 8;
                const float sl0 = asl[r0][q], sh0 = ash[r0][q], o0 = ao[r0][q];
                const float sl1 = asl[r1][q], sh1 = ash[r1][q], o1 = ao[r1][q];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = wn + 8 * j + 2 * t, c1 = c0 + 1;
                    const float d0 = bd[c0][q], d1 = bd[c1][q], s0 = bsm[c0][q], s1 = bsm[c1][q];
                    if (T::KS == 32) {
                        int x0, x1, x2, x3;
                        mma_k32(x0, x1, x2, x3, a[i][0], a[i][1], a[i][2], a[i][3], b[j][0], b[j][1]);
                        acc[i][j][0] += sl0 * d0 * (float)x0 - o0 * s0;
                        acc[i][j][1] += sl0 * d1 * (float)x1 - o0 * s1;
                        acc[i][j][2] += sl1 * d0 * (float)x2 - o1 * s0;
                        acc[i][j][3] += sl1 * d1 * (float)x3 - o1 * s1;
                    } else {
                        int x0, x1, x2, x3, z0, z1, z2, z3;
                        mma_k16(x0, x1, x2, x3, a[i][0], a[i][1], b[j][0]);
                        mma_k16(z0, z1, z2, z3, a[i][2], a[i][3], b[j][1]);
                        acc[i][j][0] += d0 * (sl0 * (float)x0 + sh0 * (float)z0);
                        acc[i][j][1] += d1 * (sl0 * (float)x1 + sh0 * (float)z1);
                        acc[i][j][2] += d0 * (sl1 * (float)x2 + sh1 * (float)z2);
                        acc[i][j][3] += d1 * (sl1 * (float)x3 + sh1 * (float)z3);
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
    extern "C" __global__ void __launch_bounds__(128) mmq_##name(const u8* w, const signed char* xq, const float* xd,  \
                                                                 const float* xs, float* y, int rows, int cols, int nb) { \
        mmq_body<T>(w, xq, xd, xs, y, rows, cols, nb);                                                                  \
    }
MMQ(q8_0, MQ8_0)
MMQ(q4_0, MQ4_0)
MMQ(q4_k, MQ4_K)
MMQ(q5_k, MQ5_K)
MMQ(q6_k, MQ6_K)
