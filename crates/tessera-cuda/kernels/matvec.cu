// Tessera CUDA kernels: y[b][row] = W[row] . x[b] with W in its GGUF block layout (uploaded unchanged).
// One warp per row; lane k handles elements k, k+32, ... of each block, so a warp reads a block's bytes together.
// Compiled to PTX (compute_61) in CI; loaded at runtime through the CUDA driver API (no toolkit on the user's PC).
#include <cuda_fp16.h>
#include <stdint.h>

typedef unsigned char u8;

__device__ __forceinline__ float h2f(const u8* b, int o) {
    unsigned short u = (unsigned short)b[o] | ((unsigned short)b[o + 1] << 8);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ unsigned int u32at(const u8* b, int o) {
    return (unsigned)b[o] | ((unsigned)b[o + 1] << 8) | ((unsigned)b[o + 2] << 16) | ((unsigned)b[o + 3] << 24);
}

__constant__ signed char KV4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---- one value of a block: e = element index inside the block ----

struct F32 { static const int QK = 1, TS = 4;
    __device__ static float get(const u8* b, int) { return __int_as_float((int)u32at(b, 0)); } };
struct F16 { static const int QK = 1, TS = 2;
    __device__ static float get(const u8* b, int) { return h2f(b, 0); } };
struct BF16 { static const int QK = 1, TS = 2;
    __device__ static float get(const u8* b, int) { return __int_as_float(((int)b[0] | ((int)b[1] << 8)) << 16); } };

struct Q4_0 { static const int QK = 32, TS = 18;
    __device__ static float get(const u8* b, int e) {
        int q = e < 16 ? (b[2 + e] & 15) : (b[2 + e - 16] >> 4);
        return h2f(b, 0) * (q - 8); } };
struct Q4_1 { static const int QK = 32, TS = 20;
    __device__ static float get(const u8* b, int e) {
        int q = e < 16 ? (b[4 + e] & 15) : (b[4 + e - 16] >> 4);
        return h2f(b, 0) * q + h2f(b, 2); } };
struct Q5_0 { static const int QK = 32, TS = 22;
    __device__ static float get(const u8* b, int e) {
        unsigned qh = u32at(b, 2);
        int j = e & 15;
        int lo = e < 16 ? (b[6 + j] & 15) : (b[6 + j] >> 4);
        int hi = e < 16 ? (((qh >> j) << 4) & 0x10) : ((qh >> (j + 12)) & 0x10);
        return h2f(b, 0) * ((lo | hi) - 16); } };
struct Q5_1 { static const int QK = 32, TS = 24;
    __device__ static float get(const u8* b, int e) {
        unsigned qh = u32at(b, 4);
        int j = e & 15;
        int lo = e < 16 ? (b[8 + j] & 15) : (b[8 + j] >> 4);
        int hi = e < 16 ? (((qh >> j) << 4) & 0x10) : ((qh >> (j + 12)) & 0x10);
        return h2f(b, 0) * (lo | hi) + h2f(b, 2); } };
struct Q8_0 { static const int QK = 32, TS = 34;
    __device__ static float get(const u8* b, int e) { return h2f(b, 0) * (float)(signed char)b[2 + e]; } };
struct IQ4_NL { static const int QK = 32, TS = 18;
    __device__ static float get(const u8* b, int e) {
        int q = e < 16 ? (b[2 + e] & 15) : (b[2 + e - 16] >> 4);
        return h2f(b, 0) * KV4[q]; } };

__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

struct Q4_K { static const int QK = 256, TS = 144;
    __device__ static float get(const u8* b, int e) {
        int g = e >> 6, l = e & 63, sc, mn;
        scale_min_k4(2 * g + (l >= 32), b + 4, sc, mn);
        int q = l < 32 ? (b[16 + 32 * g + l] & 15) : (b[16 + 32 * g + l - 32] >> 4);
        return h2f(b, 0) * sc * q - h2f(b, 2) * mn; } };
struct Q5_K { static const int QK = 256, TS = 176;
    __device__ static float get(const u8* b, int e) {
        int g = e >> 6, l = e & 63, sc, mn;
        scale_min_k4(2 * g + (l >= 32), b + 4, sc, mn);
        int ll = l & 31;
        int q = l < 32 ? (b[48 + 32 * g + ll] & 15) : (b[48 + 32 * g + ll] >> 4);
        int bit = l < 32 ? (1 << (2 * g)) : (2 << (2 * g));
        if (b[16 + ll] & bit) q += 16;
        return h2f(b, 0) * sc * q - h2f(b, 2) * mn; } };
struct Q6_K { static const int QK = 256, TS = 210;
    __device__ static float get(const u8* b, int e) {
        int n = e >> 7, r = e & 127, g = r >> 5, l = r & 31;
        const u8* ql = b + 64 * n; const u8* qh = b + 128 + 32 * n; const signed char* sc = (const signed char*)(b + 192 + 8 * n);
        int lo = (g & 1) ? ql[l + 32] : ql[l];
        lo = (g & 2) ? (lo >> 4) : (lo & 15);
        int hi = (qh[l] >> (2 * g)) & 3;
        int q = (lo | (hi << 4)) - 32;
        return h2f(b, 208) * sc[(l >> 4) + 2 * g] * q; } };
struct Q2_K { static const int QK = 256, TS = 84;
    __device__ static float get(const u8* b, int e) {
        int n = e >> 7, r = e & 127, j = r >> 5, half = (r >> 4) & 1, l = r & 15;
        int is = 8 * n + 2 * j + half;
        int q = (b[16 + 32 * n + l + 16 * half] >> (2 * j)) & 3;
        int sc = b[is];
        return h2f(b, 80) * (sc & 15) * q - h2f(b, 82) * (sc >> 4); } };
struct Q3_K { static const int QK = 256, TS = 110;
    __device__ static float get(const u8* b, int e) {
        int n = e >> 7, r = e & 127, j = r >> 5, half = (r >> 4) & 1, l = r & 15;
        int is = 8 * n + 2 * j + half;
        const u8* sb = b + 96;
        int i4 = is & 3, s;
        if (is < 4) s = (sb[i4] & 15) | (((sb[8 + i4]) & 3) << 4);
        else if (is < 8) s = (sb[4 + i4] & 15) | (((sb[8 + i4] >> 2) & 3) << 4);
        else if (is < 12) s = (sb[i4] >> 4) | (((sb[8 + i4] >> 4) & 3) << 4);
        else s = (sb[4 + i4] >> 4) | (((sb[8 + i4] >> 6) & 3) << 4);
        int idx = l + 16 * half;
        int m = 1 << (4 * n + j);
        int v = ((b[32 + 32 * n + idx] >> (2 * j)) & 3) - ((b[idx] & m) ? 0 : 4);
        return h2f(b, 108) * (s - 32) * v; } };
struct IQ4_XS { static const int QK = 256, TS = 136;
    __device__ static float get(const u8* b, int e) {
        int ib = e >> 5, j = e & 31;
        unsigned sh = (unsigned)b[2] | ((unsigned)b[3] << 8);
        int ls = ((b[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        int q = j < 16 ? (b[8 + 16 * ib + j] & 15) : (b[8 + 16 * ib + j - 16] >> 4);
        return h2f(b, 0) * (ls - 32) * KV4[q]; } };

// ---- the product ----

template <class T>
__device__ void matvec(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    const int warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.y;
    if (row >= rows) return;
    const int nblk = cols / T::QK;
    const u8* r = w + (size_t)row * nblk * T::TS;
    const float* xv = x + (size_t)b * cols;
    float sum = 0.f;
    if (T::QK == 1) {
        for (int i = lane; i < cols; i += 32) sum += T::get(r + (size_t)i * T::TS, 0) * xv[i];
    } else {
        for (int i = 0; i < nblk; ++i) {
            const u8* blk = r + (size_t)i * T::TS;
            const float* xb = xv + i * T::QK;
            for (int e = lane; e < T::QK; e += 32) sum += T::get(blk, e) * xb[e];
        }
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if (lane == 0) y[(size_t)b * rows + row] = sum;
}

#define KERNEL(name, T) \
    extern "C" __global__ void mv_##name(const u8* w, const float* x, float* y, int rows, int cols) { matvec<T>(w, x, y, rows, cols); }

KERNEL(f32, F32)
KERNEL(f16, F16)
KERNEL(bf16, BF16)
KERNEL(q4_0, Q4_0)
KERNEL(q4_1, Q4_1)
KERNEL(q5_0, Q5_0)
KERNEL(q5_1, Q5_1)
KERNEL(q8_0, Q8_0)
KERNEL(iq4_nl, IQ4_NL)
KERNEL(q2_k, Q2_K)
KERNEL(q3_k, Q3_K)
KERNEL(q4_k, Q4_K)
KERNEL(q5_k, Q5_K)
KERNEL(q6_k, Q6_K)
KERNEL(iq4_xs, IQ4_XS)
