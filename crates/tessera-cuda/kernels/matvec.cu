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

// ---- the rest of a layer, so activations stay on the GPU (one sync per forward pass) ----

// out[r] = x[r] / rms(x[r]) * w, one block (256 threads) per row of n values; in place allowed
extern "C" __global__ void rms_norm(const float* x, const float* w, float* out, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = out + (size_t)blockIdx.x * n;
    __shared__ float red[256];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float scale = rsqrtf(red[0] / n + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = xr[i] * scale * w[i];
}

// rotary embedding of `heads` heads of `hd` values per token; token b sits at position pos0 + b
// (positions multiplied by pscale); first n_dims values rotated; freq factors optional
extern "C" __global__ void rope(float* x, int heads, int hd, int n_dims, int pos0, float pscale, float base, const float* ff, int neox) {
    int b = blockIdx.y, h = blockIdx.x, i = threadIdx.x;  // i: pair index
    if (i >= n_dims / 2) return;
    float* v = x + ((size_t)b * heads + h) * hd;
    float theta = (pos0 + b) * pscale * powf(base, -(2.f * i) / n_dims);
    if (ff) theta /= ff[i];
    float s, c;
    sincosf(theta, &s, &c);
    int a = neox ? i : 2 * i, bb = neox ? i + n_dims / 2 : 2 * i + 1;
    float x0 = v[a], x1 = v[bb];
    v[a] = x0 * c - x1 * s;
    v[bb] = x0 * s + x1 * c;
}

// attention for token b (position pos0 + b), head h: softmax(q.k * scale) over the visible keys, then the
// weighted sum of values. One block (128 threads) per (head, token); scores in `scratch` (n_ctx per block).
extern "C" __global__ void attention(const float* q, const float* kc, const float* vc, float* out, float* scratch,
                                     int n_head, int group, int hd, int kv_dim, int pos0, int window, float scale, int n_ctx) {
    int h = blockIdx.x, b = blockIdx.y, kh = h / group;
    int pos = pos0 + b;
    int first = window > 0 ? max(0, pos + 1 - window) : 0;
    int n = pos + 1 - first;
    const float* qh = q + ((size_t)b * n_head + h) * hd;
    float* sc = scratch + ((size_t)b * n_head + h) * n_ctx;
    __shared__ float red[128];
    float mx = -1e30f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        const float* k = kc + (size_t)(first + t) * kv_dim + kh * hd;
        float s = 0.f;
        for (int d = 0; d < hd; ++d) s += qh[d] * k[d];
        s *= scale;
        sc[t] = s;
        mx = fmaxf(mx, s);
    }
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + k]);
        __syncthreads();
    }
    mx = red[0];
    __syncthreads();
    float sum = 0.f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        float e = __expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    float inv = 1.f / red[0];
    __syncthreads();
    float* o = out + ((size_t)b * n_head + h) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < n; ++t) acc += sc[t] * vc[(size_t)(first + t) * kv_dim + kh * hd + d];
        o[d] = acc * inv;
    }
}

// x += y
extern "C" __global__ void add(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// x[b][i] += bias[i] for nb rows of n
extern "C" __global__ void add_bias(float* x, const float* bias, int n, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += bias[i % n];
}

// g = act(g) * u (act 0: SiLU, 1: GELU tanh)
extern "C" __global__ void glu(float* g, const float* u, int n, int gelu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = g[i];
    float a = gelu ? 0.5f * x * (1.f + tanhf(0.7978846f * x * (1.f + 0.044715f * x * x))) : x / (1.f + __expf(-x));
    g[i] = a * u[i];
}

// copy nb rows of `n` floats from src into the cache at row `pos0`
extern "C" __global__ void store_kv(const float* src, float* cache, int n, int pos0, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) cache[(size_t)pos0 * n + i] = src[i];
}

// ---- faster kernels for the common formats ----
// Each lane decodes EPL contiguous weights of a block once (scales read once), keeps them in registers and uses
// them for up to 8 tokens (prompt processing reads the weights once per 8 tokens). QK/EPL lanes share a block.

struct D8_0 { static const int QK = 32, TS = 34, EPL = 4;
    __device__ static int decode(const u8* b, int sub, float* v) {
        int off = 4 * sub; float d = h2f(b, 0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = d * (float)(signed char)b[2 + off + k];
        return off; } };
struct D4_0 { static const int QK = 32, TS = 18, EPL = 4;
    __device__ static int decode(const u8* b, int sub, float* v) {
        int off = 4 * sub; float d = h2f(b, 0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q = sub < 4 ? (b[2 + off + k] & 15) : (b[2 + off - 16 + k] >> 4);
            v[k] = d * (q - 8);
        }
        return off; } };
struct D4_K { static const int QK = 256, TS = 144, EPL = 8;
    __device__ static int decode(const u8* b, int sub, float* v) {
        int off = 8 * sub, g = off >> 6, l0 = off & 63, hi = l0 >= 32, sc, mn;
        scale_min_k4(2 * g + hi, b + 4, sc, mn);
        float d = h2f(b, 0) * sc, m = h2f(b, 2) * mn;
        const u8* q = b + 16 + 32 * g + (l0 & 31);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = d * (hi ? (q[k] >> 4) : (q[k] & 15)) - m;
        return off; } };
struct D5_K { static const int QK = 256, TS = 176, EPL = 8;
    __device__ static int decode(const u8* b, int sub, float* v) {
        int off = 8 * sub, g = off >> 6, l0 = off & 63, hi = l0 >= 32, ll = l0 & 31, sc, mn;
        scale_min_k4(2 * g + hi, b + 4, sc, mn);
        float d = h2f(b, 0) * sc, m = h2f(b, 2) * mn;
        const u8* q = b + 48 + 32 * g + ll;
        const u8* qh = b + 16 + ll;
        int bit = hi ? (2 << (2 * g)) : (1 << (2 * g));
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = d * ((hi ? (q[k] >> 4) : (q[k] & 15)) + ((qh[k] & bit) ? 16 : 0)) - m;
        return off; } };
struct D6_K { static const int QK = 256, TS = 210, EPL = 8;
    __device__ static int decode(const u8* b, int sub, float* v) {
        int off = 8 * sub, n = off >> 7, r = off & 127, g = r >> 5, l0 = r & 31;
        const u8* ql = b + 64 * n + ((g & 1) ? 32 : 0) + l0;
        const u8* qh = b + 128 + 32 * n + l0;
        float d = h2f(b, 208) * (float)(signed char)b[192 + 8 * n + (l0 >> 4) + 2 * g];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int lo = (g & 2) ? (ql[k] >> 4) : (ql[k] & 15);
            int q = (lo | (((qh[k] >> (2 * g)) & 3) << 4)) - 32;
            v[k] = d * q;
        }
        return off; } };

#define NT 8
template <class T>
__device__ void matvec_fast(const u8* __restrict__ w, const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int nb) {
    const int LPB = T::QK / T::EPL;
    const int BPI = 32 / LPB;
    const int warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int b0 = blockIdx.y * NT;
    const int nt = min(NT, nb - b0);
    if (row >= rows) return;
    const int nblk = cols / T::QK;
    const u8* r = w + (size_t)row * nblk * T::TS;
    float s[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) s[t] = 0.f;
    const int sub = lane % LPB;
    for (int i = lane / LPB; i < nblk; i += BPI) {
        float v[T::EPL];
        const int off = T::decode(r + (size_t)i * T::TS, sub, v);
        const float* xb = x + (size_t)b0 * cols + (size_t)i * T::QK + off;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < nt) {
                const float* xt = xb + (size_t)t * cols;
                float a = 0.f;
                #pragma unroll
                for (int k = 0; k < T::EPL; ++k) a += v[k] * xt[k];
                s[t] += a;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float v = s[t];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0 && t < nt) y[(size_t)(b0 + t) * rows + row] = v;
    }
}

#define FAST(name, T) \
    extern "C" __global__ void mvf_##name(const u8* w, const float* x, float* y, int rows, int cols, int nb) { matvec_fast<T>(w, x, y, rows, cols, nb); }

FAST(q8_0, D8_0)
FAST(q4_0, D4_0)
FAST(q4_k, D4_K)
FAST(q5_k, D5_K)
FAST(q6_k, D6_K)
