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
__device__ __forceinline__ void rope_at(float* x, int heads, int hd, int n_dims, int pos0, float pscale, float base, const float* ff, int neox, float mscale) {
    int b = blockIdx.y, h = blockIdx.x, i = threadIdx.x;  // i: pair index
    if (i >= n_dims / 2) return;
    float* v = x + ((size_t)b * heads + h) * hd;
    float theta = (pos0 + b) * pscale * powf(base, -(2.f * i) / n_dims);
    if (ff) theta /= ff[i];
    float s, c;
    sincosf(theta, &s, &c);
    s *= mscale;
    c *= mscale;
    int a = neox ? i : 2 * i, bb = neox ? i + n_dims / 2 : 2 * i + 1;
    float x0 = v[a], x1 = v[bb];
    v[a] = x0 * c - x1 * s;
    v[bb] = x0 * s + x1 * c;
}

extern "C" __global__ void rope(float* x, int heads, int hd, int n_dims, int pos0, float pscale, float base, const float* ff, int neox) {
    rope_at(x, heads, hd, n_dims, pos0, pscale, base, ff, neox, 1.f);
}

// The _x kernels read the position from GPU memory when pp is set (so a recorded forward pass, a CUDA Graph, can
// be replayed for the next token without recording it again), else use pos0. rope_x also scales the rotated
// values by mscale (Phi-3/4 LongRoPE attention factor).
extern "C" __global__ void rope_x(float* x, int heads, int hd, int n_dims, int pos0, const int* pp, float pscale, float base,
                                  const float* ff, int neox, float mscale) {
    rope_at(x, heads, hd, n_dims, pp ? *pp : pos0, pscale, base, ff, neox, mscale);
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

extern "C" __global__ void store_kv_x(const float* src, float* cache, int n, int pos0, const int* pp, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int pos = pp ? *pp : pos0;
    if (i < total) cache[(size_t)pos * n + i] = src[i];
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

// ---- single-token products with 8-bit activations and dp4a (4 byte products per instruction) ----
// quantize_q8: x (n floats) -> xq (n int8) + xd (n/32 scales), one warp per 32 values.
extern "C" __global__ void quantize_q8(const float* x, signed char* xq, float* xd, int n) {
    int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (blk * 32 >= n) return;
    float v = x[blk * 32 + lane];
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    float d = a / 127.f;
    xq[blk * 32 + lane] = (signed char)(d == 0.f ? 0 : __float2int_rn(v / d));
    if (lane == 0) xd[blk] = d;
}

__device__ __forceinline__ int ld16x2(const u8* p) {  // 4 bytes from a 2-aligned address
    const unsigned short* h = (const unsigned short*)p;
    return (int)((unsigned)h[0] | ((unsigned)h[1] << 16));
}
__device__ __forceinline__ int ld32(const signed char* p) { return *(const int*)p; }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

#define ROW_SETUP(TS, QK) \
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); \
    const int lane = threadIdx.x & 31; \
    if (row >= rows) return; \
    const int nblk = cols / QK; \
    const u8* r = w + (size_t)row * nblk * TS;

// Q8_0: 8 lanes per block (4 values each), 4 blocks per warp step
extern "C" __global__ void mvq_q8_0(const u8* w, const signed char* xq, const float* xd, float* y, int rows, int cols) {
    ROW_SETUP(34, 32)
    float s = 0.f;
    const int sub = lane & 7;
    for (int i = lane >> 3; i < nblk; i += 4) {
        const u8* b = r + (size_t)i * 34;
        int q = ld16x2(b + 2 + 4 * sub);
        int a = ld32(xq + i * 32 + 4 * sub);
        s += h2f(b, 0) * xd[i] * (float)__dp4a(q, a, 0);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// Q4_0: 4 lanes per block (4 bytes = 8 nibbles each), 8 blocks per warp step
extern "C" __global__ void mvq_q4_0(const u8* w, const signed char* xq, const float* xd, float* y, int rows, int cols) {
    ROW_SETUP(18, 32)
    float s = 0.f;
    const int sub = lane & 3;
    for (int i = lane >> 2; i < nblk; i += 8) {
        const u8* b = r + (size_t)i * 18;
        int q = ld16x2(b + 2 + 4 * sub);
        int lo = q & 0x0f0f0f0f, hi = (q >> 4) & 0x0f0f0f0f;
        int a0 = ld32(xq + i * 32 + 4 * sub), a1 = ld32(xq + i * 32 + 16 + 4 * sub);
        int dot = __dp4a(lo, a0, __dp4a(hi, a1, 0));
        int sa = __dp4a(0x01010101, a0, __dp4a(0x01010101, a1, 0));
        s += h2f(b, 0) * xd[i] * (float)(dot - 8 * sa);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// Q4_K: one superblock per warp step, each lane one 4-byte word of the 128 quant bytes
extern "C" __global__ void mvq_q4_k(const u8* w, const signed char* xq, const float* xd, float* y, int rows, int cols) {
    ROW_SETUP(144, 256)
    float s = 0.f;
    const int g = lane >> 3, p = 4 * (lane & 7);  // 64-value group, position inside 32
    for (int i = 0; i < nblk; ++i) {
        const u8* b = r + (size_t)i * 144;
        int q = *(const int*)(b + 16 + 32 * g + p);
        int lo = q & 0x0f0f0f0f, hi = (q >> 4) & 0x0f0f0f0f;
        int sc0, m0, sc1, m1;
        scale_min_k4(2 * g, b + 4, sc0, m0);
        scale_min_k4(2 * g + 1, b + 4, sc1, m1);
        const int e0 = 256 * i + 64 * g + p, e1 = e0 + 32;
        int a0 = ld32(xq + e0), a1 = ld32(xq + e1);
        float d0 = xd[e0 >> 5], d1 = xd[e1 >> 5];
        float d = h2f(b, 0), dmin = h2f(b, 2);
        s += d * (sc0 * d0 * (float)__dp4a(lo, a0, 0) + sc1 * d1 * (float)__dp4a(hi, a1, 0))
           - dmin * (m0 * d0 * (float)__dp4a(0x01010101, a0, 0) + m1 * d1 * (float)__dp4a(0x01010101, a1, 0));
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// Q6_K: one superblock per warp step; lanes 0-15 the first 128 values, 16-31 the second
extern "C" __global__ void mvq_q6_k(const u8* w, const signed char* xq, const float* xd, float* y, int rows, int cols) {
    ROW_SETUP(210, 256)
    float s = 0.f;
    const int n = lane >> 4, k = lane & 15;
    const int second = k >= 8;              // ql bytes 32..63 of this half
    const int l = 4 * (k & 7);              // position inside 32
    for (int i = 0; i < nblk; ++i) {
        const u8* b = r + (size_t)i * 210;
        int ql = ld16x2(b + 64 * n + (second ? 32 : 0) + l);
        int qh = ld16x2(b + 128 + 32 * n + l);
        int lo = ql & 0x0f0f0f0f, hi = (ql >> 4) & 0x0f0f0f0f;
        int hlo = (qh >> (second ? 2 : 0)) & 0x03030303, hhi = (qh >> (second ? 6 : 4)) & 0x03030303;
        int u0 = lo | (hlo << 4), u1 = hi | (hhi << 4);           // values + 32
        const int base = 256 * i + 128 * n + (second ? 32 : 0) + l;
        const int e0 = base, e1 = base + 64;                        // q1/q2 and q3/q4 positions
        int a0 = ld32(xq + e0), a1 = ld32(xq + e1);
        const signed char* sc = (const signed char*)(b + 192 + 8 * n);
        int s0 = sc[(l >> 4) + (second ? 2 : 0)], s1 = sc[(l >> 4) + (second ? 6 : 4)];
        int t0 = __dp4a(u0, a0, 0) - 32 * __dp4a(0x01010101, a0, 0);
        int t1 = __dp4a(u1, a1, 0) - 32 * __dp4a(0x01010101, a1, 0);
        s += h2f(b, 208) * (s0 * xd[e0 >> 5] * (float)t0 + s1 * xd[e1 >> 5] * (float)t1);
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

// attention, faster layout: 4 warps per (head, token); each warp scores keys t = warp, warp+4, ... with its 32 lanes
// splitting the head's dimensions (reads of a key row line up), softmax over the block, then threads take output
// dimensions and walk the values in order (reads line up again).
__device__ __forceinline__ void attention2_at(const float* q, const float* kc, const float* vc, float* out, float* scratch,
                                              int n_head, int group, int hd, int kv_dim, int pos0, int window, float scale, int n_ctx) {
    int h = blockIdx.x, b = blockIdx.y, kh = h / group;
    int pos = pos0 + b;
    int first = window > 0 ? max(0, pos + 1 - window) : 0;
    int n = pos + 1 - first;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const float* qh = q + ((size_t)b * n_head + h) * hd;
    float* sc = scratch + ((size_t)b * n_head + h) * n_ctx;
    __shared__ float red[32];
    __shared__ float qs[256];
    for (int d = threadIdx.x; d < hd; d += blockDim.x) qs[d] = qh[d];
    __syncthreads();
    float mx = -1e30f;
    for (int t = warp; t < n; t += nw) {
        const float* k = kc + (size_t)(first + t) * kv_dim + kh * hd;
        float s = 0.f;
        for (int d = lane; d < hd; d += 32) s += qs[d] * k[d];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
        s *= scale;
        if (lane == 0) sc[t] = s;
        mx = fmaxf(mx, s);
    }
    if (lane == 0) red[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = red[0];
        for (int i = 1; i < nw; ++i) m = fmaxf(m, red[i]);
        red[31] = m;
    }
    __syncthreads();
    mx = red[31];
    float sum = 0.f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) {
        float e = __expf(sc[t] - mx);
        sc[t] = e;
        sum += e;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    __syncthreads();
    if (lane == 0) red[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < nw; ++i) s += red[i];
        red[30] = s;
    }
    __syncthreads();
    float inv = 1.f / red[30];
    float* o = out + ((size_t)b * n_head + h) * hd;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.f;
        const float* v = vc + (size_t)first * kv_dim + kh * hd + d;
        for (int t = 0; t < n; ++t) acc += sc[t] * v[(size_t)t * kv_dim];
        o[d] = acc * inv;
    }
}

extern "C" __global__ void attention2(const float* q, const float* kc, const float* vc, float* out, float* scratch,
                                      int n_head, int group, int hd, int kv_dim, int pos0, int window, float scale, int n_ctx) {
    attention2_at(q, kc, vc, out, scratch, n_head, group, hd, kv_dim, pos0, window, scale, n_ctx);
}

extern "C" __global__ void attention2_x(const float* q, const float* kc, const float* vc, float* out, float* scratch,
                                        int n_head, int group, int hd, int kv_dim, int pos0, const int* pp, int window, float scale, int n_ctx) {
    attention2_at(q, kc, vc, out, scratch, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, scale, n_ctx);
}
