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

// F32 and F16 rows, 16 bytes of weights per load (one load per value spends the time on load instructions, not on
// memory). Rows that don't fit the pattern take the generic path.
__device__ __forceinline__ float lanes_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}
__device__ __forceinline__ float dot_f32(const u8* r, const float* x, int cols, int lane) {
    float s = 0.f;
    if (((cols & 3) | ((size_t)r & 15) | ((size_t)x & 15)) == 0) {
        for (int i = 4 * lane; i < cols; i += 128) {
            const float4 a = *(const float4*)(r + (size_t)i * 4), b = *(const float4*)(x + i);
            s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    } else {
        for (int i = lane; i < cols; i += 32) s += F32::get(r + (size_t)i * 4, 0) * x[i];
    }
    return lanes_sum(s);
}
__device__ __forceinline__ float dot_f16(const u8* r, const float* x, int cols, int lane) {
    float s = 0.f;
    if (((cols & 7) | ((size_t)r & 15) | ((size_t)x & 15)) == 0) {
        for (int i = 8 * lane; i < cols; i += 256) {
            const uint4 w = *(const uint4*)(r + (size_t)i * 2);
            const float4 b = *(const float4*)(x + i), c = *(const float4*)(x + i + 4);
            const __half2* h = (const __half2*)&w;
            const float2 h0 = __half22float2(h[0]), h1 = __half22float2(h[1]), h2 = __half22float2(h[2]), h3 = __half22float2(h[3]);
            s += h0.x * b.x + h0.y * b.y + h1.x * b.z + h1.y * b.w + h2.x * c.x + h2.y * c.y + h3.x * c.z + h3.y * c.w;
        }
    } else {
        for (int i = lane; i < cols; i += 32) s += F16::get(r + (size_t)i * 2, 0) * x[i];
    }
    return lanes_sum(s);
}
__device__ __forceinline__ float act(float x, int gelu) {
    return gelu ? 0.5f * x * (1.f + tanhf(0.7978846f * x * (1.f + 0.044715f * x * x))) : x / (1.f + __expf(-x));
}
// mv_glu_row_<type>: one token, y[r] = act(W[r] . x) * u[r] (Gemma 4's per-layer input gate)
#define KERNEL_FLOAT(name, TS)                                                                                             \
    extern "C" __global__ void mv_##name(const u8* w, const float* x, float* y, int rows, int cols) {                      \
        const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, b = blockIdx.y;   \
        if (row >= rows) return;                                                                                            \
        const float s = dot_##name(w + (size_t)row * cols * TS, x + (size_t)b * cols, cols, lane);                          \
        if (lane == 0) y[(size_t)b * rows + row] = s;                                                                       \
    }                                                                                                                       \
    extern "C" __global__ void mv_glu_row_##name(const u8* w, const float* x, const float* u, float* y, int rows, int cols, \
                                                 int gelu) {                                                                \
        const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;                     \
        if (row >= rows) return;                                                                                            \
        const float s = dot_##name(w + (size_t)row * cols * TS, x, cols, lane);                                             \
        if (lane == 0) y[row] = act(s, gelu) * u[row];                                                                      \
    }
KERNEL_FLOAT(f32, 4)
KERNEL_FLOAT(f16, 2)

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
// The 8-bit copy of an activation row: xq (n int8) and xd, two floats per 32 values: the scale d, and d * (sum of the
// 32 int8 values), which is all the minimum of a Q4_K / Q5_K sub-block needs.
__device__ __forceinline__ void quantize_group(float v, bool ok, int lane, signed char* xq, float* xd) {
    float a = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o));
    const float d = a / 127.f;
    int q = d == 0.f ? 0 : __float2int_rn(v / d);
    if (ok) *xq = (signed char)q;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffff, q, o);
    if (lane == 0 && ok) {
        xd[0] = d;
        xd[1] = d * (float)q;
    }
}
// quantize_q8: x (n floats) -> xq, xd, one warp per 32 values.
extern "C" __global__ void quantize_q8(const float* x, signed char* xq, float* xd, int n) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk * 32 >= n) return;
    quantize_group(x[blk * 32 + lane], true, lane, xq + blk * 32 + lane, xd + 2 * blk);
}

// 16 bytes from a 2-aligned address: five aligned words, shifted into place (may read up to 4 bytes past the end:
// `upload` pads)
__device__ __forceinline__ uint4 ld16b(const u8* p) {
    const unsigned* w = (const unsigned*)((size_t)p & ~(size_t)3);
    const unsigned sh = ((unsigned)(size_t)p & 2u) << 3;
    const unsigned w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    return make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh), __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
}
// 8 bytes from a 2-aligned address
__device__ __forceinline__ uint2 ld8b(const u8* p) {
    const unsigned* w = (const unsigned*)((size_t)p & ~(size_t)3);
    const unsigned sh = ((unsigned)(size_t)p & 2u) << 3;
    const unsigned w0 = w[0], w1 = w[1], w2 = w[2];
    return make_uint2(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh));
}
__device__ __forceinline__ float hf16(unsigned u) { return __half2float(__ushort_as_half((unsigned short)u)); }
__device__ __forceinline__ float ldh(const u8* p) { return hf16(*(const unsigned short*)p); }
__device__ __forceinline__ int4 ldq(const signed char* p) { return *(const int4*)p; }  // 16 activations

__device__ __forceinline__ int dot16(uint4 w, int4 a) {
    return __dp4a((int)w.x, a.x, __dp4a((int)w.y, a.y, __dp4a((int)w.z, a.z, __dp4a((int)w.w, a.w, 0))));
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}

// The dot products: K weight rows r[0..K) with one activation row, this lane's part into s[0..K) (K = 2: gate and up
// of one FFN, the activation is loaded once). Every lane takes 16 bytes of weights per step: with 4 bytes per load the
// kernels were limited by the number of load instructions, at two thirds of the memory's speed.

// Q8_0: 2 lanes per block (16 values each), 16 blocks per warp step
template <int K>
__device__ __forceinline__ void dots_q8_0(const u8* const* r, const signed char* xq, const float* xd, int nblk, int lane, float* s) {
    const int p = 16 * (lane & 1);
    for (int i = lane >> 1; i < nblk; i += 16) {
        const int4 a = ldq(xq + 32 * i + p);
        const float d = xd[2 * i];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const u8* b = r[k] + (size_t)i * 34;
            s[k] += ldh(b) * d * (float)dot16(ld16b(b + 2 + p), a);
        }
    }
}

// Q4_0: one lane per block, 32 blocks per warp step. A nibble moved to the top of its byte with the top bit flipped is
// 16 * (value - 8) as a signed byte.
template <int K>
__device__ __forceinline__ void dots_q4_0(const u8* const* r, const signed char* xq, const float* xd, int nblk, int lane, float* s) {
    const unsigned H = 0xf0f0f0f0u, T = 0x80808080u;
    for (int i = lane; i < nblk; i += 32) {
        const int4 a0 = ldq(xq + 32 * i), a1 = ldq(xq + 32 * i + 16);
        const float d = xd[2 * i] * 0.0625f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const u8* b = r[k] + (size_t)i * 18;
            const uint4 q = ld16b(b + 2);
            const uint4 lo = make_uint4(((q.x << 4) & H) ^ T, ((q.y << 4) & H) ^ T, ((q.z << 4) & H) ^ T, ((q.w << 4) & H) ^ T);
            const uint4 hi = make_uint4((q.x & H) ^ T, (q.y & H) ^ T, (q.z & H) ^ T, (q.w & H) ^ T);
            s[k] += ldh(b) * d * (float)(dot16(lo, a0) + dot16(hi, a1));
        }
    }
}

// The 6-bit scales and minimums of sub-blocks 2g and 2g+1 from the 16-byte head of a Q4_K / Q5_K superblock
__device__ __forceinline__ void scales_k4(uint4 h, int g, int& sc0, int& sc1, int& m0, int& m1) {
    const unsigned M = 0x3f3f3f3fu, N = 0x0f0f0f0fu, T = 0x30303030u;
    const bool hi = g >= 2;
    const unsigned sw = hi ? (h.w & N) | ((h.y >> 2) & T) : h.y & M;
    const unsigned mw = hi ? ((h.w >> 4) & N) | ((h.z >> 2) & T) : h.z & M;
    const int sh = 16 * (g & 1);
    sc0 = (sw >> sh) & 0xff;
    sc1 = (sw >> (sh + 8)) & 0xff;
    m0 = (mw >> sh) & 0xff;
    m1 = (mw >> (sh + 8)) & 0xff;
}

// Q4_K: 8 lanes per superblock (16 of the 128 quant bytes each: two nibble halves), 4 superblocks per warp step
template <int K>
__device__ __forceinline__ void dots_q4_k(const u8* const* r, const signed char* xq, const float* xd, int nblk, int lane, float* s) {
    const unsigned N = 0x0f0f0f0fu;
    const int g = (lane & 7) >> 1, p = 16 * (lane & 1);
    for (int i = lane >> 3; i < nblk; i += 4) {
        const int e = 256 * i + 64 * g + p;
        const int4 a0 = ldq(xq + e), a1 = ldq(xq + e + 32);
        const float4 d = ((const float4*)xd)[4 * i + g];  // scale, scaled sum of the two 32-value groups
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const u8* b = r[k] + (size_t)i * 144;
            const uint4 h = *(const uint4*)b, q = *(const uint4*)(b + 16 + 32 * g + p);
            int sc0, sc1, m0, m1;
            scales_k4(h, g, sc0, sc1, m0, m1);
            const uint4 lo = make_uint4(q.x & N, q.y & N, q.z & N, q.w & N);
            const uint4 hi = make_uint4((q.x >> 4) & N, (q.y >> 4) & N, (q.z >> 4) & N, (q.w >> 4) & N);
            const float v = (float)sc0 * d.x * (float)dot16(lo, a0) + (float)sc1 * d.z * (float)dot16(hi, a1);
            const float mn = p ? 0.f : (float)m0 * d.y + (float)m1 * d.w;
            s[k] += hf16(h.x) * v - hf16(h.x >> 16) * mn;
        }
    }
}

// Q5_K: as Q4_K plus the fifth bit of each value from qh (bit 2g of byte j for the low nibbles of group g, bit 2g+1
// for the high ones)
template <int K>
__device__ __forceinline__ void dots_q5_k(const u8* const* r, const signed char* xq, const float* xd, int nblk, int lane, float* s) {
    const unsigned N = 0x0f0f0f0fu, B = 0x10101010u;
    const int g = (lane & 7) >> 1, p = 16 * (lane & 1), h0 = 2 * g, h1 = 2 * g + 1;
    for (int i = lane >> 3; i < nblk; i += 4) {
        const int e = 256 * i + 64 * g + p;
        const int4 a0 = ldq(xq + e), a1 = ldq(xq + e + 32);
        const float4 d = ((const float4*)xd)[4 * i + g];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const u8* b = r[k] + (size_t)i * 176;
            const uint4 h = *(const uint4*)b, t = *(const uint4*)(b + 16 + p), q = *(const uint4*)(b + 48 + 32 * g + p);
            int sc0, sc1, m0, m1;
            scales_k4(h, g, sc0, sc1, m0, m1);
            const uint4 lo = make_uint4((q.x & N) | (((t.x >> h0) << 4) & B), (q.y & N) | (((t.y >> h0) << 4) & B),
                                        (q.z & N) | (((t.z >> h0) << 4) & B), (q.w & N) | (((t.w >> h0) << 4) & B));
            const uint4 hi = make_uint4(((q.x >> 4) & N) | (((t.x >> h1) << 4) & B), ((q.y >> 4) & N) | (((t.y >> h1) << 4) & B),
                                        ((q.z >> 4) & N) | (((t.z >> h1) << 4) & B), ((q.w >> 4) & N) | (((t.w >> h1) << 4) & B));
            const float v = (float)sc0 * d.x * (float)dot16(lo, a0) + (float)sc1 * d.z * (float)dot16(hi, a1);
            const float mn = p ? 0.f : (float)m0 * d.y + (float)m1 * d.w;
            s[k] += hf16(h.x) * v - hf16(h.x >> 16) * mn;
        }
    }
}

// 16 values of a Q6_K group: the nibbles (shifted by LS: left, or right when negative) and their two high bits, each
// value moved to the top six bits of its byte with the top bit flipped: 4 * (value - 32) as a signed byte
template <int LS, int HS>
__device__ __forceinline__ unsigned q6w1(unsigned ql, unsigned qh) {
    return ((LS >= 0 ? ql << (LS & 31) : ql >> ((-LS) & 31)) & 0x3c3c3c3cu) | (((qh << HS) & 0xc0c0c0c0u) ^ 0x80808080u);
}
template <int LS, int HS>
__device__ __forceinline__ uint4 q6w(uint4 ql, uint4 qh) {
    return make_uint4(q6w1<LS, HS>(ql.x, qh.x), q6w1<LS, HS>(ql.y, qh.y), q6w1<LS, HS>(ql.z, qh.z), q6w1<LS, HS>(ql.w, qh.w));
}

// Q6_K: 4 lanes per superblock (half n, 16 positions of each of its four 32-value groups), 8 superblocks per warp
// step.
template <int K>
__device__ __forceinline__ void dots_q6_k(const u8* const* r, const signed char* xq, const float* xd, int nblk, int lane, float* s) {
    const int n = (lane >> 1) & 1, hf = lane & 1, l = 16 * hf;
    for (int i = lane >> 2; i < nblk; i += 8) {
        const signed char* x = xq + 256 * i + 128 * n + l;
        const int4 a0 = ldq(x), a1 = ldq(x + 32), a2 = ldq(x + 64), a3 = ldq(x + 96);
        const float4 d0 = ((const float4*)xd)[4 * i + 2 * n], d1 = ((const float4*)xd)[4 * i + 2 * n + 1];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            const u8* b = r[k] + (size_t)i * 210;
            const uint4 q0 = ld16b(b + 64 * n + l), q1 = ld16b(b + 64 * n + 32 + l), h = ld16b(b + 128 + 32 * n + l);
            const uint2 sc = ld8b(b + 192 + 8 * n);
            const uint4 w0 = q6w<2, 6>(q0, h), w1 = q6w<2, 4>(q1, h), w2 = q6w<-2, 2>(q0, h), w3 = q6w<-2, 0>(q1, h);
            const int up = 24 - 8 * hf, dn = 8 - 8 * hf;
            const float s0 = (float)((int)(sc.x << up) >> 24), s1 = (float)((int)(sc.x << dn) >> 24);
            const float s2 = (float)((int)(sc.y << up) >> 24), s3 = (float)((int)(sc.y << dn) >> 24);
            s[k] += 0.25f * ldh(b + 208) *
                    (s0 * d0.x * (float)dot16(w0, a0) + s1 * d0.z * (float)dot16(w1, a1) + s2 * d1.x * (float)dot16(w2, a2) +
                     s3 * d1.z * (float)dot16(w3, a3));
        }
    }
}

// mvq_<type>: y = W x (one warp per row); mvq_glu_<type>: y = act(Wg x) * (Wu x), gate and up of one FFN in one pass
// (the 8-bit activation is read once for both and the GLU needs no launch of its own).
#define MVQ(name, TS, QK)                                                                                                  \
    __device__ __forceinline__ float dot_##name(const u8* r, const signed char* xq, const float* xd, int nblk, int lane) {  \
        const u8* rr[1] = {r};                                                                                              \
        float s[1] = {0.f};                                                                                                 \
        dots_##name<1>(rr, xq, xd, nblk, lane, s);                                                                          \
        return warp_sum(s[0]);                                                                                              \
    }                                                                                                                       \
    __device__ __forceinline__ float glu_##name(const u8* rg, const u8* ru, const signed char* xq, const float* xd, int nblk, \
                                                int lane, int gelu) {                                                       \
        const u8* rr[2] = {rg, ru};                                                                                         \
        float s[2] = {0.f, 0.f};                                                                                            \
        dots_##name<2>(rr, xq, xd, nblk, lane, s);                                                                          \
        const float g = warp_sum(s[0]), u = warp_sum(s[1]);                                                                 \
        return act(g, gelu) * u;                                                                                            \
    }                                                                                                                       \
    extern "C" __global__ void mvq_##name(const u8* w, const signed char* xq, const float* xd, float* y, int rows, int cols) { \
        const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;                     \
        if (row >= rows) return;                                                                                            \
        const int nblk = cols / QK;                                                                                         \
        const float s = dot_##name(w + (size_t)row * nblk * TS, xq, xd, nblk, lane);                                        \
        if (lane == 0) y[row] = s;                                                                                          \
    }                                                                                                                       \
    extern "C" __global__ void mvq_glu_##name(const u8* wg, const u8* wu, const signed char* xq, const float* xd, float* y,  \
                                              int rows, int cols, int gelu) {                                               \
        const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;                     \
        if (row >= rows) return;                                                                                            \
        const int nblk = cols / QK;                                                                                         \
        const size_t o = (size_t)row * nblk * TS;                                                                           \
        const float v = glu_##name(wg + o, wu + o, xq, xd, nblk, lane, gelu);                                               \
        if (lane == 0) y[row] = v;                                                                                          \
    }
MVQ(q8_0, 34, 32)
MVQ(q4_0, 18, 32)
MVQ(q4_k, 144, 256)
MVQ(q5_k, 176, 256)
MVQ(q6_k, 210, 256)

// attention, faster layout: 4 warps per (head, token); each warp scores keys t = warp, warp+4, ... with its 32 lanes
// splitting the head's dimensions (reads of a key row line up), softmax over the block, then threads take output
// dimensions and walk the values in order (reads line up again).
// MAXHD: the largest head size the query copy in shared memory holds (Gemma 4's full layers: 512).
template <int MAXHD>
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
    __shared__ float qs[MAXHD];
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
    attention2_at<256>(q, kc, vc, out, scratch, n_head, group, hd, kv_dim, pos0, window, scale, n_ctx);
}

extern "C" __global__ void attention2_x(const float* q, const float* kc, const float* vc, float* out, float* scratch,
                                        int n_head, int group, int hd, int kv_dim, int pos0, const int* pp, int window, float scale, int n_ctx) {
    attention2_at<256>(q, kc, vc, out, scratch, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, scale, n_ctx);
}

// heads of up to 512 values (Gemma 4's full-attention layers)
extern "C" __global__ void attention2_x512(const float* q, const float* kc, const float* vc, float* out, float* scratch,
                                           int n_head, int group, int hd, int kv_dim, int pos0, const int* pp, int window, float scale, int n_ctx) {
    attention2_at<512>(q, kc, vc, out, scratch, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, scale, n_ctx);
}

// x[i] *= s (Gemma 4's per-layer output scale)
extern "C" __global__ void scale(float* x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// g[r][i] = act(g[r][i]) * u[r * ustride + i] for `rows` rows of n (Gemma 4's per-layer inputs: u is one layer's
// slice of every token's row)
extern "C" __global__ void glu_rows(float* g, const float* u, int n, int rows, int ustride, int gelu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    int r = i / n, c = i - r * n;
    float x = g[i];
    float a = gelu ? 0.5f * x * (1.f + tanhf(0.7978846f * x * (1.f + 0.044715f * x * x))) : x / (1.f + __expf(-x));
    g[i] = a * u[(size_t)r * ustride + c];
}

// ---- the key/value cache: f32 or f16 ----
template <class KV> struct KVT;
template <> struct KVT<float> {
    static __device__ __forceinline__ float ld(const float* p) { return *p; }
    static __device__ __forceinline__ void st(float* p, float v) { *p = v; }
    // 8 values from a 32-byte aligned address
    static __device__ __forceinline__ void ld8(const float* p, float* o) {
        const float4 a = ((const float4*)p)[0], b = ((const float4*)p)[1];
        o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
    }
    template <int C> static __device__ __forceinline__ void ldc(const float* p, float* o) {
#pragma unroll
        for (int j = 0; j < C; ++j) o[j] = p[j];
    }
};
template <> struct KVT<__half> {
    static __device__ __forceinline__ float ld(const __half* p) { return __half2float(*p); }
    static __device__ __forceinline__ void st(__half* p, float v) { *p = __float2half(v); }
    static __device__ __forceinline__ void ld8(const __half* p, float* o) {
        const uint4 u = *(const uint4*)p;
        const __half2* h = (const __half2*)&u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            o[2 * i] = f.x;
            o[2 * i + 1] = f.y;
        }
    }
    template <int C> static __device__ __forceinline__ void ldc(const __half* p, float* o) {
        const __half2* h = (const __half2*)p;
#pragma unroll
        for (int j = 0; j < C / 2; ++j) {
            const float2 f = __half22float2(h[j]);
            o[2 * j] = f.x;
            o[2 * j + 1] = f.y;
        }
    }
};

// C consecutive values (C a multiple of 4) from a 16-byte aligned address
template <int C> __device__ __forceinline__ void ldv(const float* p, float* o) {
#pragma unroll
    for (int i = 0; i < C / 4; ++i) {
        const float4 a = ((const float4*)p)[i];
        o[4 * i] = a.x;
        o[4 * i + 1] = a.y;
        o[4 * i + 2] = a.z;
        o[4 * i + 3] = a.w;
    }
}
// C consecutive f16 values (16-byte aligned when C is a multiple of 8, else 4-byte)
template <int C> __device__ __forceinline__ void ldv(const __half* p, float* o) {
    if (C % 8 == 0) {
#pragma unroll
        for (int i = 0; i < C / 8; ++i) KVT<__half>::ld8(p + 8 * i, o + 8 * i);
    } else {
        KVT<__half>::template ldc<C>(p, o);
    }
}

// ---- attention with few KV heads (Gemma: one) ----
// One block per (KV head, key split) and token, one warp per query head of the group. Every warp walks the same keys,
// so a K/V row comes from GPU memory once and from L1 for the other warps (the query heads no longer read the cache
// once each). Lane = C dims; U keys per step, online softmax. With one split the output is written; with more, each
// split writes (output, max, sum) rows of HD + 2 floats for flash_combine_w. Generation uses many splits; prompts
// (heads too wide for the flash kernels) one, with a block per token.
template <int HD, int U, class KV>
__device__ __forceinline__ void attn_dec_w_body(const float* q, const KV* kc, const KV* vc, float* out, float* part, int n_head,
                                                int group, int hd, int kv_dim, int pos, int window, float scale, int n_split) {
    constexpr int C = HD / 32;
    const int n_kv = n_head / group;
    const int kh = blockIdx.x % n_kv, split = blockIdx.x / n_kv, b = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = kh * group + warp;
    pos += b;
    const int klo = window > 0 ? max(0, pos + 1 - window) : 0;
    const int per = (pos + 1 - klo + n_split - 1) / n_split;
    const int k0 = klo + split * per, k1 = min(pos + 1, k0 + per);
    const int d0 = lane * C;
    const bool mine = d0 < hd;
    const size_t row = (size_t)b * n_head + h;
    float qr[C], acc[C];
#pragma unroll
    for (int j = 0; j < C; ++j) {
        qr[j] = 0.f;
        acc[j] = 0.f;
    }
    if (mine) {
#pragma unroll
        for (int j = 0; j < C; ++j) qr[j] = q[row * hd + d0 + j] * scale;
    }
    float m = -1e30f, l = 0.f;
    const KV* kb = kc + (size_t)kh * hd + d0;
    const KV* vb = vc + (size_t)kh * hd + d0;
    for (int t = k0; t < k1; t += U) {
        float kv[U][C], vv[U][C], s[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (mine && t + u < k1) {
                ldv<C>(kb + (size_t)(t + u) * kv_dim, kv[u]);
                ldv<C>(vb + (size_t)(t + u) * kv_dim, vv[u]);
            } else {
#pragma unroll
                for (int j = 0; j < C; ++j) kv[u][j] = vv[u][j] = 0.f;
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            float a = 0.f;
#pragma unroll
            for (int j = 0; j < C; ++j) a += qr[j] * kv[u][j];
            s[u] = a;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
            for (int u = 0; u < U; ++u) s[u] += __shfl_xor_sync(0xffffffff, s[u], o);
        }
        float mx = -1e30f;
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (t + u < k1) mx = fmaxf(mx, s[u]);
        const float mn = fmaxf(m, mx), corr = __expf(m - mn);
        float p[U], ps = 0.f;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            p[u] = t + u < k1 ? __expf(s[u] - mn) : 0.f;
            ps += p[u];
        }
        l = l * corr + ps;
        m = mn;
#pragma unroll
        for (int j = 0; j < C; ++j) {
            float a = acc[j] * corr;
#pragma unroll
            for (int u = 0; u < U; ++u) a += p[u] * vv[u][j];
            acc[j] = a;
        }
    }
    if (n_split == 1) {
        const float inv = l > 0.f ? 1.f / l : 0.f;
        if (mine) {
#pragma unroll
            for (int j = 0; j < C; ++j) out[row * hd + d0 + j] = acc[j] * inv;
        }
    } else {
        float* pr = part + (row * n_split + split) * (HD + 2);
        if (mine) {
#pragma unroll
            for (int j = 0; j < C; ++j) pr[d0 + j] = acc[j];
        }
        if (lane == 0) {
            pr[HD] = m;
            pr[HD + 1] = l;
        }
    }
}

#define ATTN_DEC_W(HD, U, NAME, KV)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256)                                                                       \
        NAME(const float* q, const KV* kc, const KV* vc, float* out, float* part, int n_head, int group, int hd, int kv_dim, \
             int pos0, const int* pp, int window, float scale, int n_split) {                                               \
        attn_dec_w_body<HD, U, KV>(q, kc, vc, out, part, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, scale, n_split); \
    }
ATTN_DEC_W(128, 4, attn_dec_w_128, float)
ATTN_DEC_W(256, 4, attn_dec_w_256, float)
ATTN_DEC_W(512, 2, attn_dec_w_512, float)
ATTN_DEC_W(128, 4, attn_dec_w_h_128, __half)
ATTN_DEC_W(256, 4, attn_dec_w_h_256, __half)

// Merge key splits: one warp per (row, 32 dims), so the merge spreads over the GPU. Each split's row in `part` holds
// the unnormalised output, then max and sum (at stride - 2); at most 64 splits.
// With xq (generation, hd a multiple of 32) it also leaves the 8-bit copy of `out` for the output product.
extern "C" __global__ void flash_combine_w(const float* part, float* out, int rows, int hd, int n_split, int stride,
                                           signed char* xq, float* xd) {
    const int chunks = (hd + 31) >> 5;
    const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (gw >= rows * chunks) return;  // whole warps
    const int row = gw / chunks, d = (gw - row * chunks) * 32 + lane;
    const float* p = part + (size_t)row * n_split * stride;
    const int hm = stride - 2;
    const bool a0 = lane < n_split, a1 = lane + 32 < n_split;
    const float m0 = a0 ? p[lane * stride + hm] : -1e30f, m1 = a1 ? p[(lane + 32) * stride + hm] : -1e30f;
    float mx = fmaxf(m0, m1);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const float w0 = a0 ? __expf(m0 - mx) : 0.f, w1 = a1 ? __expf(m1 - mx) : 0.f;
    float sum = (a0 ? p[lane * stride + hm + 1] * w0 : 0.f) + (a1 ? p[(lane + 32) * stride + hm + 1] * w1 : 0.f);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    const bool ok = d < hd;
    float a = 0.f;
#pragma unroll 8
    for (int s = 0; s < n_split; ++s) {
        const float w = __shfl_sync(0xffffffff, s < 32 ? w0 : w1, s & 31);
        if (ok) a += p[(size_t)s * stride + d] * w;
    }
    a *= inv;
    if (ok) out[(size_t)row * hd + d] = a;
    if (xq) quantize_group(a, true, lane, xq + (size_t)gw * 32 + lane, xd + 2 * (size_t)gw);
}

// ---- flash attention ----
// One block (4 warps) per (KV head, tile of rows, key split). A row is one (token, query head) pair; the query heads
// that share a KV head (grouped-query attention) sit in the same block, so every K/V tile is loaded once for all of
// them. K and V tiles of BK keys go through shared memory; each warp keeps R rows with a running max and sum
// (online softmax), so scores never go to GPU memory. With n_split > 1 the keys are split across blocks and each
// writes (unnormalised output, max, sum) to `part` for flash_combine.
// Row r -> token b = r / group, head h = kv_head * group + r % group. Position from *pp when pp is set.
template <int R, int BK, int HD, class KV>
__device__ __forceinline__ void flash_attn_body(float* qs, float* ks, float* vs, const float* q, const KV* kc, const KV* vc,
                                                float* out, float* part, int nb, int n_head, int group, int hd, int kv_dim,
                                                int pos0, int window, float scale, int n_split) {
    constexpr int C = HD / 32;   // value dims per lane (lane + 32 j)
    constexpr int KS = HD + 4;   // K row stride in shared memory: 16-byte rows, no bank conflicts for 16-byte loads
    const int n_kv = n_head / group;
    const int kh = blockIdx.x % n_kv, split = blockIdx.x / n_kv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.y * (4 * R);
    const int nr = min(4 * R, nb * group - r0);
    if (nr <= 0) return;
    for (int e = threadIdx.x; e < nr * hd; e += blockDim.x) {
        const int i = e / hd, d = e - i * hd;
        const int r = r0 + i, b = r / group, h = kh * group + r % group;
        qs[i * HD + d] = q[((size_t)b * n_head + h) * hd + d] * scale;
    }
    // keys any row of the block can see, then this split's share
    const int b_first = r0 / group, b_last = (r0 + nr - 1) / group;
    const int khi = pos0 + b_last;
    const int klo = window > 0 ? max(0, pos0 + b_first + 1 - window) : 0;
    const int per = (khi + 1 - klo + n_split - 1) / n_split;
    const int k0 = klo + split * per, k1 = min(khi + 1, k0 + per);
    // this warp's rows: their positions and the first key each can see
    int pos[R], lo[R];
    bool live[R];
    float m[R], l[R], acc[R][C];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = warp * R + r;
        live[r] = i < nr;
        pos[r] = pos0 + (r0 + min(i, nr - 1)) / group;
        lo[r] = window > 0 ? pos[r] + 1 - window : 0;
        m[r] = -1e30f;
        l[r] = 0.f;
#pragma unroll
        for (int j = 0; j < C; ++j) acc[r][j] = 0.f;
    }
    for (int t0 = k0; t0 < k1; t0 += BK) {
        const int nk = min(BK, k1 - t0);
        __syncthreads();
        for (int e = threadIdx.x; e < nk * hd; e += blockDim.x) {
            const int k = e / hd, d = e - k * hd;
            const size_t off = (size_t)(t0 + k) * kv_dim + kh * hd + d;
            ks[k * KS + d] = KVT<KV>::ld(kc + off);
            vs[k * HD + d] = KVT<KV>::ld(vc + off);
        }
        __syncthreads();
        // scores: lane = key; the key row is read once for all of the warp's rows
        float s[R];
#pragma unroll
        for (int r = 0; r < R; ++r) s[r] = 0.f;
        if (lane < nk) {
            const float* kr = ks + lane * KS;
            for (int d = 0; d < hd; d += 4) {
                const float4 k4 = *(const float4*)(kr + d);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4 q4 = *(const float4*)(qs + (warp * R + r) * HD + d);
                    s[r] += q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
                }
            }
        }
        const int t = t0 + lane;
        float p[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float sv = (live[r] && lane < nk && t <= pos[r] && t >= lo[r]) ? s[r] : -1e30f;
            float mx = sv;
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
            p[r] = 0.f;
            if (mx > -1e29f) {
                const float mn = fmaxf(m[r], mx);
                const float corr = __expf(m[r] - mn);
                p[r] = __expf(sv - mn);
                float ps = p[r];
                for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
                l[r] = l[r] * corr + ps;
                m[r] = mn;
#pragma unroll
                for (int j = 0; j < C; ++j) acc[r][j] *= corr;
            }
        }
        // values: each key's row is read once for all rows
        for (int k = 0; k < nk; ++k) {
            float v[C];
            const float* vr = vs + k * HD + lane;
#pragma unroll
            for (int j = 0; j < C; ++j) v[j] = vr[32 * j];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float pk = __shfl_sync(0xffffffff, p[r], k);
#pragma unroll
                for (int j = 0; j < C; ++j) acc[r][j] += pk * v[j];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int i = warp * R + r;
        if (i < nr) {
            const int rr = r0 + i, b = rr / group, h = kh * group + rr % group;
            const size_t row = (size_t)b * n_head + h;
            if (n_split == 1) {
                const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    const int d = lane + 32 * j;
                    if (d < hd) out[row * hd + d] = acc[r][j] * inv;
                }
            } else {
                float* pr = part + (row * n_split + split) * (HD + 2);
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    const int d = lane + 32 * j;
                    if (d < hd) pr[d] = acc[r][j];
                }
                if (lane == 0) {
                    pr[HD] = m[r];
                    pr[HD + 1] = l[r];
                }
            }
        }
    }
}

#define FLASH(HD, R, BK, NAME, KV)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                                 \
        const float* q, const KV* kc, const KV* vc, float* out, float* part, int nb, int n_head, int group, int hd,         \
        int kv_dim, int pos0, const int* pp, int window, float scale, int n_split) {                                       \
        __shared__ __align__(16) float qs[4 * R * HD];                                                                  \
        __shared__ __align__(16) float ks[BK * (HD + 4)];                                                              \
        __shared__ float vs[BK * HD];                                                                                  \
        flash_attn_body<R, BK, HD, KV>(qs, ks, vs, q, kc, vc, out, part, nb, n_head, group, hd, kv_dim, pp ? *pp : pos0,    \
                                       window, scale, n_split);                                                             \
    }
FLASH(64, 8, 32, flash_attn_64, float)
FLASH(128, 4, 32, flash_attn_128, float)
FLASH(256, 2, 16, flash_attn_256, float)
FLASH(64, 8, 32, flash_attn_h_64, __half)
FLASH(128, 4, 32, flash_attn_h_128, __half)
FLASH(256, 2, 16, flash_attn_h_256, __half)

// Merge the key splits: one warp per row; `stride` = HD + 2 of the flash kernel that wrote `part`.
extern "C" __global__ void flash_combine(const float* part, float* out, int rows, int hd, int n_split, int stride) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* p = part + (size_t)row * n_split * stride;
    const int hm = stride - 2;
    float mx = -1e30f;
    for (int s = 0; s < n_split; ++s) mx = fmaxf(mx, p[s * stride + hm]);
    float sum = 0.f;
    for (int s = 0; s < n_split; ++s) sum += p[s * stride + hm + 1] * __expf(p[s * stride + hm] - mx);
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    for (int d = lane; d < hd; d += 32) {
        float a = 0.f;
        for (int s = 0; s < n_split; ++s) a += p[s * stride + d] * __expf(p[s * stride + hm] - mx);
        out[(size_t)row * hd + d] = a * inv;
    }
}

// ---- fused layer steps (fewer launches per token) ----

// x += y (the residual), then out = x / rms(x) * w; one block (256 threads) per row
extern "C" __global__ void add_rms_norm(float* x, const float* y, const float* w, float* out, int n, float eps) {
    float* xr = x + (size_t)blockIdx.x * n;
    const float* yr = y + (size_t)blockIdx.x * n;
    float* o = out + (size_t)blockIdx.x * n;
    __shared__ float red[256];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] + yr[i];
        xr[i] = v;
        s += v * v;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) red[threadIdx.x] += red[threadIdx.x + k];
        __syncthreads();
    }
    const float scale = rsqrtf(red[0] / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = xr[i] * scale * w[i];
}

// Everything between the q/k/v products and attention, for nb tokens: biases (optional), RMS norm per head of q and k
// (optional), rope on q and k (n_dims 0: none), then k and v into the caches at the token's position. One block
// (128 threads) per (head slot, token): slots below n_head are query heads, the others key/value heads. hd <= 256.
template <class KV>
__device__ __forceinline__ void qkv_post_body(float* q, const float* k, const float* v, KV* kc, KV* vc, const float* bq,
                                              const float* bk, const float* bv, const float* qn, const float* kn, int n_head,
                                              int n_kv, int hd, int n_dims, int pos0, const int* pp, float pscale, float base,
                                              const float* ff, int neox, float mscale, float eps, float* buf, float* red) {
    const int slot = blockIdx.x, b = blockIdx.y, t = threadIdx.x, bd = blockDim.x;
    const int pos = (pp ? *pp : pos0) + b;
    const bool isq = slot < n_head;
    const int h = isq ? slot : slot - n_head;
    const float* src = isq ? q + ((size_t)b * n_head + h) * hd : k + ((size_t)b * n_kv + h) * hd;
    const float* bias = isq ? bq : bk;
    const float* nw = isq ? qn : kn;
    for (int d = t; d < hd; d += bd) buf[d] = src[d] + (bias ? bias[h * hd + d] : 0.f);
    __syncthreads();
    if (nw) {
        float s = 0.f;
        for (int d = t; d < hd; d += bd) s += buf[d] * buf[d];
        red[t] = s;
        __syncthreads();
        for (int k2 = bd / 2; k2 > 0; k2 >>= 1) {
            if (t < k2) red[t] += red[t + k2];
            __syncthreads();
        }
        const float sc = rsqrtf(red[0] / hd + eps);
        for (int d = t; d < hd; d += bd) buf[d] *= sc * nw[d];
        __syncthreads();
    }
    for (int i = t; i < n_dims / 2; i += bd) {
        float theta = pos * pscale * powf(base, -(2.f * i) / n_dims);
        if (ff) theta /= ff[i];
        float sn, cs;
        sincosf(theta, &sn, &cs);
        sn *= mscale;
        cs *= mscale;
        const int a = neox ? i : 2 * i, c = neox ? i + n_dims / 2 : 2 * i + 1;
        const float x0 = buf[a], x1 = buf[c];
        buf[a] = x0 * cs - x1 * sn;
        buf[c] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    if (isq) {
        float* dst = q + ((size_t)b * n_head + h) * hd;
        for (int d = t; d < hd; d += bd) dst[d] = buf[d];
    } else {
        const size_t row = (size_t)pos * n_kv * hd + (size_t)h * hd;
        const float* vs = v + ((size_t)b * n_kv + h) * hd;
        for (int d = t; d < hd; d += bd) {
            KVT<KV>::st(kc + row + d, buf[d]);
            KVT<KV>::st(vc + row + d, vs[d] + (bv ? bv[h * hd + d] : 0.f));
        }
    }
}

#define QKV_POST(NAME, KV)                                                                                               \
    extern "C" __global__ void NAME(float* q, const float* k, const float* v, KV* kc, KV* vc, const float* bq,          \
                                    const float* bk, const float* bv, const float* qn, const float* kn, int n_head,      \
                                    int n_kv, int hd, int n_dims, int pos0, const int* pp, float pscale, float base,     \
                                    const float* ff, int neox, float mscale, float eps) {                               \
        __shared__ float buf[256];                                                                                       \
        __shared__ float red[128];                                                                                       \
        qkv_post_body<KV>(q, k, v, kc, vc, bq, bk, bv, qn, kn, n_head, n_kv, hd, n_dims, pos0, pp, pscale, base, ff,     \
                          neox, mscale, eps, buf, red);                                                                  \
    }
QKV_POST(qkv_post, float)
QKV_POST(qkv_post_h, __half)

// The same, one warp per (head slot, token), 4 per block: the row stays in registers (8 values per lane, hd <= 256),
// the norm is a warp sum (v_norm: V is normalised per head too, without a weight) and rope reads its partner values from the warp's own strip of shared memory. The block
// version above spends most of its time in block-wide syncs on prompts (24 x 512 blocks for Qwen3-0.6B).
template <class KV>
__device__ __forceinline__ void qkv_post_warp(float* q, const float* k, const float* v, KV* kc, KV* vc, const float* bq,
                                              const float* bk, const float* bv, const float* qn, const float* kn, int n_head,
                                              int n_kv, int hd, int n_dims, int pos0, const int* pp, float pscale, float base,
                                              const float* ff, int neox, float mscale, float eps, int nb, int v_norm, float* strip) {
    const int lane = threadIdx.x & 31, item = blockIdx.x * 4 + (threadIdx.x >> 5), slots = n_head + n_kv;
    if (item >= slots * nb) return;
    const int b = item / slots, slot = item - b * slots;
    const int pos = (pp ? *pp : pos0) + b;
    const bool isq = slot < n_head;
    const int h = isq ? slot : slot - n_head;
    const float* src = isq ? q + ((size_t)b * n_head + h) * hd : k + ((size_t)b * n_kv + h) * hd;
    const float* bias = isq ? bq : bk;
    const float* nw = isq ? qn : kn;
    float x[8];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = lane + 32 * j;
        x[j] = d < hd ? src[d] + (bias ? bias[h * hd + d] : 0.f) : 0.f;
        ss += x[j] * x[j];
    }
    if (nw) {
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const float sc = rsqrtf(ss / hd + eps);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < hd) x[j] *= sc * nw[d];
        }
    }
    if (n_dims > 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < hd) strip[d] = x[j];
        }
        __syncwarp();
        const int half = n_dims / 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < n_dims) {
                // pair (a, c): a' = a cos - c sin, c' = a sin + c cos
                const bool first = neox ? d < half : (d & 1) == 0;
                const int i = neox ? (first ? d : d - half) : d >> 1;
                const int p = neox ? (first ? d + half : d - half) : d ^ 1;
                float theta = pos * pscale * powf(base, -(2.f * i) / n_dims);
                if (ff) theta /= ff[i];
                float sn, cs;
                sincosf(theta, &sn, &cs);
                sn *= mscale;
                cs *= mscale;
                const float xp = strip[p];
                x[j] = first ? x[j] * cs - xp * sn : xp * sn + x[j] * cs;
            }
        }
    }
    if (isq) {
        float* dst = q + ((size_t)b * n_head + h) * hd;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < hd) dst[d] = x[j];
        }
    } else {
        const size_t row = (size_t)pos * n_kv * hd + (size_t)h * hd;
        const float* vs = v + ((size_t)b * n_kv + h) * hd;
        float y[8], vv = 0.f, sc = 1.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            y[j] = d < hd ? vs[d] + (bv ? bv[h * hd + d] : 0.f) : 0.f;
            vv += y[j] * y[j];
        }
        if (v_norm) {
            for (int o = 16; o > 0; o >>= 1) vv += __shfl_xor_sync(0xffffffff, vv, o);
            sc = rsqrtf(vv / hd + eps);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = lane + 32 * j;
            if (d < hd) {
                KVT<KV>::st(kc + row + d, x[j]);
                KVT<KV>::st(vc + row + d, y[j] * sc);
            }
        }
    }
}

#define QKV_POST_W(NAME, KV)                                                                                             \
    extern "C" __global__ void __launch_bounds__(128) NAME(float* q, const float* k, const float* v, KV* kc, KV* vc,     \
                                    const float* bq, const float* bk, const float* bv, const float* qn, const float* kn, \
                                    int n_head, int n_kv, int hd, int n_dims, int pos0, const int* pp, float pscale,     \
                                    float base, const float* ff, int neox, float mscale, float eps, int nb, int v_norm) { \
        __shared__ float strips[4][256];                                                                                 \
        qkv_post_warp<KV>(q, k, v, kc, vc, bq, bk, bv, qn, kn, n_head, n_kv, hd, n_dims, pos0, pp, pscale, base, ff,     \
                          neox, mscale, eps, nb, v_norm, strips[threadIdx.x >> 5]);                                              \
    }
QKV_POST_W(qkv_post_w, float)
QKV_POST_W(qkv_post_w_h, __half)

// ---- mixture of experts on the GPU (no trip to the CPU: the chosen experts stay in GPU memory) ----

// Router logits of nb tokens -> the k chosen experts and their weights, one warp per token. Ties go to the lower
// index (like a stable sort). mode 0: softmax over all experts, weights renormalised over the k chosen (Mixtral,
// Qwen3-MoE); 1: softmax over all, not renormalised; 2: softmax over the k chosen logits (gpt-oss). n_exp <= 1024.
extern "C" __global__ void moe_route(const float* logits, int* ids, float* wts, int nb, int n_exp, int k, int mode) {
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float* l = logits + (size_t)b * n_exp;
    float mx = -1e30f;
    for (int e = lane; e < n_exp; e += 32) mx = fmaxf(mx, l[e]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    float sum = 0.f;
    for (int e = lane; e < n_exp; e += 32) sum += __expf(l[e] - mx);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    unsigned taken = 0;  // bit t: expert lane + 32 t already chosen
    float total = 0.f, first = 0.f;
    for (int j = 0; j < k; ++j) {
        float best = -1e30f;
        int bi = 0x7fffffff;
        for (int t = 0, e = lane; e < n_exp; e += 32, ++t)
            if (!((taken >> t) & 1u) && l[e] > best) {
                best = l[e];
                bi = e;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffff, best, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ob > best || (ob == best && oi < bi)) {
                best = ob;
                bi = oi;
            }
        }
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        if (j == 0) first = best;
        const float w = mode == 2 ? __expf(best - first) : __expf(best - mx) / sum;
        total += w;
        if (lane == 0) {
            ids[b * k + j] = bi;
            wts[b * k + j] = w;
        }
    }
    if (lane == 0 && mode != 1)
        for (int j = 0; j < k; ++j) wts[b * k + j] /= total;
}

// y[s] = W[ids[s]] x[s / x_div] for nb * k slots (grid.y = slot): every slot multiplies by its own expert's matrix,
// found from the id in GPU memory. `eb`: bytes per expert. Gate/up read the token's input (x_div = k), down its
// slot's own (x_div = 1).
template <class T>
__device__ void matvec_id(const u8* w, long long eb, const int* ids, const float* x, float* y, int rows, int cols, int x_div) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, s = blockIdx.y;
    if (row >= rows) return;
    const int nblk = cols / T::QK;
    const u8* r = w + (size_t)ids[s] * eb + (size_t)row * nblk * T::TS;
    const float* xv = x + (size_t)(s / x_div) * cols;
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
    if (lane == 0) y[(size_t)s * rows + row] = sum;
}

#define KERNEL_ID(name, T)                                                                                               \
    extern "C" __global__ void mv_id_##name(const u8* w, long long eb, const int* ids, const float* x, float* y, int rows, \
                                            int cols, int x_div) {                                                       \
        matvec_id<T>(w, eb, ids, x, y, rows, cols, x_div);                                                               \
    }
KERNEL_ID(f32, F32)
KERNEL_ID(f16, F16)
KERNEL_ID(bf16, BF16)
KERNEL_ID(q4_0, Q4_0)
KERNEL_ID(q4_1, Q4_1)
KERNEL_ID(q5_0, Q5_0)
KERNEL_ID(q5_1, Q5_1)
KERNEL_ID(q8_0, Q8_0)
KERNEL_ID(iq4_nl, IQ4_NL)
KERNEL_ID(q2_k, Q2_K)
KERNEL_ID(q3_k, Q3_K)
KERNEL_ID(q4_k, Q4_K)
KERNEL_ID(q5_k, Q5_K)
KERNEL_ID(q6_k, Q6_K)
KERNEL_ID(iq4_xs, IQ4_XS)

// The same on 8-bit activations with dp4a; mvq_id_glu: gate and up of the slot's expert plus the GLU in one pass.
#define MVQ_ID(name, TS, QK)                                                                                             \
    extern "C" __global__ void mvq_id_##name(const u8* w, long long eb, const int* ids, const signed char* xq,           \
                                             const float* xd, float* y, int rows, int cols, int x_div) {                  \
        const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, s = blockIdx.y; \
        if (row >= rows) return;                                                                                          \
        const int nblk = cols / QK;                                                                                       \
        const size_t xo = (size_t)(s / x_div) * cols;                                                                     \
        const float v = dot_##name(w + (size_t)ids[s] * eb + (size_t)row * nblk * TS, xq + xo, xd + xo / 16, nblk, lane); \
        if (lane == 0) y[(size_t)s * rows + row] = v;                                                                     \
    }                                                                                                                     \
    extern "C" __global__ void mvq_id_glu_##name(const u8* wg, const u8* wu, long long eb, const int* ids,                \
                                                 const signed char* xq, const float* xd, float* y, int rows, int cols,    \
                                                 int x_div, int gelu) {                                                   \
        const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, s = blockIdx.y; \
        if (row >= rows) return;                                                                                          \
        const int nblk = cols / QK;                                                                                       \
        const size_t xo = (size_t)(s / x_div) * cols, wo = (size_t)ids[s] * eb + (size_t)row * nblk * TS;               \
        const float v = glu_##name(wg + wo, wu + wo, xq + xo, xd + xo / 16, nblk, lane, gelu);                            \
        if (lane == 0) y[(size_t)s * rows + row] = v;                                                                     \
    }
MVQ_ID(q8_0, 34, 32)
MVQ_ID(q4_0, 18, 32)
MVQ_ID(q4_k, 144, 256)
MVQ_ID(q5_k, 176, 256)
MVQ_ID(q6_k, 210, 256)

// out[b] = sum over the token's k slots of wts * y[slot]
extern "C" __global__ void moe_combine(const float* y, const float* wts, float* out, int nb, int k, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * n) return;
    const int b = i / n, d = i - b * n;
    float a = 0.f;
    for (int j = 0; j < k; ++j) a += wts[b * k + j] * y[((size_t)b * k + j) * n + d];
    out[i] = a;
}

// ---- flash attention for generation (a few rows per KV head) ----
// One block (4 warps) per (KV head, key split). The rows (token, query head pairs of this KV head, at most 8) are
// all in every warp; the warps take different keys (lane = key), so all 128 threads work. Each lane reads its key's
// row once for all rows; values are read by dimension (lane = dims) for every key of the step. At the end the four
// warps' (max, sum, output) are merged in shared memory; with n_split > 1 the result goes to `part` for flash_combine.
#define DEC_ROWS 8
template <int HD, class KV>
__device__ __forceinline__ void flash_decode_body(float* qs, float* mrg, const float* q, const KV* kc, const KV* vc, float* out,
                                                  float* part, int nb, int n_head, int group, int hd, int kv_dim, int pos0,
                                                  int window, float scale, int n_split, int* cnt, signed char* oq, float* od) {
    constexpr int C = HD / 32;  // value dims per lane
    const int n_kv = n_head / group;
    const int kh = blockIdx.x % n_kv, split = blockIdx.x / n_kv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rows = nb * group;  // <= DEC_ROWS
    for (int e = threadIdx.x; e < rows * hd; e += blockDim.x) {
        const int r = e / hd, d = e - r * hd;
        const int b = r / group, h = kh * group + r % group;
        qs[r * HD + d] = q[((size_t)b * n_head + h) * hd + d] * scale;
    }
    __syncthreads();
    const int khi = pos0 + nb - 1;
    const int klo = window > 0 ? max(0, pos0 + 1 - window) : 0;
    const int per = (khi + 1 - klo + n_split - 1) / n_split;
    const int k0 = klo + split * per, k1 = min(khi + 1, k0 + per);
    float m[DEC_ROWS], l[DEC_ROWS], acc[DEC_ROWS][C];
#pragma unroll
    for (int r = 0; r < DEC_ROWS; ++r) {
        m[r] = -1e30f;
        l[r] = 0.f;
#pragma unroll
        for (int j = 0; j < C; ++j) acc[r][j] = 0.f;
    }
    const int d0 = lane * C;  // this lane's value dims
    for (int t0 = k0 + warp * 32; t0 < k1; t0 += 128) {
        const int t = t0 + lane;
        float s[DEC_ROWS];
#pragma unroll
        for (int r = 0; r < DEC_ROWS; ++r) s[r] = -1e30f;
        if (t < k1) {
            const KV* kr = kc + (size_t)t * kv_dim + (size_t)kh * hd;
            float a[DEC_ROWS];
#pragma unroll
            for (int r = 0; r < DEC_ROWS; ++r) a[r] = 0.f;
#pragma unroll 4
            for (int d = 0; d < hd; d += 8) {
                float kv[8];
                KVT<KV>::ld8(kr + d, kv);
#pragma unroll
                for (int r = 0; r < DEC_ROWS; ++r) {
                    if (r < rows) {
                        const float4 x = *(const float4*)(qs + r * HD + d), y = *(const float4*)(qs + r * HD + d + 4);
                        a[r] += x.x * kv[0] + x.y * kv[1] + x.z * kv[2] + x.w * kv[3] + y.x * kv[4] + y.y * kv[5] + y.z * kv[6] + y.w * kv[7];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < DEC_ROWS; ++r) {
                if (r < rows) {
                    const int pos = pos0 + r / group;
                    const int lo = window > 0 ? pos + 1 - window : 0;
                    if (t <= pos && t >= lo) s[r] = a[r];
                }
            }
        }
        const int nk = min(32, k1 - t0);
        float p[DEC_ROWS];
#pragma unroll
        for (int r = 0; r < DEC_ROWS; ++r) {
            p[r] = 0.f;
            if (r < rows) {
                float mx = s[r];
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
                if (mx > -1e29f) {
                    const float mn = fmaxf(m[r], mx);
                    const float corr = __expf(m[r] - mn);
                    p[r] = __expf(s[r] - mn);
                    float ps = p[r];
                    for (int o = 16; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffff, ps, o);
                    l[r] = l[r] * corr + ps;
                    m[r] = mn;
#pragma unroll
                    for (int j = 0; j < C; ++j) acc[r][j] *= corr;
                }
            }
        }
        // values, eight keys' rows loaded together so their reads overlap
        for (int k8 = 0; k8 < nk; k8 += 8) {
            float v[8][C];
#pragma unroll
            for (int kk = 0; kk < 8; ++kk)
                if (k8 + kk < nk && d0 < hd) KVT<KV>::template ldc<C>(vc + (size_t)(t0 + k8 + kk) * kv_dim + (size_t)kh * hd + d0, v[kk]);
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                if (k8 + kk < nk) {
#pragma unroll
                    for (int r = 0; r < DEC_ROWS; ++r) {
                        if (r < rows) {
                            const float pk = __shfl_sync(0xffffffff, p[r], k8 + kk);
                            if (d0 < hd) {
#pragma unroll
                                for (int j = 0; j < C; ++j) acc[r][j] += pk * v[kk][j];
                            }
                        }
                    }
                }
            }
        }
    }
    // merge the four warps: mrg[warp][row] = (C values per lane..., then max, sum)
    const int stride = HD + 2;
#pragma unroll
    for (int r = 0; r < DEC_ROWS; ++r) {
        if (r < rows) {
            float* w = mrg + ((size_t)warp * DEC_ROWS + r) * stride;
#pragma unroll
            for (int j = 0; j < C; ++j) w[d0 + j] = acc[r][j];
            if (lane == 0) {
                w[HD] = m[r];
                w[HD + 1] = l[r];
            }
        }
    }
    __syncthreads();
    // whole warps step together (hd % 32 == 0 when oq is set), so a warp's 32 values share one 8-bit scale
    for (int base = 0; base < rows * hd; base += blockDim.x) {
        const int e = base + threadIdx.x;
        const bool ok = e < rows * hd;
        const int r = ok ? e / hd : 0, d = ok ? e - r * hd : 0;
        float mx = -1e30f;
        for (int w = 0; w < 4; ++w) mx = fmaxf(mx, mrg[((size_t)w * DEC_ROWS + r) * stride + HD]);
        float o = 0.f, sum = 0.f;
        for (int w = 0; w < 4; ++w) {
            const float* src = mrg + ((size_t)w * DEC_ROWS + r) * stride;
            const float f = __expf(src[HD] - mx);
            o += src[d] * f;
            sum += src[HD + 1] * f;
        }
        const int b = r / group, h = kh * group + r % group;
        const size_t row = (size_t)b * n_head + h;
        if (n_split == 1) {
            const float v = sum > 0.f ? o / sum : 0.f;
            if (oq) {
                float a = ok ? fabsf(v) : 0.f;
                for (int o2 = 16; o2 > 0; o2 >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o2));
                const float dq = a / 127.f;
                if (ok) {
                    oq[row * hd + d] = (signed char)(dq == 0.f ? 0 : __float2int_rn(v / dq));
                    if ((threadIdx.x & 31) == 0) od[(row * hd + d) >> 5] = dq;
                }
            }
            if (ok) out[row * hd + d] = v;
        } else if (ok) {
            float* pr = part + (row * n_split + split) * (HD + 2);
            pr[d] = o;
            if (d == 0) {
                pr[HD] = mx;
                pr[HD + 1] = sum;
            }
        }
    }
    if (n_split == 1 || !cnt) return;
    // the last block of this KV head to finish merges every split (no separate launch)
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&cnt[kh], 1) == n_split - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int base = 0; base < rows * hd; base += blockDim.x) {
        const int e = base + threadIdx.x;
        const bool ok = e < rows * hd;
        const int r = ok ? e / hd : 0, d = ok ? e - r * hd : 0;
        const int b = r / group, h = kh * group + r % group;
        const size_t row = (size_t)b * n_head + h;
        const volatile float* p = part + row * n_split * (HD + 2);
        float mx = -1e30f;
        for (int s2 = 0; s2 < n_split; ++s2) mx = fmaxf(mx, p[s2 * (HD + 2) + HD]);
        float o = 0.f, sum = 0.f;
        for (int s2 = 0; s2 < n_split; ++s2) {
            const float f = __expf(p[s2 * (HD + 2) + HD] - mx);
            o += p[s2 * (HD + 2) + d] * f;
            sum += p[s2 * (HD + 2) + HD + 1] * f;
        }
        const float v = sum > 0.f ? o / sum : 0.f;
        if (oq) {
            float a = ok ? fabsf(v) : 0.f;
            for (int o2 = 16; o2 > 0; o2 >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, o2));
            const float dq = a / 127.f;
            if (ok) {
                oq[row * hd + d] = (signed char)(dq == 0.f ? 0 : __float2int_rn(v / dq));
                if ((threadIdx.x & 31) == 0) od[(row * hd + d) >> 5] = dq;
            }
        }
        if (ok) out[row * hd + d] = v;
    }
    if (threadIdx.x == 0) cnt[kh] = 0;
}

#define FLASH_DEC(HD, NAME, KV)                                                                                          \
    extern "C" __global__ void __launch_bounds__(128) NAME(                                                             \
        const float* q, const KV* kc, const KV* vc, float* out, float* part, int nb, int n_head, int group, int hd,      \
        int kv_dim, int pos0, const int* pp, int window, float scale, int n_split, int* cnt, signed char* oq, float* od) { \
        __shared__ __align__(16) float qs[DEC_ROWS * HD];                                                               \
        __shared__ float mrg[4 * DEC_ROWS * (HD + 2)];                                                                  \
        flash_decode_body<HD, KV>(qs, mrg, q, kc, vc, out, part, nb, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, \
                                  scale, n_split, cnt, oq, od);                                                         \
    }
FLASH_DEC(64, flash_decode2_64, float)
FLASH_DEC(128, flash_decode2_128, float)
FLASH_DEC(256, flash_decode2_256, float)
FLASH_DEC(64, flash_decode2_h_64, __half)
FLASH_DEC(128, flash_decode2_h_128, __half)
FLASH_DEC(256, flash_decode2_h_256, __half)

// ---- fewer launches per generated token ----

// The RMS norm (optionally after the residual add, x += y) that also writes the 8-bit copy of its output for the
// dp4a products that follow (xq, xd as quantize_q8 makes them). One row, one block of 256 threads; n % 32 == 0.
extern "C" __global__ void rms_norm_q8(float* x, const float* y, const float* w, float* out, signed char* xq, float* xd, int n,
                                       float eps) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        if (y) {
            v += y[i];
            x[i] = v;
        }
        s += v * v;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nw ? red[lane] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
        if (lane == 0) red[0] = t;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / n + eps);
    // whole warps step together so each 32-value group is one warp (for its max)
    for (int base = 0; base < n; base += blockDim.x) {
        const int i = base + threadIdx.x;
        const bool ok = i < n;
        const float v = ok ? x[i] * scale * w[i] : 0.f;
        if (ok) out[i] = v;
        quantize_group(v, ok, lane, xq + i, xd + 2 * (i >> 5));
    }
}

// The sum of s over the block (one warp sum per warp, one block sync)
__device__ __forceinline__ float block_sum(float s, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) red[warp] = s;
    __syncthreads();
    float t = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
    return t;
}

// From one branch's output to the next branch's input, one block per row of n values (n a multiple of 32, at most 8
// per thread): x = (x + y / rms(y) * wy) * mul, then out = x / rms(x) * w, and the 8-bit copy of out (one row only).
// y, wy, w and xq are optional (0). Gemma's layers norm the output of a branch, add it, (scale it) and norm the sum:
// up to four launches.
extern "C" __global__ void __launch_bounds__(1024) norm_chain(float* x, const float* y, const float* wy, float mul, const float* w,
                                                              float* out, signed char* xq, float* xd, int n, float eps) {
    __shared__ float r0[32], r1[32];
    const int t = threadIdx.x, bd = blockDim.x, lane = t & 31;
    const size_t o = (size_t)blockIdx.x * n;
    float* xr = x + o;
    float v[8];
    if (y) {
        const float* yr = y + o;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + j * bd;
            v[j] = i < n ? yr[i] : 0.f;
            s += v[j] * v[j];
        }
        if (wy) {
            const float k = rsqrtf(block_sum(s, r0) / n + eps);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = t + j * bd;
                if (i < n) v[j] *= k * wy[i];
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + j * bd;
            if (i < n) xr[i] = v[j] = (xr[i] + v[j]) * mul;
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = t + j * bd;
            v[j] = i < n ? xr[i] * mul : 0.f;
            if (i < n && mul != 1.f) xr[i] = v[j];
        }
    }
    if (!w) return;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += v[j] * v[j];
    const float k = rsqrtf(block_sum(s, r1) / n + eps);
    float* yo = out + o;
    // whole warps step together: each group of 32 values is one warp (its 8-bit scale is the warp's maximum)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = t + j * bd;
        const bool ok = i < n;
        const float a = ok ? v[j] * k * w[i] : 0.f;
        if (ok) yo[i] = a;
        if (xq && (j * bd + (t & ~31)) < n) quantize_group(a, ok, lane, xq + i, xd + 2 * (i >> 5));
    }
}

// q, k and v (or any up to three matrices on the same input) in one launch, dp4a: rows 0..r0-1 are matrix 0, the
// next r1 matrix 1, the next r2 matrix 2. t*: ggml type ids (8 Q8_0, 2 Q4_0, 12 Q4_K, 13 Q5_K, 14 Q6_K).
__device__ __forceinline__ float dot_any(int t, const u8* w, int row, const signed char* xq, const float* xd, int cols, int lane) {
    switch (t) {
        case 8: return dot_q8_0(w + (size_t)row * (cols / 32) * 34, xq, xd, cols / 32, lane);
        case 2: return dot_q4_0(w + (size_t)row * (cols / 32) * 18, xq, xd, cols / 32, lane);
        case 12: return dot_q4_k(w + (size_t)row * (cols / 256) * 144, xq, xd, cols / 256, lane);
        case 13: return dot_q5_k(w + (size_t)row * (cols / 256) * 176, xq, xd, cols / 256, lane);
        default: return dot_q6_k(w + (size_t)row * (cols / 256) * 210, xq, xd, cols / 256, lane);
    }
}
extern "C" __global__ void mvq3(const u8* w0, const u8* w1, const u8* w2, int t0, int t1, int t2, int r0, int r1, int r2,
                                const signed char* xq, const float* xd, float* y0, float* y1, float* y2, int cols) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const u8* w;
    float* y;
    int t;
    if (row < r0) {
        w = w0; y = y0; t = t0;
    } else if (row < r0 + r1) {
        row -= r0; w = w1; y = y1; t = t1;
    } else if (row < r0 + r1 + r2) {
        row -= r0 + r1; w = w2; y = y2; t = t2;
    } else {
        return;
    }
    const float v = dot_any(t, w, row, xq, xd, cols, lane);
    if (lane == 0) y[row] = v;
}

// gate+up+GLU for one token that also writes the 8-bit copy of its output for the down product: one block (8 warps)
// makes 32 consecutive rows, so their 8-bit scale is found in the block. rows % 32 == 0.
#define MVQ_GLU_Q8(name, TS, QK)                                                                                          \
    extern "C" __global__ void __launch_bounds__(256) mvq_glu_q8_##name(const u8* wg, const u8* wu, const signed char* xq, \
                                                                       const float* xd, float* y, signed char* yq,        \
                                                                       float* yd, int rows, int cols, int gelu) {         \
        __shared__ float vals[32];                                                                                        \
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nblk = cols / QK;                                    \
        for (int k = 0; k < 4; ++k) {                                                                                     \
            const int i = warp * 4 + k, row = blockIdx.x * 32 + i;                                                       \
            const size_t o = (size_t)row * nblk * TS;                                                                     \
            const float v = glu_##name(wg + o, wu + o, xq, xd, nblk, lane, gelu);                                         \
            if (lane == 0) vals[i] = v;                                                                                   \
        }                                                                                                                 \
        __syncthreads();                                                                                                  \
        if (warp == 0) {                                                                                                  \
            const float v = vals[lane];                                                                                   \
            const int row = blockIdx.x * 32 + lane;                                                                       \
            y[row] = v;                                                                                                   \
            quantize_group(v, true, lane, yq + row, yd + 2 * blockIdx.x);                                                 \
        }                                                                                                                 \
    }
MVQ_GLU_Q8(q8_0, 34, 32)
MVQ_GLU_Q8(q4_0, 18, 32)
MVQ_GLU_Q8(q4_k, 144, 256)
MVQ_GLU_Q8(q5_k, 176, 256)
MVQ_GLU_Q8(q6_k, 210, 256)

// ---- gated delta-net layers (Qwen 3.5) ----

// Causal depthwise conv + SiLU over nb tokens in order, one thread per channel: x[b][c] becomes
// silu(sum of the last kc inputs times the taps); the conv history (kc-1 per channel, oldest first) is updated.
extern "C" __global__ void gdn_conv(float* x, float* hist, const float* w, int nb, int channels, int kc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[8];
    const int nh = kc - 1;
    for (int t = 0; t < nh; ++t) h[t] = hist[c * nh + t];
    for (int b = 0; b < nb; ++b) {
        const float xi = x[(size_t)b * channels + c];
        float acc = xi * w[c * kc + nh];
        for (int t = 0; t < nh; ++t) acc += h[t] * w[c * kc + t];
        for (int t = 0; t + 1 < nh; ++t) h[t] = h[t + 1];
        if (nh > 0) h[nh - 1] = xi;
        x[(size_t)b * channels + c] = acc / (1.f + __expf(-acc));
    }
    for (int t = 0; t < nh; ++t) hist[c * nh + t] = h[t];
}

// The delta rule for nb tokens in order. One block (4 warps) per (value head, 32 state rows); each warp keeps 8 rows
// of the state in registers for the whole pass (lane = columns lane + 32 c). Per token: q and k of the head's key
// head (h % nk) L2-normalised, state *= exp(softplus(alpha + dt) * a), delta = (v - S k) * sigmoid(beta),
// S += delta k, y = S q / sqrt(d). x holds the conv output [q (nk*d) | k (nk*d) | v (nv*d)] per token.
// State row j of head h: s[(h * d + j) * d + i]. D = d (multiple of 32, at most 256).
template <int D>
__device__ __forceinline__ void gdn_rec_body(const float* x, const float* beta, const float* alpha, const float* dt, const float* a,
                                             float* s, float* y, int nb, int nk, int nv, float eps) {
    constexpr int C = D / 32;
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j0 = blockIdx.y * 32 + warp * 8;
    const int kh = h % nk, key_dim = nk * D, xs = 2 * key_dim + nv * D;
    float m[8][C];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) m[r][c] = s[((size_t)h * D + j0 + r) * D + lane + 32 * c];
    const float scale = rsqrtf((float)D);
    const float dth = dt[h], ah = a[h];
    // the next token's inputs are loaded while this one is computed
    float nq[C], nk_[C], nvv[8], nbe = 0.f, nal = 0.f;
    auto fetch = [&](int b) {
        const float* xb = x + (size_t)b * xs;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            nq[c] = xb[kh * D + lane + 32 * c];
            nk_[c] = xb[key_dim + kh * D + lane + 32 * c];
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) nvv[r] = xb[2 * key_dim + h * D + j0 + r];
        nbe = beta[b * nv + h];
        nal = alpha[b * nv + h];
    };
    if (nb > 0) fetch(0);
    for (int b = 0; b < nb; ++b) {
        float q[C], k[C], v[8];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            q[c] = nq[c];
            k[c] = nk_[c];
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) v[r] = nvv[r];
        const float be = nbe, al = nal;
        if (b + 1 < nb) fetch(b + 1);
        float sq = 0.f, sk2 = 0.f;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            sq += q[c] * q[c];
            sk2 += k[c] * k[c];
        }
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffff, sq, o);
            sk2 += __shfl_xor_sync(0xffffffff, sk2, o);
        }
        const float iq = rsqrtf(sq + eps), ik = rsqrtf(sk2 + eps);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            q[c] *= iq;
            k[c] *= ik;
        }
        const float bt = 1.f / (1.f + __expf(-be));
        const float xa = al + dth;
        const float sp = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(sp * ah);
        // all 8 rows' dot products, then their reductions together
        float dot[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float t = 0.f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                m[r][c] *= decay;
                t += m[r][c] * k[c];
            }
            dot[r] = t;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < 8; ++r) dot[r] += __shfl_xor_sync(0xffffffff, dot[r], o);
        float out[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float delta = (v[r] - dot[r]) * bt;
            float t = 0.f;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                m[r][c] += delta * k[c];
                t += m[r][c] * q[c];
            }
            out[r] = t;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < 8; ++r) out[r] += __shfl_xor_sync(0xffffffff, out[r], o);
        if (lane < 8) {
            float o8 = out[0];
#pragma unroll
            for (int r = 1; r < 8; ++r) if (lane == r) o8 = out[r];
            y[(size_t)b * nv * D + h * D + j0 + lane] = o8 * scale;
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < C; ++c) s[((size_t)h * D + j0 + r) * D + lane + 32 * c] = m[r][c];
}
#define GDN_REC(D)                                                                                                     \
    extern "C" __global__ void __launch_bounds__(128) gdn_rec_##D(const float* x, const float* beta, const float* alpha, \
                                                                   const float* dt, const float* a, float* s, float* y,  \
                                                                   int nb, int nk, int nv, float eps) {                  \
        gdn_rec_body<D>(x, beta, alpha, dt, a, s, y, nb, nk, nv, eps);                                                   \
    }
GDN_REC(64)
GDN_REC(128)
GDN_REC(256)


// ---- the same layer for prompts: the tokens in parallel wherever they can be ----
// Conv for every (channel, token) at once into `out`, then the q and k heads L2-normalised (channels below qk_end;
// d divides the block of 256, so a head is d/32 whole warps of it and never straddles the q/k | v boundary). The
// input stays: gdn_hist reads it afterwards.
extern "C" __global__ void __launch_bounds__(256) gdn_conv_par(const float* x, const float* hist, const float* w, float* out,
                                                               int nb, int channels, int kc, int qk_end, int d, float eps) {
    __shared__ float red[8];
    const int c = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    const bool live = c < channels;
    const int nh = kc - 1;
    float acc = 0.f;
    if (live) {
        for (int t = 0; t < kc; ++t) {
            const int i = b - nh + t;  // input index; negative: from the history (oldest first)
            const float v = i >= 0 ? x[(size_t)i * channels + c] : hist[c * nh + nh + i];
            acc += v * w[c * kc + t];
        }
    }
    float val = live ? acc / (1.f + __expf(-acc)) : 0.f;
    if ((int)(blockIdx.x * blockDim.x) < qk_end) {
        float ss = val * val;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        const int wph = d / 32, w0 = (warp / wph) * wph;
        float tot = 0.f;
        for (int k = 0; k < wph; ++k) tot += red[w0 + k];
        if (c < qk_end) val *= rsqrtf(tot + eps);
    }
    if (live) out[(size_t)b * channels + c] = val;
}

// The conv history after nb tokens: the last kc-1 inputs (with older history while nb < kc-1).
extern "C" __global__ void gdn_hist(const float* x, float* hist, int nb, int channels, int kc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int nh = kc - 1;
    float h[8];
    for (int t = 0; t < nh; ++t) {
        const int i = nb - nh + t;
        h[t] = i >= 0 ? x[(size_t)i * channels + c] : hist[c * nh + nh + i];
    }
    for (int t = 0; t < nh; ++t) hist[c * nh + t] = h[t];
}

// L2-normalise every token's q and k heads in place: rows of d, the first 2*nk*d values of each token (stride xs).
extern "C" __global__ void gdn_qknorm(float* x, int nb, int nk, int d, int xs, float eps) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= nb * 2 * nk) return;
    float* p = x + (size_t)(row / (2 * nk)) * xs + (size_t)(row % (2 * nk)) * d;
    float ss = 0.f;
    for (int i = lane; i < d; i += 32) ss += p[i] * p[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float sc = rsqrtf(ss + eps);
    for (int i = lane; i < d; i += 32) p[i] *= sc;
}

// The delta rule over nb tokens with q and k already normalised. One block per (value head, R state rows); P threads
// share a row, each holding W = D/P of its columns in registers, so a token needs only a P-lane sum (no warp-wide
// reductions on the critical path); the token's q and k sit in shared memory (double-buffered: one sync per token).
template <int D, int P, int R>
__device__ __forceinline__ void gdn_rec2_body(const float* x, const float* beta, const float* alpha, const float* dt, const float* a,
                                              float* s, float* y, int nb, int nk, int nv) {
    constexpr int W = D / P, PAD = W + 4, THREADS = R * P;
    __shared__ __align__(16) float qs[2][P * PAD];
    __shared__ __align__(16) float ks[2][P * PAD];
    const int h = blockIdx.x, tid = threadIdx.x, j = blockIdx.y * R + tid / P, part = tid % P;
    const int kh = h % nk, key_dim = nk * D, xs = 2 * key_dim + nv * D;
    float m[W];
    float* srow = s + ((size_t)h * D + j) * D + part * W;
#pragma unroll
    for (int i = 0; i < W; i += 4) {
        const float4 v4 = *(const float4*)(srow + i);
        m[i] = v4.x;
        m[i + 1] = v4.y;
        m[i + 2] = v4.z;
        m[i + 3] = v4.w;
    }
    const float dth = dt[h], ah = a[h], scale = rsqrtf((float)D);
    // 2*D q/k values per token and exactly one per thread (THREADS == 2*D for every instantiation)
    static_assert(THREADS == 2 * D, "one q/k value per thread");
    const int qk_i = tid < D ? tid : tid - D;
    const int qk_off = tid < D ? kh * D + qk_i : key_dim + kh * D + qk_i;
    float* qk_dst0 = (tid < D ? qs[0] : ks[0]) + (qk_i / W) * PAD + qk_i % W;
    float* qk_dst1 = (tid < D ? qs[1] : ks[1]) + (qk_i / W) * PAD + qk_i % W;
    auto load = [&](int b, float& qk, float& vv, float& bb, float& aa) {
        if (b < nb) {
            const float* xb = x + (size_t)b * xs;
            qk = xb[qk_off];
            vv = xb[2 * key_dim + h * D + j];
            bb = beta[b * nv + h];
            aa = alpha[b * nv + h];
        }
    };
    float v = 0.f, be = 0.f, al = 0.f, qk0 = 0.f;
    float qk1 = 0.f, v1 = 0.f, be1 = 0.f, al1 = 0.f;  // token b+1
    float qk2 = 0.f, v2 = 0.f, be2 = 0.f, al2 = 0.f;  // token b+2
    load(0, qk0, v, be, al);
    load(1, qk1, v1, be1, al1);
    *qk_dst0 = qk0;
    __syncthreads();
    for (int b = 0; b < nb; ++b) {
        const int buf = b & 1;
        load(b + 2, qk2, v2, be2, al2);
        const float bt = 1.f / (1.f + __expf(-be));
        const float xa = al + dth;
        const float sp = xa > 20.f ? xa : log1pf(__expf(xa));
        const float decay = __expf(sp * ah);
        // 16-byte reads: the shared-memory pipe, not the FMAs, limited the scalar version
        const float4* kk = (const float4*)(ks[buf] + part * PAD);
        const float4* qq = (const float4*)(qs[buf] + part * PAD);
        float d4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < W / 4; ++i) {
            const float4 k4 = kk[i];
            d4[0] += m[4 * i] * k4.x;
            d4[1] += m[4 * i + 1] * k4.y;
            d4[2] += m[4 * i + 2] * k4.z;
            d4[3] += m[4 * i + 3] * k4.w;
        }
        float dot = (d4[0] + d4[1]) + (d4[2] + d4[3]);
#pragma unroll
        for (int o = 1; o < P; o <<= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
        // S k with S already decayed
        dot *= decay;
        const float delta = (v - dot) * bt;
        float o4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < W / 4; ++i) {
            const float4 k4 = kk[i], q4 = qq[i];
            m[4 * i] = m[4 * i] * decay + delta * k4.x;
            m[4 * i + 1] = m[4 * i + 1] * decay + delta * k4.y;
            m[4 * i + 2] = m[4 * i + 2] * decay + delta * k4.z;
            m[4 * i + 3] = m[4 * i + 3] * decay + delta * k4.w;
            o4[0] += m[4 * i] * q4.x;
            o4[1] += m[4 * i + 1] * q4.y;
            o4[2] += m[4 * i + 2] * q4.z;
            o4[3] += m[4 * i + 3] * q4.w;
        }
        float out = (o4[0] + o4[1]) + (o4[2] + o4[3]);
#pragma unroll
        for (int o = 1; o < P; o <<= 1) out += __shfl_xor_sync(0xffffffff, out, o);
        if (part == 0) y[(size_t)b * nv * D + h * D + j] = out * scale;
        // token b+1's q/k into the other buffer (read by nobody since the last sync)
        *(buf ? qk_dst0 : qk_dst1) = qk1;
        v = v1;
        be = be1;
        al = al1;
        qk1 = qk2;
        v1 = v2;
        be1 = be2;
        al1 = al2;
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < W; i += 4) *(float4*)(srow + i) = make_float4(m[i], m[i + 1], m[i + 2], m[i + 3]);
}
#define GDN_REC2(D, P, R)                                                                                              \
    extern "C" __global__ void __launch_bounds__(R * P) gdn_rec2_##D(const float* x, const float* beta, const float* alpha, \
                                                                       const float* dt, const float* a, float* s, float* y, \
                                                                       int nb, int nk, int nv) {                         \
        gdn_rec2_body<D, P, R>(x, beta, alpha, dt, a, s, y, nb, nk, nv);                                                \
    }
GDN_REC2(64, 2, 64)
GDN_REC2(128, 2, 128)
GDN_REC2(256, 4, 128)

// Gated RMS norm per value head, in place: y = rms_norm(y) * w * silu(z); one warp per (token, head) row of d.
extern "C" __global__ void gdn_norm(float* y, const float* z, const float* w, int rows, int d, float eps) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    float* yr = y + (size_t)row * d;
    const float* zr = z + (size_t)row * d;
    float ss = 0.f;
    for (int i = lane; i < d; i += 32) ss += yr[i] * yr[i];
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    const float sc = rsqrtf(ss / d + eps);
    for (int i = lane; i < d; i += 32) {
        const float zz = zr[i];
        yr[i] = yr[i] * sc * w[i] * (zz / (1.f + __expf(-zz)));
    }
}

// Gated query (Qwen 3.5): the Q product holds per head [query hd | gate hd]; split into q and gate.
extern "C" __global__ void split_gate(const float* qg, float* q, float* gate, int rows, int hd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * hd) return;
    const int r = i / hd, d = i - r * hd;
    q[i] = qg[(size_t)r * 2 * hd + d];
    gate[i] = qg[(size_t)r * 2 * hd + hd + d];
}

// x *= sigmoid(g)
extern "C" __global__ void mul_sigmoid(float* x, const float* g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] /= 1.f + __expf(-g[i]);
}
