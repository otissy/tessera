// Tessera tensor-core kernels (WMMA, compute 7.0+): prompt processing. A weight matrix is unpacked to f16 once per
// batch, the tokens are converted to f16, and the tensor cores multiply them (f32 accumulation). Compiled to a
// second PTX (compute_70); GPUs older than Volta keep the plain kernels.
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

typedef unsigned char u8;

__device__ __forceinline__ float h2f(const u8* b, int o) {
    unsigned short u = (unsigned short)b[o] | ((unsigned short)b[o + 1] << 8);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ void scale_min_k4(int j, const u8* q, int& d, int& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---- unpack one row block of W to f16: out[row * cols + e] ----
// one thread per output value; formats as in matvec.cu
__device__ float v_q8_0(const u8* r, int e) { const u8* b = r + (e >> 5) * 34; return h2f(b, 0) * (float)(signed char)b[2 + (e & 31)]; }
__device__ float v_q4_0(const u8* r, int e) {
    const u8* b = r + (e >> 5) * 18; int j = e & 31;
    int q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
    return h2f(b, 0) * (q - 8); }
__device__ float v_q4_k(const u8* r, int e) {
    const u8* b = r + (e >> 8) * 144; int i = e & 255, g = i >> 6, l = i & 63, sc, mn;
    scale_min_k4(2 * g + (l >= 32), b + 4, sc, mn);
    int q = l < 32 ? (b[16 + 32 * g + l] & 15) : (b[16 + 32 * g + l - 32] >> 4);
    return h2f(b, 0) * sc * q - h2f(b, 2) * mn; }
__device__ float v_q5_k(const u8* r, int e) {
    const u8* b = r + (e >> 8) * 176; int i = e & 255, g = i >> 6, l = i & 63, ll = l & 31, sc, mn;
    scale_min_k4(2 * g + (l >= 32), b + 4, sc, mn);
    int q = l < 32 ? (b[48 + 32 * g + ll] & 15) : (b[48 + 32 * g + ll] >> 4);
    int bit = l < 32 ? (1 << (2 * g)) : (2 << (2 * g));
    if (b[16 + ll] & bit) q += 16;
    return h2f(b, 0) * sc * q - h2f(b, 2) * mn; }
__device__ float v_q6_k(const u8* r, int e) {
    const u8* b = r + (e >> 8) * 210; int i = e & 255, n = i >> 7, rr = i & 127, g = rr >> 5, l = rr & 31;
    const u8* ql = b + 64 * n; const u8* qh = b + 128 + 32 * n;
    int lo = (g & 1) ? ql[l + 32] : ql[l];
    lo = (g & 2) ? (lo >> 4) : (lo & 15);
    int q = (lo | (((qh[l] >> (2 * g)) & 3) << 4)) - 32;
    return h2f(b, 208) * (float)(signed char)b[192 + 8 * n + (l >> 4) + 2 * g] * q; }
__device__ float v_f16(const u8* r, int e) { return h2f(r, 2 * e); }
__device__ float v_f32(const u8* r, int e) { return __int_as_float(*(const int*)(r + 4 * e)); }

#define DEQ(name, row_bytes_expr, fn) \
    extern "C" __global__ void deq_##name(const u8* w, __half* out, int rows, int cols) { \
        int e = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y; \
        if (e >= cols || row >= rows) return; \
        const u8* r = w + (size_t)row * (row_bytes_expr); \
        out[(size_t)row * cols + e] = __float2half(fn(r, e)); }

DEQ(q8_0, (cols / 32) * 34, v_q8_0)
DEQ(q4_0, (cols / 32) * 18, v_q4_0)
DEQ(q4_k, (cols / 256) * 144, v_q4_k)
DEQ(q5_k, (cols / 256) * 176, v_q5_k)
DEQ(q6_k, (cols / 256) * 210, v_q6_k)
DEQ(f16, cols * 2, v_f16)
DEQ(f32, cols * 4, v_f32)

// tokens to f16, rows padded to a multiple of 16 with zeros: out[b * cols + k]
extern "C" __global__ void to_f16(const float* x, __half* out, int n, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = __float2half(i < n ? x[i] : 0.f);
}

// C[r][b] = sum_k W[r][k] * X[b][k]; each warp a 32x32 tile (2x2 fragments of 16x16), 4 warps per block (64x64).
// y[b * rows + r]; rows and nbp (padded tokens) multiples of 16, cols a multiple of 16.
extern "C" __global__ void gemm_f16(const __half* w, const __half* x, float* y, int rows, int cols, int nbp, int nb) {
    int warp = threadIdx.x >> 5;
    int r0 = blockIdx.x * 64 + (warp & 1) * 32;
    int b0 = blockIdx.y * 64 + (warp >> 1) * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.f);
    for (int k = 0; k < cols; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = r0 + 16 * i;
            if (r < rows) wmma::load_matrix_sync(a[i], w + (size_t)r * cols + k, cols);
            else wmma::fill_fragment(a[i], __float2half(0.f));
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int bb = b0 + 16 * j;
            if (bb < nbp) wmma::load_matrix_sync(b[j], x + (size_t)bb * cols + k, cols);
            else wmma::fill_fragment(b[j], __float2half(0.f));
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
    }
    // store through shared memory so only the real tokens (< nb) are written
    __shared__ float tile[4][16 * 16];
    float* t = tile[warp];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = r0 + 16 * i, bb = b0 + 16 * j;
            if (r >= rows || bb >= nbp) continue;
            wmma::store_matrix_sync(t, c[i][j], 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = threadIdx.x & 31; e < 256; e += 32) {
                int ri = e & 15, bj = e >> 4;
                if (bb + bj < nb) y[(size_t)(bb + bj) * rows + r + ri] = t[e];
            }
            __syncwarp();
        }
}

// Tiled version: a block (8 warps) makes a 128 x 64 tile of C; 32-wide slices of W and X go through shared memory
// (16-byte loads, double-buffered: the next slice is read from GPU memory while the tensor cores work on this one),
// and each warp multiplies a 32 x 32 part from shared memory. rows % 16 == 0, cols % 32 == 0.
#define GT_M 128
#define GT_N 64
#define GT_K 32
#define GT_LD (GT_K + 8)
extern "C" __global__ void __launch_bounds__(256) gemm_f16_t(const __half* w, const __half* x, float* y, int rows, int cols,
                                                             int nbp, int nb) {
    __shared__ __align__(32) __half as[2][GT_M * GT_LD];
    __shared__ __align__(32) __half bs[2][GT_N * GT_LD];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int m0 = blockIdx.x * GT_M, n0 = blockIdx.y * GT_N;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    // this thread's 16-byte pieces: A has 128 rows x 4 pieces (2 per thread), B 64 rows x 4 (1 per thread)
    uint4 ra[2], rb;
    auto fetch = [&](int k) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int p = tid + t * 256, r = p >> 2, c = (p & 3) * 8;
            ra[t] = (m0 + r < rows) ? *(const uint4*)(w + (size_t)(m0 + r) * cols + k + c) : make_uint4(0, 0, 0, 0);
        }
        const int r = tid >> 2, c = (tid & 3) * 8;
        rb = (n0 + r < nbp) ? *(const uint4*)(x + (size_t)(n0 + r) * cols + k + c) : make_uint4(0, 0, 0, 0);
    };
    auto stash = [&](int buf) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int p = tid + t * 256, r = p >> 2, c = (p & 3) * 8;
            *(uint4*)(&as[buf][r * GT_LD + c]) = ra[t];
        }
        const int r = tid >> 2, c = (tid & 3) * 8;
        *(uint4*)(&bs[buf][r * GT_LD + c]) = rb;
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    fetch(0);
    stash(0);
    __syncthreads();
    int buf = 0;
    for (int k = 0; k < cols; k += GT_K) {
        const bool more = k + GT_K < cols;
        if (more) fetch(k + GT_K);
#pragma unroll
        for (int kk = 0; kk < GT_K; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &as[buf][(wm + 16 * i) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &bs[buf][(wn + 16 * j) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        if (more) {
            stash(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    // out through shared memory (the A buffers), keeping only real tokens (< nb) and rows
    __syncthreads();
    float* t = (float*)&as[0][0] + warp * 256;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = m0 + wm + 16 * i, bb = n0 + wn + 16 * j;
            if (r >= rows || bb >= nb) continue;
            wmma::store_matrix_sync(t, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = tid & 31; e < 256; e += 32) {
                const int ri = e & 15, bj = e >> 4;
                if (bb + bj < nb) y[(size_t)(bb + bj) * rows + r + ri] = t[e];
            }
            __syncwarp();
        }
}

// ---- flash attention on tensor cores (prompts, f16 key/value cache) ----
// One block (4 warps) per (KV head, 64 rows); a row is a (token, query head) pair as in flash_attn. Two passes over
// the keys in tiles of 32: the first finds each row's max and sum, the second turns scores into probabilities
// right away and multiplies them with the values, so the tensor-core accumulators never need rescaling.
// q: f32 (scaled here); kc, vc: f16 with rows of kv_dim; out: f32. HD = 64 or 128.
template <int HD, int W, int BK>
__device__ __forceinline__ void flash_tc_body(const float* q, const __half* kc, const __half* vc, float* out, int nb, int n_head,
                                              int group, int hd, int kv_dim, int pos0, int window, float scale) {
    constexpr int LQ = HD + 8, LS = BK, LP = BK + 8, ROWS = 16 * W, NT = 32 * W, HC = BK / 2;
    __shared__ __align__(32) __half qs[ROWS * LQ];
    __shared__ __align__(32) __half ks[BK * LQ];
    __shared__ __align__(32) __half vs[BK * LQ];
    __shared__ __align__(32) float ss[W * 16 * LS];
    __shared__ __align__(32) __half ps[W * 16 * LP];
    const int n_kv = n_head / group, kh = blockIdx.x % n_kv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int r0 = blockIdx.y * ROWS, nr = min(ROWS, nb * group - r0);
    if (nr <= 0) return;
    for (int e = tid; e < ROWS * HD; e += NT) {
        const int i = e / HD, d = e - i * HD;
        float v = 0.f;
        if (i < nr && d < hd) {
            const int r = r0 + i, b = r / group, h = kh * group + r % group;
            v = q[((size_t)b * n_head + h) * hd + d] * scale;
        }
        qs[i * LQ + d] = __float2half(v);
    }
    // this lane's row (lane / 2) and half of the 32 scores (lane % 2)
    const int row = lane >> 1, c0 = (lane & 1) * HC;
    const int ri = warp * 16 + row;
    const bool live = ri < nr;
    const int pos = pos0 + (r0 + min(ri, nr - 1)) / group;
    const int lo = window > 0 ? pos + 1 - window : 0;
    const int b_first = r0 / group, b_last = (r0 + nr - 1) / group;
    const int k0 = window > 0 ? max(0, pos0 + b_first + 1 - window) : 0, k1 = pos0 + b_last + 1;
    float* sw = ss + warp * 16 * LS;
    __half* pw = ps + warp * 16 * LP;
    auto load_tile = [&](const __half* src, __half* dst, int t0, int nk) {
        for (int e = tid; e < BK * (HD / 8); e += NT) {
            const int k = e / (HD / 8), c = (e % (HD / 8)) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (k < nk && c < hd) v = *(const uint4*)(src + (size_t)(t0 + k) * kv_dim + (size_t)kh * hd + c);
            *(uint4*)(dst + k * LQ + c) = v;
        }
    };
    auto scores = [&]() {
#pragma unroll
        for (int j = 0; j < BK / 16; ++j) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bm;
                wmma::load_matrix_sync(a, qs + (warp * 16) * LQ + kk, LQ);
                wmma::load_matrix_sync(bm, ks + (16 * j) * LQ + kk, LQ);
                wmma::mma_sync(acc, a, bm, acc);
            }
            wmma::store_matrix_sync(sw + 16 * j, acc, LS, wmma::mem_row_major);
        }
        __syncwarp();
    };
    // pass 1: max and sum per row
    float m = -1e30f, l = 0.f;
    __syncthreads();
    for (int t0 = k0; t0 < k1; t0 += BK) {
        const int nk = min(BK, k1 - t0);
        load_tile(kc, ks, t0, nk);
        __syncthreads();
        scores();
        float mx = -1e30f;
        for (int c = 0; c < HC; ++c) {
            const int t = t0 + c0 + c;
            if (live && c0 + c < nk && t <= pos && t >= lo) mx = fmaxf(mx, sw[row * LS + c0 + c]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        // every lane takes part in the shuffles (rows differ in whether they see any key of this tile)
        const float mn = fmaxf(m, mx);
        float s = 0.f;
        if (mx > -1e29f) {
            for (int c = 0; c < HC; ++c) {
                const int t = t0 + c0 + c;
                if (live && c0 + c < nk && t <= pos && t >= lo) s += __expf(sw[row * LS + c0 + c] - mn);
            }
        }
        s += __shfl_xor_sync(0xffffffff, s, 1);
        if (mx > -1e29f) {
            l = l * __expf(m - mn) + s;
            m = mn;
        }
        __syncthreads();
    }
    const float il = l > 0.f ? 1.f / l : 0.f;
    // pass 2: probabilities times values on the tensor cores
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[HD / 16];
#pragma unroll
    for (int j = 0; j < HD / 16; ++j) wmma::fill_fragment(o[j], 0.f);
    for (int t0 = k0; t0 < k1; t0 += BK) {
        const int nk = min(BK, k1 - t0);
        load_tile(kc, ks, t0, nk);
        load_tile(vc, vs, t0, nk);
        __syncthreads();
        scores();
        for (int c = 0; c < HC; ++c) {
            const int t = t0 + c0 + c;
            const bool ok = live && c0 + c < nk && t <= pos && t >= lo;
            pw[row * LP + c0 + c] = __float2half(ok ? __expf(sw[row * LS + c0 + c] - m) * il : 0.f);
        }
        __syncwarp();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, pw + kk, LP);
#pragma unroll
            for (int j = 0; j < HD / 16; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bm;
                wmma::load_matrix_sync(bm, vs + kk * LQ + 16 * j, LQ);
                wmma::mma_sync(o[j], a, bm, o[j]);
            }
        }
        __syncthreads();
    }
    // out: one 16 x 16 piece at a time through this warp's score scratch
#pragma unroll
    for (int j = 0; j < HD / 16; ++j) {
        wmma::store_matrix_sync(sw, o[j], LS, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int rr = e >> 4, cc = e & 15, i = warp * 16 + rr, d = 16 * j + cc;
            if (i < nr && d < hd) {
                const int r = r0 + i, b = r / group, h = kh * group + r % group;
                out[((size_t)b * n_head + h) * hd + d] = sw[rr * LS + cc];
            }
        }
        __syncwarp();
    }
}

#define FLASH_TC(HD, W, BK)                                                                                             \
    extern "C" __global__ void __launch_bounds__(32 * W) flash_tc_##HD(const float* q, const __half* kc, const __half* vc,\
                                                                       float* out, int nb, int n_head, int group, int hd,\
                                                                       int kv_dim, int pos0, const int* pp, int window, \
                                                                       float scale) {                                   \
        flash_tc_body<HD, W, BK>(q, kc, vc, out, nb, n_head, group, hd, kv_dim, pp ? *pp : pos0, window, scale);        \
    }
FLASH_TC(64, 4, 32)
FLASH_TC(128, 4, 32)
FLASH_TC(256, 2, 16)

// ---- prompts straight from the quantised weights ----
// The tiled GEMM above, but each thread unpacks its 16 weights of the next 32-wide slice from the GGUF blocks into
// shared memory itself, and the tokens are converted to f16 on the way in: no unpack pass, no f16 copy of W.
// deq16(row, e0, out): weights e0..e0+15 of a row (e0 % 16 == 0).
struct GQ8_0 {
    static constexpr int QK = 32, TS = 34;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
        const u8* b = r + (e0 >> 5) * 34;
        const float d = h2f(b, 0);
        const signed char* q = (const signed char*)b + 2 + (e0 & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __float2half(d * q[j]);
    }
};
struct GQ4_0 {
    static constexpr int QK = 32, TS = 18;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
        const u8* b = r + (e0 >> 5) * 18;
        const float d = h2f(b, 0);
        const bool hi = (e0 & 31) >= 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __float2half(d * ((hi ? (b[2 + j] >> 4) : (b[2 + j] & 15)) - 8));
    }
};
struct GQ4_K {
    static constexpr int QK = 256, TS = 144;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
        const u8* b = r + (e0 >> 8) * 144;
        const int i = e0 & 255, g = i >> 6, l0 = i & 63;
        int sc, mn;
        scale_min_k4(2 * g + (l0 >= 32), b + 4, sc, mn);
        const float d = h2f(b, 0) * sc, m = h2f(b, 2) * mn;
        const u8* q = b + 16 + 32 * g + (l0 & 31);
        const bool hi = l0 >= 32;
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __float2half(d * (hi ? (q[j] >> 4) : (q[j] & 15)) - m);
    }
};
struct GQ5_K {
    static constexpr int QK = 256, TS = 176;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
        const u8* b = r + (e0 >> 8) * 176;
        const int i = e0 & 255, g = i >> 6, l0 = i & 63, ll0 = l0 & 31;
        int sc, mn;
        scale_min_k4(2 * g + (l0 >= 32), b + 4, sc, mn);
        const float d = h2f(b, 0) * sc, m = h2f(b, 2) * mn;
        const bool hi = l0 >= 32;
        const int bit = hi ? (2 << (2 * g)) : (1 << (2 * g));
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u8 v = b[48 + 32 * g + ll0 + j];
            const int q = (hi ? (v >> 4) : (v & 15)) + ((b[16 + ll0 + j] & bit) ? 16 : 0);
            o[j] = __float2half(d * q - m);
        }
    }
};
struct GQ6_K {
    static constexpr int QK = 256, TS = 210;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
        const u8* b = r + (e0 >> 8) * 210;
        const int i = e0 & 255, n = i >> 7, rr = i & 127, g = rr >> 5, l0 = rr & 31;
        const u8* ql = b + 64 * n + ((g & 1) ? 32 : 0) + l0;
        const u8* qh = b + 128 + 32 * n + l0;
        const float d = h2f(b, 208) * (float)(signed char)b[192 + 8 * n + (l0 >> 4) + 2 * g];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int lo = (g & 2) ? (ql[j] >> 4) : (ql[j] & 15);
            o[j] = __float2half(d * ((lo | (((qh[j] >> (2 * g)) & 3) << 4)) - 32));
        }
    }
};
struct GF16 {
    static constexpr int QK = 1, TS = 2;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = ((const __half*)r)[e0 + j];
    }
};
struct GF32 {
    static constexpr int QK = 1, TS = 4;
    static __device__ __forceinline__ void deq16(const u8* r, int e0, __half* o) {
#pragma unroll
        for (int j = 0; j < 16; ++j) o[j] = __float2half(((const float*)r)[e0 + j]);
    }
};

template <class T>
__device__ __forceinline__ void gemm_q_body(const u8* w, const float* x, float* y, int rows, int cols, int nb) {
    __shared__ __align__(32) __half as[2][GT_M * GT_LD];
    __shared__ __align__(32) __half bs[2][GT_N * GT_LD];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int m0 = blockIdx.x * GT_M, n0 = blockIdx.y * GT_N;
    const int wm = (warp & 3) * 32, wn = (warp >> 2) * 32;
    const size_t row_bytes = (size_t)(cols / T::QK) * T::TS;
    // A: row tid / 2, 16 weights at (tid % 2) * 16; B: token tid / 4, 8 values at (tid % 4) * 8
    const int ar = tid >> 1, ac = (tid & 1) * 16, br = tid >> 2, bc = (tid & 3) * 8;
    __align__(16) __half wa[16];
    __align__(16) __half xb[8];
    auto fetch = [&](int k) {
        if (m0 + ar < rows) {
            T::deq16(w + (size_t)(m0 + ar) * row_bytes, k + ac, wa);
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) wa[j] = __float2half(0.f);
        }
        if (n0 + br < nb) {
            const float4* p = (const float4*)(x + (size_t)(n0 + br) * cols + k + bc);
            const float4 u = p[0], v = p[1];
            xb[0] = __float2half(u.x);
            xb[1] = __float2half(u.y);
            xb[2] = __float2half(u.z);
            xb[3] = __float2half(u.w);
            xb[4] = __float2half(v.x);
            xb[5] = __float2half(v.y);
            xb[6] = __float2half(v.z);
            xb[7] = __float2half(v.w);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) xb[j] = __float2half(0.f);
        }
    };
    auto stash = [&](int buf) {
        *(uint4*)(&as[buf][ar * GT_LD + ac]) = *(const uint4*)wa;
        *(uint4*)(&as[buf][ar * GT_LD + ac + 8]) = *(const uint4*)(wa + 8);
        *(uint4*)(&bs[buf][br * GT_LD + bc]) = *(const uint4*)xb;
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    fetch(0);
    stash(0);
    __syncthreads();
    int buf = 0;
    for (int k = 0; k < cols; k += GT_K) {
        const bool more = k + GT_K < cols;
        if (more) fetch(k + GT_K);
#pragma unroll
        for (int kk = 0; kk < GT_K; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &as[buf][(wm + 16 * i) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(bf[j], &bs[buf][(wn + 16 * j) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], bf[j], acc[i][j]);
        }
        if (more) {
            stash(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    __syncthreads();
    float* t = (float*)&as[0][0] + warp * 256;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = m0 + wm + 16 * i, bb = n0 + wn + 16 * j;
            if (r >= rows || bb >= nb) continue;
            wmma::store_matrix_sync(t, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = tid & 31; e < 256; e += 32) {
                const int ri = e & 15, bj = e >> 4;
                if (bb + bj < nb && r + ri < rows) y[(size_t)(bb + bj) * rows + r + ri] = t[e];
            }
            __syncwarp();
        }
}

#define GEMM_Q(name, T)                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256) gemm_q_##name(const u8* w, const float* x, float* y, int rows,    \
                                                                   int cols, int nb) {                                 \
        gemm_q_body<T>(w, x, y, rows, cols, nb);                                                                        \
    }
GEMM_Q(q8_0, GQ8_0)
GEMM_Q(q4_0, GQ4_0)
GEMM_Q(q4_k, GQ4_K)
GEMM_Q(q5_k, GQ5_K)
GEMM_Q(q6_k, GQ6_K)
GEMM_Q(f16, GF16)
GEMM_Q(f32, GF32)

// Unpack W to f16 with 16 values per thread (one scale decode, two 16-byte stores): out[row * cols + e].
template <class T>
__device__ __forceinline__ void deq16_body(const u8* w, __half* out, int rows, int cols) {
    const int e0 = (blockIdx.x * blockDim.x + threadIdx.x) * 16, row = blockIdx.y;
    if (e0 >= cols || row >= rows) return;
    __align__(16) __half v[16];
    T::deq16(w + (size_t)row * ((size_t)(cols / T::QK) * T::TS), e0, v);
    uint4* o = (uint4*)(out + (size_t)row * cols + e0);
    o[0] = *(const uint4*)v;
    o[1] = *(const uint4*)(v + 8);
}
#define DEQ16(name, T)                                                                                                   \
    extern "C" __global__ void deq16_##name(const u8* w, __half* out, int rows, int cols) { deq16_body<T>(w, out, rows, cols); }
DEQ16(q8_0, GQ8_0)
DEQ16(q4_0, GQ4_0)
DEQ16(q4_k, GQ4_K)
DEQ16(q5_k, GQ5_K)
DEQ16(q6_k, GQ6_K)

// Bigger tiles for long prompts: a block (8 warps: 2 along W's rows x 4 along the tokens) makes a 128 x 128 tile
// of C, each warp a 64 x 32 part (4 x 2 fragments), so every value loaded into shared memory feeds twice the
// tensor-core work of gemm_f16_t. Same layout and rules: rows % 16 == 0, cols % 32 == 0, x padded to nbp tokens.
#define G2_M 128
#define G2_N 128
extern "C" __global__ void __launch_bounds__(256) gemm_f16_t2(const __half* w, const __half* x, float* y, int rows, int cols,
                                                              int nbp, int nb) {
    __shared__ __align__(32) __half as[2][G2_M * GT_LD];
    __shared__ __align__(32) __half bs[2][G2_N * GT_LD];
    const int tid = threadIdx.x, warp = tid >> 5;
    const int m0 = blockIdx.x * G2_M, n0 = blockIdx.y * G2_N;
    const int wm = (warp & 1) * 64, wn = (warp >> 1) * 32;
    uint4 ra[2], rb[2];
    auto fetch = [&](int k) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int p = tid + t * 256, r = p >> 2, c = (p & 3) * 8;
            ra[t] = (m0 + r < rows) ? *(const uint4*)(w + (size_t)(m0 + r) * cols + k + c) : make_uint4(0, 0, 0, 0);
            rb[t] = (n0 + r < nbp) ? *(const uint4*)(x + (size_t)(n0 + r) * cols + k + c) : make_uint4(0, 0, 0, 0);
        }
    };
    auto stash = [&](int buf) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int p = tid + t * 256, r = p >> 2, c = (p & 3) * 8;
            *(uint4*)(&as[buf][r * GT_LD + c]) = ra[t];
            *(uint4*)(&bs[buf][r * GT_LD + c]) = rb[t];
        }
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    fetch(0);
    stash(0);
    __syncthreads();
    int buf = 0;
    for (int k = 0; k < cols; k += GT_K) {
        const bool more = k + GT_K < cols;
        if (more) fetch(k + GT_K);
#pragma unroll
        for (int kk = 0; kk < GT_K; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &bs[buf][(wn + 16 * j) * GT_LD + kk], GT_LD);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::load_matrix_sync(a, &as[buf][(wm + 16 * i) * GT_LD + kk], GT_LD);
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
            }
        }
        if (more) {
            stash(buf ^ 1);
            __syncthreads();
            buf ^= 1;
        }
    }
    __syncthreads();
    float* t = (float*)&as[0][0] + warp * 256;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = m0 + wm + 16 * i, bb = n0 + wn + 16 * j;
            if (r >= rows || bb >= nb) continue;
            wmma::store_matrix_sync(t, acc[i][j], 16, wmma::mem_col_major);
            __syncwarp();
            for (int e = tid & 31; e < 256; e += 32) {
                const int ri = e & 15, bj = e >> 4;
                if (bb + bj < nb) y[(size_t)(bb + bj) * rows + r + ri] = t[e];
            }
            __syncwarp();
        }
}
