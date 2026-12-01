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
