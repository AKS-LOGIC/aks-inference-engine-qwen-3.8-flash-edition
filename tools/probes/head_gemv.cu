// Head GEMV variant probe: why is the 0.656 GB lm_head read only reaching
// ~690 GB/s in lm_head_sample_fp8 when the frozen peak is 1792 GB/s?
//
// End-to-end evidence so far (indirect, from tok/s):
//   v1  1 byte/lane, 80 iters, 1 accumulator chain   ~690 GB/s  (incumbent)
//   v2  8 bytes/lane, 10 iters, 1 chain-of-8         ~365 GB/s  (rejected port)
// The hypothesis is that memory-level parallelism per lane, not instruction
// count, decides it, and that short independent accumulator chains are the
// lever. This measures the real shape in isolation so the answer does not cost
// an engine rebuild.
//
// Shape: VOCAB=248320 rows x K=2560, fp8 E4M3 payload + UE8M0 scale per 32.
// Layout exactly as the kernel: warp-per-row, 8 warps per 256-thread CTA,
// grid = VOCAB/8 = 31040.
//
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/head_gemv head_gemv.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

static const int VOCAB = 248320;
static const int K     = 2560;
static const double BYTES = (double)VOCAB * (K + K / 32);

__device__ __forceinline__ float e4m3(unsigned char b) {
    unsigned e = (b >> 3) & 0xF;
    float m = (float)(b & 7);
    float v = (e == 0) ? (m / 8.0f) * 0x1p-6f : (1.0f + m / 8.0f) * __uint_as_float((e + 120u) << 23);
    return (b & 0x80) ? -v : v;
}

// v1: incumbent. One byte per lane per iteration, 80 iterations, one chain.
__global__ void k_v1(const unsigned char* __restrict__ w, const unsigned char* __restrict__ sc,
                     const float* __restrict__ x, float* out) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= VOCAB) return;
    const unsigned char* wrow = w + (size_t)row * K;
    const unsigned char* srow = sc + (size_t)row * (K / 32);
    float sum = 0.f;
    for (int i = lane; i < K; i += 32) {
        float s = __uint_as_float((unsigned)srow[i >> 5] << 23);
        sum += e4m3(wrow[i]) * s * x[i];
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0 && sum == 12345.678f) out[row] = sum;
}

// v2: rejected port. Eight bytes per lane, 10 iterations, one 8-term chain.
__global__ void k_v2(const unsigned char* __restrict__ w, const unsigned char* __restrict__ sc,
                     const float* __restrict__ x, float* out) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= VOCAB) return;
    const unsigned char* wrow = w + (size_t)row * K;
    const unsigned char* srow = sc + (size_t)row * (K / 32);
    float sum = 0.f;
    for (int i = lane * 8; i < K; i += 256) {
        unsigned long long q = *(const unsigned long long*)(wrow + i);
        float s = __uint_as_float((unsigned)srow[i >> 5] << 23);
        sum += s * (e4m3((unsigned char)(q      )) * x[i    ] +
                    e4m3((unsigned char)(q >>  8)) * x[i + 1] +
                    e4m3((unsigned char)(q >> 16)) * x[i + 2] +
                    e4m3((unsigned char)(q >> 24)) * x[i + 3] +
                    e4m3((unsigned char)(q >> 32)) * x[i + 4] +
                    e4m3((unsigned char)(q >> 40)) * x[i + 5] +
                    e4m3((unsigned char)(q >> 48)) * x[i + 6] +
                    e4m3((unsigned char)(q >> 56)) * x[i + 7]);
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0 && sum == 12345.678f) out[row] = sum;
}

// v3: four bytes per lane, 20 iterations, FOUR independent chains.
__global__ void k_v3(const unsigned char* __restrict__ w, const unsigned char* __restrict__ sc,
                     const float* __restrict__ x, float* out) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= VOCAB) return;
    const unsigned char* wrow = w + (size_t)row * K;
    const unsigned char* srow = sc + (size_t)row * (K / 32);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = lane * 4; i < K; i += 128) {
        unsigned q = *(const unsigned*)(wrow + i);
        float s = __uint_as_float((unsigned)srow[i >> 5] << 23);
        a0 += e4m3((unsigned char)(q      )) * x[i    ] * s;
        a1 += e4m3((unsigned char)(q >>  8)) * x[i + 1] * s;
        a2 += e4m3((unsigned char)(q >> 16)) * x[i + 2] * s;
        a3 += e4m3((unsigned char)(q >> 24)) * x[i + 3] * s;
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0 && sum == 12345.678f) out[row] = sum;
}

// v4: eight bytes per lane, 10 iterations, but EIGHT independent chains
// (v2 with the dependency chain broken). Separates "bytes per lane" from
// "chain length" so we can tell which one killed v2.
__global__ void k_v4(const unsigned char* __restrict__ w, const unsigned char* __restrict__ sc,
                     const float* __restrict__ x, float* out) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= VOCAB) return;
    const unsigned char* wrow = w + (size_t)row * K;
    const unsigned char* srow = sc + (size_t)row * (K / 32);
    float a[8] = {0,0,0,0,0,0,0,0};
    for (int i = lane * 8; i < K; i += 256) {
        unsigned long long q = *(const unsigned long long*)(wrow + i);
        float s = __uint_as_float((unsigned)srow[i >> 5] << 23);
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            a[j] += e4m3((unsigned char)(q >> (8 * j))) * x[i + j] * s;
    }
    float sum = ((a[0]+a[1])+(a[2]+a[3])) + ((a[4]+a[5])+(a[6]+a[7]));
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0 && sum == 12345.678f) out[row] = sum;
}

// v5: v3 but two rows per warp is not possible without changing the reduction,
// so instead: four bytes per lane with the scale hoisted out of the multiply
// chain order that the compiler may serialise (scaled x). Included as a control
// for whether folding the scale into x helps.
__global__ void k_v5(const unsigned char* __restrict__ w, const unsigned char* __restrict__ sc,
                     const float* __restrict__ x, float* out) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int row = blockIdx.x * 8 + warp;
    if (row >= VOCAB) return;
    const unsigned char* wrow = w + (size_t)row * K;
    const unsigned char* srow = sc + (size_t)row * (K / 32);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = lane * 4; i < K; i += 128) {
        unsigned q = *(const unsigned*)(wrow + i);
        float s = __uint_as_float((unsigned)srow[i >> 5] << 23);
        a0 += e4m3((unsigned char)(q      )) * (x[i    ] * s);
        a1 += e4m3((unsigned char)(q >>  8)) * (x[i + 1] * s);
        a2 += e4m3((unsigned char)(q >> 16)) * (x[i + 2] * s);
        a3 += e4m3((unsigned char)(q >> 24)) * (x[i + 3] * s);
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0 && sum == 12345.678f) out[row] = sum;
}

typedef void (*KFn)(const unsigned char*, const unsigned char*, const float*, float*);

static void bench(const char* name, KFn fn, const unsigned char* w, const unsigned char* sc,
                  const float* x, float* out, float* dout, int iters) {
    // warmup
    fn<<<VOCAB / 8, 256>>>(w, sc, x, dout);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) fn<<<VOCAB / 8, 256>>>(w, sc, x, dout);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, a, b));
    double per = ms / iters;
    printf("%-6s %8.3f ms/pass  %7.1f GB/s  (%.1f%% of 1792)\n",
           name, per, BYTES / (per / 1000.0) / 1e9, BYTES / (per / 1000.0) / 1e9 / 1792.0 * 100.0);
    (void)out;
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 20;
    std::vector<unsigned char> hw((size_t)VOCAB * K), hs((size_t)VOCAB * (K / 32));
    std::vector<float> hx(K);
    // Deterministic non-trivial data so nothing is folded away.
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = (unsigned char)((i * 151 + 7) & 0x7F);  // finite E4M3
    for (size_t i = 0; i < hs.size(); ++i)  hs[i] = (unsigned char)(126 + (i % 4));        // 2^-1..2^2
    for (int i = 0; i < K; ++i) hx[i] = (float)((i % 17) - 8) * 0.125f;

    unsigned char *dw, *dsc; float *dx, *dout;
    CK(cudaMalloc(&dw, hw.size())); CK(cudaMalloc(&dsc, hs.size()));
    CK(cudaMalloc(&dx, K * sizeof(float))); CK(cudaMalloc(&dout, VOCAB * sizeof(float)));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsc, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));

    printf("head GEMV probe: %d rows x %d k, fp8+UE8M0/32, %.1f MB/pass, %d iters\n",
           VOCAB, K, BYTES / 1e6, iters);
    bench("v1", k_v1, dw, dsc, dx, nullptr, dout, iters);
    bench("v2", k_v2, dw, dsc, dx, nullptr, dout, iters);
    bench("v3", k_v3, dw, dsc, dx, nullptr, dout, iters);
    bench("v4", k_v4, dw, dsc, dx, nullptr, dout, iters);
    bench("v5", k_v5, dw, dsc, dx, nullptr, dout, iters);
    bench("v1", k_v1, dw, dsc, dx, nullptr, dout, iters);   // repeat: clock drift check
    return 0;
}
