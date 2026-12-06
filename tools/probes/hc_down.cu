// HC down-GEMV probe. The hyper-connection down projection is [320, 10240] fp8
// with a UE8M0 scale per 32, i.e. 3.379 MB read per call, and it is called twice
// per layer (attn and FFN) for 96 calls/token = 0.324 GB/token.
//
// Reported 8.00 us for 3.379 MB = 422 GB/s, against 2.75 us / 1244 GB/s for the
// up projection at the same byte count. That 3x gap is the largest single
// efficiency defect in the decode step, but the 8.00 us figure predates the
// current binary, so this re-measures it and sweeps the two knobs that could
// explain it: split-K (work per CTA vs CTA count) and rows per CTA.
//
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/hc_down hc_down.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

static const int M = 320;      // output rows
static const int K = 10240;    // contraction
static const double BYTES = (double)M * (K + K / 32);

__device__ __forceinline__ float e4m3(unsigned char b) {
    unsigned e = (b >> 3) & 0xF;
    float m = (float)(b & 7);
    float v = (e == 0) ? (m / 8.0f) * 0x1p-6f : (1.0f + m / 8.0f) * __uint_as_float((e + 120u) << 23);
    return (b & 0x80) ? -v : v;
}

// Same shape as gemv_mxfp8_ksplit_silu: blockDim (32, ROWS), grid (M/ROWS, ks).
// Partial sums go to global and are reduced by a second kernel, so this measures
// the GEMV alone (the arrival-counter tail is a separate question).
template <int ROWS, int BYTES_PER_LANE>
__global__ void k_down(const unsigned char* __restrict__ w, const unsigned char* __restrict__ sc,
                       const float* __restrict__ x, float* __restrict__ part, int ks) {
    int lane = threadIdx.x, wy = threadIdx.y;
    int row = blockIdx.x * ROWS + wy;
    int s = blockIdx.y;
    if (row >= M) return;
    int kb = K / ks;
    int begin = s * kb;
    int end = (s + 1 == ks) ? K : begin + kb;
    const unsigned char* srow = sc + (size_t)row * (K / 32);
    const unsigned char* wrow = w + (size_t)row * K;
    float sum = 0.f;
    for (int base = begin + lane * BYTES_PER_LANE; base + BYTES_PER_LANE - 1 < end;
         base += 32 * BYTES_PER_LANE) {
        float scl = __uint_as_float((unsigned)srow[base >> 5] << 23);
        if (BYTES_PER_LANE == 4) {
            unsigned q = *(const unsigned*)(wrow + base);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                sum += e4m3((unsigned char)(q >> (8 * j))) * scl * x[base + j];
        } else {
            unsigned long long q = *(const unsigned long long*)(wrow + base);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                sum += e4m3((unsigned char)(q >> (8 * j))) * scl * x[base + j];
        }
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) part[(size_t)row * ks + s] = sum;
}

__global__ void k_reduce(const float* __restrict__ part, float* __restrict__ out, int ks) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    float t = 0.f;
    for (int s = 0; s < ks; ++s) t += part[(size_t)row * ks + s];
    out[row] = t;
}

typedef void (*Fn)(const unsigned char*, const unsigned char*, const float*, float*, int);

static void bench(const char* name, Fn fn, int rows, int ks, int bpl,
                  const unsigned char* w, const unsigned char* sc, const float* x,
                  float* part, float* out, float* dout, int iters) {
    dim3 blk(32, rows), grd(M / rows, ks);
    fn<<<grd, blk>>>(w, sc, x, part, ks);
    k_reduce<<<(M + 127) / 128, 128>>>(part, dout, ks);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) {
        fn<<<grd, blk>>>(w, sc, x, part, ks);
        k_reduce<<<(M + 127) / 128, 128>>>(part, dout, ks);
    }
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.f; CK(cudaEventElapsedTime(&ms, a, b));
    double us = ms / iters * 1000.0;
    // CTAs, threads, bytes per CTA and iterations per CTA are the explanatory vars.
    int ctas = (M / rows) * ks;
    int per_cta = (K / ks) / (32 * bpl);
    printf("%-22s ks=%-2d rows=%d bpl=%d | %7.2f us  %6.0f GB/s | %5d CTAs, %4d thr, %2d iters/CTA\n",
           name, ks, rows, bpl, us, BYTES / (us / 1e6) / 1e9, ctas, ctas * rows * 32, per_cta);
    (void)out;
}

int main(int argc, char** argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 200;
    std::vector<unsigned char> hw((size_t)M * K), hs((size_t)M * (K / 32));
    std::vector<float> hx(K);
    for (size_t i = 0; i < hw.size(); ++i) hw[i] = (unsigned char)((i * 151 + 7) & 0x7F);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = (unsigned char)(126 + (i % 4));
    for (int i = 0; i < K; ++i) hx[i] = (float)((i % 17) - 8) * 0.125f;
    unsigned char *dw, *dsc; float *dx, *dpart, *dout;
    CK(cudaMalloc(&dw, hw.size())); CK(cudaMalloc(&dsc, hs.size()));
    CK(cudaMalloc(&dx, K * sizeof(float)));
    CK(cudaMalloc(&dpart, (size_t)M * 40 * sizeof(float)));
    CK(cudaMalloc(&dout, M * sizeof(float)));
    CK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsc, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    printf("HC down probe: %dx%d fp8+UE8M0/32, %.2f MB/pass, %d iters\n", M, K, BYTES / 1e6, iters);
    // ROWS=4 bpl=4 is the shipped configuration; sweep ks.
    bench("shipped form", k_down<4,4>, 4, 1, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("shipped form", k_down<4,4>, 4, 2, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("shipped form", k_down<4,4>, 4, 4, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("shipped form", k_down<4,4>, 4, 8, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("shipped form", k_down<4,4>, 4, 10,4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("shipped form", k_down<4,4>, 4, 20,4, dw, dsc, dx, dpart, dout, dout, iters);
    // more bytes per lane at the same ks=20: fewer, longer loads
    bench("wide load", k_down<4,8>, 4, 20, 8, dw, dsc, dx, dpart, dout, dout, iters);
    bench("wide load", k_down<4,8>, 4, 4, 8, dw, dsc, dx, dpart, dout, dout, iters);
    // more rows per CTA so each CTA does more work
    bench("rows=8", k_down<8,4>, 8, 4, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("rows=8", k_down<8,4>, 8, 20, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("rows=2", k_down<2,4>, 2, 20, 4, dw, dsc, dx, dpart, dout, dout, iters);
    bench("rows=1", k_down<1,4>, 1, 20, 4, dw, dsc, dx, dpart, dout, dout, iters);
    return 0;
}
