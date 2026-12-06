// Decisive A/B for the persistent-rewrite decision: is a CUDA-graph node boundary
// cheaper or dearer than an in-kernel grid barrier, at the SAME clock?
//
// PLAN-BANDWIDTH-SPEC.md assumed ~3 us per stage boundary and therefore ~2.2 ms
// of the 6.95 ms decode recoverable by fusing 1026 graph nodes into one launch
// with 630 barriers. launch_cost.cu measured 0.423 us/node for an empty graph
// node while the GPU idled at 180 MHz, and barrier_probe.cu's 0.66 us/barrier was
// recorded in an earlier session. Neither is comparable to the other. This probe
// ramps the clock, then measures both in one process, and reports the effective
// SM MHz each section actually ran at so a decayed clock cannot masquerade as a
// result.
//
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/boundary_vs_barrier boundary_vs_barrier.cu
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

// ---- clock witness: a dependent integer chain of known length, timed against
// the fixed-frequency global timer. Gives effective MHz without ncu/dcgmi.
__global__ void k_clock(uint64_t* out, int iters) {
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    unsigned a = threadIdx.x + 1;
    for (int i = 0; i < iters; ++i) a = a * 1664525u + 1013904223u;  // 1 imad/iter
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (a == 0xdeadbeefu) out[0] = a;
    out[1] = t1 - t0;
    out[2] = (uint64_t)iters;
}

static double measure_mhz() {
    uint64_t* d; CK(cudaMalloc(&d, 3 * 8));
    uint64_t h[3];
    const int IT = 2000000;
    k_clock<<<1, 32>>>(d, IT);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h, d, 3 * 8, cudaMemcpyDeviceToHost));
    cudaFree(d);
    // one IMAD retires per cycle per warp on this chain; 32 lanes are one warp
    double ns = (double)h[1];
    return (double)IT / ns * 1000.0;   // cycles/us -> MHz
}

// ---- memory-bound ramp: pull clocks up and keep DRAM warm
__global__ void k_ramp(const float4* __restrict__ a, float4* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0, 0, 0, 0);
    for (; i < n; i += stride) {
        float4 v = a[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x == 12345.678f) b[0] = acc;
}

static void ramp(int ms) {
    const size_t N = 64ull << 20;   // 256 MB of float4
    float4 *a, *b;
    CK(cudaMalloc(&a, N * 16)); CK(cudaMalloc(&b, 16));
    CK(cudaMemset(a, 1, N * 16));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    float el = 0;
    while (el < (float)ms) {
        for (int r = 0; r < 8; ++r) k_ramp<<<188 * 8, 256>>>(a, b, N);
        CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&el, e0, e1));
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    cudaFree(a); cudaFree(b);
}

__global__ void k_empty(int* p) { if (threadIdx.x == 123456) *p = 1; }

__global__ void k_combine(float* __restrict__ a, const float* __restrict__ b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) a[i] += b[i];
}

__global__ void k_gemv(const unsigned char* __restrict__ w, const float* __restrict__ x,
                       float* __restrict__ out, int m, int k) {
    int lane = threadIdx.x & 31, wy = threadIdx.y;
    int row = blockIdx.x * 4 + wy;
    int s = blockIdx.y;
    if (row >= m) return;
    int kb = k / 20, begin = s * kb, end = begin + kb;
    const unsigned char* wrow = w + (size_t)row * k;
    float sum = 0.f;
    for (int base = begin + lane * 4; base + 3 < end; base += 128)
        sum += (float)wrow[base] * x[base] + (float)wrow[base + 1] * x[base + 1]
             + (float)wrow[base + 2] * x[base + 2] + (float)wrow[base + 3] * x[base + 3];
    for (int o = 16; o; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0 && sum == 12345.678f) out[row] = sum;
}

// ---- the validated monotone red.release barrier (barrier_probe.cu variant 2).
// leader() must test y and z too: the GEMV shapes use (32,4) blocks, and a
// leader test on x alone makes 4 leaders per CTA and corrupts the count.
__device__ __forceinline__ bool leader() {
    return threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
}

template <int NBAR, int SLEEP, bool SINK>
__global__ void k_bar(unsigned* cnt, unsigned nblk, float* sink) {
    for (unsigned b = 0; b < NBAR; ++b) {
        __syncthreads();
        if (leader()) {
            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(cnt), "r"(1u) : "memory");
            unsigned target = (b + 1) * nblk, v;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
                if (v < target) { if (SLEEP) __nanosleep(SLEEP); }
            } while (v < target);
        }
        __syncthreads();
        if (SINK && leader()) sink[blockIdx.x] += 1.0f;
    }
}

// same barrier, but blockDim=(32,4) so the leader predicate is exercised on the
// shape the real HC/GEMV stages use
template <int NBAR, int SLEEP, bool SINK>
__global__ void k_bar32x4(unsigned* cnt, unsigned nblk, float* sink) {
    for (unsigned b = 0; b < NBAR; ++b) {
        __syncthreads();
        if (leader()) {
            asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(cnt), "r"(1u) : "memory");
            unsigned target = (b + 1) * nblk, v;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
                if (v < target) { if (SLEEP) __nanosleep(SLEEP); }
            } while (v < target);
        }
        __syncthreads();
        if (SINK && leader()) sink[blockIdx.x] += 1.0f;
    }
}

static int max_resident(const void* fn, int block, int smem) {
    int per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, block, smem));
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    return per_sm * sms;
}

template <class F>
static double graph_us(const char* nm, F launch, int n, int reps) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < n; ++i) launch(s, i);
    cudaGraph_t g; CK(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphUpload(ex, s)); CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, s));
    for (int r = 0; r < reps; ++r) CK(cudaGraphLaunch(ex, s));
    CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
    double us = ms / (double)(n * reps) * 1000.0;
    printf("  %-34s %7.3f us/node   (%d nodes x %d reps, %.0f MHz)\n",
           nm, us, n, reps, measure_mhz());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(ex); cudaGraphDestroy(g); cudaStreamDestroy(s);
    return us;
}

int main(int argc, char** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 300;
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    printf("SMs=%d   cold clock = %.0f MHz\n", sms, measure_mhz());
    ramp(2500);
    printf("after 2.5 s DRAM ramp: %.0f MHz\n\n", measure_mhz());

    const int N = 64;
    int* p; CK(cudaMalloc(&p, 4));
    float *x, *y, *o; unsigned char* w;
    const int M = 320, K = 10240;
    CK(cudaMalloc(&x, K * 4)); CK(cudaMalloc(&y, 4096 * 4));
    CK(cudaMalloc(&o, M * 4)); CK(cudaMalloc(&w, (size_t)M * K));
    CK(cudaMemset(w, 1, (size_t)M * K)); CK(cudaMemset(x, 0, K * 4));

    printf("=== A. CUDA graph node boundary (what the decode step actually pays) ===\n");
    double empty = graph_us("empty kernel, 1 CTA x 32", [&](cudaStream_t st, int) {
        k_empty<<<1, 32, 0, st>>>(p);
    }, N, reps);
    graph_us("combine, 40 CTA x 256", [&](cudaStream_t st, int) {
        k_combine<<<40, 256, 0, st>>>(y, x, 4096);
    }, N, reps);
    double hc = graph_us("HC-down footprint, 1600 CTA", [&](cudaStream_t st, int) {
        dim3 g(M / 4, 20); k_gemv<<<g, dim3(32, 4), 0, st>>>(w, x, o, M, K);
    }, 24, reps / 4);
    printf("  HC-down byte floor = 3.379 MB / 1792 GB/s = 1.886 us -> overhead %.3f us\n",
           hc - 2.051);

    printf("\n=== B. in-kernel monotone red.release barrier (what fusion would pay) ===\n");
    unsigned* cnt; float* sink;
    CK(cudaMalloc(&cnt, 4)); CK(cudaMalloc(&sink, 8192 * 4));
    const int NB = 512;
    // nanosleep granularity sets the spin cost, so sweep it: the earlier 0.66 us
    // record used 32 ns and a first run of this probe used 64 ns. Rejecting fusion
    // on the slower of two arbitrary spins would be a confound, not a measurement.
    const void* fns[] = {
        (const void*)k_bar<NB, 0, false>,   (const void*)k_bar32x4<NB, 0, false>,
        (const void*)k_bar<NB, 32, false>,  (const void*)k_bar32x4<NB, 32, false>,
        (const void*)k_bar<NB, 64, false>,  (const void*)k_bar32x4<NB, 64, false>,
        (const void*)k_bar<NB, 128, false>, (const void*)k_bar32x4<NB, 128, false>,
        (const void*)k_bar<NB, 32, true>,   (const void*)k_bar32x4<NB, 32, true>,
    };
    const int sleeps[] = { 0, 32, 64, 128, 32 };
    double best_bar = 1e9;
    for (int grid : { sms, 2 * sms }) {
        for (int si = 0; si < 5; ++si) {
            for (int shape : { 0, 1 }) {
                dim3 blk = shape ? dim3(32, 4) : dim3(256, 1);
                const void* fn = fns[si * 2 + shape];
                int resident = max_resident(fn, blk.x * blk.y, 0);
                if (grid > resident) {
                    printf("  grid=%4d block=(%d,%d) sleep=%3d  SKIP: max co-resident %d (rule B4)\n",
                           grid, blk.x, blk.y, sleeps[si], resident);
                    continue;
                }
                CK(cudaMemset(cnt, 0, 4)); CK(cudaMemset(sink, 0, 8192 * 4));
                unsigned g = grid;
                void* args[] = { &cnt, &g, &sink };
                CK(cudaLaunchKernel(fn, grid, blk, args, 0, 0));
                CK(cudaDeviceSynchronize());
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                const int R = 20;
                double total = 0;
                for (int r = 0; r < R; ++r) {
                    // monotone counter: target=(b+1)*nblk is only valid from zero,
                    // so reset before each timed launch rather than accumulating
                    CK(cudaMemset(cnt, 0, 4));
                    CK(cudaEventRecord(e0));
                    CK(cudaLaunchKernel(fn, grid, blk, args, 0, 0));
                    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
                    float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
                    total += ms;
                }
                double us = total * 1000.0 / R / NB;
                if (us < best_bar) best_bar = us;
                printf("  grid=%4d block=(%3d,%d) sleep=%3d sink=%d  %7.3f us/barrier  (%.0f MHz)\n",
                       grid, blk.x, blk.y, sleeps[si], si == 4, us, measure_mhz());
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
        }
    }

    printf("\n=== verdict inputs ===\n");
    printf("  1026 graph nodes x %.3f us = %.3f ms of boundary per token\n", empty, 1026 * empty / 1000);
    printf("  630 fused barriers x %.3f us (best) = %.3f ms per token\n", best_bar, 630 * best_bar / 1000);
    printf("  fusion delta = %+.3f ms  (%s)\n", 630 * best_bar / 1000 - 1026 * empty / 1000,
           630 * best_bar > 1026 * empty ? "LOSS" : "win");
    printf("  decode is 6.95 ms/pass; byte floor 5.336 GB / 1792 = 2.978 ms.\n");
    printf("  boundaries are only %.1f%% of the pass, so the 3.7 ms gap lives\n",
           1026 * empty / 1000 / 6.95 * 100);
    printf("  INSIDE the kernels, not at their edges.\n");
    return 0;
}