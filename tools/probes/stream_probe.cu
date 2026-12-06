// W0a + W0b probe: can this GPU stream the pass at 85%+, what does a kernel
// boundary cost, and does programmatic dependent launch recover it?
//
// The decode pass reads 3.591 GB through 1,072 dependent kernels. This file
// reproduces that shape synthetically so the mechanisms can be separated
// without loading a 68 GB model:
//   A  one kernel, 376 CTAs           -> the streaming ceiling of the machine
//   B  same + 288 grid barriers       -> what a persistent pass would pay
//   C  1,072 kernels, eager stream    -> today's shape
//   D  1,072 kernels, CUDA graph      -> launch cost removed, drain kept
//   E  1,072 kernels, PDL chain       -> drain overlapped with the next prologue
// Run: nvcc -O3 -arch=sm_120a -o stream_probe stream_probe.cu && ./stream_probe
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

static constexpr double TOTAL_GB = 3.591;
static constexpr size_t TOTAL_B = (size_t)(TOTAL_GB * 1e9);
static constexpr size_t N4 = TOTAL_B / 16;          // float4 elements
static constexpr int CHAIN = 1072;                  // kernels in one pass
static constexpr size_t PER_K = (N4 + CHAIN - 1) / CHAIN;
static constexpr int STREAM_CTA = 376, THREADS = 128;
static constexpr int K_CTA = 640;                   // per-kernel grid, gemv-shaped
static constexpr int BARRIERS = 288;

__device__ __forceinline__ void gbar(unsigned *cnt, unsigned *gen, unsigned nblk) {
    __threadfence();
    if (threadIdx.x == 0) {
        unsigned g = *(volatile unsigned *)gen;
        if (atomicAdd(cnt, 1u) == nblk - 1u) {
            *cnt = 0u;
            __threadfence();
            atomicAdd(gen, 1u);
        } else {
            while (*(volatile unsigned *)gen == g) __nanosleep(32);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float4 ld(const float4 *p, size_t i) { return __ldg(p + i); }

// A: one kernel streams everything.
__global__ void k_stream(const float4 *__restrict__ p, float *out) {
    float4 a = make_float4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < N4;
         i += (size_t)gridDim.x * blockDim.x) {
        float4 v = ld(p, i);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = a.x + a.y + a.z + a.w;
}

// B: same, with BARRIERS grid-wide barriers.
__global__ void k_stream_bar(const float4 *__restrict__ p, float *out,
                             unsigned *cnt, unsigned *gen) {
    float4 a = make_float4(0, 0, 0, 0);
    size_t per = (N4 + BARRIERS - 1) / BARRIERS;
    for (int b = 0; b < BARRIERS; ++b) {
        size_t lo = b * per, hi = min(lo + per, N4);
        for (size_t i = lo + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < hi;
             i += (size_t)gridDim.x * blockDim.x) {
            float4 v = ld(p, i);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        gbar(cnt, gen, gridDim.x);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = a.x + a.y + a.z + a.w;
}

// C/D/E: one chunk of the pass, one kernel.
__global__ void k_chunk(const float4 *__restrict__ p, size_t lo, size_t hi, float *out) {
    float4 a = make_float4(0, 0, 0, 0);
    for (size_t i = lo + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < hi;
         i += (size_t)gridDim.x * blockDim.x) {
        float4 v = ld(p, i);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = a.x + a.y + a.z + a.w;
}

// PDL variant: pull the first 64 KB in before waiting on the predecessor, then wait.
__global__ void k_chunk_pdl(const float4 *__restrict__ p, size_t lo, size_t hi, float *out) {
    float4 a = make_float4(0, 0, 0, 0);
    size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = lo + t; i < min(lo + 4096, hi); i += stride) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i));
    }
    cudaGridDependencySynchronize();
    for (size_t i = lo + t; i < hi; i += stride) {
        float4 v = ld(p, i);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = a.x + a.y + a.z + a.w;
}

// E2M1 codebook and a small scale table, so the dequant variant does the same
// arithmetic a real NVFP4 kernel does: one nibble lookup + one FMA per weight.
__constant__ float kE2M1[16] = {0.f,  .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
__constant__ float kScale[1024];

__global__ void k_chunk_deq(const uint4 *__restrict__ p, size_t lo, size_t hi, float *out) {
    float acc = 0.f, accs = 0.f;
    for (size_t i = lo + blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < hi;
         i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(p + i);
        float s = kScale[(i >> 4) & 1023];
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int k = 0; k < 8; ++k) acc += kE2M1[(w[j] >> (4 * k)) & 15];
        }
        accs += s;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = acc + accs;
}

static float ms_of(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b)); return ms;
}

int main() {
    int dev = 0; cudaDeviceProp pr{}; CK(cudaGetDeviceProperties(&pr, dev));
    printf("device: %s  SMs=%d  mem=%.1f GB\n",
           pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1e9);
    printf("pass: %.3f GB over %d kernels (%.3f MB each), %d CTA / %d thr for the flat stream\n\n",
           TOTAL_GB, CHAIN, PER_K * 16.0 / 1e6, STREAM_CTA, THREADS);

    float *d_buf = nullptr; CK(cudaMalloc(&d_buf, TOTAL_B));
    CK(cudaMemset(d_buf, 1, TOTAL_B)); CK(cudaDeviceSynchronize());
    float *d_out = nullptr; CK(cudaMalloc(&d_out, 4096));
    unsigned *d_cnt = nullptr, *d_gen = nullptr;
    CK(cudaMalloc(&d_cnt, 4)); CK(cudaMalloc(&d_gen, 4)); CK(cudaMemset(d_cnt, 0, 4)); CK(cudaMemset(d_gen, 0, 4));
    const float4 *p = (const float4 *)d_buf;

    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int REP = 5;

    // A: flat stream, 376 CTAs
    float bestA = 1e9f;
    for (int r = 0; r < REP; ++r) {
        CK(cudaEventRecord(e0, s));
        k_stream<<<STREAM_CTA, THREADS, 0, s>>>(p, d_out);
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        bestA = fminf(bestA, ms_of(e0, e1));
    }
    printf("A  flat stream  %8.3f ms  %7.1f GB/s  %5.1f%% of 1792\n",
           bestA, TOTAL_GB / (bestA / 1000.0), TOTAL_GB / (bestA / 1000.0) / 17.92);

    // B: same + 288 barriers
    float bestB = 1e9f;
    for (int r = 0; r < REP; ++r) {
        CK(cudaEventRecord(e0, s));
        k_stream_bar<<<STREAM_CTA, THREADS, 0, s>>>(p, d_out, d_cnt, d_gen);
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        bestB = fminf(bestB, ms_of(e0, e1));
    }
    printf("B  +%d barriers %8.3f ms  %7.1f GB/s  (%+.3f ms, %.2f us/barrier)\n",
           BARRIERS, bestB, TOTAL_GB / (bestB / 1000.0), bestB - bestA,
           (bestB - bestA) * 1000.0 / BARRIERS);

    // C: 1,072 kernels, eager
    float bestC = 1e9f;
    for (int r = 0; r < REP; ++r) {
        CK(cudaEventRecord(e0, s));
        for (int k = 0; k < CHAIN; ++k) {
            size_t lo = (size_t)k * PER_K, hi = min(lo + PER_K, N4);
            k_chunk<<<K_CTA, THREADS, 0, s>>>(p, lo, hi, d_out);
        }
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        bestC = fminf(bestC, ms_of(e0, e1));
    }
    printf("C  %d kernels eager    %8.3f ms  %7.1f GB/s  (%.2f us/kernel)\n",
           CHAIN, bestC, TOTAL_GB / (bestC / 1000.0), bestC * 1000.0 / CHAIN);

    // D: same, captured in a graph
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int k = 0; k < CHAIN; ++k) {
        size_t lo = (size_t)k * PER_K, hi = min(lo + PER_K, N4);
        k_chunk<<<K_CTA, THREADS, 0, s>>>(p, lo, hi, d_out);
    }
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    float bestD = 1e9f;
    for (int r = 0; r < REP; ++r) {
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        bestD = fminf(bestD, ms_of(e0, e1));
    }
    printf("D  %d kernels graph    %8.3f ms  %7.1f GB/s  %5.1f%%  (%.2f us/node)\n",
           CHAIN, bestD, TOTAL_GB / (bestD / 1000.0),
           TOTAL_GB / (bestD / 1000.0) / 16.47, bestD * 1000.0 / CHAIN);

    // E: 1,072 kernels with PDL, eager (the attribute is per launch)
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    float bestE = 1e9f;
    for (int r = 0; r < REP; ++r) {
        CK(cudaEventRecord(e0, s));
        for (int k = 0; k < CHAIN; ++k) {
            size_t lo = (size_t)k * PER_K, hi = min(lo + PER_K, N4);
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(K_CTA, 1, 1);
            cfg.blockDim = dim3(THREADS, 1, 1);
            cfg.stream = s;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            CK(cudaLaunchKernelEx(&cfg, k_chunk_pdl, p, lo, hi, d_out));
        }
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        bestE = fminf(bestE, ms_of(e0, e1));
    }
    printf("E  %d kernels PDL      %8.3f ms  %7.1f GB/s  %5.1f%%  (%.2f us/kernel)\n",
           CHAIN, bestE, TOTAL_GB / (bestE / 1000.0),
           TOTAL_GB / (bestE / 1000.0) / 16.47, bestE * 1000.0 / CHAIN);

    // F: PDL captured in a graph
    cudaGraph_t g2; cudaGraphExec_t ge2;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int k = 0; k < CHAIN; ++k) {
        size_t lo = (size_t)k * PER_K, hi = min(lo + PER_K, N4);
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(K_CTA, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.stream = s;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        CK(cudaLaunchKernelEx(&cfg, k_chunk_pdl, p, lo, hi, d_out));
    }
    CK(cudaStreamEndCapture(s, &g2));
    CK(cudaGraphInstantiate(&ge2, g2, nullptr, nullptr, 0));
    float bestF = 1e9f;
    for (int r = 0; r < REP; ++r) {
        CK(cudaEventRecord(e0, s));
        CK(cudaGraphLaunch(ge2, s));
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        bestF = fminf(bestF, ms_of(e0, e1));
    }
    printf("F  %d kernels PDL+graph%8.3f ms  %7.1f GB/s  %5.1f%%  (%.2f us/node)\n\n",
           CHAIN, bestF, TOTAL_GB / (bestF / 1000.0),
           TOTAL_GB / (bestF / 1000.0) / 16.47, bestF * 1000.0 / CHAIN);

    // G: CTA-count sweep at identical per-kernel bytes and identical total traffic.
    // This isolates "few CTAs per kernel" from "kernel boundary" and from "bytes".
    printf("\nG  CTA sweep, %d kernels, %.3f MB each, same total bytes\n", CHAIN, PER_K * 16.0 / 1e6);
    int ctas[] = {5, 20, 40, 80, 160, 320, 640, 1280, 2560};
    for (int ci = 0; ci < 9; ++ci) {
        cudaGraph_t g3; cudaGraphExec_t ge3;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        for (int k = 0; k < CHAIN; ++k) {
            size_t lo = (size_t)k * PER_K, hi = min(lo + PER_K, N4);
            k_chunk<<<ctas[ci], THREADS, 0, s>>>(p, lo, hi, d_out);
        }
        CK(cudaStreamEndCapture(s, &g3));
        CK(cudaGraphInstantiate(&ge3, g3, nullptr, nullptr, 0));
        float best = 1e9f;
        for (int r = 0; r < REP; ++r) {
            CK(cudaEventRecord(e0, s));
            CK(cudaGraphLaunch(ge3, s));
            CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            best = fminf(best, ms_of(e0, e1));
        }
        double gbs = TOTAL_GB / (best / 1000.0);
        printf("   %5d CTAs  %8.3f ms  %7.1f GB/s  %5.1f%%\n", ctas[ci], best, gbs, gbs / 16.47);
        CK(cudaGraphExecDestroy(ge3)); CK(cudaGraphDestroy(g3));
    }

    // H: identical chain and bytes, but each 16 B is unpacked to 32 weights with a
    // constant-memory codebook and a per-32 scale FMA. This is the real decode ALU.
    {
        std::vector<float> sc(1024, 0.5f);
        CK(cudaMemcpyToSymbol(kScale, sc.data(), sizeof(float) * 1024));
        int deq_ctas[] = {160, 640, 2560};
        printf("\nH  dequant chain (32 weights per 16 B, 1 FMA/weight), %d kernels\n", CHAIN);
        for (int ci = 0; ci < 3; ++ci) {
            cudaGraph_t g4; cudaGraphExec_t ge4;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
            for (int k = 0; k < CHAIN; ++k) {
                size_t lo = (size_t)k * PER_K, hi = min(lo + PER_K, N4);
                k_chunk_deq<<<deq_ctas[ci], THREADS, 0, s>>>((const uint4 *)d_buf, lo, hi, d_out);
            }
            CK(cudaStreamEndCapture(s, &g4));
            CK(cudaGraphInstantiate(&ge4, g4, nullptr, nullptr, 0));
            float best = 1e9f;
            for (int r = 0; r < REP; ++r) {
                CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(ge4, s));
                CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
                best = fminf(best, ms_of(e0, e1));
            }
            double gbs = TOTAL_GB / (best / 1000.0);
            printf("   %5d CTAs  %8.3f ms  %7.1f GB/s  %5.1f%%\n",
                   deq_ctas[ci], best, gbs, gbs / 16.47);
            CK(cudaGraphExecDestroy(ge4)); CK(cudaGraphDestroy(g4));
        }
    }

    printf("\nverdict: stream ceiling %.1f%%, 1,072-kernel graph %.1f%% (%.2f us/node), "
           "PDL graph %.1f%% -> PDL recovers %.0f%% of the graph overhead\n",
           TOTAL_GB / (bestA / 1000.0) / 16.47,
           TOTAL_GB / (bestD / 1000.0) / 16.47, bestD * 1000.0 / CHAIN,
           TOTAL_GB / (bestF / 1000.0) / 16.47,
           bestD > bestA ? 100.0 * (bestD - bestF) / (bestD - bestA) : 0.0);
    return 0;
}
