// M0b: does a small co-resident grid still saturate DRAM?
// Fusion wants few CTAs (barrier cost scales with grid: 0.66 us at 188, 0.88 at
// 376, 1.48 at 752). Streaming wants many outstanding loads. This measures the
// trade: same 3.591 GB read, grid-stride float4, across grid/block choices.
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/bw_grid bw_grid.cu
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

static const size_t BYTES = 3591000000ULL;   // the engine's per-token byte census

__global__ void k_stream(const float4* __restrict__ p, size_t n4, float* out) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4;
         i += (size_t)gridDim.x * blockDim.x) {
        float4 v = __ldg(p + i);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (a.x == 12345.678f) *out = a.x + a.y + a.z + a.w;   // never true; keeps the load alive
}

// Same traffic, but with the 8-deep unroll the engine's GEMV rows use, to check
// whether memory-level parallelism per thread substitutes for CTAs.
__global__ void k_stream8(const float4* __restrict__ p, size_t n4, float* out) {
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    for (; i + 7 * stride < n4; i += 8 * stride) {
        float4 v0 = __ldg(p + i), v1 = __ldg(p + i + stride), v2 = __ldg(p + i + 2 * stride);
        float4 v3 = __ldg(p + i + 3 * stride), v4 = __ldg(p + i + 4 * stride);
        float4 v5 = __ldg(p + i + 5 * stride), v6 = __ldg(p + i + 6 * stride);
        float4 v7 = __ldg(p + i + 7 * stride);
        a.x += v0.x + v1.x + v2.x + v3.x + v4.x + v5.x + v6.x + v7.x;
        a.y += v0.y + v1.y + v2.y + v3.y + v4.y + v5.y + v6.y + v7.y;
        a.z += v0.z + v1.z + v2.z + v3.z + v4.z + v5.z + v6.z + v7.z;
        a.w += v0.w + v1.w + v2.w + v3.w + v4.w + v5.w + v6.w + v7.w;
    }
    for (; i < n4; i += stride) { float4 v = __ldg(p + i); a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w; }
    if (a.x == 12345.678f) *out = a.x + a.y + a.z + a.w;
}

int main() {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    size_t n4 = BYTES / sizeof(float4);
    float4* p; float* out;
    CK(cudaMalloc(&p, n4 * sizeof(float4)));
    CK(cudaMalloc(&out, 4));
    CK(cudaMemset(p, 1, n4 * sizeof(float4)));
    printf("SMs=%d  bytes/pass=%.3f GB\n", sms, BYTES / 1e9);
    printf("%-10s %6s %6s %10s %10s %8s\n", "kernel", "block", "grid", "ms/pass", "GB/s", "%of1792");
    for (int unroll : { 1, 8 }) {
        for (int block : { 256, 512, 1024 }) {
            for (int mult : { 1, 2, 4, 8 }) {
                int grid = sms * mult;
                void* fn = unroll == 1 ? (void*)k_stream : (void*)k_stream8;
                int per_sm = 0;
                CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, block, 0));
                if (grid > per_sm * sms) continue;
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                void* args[] = { &p, &n4, &out };
                CK(cudaLaunchKernel(fn, grid, block, args, 0, 0));
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0));
                for (int r = 0; r < 5; ++r) CK(cudaLaunchKernel(fn, grid, block, args, 0, 0));
                CK(cudaEventRecord(e1));
                CK(cudaDeviceSynchronize());
                float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
                double per = ms / 5.0;
                double gbs = BYTES / (per * 1e-3) / 1e9;
                printf("%-10s %6d %6d %10.3f %10.1f %7.1f%%\n",
                       unroll == 1 ? "stride1" : "stride8", block, grid, per, gbs, gbs / 1792.0 * 100);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
        }
    }
    return 0;
}
