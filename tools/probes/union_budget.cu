// Union-budget co-residency probe (rule B4: PROVE co-residency, never assume).
//
// Question: can ONE persistent fused kernel holding every decode phase body be
// co-resident at 188 / 376 / 752 CTAs, at block 128 / 256 / 512?
//
// The union budget is measured, not guessed:
//   REG   = max over the 34 distinct kernels in the cached decode graph plan
//   SMEM  = max (phases share one buffer) or sum (separate arrays kept alive)
// Both come from `cuobjdump -res-usage` on the cubin that ptxas produced from the
// SHIPPED, maxnreg-capped crates/kernels/ptx/rustgpu_sm120a.ptx.
//
// Evidence strategy: moe_down_reduce_finalize is a perfect natural stand-in for
// the union worst case -- it has REG=64 AND static smem=11664, i.e. exactly the
// union max register count and the union max static smem. We query the REAL
// loaded function, so the answer is the driver's, not an analytic model. We then
// add dynamic smem to emulate the "sum of all phase arrays" union.
//
// NO KERNEL IS LAUNCHED. Only cuModuleLoad + attribute/occupancy queries, so this
// probe does not perturb a concurrent gate measurement on the GPU.
//
// Build:
//   ptxas -arch=sm_120a -O3 crates/kernels/ptx/rustgpu_sm120a.ptx -o /tmp/u.cubin
//   /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/union_budget \
//       tools/probes/union_budget.cu -lcuda
// Run:
//   /tmp/union_budget /tmp/u.cubin
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { \
    const char* s_ = nullptr; cuGetErrorString(r_, &s_); \
    printf("CU %s at %d\n", s_ ? s_ : "?", __LINE__); exit(1); } } while (0)

// Measured union budget (cuobjdump -res-usage on the shipped capped PTX).
static const int UNION_REG      = 64;     // moe_down_reduce_finalize
static const int UNION_SMEM_MAX = 11664;  // moe_{down_reduce_finalize,gate_up_swiglu_quant}
static const int UNION_SMEM_SUM = 37444;  // sum of the 18 nonzero static smem kernels

// Dummy union kernel: carries the union static smem and NACC live accumulators so
// the sweep queries a REAL register footprint. Every value is consumed by a real
// store to `sink`, so nothing can be dead-code eliminated (an earlier version that
// only conditionally stored was folded to 0 smem / 56 regs and proved nothing).
template <int BLK, int SMEM, int NACC>
__global__ void __launch_bounds__(BLK)
k_union(float* sink, const float* src, int n) {
    __shared__ float buf[SMEM / 4];
    const int t = threadIdx.x;
    for (int i = t; i < SMEM / 4; i += BLK) buf[i] = src[i % n];
    __syncthreads();
    float acc[NACC];
    #pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = buf[(t + i * 7) % (SMEM / 4)];
    for (int it = 0; it < n; ++it) {
        #pragma unroll
        for (int i = 0; i < NACC; ++i)
            acc[i] = acc[i] * 1.0001f + buf[(it + i * 13) % (SMEM / 4)];
    }
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < NACC; ++i) s += acc[i];
    sink[blockIdx.x * BLK + t] = s;
}

static int attr(cudaDeviceAttr a) { int v = 0; CK(cudaDeviceGetAttribute(&v, a, 0)); return v; }

// Largest grid of `block`-thread CTAs the driver says is co-resident.
static void report(const char* label, const void* fn, int block, int dynsmem,
                   int sms, int need188, int need376, int need752) {
    int per_sm = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, block, dynsmem);
    if (e != cudaSuccess) {
        printf("  %-46s blk=%4d dyn=%6d  QUERY FAILED: %s\n",
               label, block, dynsmem, cudaGetErrorString(e));
        return;
    }
    cudaFuncAttributes fa{};
    CK(cudaFuncGetAttributes(&fa, fn));
    int grid = per_sm * sms;
    printf("  %-46s blk=%4d dyn=%6d  regs=%3d staticSmem=%6zu local=%5zu "
           "-> %2d CTA/SM, maxGrid=%5d (need %d/%d/%d: %s/%s/%s)\n",
           label, block, dynsmem, fa.numRegs, fa.sharedSizeBytes, fa.localSizeBytes,
           per_sm, grid, need188, need376, need752,
           grid >= need188 ? "OK" : "NO", grid >= need376 ? "OK" : "NO",
           grid >= need752 ? "OK" : "NO");
}

int main(int argc, char** argv) {
    CK(cudaSetDevice(0));
    CK(cudaFree(nullptr));  // init the primary context; no compute work
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    int sms = p.multiProcessorCount;
    printf("device=%s sm_%d%d  SMs=%d\n", p.name, p.major, p.minor, sms);
    printf("  maxThreadsPerSM=%d  regsPerSM=%d  regsPerBlock=%d\n",
           p.maxThreadsPerMultiProcessor, p.regsPerMultiprocessor, p.regsPerBlock);
    int reserved = attr(cudaDevAttrReservedSharedMemoryPerBlock);
    printf("  smemPerSM=%zu  smemPerBlock=%zu  smemPerBlockOptin=%d  reservedSmemPerBlock=%d\n",
           p.sharedMemPerMultiprocessor, p.sharedMemPerBlock,
           attr(cudaDevAttrMaxSharedMemoryPerBlockOptin), reserved);
    printf("  maxBlocksPerSM=%d  warpSize=%d  clusterLaunch=%d\n",
           attr(cudaDevAttrMaxBlocksPerMultiprocessor), p.warpSize,
           attr(cudaDevAttrClusterLaunch));
    printf("UNION budget: REG=%d  SMEM_max=%d  SMEM_sum=%d (+%d B driver reserve/CTA)\n",
           UNION_REG, UNION_SMEM_MAX, UNION_SMEM_SUM, reserved);

    // ---- A. real shipped kernels, loaded from the assembled cubin -------------
    if (argc > 1) {
        DK(cuInit(0));
        CUmodule mod;
        DK(cuModuleLoad(&mod, argv[1]));
        printf("\nA REAL kernels from %s (driver occupancy, no launch)\n", argv[1]);
        struct Q { const char* name; int block; int dyn; };
        // union worst case first, then the other heavy bodies at their own block
        Q qs[] = {
            {"moe_down_reduce_finalize", 128, 0},
            {"moe_down_reduce_finalize", 256, 0},
            {"moe_down_reduce_finalize", 512, 0},
            // emulate "sum of all phase arrays kept alive" as dynamic smem on top
            // of the 11664 B static already in the function:
            {"moe_down_reduce_finalize", 128, UNION_SMEM_SUM - UNION_SMEM_MAX},
            {"moe_down_reduce_finalize", 256, UNION_SMEM_SUM - UNION_SMEM_MAX},
            {"moe_down_reduce_finalize", 512, UNION_SMEM_SUM - UNION_SMEM_MAX},
            {"moe_gate_up_swiglu_quant", 128, 0},
            {"router_sh_gateup",         128, 0},
            {"router_topk10",             32, 0},
            {"s_qsa_attn_part",          256, 0},
            {"gemv_nvfp4_row4",          128, 0},
            {"gdn_multi_gemv",           128, 0},
            {"grouped_rmsnorm_4x",      1024, 0},
            {"grouped_rmsnorm_4x",       256, 0},
            {"ple_gate",                 256, 0},
            {"gdn_step_fused",           128, 0},
            {"gemv_reduce_silu",         256, 0},  // v4 replacement for *_ksplit_silu
            {"gemv_mxfp8_ksplit",        128, 0},  // v4 replacement, part 1
            {"s_head_sample",            256, 0},
        };
        for (auto& q : qs) {
            CUfunction f;
            CUresult r = cuModuleGetFunction(&f, mod, q.name);
            if (r != CUDA_SUCCESS) { printf("  %-46s NOT IN MODULE\n", q.name); continue; }
            int per_sm = 0;
            DK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, f, q.block, q.dyn));
            int regs = 0, ss = 0, ls = 0, maxdyn = 0;
            DK(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, f));
            DK(cuFuncGetAttribute(&ss, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, f));
            DK(cuFuncGetAttribute(&ls, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, f));
            DK(cuFuncGetAttribute(&maxdyn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f));
            int grid = per_sm * sms;
            char lbl[128];
            snprintf(lbl, sizeof lbl, "%s", q.name);
            printf("  %-46s blk=%4d dyn=%6d  regs=%3d staticSmem=%6d local=%5d "
                   "-> %2d CTA/SM maxGrid=%5d  188:%s 376:%s 752:%s\n",
                   lbl, q.block, q.dyn, regs, ss, ls, per_sm, grid,
                   grid >= 188 ? "OK" : "NO", grid >= 376 ? "OK" : "NO",
                   grid >= 752 ? "OK" : "NO");
            (void)maxdyn;
        }
        // opt-in carveout: the union sum needs more than the default 48 KB? ask.
        printf("\nA2 same union kernel with cudaFuncAttributeMaxDynamicSharedMemorySize opted in\n");
        CUfunction f;
        DK(cuModuleGetFunction(&f, mod, "moe_down_reduce_finalize"));
        // driver-side opt-in
        DK(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                              UNION_SMEM_SUM - UNION_SMEM_MAX));
        for (int block : {128, 256, 512}) {
            int per_sm = 0;
            DK(cuOccupancyMaxActiveBlocksPerMultiprocessor(
                &per_sm, f, block, UNION_SMEM_SUM - UNION_SMEM_MAX));
            printf("  moe_down_reduce_finalize + dyn=%d  blk=%4d -> %d CTA/SM maxGrid=%d "
                   "188:%s 376:%s 752:%s\n",
                   UNION_SMEM_SUM - UNION_SMEM_MAX, block, per_sm, per_sm * sms,
                   per_sm * sms >= 188 ? "OK" : "NO", per_sm * sms >= 376 ? "OK" : "NO",
                   per_sm * sms >= 752 ? "OK" : "NO");
        }
        DK(cuModuleUnload(mod));
    }

    // ---- B. dummy union kernel: register-pressure sweep at the union smem -----
    // Section A already answers the verdict from the real binary. B asks the
    // forward-looking question: if inlining all 34 phase bodies into one kernel
    // pushes the union register count ABOVE the measured 64, where does each
    // target grid break? NACC live accumulators set the actual numRegs, which is
    // printed alongside every occupancy result.
    printf("\nB dummy union kernel: static smem x live-accumulator sweep (runtime occupancy)\n");
    float *sink = nullptr, *src = nullptr;
    CK(cudaMalloc(&sink, 4096 * 512 * 4));
    CK(cudaMalloc(&src, 65536 * 4));
    CK(cudaMemset(src, 0, 65536 * 4));
#define SWEEP(BLK, SMEM, NACC) \
    report("union<blk=" #BLK ",smem=" #SMEM ",acc=" #NACC ">", \
           (const void*)k_union<BLK, SMEM, NACC>, BLK, 0, sms, 188, 376, 752);
    SWEEP(256, UNION_SMEM_MAX, 16)
    SWEEP(256, UNION_SMEM_MAX, 32)
    SWEEP(256, UNION_SMEM_MAX, 36)
    SWEEP(256, UNION_SMEM_MAX, 40)
    SWEEP(256, UNION_SMEM_MAX, 44)
    SWEEP(256, UNION_SMEM_MAX, 48)
    SWEEP(256, UNION_SMEM_MAX, 64)
    SWEEP(256, UNION_SMEM_MAX, 80)
    SWEEP(512, UNION_SMEM_MAX, 32)
    SWEEP(512, UNION_SMEM_MAX, 36)
    SWEEP(512, UNION_SMEM_MAX, 40)
    SWEEP(512, UNION_SMEM_MAX, 48)
    SWEEP(512, UNION_SMEM_MAX, 64)
    SWEEP(128, UNION_SMEM_MAX, 40)
    SWEEP(128, UNION_SMEM_MAX, 64)
    SWEEP(128, UNION_SMEM_MAX, 96)
    SWEEP(256, UNION_SMEM_SUM, 48)
    SWEEP(512, UNION_SMEM_SUM, 48)
    SWEEP(128, UNION_SMEM_SUM, 48)
#undef SWEEP
    CK(cudaFree(sink));
    CK(cudaFree(src));
    printf("\nno kernel was launched by this probe\n");
    return 0;
}