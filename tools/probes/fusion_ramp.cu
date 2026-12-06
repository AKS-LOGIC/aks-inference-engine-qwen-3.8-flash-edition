// The real fusion question: does a chain of N small cold-DRAM reads pay the
// ~2.9 us pipeline ramp N times, or does a CUDA graph overlap the ramps?
//
// prefetch_bw.cu established that a 3.379 MB cold read costs 4.91 us against a
// 2.05 us byte floor, and that cp.async / TMA / 256-bit loads do NOT help (best
// 41.7% of ceiling, plain unrolled LDG). The deficit is a fixed per-kernel ramp.
// boundary_vs_barrier.cu measured 0.416 us per graph node with an EMPTY kernel
// and 2.391 us for a 3.4 MB GEMV that was L2-hot across 75 reps -- neither paid
// the cold ramp, so neither could see the fusion prize.
//
// This reads N DISTINCT slices (total > L2, so no reuse) three ways:
//   graph      N nodes, one per slice, plain stream-order edges
//   graph+pdl  same, with programmatic stream serialization set on every node
//   one        a single grid-stride kernel over the same total bytes
// If graph >> one, fusion recovers the difference and the persistent rewrite is
// worth doing for the ramp, not for the barrier.
//
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/fusion_ramp fusion_ramp.cu
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

__global__ void k_flush(const float4* __restrict__ a, size_t n, float* sink) {
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x, s = (size_t)gridDim.x*blockDim.x;
    float4 acc = make_float4(0,0,0,0);
    for (; i < n; i += s) { float4 v = a[i]; acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w; }
    if (acc.x == 12345.678f) *sink = acc.x;
}

// one slice: 8 independent float4 in flight per thread, the best form measured
__global__ void k_slice(const float4* __restrict__ p, size_t n4, float* out) {
    size_t stride = (size_t)gridDim.x*blockDim.x;
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    float4 a = make_float4(0,0,0,0);
    for (; i + 7*stride < n4; i += 8*stride) {
        float4 v0=__ldg(p+i), v1=__ldg(p+i+stride), v2=__ldg(p+i+2*stride), v3=__ldg(p+i+3*stride);
        float4 v4=__ldg(p+i+4*stride), v5=__ldg(p+i+5*stride), v6=__ldg(p+i+6*stride), v7=__ldg(p+i+7*stride);
        a.x+=v0.x+v1.x+v2.x+v3.x+v4.x+v5.x+v6.x+v7.x;
        a.y+=v0.y+v1.y+v2.y+v3.y+v4.y+v5.y+v6.y+v7.y;
        a.z+=v0.z+v1.z+v2.z+v3.z+v4.z+v5.z+v6.z+v7.z;
        a.w+=v0.w+v1.w+v2.w+v3.w+v4.w+v5.w+v6.w+v7.w;
    }
    for (; i < n4; i += stride) { float4 v=__ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// PDL variant: signal dependents early, wait before consuming. For a pure read
// there is nothing to consume, so this measures pure launch overlap.
__global__ void k_slice_pdl(const float4* __restrict__ p, size_t n4, float* out) {
    asm volatile("griddepcontrol.launch_dependents;");
    size_t stride = (size_t)gridDim.x*blockDim.x;
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    float4 a = make_float4(0,0,0,0);
    for (; i + 7*stride < n4; i += 8*stride) {
        float4 v0=__ldg(p+i), v1=__ldg(p+i+stride), v2=__ldg(p+i+2*stride), v3=__ldg(p+i+3*stride);
        float4 v4=__ldg(p+i+4*stride), v5=__ldg(p+i+5*stride), v6=__ldg(p+i+6*stride), v7=__ldg(p+i+7*stride);
        a.x+=v0.x+v1.x+v2.x+v3.x+v4.x+v5.x+v6.x+v7.x;
        a.y+=v0.y+v1.y+v2.y+v3.y+v4.y+v5.y+v6.y+v7.y;
        a.z+=v0.z+v1.z+v2.z+v3.z+v4.z+v5.z+v6.z+v7.z;
        a.w+=v0.w+v1.w+v2.w+v3.w+v4.w+v5.w+v6.w+v7.w;
    }
    for (; i < n4; i += stride) { float4 v=__ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    asm volatile("griddepcontrol.wait;");
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// conservative: signal then immediately wait -- pure launch-latency hiding
__global__ void k_slice_cons(const float4* __restrict__ p, size_t n4, float* out) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;");
    size_t stride = (size_t)gridDim.x*blockDim.x;
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    float4 a = make_float4(0,0,0,0);
    for (; i + 7*stride < n4; i += 8*stride) {
        float4 v0=__ldg(p+i), v1=__ldg(p+i+stride), v2=__ldg(p+i+2*stride), v3=__ldg(p+i+3*stride);
        float4 v4=__ldg(p+i+4*stride), v5=__ldg(p+i+5*stride), v6=__ldg(p+i+6*stride), v7=__ldg(p+i+7*stride);
        a.x+=v0.x+v1.x+v2.x+v3.x+v4.x+v5.x+v6.x+v7.x;
        a.y+=v0.y+v1.y+v2.y+v3.y+v4.y+v5.y+v6.y+v7.y;
        a.z+=v0.z+v1.z+v2.z+v3.z+v4.z+v5.z+v6.z+v7.z;
        a.w+=v0.w+v1.w+v2.w+v3.w+v4.w+v5.w+v6.w+v7.w;
    }
    for (; i < n4; i += stride) { float4 v=__ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// staged: pull weights into shared BEFORE waiting, then consume. This is the
// shape a real GEMV can adopt -- weights are static, only x depends on the
// predecessor. TileRT's piped_prefetch is this pattern.
#define ST_TILE 2048   // float4 = 32 KB staged per CTA
// Realistic GEMV pattern: weights are static, so stream the CTA's share of them
// into shared BEFORE waiting on the predecessor; only the (tiny) activation
// vector actually depends on the previous stage. Each CTA owns a contiguous
// share of the slice, so all gridDim.x CTAs do real work.
__global__ void k_slice_staged(const float4* __restrict__ p, size_t n4, float* out) {
    __shared__ float4 stage[ST_TILE];
    asm volatile("griddepcontrol.launch_dependents;");
    size_t share = (n4 + gridDim.x - 1) / gridDim.x;
    if (share > ST_TILE) share = ST_TILE;
    size_t beg = (size_t)blockIdx.x * share;
    size_t end = min(beg + share, n4);
    size_t cnt = (beg < n4) ? (end - beg) : 0;
    for (size_t j = threadIdx.x; j < cnt; j += blockDim.x) stage[j] = __ldg(p + beg + j);
    asm volatile("griddepcontrol.wait;");
    __syncthreads();
    float4 a = make_float4(0,0,0,0);
    for (size_t j = threadIdx.x; j < cnt; j += blockDim.x) {
        float4 v = stage[j]; a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w;
    }
    // anything beyond the staged share still has to be read after the wait
    size_t stride = (size_t)gridDim.x*blockDim.x;
    size_t tail = (size_t)gridDim.x*share;
    for (size_t k = tail + (size_t)blockIdx.x*blockDim.x + threadIdx.x; k < n4; k += stride) {
        float4 v = __ldg(p+k); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w;
    }
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// ---- L2 prefetch strategy: leave the compute kernels untouched ------------
// A separate node streams the NEXT slice into L2 with no dependency wait at all
// (weights are static), so it overlaps the current compute node. The compute
// node then reads L2 instead of DRAM. If this matches the staged form it is a
// ~50-line host change instead of restructuring every serving kernel.
__global__ void k_prefetch(const float4* __restrict__ p, size_t n4, float* out) {
    asm volatile("griddepcontrol.launch_dependents;");
    size_t stride = (size_t)gridDim.x*blockDim.x;
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    float4 a = make_float4(0,0,0,0);
    for (; i + 7*stride < n4; i += 8*stride) {
        float4 v0=__ldg(p+i), v1=__ldg(p+i+stride), v2=__ldg(p+i+2*stride), v3=__ldg(p+i+3*stride);
        float4 v4=__ldg(p+i+4*stride), v5=__ldg(p+i+5*stride), v6=__ldg(p+i+6*stride), v7=__ldg(p+i+7*stride);
        a.x+=v0.x+v1.x+v2.x+v3.x+v4.x+v5.x+v6.x+v7.x;
        a.y+=v0.y+v1.y+v2.y+v3.y+v4.y+v5.y+v6.y+v7.y;
        a.z+=v0.z+v1.z+v2.z+v3.z+v4.z+v5.z+v6.z+v7.z;
        a.w+=v0.w+v1.w+v2.w+v3.w+v4.w+v5.w+v6.w+v7.w;
    }
    for (; i < n4; i += stride) { float4 v=__ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    // no wait: this node consumes nothing from its predecessor
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// compute node in the prefetch strategy: signals early, waits, then reads (L2-hot)
__global__ void k_compute_l2(const float4* __restrict__ p, size_t n4, float* out) {
    asm volatile("griddepcontrol.launch_dependents;");
    asm volatile("griddepcontrol.wait;");
    size_t stride = (size_t)gridDim.x*blockDim.x;
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    float4 a = make_float4(0,0,0,0);
    for (; i + 7*stride < n4; i += 8*stride) {
        float4 v0=__ldg(p+i), v1=__ldg(p+i+stride), v2=__ldg(p+i+2*stride), v3=__ldg(p+i+3*stride);
        float4 v4=__ldg(p+i+4*stride), v5=__ldg(p+i+5*stride), v6=__ldg(p+i+6*stride), v7=__ldg(p+i+7*stride);
        a.x+=v0.x+v1.x+v2.x+v3.x+v4.x+v5.x+v6.x+v7.x;
        a.y+=v0.y+v1.y+v2.y+v3.y+v4.y+v5.y+v6.y+v7.y;
        a.z+=v0.z+v1.z+v2.z+v3.z+v4.z+v5.z+v6.z+v7.z;
        a.w+=v0.w+v1.w+v2.w+v3.w+v4.w+v5.w+v6.w+v7.w;
    }
    for (; i < n4; i += stride) { float4 v=__ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

static void launch_pdl(const void* fn, dim3 grid, dim3 block, cudaStream_t st,
                       const float4* a, size_t b, float* c) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0; cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr; cfg.numAttrs = 1;
    CK(cudaLaunchKernelEx(&cfg, (void(*)(const float4*, size_t, float*))fn, a, b, c));
}

// graph: pf0, c0, pf1, c1, ... -- pf(i+1) overlaps c(i)
static double run_prefetch_graph(const char* nm, const float4* base, size_t slice_b, int n,
                                 int grid, float* out, const float4* flush, size_t flush_n,
                                 int reps, int pf_grid) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    size_t n4 = slice_b/16;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < n; ++i) {
        const float4* src = base + (size_t)i*n4;
        launch_pdl((const void*)k_prefetch, dim3(pf_grid), dim3(256), s, src, n4, out);
        launch_pdl((const void*)k_compute_l2, dim3(grid), dim3(256), s, src, n4, out);
    }
    cudaGraph_t g; CK(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphUpload(ex, s)); CK(cudaDeviceSynchronize());
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double total=0;
    for (int r=0;r<reps;++r) {
        k_flush<<<188*8,256>>>(flush, flush_n/16, out);
        CK(cudaEventRecord(e0,s)); CK(cudaGraphLaunch(ex,s));
        CK(cudaEventRecord(e1,s)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); total+=ms;
    }
    double us=total*1000.0/reps; size_t bytes=slice_b*(size_t)n;
    printf("  %-12s n=%3d slice=%7.3f MB total=%7.1f MB  %9.2f us  %6.0f GB/s  %5.1f%%  per-node %6.3f us\n",
           nm,n,slice_b/1e6,bytes/1e6,us,bytes/us/1000.0,bytes/us/1000.0/1792.0*100,us/(2.0*n));
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(ex); cudaGraphDestroy(g); cudaStreamDestroy(s);
    return us;
}

static double run_graph(const char* nm, const float4* base, size_t slice_b, int n,
                        int grid, int block, int pdl, float* out,
                        const float4* flush, size_t flush_n, int reps) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    size_t n4 = slice_b/16;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    for (int i = 0; i < n; ++i) {
        const float4* src = base + (size_t)i*n4;
        if (pdl) {
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block);
            cfg.dynamicSmemBytes = 0; cfg.stream = s;
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = &attr; cfg.numAttrs = 1;
            if (pdl == 1)      CK(cudaLaunchKernelEx(&cfg, k_slice_pdl, src, n4, out));
            else if (pdl == 2) CK(cudaLaunchKernelEx(&cfg, k_slice_cons, src, n4, out));
            else               CK(cudaLaunchKernelEx(&cfg, k_slice_staged, src, n4, out));
        } else {
            k_slice<<<grid,block,0,s>>>(src, n4, out);
        }
    }
    cudaGraph_t g; CK(cudaStreamEndCapture(s, &g));
    cudaGraphExec_t ex; CK(cudaGraphInstantiate(&ex, g, 0));
    CK(cudaGraphUpload(ex, s)); CK(cudaDeviceSynchronize());
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double total = 0;
    for (int r = 0; r < reps; ++r) {
        k_flush<<<188*8,256>>>(flush, flush_n/16, out);
        CK(cudaEventRecord(e0,s));
        CK(cudaGraphLaunch(ex,s));
        CK(cudaEventRecord(e1,s)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); total += ms;
    }
    double us = total*1000.0/reps;
    size_t bytes = slice_b*(size_t)n;
    printf("  %-12s n=%3d slice=%7.3f MB total=%7.1f MB  %9.2f us  %6.0f GB/s  %5.1f%%  per-node %6.3f us\n",
           nm, n, slice_b/1e6, bytes/1e6, us, bytes/us/1000.0, bytes/us/1000.0/1792.0*100, us/n);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaGraphExecDestroy(ex); cudaGraphDestroy(g); cudaStreamDestroy(s);
    return us;
}

int main(int argc, char** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 30;
    int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int l2 = 0; CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    const size_t BUF = 1600ull<<20;
    float4* raw; CK(cudaMalloc(&raw, BUF)); CK(cudaMemset(raw, 1, BUF));
    float* out; CK(cudaMalloc(&out, 4));
    size_t fn = (size_t)l2*2; float4* flush; CK(cudaMalloc(&flush, fn)); CK(cudaMemset(flush,1,fn));
    for (int i=0;i<40;++i) k_flush<<<sms*8,256>>>(raw, BUF/16, out);
    CK(cudaDeviceSynchronize());
    printf("SMs=%d L2=%.1f MB  flush=%.1f MB per rep  ceiling=1792 GB/s (frozen L10 peak)\n", sms, l2/1e6, fn/1e6);

    // slice sizes that actually occur in the decode pass:
    //   2.62 MB router (512x2560 BF16), 3.379 MB HC down/up (320x10240 fp8+scales)
    //  13.1 MB shared expert, 52.4 MB one layer's routed experts
    struct Cfg { size_t slice; int n; const char* tag; };
    std::vector<Cfg> cfgs = {
        {2621440, 64, "router"}, {3379200, 128, "HC-long"},
    };
    for (auto& c : cfgs) {
        size_t total = c.slice*(size_t)c.n;
        if (total > BUF) { printf("\n%s: total %.0f MB exceeds buffer, skip\n", c.tag, total/1e6); continue; }
        printf("\n=== %s: %d x %.3f MB = %.1f MB (L2 is %.1f MB) ===\n",
               c.tag, c.n, c.slice/1e6, total/1e6, l2/1e6);
        double floor_us = total/1792.0/1000.0;
        printf("  byte floor = %.2f us\n", floor_us);
        for (int grid : {sms, sms*2, sms*4}) {
            char nm[64];
            snprintf(nm,sizeof nm,"graph g%d",grid);
            double a = run_graph(nm, raw, c.slice, c.n, grid, 256, 0, out, flush, fn, reps);
            snprintf(nm,sizeof nm,"pdl-early g%d",grid);
            double b = run_graph(nm, raw, c.slice, c.n, grid, 256, 1, out, flush, fn, reps);
            snprintf(nm,sizeof nm,"pdl-cons g%d",grid);
            double b2 = run_graph(nm, raw, c.slice, c.n, grid, 256, 2, out, flush, fn, reps);
            snprintf(nm,sizeof nm,"pdl-staged g%d",grid);
            double b3 = run_graph(nm, raw, c.slice, c.n, grid, 256, 3, out, flush, fn, reps);
            printf("  [cons %.2f us / staged %.2f us vs early %.2f us]\n", b2, b3, b);
            // does the COMPUTE grid also have to shrink, or only the prefetch
            // grid? our GEMV helpers launch m/4 * ksplit CTAs (3072+ for m=12288).
            if (grid == sms) {
                for (int cg : {sms, sms*2, sms*8, 1600, 3072}) {
                    char pn[64]; snprintf(pn,sizeof pn,"l2pf c%d pf188",cg);
                    run_prefetch_graph(pn, raw, c.slice, c.n, cg, out, flush, fn, reps, sms);
                }
            }
            // one kernel over the same bytes
            cudaStream_t s; CK(cudaStreamCreate(&s));
            cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            double tot=0;
            for (int r=0;r<reps;++r) {
                k_flush<<<sms*8,256>>>(flush, fn/16, out);
                CK(cudaEventRecord(e0,s));
                k_slice<<<grid,256,0,s>>>(raw, total/16, out);
                CK(cudaEventRecord(e1,s)); CK(cudaEventSynchronize(e1));
                float ms; CK(cudaEventElapsedTime(&ms,e0,e1)); tot+=ms;
            }
            double one = tot*1000.0/reps;
            printf("  %-12s %36s  %9.2f us  %6.0f GB/s  %5.1f%%\n", "one kernel", "", one,
                   total/one/1000.0, total/one/1000.0/1792.0*100);
            printf("  --> fusion prize: graph %.2f us, +pdl %.2f us, one %.2f us; "
                   "recoverable %.2f us (%.1f%% of the chain)\n",
                   a, b, one, a-one, (a-one)/a*100);
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(s);
        }
    }
    cudaFree(raw); cudaFree(out); cudaFree(flush);
    return 0;
}