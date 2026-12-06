// Why does the decode pass average 768 GB/s when isolated kernels reach 1632?
// Two competing explanations, and they call for opposite fixes:
//
//   (H1) not enough bytes in flight -> fix with async prefetch / more MLP
//   (H2) stages too short to reach steady state -> fix by merging stages, not
//        by changing the load instruction
//
// This sweeps read size x grid x mechanism on the SAME bytes so the two can be
// separated. If small reads stay far below ceiling no matter how many loads are
// in flight, H2 holds and per-stage load tuning is a dead end. If cp.async/TMA
// closes the gap at fixed size, H1 holds.
//
// Mechanisms, all reading identical bytes:
//   ldg      direct __ldg float4, 1 load in flight per thread (our GEMV form)
//   ldg8     8 independent float4 loads in flight per thread
//   v8       256-bit ld.global.v8.b32 (Blackwell LDG.E.256; TileRT uses ENL2.256)
//   cpasync  cp.async.cg 16B global->shared, 4-stage pipeline (TileRT LDGSTS.BYPASS.128)
//   bulk     cp.async.bulk 1D global->shared + mbarrier (TileRT UBLKCP.S.G)
//
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/prefetch_bw prefetch_bw.cu
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

__global__ void k_ramp(const float4* __restrict__ a, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t s = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0,0,0,0);
    for (; i < n; i += s) { float4 v = a[i]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; }
    if (acc.x == 12345.678f) ((float4*)a)[0] = acc;
}

// ---- direct loads -------------------------------------------------------
template <int UNROLL>
__global__ void k_ldg(const float4* __restrict__ p, size_t n4, float* out) {
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float4 a = make_float4(0,0,0,0);
    if (UNROLL == 1) {
        for (; i < n4; i += stride) { float4 v = __ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    } else {
        for (; i + (UNROLL-1)*stride < n4; i += UNROLL*stride) {
            float4 v[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) v[u] = __ldg(p + i + u*stride);
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) { a.x+=v[u].x; a.y+=v[u].y; a.z+=v[u].z; a.w+=v[u].w; }
        }
        for (; i < n4; i += stride) { float4 v = __ldg(p+i); a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w; }
    }
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// ---- 256-bit loads ------------------------------------------------------
__global__ void k_v8(const uint4* __restrict__ p, size_t n8, float* out) {
    // n8 counts 32-byte units. Each thread reads two uint4 = 32 B via v8.b32.
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    float a = 0.f;
    for (; i < n8; i += stride) {
        uint32_t r0,r1,r2,r3,r4,r5,r6,r7;
        const uint32_t* addr = reinterpret_cast<const uint32_t*>(p + i*2);
        asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3),"=r"(r4),"=r"(r5),"=r"(r6),"=r"(r7)
                     : "l"(addr));
        a += __uint_as_float(r0) + __uint_as_float(r3) + __uint_as_float(r7);
    }
    if (a == 12345.678f) *out = a;
}

// ---- cp.async 4-stage pipeline -----------------------------------------
#define CA_STAGES 4
#define CA_TILE 256          // float4 per stage per CTA = 4 KB
__global__ void k_cpasync(const float4* __restrict__ p, size_t n4, float* out) {
    __shared__ float4 buf[CA_STAGES][CA_TILE];
    size_t tiles = (n4 + CA_TILE - 1) / CA_TILE;
    size_t stride = gridDim.x;
    float4 a = make_float4(0,0,0,0);
    size_t t = blockIdx.x;
    // prologue: fill the pipeline
    #pragma unroll
    for (int s = 0; s < CA_STAGES; ++s) {
        size_t tt = t + s*stride;
        if (tt < tiles) {
            size_t base = tt*CA_TILE;
            int cnt = (int)min((size_t)CA_TILE, n4 - base);
            for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
                uint32_t sm = __cvta_generic_to_shared(&buf[s][j]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(p+base+j));
            }
        }
        asm volatile("cp.async.commit_group;");
    }
    for (; t < tiles; t += stride) {
        asm volatile("cp.async.wait_group %0;" :: "n"(CA_STAGES-1));
        __syncthreads();
        size_t base = t*CA_TILE;
        int cnt = (int)min((size_t)CA_TILE, n4 - base);
        int s = (int)((t / stride) % CA_STAGES);
        for (int j = threadIdx.x; j < cnt; j += blockDim.x) {
            float4 v = buf[s][j]; a.x+=v.x; a.y+=v.y; a.z+=v.z; a.w+=v.w;
        }
        size_t nt = t + CA_STAGES*stride;
        if (nt < tiles) {
            size_t nb = nt*CA_TILE;
            int nc = (int)min((size_t)CA_TILE, n4 - nb);
            int ns = (int)((nt / stride) % CA_STAGES);
            for (int j = threadIdx.x; j < nc; j += blockDim.x) {
                uint32_t sm = __cvta_generic_to_shared(&buf[ns][j]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(p+nb+j));
            }
        }
        asm volatile("cp.async.commit_group;");
        __syncthreads();
    }
    if (a.x == 12345.678f) *out = a.x+a.y+a.z+a.w;
}

// ---- cp.async.bulk (TMA 1D) + mbarrier ---------------------------------
#define BK_STAGES 4
#define BK_BYTES 16384       // 16 KB per stage per CTA
__global__ void k_bulk(const char* __restrict__ p, size_t nbytes, float* out) {
    extern __shared__ char smem[];
    char* buf = smem;
    uint64_t* mbar = reinterpret_cast<uint64_t*>(smem + BK_STAGES*BK_BYTES);
    size_t tiles = nbytes / BK_BYTES;
    if (threadIdx.x == 0) {
        for (int s = 0; s < BK_STAGES; ++s) {
            uint32_t mb = __cvta_generic_to_shared(mbar+s);
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(mb));
        }
    }
    __syncthreads();
    float a = 0.f;
    size_t stride = gridDim.x;
    if (threadIdx.x == 0) {
        for (int s = 0; s < BK_STAGES; ++s) {
            size_t t = blockIdx.x + s*stride;
            if (t < tiles) {
                uint32_t mb = __cvta_generic_to_shared(mbar+s);
                uint32_t dst = __cvta_generic_to_shared(buf + s*BK_BYTES);
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mb), "r"(BK_BYTES));
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(dst), "l"(p + t*BK_BYTES), "r"(BK_BYTES), "r"(mb));
            }
        }
    }
    for (size_t t = blockIdx.x; t < tiles; t += stride) {
        int s = (int)((t / stride) % BK_STAGES);
        uint32_t mb = __cvta_generic_to_shared(mbar+s);
        if (threadIdx.x == 0) {
            uint32_t ok = 0;
            do {
                asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.b32 %0, 1, 0, p;}"
                             : "=r"(ok) : "r"(mb), "r"((uint32_t)((t/stride/BK_STAGES)&1)));
            } while (!ok);
        }
        __syncthreads();
        const float4* b = reinterpret_cast<const float4*>(buf + s*BK_BYTES);
        for (int j = threadIdx.x; j < BK_BYTES/16; j += blockDim.x) {
            float4 v = b[j]; a += v.x+v.y+v.z+v.w;
        }
        size_t nt = t + BK_STAGES*stride;
        if (threadIdx.x == 0 && nt < tiles) {
            uint32_t dst = __cvta_generic_to_shared(buf + s*BK_BYTES);
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mb), "r"(BK_BYTES));
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(dst), "l"(p + nt*BK_BYTES), "r"(BK_BYTES), "r"(mb));
        }
        __syncthreads();
    }
    if (a == 12345.678f) *out = a;
}

// L2 on this part is large enough to hold every weight tensor smaller than the
// head, so a naive repeat-and-average loop measures L2 bandwidth, not DRAM. The
// real decode pass reads 5.336 GB of distinct weights per token and gets no such
// reuse. Flush before each rep and time only the kernel.
static void* g_flush = nullptr;
static size_t g_flush_n = 0;

__global__ void k_flush(const float4* __restrict__ a, size_t n, float* sink) {
    size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    size_t s = (size_t)gridDim.x*blockDim.x;
    float4 acc = make_float4(0,0,0,0);
    for (; i < n; i += s) { float4 v = a[i]; acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w; }
    if (acc.x == 12345.678f) *sink = acc.x;
}

static double timeit(void (*launch)(const void*, size_t, float*, int, int, cudaStream_t),
                     const void* p, size_t bytes, float* out, int grid, int block, int smem,
                     const void* fn, int reps) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    if (smem > 48*1024) CK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    launch(p, bytes, out, grid, block, s);
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0,e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    double total = 0;
    for (int r=0;r<reps;++r) {
        k_flush<<<188*8,256>>>((const float4*)g_flush, g_flush_n/16, out);
        CK(cudaEventRecord(e0,s));
        launch(p,bytes,out,grid,block,s);
        CK(cudaEventRecord(e1,s));
        CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms,e0,e1));
        total += ms;
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(s);
    return (double)bytes*reps/(total*1e-3)/1e9;   // GB/s
}

int main(int argc, char** argv) {
    int sms=0; CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    const size_t MAXB = 1ull<<30;
    void* raw; CK(cudaMalloc(&raw, MAXB)); CK(cudaMemset(raw,1,MAXB));
    float* out; CK(cudaMalloc(&out,4));
    int l2 = 0; CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, 0));
    g_flush_n = (size_t)l2 * 2;
    CK(cudaMalloc(&g_flush, g_flush_n)); CK(cudaMemset(g_flush, 1, g_flush_n));
    printf("L2 = %.1f MB -> flushing %.1f MB before every timed rep\n", l2/1e6, g_flush_n/1e6);
    // ramp
    for (int i=0;i<40;++i) k_ramp<<<sms*8,256>>>((const float4*)raw, MAXB/16);
    CK(cudaDeviceSynchronize());

    // I07: frozen L10 peak (native_engine.rs FROZEN_PEAK_GB_S); the 1647 GB/s
    // measured stream is retired (91.9085 % of peak) and divides nothing.
    const double CEIL = 1792.0;
    printf("SMs=%d  ceiling=%.0f GB/s (L10 frozen peak; 1647 retired stream = 91.9 %% of it)\n\n", sms, CEIL);
    printf("%-10s %-9s %6s %6s %9s %9s %7s\n","size","mech","grid","block","us/read","GB/s","%ceil");

    std::vector<size_t> sizes = {3379200, 26214400, 104857600, 655360000, 1073741824};
    for (size_t B : sizes) {
        if (B > MAXB) continue;
        size_t n4 = B/16;
        int reps = B > 100000000 ? 10 : 40;
        struct R { std::string nm; double gbs; double us; int grid, block; };
        std::vector<R> rs;
        auto add=[&](const char* nm,double gbs,int grid,int block){ rs.push_back({std::string(nm),gbs,B/gbs/1000.0,grid,block}); };

        for (int grid : {sms, sms*4, sms*16}) {
            double g = timeit([](const void* p,size_t b,float* o,int gr,int bl,cudaStream_t st){
                k_ldg<1><<<gr,bl,0,st>>>((const float4*)p,b/16,o);}, raw,B,out,grid,256,0,(const void*)k_ldg<1>,reps);
            add("ldg1",g,grid,256);
            g = timeit([](const void* p,size_t b,float* o,int gr,int bl,cudaStream_t st){
                k_ldg<8><<<gr,bl,0,st>>>((const float4*)p,b/16,o);}, raw,B,out,grid,256,0,(const void*)k_ldg<8>,reps);
            add("ldg8",g,grid,256);
        }
        {
            double g = timeit([](const void* p,size_t b,float* o,int gr,int bl,cudaStream_t st){
                k_v8<<<gr,bl,0,st>>>((const uint4*)p,b/32,o);}, raw,B,out,sms*8,256,0,(const void*)k_v8,reps);
            add("v8-256b",g,sms*8,256);
        }
        for (int grid : {sms, sms*4}) {
            double g = timeit([](const void* p,size_t b,float* o,int gr,int bl,cudaStream_t st){
                k_cpasync<<<gr,bl,0,st>>>((const float4*)p,b/16,o);}, raw,B,out,grid,256,0,(const void*)k_cpasync,reps);
            add("cp.async4",g,grid,256);
        }
        {
            int smem = BK_STAGES*BK_BYTES + BK_STAGES*8;
            double g = timeit([](const void* p,size_t b,float* o,int gr,int bl,cudaStream_t st){
                k_bulk<<<gr,bl,BK_STAGES*BK_BYTES+BK_STAGES*8,st>>>((const char*)p,b,o);},
                raw,B,out,sms,256,smem,(const void*)k_bulk,reps);
            add("bulkTMA",g,sms,256);
        }
        // report the best of each mechanism at this size
        for (auto& r : rs)
            printf("%-10zu %-9s %6d %6d %9.2f %9.0f %6.1f%%\n", B, r.nm.c_str(), r.grid, r.block,
                   B/r.gbs/1000.0, r.gbs, r.gbs/CEIL*100);
        printf("\n");
    }
    cudaFree(raw); cudaFree(out); cudaFree(g_flush);
    return 0;
}