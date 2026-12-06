// M0: what does a grid barrier actually cost on this part, done correctly?
//
// The earlier stream_probe case B measured 1.63 us/barrier with a reset+generation
// counter and a full __threadfence() - the scheme MEGAKERNEL-PLAN.md rule B1
// forbids. Single-launch fusion needs ~360 global sync points per token, so the
// difference between 1.63 us and 0.4 us is the difference between 350 and 405 tok/s.
//
// Variants:
//   naive    reset+generation, atomicAdd + __threadfence      (reproduces B)
//   atom     monotone counter, atom.add.release + ld.acquire  (libcu++ device scope)
//   red      monotone counter, red.release (no return value) + ld.acquire
//   gridsync cooperative groups grid.sync()
//   cluster  cluster.sync() over 4-CTA clusters (local deps only, not a grid barrier)
//
// Every grid is checked for co-residency first (rule B4): a grid barrier with more
// CTAs than the device can schedule deadlocks, so we query occupancy and refuse.
//
// Build: /opt/cuda/bin/nvcc -O3 -arch=sm_120a -o /tmp/barrier_probe barrier_probe.cu
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while(0)

namespace cg = cooperative_groups;
using dev_atomic = cuda::atomic_ref<unsigned, cuda::thread_scope_device>;

#define NBAR 512

// One leader per CTA arrives and waits; __syncthreads orders the rest. The
// pre-barrier syncthreads makes every thread's writes visible to the leader, and
// the release arrival publishes them device-wide.
__device__ __forceinline__ bool leader() {
    return threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0;
}

template <int VARIANT>
__global__ void k_bar(unsigned* cnt, unsigned* gen, unsigned nblk, float* sink) {
    dev_atomic c(*cnt);
    for (unsigned b = 0; b < NBAR; ++b) {
        if (VARIANT == 0) {                       // naive reset + generation
            __syncthreads();
            if (leader()) {
                unsigned g = *gen;
                if (atomicAdd(cnt, 1u) == nblk - 1u) {
                    *cnt = 0u;
                    __threadfence();
                    atomicAdd(gen, 1u);
                } else {
                    while (*(volatile unsigned*)gen == g) __nanosleep(32);
                }
            }
            __syncthreads();
        } else if (VARIANT == 1) {                // monotone, atom.add.release
            __syncthreads();
            if (leader()) {
                c.fetch_add(1u, cuda::memory_order_release);
                unsigned target = (b + 1) * nblk;
                while (c.load(cuda::memory_order_acquire) < target) __nanosleep(32);
            }
            __syncthreads();
        } else if (VARIANT == 2) {                // monotone, red.release (no return)
            __syncthreads();
            if (leader()) {
                asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(cnt), "r"(1u) : "memory");
                unsigned target = (b + 1) * nblk;
                unsigned v;
                do {
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
                    if (v < target) __nanosleep(32);
                } while (v < target);
            }
            __syncthreads();
        } else if (VARIANT == 3) {                // cooperative grid.sync
            cg::grid_group g = cg::this_grid();
            g.sync();
        }
        // trivial payload so the compiler cannot delete the loop
        if (leader()) sink[blockIdx.x] += 1.0f;
    }
}

__global__ void __cluster_dims__(4, 1, 1) k_cluster(float* sink) {
    cg::cluster_group cl = cg::this_cluster();
    for (unsigned b = 0; b < NBAR; ++b) {
        cl.sync();
        if (leader()) sink[blockIdx.x] += 1.0f;
    }
}

// Correctness: CTA i writes its id, barriers, then reads CTA (i+1)%nblk's slot.
// A barrier that does not actually publish writes fails this.
__global__ void k_check(unsigned* cnt, unsigned* slots, unsigned nblk, unsigned* err) {
    dev_atomic c(*cnt);
    for (unsigned b = 0; b < 64; ++b) {
        if (leader()) slots[blockIdx.x] = b + 1;
    __syncthreads();
    if (leader()) {
        c.fetch_add(1u, cuda::memory_order_release);
        unsigned target = (b + 1) * nblk;
        while (c.load(cuda::memory_order_acquire) < target) __nanosleep(32);
    }
    __syncthreads();
        if (leader()) {
            unsigned want = b + 1;
            unsigned got = slots[(blockIdx.x + 1) % nblk];
            if (got != want) atomicAdd(err, 1u);
        }
    }
}

static int max_resident(const void* fn, int block, int smem) {
    int per_sm = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, fn, block, smem));
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    return per_sm * sms;
}

int main(int argc, char** argv) {
    int sms = 0, clk = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, 0));
    printf("SMs=%d  clock=%.2f GHz  barriers/launch=%d\n", sms, clk / 1e6, NBAR);

    unsigned *cnt, *gen, *slots, *err;
    float* sink;
    CK(cudaMalloc(&cnt, 4)); CK(cudaMalloc(&gen, 4));
    CK(cudaMalloc(&slots, 8192 * 4)); CK(cudaMalloc(&err, 4));
    CK(cudaMalloc(&sink, 8192 * 4));

    const char* names[] = { "naive reset+gen+fence", "monotone atom.release", "monotone red.release",
                            "cg grid.sync", "cluster.sync (4 CTAs)" };
    void* fns[] = { (void*)k_bar<0>, (void*)k_bar<1>, (void*)k_bar<2>, (void*)k_bar<3>, (void*)k_cluster };

    for (int v = 0; v < 5; ++v) {
        for (int block : { 256, 512 }) {
            int resident = max_resident(fns[v], block, 0);
            for (int grid : { sms, 2 * sms, 4 * sms }) {
                if (v == 4 && grid % 4) continue;
                if (grid > resident) {
                    printf("%-24s block=%3d grid=%4d  SKIP (max co-resident %d)\n",
                           names[v], block, grid, resident);
                    continue;
                }
                CK(cudaMemset(cnt, 0, 4)); CK(cudaMemset(gen, 0, 4));
                CK(cudaMemset(sink, 0, 8192 * 4));
                cudaEvent_t e0, e1;
                CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                // warmup
                if (v == 3) {
                    void* args[] = { &cnt, &gen, &grid, &sink };
                    CK(cudaLaunchCooperativeKernel(fns[v], grid, block, args, 0, 0));
                } else if (v == 4) {
                    k_cluster<<<grid, block>>>(sink);
                } else {
                    void* args[] = { &cnt, &gen, (unsigned*)&grid, &sink };
                    unsigned g = grid;
                    void* a2[] = { &cnt, &gen, &g, &sink };
                    CK(cudaLaunchKernel(fns[v], grid, block, a2, 0, 0));
                }
                CK(cudaDeviceSynchronize());
                const int REPS = 5;
                double total = 0;
                for (int r = 0; r < REPS; ++r) {
                    CK(cudaMemset(cnt, 0, 4)); CK(cudaMemset(gen, 0, 4));
                    CK(cudaEventRecord(e0));
                    if (v == 3) {
                        unsigned g = grid;
                        void* args[] = { &cnt, &gen, &g, &sink };
                        CK(cudaLaunchCooperativeKernel(fns[v], grid, block, args, 0, 0));
                    } else if (v == 4) {
                        k_cluster<<<grid, block>>>(sink);
                    } else {
                        unsigned g = grid;
                        void* args[] = { &cnt, &gen, &g, &sink };
                        CK(cudaLaunchKernel(fns[v], grid, block, args, 0, 0));
                    }
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    total += ms;
                }
                double us = total * 1000.0 / (REPS * NBAR);
                printf("%-24s block=%3d grid=%4d  %7.3f us/barrier   (%d reps)\n",
                       names[v], block, grid, us, REPS);
                CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
        }
    }

    // correctness of the monotone release/acquire barrier
    for (int grid : { sms, 2 * sms }) {
        CK(cudaMemset(cnt, 0, 4)); CK(cudaMemset(err, 0, 4)); CK(cudaMemset(slots, 0, 8192 * 4));
        k_check<<<grid, 256>>>(cnt, slots, grid, err);
        CK(cudaDeviceSynchronize());
        unsigned e = 0;
        CK(cudaMemcpy(&e, err, 4, cudaMemcpyDeviceToHost));
        printf("correctness grid=%d: %u ordering violations %s\n", grid, e, e ? "FAIL" : "PASS");
    }
    return 0;
}
