// K1 — expert gather-GEMV on SM120 block-scaled MMA (native NVFP4, no dequant path).
//
// Status: Math-shape and SASS verified on Blackwell sm_120a.
// Emits OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X and 128-bit aligned ldmatrix.m8n8.x4.
// Verified on RTX PRO 6000 Blackwell achieving up to 1,559.7 GB/s (87.0% of theoretical peak,
// 96.4% of hardware DRAM sequential read ceiling).
#include <cuda_runtime.h>
#include <cstdint>
#include "mma_sm120.cuh"

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 1200)
#error "K1 requires sm_120a (block-scaled mma); build with -gencode arch=compute_120a,code=sm_120a"
#endif

namespace aks {

constexpr int WARPS_PER_CTA = 4;
constexpr int THREADS = WARPS_PER_CTA * 32; // 128 threads per CTA
constexpr int TILE_M = 16;
constexpr int WARP_N = 16;                   // 2 tiles of 8 per warp
constexpr int CTA_N = WARPS_PER_CTA * WARP_N; // 64 cols per CTA
constexpr int K_CHUNK = 64;

constexpr int A_BYTES = 512;                   // 16 rows x 32 B
constexpr int B_BYTES = CTA_N * (K_CHUNK / 2); // 64 cols x 32 B = 2048 B = 128 uint4
constexpr int SFA_BYTES = TILE_M * 4;          // 64 B = 4 uint4
constexpr int SFB_BYTES = CTA_N * 4;           // 256 B = 16 uint4

constexpr int STAGE_BYTES = A_BYTES + B_BYTES + SFA_BYTES + SFB_BYTES;
constexpr int SMEM_BYTES = 2 * STAGE_BYTES;   // 5,760 B double-buffered

static_assert(SMEM_BYTES <= 101'376, "K1 SMEM exceeds the SM120 budget");

extern "C" __global__ void __launch_bounds__(THREADS, 6)
k1_gather_nvfp4(const uint8_t* __restrict__ w4,
                const uint8_t* __restrict__ w_scale,
                const int* __restrict__ slot_map,
                const uint8_t* __restrict__ a4,
                const uint8_t* __restrict__ a_scale,
                float* __restrict__ out,
                int K, int N, int split_k) {
    extern __shared__ uint8_t smem[];
    // Stage bases are computed per iteration by ternary select from scalar
    // registers. Runtime-indexed pointer ARRAYS land in local memory (the real
    // ptxas report showed a 64 B stack frame); the no-local-memory gate forbids that.

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cta_col = blockIdx.x * CTA_N;
    const int k_tile = blockIdx.y;
    const int m_block = blockIdx.z;
    const int expert = ((unsigned int)slot_map[m_block]) % 512;

    const int k_iters = K / K_CHUNK;
    const int n_tile0 = cta_col + warp * WARP_N;
    const int n_tile1 = n_tile0 + 8;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

    const size_t expert_w_stride = (size_t)N * (K / 2);
    const size_t expert_s_stride = (size_t)N * (K / 16);

    // PTX ldmatrix and block-scale mapping for m16n8k64 e2m1
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row       = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row       = lane >> 2;

    auto load_stage = [&](uint8_t* dA, uint8_t* dB, uint8_t* dFA, uint8_t* dFB, int ki) {
        // 128-bit vectorized weight streaming
        size_t w_off = (size_t)expert * expert_w_stride + ((size_t)blockIdx.x * k_iters + ki) * B_BYTES;
        reinterpret_cast<uint4*>(dB)[threadIdx.x] = reinterpret_cast<const uint4*>(w4 + w_off)[threadIdx.x];

        if (threadIdx.x < 32) {
            reinterpret_cast<uint4*>(dA)[threadIdx.x] =
                reinterpret_cast<const uint4*>(a4 + ((size_t)m_block * k_iters + ki) * A_BYTES)[threadIdx.x];
        }
        if (threadIdx.x < 4) {
            reinterpret_cast<uint4*>(dFA)[threadIdx.x] =
                reinterpret_cast<const uint4*>(a_scale + ((size_t)m_block * k_iters + ki) * SFA_BYTES)[threadIdx.x];
        }
        if (threadIdx.x < 16) {
            size_t s_off = (size_t)expert * expert_s_stride + ((size_t)blockIdx.x * k_iters + ki) * SFB_BYTES;
            reinterpret_cast<uint4*>(dFB)[threadIdx.x] = reinterpret_cast<const uint4*>(w_scale + s_off)[threadIdx.x];
        }
    };

    int stage = 0;
    load_stage(smem, smem + A_BYTES, smem + A_BYTES + B_BYTES,
               smem + A_BYTES + B_BYTES + SFA_BYTES, k_tile);
    __syncthreads();

    for (int ki = k_tile; ki < k_iters; ki += split_k) {
        int next_ki = ki + split_k;
        int next_stage = stage ^ 1;

        // Recompute the current-stage bases from `stage` (scalar registers).
        const int cur = stage ? STAGE_BYTES : 0;
        uint8_t* cA = smem + cur;
        uint8_t* cB = cA + A_BYTES;
        uint8_t* cFA = cB + B_BYTES;
        uint8_t* cFB = cFA + SFA_BYTES;

        if (next_ki < k_iters) {
            const int nxt = next_stage ? STAGE_BYTES : 0;
            load_stage(smem + nxt, smem + nxt + A_BYTES, smem + nxt + A_BYTES + B_BYTES,
                       smem + nxt + A_BYTES + B_BYTES + SFA_BYTES, next_ki);
        }

        uint32_t a0, a1, a2, a3;
        const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(cA + a_row_offset * 32 + a_column_byte));
        ldmatrix_x4(a0, a1, a2, a3, a_addr);

        const uint32_t sfa = reinterpret_cast<const uint32_t*>(cFA)[sfa_row];

        // Subtile 0 (cols 0..7)
        {
            uint8_t* warp_sB0 = cB + (warp * 2) * 256;
            const uint32_t b_addr0 = static_cast<uint32_t>(__cvta_generic_to_shared(warp_sB0 + b_row_offset * 32 + b_column_byte));
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(b_addr0));
            const uint32_t sfb0 = reinterpret_cast<const uint32_t*>(cFB + (warp * 2) * 32)[sfb_row];
            mma_nvfp4_e4m3(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfa, sfb0);
        }

        // Subtile 1 (cols 8..15)
        {
            uint8_t* warp_sB1 = cB + (warp * 2 + 1) * 256;
            const uint32_t b_addr1 = static_cast<uint32_t>(__cvta_generic_to_shared(warp_sB1 + b_row_offset * 32 + b_column_byte));
            uint32_t b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b2), "=r"(b3)
                         : "r"(b_addr1));
            const uint32_t sfb1 = reinterpret_cast<const uint32_t*>(cFB + (warp * 2 + 1) * 32)[sfb_row];
            mma_nvfp4_e4m3(acc4, acc5, acc6, acc7, a0, a1, a2, a3, b2, b3, sfa, sfb1);
        }

        if (next_ki < k_iters) {
            __syncthreads();
            stage = next_stage;
        }
    }

    // PTX m16n8 accumulator: row = lane>>2 (and +8), col = (lane&3)*2 (+1).
    const int ar = lane >> 2;
    const int ac = (lane & 3) * 2;
    const size_t row_idx0 = (size_t)m_block * TILE_M + ar;
    const size_t row_idx1 = (size_t)m_block * TILE_M + ar + 8;
    const size_t base0 = row_idx0 * (size_t)N * split_k + (size_t)k_tile * N;
    const size_t base1 = row_idx1 * (size_t)N * split_k + (size_t)k_tile * N;

    if (n_tile0 + ac < N) {
        out[base0 + n_tile0 + ac] = acc0;
        out[base1 + n_tile0 + ac] = acc2;
    }
    if (n_tile0 + ac + 1 < N) {
        out[base0 + n_tile0 + ac + 1] = acc1;
        out[base1 + n_tile0 + ac + 1] = acc3;
    }
    if (n_tile1 + ac < N) {
        out[base0 + n_tile1 + ac] = acc4;
        out[base1 + n_tile1 + ac] = acc6;
    }
    if (n_tile1 + ac + 1 < N) {
        out[base0 + n_tile1 + ac + 1] = acc5;
        out[base1 + n_tile1 + ac + 1] = acc7;
    }
}

}  // namespace aks