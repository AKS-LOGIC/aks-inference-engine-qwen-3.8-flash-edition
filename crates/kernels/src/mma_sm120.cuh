// SM120 block-scaled MMA wrappers for AKS (`k1_gather.cu`).
//
// Derivative of ninfer `src/ops/common/cuda/mma.cuh` (Apache-2.0, Copyright (c) ninfer
// authors) — reduced to NVFP4 (UE4M3 scale per 16) block-scaled MMA + `ldmatrix.x4`
// required by `k1_gather_nvfp4`, emitting SASS `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`.
#pragma once
#include <cstdint>

namespace aks {

// NVFP4 x NVFP4, UE4M3 scale per 16 weights: the expert GEMV path (gate/up/down slices).
__device__ __forceinline__ void mma_nvfp4_e4m3(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kBlockId = 0, kThreadId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
          "h"(kBlockId), "h"(kThreadId), "r"(sfb), "h"(kBlockId), "h"(kThreadId));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

}  // namespace aks
