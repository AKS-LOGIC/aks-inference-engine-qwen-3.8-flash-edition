// Retired legacy eager C++/CUDA primitives header (retained empty for build.rs rerun tracking).
// All production serving kernels live in pure-Rust SM120a PTX (`rustgpu_sm120a.ptx`, 10 fused_* entries)
// plus the standalone `k1_gather_nvfp4` cubin in `k1_gather.cu`.
#pragma once
