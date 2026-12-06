// AKS Rust GPU kernels — pure-Rust source compiled to sm_120a PTX by cuda-oxide.
//
// Entry names and parameter lists mirror the CUDA kernels in
// `crates/kernels/src/native_primitives.cuh` so the engine can load this PTX
// with cudarc and launch it through the same call sites. The host binary below
// is a numeric self-test: every kernel is checked against a CPU reference
// before the PTX is admitted into the serving path.

#![allow(static_mut_refs)]
#![allow(unsafe_op_in_unsafe_fn)]

use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{kernel, launch_bounds, ptx_asm, shared, thread, warp, SharedArray};
use cuda_host::cuda_module;

#[inline(always)]
pub(crate) fn bf16_at(p: *const u8, i: usize) -> f32 {
    unsafe {
        let bits = *(p.add(i * 2) as *const u16) as u32;
        f32::from_bits(bits << 16)
    }
}

/// Round an f32 to the nearest bf16 (round-to-nearest-even, matching IEEE).
/// Returns the upper 16 bits of the f32 encoding, suitable for storage as u16.
#[inline(always)]
pub(crate) fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    // Round to nearest even: add the rounding bias (0x7FFF) plus the tie-break
    // bit (bit 16 of the original) so that ties round to even.
    let rounded = bits + 0x7FFF_u32 + ((bits >> 16) & 1);
    (rounded >> 16) as u16
}

#[inline(always)]
pub(crate) fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let e = ((b >> 3) & 0xF) as u32;
    let m = (b & 7) as f32;
    let v = if e == 0 {
        (m / 8.0) * f32::from_bits(121u32 << 23) // 2^-6
    } else {
        (1.0 + m / 8.0) * f32::from_bits((e + 120) << 23) // 2^(e-7)
    };
    sign * v
}

/// UE8M0 scale byte -> its exact power of two, 2^(b-127).
///
/// `f32::powi` is NOT a shift here: ptxas inlines it as a data-dependent
/// repeated-squaring loop, so the K8V4 attention readers carried a per-position
/// `shr`/`mul.rn`/`bra` ladder inside their scan (946 PTX lines and 10+10
/// ld/st.local spills, against 369 lines and none for the f32 twin, which needs
/// no scale). The engine's own host references already use this form
/// (`f32::from_bits(code << 23)`, see the gemv_nvfp4 test), so kernel and test
/// agreed on the number while disagreeing on how to get it. `k8v0_pow_exact`
/// proves the two forms are bitwise equal for all 256 codes on the device.
#[inline(always)]
pub(crate) fn e8m0_to_f32(b: u8) -> f32 {
    // b == 0 is the reserved code e8m0_for emits for an all-zero group. It means
    // 2^-127, which is subnormal: mantissa bit 22, not an exponent field of 0
    // (that would be +0.0).
    if b == 0 { f32::from_bits(1u32 << 22) } else { f32::from_bits((b as u32) << 23) }
}

#[inline(always)]
fn enc_e4m3(v: f32) -> u8 {
    if v <= 0.0 { return 0; }
    let b = v.to_bits();
    let mut e = ((b >> 23) & 0xFF) as i32 - 127;
    let mant = (b & 0x7F_FFFF) as f32 / 8388608.0;
    let mut m3 = (mant * 8.0 + 0.5) as i32;
    if m3 >= 8 { e += 1; m3 = 0; }
    if e < -6 { return 0; }
    if e < -5 {
        let mm = (v * (1.0 / f32::from_bits(121u32 << 23)) * 8.0 + 0.5) as i32;
        return (if mm > 7 { 7 } else { mm }) as u8;
    }
    let ee = if e + 7 > 15 { 15 } else { e + 7 };
    let byte = ((ee as u32) << 3) | (m3 as u32 & 7);
    // E4M3 0x7F is NaN, not a large number: saturate to the largest finite
    // value (448). Without this an overflowing block scale poisons every dot
    // product that reads it with NaN instead of clipping.
    if byte >= 0x7F { 0x7E } else { byte as u8 }
}

#[inline(always)]
fn q_e2m1_dev(v: f32) -> u8 {
    // Exact nearest-E2M1 quantization over [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    // (ties to smaller magnitude, a >= 1e30 or NaN -> code 0, sign bit from v < 0.0).
    // Branch-free threshold chain: zero `[f32; 8]` array, zero loop, 1 scratch GPR.
    let a = if v < 0.0 { -v } else { v };
    let mut bi = 0u32;
    if a > 0.25f32 { bi = 1; }
    if a > 0.75f32 { bi = 2; }
    if a > 1.25f32 { bi = 3; }
    if a > 1.75f32 { bi = 4; }
    if a > 2.5f32 { bi = 5; }
    if a > 3.5f32 { bi = 6; }
    if a > 5.0f32 { bi = 7; }
    if !(a < 1e30f32) { bi = 0; }
    if v < 0.0 { bi |= 8; }
    bi as u8
}


#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}


#[cuda_module]
mod kernels {
    use super::*;

    pub mod fused;
    pub mod fused_st_embed;
    pub mod fused_st_hc_norm;
    pub mod fused_st_hc_down;
    pub mod fused_st_hc_up;
    pub mod fused_st_gdn_multi;
    pub mod fused_st_gdn_conv;
    pub mod fused_st_gdn_hist;
    pub mod fused_st_gdn_l2;
    pub mod fused_st_gdn_step;
    pub mod fused_st_qsa_q;
    pub mod fused_st_qsa_kv;
    pub mod fused_st_qsa_prep;
    pub mod fused_st_attn_part;
    pub mod fused_st_attn_merge;
    pub mod fused_st_out_proj;
    pub mod fused_st_moe_router;
    pub mod fused_st_moe_gu;
    pub mod fused_st_moe_down;
    pub mod fused_st_sample;
    pub mod fused_st_ple_gather;
    pub mod fused_st_ple_key;
    pub mod fused_st_ple_value;
    pub mod fused_st_ple_gate;
    pub mod fused_st_ple_conv;
    pub mod fused_st_combine_mega;
    pub mod fused_st_moe_gateup;
    pub mod fused_st_silu_scale;
    pub mod fused_st_collapse;
    pub mod fused_st_lm_reduce;
    pub mod fused_st_moe_shdown;
    pub mod fused_st_quant_shared;
    pub mod fused_draft;
    pub mod fused_st_dq_tap_proj;
    pub mod fused_st_dq_rmsnorm;
    pub mod fused_st_dq_final_norm;
    pub mod fused_st_dq_conv2_step;
    pub mod fused_st_dq_block_attn_dev;
    pub mod fused_st_dq_qkv_prep_dev;
    pub mod fused_st_dq_out_proj;
    pub mod fused_st_dq_mlp_swiglu;
    pub mod fused_st_dq_tap_hc_mean_batch;
    pub mod fused_st_dq_kv_prep_bf16;
    pub mod fused_st_dq_embed_batch;
    pub mod fused_st_dq_lm_head;

    /// Pure GDN geometry constants shared by `fused_st_gdn_*` (dead eager `gdn_prefill.rs` removed).
    pub mod gdn_prefill {
        pub const GDN_NUM_V_HEADS: usize = 48;
        pub const GDN_NUM_QK_HEADS: usize = 16;
        pub const GDN_HEAD_DIM: usize = 128;
        pub const GDN_Q_SCALE: f32 = 0.08838834764; // 1 / sqrt(128)
        pub const GDN_NORM_EPS: f32 = 1e-6;
    }

    /// Pure QSA K8V4 descriptor slot constants shared by `fused_st_qsa_prep` / `fused_st_attn_part`
    /// (dead eager `qsa_kv.rs` removed).
    pub mod qsa_kv {
        pub const MG_D_KCODE: u32 = 88;
        pub const MG_D_KSCALE: u32 = 89;
        pub const MG_D_VCODE: u32 = 90;
        pub const MG_D_VSCALE: u32 = 91;
    }

    /// Pure MXFP8 E4M3/UE8M0 quantization helpers shared by `fused_st_*`
    /// (dead eager `prompt_mma.rs` removed).
    pub mod prompt_mma {
        use cuda_device::ptx_asm;

        pub const PM_QUANT_THREADS: u32 = 256;

        #[inline(always)]
        pub fn pm_ue8m0_for_e4m3(amax: f32) -> u8 {
            if amax <= 0.0 {
                return 127;
            }
            let d = amax * (1.0f32 / 448.0f32);
            if d <= f32::from_bits(1u32 << 23) {
                return 1;
            }
            let bits = d.to_bits();
            let exp = bits.wrapping_add(0x7F_FFFF) >> 23;
            if exp < 1 {
                1
            } else if exp > 254 {
                254
            } else {
                exp as u8
            }
        }

        #[inline(always)]
        pub fn pm_ue8m0_inv(sb: u8) -> f32 {
            if sb == 254 {
                f32::from_bits(1u32 << 22)
            } else {
                f32::from_bits((254u32 - sb as u32) << 23)
            }
        }

        #[inline(always)]
        pub unsafe fn pm_cvt_e4m3x2(lo: f32, hi: f32) -> u16 {
            let out: u16;
            unsafe {
                ptx_asm!(
                    "cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;",
                    out("=h") out,
                    in("f") lo,
                    in("f") hi,
                );
            }
            out
        }
    }

    /// Pure DFlash2 architectural constants & RoPE table shared by `fused_st_dq_*`
    /// (dead eager `dflash2.rs` kernels removed).
    pub mod dflash2 {
        // Architectural constants for incoai/Qwen3.8-Flash-Next-DFlash2
        pub const DFLASH2_NUM_LAYERS: usize = 5;
        pub const DFLASH2_HIDDEN_SIZE: usize = 2560;
        pub const DFLASH2_NUM_Q_HEADS: usize = 32;
        pub const DFLASH2_NUM_KV_HEADS: usize = 8;
        pub const DFLASH2_HEAD_DIM: usize = 128;
        pub const DFLASH2_Q_DIM: usize = 4096;          // 32 * 128
        pub const DFLASH2_KV_DIM: usize = 1024;         // 8 * 128
        pub const DFLASH2_GQA_RATIO: usize = 4;         // 32 / 8
        pub const DFLASH2_NUM_TAPS: usize = 5;          // layers [5, 15, 25, 35, 45]
        pub const DFLASH2_FEATURE_DIM: usize = 12800;   // 5 * 2560
        pub const DFLASH2_CONV_KERNEL_SIZE: usize = 2;  // 2 taps
        pub const DFLASH2_CONV_GROUP_SIZE: usize = 16;
        pub const DFLASH2_CONV_NUM_GROUPS: usize = 160; // 2560 / 16
        pub const DFLASH2_CONV_PROJ_DIM: usize = 640;   // 2 * 2 * 160
        pub const DFLASH2_SLIDING_WINDOW: usize = 2048;
        pub const DFLASH2_MASK_TOKEN_ID: u32 = 248077;
        pub const DFLASH2_SELECTOR_RANK: usize = 256;
        pub const DFLASH2_SELECTOR_TOP_K: usize = 16;
        pub const DFLASH2_VOCAB_SIZE: usize = 248320;

        // ==== K09 (FANOUT-STACK-109): device-side proposal-head + sampling geometry pins ====
        // The host mirrors of these facts already refuse at compile time
        // (`crates/engine/src/spec_proposal.rs:2215`, `crates/engine/src/dflash2_serve.rs:256`,
        // landed at 0178da8). This block is the other half of the same law, on the device:
        // rustgpu is NOT in the cargo workspace, so nothing here is seen by `cargo check` —
        // only `tools/build-rustgpu.sh` compiles it — and the ONE file the drafter geometry
        // lives in must police itself. Every gate is a module-scope `const _: () = assert!…`
        // (build error, never a runtime debug_assert, never a warning), and every relation
        // is DERIVED from the typed constants, so retyping one side cannot silently keep
        // the other stale. The casts are parenthesised deliberately: `X as usize < Y` inside
        // a macro argument is a parse error (`<` reads as generic args on `usize`) — the
        // exact defect class K09's `02-fix-cast-comparison-parse.patch` closed host-side.

        /// Checkpoint `block_size` (drafter authority, FANOUT-STACK-109 §1: `block_size 8`).
        /// Mirrors host `dflash2_serve::MAX_BLOCK_SIZE` and the `B (4..8)` round-width
        /// comments on this file's conv / block-attention port signatures.
        pub const DFLASH2_DRAFT_BLOCK_SIZE: usize = 8;

        const _: () = assert!(DFLASH2_DRAFT_BLOCK_SIZE == 8,
            "K09: drafter block_size is frozen at 8 (checkpoint authority); a retype here must move the host MAX_BLOCK_SIZE in the same cut");
        const _: () = assert!(DFLASH2_NUM_LAYERS == 5 && DFLASH2_NUM_TAPS == 5,
            "K09: 5 draft layers, target_layer_ids [5,15,25,35,45] => exactly 5 context taps");
        const _: () = assert!(DFLASH2_FEATURE_DIM == DFLASH2_NUM_TAPS * DFLASH2_HIDDEN_SIZE,
            "K09: the tap concat fed to dflash2_tap_proj is NUM_TAPS x hidden (12800 == 5 x 2560), derived, never typed twice");
        const _: () = assert!(DFLASH2_CONV_KERNEL_SIZE == 2 && DFLASH2_CONV_GROUP_SIZE == 16,
            "K09: conv_kernel 2, conv_group 16 (checkpoint authority)");
        const _: () = assert!(DFLASH2_CONV_NUM_GROUPS == DFLASH2_HIDDEN_SIZE / DFLASH2_CONV_GROUP_SIZE,
            "K09: grouped depthwise conv: NUM_GROUPS == hidden / group_size (160 == 2560 / 16)");
        const _: () = assert!(DFLASH2_CONV_PROJ_DIM
            == DFLASH2_CONV_KERNEL_SIZE * DFLASH2_CONV_KERNEL_SIZE * DFLASH2_CONV_NUM_GROUPS,
            "K09: kernel_projection rows == k*k*groups (640 == 2*2*160), matching the [640, 2560] tensor");
        const _: () = assert!(DFLASH2_MASK_TOKEN_ID != 0
            && (DFLASH2_MASK_TOKEN_ID as usize) < DFLASH2_VOCAB_SIZE,
            "K09: the proposal head fills with MASK_TOKEN_ID (248077); it must be a real in-vocab id, never the 0 blank-slab sentinel (mirrors host spec_proposal.rs:2215 / dflash2_serve.rs:256)");
        const _: () = assert!(DFLASH2_SELECTOR_RANK == 256 && DFLASH2_SELECTOR_TOP_K == 16,
            "K09: selector_rank 256 / selector_top_k 16 (checkpoint authority)");
        const _: () = assert!(DFLASH2_SLIDING_WINDOW == 2048,
            "K09: the block-attention context ring is the 2048-token sliding window; the host refuses any checkpoint declaring a shorter one (dflash2_runtime::for_config, landed 0178da8)");
        const _: () = assert!(DFLASH2_Q_DIM == DFLASH2_NUM_Q_HEADS * DFLASH2_HEAD_DIM
            && DFLASH2_KV_DIM == DFLASH2_NUM_KV_HEADS * DFLASH2_HEAD_DIM
            && DFLASH2_GQA_RATIO == DFLASH2_NUM_Q_HEADS / DFLASH2_NUM_KV_HEADS,
            "K09: 32Q/8KV at head_dim 128 — sampling reads Q/KV row widths derived from the head table, not retyped");

        pub const DFLASH2_ROPE_INV_FREQ: [f32; 64] = [
            1.000000000e+00_f32, 8.659643234e-01_f32, 7.498942093e-01_f32, 6.493816316e-01_f32,
            5.623413252e-01_f32, 4.869675252e-01_f32, 4.216965034e-01_f32, 3.651741273e-01_f32,
            3.162277660e-01_f32, 2.738419634e-01_f32, 2.371373706e-01_f32, 2.053525026e-01_f32,
            1.778279410e-01_f32, 1.539926526e-01_f32, 1.333521432e-01_f32, 1.154781985e-01_f32,
            1.000000000e-01_f32, 8.659643234e-02_f32, 7.498942093e-02_f32, 6.493816316e-02_f32,
            5.623413252e-02_f32, 4.869675252e-02_f32, 4.216965034e-02_f32, 3.651741273e-02_f32,
            3.162277660e-02_f32, 2.738419634e-02_f32, 2.371373706e-02_f32, 2.053525026e-02_f32,
            1.778279410e-02_f32, 1.539926526e-02_f32, 1.333521432e-02_f32, 1.154781985e-02_f32,
            1.000000000e-02_f32, 8.659643234e-03_f32, 7.498942093e-03_f32, 6.493816316e-03_f32,
            5.623413252e-03_f32, 4.869675252e-03_f32, 4.216965034e-03_f32, 3.651741273e-03_f32,
            3.162277660e-03_f32, 2.738419634e-03_f32, 2.371373706e-03_f32, 2.053525026e-03_f32,
            1.778279410e-03_f32, 1.539926526e-03_f32, 1.333521432e-03_f32, 1.154781985e-03_f32,
            1.000000000e-03_f32, 8.659643234e-04_f32, 7.498942093e-04_f32, 6.493816316e-04_f32,
            5.623413252e-04_f32, 4.869675252e-04_f32, 4.216965034e-04_f32, 3.651741273e-04_f32,
            3.162277660e-04_f32, 2.738419634e-04_f32, 2.371373706e-04_f32, 2.053525026e-04_f32,
            1.778279410e-04_f32, 1.539926526e-04_f32, 1.333521432e-04_f32, 1.154781985e-04_f32,
        ];
    }

    // ---- megakernel grid barrier -------------------------------------------
    // The primitive every later megakernel stage depends on. Monotone arrival
    // counters, one 128-byte line per barrier site, never reset: site `k` in
    // layer `l` reuses the same line for every layer and every launch, so the
    // wait target moves forward on its own. The EPOCH is a THIRD, separate
    // device counter -- it is not derived as `arrivals / n_cta`: it is advanced
    // exactly once per launch, by the boundary the caller marks `last`, and it
    // is read once at kernel entry to place that launch's targets.
    //
    // The leader test is (threadIdx.x == 0 && threadIdx.y == 0): threadIdx.x
    // alone is FOUR threads in a (32,4) block, which is what broke the old
    // barrier. The spin is bounded ONLY when `diag` is non-null (a deadlock then
    // records itself and escapes); production callers pass null and hang, which
    // is the intended fail mode for a mis-sized grid.

    /// Monotone per-stage completion counter.
    ///
    /// `done[s]` and `grp[s][g]` are never reset. Over a launch of `n_bound`
    /// boundaries, `done[s]` gains exactly `n_bound * (CTAS / FOLD)` (CTAS is a
    /// whole multiple of FOLD — `grid_ok`) and the
    /// `grp` array gains `n_bound * CTAS` arrivals; the per-boundary target is
    /// derived from the device-resident epoch read once at kernel entry
    /// (`(epoch * n_bound + k) * FUSED_INC`, i.e. `(base + k) * 47` for the
    /// 376-CTA program), so nothing has to be
    /// cleared for CUDA-graph replay. No generation flag is sampled before
    /// arriving: because the counter is monotone, once `done[s] >= target` it
    /// never drops back below it, so a CTA whose own publish pushed `done[s]` to
    /// the target breaks the spin on its first load and proceeds immediately.
    ///
    /// The production decode launch is `FUSED_CTAS = 376` CTAs at block
    /// (32,8,1) (`fused.rs:121`), folded 8:1, i.e.
    /// `FUSED_INC = FUSED_CTAS / FOLD = 47` counter bumps per boundary
    /// (`fused.rs:127`). `fused_decode` / `fused_barrier` compute their own
    /// targets from those two constants and read NOTHING in this block, so the
    /// only way a wrong increment can reach them is a copy of a literal here --
    /// which is why the oracles below derive their stride from their own grid
    /// instead of baking one (see `fold_inc`).
    const STAGE_GROUPS: usize = fused::FUSED_SMS; // grp rows reserved per stage
    const _: () = assert!(STAGE_GROUPS >= fused::FUSED_CTAS / fused::FOLD,
        "grid_ok: STAGE_GROUPS must reserve at least FUSED_CTAS/FOLD group rows");
    const STAGE_STRIDE: usize = 16; // u64 slots per 128-byte line
    /// Group arrivals folded per published counter bump. 4:1 serialized 188 adds
    /// per boundary on one line (~1.34 us measured); 8:1 halves the fold chain —
    /// the dominant barrier term — to 47 adds per boundary at 376 CTAs, ~1.29 us.
    const FOLD: usize = fused::FOLD; // ONE fold source: fused.rs
    /// Counter bumps per boundary for a grid of `ctas` CTAs: `ctas / FOLD` group
    /// counters, each publishing exactly one `done[]` add per boundary. Derived
    /// per ENTRY from the launching grid, never baked per oracle: at the 752-CTA
    /// shapes below that is 94, at the 376-CTA production shape 47. A stale 94 on
    /// a 47-bump barrier doubles every target after the first boundary, which the
    /// monotone counter can never reach, so the spin only ends on the `diag`
    /// escape; the `INC_752` literal this replaces was exactly that trap.
    #[inline(always)]
    fn fold_inc(ctas: usize) -> u64 { (ctas / FOLD) as u64 }

    // ---- H1/H3/H5 mirror: the participation bank, ADDRESSED BY BOUNDARY -------
    // `crates/engine/src/fused_args.rs` allocates ONE region for the two `done`
    // banks plus the whole per-SID participation bank (its `DONE_ALLOC_WORDS`,
    // `PART_OFF_VISIT` / `_WORK` / `_REFUSE`) and hands its base to every fused
    // entry as the `done` argument. That is what makes H2 legal without touching
    // a signature: WE-F1-ALL.md §4 H2 prices it as "a signature change at the
    // five `stage_sync` call sites would break the build gate, so the bank rides
    // on the pointer the program already passes", and those five sites
    // (`kernels/fused.rs:1243`, `:1871`, `:1908`-`:1913`, `:1923`/`:1928`,
    // `kernels/fused_draft.rs:457`) are not this file's.
    //
    // The six numbers below are THAT FILE'S six numbers, mirrored, and each is
    // pinned here by the same build error that pins it there, so a stamp written
    // at one offset can never be dumped at another: the drift `tools/we_f1_all.py`
    // grades as `we_f1_all_h1 FAIL drift=part_off_work=...` becomes a compile
    // failure on one side or the other instead. Both halves derive the slot
    // count from the same two boundary authorities (`n_bound_decode` +
    // `n_bound_draft`), so neither can type the composed bill as a number.
    /// Barrier sites the program can name: bank 0 is the trunk / composed launch
    /// (`fused::COMPOSED_BANK`), bank 1 is `fused_draft::DRAFT_BANK`, which keeps
    /// its OWN done/grp/epoch allocation (`dflash2_runtime.rs`'s 3808-word bank)
    /// and therefore has NO participation region. That is not a detail: in that
    /// bank word `PART_OFF_VISIT` is where its `grp` rows start, so a stamp that
    /// did not check `stage == 0` would land atomic adds on live group counters.
    pub const PART_DONE_BANKS: usize = 2;
    /// Trunk depth this checkpoint composes at — `fused_args.rs`'s
    /// `CONFIG_N_LAYERS`, and the 48 every barrier leg below launches with.
    const PART_N_LAYERS: u32 = 48;
    // The bill, stated ONCE as a formula over the name the host publishes, never as a
    // count: `N_BOUND_COMPOSED` is `n_bound_composed(LAYERS, DRAFT_LAYERS)`, and that
    // function is the draft leg plus `n_rows_composed` rows of the decode trunk — the same
    // recursion `fused.rs` defines, so this bank's `PART_SLOTS` and the host mirror are one
    // formula evaluated twice, never two numbers to reconcile. The numeric substitution is
    // RESIDUAL, for the reason disk shows: Q01's composed count is PENDING as emitted patch
    // slots under `record/fuse/sat3/plan11/patches/Q01/` (`01-q01-operand-table.patch`,
    // `02-q01-pin-audit-cite-resolution.patch`), both touching only `crates/engine/src/lib.rs`,
    // so no hunk of theirs lands inside this window -- and that content is UNLANDED at HEAD.
    // Pending and unimportable, never absent: nothing here restates the count and nothing here
    // invents it.
    // `rustgpu` has no import path into `crates/engine/src/lib.rs`, which is why this is
    // prose over the symbol's NAME and not a `use` — an import would be exactly the
    // build-gate break the note at the top of this block refuses.
    /// Participation slots: the composed boundary bill, DERIVED from the two
    /// device authorities that own the legs — the `fused::n_bound_decode` trunk leg
    /// summed with the `fused_draft::n_bound_draft` leg at `n_rows_composed` rows — so
    /// slot `k - 1` IS boundary `k` of the launch and nothing is typed.
    pub const PART_SLOTS: usize =
        fused::n_bound_composed(PART_N_LAYERS, fused_draft::DRAFT_LAYERS) as usize;
    /// Visit words: anchored at 1056 (1055 max composed slots rounded up to a
    /// whole 128-byte line) so `PART_OFF_WORK` (1088) and `PART_OFF_REFUSE`
    /// (1184) stay pinned across Phase 3 boundary merges (`p3_stage_14`).
    pub const PART_VISIT_WORDS: usize = 1056;
    /// H3's per-PORT words: one per operand-blob window (`D_MAX` descriptor
    /// slots, ids 0..=95, so the whole program and not the four PLE guards).
    /// H3's device stamps are NOT landed (they live inside the stage bodies);
    /// the region is reserved here because the bank's width and the host dump's
    /// byte map are one contract, and `we_f1_all_h3` grades the words as ABSENT
    /// rather than as zero.
    pub const PART_PORT_SLOTS: usize = fused::D_MAX as usize / STAGE_STRIDE * STAGE_STRIDE;
    /// Word offsets of the three regions, from the base of the `done` argument.
    pub const PART_OFF_VISIT: usize = PART_DONE_BANKS * STAGE_STRIDE;
    pub const PART_OFF_WORK: usize = PART_OFF_VISIT + PART_VISIT_WORDS;
    pub const PART_OFF_REFUSE: usize = PART_OFF_WORK + PART_PORT_SLOTS;
    /// Every word a bank-0 `done` pointer must cover. The engine's `FusedArgs`
    /// allocation is exactly this wide (`DONE_ALLOC_WORDS`); the self-test
    /// buffers below are widened to it, because they launch at the production
    /// grid and so reach the stamp like any served launch does.
    pub const PART_BANK_WORDS: usize = PART_OFF_REFUSE + PART_PORT_SLOTS;

    const _: () = assert!(
        fused::n_bound_composed(PART_N_LAYERS, fused_draft::DRAFT_LAYERS) as usize
            > fused::n_bound_decode(PART_N_LAYERS) as usize,
        "the composed bill sits STRICTLY above the decode trunk: the draft leg is a positive \
         number of boundaries and `n_rows_composed` is at least one, so an entry that stopped \
         paying the draft leg would ride the trunk's own odometer line -- the aliased boundary \
         this bank exists to refuse. What the stamped count used to assert is now the formula.");
    const _: () = assert!(
        fused::n_bound_decode(PART_N_LAYERS) as usize
            > fused_draft::n_bound_draft(fused_draft::DRAFT_LAYERS) as usize,
        "the bill is trunk-priced: the decode leg dominates the draft leg, so a re-count of the \
         trunk walk that ever fell below it means one leg was restated, not derived.");
    const _: () = assert!(
        PART_SLOTS == fused::n_bound_decode(PART_N_LAYERS) as usize
            + fused_draft::n_bound_draft(fused_draft::DRAFT_LAYERS) as usize,
        "the bank's slots are the odometer's own two legs, summed — never a third literal");
    const _: () = assert!(PART_DONE_BANKS == fused_draft::DRAFT_BANK + 1,
        "bank 1 is the highest site the program can name; PART_OFF_VISIT sits past both");
    const _: () = assert!(
        PART_VISIT_WORDS >= PART_SLOTS
            && PART_VISIT_WORDS % STAGE_STRIDE == 0
            && PART_OFF_REFUSE == 1184
            && PART_BANK_WORDS == 1280,
        "H1/H3: PART_VISIT_WORDS is anchored at 1056 so PART_OFF_REFUSE == 1184 \
         stays pinned across Phase 3 boundary merges");
    const _: () = assert!(PART_PORT_SLOTS == 96, "H3 covers all D_MAX windows, not one slice");
    const _: () = assert!(
        PART_OFF_VISIT < PART_OFF_WORK && PART_OFF_WORK < PART_OFF_REFUSE
            && PART_OFF_REFUSE < PART_BANK_WORDS,
        "four regions, one strictly increasing chain of DERIVED offsets: each is the previous \
         one plus a width read from an authority (`PART_DONE_BANKS`, `PART_VISIT_WORDS`, \
         `PART_PORT_SLOTS`), so no two of them can alias on a served pass and the \
         `fused_args.rs` `PART_OFF_*` mirror moves with the bill instead of being re-stamped \
         in this file.");
    const _: () = assert!(PART_OFF_REFUSE + PART_PORT_SLOTS <= PART_BANK_WORDS,
        "the refuse port table closes INSIDE the allocation, so the widest stamp any launch \
         can name is inside the bank a bank-0 `done` pointer must cover. CONTRACT, not a \
         checked mirror: while `fused_args.rs`'s numbers are not nameable from this file, its \
         equality with `DONE_ALLOC_WORDS` is a documented obligation the report carries -- the \
         row drops the checked mirror on purpose and says so.");
    const _: () = assert!(PART_OFF_VISIT > PART_DONE_BANKS * STAGE_STRIDE - 1,
        "the visit region cannot overlap a done bank");

    // ---- WAVE11-P1 PF22: the PREFILL bank and width, pinned by NAME ---------
    // BRIEF-P1 2.1-2.3. Every symbol below is PF01's to publish in `fused.rs`
    // (this file is PF22's, `fused.rs` is not); none of them is a boundary count
    // this file invented -- the bill itself is READ by name, at compile time below
    // and on the device in the `fused_prefill` self-test leg. The pinning asserts
    // directly above are the model: derive from the authority, never restate it.
    const _: () = assert!(fused::PREFILL_BANK == 2,
        "BRIEF-P1 2.2: the prefill launch's bank is 2, the next one after DRAFT_BANK");
    const _: () = assert!(
        fused::PREFILL_BANK != fused::COMPOSED_BANK
            && fused::PREFILL_BANK != fused_draft::DRAFT_BANK,
        "three launches, three epoch odometers: `stage_sync` turns this argument into the \
         address `done[stage * STAGE_STRIDE]`, so a prefill launch sharing bank 0 with the \
         composed one would advance the DECODE epoch at the end of every prompt chunk (L5)");
    const _: () = assert!(fused::PRE_W == 16,
        "BRIEF-P1 2.3: one width, padded to 16 rows. Rows past a chunk's real length are \
         MASKED, never skipped, because a launch that executes fewer boundaries than \
         `n_bound` never turns the epoch and hangs at 376 resident CTAs");
    const _: () = assert!(fused::n_rows_composed(PART_N_LAYERS) == 1,
        "BRIEF-P1 2.2: prefill is its OWN launch on its OWN bank, not a row-count operand \
         inside `fused_compose`, so the composed rows stay 1 and the frozen bills above \
         (`n_bound_decode` summed with `n_bound_draft`) cannot move by one boundary");
    const _: () = assert!(
        fused::n_bound_prefill(PART_N_LAYERS) != fused::n_bound_decode(PART_N_LAYERS)
            && fused::n_bound_prefill(PART_N_LAYERS)
                != fused::n_bound_composed(PART_N_LAYERS, fused_draft::DRAFT_LAYERS),
        "prefill prices itself (BRIEF-P1 3): a prefill bill equal to the decode or the \
         composed authority means one of them was restated instead of derived, which is the \
         odometer-not-arithmetic class `report-composition-api.md` RISKS names");
    /// `done` words a bank-2 launch's own triple must cover: banks `0..=2`, one
    /// STAGE_STRIDE line each. Also the pin that bank 2's line IS the word the H2
    /// participation region starts at, which is why the prefill launch cannot ride
    /// on the engine's bank-0 `done` pointer.
    pub const PRE_BANK_LINE: usize = fused::PREFILL_BANK * STAGE_STRIDE;
    pub const PRE_DONE_WORDS: usize = (fused::PREFILL_BANK + 1) * STAGE_STRIDE;
    /// `grp` rows are indexed `(stage * STAGE_GROUPS + group) * STAGE_STRIDE`
    /// (`stage_sync`, see the note at :3021), so a bank-2 arrival needs
    /// `PREFILL_BANK + 1` banks of rows, not one.
    pub const PRE_GRP_WORDS: usize = (fused::PREFILL_BANK + 1) * STAGE_GROUPS * STAGE_STRIDE;
    const _: () = assert!(PRE_BANK_LINE == PART_OFF_VISIT,
        "bank 2's done line lands EXACTLY on PART_OFF_VISIT: the prefill launch is therefore \
         handed its OWN never-reset done/grp/epoch triple (the DRAFT_BANK precedent, whose \
         3808-word private bank is the note above). If PREFILL_BANK or PART_OFF_VISIT moves, \
         this pin fires and says which one did.");
    const _: () = assert!(fused::PREFILL_BANK >= PART_DONE_BANKS,
        "the engine's DONE_ALLOC region addresses only the banks below PART_DONE_BANKS, and \
         the participation stamps live at the first word past them. Growing PART_DONE_BANKS to \
         cover PREFILL_BANK without moving fused_args.rs's DONE_ALLOC_WORDS / PART_OFF_* \
         mirrors in the SAME commit would put the prefill odometer on top of the H2 stamps.");
    const _: () = assert!(PRE_GRP_WORDS > PRE_DONE_WORDS && PRE_DONE_WORDS > PRE_BANK_LINE,
        "the prefill triple cannot under-allocate the bank its own stage index addresses");

    // ==== DCTX6: the census for a PREFILL-BAND commit (WAVE14-DCTX, decision 4) ====
    // DCTX2's open question is whether the prompt-time ctx-KV commit is a stage
    // inside `prefill_round` (the `P_*` band, ids 37..63) or a leg of the draft
    // round. The two answers price DIFFERENT bills and only one of them moves the
    // numbers in this block, so the census is written against the derivation sites
    // rather than against a generation:
    //   * `n_bound_composed = n_bound_draft + n_rows_composed * n_bound_decode`
    //     (fused.rs) reads NO prefill authority. A commit inside the base prefill
    //     program therefore leaves the served bill — draft leg plus decode trunk —
    //     exactly where the derived pins above stamp it — `PART_SLOTS` is the two
    //     legs summed and nothing else, and `PART_VISIT_WORDS` / `PART_OFF_*` /
    //     `PART_BANK_WORDS` are all functions of `PART_SLOTS`. That is the proof,
    //     not a comment: to move `PART_SLOTS` a commit must enter the draft or the decode leg.
    //   * what DOES move is the prefill bill, and it moves from one name:
    //     `fused::PRE_B_CTX_KV`, 0 today, carried by both `n_bound_prefill` and
    //     `pre_b_walk`. DCTX2 types its boundary count there and nowhere else.
    //   * `n_bound_mixed = n_bound_composed + n_bound_prefill` re-prices 2,021 by
    //     itself, and the mixed launch is the ONE shape that runs the prefill leg on
    //     a FOURTH odometer line. `PREFILL_BANK` had pins here; `MIXED_BANK` had
    //     none. Below is the missing half of the census.
    const _: () = assert!(
        fused::n_bound_prefill(PART_N_LAYERS)
            == fused::n_bound_decode(PART_N_LAYERS) - fused::TAIL_STAGES
                + fused::PRE_B_CTX_KV
                + (if fused::MERGE_M6_LANDED { 1 } else { 0 })
                + (fused::ROUTER_INTERNAL_PRE - fused::ROUTER_INTERNAL) * PART_N_LAYERS
                + fused::STAGE3_DECODE_NON_TAIL_SAVED,
        "the prefill bill IS the decode trunk minus the tail plus the prefill-only leg \
         (including Layer 47 post-MoE combine under M6 and Stage-3 decode-only fusions), read by name");
    const _: () = assert!(fused::MIXED_BANK == fused::PREFILL_BANK + 1
        && fused::MIXED_BANK >= PART_DONE_BANKS,
        "four launch shapes, four odometer lines and the chain stays dense: bank 3 is the \
         mixed line, one above the prefill line. A NEW ENTRY with its own total is a FIFTH \
         line — MIXED_BANK + 1 — and needs `fused_args.rs`'s `DONE_ALLOC_WORDS` / `PART_OFF_*` \
         mirrors moved in the SAME commit; that is a counter-bank event, not just a symbol");
    /// `stage_sync` turns bank 3 into `done[3 * STAGE_STRIDE]` = word 48, which for a
    /// launch handed the engine's bank-0 `done` pointer lands INSIDE the H2 visit region
    /// `[PART_OFF_VISIT, PART_OFF_WORK)`. Same class as `PRE_BANK_LINE ==
    /// PART_OFF_VISIT` above: the mixed launch must be handed its own never-reset
    /// triple, and a prefill-band commit makes that load-bearing, because leg 3 of the
    /// mixed shape is precisely the program that would carry the ctx rows.
    pub const MIX_BANK_LINE: usize = fused::MIXED_BANK * STAGE_STRIDE;
    pub const MIX_DONE_WORDS: usize = (fused::MIXED_BANK + 1) * STAGE_STRIDE;
    pub const MIX_GRP_WORDS: usize = (fused::MIXED_BANK + 1) * STAGE_GROUPS * STAGE_STRIDE;
    const _: () = assert!(
        MIX_BANK_LINE > PART_OFF_VISIT && MIX_BANK_LINE < PART_OFF_WORK
            && MIX_BANK_LINE < PART_BANK_WORDS,
        "the mixed done line lands inside the bank-0 participation region by arithmetic and \
         below the bank's whole width, so `fused_mixed` rides its own done/grp/epoch triple \
         exactly as the standalone chunk and the standalone draft round do; an engine that \
         handed it the bank-0 pointer would corrupt the H2 stamps with odometer bumps.");
    const _: () = assert!(MIX_GRP_WORDS > MIX_DONE_WORDS && MIX_DONE_WORDS > MIX_BANK_LINE,
        "the mixed triple cannot under-allocate the bank its own stage index addresses");
    // ---- DCTX8: the ctx commit's FIFTH odometer line, and what must NOT move --
    // `fused_draft::fused_draft_ctx` (DCTX2) bills `n_bound_draft_ctx(n_layers)` —
    // a DIFFERENT total from the standalone `fused_draft` round's
    // `n_bound_draft(n_layers)` — on the SAME stage index `DRAFT_BANK`, because
    // that is what the landed entry passes. `stage_sync` (this file's `unsafe fn stage_sync`) scales
    // `done`/`grp` by the stage but bumps ONE unindexed `epoch` per triple, and
    // every caller bakes `base = epoch * n_bound`, so the two totals are legal
    // only on two triples. DCTX6's rule ("a NEW ENTRY with its own total is a
    // FIFTH line — MIXED_BANK + 1") is therefore realized as a fifth ALLOCATION,
    // on the precedent `dflash2_runtime.rs:2486-2511` sets for `DRAFT_BANK` and
    // A9 (`fused_args.rs:507-557`) sets for `PREFILL_BANK`. Every number below is
    // the stage index's geometry read off the launch-shape authorities; none of
    // them is a total this file typed.
    pub const CTX_BANK_LINE: usize = fused_draft::DRAFT_BANK * STAGE_STRIDE;
    /// Group lines the ctx leg indexes: the same folded resident grid every fused
    /// leg pays (`bx / FOLD`, 376 CTAs -> 47), derived from the grid consts.
    const CTX_GRP_ACTIVE: usize = fused::FUSED_CTAS / FOLD;
    pub const CTX_DONE_WORDS: usize = (fused_draft::DRAFT_BANK + 1) * STAGE_STRIDE;
    pub const CTX_GRP_WORDS: usize =
        (fused_draft::DRAFT_BANK * STAGE_GROUPS + CTX_GRP_ACTIVE) * STAGE_STRIDE;
    /// `done` + `grp` + one `epoch` line, in ONE never-reset allocation — the
    /// mirror of `fused_args.rs`'s `CTX_CTR_BANK_WORDS`, which is what allocates it.
    pub const CTX_CTR_BANK_WORDS: usize = CTX_DONE_WORDS + CTX_GRP_WORDS + STAGE_STRIDE;

    // ---- Phase 2: VERIFY_BANK = 5 odometer pins (`fused_verify`) -----------
    const _: () = assert!(fused::VERIFY_BANK == fused::DRAFT_CTX_BANK + 1);
    const _: () = assert!(
        fused::n_bound_verify(PART_N_LAYERS) != fused::n_bound_prefill(PART_N_LAYERS)
            && fused::n_bound_verify(PART_N_LAYERS) != fused::n_bound_decode(PART_N_LAYERS)
    );

    // ---- Multi-Agent Batched Decode: BATCH_BANK = 6 odometer pins (`fused_batch_decode`) ----
    pub const BATCH_GRP_ACTIVE: usize = fused::FUSED_CTAS / FOLD;
    pub const BATCH_DONE_WORDS: usize = (fused::BATCH_BANK + 1) * STAGE_STRIDE;
    pub const BATCH_GRP_WORDS: usize =
        (fused::BATCH_BANK * STAGE_GROUPS + BATCH_GRP_ACTIVE) * STAGE_STRIDE;
    pub const BATCH_CTR_BANK_WORDS: usize =
        BATCH_DONE_WORDS + BATCH_GRP_WORDS + STAGE_STRIDE;
    const _: () = assert!(fused::BATCH_BANK == fused::VERIFY_BANK + 1);
    const _: () = assert!(BATCH_DONE_WORDS == 112);
    const _: () = assert!(BATCH_GRP_WORDS == 18_800);
    const _: () = assert!(BATCH_CTR_BANK_WORDS == 18_928);
    const _: () = assert!(
        fused::n_bound_batch_decode(PART_N_LAYERS) != fused::n_bound_decode(PART_N_LAYERS)
            && fused::n_bound_batch_decode(PART_N_LAYERS) != fused::n_bound_verify(PART_N_LAYERS)
            && fused::n_bound_batch_decode(PART_N_LAYERS) != fused::n_bound_prefill(PART_N_LAYERS)
    );

    // ---- Stage-7D Single-Launch Spec Round: SPEC_ROUND_BANK = 7 (`fused_spec_round`) ----
    pub const SPEC_ROUND_GRP_ACTIVE: usize = fused::FUSED_CTAS / FOLD;
    pub const SPEC_ROUND_DONE_WORDS: usize = (fused::SPEC_ROUND_BANK + 1) * STAGE_STRIDE;
    pub const SPEC_ROUND_GRP_WORDS: usize =
        (fused::SPEC_ROUND_BANK * STAGE_GROUPS + SPEC_ROUND_GRP_ACTIVE) * STAGE_STRIDE;
    pub const SPEC_ROUND_CTR_BANK_WORDS: usize =
        SPEC_ROUND_DONE_WORDS + SPEC_ROUND_GRP_WORDS + STAGE_STRIDE;
    const _: () = assert!(fused::SPEC_ROUND_BANK == fused::BATCH_BANK + 1);
    const _: () = assert!(SPEC_ROUND_DONE_WORDS == 128);
    const _: () = assert!(SPEC_ROUND_GRP_WORDS == 21_808);
    const _: () = assert!(SPEC_ROUND_CTR_BANK_WORDS == 21_952);
    const _: () = assert!(fused::DRAFT_CTX_BANK == fused::MIXED_BANK + 1,
        "DCTX6's rule applied: the ctx entry is the FIFTH line of the census, one above the \
         mixed line, so a sixth launch shape has to say so here by moving `DRAFT_CTX_BANK` \
         rather than quietly reusing a stage index it does not own");
    const _: () = assert!(
        fused_draft::n_bound_draft_ctx(fused_draft::DRAFT_LAYERS)
            != fused_draft::n_bound_draft(fused_draft::DRAFT_LAYERS),
        "the ctx entry really does carry its OWN total — which is the premise for the whole \
         block. If the two ever agree, one of them stopped being a derivation; the ctx triple \
         then becomes dead VRAM rather than a hazard guard, and this pin is where to notice");
    const _: () = assert!(CTX_BANK_LINE < PART_OFF_VISIT
        && CTX_BANK_LINE == fused_draft::DRAFT_BANK * STAGE_STRIDE,
        "the ctx leg's stage line lands INSIDE the trunk's two bank lines and BELOW \
         `PART_OFF_VISIT`: so `DONE_BANKS`, `PART_OFF_*` and `DONE_ALLOC_WORDS` deliberately \
         do NOT move for this row. Growing `PART_DONE_BANKS` to the census number 5 would \
         slide `PART_OFF_VISIT` off word 32 — breaking the H2 stamp/dump mirror this file \
         pins as `PART_OFF_VISIT == PART_DONE_BANKS * STAGE_STRIDE` above and `fused_args.rs` pins as its own `DONE_ALLOC_WORDS` mirror — to buy trunk address space the ctx \
         launch never addresses, and would STILL leave it sharing the trunk's epoch word. \
         The hazard is a shared odometer, not a missing word.");
    const _: () = assert!(CTX_GRP_WORDS > CTX_DONE_WORDS
        && CTX_CTR_BANK_WORDS > CTX_BANK_LINE,
        "the ctx triple cannot under-allocate the bank its own stage index addresses");
    /// The name the host loads by IS the name the kernel exports by. The literal
    /// below is deliberate: `tools/verify-ptx-symbols.py` counts an oracle off the
    /// `raw_fn(&module, "NAME"` string literal, so the DCTX8 resolve leg below passes one and
    /// this gate turns a rename on either side into a build error instead of a
    /// `CUDA_ERROR_NOT_FOUND` after the model load.
    const fn dctx_name_eq(a: &str, b: &str) -> bool {
        let (x, y) = (a.as_bytes(), b.as_bytes());
        if x.len() != y.len() { return false; }
        let mut i = 0;
        while i < x.len() { if x[i] != y[i] { return false; } i += 1; }
        true
    }
    const _: () = assert!(dctx_name_eq(fused_draft::DRAFT_CTX_EXPORT, "fused_draft_ctx"),
        "`DRAFT_CTX_EXPORT` is not the name the host module map loads by");
    const _: () = assert!(
        fused_draft::DRAFT_CTX_GRID.0 == fused::FUSED_CTAS as u32
            && fused_draft::DRAFT_CTX_GRID.1 == 1 && fused_draft::DRAFT_CTX_GRID.2 == 1
            && fused_draft::DRAFT_CTX_THREADS.0 == fused::FUSED_TX
            && fused_draft::DRAFT_CTX_THREADS.1 == fused::FUSED_TY
            && fused_draft::DRAFT_CTX_THREADS.2 == 1,
        "the ctx leg's launch shape is READ from `fused_draft.rs` and is the resident \
         376x256 every fused entry replays its virtual CTAs from; a narrower ctx grid \
         silently DROPS prompt rows instead of refusing, so the host may not re-declare it");
    const _: () = assert!(
        fused::pre_b_walk(2 * PART_N_LAYERS) - fused::pre_b_walk(PART_N_LAYERS)
            == fused::pre_b_walk(3 * PART_N_LAYERS) - fused::pre_b_walk(2 * PART_N_LAYERS),
        "the ctx-KV term is billed ONCE PER LAUNCH: doubling the 48-layer block must move \
         the prefill bill by the exact 48-layer walk alone");
    // Width is not a boundary and rows are not windows: a ctx-KV window is carved from
    // the prefill band's declared headroom, so D_MAX, BLOB_WORDS and PART_PORT_SLOTS
    // must all stay put. Derived from fused.rs's own band extremes, never from 27.
    const _: () = assert!(
        fused::P_FIRST >= fused::S_MAX && fused::P_LAST < fused::D_BASE
            && fused::P_WINDOWS == fused::P_LAST - fused::P_FIRST + 1
            && fused::D_BASE < fused::D_MAX && PART_PORT_SLOTS >= fused::D_MAX as usize,
        "every window id any launch shape can name has a participation word, the prefill band \
         stays inside the [S_MAX, D_BASE) headroom it is carved from, and D_MAX stays 96 — so \
         a ctx-KV window assignment moves `PART_PORT_SLOTS` exactly as little as it moves `PART_SLOTS`");

    // ---- (barrier id, count) inventory, re-scanned mechanically for wave 2 --
    // Source: every non-comment `cx.sync_n(..)`, `sync_n_id::<ID>(..)` and
    // `thread::sync_threads()` site in src/kernels/fused_st_*.rs — 112 sites
    // over 35 files (55 sync_threads, 56 sync_n, 1 sync_n_id). `sync_threads()`
    // == (0,256); `sync_n(BLOCK)` is written with that file's `BLOCK` constant.
    // Snapshot: wave-2 slices are landing in parallel, so anchor by name if a
    // line has moved. Only ONE `sync_n_id` exists in the tree (shdown, id 1) —
    // grep `sync_n_id`, NOT `sync_n_id(`, because its call form is turbofish
    // `cx.sync_n_id::<BAR_ID>(n)`. Every other partial barrier is on
    // id 0 and CONTRACT's one-(id,count)-per-interval rule is the only thing
    // keeping them apart. One "interval" = one `b!()`-closed run of fused.rs's
    // program; the base program has exactly one merged interval — the
    // gateup-closed tail that runs `fused_st_moe_router::run`,
    // `fused_st_quant_shared::run` and `fused_st_moe_shdown::run` between two
    // `b!()` calls — and the drafter round has none (every
    // `run(..); b!();` in fused_draft.rs is its own boundary).
    // INTERVALS MIXING MORE THAN ONE (id,count) — the list slices 17/19/20 fix:
    //   1. router/quant_shared/shdown merged interval (slice 17 + slice 19):
    //      fused_st_moe_router.rs:446 and :457 are (0,32) while
    //      :518, :534, :544, :561, :615, :625, :632 are (0,256), and the same
    //      interval then carries fused_st_moe_shdown.rs:350 (0,256) plus
    //      :274 (1,128) — slice 17's move off id 0 landed, but it left a
    //      full-CTA `sync_threads()` on id 0 sitting behind the router's
    //      (0,32) block, and CONTRACT's second clause wants a *separate* id per
    //      sub-body OR one shared count for the whole interval. Also note the
    //      lead's own `thread::sync_threads()` before the shdown call is a
    //      fourth (0,256) arrival in the same interval.
    //   2. fused_st_moe_router.rs alone (slice 19): (0,32) x2 vs (0,256) x7 in
    //      one body. Survivable only while a full-CTA convergence separates the
    //      sub-bodies — it does at the top-k loop close — but it is the reason
    //      the merged interval above cannot take any further id-0 counts.
    // MERGE-TIME hazards (slices 20 + 22), live only once intervals collapse:
    // hc_norm (0,256) at :177 sits between hc_down (0,128) :177 and hc_up
    // (0,128) :245 — the three attn hc calls, the three ffn hc calls and the
    // two head-tap hc calls in fused.rs each close their own `b!()` today —
    // so folding any two of the three merges 256 with 128; out_proj (0,128)
    // :149 runs back-to-back with combine_mega (no barrier); the dq ports are
    // uniformly (0,256), so the drafter merge program is barrier-free.
    // SINGLE-(id,count) files (id 0 unless stated), first site:
    //   (0,256) attn_merge:94, attn_part:94, combine:188, lm_reduce:108,
    //     sample:186, ple_gate:86, qsa_prep:172, hc_norm:177,
    //     dq_conv2_nvfp4:356, dq_conv2_split:409, dq_conv2_step:331,
    //     dq_final_norm:221, dq_kv_prep_bf16:244, dq_kv_prep_nvfp4:330,
    //     dq_mlp_swiglu:185, dq_mlp_swiglu_nvfp4:650, dq_qkv_prep:400,
    //     dq_qkv_prep_dev:401, dq_qkv_prep_nvfp4:356, dq_rmsnorm:233,
    //     dq_tap_proj:205, dq_tap_proj_nvfp4:267, moe_shdown:350
    //   (0,128) gdn_l2:79, gdn_multi:210, gdn_step:141, hc_down:177, hc_up:245,
    //     moe_down:288, moe_gateup:181, moe_gu:247, out_proj:149, qsa_q:125
    //   (1,128) moe_shdown:274 (the only sync_n_id in the tree)
    //   NO partial barrier: embed, collapse, combine_mega, head, silu_scale,
    //     quant_shared, gdn_conv, gdn_hist, ple_conv, ple_gather, ple_key,
    //     ple_value, qsa_kv, dq_block_attn, dq_block_attn_dev,
    //     dq_candidate_proj, dq_ctx_kv_append, dq_extract_stream0,
    //     dq_out_proj, dq_out_proj_nvfp4, dq_tap_hc_mean,
    //     dq_tap_hc_mean_batch, dq_tap_proj_gemv. (The wave-1 qsa_prep and
    //     gateup mixes are gone: qsa_prep is a clean (0,256) x9.)
    /// Barrier id used by the grid barrier's own whole-CTA rendezvous is 2
    /// (`GRID_BARRIER_ID`, hard-coded: `ptx_asm!` needs a literal). Two separate
    /// rules pick it, and wave 2 satisfied only the first while the second is
    /// the one that hung every fused leg:
    ///
    /// 1. NOT 0, because ported stage bodies make partial-block barriers with
    ///    `cx.sync_n(n)` (`bar.sync 0, n`, n = 32/128/256), and `thread::sync_threads()`
    ///    lowers to the same id-0 full-block barrier. If this full-block
    ///    rendezvous also used id 0, a 128-count arrive and a 256-count arrive
    ///    would meet on one barrier and release early (or deadlock). Stages are
    ///    separated by THIS id-2 barrier, so id-0 uses across different stages
    ///    are ordered in time and their differing counts never overlap. The
    ///    corollary a stage body must honour: within ONE barrier interval it may
    ///    only mix id-0 counts if they never coexist (a warp-only `sync_n(32)`
    ///    region that a full-block `sync_n(256)` can reach concurrently would
    ///    collide — see the qsa_prep report). Id 1 is likewise taken by the base
    ///    program's shdown sub-body, so the lead is 2 and `sync_n_id` has no arm
    ///    for 2.
    /// 2. LOW, because a folded grid barrier only completes if its WHOLE grid is
    ///    co-resident, and the highest named barrier a kernel references makes
    ///    ptxas reserve that many of an SM's 16 hardware barriers per CTA:
    ///    CTAs/SM <= 16/(id+1). At id 15 that is 1 CTA/SM -- measured, 188 of 752
    ///    CTAs ever arrived and `done[0]` froze at 23 -- so `fused_decode` (376
    ///    CTAs) and the oracles (752) deadlocked on boundary 1 at ANY grid. At id
    ///    2 the reservation is 3 and the same PTX runs the 200-boundary oracle to
    ///    completion (`done[0]`=18800, epoch=1, every group exactly 1600
    ///    arrivals). V2 (`crates/bench/bin/fused-ptxas.sh`) now gates ptxas's
    ///    `used N barriers` line so this cannot come back.
    ///
    /// Two further invariants the id choice depends on: BOTH `bar.sync 2` are
    /// reached by all 256 threads of every CTA on every call — that is what makes
    /// a boundary the full-CTA convergence a stage may put between its own
    /// sub-bodies (the router's `sync_n(32)` [A1] and `sync_threads()` [B]/[C]) —
    /// and `last` must be true on EXACTLY one boundary per launch, the final one
    /// (`k == n_bound`). Two `last`s, or a `last` whose target the counter cannot
    /// reach, move the epoch and desynchronise every later launch.
    ///
    /// A FOURTH effect, beside `done` / `grp` / `epoch`: on the production grid,
    /// at bank 0, exactly ONE CTA per boundary bumps the per-SID participation
    /// bank that `crates/engine/src/fused_args.rs` allocates at the tail of the
    /// very `done` buffer this call receives (H2, WE-F1-ALL.md §4). It is a
    /// fire-and-forget `red`, so it cannot reorder the barrier and it is not on
    /// any wait path; it is the only thing in the program that makes a boundary
    /// ADDRESSABLE rather than merely reached, which is what §2.1 condition 3
    /// ("every port provably executes") needs and the odometer cannot give.
    // ---- Phase 3 Lever 2 & 3: Zero-fence .global atomics + split-phase grid barrier ----

    /// Read a 64-bit global word with `.relaxed.gpu` ordering (zero `isspacep.local` branch).
    #[inline(always)]
    pub(crate) unsafe fn ld_relaxed_gpu_u64(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// `+8 B` immediate-offset `.relaxed.gpu` 64-bit load (`done[1]` H2 disable word)
    /// so LLVM/ptxas never hoists `done + 8` into a permanent 64-bit register pair.
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off8(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 8];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }


    /// Single-instruction GPU-scope release 64-bit atomic add (+1), avoiding SM L1
    /// `CCTL.IVALL` flush on the 357/376 non-finisher CTAs in `barrier_fold_arrive`.
    #[inline(always)]
    unsafe fn atom_release_gpu_add_u64(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    /// Single-instruction GPU-scope release 64-bit atomic add (+val), returning prior value.
    #[inline(always)]
    unsafe fn atom_release_gpu_add_u64_val(ptr: *mut u64, val: u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1], %2;",
            out("=l") old,
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
        old
    }

    /// Fire-and-forget GPU-scope release 64-bit global reduction add (+1).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64(ptr: *mut u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0], 1;",
            in("l") ptr,
            clobber("memory"),
        );
    }

    /// Fire-and-forget GPU-scope release 64-bit global reduction add (+val).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    const _: () = assert!(
        fused::VERIFY_BANK == 5
            && STAGE_STRIDE == 16
            && fused::VERIFY_BANK * STAGE_STRIDE * 8 == 640
    );

    /// `VERIFY_BANK = 5` (`+640 B`) immediate-offset `.relaxed.gpu` 64-bit load
    /// so `ptxas` rematerializes `done` from constant memory (`LDC.64`) without
    /// pinning `done + 0x280` in a permanent register pair (`R114:R115`).
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off640(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 640];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// `VERIFY_BANK = 5` (`+640 B`) immediate-offset `.release.gpu` atomic add (+val).
    #[inline(always)]
    unsafe fn atom_release_gpu_add_u64_off640_val(ptr: *mut u64, val: u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1 + 640], %2;",
            out("=l") old,
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
        old
    }

    /// `VERIFY_BANK = 5` (`+640 B`) immediate-offset `.release.gpu` reduction add (+val).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off640_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0 + 640], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    const _: () = assert!(
        fused::BATCH_BANK == 6
            && STAGE_STRIDE == 16
            && fused::BATCH_BANK * STAGE_STRIDE * 8 == 768
    );

    /// `BATCH_BANK = 6` (`+768 B`) immediate-offset `.relaxed.gpu` 64-bit load
    /// so `ptxas` rematerializes `done` from constant memory (`LDC.64`) without
    /// pinning `done + 0x300` in a permanent register pair across `batch_decode_round`.
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off768(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 768];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// `BATCH_BANK = 6` (`+768 B`) immediate-offset `.release.gpu` reduction add (+val).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off768_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0 + 768], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    const _: () = assert!(
        fused::PREFILL_BANK == 2
            && STAGE_STRIDE == 16
            && fused::PREFILL_BANK * STAGE_STRIDE * 8 == 256
    );

    /// `PREFILL_BANK = 2` (`+256 B`) immediate-offset `.relaxed.gpu` 64-bit load
    /// so `ptxas` rematerializes `done` from constant memory without pinning `done + 0x100`.
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off256(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 256];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// `PREFILL_BANK = 2` (`+256 B`) immediate-offset `.release.gpu` reduction add (+val).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off256_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0 + 256], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    const _: () = assert!(
        fused::MIXED_BANK == 3
            && STAGE_STRIDE == 16
            && fused::MIXED_BANK * STAGE_STRIDE * 8 == 384
    );

    /// `MIXED_BANK = 3` (`+384 B`) immediate-offset `.relaxed.gpu` 64-bit load
    /// so `ptxas` rematerializes `done` from constant memory without pinning `done + 0x180`.
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off384(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 384];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// `MIXED_BANK = 3` (`+384 B`) immediate-offset `.release.gpu` atomic add (+val).
    #[inline(always)]
    unsafe fn atom_release_gpu_add_u64_off384_val(ptr: *mut u64, val: u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.release.gpu.global.add.u64 %0, [%1 + 384], %2;",
            out("=l") old,
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
        old
    }

    /// `MIXED_BANK = 3` (`+384 B`) immediate-offset `.release.gpu` reduction add (+val).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off384_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0 + 384], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    const _: () = assert!(
        fused_draft::DRAFT_BANK == 1
            && STAGE_STRIDE == 16
            && fused_draft::DRAFT_BANK * STAGE_STRIDE * 8 == 128
    );

    /// `DRAFT_BANK = 1` (`+128 B`) immediate-offset `.relaxed.gpu` 64-bit load
    /// so `ptxas` rematerializes `done` from constant memory without pinning `done + 0x80`.
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off128(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 128];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// `DRAFT_BANK = 1` (`+128 B`) immediate-offset `.release.gpu` reduction add (+val).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off128_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0 + 128], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    // ---- Stage-7C/7D 1-hop `u64` fast-counter helpers (`+64 B` sector inside each bank's 128 B line) ----
    // Banks `{1, 2, 3, 5, 6, 7}` own `done[bank * 16 .. (bank + 1) * 16]`:
    //   - `+0 B` (`done[bank * 16]`): monotone odometer (`launches * nb * FUSED_INC`), published once
    //     on `last == true` by the unique finishing CTA so all host/selftest odometer checks stay exact.
    //   - `+64 B` (`done[bank * 16 + 8]`): dedicated 64 B L2 sector for 1-hop `u64` arrivals (`+1`/CTA).
    // Bank `0` (`COMPOSED_BANK`) retains its existing `+64 B` `u32` fast path untouched.
    const _: () = assert!(
        STAGE_STRIDE == 16
            && 8 < STAGE_STRIDE
            && fused_draft::DRAFT_BANK * STAGE_STRIDE * 8 + 64 == 192
            && fused::PREFILL_BANK * STAGE_STRIDE * 8 + 64 == 320
            && fused::MIXED_BANK * STAGE_STRIDE * 8 + 64 == 448
            && fused::VERIFY_BANK * STAGE_STRIDE * 8 + 64 == 704
            && fused::BATCH_BANK * STAGE_STRIDE * 8 + 64 == 832
            && fused::SPEC_ROUND_BANK * STAGE_STRIDE * 8 == 896
            && fused::SPEC_ROUND_BANK * STAGE_STRIDE * 8 + 64 == 960
    );

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off896(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 896];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off896_val(ptr: *mut u64, val: u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u64 [%0 + 896], %1;",
            in("l") ptr,
            in("l") val,
            clobber("memory"),
        );
    }

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off960(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 960];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off960(ptr: *mut u64) {
        ptx_asm!("red.release.gpu.global.add.u64 [%0 + 960], 1;", in("l") ptr, clobber("memory"));
    }
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u64_off960(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1 + 960], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off192(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 192];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off192(ptr: *mut u64) {
        ptx_asm!("red.release.gpu.global.add.u64 [%0 + 192], 1;", in("l") ptr, clobber("memory"));
    }
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u64_off192(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1 + 192], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off320(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 320];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off320(ptr: *mut u64) {
        ptx_asm!("red.release.gpu.global.add.u64 [%0 + 320], 1;", in("l") ptr, clobber("memory"));
    }
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u64_off320(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1 + 320], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off448(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 448];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off448(ptr: *mut u64) {
        ptx_asm!("red.release.gpu.global.add.u64 [%0 + 448], 1;", in("l") ptr, clobber("memory"));
    }
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u64_off448(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1 + 448], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off704(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 704];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off704(ptr: *mut u64) {
        ptx_asm!("red.release.gpu.global.add.u64 [%0 + 704], 1;", in("l") ptr, clobber("memory"));
    }
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u64_off704(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1 + 704], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u64_off832(ptr: *const u64) -> u64 {
        let v: u64;
        ptx_asm!(
            "ld.relaxed.gpu.global.u64 %0, [%1 + 832];",
            out("=l") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }
    #[inline(always)]
    unsafe fn red_release_gpu_add_u64_off832(ptr: *mut u64) {
        ptx_asm!("red.release.gpu.global.add.u64 [%0 + 832], 1;", in("l") ptr, clobber("memory"));
    }
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u64_off832(ptr: *mut u64) -> u64 {
        let old: u64;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u64 %0, [%1 + 832], 1;",
            out("=l") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    #[inline(always)]
    const fn is_1hop_u64_bank(stage: usize) -> bool {
        stage == fused::VERIFY_BANK
            || stage == fused::BATCH_BANK
            || stage == fused::SPEC_ROUND_BANK
            || stage == fused::PREFILL_BANK
            || stage == fused::MIXED_BANK
            || stage == fused_draft::DRAFT_BANK
    }

    #[inline(always)]
    unsafe fn stage_red_1hop_u64(done: *mut u64, stage: usize) {
        if stage == fused::VERIFY_BANK {
            red_release_gpu_add_u64_off704(done);
        } else if stage == fused::BATCH_BANK {
            red_release_gpu_add_u64_off832(done);
        } else if stage == fused::SPEC_ROUND_BANK {
            red_release_gpu_add_u64_off960(done);
        } else if stage == fused::PREFILL_BANK {
            red_release_gpu_add_u64_off320(done);
        } else if stage == fused::MIXED_BANK {
            red_release_gpu_add_u64_off448(done);
        } else if stage == fused_draft::DRAFT_BANK {
            red_release_gpu_add_u64_off192(done);
        } else {
            red_release_gpu_add_u64(stage_done_ptr(done, stage).add(8));
        }
    }

    #[inline(always)]
    unsafe fn stage_atom_1hop_u64(done: *mut u64, stage: usize) -> u64 {
        if stage == fused::VERIFY_BANK {
            atom_acq_rel_gpu_add_u64_off704(done)
        } else if stage == fused::BATCH_BANK {
            atom_acq_rel_gpu_add_u64_off832(done)
        } else if stage == fused::SPEC_ROUND_BANK {
            atom_acq_rel_gpu_add_u64_off960(done)
        } else if stage == fused::PREFILL_BANK {
            atom_acq_rel_gpu_add_u64_off320(done)
        } else if stage == fused::MIXED_BANK {
            atom_acq_rel_gpu_add_u64_off448(done)
        } else if stage == fused_draft::DRAFT_BANK {
            atom_acq_rel_gpu_add_u64_off192(done)
        } else {
            let p = stage_done_ptr(done, stage).add(8);
            let old: u64;
            ptx_asm!(
                "atom.acq_rel.gpu.global.add.u64 %0, [%1], 1;",
                out("=l") old,
                in("l") p,
                clobber("memory"),
            );
            old
        }
    }

    #[inline(always)]
    unsafe fn stage_red_odo_val(done: *mut u64, stage: usize, val: u64) {
        if stage == fused::VERIFY_BANK {
            red_release_gpu_add_u64_off640_val(done, val);
        } else if stage == fused::BATCH_BANK {
            red_release_gpu_add_u64_off768_val(done, val);
        } else if stage == fused::SPEC_ROUND_BANK {
            red_release_gpu_add_u64_off896_val(done, val);
        } else if stage == fused::PREFILL_BANK {
            red_release_gpu_add_u64_off256_val(done, val);
        } else if stage == fused::MIXED_BANK {
            red_release_gpu_add_u64_off384_val(done, val);
        } else if stage == fused_draft::DRAFT_BANK {
            red_release_gpu_add_u64_off128_val(done, val);
        } else {
            red_release_gpu_add_u64_val(stage_done_ptr(done, stage), val);
        }
    }

    #[inline(always)]
    unsafe fn stage_spin_wait_1hop_u64(done: *mut u64, wait_target: u64, stage: usize) {
        let mut wt = wait_target;
        ptx_asm!("", inout("+l") wt);
        if stage == fused::VERIFY_BANK {
            loop {
                if ld_relaxed_gpu_u64_off704(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::BATCH_BANK {
            loop {
                if ld_relaxed_gpu_u64_off832(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::SPEC_ROUND_BANK {
            loop {
                if ld_relaxed_gpu_u64_off960(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::PREFILL_BANK {
            loop {
                if ld_relaxed_gpu_u64_off320(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::MIXED_BANK {
            loop {
                if ld_relaxed_gpu_u64_off448(done) >= wt {
                    break;
                }
            }
        } else if stage == fused_draft::DRAFT_BANK {
            loop {
                if ld_relaxed_gpu_u64_off192(done) >= wt {
                    break;
                }
            }
        } else {
            let p = stage_done_ptr(done, stage).add(8);
            loop {
                if ld_relaxed_gpu_u64(p) >= wt {
                    break;
                }
            }
        }
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
    }

    /// Stage-7C 1-hop `last == true` odometer commit on banks `{1, 2, 3, 5, 6}`:
    /// leader MUST sample `*ep` BEFORE calling this helper; the unique finishing CTA
    /// observing `old + 1 == s * gx` bumps `*ep` then publishes `nb_eff * inc` to `done[bank * 16]`.
    #[inline(always)]
    unsafe fn stage_finish_last_1hop_u64(
        done: *mut u64,
        ep: *mut u64,
        s: u64,
        nb_eff: u32,
        stage: usize,
    ) {
        let gx = fresh_grid_dim_x();
        let inc = fold_inc(gx);
        let mut fast_tgt = s * (gx as u64);
        ptx_asm!("", inout("+l") fast_tgt);
        let target_done = s * inc;
        let old = stage_atom_1hop_u64(done, stage);
        if old + 1 == fast_tgt {
            red_release_gpu_add_u64(ep);
            stage_red_odo_val(done, stage, (nb_eff as u64) * inc);
        } else {
            stage_spin_wait_bank(done, target_done, stage);
        }
    }

    const _: () = assert!(
        STAGE_STRIDE == 16 && 8 * 8 == 64 && 8 < STAGE_STRIDE,
        "Stage-3 fast single-atomic counter sits at Bank-0 word 8 (+64 B, its own 64 B L2 sector)"
    );

    /// Stage-3/Stage-6 single-atomic L2-hot fire-and-forget release arrival (`+64 B` = Bank-0 word 8).
    #[inline(always)]
    unsafe fn red_release_gpu_add_u32_off64(ptr: *mut u64) {
        ptx_asm!(
            "red.release.gpu.global.add.u32 [%0 + 64], 1;",
            in("l") ptr,
            clobber("memory"),
        );
    }

    /// Stage-3/Stage-6 single-atomic L2-hot acq-rel arrival for the `last` odometer commit (`+64 B`).
    #[inline(always)]
    unsafe fn atom_acq_rel_gpu_add_u32_off64(ptr: *mut u64) -> u32 {
        let old: u32;
        ptx_asm!(
            "atom.acq_rel.gpu.global.add.u32 %0, [%1 + 64], 1;",
            out("=r") old,
            in("l") ptr,
            clobber("memory"),
        );
        old
    }

    /// Stage-3 single-atomic L2-hot relaxed 32-bit poll (`+64 B`, avoids L1 flush storm in spin).
    #[inline(always)]
    unsafe fn ld_relaxed_gpu_u32_off64(ptr: *const u64) -> u32 {
        let v: u32;
        ptx_asm!(
            "ld.relaxed.gpu.global.u32 %0, [%1 + 64];",
            out("=r") v,
            in("l") ptr,
            clobber("memory"),
        );
        v
    }

    /// Prefetch a read-only weight cache line into L2 during a split-phase
    /// `[stage_arrive, stage_wait]` window (`0` extra GPRs, `0 B` SMEM).
    #[inline(always)]
    pub(crate) unsafe fn prefetch_wt_l2(ptr: *const u8) {
        ptx_asm!(
            "prefetch.global.L2 [%0];",
            in("l") ptr,
        );
    }

    /// Prefetch 4 contiguous 128 B cache lines (512 B/warp = 4 KB/CTA = 1.54 MB grid)
    /// into L2 using immediate displacements (`0` extra live GPRs across barriers).
    #[inline(always)]
    pub(crate) unsafe fn prefetch_wt_l2_4x(ptr: *const u8) {
        ptx_asm!(
            "prefetch.global.L2 [%0];\n\t\
             prefetch.global.L2 [%0 + 128];\n\t\
             prefetch.global.L2 [%0 + 256];\n\t\
             prefetch.global.L2 [%0 + 384];",
            in("l") ptr,
        );
    }

    /// Non-coherent 16 B read-only weight load (`ld.global.nc.v4.u32`) safe to
    /// issue between `stage_arrive` and `stage_wait` on immutable weight tensors.
    #[inline(always)]
    pub(crate) unsafe fn ldg_nc_v4_u32(ptr: *const u8) -> (u32, u32, u32, u32) {
        let (a, b, c, d): (u32, u32, u32, u32);
        ptx_asm!(
            "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") ptr,
        );
        (a, b, c, d)
    }

    /// Blackwell 256-bit (`32 B/lane` = `1,024 B/warp`) non-coherent L1-bypass
    /// read-only weight load (`ld.global.nc.L1::no_allocate.v4.b64`, verified in
    /// CUDA 13.4 `cccl/cuda/__ptx/instructions/generated/ld.h:3864`, PTX ISA >= 8.8).
    /// Hardware L2 `evict_first` streaming for weight reads outside `d_hot_arena`
    /// is enforced by `CU_ACCESS_POLICY_WINDOW` (`missProp = STREAMING`) with `0`
    /// extra `UR64` policy descriptors. Caller MUST guarantee `ptr % 32 == 0` and
    /// read-only immutability (V7).
    #[inline(always)]
    pub(crate) unsafe fn ld_global_nc_l1na_l2ef_256b_v8_u32(
        ptr: u64,
    ) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
        let (q0, q1, q2, q3): (u64, u64, u64, u64);
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];",
            out("=l") q0,
            out("=l") q1,
            out("=l") q2,
            out("=l") q3,
            in("l") ptr,
        );
        (
            q0 as u32,
            (q0 >> 32) as u32,
            q1 as u32,
            (q1 >> 32) as u32,
            q2 as u32,
            (q2 >> 32) as u32,
            q3 as u32,
            (q3 >> 32) as u32,
        )
    }

    /// Stage-6 raw `4 x u64` (`8` GPR) Blackwell `LDG.256` weight load
    /// (`ld.global.nc.L1::no_allocate.v4.b64`, mirroring `fused_st_sample.rs:396`).
    /// Keeps the `4 x u64` tuple intact until consumption so `ptxas` never emits
    /// premature `u64 -> 2x u32` unpack/PHI `MOV`s that stall on the `LDG.256` scoreboard.
    #[inline(always)]
    pub(crate) unsafe fn w_ldg_v4_u64(ptr: *const u32) -> (u64, u64, u64, u64) {
        let (q0, q1, q2, q3): (u64, u64, u64, u64);
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.v4.b64 {%0,%1,%2,%3}, [%4];",
            out("=l") q0,
            out("=l") q1,
            out("=l") q2,
            out("=l") q3,
            in("l") ptr as u64,
        );
        (q0, q1, q2, q3)
    }

    #[inline(always)]
    pub(crate) unsafe fn w_ldg_v4_u64_l2ef(ptr: *const u32) -> (u64, u64, u64, u64) {
        let l2_pol: u64;
        ptx_asm!(
            "createpolicy.fractional.L2::evict_first.b64 %0, %1;",
            out("=l") l2_pol,
            in("f") 1.0f32,
        );
        let (q0, q1, q2, q3): (u64, u64, u64, u64);
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.b64 {%0,%1,%2,%3}, [%4], %5;",
            out("=l") q0,
            out("=l") q1,
            out("=l") q2,
            out("=l") q3,
            in("l") ptr as u64,
            in("l") l2_pol,
        );
        (q0, q1, q2, q3)
    }

    #[inline(always)]
    pub(crate) unsafe fn st_cg_f32(p: *mut f32, v: f32) {
        ptx_asm!(
            "st.global.cg.f32 [%0], %1;",
            in("l") p,
            in("f") v,
            clobber("memory"),
        );
    }

    /// Active-lane warp scheduling barrier + pointer live-range fence (`activemask.b32` +
    /// `bar.warp.sync`): deadlock-free under arbitrary lane divergence, `0` named CTA barriers,
    /// prevents LLVM from hoisting 8–16 row pointers and prevents `ptxas` from issuing
    /// 16–32 `LDG.E.128` activation loads simultaneously alongside `LDG.256` weights.
    #[inline(always)]
    pub(crate) unsafe fn sched_fence_ptr(mut p: u64) -> u64 {
        ptx_asm!(
            "{ .reg .u32 %%m; activemask.b32 %%m; bar.warp.sync %%m; }",
            inout("+l") p,
            clobber("memory"),
        );
        p
    }

    // ---- Shared `#[inline(always)]` stage helpers (Phase-2 D8 dedup) --------

    /// Fail-fast device trap for misconfigured/unfilled served stage windows.
    #[inline(always)]
    pub(crate) unsafe fn refuse_trap() -> ! {
        ptx_asm!("trap;");
        core::hint::unreachable_unchecked()
    }

    /// Read `args[slot]` (`u64`) directly from the fused args blob.
    #[inline(always)]
    pub(crate) unsafe fn arg_u64(args: u64, slot: usize) -> u64 {
        *((args as *const u64).add(slot))
    }

    #[inline(always)]
    pub(crate) fn finite_abs_max(cur: f32, v: f32) -> f32 {
        if v.is_finite() {
            let a = v.abs();
            if a > cur { a } else { cur }
        } else {
            cur
        }
    }

    #[inline(always)]
    pub(crate) fn scale_finite(v: f32, qsc: f32) -> f32 {
        if v.is_finite() { v * qsc } else { 0.0 }
    }

    #[inline(always)]
    pub(crate) unsafe fn cvt_rn_bf16x2(even: f32, odd: f32) -> u32 {
        let out: u32;
        ptx_asm!(
            "cvt.rn.bf16x2.f32 %0, %1, %2;",
            out("=r") out,
            in("f") odd,
            in("f") even,
        );
        out
    }

    /// Hardware Blackwell FP8 E4M3x2 -> 2x FP32 unpack (low 16 bits of `w16`),
    /// clamping E4M3FN NaN codes `0x7F`/`0xFF` -> `0x7E`/`0xFE` (`±448.0`) to match
    /// `verify_m4.rs:106-110` via branchless 0-register-pressure SWAR.
    #[inline(always)]
    pub(crate) unsafe fn cvt_e4m3x2_f32(w16: u32) -> (f32, f32) {
        let nan_mask = (((w16 & 0x7F7F) + 0x0101) & 0x8080) >> 7;
        let w_safe = w16 ^ nan_mask;
        let lo: u32;
        let hi: u32;
        ptx_asm!(
            "{ .reg .b16 %%hp, %%h0, %%h1; .reg .b32 %%f2; .reg .f32 %%fx, %%fy; cvt.u16.u32 %%hp, %2; cvt.rn.f16x2.e4m3x2 %%f2, %%hp; mov.b32 {%%h0, %%h1}, %%f2; cvt.f32.f16 %%fx, %%h0; cvt.f32.f16 %%fy, %%h1; mov.b32 %0, %%fx; mov.b32 %1, %%fy; }",
            out("=r") lo,
            out("=r") hi,
            in("r") w_safe,
        );
        (f32::from_bits(lo), f32::from_bits(hi))
    }

    /// Single-byte hardware E4M3 -> FP32 unpack with E4M3FN `0x7F`/`0xFF` -> `±448.0` clamp.
    #[inline(always)]
    pub(crate) unsafe fn cvt_e4m3_f32_hw(b: u8) -> f32 {
        let b_safe = if (b & 0x7F) == 0x7F { b - 1 } else { b };
        let out: u32;
        ptx_asm!(
            "{ .reg .b16 %%hp, %%h0, %%h1; .reg .b32 %%f2; .reg .f32 %%fx; cvt.u16.u32 %%hp, %1; cvt.rn.f16x2.e4m3x2 %%f2, %%hp; mov.b32 {%%h0, %%h1}, %%f2; cvt.f32.f16 %%fx, %%h0; mov.b32 %0, %%fx; }",
            out("=r") out,
            in("r") b_safe as u32,
        );
        f32::from_bits(out)
    }

    /// Coherent 16 B global vector load of 4 `f32` values (`ld.global.v4.f32`).
    #[inline(always)]
    pub(crate) unsafe fn ld_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
        let (a, b, c, d): (f32, f32, f32, f32);
        ptx_asm!(
            "ld.global.v4.f32 {%0,%1,%2,%3}, [%4];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("l") p,
            clobber("memory"),
        );
        (a, b, c, d)
    }

    /// Coherent 16 B global vector store of 4 `f32` values (`st.global.v4.f32`).
    #[inline(always)]
    pub(crate) unsafe fn st_v4_f32(p: *mut f32, a: f32, b: f32, c: f32, d: f32) {
        ptx_asm!(
            "st.global.v4.f32 [%0], {%1,%2,%3,%4};",
            in("l") p,
            in("f") a,
            in("f") b,
            in("f") c,
            in("f") d,
            clobber("memory"),
        );
    }

    /// Coherent 16 B global vector load of 4 `u32` words (`ld.global.v4.u32`).
    #[inline(always)]
    pub(crate) unsafe fn ld_v4_u32(p: *const u32) -> (u32, u32, u32, u32) {
        let (a, b, c, d): (u32, u32, u32, u32);
        ptx_asm!(
            "ld.global.v4.u32 {%0,%1,%2,%3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") p,
            clobber("memory"),
        );
        (a, b, c, d)
    }

    /// Explicit 16 B `.shared` vector load (`ld.shared.v4.f32`, `LDS.128`) from a
    /// 32-bit shared-space byte address (never collapses to generic `LD.E`).
    #[inline(always)]
    pub(crate) unsafe fn lds_v4_f32_s(saddr: u32) -> (f32, f32, f32, f32) {
        let (a, b, c, d): (f32, f32, f32, f32);
        ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        );
        (a, b, c, d)
    }

    /// Explicit 16 B `.shared` vector store (`st.shared.v4.f32`, `STS.128`) to a
    /// 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn sts_v4_f32_s(saddr: u32, a: f32, b: f32, c: f32, d: f32) {
        ptx_asm!(
            "st.shared.v4.f32 [%0], {%1,%2,%3,%4};",
            in("r") saddr,
            in("f") a,
            in("f") b,
            in("f") c,
            in("f") d,
            clobber("memory"),
        );
    }

    /// Explicit 16 B `.shared` vector store (`st.shared.v4.b32`, `STS.128`) to a
    /// 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn sts_v4_u32_s(saddr: u32, a: u32, b: u32, c: u32, d: u32) {
        ptx_asm!(
            "st.shared.v4.b32 [%0], {%1,%2,%3,%4};",
            in("r") saddr,
            in("r") a,
            in("r") b,
            in("r") c,
            in("r") d,
            clobber("memory"),
        );
    }

    /// Streaming 16 B read-only weight load (`ld.global.cs.v4.u32`).
    #[inline(always)]
    pub(crate) unsafe fn w_ldg_v4(p: *const u32) -> (u32, u32, u32, u32) {
        let (a, b, c, d): (u32, u32, u32, u32);
        ptx_asm!(
            "ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") p,
        );
        (a, b, c, d)
    }

    /// 16 B non-coherent L1-bypass + L2::256B weight load (`ld.global.nc.L1::no_allocate.L2::256B.v4.u32`).
    #[inline(always)]
    pub(crate) unsafe fn nc_ldg_v4_u32(p: *const u32) -> (u32, u32, u32, u32) {
        ld_global_nc_l1na_l2ef_256b_v4_u32(p as u64)
    }

    /// 32 B Blackwell `LDG.256` weight load (`ld.global.nc.L1::no_allocate.L2::256B.v8.u32`).
    #[inline(always)]
    pub(crate) unsafe fn w_ldg_v8(p: *const u32) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
        ld_global_nc_l1na_l2ef_256b_v8_u32(p as u64)
    }


    /// In-register 4x4 warp-quad transpose for `m16n8k32` A-fragment assembly.
    #[inline(always)]
    pub(crate) unsafe fn quad_transpose_4x4(
        w0: u32,
        w1: u32,
        w2: u32,
        w3: u32,
        tig: u32,
    ) -> (u32, u32, u32, u32) {
        let t0 = if (tig & 1) == 0 { w1 } else { w0 };
        let t1 = if (tig & 1) == 0 { w3 } else { w2 };
        let p0 = warp::shuffle_xor(t0, 1);
        let p1 = warp::shuffle_xor(t1, 1);
        let (u0, u1, u2, u3) = if (tig & 1) == 0 {
            (w0, p0, w2, p1)
        } else {
            (p0, w1, p1, w3)
        };
        let s0 = if (tig & 2) == 0 { u2 } else { u0 };
        let s1 = if (tig & 2) == 0 { u3 } else { u1 };
        let q0 = warp::shuffle_xor(s0, 2);
        let q1 = warp::shuffle_xor(s1, 2);
        if (tig & 2) == 0 {
            (u0, u1, q0, q1)
        } else {
            (q0, q1, u2, u3)
        }
    }

    /// Blackwell MXFP8 `m16n8k32` `scale_vec::1X` block-scaled E4M3xE4M3 -> FP32 MMA.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn mma_m16n8k32_e4m3(
        d0: &mut f32,
        d1: &mut f32,
        d2: &mut f32,
        d3: &mut f32,
        a0: u32,
        a1: u32,
        a2: u32,
        a3: u32,
        b0: u32,
        b1: u32,
        sfa: u32,
        sfb: u32,
    ) {
        let mut r0 = *d0;
        let mut r1 = *d1;
        let mut r2 = *d2;
        let mut r3 = *d3;
        ptx_asm!(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
            inout("+f") r0,
            inout("+f") r1,
            inout("+f") r2,
            inout("+f") r3,
            in("r") a0,
            in("r") a1,
            in("r") a2,
            in("r") a3,
            in("r") b0,
            in("r") b1,
            in("r") sfa,
            in("h") 0u16,
            in("h") 0u16,
            in("r") sfb,
            in("h") 0u16,
            in("h") 0u16,
        );
        *d0 = r0;
        *d1 = r1;
        *d2 = r2;
        *d3 = r3;
    }

    // ---- Shared Verify Tensor Core (`m16n8k32` MXFP8 + `m16n8k16` BF16) helpers ----


    /// Coherent 16 B L1-evict-last global vector load of 4 `f32` values (`ld.global.L1::evict_last.v4.f32`,
    /// NO `.nc` — coherent after `fence.acquire.gpu`, keeps activations pinned in L1 across co-resident CTAs).
    #[inline(always)]
    pub(crate) unsafe fn tc_ld_l1el_v4_f32(p: *const f32) -> (f32, f32, f32, f32) {
        let (a, b, c, d): (f32, f32, f32, f32);
        ptx_asm!(
            "ld.global.L1::evict_last.v4.f32 {%0,%1,%2,%3}, [%4];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("l") p as u64,
        );
        (a, b, c, d)
    }

    /// Explicit 1 B `.shared` byte store (`st.shared.u8`) to a 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn tc_sts_u8_s(saddr: u32, v: u8) {
        ptx_asm!(
            "st.shared.u8 [%0], %1;",
            in("r") saddr,
            in("r") v as u32,
            clobber("memory"),
        );
    }


    /// Read-only 4 B global non-coherent load (`ld.global.nc.u32`) for 4-group UE8M0 scale words.
    #[inline(always)]
    pub(crate) unsafe fn tc_ld_nc_u32(p: *const u32) -> u32 {
        let v: u32;
        ptx_asm!("ld.global.nc.u32 %0, [%1];", out("=r") v, in("l") p as u64);
        v
    }

    /// Explicit 4 B `.shared` word load (`ld.shared.u32`) from a 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn tc_lds_u32_s(saddr: u32) -> u32 {
        let v: u32;
        ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr);
        v
    }

    /// Explicit 4 B `.shared` word store (`st.shared.u32`) to a 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn tc_sts_u32_s(saddr: u32, v: u32) {
        ptx_asm!(
            "st.shared.u32 [%0], %1;",
            in("r") saddr,
            in("r") v,
            clobber("memory"),
        );
    }

    /// Explicit 4 B `.shared` float load (`ld.shared.f32`) from a 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn tc_lds_f32_s(saddr: u32) -> f32 {
        let v: f32;
        ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
        v
    }

    /// Explicit 4 B `.shared` float store (`st.shared.f32`) to a 32-bit shared-space byte address.
    #[inline(always)]
    pub(crate) unsafe fn tc_sts_f32_s(saddr: u32, v: f32) {
        ptx_asm!(
            "st.shared.f32 [%0], %1;",
            in("r") saddr,
            in("f") v,
            clobber("memory"),
        );
    }

    /// SM120 BF16 Tensor Core MMA: `D[16x8] += A[16x16] * B[16x8]` with pure-SSA `f32` outputs.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn tc_mma_m16n8k16_bf16(
        mut d0: f32,
        mut d1: f32,
        mut d2: f32,
        mut d3: f32,
        a0: u32,
        a1: u32,
        a2: u32,
        a3: u32,
        b0: u32,
        b1: u32,
    ) -> (f32, f32, f32, f32) {
        ptx_asm!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};",
            inout("+f") d0,
            inout("+f") d1,
            inout("+f") d2,
            inout("+f") d3,
            in("r") a0,
            in("r") a1,
            in("r") a2,
            in("r") a3,
            in("r") b0,
            in("r") b1,
        );
        (d0, d1, d2, d3)
    }

    /// SM120 `m16n8k32` `scale_vec::1X` SFA lane mapping:
    /// returns `(sfa_lo, src_lane_hi)` where each lane loads 4 group scales `sc4_lo` for
    /// tile-local row `sfa_lo in 0..16` and obtains `sc4_hi` (row `min(sfa_lo+4, sfa_lo)`)
    /// via `warp::shuffle(sc4_lo, src_lane_hi)` with zero SMEM and all 32 lanes populated.
    #[inline(always)]
    pub(crate) fn tc_sfa_lane_info(lane: u32) -> (u32, u32) {
        let sfa_lo = ((lane & 1) << 3) | (lane >> 2);
        let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
        let src_lane_hi = ((sfa_hi & 7) << 2) | (sfa_hi >> 3);
        (sfa_lo, src_lane_hi)
    }

    /// Pre-quantize FP32 activations `x[0..n_rows, k_start .. k_start + N_GROUPS*32]` ONCE
    /// across all 256 threads into zero-bank-conflict `m16n8k32` B-fragment SMEM:
    /// - `sh_x_s`: `[N_GROUPS][2][32] u32` (`N_GROUPS * 256 B`; lane `l = (tok << 2) | q` reads
    ///   `b0` at `(g << 8) + (l << 2)` and `b1` at `(g << 8) + 128 + (l << 2)`).
    /// - `sh_xs_s`: `[8][N_GROUPS] u8` (`8 * N_GROUPS B` at 32-bit shared-space byte address;
    ///   `N_GROUPS % 4 == 0` so 4 groups' `sfb` bytes load in one 32-bit `LDS`).
    /// Uses coherent `L1::evict_last` `v4.f32` loads (shared across co-resident CTAs) and skips
    /// rows `4..8` completely (`2x` fewer iterations) when `n_rows <= 4`. Caller issues `bar.sync 0, 256`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn tc_stage_x_e4m3_groups<const N_GROUPS: u32>(
        x_base: *const f32,
        x_stride_f32: u32,
        k_start: u32,
        n_rows: u32,
        sh_x_s: u32,
        sh_xs_s: u32,
        tid: u32,
    ) {
        let wy = tid >> 5;
        let lane = tid & 31;
        let q = lane & 3;
        let x_al16 = ((x_base as usize) & 15) == 0 && (x_stride_f32 & 3) == 0;

        macro_rules! quant_one {
            ($g:expr, $tok:expr, $lane_dst:expr) => {{
                let active = ($g) < N_GROUPS && ($tok) < n_rows;
                let (x0, x1, x2, x3, x4, x5, x6, x7) = if active {
                    let xp = x_base.add(
                        (($tok) as usize) * (x_stride_f32 as usize)
                            + (k_start + (($g) << 5) + (q << 2)) as usize,
                    );
                    if x_al16 {
                        let (a0, a1, a2, a3) = tc_ld_l1el_v4_f32(xp);
                        let (a4, a5, a6, a7) = tc_ld_l1el_v4_f32(xp.add(16));
                        (a0, a1, a2, a3, a4, a5, a6, a7)
                    } else {
                        (
                            *xp,
                            *xp.add(1),
                            *xp.add(2),
                            *xp.add(3),
                            *xp.add(16),
                            *xp.add(17),
                            *xp.add(18),
                            *xp.add(19),
                        )
                    }
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                let mut amax = 0.0f32;
                amax = finite_abs_max(amax, x0);
                amax = finite_abs_max(amax, x1);
                amax = finite_abs_max(amax, x2);
                amax = finite_abs_max(amax, x3);
                amax = finite_abs_max(amax, x4);
                amax = finite_abs_max(amax, x5);
                amax = finite_abs_max(amax, x6);
                amax = finite_abs_max(amax, x7);
                let sh1 = warp::shuffle_xor_f32(amax, 1);
                if sh1 > amax {
                    amax = sh1;
                }
                let sh2 = warp::shuffle_xor_f32(amax, 2);
                if sh2 > amax {
                    amax = sh2;
                }
                if active {
                    let sb = prompt_mma::pm_ue8m0_for_e4m3(amax);
                    let qsc = prompt_mma::pm_ue8m0_inv(sb);
                    let b0 = (prompt_mma::pm_cvt_e4m3x2(
                        scale_finite(x0, qsc),
                        scale_finite(x1, qsc),
                    ) as u32)
                        | ((prompt_mma::pm_cvt_e4m3x2(
                            scale_finite(x2, qsc),
                            scale_finite(x3, qsc),
                        ) as u32)
                            << 16);
                    let b1 = (prompt_mma::pm_cvt_e4m3x2(
                        scale_finite(x4, qsc),
                        scale_finite(x5, qsc),
                    ) as u32)
                        | ((prompt_mma::pm_cvt_e4m3x2(
                            scale_finite(x6, qsc),
                            scale_finite(x7, qsc),
                        ) as u32)
                            << 16);
                    let g_off = sh_x_s + (($g) << 8) + (($lane_dst) << 2);
                    tc_sts_u32_s(g_off, b0);
                    tc_sts_u32_s(g_off + 128, b1);
                    if q == 0 {
                        tc_sts_u8_s(sh_xs_s + ($tok) * N_GROUPS + ($g), sb);
                    }
                }
            }};
        }

        if n_rows <= 4 {
            let half = lane >> 4;
            let tok = (lane >> 2) & 3;
            let lane_dst = (tok << 2) | q;
            let mut g_base = wy << 1;
            while g_base < N_GROUPS {
                ptx_asm!("", inout("+r") g_base);
                let g = g_base + half;
                quant_one!(g, tok, lane_dst);
                g_base += 16;
            }
        } else {
            let tok = lane >> 2;
            let mut g = wy;
            while g < N_GROUPS {
                ptx_asm!("", inout("+r") g);
                quant_one!(g, tok, lane);
                g += 8;
            }
        }
    }

    /// Single `k128` (`4` groups = `128` E4M3 elems) `m16n8k32` MXFP8 Tensor Core step from
    /// pre-loaded `LDG.256` `(w0, w1)` weight tuples and `sc4_lo` into `(d0..d3)`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn tc_m16n8k32_k128_step(
        mut d0: f32,
        mut d1: f32,
        mut d2: f32,
        mut d3: f32,
        w0: (u64, u64, u64, u64),
        w1: (u64, u64, u64, u64),
        sc4_lo: u32,
        src_lane_hi: u32,
        sh_x_g0_s: u32,
        sfb4: u32,
        tok_live: bool,
        q: u32,
    ) -> (f32, f32, f32, f32) {
        let sc4_hi = warp::shuffle(sc4_lo, src_lane_hi);
        let (a0_0, a0_1, a0_2, a0_3) = quad_transpose_4x4(
            w0.0 as u32,
            (w0.0 >> 32) as u32,
            w0.1 as u32,
            (w0.1 >> 32) as u32,
            q,
        );
        let (a2_0, a2_1, a2_2, a2_3) = quad_transpose_4x4(
            w0.2 as u32,
            (w0.2 >> 32) as u32,
            w0.3 as u32,
            (w0.3 >> 32) as u32,
            q,
        );
        let (a1_0, a1_1, a1_2, a1_3) = quad_transpose_4x4(
            w1.0 as u32,
            (w1.0 >> 32) as u32,
            w1.1 as u32,
            (w1.1 >> 32) as u32,
            q,
        );
        let (a3_0, a3_1, a3_2, a3_3) = quad_transpose_4x4(
            w1.2 as u32,
            (w1.2 >> 32) as u32,
            w1.3 as u32,
            (w1.3 >> 32) as u32,
            q,
        );
        macro_rules! grp_mma {
            ($j:literal, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                let (b0, b1) = if tok_live {
                    (
                        tc_lds_u32_s(sh_x_g0_s + ($j * 256)),
                        tc_lds_u32_s(sh_x_g0_s + ($j * 256 + 128)),
                    )
                } else {
                    (0u32, 0u32)
                };
                let sfa = ((sc4_lo >> ($j * 8)) & 0xFF) | (((sc4_hi >> ($j * 8)) & 0xFF) << 8);
                let sfb = (sfb4 >> ($j * 8)) & 0xFF;
                mma_m16n8k32_e4m3(
                    &mut d0, &mut d1, &mut d2, &mut d3, $a0, $a1, $a2, $a3, b0, b1, sfa, sfb,
                );
            }};
        }
        grp_mma!(0, a0_0, a1_0, a2_0, a3_0);
        grp_mma!(1, a0_1, a1_1, a2_1, a3_1);
        grp_mma!(2, a0_2, a1_2, a2_2, a3_2);
        grp_mma!(3, a0_3, a1_3, a2_3, a3_3);
        (d0, d1, d2, d3)
    }



    /// Blackwell 128-bit (`16 B/lane` = `512 B/warp`) non-coherent L1-bypass +
    /// `L2::256B` sector-prefetch read-only weight load
    /// (`ld.global.nc.L1::no_allocate.L2::256B.v4.u32`, verified in CUDA 13.4
    /// `cccl/cuda/__ptx/instructions/generated/ld.h:3837`, PTX ISA >= 7.4).
    /// Hardware L2 streaming eviction for static weights outside `d_hot_arena` is
    /// enforced by `CU_ACCESS_POLICY_WINDOW` (`missProp = STREAMING`). Caller MUST
    /// guarantee `ptr % 16 == 0` and read-only immutability (V7).
    #[inline(always)]
    pub(crate) unsafe fn ld_global_nc_l1na_l2ef_256b_v4_u32(
        ptr: u64,
    ) -> (u32, u32, u32, u32) {
        let (a, b, c, d): (u32, u32, u32, u32);
        ptx_asm!(
            "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];",
            out("=r") a,
            out("=r") b,
            out("=r") c,
            out("=r") d,
            in("l") ptr,
        );
        (a, b, c, d)
    }

    /// Blackwell PTX 8.7 `cvt.rn.f16x2.e2m1x2` + exact `f16 -> f32 -> bf16x2` unpack of
    /// two packed NVFP4 nibbles in `byte_u32 & 0xFF` into `bf16x2`
    /// (`low16 = low nibble`, `high16 = high nibble`), legal on `.version 9.1` `.target sm_120a`
    /// (`cvt.rn.bf16x2.e2m1x2` requires PTX 9.2) and preserving `e2m1_val`'s exact S01 parity
    /// pin (`0x8 -> +0.0` via branchless mask).
    #[inline(always)]
    pub(crate) unsafe fn cvt_e2m1x2_bf16x2_s01(byte_u32: u32) -> u32 {
        let nz = (byte_u32 | (byte_u32 >> 1) | (byte_u32 >> 2)) & 0x11;
        let clean = ((byte_u32 & 0xFF) & !((!nz & 0x11) << 3)) as u16;
        let out: u32;
        ptx_asm!(
            "{ .reg .b8 %%t0, %%tz; .reg .b16 %%h0, %%h1; .reg .f32 %%f0, %%f1; mov.b16 {%%t0, %%tz}, %1; cvt.rn.f16x2.e2m1x2 %0, %%t0; mov.b32 {%%h0, %%h1}, %0; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; cvt.rn.bf16x2.f32 %0, %%f1, %%f0; }",
            out("=r") out,
            in("h") clean,
        );
        out
    }

    /// Single-instruction hardware warp unsigned max reduction (`redux.sync.max.u32`)
    /// across full active mask `0xFFFF_FFFF` (`sm_80+`). Caller must ensure all 32 lanes
    /// are converged.
    #[inline(always)]
    pub(crate) unsafe fn redux_max_u32(v: u32) -> u32 {
        warp::redux_sync_max_u32(0xFFFF_FFFF, v)
    }


    #[inline(always)]
    unsafe fn fresh_grid_dim_x() -> usize {
        let gx: u32;
        ptx_asm!("mov.u32 %0, %%nctaid.x;", out("=r") gx, clobber("memory"));
        gx as usize
    }

    #[inline(always)]
    unsafe fn fresh_bx_u32() -> u32 {
        let bx: u32;
        ptx_asm!("mov.u32 %0, %%ctaid.x;", out("=r") bx, clobber("memory"));
        bx
    }

    #[inline(always)]
    unsafe fn is_cta_leader_fresh() -> bool {
        let r: u32;
        ptx_asm!(
            "{ .reg .u32 %%tx, %%ty; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; or.b32 %0, %%tx, %%ty; }",
            out("=r") r,
            clobber("memory"),
        );
        r == 0
    }

    /// Weighted 20x19 two-level barrier fold for the 376-CTA Blackwell resident
    /// grid (`18` groups of `20` adding `2` + `1` group of `16` adding `11`
    /// = `47 == FUSED_INC`), cutting hot `done[]` atomic contention `47 -> 19`
    /// (`-59.6%`) while keeping `FUSED_INC = 47`, `STAGE_GROUPS = 188`, and all
    /// host/device counter formulas 100% invariant. Non-376 test grids (e.g.
    /// 752-CTA `stage_bench`/`fused_step`) keep the exact `FOLD = 8` (`delta = 1`)
    /// path. Call ONLY inside `if is_cta_leader_fresh()` after `bar.sync 2`.
    #[inline(always)]
    unsafe fn barrier_fold_arrive(grp: *mut u64, stage: usize) -> u64 {
        let mut grp_f = grp;
        ptx_asm!("", inout("+l") grp_f, clobber("memory"));
        let bx32 = fresh_bx_u32();
        if fresh_grid_dim_x() == fused::FUSED_CTAS {
            let (g, is_tail) = if bx32 < 360 { (bx32 / 20, false) } else { (18u32, true) };
            let grp_idx = (stage as u32 * STAGE_GROUPS as u32 + g) * STAGE_STRIDE as u32;
            let o = atom_release_gpu_add_u64(grp_f.add(grp_idx as usize));
            if !is_tail {
                if (o % 20) == 19 {
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                    2u64
                } else {
                    0u64
                }
            } else if (o & 15) == 15 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                11u64
            } else {
                0u64
            }
        } else {
            let grp_idx = (stage as u32 * STAGE_GROUPS as u32 + bx32 / (FOLD as u32))
                * STAGE_STRIDE as u32;
            let o = atom_release_gpu_add_u64(grp_f.add(grp_idx as usize));
            if (o & ((FOLD as u64) - 1)) == (FOLD as u64) - 1 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                1u64
            } else {
                0u64
            }
        }
    }

    /// Localize `done.add(stage * STAGE_STRIDE)` inside cold leader branches when
    /// `stage != 0` so LLVM does not hoist `done + stage * 128` into a permanent
    /// 64-bit register pair across the outer layer loop.
    #[inline(always)]
    unsafe fn stage_done_ptr(done: *mut u64, stage: usize) -> *mut u64 {
        let mut d = done;
        if stage != 0 {
            ptx_asm!("", inout("+l") d, clobber("memory"));
        }
        d.add(stage * STAGE_STRIDE)
    }

    /// Opaque barrier token connecting [`stage_arrive`] to [`stage_wait`].
    /// Holds only uniform `target` and launch-relative ordinal `k32` (`0 B` SMEM).
    #[must_use = "StageToken must be passed to stage_wait to complete the grid barrier"]
    #[derive(Clone, Copy)]
    pub struct StageToken {
        pub target: u64,
        pub k32: u32,
    }

    /// Split-phase grid barrier, phase 1 (CTA rendezvous + L2 arrival publish).
    #[inline(always)]
    pub(crate) unsafe fn stage_arrive_diag(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        target: u64,
        k: u64,
        stage: usize,
        _bx: usize,
        last: bool,
        diag: *mut u32,
    ) -> StageToken {
        let _ = diag;

        // Intra-CTA rendezvous on GRID_BARRIER_ID = 2 before publishing arrival.
        ptx_asm!("bar.sync 2;", clobber("memory"));

        if is_cta_leader_fresh() {
            let delta = barrier_fold_arrive(grp, stage);
            if delta != 0 {
                if stage == fused::VERIFY_BANK {
                    if last {
                        let mut tgt = target;
                        ptx_asm!("", inout("+l") tgt);
                        let od = atom_release_gpu_add_u64_off640_val(done, delta);
                        if od + delta == tgt {
                            let mut ep = epoch;
                            ptx_asm!("", inout("+l") ep, clobber("memory"));
                            red_release_gpu_add_u64(ep);
                        }
                    } else {
                        red_release_gpu_add_u64_off640_val(done, delta);
                    }
                } else if stage == fused::MIXED_BANK {
                    if last {
                        let mut tgt = target;
                        ptx_asm!("", inout("+l") tgt);
                        let od = atom_release_gpu_add_u64_off384_val(done, delta);
                        if od + delta == tgt {
                            let mut ep = epoch;
                            ptx_asm!("", inout("+l") ep, clobber("memory"));
                            red_release_gpu_add_u64(ep);
                        }
                    } else {
                        red_release_gpu_add_u64_off384_val(done, delta);
                    }
                } else {
                    let d_ptr = stage_done_ptr(done, stage);
                    if last {
                        let mut tgt = target;
                        ptx_asm!("", inout("+l") tgt);
                        let od = atom_release_gpu_add_u64_val(d_ptr, delta);
                        if od + delta == tgt {
                            let mut ep = epoch;
                            ptx_asm!("", inout("+l") ep, clobber("memory"));
                            red_release_gpu_add_u64(ep);
                        }
                    } else {
                        red_release_gpu_add_u64_val(d_ptr, delta);
                    }
                }
            }
        }

        StageToken { target, k32: k as u32 }
    }

    /// Split-phase grid barrier, phase 2 (leader acquire-wait + CTA release).
    ///
    /// H2 participation stamping (`done.add(PART_OFF_VISIT + site)`) runs **after**
    /// `bar.sync 2` using `site = (tok.k as u32) - 1` — zero 64-bit
    /// `mul.hi.u64` divisions, zero hoisted `%nctaid.x` / `%ctaid.x` / `%tid`
    /// registers, and zero delay on the closing `bar.sync 2`.
    #[inline(always)]
    pub(crate) unsafe fn stage_wait_diag(
        done: *mut u64,
        tok: StageToken,
        stage: usize,
        bx: usize,
        diag: *mut u32,
    ) {
        // Re-read %ctaid.x locally in the cold/leader branches so `bx` never spans
        // `[stage_arrive, prefetch, bar.sync 2]`.
        let _ = bx;
        let mut arrived = diag.is_null();
        if is_cta_leader_fresh() {
            let mut wait_target = tok.target;
            ptx_asm!("", inout("+l") wait_target);
            let mut spins: u32 = 0;
            if stage == fused::VERIFY_BANK {
                loop {
                    if ld_relaxed_gpu_u64_off640(done) >= wait_target {
                        arrived = true;
                        break;
                    }
                    if !diag.is_null() {
                        spins += 1;
                        if spins > 1_000_000 {
                            ptx_asm!("nanosleep.u32 256;");
                        } else if spins > 64 {
                            ptx_asm!("nanosleep.u32 32;");
                        }
                        if spins > 5_000_000 {
                            let mut diag_ptr = diag;
                            ptx_asm!("", inout("+l") diag_ptr, clobber("memory"));
                            let cur_diag = ld_relaxed_gpu_u64_off640(done);
                            *diag_ptr.add(stage * 1024 + fresh_bx_u32() as usize) =
                                0x8000_0000 | (cur_diag as u32 & 0x7fff_ffff);
                            break;
                        }
                    }
                }
            } else if stage == fused::MIXED_BANK {
                loop {
                    if ld_relaxed_gpu_u64_off384(done) >= wait_target {
                        arrived = true;
                        break;
                    }
                    if !diag.is_null() {
                        spins += 1;
                        if spins > 1_000_000 {
                            ptx_asm!("nanosleep.u32 256;");
                        } else if spins > 64 {
                            ptx_asm!("nanosleep.u32 32;");
                        }
                        if spins > 5_000_000 {
                            let mut diag_ptr = diag;
                            ptx_asm!("", inout("+l") diag_ptr, clobber("memory"));
                            let cur_diag = ld_relaxed_gpu_u64_off384(done);
                            *diag_ptr.add(stage * 1024 + fresh_bx_u32() as usize) =
                                0x8000_0000 | (cur_diag as u32 & 0x7fff_ffff);
                            break;
                        }
                    }
                }
            } else {
                let d_ptr = stage_done_ptr(done, stage);
                loop {
                    if ld_relaxed_gpu_u64(d_ptr) >= wait_target {
                        arrived = true;
                        break;
                    }
                    if !diag.is_null() {
                        spins += 1;
                        if spins > 1_000_000 {
                            ptx_asm!("nanosleep.u32 256;");
                        } else if spins > 64 {
                            ptx_asm!("nanosleep.u32 32;");
                        }
                        if spins > 5_000_000 {
                            let mut diag_ptr = diag;
                            ptx_asm!("", inout("+l") diag_ptr, clobber("memory"));
                            let cur_diag = ld_relaxed_gpu_u64(d_ptr);
                            *diag_ptr.add(stage * 1024 + fresh_bx_u32() as usize) =
                                0x8000_0000 | (cur_diag as u32 & 0x7fff_ffff);
                            break;
                        }
                    }
                }
            }
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        }

        // Release all 256 threads into stage k+1 before any CTA-0 H2 stamp.
        ptx_asm!("bar.sync 2;", clobber("memory"));

        // H2 per-boundary participation stamp: off critical path, division-free,
        // and gated on `done[1] == 0` (zero extra GPRs; skipped in Rate serving).
        if stage == 0 && arrived {
            let k32 = tok.k32;
            if k32 > 0
                && is_cta_leader_fresh()
                && fresh_bx_u32() == 0
                && ld_relaxed_gpu_u64_off8(done) == 0
                && fold_inc(fresh_grid_dim_x()) == fused::FUSED_INC
            {
                let site = (k32 - 1) as usize;
                if site < PART_SLOTS {
                    let mut done = done;
                    ptx_asm!("", inout("+l") done, clobber("memory"));
                    let vp = done.add(PART_OFF_VISIT + site);
                    red_release_gpu_add_u64(vp);
                }
            }
        }
    }

    /// Stage-6 1-hop fire-and-forget split-phase arrival (Bank 0, non-last boundaries).
    ///
    /// Issues a single non-blocking `red.release.gpu.global.add.u32 [done + 64], 1` per
    /// CTA leader (eliminating 2-hop `atom.acq_rel` + arrival `CCTL.IVALL` + `% 20` magic
    /// division across all 195 Decode boundaries) while keeping `done[0]` and `epoch`
    /// identical on `last`.
    #[inline(always)]
    pub(crate) unsafe fn stage_arrive_fast(done: *mut u64, _grp: *mut u64) {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            red_release_gpu_add_u32_off64(d);
        }
    }

    /// Branchless `if val == 0 { fallback } else { val }` via `selp.u32`, keeping `val`
    /// strictly read-only (`in("r")`) so LLVM cannot coalesce a CFG PHI onto a kernel
    /// parameter register (`%r_nb = ld.param.b32`), preserving zero-GPR `LDC` rematerialization.
    #[inline(always)]
    unsafe fn sel_if_zero_u32(val: u32, fallback: u32) -> u32 {
        let out: u32;
        ptx_asm!(
            "{ .reg .pred %%p; setp.eq.u32 %%p, %1, 0; selp.u32 %0, %2, %1, %%p; }",
            out("=r") out,
            in("r") val,
            in("r") fallback,
        );
        out
    }

    /// Read-only opaque `u32` copy (`mov.u32 %0, %1;`) so LLVM never redefines or coalesces
    /// a kernel parameter register (`n_bound` / `n_layers`) in place at its last use.
    #[inline(always)]
    unsafe fn copy_ro_u32(val: u32) -> u32 {
        let out: u32;
        ptx_asm!("mov.u32 %0, %1;", out("=r") out, in("r") val, clobber("memory"));
        out
    }

    /// Stage-6/S7-1A zero-live-GPR Bank-0 1-hop decode split-phase wait (`fused_decode` / `fused_compose`).
    ///
    /// Computes `k_rel`, `k_ord`, `nb_eff`, `*epoch`, and `fast_ord` strictly inside
    /// `if is_cta_leader_fresh()` from raw kernel parameters so ZERO `done`/`epoch`/`nb`/
    /// `fast_base_ord`/`k_ord` GPRs live across the 48 decode layers or the `[arrive, wait]` window.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_wait_decode_fast_ep(
        done: *mut u64,
        epoch: *mut u64,
        nb: u32,
        n_layers: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        is_composed: bool,
    ) {
        if is_cta_leader_fresh() {
            let mut d = done;
            let mut ep = epoch;
            ptx_asm!("", inout("+l") d, inout("+l") ep, clobber("memory"));
            let nb_c = copy_ro_u32(nb);
            let nb_eff = if nb_c == 0 {
                let nl_c = copy_ro_u32(n_layers);
                if is_composed {
                    fused::n_bound_composed(nl_c, fused_draft::DRAFT_LAYERS)
                } else {
                    fused::n_bound_decode(nl_c)
                }
            } else {
                nb_c
            };
            let k_rel = if mode == 0 {
                fused::decode_k_at(0, 0, off)
            } else {
                fused::decode_k_at(mode, copy_ro_u32(idx), off)
            };
            let k_ord = k0.wrapping_add(k_rel);
            let eph = ld_relaxed_gpu_u64(ep) as u32;
            let mut fo = eph.wrapping_mul(nb_eff).wrapping_add(k_ord);
            ptx_asm!("", inout("+r") fo);
            let mut wt = fo.wrapping_mul(fresh_grid_dim_x() as u32);
            ptx_asm!("", inout("+r") wt);
            loop {
                if (ld_relaxed_gpu_u32_off64(d).wrapping_sub(wt) as i32) >= 0 {
                    break;
                }
            }
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh()
            && fresh_bx_u32() == 0
            && ld_relaxed_gpu_u64_off8(done) == 0
            && fold_inc(fresh_grid_dim_x()) == fused::FUSED_INC
        {
            let k_rel = if mode == 0 {
                fused::decode_k_at(0, 0, off)
            } else {
                fused::decode_k_at(mode, copy_ro_u32(idx), off)
            };
            let k_ord = k0.wrapping_add(k_rel);
            if k_ord > 0 {
                let site = (k_ord - 1) as usize;
                if site < PART_SLOTS {
                    let mut d = done;
                    ptx_asm!("", inout("+l") d, clobber("memory"));
                    red_release_gpu_add_u64(d.add(PART_OFF_VISIT + site));
                }
            }
        }
    }

    /// Stage-6/S7-1A zero-live-GPR Bank-0 1-hop decode barrier (`fused_decode` / `fused_compose`).
    ///
    /// On `!last`, fires `red.release.gpu.global.add.u32 [done + 64], 1` IMMEDIATELY after
    /// `bar.sync 2` so the leader-only `k_ord`/`nb_eff`/`*epoch` recomputation overlaps the
    /// L2 arrival RTT (`0` extra latency, `0` live `done`/`epoch`/`nb`/`fast_base_ord` GPRs).
    /// On `last`, samples `*epoch` strictly before `atom.acq_rel.gpu.global.add.u32 [done + 64], 1`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_sync_decode_fast_ep(
        done: *mut u64,
        _grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        n_layers: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        is_composed: bool,
        last: bool,
    ) {
        if !last {
            ptx_asm!("bar.sync 2;", clobber("memory"));
            if is_cta_leader_fresh() {
                let mut d = done;
                ptx_asm!("", inout("+l") d, clobber("memory"));
                red_release_gpu_add_u32_off64(d);
                let mut ep = epoch;
                ptx_asm!("", inout("+l") ep, clobber("memory"));
                let nb_c = copy_ro_u32(nb);
                let nb_eff = if nb_c == 0 {
                    let nl_c = copy_ro_u32(n_layers);
                    if is_composed {
                        fused::n_bound_composed(nl_c, fused_draft::DRAFT_LAYERS)
                    } else {
                        fused::n_bound_decode(nl_c)
                    }
                } else {
                    nb_c
                };
                let k_rel = if mode == 0 {
                    fused::decode_k_at(0, 0, off)
                } else {
                    fused::decode_k_at(mode, copy_ro_u32(idx), off)
                };
                let k_ord = k0.wrapping_add(k_rel);
                let eph = ld_relaxed_gpu_u64(ep) as u32;
                let mut fo = eph.wrapping_mul(nb_eff).wrapping_add(k_ord);
                ptx_asm!("", inout("+r") fo);
                let mut wt = fo.wrapping_mul(fresh_grid_dim_x() as u32);
                ptx_asm!("", inout("+r") wt);
                loop {
                    if (ld_relaxed_gpu_u32_off64(d).wrapping_sub(wt) as i32) >= 0 {
                        break;
                    }
                }
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
            ptx_asm!("bar.sync 2;", clobber("memory"));
            if is_cta_leader_fresh()
                && fresh_bx_u32() == 0
                && ld_relaxed_gpu_u64_off8(done) == 0
                && fold_inc(fresh_grid_dim_x()) == fused::FUSED_INC
            {
                let k_rel = if mode == 0 {
                    fused::decode_k_at(0, 0, off)
                } else {
                    fused::decode_k_at(mode, copy_ro_u32(idx), off)
                };
                let k_ord = k0.wrapping_add(k_rel);
                if k_ord > 0 {
                    let site = (k_ord - 1) as usize;
                    if site < PART_SLOTS {
                        let mut d = done;
                        ptx_asm!("", inout("+l") d, clobber("memory"));
                        red_release_gpu_add_u64(d.add(PART_OFF_VISIT + site));
                    }
                }
            }
            return;
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut d = done;
            let mut ep = epoch;
            ptx_asm!("", inout("+l") d, inout("+l") ep, clobber("memory"));
            let nb_c = copy_ro_u32(nb);
            let nb_eff = if nb_c == 0 {
                let nl_c = copy_ro_u32(n_layers);
                if is_composed {
                    fused::n_bound_composed(nl_c, fused_draft::DRAFT_LAYERS)
                } else {
                    fused::n_bound_decode(nl_c)
                }
            } else {
                nb_c
            };
            let k_rel = if mode == 0 {
                fused::decode_k_at(0, 0, off)
            } else {
                fused::decode_k_at(mode, copy_ro_u32(idx), off)
            };
            let k_ord = k0.wrapping_add(k_rel);
            let eph_cur = ld_relaxed_gpu_u64(ep);
            let gx = fresh_grid_dim_x();
            let inc = fold_inc(gx);
            let mut fo = (eph_cur as u32).wrapping_mul(nb_eff).wrapping_add(k_ord);
            ptx_asm!("", inout("+r") fo);
            let fast_tgt = fo.wrapping_mul(gx as u32);
            if k_ord == nb_eff {
                let target_done0 = (eph_cur * (nb_eff as u64) + (k_ord as u64)) * inc;
                let old = atom_acq_rel_gpu_add_u32_off64(d);
                if old.wrapping_add(1) == fast_tgt {
                    red_release_gpu_add_u64(ep);
                    red_release_gpu_add_u64_val(d, (nb_eff as u64) * inc);
                } else {
                    let mut td = target_done0;
                    ptx_asm!("", inout("+l") td);
                    loop {
                        if ld_relaxed_gpu_u64(d) >= td {
                            break;
                        }
                    }
                    ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                }
            } else {
                red_release_gpu_add_u32_off64(d);
                let mut wt = fast_tgt;
                ptx_asm!("", inout("+r") wt);
                loop {
                    if (ld_relaxed_gpu_u32_off64(d).wrapping_sub(wt) as i32) >= 0 {
                        break;
                    }
                }
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh()
            && fresh_bx_u32() == 0
            && ld_relaxed_gpu_u64_off8(done) == 0
            && fold_inc(fresh_grid_dim_x()) == fused::FUSED_INC
        {
            let k_rel = if mode == 0 {
                fused::decode_k_at(0, 0, off)
            } else {
                fused::decode_k_at(mode, copy_ro_u32(idx), off)
            };
            let k_ord = k0.wrapping_add(k_rel);
            if k_ord > 0 {
                let site = (k_ord - 1) as usize;
                if site < PART_SLOTS {
                    let mut d = done;
                    ptx_asm!("", inout("+l") d, clobber("memory"));
                    red_release_gpu_add_u64(d.add(PART_OFF_VISIT + site));
                }
            }
        }
    }

    /// Zero-live-GPR `MIXED_BANK` 1-hop split-phase wait (`+448 B`) for `decode_round` inside `fused_mixed`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_wait_decode_mixed_ep(
        done: *mut u64,
        epoch: *mut u64,
        nb: u32,
        n_layers: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
    ) {
        if is_cta_leader_fresh() {
            let nl_c = copy_ro_u32(n_layers);
            let nb_eff = sel_if_zero_u32(nb, fused::n_bound_mixed(nl_c, fused_draft::DRAFT_LAYERS));
            let k_rel = if mode == 0 {
                fused::decode_k_at(0, 0, off)
            } else {
                fused::decode_k_at(mode, copy_ro_u32(idx), off)
            };
            let k_ord = k0.wrapping_add(k_rel);
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            let mut ep = epoch;
            ptx_asm!("", inout("+l") ep, clobber("memory"));
            let eph = ld_relaxed_gpu_u64(ep);
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_eff as u64,
                in("l") k_ord as u64,
                clobber("memory"),
            );
            stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), fused::MIXED_BANK);
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
    }

    /// Zero-live-GPR `MIXED_BANK` 1-hop synchronous barrier (`+448 B`) for `decode_round` inside `fused_mixed`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_sync_decode_mixed_ep(
        done: *mut u64,
        _grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        n_layers: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        allow_last: bool,
    ) {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            let mut ep = epoch;
            ptx_asm!("", inout("+l") ep, clobber("memory"));
            if !allow_last {
                red_release_gpu_add_u64_off448(d);
            }
            let nl_c = copy_ro_u32(n_layers);
            let nb_eff = sel_if_zero_u32(nb, fused::n_bound_mixed(nl_c, fused_draft::DRAFT_LAYERS));
            let k_rel = if mode == 0 {
                fused::decode_k_at(0, 0, off)
            } else {
                fused::decode_k_at(mode, copy_ro_u32(idx), off)
            };
            let k_ord = k0.wrapping_add(k_rel);
            let eph = ld_relaxed_gpu_u64(ep);
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_eff as u64,
                in("l") k_ord as u64,
                clobber("memory"),
            );
            if allow_last && k_ord == nb_eff {
                stage_finish_last_1hop_u64(d, ep, s, nb_eff, fused::MIXED_BANK);
            } else {
                if allow_last {
                    red_release_gpu_add_u64_off448(d);
                }
                stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), fused::MIXED_BANK);
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
    }

    /// `verify_round` / `batch_decode_round` / `prefill_round` / `mixed` 1-hop non-last
    /// split-phase barrier arrive (`red.release.gpu.global.add.u64 [done + bank*128 + 64], 1`).
    #[inline(always)]
    pub(crate) unsafe fn stage_arrive_verify(
        done: *mut u64,
        grp: *mut u64,
        stage: usize,
    ) {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            // Inside `is_cta_leader_fresh()`, `%tid.x == 0`: perturb `done` by `cvt.u64.u32 %tid.x`
            // so `ptxas` Global CSE never hoists `done + bank*128 + 64` across adjacent stages.
            let d_u: u64;
            ptx_asm!(
                "{ .reg .u32 %%tx; .reg .u64 %%tx64; mov.u32 %%tx, %%tid.x; cvt.u64.u32 %%tx64, %%tx; add.u64 %0, %1, %%tx64; }",
                out("=l") d_u,
                in("l") done as u64,
                clobber("memory"),
            );
            let d = d_u as *mut u64;
            if is_1hop_u64_bank(stage) {
                stage_red_1hop_u64(d, stage);
            } else {
                let mut g = grp;
                ptx_asm!("", inout("+l") g, clobber("memory"));
                let delta = barrier_fold_arrive(g, stage);
                if delta != 0 {
                    red_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta);
                }
            }
        }
    }

    /// Leader relaxed-spin + single `fence.acquire.gpu` wait loop on bank `stage`
    /// with immediate offsets for `PREFILL_BANK` (`+256`), `MIXED_BANK` (`+384`),
    /// `VERIFY_BANK` (`+640`), `BATCH_BANK` (`+768`), and `DRAFT_BANK` (`+128`).
    /// Eliminates the `CCTL.IVALL` SM L1 flush storm across co-resident peer CTAs.
    /// Call ONLY inside `if is_cta_leader_fresh()`.
    #[inline(always)]
    unsafe fn stage_spin_wait_bank(done: *mut u64, wait_target: u64, stage: usize) {
        let mut wt = wait_target;
        ptx_asm!("", inout("+l") wt);
        if stage == fused::VERIFY_BANK {
            loop {
                if ld_relaxed_gpu_u64_off640(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::BATCH_BANK {
            loop {
                if ld_relaxed_gpu_u64_off768(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::SPEC_ROUND_BANK {
            loop {
                if ld_relaxed_gpu_u64_off896(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::PREFILL_BANK {
            loop {
                if ld_relaxed_gpu_u64_off256(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::MIXED_BANK {
            loop {
                if ld_relaxed_gpu_u64_off384(done) >= wt {
                    break;
                }
            }
        } else if stage == fused_draft::DRAFT_BANK {
            loop {
                if ld_relaxed_gpu_u64_off128(done) >= wt {
                    break;
                }
            }
        } else if stage == fused::COMPOSED_BANK {
            loop {
                if ld_relaxed_gpu_u64(done) >= wt {
                    break;
                }
            }
        } else {
            let d_ptr = stage_done_ptr(done, stage);
            loop {
                if ld_relaxed_gpu_u64(d_ptr) >= wt {
                    break;
                }
            }
        }
        ptx_asm!("fence.acquire.gpu;", clobber("memory"));
    }

    /// Epoch-recomputing 1-hop split-phase wait (`0` live `base_ord` GPRs across stages):
    /// reads `*epoch` inside `if is_cta_leader_fresh()` (immutable on all non-last
    /// boundaries because `*epoch` only advances at `k_ord == nb`).
    #[inline(always)]
    pub(crate) unsafe fn stage_wait_verify_ep(
        done: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        stage: usize,
    ) {
        if is_cta_leader_fresh() {
            let d_u: u64;
            let ep_u: u64;
            ptx_asm!(
                "{ .reg .u32 %%tx; .reg .u64 %%tx64; mov.u32 %%tx, %%tid.x; cvt.u64.u32 %%tx64, %%tx; add.u64 %0, %2, %%tx64; add.u64 %1, %3, %%tx64; }",
                out("=l") d_u,
                out("=l") ep_u,
                in("l") done as u64,
                in("l") epoch as u64,
                clobber("memory"),
            );
            let d = d_u as *mut u64;
            let ep = ep_u as *mut u64;
            let (k0_f, nb_eff) = if stage == fused::MIXED_BANK {
                let nl_c = copy_ro_u32(k0);
                let k0_m = fused::n_bound_composed(nl_c, fused_draft::DRAFT_LAYERS);
                let nb_m = sel_if_zero_u32(nb, k0_m + fused::n_bound_prefill(nl_c));
                (k0_m, nb_m)
            } else {
                (copy_ro_u32(k0), copy_ro_u32(nb))
            };
            let k_ord = if mode == 0 {
                k0_f + off
            } else {
                k0_f + fused::verify_k_at(mode, copy_ro_u32(idx), off)
            };
            let eph = ld_relaxed_gpu_u64(ep);
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_eff as u64,
                in("l") k_ord as u64,
                clobber("memory"),
            );
            if is_1hop_u64_bank(stage) {
                stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), stage);
            } else {
                stage_spin_wait_bank(d, s * fused::FUSED_INC, stage);
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
    }

    /// Epoch-recomputing 1-hop split-phase wait taking a runtime ordinal `k_ord`.
    #[inline(always)]
    pub(crate) unsafe fn stage_wait_k_ep(
        done: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k_ord: u32,
        stage: usize,
    ) {
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            let mut ep = epoch;
            ptx_asm!("", inout("+l") ep, clobber("memory"));
            let nb_f = copy_ro_u32(nb);
            let eph = ld_relaxed_gpu_u64(ep);
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_f as u64,
                in("l") copy_ro_u32(k_ord) as u64,
                clobber("memory"),
            );
            if is_1hop_u64_bank(stage) {
                stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), stage);
            } else {
                stage_spin_wait_bank(d, s * fused::FUSED_INC, stage);
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
    }

    /// Epoch-recomputing synchronous non-last barrier (`0` live `base_ord` GPRs across stages).
    #[inline(always)]
    pub(crate) unsafe fn stage_sync_verify_ep(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        stage: usize,
    ) {
        stage_arrive_verify(done, grp, stage);
        stage_wait_verify_ep(done, epoch, nb, k0, mode, idx, off, stage);
    }

    /// Epoch-recomputing synchronous final-boundary barrier (`k_ord == nb` epoch + odometer commit),
    /// returning the pre-advance `*epoch` read by the CTA leader (`tid == 0`) so
    /// `fused_prefill` can publish its odometer with `0` live `eph` GPRs across layers.
    #[inline(always)]
    pub(crate) unsafe fn stage_sync_verify_last_ep_ret(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        stage: usize,
    ) -> u64 {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        let mut eph_out = 0u64;
        if is_cta_leader_fresh() {
            let (k0_f, nb_eff) = if stage == fused::MIXED_BANK {
                let nl_c = copy_ro_u32(k0);
                let k0_m = fused::n_bound_composed(nl_c, fused_draft::DRAFT_LAYERS);
                let nb_m = sel_if_zero_u32(nb, k0_m + fused::n_bound_prefill(nl_c));
                (k0_m, nb_m)
            } else {
                (copy_ro_u32(k0), copy_ro_u32(nb))
            };
            let k_ord = if mode == 0 {
                k0_f + off
            } else {
                k0_f + fused::verify_k_at(mode, copy_ro_u32(idx), off)
            };
            let is_last = k_ord == nb_eff;
            let d_u: u64;
            let ep_u: u64;
            ptx_asm!(
                "{ .reg .u32 %%tx; .reg .u64 %%tx64; mov.u32 %%tx, %%tid.x; cvt.u64.u32 %%tx64, %%tx; add.u64 %0, %2, %%tx64; add.u64 %1, %3, %%tx64; }",
                out("=l") d_u,
                out("=l") ep_u,
                in("l") done as u64,
                in("l") epoch as u64,
                clobber("memory"),
            );
            let d = d_u as *mut u64;
            let ep = ep_u as *mut u64;
            let eph = ld_relaxed_gpu_u64(ep);
            eph_out = eph;
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_eff as u64,
                in("l") k_ord as u64,
                clobber("memory"),
            );
            if is_1hop_u64_bank(stage) {
                if is_last {
                    stage_finish_last_1hop_u64(d, ep, s, nb_eff, stage);
                } else {
                    stage_red_1hop_u64(d, stage);
                    stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), stage);
                }
            } else {
                let mut g = grp;
                ptx_asm!("", inout("+l") g, clobber("memory"));
                let wait_target = s * fused::FUSED_INC;
                let delta = barrier_fold_arrive(g, stage);
                if delta != 0 {
                    if is_last {
                        let od = atom_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta);
                        if od + delta == wait_target {
                            red_release_gpu_add_u64(ep);
                        }
                    } else {
                        red_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta);
                    }
                }
                stage_spin_wait_bank(d, wait_target, stage);
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        eph_out
    }

    /// Epoch-recomputing synchronous final-boundary barrier (`k_ord == nb` epoch advance).
    /// Samples `*epoch` strictly BEFORE arrival so no CTA can advance `*epoch`
    /// before this CTA reads it, keeping `0` live `base_ord` GPRs across the launch.
    #[inline(always)]
    pub(crate) unsafe fn stage_sync_verify_last_ep(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k0: u32,
        mode: u32,
        idx: u32,
        off: u32,
        stage: usize,
    ) {
        let _ = stage_sync_verify_last_ep_ret(done, grp, epoch, nb, k0, mode, idx, off, stage);
    }

    /// Epoch-recomputing synchronous barrier taking a runtime ordinal `k_ord` (`seed_tail`),
    /// returning the pre-advance `*epoch` read by the CTA leader (`tid == 0`).
    #[inline(always)]
    pub(crate) unsafe fn stage_sync_k_ep_ret(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k_ord: u32,
        stage: usize,
        last: bool,
    ) -> u64 {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        let mut eph_out = 0u64;
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            let mut ep = epoch;
            ptx_asm!("", inout("+l") ep, clobber("memory"));
            let nb_eff = if stage == fused::MIXED_BANK {
                sel_if_zero_u32(nb, fused::n_bound_mixed(0, fused_draft::DRAFT_LAYERS))
            } else {
                copy_ro_u32(nb)
            };
            let is_last = last && copy_ro_u32(k_ord) == nb_eff;
            let eph = ld_relaxed_gpu_u64(ep);
            eph_out = eph;
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_eff as u64,
                in("l") copy_ro_u32(k_ord) as u64,
                clobber("memory"),
            );
            if is_1hop_u64_bank(stage) {
                if is_last {
                    stage_finish_last_1hop_u64(d, ep, s, nb_eff, stage);
                } else {
                    stage_red_1hop_u64(d, stage);
                    stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), stage);
                }
            } else {
                let mut g = grp;
                ptx_asm!("", inout("+l") g, clobber("memory"));
                let wait_target = s * fused::FUSED_INC;
                let delta = barrier_fold_arrive(g, stage);
                if delta != 0 {
                    if is_last {
                        let od = if stage == fused::COMPOSED_BANK {
                            atom_release_gpu_add_u64_val(d, delta)
                        } else {
                            atom_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta)
                        };
                        if od + delta == wait_target {
                            red_release_gpu_add_u64(ep);
                        }
                    } else if stage == fused::COMPOSED_BANK {
                        red_release_gpu_add_u64_val(d, delta);
                    } else {
                        red_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta);
                    }
                }
                stage_spin_wait_bank(d, wait_target, stage);
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        eph_out
    }

    /// Stage-6/S7-1A 1-hop fast barrier for `fused_compose`'s Bank-0 draft leg (`last = false`).
    ///
    /// Fires `red.release.gpu.global.add.u32 [done + 64], 1` immediately inside
    /// `if is_cta_leader_fresh()` after `bar.sync 2`, then computes `k_ord`, resolves
    /// `nb == 0 -> n_bound_composed`, reads `*epoch`, and spins on `[done + 64]`. Keeps `0`
    /// live `done`/`epoch`/`nb`/`fast_ord`/`k_ord` GPRs across all 82 draft boundaries.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_sync_draft_fast_ep(
        done: *mut u64,
        _grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        base_nl: u32,
        k_base: u32,
        idx: u32,
        stride: u32,
        off: u32,
    ) {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            red_release_gpu_add_u32_off64(d);
            let mut ep = epoch;
            ptx_asm!("", inout("+l") ep, clobber("memory"));
            let idx_c = copy_ro_u32(idx);
            let nb_c = copy_ro_u32(nb);
            let nb_eff = if nb_c == 0 {
                fused::n_bound_composed(copy_ro_u32(base_nl), fused_draft::DRAFT_LAYERS)
            } else {
                nb_c
            };
            let k_ord = k_base.wrapping_add(idx_c.wrapping_mul(stride)).wrapping_add(off);
            let eph = ld_relaxed_gpu_u64(ep) as u32;
            let mut fo = eph.wrapping_mul(nb_eff).wrapping_add(k_ord);
            ptx_asm!("", inout("+r") fo);
            let mut wt = fo.wrapping_mul(fresh_grid_dim_x() as u32);
            ptx_asm!("", inout("+r") wt);
            loop {
                if (ld_relaxed_gpu_u32_off64(d).wrapping_sub(wt) as i32) >= 0 {
                    break;
                }
            }
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh()
            && fresh_bx_u32() == 0
            && ld_relaxed_gpu_u64_off8(done) == 0
            && fold_inc(fresh_grid_dim_x()) == fused::FUSED_INC
        {
            let k_ord = k_base.wrapping_add(copy_ro_u32(idx).wrapping_mul(stride)).wrapping_add(off);
            if k_ord > 0 {
                let site = (k_ord - 1) as usize;
                if site < PART_SLOTS {
                    let mut d = done;
                    ptx_asm!("", inout("+l") d, clobber("memory"));
                    red_release_gpu_add_u64(d.add(PART_OFF_VISIT + site));
                }
            }
        }
    }

    /// Zero-live-GPR `MIXED_BANK` 1-hop draft barrier (`+448 B`) for `fused_mixed`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_sync_draft_mixed_ep(
        done: *mut u64,
        _grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        base_nl: u32,
        k_base: u32,
        idx: u32,
        stride: u32,
        off: u32,
    ) {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            red_release_gpu_add_u64_off448(d);
            let mut ep = epoch;
            ptx_asm!("", inout("+l") ep, clobber("memory"));
            let nl_c = copy_ro_u32(base_nl);
            let nb_eff = sel_if_zero_u32(nb, fused::n_bound_mixed(nl_c, fused_draft::DRAFT_LAYERS));
            let k_ord = k_base.wrapping_add(copy_ro_u32(idx).wrapping_mul(stride)).wrapping_add(off);
            let eph = ld_relaxed_gpu_u64(ep);
            let s: u64;
            ptx_asm!(
                "mad.lo.u64 %0, %1, %2, %3;",
                out("=l") s,
                in("l") eph,
                in("l") nb_eff as u64,
                in("l") k_ord as u64,
                clobber("memory"),
            );
            stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), fused::MIXED_BANK);
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
    }

    /// Epoch-recomputing synchronous barrier for `draft_round_bf16` / `draft_ctx_round_bf16::<false>`.
    /// Uses 1-hop `u64` (`+64 B` sector) on `DRAFT_BANK`/`MIXED_BANK`/`SPEC_ROUND_BANK` with
    /// strictly read-only `copy_ro_u32` param copies and isolated `d`/`ep` fences (matching
    /// zero-spill `stage_sync_decode_fast_ep`), preserving `COMPOSED_BANK` (`stage == 0`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn stage_sync_draft_ep(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k_base: u32,
        idx: u32,
        stride: u32,
        off: u32,
        stage: usize,
        allow_last: bool,
    ) {
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut d = done;
            ptx_asm!("", inout("+l") d, clobber("memory"));
            if is_1hop_u64_bank(stage) {
                if !allow_last {
                    stage_red_1hop_u64(d, stage);
                }
                let mut ep = epoch;
                ptx_asm!("", inout("+l") ep, clobber("memory"));
                let idx_f = copy_ro_u32(idx);
                let nb_f = copy_ro_u32(nb);
                let k_ord = k_base.wrapping_add(idx_f.wrapping_mul(stride)).wrapping_add(off);
                let eph = ld_relaxed_gpu_u64(ep);
                let s: u64;
                ptx_asm!(
                    "mad.lo.u64 %0, %1, %2, %3;",
                    out("=l") s,
                    in("l") eph,
                    in("l") nb_f as u64,
                    in("l") k_ord as u64,
                    clobber("memory"),
                );
                if allow_last && k_ord == nb_f {
                    stage_finish_last_1hop_u64(d, ep, s, nb_f, stage);
                } else {
                    if allow_last {
                        stage_red_1hop_u64(d, stage);
                    }
                    stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), stage);
                }
            } else {
                let mut ep = epoch;
                let mut g = grp;
                ptx_asm!("", inout("+l") ep, inout("+l") g, clobber("memory"));
                let idx_f = copy_ro_u32(idx);
                let nb_f = copy_ro_u32(nb);
                let k_ord = k_base.wrapping_add(idx_f.wrapping_mul(stride)).wrapping_add(off);
                let is_last = allow_last && k_ord == nb_f;
                let eph = ld_relaxed_gpu_u64(ep);
                let s: u64;
                ptx_asm!(
                    "mad.lo.u64 %0, %1, %2, %3;",
                    out("=l") s,
                    in("l") eph,
                    in("l") nb_f as u64,
                    in("l") k_ord as u64,
                    clobber("memory"),
                );
                let wait_target = s * fused::FUSED_INC;
                let delta = barrier_fold_arrive(g, stage);
                if delta != 0 {
                    if is_last {
                        let od = if stage == fused::COMPOSED_BANK {
                            atom_release_gpu_add_u64_val(d, delta)
                        } else {
                            atom_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta)
                        };
                        if od + delta == wait_target {
                            red_release_gpu_add_u64(ep);
                        }
                    } else if stage == fused::COMPOSED_BANK {
                        red_release_gpu_add_u64_val(d, delta);
                    } else {
                        red_release_gpu_add_u64_val(stage_done_ptr(d, stage), delta);
                    }
                }
                stage_spin_wait_bank(d, wait_target, stage);
            }
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if stage == 0 {
            if is_cta_leader_fresh()
                && fresh_bx_u32() == 0
                && ld_relaxed_gpu_u64_off8(done) == 0
                && fold_inc(fresh_grid_dim_x()) == fused::FUSED_INC
            {
                let k_ord = k_base.wrapping_add(copy_ro_u32(idx).wrapping_mul(stride)).wrapping_add(off);
                if k_ord > 0 {
                    let site = (k_ord - 1) as usize;
                    if site < PART_SLOTS {
                        let mut d = done;
                        ptx_asm!("", inout("+l") d, clobber("memory"));
                        red_release_gpu_add_u64(d.add(PART_OFF_VISIT + site));
                    }
                }
            }
        }
    }

    /// Epoch-recomputing synchronous barrier taking a runtime ordinal `k_ord` (`seed_tail`).
    #[inline(always)]
    pub(crate) unsafe fn stage_sync_k_ep(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        nb: u32,
        k_ord: u32,
        stage: usize,
        last: bool,
    ) {
        let _ = stage_sync_k_ep_ret(done, grp, epoch, nb, k_ord, stage, last);
    }

    /// Synchronous grid barrier with division-free launch ordinal `k` (`1..=n_bound`).
    #[inline(always)]
    pub(crate) unsafe fn stage_sync_k(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        target: u64,
        k: u64,
        stage: usize,
        bx: usize,
        last: bool,
        diag: *mut u32,
    ) {
        let tok = stage_arrive_diag(done, grp, epoch, target, k, stage, bx, last, diag);
        stage_wait_diag(done, tok, stage, bx, diag);
    }

    /// Dynamic 1-hop `u64` sub-stage grid barrier (`WIDE_W_ABI_CONTRACT.md` §3.2).
    ///
    /// Uses `GRID_BARRIER_ID = 2` (`0` new named barriers -> `MAX_STAGE_BARRIER_ID <= 1`
    /// preserved) and a single never-reset 1-hop `u64` counter at `sub_grp[0]` (`sub_done[0]`
    /// stays untouched so callers' `FUSED_INC` floor-snap remains 100% benign). Keeps `sg`
    /// isolated inside `if is_cta_leader_fresh()` (`0` live 64-bit pointer GPRs across `bar.sync 2`).
    #[inline(always)]
    pub(crate) unsafe fn sub_bar_sync(
        bx: usize,
        tid: usize,
        sub_done: *mut u64,
        sub_grp: *mut u64,
        sub_target: &mut u64,
    ) {
        let _ = (bx, tid, sub_target);
        if sub_done.is_null() || sub_grp.is_null() {
            ptx_asm!("trap;");
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
        if is_cta_leader_fresh() {
            let mut sg = sub_grp as u64;
            ptx_asm!("", inout("+l") sg, clobber("memory"));
            let gx = fresh_grid_dim_x() as u64;
            if gx != fused::FUSED_CTAS as u64 {
                ptx_asm!("trap;");
            }
            let cur = ld_relaxed_gpu_u64(sg as *const u64);
            ptx_asm!("", inout("+l") sg, in("l") cur, clobber("memory"));
            red_release_gpu_add_u64(sg as *mut u64);
            let mut wait_target =
                (cur / (fused::FUSED_CTAS as u64) + 1) * (fused::FUSED_CTAS as u64);
            ptx_asm!("", inout("+l") wait_target, inout("+l") sg, clobber("memory"));
            loop {
                if ld_relaxed_gpu_u64(sg as *const u64) >= wait_target {
                    break;
                }
            }
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
        }
        ptx_asm!("bar.sync 2;", clobber("memory"));
    }

    /// Backward-compatible 8-argument `stage_sync` (used by `fused_st_moe_router::boundary` on
    /// `PREFILL_BANK`/`MIXED_BANK`/`BATCH_BANK`/`VERIFY_BANK` with `last = false, diag = null`):
    /// shares the same 1-hop `u64` (`+64 B`) bank protocol as `stage_sync_verify_ep` so internal
    /// router boundaries stay 100% synchronized with outer round boundaries on banks `{1,2,3,5,6}`.
    #[inline(always)]
    unsafe fn stage_sync(
        done: *mut u64,
        grp: *mut u64,
        epoch: *mut u64,
        target: u64,
        stage: usize,
        bx: usize,
        last: bool,
        diag: *mut u32,
    ) {
        if diag.is_null() && !last && is_1hop_u64_bank(stage) {
            ptx_asm!("bar.sync 2;", clobber("memory"));
            if is_cta_leader_fresh() {
                let mut d = done;
                ptx_asm!("", inout("+l") d, clobber("memory"));
                stage_red_1hop_u64(d, stage);
                let s = target / fused::FUSED_INC;
                stage_spin_wait_1hop_u64(d, s * (fresh_grid_dim_x() as u64), stage);
            }
            ptx_asm!("bar.sync 2;", clobber("memory"));
            return;
        }
        let tok = stage_arrive_diag(done, grp, epoch, target, 0, stage, bx, last, diag);
        stage_wait_diag(done, tok, stage, bx, diag);
    }

    // ---- WAVE14-DCTX21 DCTX21: the diag escape's ADDRESS CONTRACT ------------------
    // `stage_sync`'s only way out of its spin is :3275-3279, and its only OUTPUT is
    //     *diag.add(stage * 1024 + bx) = 0x8000_0000 | (arrivals & 0x7fff_ffff)
    // That write is the ONE device-side failure state this box can recover: C-E4 kills
    // cuda-gdb (no kernels, no SMs enumerable on a running pid), so an armed boundary
    // that escapes and a hung one are otherwise indistinguishable from the host.
    // The four numbers below are the contract a caller must satisfy to hand `stage_sync`
    // a non-null `diag` WITHOUT touching an entry signature -- the same trick H2's
    // participation stamp uses (:2866-2872: "a signature change at the five stage_sync
    // call sites would break the build gate, so the bank rides on the pointer the program
    // already passes"). `diag` is derived from `done`, so:
    //   * the HOST owns the buffer -- it is the `done` allocation, widened below;
    //   * it must start PAST the whole existing `done` contract (both done banks, the H2
    //     visit/work/refuse regions = PART_BANK_WORDS words), or a stamp and an escape
    //     would share a word and both would be wrong;
    //   * one u32 per (stage, CTA), i.e. 1024 words per stage line, because that is the
    //     stride the escape itself adds (:3276). Any grid this file launches fits a line:
    //     the widest is stage_bench's 752 = FUSED_CTAS*2, production is 376;
    //   * four lines, because the highest bank an entry can name is MIXED_BANK = 3
    //     (kernels/fused.rs:2477) -- bank 0 trunk/composed, 1 draft, 2 prefill, 3 mixed.
    // Sizing for a caller: DIAG_DONE_WORDS u64 words of `done`, then pass
    // `(done as *mut u32).add(DIAG_OFF_U32)` (or null to keep today's behaviour).
    // The escape is BOUNDED but not FAST: past spin 16 every iteration sleeps, 17..1e6
    // at 32<<(spins%4) (mean 112 ns) and 1e6..5e6 at 256 ns, so one doomed boundary
    // costs ~1.12 s of wall time (98.8 ms + 1.024 s) -- all CTAs spin concurrently, so it
    // is ~1.12 s per boundary, not per CTA. A 966-boundary walk that never arrives
    // therefore still takes ~18 min to retire: the escape makes the failure READABLE
    // (the first non-zero word names the stage and the true arrival count), not quick.
    pub const DIAG_LINE_WORDS: usize = 1024;
    pub const DIAG_LINES: usize = 4;
    /// Past every stamped region: word `PART_BANK_WORDS` of the u64 `done` buffer.
    pub const DIAG_OFF_WORDS: usize = PART_BANK_WORDS;
    /// The u32 index `stage_sync`'s `diag` argument is pre-offset by.
    pub const DIAG_OFF_U32: usize = DIAG_OFF_WORDS * 2;
    pub const DIAG_WORDS: usize = DIAG_LINE_WORDS * DIAG_LINES;
    /// `done` words a diag-armed launch must allocate for the writes to be in bounds.
    pub const DIAG_DONE_WORDS: usize = DIAG_OFF_WORDS + DIAG_WORDS / 2;
    const _: () = assert!(fused::FUSED_CTAS * 2 <= DIAG_LINE_WORDS,
        "a stage line must index every CTA the escape can name: diag[stage*1024 + bx]");
    const _: () = assert!(DIAG_OFF_WORDS == PART_BANK_WORDS,
        "the diag region is appended -- it may not overlap a done bank or an H2 stamp");
    const _: () = assert!(DIAG_OFF_U32 % 2 == 0 && DIAG_WORDS % 2 == 0,
        "the diag region is whole u64 words, so a u64-side dump cannot split a marker");
    const _: () = assert!(DIAG_LINES == 4 && PART_DONE_BANKS == 2,
        "banks 0..=3 (trunk, draft, prefill, mixed) is the addressable stage range");
    const _: () = assert!(DIAG_DONE_WORDS == PART_BANK_WORDS + 2048,
        "diag-armed done = 1280 contract words + 16 KiB of escape lines");
    // ---- WAVE17-BC1: bank 2's OWN breadcrumb tail, appended past the whole bank -------
    // The trunk region above is not addressable from a prefill launch: the bank-2 `done`
    // pointer is a SEPARATE allocation -- PRE_DONE_WORDS 48 + PRE_GRP_WORDS 6768 +
    // PRE_CTR_LINE_WORDS 16 = PRE_CTR_BANK_WORDS 6832 u64 words, pinned at
    // `crates/engine/src/fused_args.rs:550` and allocated there at :4523 -- and word 1280 of
    // it, which is what `DIAG_OFF_U32` reaches, is inside its LIVE `grp` fold counters. A
    // stamp there is an atomic max on a group counter: it fabricates arrivals and every
    // odometer reading after it is a lie, which is the failure C-1 refutes. So the
    // breadcrumb gets a tail of its own, past every line `stage_sync` can name on this bank.
    // 6832 is MIRRORED, not derived: rustgpu cannot read an engine `pub(crate)` const, so a
    // PRE_CTR_BANK_WORDS change must move this literal in the SAME commit or the tail walks
    // back into the bank. Nothing device-side can catch that drift -- the host dump of the
    // tail is the check, and it is the half the lead owns.
    /// Bank 2's warp count: the launch block is (FUSED_TX, FUSED_TY, 1) and a block
    /// row IS one 32-lane warp, so `threadIdx_y` is the warp id and there are 8.
    pub const PRE_BC_WARPS: usize = fused::FUSED_TY as usize;
    /// Word 6832 of a prefill `done` argument, as a u32 index: base of the tail.
    pub const PRE_BC_OFF_U32: usize = 6832 * 2;
    /// Bank 2's breadcrumb line: ONE u32 per (CTA, warp), indexed `bx * 8 + warp`, so
    /// 376*8 = 3008 words. The host derives the per-CTA value BC1 used as the min over
    /// each CTA's 8 consecutive words -- there is deliberately no second line and
    /// nothing else on the barrier path.
    pub const PRE_BC_U32_WORDS: usize = fused::FUSED_CTAS * PRE_BC_WARPS;
    const _: () = assert!(PRE_BC_U32_WORDS == fused::FUSED_CTAS * 8,
        "the breadcrumb line must index every (CTA, warp) pair: bc[bx*8+warp], 376*8 = 3008");
    const _: () = assert!(PRE_BC_WARPS == 8 && fused::FUSED_TX == 32,
        "`threadIdx_y` is only a warp id if a block row is exactly one 32-lane warp: 8 x 32 = 256");
    const _: () = assert!(PRE_BC_OFF_U32 % 2 == 0 && PRE_BC_U32_WORDS % 2 == 0,
        "the tail is whole u64 words (1504), so a u64-side dump cannot split a stamp in half");
    // ---- WAVE19 lead fix: the width a PREFILL_BANK `done` argument must have ----
    // `bc` is added to `done` at the ABSOLUTE u32 offset `PRE_BC_OFF_U32`, which is 6832
    // words because that is where the ENGINE's prefill counter bank ends. A caller that
    // hands `stage_sync` a narrower `done` is not "sharing a bank", it is writing past its
    // own allocation -- and the test oracle did exactly that: its `done` is
    // `PART_BANK_WORDS.max(PRE_DONE_WORDS)` = 1,280 words, so lanes 0 of all 8 warps ran
    // `red.global.max.u32` at word 6832, 5,552 words past the end, and the PTX gate hung in
    // `stream.synchronize` on the first `fused_prefill_barrier` walk (100 % host CPU, no
    // output, GPU idle). Derived from BC2's own consts so a tail-size change moves the
    // oracle and the device in the same edit; 8,336 words = 66 KiB per oracle buffer, which
    // buys back the correctness by not hanging a 10-minute gate.
    pub const PRE_DONE_ALLOC_WORDS: usize = (PRE_BC_OFF_U32 + PRE_BC_U32_WORDS) / 2;
    const _: () = assert!(PRE_DONE_ALLOC_WORDS == 8336,
        "a PREFILL_BANK `done` must span the mirror base plus the whole breadcrumb tail");


    /// E8M0 power-of-two scale for an FP8 E4M3 group: (code, inverse_scale).
    #[inline(always)]
    fn e8m0_for(absmax: f32) -> (u8, f32) {
        if absmax <= 0.0 { return (0u8, (2.0f32).powi(127)); }
        let mut e = (absmax / 448.0).log2().ceil() as i32;
        if e < -127 { e = -127; }
        if e > 127 { e = 127; }
        ((e + 127) as u8, (2.0f32).powi(-e))
    }

    // =====================================================================
    //                         M E G A K E R N E L
    // =====================================================================
    // One launch for a whole decode step. Every stage below is the same
    // arithmetic as its standalone kernel, re-expressed as a device function
    // with an explicit (cta, n_cta) work split; the only synchronisation is a
    // monotone-counter grid barrier between data-dependent stages.
    //
    // Descriptor tables (built once on the host, see native_engine.rs):
    //   dt[MG_D_*]                 scratch and global buffers
    //   wt[l * MG_W_STRIDE + MG_W_*]  per-layer weights
    pub const MG_W_STRIDE: usize = 84;
    pub const MG_D_PLE_SHARD_W: usize = 75;   // u64[shards] device pointers
    pub const MG_D_PLE_SHARD_S: usize = 76;
    pub const MG_D_PLE_CTX: usize = 77;       // [tok, prev1, prev2, 0]
    pub const MG_D_PLE_PARAMS: usize = 78;    // [mult0..2, offs0..7, vocs0..7, global_scale_f32_bits]
    pub const MG_D_ATTN_PART: usize = 80;
    pub const MG_D_ATTN_PARTM: usize = 81;
    pub const MG_D_ATTN_PARTL: usize = 82;
    pub const MG_D_DENSE_PART: usize = 84;  // f32[16 x n x ks] split-K partials
    // lane LA (P2): 88..91 are the K8V4 byte-cache descriptors
    // (kernels/qsa_kv.rs MG_D_KCODE..MG_D_VSCALE), so the table is sized to the
    // highest index the device actually reads.
    pub const MG_D_COUNT: usize = 92;
    // scratch
    pub const MG_D_TOKPOS: usize = 0;
    pub const MG_D_RES: usize = 1;
    pub const MG_D_CUR: usize = 2;
    pub const MG_D_QFULL: usize = 9;
    pub const MG_D_QNORMED: usize = 10;
    pub const MG_D_QSA_ATTN: usize = 13;
    pub const MG_D_QKV: usize = 18;
    pub const MG_D_GDN_TMP: usize = 24;
    pub const MG_D_GK1: usize = 33;
    pub const MG_D_PLE_EMB: usize = 41;
    pub const MG_D_PLE_KEY: usize = 42;
    pub const MG_D_PLE_VAL: usize = 43;
    pub const MG_D_PLE_GATED: usize = 44;
    pub const MG_D_EMBED: usize = 48;
    pub const MG_D_LMHEAD: usize = 49;
    pub const MG_D_LMHEAD_S: usize = 50;
    pub const MG_D_HCH_NORM: usize = 51;
    pub const MG_D_HCH_DOWN: usize = 52;
    pub const MG_D_HCH_DOWN_S: usize = 53;
    pub const MG_D_HCH_UP: usize = 54;
    pub const MG_D_HCH_UP_S: usize = 55;
    pub const MG_D_PLE_KEYW: usize = 56;
    pub const MG_D_PLE_VALW: usize = 57;
    pub const MG_D_PLE_NK: usize = 58;
    pub const MG_D_PLE_NQ: usize = 59;
    pub const MG_D_PLE_NC: usize = 60;
    pub const MG_D_PLE_CONVW: usize = 61;
    pub const MG_D_PLE_HIST: usize = 71;
    pub const MG_D_SAMP_U32: usize = 72;   // [step, last, 0, 0]
    pub const MG_D_SAMP_F32: usize = 73;   // [temperature, penalty, 0, 0]
    // per-layer weights
    pub const MG_W_HCA_NORM: usize = 0;
    pub const MG_W_HCA_DOWN: usize = 1;
    pub const MG_W_HCA_DOWN_S: usize = 2;
    pub const MG_W_HCA_UP: usize = 3;
    pub const MG_W_HCA_UP_S: usize = 4;
    pub const MG_W_HCF_NORM: usize = 6;
    pub const MG_W_HCF_DOWN: usize = 7;
    pub const MG_W_HCF_DOWN_S: usize = 8;
    pub const MG_W_HCF_UP: usize = 9;
    pub const MG_W_HCF_UP_S: usize = 10;
    pub const MG_W_ROUTER: usize = 12;
    pub const MG_W_SHG_W: usize = 13;
    pub const MG_W_SHG_S: usize = 14;
    pub const MG_W_SHU_W: usize = 15;
    pub const MG_W_SHU_S: usize = 16;
    pub const MG_W_SHD_W: usize = 17;
    pub const MG_W_SHD_S: usize = 18;
    pub const MG_W_SHSCALAR: usize = 19;
    pub const MG_W_T0C: usize = 20;
    pub const MG_W_T1C: usize = 22;
    pub const MG_W_T2C: usize = 24;
    pub const MG_W_T2S: usize = 25;
    pub const MG_W_WS2: usize = 28;
    pub const MG_W_GDN_QKV: usize = 29;
    pub const MG_W_GDN_Z: usize = 31;
    pub const MG_W_GDN_A: usize = 33;
    pub const MG_W_GDN_OUT: usize = 37;
    pub const MG_W_GDN_OUT_S: usize = 38;
    pub const MG_W_GDN_CONV: usize = 39;
    pub const MG_W_GDN_NORM: usize = 40;
    pub const MG_W_QSA_Q: usize = 41;
    pub const MG_W_QSA_K: usize = 43;
    pub const MG_W_QSA_V: usize = 45;
    pub const MG_W_QSA_O: usize = 47;
    pub const MG_W_GDN_ALOG: usize = 51;
    pub const MG_W_GDN_DTB: usize = 52;
    // Dense tensor-core tile slots (codes, scales) for every NVFP4 dense GEMM.
    pub const MG_W_TRUNK_MXFP8: usize = 83;
    const _: () = assert!(
        MG_D_LMHEAD_S == 50
            && MG_D_HCH_DOWN_S == 53
            && MG_D_HCH_UP == 54
            && MG_D_HCH_UP_S == 55
            && MG_W_HCA_DOWN_S == 2
            && MG_W_HCA_UP_S == 4
            && MG_W_HCF_DOWN_S == 8
            && MG_W_HCF_UP_S == 10
    );

    #[inline(always)]
    unsafe fn mg_ptr(dt: *const u64, i: usize) -> u64 { *dt.add(i) }











    #[inline(always)]
    unsafe fn cp_async16(dst: *mut u8, src: *const u8) {
        let d = shared::cvta_generic_to_shared_u32(dst as *const u8);
        unsafe {
            ptx_asm!(
                "cp.async.cg.shared.global [%0], [%1], 16;",
                in("r") d,
                in("l") src,
                clobber("memory"),
            );
        }
    }
    #[inline(always)]
    unsafe fn cp_commit() {
        unsafe {
            ptx_asm!("cp.async.commit_group;", clobber("memory"));
        }
    }

    #[inline(always)]
    unsafe fn cp_wait(n: u32) {
        match n {
            0 => unsafe {
                ptx_asm!("cp.async.wait_group 0;", clobber("memory"));
            },
            1 => unsafe {
                ptx_asm!("cp.async.wait_group 1;", clobber("memory"));
            },
            2 => unsafe {
                ptx_asm!("cp.async.wait_group 2;", clobber("memory"));
            },
            _ => unsafe {
                ptx_asm!("cp.async.wait_group 3;", clobber("memory"));
            },
        }
    }

    #[kernel]
    pub unsafe fn fused_step_advance(dt: u64, args: u64, ctl_ptr: u64) {
        fused::fused_step_advance_body(dt, args, ctl_ptr);
    }
}

fn raw_fn(
    module: &kernels::LoadedModule,
    name: &str,
) -> Result<cuda_core::Function, Box<dyn std::error::Error>> {
    Ok(module.as_cuda_module().load_function(name)?)
}

unsafe fn launch_slots(
    f: &cuda_core::Function,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: &cuda_core::Stream,
    vals: &mut [u64],
) -> Result<(), cuda_core::DriverError> {
    let mut params: Vec<*mut std::ffi::c_void> = vals
        .iter_mut()
        .map(|v| v as *mut u64 as *mut std::ffi::c_void)
        .collect();
    unsafe { cuda_core::launch_kernel_on_stream(f, grid, block, 0, stream, &mut params) }
}

fn stage_oracle(
    module: &kernels::LoadedModule,
    name: &str,
    stream: &cuda_core::Stream,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    vals: &mut [u64],
) -> Result<(), Box<dyn std::error::Error>> {
    let f = raw_fn(module, name)?;
    unsafe { launch_slots(&f, grid, block, stream, vals)? };
    stream.synchronize()?;
    Ok(())
}

fn report_oracle(name: &str, bad: usize, poisoned_bad: usize, failures: &mut usize) {
    if bad == 0 && poisoned_bad > 0 {
        println!("PASS {name} (poisoned input rejected: {poisoned_bad} mismatches)");
    } else if bad != 0 {
        println!("FAIL {name}: {bad} mismatching values");
        *failures += 1;
    } else {
        println!("FAIL {name}: VACUOUS - the poisoned input was accepted");
        *failures += 1;
    }
}

const CANONICAL_FUSED_ENTRIES: [&str; 10] = [
    "fused_decode",
    "fused_compose",
    "fused_prefill",
    "fused_mixed",
    "fused_verify",
    "fused_spec_round",
    "fused_batch_decode",
    "fused_draft",
    "fused_draft_ctx",
    "fused_step_advance",
];

fn oracle_fused_step_advance(
    module: &kernels::LoadedModule,
    stream: &cuda_core::Stream,
    failures: &mut usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let tokpos_d = DeviceBuffer::from_host(stream, &[0i32, 7i32, 7i32])?;
    let mut token_d = DeviceBuffer::from_host(stream, &[42u32])?;
    let ple_ctx_d = DeviceBuffer::from_host(stream, &[10i32, 11i32, 12i32, 0i32])?;
    // Draft meta quad [n_ctx, ctx_pos_base, blk_pos_base, ring_tail] with win_cap = 2048:
    // Case A: blk_pos = 7 < 2048 => new_ctx_len = 8, new_n_ctx = 8, new_ctx_pos_base = 0, new_ring_tail = 0.
    let mut meta_d = DeviceBuffer::from_host(stream, &[7i64, 0i64, 7i64, 0i64])?;

    let mut dt_h = vec![0u64; kernels::MG_D_COUNT];
    dt_h[0] = tokpos_d.cu_deviceptr() as u64;
    dt_h[45] = token_d.cu_deviceptr() as u64;
    dt_h[77] = ple_ctx_d.cu_deviceptr() as u64;
    let dt_d = DeviceBuffer::from_host(stream, &dt_h)?;

    let mut args_h = vec![0u64; 6144];
    args_h[1287] = 5; // S_SAMPLE A_STEP
    args_h[1288] = 0; // S_SAMPLE A_LAST
    let args_d = DeviceBuffer::from_host(stream, &args_h)?;

    let mut ctl_h = vec![0u64; 48];
    ctl_h[26] = 10000; // cslot
    ctl_h[29] = meta_d.cu_deviceptr() as u64; // d_meta_addr
    ctl_h[30] = 2048; // win_cap
    ctl_h[31] = 248044u64 | (248046u64 << 32); // eos_mask_lo_hi
    let ctl_d = DeviceBuffer::from_host(stream, &ctl_h)?;

    let mut adv_args = [
        dt_d.cu_deviceptr() as u64,
        args_d.cu_deviceptr() as u64,
        ctl_d.cu_deviceptr() as u64,
    ];
    stage_oracle(module, "fused_step_advance", stream, (1, 1, 1), (32, 1, 1), &mut adv_args)?;

    let tp1 = tokpos_d.to_host_vec(stream)?;
    let pc1 = ple_ctx_d.to_host_vec(stream)?;
    let ar1 = args_d.to_host_vec(stream)?;
    let ct1 = ctl_d.to_host_vec(stream)?;
    let m1 = meta_d.to_host_vec(stream)?;
    let mut bad = 0usize;
    if tp1 != [42, 8, 8]
        || pc1 != [42, 10, 11, 0]
        || ar1[1287] != 6
        || ar1[1288] != 42
        || m1 != [8, 0, 8, 0]
        || (ct1[0] as u32) != 42
        || ct1[8] != 1
        || ct1[24] != 1
        || ct1[25] != 0
    {
        bad += 1;
    }

    // Case B: wrap past win_cap=2048 (blk_pos = 2050 => new_ctx_len = 2051, new_n_ctx = 2048,
    // new_ctx_pos_base = 3, new_ring_tail = 3 % 2048 = 3) + EOS token (248044) sets stop_flag = 1.
    meta_d.copy_from_host(stream, &[2048i64, 2i64, 2050i64, 2i64])?;
    token_d.copy_from_host(stream, &[248044u32])?;
    stage_oracle(module, "fused_step_advance", stream, (1, 1, 1), (32, 1, 1), &mut adv_args)?;
    let ct2 = ctl_d.to_host_vec(stream)?;
    let m2 = meta_d.to_host_vec(stream)?;
    if m2 != [2048, 3, 2051, 3]
        || ((ct2[0] >> 32) as u32) != 248044
        || ct2[9] != 2
        || ct2[24] != 2
        || ct2[25] != 1
    {
        bad += 1;
    }

    // Poison / stop_flag guard: once stop_flag != 0, a third launch must not advance ring/tokpos.
    token_d.copy_from_host(stream, &[777u32])?;
    stage_oracle(module, "fused_step_advance", stream, (1, 1, 1), (32, 1, 1), &mut adv_args)?;
    let ct3 = ctl_d.to_host_vec(stream)?;
    let tp3 = tokpos_d.to_host_vec(stream)?;
    let mut pbad = 0usize;
    if ct3[10] == 0 && ct3[24] == 2 && tp3 == [248044, 9, 9] {
        pbad += 1;
    } else {
        bad += 1;
    }
    report_oracle(
        "fused_step_advance (ring wrap + EOS stop)",
        bad,
        pbad,
        failures,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = if let Ok(cubin_path) = std::env::var("AKS_SELFTEST_CUBIN") {
        if !cubin_path.is_empty() {
            let raw = ctx.load_module_from_file(&cubin_path)?;
            kernels::from_module(raw)?
        } else {
            kernels::load(&ctx)?
        }
    } else {
        kernels::load(&ctx)?
    };
    let mut failures = 0usize;

    for entry in CANONICAL_FUSED_ENTRIES {
        if let Err(e) = raw_fn(&module, entry) {
            println!("FAIL resolve canonical entry {entry}: {e}");
            failures += 1;
        }
    }
    oracle_fused_step_advance(&module, &stream, &mut failures)?;

    if failures == 0 {
        println!("ALL RUST GPU KERNEL CHECKS PASSED");
        Ok(())
    } else {
        Err(format!("{failures} kernel check(s) failed").into())
    }
}
