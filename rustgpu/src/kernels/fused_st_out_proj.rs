// Stage `out_proj` (id S_OUT_PROJ = 15). Contract: ../fused.rs.
//
// TWO WIRED ARMS, TWO ASSOCIATIONS. The attention output projection is one
// GEMV shape (n = 2560 rows, k = 6144) but the host reaches it through two
// different launchers, and they do NOT share a reduction tree, so this stage
// carries both bodies and picks by layer kind. Line refs are the audit-time
// state of the two files; `crates/engine/src/native_engine.rs` is edited
// concurrently by other lanes, so every host site is also named by function
// and by its `tstage` slot, which are stable.
//
//   ARM A (GDN layers, 36 of 48) -- `gemv_nvfp4_row4` in rustgpu/src/main.rs
//     (the `#[kernel] pub unsafe fn` just above the `gemv_nvfp4` entry).
//     Host: `gdn_cert` tail `gemv_nv_row4(model, &cm.gdn_out[g],
//     &cm.gdn_out_s[g], &d_gdn_out, &d_attn_out, 2560, 6144)` (was :8570;
//     serial twin in `step_layer`'s GDN block, was :10852) -> `gemv_nv_row4`
//     (:3608) -> `f_gemv_nv_row4` = load_function("gemv_nvfp4_row4") (:2053) at
//     cfg1((m,1,1),(128,1,1)) = GRID (2560,1) BLOCK 128.
//     One row per CTA; warp w owns the K quarter [w*768,(w+1)*768) with
//     base = begin + lane*4, stride 128; `warp::reduce_sum_f32` per warp into
//     SG[0..4]; thread 0 writes SG0+SG1+SG2+SG3.
//
//   ARM A' (QSA layers, 12 of 48) -- `gemv_nvfp4` in rustgpu/src/main.rs,
//     the entry right after row4. THIS IS NOT row4 and was missing from this
//     port before this audit.
//     Host: `attn_stages` tail `tstage(timed, 24, ... gemv_mx_auto(model,
//     &cm.qsa_o[q_idx], &cm.qsa_o_s[q_idx], &d_qsa_attn, &d_attn_out, 2560,
//     6144))` (was :8454; serial twins `qsa_step` :11331 and :11391) ->
//     `gemv_mx_auto` (:3318) -> `gemv_nv_auto` (:3425, because trunk_nvfp4) ->
//     `gemv_nv_auto_ks` (:3446) with ks = ksplit_pick(2560,6144) = 1
//     (ks_canonical :3245: ctas = 2560/4 = 640, want = (900/640).clamp(1,24)
//     = 1, slices = 96 -> best = 1) -> the ks <= 1, no-weight-stream arm
//     (:3474-3478) launches `f_gemv_nvfp4` = load_function("gemv_nvfp4") on
//     `gemv_mx_cfg(m)` (:3237) = GRID ((2560+3)/4 = 640,1) BLOCK (32,4) = 128.
//     One row per WARP (row = blockIdx_x*blockDim_y + threadIdx_y); each lane
//     owns base = lane*4, stride 128 over the WHOLE K/2 = 3072; one
//     `warp::reduce_sum_f32`; lane 0 writes the total. NO SG cross-warp sum.
//
//   ASSOCIATION: ARM A adds 4 lane-serial quarter sums of 6 terms each, folded
//   by a 32-lane tree and then ((SG0+SG1)+SG2)+SG3. ARM A' adds one lane-serial
//   run of 24 terms, folded by a 32-lane tree only. Same operands, same per-16
//   `scl.mul_add`, same LUT (entry 8 = +0.0), DIFFERENT parentheses =>
//   different last bits. One body can be bit-identical to at most one of the
//   two layer kinds, so BOTH bodies are carried below, and no single-body
//   version of this stage can ever match the certified graph on all 48 layers.
//   Hence `run` below branches on
//   `is_qsa` = (l+1)%4 == 0 -- the same predicate `fused_decode` computes for
//   its QSA/GDN split, and the equivalent of the `l % 4 == 3` test the pointer
//   tables below use -- and replays each arm's own grid.
//   Precedent for the ARM A' body verbatim port: `gemv_nvfp4` in
//   kernels/fused_st_qsa_q.rs (S_QSA_Q), which already carries this shape.
//
// FLAGS THE ORACLE MUST PIN (record/fuse/PROGRAM-ORDER.md §0, §7.3):
//   * AKS_PDL_PREFETCH=0 with AKS_PDL_CTAS unset. The serving default (=1)
//     makes model.weight_stream Some, which dispatches the PERSISTENT twins
//     instead of both arms ported here: ARM A -> `ws.nv_row4` =
//     gemv_nvfp4_row4_persistent (kernels/weight_stream.rs, grid
//     min(m,376)x(128,1,1)), ARM A' -> `ws.nv_warp` =
//     gemv_nvfp4_warp_persistent (the `ws.nv_warp` load_function in the
//     weight-stream struct init, grid m.div_ceil(4)).
//     Neither is ported. The twins also re-seed LUT[8] as `e2m1_val(8)` =
//     -0.0 (main.rs:164) where the non-persistent bodies store the literal
//     +0.0, so the pin is not merely a performance choice: in the degenerate
//     all-zero-row case the two disagree in the sign of zero.
//   * trunk_nvfp4 must be true on the checkpoint: `gdn_cert` gates ARM A on
//     `if model.trunk_nvfp4` (else `gemv_mx_auto` -> MXFP8), and `gemv_mx_auto`
//     only forwards to `gemv_nv_auto` for the nvfp4 trunk. An MXFP8 trunk takes
//     `gemv_mx_direct` -> gemv_mxfp8, which is NOT this stage.
// ARG PLAN (slot -> host expression that produces the value), slots start at
// 960 (15 * 64) -- UNCHANGED by the arm split, both arms read the same six
// slots and the same m/k (2560, 6144):
//   960 -> device u64[48] per-layer weight pointers, entry [l]:
//          l % 4 == 3 -> cm.qsa_o[(l+1)/4 - 1].device_ptr(), else
//          cm.gdn_out[l - (l+1)/4].device_ptr()   (the g / q_idx computed the
//          same way `gdn_cert` and `attn_stages` compute them)
//   961 -> device u64[48]: same mapping over cm.qsa_o_s / cm.gdn_out_s
//   962 -> device u64[48] per-layer input pointers, entry [l]:
//          l % 4 == 3 -> model.d_qsa_attn.device_ptr(), else
//          model.d_gdn_out.device_ptr()           (f32 [6144] either way --
//          this operand is the GEMV's k-side input vector, so it is K-WIDE
//          (6144 = slot 965), not n-wide (2560 = slot 964); re-anchored on
//          disk: d_gdn_out is alloc_zeros::<f32>(.., 6144) at
//          native_engine.rs:4085 (field declared "// 6144" at :2451) and
//          d_qsa_attn the same at :4102. The prefill twin agrees by
//          construction: P_X rows are walked at P_XSTRIDE = 6144
//          (fused_args_attn.rs:1544), the GDN tile is Batch.gdn_out
//          "[T][6144]" (:1209, alloc :4329) and the QSA tile is Batch.qsa
//          "[T][6144]" (:1198, alloc :4318).)
//          Every one of the 48 entries is read: this stage serves BOTH layer
//          kinds, because the GDN block's out projection is the same GEMV.
//   963 -> model.d_attn_out.device_ptr()            (out, f32 [2560])
//   964 -> 2560u64                                  (n = m, loaded as i32)
//   965 -> 6144u64                                  (w = k, loaded as i32)
//   GAP STATUS (re-anchored W9-F1 from disk): CLOSED. The three u64[48]
//   arrays ARE built and stamped into 960/961/962 on the served path today:
//   `fill_fused_args_attn` (crates/engine/src/fused_args_attn.rs:2013-2015)
//   installs `src.table_dev[T_OP_W..=T_OP_X]`, the banks come from
//   `out_proj_bank` (:872, `l % 4 == 3 -> qsa_o else gdn_out` -- the same
//   predicate as `qsa` in `run` below), the three windows are registered in
//   TABLE_META (:491-493, LAYER_TABLE_LEN) and the window is const-pinned
//   (:236 and fused_args_qsa.rs:274, `S_OUT_PROJ*ARG_STRIDE + OP_K == 965`).
//   fused_args_attn.rs's own docs (:18) date the fill to wave 2 slice 11.
//   The wt-row alternative (wt[l*84 + MG_W_QSA_O/MG_W_GDN_OUT], dt[13]/dt[23]
//   for x, dt[6] for out) is kept here as history only -- this port reads
//   the slot tables, not the wt row.
// GRID (2560,1)x128 for ARM A, GRID_W (640,1)x(32,4)=128 for ARM A';
//   SH_F32 = 20: the original LUT[16] stands at arena offsets 0..16 and SG[4]
//   at 16..20 (ARM A' uses LUT only). Both blocks are 128 < 256: the body runs
//   under `if cx.tid < 128` with cx.tid as the original threadIdx_x + 32 *
//   threadIdx_y (lane = tid & 31, warp/threadIdx_y = tid >> 5, blockDim_y = 4),
//   and every thread::sync_threads() becomes cx.sync_n(128).
// Coordinate-only except for barriers: each arm is replayed for up to seven
//   virtual CTAs per CTA (2560/376) or two (640/376), and in both arms the
//   replay re-seeds the scratch another replay reads -- ARM A reuses SG[0..4]
//   after thread 0 has summed it, ARM A' re-seeds LUT[0..16] while the previous
//   row's lanes may still be reading it -- so a trailing cx.sync_n(128) closes
//   every replay (same fix as the persistent twins in
//   `gemv_nvfp4_row4_persistent` and as S_QSA_Q's replay loop). It adds no
//   arithmetic and leaves the
//   row/warp/lane mapping, the `base += 128` stride, the
//   SG0+SG1+SG2+SG3 tree and the single-warp ARM A' reduce untouched.
//   The `row >= m` / `row < m` guards are CTA-uniform (row derives only from
//   `ox` and `tid`), so no barrier count can diverge inside a block; with
//   m = 2560 both arms cover their rows exactly and neither guard fires.
use super::fused::{Ctx, FUSED_CTAS};
use super::*;

/// ARM A (GDN layers) original launch grid: one CTA per output row, n = 2560.
pub const GRID: (u32, u32) = (2560, 1);
/// ARM A' (QSA layers) original launch grid: `gemv_mx_cfg(2560)` =
/// ((n + 3) / 4, 1, 1), one CTA per four rows.
pub const GRID_W: (u32, u32) = (640, 1);
/// Both original NVFP4 blocks are 128 threads; the fused CTA has 256, so the
/// NVFP4 path exits `tid >= 128` after MXFP8 dispatch, while MXFP8 uses all 256.
pub const BLOCK: usize = 128;
/// Shared arena high-water for `out_proj`:
///   - NVFP4: `LUT[0..16] + SG[0..4]` = 20 words (`80 B`).
///   - MXFP8 prefill (`W <= 16`): `sh_w[2048] + sh_sc[768] + sh_red[1024]` = 3,840 words (`15,360 B`).
///   - Wide-`W` MXFP8 TC (`17..=2048`, Module A `64x128x32, NS=3`): `4,800` words (`19,200 B`).
///   - MXFP8 `M=1` decode staged `x` (`6,144` f32 = `24,576 B`, 0-way XOR-swizzled `LDS.128`): `6,144` words.
/// Fits strictly inside `ARENA_WIRED_MAX = 6,144` words (`24,576 B`).
pub const SH_F32: usize = 6144;

/// `blockDim.y` of ARM A' ((32,4,1) -> 4); `threadIdx_y` = `tid` >> 5.
const BDY: u32 = (BLOCK / 32) as u32;
/// `u64` words per layer in the host wt table and MXFP8 trunk flag offset.
const WT_STRIDE: usize = 84;
const WT_TRUNK_MXFP8: usize = 83;

const MX_THREADS: usize = super::fused::FUSED_THREADS;
const MG_D_DENSE_PART: usize = 84;
/// 8 MiB `d_dense_part` (`2,097,152` f32 words): `[0..163,840)` partials,
/// `[2,056,192..2,097,152)` cacheline-strided (`16` u32/row) self-resetting counters.
const DENSE_PART_CTR_OFF: usize = 2_056_192;
/// 1-KB (`8` cache-line = 1 full `LDG.256` warp load) blocks per row (`6 * 1024 B = 6144 B`).
const DEC_N_ROWS: u32 = 2560;
const DEC_BLKS_PER_ROW: u32 = 6;
const DEC_HALF_BLKS: u32 = DEC_BLKS_PER_ROW / 2; // 3 blocks/half (Split-K = 2 across 2 warps/row)
const DEC_BLKS_TOTAL: u32 = 2560 * DEC_BLKS_PER_ROW; // 15,360 blocks
const DEC_SPLIT_WARP: usize = 2560; // 320 CTAs * 8 warps
const PRE_CHUNKS_PER_TILE: usize = 96; // 6144 / 64 B
const PRE_SPLIT_CTA: usize = 320;
const PRE_SPLIT_ATOM: usize = PRE_SPLIT_CTA * 41; // 13,120
const PRE_NS: usize = 4;
const PRE_STAGE_BYTES: usize = 2048; // 2 chunks * 16 rows * 64 B

const BASE: usize = super::fused::S_OUT_PROJ as usize * super::fused::ARG_STRIDE;
const A_W: usize = BASE + 0;
const A_S: usize = BASE + 1;
const A_X: usize = BASE + 2;
const A_O: usize = BASE + 3;
const A_N: usize = BASE + 4;
const A_K: usize = BASE + 5;

// ── W13 P53-OUTPROJ: THE DEAD-GUARD LAW, MACHINE-CHECKED ─────────────────────
// This stage holds exactly four paths that can skip stores for a WHOLE output
// row without trapping: `if (row as i32) >= m { return; }` in the two ARM A
// bodies (`gemv_nvfp4_row4`, `gemv_nvfp4_row4_pre`) and `if (row as i32) < m {`
// in the two ARM A' bodies (`gemv_nvfp4`, `gemv_nvfp4_pre`). The header prose
// under "Coordinate-only except for barriers" claimed all four are dead at the
// shipped shape, and they are -- but nothing on disk checked it. REFUSAL 1 in
// `run_pre` pins `n == 2560`, and nothing pins the grids to that number, so
// the only thing tying a row guard to the shape is that literal: if GRID or
// GRID_W ever moves off it, a guard becomes a LIVE tile drop that writes no
// output and raises no trap, i.e. precisely the silent zero F5 refuses.
// The tiling equality below is pure integer arithmetic over the two consts
// `run`/`run_pre` actually replay and over `BDY`, so it is a compile-time fact
// in the house style of the P12 block below (integer literals + in-file consts
// only -- no new imports, no `size_of`). The 2560 literal is the same number
// REFUSAL 1 compares `n` against; if the shape moves, both move.
const _: () = assert!(
    GRID.0 as usize == 2560
        && GRID.1 == 1
        && GRID_W.0 as usize * BDY as usize == 2560
        && GRID_W.1 == 1,
    "out_proj: ARM A must tile n = 2560 as GRID.0 rows x 1 and ARM A' as \
     GRID_W.0 CTAs x BDY = 4 rows, or the `row >= m` returns and the \
     `row < m` masks in both arms stop being dead guards and start dropping \
     output rows silently -- F5"
);

// ── P12 ALIGNMENT PROOF, MACHINE-CHECKED ──────────────────────────────────────
// ROWCHECK-PS.md:16,82-86 graded this row's alignment clause FAIL: across
// `rustgpu/` there was "zero `const _: () = assert!` and zero `fn *align*` test"
// pinning the 16 B / 32 B obligations of the two wide loads (:247
// `ld.global.v4.u32`, :285 `ld.global.v8.b32`) — only the prose headed
// "# Safety (alignment proof)" below and runtime predicates. The clause splits
// in two, and the two halves have different homes:
//   (1) THE OFFSET LATTICE — which addresses the body forms relative to the
//       buffer base. Pure integer arithmetic over the shape constants below, so
//       it IS a compile-time fact; that half is what this block closes. Written
//       in the house style of `fused_st_hc_up.rs:694-702` ("integer literals +
//       in-file consts only — no new imports, no `size_of`") and of
//       `fused_st_sample.rs:268-269`, which named the loop's own constant so the
//       assert could not drift from the code it gates.
//   (2) THE BUFFER BASE — `x` is `cx.ap::<f32>(A_X)` (`Ctx::ap`, grep
//       `pub unsafe fn ap` in `fused.rs`, a u64 read
//       out of the host-built blob), so its alignment is a property of the
//       allocator (`crates/engine/src/graph_cache.rs::alloc_zeros`, via the
//       `d_gdn_out` / `d_qsa_attn` sites in `native_engine.rs`), not of any type
//       visible to this file. It is therefore NOT claimed here: `x32`/`xwide`
//       (:337-338, :425-426) test `(x as usize) % 32` / `% 16` at run time and
//       the ladder degrades to the four original b64 loads when the base is not
//       aligned, so no wide request is ever issued on an unaligned base and this
//       file owes no base proof. What it owed, and had not, was (1): no runtime
//       predicate checks the lattice, only the base.
/// Words per request of the two wide tiers, and the alignment each one demands.
const XP_V4_WORDS: usize = 4; // `ld.global.v4.u32` (:247)  -> 16 B per lane-trip
const XP_V8_WORDS: usize = 8; // `ld.global.v8.b32`  (:285) -> 32 B per lane-trip
const XP_WORD_BYTES: usize = 4; // u32 = f32 bits
const XP_ALIGN_V4: usize = XP_V4_WORDS * XP_WORD_BYTES; // 16
const XP_ALIGN_V8: usize = XP_V8_WORDS * XP_WORD_BYTES; // 32
/// THE 256-BIT TIER IS STAMPED OUT, NOT MEASURED OUT (P08 second cut, refused
/// at the PTX gate). `ld.global.v8.b32` needs PTX ISA `.version >= 8.8`; cuda-oxide
/// v0.4.0's llc stamps 8.7 because its ISA floor detector reads intrinsics in the
/// LLVM IR and an opaque `ptx_asm!` is invisible to it, so the emitted module is
/// self-inconsistent and the driver refuses it with `DriverError(218,
/// CUDA_ERROR_INVALID_PTX, "a PTX JIT compilation failed")` at the self-test run,
/// which is why `tools/build-rustgpu.sh` never published a PTX carrying it.
/// Legal PTX 9.1 unlock on `.target sm_120a` via Route A (`ptx91_cvt_e4m3x2_bf16x2_exact`
/// calling `cuda_device::convert::cvt_rn_satfinite_e4m3x2_bf16x2`) causes `cuda-oxide`
/// to pass `-mattr=+ptx91` to `llc`, stamping `.version 9.1` and enabling single-issue
/// 256-bit `ld.global.v8.b32` (`LDG.E.ENL2.256`) on the machine-checked 32 B lattice.
const XP_V8_ISSUE_OK: bool = true;
/// One unit of `base` is `xb = base * 2` f32 elements (:344, :432), i.e. 8 bytes
/// of `x`. This is the stride every divisor below is derived from.
const XP_XB_PER_BASE: usize = 2;
const XP_BYTES_PER_BASE: usize = XP_XB_PER_BASE * XP_WORD_BYTES; // 8
/// The two `base` lattice steps, shared by both arms: the lane step
/// (`lane * XP_LANE_BASE`, :340, :428) and the trip step (`base += XP_TRIP_BASE`,
/// :371, :457).
const XP_LANE_BASE: usize = 4;
const XP_TRIP_BASE: usize = 128;
/// ARM A's warp count — `per = half / XP_WARPS` (:319) — derived from `BLOCK`,
/// the same const the body's barrier counts take, so widening the block moves
/// the modulus below with it instead of silently invalidating it.
const XP_WARPS: usize = BLOCK / 32;
/// The `per` moduli the two guards owe: the warp slice is `warp * per` units of
/// `base`, i.e. `warp * per * 8` bytes, and warp 1 is the binding case.
const XP_PER_MOD_V8: usize = XP_ALIGN_V8 / XP_BYTES_PER_BASE; // 32/8 = 4
const XP_PER_MOD_V4: usize = XP_ALIGN_V4 / XP_BYTES_PER_BASE; // 16/8 = 2

/// Both wide tiers are whole multiples of the byte-per-`base` stride, so the
/// lattice can reach them at all (a 32 B request on an 8 B-strided lattice with
/// `per` odd would be unprovable, not merely unproven).
const _: () = assert!(
    XP_BYTES_PER_BASE == 8
        && XP_ALIGN_V4 == 16
        && XP_ALIGN_V8 == 32
        && XP_ALIGN_V8 % XP_BYTES_PER_BASE == 0
        && XP_ALIGN_V4 % XP_BYTES_PER_BASE == 0,
    "P12: out_proj divisors must stay 32 B (v8) and 16 B (v4), both whole \
     multiples of the 8 B per-unit-of-`base` stride"
);
/// THE LATTICE LAW. One lane step is exactly one 32 B run (`4 * 8 == 32`), so
/// lanes tile `x` contiguously and no lane can straddle a request; one trip step
/// is 1024 B, a whole number of 32 B runs. These are the two products the prose
/// at :223-226 asserted without an artefact.
const _: () = assert!(
    XP_LANE_BASE * XP_BYTES_PER_BASE == XP_ALIGN_V8
        && XP_TRIP_BASE * XP_BYTES_PER_BASE % XP_ALIGN_V8 == 0,
    "P12: `base = lane*4 + 128*i` must stay a lane step of exactly one 32 B v8 \
     run and a trip step that is a multiple of it (offset lane*32 + 1024*i)"
);
/// The ladder never drops below the landed state: x32 implies xwide, so the
/// `if x32` chains at :347-361 / :433-447 cannot skip the v4 tier.
const _: () = assert!(
    XP_ALIGN_V8 % XP_ALIGN_V4 == 0
        && XP_PER_MOD_V8 % XP_PER_MOD_V4 == 0
        && XP_PER_MOD_V8 == 4
        && XP_PER_MOD_V4 == 2,
    "P12: the 32 B guard must imply the 16 B guard (per % 4 => per % 2), which is \
     what makes v8 -> 2x v4 -> 4x b64 a degrading ladder and not a third path"
);
/// The shipped shape that makes the ARM A guard pass today: `k = 6144` (prose
/// :227-228) -> `half = 3072` -> `per = 768`, and 768 % 4 == 0. NOT an
/// obligation — if a host ever hands a `k` off this lattice the guard at :337
/// simply takes the v4 tier — but this is the number the proof is re-checked
/// against, so it fails the build if the arithmetic above stops describing it.
const _: () = assert!(
    BLOCK == 128
        && XP_WARPS == 4
        && (6144usize / 2 / XP_WARPS) % XP_PER_MOD_V8 == 0
        && (6144usize / 2 / XP_WARPS) % XP_PER_MOD_V4 == 0,
    "P12: k = 6144 must keep per = 768 on both the 32 B and the 16 B lattice, or \
     the derivation of the guard moduli has to be re-read, not re-typed"
);

/// P08 L-WIDTH WIDEN — the one 16 B load form this toolchain is proven to emit
/// (`ld.global.v4.u32`, the plain variant of `fused_st_dq_vec_add.rs:147` and
/// `fused_st_attn_merge.rs:121`). NOT the `.nc`/CONSTANT form
/// (`weight_stream.rs::ws_ldg_v4`): `d_gdn_out` and `d_qsa_attn` are written by
/// an earlier stage of THIS launch, so a read-only path could serve a stale
/// line (V7) — same reasoning `fused_st_silu_scale.rs:64-70` records.
///
/// # Safety (alignment proof)
/// Both call sites pass `xp = x.add(base * 2) as *const u32`. The request's
/// byte offset inside the activation buffer is `(base * 2) * 4 = base * 8`:
/// ARM A has `base = warp * per + lane * 4 + 128 * i` (offset
/// `warp * per * 8 + lane * 32 + 1024 * i`) and ARM A' has
/// `base = lane * 4 + 128 * i` (offset `lane * 32 + 1024 * i`). Both are
/// multiples of 16 whenever `per` is even (`per = (k/2)/4 = 768` at the shipped
/// `k = 6144`) and the buffer base is 16 B aligned (`d_gdn_out` / `d_qsa_attn`
/// are 256 B-rounded bump-allocated `DeviceBuffer`s). The two guards are
/// computed at the call sites; anything else takes the original four b64 loads
/// verbatim. Little-endian: word `j` of a request is the u32 at byte `p + 16j`,
/// so `(q0, q1)` occupy words 0..3 and `(q2, q3)` words 4..7 — the same eight
/// words the b64 pair produced.
///
/// P12: this paragraph is the RECORD, not the proof. The lattice half of the
/// claim is a `const _` gate above (block "P12 ALIGNMENT PROOF,
/// MACHINE-CHECKED"), and both call sites now spell their moduli from those
/// same consts, so the prose and the shipped predicate cannot disagree.
#[inline(always)]
unsafe fn nc_ldg_u8(p: *const u8) -> u8 {
    let a: u32;
    unsafe {
        ptx_asm!("ld.global.nc.u8 %0, [%1];", out("=r") a, in("l") p);
    }
    a as u8
}

/// Branchless UE8M0 block-32 scale decode (`2^(sb - 127)`), matching `0 -> 2^-127`
/// (`1 << 22`) and clamping `0xFF -> 0.0` with zero control-flow branches.
#[inline(always)]
fn ue8m0_to_f32(sb: u8) -> f32 {
    let out_bits: u32;
    unsafe {
        ptx_asm!(
            "{ .reg .pred %%p0, %%p1; .reg .b32 %%rn, %%r0; \
             shl.b32 %%rn, %1, 23; \
             setp.eq.u32 %%p0, %1, 0; \
             selp.b32 %%r0, 4194304, %%rn, %%p0; \
             setp.eq.u32 %%p1, %1, 255; \
             selp.b32 %0, 0, %%r0, %%p1; }",
            out("=r") out_bits,
            in("r") sb as u32,
        );
    }
    f32::from_bits(out_bits)
}

#[inline(always)]
const fn atom_to_bx_pre(a: usize) -> usize {
    if a < PRE_SPLIT_ATOM {
        a / 41
    } else {
        PRE_SPLIT_CTA + (a - PRE_SPLIT_ATOM) / 40
    }
}

#[inline(always)]
unsafe fn load_f32x4(xp: *const f32, xwide: bool) -> (f32, f32, f32, f32) {
    if xwide {
        let (x0, x1, x2, x3) = ld_v4_u32(xp as *const u32);
        (
            f32::from_bits(x0),
            f32::from_bits(x1),
            f32::from_bits(x2),
            f32::from_bits(x3),
        )
    } else {
        (*xp, *xp.add(1), *xp.add(2), *xp.add(3))
    }
}

#[inline(always)]
unsafe fn ld_shared_f32(saddr: u32) -> f32 {
    let v: f32;
    ptx_asm!("ld.shared.f32 %0, [%1];", out("=f") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn st_shared_f32(saddr: u32, v: f32) {
    ptx_asm!("st.shared.f32 [%0], %1;", in("r") saddr, in("f") v, clobber("memory"));
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
/// Compliant `DevelopingDad-plan11-pristine` MXFP8 weights saturate at `0x7E`/`0xFE`
/// (`<= 448.0`), matching `gdn_multi`/`qsa_q` and `mma.sync...e4m3` directly with zero
/// SWAR NaN-clamp overhead.
#[inline(always)]
unsafe fn e4m3x4_to_f32x4_hw(w_u32: u32) -> (f32, f32, f32, f32) {
    let (fa, fb, fc, fd): (f32, f32, f32, f32);
    ptx_asm!(
        "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
           .reg .b32 %%f2a, %%f2b; \
           mov.b32 {%%hlo, %%hhi}, %4; \
           cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
           cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
           mov.b32 {%%h0, %%h1}, %%f2a; \
           mov.b32 {%%h2, %%h3}, %%f2b; \
           cvt.f32.f16 %0, %%h0; \
           cvt.f32.f16 %1, %%h1; \
           cvt.f32.f16 %2, %%h2; \
           cvt.f32.f16 %3, %%h3; }",
        out("=f") fa,
        out("=f") fb,
        out("=f") fc,
        out("=f") fd,
        in("r") w_u32,
    );
    (fa, fb, fc, fd)
}

/// 32-element E4M3 x FP32 unscaled dot product against XOR-swizzled SMEM `x`:
/// two independent explicit-FMA chains (`d_lo`/`d_hi`) with `* scl` hoisted to the
/// caller (`8x` fewer scale multiplies) and `0`-ULP parity with `dot32_e4m3_x`.
#[inline(always)]
unsafe fn dot32_e4m3_sh(
    x_base: u32,
    sx16: u32,
    w: (u32, u32, u32, u32, u32, u32, u32, u32),
) -> f32 {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step!(1u32, w.1);
    step!(2u32, w.2);
    step!(3u32, w.3);
    step!(4u32, w.4);
    step!(5u32, w.5);
    step!(6u32, w.6);
    step!(7u32, w.7);
    d_lo + d_hi
}

/// Stage-6 raw-`u64` single-row 32-element E4M3 x FP32 dot product against XOR-swizzled
/// SMEM `x` (unpacking `(q as u32, (q >> 32) as u32)` strictly at consumption time so
/// `ptxas` never emits premature `LDG.256 -> MOV` scoreboard stalls).
#[inline(always)]
unsafe fn dot32_e4m3_sh_u64(x_base: u32, sx16: u32, w: (u64, u64, u64, u64)) -> f32 {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0 as u32);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step!(1u32, (w.0 >> 32) as u32);
    step!(2u32, w.1 as u32);
    step!(3u32, (w.1 >> 32) as u32);
    step!(4u32, w.2 as u32);
    step!(5u32, (w.2 >> 32) as u32);
    step!(6u32, w.3 as u32);
    step!(7u32, (w.3 >> 32) as u32);
    d_lo + d_hi
}

/// 32-element E4M3 x FP32 unscaled dot product across up to `4` contiguous tokens (`rem_toks >= 1`)
/// from XOR-swizzled SMEM (`0`-ULP identical `(d_lo, d_hi)` FMA order to `dot32_e4m3_sh_u64`):
/// unpacks each `e4m3x4` (`4` floats) ONCE per `q = 0..8` and reuses them across all active tokens,
/// eliminating `4x` `F2FP`/`HADD2` ops AND preventing LLVM from CSE-hoisting `32` unpacked `f32`
/// weight registers simultaneously (`-28` GPRs -> `0/0/0 B` spill).
#[inline(always)]
unsafe fn dot32_e4m3_sh_tok4_u64(
    x_base: u32,
    sx16: u32,
    rem_toks: u32,
    w: (u64, u64, u64, u64),
) -> (f32, f32, f32, f32) {
    let mut d0_lo: f32;
    let mut d0_hi: f32;
    let mut d1_lo = 0.0f32;
    let mut d1_hi = 0.0f32;
    let mut d2_lo = 0.0f32;
    let mut d2_hi = 0.0f32;
    let mut d3_lo = 0.0f32;
    let mut d3_hi = 0.0f32;

    macro_rules! step_q0 {
        ($ww:expr) => {{
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            let off = x_base + sx16;
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(off);
            d0_lo = f0 * x0;
            d0_hi = f1 * x1;
            d0_lo = f2.mul_add(x2, d0_lo);
            d0_hi = f3.mul_add(x3, d0_hi);
            if rem_toks > 1 {
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(off + 2048);
                d1_lo = f0 * x0;
                d1_hi = f1 * x1;
                d1_lo = f2.mul_add(x2, d1_lo);
                d1_hi = f3.mul_add(x3, d1_hi);
            }
            if rem_toks > 2 {
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(off + 4096);
                d2_lo = f0 * x0;
                d2_hi = f1 * x1;
                d2_lo = f2.mul_add(x2, d2_lo);
                d2_hi = f3.mul_add(x3, d2_hi);
            }
            if rem_toks > 3 {
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(off + 6144);
                d3_lo = f0 * x0;
                d3_hi = f1 * x1;
                d3_lo = f2.mul_add(x2, d3_lo);
                d3_hi = f3.mul_add(x3, d3_hi);
            }
        }};
    }
    macro_rules! step_q {
        ($q:expr, $ww:expr) => {{
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            let off = x_base + ((($q) << 4) ^ sx16);
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(off);
            d0_lo = f0.mul_add(x0, d0_lo);
            d0_hi = f1.mul_add(x1, d0_hi);
            d0_lo = f2.mul_add(x2, d0_lo);
            d0_hi = f3.mul_add(x3, d0_hi);
            if rem_toks > 1 {
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(off + 2048);
                d1_lo = f0.mul_add(x0, d1_lo);
                d1_hi = f1.mul_add(x1, d1_hi);
                d1_lo = f2.mul_add(x2, d1_lo);
                d1_hi = f3.mul_add(x3, d1_hi);
            }
            if rem_toks > 2 {
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(off + 4096);
                d2_lo = f0.mul_add(x0, d2_lo);
                d2_hi = f1.mul_add(x1, d2_hi);
                d2_lo = f2.mul_add(x2, d2_lo);
                d2_hi = f3.mul_add(x3, d2_hi);
            }
            if rem_toks > 3 {
                let (x0, x1, x2, x3) = super::lds_v4_f32_s(off + 6144);
                d3_lo = f0.mul_add(x0, d3_lo);
                d3_hi = f1.mul_add(x1, d3_hi);
                d3_lo = f2.mul_add(x2, d3_lo);
                d3_hi = f3.mul_add(x3, d3_hi);
            }
        }};
    }
    step_q0!(w.0 as u32);
    step_q!(1u32, (w.0 >> 32) as u32);
    step_q!(2u32, w.1 as u32);
    step_q!(3u32, (w.1 >> 32) as u32);
    step_q!(4u32, w.2 as u32);
    step_q!(5u32, (w.2 >> 32) as u32);
    step_q!(6u32, w.3 as u32);
    step_q!(7u32, (w.3 >> 32) as u32);
    (d0_lo + d0_hi, d1_lo + d1_hi, d2_lo + d2_hi, d3_lo + d3_hi)
}

/// 16-B fallback (`u32 x 8`) twin of `dot32_e4m3_sh_tok4_u64` (`0`-ULP identical).
#[inline(always)]
unsafe fn dot32_e4m3_sh_tok4(
    x_base: u32,
    sx16: u32,
    rem_toks: u32,
    w: (u32, u32, u32, u32, u32, u32, u32, u32),
) -> (f32, f32, f32, f32) {
    let w64 = (
        (w.0 as u64) | ((w.1 as u64) << 32),
        (w.2 as u64) | ((w.3 as u64) << 32),
        (w.4 as u64) | ((w.5 as u64) << 32),
        (w.6 as u64) | ((w.7 as u64) << 32),
    );
    dot32_e4m3_sh_tok4_u64(x_base, sx16, rem_toks, w64)
}

/// Last-block (`blk0 + 2`) twin of `dot32_e4m3_sh_u64`: for `h == 1 && lane == 31`, `q = 4..7`
/// reads L1-hot `x[6128..6144)` directly so `x_sh[24448..24512)` stays disjoint for `sh_part[0..14)`
/// (eliminates 1 CTA-wide `bar.sync 0, 256` per layer with `0`-ULP parity).
#[inline(always)]
unsafe fn dot32_e4m3_sh_u64_last(
    x_base: u32,
    sx16: u32,
    x: *const f32,
    xwide: bool,
    is_blk5_l31: bool,
    w: (u64, u64, u64, u64),
) -> f32 {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0 as u32);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step_sh {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    macro_rules! step_hi {
        ($q:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = if is_blk5_l31 {
                load_f32x4(x.add(6128 + ((($q) - 4) << 2) as usize), xwide)
            } else {
                super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16))
            };
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step_sh!(1u32, (w.0 >> 32) as u32);
    step_sh!(2u32, w.1 as u32);
    step_sh!(3u32, (w.1 >> 32) as u32);
    step_hi!(4u32, w.2 as u32);
    step_hi!(5u32, (w.2 >> 32) as u32);
    step_hi!(6u32, w.3 as u32);
    step_hi!(7u32, (w.3 >> 32) as u32);
    d_lo + d_hi
}

/// Stage-6 raw-`u64` 2-row-per-warp 32-element E4M3 x FP32 dot product (`0`-ULP parity with
/// `dot32_e4m3_sh_pair` / `dot32_e4m3_x`, zero premature `LDG.256` unpack `MOV`s).
#[inline(always)]
unsafe fn dot32_e4m3_sh_pair_u64(
    x_base: u32,
    sx16: u32,
    wa: (u64, u64, u64, u64),
    wb: (u64, u64, u64, u64),
) -> (f32, f32) {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(wa.0 as u32);
    let mut a_lo = f0 * x0;
    let mut a_hi = f1 * x1;
    a_lo = f2.mul_add(x2, a_lo);
    a_hi = f3.mul_add(x3, a_hi);
    let (g0, g1, g2, g3) = e4m3x4_to_f32x4_hw(wb.0 as u32);
    let mut b_lo = g0 * x0;
    let mut b_hi = g1 * x1;
    b_lo = g2.mul_add(x2, b_lo);
    b_hi = g3.mul_add(x3, b_hi);

    macro_rules! step_pair {
        ($q:expr, $aw:expr, $bw:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($aw);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
            let (g0, g1, g2, g3) = e4m3x4_to_f32x4_hw($bw);
            b_lo = g0.mul_add(x0, b_lo);
            b_hi = g1.mul_add(x1, b_hi);
            b_lo = g2.mul_add(x2, b_lo);
            b_hi = g3.mul_add(x3, b_hi);
        }};
    }
    step_pair!(1u32, (wa.0 >> 32) as u32, (wb.0 >> 32) as u32);
    step_pair!(2u32, wa.1 as u32, wb.1 as u32);
    step_pair!(3u32, (wa.1 >> 32) as u32, (wb.1 >> 32) as u32);
    step_pair!(4u32, wa.2 as u32, wb.2 as u32);
    step_pair!(5u32, (wa.2 >> 32) as u32, (wb.2 >> 32) as u32);
    step_pair!(6u32, wa.3 as u32, wb.3 as u32);
    step_pair!(7u32, (wa.3 >> 32) as u32, (wb.3 >> 32) as u32);
    (a_lo + a_hi, b_lo + b_hi)
}

/// Last-block (`blk0 + 2`) twin of `dot32_e4m3_sh_pair_u64` (keeps `x_sh[24448..24512)` free
/// for `sh_part[0..14)` -> eliminates 1 CTA `bar.sync 0, 256` per layer with `0`-ULP parity).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn dot32_e4m3_sh_pair_u64_last(
    x_base: u32,
    sx16: u32,
    x: *const f32,
    xwide: bool,
    is_blk5_l31: bool,
    wa: (u64, u64, u64, u64),
    wb: (u64, u64, u64, u64),
) -> (f32, f32) {
    let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + sx16);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(wa.0 as u32);
    let mut a_lo = f0 * x0;
    let mut a_hi = f1 * x1;
    a_lo = f2.mul_add(x2, a_lo);
    a_hi = f3.mul_add(x3, a_hi);
    let (g0, g1, g2, g3) = e4m3x4_to_f32x4_hw(wb.0 as u32);
    let mut b_lo = g0 * x0;
    let mut b_hi = g1 * x1;
    b_lo = g2.mul_add(x2, b_lo);
    b_hi = g3.mul_add(x3, b_hi);

    macro_rules! step_sh {
        ($q:expr, $aw:expr, $bw:expr) => {{
            let (x0, x1, x2, x3) = super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16));
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($aw);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
            let (g0, g1, g2, g3) = e4m3x4_to_f32x4_hw($bw);
            b_lo = g0.mul_add(x0, b_lo);
            b_hi = g1.mul_add(x1, b_hi);
            b_lo = g2.mul_add(x2, b_lo);
            b_hi = g3.mul_add(x3, b_hi);
        }};
    }
    macro_rules! step_hi {
        ($q:expr, $aw:expr, $bw:expr) => {{
            let (x0, x1, x2, x3) = if is_blk5_l31 {
                load_f32x4(x.add(6128 + ((($q) - 4) << 2) as usize), xwide)
            } else {
                super::lds_v4_f32_s(x_base + ((($q) << 4) ^ sx16))
            };
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($aw);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
            let (g0, g1, g2, g3) = e4m3x4_to_f32x4_hw($bw);
            b_lo = g0.mul_add(x0, b_lo);
            b_hi = g1.mul_add(x1, b_hi);
            b_lo = g2.mul_add(x2, b_lo);
            b_hi = g3.mul_add(x3, b_hi);
        }};
    }
    step_sh!(1u32, (wa.0 >> 32) as u32, (wb.0 >> 32) as u32);
    step_sh!(2u32, wa.1 as u32, wb.1 as u32);
    step_sh!(3u32, (wa.1 >> 32) as u32, (wb.1 >> 32) as u32);
    step_hi!(4u32, wa.2 as u32, wb.2 as u32);
    step_hi!(5u32, (wa.2 >> 32) as u32, (wb.2 >> 32) as u32);
    step_hi!(6u32, wa.3 as u32, wb.3 as u32);
    step_hi!(7u32, (wa.3 >> 32) as u32, (wb.3 >> 32) as u32);
    (a_lo + a_hi, b_lo + b_hi)
}

/// Stage `x[0..6128)` (`1,532 x 16 B`, bijective 0-bank-conflict XOR swizzle `i4 ^ ((i4 >> 3) & 7)`)
/// once per CTA into SMEM, leaving `x_sh[24448..24512)` (`16` floats = `swz 1528..1531`) strictly
/// untouched for `sh_part[0..14)` (`half0 + half1` reduction with `0` pre-store `bar.sync`).
#[inline(always)]
unsafe fn stage_x_out_proj_dec(x: *const f32, x_sh_s: u32, tid: u32) {
    if XP_V8_ISSUE_OK && ((x as usize) & 31) == 0 {
        let mut i8 = tid;
        while i8 < 766 {
            let base = (i8 << 3) as usize;
            let (a0, a1, a2, a3, a4, a5, a6, a7) = ld_v8_u32(x.add(base) as *const u32);
            let i4 = i8 << 1;
            let swz0 = i4 ^ ((i4 >> 3) & 7);
            super::sts_v4_u32_s(x_sh_s + (swz0 << 4), a0, a1, a2, a3);
            super::sts_v4_u32_s(x_sh_s + ((swz0 ^ 1) << 4), a4, a5, a6, a7);
            i8 += 256;
        }
    } else {
        let xwide = ((x as usize) & 15) == 0;
        let mut i4 = tid;
        while i4 < 1532 {
            let base = (i4 << 2) as usize;
            let (a0, a1, a2, a3) = if xwide {
                ld_v4_u32(x.add(base) as *const u32)
            } else {
                (
                    (*x.add(base)).to_bits(),
                    (*x.add(base + 1)).to_bits(),
                    (*x.add(base + 2)).to_bits(),
                    (*x.add(base + 3)).to_bits(),
                )
            };
            let swz = i4 ^ ((i4 >> 3) & 7);
            super::sts_v4_u32_s(x_sh_s + (swz << 4), a0, a1, a2, a3);
            i4 += 256;
        }
    }
}

/// 32-element E4M3 x FP32 unscaled dot product against global `x` (`verify8`),
/// operation-for-operation bit-identical to `dot32_e4m3_sh` / `dot32_e4m3_sh_pair`.
#[inline(always)]
unsafe fn dot32_e4m3_x(
    xp: *const f32,
    xwide: bool,
    w: (u32, u32, u32, u32, u32, u32, u32, u32),
) -> f32 {
    let (x0, x1, x2, x3) = load_f32x4(xp, xwide);
    let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw(w.0);
    let mut d_lo = f0 * x0;
    let mut d_hi = f1 * x1;
    d_lo = f2.mul_add(x2, d_lo);
    d_hi = f3.mul_add(x3, d_hi);

    macro_rules! step {
        ($off:expr, $ww:expr) => {{
            let (x0, x1, x2, x3) = load_f32x4(xp.add($off), xwide);
            let (f0, f1, f2, f3) = e4m3x4_to_f32x4_hw($ww);
            d_lo = f0.mul_add(x0, d_lo);
            d_hi = f1.mul_add(x1, d_hi);
            d_lo = f2.mul_add(x2, d_lo);
            d_hi = f3.mul_add(x3, d_hi);
        }};
    }
    step!(4, w.1);
    step!(8, w.2);
    step!(12, w.3);
    step!(16, w.4);
    step!(20, w.5);
    step!(24, w.6);
    step!(28, w.7);
    d_lo + d_hi
}

/// P08 SECOND CUT (this wave, `0178da8` generation) — the 256-bit tier: ONE 32 B
/// request per lane-trip where the landed first cut used two 16 B ones. Measured
/// on this box, not assumed: `/opt/cuda/bin/ptxas` 13.4 (V13.4.92) at
/// `-arch=sm_120a` assembles `ld.global.v8.b32` rc=0 and `cuobjdump -sass` shows
/// it lowering to a single `LDG.E.ENL2.256` (one memory request, NOT two
/// LDG.128s). 32 B is exactly the run a lane already reads per trip, so the
/// activation stream is now 1 request/lane-trip (4 before the first cut, 2 after
/// it) and this is the last widening available without moving an operand between
/// lanes. No `.nc`: same V7 stale-line reasoning as `ld_v4_u32` above.
///
/// # Safety (alignment proof)
/// Returns the same eight consecutive u32 words as two `ld_v4_u32` calls in the
/// same order (LE word j at byte `p + 4j`), so every call site's operand order,
/// the `((SG0+SG1)+SG2)+SG3` tree, the single ARM A' `reduce_sum_f32`, the trip
/// count and the `base += 128` stride are all untouched. A 256-bit load needs
/// the address 32 B aligned: the run byte offset is `warp*per*8 + lane*32 +
/// 1024*i` on ARM A and `lane*32 + 1024*i` on ARM A', so only `x % 32` and (ARM
/// A only) `per % 4` can break it — both are guarded at the call sites, and
/// anything else takes the landed two-request v4 path, never scalar. P12 turned
/// the lattice half of that sentence into the `const _` gate headed "P12
/// ALIGNMENT PROOF, MACHINE-CHECKED", which is where `XP_ALIGN_V8`,
/// `XP_LANE_BASE`, `XP_TRIP_BASE` and `XP_PER_MOD_V8` come from.
#[inline(always)]
unsafe fn ld_v8_u32(p: *const u32) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    let e: u32;
    let f: u32;
    let g: u32;
    let h: u32;
    unsafe {
        ptx_asm!(
            "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];",
            out("=r") a, out("=r") b, out("=r") c, out("=r") d,
            out("=r") e, out("=r") f, out("=r") g, out("=r") h,
            in("l") p,
        );
    }
    (a, b, c, d, e, f, g, h)
}



/// Stage-4 full 8/8-warp Split-K=2 (`2` warps/row, `3` 1-KB blocks/half), `w_ldg_v8` (`LDG.256`),
/// MXFP8 `out_proj` decode (`N = 2560, K = 6144`, `376` CTAs, `0` global atomics, `0`
/// `d_dense_part` traffic, `100%` active warps across all `376` CTAs):
/// - Each CTA owns `6..=7` whole rows (`r_s = (bx*2560)/376 .. ((bx+1)*2560)/376`), partitioned
///   into `4` warp-pairs (`grp = ((wy >> 1) + (bx & 3)) & 3`, `h = wy & 1`):
///   - `n_rows == 7`: `3` pairs (`2` rows x `3` blks = `6` `LDG.256`) + `1` solo (`3` `LDG.256`).
///   - `n_rows == 6`: `2` pairs (`6` `LDG.256`) + `2` solos (`3` `LDG.256`).
///   - All `8/8` warps/CTA (`16/16` warps/SM = `4/4` warps/SMSP) execute concurrently with exact
///     SMSP balance across co-resident CTAs.
/// - Opening `3..4 KB/warp` (`28..30 KB/CTA` = `56..60 KB/SM` in flight) is issued BEFORE staging
///   `x` (`24,576 B`, `3 x ld_v8_u32`) + `bar.sync 0, 256`, hiding cold GDDR7 latency behind `x`
///   staging (`1` post-barrier refill for pair warps, `0` refills for solo warps).
/// - Clean `e4m3x4_to_f32x4_hw` + hoisted `* scl` (`dot32_e4m3_sh` / `dot32_e4m3_sh_pair`,
///   `8x` fewer muls, `0` SWAR clamps) + deterministic `half0 + half1` SMEM epilogue reusing
///   `x_sh_s[0..14)` (`0`-ULP `Plain == Spec` parity with `out_proj_mxfp8_streamk_verify8_inner`).
#[inline(always)]
unsafe fn out_proj_mxfp8_streamk_dec_cta_inner(
    bx_cta: usize,
    tid_in: usize,
    sh_red_in: *mut f32,
    args_in: u64,
    w: *const u8,
    sc: *const u8,
    x: *const f32,
    out_slot: usize,
) {
    const _: () = assert!(
        DEC_N_ROWS == 2560
            && DEC_BLKS_PER_ROW == 6
            && DEC_HALF_BLKS == 3
            && DEC_BLKS_PER_ROW == 2 * DEC_HALF_BLKS
            && DEC_BLKS_TOTAL == 15_360
            && FUSED_CTAS == 376
            && DEC_N_ROWS / FUSED_CTAS as u32 == 6
            && DEC_N_ROWS.div_ceil(FUSED_CTAS as u32) == 7
            && 6 >= 4
            && 7 <= 4 * 2
            && 7 * 2 <= 6144
            && 6144 <= super::fused::ARENA_W_OUT_PROJ.1
            && 6144 <= super::fused::ARENA_WIRED_MAX,
        "out_proj decode staged-x (6144 f32 = 24576 B) + 8-warp Split-K=2 geometry drifted"
    );
    let sh_s_in = shared::cvta_generic_to_shared_u32(sh_red_in as *const u8);
    let mut bx = bx_cta as u32;
    let mut tid = tid_in as u32;
    let mut w_u = w as u64;
    let mut sc_u = sc as u64;
    let mut x_u = x as u64;
    let mut args = args_in;
    let mut x_sh_s = sh_s_in;
    ptx_asm!(
        "",
        inout("+r") bx,
        inout("+r") tid,
        inout("+l") w_u,
        inout("+l") sc_u,
        inout("+l") x_u,
        inout("+l") args,
        inout("+r") x_sh_s,
        clobber("memory"),
    );
    let w = w_u as *const u8;
    let sc = sc_u as *const u8;
    let x = x_u as *const f32;

    // Whole-row CTA partition (`6..=7` rows/CTA), all 8/8 warps active via Split-K = 2
    // (`h = wy & 1`: `blk 0..3` vs `blk 3..6`) with SMSP-rotated `grp = ((wy >> 1) + (bx & 3)) & 3`.
    let lane = tid & 31;
    let wy = tid >> 5;
    let r_s = (bx * DEC_N_ROWS) / FUSED_CTAS as u32;
    let r_e = ((bx + 1) * DEC_N_ROWS) / FUSED_CTAS as u32;
    let n_rows = r_e - r_s;
    let n_pairs = n_rows - 4;
    let h = wy & 1;
    let grp = ((wy >> 1) + (bx & 3)) & 3;
    let is_pair = grp < n_pairs;
    let dr0 = if is_pair { grp << 1 } else { n_pairs + grp };
    let r0 = r_s + dr0;
    let blk0 = h * DEC_HALF_BLKS;
    let w32_ok = ((w as usize) & 31) == 0;
    const SH_PART_OFF_B: u32 = 1528 << 4; // 24,448 B (`16` floats disjoint from `x[0..6128)`)
    const _: () = assert!(
        SH_PART_OFF_B + 16 * 4 <= 6144 * 4,
        "out_proj disjoint sh_part[0..14) must fit within 24,576 B static SMEM"
    );
    let wrow0_lane = w.add((r0 as usize) * 6144 + (blk0 as usize) * 1024 + (lane as usize) * 32);
    let srow0_lane = sc.add((r0 as usize) * 192 + (blk0 as usize) * 32 + lane as usize);
    let x_sh_lane = x_sh_s + (lane << 7);
    let sx16 = (lane & 7) << 4;
    let x_base_0 = x_sh_lane + (blk0 << 12);
    let is_blk5_l31 = h == 1 && lane == 31;
    let xwide = ((x as usize) & 15) == 0;

    // Stage-6 zero-PHI `LDG.256` overlap: `w32_ok` is CTA-uniform so separating it around `x`
    // staging eliminates all control-flow tuple joins, and pre-issuing 3 unconditional
    // `w_ldg_v4_u64` loads (`wa = blk0`, `wb = blk1`, `wc = row+1 blk0` if pair else `blk2`)
    // emits `0` PHI `MOV` stalls before `stage_x_out_proj_dec` + `bar.sync 0, 256`.
    let (sum0, sum1) = if w32_ok {
        let wp2 = wrow0_lane.add(if is_pair { 6144 } else { 2048 });
        let sp2 = srow0_lane.add(if is_pair { 192 } else { 64 });
        let wa = super::w_ldg_v4_u64(wrow0_lane as *const u32);
        let wb = super::w_ldg_v4_u64(wrow0_lane.add(1024) as *const u32);
        let wc = super::w_ldg_v4_u64(wp2 as *const u32);
        let sa = nc_ldg_u8(srow0_lane);
        let sb = nc_ldg_u8(srow0_lane.add(32));
        let sc_b = nc_ldg_u8(sp2);

        stage_x_out_proj_dec(x, x_sh_s, tid);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        if is_pair {
            // Issue `blk 1` row `r0+1` (`4 KB/warp` in flight) while consuming pre-loaded `blk 0`.
            let wd = super::w_ldg_v4_u64(wrow0_lane.add(7168) as *const u32);
            let sd_b = nc_ldg_u8(srow0_lane.add(224));
            let (d0a, d1a) = dot32_e4m3_sh_pair_u64(x_base_0, sx16, wa, wc);
            let mut s0 = ue8m0_to_f32(sa).mul_add(d0a, 0.0f32);
            let mut s1 = ue8m0_to_f32(sc_b).mul_add(d1a, 0.0f32);

            // Issue `blk 2` pair into fresh SSA bindings (`0` register-swap PHIs).
            let we = super::w_ldg_v4_u64(wrow0_lane.add(2048) as *const u32);
            let wf = super::w_ldg_v4_u64(wrow0_lane.add(8192) as *const u32);
            let se = nc_ldg_u8(srow0_lane.add(64));
            let sf = nc_ldg_u8(srow0_lane.add(256));

            let (d0b, d1b) = dot32_e4m3_sh_pair_u64(x_base_0 + 4096, sx16, wb, wd);
            s0 = ue8m0_to_f32(sb).mul_add(d0b, s0);
            s1 = ue8m0_to_f32(sd_b).mul_add(d1b, s1);

            let (d0c, d1c) = dot32_e4m3_sh_pair_u64_last(
                x_base_0 + 8192,
                sx16,
                x,
                xwide,
                is_blk5_l31,
                we,
                wf,
            );
            s0 = ue8m0_to_f32(se).mul_add(d0c, s0);
            s1 = ue8m0_to_f32(sf).mul_add(d1c, s1);
            (s0, s1)
        } else {
            // Solo row (`r0`) x 3 pre-loaded K-blocks (`wa, wb, wc`): zero post-barrier loads.
            let mut s0 = ue8m0_to_f32(sa).mul_add(dot32_e4m3_sh_u64(x_base_0, sx16, wa), 0.0f32);
            s0 = ue8m0_to_f32(sb).mul_add(dot32_e4m3_sh_u64(x_base_0 + 4096, sx16, wb), s0);
            s0 = ue8m0_to_f32(sc_b).mul_add(
                dot32_e4m3_sh_u64_last(x_base_0 + 8192, sx16, x, xwide, is_blk5_l31, wc),
                s0,
            );
            (s0, 0.0f32)
        }
    } else {
        // 16 B-aligned weight fallback (`w` not 32 B aligned; dead on `>= 256 B` cuMemAlloc).
        stage_x_out_proj_dec(x, x_sh_s, tid);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut b = 0u32;
        while b < DEC_HALF_BLKS {
            let xb = x_base_0 + (b << 12);
            let wp0 = wrow0_lane.add((b << 10) as usize);
            let (a0, a1, a2, a3) = nc_ldg_v4_u32(wp0 as *const u32);
            let (a4, a5, a6, a7) = nc_ldg_v4_u32(wp0.add(16) as *const u32);
            let scl0 = ue8m0_to_f32(nc_ldg_u8(srow0_lane.add((b << 5) as usize)));
            let d0 = if b == 2 && is_blk5_l31 {
                dot32_e4m3_x(x.add(6112), xwide, (a0, a1, a2, a3, a4, a5, a6, a7))
            } else {
                dot32_e4m3_sh(xb, sx16, (a0, a1, a2, a3, a4, a5, a6, a7))
            };
            s0 = scl0.mul_add(d0, s0);
            if is_pair {
                let wp1 = wp0.add(6144);
                let (b0, b1, b2, b3) = nc_ldg_v4_u32(wp1 as *const u32);
                let (b4, b5, b6, b7) = nc_ldg_v4_u32(wp1.add(16) as *const u32);
                let scl1 = ue8m0_to_f32(nc_ldg_u8(srow0_lane.add((b << 5) as usize + 192)));
                let d1 = if b == 2 && is_blk5_l31 {
                    dot32_e4m3_x(x.add(6112), xwide, (b0, b1, b2, b3, b4, b5, b6, b7))
                } else {
                    dot32_e4m3_sh(xb, sx16, (b0, b1, b2, b3, b4, b5, b6, b7))
                };
                s1 = scl1.mul_add(d1, s1);
            }
            b += 1;
        }
        (s0, s1)
    };

    let mut p0_u = warp::reduce_sum_f32(sum0);
    let mut p1_u = if is_pair {
        warp::reduce_sum_f32(sum1)
    } else {
        0.0f32
    };

    let mut args_u = args;
    let mut x_sh_u = x_sh_s;
    let mut r_s_u = r_s;
    let mut n_rows_u = n_rows;
    let mut dr0_u = dr0;
    let mut h_u = h;
    let mut tid_u = tid;
    let mut is_pair_u = is_pair as u32;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") x_sh_u,
        inout("+r") r_s_u,
        inout("+r") n_rows_u,
        inout("+r") dr0_u,
        inout("+r") h_u,
        inout("+r") tid_u,
        inout("+r") is_pair_u,
        inout("+f") p0_u,
        inout("+f") p1_u,
        clobber("memory"),
    );

    // `sh_part = x_sh_u + SH_PART_OFF_B` (`[24448..24512)`) is strictly disjoint from `x[0..6128)`
    // SMEM -> write partials immediately with ZERO pre-store `bar.sync`, then one closing sync.
    let sh_part_s = x_sh_u + SH_PART_OFF_B;
    if (tid_u & 31) == 0 {
        st_shared_f32(sh_part_s + (((dr0_u << 1) | h_u) << 2), p0_u);
        if is_pair_u != 0 {
            st_shared_f32(sh_part_s + ((((dr0_u + 1) << 1) | h_u) << 2), p1_u);
        }
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    if tid_u < n_rows_u {
        let v0 = ld_shared_f32(sh_part_s + ((tid_u << 1) << 2));
        let v1 = ld_shared_f32(sh_part_s + (((tid_u << 1) | 1) << 2));
        let out = *((args_u + (out_slot as u64) * 8) as *const u64) as *mut f32;
        *out.add((r_s_u + tid_u) as usize) = v0 + v1;
    }
}

#[inline(always)]
unsafe fn st_shared_u32(saddr: u32, v: u32) {
    ptx_asm!("st.shared.u32 [%0], %1;", in("r") saddr, in("r") v, clobber("memory"));
}

#[inline(always)]
unsafe fn ld_shared_u32(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.shared.u32 %0, [%1];",
        out("=r") v,
        in("r") saddr,
        clobber("memory"),
    );
    v
}

#[inline(always)]
unsafe fn s7_ld_relaxed_gpu_u32(ptr: *const u32) -> u32 {
    let v: u32;
    ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") v,
        in("l") ptr,
        clobber("memory"),
    );
    v
}

/// Stage half-width `x_half[0..3072)` (`768 x 16 B` = `12,288 B`, bijective 0-bank-conflict XOR
/// swizzle `i4 ^ ((i4 >> 3) & 7)`) into SMEM for Stage-7 `S7-F3`/`S7-F4` cross-half `out_proj`.
/// All `3,072` floats fit strictly in `12,288 B <= 24,576 B`, eliminating `is_blk5_l31` tail loads.
#[inline(always)]
unsafe fn stage_x_out_proj_half_dec(x_half: *const f32, x_sh_s: u32, tid: u32) {
    if XP_V8_ISSUE_OK && ((x_half as usize) & 31) == 0 {
        let mut i8 = tid;
        while i8 < 384 {
            let base = (i8 << 3) as usize;
            let (a0, a1, a2, a3, a4, a5, a6, a7) = ld_v8_u32(x_half.add(base) as *const u32);
            let i4 = i8 << 1;
            let swz0 = i4 ^ ((i4 >> 3) & 7);
            super::sts_v4_u32_s(x_sh_s + (swz0 << 4), a0, a1, a2, a3);
            super::sts_v4_u32_s(x_sh_s + ((swz0 ^ 1) << 4), a4, a5, a6, a7);
            i8 += 256;
            // Prevent LLVM from unrolling 2 trips into 16 simultaneous LDG.256 GPRs (no memory clobber!).
            ptx_asm!("", inout("+r") i8);
        }
    } else {
        let xwide = ((x_half as usize) & 15) == 0;
        let mut i4 = tid;
        while i4 < 768 {
            let base = (i4 << 2) as usize;
            let (a0, a1, a2, a3) = if xwide {
                ld_v4_u32(x_half.add(base) as *const u32)
            } else {
                (
                    (*x_half.add(base)).to_bits(),
                    (*x_half.add(base + 1)).to_bits(),
                    (*x_half.add(base + 2)).to_bits(),
                    (*x_half.add(base + 3)).to_bits(),
                )
            };
            let swz = i4 ^ ((i4 >> 3) & 7);
            super::sts_v4_u32_s(x_sh_s + (swz << 4), a0, a1, a2, a3);
            i4 += 256;
            ptx_asm!("", inout("+r") i4);
        }
    }
}

/// Stage-7 `S7-F3`/`S7-F4` cross-half self-closing MXFP8 `out_proj` decode (`N = 2560, K = 6144`):
/// - `376` CTAs split into `h_half in 0..2` x `lx in 0..188`. Each CTA owns `13..=14` output rows
///   on its half (`blk0 = h_half * 3 .. +3`, `x[h_half*3072 .. +3072)`).
/// - Pre-issues `3..4 x w_ldg_v4_u64` (`58..60 KB/SM`) + scales BEFORE polling `wait_ctr >= wait_tgt`
///   (`gdn_half_ctr[h_half]` or `qsa_half_ctr[kvh]`), overlapping weight RTT with Phase 2 tail.
/// - Stashes CTA-uniform epilogue descriptors (`args`, `dt`, `op_pair_u`, `r_s`, `n_rows`, `h_half`)
///   in disjoint SMEM `x_sh_s + 12288` (`36 B`, `12,324 B <= 24,576 B`) before `wait_ctr` `bar.sync`
///   so ZERO epilogue pointers span the peak weight K-loop (`-9` live GPRs, `0 B` spill).
/// - Writes half partials to L2-hot `d_dense_part[h_half * 2560 + r]` (`[0..20,480)` strictly disjoint
///   from `s7_ctr_base` at `+7_340_032`), then `tid == 0` bumps `op_pair_ctr[lx]` via `atom.release.gpu`;
///   the 2nd finisher (`(old & 1) == 1`, `0` resets) executes `fence.acquire.gpu` + `.cg` loads and
///   writes `*out.add(r) = v0 + v1` (exact `half0 + half1` order -> `0`-ULP Verify parity).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn out_proj_mxfp8_half_dec_cta_inner(
    lx_in: u32,
    h_half_in: u32,
    tid_in: u32,
    sh0: *mut f32,
    args_in: u64,
    dt_in: u64,
    l_in: u32,
    wait_ctr_in: *const u32,
    wait_tgt_in: u32,
    op_pair_ctr_in: *mut u32,
) {
    const S7_HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const DEC_SH_META_OFF_B: u32 = 3072 * 4; // 12,288 B (disjoint from `x_half[0..3072)`)
    const _: () = assert!(
        DEC_N_ROWS == 2560
            && DEC_BLKS_PER_ROW == 6
            && DEC_HALF_BLKS == 3
            && DEC_BLKS_PER_ROW == 2 * DEC_HALF_BLKS
            && FUSED_CTAS == 376
            && S7_HALF_CTAS == 188
            && DEC_N_ROWS / S7_HALF_CTAS == 13
            && DEC_N_ROWS.div_ceil(S7_HALF_CTAS) == 14
            && 3072 + 12 <= super::fused::ARENA_W_OUT_PROJ.1
            && 3072 + 12 <= super::fused::ARENA_WIRED_MAX
            && (DEC_N_ROWS as usize) * 2 * 4 <= 7_340_032,
        "S7 out_proj half-dec geometry or d_dense_part[0..20480) isolation drifted"
    );

    let mut lx = lx_in;
    let mut h_half = h_half_in;
    let mut tid = tid_in;
    let mut x_sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let mut args = args_in;
    let mut dt = dt_in;
    let mut l = l_in;
    let mut wait_ctr_u = wait_ctr_in as u64;
    let mut wait_tgt = wait_tgt_in;
    let mut op_pair_u = op_pair_ctr_in as u64;
    ptx_asm!(
        "",
        inout("+r") lx,
        inout("+r") h_half,
        inout("+r") tid,
        inout("+r") x_sh_s,
        inout("+l") args,
        inout("+l") dt,
        inout("+r") l,
        inout("+l") wait_ctr_u,
        inout("+r") wait_tgt,
        inout("+l") op_pair_u,
        clobber("memory"),
    );

    let w_p = *((args + (A_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args + (A_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args + (A_X as u64) * 8) as *const u64) as *const u64;
    let w = *w_p.add(l as usize) as *const u8;
    let sc = *s_p.add(l as usize) as *const u8;
    let x = *x_p.add(l as usize) as *const f32;

    let bx = h_half * S7_HALF_CTAS + lx;
    let lane = tid & 31;
    let wy = tid >> 5;
    let r_s = (lx * DEC_N_ROWS) / S7_HALF_CTAS;
    let r_e = ((lx + 1) * DEC_N_ROWS) / S7_HALF_CTAS;
    let n_rows = r_e - r_s; // 13 or 14
    let n_pairs = n_rows - 8; // 5 or 6
    let grp = (wy + (bx & 7)) & 7;
    let is_pair = grp < n_pairs;
    let dr0 = if is_pair { grp << 1 } else { n_pairs + grp };
    let r0 = r_s + dr0;
    let blk0 = h_half * DEC_HALF_BLKS; // 0 or 3
    let w32_ok = ((w as usize) & 31) == 0;

    let sh_meta_s = x_sh_s + DEC_SH_META_OFF_B;
    if tid == 0 {
        st_shared_u32(sh_meta_s + 0, args as u32);
        st_shared_u32(sh_meta_s + 4, (args >> 32) as u32);
        st_shared_u32(sh_meta_s + 8, dt as u32);
        st_shared_u32(sh_meta_s + 12, (dt >> 32) as u32);
        st_shared_u32(sh_meta_s + 16, op_pair_u as u32);
        st_shared_u32(sh_meta_s + 20, (op_pair_u >> 32) as u32);
        st_shared_u32(sh_meta_s + 24, r_s);
        st_shared_u32(sh_meta_s + 28, n_rows);
        st_shared_u32(sh_meta_s + 32, h_half);
    }

    let wrow0_lane = w.add((r0 as usize) * 6144 + (blk0 as usize) * 1024 + (lane as usize) * 32);
    let srow0_lane = sc.add((r0 as usize) * 192 + (blk0 as usize) * 32 + lane as usize);
    let x_half = x.add((h_half as usize) * 3072);
    let x_base_0 = x_sh_s + (lane << 7);
    let sx16 = (lane & 7) << 4;

    let (sum0, sum1) = if w32_ok {
        // Pre-issue 3..4 x LDG.256 (`58..60 KB/SM` across pair/solo warps) + scales BEFORE
        // polling `wait_ctr`, overlapping cold weight RTT with Phase 2 tail (`0` extra PHIs).
        let wp2 = wrow0_lane.add(if is_pair { 6144 } else { 2048 });
        let sp2 = srow0_lane.add(if is_pair { 192 } else { 64 });
        let wa = super::w_ldg_v4_u64(wrow0_lane as *const u32);
        let wb = super::w_ldg_v4_u64(wrow0_lane.add(1024) as *const u32);
        let wc = super::w_ldg_v4_u64(wp2 as *const u32);
        let (wd, sd_b) = if is_pair {
            (
                super::w_ldg_v4_u64(wrow0_lane.add(7168) as *const u32),
                nc_ldg_u8(srow0_lane.add(224)),
            )
        } else {
            ((0u64, 0u64, 0u64, 0u64), 0u8)
        };
        let sa = nc_ldg_u8(srow0_lane);
        let sb = nc_ldg_u8(srow0_lane.add(32));
        let sc_b = nc_ldg_u8(sp2);
        // Stage-7E zero-GPR L2 prefetch for pair tail blocks (`we`, `wf` -> `80 KB/SM` in flight
        // across `wait_ctr` spin + `stage_x` barrier at `+0` GPRs!).
        if is_pair {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") wrow0_lane.add(2048));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") wrow0_lane.add(8192));
        }

        if tid == 0 {
            while (s7_ld_relaxed_gpu_u32(wait_ctr_u as *const u32).wrapping_sub(wait_tgt) as i32)
                < 0
            {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

        stage_x_out_proj_half_dec(x_half, x_sh_s, tid);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        if is_pair {
            let (d0a, d1a) = dot32_e4m3_sh_pair_u64(x_base_0, sx16, wa, wc);
            let mut s0 = ue8m0_to_f32(sa).mul_add(d0a, 0.0f32);
            let mut s1 = ue8m0_to_f32(sc_b).mul_add(d1a, 0.0f32);

            let we = super::w_ldg_v4_u64(wrow0_lane.add(2048) as *const u32);
            let wf = super::w_ldg_v4_u64(wrow0_lane.add(8192) as *const u32);
            let se = nc_ldg_u8(srow0_lane.add(64));
            let sf = nc_ldg_u8(srow0_lane.add(256));

            let (d0b, d1b) = dot32_e4m3_sh_pair_u64(x_base_0 + 4096, sx16, wb, wd);
            s0 = ue8m0_to_f32(sb).mul_add(d0b, s0);
            s1 = ue8m0_to_f32(sd_b).mul_add(d1b, s1);

            let (d0c, d1c) = dot32_e4m3_sh_pair_u64(x_base_0 + 8192, sx16, we, wf);
            s0 = ue8m0_to_f32(se).mul_add(d0c, s0);
            s1 = ue8m0_to_f32(sf).mul_add(d1c, s1);
            (s0, s1)
        } else {
            let mut s0 = ue8m0_to_f32(sa).mul_add(dot32_e4m3_sh_u64(x_base_0, sx16, wa), 0.0f32);
            s0 = ue8m0_to_f32(sb).mul_add(dot32_e4m3_sh_u64(x_base_0 + 4096, sx16, wb), s0);
            s0 = ue8m0_to_f32(sc_b).mul_add(dot32_e4m3_sh_u64(x_base_0 + 8192, sx16, wc), s0);
            (s0, 0.0f32)
        }
    } else {
        if tid == 0 {
            while (s7_ld_relaxed_gpu_u32(wait_ctr_u as *const u32).wrapping_sub(wait_tgt) as i32)
                < 0
            {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

        stage_x_out_proj_half_dec(x_half, x_sh_s, tid);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut b = 0u32;
        while b < DEC_HALF_BLKS {
            let xb = x_base_0 + (b << 12);
            let wp0 = wrow0_lane.add((b << 10) as usize);
            let (a0, a1, a2, a3) = nc_ldg_v4_u32(wp0 as *const u32);
            let (a4, a5, a6, a7) = nc_ldg_v4_u32(wp0.add(16) as *const u32);
            let scl0 = ue8m0_to_f32(nc_ldg_u8(srow0_lane.add((b << 5) as usize)));
            s0 = scl0.mul_add(
                dot32_e4m3_sh(xb, sx16, (a0, a1, a2, a3, a4, a5, a6, a7)),
                s0,
            );
            if is_pair {
                let wp1 = wp0.add(6144);
                let (b0, b1, b2, b3) = nc_ldg_v4_u32(wp1 as *const u32);
                let (b4, b5, b6, b7) = nc_ldg_v4_u32(wp1.add(16) as *const u32);
                let scl1 = ue8m0_to_f32(nc_ldg_u8(srow0_lane.add((b << 5) as usize + 192)));
                s1 = scl1.mul_add(
                    dot32_e4m3_sh(xb, sx16, (b0, b1, b2, b3, b4, b5, b6, b7)),
                    s1,
                );
            }
            b += 1;
        }
        (s0, s1)
    };

    let mut p0_u = warp::reduce_sum_f32(sum0);
    let mut p1_u = if is_pair {
        warp::reduce_sum_f32(sum1)
    } else {
        0.0f32
    };

    let mut x_sh_u = x_sh_s;
    let mut dr0_u = dr0;
    let mut tid_u = tid;
    let mut is_pair_u = is_pair as u32;
    ptx_asm!(
        "",
        inout("+r") x_sh_u,
        inout("+r") dr0_u,
        inout("+r") tid_u,
        inout("+r") is_pair_u,
        inout("+f") p0_u,
        inout("+f") p1_u,
        clobber("memory"),
    );

    let sh_meta_u = x_sh_u + DEC_SH_META_OFF_B;
    let args_u =
        (ld_shared_u32(sh_meta_u + 0) as u64) | ((ld_shared_u32(sh_meta_u + 4) as u64) << 32);
    let dt_u =
        (ld_shared_u32(sh_meta_u + 8) as u64) | ((ld_shared_u32(sh_meta_u + 12) as u64) << 32);
    let op_u =
        (ld_shared_u32(sh_meta_u + 16) as u64) | ((ld_shared_u32(sh_meta_u + 20) as u64) << 32);
    let r_s_u = ld_shared_u32(sh_meta_u + 24);
    let n_rows_u = ld_shared_u32(sh_meta_u + 28);
    let h_half_u = ld_shared_u32(sh_meta_u + 32);

    let part_base = *((dt_u + (MG_D_DENSE_PART as u64) * 8) as *const u64) as *mut f32;
    if (tid_u & 31) == 0 {
        let p_my = part_base.add((h_half_u * DEC_N_ROWS + r_s_u + dr0_u) as usize);
        ptx_asm!("st.global.f32 [%0], %1;", in("l") p_my, in("f") p0_u, clobber("memory"));
        if is_pair_u != 0 {
            ptx_asm!(
                "st.global.f32 [%0], %1;",
                in("l") p_my.add(1),
                in("f") p1_u,
                clobber("memory"),
            );
        }
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    // Stage-7E: `n_rows_u <= 14 < 32` fits 100% inside Warp 0 -> broadcast `old & 1` via
    // `warp::shuffle` and eliminate the 2nd epilogue `bar.sync 0, 256` (`-48` CTA bars/pass!).
    if tid_u < 32 {
        let fin0 = if tid_u == 0 {
            let old: u32;
            // Stage-7C hygiene: release-only RMW avoids wasted non-finisher `CCTL.IVALL`;
            // the 2nd finisher executes Warp-0 `fence.acquire.gpu;` + `.cg` loads below.
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") op_u as *mut u32,
                clobber("memory"),
            );
            old & 1
        } else {
            0u32
        };
        if warp::shuffle(fin0, 0) != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            if tid_u < n_rows_u {
                let r = (r_s_u + tid_u) as usize;
                let v0: f32;
                let v1: f32;
                ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") v0, in("l") part_base.add(r));
                ptx_asm!(
                    "ld.global.cg.f32 %0, [%1];",
                    out("=f") v1,
                    in("l") part_base.add(DEC_N_ROWS as usize + r),
                );
                let out = *((args_u + (A_O as u64) * 8) as *const u64) as *mut f32;
                *out.add(r) = v0 + v1;
            }
        }
    }
}

/// Public Stage-7 Phase-3 entry called by `fused_st_gdn_multi::run_s7_f3_gdn_fused` and
/// `fused_st_qsa_q::run_s7_f4_qsa_fused`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7_half_dec(
    cx: &Ctx,
    l: u32,
    lx: u32,
    h_half: u32,
    wait_ctr: *const u32,
    wait_tgt: u32,
    op_pair_ctr: *mut u32,
) {
    if cx.is_barrier_walk() || cx.args == 0 || cx.dt == 0 {
        return;
    }
    out_proj_mxfp8_half_dec_cta_inner(
        lx,
        h_half,
        cx.tid as u32,
        cx.sh_f32(0),
        cx.args,
        cx.dt,
        l,
        wait_ctr,
        wait_tgt,
        op_pair_ctr,
    );
}

/// 16-lane half-warp butterfly tail (`xor 8, 4, 2, 1`) matching `warp::reduce_sum_f32`
/// after the caller already folded the `xor 16` half (`acc_lo + acc_hi`).
#[inline(always)]
unsafe fn half_warp_reduce_sum_f32(mut v: f32) -> f32 {
    v += warp::shuffle_xor_f32(v, 8);
    v += warp::shuffle_xor_f32(v, 4);
    v += warp::shuffle_xor_f32(v, 2);
    v += warp::shuffle_xor_f32(v, 1);
    v
}

/// Stage `nrows <= 8` tokens x `512` floats (`<= 16,384 B` = `4,096` words) at column offset `k0`
/// into XOR-swizzled SMEM (`swz = i4 ^ ((i4 >> 3) & 7)` per `2,048 B` token slice) for
/// `0`-bank-conflict `dot32_e4m3_sh_u64` / `dot32_e4m3_sh` consumption across all 16 half-warps.
#[inline(always)]
unsafe fn stage_x_out_proj_verify8_512(
    x_tile: *const f32,
    k0: u32,
    xs: u32,
    nrows: u32,
    x_sh_s: u32,
    tid: u32,
) {
    if XP_V8_ISSUE_OK && ((x_tile as usize) & 31) == 0 && (xs & 7) == 0 {
        // Every caller enforces `1 <= nrows <= 8` (`total_v8 <= 512`) -> exact 2-trip `LDG.256`
        // (eliminates LLVM's dead 4x-unrolled loop bloat: `-12 KiB` I-cache, `-12` peak GPRs,
        // `0` loop branches across `288` stages/round).
        let total_v8 = nrows << 6; // nrows * 64 <= 512
        let tok0 = tid >> 6;
        let k8 = tid & 63;
        let i4 = k8 << 1;
        let swz0 = i4 ^ ((i4 >> 3) & 7);
        let dst0 = (tok0 << 11) + (swz0 << 4);
        let dst0_hi = (tok0 << 11) + ((swz0 ^ 1) << 4);
        let k_off = k0 + (k8 << 3);
        if tid < total_v8 {
            let (a0, a1, a2, a3, a4, a5, a6, a7) =
                ld_v8_u32(x_tile.add((tok0 * xs + k_off) as usize) as *const u32);
            super::sts_v4_u32_s(x_sh_s + dst0, a0, a1, a2, a3);
            super::sts_v4_u32_s(x_sh_s + dst0_hi, a4, a5, a6, a7);
        }
        if tid + 256 < total_v8 {
            let (b0, b1, b2, b3, b4, b5, b6, b7) =
                ld_v8_u32(x_tile.add(((tok0 + 4) * xs + k_off) as usize) as *const u32);
            super::sts_v4_u32_s(x_sh_s + dst0 + 8192, b0, b1, b2, b3);
            super::sts_v4_u32_s(x_sh_s + dst0_hi + 8192, b4, b5, b6, b7);
        }
    } else {
        let xwide = ((x_tile as usize) & 15) == 0 && (xs & 3) == 0;
        let total_v4 = nrows << 7; // nrows * 128
        let mut i4_all = tid;
        while i4_all < total_v4 {
            let tok = i4_all >> 7;
            let i4 = i4_all & 127;
            let base = (tok * xs + k0 + (i4 << 2)) as usize;
            let (a0, a1, a2, a3) = if xwide {
                ld_v4_u32(x_tile.add(base) as *const u32)
            } else {
                (
                    (*x_tile.add(base)).to_bits(),
                    (*x_tile.add(base + 1)).to_bits(),
                    (*x_tile.add(base + 2)).to_bits(),
                    (*x_tile.add(base + 3)).to_bits(),
                )
            };
            let swz = i4 ^ ((i4 >> 3) & 7);
            super::sts_v4_u32_s(x_sh_s + (tok << 11) + (swz << 4), a0, a1, a2, a3);
            i4_all += 256;
            ptx_asm!("", inout("+r") i4_all);
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn out_proj_verify8_hc_combine_sumsq(
    mut args_u: u64,
    mut dt_u: u64,
    mut out_base_u: u64,
    os_u: u32,
    nrows_u: u32,
    n_rows_u: u32,
    r_s_u: u32,
    tid_u: u32,
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
) {
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+l") out_base_u,
        clobber("memory"),
    );
    if os_u != 2560
        || !super::fused_st_hc_down::hc_pre_norm_fused_ok(args_u, nrows_u)
        || *((args_u + (super::fused_st_hc_norm::PRE_COMBINE_ATTN as u64) * 8) as *const u64)
            != out_base_u
    {
        return;
    }
    let res_base =
        *((args_u + (super::fused_st_hc_down::HC_NORM_RES_SLOT as u64) * 8) as *const u64)
            as *mut f32;
    let res_stride =
        *((args_u + (super::fused_st_hc_down::HC_NORM_RES_STRIDE_SLOT as u64) * 8) as *const u64)
            as usize;
    let inj_row = *((args_u + (super::fused_st_hc_norm::PRE_COMBINE_INJ_ROW as u64) * 8)
        as *const u64) as usize;
    let inj_base = *((args_u + (super::fused_st_hc_norm::PRE_COMBINE_INJECT as u64) * 8)
        as *const u64) as *const f32;
    let dp_u = *((dt_u + (MG_D_DENSE_PART as u64) * 8) as *const u64);
    let sumsq_base = (dp_u
        + super::fused_st_hc_down::S7C_V_BASE_FALLBACK_OFF
        + super::fused_st_hc_down::S7C_V_HC_SUMSQ_OFF
        + 128) as *mut f32;
    let act = tid_u < n_rows_u;
    let r = (r_s_u + tid_u) as usize;
    let mut tok = 0u32;
    while tok < nrows_u {
        let bo_v = if !act {
            0.0f32
        } else {
            match tok {
                0 => s0,
                1 => s1,
                2 => s2,
                3 => s3,
                4 => s4,
                5 => s5,
                6 => s6,
                _ => s7,
            }
        };
        let inj_p = inj_base.add((tok as usize) * inj_row);
        let res_tok = res_base.add((tok as usize) * res_stride);
        let mut c = 0u32;
        while c < 4 {
            let cw = super::fused_st_hc_norm::hc_combine_weight(*inj_p.add(c as usize));
            let sq = if act {
                let rp = res_tok.add((c as usize) * 2560 + r);
                let m = *rp + bo_v * cw;
                *rp = m;
                m * m
            } else {
                0.0f32
            };
            let sum_sq = warp::reduce_sum_f32(sq);
            if tid_u == 0 {
                ptx_asm!(
                    "red.relaxed.gpu.global.add.f32 [%0], %1;",
                    in("l") sumsq_base.add((tok * 4 + c) as usize),
                    in("f") sum_sq,
                    clobber("memory"),
                );
            }
            c += 1;
        }
        tok += 1;
    }
}

/// Stage-7C/7D `S7C-F3`/`S7C-F4` cross-half self-closing MXFP8 `out_proj` Verify (`M <= 8`,
/// `N = 2560`, `K = 6144`, **`0/0/0 B` spill**):
/// - `376` CTAs split into `h_half in 0..2` x `lx in 0..188` (`13..=14` rows/CTA, `1` row/half-warp).
/// - Stashes all CTA-uniform descriptors (`args`, `dt`, `op_pair_u`, `x_tile`, `r_s`, `n_rows`,
///   `h_half`, `xs`, `os`, `nrows`, `w`, `sc`, `sh0`, `x_ext_s`) in disjoint SMEM `x_sh_s + 16384`
///   (`84 B`, `16,468 B <= 24,576 B`) before the `wait_ctr` `bar.sync 0, 256`, slashing loop-carried
///   state to `7` GPRs.
/// - Pre-issues **Depth=2 raw `w_ldg_v4_u64`** (`28.7 KB/SM` = `3.0x` Little's Law floor) + scales
///   BEFORE polling `wait_ctr >= wait_tgt` (`ver_gdn_half_ctr[h_half]` or `ver_qsa_half_ctr[kvh]`).
/// - Ping-pongs `16 KB` `stage_x` staging between Bank-0 `x_sh_s [0..16384)` (even stages) and
///   Bank-1 `x_ext_s [0..16384)` (odd stages, reloaded from `sh_meta + 80` at `+0` GPRs, keeping
///   `sh_meta` untouched in `x_sh_s + 16384`), eliminating all 5 inner WAR `bar.sync 0, 256` hazard
///   barriers per half (`11 -> 6` bars/half = `-480` CTA barriers/round!).
/// - Runs `while pair < 3` (even -> `lo0..lo7`, odd -> `hi0..hi7`, in-place reload of `w_even`/`w_odd`
///   STRICTLY AFTER consumption -> `16` peak weight GPRs instead of `32`, `0` swap `MOV`s, `0` branch
///   on parity, anti-unrolled `stage_x` `<= 8` temp GPRs, peak `~63` local GPRs -> **`0/0/0 B` spill**
///   in both `fused_verify` & `fused_spec_round`), `0`-ULP identical to `M = 1` Decode.
/// - Writes half partials to `d_dense_part[h_half * 20_480 + t * 2560 + r]` (`[0..163,840 B)`),
///   signals `ver_op_pair_ctr[lx]` via `atom.release.gpu`, and the 2nd finisher (`(old & 1) == 1`)
///   executes all-256-thread `fence.acquire.gpu;` + `.cg` loads -> `*out[tok, r] = v0 + v1`
///   (clamped non-finite -> `0.0`, pad rows `nrows..8` -> `0.0`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn out_proj_mxfp8_half_verify8_inner(
    lx_in: u32,
    h_half_in: u32,
    tid_in: u32,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    args_in: u64,
    dt_in: u64,
    aux_in: u64,
    l_in: u32,
    wait_ctr_in: *const u32,
    wait_tgt_in: u32,
    op_pair_ctr_in: *mut u32,
) {
    const S7C_HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const VER_HALF_STRIDE: u32 = DEC_N_ROWS * (VERIFY_W as u32); // 20,480 f32 = 81,920 B
    const VER_SH_META_OFF_B: u32 = 4096 * 4; // 16,384 B (disjoint from `16 KB` `x_sh[0..4096)`)
    const _: () = assert!(
        DEC_N_ROWS == 2560
            && VERIFY_W == 8
            && DEC_BLKS_PER_ROW == 6
            && DEC_HALF_BLKS == 3
            && FUSED_CTAS == 376
            && S7C_HALF_CTAS == 188
            && DEC_N_ROWS / S7C_HALF_CTAS == 13
            && DEC_N_ROWS.div_ceil(S7C_HALF_CTAS) == 14
            && 14 <= 16
            && 14 * VERIFY_W <= 256
            && 4096 + 21 <= super::fused::ARENA_W_OUT_PROJ.1
            && 4096 + 21 <= super::fused::ARENA_WIRED_MAX
            && 4096 <= super::fused::SH_VERIFY_EXT_F32
            && 96 * 256 <= super::fused::SH_VERIFY_EXT_F32 * 4
            && 1024 + 4096 <= VER_SH_META_OFF_B as usize
            && (VER_HALF_STRIDE as usize) * 2 * 4 <= 7_340_032,
        "S7C out_proj half-verify8 geometry or d_dense_part[0..163840) isolation drifted"
    );

    let mut lx = lx_in;
    let mut h_half = h_half_in;
    let mut tid = tid_in;
    let mut x_sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let mut x_ext_s = shared::cvta_generic_to_shared_u32(sh_ext0 as *const u8);
    let mut args = args_in;
    let mut dt = dt_in;
    let mut aux_u = aux_in;
    let mut l = l_in;
    let mut wait_ctr_u = wait_ctr_in as u64;
    let mut wait_tgt = wait_tgt_in;
    let mut op_pair_u = op_pair_ctr_in as u64;
    ptx_asm!(
        "",
        inout("+r") lx,
        inout("+r") h_half,
        inout("+r") tid,
        inout("+r") x_sh_s,
        inout("+r") x_ext_s,
        inout("+l") args,
        inout("+l") dt,
        inout("+l") aux_u,
        inout("+r") l,
        inout("+l") wait_ctr_u,
        inout("+r") wait_tgt,
        inout("+l") op_pair_u,
        clobber("memory"),
    );

    let w_p = *((args + (P_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args + (P_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args + (P_X as u64) * 8) as *const u64) as *const u64;
    let p_rows = *((args + (P_ROWS as u64) * 8) as *const u64) as u32;
    let aux_lr = (aux_u & 0xF) as u32;
    let nrows_init = if aux_lr > 0 && aux_lr < p_rows {
        aux_lr
    } else {
        p_rows
    };
    let mut xs_init = *((args + (P_XSTRIDE as u64) * 8) as *const u64) as u32;
    let mut os_init = *((args + (P_OSTRIDE as u64) * 8) as *const u64) as u32;
    if xs_init == 0 {
        xs_init = 6144;
    }
    if os_init == 0 {
        os_init = DEC_N_ROWS;
    }
    if w_p.is_null()
        || s_p.is_null()
        || x_p.is_null()
        || p_rows == 0
        || p_rows > VERIFY_W as u32
    {
        super::refuse_trap();
    }
    let w = *w_p.add(l as usize) as *const u8;
    let sc = *s_p.add(l as usize) as *const u8;
    let x_tile_init = *x_p.add(l as usize) as *const f32;
    if w.is_null() || sc.is_null() || x_tile_init.is_null() {
        super::refuse_trap();
    }

    let hw_init = tid >> 4; // 0..15 (1 row per half-warp)
    let sl_init = tid & 15; // 0..15 (32 elems/lane -> 512 elems/stage)
    let r_s_init = (lx * DEC_N_ROWS) / S7C_HALF_CTAS;
    let r_e_init = ((lx + 1) * DEC_N_ROWS) / S7C_HALF_CTAS;
    let n_rows_init = r_e_init - r_s_init; // 13 or 14
    let active_init = hw_init < n_rows_init;
    let r_my_init = r_s_init + hw_init;
    let k_half_init = h_half * 3072;
    let w32_ok = ((w as usize) & 31) == 0;
    let use_tc = w32_ok && (((sc as usize) & 3) == 0) && !super::fused::verify_simt_0ulp(args);

    let sh_meta_s = x_sh_s + VER_SH_META_OFF_B;
    if tid == 0 {
        let xt_u = x_tile_init as u64;
        let w_u = w as u64;
        let sc_u = sc as u64;
        let sh0_u = sh0 as u64;
        st_shared_u32(sh_meta_s + 0, args as u32);
        st_shared_u32(sh_meta_s + 4, (args >> 32) as u32);
        st_shared_u32(sh_meta_s + 8, dt as u32);
        st_shared_u32(sh_meta_s + 12, (dt >> 32) as u32);
        st_shared_u32(sh_meta_s + 16, op_pair_u as u32);
        st_shared_u32(sh_meta_s + 20, (op_pair_u >> 32) as u32);
        st_shared_u32(sh_meta_s + 24, xt_u as u32);
        st_shared_u32(sh_meta_s + 28, (xt_u >> 32) as u32);
        st_shared_u32(sh_meta_s + 32, r_s_init);
        st_shared_u32(sh_meta_s + 36, n_rows_init);
        st_shared_u32(sh_meta_s + 40, h_half);
        st_shared_u32(sh_meta_s + 44, xs_init);
        st_shared_u32(sh_meta_s + 48, os_init);
        st_shared_u32(sh_meta_s + 52, nrows_init);
        st_shared_u32(sh_meta_s + 56, w_u as u32);
        st_shared_u32(sh_meta_s + 60, (w_u >> 32) as u32);
        st_shared_u32(sh_meta_s + 64, sc_u as u32);
        st_shared_u32(sh_meta_s + 68, (sc_u >> 32) as u32);
        st_shared_u32(sh_meta_s + 72, sh0_u as u32);
        st_shared_u32(sh_meta_s + 76, (sh0_u >> 32) as u32);
        st_shared_u32(sh_meta_s + 80, x_ext_s);
    }

    if use_tc {
        // Default MXFP8 `m16n8k32` (`QMMA.SF`) TC Verify path:
        // - ALL `13..=14` rows of CTA `lx` fit in ONE `m16` tile; `K_half = 3072 = 24 x k128`
        //   splits cleanly across 8 warps = `3 x k128` (`12 QMMA.SF` ops/warp).
        // - Pre-issues BOTH `s = 0` AND `s = 1` (`DEPTH=2`, 67% in registers) + L2-prefetches `s = 2`
        //   (100% of weights in flight!) BEFORE `wait_ctr`, then drops ALL setup pointers behind an
        //   opaque lifetime fence before staging + unrolled 3-step DEPTH=2 MMA (`0 B` spills).
        // - Stages ALL `96` groups of `x[0..nrows_init]` ONCE in Bank 1 `SH_VERIFY_EXT` (`24,576 B`)
        //   + scales in Bank 0 `[0..768 B)` (1 `bar.sync` vs 12 in SIMT), skipping `rows 4..8` when `<= 4`.
        let (
            (mut cw0_0, mut cw0_1, mut cw0_2, mut cw0_3),
            (mut cw1_0, mut cw1_1, mut cw1_2, mut cw1_3),
            mut csc,
            (mut nw0_0, mut nw0_1, mut nw0_2, mut nw0_3),
            (mut nw1_0, mut nw1_1, mut nw1_2, mut nw1_3),
            mut nsc,
        ) = {
            let wy = tid >> 5;
            let lane = tid & 31;
            let rr = lane >> 2;
            let q = lane & 3;
            let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
            let ok1 = rr + 8 < n_rows_init;
            let ok_sc = sfa_lo < n_rows_init;
            let w_r0 = w.add(
                ((r_s_init + rr) as usize) * 6144 + (k_half_init as usize) + ((q as usize) << 5),
            );
            let b0 = (wy as usize) << 7;
            let lw0 = super::w_ldg_v4_u64_l2ef(w_r0.add(b0) as *const u32);
            let lw1 = if ok1 {
                super::w_ldg_v4_u64_l2ef(w_r0.add(8 * 6144 + b0) as *const u32)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let mw0 = super::w_ldg_v4_u64_l2ef(w_r0.add(b0 + 1024) as *const u32);
            let mw1 = if ok1 {
                super::w_ldg_v4_u64_l2ef(w_r0.add(8 * 6144 + b0 + 1024) as *const u32)
            } else {
                (0u64, 0u64, 0u64, 0u64)
            };
            let (lsc, msc) = if ok_sc {
                let sc_r = sc.add(((r_s_init + sfa_lo) as usize) * 192 + (h_half as usize) * 96);
                (
                    super::tc_ld_nc_u32(sc_r.add((wy as usize) << 2) as *const u32),
                    super::tc_ld_nc_u32(sc_r.add(((8 + wy) as usize) << 2) as *const u32),
                )
            } else {
                (0x7F7F_7F7F, 0x7F7F_7F7F)
            };
            if q == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0.add(b0 + 2048));
                if ok1 {
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_r0.add(8 * 6144 + b0 + 2048));
                }
            }
            (lw0, lw1, lsc, mw0, mw1, msc)
        };

        if tid == 0 {
            while (s7_ld_relaxed_gpu_u32(wait_ctr_u as *const u32).wrapping_sub(wait_tgt) as i32)
                < 0
            {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

        // Opaque lifetime fence: kill ALL setup pointers (`w`, `sc`, `sh0`, `x_tile_init`,
        // `wait_ctr_u`, `args`, `dt`, `op_pair_u`) before cooperative 256-thread Bank-1 SMEM
        // `x_tile` quantization + 3-step DEPTH=2 TC MMA + Warp-0-only closing epilogue.
        ptx_asm!(
            "",
            inout("+r") x_sh_s,
            inout("+r") x_ext_s,
            inout("+r") tid,
            inout("+l") cw0_0,
            inout("+l") cw0_1,
            inout("+l") cw0_2,
            inout("+l") cw0_3,
            inout("+l") cw1_0,
            inout("+l") cw1_1,
            inout("+l") cw1_2,
            inout("+l") cw1_3,
            inout("+r") csc,
            inout("+l") nw0_0,
            inout("+l") nw0_1,
            inout("+l") nw0_2,
            inout("+l") nw0_3,
            inout("+l") nw1_0,
            inout("+l") nw1_1,
            inout("+l") nw1_2,
            inout("+l") nw1_3,
            inout("+r") nsc,
            clobber("memory"),
        );

        {
            let sh_meta_tc = x_sh_s + VER_SH_META_OFF_B;
            let x_tile_tc = ((ld_shared_u32(sh_meta_tc + 24) as u64)
                | ((ld_shared_u32(sh_meta_tc + 28) as u64) << 32)) as *const f32;
            let k_half_tc = ld_shared_u32(sh_meta_tc + 40) * 3072;
            let xs_tc = ld_shared_u32(sh_meta_tc + 44);
            let nrows_tc = ld_shared_u32(sh_meta_tc + 52);
            super::tc_stage_x_e4m3_groups::<96>(
                x_tile_tc,
                xs_tc,
                k_half_tc,
                nrows_tc,
                x_ext_s,
                x_sh_s,
                tid,
            );
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        let sh_meta_tc = x_sh_s + VER_SH_META_OFF_B;
        let wy = tid >> 5;
        let lane = tid & 31;
        let rr = lane >> 2;
        let q = lane & 3;
        let (_, src_lane_hi) = super::tc_sfa_lane_info(lane);
        let tok_live = rr < ld_shared_u32(sh_meta_tc + 52);
        let lane_x_off = x_ext_s + (lane << 2);
        let tok_xs_off = x_sh_s + rr * 96;

        // Step `s = 0` (`c128 = wy`, weights already in `cw0/cw1/csc`, Bank-1 SMEM `x`).
        let g0_0 = wy << 2;
        let sfb4_0 = if tok_live {
            super::tc_lds_u32_s(tok_xs_off + g0_0)
        } else {
            0x7F7F_7F7F
        };
        let (mut d0, mut d1, mut d2, mut d3) = super::tc_m16n8k32_k128_step(
            0.0f32,
            0.0f32,
            0.0f32,
            0.0f32,
            (cw0_0, cw0_1, cw0_2, cw0_3),
            (cw1_0, cw1_1, cw1_2, cw1_3),
            csc,
            src_lane_hi,
            lane_x_off + (g0_0 << 8),
            sfb4_0,
            tok_live,
            q,
        );
        // Load `s = 2` (`c128 = 16 + wy`) reusing freed `(cw0, cw1, csc)` — overlaps Step `s = 1`!
        {
            let r_s_l = ld_shared_u32(sh_meta_tc + 32);
            let n_rows_l = ld_shared_u32(sh_meta_tc + 36);
            let h_half_l = ld_shared_u32(sh_meta_tc + 40);
            let w_l = ((ld_shared_u32(sh_meta_tc + 56) as u64)
                | ((ld_shared_u32(sh_meta_tc + 60) as u64) << 32)) as *const u8;
            let sc_l = ((ld_shared_u32(sh_meta_tc + 64) as u64)
                | ((ld_shared_u32(sh_meta_tc + 68) as u64) << 32)) as *const u8;
            let nc = 16 + wy;
            let w_r0 = w_l.add(
                ((r_s_l + rr) as usize) * 6144
                    + ((h_half_l * 3072) as usize)
                    + ((q as usize) << 5)
                    + ((nc as usize) << 7),
            );
            (cw0_0, cw0_1, cw0_2, cw0_3) = super::w_ldg_v4_u64_l2ef(w_r0 as *const u32);
            if rr + 8 < n_rows_l {
                (cw1_0, cw1_1, cw1_2, cw1_3) =
                    super::w_ldg_v4_u64_l2ef(w_r0.add(8 * 6144) as *const u32);
            }
            let (sfa_lo_l, _) = super::tc_sfa_lane_info(lane);
            if sfa_lo_l < n_rows_l {
                let sc_r = sc_l.add(
                    ((r_s_l + sfa_lo_l) as usize) * 192
                        + (h_half_l as usize) * 96
                        + ((nc as usize) << 2),
                );
                csc = super::tc_ld_nc_u32(sc_r as *const u32);
            }
        }
        // Step `s = 1` (`c128 = 8 + wy`, already in `nw0/nw1/nsc` since before `wait_ctr`!)
        let g0_1 = (8 + wy) << 2;
        let sfb4_1 = if tok_live {
            super::tc_lds_u32_s(tok_xs_off + g0_1)
        } else {
            0x7F7F_7F7F
        };
        (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
            d0,
            d1,
            d2,
            d3,
            (nw0_0, nw0_1, nw0_2, nw0_3),
            (nw1_0, nw1_1, nw1_2, nw1_3),
            nsc,
            src_lane_hi,
            lane_x_off + (g0_1 << 8),
            sfb4_1,
            tok_live,
            q,
        );
        // Step `s = 2` (`c128 = 16 + wy`)
        let g0_2 = (16 + wy) << 2;
        let sfb4_2 = if tok_live {
            super::tc_lds_u32_s(tok_xs_off + g0_2)
        } else {
            0x7F7F_7F7F
        };
        (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
            d0,
            d1,
            d2,
            d3,
            (cw0_0, cw0_1, cw0_2, cw0_3),
            (cw1_0, cw1_1, cw1_2, cw1_3),
            csc,
            src_lane_hi,
            lane_x_off + (g0_2 << 8),
            sfb4_2,
            tok_live,
            q,
        );

        let n_rows_e = ld_shared_u32(sh_meta_tc + 36);
        let nrows_e = ld_shared_u32(sh_meta_tc + 52);
        let ok1_e = rr + 8 < n_rows_e;
        let c0 = q << 1;
        let sh_red_s = x_sh_s + 1024;
        let red_w = sh_red_s + (wy << 9);
        if c0 < nrows_e {
            super::tc_sts_f32_s(red_w + ((c0 << 4) + rr) * 4, d0);
            if ok1_e {
                super::tc_sts_f32_s(red_w + ((c0 << 4) + rr + 8) * 4, d2);
            }
        }
        if c0 + 1 < nrows_e {
            super::tc_sts_f32_s(red_w + (((c0 + 1) << 4) + rr) * 4, d1);
            if ok1_e {
                super::tc_sts_f32_s(red_w + (((c0 + 1) << 4) + rr + 8) * 4, d3);
            }
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        // Parallel 8-warp epilogue (`1` warp per active token `0..nrows_w`): eliminates 8x Warp-0
        // partial-sum serialization, keeps our own half's `my_sum` in register (`-50%` `d_dense_part`
        // reads), pipelines all 4 `b.res` streams back-to-back, and scatters 4 stream atomics.
        let wy_w = tid >> 5;
        let lane_w = tid & 31;
        let x_sh_w: u32;
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %1, %%y; }",
            out("=r") x_sh_w,
            in("r") x_sh_s,
            clobber("memory"),
        );
        let sh_meta_w = x_sh_w + VER_SH_META_OFF_B;
        let dt_w = (ld_shared_u32(sh_meta_w + 8) as u64)
            | ((ld_shared_u32(sh_meta_w + 12) as u64) << 32);
        let r_s_w = ld_shared_u32(sh_meta_w + 32);
        let n_rows_w = ld_shared_u32(sh_meta_w + 36);
        let h_half_w = ld_shared_u32(sh_meta_w + 40);
        let nrows_w = ld_shared_u32(sh_meta_w + 52);
        let part_base0 =
            *((dt_w + (MG_D_DENSE_PART as u64) * 8) as *const u64) as *mut f32;
        let act_w = (wy_w < nrows_w) && (lane_w < n_rows_w);
        let my_sum = if act_w {
            let base_r = x_sh_w + 1024 + ((wy_w << 4) + lane_w) * 4;
            let mut sum = super::tc_lds_f32_s(base_r);
            sum += super::tc_lds_f32_s(base_r + 512);
            sum += super::tc_lds_f32_s(base_r + 1024);
            sum += super::tc_lds_f32_s(base_r + 1536);
            sum += super::tc_lds_f32_s(base_r + 2048);
            sum += super::tc_lds_f32_s(base_r + 2560);
            sum += super::tc_lds_f32_s(base_r + 3072);
            sum += super::tc_lds_f32_s(base_r + 3584);
            let dst = part_base0.add(
                (h_half_w * VER_HALF_STRIDE + wy_w * DEC_N_ROWS + r_s_w + lane_w) as usize,
            );
            ptx_asm!(
                "st.global.cg.f32 [%0], %1;",
                in("l") dst,
                in("f") sum,
                clobber("memory"),
            );
            sum
        } else {
            0.0f32
        };
        ptx_asm!("fence.acq_rel.cta; bar.sync 0, 256;", clobber("memory"));
        if tid == 0 {
            let op_w = (ld_shared_u32(sh_meta_w + 16) as u64)
                | ((ld_shared_u32(sh_meta_w + 20) as u64) << 32);
            let old: u32;
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") op_w as *mut u32,
                clobber("memory"),
            );
            st_shared_u32(sh_meta_w + 24, old & 1);
        }
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        if ld_shared_u32(sh_meta_w + 24) != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let args_w = (ld_shared_u32(sh_meta_w + 0) as u64)
                | ((ld_shared_u32(sh_meta_w + 4) as u64) << 32);
            let os_w = ld_shared_u32(sh_meta_w + 48);
            let out_base = *((args_w + (P_O as u64) * 8) as *const u64) as *mut f32;
            let r = (r_s_w + lane_w) as usize;
            if wy_w < nrows_w {
                let bo = if lane_w < n_rows_w {
                    let other_off = ((1 - h_half_w) * VER_HALF_STRIDE + wy_w * DEC_N_ROWS) as usize
                        + r;
                    let other: f32;
                    ptx_asm!(
                        "ld.global.cg.f32 %0, [%1];",
                        out("=f") other,
                        in("l") (part_base0 as *const f32).add(other_off),
                    );
                    let tot = my_sum + other;
                    let bo_v = if tot.is_finite() { tot } else { 0.0f32 };
                    *out_base.add((wy_w * os_w) as usize + r) = bo_v;
                    bo_v
                } else {
                    0.0f32
                };
                if os_w == 2560
                    && super::fused_st_hc_down::hc_pre_norm_fused_ok(args_w, nrows_w)
                    && *((args_w + (super::fused_st_hc_norm::PRE_COMBINE_ATTN as u64) * 8)
                        as *const u64)
                        == (out_base as u64)
                {
                    let res_base = *((args_w
                        + (super::fused_st_hc_down::HC_NORM_RES_SLOT as u64) * 8)
                        as *const u64) as *mut f32;
                    let res_stride = *((args_w
                        + (super::fused_st_hc_down::HC_NORM_RES_STRIDE_SLOT as u64) * 8)
                        as *const u64) as usize;
                    let inj_row = *((args_w
                        + (super::fused_st_hc_norm::PRE_COMBINE_INJ_ROW as u64) * 8)
                        as *const u64) as usize;
                    let inj_base = *((args_w
                        + (super::fused_st_hc_norm::PRE_COMBINE_INJECT as u64) * 8)
                        as *const u64) as *const f32;
                    let inj_p = inj_base.add((wy_w as usize) * inj_row);
                    let res_tok = res_base.add((wy_w as usize) * res_stride);
                    let (mut sq0, mut sq1, mut sq2, mut sq3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    if lane_w < n_rows_w {
                        let cw0 = super::fused_st_hc_norm::hc_combine_weight(*inj_p);
                        let cw1 = super::fused_st_hc_norm::hc_combine_weight(*inj_p.add(1));
                        let cw2 = super::fused_st_hc_norm::hc_combine_weight(*inj_p.add(2));
                        let cw3 = super::fused_st_hc_norm::hc_combine_weight(*inj_p.add(3));
                        let p0 = res_tok.add(r);
                        let p1 = res_tok.add(2560 + r);
                        let p2 = res_tok.add(5120 + r);
                        let p3 = res_tok.add(7680 + r);
                        let r0 = *p0;
                        let r1 = *p1;
                        let r2 = *p2;
                        let r3 = *p3;
                        let m0 = r0 + bo * cw0;
                        let m1 = r1 + bo * cw1;
                        let m2 = r2 + bo * cw2;
                        let m3 = r3 + bo * cw3;
                        *p0 = m0;
                        *p1 = m1;
                        *p2 = m2;
                        *p3 = m3;
                        sq0 = m0 * m0;
                        sq1 = m1 * m1;
                        sq2 = m2 * m2;
                        sq3 = m3 * m3;
                    }
                    let mut off = 8u32;
                    while off > 0 {
                        sq0 += warp::shuffle_xor_f32(sq0, off);
                        sq1 += warp::shuffle_xor_f32(sq1, off);
                        sq2 += warp::shuffle_xor_f32(sq2, off);
                        sq3 += warp::shuffle_xor_f32(sq3, off);
                        off >>= 1;
                    }
                    if lane_w < 4 {
                        let sumsq_base = ((part_base0 as u64)
                            + super::fused_st_hc_down::S7C_V_BASE_FALLBACK_OFF
                            + super::fused_st_hc_down::S7C_V_HC_SUMSQ_OFF
                            + 128) as *mut f32;
                        let sq_lane = if lane_w == 0 {
                            sq0
                        } else if lane_w == 1 {
                            sq1
                        } else if lane_w == 2 {
                            sq2
                        } else {
                            sq3
                        };
                        ptx_asm!(
                            "red.relaxed.gpu.global.add.f32 [%0], %1;",
                            in("l") sumsq_base.add((wy_w * 4 + lane_w) as usize),
                            in("f") sq_lane,
                            clobber("memory"),
                        );
                    }
                }
            } else if wy_w < ((nrows_w + 3) & !3) && lane_w < n_rows_w {
                *out_base.add((wy_w * os_w) as usize + r) = 0.0f32;
            }
        }
        return;
    } else {
    let w_base = if active_init {
        w.add((r_my_init as usize) * 6144 + (k_half_init as usize) + ((sl_init as usize) << 5))
    } else {
        core::ptr::null()
    };
    let s_base = if active_init {
        sc.add((r_my_init as usize) * 192 + ((h_half as usize) * 96) + (sl_init as usize))
    } else {
        core::ptr::null()
    };

    let mut lo0 = 0.0f32;
    let mut lo1 = 0.0f32;
    let mut lo2 = 0.0f32;
    let mut lo3 = 0.0f32;
    let mut lo4 = 0.0f32;
    let mut lo5 = 0.0f32;
    let mut lo6 = 0.0f32;
    let mut lo7 = 0.0f32;
    let mut hi0 = 0.0f32;
    let mut hi1 = 0.0f32;
    let mut hi2 = 0.0f32;
    let mut hi3 = 0.0f32;
    let mut hi4 = 0.0f32;
    let mut hi5 = 0.0f32;
    let mut hi6 = 0.0f32;
    let mut hi7 = 0.0f32;

    if w32_ok {
        // Pre-issue Depth=2 raw `w_ldg_v4_u64` (`28.7 KB/SM` = `3.0x` Little's Law floor) + scales
        // + Stage-7E zero-GPR `prefetch.global.L2` for stages 2 & 3 (`57.4 KB/SM` total in flight)
        // BEFORE polling `wait_ctr` (`16` peak weight GPRs -> `0/0/0 B` spill).
        let (mut w_even, mut s_even, mut w_odd, mut s_odd) = if active_init {
            let pre = (
                super::w_ldg_v4_u64(w_base as *const u32),
                nc_ldg_u8(s_base),
                super::w_ldg_v4_u64(w_base.add(512) as *const u32),
                nc_ldg_u8(s_base.add(16)),
            );
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add(1024));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add(1536));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_base.add(32));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_base.add(48));
            pre
        } else {
            ((0u64, 0u64, 0u64, 0u64), 0u8, (0u64, 0u64, 0u64, 0u64), 0u8)
        };

        if tid == 0 {
            while (s7_ld_relaxed_gpu_u32(wait_ctr_u as *const u32).wrapping_sub(wait_tgt) as i32)
                < 0
            {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

        macro_rules! acc_stage_u64 {
            ($x_buf_s:expr, $w_val:expr, $s_val:expr, $nr_v:expr, $act_v:expr,
             $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident, $a7:ident) => {{
                if $act_v {
                    let sl_loc = tid & 15;
                    let x_sl_loc = ($x_buf_s) + (sl_loc << 7);
                    let sx16_loc = (sl_loc & 7) << 4;
                    let nr = $nr_v;
                    let scl = ue8m0_to_f32($s_val);
                    let wv = $w_val;
                    let (d0, d1, d2, d3) = dot32_e4m3_sh_tok4_u64(x_sl_loc, sx16_loc, nr, wv);
                    $a0 = scl.mul_add(d0, $a0);
                    if nr > 1 {
                        $a1 = scl.mul_add(d1, $a1);
                    }
                    if nr > 2 {
                        $a2 = scl.mul_add(d2, $a2);
                    }
                    if nr > 3 {
                        $a3 = scl.mul_add(d3, $a3);
                    }
                    if nr > 4 {
                        // Zero-instruction opaque barrier blocks LLVM from CSE-hoisting 32
                        // unpacked f32 weights across tokens 0..4 and 4..8 (-28 GPRs).
                        let (mut w0_h, mut w1_h, mut w2_h, mut w3_h) = wv;
                        ptx_asm!(
                            "",
                            inout("+l") w0_h,
                            inout("+l") w1_h,
                            inout("+l") w2_h,
                            inout("+l") w3_h,
                        );
                        let (d4, d5, d6, d7) = dot32_e4m3_sh_tok4_u64(
                            x_sl_loc + 8192,
                            sx16_loc,
                            nr - 4,
                            (w0_h, w1_h, w2_h, w3_h),
                        );
                        $a4 = scl.mul_add(d4, $a4);
                        if nr > 5 {
                            $a5 = scl.mul_add(d5, $a5);
                        }
                        if nr > 6 {
                            $a6 = scl.mul_add(d6, $a6);
                        }
                        if nr > 7 {
                            $a7 = scl.mul_add(d7, $a7);
                        }
                    }
                }
            }};
        }

        // 3 pairs of (even -> Bank-0 `p_sh` -> lo, odd -> Bank-1 `x_ext_s` -> hi) stages (`6 x 512 = 3072`):
        // - Ping-pong SMEM between Bank-0 `[0..16384)` (even) and Bank-1 `[0..16384)` (odd,
        //   reloaded from `sh_meta_p + 80` at `+0` loop-carried GPRs), keeping `sh_meta` safely
        //   untouched in `p_sh + VER_SH_META_OFF_B`, eliminates all 5 inner WAR hazard
        //   `bar.sync 0, 256` barriers per half (`11 -> 6` bars/half = `-480` CTA barriers/round!).
        // - In-place reload of `w_even`/`w_odd` STRICTLY AFTER consumption caps weights at `16` GPRs.
        // - Opaque `pair` fence blocks 3x unrolling (`-200 KiB` I-cache + `0/0/0 B` spill).
        let mut pair = 0u32;
        while pair < 3 {
            let p_sh: u32;
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %1, %1, %%y; mad.lo.u32 %0, %1, %%y, %2; }",
                out("=r") p_sh,
                inout("+r") pair,
                in("r") x_sh_s,
                clobber("memory"),
            );
            let sh_meta_p = p_sh + VER_SH_META_OFF_B;
            let x_tile_e = ((ld_shared_u32(sh_meta_p + 24) as u64)
                | ((ld_shared_u32(sh_meta_p + 28) as u64) << 32)) as *const f32;
            let k_half_e = ld_shared_u32(sh_meta_p + 40) * 3072;
            let xs_e = ld_shared_u32(sh_meta_p + 44);
            let nr_e = ld_shared_u32(sh_meta_p + 52);
            stage_x_out_proj_verify8_512(x_tile_e, k_half_e + (pair << 10), xs_e, nr_e, p_sh, tid);
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let act_e = (tid >> 4) < ld_shared_u32(sh_meta_p + 36);
            let nr_ec = ld_shared_u32(sh_meta_p + 52);
            acc_stage_u64!(x_sh_s, w_even, s_even, nr_ec, act_e, lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7);
            if pair < 2 {
                let (nw, ns) = if act_e {
                    let r = (
                        super::w_ldg_v4_u64(
                            w_base.add(((pair + 1) << 10) as usize) as *const u32,
                        ),
                        nc_ldg_u8(s_base.add(((pair + 1) << 5) as usize)),
                    );
                    if pair == 0 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add(2048));
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") s_base.add(64));
                    }
                    r
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u8)
                };
                w_even = nw;
                s_even = ns;
            }
            // No WAR `bar.sync 0, 256` needed: odd stage writes Bank-1 `x_ext_s [0..16384)`,
            // strictly disjoint from Bank-0 `p_sh [0..16384)` and `sh_meta_p` (`p_sh + 16384`).

            let x_tile_o = ((ld_shared_u32(sh_meta_p + 24) as u64)
                | ((ld_shared_u32(sh_meta_p + 28) as u64) << 32)) as *const f32;
            let k_half_o = ld_shared_u32(sh_meta_p + 40) * 3072;
            let xs_o = ld_shared_u32(sh_meta_p + 44);
            let nr_o = ld_shared_u32(sh_meta_p + 52);
            let x_ext_o = ld_shared_u32(sh_meta_p + 80);
            stage_x_out_proj_verify8_512(
                x_tile_o,
                k_half_o + (pair << 10) + 512,
                xs_o,
                nr_o,
                x_ext_o,
                tid,
            );
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));

            let act_o = (tid >> 4) < ld_shared_u32(sh_meta_p + 36);
            let nr_oc = ld_shared_u32(sh_meta_p + 52);
            let x_ext_oc = ld_shared_u32(sh_meta_p + 80);
            acc_stage_u64!(x_ext_oc, w_odd, s_odd, nr_oc, act_o, hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7);
            if pair < 2 {
                let (nw, ns) = if act_o {
                    let r = (
                        super::w_ldg_v4_u64(
                            w_base.add((((pair + 1) << 10) + 512) as usize) as *const u32,
                        ),
                        nc_ldg_u8(s_base.add((((pair + 1) << 5) + 16) as usize)),
                    );
                    if pair == 0 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add(2560));
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") s_base.add(80));
                    }
                    r
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u8)
                };
                w_odd = nw;
                s_odd = ns;
            }
            // No WAR `bar.sync 0, 256` needed before next `pair`: odd `bar.sync 0, 256` above
            // already ordered all Bank-0 reads of this `pair`'s even stage before next `pair`
            // writes Bank-0, and next `pair`'s even `bar.sync 0, 256` orders Bank-1 reads.
            pair += 1;
        }
    } else {
        // 16 B-aligned weight fallback (`!w32_ok`): ping-pong SMEM staging between Bank-0 `s_sh`
        // (even `s`) and Bank-1 `x_ext_s` (odd `s`, reloaded from `sh_meta_l + 80` at `+0` GPRs),
        // keeping `sh_meta` safely untouched in `s_sh + VER_SH_META_OFF_B`. Cuts 5 inner WAR
        // `bar.sync 0, 256` hazard barriers per half (`11 -> 6` bars/half = `-480` bars/round!)
        // and pre-issues next-stage weight & scale `prefetch.global.L2` before `bar.sync 0, 256`.
        if active_init {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base);
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_base);
        }
        if tid == 0 {
            while (s7_ld_relaxed_gpu_u32(wait_ctr_u as *const u32).wrapping_sub(wait_tgt) as i32)
                < 0
            {}
        }
        ptx_asm!("bar.sync 0, 256; fence.acquire.gpu;", clobber("memory"));

        let mut s = 0u32;
        while s < 6 {
            let s_sh: u32;
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %1, %1, %%y; mad.lo.u32 %0, %1, %%y, %2; }",
                out("=r") s_sh,
                inout("+r") s,
                in("r") x_sh_s,
                clobber("memory"),
            );
            let sh_meta_l = s_sh + VER_SH_META_OFF_B;
            let x_tile_f = ((ld_shared_u32(sh_meta_l + 24) as u64)
                | ((ld_shared_u32(sh_meta_l + 28) as u64) << 32)) as *const f32;
            let k_half_f = ld_shared_u32(sh_meta_l + 40) * 3072;
            let xs_f = ld_shared_u32(sh_meta_l + 44);
            let nr_f = ld_shared_u32(sh_meta_l + 52);
            let stage_sh = if (s & 1) == 0 {
                s_sh
            } else {
                ld_shared_u32(sh_meta_l + 80)
            };
            stage_x_out_proj_verify8_512(x_tile_f, k_half_f + (s << 9), xs_f, nr_f, stage_sh, tid);
            if s < 5 && (tid >> 4) < ld_shared_u32(sh_meta_l + 36) {
                let wp_cur = w_base.add((s << 9) as usize);
                let sp_cur = s_base.add((s << 4) as usize);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_cur.add(512));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sp_cur.add(16));
            }
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
            if (tid >> 4) < ld_shared_u32(sh_meta_l + 36) {
                let sl_loc = tid & 15;
                let buf_sh = if (s & 1) == 0 {
                    s_sh
                } else {
                    ld_shared_u32(sh_meta_l + 80)
                };
                let x_sl_loc = buf_sh + (sl_loc << 7);
                let sx16_loc = (sl_loc & 7) << 4;
                let nr_fc = ld_shared_u32(sh_meta_l + 52);
                let wp = w_base.add((s << 9) as usize);
                let (a0, a1, a2, a3) = nc_ldg_v4_u32(wp as *const u32);
                let (a4, a5, a6, a7) = nc_ldg_v4_u32(wp.add(16) as *const u32);
                let wf = (a0, a1, a2, a3, a4, a5, a6, a7);
                let scl = ue8m0_to_f32(nc_ldg_u8(s_base.add((s << 4) as usize)));
                macro_rules! fb_stage {
                    ($a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident, $a7:ident) => {{
                        let (d0, d1, d2, d3) = dot32_e4m3_sh_tok4(x_sl_loc, sx16_loc, nr_fc, wf);
                        $a0 = scl.mul_add(d0, $a0);
                        if nr_fc > 1 {
                            $a1 = scl.mul_add(d1, $a1);
                        }
                        if nr_fc > 2 {
                            $a2 = scl.mul_add(d2, $a2);
                        }
                        if nr_fc > 3 {
                            $a3 = scl.mul_add(d3, $a3);
                        }
                        if nr_fc > 4 {
                            let (d4, d5, d6, d7) =
                                dot32_e4m3_sh_tok4(x_sl_loc + 8192, sx16_loc, nr_fc - 4, wf);
                            $a4 = scl.mul_add(d4, $a4);
                            if nr_fc > 5 {
                                $a5 = scl.mul_add(d5, $a5);
                            }
                            if nr_fc > 6 {
                                $a6 = scl.mul_add(d6, $a6);
                            }
                            if nr_fc > 7 {
                                $a7 = scl.mul_add(d7, $a7);
                            }
                        }
                    }};
                }
                if (s & 1) == 0 {
                    fb_stage!(lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7);
                } else {
                    fb_stage!(hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7);
                }
            }
            s += 1;
        }
    }

    // Half-warp fold (`lo + hi` == `xor 16`, then `xor 8, 4, 2, 1`) and write partials to
    // `d_dense_part[h_half * 20_480 + t * 2560 + r]` (`[0..163,840 B)`).
    // Data-dependent `%ctaid.y` (`== 0` on 1D grid) fence on `lo0` so `ptxas` CANNOT hoist
    // `sh_meta_ep + 36/40/52` above `while pair < 3` / `while s < 6`!
    let ep_sh_s: u32;
    ptx_asm!(
        "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; mad.lo.u32 %0, %2, %%y, %1; }",
        out("=r") ep_sh_s,
        in("r") x_sh_s,
        in("r") lo0.to_bits(),
        clobber("memory"),
    );
    let sh_meta_ep = ep_sh_s + VER_SH_META_OFF_B;
    let dt_ep =
        (ld_shared_u32(sh_meta_ep + 8) as u64) | ((ld_shared_u32(sh_meta_ep + 12) as u64) << 32);
    let r_s_ep = ld_shared_u32(sh_meta_ep + 32);
    let n_rows_ep = ld_shared_u32(sh_meta_ep + 36);
    let h_half_ep = ld_shared_u32(sh_meta_ep + 40);
    let nrows_ep = ld_shared_u32(sh_meta_ep + 52);
    let hw_ep = tid >> 4;
    let sl_ep = tid & 15;
    let active_ep = hw_ep < n_rows_ep;
    let r_my_ep = r_s_ep + hw_ep;
    let part_base0 = *((dt_ep + (MG_D_DENSE_PART as u64) * 8) as *const u64) as *mut f32;
    let p_half0 = part_base0.add((h_half_ep * VER_HALF_STRIDE + r_my_ep) as usize);
    macro_rules! store_half_tok {
        ($t:expr, $lo:ident, $hi:ident) => {{
            let v = half_warp_reduce_sum_f32($lo + $hi);
            if active_ep && sl_ep == 0 && ($t as u32) < nrows_ep {
                ptx_asm!(
                    "st.global.f32 [%0], %1;",
                    in("l") p_half0.add(($t as usize) * (DEC_N_ROWS as usize)),
                    in("f") v,
                    clobber("memory"),
                );
            }
        }};
    }
    store_half_tok!(0, lo0, hi0);
    store_half_tok!(1, lo1, hi1);
    store_half_tok!(2, lo2, hi2);
    store_half_tok!(3, lo3, hi3);
    store_half_tok!(4, lo4, hi4);
    store_half_tok!(5, lo5, hi5);
    store_half_tok!(6, lo6, hi6);
    store_half_tok!(7, lo7, hi7);
    }

    // Opaque lifetime fence + closing barrier before self-closing epilogue (kills all
    // accumulators & weight ptrs; all metadata loads stay strictly inside `tid_u < 32`).
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let x_sh_u: u32;
    let tid_u: u32;
    ptx_asm!(
        "{ .reg .u32 %%y, %%tx, %%ty; mov.u32 %%y, %%ctaid.y; add.u32 %0, %2, %%y; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") x_sh_u,
        out("=r") tid_u,
        in("r") x_sh_s,
        clobber("memory"),
    );

    // Stage-7E: `n_rows_u <= 14 < 32` fits 100% inside Warp 0 -> broadcast `old & 1` via
    // `warp::shuffle`, eliminating the 2nd epilogue `bar.sync 0, 256` (`-48` CTA bars/pass!),
    // removing integer division `tid_u / n_rows_u`, and keeping every token row 100% coalesced!
    if tid_u < 32 {
        let sh_meta_u = x_sh_u + VER_SH_META_OFF_B;
        let fin0 = if tid_u == 0 {
            let op_u = (ld_shared_u32(sh_meta_u + 16) as u64)
                | ((ld_shared_u32(sh_meta_u + 20) as u64) << 32);
            let old: u32;
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") op_u as *mut u32,
                clobber("memory"),
            );
            old & 1
        } else {
            0u32
        };
        if warp::shuffle(fin0, 0) != 0 {
            ptx_asm!("fence.acquire.gpu;", clobber("memory"));
            let args_u = (ld_shared_u32(sh_meta_u + 0) as u64)
                | ((ld_shared_u32(sh_meta_u + 4) as u64) << 32);
            let dt_u = (ld_shared_u32(sh_meta_u + 8) as u64)
                | ((ld_shared_u32(sh_meta_u + 12) as u64) << 32);
            let r_s_u = ld_shared_u32(sh_meta_u + 32);
            let n_rows_u = ld_shared_u32(sh_meta_u + 36);
            let os_u = ld_shared_u32(sh_meta_u + 48);
            let nrows_u = ld_shared_u32(sh_meta_u + 52);
            let out_base = *((args_u + (P_O as u64) * 8) as *const u64) as *mut f32;
            let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut s4, mut s5, mut s6, mut s7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            if tid_u < n_rows_u {
                let r = (r_s_u + tid_u) as usize;
                let part_base =
                    *((dt_u + (MG_D_DENSE_PART as u64) * 8) as *const u64) as *const f32;
                // Stage-7F: batch 4 tokens' `.cg` global loads back-to-back before storing
                // (`8` serial L2 RTTs -> `2` batched L2 RTTs across all 48 layers/round, `0` extra
                // CTA bars, `0`-ULP identical `v0 + v1` + finite clamp + pad `0.0`).
                macro_rules! ep_batch4 {
                    ($t0:expr, $o0:ident, $o1:ident, $o2:ident, $o3:ident) => {{
                        macro_rules! ld_pair {
                            ($dt:expr) => {{
                                if (($t0 + $dt) as u32) < nrows_u {
                                    let p_off = ((($t0 + $dt) as u32) * DEC_N_ROWS) as usize + r;
                                    let v0: f32;
                                    let v1: f32;
                                    ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") v0, in("l") part_base.add(p_off));
                                    ptx_asm!("ld.global.cg.f32 %0, [%1];", out("=f") v1, in("l") part_base.add(VER_HALF_STRIDE as usize + p_off));
                                    (v0, v1)
                                } else {
                                    (0.0f32, 0.0f32)
                                }
                            }};
                        }
                        let (a0, b0) = ld_pair!(0);
                        let (a1, b1) = ld_pair!(1);
                        let (a2, b2) = ld_pair!(2);
                        let (a3, b3) = ld_pair!(3);
                        if ($t0 as u32) < nrows_u {
                            let tot = a0 + b0;
                            $o0 = if tot.is_finite() { tot } else { 0.0f32 };
                        }
                        if (($t0 + 1) as u32) < nrows_u {
                            let tot = a1 + b1;
                            $o1 = if tot.is_finite() { tot } else { 0.0f32 };
                        }
                        if (($t0 + 2) as u32) < nrows_u {
                            let tot = a2 + b2;
                            $o2 = if tot.is_finite() { tot } else { 0.0f32 };
                        }
                        if (($t0 + 3) as u32) < nrows_u {
                            let tot = a3 + b3;
                            $o3 = if tot.is_finite() { tot } else { 0.0f32 };
                        }
                        *out_base.add((($t0 as u32) * os_u) as usize + r) = $o0;
                        *out_base.add(((($t0 + 1) as u32) * os_u) as usize + r) = $o1;
                        *out_base.add(((($t0 + 2) as u32) * os_u) as usize + r) = $o2;
                        *out_base.add(((($t0 + 3) as u32) * os_u) as usize + r) = $o3;
                    }};
                }
                ep_batch4!(0, s0, s1, s2, s3);
                if nrows_u > 4 {
                    ep_batch4!(4, s4, s5, s6, s7);
                }
            }
            out_proj_verify8_hc_combine_sumsq(
                args_u,
                dt_u,
                out_base as u64,
                os_u,
                nrows_u,
                n_rows_u,
                r_s_u,
                tid_u,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
            );
        }
    }
    ptx_asm!("", clobber("memory"));
}

/// Public Stage-7C Phase-3 Verify entrypoint (`M <= 8`) shared by
/// `fused_st_gdn_multi::run_s7c_f3_gdn_verify` and `fused_st_qsa_q::run_s7c_f4_qsa_verify`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_s7c_half_verify8(
    cx: &Ctx,
    l: u32,
    lx: u32,
    h_half: u32,
    wait_ctr: *const u32,
    wait_tgt: u32,
    op_pair_ctr: *mut u32,
) {
    if cx.is_barrier_walk() || cx.args == 0 || cx.dt == 0 {
        return;
    }
    out_proj_mxfp8_half_verify8_inner(
        lx,
        h_half,
        cx.tid as u32,
        cx.sh_f32(0),
        cx.sh_ext_f32(0),
        cx.args,
        cx.dt,
        cx.aux,
        l,
        wait_ctr,
        wait_tgt,
        op_pair_ctr,
    );
}

/// Stage-7C/7D whole-row `16 KB` XOR-swizzled SMEM `x` + zero-spill `dot32_e4m3_sh_tok4_u64` MXFP8
/// `out_proj` verify (`M <= 8`, `376` CTAs, `0` `d_dense_part`, `0` global atomics, `0/0/0 B` spill):
/// - Each CTA owns `6..=7` whole rows (`r_s..r_e`), assigned `1` warp/row (`wy < n_rows`,
///   100% warp-uniform) with the two half-warps splitting tokens `t = 0..4` vs `t = 4..8`.
/// - Single `while pass < 2` loop (`k = 0..3072` -> `sh_h0[4096..4160)`, `k = 3072..6144` -> direct
///   `h0 + h1` writeback) with `while s < 6` pre-issuing each stage's `w_ldg_v4_u64` (`8` weight GPRs)
///   across `16 KB` `stage_x_out_proj_verify8_512` + `bar.sync 0, 256` and `dot32_e4m3_sh_tok4_u64`
///   (`4` unpacked `f32`s peak instead of `32` CSE'd floats) -> strict **`0`-ULP** parity with `M = 1`
///   Decode, `16,640 B` SMEM (`4,160` words `<= 6,144`), peak `~54` GPRs (`0/0/0 B` spill).
#[inline(always)]
unsafe fn out_proj_mxfp8_streamk_verify8_inner(
    bx_cta: usize,
    tid: usize,
    sh_red: *mut f32,
    args: u64,
    _dt: u64,
    w: *const u8,
    sc: *const u8,
    x_tile: *const f32,
    out_slot: usize,
    out_ptr: *mut f32,
    xs: usize,
    os: usize,
    nrows: usize,
    pad_rows: usize,
    _part: *mut f32,
    _ctr: *mut u32,
) {
    const _: () = assert!(
        4096 + 64 <= super::fused::ARENA_W_OUT_PROJ.1
            && 4096 + 64 <= super::fused::ARENA_WIRED_MAX
            && DEC_N_ROWS == 2560
            && DEC_BLKS_PER_ROW == 6
            && DEC_HALF_BLKS == 3
            && DEC_BLKS_PER_ROW == 2 * DEC_HALF_BLKS
            && DEC_BLKS_TOTAL == 15_360
            && DEC_N_ROWS / FUSED_CTAS as u32 == 6
            && DEC_N_ROWS.div_ceil(FUSED_CTAS as u32) == 7,
        "out_proj verify8 16 KB SMEM x + sh_h0[64] geometry must match M=1 decode"
    );

    let sh_s_in = shared::cvta_generic_to_shared_u32(sh_red as *const u8);
    let (bx_cta, tid, x_sh_s, w, sc, x_tile, args, out_ptr) = if out_slot != usize::MAX {
        let mut bx_u = bx_cta as u32;
        let mut tid_u = tid as u32;
        let mut sh_u = sh_s_in;
        let mut w_u = w as u64;
        let mut sc_u = sc as u64;
        let mut x_u = x_tile as u64;
        let mut args_u = args;
        ptx_asm!(
            "",
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") sh_u,
            inout("+l") w_u,
            inout("+l") sc_u,
            inout("+l") x_u,
            inout("+l") args_u,
            clobber("memory"),
        );
        (
            bx_u,
            tid_u,
            sh_u,
            w_u as *const u8,
            sc_u as *const u8,
            x_u as *const f32,
            args_u,
            core::ptr::null_mut(),
        )
    } else {
        let mut bx_u = bx_cta as u32;
        let mut tid_u = tid as u32;
        let mut sh_u = sh_s_in;
        let mut w_u = w as u64;
        let mut sc_u = sc as u64;
        let mut x_u = x_tile as u64;
        let mut out_u = out_ptr as u64;
        ptx_asm!(
            "",
            inout("+r") bx_u,
            inout("+r") tid_u,
            inout("+r") sh_u,
            inout("+l") w_u,
            inout("+l") sc_u,
            inout("+l") x_u,
            inout("+l") out_u,
            clobber("memory"),
        );
        (
            bx_u,
            tid_u,
            sh_u,
            w_u as *const u8,
            sc_u as *const u8,
            x_u as *const f32,
            0u64,
            out_u as *mut f32,
        )
    };

    let wy = tid >> 5; // 0..7 (1 warp per CTA row, 100% warp-uniform)
    let hw = tid >> 4; // 0..15
    let t_half = hw & 1; // 0 -> tokens 0..4, 1 -> tokens 4..8
    let sl = tid & 15; // 0..15
    let r_s = (bx_cta * DEC_N_ROWS) / FUSED_CTAS as u32;
    let r_e = ((bx_cta + 1) * DEC_N_ROWS) / FUSED_CTAS as u32;
    let n_rows = r_e - r_s; // 6 or 7
    let active_row = wy < n_rows;
    let r_my = r_s + wy;
    let t_base = t_half << 2;

    let xs_u = xs as u32;
    let os_u = os as u32;
    let nrows_u = nrows as u32;
    let pad_rows_u = pad_rows as u32;
    let w32_ok = ((w as usize) & 31) == 0;
    let active_comp = active_row && t_base < nrows_u;
    let rem_toks = if active_comp { nrows_u - t_base } else { 0u32 };

    let w_base = if active_row {
        w.add((r_my as usize) * 6144 + ((sl as usize) << 5))
    } else {
        core::ptr::null()
    };
    let s_base = if active_row {
        sc.add((r_my as usize) * 192 + (sl as usize))
    } else {
        core::ptr::null()
    };
    let x_sl_s = x_sh_s + (t_base << 11) + (sl << 7);
    let sx16 = (sl & 7) << 4;
    let sh_h0_s = x_sh_s + 16384; // SMEM words [4096..4160): 16 half-warps x 4 f32, disjoint from x_sh

    let mut pass = 0u32;
    while pass < 2 {
        let k_half = if pass == 0 { 0u32 } else { 3072u32 };
        let s_half = if pass == 0 { 0usize } else { 96usize };

        let mut lo0 = 0.0f32;
        let mut lo1 = 0.0f32;
        let mut lo2 = 0.0f32;
        let mut lo3 = 0.0f32;
        let mut hi0 = 0.0f32;
        let mut hi1 = 0.0f32;
        let mut hi2 = 0.0f32;
        let mut hi3 = 0.0f32;

        if w32_ok {
            let mut s = 0u32;
            while s < 6 {
                let k_stage = k_half + (s << 9);
                // Pre-issue THIS stage's `w_ldg_v4_u64` (8 weight GPRs, 0 Depth=3+1 pileup)
                // + Stage-7E zero-GPR `prefetch.global.L2` for `s+1`/`s+2` (boosting `batch_decode`
                // `M = 2..8` flight depth from `7-14` -> `21-42 KB/SM` at `+0` GPRs, `0 B` spill!)
                // BEFORE `16 KB` `stage_x_out_proj_verify8_512` + `bar.sync 0, 256`.
                let (w_cur, s_cur) = if active_comp {
                    let r = (
                        super::w_ldg_v4_u64(w_base.add(k_stage as usize) as *const u32),
                        nc_ldg_u8(s_base.add(s_half + ((s << 4) as usize))),
                    );
                    if s < 5 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add((k_stage + 512) as usize));
                        if s < 4 {
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add((k_stage + 1024) as usize));
                        }
                    } else if pass == 0 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_base.add(3072usize));
                    }
                    r
                } else {
                    ((0u64, 0u64, 0u64, 0u64), 0u8)
                };
                stage_x_out_proj_verify8_512(x_tile, k_stage, xs_u, nrows_u, x_sh_s, tid);
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if active_comp {
                    let scl = ue8m0_to_f32(s_cur);
                    let (d0, d1, d2, d3) =
                        dot32_e4m3_sh_tok4_u64(x_sl_s, sx16, rem_toks, w_cur);
                    if (s & 1) == 0 {
                        lo0 = scl.mul_add(d0, lo0);
                        if rem_toks > 1 {
                            lo1 = scl.mul_add(d1, lo1);
                        }
                        if rem_toks > 2 {
                            lo2 = scl.mul_add(d2, lo2);
                        }
                        if rem_toks > 3 {
                            lo3 = scl.mul_add(d3, lo3);
                        }
                    } else {
                        hi0 = scl.mul_add(d0, hi0);
                        if rem_toks > 1 {
                            hi1 = scl.mul_add(d1, hi1);
                        }
                        if rem_toks > 2 {
                            hi2 = scl.mul_add(d2, hi2);
                        }
                        if rem_toks > 3 {
                            hi3 = scl.mul_add(d3, hi3);
                        }
                    }
                }
                if s < 5 {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
                s += 1;
            }
        } else {
            let mut s = 0u32;
            while s < 6 {
                let k_stage = k_half + (s << 9);
                stage_x_out_proj_verify8_512(x_tile, k_stage, xs_u, nrows_u, x_sh_s, tid);
                ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                if active_comp {
                    let wp = w_base.add(k_stage as usize);
                    let (a0, a1, a2, a3) = nc_ldg_v4_u32(wp as *const u32);
                    let (a4, a5, a6, a7) = nc_ldg_v4_u32(wp.add(16) as *const u32);
                    let wf = (a0, a1, a2, a3, a4, a5, a6, a7);
                    let scl = ue8m0_to_f32(nc_ldg_u8(s_base.add(s_half + ((s << 4) as usize))));
                    let (d0, d1, d2, d3) = dot32_e4m3_sh_tok4(x_sl_s, sx16, rem_toks, wf);
                    if (s & 1) == 0 {
                        lo0 = scl.mul_add(d0, lo0);
                        if rem_toks > 1 {
                            lo1 = scl.mul_add(d1, lo1);
                        }
                        if rem_toks > 2 {
                            lo2 = scl.mul_add(d2, lo2);
                        }
                        if rem_toks > 3 {
                            lo3 = scl.mul_add(d3, lo3);
                        }
                    } else {
                        hi0 = scl.mul_add(d0, hi0);
                        if rem_toks > 1 {
                            hi1 = scl.mul_add(d1, hi1);
                        }
                        if rem_toks > 2 {
                            hi2 = scl.mul_add(d2, hi2);
                        }
                        if rem_toks > 3 {
                            hi3 = scl.mul_add(d3, hi3);
                        }
                    }
                }
                if s < 5 {
                    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
                }
                s += 1;
            }
        }

        // Unconditional 16-lane butterfly across all 256 threads (0 `WARPSYNC.COLLECTIVE`).
        let v0 = half_warp_reduce_sum_f32(lo0 + hi0);
        let v1 = half_warp_reduce_sum_f32(lo1 + hi1);
        let v2 = half_warp_reduce_sum_f32(lo2 + hi2);
        let v3 = half_warp_reduce_sum_f32(lo3 + hi3);
        let h0_base = sh_h0_s + (hw << 4);
        if pass == 0 {
            if sl == 0 {
                st_shared_f32(h0_base, v0);
                st_shared_f32(h0_base + 4, v1);
                st_shared_f32(h0_base + 8, v2);
                st_shared_f32(h0_base + 12, v3);
            }
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        } else if active_row && sl == 0 {
            let out_base = if out_slot != usize::MAX {
                *((args + (out_slot as u64) * 8) as *const u64) as *mut f32
            } else {
                out_ptr
            };
            let write_rows = if pad_rows_u > nrows_u {
                pad_rows_u
            } else {
                nrows_u
            };
            let r_out = r_my as usize;
            macro_rules! write_tok {
                ($dt:expr, $off_b:expr, $v1:ident) => {{
                    let tok = t_base + ($dt as u32);
                    if tok < write_rows {
                        let o_row = out_base.add((tok * os_u) as usize);
                        *o_row.add(r_out) = if tok < nrows_u {
                            let tot = ld_shared_f32(h0_base + $off_b) + $v1;
                            if tot.is_finite() { tot } else { 0.0f32 }
                        } else {
                            0.0f32
                        };
                    }
                }};
            }
            write_tok!(0, 0, v0);
            write_tok!(1, 4, v1);
            write_tok!(2, 8, v2);
            write_tok!(3, 12, v3);
            if t_half == 0 && write_rows > 8 {
                let mut tok = 8u32;
                while tok < write_rows {
                    *out_base.add((tok * os_u) as usize + r_out) = 0.0f32;
                    tok += 1;
                }
            }
        }
        pass += 1;
    }
}

#[inline(always)]
unsafe fn out_proj_dec_classify(args: u64, dt: u64, wt: u64, l: u32) -> u32 {
    let mut args_u = args;
    let mut dt_u = dt;
    let mut wt_u = wt;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let w_p = *((args_u + (A_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args_u + (A_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args_u + (A_X as u64) * 8) as *const u64) as *const u64;
    let out = *((args_u + (A_O as u64) * 8) as *const u64) as *const f32;
    let n = *((args_u + (A_N as u64) * 8) as *const u64) as i32;
    let kk = *((args_u + (A_K as u64) * 8) as *const u64) as i32;
    if w_p.is_null() || s_p.is_null() || x_p.is_null() || out.is_null() || n <= 0 || kk <= 0 {
        ptx_asm!("trap;");
    }
    let w = *w_p.add(l_u as usize) as *const u8;
    let sc = *s_p.add(l_u as usize) as *const u8;
    let x = *x_p.add(l_u as usize) as *const f32;
    if w.is_null() || sc.is_null() || x.is_null() {
        ptx_asm!("trap;");
    }
    let wt_mxfp8 =
        *((wt_u + ((l_u as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let mxfp8 = wt_mxfp8
        || ((sc as usize) > (w as usize)
            && (sc as usize) - (w as usize) == (n as usize) * (kk as usize));
    if mxfp8 && (kk & 31) != 0 {
        ptx_asm!("trap;");
    }
    if mxfp8 {
        let has_dense = dt_u != 0 && *((dt_u + (MG_D_DENSE_PART * 8) as u64) as *const u64) != 0;
        let aligned_16 = (((w as usize) | (sc as usize)) & 15) == 0;
        if n == 2560 && kk == 6144 && has_dense && aligned_16 {
            1
        } else {
            2
        }
    } else {
        0
    }
}

#[inline(always)]
unsafe fn out_proj_dec_streamk_arm(args: u64, bx: u32, tid: u32, sh0: *mut f32, l: u32) {
    let mut args_u = args;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut sh0_u = sh0 as u64;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") sh0_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let w_p = *((args_u + (A_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args_u + (A_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args_u + (A_X as u64) * 8) as *const u64) as *const u64;
    let w = *w_p.add(l_u as usize) as *const u8;
    let sc = *s_p.add(l_u as usize) as *const u8;
    let x = *x_p.add(l_u as usize) as *const f32;
    out_proj_mxfp8_streamk_dec_cta_inner(
        bx_u as usize,
        tid_u as usize,
        sh0_u as *mut f32,
        args_u,
        w,
        sc,
        x,
        A_O,
    );
}


#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // W9-F1 CONDITION-3 STATIC GATES (compile-neutral).
    const _: () = assert!(
        BLOCK == 128 && BLOCK <= super::fused::FUSED_THREADS,
        "out_proj: BLOCK 128 must stay within the fused CTA thread budget, or          the `tid >= BLOCK` half-exit strands a body the host still pays for"
    );
    const _: () = assert!(
        super::fused::S_OUT_PROJ == 15 && BASE == 960 && A_K == BASE + 5,
        "out_proj: slots 960..=965 are the window fused_args_attn.rs fills and          fused_args_qsa.rs pins at 965; moving the id moves the fill"
    );
    if cx.is_barrier_walk() {
        return;
    }
    let arm = out_proj_dec_classify(cx.args, cx.dt, cx.wt, l);
    if arm == 1 {
        out_proj_dec_streamk_arm(cx.args, cx.bx as u32, cx.tid as u32, cx.sh_f32(0), l);
    } else {
        super::refuse_trap();
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// PF14 — THE w-PREFILL TWIN (`run_pre`, BRIEF-P1 §2.6), SID `P_OUT_PROJ` = 53
// ═════════════════════════════════════════════════════════════════════════════
// ONE stage serves BOTH lane kinds at ONE prefill SID, exactly as `run` serves
// both at one base SID: the arm is picked by the layer-kind predicate
// `qsa = (l+1)%4 == 0` (`fused.rs`'s `is_qsa`, `out_proj_bank`'s `l % 4 == 3`),
// never by a flag. What the w-row port adds is a ROW BAND of `PRE_BAND` token
// rows folded inside the K loop of the same arm, so one weight fetch feeds 4
// rows at zero reuse distance and the band loop, not the K loop, carries the
// width. The per-row arithmetic — LUT decode, `scl.mul_add`, the 8-term `d`
// fold, the `base += 128` stride, the `warp::reduce_sum_f32`, and both arms'
// distinct finishing trees (`((SG0+SG1)+SG2)+SG3` on ARM A vs the single warp
// total on ARM A') — is COPIED VERBATIM from the two bodies above, which are
// left untouched as the m=1 parity reference. So a band row is bit-identical
// to its m=1 twin by construction, which is what BRIEF §2.7 item 7 asks a
// stage row to state: THIS port is pinned by the m=1 oracle it replays
// (`oracle_gdn_prefill` / the `gemv_nvfp4*` host-vs-device pins named in
// `main.rs`), NOT by the E4M3 MMA leg, and it therefore does NOT take the
// requantising path P0-C8 RISK 3 says breaks parity.
//
// THE FLAG QUESTION (`fused_st_embed.rs:61-63` points here) — ANSWERED, BOTH
// ARMS EXPLICIT. The embed stage's citation is about the FLAGS block at
// :52-67: the host GEMV dispatcher selects the *kernel* by a flag, which
// `f_mega_embed` never does. Two flags do select a kernel upstream of this
// stage:
//   (F1) `AKS_PDL_PREFETCH` (with `AKS_PDL_CTAS` unset). =1 makes
//        `model.weight_stream` Some, and then `gemv_mx_auto` -> `gemv_nv_auto`
//        -> `gemv_nv_auto_ks` dispatches the PERSISTENT twins
//        `weight_stream.rs:658 gemv_nvfp4_row4_persistent` (ARM A) and
//        `weight_stream.rs:923 gemv_nvfp4_warp_persistent` (ARM A'), whose LUT
//        re-seeds entry 8 as `e2m1_val(8)` = -0.0 (main.rs:164) where the
//        bodies above store +0.0 — so the two arms disagree in the sign of
//        zero on a degenerate all-zero row, i.e. this is a NUMERICS fork, not
//        a speed knob.
//   (F2) `model.trunk_nvfp4`. false routes `gemv_mx_direct` -> `gemv_mxfp8`,
//        which is a different weight format and not this stage at all.
// THE ARM THE w-PORT TAKES: (F1)=0 and (F2)=true — the non-persistent nvfp4
// pair, the same pair `run` replays, because that is the shipped env
// (BRIEF §4: `AKS_PDL_PREFETCH=0`) and because the host already REFUSES A
// FUSED BOOT WITH THE OTHER ARM: `native_engine.rs:14831-14836`
// `assert!(model.weight_stream.is_none(), "AKS_FUSED=1 refuses to start:
// AKS_PDL_PREFETCH is on ... Boot with AKS_PDL_PREFETCH=0 (AKS_PDL_CTAS
// unset)")`. That gate sits in PF23-SWEEP's range (:14830-:14910) and needs
// nothing from this row — it is the loud refusal R7 asks for, already landed,
// so no NEEDS-OWNER rides on it and (per R1, "delete a refusal whose predicate
// is gone") it must NOT be softened to let prefill through the persistent
// twins.
// THE OTHER ARM IS NEVER A SILENT FALLBACK: the device cannot read the env, so
// the mode is handed to it as window word `P_MODE` (+9). `run_pre` accepts
// exactly `P_MODE_NVFP4_NONPERSIST` (1) and traps on anything else — 0
// (unfilled window: the same zero-blob hazard condition 3 refused in `run`),
// 2 (persistent weight-stream twins, NOT ported here), 3 (MXFP8 trunk, NOT
// this stage) — and on a shape off the ported lattice. A trap, gated by
// `!cx.is_barrier_walk()` exactly like `run`'s condition-3 refusals, so the
// build's body-free boundary walk still passes.
use cuda_device::ptx_asm;

/// Rows the prefill program always runs, masked (§2.3). PF01 publishes this in
/// `fused.rs`; cited, not redefined here — §5 forbids this row adding a const
/// there. `## NEEDS-PF01` in the report carries the request.
const PRE_W: usize = super::fused::PRE_W as usize;
const PRE_W_LEGACY: usize = 16;
const PRE_W_MAX: usize = 2048;
const VERIFY_W: usize = super::fused::VERIFY_W as usize;
/// Token rows folded into one weight fetch. 4 keeps the band at 4 live
/// accumulators + the 8 transient activation words, i.e. far below the
/// `FUSED_REG_CAP = 128`/thread the 2-CTA/SM occupancy pins, and it is the
/// largest band that still fits `SG` without a second shared claim (below).
const PRE_BAND: usize = 4;
/// `LUT[0..16] + SG[0..4]` — the SAME 20 words `run` claims, so the prefill
/// band needs no new shared and no arena claim (0 new bytes, §2.5).
const PRE_SG: usize = 16;
/// Virtual CTA rows per band pass = `PRE_W_LEGACY / PRE_BAND`.
const PRE_BANDS: usize = PRE_W_LEGACY / PRE_BAND;

/// Window base of the prefill band SID (id 53 x `ARG_STRIDE` = 3392).
const P_BASE: usize = super::fused::P_OUT_PROJ as usize * super::fused::ARG_STRIDE;
/// +0/+1/+2/+3/+4/+5 are the SAME six slots, in the SAME order, as the m=1
/// window `A_W..A_K`, so the host banks (`fused_args_attn.rs::out_proj_bank`
/// and the `qsa_o`/`gdn_out` pointer tables) carry over unchanged; only the
/// +6..+9 quartet is new, and +2/+3 change MEANING from "one token's vector"
/// to "the chunk's row-major tile".
const P_W: usize = P_BASE + 0; // u64[48] per-layer weight-code table
const P_S: usize = P_BASE + 1; // u64[48] per-layer scale table
const P_X: usize = P_BASE + 2; // f32 tile base, [n_rows][P_XSTRIDE]
const P_O: usize = P_BASE + 3; // f32 tile base, [n_rows][P_OSTRIDE]
const P_N: usize = P_BASE + 4; // 2560 output rows (n)
const P_K: usize = P_BASE + 5; // 6144 reduction width (k)
const P_ROWS: usize = P_BASE + 6; // real rows in this chunk, 1..=PRE_W_MAX
const P_XSTRIDE: usize = P_BASE + 7; // f32 elems per x row; 0 => derive P_K
const P_OSTRIDE: usize = P_BASE + 8; // f32 elems per o row; 0 => derive P_N
const P_MODE: usize = P_BASE + 9; // kernel-family selector, see P_MODE_*
/// Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2): per-layer `u64[48]` banks pointing to
/// pre-quantized E4M3 activations (`b.qsa_e4m3`/`b.gdn_out_e4m3`) and UE8M0 scales
/// (`b.qsa_sc`/`b.gdn_out_sc`); `0` falls back cleanly to on-the-fly FP32 `P_X`.
const P_X_E4M3_BANK: usize = P_BASE + 10;
const P_X_SC_BANK: usize = P_BASE + 11;
/// The two supported families: non-persistent nvfp4 (1) and MXFP8 (3).
const P_MODE_NVFP4_NONPERSIST: u64 = 1;
const P_MODE_MXFP8: u64 = 3;

const _: () = assert!(
    super::fused::P_OUT_PROJ == 53 && P_BASE == 3392 && P_MODE == 3401 && P_X_SC_BANK == 3403,
    "PF14: P_OUT_PROJ is SID 53 of BRIEF-P1 §2.4 (window 3392..3456); the twelve \
     words this port reads must stay inside the one 64-word prefill window"
);
const _: () = assert!(
    P_X_SC_BANK < P_BASE + super::fused::ARG_STRIDE && P_BASE % super::fused::ARG_STRIDE == 0,
    "PF14: the prefill out-proj window may not spill into SID 54 (P_HC_NORM)"
);
const _: () = assert!(
    (PRE_W == 16 || PRE_W == 2048)
        && PRE_W_LEGACY == 16
        && PRE_W_MAX == 2048
        && PRE_BAND == 4
        && PRE_BANDS == 4
        && PRE_W_LEGACY % PRE_BAND == 0,
    "PF14: the masked-tail law (§2.3) needs PRE_W_LEGACY=16 to be a whole number of bands, \
     and PRE_W to match either legacy 16 or wide-W 2048"
);
const _: () = assert!(
    PRE_SG == 16 && PRE_SG + 4 <= SH_F32 && SH_F32 <= super::fused::ARENA_WIRED_MAX && BLOCK == 128,
    "PF14: ARM A's cross-warp tree reads SG[0..4] at sh_f32 offsets 16..20 and      MXFP8 prefill fits inside ARENA_WIRED_MAX"
);
const _: () = assert!(
    VERIFY_W == 8
        && MX_THREADS == 256
        && super::fused::FUSED_CTAS == 376
        && DEC_SPLIT_WARP < 376 * 8
        && PRE_SPLIT_CTA < 376
        && 2560 * 4 <= DENSE_PART_CTR_OFF
        && 160 * 4 * 16 * 16 <= DENSE_PART_CTR_OFF
        && DENSE_PART_CTR_OFF + 2560 * 16 <= (2 << 20),
    "out_proj Stream-K: partition and d_dense_part bounds must hold"
);





#[inline(always)]
unsafe fn out_proj_pre_mxfp8_streamk_inner(
    bx: usize,
    tid: usize,
    sh0: *mut f32,
    args: u64,
    dt: u64,
    w: *const u8,
    sc: *const u8,
    x_tile: *const f32,
    out_slot: usize,
    out_ptr: *mut f32,
    nrows: usize,
    pad_rows: usize,
    xs: usize,
    os: usize,
    part: *mut f32,
    ctr: *mut u32,
) {
    let (bx, tid, w, sc, x_tile, args, dt, out_ptr, part_in, ctr_in, sh0) =
        if out_slot != usize::MAX {
            let mut bx_u = bx as u32;
            let mut tid_u = tid as u32;
            let mut w_u = w as u64;
            let mut sc_u = sc as u64;
            let mut x_u = x_tile as u64;
            let mut args_u = args;
            let mut dt_u = dt;
            let mut sh_u = sh0 as u64;
            ptx_asm!(
                "",
                inout("+r") bx_u,
                inout("+r") tid_u,
                inout("+l") w_u,
                inout("+l") sc_u,
                inout("+l") x_u,
                inout("+l") args_u,
                inout("+l") dt_u,
                inout("+l") sh_u,
                clobber("memory"),
            );
            (
                bx_u,
                tid_u,
                w_u as *const u8,
                sc_u as *const u8,
                x_u as *const f32,
                args_u,
                dt_u,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                sh_u as *mut f32,
            )
        } else {
            let mut bx_u = bx as u32;
            let mut tid_u = tid as u32;
            let mut w_u = w as u64;
            let mut sc_u = sc as u64;
            let mut x_u = x_tile as u64;
            let mut out_u = out_ptr as u64;
            let mut part_u = part as u64;
            let mut ctr_u = ctr as u64;
            let mut sh_u = sh0 as u64;
            ptx_asm!(
                "",
                inout("+r") bx_u,
                inout("+r") tid_u,
                inout("+l") w_u,
                inout("+l") sc_u,
                inout("+l") x_u,
                inout("+l") out_u,
                inout("+l") part_u,
                inout("+l") ctr_u,
                inout("+l") sh_u,
                clobber("memory"),
            );
            (
                bx_u,
                tid_u,
                w_u as *const u8,
                sc_u as *const u8,
                x_u as *const f32,
                0u64,
                0u64,
                out_u as *mut f32,
                part_u as *mut f32,
                ctr_u as *mut u32,
                sh_u as *mut f32,
            )
        };

    let sh_w = sh0 as *mut u8; // [0..2048) words (4 * 2,048 B)
    let sh_sc = sh0.add(2048) as *mut u8; // [2048..2816) words (16 * 192 B)
    let sh_red = sh0.add(2816); // [2816..3840) words (4 * 16 * 16 f32)

    let wy = tid >> 5;
    let lane = tid & 31;
    let rr = lane >> 2;
    let t_col = lane & 3;
    let crow = (t_col * 4) as usize;

    let sfa_rr = ((lane & 1) << 3) | (lane >> 2);
    let sfa_lo = sfa_rr & 15;
    let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };

    let split_cta = PRE_SPLIT_CTA as u32;
    let chunks_per_tile = PRE_CHUNKS_PER_TILE as u32;
    let s = bx * 40 + if bx < split_cta { bx } else { split_cta };
    let e = s + if bx < split_cta { 41 } else { 40 };
    let t_lo = s / chunks_per_tile;
    let t_hi = (e - 1) / chunks_per_tile;

    let chunk_in_step = wy >> 2;
    let g_sub = (wy >> 1) & 1;
    let oct = wy & 1;
    let wy_grp = wy >> 1;
    let xs_u = xs as u32;
    let os_u = os as u32;
    let xwide = ((x_tile as usize) & 15) == 0 && (xs_u & 3) == 0;
    let nrows_u = nrows as u32;
    let pad_rows_u = pad_rows as u32;

    let mut t = t_lo;
    while t <= t_hi {
        let t_base = t * chunks_per_tile;
        let c0 = if s > t_base { s - t_base } else { 0 };
        let c1 = if e < t_base + chunks_per_tile {
            e - t_base
        } else {
            chunks_per_tile
        };
        let row0 = t * 16;
        let n_chunks = c1 - c0;
        let n_steps = (n_chunks + 1) / 2;

        // 1. Coalesced tile scale preload (only 16 B segments covering [2*c0, 2*c1)).
        let g_lo = c0 * 2;
        let g_hi = c1 * 2;
        let seg_lo = g_lo >> 4;
        let seg_hi = (g_hi + 15) >> 4;
        let n_segs = seg_hi - seg_lo;
        if tid < n_segs * 16 {
            let r_sc = tid & 15;
            let seg = seg_lo + (tid >> 4);
            let (s0, s1, s2, s3) =
                nc_ldg_v4_u32(sc.add(((row0 + r_sc) * 192 + seg * 16) as usize) as *const u32);
            let sc_u32 = sh_sc.add((r_sc * 192 + seg * 16) as usize) as *mut u32;
            *sc_u32 = s0;
            *sc_u32.add(1) = s1;
            *sc_u32.add(2) = s2;
            *sc_u32.add(3) = s3;
        }

        // 2. Prologue: prime up to (PRE_NS - 1) = 3 stages of 2 chunks (2,048 B each).
        let mut pf = 0u32;
        while pf < (PRE_NS - 1) as u32 {
            if pf < n_steps {
                let c_a = c0 + pf * 2;
                let c_b = c_a + 1;
                let st_ptr = sh_w.add((pf as usize) * PRE_STAGE_BYTES);
                if tid < 64 {
                    let r_w = tid >> 2;
                    let col16 = (tid & 3) * 16;
                    cp_async16(
                        st_ptr.add((tid * 16) as usize),
                        w.add(((row0 + r_w) * 6144 + c_a * 64 + col16) as usize),
                    );
                } else if tid < 128 && c_b < c1 {
                    let lt = tid - 64;
                    let r_w = lt >> 2;
                    let col16 = (lt & 3) * 16;
                    cp_async16(
                        st_ptr.add((1024 + lt * 16) as usize),
                        w.add(((row0 + r_w) * 6144 + c_b * 64 + col16) as usize),
                    );
                }
            }
            cp_commit();
            pf += 1;
        }

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let tok_col = oct * 8 + rr;
        let tok_live = tok_col < nrows_u;

        let mut step = 0u32;
        while step < n_steps {
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") step,
            );
            cp_wait((PRE_NS - 2) as u32);
            ptx_asm!("bar.sync 0, 256;");

            let pf_step = step + (PRE_NS - 1) as u32;
            if pf_step < n_steps {
                let c_a = c0 + pf_step * 2;
                let c_b = c_a + 1;
                let st_ptr = sh_w.add(((pf_step & 3) as usize) * PRE_STAGE_BYTES);
                if tid < 64 {
                    let r_w = tid >> 2;
                    let col16 = (tid & 3) * 16;
                    cp_async16(
                        st_ptr.add((tid * 16) as usize),
                        w.add(((row0 + r_w) * 6144 + c_a * 64 + col16) as usize),
                    );
                } else if tid < 128 && c_b < c1 {
                    let lt = tid - 64;
                    let r_w = lt >> 2;
                    let col16 = (lt & 3) * 16;
                    cp_async16(
                        st_ptr.add((1024 + lt * 16) as usize),
                        w.add(((row0 + r_w) * 6144 + c_b * 64 + col16) as usize),
                    );
                }
            }
            cp_commit();

            let c_cur = c0 + step * 2 + chunk_in_step;
            if c_cur < c1 {
                let g = c_cur * 2 + g_sub;
                let k0 = g * 32;
                let (x0, x1, x2, x3, x4, x5, x6, x7, mut amax) = if tok_live {
                    let xp = x_tile.add((tok_col * xs_u + k0) as usize + crow);
                    let (a0, a1, a2, a3) = load_f32x4(xp, xwide);
                    let (a4, a5, a6, a7) = load_f32x4(xp.add(16), xwide);
                    let mut m = finite_abs_max(0.0f32, a0);
                    m = finite_abs_max(m, a1);
                    m = finite_abs_max(m, a2);
                    m = finite_abs_max(m, a3);
                    m = finite_abs_max(m, a4);
                    m = finite_abs_max(m, a5);
                    m = finite_abs_max(m, a6);
                    m = finite_abs_max(m, a7);
                    (a0, a1, a2, a3, a4, a5, a6, a7, m)
                } else {
                    (
                        0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
                    )
                };

                let sh1 = warp::shuffle_xor_f32(amax, 1);
                if sh1 > amax {
                    amax = sh1;
                }
                let sh2 = warp::shuffle_xor_f32(amax, 2);
                if sh2 > amax {
                    amax = sh2;
                }
                let (b0, b1, sfb) = if tok_live {
                    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
                    let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
                    let pb0 = (super::prompt_mma::pm_cvt_e4m3x2(
                        scale_finite(x0, qsc),
                        scale_finite(x1, qsc),
                    ) as u32)
                        | ((super::prompt_mma::pm_cvt_e4m3x2(
                            scale_finite(x2, qsc),
                            scale_finite(x3, qsc),
                        ) as u32)
                            << 16);
                    let pb1 = (super::prompt_mma::pm_cvt_e4m3x2(
                        scale_finite(x4, qsc),
                        scale_finite(x5, qsc),
                    ) as u32)
                        | ((super::prompt_mma::pm_cvt_e4m3x2(
                            scale_finite(x6, qsc),
                            scale_finite(x7, qsc),
                        ) as u32)
                            << 16);
                    (pb0, pb1, sb as u32)
                } else {
                    (0u32, 0u32, 0x7Fu32)
                };

                let cur_stage = sh_w.add(((step & 3) as usize) * PRE_STAGE_BYTES);
                let w_base = cur_stage.add((chunk_in_step * 1024 + g_sub * 32) as usize + crow);
                let rr_us = rr as usize;
                let a0 = *(w_base.add(rr_us * 64) as *const u32);
                let a1 = *(w_base.add((rr_us + 8) * 64) as *const u32);
                let a2 = *(w_base.add(rr_us * 64 + 16) as *const u32);
                let a3 = *(w_base.add((rr_us + 8) * 64 + 16) as *const u32);

                let sf0 = *sh_sc.add((sfa_lo * 192 + g) as usize) as u32;
                let sf1 = *sh_sc.add((sfa_hi * 192 + g) as usize) as u32;
                let sfa = sf0 | (sf1 << 8);

                ptx_asm!(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};",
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
                    in("r") sfa,
                    in("h") 0u16,
                    in("h") 0u16,
                    in("r") sfb,
                    in("h") 0u16,
                    in("h") 0u16,
                );
            }
            step += 1;
        }

        cp_wait(0);
        ptx_asm!("bar.sync 0, 256;");

        // 3. Intra-CTA 8-warp fold in sh_red [4 * 16 * 16 = 1,024 words].
        let tok0 = oct * 8 + t_col * 2;
        let tok1 = tok0 + 1;
        *sh_red.add(((wy_grp * 16 + rr) * 16 + tok0) as usize) = d0;
        *sh_red.add(((wy_grp * 16 + rr) * 16 + tok1) as usize) = d1;
        *sh_red.add(((wy_grp * 16 + rr + 8) * 16 + tok0) as usize) = d2;
        *sh_red.add(((wy_grp * 16 + rr + 8) * 16 + tok1) as usize) = d3;
        ptx_asm!("bar.sync 0, 256;");

        // All 256 threads map 1:1 to (tok = 0..16, r_sub = 0..16).
        let tok = tid >> 4;
        let r_sub = tid & 15;
        let partial_sum = *sh_red.add(((0 * 16 + r_sub) * 16 + tok) as usize)
            + *sh_red.add(((1 * 16 + r_sub) * 16 + tok) as usize)
            + *sh_red.add(((2 * 16 + r_sub) * 16 + tok) as usize)
            + *sh_red.add(((3 * 16 + r_sub) * 16 + tok) as usize);

        let (o_row, part, ctr) = if out_slot != usize::MAX {
            let mut args_u = args;
            let mut dt_u = dt;
            let mut bx_u = bx;
            let mut tid_u = tid;
            let mut t_u = t;
            let mut os_v = os_u;
            let mut nr_v = nrows_u;
            let mut pr_v = pad_rows_u;
            let mut sh_u = sh_red as u64;
            ptx_asm!(
                "",
                inout("+l") args_u,
                inout("+l") dt_u,
                inout("+r") bx_u,
                inout("+r") tid_u,
                inout("+r") t_u,
                inout("+r") os_v,
                inout("+r") nr_v,
                inout("+r") pr_v,
                inout("+l") sh_u,
                clobber("memory"),
            );
            let _ = (bx_u, tid_u, t_u, nr_v, pr_v, sh_u);
            let orow = ap_row::<f32>(args_u, out_slot, tok, (os_v as u64) * 4);
            let dp = *((dt_u + (MG_D_DENSE_PART * 8) as u64) as *const u64) as *mut f32;
            (orow, dp, dp.add(DENSE_PART_CTR_OFF) as *mut u32)
        } else {
            (out_ptr.add((tok * os_u) as usize), part_in, ctr_in)
        };

        let bx_first = atom_to_bx_pre(t_base as usize) as u32;
        let bx_last = atom_to_bx_pre((t_base + chunks_per_tile - 1) as usize) as u32;
        let n_splits = bx_last - bx_first + 1;
        let slot = bx - bx_first;
        if tok < nrows_u {
            ptx_asm!(
                "st.global.f32 [%0], %1;",
                in("l") part.add((((t * 4 + slot) * 16 + tok) * 16 + r_sub) as usize),
                in("f") partial_sum,
            );
        }
        ptx_asm!("bar.sync 0, 256;");

        let c_ptr = ctr.add((t * 16) as usize);
        if tid == 0 {
            let old: u32;
            ptx_asm!(
                "atom.release.gpu.global.add.u32 %0, [%1], 1;",
                out("=r") old,
                in("l") c_ptr,
                clobber("memory"),
            );
            let win = if old == n_splits - 1 {
                ptx_asm!("fence.acquire.gpu;", clobber("memory"));
                1u32
            } else {
                0u32
            };
            *(sh_red as *mut u32) = win;
        }
        ptx_asm!("bar.sync 0, 256;");

        if *(sh_red as *const u32) != 0 {
            if tok < nrows_u {
                let mut acc = 0.0f32;
                let mut sp = 0u32;
                while sp < n_splits {
                    let v: f32;
                    ptx_asm!(
                        "ld.global.f32 %0, [%1];",
                        out("=f") v,
                        in("l") part.add((((t * 4 + sp) * 16 + tok) * 16 + r_sub) as usize),
                    );
                    acc += v;
                    sp += 1;
                }
                if tok < pad_rows_u {
                    *o_row.add((row0 + r_sub) as usize) = if acc.is_finite() { acc } else { 0.0f32 };
                }
            } else if tok < pad_rows_u {
                *o_row.add((row0 + r_sub) as usize) = 0.0f32;
            }
            if tid == 0 {
                ptx_asm!("st.global.b32 [%0], 0;", in("l") c_ptr);
            }
        }
        ptx_asm!("bar.sync 0, 256;");
        t += 1;
    }
}

#[inline(always)]
unsafe fn ap_row<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    (*((args + (slot as u64) * 8) as *const u64) + (row as u64) * stride_bytes) as *mut T
}

#[inline(always)]
unsafe fn out_proj_pre_validate_shape(args_u: u64, verify_only: bool) -> u32 {
    let w_p = *((args_u + (P_W as u64) * 8) as *const u64);
    let s_p = *((args_u + (P_S as u64) * 8) as *const u64);
    let x_p = *((args_u + (P_X as u64) * 8) as *const u64);
    let out = *((args_u + (P_O as u64) * 8) as *const u64);
    let n = *((args_u + (P_N as u64) * 8) as *const u64) as i32;
    let kk = *((args_u + (P_K as u64) * 8) as *const u64) as i32;
    let nrows = *((args_u + (P_ROWS as u64) * 8) as *const u64) as usize;
    let mut xs = *((args_u + (P_XSTRIDE as u64) * 8) as *const u64) as usize;
    let mut os = *((args_u + (P_OSTRIDE as u64) * 8) as *const u64) as usize;
    if xs == 0 {
        xs = kk as usize;
    }
    if os == 0 {
        os = n as usize;
    }
    let max_rows = if verify_only { VERIFY_W } else { PRE_W_MAX };
    // REFUSAL 1 (shape + fill): validate common shape/pointers BEFORE `mode` so
    // `mxfp8` resolution can authorize `P_MODE_MXFP8` (3) as well as `1` (fixing `:1468`).
    if w_p == 0
        || s_p == 0
        || x_p == 0
        || out == 0
        || n != 2560
        || kk != 6144
        || nrows == 0
        || nrows > max_rows
        || xs < kk as usize
        || os < n as usize
        || xs % XP_ALIGN_V4 != 0
        || os % (XP_ALIGN_V4 / 4) != 0
    {
        super::refuse_trap();
    }
    if verify_only || nrows <= VERIFY_W {
        1
    } else if nrows > PRE_W_LEGACY {
        2
    } else {
        0
    }
}

#[inline(always)]
unsafe fn out_proj_pre_classify(args: u64, dt: u64, wt: u64, l: u32, verify_only: bool) -> u32 {
    let mut args_u = args;
    let mut dt_u = dt;
    let mut wt_u = wt;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let mut row_tier = out_proj_pre_validate_shape(args_u, verify_only);
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+l") wt_u,
        inout("+r") l_u,
        inout("+r") row_tier,
        clobber("memory"),
    );
    let w_p = *((args_u + (P_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args_u + (P_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args_u + (P_X as u64) * 8) as *const u64) as *const u64;
    let w = *w_p.add(l_u as usize) as *const u8;
    let sc = *s_p.add(l_u as usize) as *const u8;
    let x_tile = *x_p.add(l_u as usize) as *const f32;
    // REFUSAL 2: a filled table with a zero entry for THIS layer is a bank the
    // host did not install for `l` (`out_proj_bank` must cover all 48 rows,
    // both lane kinds), same as `run`'s second gate.
    if w.is_null() || sc.is_null() || x_tile.is_null() {
        super::refuse_trap();
    }
    let wt_mxfp8 =
        *((wt_u + ((l_u as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let mxfp8 = wt_mxfp8
        || ((sc as usize) > (w as usize) && (sc as usize) - (w as usize) == 2560usize * 6144usize);
    if mxfp8 {
        let mut a_m = args_u;
        ptx_asm!("", inout("+l") a_m, clobber("memory"));
        let mode = *((a_m + (P_MODE as u64) * 8) as *const u64);
        if mode != P_MODE_NVFP4_NONPERSIST && mode != P_MODE_MXFP8 {
            super::refuse_trap();
        }
        if !verify_only && row_tier == 2 {
            let xe_bank = *((a_m + (P_X_E4M3_BANK as u64) * 8) as *const u64) as *const u64;
            let xs_bank = *((a_m + (P_X_SC_BANK as u64) * 8) as *const u64) as *const u64;
            if xe_bank.is_null()
                || xs_bank.is_null()
                || (*xe_bank.add(l_u as usize)) == 0
                || (*xs_bank.add(l_u as usize)) == 0
            {
                return 3;
            }
            return 4;
        }
        let has_dense = dt_u != 0 && *((dt_u + (MG_D_DENSE_PART * 8) as u64) as *const u64) != 0;
        let aligned_16 = (((w as usize) | (sc as usize)) & 15) == 0;
        if has_dense && aligned_16 {
            if row_tier == 1 { 1 } else { 2 }
        } else {
            3
        }
    } else {
        super::refuse_trap();
    }
}

#[inline(always)]
unsafe fn out_proj_pre_mxfp8_verify8_arm(
    args: u64,
    dt: u64,
    bx: u32,
    tid: u32,
    sh0: *mut f32,
    l: u32,
) {
    let mut args_u = args;
    let mut dt_u = dt;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut sh0_u = sh0 as u64;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") sh0_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let w_p = *((args_u + (P_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args_u + (P_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args_u + (P_X as u64) * 8) as *const u64) as *const u64;
    let n = *((args_u + (P_N as u64) * 8) as *const u64) as usize;
    let kk = *((args_u + (P_K as u64) * 8) as *const u64) as usize;
    let nrows = *((args_u + (P_ROWS as u64) * 8) as *const u64) as usize;
    let mut xs = *((args_u + (P_XSTRIDE as u64) * 8) as *const u64) as usize;
    let mut os = *((args_u + (P_OSTRIDE as u64) * 8) as *const u64) as usize;
    if xs == 0 {
        xs = kk;
    }
    if os == 0 {
        os = n;
    }
    let w = *w_p.add(l_u as usize) as *const u8;
    let sc = *s_p.add(l_u as usize) as *const u8;
    let x_tile = *x_p.add(l_u as usize) as *const f32;
    out_proj_mxfp8_streamk_verify8_inner(
        bx_u as usize,
        tid_u as usize,
        sh0_u as *mut f32,
        args_u,
        dt_u,
        w,
        sc,
        x_tile,
        P_O,
        core::ptr::null_mut(),
        xs,
        os,
        nrows,
        VERIFY_W,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
}

#[inline(always)]
unsafe fn out_proj_pre_mxfp8_streamk_arm(
    args: u64,
    dt: u64,
    bx: u32,
    tid: u32,
    sh0: *mut f32,
    l: u32,
) {
    let mut args_u = args;
    let mut dt_u = dt;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut sh0_u = sh0 as u64;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+l") dt_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") sh0_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    let w_p = *((args_u + (P_W as u64) * 8) as *const u64) as *const u64;
    let s_p = *((args_u + (P_S as u64) * 8) as *const u64) as *const u64;
    let x_p = *((args_u + (P_X as u64) * 8) as *const u64) as *const u64;
    let n = *((args_u + (P_N as u64) * 8) as *const u64) as usize;
    let kk = *((args_u + (P_K as u64) * 8) as *const u64) as usize;
    let nrows = *((args_u + (P_ROWS as u64) * 8) as *const u64) as usize;
    let mut xs = *((args_u + (P_XSTRIDE as u64) * 8) as *const u64) as usize;
    let mut os = *((args_u + (P_OSTRIDE as u64) * 8) as *const u64) as usize;
    if xs == 0 {
        xs = kk;
    }
    if os == 0 {
        os = n;
    }
    let w = *w_p.add(l_u as usize) as *const u8;
    let sc = *s_p.add(l_u as usize) as *const u8;
    let x_tile = *x_p.add(l_u as usize) as *const f32;
    out_proj_pre_mxfp8_streamk_inner(
        bx_u as usize,
        tid_u as usize,
        sh0_u as *mut f32,
        args_u,
        dt_u,
        w,
        sc,
        x_tile,
        P_O,
        core::ptr::null_mut(),
        nrows,
        PRE_W_LEGACY,
        xs,
        os,
        core::ptr::null_mut(),
        core::ptr::null_mut(),
    );
}

/// Wide-`W` (`17..=1024`) Module A `QMMA.SF` MXFP8 TC arm (`BM=64, BN=128, BK=32, NS=3`).
/// Eliminates the `BN=16` `W/16` weight re-read: at `W=1024`, `40 x 8 = 320` tiles execute
/// across `376` CTAs in a single wave (`split_k = 1`, `0` atomics, `19,200 B` SMEM),
/// reading `PO_X_E4M3_BANK[l]`/`PO_X_SC_BANK[l]` with automatic FP32 `P_X` fallback.
#[inline(always)]
unsafe fn out_proj_pre_wide_mxfp8_tc_arm(args: u64, bx: u32, tid: u32, sh0: *mut f32, l: u32) {
    let mut args_u = args;
    let mut bx_u = bx;
    let mut tid_u = tid;
    let mut sh0_u = sh0 as u64;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") sh0_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    // Keep ONLY 6 outer vars (`args_u`, `sh0_u`, `l_u`, `tid_u`, `vb`, `n_tiles` = 8 GPRs) live
    // across `while vb < n_tiles` (mirroring `gdn_pre_wide_mxfp8_tc`): reload per-tile pointers
    // from L1-cached `args_u` inside the loop so zero outer copies of `(w, sc, x_e4m3, x_sc, out, os)`
    // or unused `(x_tile, xs)` span the 32-accumulator MMA K-loop (`0/0/0 B` spills).
    let mut n_tiles = {
        let n0 = *((args_u + (P_N as u64) * 8) as *const u64) as u32;
        let nrows0 = *((args_u + (P_ROWS as u64) * 8) as *const u64) as u32;
        n0.div_ceil(64) * nrows0.div_ceil(128)
    };

    let mut vb = bx_u;
    while vb < n_tiles {
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+l") sh0_u,
            inout("+r") l_u,
            inout("+r") tid_u,
            inout("+r") vb,
            inout("+r") n_tiles,
            clobber("memory"),
        );
        {
            let li = l_u as usize;
            let n = *((args_u + (P_N as u64) * 8) as *const u64) as u32;
            let kk = *((args_u + (P_K as u64) * 8) as *const u64) as u32;
            let nrows = *((args_u + (P_ROWS as u64) * 8) as *const u64) as u32;
            let tm_tot = n.div_ceil(64);
            let tn_tot = nrows.div_ceil(128);
            let (tm, tn) =
                super::fused_st_gdn_multi::swizzle_tile_along_m::<3>(vb, tm_tot, tn_tot);
            let m0 = tm * 64;
            let n0 = tn * 128;
            if m0 < n && n0 < nrows {
                let w_p = *((args_u + (P_W as u64) * 8) as *const u64) as *const u64;
                let s_p = *((args_u + (P_S as u64) * 8) as *const u64) as *const u64;
                let xe_bank = *((args_u + (P_X_E4M3_BANK as u64) * 8) as *const u64) as *const u64;
                let xs_bank = *((args_u + (P_X_SC_BANK as u64) * 8) as *const u64) as *const u64;
                let w = *w_p.add(li) as *const u8;
                let sc = *s_p.add(li) as *const u8;
                let x_e4m3 = *xe_bank.add(li) as *const u8;
                let x_sc = *xs_bank.add(li) as *const u8;

                super::fused_st_gdn_multi::gemm_mxfp8_wide_tc_tile_out_proj(
                    sh0_u as *mut f32,
                    w,
                    sc,
                    x_e4m3,
                    x_sc,
                    m0,
                    n0,
                    n,
                    nrows,
                    kk,
                    tid_u,
                    args_u,
                );
            }
        }
        vb += FUSED_CTAS as u32;
    }
}


#[inline(always)]
unsafe fn run_pre_impl<const VERIFY_ONLY: bool>(cx: &Ctx, l: u32) {
    if cx.is_barrier_walk() {
        return;
    }
    let arm = out_proj_pre_classify(cx.args, cx.dt, cx.wt, l, VERIFY_ONLY);
    if arm == 1 {
        out_proj_pre_mxfp8_verify8_arm(
            cx.args,
            cx.dt,
            cx.bx as u32,
            cx.tid as u32,
            cx.sh_f32(0),
            l,
        );
    } else if !VERIFY_ONLY && arm == 2 {
        out_proj_pre_mxfp8_streamk_arm(
            cx.args,
            cx.dt,
            cx.bx as u32,
            cx.tid as u32,
            cx.sh_f32(0),
            l,
        );
    } else if !VERIFY_ONLY && arm == 4 {
        out_proj_pre_wide_mxfp8_tc_arm(cx.args, cx.bx as u32, cx.tid as u32, cx.sh_f32(0), l);
    } else {
        super::refuse_trap();
    }
}

#[inline(always)]
pub unsafe fn run_verify(cx: &Ctx, l: u32) {
    run_pre_impl::<true>(cx, l);
}

#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_impl::<false>(cx, l);
}
