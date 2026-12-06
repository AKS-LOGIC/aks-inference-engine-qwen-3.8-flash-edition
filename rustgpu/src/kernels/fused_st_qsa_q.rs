// Stage `qsa_q` (id S_QSA_Q = 10). Contract: ../fused.rs.
// Original kernel: rustgpu/src/main.rs:3006 (`fn gemv_nvfp4`, body 3015-3055),
//   duplicated not modified. NVFP4 BEMV: one CTA covers four output rows (one
//   warp per row, threadIdx_y), shares the 16-entry LUT in shared memory,
//   walks K/2 packed bytes per row with `base += 128`, and per lane applies
//   `sum = scl.mul_add(d, sum)` (per-16 scale, `scl = bits(scale << 23)`)
//   before one `warp::reduce_sum_f32`; lane 0 writes the single-row total.
// Host call site: crates/engine/src/native_engine.rs:8371-8373, inside
//   `attn_stages`' `if is_qsa` block (is_qsa = (l+1)%4 == 0 at :8319,
//   q_idx = (l+1)/4 - 1 at :8370), mega/decode path:
//     gemv_mx_auto(model, &cm.qsa_q[q_idx], &cm.qsa_q_s[q_idx],
//                  &d_cur, &d_qfull, 12288, 2560)
//   Serial twin: qsa_step's q_proj at :10912 (fn qsa_step at :10909).
// Dispatch on this checkpoint (trunk_nvfp4): gemv_mx_auto (:3318) ->
//   gemv_nv_auto (:3425, because model.trunk_nvfp4) -> gemv_nv_auto_ks (:3446)
//   with ks = ksplit_pick(12288,2560) = 1 (ks_canonical :3245: ctas = 3072,
//   want = (900/3072).clamp(1,24) = 1, slices = 40 -> best = 1). The ks <= 1,
//   no-weight-stream arm (:3474-3478) launches `f_gemv_nvfp4` with
//   [w, sc, x, out, m as i32, k as i32] on gemv_mx_cfg(m) (:3237) =
//   grid (m.div_ceil(4),1,1) = (3072,1,1) x block (32,4,1). The mxfp8 body
//   (:3335 gemv_mx_direct -> gemv_mxfp8) is NOT this stage on this checkpoint.
//   weight-stream arm (AKS_PDL_PREFETCH=1, the serving default) uses ws.nv_warp
//   = `gemv_nvfp4_warp_persistent` (the `WeightStream::nv_warp` field in
//   native_engine.rs; body in kernels/weight_stream.rs:839): not ported here,
//   and the oracle pins AKS_PDL_PREFETCH=0 (record/fuse/PROGRAM-ORDER.md
//   §0/§7.3). The pin is not needed for bit-identity, though: that twin is the
//   same arithmetic — its LUT is `e2m1_val(i)` with i == 8 forced to 0.0, i.e.
//   exactly `vals`; `ws_count(first, kk/2, 128, 0)` is the same 10 iterations
//   as `while base < kk/2`; same 8-term u64 dot, same `scl.mul_add(d, sum)`,
//   same one `warp::reduce_sum_f32`; it only grid-strides the same 4-row
//   blocks over min(3072, max_ctas) CTAs, so each row still gets one total.
// Checkpoint evidence for trunk_nvfp4: the loader sets it from any
//   `.linear_attn.in_proj_qkv.weight` of dtype NVFP4 (aksie_loader.rs:2456)
//   and the boots print `[native] trunk_nvfp4=true`
//   (work/warm-widths/server-w1.log:11, work/d2-ab/cand_mega.log:11), so the
//   wired q projection IS this nvfp4 BEMV body and not `gemv_mxfp8`.
//   NOTE ON THE :NNNN REFS BELOW: native_engine.rs is being edited by another
//   workstream, so its line numbers drift (the whole file shifted +354 around
//   `attn_stages` once while this port was verified). The symbols named
//   alongside them are the stable anchors.
// WEIGHT/SCALE SOURCE (wt, not an args table): the host's `d_wt` table
//   (build_mega, :8018-8087) is `u64[LAYERS * MG_W_STRIDE]`, MG_W_STRIDE = 84
//   (:7875), indexed by the layer `l` directly:
//     wt[l*84 + 41] = model.cm.qsa_q[qsa_idx].device_ptr()    (NVFP4 bytes)
//     wt[l*84 + 42] = model.cm.qsa_q_s[qsa_idx].device_ptr()  (u8 scales)
//   with qsa_idx = number of prior QSA layers = (l+1)/4 - 1 for the only
//   layers that fill the block, l where (l+1)%4 == 0 (:8069-8071). q_idx is a
//   host table index; the wt row is keyed by `l`, so this port adds no q_idx
//   arithmetic. The table is uploaded at :8086-8087 and is `cx.wt`.
// Arg plan (slots start at 640 = 10*64; all inside [640,704)):
//   642 A_X   -> model.d_cur.device_ptr()     (*const f32, 2560) [also dt[2]]
//   643 A_OUT -> model.d_qfull.device_ptr()   (*mut f32, 12288) [also dt[9]]
//   640/641 (former A_W/A_S pointer tables) are now unused: W/S come from wt.
//   644/645 (former A_M/A_K) are retired: M=12288 and K=2560 are baked below
//   from the host call's literal arguments, so no slot could disagree.
// GRID (3072,1) BLOCK 128, SH_F32 = 16 (LUT only). BLOCK 128 < 256: the body
//   runs under `if cx.tid < 128`; warps 4..7 return whole, so warps 0..3 keep
//   the original mapping (lane = tid & 31, threadIdx_y = tid >> 5,
//   blockDim_y = 4). The original's one `thread::sync_threads()` becomes
//   `cx.sync_n(128)`.
// Replay: 3072 virtual CTAs over 376 resident CTAs (<= 9 per physical CTA).
//   The original had one CTA per row group; every virtual CTA re-seeds the LUT
//   with the same 16 constants, and a trailing `cx.sync_n(128)` between
//   replays keeps the original re-seed-before-read order (barrier only, no
//   arithmetic; same pattern as fused_st_out_proj.rs, where the trailing
//   barrier IS load-bearing because that body also re-seeds its SG scratch.
//   fused_st_qsa_kv.rs no longer shares this pattern: it touches no shared
//   memory, so it replays with no barrier at all).
//   `m = 12288` and the grid covers exactly 3072*4 rows, so the `row < m`
//   guard never fires but is kept verbatim.
// l is the layer index: the original is emitted only for QSA layers, so the
//   stage returns early for every other layer (like S_PLE_KEY's `l != 1`).
use super::fused::{Ctx, FUSED_CTAS};
use super::*;
use cuda_device::ptx_asm;

/// Host literal M for the q projection (`gemv_mx_auto(..., 12288, 2560)`).
pub const M_ROWS: i32 = 12288;
/// Host literal K for the q projection.
pub const K_DIM: i32 = 2560;
/// Original launch grid: one CTA per four output rows, m.div_ceil(4) = 3072.
pub const GRID: (u32, u32) = (3072, 1);
/// Original block was (32,4,1) = 128 threads; the fused CTA has 256, so the
/// upper 128 exit on the NVFP4 arm and the NVFP4 body's barrier counts 128 arrivals.
pub const BLOCK: usize = 128;

/// blockDim.y of the original launch ((32,4,1) -> 4).
const BDY: u32 = (BLOCK / 32) as u32;
/// `u64` words per layer in the host wt table (native_engine.rs:7875).
const WT_STRIDE: usize = 84;
/// MG_W_QSA_Q / MG_W_QSA_Q_S word offsets inside a layer's wt row (:8070-8071).
const WT_QSA_Q: usize = 41;
const WT_QSA_Q_S: usize = 42;
/// K/V weight+scale offsets in `wt` (used when `MERGE_M23_LANDED == true`).
const WT_K: usize = 43;
const WT_K_S: usize = 44;
const WT_V: usize = 45;
const WT_V_S: usize = 46;
/// MG_W_TRUNK_MXFP8 word offset inside a layer's wt row (`!model.trunk_nvfp4`).
const WT_TRUNK_MXFP8: usize = 83;
const M_ROWS_KV: usize = 512;

const BASE: usize = super::fused::S_QSA_Q as usize * super::fused::ARG_STRIDE;
const A_X: usize = BASE + 2;
const A_OUT: usize = BASE + 3;
/// Split-K partial scratch (`d_partials`, `f32[]`) and cacheline-padded tile
/// arrival counters (`d_qsa_ctr`, `u32[832 * 16]`).
const A_PART: usize = BASE + 6;
const A_CTR: usize = BASE + 7;

/// K/V output slots in S_QSA_KV (used when `MERGE_M23_LANDED == true`).
const KV_KO_SLOT: usize = super::fused::S_QSA_KV as usize * super::fused::ARG_STRIDE + 5;
const KV_VO_SLOT: usize = super::fused::S_QSA_KV as usize * super::fused::ARG_STRIDE + 6;
/// K/V output slots in P_QSA_KV (used when `MERGE_M23_LANDED == true`).
const PK_BASE: usize = super::fused::P_QSA_KV as usize * super::fused::ARG_STRIDE;
const PK_KO_SLOT: usize = PK_BASE + 1;
const PK_VO_SLOT: usize = PK_BASE + 2;
/// Wide-`W` QSA Lightning Indexer projection slots in `P_QSA_KV` (`WIDE_W_ABI_CONTRACT` §2.2).
const PK_IDX_QK_W_TAB: usize = PK_BASE + 8; // 3144: *const u64 [12] qsa_index_qk [640, 2560] E4M3
const PK_IDX_QK_S_TAB: usize = PK_BASE + 9; // 3145: *const u64 [12] qsa_index_qk_s [640, 80] UE8M0
const PK_IDX_Q_RAW: usize = PK_BASE + 10; // 3146: *mut f32 b.idx_q_raw [W, 512]
const PK_IDX_K_RAW: usize = PK_BASE + 11; // 3147: *mut f32 b.idx_k_raw [W, 128]

/// Prefill / verify scratch + counter + wide-`W` pre-quantized activation slots inside `P_QSA_Q` (3072).
const PQ_PART: usize = PRE_BASE + 3; // 3075
const PQ_CTR: usize = PRE_BASE + 4; // 3076
const PQ_X_E4M3: usize = PRE_BASE + 5; // 3077: *const u8 b.cur_e4m3 [W, 2560] (0 = on-the-fly FP32 quant)
const PQ_X_SC: usize = PRE_BASE + 6; // 3078: *const u8 b.cur_sc [W, 80]

/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT` §1.1).
const PRE_W_MAX: u32 = 2048;
const M_ROWS_IDX_Q: usize = 512;
const M_ROWS_IDX_K: usize = 128;
/// Wide-`W` Module A `QMMA.SF` MXFP8 TC tile constants (`BM=64, BN=128, BK=32, NS=3`):
/// `3 * (2048 A + 4096 B + 128 SFA + 128 SFB) = 19,200 B` (`4,800` f32 words <= `ARENA_WIRED_MAX`).
const WIDE_BM: usize = 64;
const WIDE_BN: usize = 128;
const WIDE_BK: usize = 32;
const WIDE_NS: usize = 3;
const WIDE_A_BYTES: usize = WIDE_BM * WIDE_BK; // 2,048 B
const WIDE_B_BYTES: usize = WIDE_BN * WIDE_BK; // 4,096 B
const WIDE_SFA_BYTES: usize = 128; // 64 B SFA + 16 B `0x7F` guard + pad
const WIDE_SFB_BYTES: usize = 128; // 128 B SFB
const WIDE_STAGE_BYTES: usize = WIDE_A_BYTES + WIDE_B_BYTES + WIDE_SFA_BYTES + WIDE_SFB_BYTES; // 6,400 B
const WIDE_SMEM_WORDS: usize = (WIDE_NS * WIDE_STAGE_BYTES) / 4; // 4,800 words (19,200 B)
const WIDE_Q_NTILES: usize = M_ROWS as usize / WIDE_BN; // 96
const WIDE_K_NTILES: usize = M_ROWS_KV / WIDE_BN; // 4
const WIDE_V_NTILES: usize = M_ROWS_KV / WIDE_BN; // 4
const WIDE_IDX_Q_NTILES: usize = M_ROWS_IDX_Q / WIDE_BN; // 4
const WIDE_IDX_K_NTILES: usize = M_ROWS_IDX_K / WIDE_BN; // 1
const _: () = assert!(
    WIDE_SMEM_WORDS == 4800
        && WIDE_SMEM_WORDS <= super::fused::ARENA_WIRED_MAX
        && PQ_X_E4M3 == 3077
        && PQ_X_SC == 3078
        && PK_IDX_QK_W_TAB == 3144
        && PK_IDX_QK_S_TAB == 3145
        && PK_IDX_Q_RAW == 3146
        && PK_IDX_K_RAW == 3147
        && M_ROWS as usize % WIDE_BN == 0
        && M_ROWS_KV % WIDE_BN == 0
        && M_ROWS_IDX_Q % WIDE_BN == 0
        && M_ROWS_IDX_K % WIDE_BN == 0,
    "WIDE_W_ABI_CONTRACT: QSA_Q wide MXFP8 TC slot & tile invariants"
);

/// 64 B (`2` consecutive `k=32` groups) chunk geometry across `FUSED_CTAS = 376`.
const QSA_CHUNKS_PER_TILE: usize = 40;
const QSA_Q_TILES: usize = M_ROWS as usize / 16; // 768
const QSA_KV_TILES: usize = M_ROWS_KV / 16; // 32 K + 32 V = 64 total
const QSA_MERGED_TILES: usize = QSA_Q_TILES + 2 * QSA_KV_TILES; // 832

const SH_MX_RED_DEC: usize = 980;
const SH_MX_DEC_WORDS: usize = SH_MX_RED_DEC + 8 * 16; // 1,108 words (4,432 B)

const SH_MX_SC_PRE: usize = 0;
const SH_MX_RED_PRE: usize = 320;
const SH_MX_PRE8_WORDS: usize = SH_MX_RED_PRE + 8 * 8 * 16; // 1,344 words (5,376 B)
const SH_MX_PRE16_WORDS: usize = SH_MX_RED_PRE + 8 * 16 * 16; // 2,368 words (9,472 B)

const _: () = assert!(
    K_DIM as usize % 64 == 0
        && (K_DIM as usize / 32) % 16 == 0
        && M_ROWS as usize % 16 == 0
        && M_ROWS_KV % 16 == 0
        && QSA_CHUNKS_PER_TILE * 2 == K_DIM as usize / 32,
    "p3_08: MXFP8 nc.v4 weight/scale alignment requires K % 64 == 0, groups % 16 == 0, M % 16 == 0"
);
const _: () = assert!(
    A_PART == 646
        && A_CTR == 647
        && PQ_PART == 3075
        && PQ_CTR == 3076
        && KV_KO_SLOT == 709
        && KV_VO_SLOT == 710
        && PK_KO_SLOT == 3137
        && PK_VO_SLOT == 3138,
    "p3_08: QSA_Q / merged QKV scratch & KV output slot contract"
);
const _: () = assert!(
    SH_MX_DEC_WORDS <= super::fused::ARENA_W_QSA_Q.1
        && SH_MX_PRE8_WORDS <= super::fused::ARENA_W_QSA_Q.1
        && SH_MX_PRE16_WORDS <= super::fused::ARENA_W_QSA_Q.1
        && super::fused::ARENA_W_QSA_Q.0 == 0
        && super::fused::ARENA_W_QSA_Q.1 <= super::fused::ARENA_WIRED_MAX,
    "p3_08: MXFP8 SMEM footprint must fit ARENA_W_QSA_Q (2,368 words <= ARENA_WIRED_MAX)"
);

// ── P12 ALIGNMENT PROOF, MACHINE-CHECKED ──────────────────────────────────────
// ROWCHECK-PS.md:16,82-86 graded the row's alignment clause FAIL: nothing in
// `rustgpu/` pinned the 16 B obligations this stage's three wide fetches depend
// on — :294 `*(wrow.add(lbyte) as *const u128)`, :275-276 the x pair
// `*(x.add(xb) as *const u128)` x 2, :346 `*(wrow.add(tbody) as *const u64)`.
// What existed was prose (:234-237, :261-267, :329-333). Unlike
// `fused_st_out_proj.rs`, NONE of the three fetches carries a runtime guard, so
// here the claim really is a load-bearing invariant and it really is a
// compile-time fact: every quantity it rests on is an in-file const, because
// `run` hands the body `k = K_DIM` (:383) rather than a blob word. House style
// per `fused_st_hc_up.rs:694-696`: integer literals + in-file consts, no
// imports, no `size_of`.
//
// ONE DIVISOR, ONE STRIDE, ONE DERIVING LINE (the re-check triple the row asks
// for): 16 B for the two u128 fetches and 8 B for the u64 one; the stride is the
// packed-weight row `K_DIM / 2 = 1280` bytes, derived at :224
// (`wrow = w.add(row * (kk / 2))`) and pinned below as `QQ_ROW_WEIGHT_BYTES`;
// the intra-row steps come from `xb = base * 2` (:251) and `lbyte` (:293).
// The BASE addresses themselves stay the host's promise (`w`/`sc` are wt-table
// device pointers, `x` is `cx.ap::<f32>(A_X)`); see the report — no const here
// claims anything about them.
/// Request widths actually issued: `u128` = 16 B, `u64` = 8 B.
const QQ_U128_BYTES: usize = 16;
const QQ_U64_BYTES: usize = 8;
/// `xb = base * 2` f32 elements (:251), so one unit of `base` is 8 bytes of `x`.
const QQ_XB_PER_BASE: usize = 2;
const QQ_BYTES_PER_BASE: usize = QQ_XB_PER_BASE * 4;
/// The two fold-`base` lattice steps, shared by both fold! sites (:307, :356):
/// `base = 4 * lane + 128 * i`.
const QQ_LANE_CHUNKS: usize = 4;
const QQ_FOLD_CHUNKS: usize = 128;
/// The x run the u128 pair covers: two 16 B halves = 8 f32 words.
const QQ_X_RUN_WORDS: usize = 2 * QQ_U128_BYTES / 4;
/// The weight-row lattice: `wrow = w + row * (kk / 2)` with `kk = K_DIM` (:224,
/// :383), and the intra-row steps `lbyte = round * 512 + lane * 16` (:293).
const QQ_ROW_WEIGHT_BYTES: usize = K_DIM as usize / 2; // 1280
const QQ_ROUND_BYTES: usize = 512;
const QQ_LANE_BYTES: usize = 16;
/// The tail's own base and step, and the fold index that reaches furthest:
/// `tbody = 128 * 8 + 8 * lane` (:345) with i = 8,9 (:350-356).
const QQ_ROUNDS: usize = 2;
const QQ_TAIL_BASE_BYTES: usize = QQ_ROUNDS * QQ_ROUND_BYTES; // 1024
const QQ_TAIL_LANE_BYTES: usize = 8;
const QQ_LAST_FOLD: usize = 9;
const QQ_LANES: usize = 32;

/// (1) THE x PAIR AT :275-276, divisor 16 B. The byte offset of `x.add(xb)` is
/// `base * 8` = `32 * lane + 1024 * i`: one lane step is exactly TWO u128
/// requests (32 B), and one fold step is a whole multiple of 16 B, so neither
/// half of the pair can straddle a 16 B boundary on any lane of any fold.
const _: () = assert!(
    QQ_LANE_CHUNKS * QQ_BYTES_PER_BASE == 2 * QQ_U128_BYTES
        && QQ_FOLD_CHUNKS * QQ_BYTES_PER_BASE % QQ_U128_BYTES == 0,
    "P12: qsa_q's lane step must stay one 32 B x run (2 x 16 B) and the fold step \
     a whole number of 16 B requests, or the unguarded u128 pair straddles"
);
/// (2) THE WEIGHT u128 AT :294, divisor 16 B, across EVERY row: the row stride
/// `K_DIM / 2` and both intra-row steps must be multiples of 16 B. Prose
/// :234-237 asserted "1280 % 16 == 0" as arithmetic; this is the artefact.
const _: () = assert!(
    QQ_ROW_WEIGHT_BYTES == 1280
        && QQ_ROW_WEIGHT_BYTES % QQ_U128_BYTES == 0
        && QQ_ROUND_BYTES % QQ_U128_BYTES == 0
        && QQ_LANE_BYTES == QQ_U128_BYTES,
    "P12: qsa_q's weight row stride and its round/lane steps must all be multiples \
     of the 16 B the u128 fetch at :294 requires"
);
/// (3) THE TAIL u64 AT :346, divisor 8 B: same shape, one notch narrower.
const _: () = assert!(
    QQ_ROW_WEIGHT_BYTES % QQ_U64_BYTES == 0
        && QQ_TAIL_BASE_BYTES % QQ_U64_BYTES == 0
        && QQ_TAIL_LANE_BYTES == QQ_U64_BYTES,
    "P12: qsa_q's tail base and lane step must stay multiples of the 8 B the u64 \
     fetch at :346 requires (an unaligned 8 B load faults rather than misreads)"
);
/// (4) BOUNDS, the sibling claim the same three fetches lean on: the widened
/// tail request ends inside its own row (`1024 + 8*31 + 7 = 1279 < 1280`, prose
/// :333), and the x pair's furthest read ends exactly AT `K_DIM`
/// (`2*(4*31 + 128*9) + 8 = 2560`, prose :264-267) — so no byte outside the
/// original scalar footprint is ever fetched.
const _: () = assert!(
    QQ_TAIL_BASE_BYTES + QQ_TAIL_LANE_BYTES * (QQ_LANES - 1) + (QQ_U64_BYTES - 1)
        < QQ_ROW_WEIGHT_BYTES,
    "P12: qsa_q's tail u64 must stay inside the 1280 B weight row it widens"
);
const _: () = assert!(
    QQ_XB_PER_BASE * (QQ_LANE_CHUNKS * (QQ_LANES - 1) + QQ_FOLD_CHUNKS * QQ_LAST_FOLD)
        + QQ_X_RUN_WORDS
        == K_DIM as usize,
    "P12: qsa_q's widest x request must end exactly at K_DIM (2552 + 8 == 2560), \
     never one word past the activation row"
);

// --- W9-F1 CONDITION-3 STATIC GATES -----------------------------------------
// The condition-3 audit (record/fuse/sat3/plan7/WE-F1/fused_st_qsa_q.md) found NO
// arm of `run` that can skip a required interval write quietly, so this module
// owes no refusal trap (and BRIEF section 0 forbids an unconditional one anyway).
// What it did find is three load-bearing invariants carried in PROSE only: :69-70
// claims the grid tiles `M_ROWS` exactly, which is the only reason the `row < m`
// arm at :220 is dead rather than a tail-dropping skip; :56-60 claims BLOCK 128
// is the original (32,4,1) block seen through `cx.tid < 128`; :44-45 and :50-53
// claim the two slots and the two `wt` words read at :372-373 are the words the
// host fills. All three are static facts about in-file consts, so they land as
// compile errors, not runtime checks. House style per fused_st_hc_up.rs:694-696
// and the P12 block above: integer literals + in-file consts, no imports.
/// G1: the replay loop's virtual-CTA count times the warp-per-row map covers
/// EXACTLY `M_ROWS` rows. A shortfall would turn :220's `(row as i32) < m` into a
/// silent skip of the tail of the required [0, 12288) `d_qfull` interval.
const _: () = assert!(
    GRID.0 * BDY == M_ROWS as u32 && GRID.1 == 1,
    "W9-F1 G1: qsa_q's grid must tile M_ROWS exactly (3072*4 == 12288); any shortfall \
     makes the `row < m` arm drop the tail of the required output interval silently"
);
/// G2: `cx.tid >= BLOCK` (:370) must retire exactly the threads the original
/// launch never had: BLOCK == blockDim.x * blockDim.y == 4 warps of 32, inside
/// the 256-thread fused CTA, so warps 0..3 all exist and all 4 rows per CTA land.
const _: () = assert!(
    BLOCK == (BDY as usize) * 32 && BLOCK <= 256,
    "W9-F1 G2: qsa_q's BLOCK must stay 4 warps of 32 within the 256-thread fused CTA, \
     or the tid >= BLOCK arm skips rows the original (32,4,1) block wrote"
);
/// G3: the operand addresses. 642/643 are the two words `fill_fused_args_qsa`
/// stamps (crates/engine/src/fused_args_qsa.rs:1101-1102, which pins the same
/// equalities from its side at :219-220); 41/42 inside an 84-word row are the two
/// `wt` words `build_mega` installs (crates/engine/src/native_engine.rs:15987).
/// A drift here reads a different tensor: wrong data, not a fault, so it is a
/// compile-time fact and not a runtime check.
const _: () = assert!(
    A_X == 642 && A_OUT == 643 && WT_STRIDE == 84 && WT_QSA_Q == 41 && WT_QSA_Q_S == 42,
    "W9-F1 G3: qsa_q's blob slots (642/643) and its wt words (stride 84, rows 41/42) \
     must stay exactly the words the host builders fill"
);


// ══ ROW N01 A1 · MXFP8 (E4M3 + UE8M0/32) BEMV ARM, S_QSA_Q ══════════════════
// The sibling of `gemv_nvfp4` above, reached only through the runtime descriptor
// gate in `run`. Nothing in the NVFP4 path is refactored: its 16-word LUT seed,
// both u128 fetches, the butterfly shuffles, the ascending folds and the one
// `warp::reduce_sum_f32` tree live in `gemv_nvfp4`/`dot32`, and this arm calls
// neither, so no dequant LUT appears anywhere in the arm region (D3).
//
// INSTRUCTION — mirrored from the ONLY in-tree site that spells the native
// block-scaled mma with an E4M3 operand and a UE8M0 scale register:
// rustgpu/src/kernels/prompt_mma.rs:520 (twins at :539, :583, :602; documented at
// :13 and :673):
//   mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32
//     .row.col.f32.e4m3.e2m1.f32.ue8m0 {D4}, {A4}, {B2}, {D4}, {sfa}, {h,h}, {sfb}, {h,h}
// NAMED DEVIATION — this is why the row is PARTIAL and not DONE: that site's
// type field is `.e4m3.e2m1` because it multiplies MXFP8 *activations* by NVFP4
// *weights*. Here the B side is the E4M3 weight vector, so the field has to read
// `.e4m3.e4m3`. No in-tree site spells `.e4m3.e4m3` (grepped: every other
// block_scale hit in main.rs, moe_union.rs, fused_st_moe_gu.rs and
// fused_st_moe_down.rs is `.kind::mxf4nvf4...e2m1.e2m1...ue4m3`). So the arm
// changes exactly one type token in an otherwise byte-identical, on-device
// proven template instead of inventing an opcode — and it is UNASSEMBLED HERE:
// only the lead's build gate can prove `.e4m3.e4m3` is accepted by ptxas on
// sm_120a. Filed on the blackboard.
//
// SHAPE — a BEMV emits one output per weight row and the smallest block-scaled
// mma is m16n8k32, so the tile puts the 16 WEIGHT rows on m (row-major `.row`)
// and the single activation vector on n as 8 identical columns (col-major
// `.col`); all 8 output columns then hold the same dot product, so the tile's 16
// results are read out of d0/d2 at lane cc == 0. `scale_vec::1X` at k = 32 is
// exactly the row's UE8M0/32 group — one scale byte per 32 elements, the same
// `groups = kk / 32` the eager reference uses at main.rs:2775.
//
// WHAT NO STATIC ROUND CAN PROVE (all three filed):
//  1. the fragment byte map. prompt_mma.rs fills a0..a3 with
//     `ldmatrix...m8n8.x4.shared.b16` out of a staged shared tile (the fills that
//     precede each mma at :520/:539/:583/:602; the two sites are :502 and :569) and decomposes the address with
//     :386-392 (`a_matrix = lane>>3`, `a_row_off = (lane&7) + ((a_matrix&1)<<3)`,
//     `a_col_byte = (a_matrix>>1)*16`). This stage owns no shared memory for a
//     weight tile — SH_F32 = 16 is the NVFP4 LUT and must stay byte-identical —
//     so the fragments are assembled by direct 4-byte global loads under that
//     same decomposition. No in-tree site spells a global-load fragment build,
//     and the register ORDER inside a0..a3 is asserted here, not measured.
//  2. the SF lane law. `sfa` uses prompt_mma.rs:394's all-lane law verbatim
//     (`sfa_rr = ((lane&1)<<3)|(lane>>2)`, scale byte `rr` in the low half, `rr+4`
//     shifted 8); the `+4` slot is clamped inside this tile because the
//     container's scale run is row-major [m][groups], not a swizzled shared SF
//     tile, and an unclamped +4 would read past row 15 of the last tile.
//  3. the activation side. The eager MXFP8 reference never quantises x — it
//     dequantises the weight byte and multiplies in f32 (`e4m3_to_f32(b) * sc *
//     x[...]`, main.rs:2786) — so an in-kernel f32->E4M3 encode has no in-tree
//     gemv precedent at all; see `mxfp8_e4m3_encode` below.
//
// OPERANDS, none added: w = `wt[l*84+41]` E4M3 weight run (row stride K_DIM
// bytes, main.rs:2777); sc = `wt[l*84+42]` UE8M0 scale run (row stride
// K_DIM/32); x = blob word A_X (642) = model.d_cur f32[K_DIM]; out = A_OUT (643)
// = model.d_qfull f32[M_ROWS]. No new blob slot, no new wt column, no shared
// arena word, no named barrier, so `n_bound_decode`, GRID, BLOCK and the 376
// resident-CTA limit all stay exactly as baseline/ records them (D6).

/// ROW N01: f32 -> E4M3 byte for the arm's activation fragment. Plain
/// arithmetic, no PTX: `cvt.rn.satfinite.e4m3x2.f32` is the instruction a
/// device-licensed round should swap in, but nothing in-tree spells it, so the
/// arm invents no opcode that could fail to assemble. Saturates at 448 (E4M3 has
use super::ld_v4_f32 as ld_x_v4_f32;
use super::w_ldg_v8 as nc_ldg_v8_u32;

/// Coalesced `16 B` (`ld.global.nc.v4.u32`) tile scale staging into `sh_sc_u8[g * 16 + r]`.
/// Loads only the `16`-group segments `[seg_lo..=seg_hi]` touched by `[c_lo, c_hi)`.
#[inline(always)]
unsafe fn load_tile_scales_nc_v4(
    tid: usize,
    sc: *const u8,
    sh_sc_u8: *mut u8,
    row0: usize,
    m_us: usize,
    groups: usize,
    c_lo: usize,
    c_hi: usize,
) {
    if tid < 16 {
        let seg_lo = (c_lo / 8) as u32;
        let seg_hi = ((c_hi - 1) / 8) as u32;
        let r = row0 + tid;
        let ok_r = r < m_us;
        let sc_row = if ok_r {
            sc.add(r * groups)
        } else {
            core::ptr::null()
        };
        let mut seg = seg_lo;
        while seg <= seg_hi {
            let g_base = (seg * 16) as usize;
            let (v0, v1, v2, v3) = if ok_r {
                nc_ldg_v4_u32(sc_row.add(g_base) as *const u32)
            } else {
                (
                    0x7F7F_7F7Fu32,
                    0x7F7F_7F7Fu32,
                    0x7F7F_7F7Fu32,
                    0x7F7F_7F7Fu32,
                )
            };
            macro_rules! store_sc4 {
                ($gb:expr, $wv:expr) => {{
                    let gb = $gb;
                    let wv = $wv;
                    *sh_sc_u8.add(gb * 16 + tid) = (wv & 0xFF) as u8;
                    *sh_sc_u8.add((gb + 1) * 16 + tid) = ((wv >> 8) & 0xFF) as u8;
                    *sh_sc_u8.add((gb + 2) * 16 + tid) = ((wv >> 16) & 0xFF) as u8;
                    *sh_sc_u8.add((gb + 3) * 16 + tid) = ((wv >> 24) & 0xFF) as u8;
                }};
            }
            store_sc4!(g_base, v0);
            store_sc4!(g_base + 4, v1);
            store_sc4!(g_base + 8, v2);
            store_sc4!(g_base + 12, v3);
            seg += 1;
        }
    }
}

/// Load and quantize an 8-token activation slice (`tok_base..tok_base+8`) for one `k=32` group.
/// Uses coherent `ld.global.v4.f32` via `cx.ap_row` (`ROW_ACCESS` compliant).
#[inline(always)]
unsafe fn ap_row<T>(args: u64, slot: usize, row: u32, stride_bytes: u64) -> *mut T {
    let base = *((args + (slot as u64) * 8) as *const u64);
    (base + row as u64 * stride_bytes) as *mut T
}

#[inline(always)]
unsafe fn quant_b_8tok(
    args: u64,
    x_slot: usize,
    tok_base: usize,
    n_rows: usize,
    k0: usize,
    crow: usize,
    kk: usize,
    rr: usize,
) -> (u32, u32, u32) {
    let tok_col = tok_base + rr;
    let (x0, x1, x2, x3, x4, x5, x6, x7) = if tok_col < n_rows {
        let xp = (ap_row::<f32>(args, x_slot, tok_col as u32, (kk * 4) as u64) as *const f32)
            .add(k0 + crow);
        let (a0, a1, a2, a3) = ld_x_v4_f32(xp);
        let (a4, a5, a6, a7) = ld_x_v4_f32(xp.add(16));
        (a0, a1, a2, a3, a4, a5, a6, a7)
    } else {
        (
            0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32,
        )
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
    let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
    let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
    let sfb = sb as u32;
    let b0 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x0, qsc), scale_finite(x1, qsc))
        as u32)
        | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x2, qsc), scale_finite(x3, qsc)) as u32)
            << 16);
    let b1 = (super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x4, qsc), scale_finite(x5, qsc))
        as u32)
        | ((super::prompt_mma::pm_cvt_e4m3x2(scale_finite(x6, qsc), scale_finite(x7, qsc)) as u32)
            << 16);
    (b0, b1, sfb)
}

/// Cache-streaming 4 B global load (`ld.global.cs.u32`) for coalesced 4-byte scale words.
#[inline(always)]
unsafe fn qsa_ld_cs_u32(p: *const u32) -> u32 {
    let a: u32;
    ptx_asm!(
        "ld.global.cs.u32 %0, [%1];",
        out("=r") a,
        in("l") p,
    );
    a
}

#[inline(always)]
fn qsa_ue8m0_to_f32_u32(sb: u32) -> f32 {
    if sb == 0 {
        f32::from_bits(1u32 << 22)
    } else if sb >= 255 {
        0.0f32
    } else {
        f32::from_bits(sb << 23)
    }
}

#[inline(always)]
fn qsa_ue8m0_to_f32(sb: u8) -> f32 {
    qsa_ue8m0_to_f32_u32(sb as u32)
}

#[inline(always)]
unsafe fn qsa_sts_u32_s(saddr: u32, v: u32) {
    ptx_asm!(
        "st.shared.u32 [%0], %1;",
        in("r") saddr,
        in("r") v,
        clobber("memory"),
    );
}

#[inline(always)]
unsafe fn qsa_lds_u32_s(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr);
    v
}

#[inline(always)]
unsafe fn qsa_lds_u32_off4_s(saddr: u32) -> u32 {
    let v: u32;
    ptx_asm!("ld.shared.u32 %0, [%1+4];", out("=r") v, in("r") saddr);
    v
}

/// Immediate-offset `16 B` `.shared` load (`LDS.128`) for 4-token-packed E4M3 activations
/// (`[kc: 5][j: 8][band: 2][sl: 16][tok_in_band: 4]`, `0`-way bank conflict across `sl=0..7`/`8..15`).
#[inline(always)]
unsafe fn qsa_lds_v4_u32_off<const OFF: u32>(saddr: u32) -> (u32, u32, u32, u32) {
    let (a, b, c, d): (u32, u32, u32, u32);
    match OFF {
        0 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        256 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+256];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        512 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+512];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        768 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+768];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        1024 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        1280 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1280];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        1536 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1536];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        1792 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1792];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        2048 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        2304 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2304];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        2560 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2560];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        2816 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2816];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        3072 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+3072];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        3328 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+3328];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        3584 => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+3584];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
        _ => ptx_asm!("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+3840];", out("=r") a, out("=r") b, out("=r") c, out("=r") d, in("r") saddr),
    }
    (a, b, c, d)
}

/// Immediate-offset `4 B` `.shared` load (`LDS.32`) at `TOK * 2560` B for packed E4M3 activations.
#[inline(always)]
unsafe fn qsa_lds_u32_tok<const TOK: u32>(saddr: u32) -> u32 {
    let v: u32;
    match TOK {
        0 => ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr),
        1 => ptx_asm!("ld.shared.u32 %0, [%1+2560];", out("=r") v, in("r") saddr),
        2 => ptx_asm!("ld.shared.u32 %0, [%1+5120];", out("=r") v, in("r") saddr),
        3 => ptx_asm!("ld.shared.u32 %0, [%1+7680];", out("=r") v, in("r") saddr),
        4 => ptx_asm!("ld.shared.u32 %0, [%1+10240];", out("=r") v, in("r") saddr),
        5 => ptx_asm!("ld.shared.u32 %0, [%1+12800];", out("=r") v, in("r") saddr),
        6 => ptx_asm!("ld.shared.u32 %0, [%1+15360];", out("=r") v, in("r") saddr),
        _ => ptx_asm!("ld.shared.u32 %0, [%1+17920];", out("=r") v, in("r") saddr),
    }
    v
}

/// Immediate-offset `4 B` `.shared` load (`LDS.32`) at `TOK * 80` B for packed UE8M0 scales.
#[inline(always)]
unsafe fn qsa_lds_u32_xs_tok<const TOK: u32>(saddr: u32) -> u32 {
    let v: u32;
    match TOK {
        0 => ptx_asm!("ld.shared.u32 %0, [%1];", out("=r") v, in("r") saddr),
        1 => ptx_asm!("ld.shared.u32 %0, [%1+80];", out("=r") v, in("r") saddr),
        2 => ptx_asm!("ld.shared.u32 %0, [%1+160];", out("=r") v, in("r") saddr),
        3 => ptx_asm!("ld.shared.u32 %0, [%1+240];", out("=r") v, in("r") saddr),
        4 => ptx_asm!("ld.shared.u32 %0, [%1+320];", out("=r") v, in("r") saddr),
        5 => ptx_asm!("ld.shared.u32 %0, [%1+400];", out("=r") v, in("r") saddr),
        6 => ptx_asm!("ld.shared.u32 %0, [%1+480];", out("=r") v, in("r") saddr),
        _ => ptx_asm!("ld.shared.u32 %0, [%1+560];", out("=r") v, in("r") saddr),
    }
    v
}

/// Immediate-offset `16 B` `.shared` load (`LDS.128`) avoiding `7` `IADD3` offset adds per `1 KB`.
#[inline(always)]
unsafe fn qsa_lds_v4_off<const OFF: u32>(saddr: u32) -> (f32, f32, f32, f32) {
    let (a, b, c, d): (f32, f32, f32, f32);
    match OFF {
        0 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        256 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+256];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        512 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+512];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        768 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+768];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        1024 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1024];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        1280 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1280];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        1536 => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1536];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
        _ => ptx_asm!(
            "ld.shared.v4.f32 {%0,%1,%2,%3}, [%4+1792];",
            out("=f") a,
            out("=f") b,
            out("=f") c,
            out("=f") d,
            in("r") saddr,
        ),
    }
    (a, b, c, d)
}

/// Hardware Blackwell E4M3x4 -> F32x4 unpack (`cvt.rn.f16x2.e4m3x2` + `cvt.f32.f16`).
/// Compliant MXFP8 weights saturate at `0x7E`/`0xFE` (`<= 448.0`), matching `mma.sync...e4m3`
/// directly with zero SWAR NaN-clamp overhead.
#[inline(always)]
unsafe fn qsa_e4m3x4_to_f32x4_hw(four: u32) -> (f32, f32, f32, f32) {
    let a: u32;
    let b: u32;
    let c: u32;
    let d: u32;
    ptx_asm!(
        "{ .reg .b16 %%hlo, %%hhi, %%h0, %%h1, %%h2, %%h3; \
           .reg .b32 %%f2a, %%f2b; \
           .reg .f32 %%fa, %%fb, %%fc, %%fd; \
           mov.b32 {%%hlo, %%hhi}, %4; \
           cvt.rn.f16x2.e4m3x2 %%f2a, %%hlo; \
           cvt.rn.f16x2.e4m3x2 %%f2b, %%hhi; \
           mov.b32 {%%h0, %%h1}, %%f2a; \
           mov.b32 {%%h2, %%h3}, %%f2b; \
           cvt.f32.f16 %%fa, %%h0; \
           cvt.f32.f16 %%fb, %%h1; \
           cvt.f32.f16 %%fc, %%h2; \
           cvt.f32.f16 %%fd, %%h3; \
           mov.b32 %0, %%fa; \
           mov.b32 %1, %%fb; \
           mov.b32 %2, %%fc; \
           mov.b32 %3, %%fd; }",
        out("=r") a,
        out("=r") b,
        out("=r") c,
        out("=r") d,
        in("r") four,
    );
    (
        f32::from_bits(a),
        f32::from_bits(b),
        f32::from_bits(c),
        f32::from_bits(d),
    )
}

/// Dual-row-pair unscaled `32`-element E4M3 x FP32 dot product against transposed SMEM `d_cur`:
/// amortizes each `0`-way bank-conflict immediate-offset `LDS.128` across both weight
/// blocks `wa` and `wb` (`2.0x` `LDS.128` reduction: `4` `LDS.128` per `1 KB`), with
/// hardware `e4m3x4 -> f32x4` unpack and dual-accumulator `fma.rn.f32` ILP.
/// Returns `(a_lo + a_hi, b_lo + b_hi)` so callers fold `scl.mul_add(d, acc)` identically.
#[inline(always)]
unsafe fn qsa_dot32_pair_e4m3_transposed(
    wa: (u32, u32, u32, u32, u32, u32, u32, u32),
    wb: (u32, u32, u32, u32, u32, u32, u32, u32),
    xb_s: u32,
) -> (f32, f32) {
    let (x0, x1, x2, x3) = qsa_lds_v4_off::<0>(xb_s);
    let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw(wa.0);
    let mut a_lo = f0 * x0;
    let mut a_hi = f1 * x1;
    a_lo = f2.mul_add(x2, a_lo);
    a_hi = f3.mul_add(x3, a_hi);
    let (g0, g1, g2, g3) = qsa_e4m3x4_to_f32x4_hw(wb.0);
    let mut b_lo = g0 * x0;
    let mut b_hi = g1 * x1;
    b_lo = g2.mul_add(x2, b_lo);
    b_hi = g3.mul_add(x3, b_hi);

    macro_rules! step_pair {
        ($off:literal, $wa_w:expr, $wb_w:expr) => {{
            let (x0, x1, x2, x3) = qsa_lds_v4_off::<$off>(xb_s);
            let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw($wa_w);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
            let (g0, g1, g2, g3) = qsa_e4m3x4_to_f32x4_hw($wb_w);
            b_lo = g0.mul_add(x0, b_lo);
            b_hi = g1.mul_add(x1, b_hi);
            b_lo = g2.mul_add(x2, b_lo);
            b_hi = g3.mul_add(x3, b_hi);
        }};
    }
    step_pair!(256, wa.1, wb.1);
    step_pair!(512, wa.2, wb.2);
    step_pair!(768, wa.3, wb.3);
    step_pair!(1024, wa.4, wb.4);
    step_pair!(1280, wa.5, wb.5);
    step_pair!(1536, wa.6, wb.6);
    step_pair!(1792, wa.7, wb.7);
    (a_lo + a_hi, b_lo + b_hi)
}

/// Single-row-pair unscaled `32`-element E4M3 x FP32 dot product, bit-identical to
/// `qsa_dot32_pair_e4m3_transposed` (`a_lo + a_hi`).
#[inline(always)]
unsafe fn qsa_dot32_single_e4m3_transposed(
    wa: (u32, u32, u32, u32, u32, u32, u32, u32),
    xb_s: u32,
) -> f32 {
    let (x0, x1, x2, x3) = qsa_lds_v4_off::<0>(xb_s);
    let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw(wa.0);
    let mut a_lo = f0 * x0;
    let mut a_hi = f1 * x1;
    a_lo = f2.mul_add(x2, a_lo);
    a_hi = f3.mul_add(x3, a_hi);

    macro_rules! step_single {
        ($off:literal, $wa_w:expr) => {{
            let (x0, x1, x2, x3) = qsa_lds_v4_off::<$off>(xb_s);
            let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw($wa_w);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
        }};
    }
    step_single!(256, wa.1);
    step_single!(512, wa.2);
    step_single!(768, wa.3);
    step_single!(1024, wa.4);
    step_single!(1280, wa.5);
    step_single!(1536, wa.6);
    step_single!(1792, wa.7);
    a_lo + a_hi
}

/// Raw-`u64` dual-row-pair `32`-element E4M3 x FP32 dot product directly consuming `w_ldg_v4_u64`
/// (`LDG.256`) register quads without eager `mov.b64` unpacks (`0` `LDG.256 -> MOV` scoreboard
/// stalls, strict 0-ULP parity with `qsa_dot32_pair_e4m3_transposed`).
#[inline(always)]
unsafe fn qsa_dot32_pair_e4m3_transposed_u64(
    wa: (u64, u64, u64, u64),
    wb: (u64, u64, u64, u64),
    xb_s: u32,
) -> (f32, f32) {
    let (x0, x1, x2, x3) = qsa_lds_v4_off::<0>(xb_s);
    let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw(wa.0 as u32);
    let mut a_lo = f0 * x0;
    let mut a_hi = f1 * x1;
    a_lo = f2.mul_add(x2, a_lo);
    a_hi = f3.mul_add(x3, a_hi);
    let (g0, g1, g2, g3) = qsa_e4m3x4_to_f32x4_hw(wb.0 as u32);
    let mut b_lo = g0 * x0;
    let mut b_hi = g1 * x1;
    b_lo = g2.mul_add(x2, b_lo);
    b_hi = g3.mul_add(x3, b_hi);

    macro_rules! step_pair_u64 {
        ($off:literal, $wa_w:expr, $wb_w:expr) => {{
            let (x0, x1, x2, x3) = qsa_lds_v4_off::<$off>(xb_s);
            let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw($wa_w);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
            let (g0, g1, g2, g3) = qsa_e4m3x4_to_f32x4_hw($wb_w);
            b_lo = g0.mul_add(x0, b_lo);
            b_hi = g1.mul_add(x1, b_hi);
            b_lo = g2.mul_add(x2, b_lo);
            b_hi = g3.mul_add(x3, b_hi);
        }};
    }
    step_pair_u64!(256, (wa.0 >> 32) as u32, (wb.0 >> 32) as u32);
    step_pair_u64!(512, wa.1 as u32, wb.1 as u32);
    step_pair_u64!(768, (wa.1 >> 32) as u32, (wb.1 >> 32) as u32);
    step_pair_u64!(1024, wa.2 as u32, wb.2 as u32);
    step_pair_u64!(1280, (wa.2 >> 32) as u32, (wb.2 >> 32) as u32);
    step_pair_u64!(1536, wa.3 as u32, wb.3 as u32);
    step_pair_u64!(1792, (wa.3 >> 32) as u32, (wb.3 >> 32) as u32);
    (a_lo + a_hi, b_lo + b_hi)
}

/// Raw-`u64` single-row-pair `32`-element E4M3 x FP32 dot product directly consuming
/// `w_ldg_v4_u64` (`LDG.256`) register quads (`0` `LDG.256 -> MOV` stalls, strict 0-ULP parity
/// with `qsa_dot32_single_e4m3_transposed`).
#[inline(always)]
unsafe fn qsa_dot32_single_e4m3_transposed_u64(
    wa: (u64, u64, u64, u64),
    xb_s: u32,
) -> f32 {
    let (x0, x1, x2, x3) = qsa_lds_v4_off::<0>(xb_s);
    let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw(wa.0 as u32);
    let mut a_lo = f0 * x0;
    let mut a_hi = f1 * x1;
    a_lo = f2.mul_add(x2, a_lo);
    a_hi = f3.mul_add(x3, a_hi);

    macro_rules! step_single_u64 {
        ($off:literal, $wa_w:expr) => {{
            let (x0, x1, x2, x3) = qsa_lds_v4_off::<$off>(xb_s);
            let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw($wa_w);
            a_lo = f0.mul_add(x0, a_lo);
            a_hi = f1.mul_add(x1, a_hi);
            a_lo = f2.mul_add(x2, a_lo);
            a_hi = f3.mul_add(x3, a_hi);
        }};
    }
    step_single_u64!(256, (wa.0 >> 32) as u32);
    step_single_u64!(512, wa.1 as u32);
    step_single_u64!(768, (wa.1 >> 32) as u32);
    step_single_u64!(1024, wa.2 as u32);
    step_single_u64!(1280, (wa.2 >> 32) as u32);
    step_single_u64!(1536, wa.3 as u32);
    step_single_u64!(1792, (wa.3 >> 32) as u32);
    a_lo + a_hi
}

/// Stages E4M3xUE8M0-quantized `d_cur[0..2560]` into transposed v4 SMEM `[0..2560)` + CTA barrier
/// (matches `qsa_mxfp8_pre_376_n8` / `stage_parity_p3_qsa_376` bit-for-bit).
#[inline(always)]
unsafe fn stage_qsa_x_e4m3_transposed(args: u64, x_sh_s: u32, tid_u: u32) {
    let x = *((args + (A_X as u64) * 8) as *const u64) as *const f32;
    let lane_st = tid_u & 31;
    let mut g = tid_u >> 5;
    while g < 80 {
        let v = *x.add((g as usize) * 32 + lane_st as usize);
        let av_bits = v.to_bits() & 0x7FFF_FFFF;
        let amax = f32::from_bits(super::redux_max_u32(if av_bits >= 0x7F80_0000 {
            0u32
        } else {
            av_bits
        }));
        let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
        let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
        let sv = scale_finite(v, qsc);
        let nb = warp::shuffle_xor_f32(sv, 1);
        let p2 = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
        let (d0, d1) = super::cvt_e4m3x2_f32(p2);
        let ds = qsa_ue8m0_to_f32(sb);
        let q0 = d0 * ds;
        let q1 = d1 * ds;
        let q2 = warp::shuffle_xor_f32(q0, 2);
        let q3 = warp::shuffle_xor_f32(q1, 2);
        if (lane_st & 3) == 0 {
            let kc_st = g >> 4;
            let sl_st = g & 15;
            let q_st = lane_st >> 2;
            let dst_off = ((kc_st << 9) | (q_st << 6) | (sl_st << 2)) << 2;
            super::sts_v4_f32_s(x_sh_s + dst_off, q0, q1, q2, q3);
        }
        g += 8;
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
}

/// 4-way interleaved warp butterfly reduction matching `warp::reduce_sum_f32` tree order.
#[inline(always)]
unsafe fn qsa_warp_reduce4_sum_f32(
    mut a0: f32,
    mut a1: f32,
    mut a2: f32,
    mut a3: f32,
) -> (f32, f32, f32, f32) {
    a0 += warp::shuffle_xor_f32(a0, 16);
    a1 += warp::shuffle_xor_f32(a1, 16);
    a2 += warp::shuffle_xor_f32(a2, 16);
    a3 += warp::shuffle_xor_f32(a3, 16);
    a0 += warp::shuffle_xor_f32(a0, 8);
    a1 += warp::shuffle_xor_f32(a1, 8);
    a2 += warp::shuffle_xor_f32(a2, 8);
    a3 += warp::shuffle_xor_f32(a3, 8);
    a0 += warp::shuffle_xor_f32(a0, 4);
    a1 += warp::shuffle_xor_f32(a1, 4);
    a2 += warp::shuffle_xor_f32(a2, 4);
    a3 += warp::shuffle_xor_f32(a3, 4);
    a0 += warp::shuffle_xor_f32(a0, 2);
    a1 += warp::shuffle_xor_f32(a1, 2);
    a2 += warp::shuffle_xor_f32(a2, 2);
    a3 += warp::shuffle_xor_f32(a3, 2);
    a0 += warp::shuffle_xor_f32(a0, 1);
    a1 += warp::shuffle_xor_f32(a1, 1);
    a2 += warp::shuffle_xor_f32(a2, 1);
    a3 += warp::shuffle_xor_f32(a3, 1);
    (a0, a1, a2, a3)
}

/// 2-way interleaved warp butterfly reduction matching `warp::reduce_sum_f32` tree order.
#[inline(always)]
unsafe fn qsa_warp_reduce2_sum_f32(mut a0: f32, mut a1: f32) -> (f32, f32) {
    a0 += warp::shuffle_xor_f32(a0, 16);
    a1 += warp::shuffle_xor_f32(a1, 16);
    a0 += warp::shuffle_xor_f32(a0, 8);
    a1 += warp::shuffle_xor_f32(a1, 8);
    a0 += warp::shuffle_xor_f32(a0, 4);
    a1 += warp::shuffle_xor_f32(a1, 4);
    a0 += warp::shuffle_xor_f32(a0, 2);
    a1 += warp::shuffle_xor_f32(a1, 2);
    a0 += warp::shuffle_xor_f32(a0, 1);
    a1 += warp::shuffle_xor_f32(a1, 1);
    (a0, a1)
}

/// Loads `32 B` (`8 x u32`) via `LDG.256` (`w_ldg_v8`) when 32-B aligned, else 2 x `LDG.128`.
#[inline(always)]
unsafe fn qsa_load_w32(
    wp: *const u8,
    w_aligned32: bool,
) -> (u32, u32, u32, u32, u32, u32, u32, u32) {
    if w_aligned32 {
        nc_ldg_v8_u32(wp as *const u32)
    } else {
        let (a0, a1, a2, a3) = super::nc_ldg_v4_u32(wp as *const u32);
        let (a4, a5, a6, a7) = super::nc_ldg_v4_u32(wp.add(16) as *const u32);
        (a0, a1, a2, a3, a4, a5, a6, a7)
    }
}

#[inline(always)]
unsafe fn qsa_store_quad(args: u64, merged: bool, g_quad: u32, s0: f32, s1: f32, s2: f32, s3: f32) {
    const Q_QUADS: u32 = M_ROWS as u32 / 4; // 3072
    const KV_QUADS: u32 = M_ROWS_KV as u32 / 4; // 128
    let (out_p, r) = if !merged || g_quad < Q_QUADS {
        (
            *((args + (A_OUT as u64) * 8) as *const u64) as *mut f32,
            (g_quad << 2) as usize,
        )
    } else if g_quad < Q_QUADS + KV_QUADS {
        (
            *((args + (KV_KO_SLOT as u64) * 8) as *const u64) as *mut f32,
            ((g_quad - Q_QUADS) << 2) as usize,
        )
    } else {
        (
            *((args + (KV_VO_SLOT as u64) * 8) as *const u64) as *mut f32,
            ((g_quad - Q_QUADS - KV_QUADS) << 2) as usize,
        )
    };
    let dst = out_p.add(r);
    if ((dst as usize) & 15) == 0 {
        super::st_v4_f32(dst, s0, s1, s2, s3);
    } else {
        *dst = s0;
        *dst.add(1) = s1;
        *dst.add(2) = s2;
        *dst.add(3) = s3;
    }
}

#[inline(always)]
unsafe fn qsa_store_pair(args: u64, merged: bool, g_pair: u32, s0: f32, s1: f32) {
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    let (out_p, r) = if !merged || g_pair < Q_PAIRS {
        (
            *((args + (A_OUT as u64) * 8) as *const u64) as *mut f32,
            (g_pair << 1) as usize,
        )
    } else if g_pair < Q_PAIRS + KV_PAIRS {
        (
            *((args + (KV_KO_SLOT as u64) * 8) as *const u64) as *mut f32,
            ((g_pair - Q_PAIRS) << 1) as usize,
        )
    } else {
        (
            *((args + (KV_VO_SLOT as u64) * 8) as *const u64) as *mut f32,
            ((g_pair - Q_PAIRS - KV_PAIRS) << 1) as usize,
        )
    };
    let dst = out_p.add(r);
    *dst = s0;
    *dst.add(1) = s1;
}

/// Stage-4 `376`-CTA whole-quad + tail whole-pair `Depth=4` `w_ldg_v8` (`LDG.256`, `4 KB/warp`
/// = `64 KB/SM` in flight) E4M3×UE8M0-`x` MXFP8 decode (`M = 1`, `K = 2560`):
/// - Strictly preserves `#1393`'s E4M3×UE8M0-quantized `d_cur[0..2560]` (`10,240 B`) transposed
///   SMEM staging (`0`-way bank-conflict `LDS.128`).
/// - Eliminates ALL cross-warp `sh_fix` splits, `sh_fix` SMEM (`2,560`w vs `2,640`w), and
///   post-loop `bar.sync`: Wave 1 runs full 8-warp waves of whole 4-row quads (`2x` `LDS.128`
///   amortization, unrolled 5-step `Depth=4` ping-pong, coalesced `.cs` `u32` scale loads, `0`
///   inner `step_pf!` branches), and Wave 2 runs remaining `0..2` tail pairs (`1` pair/warp at
///   `Depth=4`, `4 KB/warp` in flight) with bit-identical `qsa_dot32_single_e4m3_transposed` +
///   `scl.mul_add(d, acc)` -> strict 0-ULP parity with `qsa_mxfp8_pre_376_n8`.
#[inline(always)]
unsafe fn qsa_mxfp8_decode_376(
    wt: u64,
    args: u64,
    l: u32,
    bx: usize,
    tid: usize,
    sh0: *mut f32,
    wq: *const u8,
    wk: *const u8,
    wv: *const u8,
    merged: bool,
) {
    const SH_DEC_WORDS: usize = 2560; // 10,240 B (0 sh_fix words)
    const Q_QUADS: u32 = M_ROWS as u32 / 4; // 3072
    const KV_QUADS: u32 = M_ROWS_KV as u32 / 4; // 128
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    const _: () = assert!(
        K_DIM == 2560
            && (M_ROWS as usize) % 4 == 0
            && M_ROWS_KV % 4 == 0
            && SH_DEC_WORDS <= super::fused::ARENA_W_QSA_Q.1
            && SH_DEC_WORDS <= super::fused::ARENA_WIRED_MAX,
        "qsa_q Stage-4 decode SMEM (sh_x[2560]) & quad/pair geometry drifted"
    );
    let mut wt_u = wt;
    let mut args_u = args;
    let mut l_u = l;
    let mut bx_u = bx as u32;
    let mut tid_u = tid as u32;
    let mut wq_u = wq as u64;
    let mut wk_u = wk as u64;
    let mut wv_u = wv as u64;
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") l_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") wq_u,
        inout("+l") wk_u,
        inout("+l") wv_u,
        clobber("memory"),
    );
    let wt = wt_u;
    let args = args_u;
    let l = l_u;
    let wq = wq_u as *const u8;
    let wk = wk_u as *const u8;
    let wv = wv_u as *const u8;

    let total_quads: u32 = if merged {
        Q_QUADS + 2 * KV_QUADS // 3328
    } else {
        Q_QUADS // 3072
    };
    let active_ctas = if total_quads < FUSED_CTAS as u32 {
        total_quads
    } else {
        FUSED_CTAS as u32
    };
    if bx_u >= active_ctas {
        return;
    }

    let x_sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let q_s = (bx_u * total_quads) / active_ctas;
    let q_e = ((bx_u + 1) * total_quads) / active_ctas;
    let n_quads = q_e - q_s;

    let w_aligned32 = (((wq as usize)
        | (if merged {
            (wk as usize) | (wv as usize)
        } else {
            0
        }))
        & 31)
        == 0;

    let lane = tid_u & 31;
    let wy = tid_u >> 5;
    let half = lane >> 4;
    let sl = lane & 15;
    let sl_off_s = x_sh_s + (sl << 4);
    let sc_sh = (lane & 3) << 3;
    let s_quad_off = if lane < 8 {
        (lane << 2) as usize
    } else if lane < 16 {
        (160 + ((lane - 8) << 2)) as usize
    } else {
        0usize
    };
    let wt_base = wt + (l as usize * WT_STRIDE * 8) as u64;

    if w_aligned32 && n_quads >= 8 {
        // Stage-6 (#1526 Rank #3): 100% of production 376 CTAs (`n_quads in 8..=9`, 32B aligned).
        // Unconditionally pre-issue Wave 1's opening `4 x w_ldg_v4_u64` (`64 KB/SM`) + scales
        // BEFORE E4M3 `x` staging + `bar.sync 0, 256`, then run pure-SSA unrolled 5-step
        // ping-pong (`0` `LDG.256 -> MOV` PHI-copy stalls, `0`-ULP identical to Verify).
        let gq0 = q_s + wy;
        let (tw0, tsc0, mat_q0) = if !merged || gq0 < Q_QUADS {
            let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
            (wq, sq, gq0)
        } else if gq0 < Q_QUADS + KV_QUADS {
            let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
            (wk, sk, gq0 - Q_QUADS)
        } else {
            let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
            (wv, sv, gq0 - Q_QUADS - KV_QUADS)
        };
        let w_ptr0 = tw0.add(mat_q0 as usize * 10240 + (lane * 32) as usize);
        let s_ptr0 = tsc0.add(mat_q0 as usize * 320 + s_quad_off);

        let w0a = super::w_ldg_v4_u64(w_ptr0 as *const u32);
        let sc0 = if lane < 16 {
            qsa_ld_cs_u32(s_ptr0 as *const u32)
        } else {
            0u32
        };
        let w0b = super::w_ldg_v4_u64(w_ptr0.add(5120) as *const u32);

        let w1a = super::w_ldg_v4_u64(w_ptr0.add(1024) as *const u32);
        let sc1 = if lane < 16 {
            qsa_ld_cs_u32(s_ptr0.add(32) as *const u32)
        } else {
            0u32
        };
        let w1b = super::w_ldg_v4_u64(w_ptr0.add(6144) as *const u32);
        // Deepen L2 lookahead across `kb = 2, 3` weights + remaining UE8M0 scales under `x` staging.
        if (lane & 3) == 0 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(2048));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(7168));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(3072));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(8192));
        }
        if lane == 0 || lane == 8 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr0.add(64));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr0.add(128));
        }

        // Overlap `64 KB/SM` opening weight `LDG.256` flight with `x` E4M3 quantization + barrier.
        stage_qsa_x_e4m3_transposed(args, x_sh_s, tid_u);

        let mut acc_a0 = 0.0f32;
        let mut acc_a1 = 0.0f32;
        let mut acc_b0 = 0.0f32;
        let mut acc_b1 = 0.0f32;

        // Step 0 (`kb = 0`): `kc = half` (`0` or `1`), unconditionally `acc_a0`/`acc_b0`.
        let (w2a, sc2, w2b) = {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc0, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let (da, db) =
                qsa_dot32_pair_e4m3_transposed_u64(w0a, w0b, sl_off_s + (half << 11));
            let na = super::w_ldg_v4_u64(w_ptr0.add(2048) as *const u32);
            let ns = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add(64) as *const u32)
            } else {
                0u32
            };
            let nb = super::w_ldg_v4_u64(w_ptr0.add(7168) as *const u32);
            if (lane & 3) == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(4096));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(9216));
            }
            acc_a0 = scl_a.mul_add(da, acc_a0);
            acc_b0 = scl_b.mul_add(db, acc_b0);
            (na, ns, nb)
        };
        // Step 1 (`kb = 1`): `kc = 2 + half` (`2` or `3`), unconditionally `acc_a0`/`acc_b0`.
        let (w3a, sc3, w3b) = {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc1, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let (da, db) =
                qsa_dot32_pair_e4m3_transposed_u64(w1a, w1b, sl_off_s + ((2 + half) << 11));
            let na = super::w_ldg_v4_u64(w_ptr0.add(3072) as *const u32);
            let ns = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add(96) as *const u32)
            } else {
                0u32
            };
            let nb = super::w_ldg_v4_u64(w_ptr0.add(8192) as *const u32);
            acc_a0 = scl_a.mul_add(da, acc_a0);
            acc_b0 = scl_b.mul_add(db, acc_b0);
            (na, ns, nb)
        };
        // Step 2 (`kb = 2`): `half == 0` -> `kc = 4, acc_a0/b0`; `half == 1` -> `kc = 0, acc_a1/b1`.
        let (w4a, sc4, w4b) = {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc2, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let kc = if half == 0 { 4u32 } else { 0u32 };
            let (da, db) = qsa_dot32_pair_e4m3_transposed_u64(w2a, w2b, sl_off_s + (kc << 11));
            let na = super::w_ldg_v4_u64(w_ptr0.add(4096) as *const u32);
            let ns = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add(128) as *const u32)
            } else {
                0u32
            };
            let nb = super::w_ldg_v4_u64(w_ptr0.add(9216) as *const u32);
            if half == 0 {
                acc_a0 = scl_a.mul_add(da, acc_a0);
                acc_b0 = scl_b.mul_add(db, acc_b0);
            } else {
                acc_a1 = scl_a.mul_add(da, acc_a1);
                acc_b1 = scl_b.mul_add(db, acc_b1);
            }
            (na, ns, nb)
        };
        // Step 3 (`kb = 3`): `kc = 1 + half` (`1` or `2`), unconditionally `acc_a1`/`acc_b1`.
        {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc3, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let (da, db) =
                qsa_dot32_pair_e4m3_transposed_u64(w3a, w3b, sl_off_s + ((1 + half) << 11));
            acc_a1 = scl_a.mul_add(da, acc_a1);
            acc_b1 = scl_b.mul_add(db, acc_b1);
            // Lowest-GPR point (`w3a/w3b` dead): pre-warm Wave-2 tail pair weights + scales into L2.
            if n_quads == 9 && wy < 2 && (lane & 3) == 0 {
                let gp_t = ((q_s + 8) << 1) + wy;
                let (tw_t, tsc_t, mp_t) = if !merged || gp_t < Q_PAIRS {
                    let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                    (wq, sq, gp_t)
                } else if gp_t < Q_PAIRS + KV_PAIRS {
                    let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                    (wk, sk, gp_t - Q_PAIRS)
                } else {
                    let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                    (wv, sv, gp_t - Q_PAIRS - KV_PAIRS)
                };
                let wp_t = tw_t.add(mp_t as usize * 5120 + (lane * 32) as usize);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t.add(1024));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t.add(2048));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t.add(3072));
                if lane == 0 {
                    let sp_t = tsc_t.add(mp_t as usize * 160);
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") sp_t);
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") sp_t.add(128));
                }
            }
        }
        // Step 4 (`kb = 4`): `kc = 3 + half` (`3` or `4`), unconditionally `acc_a1`/`acc_b1`.
        {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc4, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let (da, db) =
                qsa_dot32_pair_e4m3_transposed_u64(w4a, w4b, sl_off_s + ((3 + half) << 11));
            acc_a1 = scl_a.mul_add(da, acc_a1);
            acc_b1 = scl_b.mul_add(db, acc_b1);
        }

        let (s_a0, s_a1, s_b0, s_b1) = qsa_warp_reduce4_sum_f32(acc_a0, acc_a1, acc_b0, acc_b1);
        if lane == 0 {
            qsa_store_quad(args, merged, gq0, s_a0, s_a1, s_b0, s_b1);
        }

        // Cold extra full quad waves (`0` iterations on all 376 production CTAs where `n_quads <= 9`).
        let mut q_done = 8u32;
        while q_done + 8 <= n_quads {
            let gq = q_s + q_done + wy;
            let (tw, tsc, mat_q) = if !merged || gq < Q_QUADS {
                let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                (wq, sq, gq)
            } else if gq < Q_QUADS + KV_QUADS {
                let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                (wk, sk, gq - Q_QUADS)
            } else {
                let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                (wv, sv, gq - Q_QUADS - KV_QUADS)
            };
            let w_ptr = tw.add(mat_q as usize * 10240 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_q as usize * 320 + s_quad_off);
            let mut ea0 = 0.0f32;
            let mut ea1 = 0.0f32;
            let mut eb0 = 0.0f32;
            let mut eb1 = 0.0f32;
            let mut kb = 0u32;
            while kb < 5 {
                let wp = w_ptr.add((kb * 1024) as usize);
                let wa = super::w_ldg_v4_u64(wp as *const u32);
                let wb = super::w_ldg_v4_u64(wp.add(5120) as *const u32);
                let sc = if lane < 16 {
                    qsa_ld_cs_u32(s_ptr.add((kb * 32) as usize) as *const u32)
                } else {
                    0u32
                };
                let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc, lane >> 2) >> sc_sh) & 0xFF);
                let scl_b =
                    qsa_ue8m0_to_f32_u32((warp::shuffle(sc, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
                let kc_raw = (kb << 1) + half;
                let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
                let (da, db) =
                    qsa_dot32_pair_e4m3_transposed_u64(wa, wb, sl_off_s + (kc << 11));
                if kc_raw < 5 {
                    ea0 = scl_a.mul_add(da, ea0);
                    eb0 = scl_b.mul_add(db, eb0);
                } else {
                    ea1 = scl_a.mul_add(da, ea1);
                    eb1 = scl_b.mul_add(db, eb1);
                }
                kb += 1;
            }
            let (r_a0, r_a1, r_b0, r_b1) = qsa_warp_reduce4_sum_f32(ea0, ea1, eb0, eb1);
            if lane == 0 {
                qsa_store_quad(args, merged, gq, r_a0, r_a1, r_b0, r_b1);
            }
            q_done += 8;
        }

        // Wave 2: tail whole 2-row pairs (`0` or `2` pairs/CTA -> `2` warps/CTA = `4` warps/SM at
        // `Depth=4`, pure-SSA `w_ldg_v4_u64` -> `0` `LDG.256 -> MOV` stalls).
        let rem_p = (n_quads - q_done) << 1;
        let p_base = (q_s + q_done) << 1;
        let s_pair_off = ((lane & 7) << 2) as usize;
        let mut lp = wy;
        while lp < rem_p {
            let gp = p_base + lp;
            let (tw, tsc, mat_p) = if !merged || gp < Q_PAIRS {
                let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                (wq, sq, gp)
            } else if gp < Q_PAIRS + KV_PAIRS {
                let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                (wk, sk, gp - Q_PAIRS)
            } else {
                let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                (wv, sv, gp - Q_PAIRS - KV_PAIRS)
            };
            let w_ptr = tw.add(mat_p as usize * 5120 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_p as usize * 160 + s_pair_off);

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;

            // Depth=4 single-pair (`4 x w_ldg_v4_u64 = 4 KB/warp` in flight across tail warps).
            let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
            let sc0 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr as *const u32)
            } else {
                0u32
            };
            let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
            let sc1 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr.add(32) as *const u32)
            } else {
                0u32
            };
            let w2 = super::w_ldg_v4_u64(w_ptr.add(2048) as *const u32);
            let sc2 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr.add(64) as *const u32)
            } else {
                0u32
            };
            let w3 = super::w_ldg_v4_u64(w_ptr.add(3072) as *const u32);
            let sc3 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr.add(96) as *const u32)
            } else {
                0u32
            };

            {
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF);
                let da = qsa_dot32_single_e4m3_transposed_u64(w0, sl_off_s + (half << 11));
                acc0 = scl.mul_add(da, acc0);
            }
            let w4 = super::w_ldg_v4_u64(w_ptr.add(4096) as *const u32);
            let sc4 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr.add(128) as *const u32)
            } else {
                0u32
            };
            {
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF);
                let da = qsa_dot32_single_e4m3_transposed_u64(w1, sl_off_s + ((2 + half) << 11));
                acc0 = scl.mul_add(da, acc0);
            }
            {
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF);
                let kc = if half == 0 { 4u32 } else { 0u32 };
                let da = qsa_dot32_single_e4m3_transposed_u64(w2, sl_off_s + (kc << 11));
                if half == 0 {
                    acc0 = scl.mul_add(da, acc0);
                } else {
                    acc1 = scl.mul_add(da, acc1);
                }
            }
            {
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF);
                let da = qsa_dot32_single_e4m3_transposed_u64(w3, sl_off_s + ((1 + half) << 11));
                acc1 = scl.mul_add(da, acc1);
            }
            {
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF);
                let da = qsa_dot32_single_e4m3_transposed_u64(w4, sl_off_s + ((3 + half) << 11));
                acc1 = scl.mul_add(da, acc1);
            }

            let (s0, s1) = qsa_warp_reduce2_sum_f32(acc0, acc1);
            if lane == 0 {
                qsa_store_pair(args, merged, gp, s0, s1);
            }
            lp += 8;
        }
    } else {
        // Fallback path for 16-B-only alignment or synthetic small grids (`n_quads < 8`).
        stage_qsa_x_e4m3_transposed(args, x_sh_s, tid_u);

        let mut q_done = 0u32;
        while q_done + 8 <= n_quads {
            let gq = q_s + q_done + wy;
            let (tw, tsc, mat_q) = if !merged || gq < Q_QUADS {
                let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                (wq, sq, gq)
            } else if gq < Q_QUADS + KV_QUADS {
                let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                (wk, sk, gq - Q_QUADS)
            } else {
                let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                (wv, sv, gq - Q_QUADS - KV_QUADS)
            };
            let w_ptr = tw.add(mat_q as usize * 10240 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_q as usize * 320 + s_quad_off);

            let mut acc_a0 = 0.0f32;
            let mut acc_a1 = 0.0f32;
            let mut acc_b0 = 0.0f32;
            let mut acc_b1 = 0.0f32;

            let mut kb = 0u32;
            while kb < 5 {
                let wp = w_ptr.add((kb * 1024) as usize);
                let wa = qsa_load_w32(wp, w_aligned32);
                let wb = qsa_load_w32(wp.add(5120), w_aligned32);
                let sc = if lane < 16 {
                    qsa_ld_cs_u32(s_ptr.add((kb * 32) as usize) as *const u32)
                } else {
                    0u32
                };
                let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc, lane >> 2) >> sc_sh) & 0xFF);
                let scl_b =
                    qsa_ue8m0_to_f32_u32((warp::shuffle(sc, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
                let kc_raw = (kb << 1) + half;
                let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
                let (da, db) = qsa_dot32_pair_e4m3_transposed(wa, wb, sl_off_s + (kc << 11));
                if kc_raw < 5 {
                    acc_a0 = scl_a.mul_add(da, acc_a0);
                    acc_b0 = scl_b.mul_add(db, acc_b0);
                } else {
                    acc_a1 = scl_a.mul_add(da, acc_a1);
                    acc_b1 = scl_b.mul_add(db, acc_b1);
                }
                kb += 1;
            }

            let (s_a0, s_a1, s_b0, s_b1) = qsa_warp_reduce4_sum_f32(acc_a0, acc_a1, acc_b0, acc_b1);
            if lane == 0 {
                qsa_store_quad(args, merged, gq, s_a0, s_a1, s_b0, s_b1);
            }
            q_done += 8;
        }

        let rem_p = (n_quads - q_done) << 1;
        let p_base = (q_s + q_done) << 1;
        let s_pair_off = ((lane & 7) << 2) as usize;
        let mut lp = wy;
        while lp < rem_p {
            let gp = p_base + lp;
            let (tw, tsc, mat_p) = if !merged || gp < Q_PAIRS {
                let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                (wq, sq, gp)
            } else if gp < Q_PAIRS + KV_PAIRS {
                let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                (wk, sk, gp - Q_PAIRS)
            } else {
                let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                (wv, sv, gp - Q_PAIRS - KV_PAIRS)
            };
            let w_ptr = tw.add(mat_p as usize * 5120 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_p as usize * 160 + s_pair_off);

            let mut acc0 = 0.0f32;
            let mut acc1 = 0.0f32;
            let mut kb = 0u32;
            while kb < 5 {
                let wa = qsa_load_w32(w_ptr.add((kb * 1024) as usize), w_aligned32);
                let sc = if lane < 8 {
                    qsa_ld_cs_u32(s_ptr.add((kb * 32) as usize) as *const u32)
                } else {
                    0u32
                };
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc, lane >> 2) >> sc_sh) & 0xFF);
                let kc_raw = (kb << 1) + half;
                let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
                let da = qsa_dot32_single_e4m3_transposed(wa, sl_off_s + (kc << 11));
                if kc_raw < 5 {
                    acc0 = scl.mul_add(da, acc0);
                } else {
                    acc1 = scl.mul_add(da, acc1);
                }
                kb += 1;
            }
            let (s0, s1) = qsa_warp_reduce2_sum_f32(acc0, acc1);
            if lane == 0 {
                qsa_store_pair(args, merged, gp, s0, s1);
            }
            lp += 8;
        }
    }
}

/// Initializes one token's `(lo, hi)` dual-FMA accumulators at `j = 0` from swizzled E4M3 SMEM,
/// bit-identical to `qsa_dot32_pair_e4m3_transposed`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_init_tok<const TOK: u32>(
    n_rows_u: u32,
    jb_s: u32,
    ds: f32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
    lo: &mut f32,
    hi: &mut f32,
) {
    if TOK < n_rows_u {
        let (x0, x1, x2, x3) = qsa_e4m3x4_to_f32x4_hw(qsa_lds_u32_tok::<TOK>(jb_s));
        let q0 = x0 * ds;
        let q1 = x1 * ds;
        let q2 = x2 * ds;
        let q3 = x3 * ds;
        *lo = f0 * q0;
        *hi = f1 * q1;
        *lo = f2.mul_add(q2, *lo);
        *hi = f3.mul_add(q3, *hi);
    }
}

/// Accumulates one token's `(lo, hi)` dual-FMA accumulators at `j in 1..8`, bit-identical to
/// `qsa_dot32_pair_e4m3_transposed`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_acc_tok<const TOK: u32>(
    n_rows_u: u32,
    jb_s: u32,
    ds: f32,
    f0: f32,
    f1: f32,
    f2: f32,
    f3: f32,
    lo: &mut f32,
    hi: &mut f32,
) {
    if TOK < n_rows_u {
        let (x0, x1, x2, x3) = qsa_e4m3x4_to_f32x4_hw(qsa_lds_u32_tok::<TOK>(jb_s));
        let q0 = x0 * ds;
        let q1 = x1 * ds;
        let q2 = x2 * ds;
        let q3 = x3 * ds;
        *lo = f0.mul_add(q0, *lo);
        *hi = f1.mul_add(q1, *hi);
        *lo = f2.mul_add(q2, *lo);
        *hi = f3.mul_add(q3, *hi);
    }
}

/// Evaluates one 4-token band `(T0..=T3)` against one loaded `32 B` weight vector `w_cur`,
/// unpacking each `w_cur.{0..7}` once across the 4 tokens (`<= 12` temp GPRs, 0-ULP identical
/// to `qsa_dot32_pair_e4m3_transposed` + `scl.mul_add`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_dot_band4<const T0: u32, const T1: u32, const T2: u32, const T3: u32>(
    w_cur: (u32, u32, u32, u32, u32, u32, u32, u32),
    scl: f32,
    kc_raw: u32,
    n_rows_u: u32,
    xs_w_s: u32,
    xs_sh: u32,
    base_even: u32,
    base_odd: u32,
    a00: &mut f32,
    a10: &mut f32,
    a01: &mut f32,
    a11: &mut f32,
    a02: &mut f32,
    a12: &mut f32,
    a03: &mut f32,
    a13: &mut f32,
) {
    let ds0 = if T0 < n_rows_u {
        qsa_ue8m0_to_f32_u32((qsa_lds_u32_xs_tok::<T0>(xs_w_s) >> xs_sh) & 0xFF)
    } else {
        0.0f32
    };
    let ds1 = if T1 < n_rows_u {
        qsa_ue8m0_to_f32_u32((qsa_lds_u32_xs_tok::<T1>(xs_w_s) >> xs_sh) & 0xFF)
    } else {
        0.0f32
    };
    let ds2 = if T2 < n_rows_u {
        qsa_ue8m0_to_f32_u32((qsa_lds_u32_xs_tok::<T2>(xs_w_s) >> xs_sh) & 0xFF)
    } else {
        0.0f32
    };
    let ds3 = if T3 < n_rows_u {
        qsa_ue8m0_to_f32_u32((qsa_lds_u32_xs_tok::<T3>(xs_w_s) >> xs_sh) & 0xFF)
    } else {
        0.0f32
    };
    let mut lo0 = 0.0f32;
    let mut hi0 = 0.0f32;
    let mut lo1 = 0.0f32;
    let mut hi1 = 0.0f32;
    let mut lo2 = 0.0f32;
    let mut hi2 = 0.0f32;
    let mut lo3 = 0.0f32;
    let mut hi3 = 0.0f32;

    {
        let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw(w_cur.0);
        qsa_init_tok::<T0>(n_rows_u, base_even, ds0, f0, f1, f2, f3, &mut lo0, &mut hi0);
        qsa_init_tok::<T1>(n_rows_u, base_even, ds1, f0, f1, f2, f3, &mut lo1, &mut hi1);
        qsa_init_tok::<T2>(n_rows_u, base_even, ds2, f0, f1, f2, f3, &mut lo2, &mut hi2);
        qsa_init_tok::<T3>(n_rows_u, base_even, ds3, f0, f1, f2, f3, &mut lo3, &mut hi3);
    }

    macro_rules! step_j {
        ($w_word:expr, $jb:expr) => {{
            let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw($w_word);
            let jb_s = $jb;
            qsa_acc_tok::<T0>(n_rows_u, jb_s, ds0, f0, f1, f2, f3, &mut lo0, &mut hi0);
            qsa_acc_tok::<T1>(n_rows_u, jb_s, ds1, f0, f1, f2, f3, &mut lo1, &mut hi1);
            qsa_acc_tok::<T2>(n_rows_u, jb_s, ds2, f0, f1, f2, f3, &mut lo2, &mut hi2);
            qsa_acc_tok::<T3>(n_rows_u, jb_s, ds3, f0, f1, f2, f3, &mut lo3, &mut hi3);
        }};
    }
    step_j!(w_cur.1, base_odd);
    step_j!(w_cur.2, base_even + 128);
    step_j!(w_cur.3, base_odd + 128);
    step_j!(w_cur.4, base_even + 256);
    step_j!(w_cur.5, base_odd + 256);
    step_j!(w_cur.6, base_even + 384);
    step_j!(w_cur.7, base_odd + 384);

    if T0 < n_rows_u {
        let d = lo0 + hi0;
        if kc_raw < 5 {
            *a00 = scl.mul_add(d, *a00);
        } else {
            *a10 = scl.mul_add(d, *a10);
        }
    }
    if T1 < n_rows_u {
        let d = lo1 + hi1;
        if kc_raw < 5 {
            *a01 = scl.mul_add(d, *a01);
        } else {
            *a11 = scl.mul_add(d, *a11);
        }
    }
    if T2 < n_rows_u {
        let d = lo2 + hi2;
        if kc_raw < 5 {
            *a02 = scl.mul_add(d, *a02);
        } else {
            *a12 = scl.mul_add(d, *a12);
        }
    }
    if T3 < n_rows_u {
        let d = lo3 + hi3;
        if kc_raw < 5 {
            *a03 = scl.mul_add(d, *a03);
        } else {
            *a13 = scl.mul_add(d, *a13);
        }
    }
}

/// Stage-7E raw-`u64` single-pass 8-token evaluator consuming `w_ldg_v4_u64` (`LDG.256`):
/// - Unpacks each `w_word` (`j in 0..8`) **ONCE** across all `n_rows_u <= 8` tokens (`-50%` weight CVTs).
/// - Reads 4 tokens per `LDS.128` (`0`-way bank conflict, `-75%` `LDS` insns vs `LDS.32`).
/// - Hoists exact power-of-2 UE8M0 `ds` out of `j = 0..8` into `(scl * ds).mul_add(lo + hi, acc)`
///   (`-100%` per-element `x * ds` FMULs = `-256` FMULs/kb, proven `0`-ULP IEEE-754 bit-identical!).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_dot_tok8_u64(
    w_cur: (u64, u64, u64, u64),
    scl: f32,
    kc_raw: u32,
    n_rows_u: u32,
    base_s: u32,
    xs_base_s: u32,
    a00: &mut f32,
    a10: &mut f32,
    a01: &mut f32,
    a11: &mut f32,
    a02: &mut f32,
    a12: &mut f32,
    a03: &mut f32,
    a13: &mut f32,
    a04: &mut f32,
    a14: &mut f32,
    a05: &mut f32,
    a15: &mut f32,
    a06: &mut f32,
    a16: &mut f32,
    a07: &mut f32,
    a17: &mut f32,
) {
    let (mut lo0, mut hi0) = (0.0f32, 0.0f32);
    let (mut lo1, mut hi1) = (0.0f32, 0.0f32);
    let (mut lo2, mut hi2) = (0.0f32, 0.0f32);
    let (mut lo3, mut hi3) = (0.0f32, 0.0f32);
    let (mut lo4, mut hi4) = (0.0f32, 0.0f32);
    let (mut lo5, mut hi5) = (0.0f32, 0.0f32);
    let (mut lo6, mut hi6) = (0.0f32, 0.0f32);
    let (mut lo7, mut hi7) = (0.0f32, 0.0f32);

    macro_rules! init_raw_t {
        ($t:literal, $xw:expr, $f0:expr, $f1:expr, $f2:expr, $f3:expr, $lo:ident, $hi:ident) => {
            if ($t as u32) < n_rows_u {
                let (x0, x1, x2, x3) = qsa_e4m3x4_to_f32x4_hw($xw);
                $lo = $f0 * x0;
                $hi = $f1 * x1;
                $lo = $f2.mul_add(x2, $lo);
                $hi = $f3.mul_add(x3, $hi);
            }
        };
    }
    macro_rules! acc_raw_t {
        ($t:literal, $xw:expr, $f0:expr, $f1:expr, $f2:expr, $f3:expr, $lo:ident, $hi:ident) => {
            if ($t as u32) < n_rows_u {
                let (x0, x1, x2, x3) = qsa_e4m3x4_to_f32x4_hw($xw);
                $lo = $f0.mul_add(x0, $lo);
                $hi = $f1.mul_add(x1, $hi);
                $lo = $f2.mul_add(x2, $lo);
                $hi = $f3.mul_add(x3, $hi);
            }
        };
    }

    // j = 0: initialize (lo, hi) for all live tokens.
    {
        let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw(w_cur.0 as u32);
        let (xw0, xw1, xw2, xw3) = qsa_lds_v4_u32_off::<0>(base_s);
        init_raw_t!(0, xw0, f0, f1, f2, f3, lo0, hi0);
        init_raw_t!(1, xw1, f0, f1, f2, f3, lo1, hi1);
        init_raw_t!(2, xw2, f0, f1, f2, f3, lo2, hi2);
        init_raw_t!(3, xw3, f0, f1, f2, f3, lo3, hi3);
        if n_rows_u > 4 {
            let (xw4, xw5, xw6, xw7) = qsa_lds_v4_u32_off::<256>(base_s);
            init_raw_t!(4, xw4, f0, f1, f2, f3, lo4, hi4);
            init_raw_t!(5, xw5, f0, f1, f2, f3, lo5, hi5);
            init_raw_t!(6, xw6, f0, f1, f2, f3, lo6, hi6);
            init_raw_t!(7, xw7, f0, f1, f2, f3, lo7, hi7);
        }
    }

    macro_rules! step_j_tok8 {
        ($w_word:expr, $off0:literal, $off1:literal) => {{
            let (f0, f1, f2, f3) = qsa_e4m3x4_to_f32x4_hw($w_word);
            let (xw0, xw1, xw2, xw3) = qsa_lds_v4_u32_off::<$off0>(base_s);
            acc_raw_t!(0, xw0, f0, f1, f2, f3, lo0, hi0);
            acc_raw_t!(1, xw1, f0, f1, f2, f3, lo1, hi1);
            acc_raw_t!(2, xw2, f0, f1, f2, f3, lo2, hi2);
            acc_raw_t!(3, xw3, f0, f1, f2, f3, lo3, hi3);
            if n_rows_u > 4 {
                let (xw4, xw5, xw6, xw7) = qsa_lds_v4_u32_off::<$off1>(base_s);
                acc_raw_t!(4, xw4, f0, f1, f2, f3, lo4, hi4);
                acc_raw_t!(5, xw5, f0, f1, f2, f3, lo5, hi5);
                acc_raw_t!(6, xw6, f0, f1, f2, f3, lo6, hi6);
                acc_raw_t!(7, xw7, f0, f1, f2, f3, lo7, hi7);
            }
        }};
    }
    step_j_tok8!((w_cur.0 >> 32) as u32, 512, 768);
    step_j_tok8!(w_cur.1 as u32, 1024, 1280);
    step_j_tok8!((w_cur.1 >> 32) as u32, 1536, 1792);
    step_j_tok8!(w_cur.2 as u32, 2048, 2304);
    step_j_tok8!((w_cur.2 >> 32) as u32, 2560, 2816);
    step_j_tok8!(w_cur.3 as u32, 3072, 3328);
    step_j_tok8!((w_cur.3 >> 32) as u32, 3584, 3840);

    // Fold exact power-of-2 `(scl * ds_t).mul_add(lo_t + hi_t, acc)` after `f0..f3` die.
    macro_rules! fold_tok_ds {
        ($t:literal, $xs_word:expr, $sh:literal, $lo:ident, $hi:ident, $a0:ident, $a1:ident) => {
            if ($t as u32) < n_rows_u {
                let ds = qsa_ue8m0_to_f32_u32(($xs_word >> $sh) & 0xFF);
                let s_eff = scl * ds;
                let d = $lo + $hi;
                if kc_raw < 5 {
                    *$a0 = s_eff.mul_add(d, *$a0);
                } else {
                    *$a1 = s_eff.mul_add(d, *$a1);
                }
            }
        };
    }
    let xs03 = qsa_lds_u32_s(xs_base_s);
    fold_tok_ds!(0, xs03, 0, lo0, hi0, a00, a10);
    fold_tok_ds!(1, xs03, 8, lo1, hi1, a01, a11);
    fold_tok_ds!(2, xs03, 16, lo2, hi2, a02, a12);
    fold_tok_ds!(3, xs03, 24, lo3, hi3, a03, a13);
    if n_rows_u > 4 {
        let xs47 = qsa_lds_u32_off4_s(xs_base_s);
        fold_tok_ds!(4, xs47, 0, lo4, hi4, a04, a14);
        fold_tok_ds!(5, xs47, 8, lo5, hi5, a05, a15);
        fold_tok_ds!(6, xs47, 16, lo6, hi6, a06, a16);
        fold_tok_ds!(7, xs47, 24, lo7, hi7, a07, a17);
    }
}

/// Shared E4M3 + UE8M0 quantization staging of `x[0..n_rows_u, 0..2560]` into 4-token-packed
/// `LDS.128`-aligned SMEM (`[kc: 5][j: 8][band: 2][sl: 16][tok_in_band: 4]`, `20,480 B`) +
/// `[kc: 5][sl: 16][tok: 8]` UE8M0 scales (`640 B`, total `21,120 B <= 24,576 B`) + `bar.sync 0, 256`
/// (`0`-ULP bit-identical to `stage_qsa_x_e4m3_transposed`, `0`-way bank conflict).
#[inline(always)]
unsafe fn stage_qsa_x_e4m3_n8(
    args: u64,
    x_slot: usize,
    n_rows_u: u32,
    x_sh_s: u32,
    sh_xs_u8: *mut u8,
    tid: u32,
) {
    let lane_st = tid & 31;
    let n_tg = n_rows_u * 80;
    let mut tg = tid >> 5;
    while tg < n_tg {
        let tok = tg / 80;
        let g = tg - tok * 80;
        let x_row = ap_row::<f32>(args, x_slot, tok, (K_DIM as u64) * 4) as *const f32;
        let v = *x_row.add((g as usize) * 32 + lane_st as usize);
        let av_bits = v.to_bits() & 0x7FFF_FFFF;
        let amax = f32::from_bits(super::redux_max_u32(if av_bits >= 0x7F80_0000 {
            0u32
        } else {
            av_bits
        }));
        let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
        let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
        let sv = scale_finite(v, qsc);
        let nb = warp::shuffle_xor_f32(sv, 1);
        let p2_raw = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
        let nan_mask = (((p2_raw & 0x7F7F) + 0x0101) & 0x8080) >> 7;
        let p2 = p2_raw ^ nan_mask;
        let p2_hi = warp::shuffle_xor(p2, 2);
        let kc_st = g >> 4;
        let sl_st = g & 15;
        if (lane_st & 3) == 0 {
            let w4 = (p2 & 0xFFFF) | (p2_hi << 16);
            let j_st = lane_st >> 2;
            let band = tok >> 2;
            let t_in = tok & 3;
            let dst_off = (((((kc_st << 3) | j_st) << 5) | (band << 4) | sl_st) << 4) | (t_in << 2);
            qsa_sts_u32_s(x_sh_s + dst_off, w4);
        }
        if lane_st == 0 {
            *sh_xs_u8.add((((kc_st << 4) | sl_st) as usize) * 8 + (tok as usize)) = sb;
        }
        tg += 8;
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
}

/// Stage-4 `0`-ULP Verify / short-prefill (`1 <= n_rows <= 8`) twin of `qsa_mxfp8_decode_376`:
/// - Cooperatively pre-quantizes all `n_rows <= 8` tokens of `x[0..n_rows, 0..2560]` ONCE per CTA
///   into swizzled E4M3 + UE8M0 SMEM (`5,280` words = `21,120 B <= ARENA_W_QSA_Q = 24,576 B`,
///   `1` single `bar.sync 0, 256` in the entire kernel!).
/// - Whole-pair warp ownership (`17..18` pairs/CTA -> `2..3` pairs/warp) using `Depth=2` `w_ldg_v8`
///   (`LDG.256`, `32 KB/SM` in flight) reused across all `n_rows <= 8` tokens via 2×4-token bands
///   (`<= 70` local GPRs, `0/0/0 B` spills).
/// - Deletes ALL `d_qsa_part` global partial writes/reads and `d_qsa_ctr` atomics while matching
///   `qsa_mxfp8_decode_376`'s exact `a_lo`/`a_hi` FMA chain + `scl.mul_add` + `xor 16..1` butterfly
///   -> faster Verify AND strict 0-ULP `Plain == Spec` parity on all `Q, K, V`.
#[inline(always)]
unsafe fn qsa_mxfp8_pre_376_n8(
    wt: u64,
    args: u64,
    l: u32,
    bx_cta: usize,
    tid: usize,
    sh0: *mut f32,
    wq: *const u8,
    wk: *const u8,
    wv: *const u8,
    x_slot: usize,
    out_q_slot: usize,
    out_k_slot: usize,
    out_v_slot: usize,
    _part_slot: usize,
    _ctr_slot: usize,
    n_rows: usize,
    merged: bool,
) {
    const SH_XE_BYTES: usize = 8 * 2560; // 20,480 B (`5,120` words)
    const SH_XS_BYTES: usize = 8 * 80; // 640 B (`160` words)
    const SH_N8_WORDS: usize = (SH_XE_BYTES + SH_XS_BYTES) / 4; // 5,280 words (`21,120 B`)
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    const _: () = assert!(
        SH_N8_WORDS == 5280
            && SH_N8_WORDS <= super::fused::ARENA_W_QSA_Q.1
            && SH_N8_WORDS <= super::fused::ARENA_WIRED_MAX
            && (M_ROWS as usize) % 2 == 0
            && M_ROWS_KV % 2 == 0,
        "qsa_q Stage-4 n8 parity SMEM (5,280 words) & pair geometry must fit ARENA_W_QSA_Q"
    );

    let mut wt_u = wt;
    let mut args_u = args;
    let mut l_u = l;
    let mut bx_u = bx_cta as u32;
    let mut tid_u = tid as u32;
    let mut w_al_u = (((wq as usize)
        | (if merged {
            (wk as usize) | (wv as usize)
        } else {
            0
        }))
        & 31) as u32;
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+r") l_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") w_al_u,
        clobber("memory"),
    );
    let wt = wt_u;
    let args = args_u;
    let l = l_u;
    let bx_cta = bx_u;
    let tid = tid_u;
    let w_aligned32 = w_al_u == 0;

    let total_pairs: u32 = if merged {
        Q_PAIRS + 2 * KV_PAIRS // 6656
    } else {
        Q_PAIRS // 6144
    };
    let active_ctas = if total_pairs < FUSED_CTAS as u32 {
        total_pairs
    } else {
        FUSED_CTAS as u32
    };
    if bx_cta >= active_ctas {
        return;
    }

    let n_rows_u = n_rows as u32;
    let x_sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let sh_xs_u8 = (sh0 as *mut u8).add(SH_XE_BYTES);

    // Stage E4M3 + UE8M0 quantized `x[0..n_rows, 0..2560]` once per CTA (bit-identical to Decode).
    {
        let lane_st = tid & 31;
        let n_tg = n_rows_u * 80;
        let mut tg = tid >> 5;
        while tg < n_tg {
            let tok = tg / 80;
            let g = tg - tok * 80;
            let x_row = ap_row::<f32>(args, x_slot, tok, (K_DIM as u64) * 4) as *const f32;
            let v = *x_row.add((g as usize) * 32 + lane_st as usize);
            let av_bits = v.to_bits() & 0x7FFF_FFFF;
            let amax = f32::from_bits(super::redux_max_u32(if av_bits >= 0x7F80_0000 {
                0u32
            } else {
                av_bits
            }));
            let sb = super::prompt_mma::pm_ue8m0_for_e4m3(amax);
            let qsc = super::prompt_mma::pm_ue8m0_inv(sb);
            let sv = scale_finite(v, qsc);
            let nb = warp::shuffle_xor_f32(sv, 1);
            let p2_raw = super::prompt_mma::pm_cvt_e4m3x2(sv, nb) as u32;
            let nan_mask = (((p2_raw & 0x7F7F) + 0x0101) & 0x8080) >> 7;
            let p2 = p2_raw ^ nan_mask;
            let p2_hi = warp::shuffle_xor(p2, 2);
            if (lane_st & 3) == 0 {
                let w4 = (p2 & 0xFFFF) | (p2_hi << 16);
                let kc_st = g >> 4;
                let sl_st = g & 15;
                let j_st = (lane_st >> 2) ^ (kc_st & 1);
                let dst_off = tok * 2560 + (kc_st << 9) + (j_st << 6) + (sl_st << 2);
                qsa_sts_u32_s(x_sh_s + dst_off, w4);
            }
            if lane_st == 0 {
                *sh_xs_u8.add((tok * 80 + g) as usize) = sb;
            }
            tg += 8;
        }
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    let p_s = (bx_cta * total_pairs) / active_ctas;
    let p_e = ((bx_cta + 1) * total_pairs) / active_ctas;
    let n_pairs = p_e - p_s;

    let lane = tid & 31;
    let wy = tid >> 5;
    let half = lane >> 4;
    let sl = lane & 15;
    let sc_sh = (lane & 3) << 3;
    let xs_sh = (sl & 3) << 3;
    let s_pair_off = ((lane & 7) << 2) as usize;
    let wt_base = wt + (l as usize * WT_STRIDE * 8) as u64;

    let mut lp = wy;
    while lp < n_pairs {
        let gp = p_s + lp;
        let (tw, tsc, mat_p) = if !merged || gp < Q_PAIRS {
            let tw_q = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
            let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
            (tw_q, sq, gp)
        } else if gp < Q_PAIRS + KV_PAIRS {
            let tw_k = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
            let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
            (tw_k, sk, gp - Q_PAIRS)
        } else {
            let tw_v = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;
            let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
            (tw_v, sv, gp - Q_PAIRS - KV_PAIRS)
        };
        let w_ptr = tw.add(mat_p as usize * 5120 + (lane * 32) as usize);
        let s_ptr = tsc.add(mat_p as usize * 160 + s_pair_off);

        let mut acc0_0 = 0.0f32;
        let mut acc1_0 = 0.0f32;
        let mut acc0_1 = 0.0f32;
        let mut acc1_1 = 0.0f32;
        let mut acc0_2 = 0.0f32;
        let mut acc1_2 = 0.0f32;
        let mut acc0_3 = 0.0f32;
        let mut acc1_3 = 0.0f32;
        let mut acc0_4 = 0.0f32;
        let mut acc1_4 = 0.0f32;
        let mut acc0_5 = 0.0f32;
        let mut acc1_5 = 0.0f32;
        let mut acc0_6 = 0.0f32;
        let mut acc1_6 = 0.0f32;
        let mut acc0_7 = 0.0f32;
        let mut acc1_7 = 0.0f32;

        // Depth=2 software-pipelined 5-step pair loop (`2 KB/warp = 32 KB/SM` in flight).
        let mut w_cur = qsa_load_w32(w_ptr, w_aligned32);
        let mut sc_cur = if lane < 8 {
            qsa_ld_cs_u32(s_ptr as *const u32)
        } else {
            0u32
        };

        let mut kb = 0u32;
        while kb < 5 {
            let (w_nxt, sc_nxt) = if kb < 4 {
                let k1 = (kb + 1) as usize;
                let nw = qsa_load_w32(w_ptr.add(k1 * 1024), w_aligned32);
                let nsc = if lane < 8 {
                    qsa_ld_cs_u32(s_ptr.add(k1 * 32) as *const u32)
                } else {
                    0u32
                };
                (nw, nsc)
            } else {
                ((0, 0, 0, 0, 0, 0, 0, 0), 0u32)
            };

            let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc_cur, lane >> 2) >> sc_sh) & 0xFF);
            let kc_raw = (kb << 1) + half;
            let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
            let xs_w_s = x_sh_s + SH_XE_BYTES as u32 + (kc << 4) + (sl & !3);
            let base_e = x_sh_s + (kc << 9) + (sl << 2);
            let sw = kc & 1;
            let base_even = base_e + (sw << 6);
            let base_odd = base_e + ((1 - sw) << 6);

            qsa_dot_band4::<0, 1, 2, 3>(
                w_cur,
                scl,
                kc_raw,
                n_rows_u,
                xs_w_s,
                xs_sh,
                base_even,
                base_odd,
                &mut acc0_0,
                &mut acc1_0,
                &mut acc0_1,
                &mut acc1_1,
                &mut acc0_2,
                &mut acc1_2,
                &mut acc0_3,
                &mut acc1_3,
            );
            if n_rows_u > 4 {
                qsa_dot_band4::<4, 5, 6, 7>(
                    w_cur,
                    scl,
                    kc_raw,
                    n_rows_u,
                    xs_w_s,
                    xs_sh,
                    base_even,
                    base_odd,
                    &mut acc0_4,
                    &mut acc1_4,
                    &mut acc0_5,
                    &mut acc1_5,
                    &mut acc0_6,
                    &mut acc1_6,
                    &mut acc0_7,
                    &mut acc1_7,
                );
            }

            w_cur = w_nxt;
            sc_cur = sc_nxt;
            kb += 1;
        }

        // Epilogue: exact `xor 16..1` butterfly per live token `0..n_rows` (never touching `>= n_rows`).
        let (tile_out_slot, tile_m, r0) = if !merged || gp < Q_PAIRS {
            (out_q_slot, M_ROWS as usize, (gp as usize) << 1)
        } else if gp < Q_PAIRS + KV_PAIRS {
            (out_k_slot, M_ROWS_KV, ((gp - Q_PAIRS) as usize) << 1)
        } else {
            (
                out_v_slot,
                M_ROWS_KV,
                ((gp - Q_PAIRS - KV_PAIRS) as usize) << 1,
            )
        };
        macro_rules! store_tok {
            ($tok:literal, $a0:ident, $a1:ident) => {
                if ($tok as u32) < n_rows_u {
                    let (s0, s1) = qsa_warp_reduce2_sum_f32($a0, $a1);
                    if lane == 0 {
                        let out_row = ap_row::<f32>(args, tile_out_slot, $tok, (tile_m * 4) as u64);
                        *out_row.add(r0) = s0;
                        *out_row.add(r0 + 1) = s1;
                    }
                }
            };
        }
        store_tok!(0, acc0_0, acc1_0);
        store_tok!(1, acc0_1, acc1_1);
        store_tok!(2, acc0_2, acc1_2);
        store_tok!(3, acc0_3, acc1_3);
        store_tok!(4, acc0_4, acc1_4);
        store_tok!(5, acc0_5, acc1_5);
        store_tok!(6, acc0_6, acc1_6);
        store_tok!(7, acc0_7, acc1_7);

        lp += 8;
    }
}

/// Weight-once dual-tile (`lo8` + `hi8`) MXFP8 `m16n8k32` (`QMMA.SF`) `k = 128` (`4 x k32`) step
/// for `qsa_mxfp8_pre_376_n16_tc`: transposes `(w0, w1)` and shuffles `sc4_lo` ONCE across both octets.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_tc_m16n8k32_k128_step_dual(
    mut d0: f32,
    mut d1: f32,
    mut d2: f32,
    mut d3: f32,
    mut e0: f32,
    mut e1: f32,
    mut e2: f32,
    mut e3: f32,
    w0: (u64, u64, u64, u64),
    w1: (u64, u64, u64, u64),
    sc4_lo: u32,
    src_lane_hi: u32,
    sh_x_lo_s: u32,
    sfb4_lo: u32,
    sh_x_hi_s: u32,
    sfb4_hi: u32,
    tok_live_hi: bool,
    q: u32,
) -> ((f32, f32, f32, f32), (f32, f32, f32, f32)) {
    let sc4_hi = warp::shuffle(sc4_lo, src_lane_hi);
    let (a0_0, a0_1, a0_2, a0_3) = super::quad_transpose_4x4(
        w0.0 as u32,
        (w0.0 >> 32) as u32,
        w0.1 as u32,
        (w0.1 >> 32) as u32,
        q,
    );
    let (a2_0, a2_1, a2_2, a2_3) = super::quad_transpose_4x4(
        w0.2 as u32,
        (w0.2 >> 32) as u32,
        w0.3 as u32,
        (w0.3 >> 32) as u32,
        q,
    );
    let (a1_0, a1_1, a1_2, a1_3) = super::quad_transpose_4x4(
        w1.0 as u32,
        (w1.0 >> 32) as u32,
        w1.1 as u32,
        (w1.1 >> 32) as u32,
        q,
    );
    let (a3_0, a3_1, a3_2, a3_3) = super::quad_transpose_4x4(
        w1.2 as u32,
        (w1.2 >> 32) as u32,
        w1.3 as u32,
        (w1.3 >> 32) as u32,
        q,
    );
    macro_rules! grp_mma_dual {
        ($j:literal, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
            let sfa = ((sc4_lo >> ($j * 8)) & 0xFF) | (((sc4_hi >> ($j * 8)) & 0xFF) << 8);
            let b0 = super::tc_lds_u32_s(sh_x_lo_s + ($j * 256));
            let b1 = super::tc_lds_u32_s(sh_x_lo_s + ($j * 256 + 128));
            let sfb_lo = (sfb4_lo >> ($j * 8)) & 0xFF;
            super::mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, $a0, $a1, $a2, $a3, b0, b1, sfa, sfb_lo,
            );
            let (hb0, hb1) = if tok_live_hi {
                (
                    super::tc_lds_u32_s(sh_x_hi_s + ($j * 256)),
                    super::tc_lds_u32_s(sh_x_hi_s + ($j * 256 + 128)),
                )
            } else {
                (0u32, 0u32)
            };
            let sfb_hi = (sfb4_hi >> ($j * 8)) & 0xFF;
            super::mma_m16n8k32_e4m3(
                &mut e0, &mut e1, &mut e2, &mut e3, $a0, $a1, $a2, $a3, hb0, hb1, sfa, sfb_hi,
            );
        }};
    }
    grp_mma_dual!(0, a0_0, a1_0, a2_0, a3_0);
    grp_mma_dual!(1, a0_1, a1_1, a2_1, a3_1);
    grp_mma_dual!(2, a0_2, a1_2, a2_2, a3_2);
    grp_mma_dual!(3, a0_3, a1_3, a2_3, a3_3);
    ((d0, d1, d2, d3), (e0, e1, e2, e3))
}

/// Whole-tile weight-once dual-tile (`lo8` + `hi8`) MXFP8 Tensor Core (`QMMA.SF m16n8k32`)
/// fast path for `qsa_q` (`9 <= n_rows <= 16`, 32B-aligned weights & 4B-aligned scales):
/// - Stages `lo8` (`0..8`) in Bank 0 `[0..21120)` and `hi8` (`8..n_rows`) in Bank 1
///   `SH_VERIFY_EXT[0..21120)` ONCE (`1` `bar.sync`, eliminating ~24x redundant `quant_b_8tok`!).
/// - Runs `768` (or `832` merged Q+K+V) whole `m16` tiles across `376` CTAs (`2..3` tiles/CTA,
///   `0` Split-K, `0` `d_qsa_part` traffic, `0` `d_qsa_ctr` atomics).
/// - All 8 warps cooperate on `20` `k128` chunks via `DEPTH=2` `w_ldg_v4_u64` (`LDG.256`),
///   reusing each loaded weight register across `lo8` + `hi8`, and strictly clamping writes to `< n_rows`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_mxfp8_pre_376_n16_tc(
    wt_u: u64,
    args_u: u64,
    l_u: u32,
    bx_u: u32,
    tid_u: u32,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    x_slot: usize,
    out_q_slot: usize,
    out_k_slot: usize,
    out_v_slot: usize,
    n_rows_u: u32,
    merged: bool,
) {
    const SH_X_BYTES: u32 = 80 * 256; // 20,480 B
    const SH_XS_BYTES: u32 = 8 * 80; // 640 B
    const SH_RED_OFF: u32 = SH_X_BYTES + SH_XS_BYTES; // 21,120 B
    const SH_RED_BYTES: u32 = 4 * 8 * 16 * 4; // 2,048 B per bank
    const _: () = assert!(
        SH_RED_OFF + SH_RED_BYTES <= (super::fused::ARENA_W_QSA_Q.1 * 4) as u32
            && SH_RED_OFF + SH_RED_BYTES <= (super::fused::SH_VERIFY_EXT_F32 * 4) as u32
            && K_DIM == 2560
            && M_ROWS % 16 == 0
            && M_ROWS_KV % 16 == 0,
        "qsa_mxfp8_pre_376_n16_tc SMEM & geometry invariants"
    );

    let mut wt_l = wt_u;
    let mut args_l = args_u;
    let mut sh0_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let mut she_s = shared::cvta_generic_to_shared_u32(sh_ext0 as *const u8);
    let mut l_l = l_u;
    let mut bx_l = bx_u;
    let mut tid_l = tid_u;
    let mut nr_l = n_rows_u;
    ptx_asm!(
        "",
        inout("+l") wt_l,
        inout("+l") args_l,
        inout("+r") sh0_s,
        inout("+r") she_s,
        inout("+r") l_l,
        inout("+r") bx_l,
        inout("+r") tid_l,
        inout("+r") nr_l,
        clobber("memory"),
    );

    // 1. Stage `lo8` (`0..8`) in Bank 0 and `hi8` (`8..n_rows`) in Bank 1 ONCE.
    {
        let x_base = *((args_l + (x_slot as u64) * 8) as *const u64) as *const f32;
        super::tc_stage_x_e4m3_groups::<80>(x_base, 2560, 0, 8, sh0_s, sh0_s + SH_X_BYTES, tid_l);
        super::tc_stage_x_e4m3_groups::<80>(
            x_base.add(8 * 2560),
            2560,
            0,
            nr_l - 8,
            she_s,
            she_s + SH_X_BYTES,
            tid_l,
        );
    }
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    let wy = tid_l >> 5;
    let lane = tid_l & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let c0_q = q << 1;
    let n_hi = nr_l - 8;
    let tok_live_hi = rr < n_hi;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
    let lane_x_lo_off = sh0_s + (lane << 2);
    let lane_x_hi_off = she_s + (lane << 2);
    let tok_xs_lo_off = sh0_s + SH_X_BYTES + rr * 80;
    let tok_xs_hi_off = she_s + SH_X_BYTES + rr * 80;
    let red_w = if wy < 4 {
        sh0_s + SH_RED_OFF + (wy << 9)
    } else {
        she_s + SH_RED_OFF + ((wy - 4) << 9)
    };
    let n_tiles = if merged {
        QSA_MERGED_TILES as u32
    } else {
        QSA_Q_TILES as u32
    };
    let wt_base = wt_l + (l_l as usize * WT_STRIDE * 8) as u64;

    let mut t = bx_l;
    while t < n_tiles {
        ptx_asm!(
            "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
            inout("+r") t,
            inout("+l") args_l,
            clobber("memory"),
        );
        let (tw, tsc, r0, out_slot, tile_m) = if !merged || t < QSA_Q_TILES as u32 {
            (
                *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8,
                *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8,
                t << 4,
                out_q_slot,
                M_ROWS as usize,
            )
        } else if t < (QSA_Q_TILES + QSA_KV_TILES) as u32 {
            (
                *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8,
                *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8,
                (t - QSA_Q_TILES as u32) << 4,
                out_k_slot,
                M_ROWS_KV,
            )
        } else {
            (
                *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8,
                *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8,
                (t - (QSA_Q_TILES + QSA_KV_TILES) as u32) << 4,
                out_v_slot,
                M_ROWS_KV,
            )
        };
        let w_row0 = tw.add(((r0 + rr) * 2560 + (q << 5)) as usize);
        let sc_row = tsc.add(((r0 + sfa_lo) * 80) as usize);

        // DEPTH=2 preload `c0 = wy` and `c1 = wy + 8` + L2 lookahead for `c2 = wy + 16`.
        let mut cw0 = super::w_ldg_v4_u64(w_row0.add((wy << 7) as usize) as *const u32);
        let mut cw1 =
            super::w_ldg_v4_u64(w_row0.add(8 * 2560 + ((wy << 7) as usize)) as *const u32);
        let mut csc = super::tc_ld_nc_u32(sc_row.add((wy << 2) as usize) as *const u32);
        let c1 = wy + 8;
        let nw0 = super::w_ldg_v4_u64(w_row0.add((c1 << 7) as usize) as *const u32);
        let nw1 = super::w_ldg_v4_u64(w_row0.add(8 * 2560 + ((c1 << 7) as usize)) as *const u32);
        let nsc = super::tc_ld_nc_u32(sc_row.add((c1 << 2) as usize) as *const u32);
        if wy < 4 && q == 0 {
            let b2 = ((wy + 16) << 7) as usize;
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(b2));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 2560 + b2));
            if wy == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(64));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(8 * 80 + 64));
            }
        }

        // Step 0 (`c128 = wy`)
        let g0_0 = wy << 2;
        let sfb4_lo_0 = super::tc_lds_u32_s(tok_xs_lo_off + g0_0);
        let sfb4_hi_0 = if tok_live_hi {
            super::tc_lds_u32_s(tok_xs_hi_off + g0_0)
        } else {
            0x7F7F_7F7F
        };
        let ((mut d0, mut d1, mut d2, mut d3), (mut e0, mut e1, mut e2, mut e3)) =
            qsa_tc_m16n8k32_k128_step_dual(
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                0.0f32,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_lo_off + (g0_0 << 8),
                sfb4_lo_0,
                lane_x_hi_off + (g0_0 << 8),
                sfb4_hi_0,
                tok_live_hi,
                q,
            );

        // Overlap Step 2 (`c2 = wy + 16`) global loads with Step 1 MMA!
        if wy < 4 {
            let c2 = wy + 16;
            cw0 = super::w_ldg_v4_u64(w_row0.add((c2 << 7) as usize) as *const u32);
            cw1 = super::w_ldg_v4_u64(w_row0.add(8 * 2560 + ((c2 << 7) as usize)) as *const u32);
            csc = super::tc_ld_nc_u32(sc_row.add((c2 << 2) as usize) as *const u32);
        }

        // Step 1 (`c128 = wy + 8`)
        let g0_1 = c1 << 2;
        let sfb4_lo_1 = super::tc_lds_u32_s(tok_xs_lo_off + g0_1);
        let sfb4_hi_1 = if tok_live_hi {
            super::tc_lds_u32_s(tok_xs_hi_off + g0_1)
        } else {
            0x7F7F_7F7F
        };
        ((d0, d1, d2, d3), (e0, e1, e2, e3)) = qsa_tc_m16n8k32_k128_step_dual(
            d0,
            d1,
            d2,
            d3,
            e0,
            e1,
            e2,
            e3,
            nw0,
            nw1,
            nsc,
            src_lane_hi,
            lane_x_lo_off + (g0_1 << 8),
            sfb4_lo_1,
            lane_x_hi_off + (g0_1 << 8),
            sfb4_hi_1,
            tok_live_hi,
            q,
        );

        // Step 2 (`c128 = wy + 16`, warps 0..3)
        if wy < 4 {
            let g0_2 = (wy + 16) << 2;
            let sfb4_lo_2 = super::tc_lds_u32_s(tok_xs_lo_off + g0_2);
            let sfb4_hi_2 = if tok_live_hi {
                super::tc_lds_u32_s(tok_xs_hi_off + g0_2)
            } else {
                0x7F7F_7F7F
            };
            ((d0, d1, d2, d3), (e0, e1, e2, e3)) = qsa_tc_m16n8k32_k128_step_dual(
                d0,
                d1,
                d2,
                d3,
                e0,
                e1,
                e2,
                e3,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_lo_off + (g0_2 << 8),
                sfb4_lo_2,
                lane_x_hi_off + (g0_2 << 8),
                sfb4_hi_2,
                tok_live_hi,
                q,
            );
        }

        // Epilogue Pass 1: reduce & store `lo8` (`0..8`).
        super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr) * 4, d0);
        super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr + 8) * 4, d2);
        super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr) * 4, d1);
        super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr + 8) * 4, d3);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        if tid_l < 128 {
            let tok = tid_l >> 4;
            let r_loc = tid_l & 15;
            let cell = ((tok << 4) + r_loc) * 4;
            let sum = ((super::tc_lds_f32_s(sh0_s + SH_RED_OFF + cell)
                + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 512 + cell))
                + (super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1024 + cell)
                    + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1536 + cell)))
                + ((super::tc_lds_f32_s(she_s + SH_RED_OFF + cell)
                    + super::tc_lds_f32_s(she_s + SH_RED_OFF + 512 + cell))
                    + (super::tc_lds_f32_s(she_s + SH_RED_OFF + 1024 + cell)
                        + super::tc_lds_f32_s(she_s + SH_RED_OFF + 1536 + cell)));
            let out_row = ap_row::<f32>(args_l, out_slot, tok, (tile_m * 4) as u64);
            *out_row.add((r0 + r_loc) as usize) = sum;
        }

        // Epilogue Pass 2: reduce & store `hi8` (`8..n_rows`, strictly clamped to live rows).
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr) * 4, e0);
        super::tc_sts_f32_s(red_w + ((c0_q << 4) + rr + 8) * 4, e2);
        super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr) * 4, e1);
        super::tc_sts_f32_s(red_w + (((c0_q + 1) << 4) + rr + 8) * 4, e3);
        ptx_asm!("bar.sync 0, 256;", clobber("memory"));

        if tid_l < (n_hi << 4) {
            let tok_hi = tid_l >> 4;
            let r_loc = tid_l & 15;
            let cell = ((tok_hi << 4) + r_loc) * 4;
            let sum = ((super::tc_lds_f32_s(sh0_s + SH_RED_OFF + cell)
                + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 512 + cell))
                + (super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1024 + cell)
                    + super::tc_lds_f32_s(sh0_s + SH_RED_OFF + 1536 + cell)))
                + ((super::tc_lds_f32_s(she_s + SH_RED_OFF + cell)
                    + super::tc_lds_f32_s(she_s + SH_RED_OFF + 512 + cell))
                    + (super::tc_lds_f32_s(she_s + SH_RED_OFF + 1024 + cell)
                        + super::tc_lds_f32_s(she_s + SH_RED_OFF + 1536 + cell)));
            let out_row = ap_row::<f32>(args_l, out_slot, 8 + tok_hi, (tile_m * 4) as u64);
            *out_row.add((r0 + r_loc) as usize) = sum;
        }

        if t + (FUSED_CTAS as u32) < n_tiles {
            ptx_asm!("bar.sync 0, 256;", clobber("memory"));
        }
        t += FUSED_CTAS as u32;
    }
}

/// `376`-CTA MXFP8 `PRE_W = 16` prefill / multi-agent (`9 <= n_rows <= 16`).
/// Dispatches 32B-aligned weights + 4B-aligned scales directly to the zero-atomic whole-tile
/// dual-tile `QMMA.SF` fast path (`qsa_mxfp8_pre_376_n16_tc`), preserving the Split-K body as
/// fallback for unaligned synthetic tests or `AKS_VERIFY_SIMT_0ULP=1`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_mxfp8_pre_376_n16(
    wt: u64,
    args: u64,
    l: u32,
    bx_cta: usize,
    tid: usize,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    _wq: *const u8,
    _wk: *const u8,
    _wv: *const u8,
    x_slot: usize,
    out_q_slot: usize,
    out_k_slot: usize,
    out_v_slot: usize,
    part_slot: usize,
    ctr_slot: usize,
    n_rows: usize,
    merged: bool,
) {
    let mut wt_u = wt;
    let mut args_u = args;
    let mut sh_u = sh0 as u64;
    let mut l_u = l;
    let mut bx_u = bx_cta as u32;
    let mut tid_u = tid as u32;
    let mut n_rows_u = n_rows as u32;
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") l_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") n_rows_u,
        clobber("memory"),
    );

    if n_rows_u > 8 && n_rows_u <= 16 && !super::fused::verify_simt_0ulp(args_u) {
        let (w_al32, s_al4) = {
            let wt_base = wt_u + (l_u as usize * WT_STRIDE * 8) as u64;
            let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as usize;
            let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as usize;
            if merged {
                let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as usize;
                let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as usize;
                let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as usize;
                let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as usize;
                (((wq | wk | wv) & 31) == 0, ((sq | sk | sv) & 3) == 0)
            } else {
                ((wq & 31) == 0, (sq & 3) == 0)
            }
        };
        if w_al32 && s_al4 {
            qsa_mxfp8_pre_376_n16_tc(
                wt_u,
                args_u,
                l_u,
                bx_u,
                tid_u,
                sh_u as *mut f32,
                sh_ext0,
                x_slot,
                out_q_slot,
                out_k_slot,
                out_v_slot,
                n_rows_u,
                merged,
            );
            return;
        }
    }

    let kk = K_DIM as usize;
    let groups = kk / 32;
    let n_tiles = if merged {
        QSA_MERGED_TILES as u32
    } else {
        QSA_Q_TILES as u32
    };
    let chunks_per_tile = QSA_CHUNKS_PER_TILE as u32;
    let total = n_tiles * chunks_per_tile;
    let active_ctas = if total < FUSED_CTAS as u32 {
        total
    } else {
        FUSED_CTAS as u32
    };
    if bx_u >= active_ctas {
        return;
    }

    let mut t = ((bx_u * total) / active_ctas) / chunks_per_tile;
    loop {
        let s = (bx_u * total) / active_ctas;
        let e = ((bx_u + 1) * total) / active_ctas;
        let g0_chunk = t * chunks_per_tile;
        let c_lo = if s > g0_chunk { s - g0_chunk } else { 0 };
        let c_hi = if e < g0_chunk + chunks_per_tile {
            e - g0_chunk
        } else {
            chunks_per_tile
        };
        let sh_sc_u8 = (sh_u as *mut f32).add(SH_MX_SC_PRE) as *mut u8;
        {
            let wt_base = wt_u + (l_u as usize * WT_STRIDE * 8) as u64;
            let (tsc, tm, r0) = if !merged || t < QSA_Q_TILES as u32 {
                let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                (sq, M_ROWS as usize, t as usize * 16)
            } else if t < (QSA_Q_TILES + QSA_KV_TILES) as u32 {
                let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                (sk, M_ROWS_KV, (t as usize - QSA_Q_TILES) * 16)
            } else {
                let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                (
                    sv,
                    M_ROWS_KV,
                    (t as usize - QSA_Q_TILES - QSA_KV_TILES) * 16,
                )
            };
            load_tile_scales_nc_v4(
                tid_u as usize,
                tsc,
                sh_sc_u8,
                r0,
                tm,
                groups,
                c_lo as usize,
                c_hi as usize,
            );
        }
        ptx_asm!("bar.sync 0, 256;");

        let (tile_w, tile_m, row0) = {
            let wt_base = wt_u + (l_u as usize * WT_STRIDE * 8) as u64;
            if !merged || t < QSA_Q_TILES as u32 {
                let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
                (wq, M_ROWS as usize, t as usize * 16)
            } else if t < (QSA_Q_TILES + QSA_KV_TILES) as u32 {
                let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
                (wk, M_ROWS_KV, (t as usize - QSA_Q_TILES) * 16)
            } else {
                let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;
                (
                    wv,
                    M_ROWS_KV,
                    (t as usize - QSA_Q_TILES - QSA_KV_TILES) * 16,
                )
            }
        };

        let lane = tid_u & 31;
        let wy = tid_u >> 5;
        let rr = (lane >> 2) as usize;
        let t_lane = lane & 3;
        let r0 = row0 + rr;
        let r1 = r0 + 8;
        let ok0 = r0 < tile_m;
        let ok1 = r1 < tile_m;
        let w0_base = tile_w.add(r0 * kk + (t_lane as usize) * 16);

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut d4 = 0.0f32;
        let mut d5 = 0.0f32;
        let mut d6 = 0.0f32;
        let mut d7 = 0.0f32;

        let crow = (t_lane as usize) * 4;
        let sfa_rr = (((lane & 1) << 3) | (lane >> 2)) as usize;
        let sfa_lo = sfa_rr & 15;
        let sfa_hi = if sfa_lo + 4 < 16 { sfa_lo + 4 } else { sfa_lo };
        let mut c = c_lo + wy;
        while c < c_hi {
            let pw0 = if ok0 {
                nc_ldg_v4_u32(w0_base.add(c as usize * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };
            let pw1 = if ok1 {
                nc_ldg_v4_u32(w0_base.add(8 * kk + c as usize * 64) as *const u32)
            } else {
                (0u32, 0u32, 0u32, 0u32)
            };

            let (a0_0, a2_0, a0_1, a2_1) =
                super::quad_transpose_4x4(pw0.0, pw0.1, pw0.2, pw0.3, t_lane);
            let (a1_0, a3_0, a1_1, a3_1) =
                super::quad_transpose_4x4(pw1.0, pw1.1, pw1.2, pw1.3, t_lane);

            let g0 = c as usize * 2;
            let sfa0 = (*sh_sc_u8.add(g0 * 16 + sfa_lo) as u32)
                | ((*sh_sc_u8.add(g0 * 16 + sfa_hi) as u32) << 8);
            let (b0_0a, b1_0a, sfb0a) =
                quant_b_8tok(args_u, x_slot, 0, n_rows_u as usize, g0 * 32, crow, kk, rr);
            mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, a0_0, a1_0, a2_0, a3_0, b0_0a, b1_0a, sfa0,
                sfb0a,
            );
            let (b0_0b, b1_0b, sfb0b) =
                quant_b_8tok(args_u, x_slot, 8, n_rows_u as usize, g0 * 32, crow, kk, rr);
            mma_m16n8k32_e4m3(
                &mut d4, &mut d5, &mut d6, &mut d7, a0_0, a1_0, a2_0, a3_0, b0_0b, b1_0b, sfa0,
                sfb0b,
            );

            let g1 = g0 + 1;
            let sfa1 = (*sh_sc_u8.add(g1 * 16 + sfa_lo) as u32)
                | ((*sh_sc_u8.add(g1 * 16 + sfa_hi) as u32) << 8);
            let (b0_1a, b1_1a, sfb1a) =
                quant_b_8tok(args_u, x_slot, 0, n_rows_u as usize, g1 * 32, crow, kk, rr);
            mma_m16n8k32_e4m3(
                &mut d0, &mut d1, &mut d2, &mut d3, a0_1, a1_1, a2_1, a3_1, b0_1a, b1_1a, sfa1,
                sfb1a,
            );
            let (b0_1b, b1_1b, sfb1b) =
                quant_b_8tok(args_u, x_slot, 8, n_rows_u as usize, g1 * 32, crow, kk, rr);
            mma_m16n8k32_e4m3(
                &mut d4, &mut d5, &mut d6, &mut d7, a0_1, a1_1, a2_1, a3_1, b0_1b, b1_1b, sfa1,
                sfb1b,
            );

            c += 8;
        }

        let mut post_wt = wt_u;
        let mut post_args = args_u;
        let mut post_sh = sh_u;
        let mut post_l = l_u;
        let mut post_bx = bx_u;
        let mut post_tid = tid_u;
        let mut post_t = t;
        let mut post_nrows = n_rows_u;
        ptx_asm!(
            "",
            inout("+l") post_wt,
            inout("+l") post_args,
            inout("+l") post_sh,
            inout("+r") post_l,
            inout("+r") post_bx,
            inout("+r") post_tid,
            inout("+r") post_t,
            inout("+r") post_nrows,
            clobber("memory"),
        );

        let sh_red = (post_sh as *mut f32).add(SH_MX_RED_PRE);
        let wy_us = (post_tid >> 5) as usize;
        let rr_post = ((post_tid & 31) >> 2) as usize;
        let cc2 = ((post_tid & 3) as usize) * 2;
        *sh_red.add((wy_us * 16 + cc2) * 16 + rr_post) = d0;
        *sh_red.add((wy_us * 16 + cc2 + 1) * 16 + rr_post) = d1;
        *sh_red.add((wy_us * 16 + cc2) * 16 + rr_post + 8) = d2;
        *sh_red.add((wy_us * 16 + cc2 + 1) * 16 + rr_post + 8) = d3;
        *sh_red.add((wy_us * 16 + 8 + cc2) * 16 + rr_post) = d4;
        *sh_red.add((wy_us * 16 + 8 + cc2 + 1) * 16 + rr_post) = d5;
        *sh_red.add((wy_us * 16 + 8 + cc2) * 16 + rr_post + 8) = d6;
        *sh_red.add((wy_us * 16 + 8 + cc2 + 1) * 16 + rr_post + 8) = d7;
        ptx_asm!("bar.sync 0, 256;");

        let n_out = post_nrows * 16;
        let mut sum = 0.0f32;
        if post_tid < n_out {
            let tok = (post_tid >> 4) as usize;
            let r_in = (post_tid & 15) as usize;
            let mut widx = 0usize;
            while widx < 8 {
                sum += *sh_red.add((widx * 16 + tok) * 16 + r_in);
                widx += 1;
            }
        }

        let (tile_out_slot, tile_m, row0) = if !merged || post_t < QSA_Q_TILES as u32 {
            (out_q_slot, M_ROWS as usize, post_t as usize * 16)
        } else if post_t < (QSA_Q_TILES + QSA_KV_TILES) as u32 {
            (out_k_slot, M_ROWS_KV, (post_t as usize - QSA_Q_TILES) * 16)
        } else {
            (
                out_v_slot,
                M_ROWS_KV,
                (post_t as usize - QSA_Q_TILES - QSA_KV_TILES) * 16,
            )
        };
        let max_splits = (chunks_per_tile * active_ctas + total - 1) / total + 1;
        let bx_first = ((post_t * chunks_per_tile + 1) * active_ctas + total - 1) / total - 1;
        let bx_last = (((post_t + 1) * chunks_per_tile) * active_ctas - 1) / total;
        let tile_ctas = bx_last - bx_first + 1;

        if tile_ctas == 1 {
            if post_tid < n_out {
                let tok = (post_tid >> 4) as u32;
                let r_in = (post_tid & 15) as usize;
                if row0 + r_in < tile_m {
                    let out_row = ap_row::<f32>(post_args, tile_out_slot, tok, (tile_m * 4) as u64);
                    *out_row.add(row0 + r_in) = sum;
                }
            }
        } else {
            let slice_id = post_bx - bx_first;
            let partials = *((post_args + (part_slot as u64) * 8) as *const u64) as *mut f32;
            let ctr = *((post_args + (ctr_slot as u64) * 8) as *const u64) as *mut u32;
            if post_tid < n_out {
                *partials.add(((post_t * max_splits + slice_id) * n_out + post_tid) as usize) = sum;
            }
            ptx_asm!("bar.sync 0, 256;");
            if post_tid == 0 {
                let old: u32;
                ptx_asm!(
                    "atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;",
                    out("=r") old,
                    in("l") ctr.add(post_t as usize * 16),
                    clobber("memory"),
                );
                *(sh_red as *mut u32) = if old == tile_ctas - 1 { 1u32 } else { 0u32 };
            }
            ptx_asm!("bar.sync 0, 256;");
            if *(sh_red as *const u32) != 0 {
                if post_tid < n_out {
                    let tok = (post_tid >> 4) as u32;
                    let r_in = (post_tid & 15) as usize;
                    let mut tot = 0.0f32;
                    let mut sl = 0u32;
                    while sl < tile_ctas {
                        tot +=
                            *partials.add(((post_t * max_splits + sl) * n_out + post_tid) as usize);
                        sl += 1;
                    }
                    if row0 + r_in < tile_m {
                        let out_row =
                            ap_row::<f32>(post_args, tile_out_slot, tok, (tile_m * 4) as u64);
                        *out_row.add(row0 + r_in) = tot;
                    }
                }
                if post_tid == 0 {
                    ptx_asm!("st.global.u32 [%0], 0;", in("l") ctr.add(post_t as usize * 16));
                }
            }
            ptx_asm!("bar.sync 0, 256;");
        }

        let e_post = ((post_bx + 1) * total) / active_ctas;
        let t_hi_post = (e_post - 1) / chunks_per_tile;
        if post_t >= t_hi_post {
            break;
        }
        wt_u = post_wt;
        args_u = post_args;
        sh_u = post_sh;
        l_u = post_l;
        bx_u = post_bx;
        tid_u = post_tid;
        n_rows_u = post_nrows;
        t = post_t + 1;
    }
}

#[inline(always)]
pub(crate) unsafe fn run(cx: &Ctx, l: u32) {
    // QSA layers only: is_qsa = (l + 1) % 4 == 0 (native_engine.rs:8319).
    if (l as usize + 1) % 4 != 0 {
        return;
    }
    // Per-layer weight/scale pointers live in the wt row for `l` (see header).
    let wslot = (cx.wt + ((l as usize * WT_STRIDE + WT_QSA_Q) * 8) as u64) as *const u64;
    let sslot = (cx.wt + ((l as usize * WT_STRIDE + WT_QSA_Q_S) * 8) as u64) as *const u64;
    let w = *wslot as *const u8;
    let s = *sslot as *const u8;
    let x = cx.ap::<f32>(A_X);
    let out = cx.ap::<f32>(A_OUT);
    if !cx.is_barrier_walk() && (w.is_null() || s.is_null() || x.is_null() || out.is_null()) {
        ptx_asm!("trap;");
    }
    let wt_mxfp8 = !cx.is_barrier_walk()
        && *((cx.wt + ((l as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let mxfp8 = wt_mxfp8
        || ((s as usize) > (w as usize)
            && (s as usize) - (w as usize) == (M_ROWS as usize) * (K_DIM as usize));
    if mxfp8 {
        let partials = cx.ap::<f32>(A_PART);
        let ctr = cx.ap::<u32>(A_CTR);
        if !cx.is_barrier_walk()
            && (partials.is_null() || ctr.is_null() || (((w as usize) | (s as usize)) & 15) != 0)
        {
            ptx_asm!("trap;");
        }
        if super::fused::MERGE_M23_LANDED {
            let wk = *((cx.wt + ((l as usize * WT_STRIDE + WT_K) * 8) as u64) as *const u64)
                as *const u8;
            let sk = *((cx.wt + ((l as usize * WT_STRIDE + WT_K_S) * 8) as u64) as *const u64)
                as *const u8;
            let wv = *((cx.wt + ((l as usize * WT_STRIDE + WT_V) * 8) as u64) as *const u64)
                as *const u8;
            let sv = *((cx.wt + ((l as usize * WT_STRIDE + WT_V_S) * 8) as u64) as *const u64)
                as *const u8;
            let ko = cx.ap::<f32>(KV_KO_SLOT);
            let vo = cx.ap::<f32>(KV_VO_SLOT);
            if !cx.is_barrier_walk()
                && (wk.is_null()
                    || sk.is_null()
                    || wv.is_null()
                    || sv.is_null()
                    || ko.is_null()
                    || vo.is_null()
                    || (((wk as usize) | (sk as usize) | (wv as usize) | (sv as usize)) & 15) != 0)
            {
                ptx_asm!("trap;");
            }
            qsa_mxfp8_decode_376(
                cx.wt,
                cx.args,
                l,
                cx.bx,
                cx.tid,
                cx.sh_f32(0),
                w,
                wk,
                wv,
                true,
            );
        } else {
            qsa_mxfp8_decode_376(
                cx.wt,
                cx.args,
                l,
                cx.bx,
                cx.tid,
                cx.sh_f32(0),
                w,
                core::ptr::null(),
                core::ptr::null(),
                false,
            );
        }
        return;
    }

    if !cx.is_barrier_walk() {
        super::refuse_trap();
    }
}

// ===========================================================================
// Stage-7 `S7-F4` + `S7-F7`: Fused `qsa_q_kv -> qsa_prep_attn_merge -> out_proj`
//   (-24 grid barriers/pass across 12 QSA layers, 0-ULP Verify parity)
// ===========================================================================

/// Wave-1 preloaded opening `4 x w_ldg_v4_u64` (`64 KB/SM`) + `2 x u32` scales carried across `B2`
/// wait (`S7-F7`, `35` GPRs, `0` extra pointers live across `B2`).
#[derive(Copy, Clone)]
pub(crate) struct QsaWave1Preload {
    w0a: (u64, u64, u64, u64),
    w0b: (u64, u64, u64, u64),
    w1a: (u64, u64, u64, u64),
    w1b: (u64, u64, u64, u64),
    sc0: u32,
    sc1: u32,
    valid: u32,
}

impl QsaWave1Preload {
    #[inline(always)]
    pub(crate) const fn invalid() -> Self {
        Self {
            w0a: (0, 0, 0, 0),
            w0b: (0, 0, 0, 0),
            w1a: (0, 0, 0, 0),
            w1b: (0, 0, 0, 0),
            sc0: 0,
            sc1: 0,
            valid: 0,
        }
    }
}

/// Maps `kvh`-local quad `lq in 0..1664` (`1,536` Q + `64` K + `64` V) to global quad `gq in 0..3328`.
#[inline(always)]
fn s7_f4_map_quad(kvh: u32, lq: u32) -> u32 {
    const Q_QUADS: u32 = M_ROWS as u32 / 4; // 3072
    const KV_QUADS: u32 = M_ROWS_KV as u32 / 4; // 128
    if lq < 1536 {
        kvh * 1536 + lq
    } else if lq < 1600 {
        Q_QUADS + kvh * 64 + (lq - 1536)
    } else {
        Q_QUADS + KV_QUADS + kvh * 64 + (lq - 1600)
    }
}

/// Stage-7 `S7-F7` Wave-1 opening `4 x w_ldg_v4_u64` + `2 x u32` scale preload issued between
/// `B2` arrive and `B2` wait (`0`-PHI raw `u64` bindings, safe on barrier walk / non-MXFP8).
#[inline(always)]
pub(crate) unsafe fn preload_s7_f4_wave1(cx: &Ctx, l: u32) -> QsaWave1Preload {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const HALF_QUADS: u32 = 1664; // 1536 Q + 64 K + 64 V
    const Q_QUADS: u32 = M_ROWS as u32 / 4; // 3072
    const KV_QUADS: u32 = M_ROWS_KV as u32 / 4; // 128
    const _: () = assert!(
        FUSED_CTAS == 376
            && HALF_CTAS == 188
            && HALF_QUADS == 1536 + 64 + 64
            && HALF_QUADS * 2 == Q_QUADS + 2 * KV_QUADS
            && HALF_QUADS / HALF_CTAS == 8
            && HALF_QUADS.div_ceil(HALF_CTAS) == 9,
        "S7-F4 CTA/quad partition invariants drifted"
    );
    if (l & 3) != 3
        || cx.is_barrier_walk()
        || cx.wt == 0
        || cx.args == 0
        || cx.bx >= FUSED_CTAS
        || !super::fused::MERGE_M23_LANDED
    {
        return QsaWave1Preload::invalid();
    }
    let wt_base = cx.wt + (l as usize * WT_STRIDE * 8) as u64;
    let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
    let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
    let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
    let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
    let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;
    let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
    if wq.is_null()
        || sq.is_null()
        || wk.is_null()
        || sk.is_null()
        || wv.is_null()
        || sv.is_null()
    {
        return QsaWave1Preload::invalid();
    }
    let wt_mxfp8 = *((wt_base + (WT_TRUNK_MXFP8 * 8) as u64) as *const u64) != 0;
    let mxfp8 = wt_mxfp8
        || ((sq as usize) > (wq as usize)
            && (sq as usize) - (wq as usize) == (M_ROWS as usize) * (K_DIM as usize));
    let w_al32 = (((wq as usize) | (wk as usize) | (wv as usize)) & 31) == 0;
    let s_al16 = (((sq as usize) | (sk as usize) | (sv as usize)) & 15) == 0;
    if !mxfp8 || !w_al32 || !s_al16 {
        return QsaWave1Preload::invalid();
    }

    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let lane = tid_u & 31;
    let wy = tid_u >> 5;
    let kvh = bx_u / HALF_CTAS;
    let lx = bx_u - kvh * HALF_CTAS;
    let lq_s = (lx * HALF_QUADS) / HALF_CTAS;
    let gq0 = s7_f4_map_quad(kvh, lq_s + wy);
    let (tw0, tsc0, mat_q0) = if gq0 < Q_QUADS {
        (wq, sq, gq0)
    } else if gq0 < Q_QUADS + KV_QUADS {
        (wk, sk, gq0 - Q_QUADS)
    } else {
        (wv, sv, gq0 - Q_QUADS - KV_QUADS)
    };
    let s_quad_off = if lane < 8 {
        (lane << 2) as usize
    } else if lane < 16 {
        (160 + ((lane - 8) << 2)) as usize
    } else {
        0usize
    };
    let w_ptr0 = tw0.add(mat_q0 as usize * 10240 + (lane * 32) as usize);
    let s_ptr0 = tsc0.add(mat_q0 as usize * 320 + s_quad_off);

    let w0a = super::w_ldg_v4_u64(w_ptr0 as *const u32);
    let sc0 = if lane < 16 {
        qsa_ld_cs_u32(s_ptr0 as *const u32)
    } else {
        0u32
    };
    let w0b = super::w_ldg_v4_u64(w_ptr0.add(5120) as *const u32);
    let w1a = super::w_ldg_v4_u64(w_ptr0.add(1024) as *const u32);
    let sc1 = if lane < 16 {
        qsa_ld_cs_u32(s_ptr0.add(32) as *const u32)
    } else {
        0u32
    };
    let w1b = super::w_ldg_v4_u64(w_ptr0.add(6144) as *const u32);
    // Pre-warm `kb = 2, 3` weights + remaining UE8M0 scale lines under `B2` barrier RTT (+0 GPRs).
    if (lane & 3) == 0 {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(2048));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(7168));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(3072));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(8192));
    }
    if lane == 0 || lane == 8 {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr0.add(64));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr0.add(128));
    }
    QsaWave1Preload {
        w0a,
        w0b,
        w1a,
        w1b,
        sc0,
        sc1,
        valid: 1,
    }
}

/// Re-derives Stage-7 Decode unified counter base (`dt[MG_D_DENSE_PART] + 7 MiB`) and active
/// generation `s7_gen` locally from `dt` (`fused.rs:2556-2575`) so neither stays live in GPRs
/// across Phase 1 or Phase 2 (`-3` live GPRs, `+0 B` SMEM).
#[inline(always)]
unsafe fn s7_reload_dec_ctr_gen(dt_u: u64) -> (u64, u32) {
    const S7_DEC_CTR_OFF: u64 = 7_340_032; // 7 MiB
    let p = *(dt_u as *const u64).add(super::MG_D_DENSE_PART);
    let base = p + S7_DEC_CTR_OFF;
    let cur: u32;
    ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") cur,
        in("l") base,
    );
    (base, cur.wrapping_add(1))
}

/// Re-derives Stage-7C Verify branch counter base (`dt[MG_D_DENSE_PART] + 7 MiB + 32 KiB`) and
/// active generation `v_gen` (`*v_core + 1`, `fused.rs:3573-3596`) locally from `dt` so NEITHER
/// spans Phase 1 or Phase 2 in registers -> kills Cluster-0 `[R1+0x50]/[R1+0x4c]` spills (`-3` GPRs).
#[inline(always)]
pub(crate) unsafe fn s7c_reload_ver_ctr_gen(dt_u: u64) -> (u64, u32) {
    const S7C_VER_CORE_OFF: u64 = 7_356_416; // 7 MiB + 16 KiB
    const S7C_VER_BRANCH_OFF: u64 = 7_372_800; // 7 MiB + 32 KiB
    let p = *(dt_u as *const u64).add(super::MG_D_DENSE_PART);
    let cur: u32;
    ptx_asm!(
        "ld.relaxed.gpu.global.u32 %0, [%1];",
        out("=r") cur,
        in("l") p + S7C_VER_CORE_OFF,
    );
    (p + S7C_VER_BRANCH_OFF, cur.wrapping_add(1))
}

#[inline(always)]
unsafe fn s7c_reload_ver_branch_base(dt_u: u64) -> u64 {
    const S7C_VER_BRANCH_OFF: u64 = 7_372_800; // 7 MiB + 32 KiB
    let p = *(dt_u as *const u64).add(super::MG_D_DENSE_PART);
    p + S7C_VER_BRANCH_OFF
}

/// Stage-7 `S7-F4` Phase-1 `kvh`-localized MXFP8 `qsa_q_kv`:
/// - Each `kvh in 0..2` owns `1,664` quads (`1,536` Q + `64` K + `64` V) across `188` CTAs
///   (`8..=9` quads/CTA -> Wave 1 `8/8` warps + Wave 2 `0` or `4` tail rows).
/// - Consumes `B2`-preloaded `QsaWave1Preload` directly across `stage_qsa_x_e4m3_transposed`
///   (`0` PHI `MOV`s), ending with `bar.sync 0, 256` (`red.release.gpu` runs after the Phase-1->2
///   opaque fence so `kvh_ctr` is never live across Phase 1).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s7_f4_qsa_q_kv_half(
    wt_in: u64,
    args_in: u64,
    l_in: u32,
    bx_in: u32,
    tid_in: u32,
    sh0: *mut f32,
    preload: QsaWave1Preload,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const HALF_QUADS: u32 = 1664;
    const Q_QUADS: u32 = M_ROWS as u32 / 4; // 3072
    const KV_QUADS: u32 = M_ROWS_KV as u32 / 4; // 128

    let mut wt = wt_in;
    let mut args = args_in;
    let mut l = l_in;
    let mut bx_u = bx_in;
    let mut tid_u = tid_in;
    ptx_asm!(
        "",
        inout("+l") wt,
        inout("+l") args,
        inout("+r") l,
        inout("+r") bx_u,
        inout("+r") tid_u,
        clobber("memory"),
    );

    let kvh = bx_u / HALF_CTAS;
    let lx = bx_u - kvh * HALF_CTAS;
    let lq_s = (lx * HALF_QUADS) / HALF_CTAS;
    let lq_e = ((lx + 1) * HALF_QUADS) / HALF_CTAS;
    let n_quads = lq_e - lq_s; // 8 or 9

    let x_sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let lane = tid_u & 31;
    let wy = tid_u >> 5;
    let half = lane >> 4;
    let sl = lane & 15;
    let sl_off_s = x_sh_s + (sl << 4);
    let sc_sh = (lane & 3) << 3;
    let s_quad_off = if lane < 8 {
        (lane << 2) as usize
    } else if lane < 16 {
        (160 + ((lane - 8) << 2)) as usize
    } else {
        0usize
    };
    let wt_base = wt + (l as usize * WT_STRIDE * 8) as u64;
    let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
    let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
    let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;

    // ---- Wave 1 (8/8 warps, `gq0 = s7_f4_map_quad(kvh, lq_s + wy)`) --------
    let gq0 = s7_f4_map_quad(kvh, lq_s + wy);
    let (tw0, tsc0, mat_q0) = if gq0 < Q_QUADS {
        let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
        (wq, sq, gq0)
    } else if gq0 < Q_QUADS + KV_QUADS {
        let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
        (wk, sk, gq0 - Q_QUADS)
    } else {
        let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
        (wv, sv, gq0 - Q_QUADS - KV_QUADS)
    };
    let w_ptr0 = tw0.add(mat_q0 as usize * 10240 + (lane * 32) as usize);
    let s_ptr0 = tsc0.add(mat_q0 as usize * 320 + s_quad_off);

    if preload.valid != 0 {
        // Overlap `B2`-preloaded `64 KB/SM` weight flight directly with E4M3 `x` staging (`0` PHIs).
        stage_qsa_x_e4m3_transposed(args, x_sh_s, tid_u);

        let mut acc_a0 = 0.0f32;
        let mut acc_a1 = 0.0f32;
        let mut acc_b0 = 0.0f32;
        let mut acc_b1 = 0.0f32;

        // Step 0 (`kb = 0`): consume `preload.w0a/w0b/sc0`, issue `kb = 2`.
        let (w2a, sc2, w2b) = {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(preload.sc0, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b = qsa_ue8m0_to_f32_u32(
                (warp::shuffle(preload.sc0, 8 + (lane >> 2)) >> sc_sh) & 0xFF,
            );
            let (da, db) = qsa_dot32_pair_e4m3_transposed_u64(
                preload.w0a,
                preload.w0b,
                sl_off_s + (half << 11),
            );
            let na = super::w_ldg_v4_u64(w_ptr0.add(2048) as *const u32);
            let ns = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add(64) as *const u32)
            } else {
                0u32
            };
            let nb = super::w_ldg_v4_u64(w_ptr0.add(7168) as *const u32);
            if (lane & 3) == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(4096));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(9216));
            }
            acc_a0 = scl_a.mul_add(da, acc_a0);
            acc_b0 = scl_b.mul_add(db, acc_b0);
            (na, ns, nb)
        };
        // Step 1 (`kb = 1`): consume `preload.w1a/w1b/sc1`, issue `kb = 3`.
        let (w3a, sc3, w3b) = {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(preload.sc1, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b = qsa_ue8m0_to_f32_u32(
                (warp::shuffle(preload.sc1, 8 + (lane >> 2)) >> sc_sh) & 0xFF,
            );
            let (da, db) = qsa_dot32_pair_e4m3_transposed_u64(
                preload.w1a,
                preload.w1b,
                sl_off_s + ((2 + half) << 11),
            );
            let na = super::w_ldg_v4_u64(w_ptr0.add(3072) as *const u32);
            let ns = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add(96) as *const u32)
            } else {
                0u32
            };
            let nb = super::w_ldg_v4_u64(w_ptr0.add(8192) as *const u32);
            acc_a0 = scl_a.mul_add(da, acc_a0);
            acc_b0 = scl_b.mul_add(db, acc_b0);
            (na, ns, nb)
        };
        // Step 2 (`kb = 2`): issue `kb = 4`.
        let (w4a, sc4, w4b) = {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc2, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let kc = if half == 0 { 4u32 } else { 0u32 };
            let (da, db) = qsa_dot32_pair_e4m3_transposed_u64(w2a, w2b, sl_off_s + (kc << 11));
            let na = super::w_ldg_v4_u64(w_ptr0.add(4096) as *const u32);
            let ns = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add(128) as *const u32)
            } else {
                0u32
            };
            let nb = super::w_ldg_v4_u64(w_ptr0.add(9216) as *const u32);
            if half == 0 {
                acc_a0 = scl_a.mul_add(da, acc_a0);
                acc_b0 = scl_b.mul_add(db, acc_b0);
            } else {
                acc_a1 = scl_a.mul_add(da, acc_a1);
                acc_b1 = scl_b.mul_add(db, acc_b1);
            }
            (na, ns, nb)
        };
        // Step 3 (`kb = 3`)
        {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc3, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc3, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let (da, db) =
                qsa_dot32_pair_e4m3_transposed_u64(w3a, w3b, sl_off_s + ((1 + half) << 11));
            acc_a1 = scl_a.mul_add(da, acc_a1);
            acc_b1 = scl_b.mul_add(db, acc_b1);
            // Lowest-GPR point (`w3a/w3b` dead): pre-warm Wave-2 tail row weights + UE8M0 scales.
            if n_quads > 8 && wy < 4 && (lane & 3) == 0 {
                let gq_t = s7_f4_map_quad(kvh, lq_s + 8);
                let gr_t = (gq_t << 2) + wy;
                let (tw_t, tsc_t, mr_t) = if gr_t < M_ROWS as u32 {
                    let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
                    (wq, sq, gr_t)
                } else if gr_t < M_ROWS as u32 + M_ROWS_KV as u32 {
                    let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
                    (wk, sk, gr_t - M_ROWS as u32)
                } else {
                    let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
                    (wv, sv, gr_t - M_ROWS as u32 - M_ROWS_KV as u32)
                };
                let wp_t = tw_t.add(mr_t as usize * 2560 + (lane * 32) as usize);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t);
                ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t.add(1024));
                if half == 0 {
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") wp_t.add(2048));
                }
                if lane == 0 {
                    let sp_t = tsc_t.add(mr_t as usize * 80);
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") sp_t);
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") sp_t.add(64));
                }
            }
        }
        // Step 4 (`kb = 4`)
        {
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc4, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc4, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let (da, db) =
                qsa_dot32_pair_e4m3_transposed_u64(w4a, w4b, sl_off_s + ((3 + half) << 11));
            acc_a1 = scl_a.mul_add(da, acc_a1);
            acc_b1 = scl_b.mul_add(db, acc_b1);
        }

        let (s_a0, s_a1, s_b0, s_b1) = qsa_warp_reduce4_sum_f32(acc_a0, acc_a1, acc_b0, acc_b1);
        if lane == 0 {
            qsa_store_quad(args, true, gq0, s_a0, s_a1, s_b0, s_b1);
        }
    } else {
        // Cold fallback (unpreloaded or 16-B-only aligned synthetic test).
        let w_al32 = (((wq as usize) | (wk as usize) | (wv as usize)) & 31) == 0;
        stage_qsa_x_e4m3_transposed(args, x_sh_s, tid_u);
        let mut acc_a0 = 0.0f32;
        let mut acc_a1 = 0.0f32;
        let mut acc_b0 = 0.0f32;
        let mut acc_b1 = 0.0f32;
        let mut kb = 0u32;
        while kb < 5 {
            let wp = w_ptr0.add((kb * 1024) as usize);
            let wa = qsa_load_w32(wp, w_al32);
            let wb = qsa_load_w32(wp.add(5120), w_al32);
            let sc = if lane < 16 {
                qsa_ld_cs_u32(s_ptr0.add((kb * 32) as usize) as *const u32)
            } else {
                0u32
            };
            let scl_a = qsa_ue8m0_to_f32_u32((warp::shuffle(sc, lane >> 2) >> sc_sh) & 0xFF);
            let scl_b =
                qsa_ue8m0_to_f32_u32((warp::shuffle(sc, 8 + (lane >> 2)) >> sc_sh) & 0xFF);
            let kc_raw = (kb << 1) + half;
            let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
            let (da, db) = qsa_dot32_pair_e4m3_transposed(wa, wb, sl_off_s + (kc << 11));
            if kc_raw < 5 {
                acc_a0 = scl_a.mul_add(da, acc_a0);
                acc_b0 = scl_b.mul_add(db, acc_b0);
            } else {
                acc_a1 = scl_a.mul_add(da, acc_a1);
                acc_b1 = scl_b.mul_add(db, acc_b1);
            }
            kb += 1;
        }
        let (s_a0, s_a1, s_b0, s_b1) = qsa_warp_reduce4_sum_f32(acc_a0, acc_a1, acc_b0, acc_b1);
        if lane == 0 {
            qsa_store_quad(args, true, gq0, s_a0, s_a1, s_b0, s_b1);
        }
    }

    // ---- Wave 2: `0` or `4` tail rows (`n_quads == 9` -> `wy < 4`, 1 row/warp, 0-ULP exact)
    if n_quads > 8 && wy < 4 {
        let gq_tail = s7_f4_map_quad(kvh, lq_s + 8);
        let g_row = (gq_tail << 2) + wy;
        let (tw, tsc, mat_row) = if g_row < M_ROWS as u32 {
            let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
            (wq, sq, g_row)
        } else if g_row < M_ROWS as u32 + M_ROWS_KV as u32 {
            let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
            (wk, sk, g_row - M_ROWS as u32)
        } else {
            let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
            (wv, sv, g_row - M_ROWS as u32 - M_ROWS_KV as u32)
        };
        let w_ptr = tw.add(mat_row as usize * 2560 + (lane * 32) as usize);
        let s_ptr = tsc.add(mat_row as usize * 80 + ((lane & 7) << 2) as usize);

        // Issue all 3 K-steps (`2.5 KB/warp`, `20 KB/SM`) up front with ZERO PHI `MOV`s.
        let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
        let sc0 = if lane < 8 {
            qsa_ld_cs_u32(s_ptr as *const u32)
        } else {
            0u32
        };
        let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
        let sc1 = if lane < 8 {
            qsa_ld_cs_u32(s_ptr.add(32) as *const u32)
        } else {
            0u32
        };
        let w2 = if half == 0 {
            super::w_ldg_v4_u64(w_ptr.add(2048) as *const u32)
        } else {
            (0u64, 0u64, 0u64, 0u64)
        };
        let sc2 = if lane < 4 {
            qsa_ld_cs_u32(s_ptr.add(64) as *const u32)
        } else {
            0u32
        };

        let scl0 = qsa_ue8m0_to_f32_u32((warp::shuffle(sc0, lane >> 2) >> sc_sh) & 0xFF);
        let scl1 = qsa_ue8m0_to_f32_u32((warp::shuffle(sc1, lane >> 2) >> sc_sh) & 0xFF);
        let scl2 = qsa_ue8m0_to_f32_u32((warp::shuffle(sc2, lane >> 2) >> sc_sh) & 0xFF);

        let d0 = qsa_dot32_single_e4m3_transposed_u64(w0, sl_off_s + (half << 11));
        let mut acc = scl0.mul_add(d0, 0.0f32);
        let d1 = qsa_dot32_single_e4m3_transposed_u64(w1, sl_off_s + ((2 + half) << 11));
        acc = scl1.mul_add(d1, acc);
        if half == 0 {
            let d2 = qsa_dot32_single_e4m3_transposed_u64(w2, sl_off_s + (4 << 11));
            acc = scl2.mul_add(d2, acc);
        }

        acc += warp::shuffle_xor_f32(acc, 16);
        acc += warp::shuffle_xor_f32(acc, 8);
        acc += warp::shuffle_xor_f32(acc, 4);
        acc += warp::shuffle_xor_f32(acc, 2);
        acc += warp::shuffle_xor_f32(acc, 1);
        if lane == 0 {
            let (out_p, r) = if g_row < M_ROWS as u32 {
                (
                    *((args + (A_OUT as u64) * 8) as *const u64) as *mut f32,
                    g_row as usize,
                )
            } else if g_row < M_ROWS as u32 + M_ROWS_KV as u32 {
                (
                    *((args + (KV_KO_SLOT as u64) * 8) as *const u64) as *mut f32,
                    (g_row - M_ROWS as u32) as usize,
                )
            } else {
                (
                    *((args + (KV_VO_SLOT as u64) * 8) as *const u64) as *mut f32,
                    (g_row - M_ROWS as u32 - M_ROWS_KV as u32) as usize,
                )
            };
            *out_p.add(r) = acc;
        }
    }

    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
}

/// Stage-7 `S7-F4` locked entrypoint called by `fused.rs::decode_round`:
/// orchestrates Phase 1 (`qsa_q_kv`) -> `qsa_kvh_ctr[kvh]` -> Phase 2 (`qsa_prep_attn_merge`,
/// with idle-CTA bypass) -> `qsa_half_ctr[kvh]` -> Phase 3 (`out_proj_mxfp8_half_dec_cta_inner`)
/// -> `op_pair_ctr[lx]` with opaque `ptx_asm!` lifetime fences and local `(ctr, gen)` reload (`-3` GPRs).
#[inline(always)]
pub(crate) unsafe fn run_s7_f4_qsa_fused(
    cx: &Ctx,
    l: u32,
    s7_ctr_base: u64,
    _s7_gen: u32,
    preload: QsaWave1Preload,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    if (l & 3) != 3 || cx.is_barrier_walk() || s7_ctr_base == 0 || cx.bx >= FUSED_CTAS {
        return;
    }

    run_s7_f4_qsa_q_kv_half(
        cx.wt,
        cx.args,
        l,
        cx.bx as u32,
        cx.tid as u32,
        cx.sh_f32(0),
        preload,
    );

    // Opaque lifetime fence Phase 1 -> Phase 2 (kills all Phase 1 GPRs + `wt`).
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );

    {
        let (ctr_u, gen_u) = s7_reload_dec_ctr_gen(dt_u);
        let kvh = bx_u / HALF_CTAS;
        if tid_u == 0 {
            let kvh_ctr_sig = (ctr_u + 3328 + (kvh as u64) * 128) as *mut u32;
            ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], 1;",
                in("l") kvh_ctr_sig,
                clobber("memory"),
            );
        }
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let lx = bx_u - kvh * HALF_CTAS;
        let qidx = (l_u + 1) / 4 - 1;
        let gen_qsa = gen_u.wrapping_sub(1).wrapping_mul(12).wrapping_add(qidx + 1);
        super::fused_st_attn_part::run_s7_f4_prep_attn_half(
            &lcx,
            l_u,
            kvh,
            lx,
            core::ptr::null(),
            gen_qsa.wrapping_mul(HALF_CTAS),
            core::ptr::null_mut(),
        );
    }

    // Opaque lifetime fence Phase 2 -> Phase 3 (kills all Phase 2 GPRs).
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );

    {
        let (ctr_u, gen_u) = s7_reload_dec_ctr_gen(dt_u);
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: 0,
        };
        let kvh = bx_u / HALF_CTAS;
        let lx = bx_u - kvh * HALF_CTAS;
        let qidx = (l_u + 1) / 4 - 1;
        let gen_qsa = gen_u.wrapping_sub(1).wrapping_mul(12).wrapping_add(qidx + 1);
        let half_ctr = (ctr_u + 3584 + (kvh as u64) * 128) as *const u32;
        let op_pair_ctr = (ctr_u + 4096 + (lx as u64) * 64) as *mut u32;
        super::fused_st_out_proj::run_s7_half_dec(
            &lcx,
            l_u,
            lx,
            kvh,
            half_ctr,
            gen_qsa.wrapping_mul(12),
            op_pair_ctr,
        );
    }
}

// ===========================================================================
// Stage-7C `S7C-F4`: Fused Verify `qsa_q_kv -> qsa_prep_attn_merge -> out_proj`
//   (`5 -> 1` grid barriers x 12 QSA layers = `-48` barriers/verify round,
//    `0` PHI `LDG.256 -> MOV` stalls, `0`-ULP `Plain == Spec` parity)
// ===========================================================================

/// Maps `kvh`-local 16-row tile `lt in 0..416` (`384` Q + `16` K + `16` V) to `(mat, r0)`:
/// - `mat = 0` (`Q`): `r0 = kvh * 6144 + lt * 16`
/// - `mat = 1` (`K`): `r0 = kvh * 256 + (lt - 384) * 16`
/// - `mat = 2` (`V`): `r0 = kvh * 256 + (lt - 400) * 16`
#[inline(always)]
fn s7c_f4_resolve_tile(kvh: u32, lt: u32) -> (u32, u32) {
    if lt < 384 {
        (0, kvh * 6144 + (lt << 4))
    } else if lt < 400 {
        (1, kvh * 256 + ((lt - 384) << 4))
    } else {
        (2, kvh * 256 + ((lt - 400) << 4))
    }
}

/// Maps `kvh`-local pair `lp in 0..3328` (`3,072` Q + `128` K + `128` V) to global pair `gp in 0..6656`.
#[inline(always)]
fn s7c_f4_map_pair(kvh: u32, lp: u32) -> u32 {
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    if lp < 3072 {
        kvh * 3072 + lp
    } else if lp < 3200 {
        Q_PAIRS + kvh * 128 + (lp - 3072)
    } else {
        Q_PAIRS + KV_PAIRS + kvh * 128 + (lp - 3200)
    }
}

/// Stage-7D `S7D-F4` Verify Pair-0 opening `2 x w_ldg_v4_u64` (`32 KB/SM`, `19` live GPRs) +
/// `2 x u32` scale preload issued between `HC_ATTN` `bv_arrive` and `bv_wait` (`12` QSA layers).
/// Strictly read-only on immutable weight tables (`0` traps, `0` spills, safe on barrier walk /
/// non-MXFP8 / 16-B-only synthetic tests).
#[inline(always)]
pub(crate) unsafe fn preload_verify_qsa_wave0(cx: &Ctx, l: u32) -> QsaWave1Preload {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const HALF_PAIRS: u32 = 3328; // 3072 Q + 128 K + 128 V
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    // Perturb `l` by `%ctaid.z` (always 0) to break `ptxas` Global CSE of `(l & 3)` across
    // `bv_wait` / `s7c_verify_ctr_bases_and_gen` into `run_s7c_f4_qsa_verify` (`0 B` spill).
    let mut l_chk = l;
    ptx_asm!(
        "{ .reg .u32 %%z; mov.u32 %%z, %%ctaid.z; add.u32 %0, %0, %%z; }",
        inout("+r") l_chk,
    );
    if (l_chk & 3) != 3
        || cx.is_barrier_walk()
        || cx.wt == 0
        || cx.args == 0
        || cx.bx >= FUSED_CTAS
        || !super::fused::MERGE_M23_LANDED
    {
        return QsaWave1Preload::invalid();
    }
    let wt_base = cx.wt + (l as usize * WT_STRIDE * 8) as u64;
    let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
    let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
    let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
    let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
    let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;
    let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
    if wq.is_null()
        || sq.is_null()
        || wk.is_null()
        || sk.is_null()
        || wv.is_null()
        || sv.is_null()
    {
        return QsaWave1Preload::invalid();
    }
    let wt_mxfp8 = *((wt_base + (WT_TRUNK_MXFP8 * 8) as u64) as *const u64) != 0;
    let mxfp8 = wt_mxfp8
        || ((sq as usize) > (wq as usize)
            && (sq as usize) - (wq as usize) == (M_ROWS as usize) * (K_DIM as usize));
    let w_al32 = (((wq as usize) | (wk as usize) | (wv as usize)) & 31) == 0;
    let s_al16 = (((sq as usize) | (sk as usize) | (sv as usize)) & 15) == 0;
    if !mxfp8 || !w_al32 || !s_al16 {
        return QsaWave1Preload::invalid();
    }

    let bx_u = cx.bx as u32;
    let tid_u = cx.tid as u32;
    let lane = tid_u & 31;
    let wy = tid_u >> 5;
    let kvh = bx_u / HALF_CTAS;
    let lx = bx_u - kvh * HALF_CTAS;

    if !super::fused::verify_simt_0ulp(cx.args) {
        let rr = lane >> 2;
        let q = lane & 3;
        let (sfa_lo, _) = super::tc_sfa_lane_info(lane);
        let lt_s = (lx * 416) / HALF_CTAS;
        let lt = lt_s + (wy >> 2);
        let sub_w = wy & 3;
        let (mat, r0) = s7c_f4_resolve_tile(kvh, lt);
        let (tw, tsc) = if mat == 0 {
            (wq, sq)
        } else if mat == 1 {
            (wk, sk)
        } else {
            (wv, sv)
        };
        let k_off = (sub_w << 7) + (q << 5);
        let p0 = tw.add(((r0 + rr) * 2560 + k_off) as usize);
        let p1 = tw.add(((r0 + rr + 8) * 2560 + k_off) as usize);
        let w0a = super::w_ldg_v4_u64(p0 as *const u32);
        let w0b = super::w_ldg_v4_u64(p1 as *const u32);
        let sc0 = super::tc_ld_nc_u32(
            tsc.add(((r0 + sfa_lo) * 80 + (sub_w << 2)) as usize) as *const u32,
        );
        if q == 0 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(512));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p1.add(512));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(1024));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p1.add(1024));
            // Warm all 16 rows x 80 B = 1,280 B (10+1 L2 lines) of Tiles 0 & 1 UE8M0 scales.
            let sl_p = (sub_w << 3) | rr;
            if sl_p <= 10 {
                let sc_off = if sl_p < 10 { sl_p << 7 } else { 1276u32 };
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") tsc.add((r0 * 80 + sc_off) as usize),
                );
            }
        }
        return QsaWave1Preload {
            w0a,
            w0b,
            w1a: (0, 0, 0, 0),
            w1b: (0, 0, 0, 0),
            sc0,
            sc1: 0,
            valid: 1,
        };
    }

    let lp_s = (lx * HALF_PAIRS) / HALF_CTAS;
    let gp0 = s7c_f4_map_pair(kvh, lp_s + wy);
    let (tw0, tsc0, mat_p0) = if gp0 < Q_PAIRS {
        (wq, sq, gp0)
    } else if gp0 < Q_PAIRS + KV_PAIRS {
        (wk, sk, gp0 - Q_PAIRS)
    } else {
        (wv, sv, gp0 - Q_PAIRS - KV_PAIRS)
    };
    let s_pair_off = ((lane & 7) << 2) as usize;
    let w_ptr0 = tw0.add(mat_p0 as usize * 5120 + (lane * 32) as usize);
    let s_ptr0 = tsc0.add(mat_p0 as usize * 160 + s_pair_off);

    let w0a = super::w_ldg_v4_u64(w_ptr0 as *const u32);
    let sc0 = if lane < 8 {
        qsa_ld_cs_u32(s_ptr0 as *const u32)
    } else {
        0u32
    };
    let w1a = super::w_ldg_v4_u64(w_ptr0.add(1024) as *const u32);
    let sc1 = if lane < 8 {
        qsa_ld_cs_u32(s_ptr0.add(32) as *const u32)
    } else {
        0u32
    };
    if (lane & 3) == 0 {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(2048));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") w_ptr0.add(3072));
    }
    if lane == 0 {
        ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr0.add(64));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") s_ptr0.add(128));
    }
    QsaWave1Preload {
        w0a,
        w0b: (0, 0, 0, 0),
        w1a,
        w1b: (0, 0, 0, 0),
        sc0,
        sc1,
        valid: 1,
    }
}

/// Pure-SSA 5-step unrolled Depth=2 MXFP8 pair evaluator for `1 <= n_rows_u <= 8` (`w_ldg_v4_u64`,
/// max `2` live weight tuples = `16` GPRs, single-pass `qsa_dot_tok8_u64` with `LDS.128` 4-tok
/// staging + hoisted power-of-2 `ds`, strict `0`-ULP parity with `qsa_mxfp8_pre_376_n8`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_eval_pair_n8_u64(
    w_ptr: *const u8,
    s_ptr: *const u8,
    w0: (u64, u64, u64, u64),
    sc0: u32,
    w1: (u64, u64, u64, u64),
    sc1: u32,
    args: u64,
    gp: u32,
    n_rows_u: u32,
    x_sh_s: u32,
    lane: u32,
    half: u32,
    sl: u32,
    sc_sh: u32,
) {
    const SH_XE_BYTES: u32 = 8 * 2560;
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256

    let mut acc0_0 = 0.0f32;
    let mut acc1_0 = 0.0f32;
    let mut acc0_1 = 0.0f32;
    let mut acc1_1 = 0.0f32;
    let mut acc0_2 = 0.0f32;
    let mut acc1_2 = 0.0f32;
    let mut acc0_3 = 0.0f32;
    let mut acc1_3 = 0.0f32;
    let mut acc0_4 = 0.0f32;
    let mut acc1_4 = 0.0f32;
    let mut acc0_5 = 0.0f32;
    let mut acc1_5 = 0.0f32;
    let mut acc0_6 = 0.0f32;
    let mut acc1_6 = 0.0f32;
    let mut acc0_7 = 0.0f32;
    let mut acc1_7 = 0.0f32;

    macro_rules! eval_kb_step {
        ($w_val:expr, $sc_val:expr, $kb_lit:literal) => {{
            let scl = qsa_ue8m0_to_f32_u32((warp::shuffle($sc_val, lane >> 2) >> sc_sh) & 0xFF);
            let kc_raw = ($kb_lit << 1) + half;
            let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
            let base_s = x_sh_s + (kc << 12) + (sl << 4);
            let xs_base_s = x_sh_s + SH_XE_BYTES + (((kc << 4) | sl) << 3);
            qsa_dot_tok8_u64(
                $w_val,
                scl,
                kc_raw,
                n_rows_u,
                base_s,
                xs_base_s,
                &mut acc0_0,
                &mut acc1_0,
                &mut acc0_1,
                &mut acc1_1,
                &mut acc0_2,
                &mut acc1_2,
                &mut acc0_3,
                &mut acc1_3,
                &mut acc0_4,
                &mut acc1_4,
                &mut acc0_5,
                &mut acc1_5,
                &mut acc0_6,
                &mut acc1_6,
                &mut acc0_7,
                &mut acc1_7,
            );
        }};
    }

    // Depth=2 pure-SSA schedule: consume current `w_k` (freeing 8 GPRs immediately) then issue
    // `w_{k+2}`, keeping `32 KB/SM` (`16` weight GPRs, never `24`) permanently in flight.
    eval_kb_step!(w0, sc0, 0u32);
    let w2 = super::w_ldg_v4_u64(w_ptr.add(2048) as *const u32);
    let sc2 = if lane < 8 {
        qsa_ld_cs_u32(s_ptr.add(64) as *const u32)
    } else {
        0u32
    };

    eval_kb_step!(w1, sc1, 1u32);
    let w3 = super::w_ldg_v4_u64(w_ptr.add(3072) as *const u32);
    let sc3 = if lane < 8 {
        qsa_ld_cs_u32(s_ptr.add(96) as *const u32)
    } else {
        0u32
    };

    eval_kb_step!(w2, sc2, 2u32);
    let w4 = super::w_ldg_v4_u64(w_ptr.add(4096) as *const u32);
    let sc4 = if lane < 8 {
        qsa_ld_cs_u32(s_ptr.add(128) as *const u32)
    } else {
        0u32
    };

    eval_kb_step!(w3, sc3, 3u32);
    eval_kb_step!(w4, sc4, 4u32);

    let (tile_out_slot, tile_m, r0) = if gp < Q_PAIRS {
        (PQ_OUT, M_ROWS as usize, (gp as usize) << 1)
    } else if gp < Q_PAIRS + KV_PAIRS {
        (PK_KO_SLOT, M_ROWS_KV, ((gp - Q_PAIRS) as usize) << 1)
    } else {
        (
            PK_VO_SLOT,
            M_ROWS_KV,
            ((gp - Q_PAIRS - KV_PAIRS) as usize) << 1,
        )
    };
    macro_rules! store_tok_s7c {
        ($tok:literal, $a0:ident, $a1:ident) => {
            if ($tok as u32) < n_rows_u {
                let (s0, s1) = qsa_warp_reduce2_sum_f32($a0, $a1);
                if lane == 0 {
                    let out_row = ap_row::<f32>(args, tile_out_slot, $tok, (tile_m * 4) as u64);
                    *out_row.add(r0) = s0;
                    *out_row.add(r0 + 1) = s1;
                }
            }
        };
    }
    store_tok_s7c!(0, acc0_0, acc1_0);
    store_tok_s7c!(1, acc0_1, acc1_1);
    store_tok_s7c!(2, acc0_2, acc1_2);
    store_tok_s7c!(3, acc0_3, acc1_3);
    if n_rows_u > 4 {
        store_tok_s7c!(4, acc0_4, acc1_4);
        store_tok_s7c!(5, acc0_5, acc1_5);
        store_tok_s7c!(6, acc0_6, acc1_6);
        store_tok_s7c!(7, acc0_7, acc1_7);
    }
}

/// Reloads `(tw, tsc, mat_p)` from L1-cached `wt_base` per pair so Phase 1 never holds all 6
/// weight/scale pointers (`12` GPRs) live across `qsa_eval_pair_n8_u64` (`0/0/0 B` spill).
#[inline(always)]
unsafe fn s7c_load_pair_ptrs(wt_base: u64, gp: u32) -> (*const u8, *const u8, u32) {
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    if gp < Q_PAIRS {
        let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
        let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
        (wq, sq, gp)
    } else if gp < Q_PAIRS + KV_PAIRS {
        let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
        let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
        (wk, sk, gp - Q_PAIRS)
    } else {
        let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;
        let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
        (wv, sv, gp - Q_PAIRS - KV_PAIRS)
    }
}

/// Stage-7C/7D `S7C-F4` Phase-1 `kvh`-localized Verify MXFP8 `qsa_q_kv` (`1 <= n_rows <= 8`):
/// - Each `kvh in 0..2` owns `3,328` pairs (`3,072` Q + `128` K + `128` V) across `188` CTAs
///   (`17..=18` pairs/CTA -> `2..3` pairs/warp).
/// - Consumes `preload_verify_qsa_wave0` (`32 KB/SM` Pair-0 `w0a/w1a/sc0/sc1` overlapping both
///   `HC_ATTN -> QSA` barrier RTT and `stage_qsa_x_e4m3_n8`), reloads `(tw, tsc)` from `wt_base`,
///   and ends with `bar.sync 0, 256` (`red.release.gpu` runs after the Phase-1->2 opaque fence so
///   `kvh_ctr` is never live across Phase 1 -> `0/0/0 B` local spill).
/// Default MXFP8 `m16n8k32` (`QMMA.SF`) Tensor Core Verify Phase-1 core for `S7C-F4` QSA Q/K/V:
/// - Bank 0 `SH[0..20480)`: pre-quantized E4M3 activations `[80][2][32] u32` + `SH[20480..21120)`:
///   UE8M0 scales `[8][80] u8` (`21,120 B <= 24,576 B`), skipping rows `4..8` when `n_rows_u <= 4`.
/// - Bank 1 `SH_VERIFY_EXT[0..8192)`: disjoint `sh_red_01` (`[0..4096)`) & `sh_red_2` (`[4096..8192)`).
/// - `416` contiguous 16-row tiles/half across `188` CTAs (`2..=3` tiles/CTA): Tiles `0` & `1` run
///   concurrently (`warps 0..3` & `4..7`, `5 x k128` `w_ldg_v4_u64` consuming `preload`), optional
///   Tile `2` splits `20 x k128` across all 8 warps.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_s7c_f4_ver_tc_core(
    wt: u64,
    args: u64,
    l: u32,
    bx_u: u32,
    tid_u: u32,
    n_rows_u: u32,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    preload: QsaWave1Preload,
    do_idx_fuse: bool,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const SH_TC_XS_OFF_B: u32 = 80 * 256; // 20,480 B
    const _: () = assert!(
        SH_TC_XS_OFF_B + 8 * 80 <= (super::fused::SH_F32 * 4) as u32
            && 8192 <= (super::fused::SH_VERIFY_EXT_F32 * 4) as u32
            && 416 / 188 == 2
            && 416u32.div_ceil(188) == 3
    );

    let kvh = bx_u / HALF_CTAS;
    let lx = bx_u - kvh * HALF_CTAS;
    let lt_s = (lx * 416) / HALF_CTAS;
    let lt_e = ((lx + 1) * 416) / HALF_CTAS;
    let n_tiles = lt_e - lt_s; // 2 or 3
    let two_rank = lx - (lx * 40) / HALF_CTAS;
    let t2_is_idx = do_idx_fuse && n_tiles == 2 && two_rank < 20;
    let has_t2 = n_tiles == 3 || t2_is_idx;

    let wt_base = wt + (l as usize * WT_STRIDE * 8) as u64;
    let sh0_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let she_s = shared::cvta_generic_to_shared_u32(sh_ext0 as *const u8);
    let sh_xs_s = sh0_s + SH_TC_XS_OFF_B;
    // Overlap Tiles 0 & 1 chunks `s = 1..4` + all 1,280 B UE8M0 scales (and `s = 0` when
    // `preload.valid == 0`) L2 prefetch with `tc_stage_x_e4m3_groups` (`+0` GPRs across MMA)!
    if (tid_u & 3) == 0 {
        let wy_p = tid_u >> 5;
        let rr_p = (tid_u & 31) >> 2;
        let t_half_p = wy_p >> 2;
        let sub_w_p = wy_p & 3;
        let (mat_p, r0_p) = s7c_f4_resolve_tile(kvh, lt_s + t_half_p);
        let tw_p = if mat_p == 0 {
            *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8
        } else if mat_p == 1 {
            *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8
        } else {
            *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8
        };
        let p0 = tw_p.add(((r0_p + rr_p) * 2560 + (sub_w_p << 7)) as usize);
        if preload.valid == 0 {
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0);
            ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560));
        }
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(512));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 512));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(1024));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 1024));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(1536));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 1536));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(2048));
        ptx_asm!("prefetch.global.L2 [%0];", in("l") p0.add(8 * 2560 + 2048));
        let sl_p = (sub_w_p << 3) | rr_p;
        if sl_p <= 10 {
            let tsc_p = if mat_p == 0 {
                *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8
            } else if mat_p == 1 {
                *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8
            } else {
                *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8
            };
            let sc_off = if sl_p < 10 { sl_p << 7 } else { 1276u32 };
            ptx_asm!(
                "prefetch.global.L2 [%0];",
                in("l") tsc_p.add((r0_p * 80 + sc_off) as usize),
            );
        }
    }
    let x_base = arg_u64(args, PQ_X) as *const f32;
    super::tc_stage_x_e4m3_groups::<80>(x_base, 2560, 0, n_rows_u, sh0_s, sh_xs_s, tid_u);
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));

    let wy = tid_u >> 5;
    let lane = tid_u & 31;
    let rr = lane >> 2;
    let q = lane & 3;
    let c0 = q << 1;
    let tok_live = rr < n_rows_u;
    let (sfa_lo, src_lane_hi) = super::tc_sfa_lane_info(lane);
    let lane_x_off = sh0_s + (lane << 2);
    let tok_xs_off = sh_xs_s + rr * 80;

    macro_rules! load_mat_ptrs {
        ($mat:expr) => {{
            if $mat == 0 {
                (
                    *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8,
                    *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8,
                )
            } else if $mat == 1 {
                (
                    *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8,
                    *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8,
                )
            } else {
                (
                    *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8,
                    *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8,
                )
            }
        }};
    }

    // ---- Tiles 0 & 1 concurrently (DEPTH=2 double-buffered + 2x L2 prefetch, 0 inter-tile bar!) ----
    let (t2_w0, t2_w1, t2_sc) = {
        let t_half = wy >> 2;
        let sub_w = wy & 3;
        let (mat, r0) = s7c_f4_resolve_tile(kvh, lt_s + t_half);
        let (tw, tsc) = load_mat_ptrs!(mat);
        let w_row0 = tw.add(((r0 + rr) * 2560 + (q << 5)) as usize);
        let sc_row = tsc.add(((r0 + sfa_lo) * 80) as usize);

        let (mut cw0, mut cw1, mut csc) = if preload.valid != 0 {
            (preload.w0a, preload.w0b, preload.sc0)
        } else {
            let k_b = (sub_w << 7) as usize;
            (
                super::w_ldg_v4_u64(w_row0.add(k_b) as *const u32),
                super::w_ldg_v4_u64(w_row0.add(8 * 2560 + k_b) as *const u32),
                super::tc_ld_nc_u32(sc_row.add((sub_w << 2) as usize) as *const u32),
            )
        };
        let s1_c = 4 + sub_w;
        let s1_b = (s1_c << 7) as usize;
        let mut nw0 = super::w_ldg_v4_u64(w_row0.add(s1_b) as *const u32);
        let mut nw1 = super::w_ldg_v4_u64(w_row0.add(8 * 2560 + s1_b) as *const u32);
        let mut nsc = super::tc_ld_nc_u32(sc_row.add((s1_c << 2) as usize) as *const u32);
        if q == 0 {
            let b0 = (sub_w << 7) as usize;
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(b0 + 1024));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 2560 + b0 + 1024));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(b0 + 1536));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 2560 + b0 + 1536));
        }

        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;
        let mut d3 = 0.0f32;
        let mut s = 0u32;
        while s < 5 {
            ptx_asm!("", inout("+r") s);
            let c128 = (s << 2) + sub_w;
            let g0 = c128 << 2;
            let sfb4 = if tok_live {
                super::tc_lds_u32_s(tok_xs_off + g0)
            } else {
                0x7F7F_7F7F
            };
            (d0, d1, d2, d3) = super::tc_m16n8k32_k128_step(
                d0,
                d1,
                d2,
                d3,
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_off + (g0 << 8),
                sfb4,
                tok_live,
                q,
            );
            cw0 = nw0;
            cw1 = nw1;
            csc = nsc;
            if s + 2 < 5 {
                let n_c128 = ((s + 2) << 2) + sub_w;
                let nk_b = (n_c128 << 7) as usize;
                nw0 = super::w_ldg_v4_u64(w_row0.add(nk_b) as *const u32);
                nw1 = super::w_ldg_v4_u64(w_row0.add(8 * 2560 + nk_b) as *const u32);
                nsc = super::tc_ld_nc_u32(sc_row.add((n_c128 << 2) as usize) as *const u32);
                if s == 0 && q == 0 {
                    let b4 = ((16 + sub_w) << 7) as usize;
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(b4));
                    ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 2560 + b4));
                    if sub_w == 0 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(64));
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(8 * 80 + 64));
                    }
                } else if (s == 1 || s == 2) && has_t2 && q == 0 {
                    // Deepen Tile-2 lookahead across `s == 1` (Step-0 weights + all 1,280 B UE8M0
                    // scales) and `s == 2` (Step-1 + Step-2 tail weights) with +0 GPRs across MMA
                    // (also covers fused `idx_project_qk` tiles on 2-tile CTAs `two_rank < 20`).
                    let (tw2, tsc2, r0_2) = if t2_is_idx {
                        let qi2 = ((l + 1) / 4 - 1) as usize;
                        let r0_idx = if two_rank < 16 {
                            (kvh * 16 + two_rank) * 16
                        } else {
                            512 + (kvh * 4 + (two_rank - 16)) * 16
                        };
                        (
                            *(arg_u64(args, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB)
                                as *const u64)
                                .add(qi2) as *const u8,
                            *(arg_u64(args, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB)
                                as *const u64)
                                .add(qi2) as *const u8,
                            r0_idx,
                        )
                    } else {
                        let (mat2, r0_2) = s7c_f4_resolve_tile(kvh, lt_s + 2);
                        let (tw2, tsc2) = load_mat_ptrs!(mat2);
                        (tw2, tsc2, r0_2)
                    };
                    let p2 = tw2.add(((r0_2 + rr) * 2560 + (wy << 7)) as usize);
                    if s == 1 {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2);
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(8 * 2560));
                        let sl2 = (wy << 3) | rr;
                        if sl2 <= 10 {
                            let sc_off = if sl2 < 10 { sl2 << 7 } else { 1276u32 };
                            ptx_asm!(
                                "prefetch.global.L2 [%0];",
                                in("l") tsc2.add((r0_2 * 80 + sc_off) as usize),
                            );
                        }
                    } else {
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(1024));
                        ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(8 * 2560 + 1024));
                        if wy < 4 {
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(2048));
                            ptx_asm!("prefetch.global.L2 [%0];", in("l") p2.add(8 * 2560 + 2048));
                        }
                    }
                }
            } else if s == 3 && has_t2 {
                let (tw2, tsc2, r0_2) = if t2_is_idx {
                    let qi2 = ((l + 1) / 4 - 1) as usize;
                    let r0_idx = if two_rank < 16 {
                        (kvh * 16 + two_rank) * 16
                    } else {
                        512 + (kvh * 4 + (two_rank - 16)) * 16
                    };
                    (
                        *(arg_u64(args, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB)
                            as *const u64)
                            .add(qi2) as *const u8,
                        *(arg_u64(args, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB)
                            as *const u64)
                            .add(qi2) as *const u8,
                        r0_idx,
                    )
                } else {
                    let (mat2, r0_2) = s7c_f4_resolve_tile(kvh, lt_s + 2);
                    let (tw2, tsc2) = load_mat_ptrs!(mat2);
                    (tw2, tsc2, r0_2)
                };
                let p2 = tw2.add(((r0_2 + rr) * 2560 + (q << 5) + (wy << 7)) as usize);
                nw0 = super::w_ldg_v4_u64(p2 as *const u32);
                nw1 = super::w_ldg_v4_u64(p2.add(8 * 2560) as *const u32);
                nsc = super::tc_ld_nc_u32(
                    tsc2.add(((r0_2 + sfa_lo) * 80 + (wy << 2)) as usize) as *const u32,
                );
            }
            s += 1;
        }

        let red_w = she_s + (wy << 9);
        if c0 < n_rows_u {
            super::tc_sts_f32_s(red_w + ((c0 << 4) + rr) * 4, d0);
            super::tc_sts_f32_s(red_w + ((c0 << 4) + rr + 8) * 4, d2);
        }
        if c0 + 1 < n_rows_u {
            super::tc_sts_f32_s(red_w + (((c0 + 1) << 4) + rr) * 4, d1);
            super::tc_sts_f32_s(red_w + (((c0 + 1) << 4) + rr + 8) * 4, d3);
        }
        (cw0, cw1, csc)
    };

    // ---- Optional Tile 2 (`n_tiles == 3`, OR fused `idx_qk` on `two_rank < 20`, DEPTH=2!) ----
    if has_t2 {
        let (tw, tsc, r0) = if t2_is_idx {
            let qi2 = ((l + 1) / 4 - 1) as usize;
            let r0_idx = if two_rank < 16 {
                (kvh * 16 + two_rank) * 16
            } else {
                512 + (kvh * 4 + (two_rank - 16)) * 16
            };
            (
                *(arg_u64(args, super::fused_st_qsa_prep::AP_IDX_QK_W_TAB) as *const u64)
                    .add(qi2) as *const u8,
                *(arg_u64(args, super::fused_st_qsa_prep::AP_IDX_QK_S_TAB) as *const u64)
                    .add(qi2) as *const u8,
                r0_idx,
            )
        } else {
            let (mat, r0) = s7c_f4_resolve_tile(kvh, lt_s + 2);
            let (tw, tsc) = load_mat_ptrs!(mat);
            (tw, tsc, r0)
        };
        let w_row0 = tw.add(((r0 + rr) * 2560 + (q << 5)) as usize);
        let sc_row = tsc.add(((r0 + sfa_lo) * 80) as usize);

        let mut cw0 = t2_w0;
        let mut cw1 = t2_w1;
        let mut csc = t2_sc;
        let c1 = wy + 8;
        let nw0 = super::w_ldg_v4_u64(w_row0.add((c1 << 7) as usize) as *const u32);
        let nw1 = super::w_ldg_v4_u64(w_row0.add(8 * 2560 + ((c1 << 7) as usize)) as *const u32);
        let nsc = super::tc_ld_nc_u32(sc_row.add((c1 << 2) as usize) as *const u32);
        if wy < 4 && q == 0 {
            let b2 = ((wy + 16) << 7) as usize;
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(b2));
            ptx_asm!("prefetch.global.L2 [%0];", in("l") w_row0.add(8 * 2560 + b2));
            if wy == 0 {
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(64));
                ptx_asm!("prefetch.global.L2 [%0];", in("l") sc_row.add(8 * 80 + 64));
            }
        }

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
            cw0,
            cw1,
            csc,
            src_lane_hi,
            lane_x_off + (g0_0 << 8),
            sfb4_0,
            tok_live,
            q,
        );
        if wy < 4 {
            let c2 = wy + 16;
            cw0 = super::w_ldg_v4_u64(w_row0.add((c2 << 7) as usize) as *const u32);
            cw1 = super::w_ldg_v4_u64(w_row0.add(8 * 2560 + ((c2 << 7) as usize)) as *const u32);
            csc = super::tc_ld_nc_u32(sc_row.add((c2 << 2) as usize) as *const u32);
        }
        let g0_1 = c1 << 2;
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
            nw0,
            nw1,
            nsc,
            src_lane_hi,
            lane_x_off + (g0_1 << 8),
            sfb4_1,
            tok_live,
            q,
        );
        if wy < 4 {
            let g0_2 = (wy + 16) << 2;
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
                cw0,
                cw1,
                csc,
                src_lane_hi,
                lane_x_off + (g0_2 << 8),
                sfb4_2,
                tok_live,
                q,
            );
        }
        let red_w2 = she_s + 4096 + (wy << 9);
        if c0 < n_rows_u {
            super::tc_sts_f32_s(red_w2 + ((c0 << 4) + rr) * 4, d0);
            super::tc_sts_f32_s(red_w2 + ((c0 << 4) + rr + 8) * 4, d2);
        }
        if c0 + 1 < n_rows_u {
            super::tc_sts_f32_s(red_w2 + (((c0 + 1) << 4) + rr) * 4, d1);
            super::tc_sts_f32_s(red_w2 + (((c0 + 1) << 4) + rr + 8) * 4, d3);
        }
    }

    // Single closing reduction barrier for ALL tiles + 16x coalesced epilogue stores.
    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    let mut e_args = args;
    let mut e_she_s = she_s;
    let mut e_bx = bx_u;
    let mut e_tid = tid_u;
    let mut e_nr_meta = n_rows_u | (if do_idx_fuse { 256u32 } else { 0u32 });
    ptx_asm!(
        "",
        inout("+l") e_args,
        inout("+r") e_she_s,
        inout("+r") e_bx,
        inout("+r") e_tid,
        inout("+r") e_nr_meta,
        clobber("memory"),
    );

    let e_do_idx = (e_nr_meta >> 8) != 0;
    let e_nr = e_nr_meta & 0xFF;
    let kvh_e = e_bx / HALF_CTAS;
    let lx_e = e_bx - kvh_e * HALF_CTAS;
    let lt_s_e = (lx_e * 416) / HALF_CTAS;
    let lt_e_e = ((lx_e + 1) * 416) / HALF_CTAS;
    let n_tiles_e = lt_e_e - lt_s_e;
    let two_rank_e = lx_e - (lx_e * 40) / HALF_CTAS;
    let t2_is_idx_e = e_do_idx && n_tiles_e == 2 && two_rank_e < 20;
    let has_t2_e = n_tiles_e == 3 || t2_is_idx_e;

    {
        let t_idx = e_tid >> 7;
        let tok = (e_tid >> 4) & 7;
        let r_loc = e_tid & 15;
        if tok < e_nr {
            let w_base = t_idx << 2;
            let cell = ((tok << 4) + r_loc) * 4;
            let mut sum = super::tc_lds_f32_s(e_she_s + (w_base << 9) + cell);
            sum += super::tc_lds_f32_s(e_she_s + ((w_base + 1) << 9) + cell);
            sum += super::tc_lds_f32_s(e_she_s + ((w_base + 2) << 9) + cell);
            sum += super::tc_lds_f32_s(e_she_s + ((w_base + 3) << 9) + cell);
            let (mat, r0) = s7c_f4_resolve_tile(kvh_e, lt_s_e + t_idx);
            let (out_slot, tile_m) = if mat == 0 {
                (PQ_OUT, M_ROWS as usize)
            } else if mat == 1 {
                (PK_KO_SLOT, M_ROWS_KV)
            } else {
                (PK_VO_SLOT, M_ROWS_KV)
            };
            let out_row = ap_row::<f32>(e_args, out_slot, tok, (tile_m * 4) as u64);
            *out_row.add((r0 + r_loc) as usize) = sum;
        }
    }
    if has_t2_e {
        let t2_toks = if t2_is_idx_e && two_rank_e < 16 {
            1u32
        } else {
            e_nr
        };
        if e_tid < (t2_toks << 4) {
            let tok = e_tid >> 4;
            let r_loc = e_tid & 15;
            let base2 = e_she_s + 4096 + ((tok << 4) + r_loc) * 4;
            let mut sum = super::tc_lds_f32_s(base2);
            sum += super::tc_lds_f32_s(base2 + 512);
            sum += super::tc_lds_f32_s(base2 + 1024);
            sum += super::tc_lds_f32_s(base2 + 1536);
            sum += super::tc_lds_f32_s(base2 + 2048);
            sum += super::tc_lds_f32_s(base2 + 2560);
            sum += super::tc_lds_f32_s(base2 + 3072);
            sum += super::tc_lds_f32_s(base2 + 3584);
            if t2_is_idx_e {
                if two_rank_e < 16 {
                    let q_raw =
                        arg_u64(e_args, super::fused_st_qsa_prep::AP_IDX_Q_RAW) as *mut f32;
                    *q_raw.add((kvh_e * 256 + two_rank_e * 16 + r_loc) as usize) = sum;
                } else {
                    let k_raw =
                        arg_u64(e_args, super::fused_st_qsa_prep::AP_IDX_K_RAW) as *mut f32;
                    *k_raw.add(
                        (tok as usize) * 128
                            + (kvh_e * 64 + (two_rank_e - 16) * 16 + r_loc) as usize,
                    ) = sum;
                }
            } else {
                let (mat, r0) = s7c_f4_resolve_tile(kvh_e, lt_s_e + 2);
                let (out_slot, tile_m) = if mat == 0 {
                    (PQ_OUT, M_ROWS as usize)
                } else if mat == 1 {
                    (PK_KO_SLOT, M_ROWS_KV)
                } else {
                    (PK_VO_SLOT, M_ROWS_KV)
                };
                let out_row = ap_row::<f32>(e_args, out_slot, tok, (tile_m * 4) as u64);
                *out_row.add((r0 + r_loc) as usize) = sum;
            }
        }
    }
    if e_do_idx && e_bx < 17 {
        let prefix_u = arg_u64(e_args, super::fused_st_attn_part::PP_PREFIX) as u32;
        if (prefix_u >> 2) > 2048 {
            let cand_a = arg_u64(e_args, super::fused_st_qsa_prep::AP_IDX_CAND_A) as *mut u32;
            let idx = (e_bx as usize) * 256 + (e_tid as usize);
            if idx < 4128 {
                *cand_a.add(idx) = 0;
            }
        }
    }

    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_s7c_f4_qsa_q_kv_verify_half(
    wt_in: u64,
    args_in: u64,
    l_in: u32,
    bx_in: u32,
    tid_in: u32,
    aux_in: u64,
    sh0: *mut f32,
    sh_ext0: *mut f32,
    preload: QsaWave1Preload,
) -> bool {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    const HALF_PAIRS: u32 = 3328; // 3072 Q + 128 K + 128 V
    const Q_PAIRS: u32 = M_ROWS as u32 / 2; // 6144
    const KV_PAIRS: u32 = M_ROWS_KV as u32 / 2; // 256
    const SH_XE_BYTES: usize = 8 * 2560; // 20,480 B
    const _: () = assert!(
        HALF_PAIRS == 3072 + 128 + 128
            && HALF_PAIRS * 2 == Q_PAIRS + 2 * KV_PAIRS
            && HALF_PAIRS / HALF_CTAS == 17
            && HALF_PAIRS.div_ceil(HALF_CTAS) == 18,
        "S7C-F4 Verify pair partition invariants drifted"
    );

    let mut wt = wt_in;
    let mut args = args_in;
    let mut l = l_in;
    let mut bx_u = bx_in;
    let mut tid_u = tid_in;
    let mut aux_u = aux_in;
    ptx_asm!(
        "",
        inout("+l") wt,
        inout("+l") args,
        inout("+r") l,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+l") aux_u,
        clobber("memory"),
    );

    let pq_rows = arg_u64(args, PQ_NROWS) as u32;
    let aux_lr = (aux_u & 0xF) as u32;
    let n_rows_u = if aux_lr > 0 && aux_lr < pq_rows {
        aux_lr
    } else {
        pq_rows
    };

    let wt_base = wt + (l as usize * WT_STRIDE * 8) as u64;
    let (w_al32, s_al4) = {
        let wq = *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8;
        let sq = *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8;
        let wk = *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8;
        let sk = *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8;
        let wv = *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8;
        let sv = *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8;
        let wt_mxfp8 = *((wt_base + (WT_TRUNK_MXFP8 * 8) as u64) as *const u64) != 0;
        let mxfp8 = wt_mxfp8
            || ((sq as usize) > (wq as usize)
                && (sq as usize) - (wq as usize) == (M_ROWS as usize) * (K_DIM as usize));
        if wq.is_null()
            || sq.is_null()
            || wk.is_null()
            || sk.is_null()
            || wv.is_null()
            || sv.is_null()
            || !mxfp8
            || n_rows_u == 0
            || n_rows_u > 8
            || arg_u64(args, PQ_X) == 0
            || arg_u64(args, PQ_OUT) == 0
            || arg_u64(args, PK_KO_SLOT) == 0
            || arg_u64(args, PK_VO_SLOT) == 0
        {
            ptx_asm!("trap;");
        }
        (
            (((wq as usize) | (wk as usize) | (wv as usize)) & 31) == 0,
            (((sq as usize) | (sk as usize) | (sv as usize)) & 3) == 0,
        )
    };

    if w_al32 && s_al4 && !super::fused::verify_simt_0ulp(args) {
        let do_idx_fuse = super::fused_st_attn_part::idx_can_sparse_ver_tc(args, l);
        qsa_s7c_f4_ver_tc_core(
            wt,
            args,
            l,
            bx_u,
            tid_u,
            n_rows_u,
            sh0,
            sh_ext0,
            preload,
            do_idx_fuse,
        );
        return do_idx_fuse;
    }

    let kvh = bx_u / HALF_CTAS;
    let lx = bx_u - kvh * HALF_CTAS;
    let lp_s = (lx * HALF_PAIRS) / HALF_CTAS;
    let lp_e = ((lx + 1) * HALF_PAIRS) / HALF_CTAS;
    let n_pairs = lp_e - lp_s; // 17 or 18

    let x_sh_s = shared::cvta_generic_to_shared_u32(sh0 as *const u8);
    let sh_xs_u8 = (sh0 as *mut u8).add(SH_XE_BYTES);
    let lane = tid_u & 31;
    let wy = tid_u >> 5;
    let half = lane >> 4;
    let sl = lane & 15;
    let sc_sh = (lane & 3) << 3;
    let s_pair_off = ((lane & 7) << 2) as usize;

    if preload.valid != 0 {
        // Hot path: Pair-0 `w0a/w1a/sc0/sc1` already in flight across `bv_wait` + E4M3 `x` staging.
        stage_qsa_x_e4m3_n8(args, PQ_X, n_rows_u, x_sh_s, sh_xs_u8, tid_u);

        let gp0 = s7c_f4_map_pair(kvh, lp_s + wy);
        let (tw0, tsc0, mat_p0) = s7c_load_pair_ptrs(wt_base, gp0);
        let w_ptr0 = tw0.add(mat_p0 as usize * 5120 + (lane * 32) as usize);
        let s_ptr0 = tsc0.add(mat_p0 as usize * 160 + s_pair_off);
        qsa_eval_pair_n8_u64(
            w_ptr0,
            s_ptr0,
            preload.w0a,
            preload.sc0,
            preload.w1a,
            preload.sc1,
            args,
            gp0,
            n_rows_u,
            x_sh_s,
            lane,
            half,
            sl,
            sc_sh,
        );

        let mut lp = wy + 8;
        while lp < n_pairs {
            let gp = s7c_f4_map_pair(kvh, lp_s + lp);
            let (tw, tsc, mat_p) = s7c_load_pair_ptrs(wt_base, gp);
            let w_ptr = tw.add(mat_p as usize * 5120 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_p as usize * 160 + s_pair_off);
            let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
            let sc0 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr as *const u32)
            } else {
                0u32
            };
            let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
            let sc1 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr.add(32) as *const u32)
            } else {
                0u32
            };
            qsa_eval_pair_n8_u64(
                w_ptr, s_ptr, w0, sc0, w1, sc1, args, gp, n_rows_u, x_sh_s, lane, half, sl, sc_sh,
            );
            lp += 8;
        }
    } else if w_al32 {
        // Unpreloaded 32-B-aligned path: overlap Pair-0 `2 x w_ldg_v4_u64` with `stage_qsa_x_e4m3_n8`.
        let gp0 = s7c_f4_map_pair(kvh, lp_s + wy);
        let (tw0, tsc0, mat_p0) = s7c_load_pair_ptrs(wt_base, gp0);
        let w_ptr0 = tw0.add(mat_p0 as usize * 5120 + (lane * 32) as usize);
        let s_ptr0 = tsc0.add(mat_p0 as usize * 160 + s_pair_off);
        let p0_w0 = super::w_ldg_v4_u64(w_ptr0 as *const u32);
        let p0_sc0 = if lane < 8 {
            qsa_ld_cs_u32(s_ptr0 as *const u32)
        } else {
            0u32
        };
        let p0_w1 = super::w_ldg_v4_u64(w_ptr0.add(1024) as *const u32);
        let p0_sc1 = if lane < 8 {
            qsa_ld_cs_u32(s_ptr0.add(32) as *const u32)
        } else {
            0u32
        };

        stage_qsa_x_e4m3_n8(args, PQ_X, n_rows_u, x_sh_s, sh_xs_u8, tid_u);

        qsa_eval_pair_n8_u64(
            w_ptr0, s_ptr0, p0_w0, p0_sc0, p0_w1, p0_sc1, args, gp0, n_rows_u, x_sh_s, lane, half,
            sl, sc_sh,
        );

        let mut lp = wy + 8;
        while lp < n_pairs {
            let gp = s7c_f4_map_pair(kvh, lp_s + lp);
            let (tw, tsc, mat_p) = s7c_load_pair_ptrs(wt_base, gp);
            let w_ptr = tw.add(mat_p as usize * 5120 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_p as usize * 160 + s_pair_off);
            let w0 = super::w_ldg_v4_u64(w_ptr as *const u32);
            let sc0 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr as *const u32)
            } else {
                0u32
            };
            let w1 = super::w_ldg_v4_u64(w_ptr.add(1024) as *const u32);
            let sc1 = if lane < 8 {
                qsa_ld_cs_u32(s_ptr.add(32) as *const u32)
            } else {
                0u32
            };
            qsa_eval_pair_n8_u64(
                w_ptr, s_ptr, w0, sc0, w1, sc1, args, gp, n_rows_u, x_sh_s, lane, half, sl, sc_sh,
            );
            lp += 8;
        }
    } else {
        // Cold 16-B-only aligned synthetic fallback (`0`-ULP identical).
        stage_qsa_x_e4m3_n8(args, PQ_X, n_rows_u, x_sh_s, sh_xs_u8, tid_u);
        let mut lp = wy;
        while lp < n_pairs {
            let gp = s7c_f4_map_pair(kvh, lp_s + lp);
            let (tw, tsc, mat_p) = s7c_load_pair_ptrs(wt_base, gp);
            let w_ptr = tw.add(mat_p as usize * 5120 + (lane * 32) as usize);
            let s_ptr = tsc.add(mat_p as usize * 160 + s_pair_off);
            let mut acc0_0 = 0.0f32;
            let mut acc1_0 = 0.0f32;
            let mut acc0_1 = 0.0f32;
            let mut acc1_1 = 0.0f32;
            let mut acc0_2 = 0.0f32;
            let mut acc1_2 = 0.0f32;
            let mut acc0_3 = 0.0f32;
            let mut acc1_3 = 0.0f32;
            let mut acc0_4 = 0.0f32;
            let mut acc1_4 = 0.0f32;
            let mut acc0_5 = 0.0f32;
            let mut acc1_5 = 0.0f32;
            let mut acc0_6 = 0.0f32;
            let mut acc1_6 = 0.0f32;
            let mut acc0_7 = 0.0f32;
            let mut acc1_7 = 0.0f32;
            let mut kb = 0u32;
            while kb < 5 {
                let wc = qsa_load_w32(w_ptr.add((kb as usize) * 1024), false);
                let w_u64 = (
                    (wc.0 as u64) | ((wc.1 as u64) << 32),
                    (wc.2 as u64) | ((wc.3 as u64) << 32),
                    (wc.4 as u64) | ((wc.5 as u64) << 32),
                    (wc.6 as u64) | ((wc.7 as u64) << 32),
                );
                let sc_cur = if lane < 8 {
                    qsa_ld_cs_u32(s_ptr.add((kb as usize) * 32) as *const u32)
                } else {
                    0u32
                };
                let scl = qsa_ue8m0_to_f32_u32((warp::shuffle(sc_cur, lane >> 2) >> sc_sh) & 0xFF);
                let kc_raw = (kb << 1) + half;
                let kc = if kc_raw >= 5 { kc_raw - 5 } else { kc_raw };
                let base_s = x_sh_s + (kc << 12) + (sl << 4);
                let xs_base_s = x_sh_s + SH_XE_BYTES as u32 + (((kc << 4) | sl) << 3);
                qsa_dot_tok8_u64(
                    w_u64,
                    scl,
                    kc_raw,
                    n_rows_u,
                    base_s,
                    xs_base_s,
                    &mut acc0_0,
                    &mut acc1_0,
                    &mut acc0_1,
                    &mut acc1_1,
                    &mut acc0_2,
                    &mut acc1_2,
                    &mut acc0_3,
                    &mut acc1_3,
                    &mut acc0_4,
                    &mut acc1_4,
                    &mut acc0_5,
                    &mut acc1_5,
                    &mut acc0_6,
                    &mut acc1_6,
                    &mut acc0_7,
                    &mut acc1_7,
                );
                kb += 1;
            }
            let (tile_out_slot, tile_m, r0) = if gp < Q_PAIRS {
                (PQ_OUT, M_ROWS as usize, (gp as usize) << 1)
            } else if gp < Q_PAIRS + KV_PAIRS {
                (PK_KO_SLOT, M_ROWS_KV, ((gp - Q_PAIRS) as usize) << 1)
            } else {
                (
                    PK_VO_SLOT,
                    M_ROWS_KV,
                    ((gp - Q_PAIRS - KV_PAIRS) as usize) << 1,
                )
            };
            macro_rules! store_tok_fb {
                ($tok:literal, $a0:ident, $a1:ident) => {
                    if ($tok as u32) < n_rows_u {
                        let (s0, s1) = qsa_warp_reduce2_sum_f32($a0, $a1);
                        if lane == 0 {
                            let out_row =
                                ap_row::<f32>(args, tile_out_slot, $tok, (tile_m * 4) as u64);
                            *out_row.add(r0) = s0;
                            *out_row.add(r0 + 1) = s1;
                        }
                    }
                };
            }
            store_tok_fb!(0, acc0_0, acc1_0);
            store_tok_fb!(1, acc0_1, acc1_1);
            store_tok_fb!(2, acc0_2, acc1_2);
            store_tok_fb!(3, acc0_3, acc1_3);
            if n_rows_u > 4 {
                store_tok_fb!(4, acc0_4, acc1_4);
                store_tok_fb!(5, acc0_5, acc1_5);
                store_tok_fb!(6, acc0_6, acc1_6);
                store_tok_fb!(7, acc0_7, acc1_7);
            }
            lp += 8;
        }
    }

    ptx_asm!("bar.sync 0, 256;", clobber("memory"));
    false
}

/// Stage-7C/7D `S7C-F4` frozen entrypoint called by `fused.rs::verify_round` (`5 -> 1` bar x 12 QSA
/// layers): consumes `preload_verify_qsa_wave0` (`12L` `HC_ATTN -> QSA` overlap), runs Phase 1
/// (`qsa_q_kv`) -> `ver_qsa_kvh_ctr[kvh]` (`+3328`, published after the Phase-1->2 opaque fence for
/// `0 B` spill) -> Phase 2 (`qsa_prep_attn_merge`, idle-CTA bypass) -> `ver_qsa_half_ctr[kvh]`
/// (`+3584`) -> Phase 3 (`fused_st_out_proj::run_s7c_half_verify8` on `ver_op_pair_ctr[lx]`
/// `+4096`) with opaque `ptx_asm!` lifetime fences between all 3 phases (`0/0/0 B` local spill).
#[inline(always)]
pub(crate) unsafe fn run_s7c_f4_qsa_verify(
    cx: &Ctx,
    l: u32,
    s7_ver_branch_base: u64,
    _s7_ver_gen: u32,
    preload: QsaWave1Preload,
) {
    const HALF_CTAS: u32 = (FUSED_CTAS / 2) as u32; // 188
    let mut l_chk = l;
    ptx_asm!(
        "{ .reg .u32 %%z; mov.u32 %%z, %%ctaid.z; sub.u32 %0, %0, %%z; }",
        inout("+r") l_chk,
    );
    if (l_chk & 3) != 3 || cx.is_barrier_walk() || s7_ver_branch_base == 0 || cx.bx >= FUSED_CTAS {
        return;
    }

    super::fused::stimer_mark(cx.dt, cx.wt, cx.args, 254);
    let idx_fused_done = run_s7c_f4_qsa_q_kv_verify_half(
        cx.wt,
        cx.args,
        l,
        cx.bx as u32,
        cx.tid as u32,
        cx.aux,
        cx.sh_f32(0),
        cx.sh_ext_f32(0),
        preload,
    );

    // Opaque lifetime fence Phase 1 -> Phase 2 (kills all Phase 1 GPRs + `wt`; `(ctr, gen)` are
    // reloaded locally from `dt` inside `attn_part` wait so neither spans Phase 1 or Phase 2).
    let mut dt_u = cx.dt;
    let mut args_u = cx.args;
    let mut bx_u = cx.bx as u32;
    let mut tid_u = cx.tid as u32;
    let mut l_u = l;
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    super::fused::stimer_mark(dt_u, 1, args_u, 16);

    {
        let ctr_u = s7c_reload_ver_branch_base(dt_u);
        let kvh = bx_u / HALF_CTAS;
        // Publish Phase-1 `qsa_q_kv` completion (`bar.sync 0, 256` already completed at Phase-1 exit).
        if tid_u == 0 {
            let kvh_ctr_sig = (ctr_u + 3328 + (kvh as u64) * 128) as *mut u32;
            ptx_asm!(
                "red.release.gpu.global.add.u32 [%0], 1;",
                in("l") kvh_ctr_sig,
                clobber("memory"),
            );
        }
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: cx.aux,
        };
        let lx = bx_u - kvh * HALF_CTAS;
        super::fused_st_attn_part::run_s7c_f4_prep_attn_verify_half(
            &lcx,
            l_u,
            kvh,
            lx,
            core::ptr::null_mut(),
            idx_fused_done,
        );
    }

    // Opaque lifetime fence Phase 2 -> Phase 3 (kills all Phase 2 GPRs).
    ptx_asm!(
        "",
        inout("+l") dt_u,
        inout("+l") args_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") l_u,
        clobber("memory"),
    );
    super::fused::stimer_mark(dt_u, 1, args_u, 17);

    {
        let (ctr_u, gen_u) = s7c_reload_ver_ctr_gen(dt_u);
        let lcx = Ctx {
            bx: bx_u as usize,
            tid: tid_u as usize,
            dt: dt_u,
            wt: 1,
            args: args_u,
            aux: cx.aux,
        };
        let kvh = bx_u / HALF_CTAS;
        let lx = bx_u - kvh * HALF_CTAS;
        let qidx = (l_u + 1) / 4 - 1;
        let gen_qsa = gen_u.wrapping_sub(1).wrapping_mul(12).wrapping_add(qidx + 1);
        let half_ctr = (ctr_u + 3584 + (kvh as u64) * 128) as *const u32;
        let op_pair_ctr = (ctr_u + 4096 + (lx as u64) * 64) as *mut u32;
        super::fused_st_out_proj::run_s7c_half_verify8(
            &lcx,
            l_u,
            lx,
            kvh,
            half_ctr,
            gen_qsa.wrapping_mul(96),
            op_pair_ctr,
        );
        super::fused::stimer_mark(dt_u, 1, args_u, 18);
    }
}

// ══ PF11-QSA-PROJ · THE w-ROW PREFILL TWIN (`run_pre`, PRE_W = 16) ═══════════
// BRIEF-P1 §2.6 item 6: a second entry point beside the m=1 twin, same `Ctx`,
// same module, no `mod` edit, operands from the P_* window (BRIEF §2.4:
// P_QSA_Q = 48), refusal stamped loudly. It is NOT a new GEMM: the arithmetic
// is the `gemv_nvfp4` body above re-anchored so that ONE walk of the packed
// NVFP4 weight stream feeds PRE_W activation rows. That hoist is the entire
// width win — `run` streams 16,711,680 B of qsa_q weights per QSA layer per
// TOKEN, `run_pre` streams the same 16,711,680 B per 16-TOKEN CHUNK, i.e. the
// 16.0x amortisation P0-C1 prices at 8.00 us/token (a PREDICTION, not a result;
// see report §PREDICTIONS).
//
// OPERANDS (window 48, absolute words 3072..3135; every word written by
// `fill_fused_args_qsa_pre` in crates/engine/src/fused_args_qsa.rs):
//   3072 PQ_X      f32[PRE_W][K_DIM]   = `Batch::cur`   (t_max*HIDDEN, exists)
//   3073 PQ_OUT    f32[PRE_W][M_ROWS]  = `Batch::qfull` (t_max*12288, exists)
//   3074 PQ_NROWS  the real chunk length, 1..=PRE_W (the tail MASK)
//   3075..3135     0 (zero_tail)
// Weights/scales stay the SAME two `wt` words the m=1 twin reads (41/42 of an
// 84-word row), published at native_engine.rs:15951-15956 — re-anchored on this
// cut, disk agrees. Zero new device bytes, zero new producers (BRIEF §5 rule 5).
//
// MASKING LAW (BRIEF §2.3, verbatim): rows t >= PQ_NROWS are MASKED, NEVER
// SKIPPED. The fold walk, the wide weight fetch, both shuffles and all
// PRE_TOK butterflies run for all 16 token rows on a 3-token tail chunk exactly
// as on a full one; ONLY the store is suppressed, by the warp-uniform
// `tok < n_rows` arm. So the body makes the same barriers for every chunk
// length — PRE_BLOCK-wide named-barrier-0 rendezvous around the LUT re-seed,
// ZERO `stage_sync` calls — which is what keeps n_bound_prefill a function of
// layers only and what stops a short tail from hanging the 376 resident CTAs.
// Reading x for a masked row is in bounds by construction: PQ_X is PRE_W rows
// deep, so `x + t*K_DIM` for t in [0,16) is inside the buffer even at n_rows=1.
//
// PARITY (§2.6 item 7, "state which existing oracle pins it"): this twin does
// NOT requantise activations to E4M3, so P0-C4 RISK 3's chunk-1 divergence is
// not introduced here, and `oracle_prompt_mma` (prompt_mma.rs:848) is explicitly
// NOT its pin. Per (row, token) the arithmetic is `fold!`'s verbatim eight
// left-nested lut products + ONE `warp::reduce_sum_f32`, and the token axis is
// loop-FREE data (no shared accumulator, no cross-lane term), so run_pre at
// n_rows=1 is bit-identical to ONE invocation of `run` on the same
// x row. The pin is therefore the SAME oracle that pins the m=1 leg
// (bind/qsa_q.md, graded by PF21-ORACLE's decode-vs-prefill same-x bit diff):
// `run_pre(t) == run(x + t*K_DIM)` bitwise for every t < n_rows.

/// Blob window of the prefill twin. PF01 publishes `pub const P_QSA_Q: u32 = 48`
/// in `fused.rs` (BRIEF §2.4); base word 48*64 = 3072, disjoint from window 10
/// that `run` reads and inside the frozen 6144-word blob (48 < D_BASE = 64).
const PRE_BASE: usize = super::fused::P_QSA_Q as usize * super::fused::ARG_STRIDE;
/// 3072 — the PRE_W-row activation slab, f32[PRE_W][K_DIM].
const PQ_X: usize = PRE_BASE + 0;
/// 3073 — the PRE_W-row q output, f32[PRE_W][M_ROWS], token-major.
const PQ_OUT: usize = PRE_BASE + 1;
/// 3074 — the real chunk length in 1..=PRE_W (tail mask).
const PQ_NROWS: usize = PRE_BASE + 2;

/// PF01's frozen width (BRIEF §2.3, `PRE_W: u32 = 16`). Aliased, not invented:
/// G1-P below pins the value, so this file cannot drift from the entry silently.
const PRE_W: u32 = super::fused::PRE_W;
/// The twin runs the WHOLE 256-thread CTA. `run` retires warps 4..7 at
/// `cx.tid >= BLOCK` (:408); here they carry the SECOND half of the token rows,
/// so the width costs no extra virtual CTA, no extra interval and no extra
/// shared word (the LUT is still SH_F32 = 16 f32 at offset 0).
pub const PRE_BLOCK: usize = 256;
/// Warps in the prefill CTA (8) against BDY = 4 in the m=1 launch shape.
const PRE_BDY: u32 = (PRE_BLOCK / 32) as u32;
/// Weight rows per virtual CTA — deliberately UNCHANGED from m=1 (`BDY`), so the
/// width ADDS an axis instead of re-tiling the row axis the P12 alignment block
/// above was proved against.
const PRE_ROWS: u32 = BDY;
/// Token rows one warp folds: PRE_W / (PRE_BDY / PRE_ROWS) = 16 / 2 = 8.
const PRE_TOK: usize = PRE_W as usize / (PRE_BDY / PRE_ROWS) as usize;
/// One activation row's footprint in the widened A_X slab (10,240 B).
const PRE_X_ROW_BYTES: usize = K_DIM as usize * 4;

// ── G1-P: THE TILE-EXACTNESS RE-ANCHOR AT 16 ROWS (the :194-199 gate) ────────
// G1 above proves the m=1 statement: 3072 virtual CTAs x 4 warps tile the
// 12,288-word `d_qfull` interval exactly, which is the only reason the
// `row < m` arm is dead rather than a tail-dropping skip. At PRE_W = 16 the
// required interval is PRE_W*M_ROWS = 196,608 f32 and the coverage claim is
// TWO-DIMENSIONAL, so the re-anchored gate has to prove three things G1 could
// not, and this is what it now states:
//   (a) NO SHORTFALL, 16x harder to survive: the (row,token) pair count per CTA
//       times the CTA count equals 196,608 exactly, so the widened `row < m`
//       arm is still dead. A shortfall here drops the tail of a 786,432 B
//       interval instead of a 49,152 B one — and it stays invisible to a bit
//       diff of the head, which is exactly the failure the packet calls out;
//   (b) NO OVERLAP: warps x tokens == rows x tokens, i.e. every output word has
//       exactly ONE writer warp. This failure mode does not exist at m=1 (the
//       interval is single-writer by construction); at w=16 a mis-partitioned
//       token group double-writes `qfull` non-deterministically, which is worse
//       than a gap because it can pass a bit diff on a quiet SM;
//   (c) THE STRIDE: PRE_TOK must partition [0, PRE_W) across exactly
//       PRE_BDY/PRE_ROWS token groups, so the store address
//       tok*M_ROWS + row is a BIJECTION onto [0, PRE_W*M_ROWS) rather than a
//       coincidental product that overlaps or skips whole token rows.
const _: () = assert!(
    PRE_W == 16 && GRID.0 * PRE_ROWS == M_ROWS as u32,
    "PF11 G1-P(a): the twin is priced at exactly 16 rows (BRIEF-P1 §2.3) and its \
     weight-row tiling must stay 3072*4 == 12288 before ANY width is applied to it"
);
const _: () = assert!(
    (GRID.0 as usize) * (GRID.1 as usize) * (PRE_ROWS as usize) * (PRE_W as usize)
        == M_ROWS as usize * PRE_W as usize
        && M_ROWS as usize * PRE_W as usize == 196_608,
    "PF11 G1-P(a): 3072 CTAs * 4 rows * 16 tokens must cover the WHOLE 196,608-word \
     widened qfull interval; a shortfall silently drops its tail interval"
);
const _: () = assert!(
    (PRE_BDY as usize) * PRE_TOK == (PRE_ROWS as usize) * (PRE_W as usize),
    "PF11 G1-P(b): the 8 warps of the prefill CTA must own the 4x16 (row,token) pairs \
     exactly once — one warp per pair, no gap and no second writer of any output word"
);
const _: () = assert!(
    PRE_TOK * (PRE_BDY / PRE_ROWS) as usize == PRE_W as usize,
    "PF11 G1-P(c): the token groups must partition [0,16) so tok*M_ROWS is a bijection \
     onto the widened output interval, not an overlapping stride"
);
// THE FOURTH OBLIGATION THE WIDENING CREATES: the P12 block above proves the
// u128/u64 alignment for t = 0 only, because `run` hands the body one x row.
// Re-basing to `x + t*K_DIM` puts K_DIM*4 = 10,240 B between consecutive
// requests, so the per-row stride must itself be a whole number of 16 B
// requests on EVERY token row, or the unguarded pair straddles and faults.
const _: () = assert!(
    PRE_X_ROW_BYTES == 10_240
        && PRE_X_ROW_BYTES % QQ_U128_BYTES == 0
        && PRE_X_ROW_BYTES % QQ_U64_BYTES == 0,
    "PF11 G1-P(d): one activation row (K_DIM f32 = 10,240 B) must be a whole number of \
     the 16 B requests dot32 issues, or every token row past the first is misaligned"
);
const _: () = assert!(
    PQ_NROWS < PRE_BASE + super::fused::ARG_STRIDE && PRE_BLOCK <= 256 && PRE_TOK <= 16,
    "PF11: the mask word must stay inside window P_QSA_Q and the twin inside the \
     256-thread fused CTA"
);


/// Stage one `BM=64 x BN=128 x BK=32` MXFP8 K-tile into SMEM (`6,400 B`).
/// Consumes required Wide-`W` pre-quantized `b.cur_e4m3`/`b.cur_sc` (`cp_async16`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn qsa_wide_load_stage(
    d_a: *mut u8,
    d_b: *mut u8,
    d_fa: *mut u8,
    d_fb: *mut u8,
    x_e4m3: *const u8,
    x_sc: *const u8,
    w_mat: *const u8,
    sc_mat: *const u8,
    tid_u: u32,
    tok0_u: u32,
    w_row0_u: u32,
    ki_u: u32,
    n_rows_u: u32,
) {
    let tid = tid_u as usize;
    let tok0 = tok0_u as usize;
    let w_row0 = w_row0_u as usize;
    let ki = ki_u as usize;
    let n_rows = n_rows_u as usize;
    let k_us = K_DIM as usize;
    let groups = k_us / 32; // 80
    // B: 128 weight rows x 32 B = 4,096 B (256 x 16 B cp_async16, XOR half-swizzled).
    {
        let br = tid >> 1;
        let bhalf = tid & 1;
        let bswiz = bhalf ^ ((br >> 2) & 1);
        let dst_b = d_b.add(br * 32 + bswiz * 16);
        cp_async16(
            dst_b,
            w_mat.add((w_row0 + br) * k_us + ki * 32 + bhalf * 16),
        );
    }
    // SFB: 128 scale bytes (`w_row0..w_row0+128`, always in-bounds as M % 128 == 0).
    if tid < WIDE_BN {
        *d_fb.add(tid) = *sc_mat.add((w_row0 + tid) * groups + ki);
    }
    // A (64 x 32 B, XOR half-swizzled) + SFA (64 B + 16 B `0x7F` guard).
    if tid < 128 {
        let ar = tid >> 1;
        let ahalf = tid & 1;
        let aswiz = ahalf ^ ((ar >> 2) & 1);
        let tok = tok0 + ar;
        let dst_a = d_a.add(ar * 32 + aswiz * 16);
        if tok < n_rows {
            cp_async16(dst_a, x_e4m3.add(tok * k_us + ki * 32 + ahalf * 16));
        } else {
            *(dst_a as *mut u64) = 0;
            *(dst_a.add(8) as *mut u64) = 0;
        }
    } else if tid < 192 {
        let si = tid - 128;
        let tok = tok0 + si;
        *d_fa.add(si) = if tok < n_rows {
            *x_sc.add(tok * groups + ki)
        } else {
            127
        };
    } else {
        if tid < 208 {
            *d_fa.add(WIDE_BM + (tid - 192)) = 127;
        }
        // Repurpose `tid in 192..256` (64 threads x 2 rows = 128 weight rows) for lookahead L2
        // prefetches across `+4` K-groups (`+128 B`) of weights and `+3` K-groups of UE8M0 scales
        // (`+0` live GPRs across `mma.sync`, strictly in-bounds as `M % 128 == 0`).
        let pr = tid - 192;
        if (ki & 3) == 0 {
            let pf_k = ki + 4;
            if pf_k < groups {
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") w_mat.add((w_row0 + pr) * k_us + pf_k * 32),
                );
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") w_mat.add((w_row0 + pr + 64) * k_us + pf_k * 32),
                );
            }
        } else if (ki & 63) == 1 {
            let sf_k = ki + 3;
            if sf_k < groups {
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") sc_mat.add((w_row0 + pr) * groups + sf_k),
                );
                ptx_asm!(
                    "prefetch.global.L2 [%0];",
                    in("l") sc_mat.add((w_row0 + pr + 64) * groups + sf_k),
                );
            }
        }
    }
}

/// Wide-`W` (`1..=2048`) unified `Q + K + V + Indexer_QK` Module A `QMMA.SF` MXFP8 TC kernel
/// (`BM=64, BN=128, BK=32, NS=3`, `19,200 B` SMEM <= `24,576 B`, `~80` GPRs, `0` spills).
/// Covers up to `109` exact `BN=128` output tiles (`96 Q + 4 K + 4 V + 4 Idx_Q + 1 Idx_K`).
#[inline(always)]
unsafe fn qsa_mxfp8_wide_tc(
    wt: u64,
    args: u64,
    l: u32,
    bx: usize,
    tid: usize,
    sh0: *mut f32,
    n_rows: usize,
    merged: bool,
    has_idx: bool,
) {
    const _: () =
        assert!((PRE_W_MAX as usize) / WIDE_BM == 32 && (PRE_W_MAX as usize) % WIDE_BM == 0);
    let mut wt_u = wt;
    let mut args_u = args;
    let mut sh_u = sh0 as u64;
    let mut l_u = l;
    let mut bx_u = bx as u32;
    let mut tid_u = tid as u32;
    let mut nrows_u = n_rows as u32;
    let mut mode_u = (if merged { 1u32 } else { 0u32 }) | (if has_idx { 2u32 } else { 0u32 });
    ptx_asm!(
        "",
        inout("+l") wt_u,
        inout("+l") args_u,
        inout("+l") sh_u,
        inout("+r") l_u,
        inout("+r") bx_u,
        inout("+r") tid_u,
        inout("+r") nrows_u,
        inout("+r") mode_u,
        clobber("memory"),
    );

    let nrows_c = if nrows_u > PRE_W_MAX {
        PRE_W_MAX
    } else {
        nrows_u
    };
    let m_tiles = (nrows_c + WIDE_BM as u32 - 1) / WIDE_BM as u32; // 1..=16 (pre-guarded 1..=32 for W=2048)
    // Loop-invariant fixed-point reciprocal (>> 31) for `m_tiles in 1..=32` (`ceil(2^31 / m)`):
    // eliminates 64-bit `div.u64`/`rem.u64` inside the persistent tile loop (-25 scratch GPRs).
    let m_mul: u32 = match m_tiles {
        1 => 0x8000_0000,
        2 => 0x4000_0000,
        3 => 0x2AAA_AAAB,
        4 => 0x2000_0000,
        5 => 0x1999_999A,
        6 => 0x1555_5556,
        7 => 0x1249_2493,
        8 => 0x1000_0000,
        9 => 0x0E38_E38F,
        10 => 0x0CCC_CCCD,
        11 => 0x0BA2_E8BB,
        12 => 0x0AAA_AAAB,
        13 => 0x09D8_9D8A,
        14 => 0x0924_924A,
        15 => 0x0888_8889,
        16 => 0x0800_0000,
        17 => 0x0787_8788,
        18 => 0x071C_71C8,
        19 => 0x06BC_A1B0,
        20 => 0x0666_6667,
        21 => 0x0618_6187,
        22 => 0x05D1_745E,
        23 => 0x0590_B217,
        24 => 0x0555_5556,
        25 => 0x051E_B852,
        26 => 0x04EC_4EC5,
        27 => 0x04BD_A130,
        28 => 0x0492_4925,
        29 => 0x0469_EE59,
        30 => 0x0444_4445,
        31 => 0x0421_0843,
        _ => 0x0400_0000, // 32
    };
    let n_tiles = if (mode_u & 1) == 0 {
        WIDE_Q_NTILES as u32
    } else if (mode_u & 2) != 0 {
        (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES + WIDE_IDX_Q_NTILES + WIDE_IDX_K_NTILES)
            as u32 // 109
    } else {
        (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES) as u32 // 104
    };
    let total_tiles = m_tiles * n_tiles;

    // Precompute all SMEM fragment offsets as 4 `u32` GPRs (vs 22 GPRs for 11 `usize` vars).
    let warp_i = tid_u >> 5;
    let lane_i = tid_u & 31;
    let warp_m_i = warp_i >> 2; // 0..1 (32 tokens/warp = 2 M-tiles of 16)
    let warp_n_i = warp_i & 3; // 0..3 (32 rows/warp = 4 N-tiles of 8)

    let a_mat = lane_i >> 3;
    let a_row = (lane_i & 7) + ((a_mat & 1) << 3);
    let a_swiz = (a_mat >> 1) ^ ((a_row >> 2) & 1);
    let a_off_mt0 = (warp_m_i * 32 + a_row) * 32 + a_swiz * 16;

    // All-lane SFA offset (`prompt_mma.rs:406` exact law, 16 B `0x7F` guard).
    let sfa_off0 = warp_m_i * 32 + (((lane_i & 1) << 3) | (lane_i >> 2));

    // B fragment & SFB base offsets: `((warp_n*32 + nt*8 + b_lane_r) >> 2) & 1 == (b_lane_r >> 2) & 1`.
    let b_mat = (lane_i >> 3) & 1;
    let b_lane_r = lane_i & 7;
    let b_off0 = (warp_n_i * 32 + b_lane_r) * 32 + (b_mat ^ ((b_lane_r >> 2) & 1)) * 16;
    let sfb_base = warp_n_i * 32 + (lane_i >> 2);

    let k_iters = (K_DIM as u32) / WIDE_BK as u32; // 80
    let mut tile_idx = bx_u;
    while tile_idx < total_tiles {
        ptx_asm!(
            "",
            inout("+l") wt_u,
            inout("+l") args_u,
            inout("+l") sh_u,
            inout("+r") tile_idx,
            clobber("memory"),
        );
        let sm = sh_u as *mut u8;
        let n_tile = (((tile_idx as u64) * (m_mul as u64)) >> 31) as u32;
        let m_tile = tile_idx - n_tile * m_tiles;
        let tok0 = m_tile * WIDE_BM as u32;
        if tok0 >= nrows_c {
            tile_idx += FUSED_CTAS as u32;
            continue;
        }

        // Resolve matrix weight/scale pointers locally so they don't eat GPRs across tiles.
        let wt_base = wt_u + (l_u as usize * WT_STRIDE * 8) as u64;
        let (w_mat, sc_mat, w_row0) = if n_tile < WIDE_Q_NTILES as u32 {
            (
                *((wt_base + (WT_QSA_Q * 8) as u64) as *const u64) as *const u8,
                *((wt_base + (WT_QSA_Q_S * 8) as u64) as *const u64) as *const u8,
                n_tile * WIDE_BN as u32,
            )
        } else if n_tile < (WIDE_Q_NTILES + WIDE_K_NTILES) as u32 {
            (
                *((wt_base + (WT_K * 8) as u64) as *const u64) as *const u8,
                *((wt_base + (WT_K_S * 8) as u64) as *const u64) as *const u8,
                (n_tile - WIDE_Q_NTILES as u32) * WIDE_BN as u32,
            )
        } else if n_tile < (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES) as u32 {
            (
                *((wt_base + (WT_V * 8) as u64) as *const u64) as *const u8,
                *((wt_base + (WT_V_S * 8) as u64) as *const u64) as *const u8,
                (n_tile - (WIDE_Q_NTILES + WIDE_K_NTILES) as u32) * WIDE_BN as u32,
            )
        } else {
            let qi = ((l_u + 1) / 4 - 1) as usize;
            let idx_w_tab = *((args_u + (PK_IDX_QK_W_TAB as u64) * 8) as *const u64) as *const u64;
            let idx_s_tab = *((args_u + (PK_IDX_QK_S_TAB as u64) * 8) as *const u64) as *const u64;
            (
                *idx_w_tab.add(qi) as *const u8,
                *idx_s_tab.add(qi) as *const u8,
                (n_tile - (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES) as u32) * WIDE_BN as u32,
            )
        };
        let x_e4m3 = *((args_u + (PQ_X_E4M3 as u64) * 8) as *const u64) as *const u8;
        let x_sc = *((args_u + (PQ_X_SC as u64) * 8) as *const u64) as *const u8;

        // 2 M-tiles x 4 N-tiles x 4 f32 = 32 scalar accumulators (0 stack array!).
        let (mut c00_0, mut c00_1, mut c00_2, mut c00_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c01_0, mut c01_1, mut c01_2, mut c01_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c02_0, mut c02_1, mut c02_2, mut c02_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c03_0, mut c03_1, mut c03_2, mut c03_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c10_0, mut c10_1, mut c10_2, mut c10_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c11_0, mut c11_1, mut c11_2, mut c11_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c12_0, mut c12_1, mut c12_2, mut c12_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut c13_0, mut c13_1, mut c13_2, mut c13_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        // Prologue: fill WIDE_NS - 1 = 2 pipeline stages.
        let mut pf = 0u32;
        while pf < (WIDE_NS - 1) as u32 {
            let so = (pf as usize) * WIDE_STAGE_BYTES;
            qsa_wide_load_stage(
                sm.add(so),
                sm.add(so + WIDE_A_BYTES),
                sm.add(so + WIDE_A_BYTES + WIDE_B_BYTES),
                sm.add(so + WIDE_A_BYTES + WIDE_B_BYTES + WIDE_SFA_BYTES),
                x_e4m3,
                x_sc,
                w_mat,
                sc_mat,
                tid_u,
                tok0,
                w_row0,
                pf,
                nrows_u,
            );
            cp_commit();
            pf += 1;
        }

        let mut ld = 0u32;
        let mut ki = 0u32;
        while ki < k_iters {
            ptx_asm!(
                "{ .reg .u32 %%y; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; }",
                inout("+r") ki,
            );
            cp_wait((WIDE_NS - 2) as u32);
            thread::sync_threads();

            let cur = (ld as usize) * WIDE_STAGE_BYTES;
            let c_a = sm.add(cur);
            let c_b = c_a.add(WIDE_A_BYTES);
            let c_fa = c_b.add(WIDE_B_BYTES);
            let c_fb = c_fa.add(WIDE_SFA_BYTES);

            let nxt_ki = ki + (WIDE_NS - 1) as u32;
            if nxt_ki < k_iters {
                let nxt = ((ld as usize + WIDE_NS - 1) % WIDE_NS) * WIDE_STAGE_BYTES;
                qsa_wide_load_stage(
                    sm.add(nxt),
                    sm.add(nxt + WIDE_A_BYTES),
                    sm.add(nxt + WIDE_A_BYTES + WIDE_B_BYTES),
                    sm.add(nxt + WIDE_A_BYTES + WIDE_B_BYTES + WIDE_SFA_BYTES),
                    x_e4m3,
                    x_sc,
                    w_mat,
                    sc_mat,
                    tid_u,
                    tok0,
                    w_row0,
                    nxt_ki,
                    nrows_u,
                );
            }
            cp_commit();

            // Load both A fragments (mt=0 and mt=1) once and reuse across all 4 B N-tiles.
            let (a0_0, a0_1, a0_2, a0_3): (u32, u32, u32, u32);
            let a_addr0 = shared::cvta_generic_to_shared_u32(c_a.add(a_off_mt0 as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a0_0,
                out("=r") a0_1,
                out("=r") a0_2,
                out("=r") a0_3,
                in("r") a_addr0,
            );
            let sfa0 = (*c_fa.add(sfa_off0 as usize) as u32)
                | ((*c_fa.add((sfa_off0 + 4) as usize) as u32) << 8);

            let (a1_0, a1_1, a1_2, a1_3): (u32, u32, u32, u32);
            let a_addr1 = shared::cvta_generic_to_shared_u32(c_a.add((a_off_mt0 + 512) as usize));
            ptx_asm!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];",
                out("=r") a1_0,
                out("=r") a1_1,
                out("=r") a1_2,
                out("=r") a1_3,
                in("r") a_addr1,
            );
            let sfa1 = (*c_fa.add((sfa_off0 + 16) as usize) as u32)
                | ((*c_fa.add((sfa_off0 + 20) as usize) as u32) << 8);

            macro_rules! mma_nt {
                ($nt:expr, $d00:expr, $d01:expr, $d02:expr, $d03:expr, $d10:expr, $d11:expr, $d12:expr, $d13:expr) => {{
                    let b_addr = shared::cvta_generic_to_shared_u32(
                        c_b.add((b_off0 + ($nt) * 256) as usize),
                    );
                    let b0: u32;
                    let b1: u32;
                    ptx_asm!(
                        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];",
                        out("=r") b0,
                        out("=r") b1,
                        in("r") b_addr,
                    );
                    let sfb = *c_fb.add((sfb_base + ($nt) * 8) as usize) as u32;
                    mma_m16n8k32_e4m3(
                        &mut $d00, &mut $d01, &mut $d02, &mut $d03, a0_0, a0_1, a0_2, a0_3, b0, b1,
                        sfa0, sfb,
                    );
                    mma_m16n8k32_e4m3(
                        &mut $d10, &mut $d11, &mut $d12, &mut $d13, a1_0, a1_1, a1_2, a1_3, b0, b1,
                        sfa1, sfb,
                    );
                }};
            }
            mma_nt!(0, c00_0, c00_1, c00_2, c00_3, c10_0, c10_1, c10_2, c10_3);
            mma_nt!(1, c01_0, c01_1, c01_2, c01_3, c11_0, c11_1, c11_2, c11_3);
            mma_nt!(2, c02_0, c02_1, c02_2, c02_3, c12_0, c12_1, c12_2, c12_3);
            mma_nt!(3, c03_0, c03_1, c03_2, c03_3, c13_0, c13_1, c13_2, c13_3);

            ld += 1;
            if ld == WIDE_NS as u32 {
                ld = 0;
            }
            ki += 1;
        }
        cp_wait(0);
        thread::sync_threads();

        // In-place epilogue lifetime fence so LLVM CANNOT hoist `out_ptr`/`out_stride`/
        // `out_col0` up into the top-of-tile `n_tile` dispatch and spill them across the K-loop!
        let mut ep_nt = n_tile;
        let mut ep_tok0 = tok0;
        ptx_asm!(
            "",
            inout("+l") args_u,
            inout("+r") ep_nt,
            inout("+r") ep_tok0,
            inout("+r") tid_u,
            clobber("memory"),
        );

        // Coalesced f32x2 (`u64`) epilogue store directly to destination slab.
        let (out_ptr, out_stride, out_col0) = if ep_nt < WIDE_Q_NTILES as u32 {
            (
                *((args_u + (PQ_OUT as u64) * 8) as *const u64) as *mut f32,
                M_ROWS as usize,
                (ep_nt as usize) * WIDE_BN,
            )
        } else if ep_nt < (WIDE_Q_NTILES + WIDE_K_NTILES) as u32 {
            (
                *((args_u + (PK_KO_SLOT as u64) * 8) as *const u64) as *mut f32,
                M_ROWS_KV,
                ((ep_nt - WIDE_Q_NTILES as u32) as usize) * WIDE_BN,
            )
        } else if ep_nt < (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES) as u32 {
            (
                *((args_u + (PK_VO_SLOT as u64) * 8) as *const u64) as *mut f32,
                M_ROWS_KV,
                ((ep_nt - (WIDE_Q_NTILES + WIDE_K_NTILES) as u32) as usize) * WIDE_BN,
            )
        } else if ep_nt < (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES + WIDE_IDX_Q_NTILES) as u32
        {
            (
                *((args_u + (PK_IDX_Q_RAW as u64) * 8) as *const u64) as *mut f32,
                M_ROWS_IDX_Q,
                ((ep_nt - (WIDE_Q_NTILES + WIDE_K_NTILES + WIDE_V_NTILES) as u32) as usize)
                    * WIDE_BN,
            )
        } else {
            (
                *((args_u + (PK_IDX_K_RAW as u64) * 8) as *const u64) as *mut f32,
                M_ROWS_IDX_K,
                0usize,
            )
        };

        let nrows_us = nrows_u as usize;
        let ep_warp = (tid_u >> 5) as usize;
        let ep_lane = (tid_u & 31) as usize;
        let ep_warp_m = ep_warp >> 2;
        let ep_warp_n = ep_warp & 3;
        let r_lo = ep_lane >> 2;
        let c_lo = (ep_lane & 3) * 2;
        let t0_a = (ep_tok0 as usize) + ep_warp_m * 32 + r_lo;
        let t0_b = t0_a + 8;
        let t1_a = t0_a + 16;
        let t1_b = t0_a + 24;
        let col_base = out_col0 + ep_warp_n * 32 + c_lo;

        macro_rules! store_nt {
            ($nt:expr, $d00:expr, $d01:expr, $d02:expr, $d03:expr, $d10:expr, $d11:expr, $d12:expr, $d13:expr) => {{
                let col = col_base + ($nt) * 8;
                if t0_a < nrows_us {
                    let p = out_ptr.add(t0_a * out_stride + col) as *mut u64;
                    *p = (($d01.to_bits() as u64) << 32) | ($d00.to_bits() as u64);
                }
                if t0_b < nrows_us {
                    let p = out_ptr.add(t0_b * out_stride + col) as *mut u64;
                    *p = (($d03.to_bits() as u64) << 32) | ($d02.to_bits() as u64);
                }
                if t1_a < nrows_us {
                    let p = out_ptr.add(t1_a * out_stride + col) as *mut u64;
                    *p = (($d11.to_bits() as u64) << 32) | ($d10.to_bits() as u64);
                }
                if t1_b < nrows_us {
                    let p = out_ptr.add(t1_b * out_stride + col) as *mut u64;
                    *p = (($d13.to_bits() as u64) << 32) | ($d12.to_bits() as u64);
                }
            }};
        }
        store_nt!(0, c00_0, c00_1, c00_2, c00_3, c10_0, c10_1, c10_2, c10_3);
        store_nt!(1, c01_0, c01_1, c01_2, c01_3, c11_0, c11_1, c11_2, c11_3);
        store_nt!(2, c02_0, c02_1, c02_2, c02_3, c12_0, c12_1, c12_2, c12_3);
        store_nt!(3, c03_0, c03_1, c03_2, c03_3, c13_0, c13_1, c13_2, c13_3);

        tile_idx += FUSED_CTAS as u32;
    }
}

/// w-row prefill / verify / batched-decode twin of `run`. Supports `1..=PRE_W_MAX` (`2048`):
/// - `VERIFY_W = 8` stays 100% verbatim on `qsa_mxfp8_pre_376_n8`.
/// - `n_rows <= 16` with `PK_IDX_QK_W_TAB == 0` (`fused_batch_decode` & legacy `PRE_W=16`) uses
///   the latency-optimal Split-K `n8`/`n16` path.
/// - Wide-`W` (`n_rows > 16` or `PK_IDX_QK_W_TAB != 0`) runs Module A `QMMA.SF` (`BM=64, BN=128,
///   BK=32, NS=3`, `19,200 B` SMEM) unifying `Q + K + V + index_qk_proj` (`109` exact N-tiles).
#[inline(always)]
pub unsafe fn run_pre(cx: &Ctx, l: u32) {
    run_pre_w_impl::<true>(cx, l, PRE_W_MAX);
}


/// Narrow (`width <= 16`) twin for `verify_round` / `batch_decode_round` (`ALLOW_WIDE = false`
/// statically DCEs Wide-`W` `qsa_mxfp8_wide_tc`).
#[inline(always)]
pub unsafe fn run_pre_w_narrow(cx: &Ctx, l: u32, width: u32) {
    run_pre_w_impl::<false>(cx, l, width);
}

#[inline(always)]
unsafe fn run_pre_w_impl<const ALLOW_WIDE: bool>(cx: &Ctx, l: u32, width: u32) {
    // QSA layers only — the same layer gate as `run`. Uniform over the
    // grid and over `l`, so it neither skips a boundary nor diverges a barrier.
    if (l as usize + 1) % 4 != 0 {
        return;
    }
    if cx.is_barrier_walk() {
        return;
    }
    // Materialize fresh CTA/thread coordinates so `fused_mixed` does not reload `stage_enter`'s
    // spilled `cx.bx` (`[R1+0x168]`) across `qsa_mxfp8_*` and `qsa_nvfp4_pre_arm`.
    let bx_f: u32;
    let tid_f: u32;
    ptx_asm!(
        "{ .reg .u32 %%y, %%tx, %%ty; mov.u32 %0, %%ctaid.x; mov.u32 %%y, %%ctaid.y; add.u32 %0, %0, %%y; mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y; mad.lo.u32 %1, %%ty, 32, %%tx; }",
        out("=r") bx_f,
        out("=r") tid_f,
    );
    let mut wt_f = cx.wt;
    let mut args_f = cx.args;
    let mut l_f = l;
    ptx_asm!(
        "",
        inout("+l") wt_f,
        inout("+l") args_f,
        inout("+r") l_f,
        clobber("memory"),
    );
    let wslot = (wt_f + ((l_f as usize * WT_STRIDE + WT_QSA_Q) * 8) as u64) as *const u64;
    let sslot = (wt_f + ((l_f as usize * WT_STRIDE + WT_QSA_Q_S) * 8) as u64) as *const u64;
    let w = *wslot as *const u8;
    let sc = *sslot as *const u8;
    let x = *((args_f + (PQ_X as u64) * 8) as *const u64) as *const f32;
    let out = *((args_f + (PQ_OUT as u64) * 8) as *const u64) as *mut f32;
    let n_rows = *((args_f + (PQ_NROWS as u64) * 8) as *const u64) as usize;
    if width == 0
        || width > PRE_W_MAX
        || w.is_null()
        || sc.is_null()
        || x.is_null()
        || out.is_null()
        || n_rows == 0
        || n_rows > width as usize
    {
        ptx_asm!("trap;");
    }
    let wt_mxfp8 =
        *((wt_f + ((l_f as usize * WT_STRIDE + WT_TRUNK_MXFP8) * 8) as u64) as *const u64) != 0;
    let mxfp8 = wt_mxfp8
        || ((sc as usize) > (w as usize)
            && (sc as usize) - (w as usize) == (M_ROWS as usize) * (K_DIM as usize));
    if mxfp8 {
        if (((w as usize) | (sc as usize)) & 15) != 0 {
            ptx_asm!("trap;");
        }
        let (wk, wv, merged) = if super::fused::MERGE_M23_LANDED {
            let wk = *((wt_f + ((l_f as usize * WT_STRIDE + WT_K) * 8) as u64) as *const u64)
                as *const u8;
            let sk = *((wt_f + ((l_f as usize * WT_STRIDE + WT_K_S) * 8) as u64) as *const u64)
                as *const u8;
            let wv = *((wt_f + ((l_f as usize * WT_STRIDE + WT_V) * 8) as u64) as *const u64)
                as *const u8;
            let sv = *((wt_f + ((l_f as usize * WT_STRIDE + WT_V_S) * 8) as u64) as *const u64)
                as *const u8;
            let ko = *((args_f + (PK_KO_SLOT as u64) * 8) as *const u64) as *mut f32;
            let vo = *((args_f + (PK_VO_SLOT as u64) * 8) as *const u64) as *mut f32;
            if wk.is_null()
                || sk.is_null()
                || wv.is_null()
                || sv.is_null()
                || ko.is_null()
                || vo.is_null()
                || (((wk as usize) | (sk as usize) | (wv as usize) | (sv as usize)) & 15) != 0
            {
                ptx_asm!("trap;");
            }
            (wk, wv, true)
        } else {
            (core::ptr::null(), core::ptr::null(), false)
        };
        let has_idx = ALLOW_WIDE
            && merged
            && width != super::fused::VERIFY_W
            && *((args_f + (PK_IDX_QK_W_TAB as u64) * 8) as *const u64) != 0
            && *((args_f + (PK_IDX_QK_S_TAB as u64) * 8) as *const u64) != 0
            && *((args_f + (PK_IDX_Q_RAW as u64) * 8) as *const u64) != 0
            && *((args_f + (PK_IDX_K_RAW as u64) * 8) as *const u64) != 0;
        if ALLOW_WIDE && width != super::fused::VERIFY_W && (n_rows > 16 || has_idx) {
            if *((args_f + (PQ_X_E4M3 as u64) * 8) as *const u64) == 0
                || *((args_f + (PQ_X_SC as u64) * 8) as *const u64) == 0
            {
                super::refuse_trap();
            }
            if has_idx {
                let qi = ((l_f + 1) / 4 - 1) as usize;
                let iw = *(*((args_f + (PK_IDX_QK_W_TAB as u64) * 8) as *const u64) as *const u64)
                    .add(qi) as usize;
                let isc =
                    *(*((args_f + (PK_IDX_QK_S_TAB as u64) * 8) as *const u64) as *const u64)
                        .add(qi) as usize;
                if qi >= 12 || iw == 0 || isc == 0 || ((iw | isc) & 15) != 0 {
                    ptx_asm!("trap;");
                }
            }
            qsa_mxfp8_wide_tc(
                wt_f,
                args_f,
                l_f,
                bx_f as usize,
                tid_f as usize,
                cx.sh_f32(0),
                n_rows,
                merged,
                has_idx,
            );
            return;
        }
        let partials = *((args_f + (PQ_PART as u64) * 8) as *const u64) as *mut f32;
        let ctr = *((args_f + (PQ_CTR as u64) * 8) as *const u64) as *mut u32;
        if partials.is_null() || ctr.is_null() {
            ptx_asm!("trap;");
        }
        if width <= super::fused::VERIFY_W || n_rows <= 8 {
            let n_rows_8 = if n_rows > 8 { 8 } else { n_rows };
            qsa_mxfp8_pre_376_n8(
                wt_f,
                args_f,
                l_f,
                bx_f as usize,
                tid_f as usize,
                cx.sh_f32(0),
                w,
                wk,
                wv,
                PQ_X,
                PQ_OUT,
                PK_KO_SLOT,
                PK_VO_SLOT,
                PQ_PART,
                PQ_CTR,
                n_rows_8,
                merged,
            );
        } else {
            qsa_mxfp8_pre_376_n16(
                wt_f,
                args_f,
                l_f,
                bx_f as usize,
                tid_f as usize,
                cx.sh_f32(0),
                cx.sh_ext_f32(0),
                w,
                wk,
                wv,
                PQ_X,
                PQ_OUT,
                PK_KO_SLOT,
                PK_VO_SLOT,
                PQ_PART,
                PQ_CTR,
                n_rows,
                merged,
            );
        }
        return;
    }
    if !cx.is_barrier_walk() {
        super::refuse_trap();
    }
}
