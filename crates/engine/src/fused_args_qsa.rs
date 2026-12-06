//! fused_args_qsa — CUDA-free host fill for the QSA family of the fused decode
//! argument blob (PLAN.md §2 row 46, group E "host fill split").
//!
//! Contract (read first): `record/fuse/CONTRACT.md`, then
//! `rustgpu/src/kernels/fused.rs`. One launch replays a decode token; every
//! stage reads its operands from ONE host-built `u64` blob, stage `SID` owning
//! the disjoint window `[SID*ARG_STRIDE, SID*ARG_STRIDE + ARG_STRIDE)` with
//! `ARG_STRIDE = 64` and blob `= D_MAX*ARG_STRIDE = 96*64 = 6144` words (the
//! frozen size; base ids 0..36, drafter ids 64..95, so nothing here can ever
//! alias a drafter window).
//!
//! This module owns the windows of the four stages whose operands are QSA-only:
//!   * `S_QSA_Q   = 10` (`fused_st_qsa_q.rs`)   — NVFP4 BEMV, q projection.
//!   * `S_QSA_KV  = 11` (`fused_st_qsa_kv.rs`)  — split-K k + v projections.
//!   * `S_QSA_PREP = 12` (`fused_st_qsa_prep.rs`) — `qsa_k_stage_d` +
//!     `kv_pack_d` + `qsa_q_prep_rot_d`, the K8V4 byte-cache prep trio.
//!   * `S_OUT_PROJ = 15` (`fused_st_out_proj.rs`) — the ARM A' (`gemv_nvfp4`)
//!     half only: this module writes the six slots both arms read and builds the
//!     QSA rows of the three layer-keyed tables; the GDN rows/arm belong to
//!     `fused_args_gdn.rs` (row 45).
//!
//! LAYER KEYS (from the kernel bodies, not the bind docs): QSA layers are the 12
//! `l` with `(l+1) % 4 == 0` (`is_qsa` in `attn_stages`, and the same predicate
//! in `fused.rs`'s stage loop), with the bank ordinal `q_idx = (l+1)/4 - 1` in
//! 0..11. Stage 10 gates with `(l as usize + 1) % 4 != 0 -> return`, stage 11
//! with `(l + 1) % 4 != 0`, stage 12 computes `q_idx` itself and indexes its six
//! tables with it, stage 15 indexes with the raw `l`.
//!
//! PROFILE PRECONDITION — K8V4 ONLY (`AKS_QSA_KV=1`).
//! [`QsaFusedOperands`] is only constructible through
//! [`QsaFusedOperands::k8v4`], which takes the two booleans `native_engine.rs`'s
//! `build_fused` gates on (`model.kv8 && env_qsa_kv()`) and returns `None`
//! otherwise. The f32-cache twins of the prep trio were never ported
//! (`fused_st_qsa_prep.rs` has no f32 body; `fused_st_attn_part.rs` is
//! `s_qsa_attn_part_k8v4`), so the byte-cache window tables at 776..779 have no
//! meaning in any other profile and there is deliberately no field that could
//! describe one. [`qsa_fused_operand_error`] re-checks the profile plus the
//! operand completeness at fill time and is what the delegating builder turns
//! into an `anyhow` error before calling [`fill_fused_args_qsa`]; the fill
//! itself asserts it (a violation is a boot bug, not a runtime condition).
//!
//! SLOT MAP (absolute slot -> value; the kernel's `A_*` consts are the source):
//!```text
//!   640  0        retired (former A_W table): weights come from cx.wt
//!   641  0        retired (former A_S table)                    |  ||
//!   642  d_cur    A_X   f32[2560]                               |  ||  `fused_st_qsa_q.rs`
//!   643  d_qfull  A_OUT f32[12288]                              |  ||  reads ONLY 642/643
//!   644  0        retired (A_M baked M_ROWS = 12288)            |  ||
//!   645  0        retired (A_K baked K_DIM  = 2560)             |  ||
//!   646..703  0   unused tail                                   |  ||
//!   704  table cm.qsa_k   by l  A_KW  ---------------------------+  |
//!   705  table cm.qsa_k_s by l  A_KS  -                           |  |  `fused_st_qsa_kv.rs`
//!   706  table cm.qsa_v   by l  A_VW  -                           |  |  indexes with `.add(l)`
//!   707  table cm.qsa_v_s by l  A_VS  ---------------------------+  |
//!   708  d_cur            A_X                                     |  |
//!   709  d_kv             A_KO f32[512]                           |  |
//!   710  d_vv             A_VO f32[512]                           |  |
//!   711  512              A_N  (m)                                |  |
//!   712  2560             A_K  (k)                                |  |
//!   713  20               A_KSK  <-- the serialized 20-slice loop |  |
//!   714..767  0           unused (714 = former A_PART scratch)    |  |
//!   768  table d_q_norm[q_idx]   A_QN  f32[256] ---+              |  |
//!   769  table d_k_norm[q_idx]   A_KN  f32[256]    |              |  |
//!   770  d_kv                  A_KV                |              |  |
//!   771  d_kstage              A_KST slice(0..512) |              |  |
//!   772  d_vv                  A_VV                |  `fused_st_qsa_prep.rs`
//!   773  d_qfull               A_QF                |  (K8V4 trio)
//!   774  d_qnormed             A_QOUT              |              |  |
//!   775  d_tokpos + 4 bytes    A_DPOS (row [1])    |              |  |
//!   776  table d_kcode  + q_idx*kv_pos*512  A_KC --+              |  |
//!   777  table d_kscale + q_idx*kv_pos*4    A_KS --+              |  |
//!   778  table d_vcode  + q_idx*kv_pos*256  A_VC --+              |  |
//!   779  table d_vscale + q_idx*kv_pos*32   A_VS --+              |  |
//!   780  2                   A_NKV                                 |  |
//!   781  24                  A_NH                                  |  |
//!   782..831  0             unused tail                           |  |
//!   960  table out-proj weight by l   A_W  -----------------------+
//!   961  table out-proj scale  by l   A_S
//!   962  table out-proj input  by l   A_X   (QSA row: d_qsa_attn)
//!   963  d_attn_out                   A_O
//!   964  2560                         A_N
//!   965  6144                         A_K
//!   966..1023  0                      unused tail
//!```
//! WHY 713 IS 20 AND NOT A CHOICE: `fused_st_qsa_kv.rs` reproduces the host's
//! `gemv_nv_auto_ks(..., 512, 2560, 20)` pair as 20 K slices walked SERIALLY
//! inside each warp (`while s < ks { acc += ksplit_slice(...) }`, `ks =
//! cx.a64(A_KSK)`), ascending, which is the only form bit-identical to
//! ksplit+`gemv_reduce` on the same lane->word mapping (`bind/qsa_kv.md` §1, §5;
//! `PROGRAM-ORDER.md` §5 item 8). Slot 713 therefore feeds the reduction itself:
//! 20 must divide K = 2560 (kb = 128), and no other value can be written here.
//!
//! WHY 642/643 ONLY FOR STAGE 10: the kernel resolves the q weight/scale from
//! the `wt` row, not the blob — `fused_st_qsa_q.rs`'s `run` reads
//! `cx.wt[l*WT_STRIDE + WT_QSA_Q]` / `+ WT_QSA_Q_S` with `WT_STRIDE = 84`,
//! `WT_QSA_Q = 41`, `WT_QSA_Q_S = 42`, which `build_mega` fills as
//! `wt[b + 41] = u8p(cm.qsa_q[qsa_idx])`, `wt[b + 42] = u8p(cm.qsa_q_s[qsa_idx])`
//! for the `(l+1) % 4 == 0` rows only. Those two device addresses are NOT blob
//! slots, so this module does not write them (and cannot); it exposes
//! [`WT_QSA_Q_ROW`] / [`WT_QSA_Q_S_ROW`] so the wiring test can prove the
//! invariant the fill relies on, and the lead keeps `wt` as the single owner.
//!
//! WHAT THE CALLER MUST PASS (row 5, `fused_args_attn.rs` — the delegation
//! landed: `fused_args_attn.rs:1343` builds through `qsa_ops`): the scalars
//! above already resolved to
//! device addresses (`x.device_ptr(&stream).0`, exactly the expressions
//! `attn_stages` passes today), the q_idx-ordered weight/norm banks (12 entries
//! each, natural order, i.e. `cm.qsa_k[i]`, `cm.qsa_k_s[i]`, `cm.qsa_v[i]`,
//! `cm.qsa_v_s[i]`, `d_q_norm[i]`, `d_k_norm[i]`, `cm.qsa_o[i]`, `cm.qsa_o_s[i]`),
//! `kv_pos = model.mega.kv_pos`, the byte-cache bases (`d_kcode`, `d_kscale`,
//! `d_vcode`, `d_vscale`), the GDN half's out-proj banks so the layer-keyed
//! tables can be built complete, and `table_dev` — the device base of each
//! [`QSA_TABLE_COUNT`] table after ONE packed upload of [`qsa_table_image`]
//! (`graph_cache::alloc_zeros::<u64>` + one `memcpy_htod`, the `wt` mechanism;
//! `FusedArgs::add_device_table` is the wrapper that keeps them alive for the
//! captured replay). Base + [`qsa_table_offset`]`*8` per table.
//!
//! NOT DONE HERE (owned elsewhere): the `wt` rows, the attention part/merge
//! stages 13/14 (they read `cx.dt`, no slots), and the GDN rows of slots
//! 960..962. Nothing outside the four windows above is touched; `put` asserts
//! the window on every write.

// PLAN §4.2 has landed: the delegating builders call this module on the live
// boot path — `fused_args_attn.rs:1343` and `fused_args.rs:3625` call
// `fill_fused_args_qsa`, `fused_args.rs:3280/:3301` call `qsa_pre_operands` +
// `fill_fused_args_qsa_pre` from `install_fused_prefill_chunk` — so the WAVE13
// F5 law applies in full here: no `#![allow(dead_code)]` may blanket the module.
// (An allow here previously hid words that had lost their producers.)

use std::mem;

// ---------------------------------------------------------------------------
// Blob geometry (mirror of `rustgpu/src/kernels/fused.rs`; the engine crate
// does not link rustgpu, so the constants are duplicated deliberately).
// ---------------------------------------------------------------------------

/// U64 slots per stage (`fused.rs`'s `ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// First drafter id (`fused.rs`'s `D_BASE`).
pub(crate) const D_BASE: u32 = 64;
/// One past the last drafter id (`fused.rs`'s `D_MAX`); blob length key.
pub(crate) const D_MAX: usize = 96;
/// Blob words, `D_MAX * ARG_STRIDE` — frozen by CONTRACT.md so the drafter
/// waves never resize it.
pub(crate) const BLOB_WORDS: usize = D_MAX * ARG_STRIDE;

/// Base stage ids this module writes (`fused.rs`'s `S_*`).
pub(crate) const S_QSA_Q: u32 = 10;
pub(crate) const S_QSA_KV: u32 = 11;
pub(crate) const S_QSA_PREP: u32 = 12;
pub(crate) const S_OUT_PROJ: u32 = 15;

/// Mirrors `native_engine.rs`'s `LAYERS` (48) and the QSA bank length (12).
pub(crate) const LAYERS: usize = 48;
pub(crate) const QSA_LAYERS: usize = 12;
/// Out-of-range for the QSA family but needed to key the merged out-proj rows
/// (`g = l - (l+1)/4`, `fused_args_gdn.rs`'s bank length).
pub(crate) const GDN_LAYERS: usize = 36;

const _: () = assert!(BLOB_WORDS == 6144 && mem::size_of::<u64>() == 8);
const _: () = assert!(QSA_LAYERS == LAYERS / 4);
const _: () = assert!(
    D_BASE as usize > 36,
    "base ids never reach the drafter block"
);

/// `True` when layer `l` runs the QSA branch: `is_qsa = (l+1)%4 == 0`.
#[inline]
pub(crate) const fn is_qsa_layer(l: usize) -> bool {
    (l + 1).is_multiple_of(4)
}

/// The QSA bank ordinal of a QSA layer, `q_idx = (l+1)/4 - 1`.
/// Returns `usize::MAX` for a non-QSA layer: callers must gate on
/// [`is_qsa_layer`] (the layer-keyed table builders do, and leave those rows 0).
#[inline]
pub(crate) const fn qsa_idx_of(l: usize) -> usize {
    if is_qsa_layer(l) {
        (l + 1) / 4 - 1
    } else {
        usize::MAX
    }
}

/// The GDN bank ordinal, `g = l - (l+1)/4` (the `if l >= 3` guard in `gdn_cert`
/// is a no-op: integer `(l+1)/4 == 0` for l = 0,1,2).
#[inline]
pub(crate) const fn gdn_idx_of(l: usize) -> usize {
    l - (l + 1) / 4
}

// ---------------------------------------------------------------------------
// The `wt` row facts the fill depends on (documented, NOT written here).
// ---------------------------------------------------------------------------

/// `MG_W_STRIDE`: u64 words per layer in `build_mega`'s `d_wt` table.
pub(crate) const WT_STRIDE: usize = 84;
/// `MG_W_QSA_Q`: the word `fused_st_qsa_q.rs` reads for the q weight bytes.
pub(crate) const WT_QSA_Q_ROW: usize = 41;
/// `MG_W_QSA_Q_S`: the word it reads for the q per-16 scales.
pub(crate) const WT_QSA_Q_S_ROW: usize = 42;
/// The out-proj pair `fused_st_out_proj.rs` could use instead of slots 960/961
/// (`MG_W_QSA_O` / `MG_W_QSA_O_S`); recorded so a future switch is a one-line diff.
pub(crate) const WT_QSA_O_ROW: usize = 47;
const _: () = assert!(
    WT_QSA_Q_ROW + 1 == WT_QSA_Q_S_ROW && WT_STRIDE == 84 && WT_QSA_O_ROW == 47
);

// ---------------------------------------------------------------------------
// Per-stage slot offsets inside the 64-slot window, and the absolute slots the
// kernels name. The equalities below are compile-checked against the kernel's
// `A_*` arithmetic (642/643 for q, 713 for A_KSK, ...).
// ---------------------------------------------------------------------------

// S_QSA_Q (base 640) — fused_st_qsa_q.rs: `A_X = BASE + 2`, `A_OUT = BASE + 3`, `A_PART = BASE + 6`, `A_CTR = BASE + 7`.
const QQ_X: usize = 2; // 642: d_cur   f32[2560]
const QQ_OUT: usize = 3; // 643: d_qfull f32[12288]
const QQ_PART: usize = 6; // 646: d_partials base
const QQ_CTR: usize = 7;  // 647: d_qsa_ctr base (slots 0..768*16)
const QQ_LAST: usize = 7;
const _: () = assert!(S_QSA_Q as usize * ARG_STRIDE + QQ_X == 642);
const _: () = assert!(S_QSA_Q as usize * ARG_STRIDE + QQ_OUT == 643);
const _: () = assert!(S_QSA_Q as usize * ARG_STRIDE + QQ_CTR == 647);

// S_QSA_KV (base 704) — fused_st_qsa_kv.rs's A_KW..A_KSK (slots +0..+9) + A_PART/A_CTR (+10..+11).
const KV_KW: usize = 0; // 704: table u64[48] by l, cm.qsa_k[q_idx(l)]
const KV_KS: usize = 1; // 705: cm.qsa_k_s[q_idx(l)]
const KV_VW: usize = 2; // 706: cm.qsa_v[q_idx(l)]
const KV_VS: usize = 3; // 707: cm.qsa_v_s[q_idx(l)]
const KV_X: usize = 4; // 708: d_cur
const KV_KO: usize = 5; // 709: d_kv   f32[512]
const KV_VO: usize = 6; // 710: d_vv   f32[512]
const KV_N: usize = 7; // 711: m = 512
const KV_K: usize = 8; // 712: k = 2560
const KV_KSK: usize = 9; // 713: ksplit = 20
const KV_PART: usize = 10; // 714: d_partials + 1_572_864 B
const KV_CTR: usize = 11;  // 715: d_qsa_ctr + 49_152 B
const KV_LAST: usize = 11;
const _: () = assert!(S_QSA_KV as usize * ARG_STRIDE + KV_KSK == 713);
const _: () = assert!(S_QSA_KV as usize * ARG_STRIDE + KV_CTR == 715);

const QSA_KV_PART_BYTE_OFF: u64 = (768 * 2 * 16 * 16 * 4) as u64; // 1_572_864 B (fits 16 MiB d_partials)
const QSA_KV_CTR_BYTE_OFF: u64 = (768 * 16 * 4) as u64;          // 49_152 B (fits 52 KiB d_qsa_ctr)

/// The three baked scalars stage 11 reads with `cx.a64`, and the ksplit it
/// serializes over. `KSPLIT` must divide `QSA_KV_K` (kb = 128) or the slice
/// boundaries move and the reduction changes.
const QSA_KV_M: u64 = 512;
const QSA_KV_K: u64 = 2560;
const QSA_KV_KSPLIT: u64 = 20;
const _: () = assert!(QSA_KV_K.is_multiple_of(QSA_KV_KSPLIT) && QSA_KV_K / QSA_KV_KSPLIT == 128);

// S_QSA_PREP (base 768) — fused_st_qsa_prep.rs's A_QN..A_NH (slots +0..+13).
const PR_QN: usize = 0; // 768: table u64[12] by q_idx, d_q_norm   f32[256]
const PR_KN: usize = 1; // 769: table u64[12] by q_idx, d_k_norm   f32[256]
const PR_KV: usize = 2; // 770: d_kv
const PR_KST: usize = 3; // 771: d_kstage, slice(0..512) == base
const PR_VV: usize = 4; // 772: d_vv
const PR_QF: usize = 5; // 773: d_qfull
const PR_QOUT: usize = 6; // 774: d_qnormed
const PR_DPOS: usize = 7; // 775: d_tokpos + 4 bytes (row [1])
const PR_KC: usize = 8; // 776: table u64[12] d_kcode  + q_idx*kv_pos*512
const PR_KSC: usize = 9; // 777: table u64[12] d_kscale + q_idx*kv_pos*4
const PR_VC: usize = 10; // 778: table u64[12] d_vcode  + q_idx*kv_pos*256
const PR_VS: usize = 11; // 779: table u64[12] d_vscale + q_idx*kv_pos*32
const PR_NKV: usize = 12; // 780: n_kv = 2
const PR_NH: usize = 13; // 781: n_heads = 24
const PR_CSLOT: usize = 14; // 782: per-session KV window (backing_cslot)
const PR_PAGETBL: usize = 15; // 783: u32* d_kv_page_table, 0 = segmented
const PR_MAX_PAGES: usize = 16; // 784: u32 stride per session in d_kv_page_table
const PR_AGENTS: usize = 17; // 785: model.agents
const PR_LAST: usize = PR_AGENTS;
const _: () = assert!(S_QSA_PREP as usize * ARG_STRIDE + PR_NH == 781);
const _: () = assert!(S_QSA_PREP as usize * ARG_STRIDE + PR_LAST == 785);

/// The K8V4 byte-cache window strides, exactly `attn_stages`' `slice()` calls
/// (`q_idx * kv_pos * {512, 4, 256, 32}`), in table order KC, KS, VC, VS.
const BYTE_WINDOW_ELEMS: [u64; 4] = [512, 4, 256, 32];

// S_OUT_PROJ (base 960) — fused_st_out_proj.rs's A_W..A_K (slots +0..+5).
const OP_W: usize = 0; // 960: table u64[48] by l: qsa_o[q_idx] / gdn_out[g]
const OP_S: usize = 1; // 961: table u64[48] by l: qsa_o_s[q_idx] / gdn_out_s[g]
const OP_X: usize = 2; // 962: table u64[48] by l: d_qsa_attn / d_gdn_out
const OP_O: usize = 3; // 963: d_attn_out f32[2560]
const OP_N: usize = 4; // 964: m = 2560
const OP_K: usize = 5; // 965: k = 6144
const OP_LAST: usize = 5;
const _: () = assert!(S_OUT_PROJ as usize * ARG_STRIDE + OP_K == 965);

/// Stage 15's baked shape: 2560 rows, and 6144 = 24 heads x 256 attention width
/// = 36 GDN heads x 128, so both arms read the same `n`/`k`.
const OUT_PROJ_N: u64 = 2560;
const OUT_PROJ_K: u64 = 6144;

/// The windows this module owns, in id order. Every write is confined to one of
/// these, and every word of each window is written (used slots with their
/// value, the rest with 0) so a stale blob can never leak an operand.
const OWNED: [u32; 4] = [S_QSA_Q, S_QSA_KV, S_QSA_PREP, S_OUT_PROJ];

/// `True` when `sid` names a window this module owns (`put`/`zero_tail` may
/// therefore touch it and nothing else may be reached from here).
#[inline]
const fn owns_window(sid: u32) -> bool {
    let mut k = 0;
    let mut hit = false;
    while k < OWNED.len() {
        if OWNED[k] == sid {
            hit = true;
        }
        k += 1;
    }
    hit
}

/// First and last word of `sid`'s window the fill touches. A window whose lease
/// does not fit `ARG_STRIDE` would let `zero_tail` index past its own stage into
/// the next one — the one collision `put` cannot see from the inside.
#[inline]
const fn window_lease(sid: u32) -> (usize, usize) {
    if sid == S_QSA_Q {
        (0, QQ_LAST)
    } else if sid == S_QSA_KV {
        (0, KV_LAST)
    } else if sid == S_QSA_PREP {
        (0, PR_LAST)
    } else if sid == S_OUT_PROJ {
        (0, OP_LAST)
    } else {
        (0, 0)
    }
}

/// The only (stage, slot) pairs another builder may also write: the three
/// layer-keyed out-proj tables, whose GDN rows belong to `fused_args_gdn.rs`
/// (row 45) while this module writes the QSA rows. Every other owned word is
/// exclusive here, so the compose gate can assert a lease conflict from this
/// list alone instead of diffing blobs.
pub(crate) const QSA_SHARED_SLOTS: [(u32, usize); 3] = [
    (S_OUT_PROJ, OP_W),
    (S_OUT_PROJ, OP_S),
    (S_OUT_PROJ, OP_X),
];

// ---------------------------------------------------------------------------
// COMPOSE GEOMETRY (W07). `fill_fused_args_qsa` is written against the WHOLE
// frozen `[u64; BLOB_WORDS]` mirror, which on the composed launch also carries
// the drafter windows: `native_engine.rs`'s `bind_fused_draft_windows` binds
// SIDs 64..95 = words `DRAFT_REGION_WORDS..BLOB_WORDS` into that same
// allocation, and it can run BEFORE the decode leg re-fills these four windows.
// So the lease must be provably below the drafter region at compile time, and
// every write re-checked at run time.
// ---------------------------------------------------------------------------

/// First word the DRAFT leg owns (`D_BASE*ARG_STRIDE` = 4096).
pub(crate) const DRAFT_REGION_WORDS: usize = D_BASE as usize * ARG_STRIDE;
/// One past the highest word the QSA lease can reach: stage 15's window ends at
/// `(S_OUT_PROJ+1)*ARG_STRIDE` = 1024, i.e. 2048 words of clearance below the
/// drafter region and 3072 below the end of the blob.
pub(crate) const QSA_LEASE_TOP_WORDS: usize = (S_OUT_PROJ as usize + 1) * ARG_STRIDE;

const _: () = assert!(DRAFT_REGION_WORDS == 4096 && QSA_LEASE_TOP_WORDS == 1024);
const _: () = assert!(
    QSA_LEASE_TOP_WORDS <= DRAFT_REGION_WORDS,
    "the qsa lease reaches the drafter windows of the composed blob"
);
const _: () = assert!(
    DRAFT_REGION_WORDS < BLOB_WORDS && D_MAX > D_BASE as usize,
    "the composed blob carries no drafter region to keep out of"
);

// ---------------------------------------------------------------------------
// COMPOSE GUARDS (K05) — compile-time. Ports are merged into ONE blob by a
// later wave; the hazards are all resolvable from these constants, so each one
// aborts the BUILD rather than surfacing as a wrong-but-bit-exact decode.
// Nothing here changes a slot value or a byte of the blob.
// ---------------------------------------------------------------------------

const _: () = {
    // (1) Windows: distinct base-side ids, strictly increasing, inside the
    //     frozen blob, and each lease fits its own 64-word block.
    let mut k = 0;
    while k < OWNED.len() {
        let sid = OWNED[k];
        assert!(sid < D_BASE, "a qsa window id reaches the drafter block");
        assert!(
            (sid as usize + 1) * ARG_STRIDE <= BLOB_WORDS,
            "a qsa window leaves the frozen blob"
        );
        assert!(
            (sid as usize + 1) * ARG_STRIDE <= 2304,
            "a qsa window leaves the base half of the blob"
        );
        let (_lo, last) = window_lease(sid);
        assert!(last < ARG_STRIDE, "a qsa window lease leaves its stage");
        if k > 0 {
            assert!(OWNED[k] > OWNED[k - 1], "OWNED is not in strictly increasing id order");
        }
        k += 1;
    }

    // (2) Layer keying: the tables index a 12-entry and a 36-entry bank by `l`.
    //     If the predicate or the split moves, the keying reads past a bank —
    //     this must be a compile error, not a device fault at replay time.
    let mut l = 0;
    let mut n_qsa = 0;
    let mut n_gdn = 0;
    while l < LAYERS {
        if is_qsa_layer(l) {
            n_qsa += 1;
            assert!(qsa_idx_of(l) < QSA_LAYERS, "q_idx runs past the 12-entry QSA bank");
        } else {
            n_gdn += 1;
            assert!(qsa_idx_of(l) == usize::MAX, "a non-QSA layer keys the QSA bank");
            assert!(gdn_idx_of(l) < GDN_LAYERS, "g runs past the 36-entry GDN bank");
        }
        l += 1;
    }
    assert!(n_qsa == QSA_LAYERS, "the QSA layer split moved");
    assert!(n_gdn == GDN_LAYERS, "the GDN layer split moved");

    // (3) Pointer tables: one blob slot each, only inside owned windows, and
    //     the hand-written packed length still equals the sum of the rows.
    let mut i = 0;
    let mut total = 0;
    while i < QSA_TABLE_COUNT {
        let (_name, stage, off, len) = TABLE_META[i];
        assert!(owns_window(stage), "a qsa table targets a window this module does not own");
        assert!(off < ARG_STRIDE, "a qsa table slot offset leaves its window");
        assert!(len == LAYERS || len == QSA_LAYERS, "unexpected qsa table length");
        total += len;
        let mut j = i + 1;
        while j < QSA_TABLE_COUNT {
            let (_n2, stage2, off2, _l2) = TABLE_META[j];
            assert!(stage != stage2 || off != off2, "two qsa tables share one blob slot");
            j += 1;
        }
        i += 1;
    }
    assert!(
        total == QSA_TABLE_TOTAL_WORDS,
        "QSA_TABLE_TOTAL_WORDS drifted from the sum of TABLE_META"
    );

    // (4) The K8V4 byte-cache windows: four consecutive slots in the documented
    //     stride order, and stage 11's serialized ksplit triple unchanged.
    assert!(
        PR_KSC == PR_KC + 1 && PR_VC == PR_KC + 2 && PR_VS == PR_KC + 3,
        "the K8V4 byte-cache table slots are no longer consecutive"
    );
    assert!(
        BYTE_WINDOW_ELEMS[0] == 512
            && BYTE_WINDOW_ELEMS[1] == 4
            && BYTE_WINDOW_ELEMS[2] == 256
            && BYTE_WINDOW_ELEMS[3] == 32,
        "a K8V4 byte-window stride moved"
    );
    assert!(
        QSA_KV_M == 512 && QSA_KV_K == 2560 && QSA_KV_KSPLIT == 20,
        "stage 11's m/k/ksplit triple moved"
    );
    assert!(
        OUT_PROJ_N == 2560 && OUT_PROJ_K == 6144,
        "stage 15's baked shape moved"
    );

    // (5) The shared lease is exactly stage 15's three table slots, and no QSA
    //     table lands on a slot this module claims exclusively.
    assert!(
        QSA_SHARED_SLOTS[0].0 == S_OUT_PROJ
            && QSA_SHARED_SLOTS[1].0 == S_OUT_PROJ
            && QSA_SHARED_SLOTS[2].0 == S_OUT_PROJ,
        "only stage 15 may be shared"
    );
    let mut s = 0;
    while s < QSA_SHARED_SLOTS.len() {
        let (stage, off) = QSA_SHARED_SLOTS[s];
        assert!(owns_window(stage), "a shared slot lives outside the owned windows");
        assert!(
            stage != S_OUT_PROJ || off == OP_W || off == OP_S || off == OP_X,
            "a shared out-proj slot is not one of the three keyed tables"
        );
        s += 1;
    }

    // (6) COMPOSITION (W07): the fill is handed the whole mirror the draft leg
    //     binds, so the lease has to clear the drafter region by construction —
    //     not just fit the blob — and the four owned windows must be the only
    //     ones anywhere near it.
    let mut k = 0;
    while k < OWNED.len() {
        let sid = OWNED[k];
        let (_lo, last) = window_lease(sid);
        assert!(
            sid as usize * ARG_STRIDE + last < DRAFT_REGION_WORDS,
            "a qsa lease reaches a drafter window of the composed blob"
        );
        assert!(
            sid as usize * ARG_STRIDE + ARG_STRIDE <= DRAFT_REGION_WORDS,
            "a qsa window ends in the drafter region"
        );
        k += 1;
    }
    assert!(QSA_LEASE_TOP_WORDS <= DRAFT_REGION_WORDS);
    assert!(DRAFT_REGION_WORDS == D_BASE as usize * ARG_STRIDE);
};

// ---------------------------------------------------------------------------
// Profile gate
// ---------------------------------------------------------------------------

/// The single operand profile the fused QSA family supports: the K8V4 byte
/// cache (`model.kv8`) reached through the mega stage order (`AKS_QSA_KV=1`).
/// There is intentionally no second profile type or flag field: the f32-cache
/// twins of the prep trio and of attention part/merge were never ported, so
/// 776..779 and the K8V4 attention bodies have no f32 meaning, and
/// `build_fused`'s `anyhow::ensure!(model.kv8 && env_qsa_kv(), ...)` refuses to
/// boot `AKS_FUSED=1` unless both flags hold — which is what this predicate
/// restates and what [`QsaFusedOperands::k8v4`] enforces at construction.
///
/// [`QsaFusedOperands::k8v4`]: QsaFusedOperands::k8v4
#[inline]
pub(crate) const fn kv8_mega_admitted(kv8: bool, aks_qsa_kv: bool) -> bool {
    kv8 && aks_qsa_kv
}

// ---------------------------------------------------------------------------
// F01 CAPACITY - KV BYTES PER POSITION (THE FOUR ARMS) AND THE 1M ADDRESSING
// AUDIT. PLAN-SATURATION-11 PH5, base commit 87829e0. Additive only: nothing
// under this banner changes a cast, a slot id, or `TABLE_META` (:538), and
// `kv8_mega_admitted` above is unmodified, so the admission path reads exactly
// what it read before. No row here is a byte-space row in `TABLE_META`: that
// table's tuple is (name, stage u32, off usize, len usize) in WORD space and
// the tests at :415-:416, :421 and :1581-:1586 grade that census, so a byte
// count added there would break the one file this row must leave alone.
//
// THE TABLE, as the allocator reports it. The K8V4 pair DERIVES from constants
// already in this file; the f32 pair is a literal plus its cite, because no
// in-file constant decomposes it (4096 B per layer per position is not a
// constant here), so nothing is invented to make the derivation look finished.
//   K8V4       9648 B/pos  = 804 B/pos/layer x QSA_LAYERS (12, :155)
//   K8V4+MTP  10452 B/pos  = 9648 + 804  (one extra position-worth of stride)
//   f32      49152 B/pos   -- lib.rs:1306 and :1355,
//                             `assert_eq!(r.kv_bytes_per_position, 49_152)`
//   f32+MTP  53248 B/pos   = 49152 + 4096, the 4096 leg being lib.rs:1240
//                             `assert_eq!(r.mtp_kv_bytes_per_position, 4096)`
// Allocator truth this mirrors, kept at anchor level and not restated here:
// native_engine.rs:13322 `pub const QSA_RING_TOTAL_STRIDE: usize = 804;`,
// lib.rs:1241-:1242 (MTP leg 804, K8V4 kv 9648), lib.rs:1109
// `kv_bytes_per_position: self.kv.layout().bytes_per_position(g)` (the read
// this table mirrors), record/FACTS.toml:142-:143
// `key = "kv_k8v4_bytes_per_pos" / value = 9648` (the same-named key at
// :133-:134, value 9216, is marked `superseded_by` at :139 - 9216 is the stale
// arm, 9648 is allocator truth).
// ---------------------------------------------------------------------------

/// The K8V4 byte-cache stride in bytes per position per layer: the sum of the
/// four window strides at [`BYTE_WINDOW_ELEMS`] (512 + 4 + 256 + 32 = 804),
/// which is `native_engine.rs:13322`'s `QSA_RING_TOTAL_STRIDE`.
const KV_BPP_STRIDE_K8V4: u64 = BYTE_WINDOW_ELEMS[0]
    + BYTE_WINDOW_ELEMS[1]
    + BYTE_WINDOW_ELEMS[2]
    + BYTE_WINDOW_ELEMS[3];
const _: () = assert!(KV_BPP_STRIDE_K8V4 == 804);

/// K8V4: the stride times the 12-entry QSA bank. 804 x 12 = 9648 B/pos.
const KV_BPP_K8V4: u64 = KV_BPP_STRIDE_K8V4 * QSA_LAYERS as u64;
const _: () = assert!(KV_BPP_K8V4 == 9648);

/// Canonical single-path KV capacity arm (K8V4 only; F32 and MTP arms retired).
pub(crate) const KV_BPP_ARMS: [(&str, u64); 1] = [("K8V4", KV_BPP_K8V4)];
const _: () = assert!(KV_BPP_ARMS[0].1 == 9648);

/// The default-context arena: 9648 B/pos x 262144 positions.
const KV_BPP_ARENA_BYTES: u64 = KV_BPP_ARMS[0].1 * 262_144;
/// The product is exact - 9648 x 262144 = 2529165312 B (2.529 GB per
/// 262144-token session, `record/FACTS.toml:145`), and it already exceeds
/// i32::MAX, which is why the i32 crossover below is the sharper warning.
const _: () = assert!(KV_BPP_ARENA_BYTES == 2529165312);
const _: () = assert!(KV_BPP_ARENA_BYTES > i32::MAX as u64);

/// u32 crossover, COMPUTED not quoted: the highest position count whose K8V4
/// byte offset still fits a u32. u32::MAX / 9648 = 445166 positions
/// (9648 x 445166 = 4294961568 <= u32::MAX; one more position crosses).
const KV_BPP_U32_CROSSOVER_POS: u64 = u32::MAX as u64 / KV_BPP_ARMS[0].1;
const _: () = assert!(KV_BPP_U32_CROSSOVER_POS == 445166);

/// The companion, same divisor, signed 32-bit: i32::MAX / 9648 = 222583.
/// The arena at the DEFAULT ctx (262144) is already above that, so an int32 leg
/// in the KV byte path is broken at 262144 positions, not only above 445166.
const KV_BPP_I32_CROSSOVER_POS: u64 = i32::MAX as u64 / KV_BPP_ARMS[0].1;
const _: () = assert!(KV_BPP_I32_CROSSOVER_POS == 222583);

// ---------------------------------------------------------------------------
// THE u32 TRUNCATION AUDIT - a static census of every offset site in THIS file
// at base 87829e0, with the integer width each computes in. No build, no run,
// no GPU: this is a reading of the file, and the verdict is a NEGATIVE.
//
//   BYTE space - the only byte-offset arithmetic in the file, and it is u64:
//     `byte_cache_window` (:928-:929) returns
//     `base + (i as u64) * kv_pos * elems_per_row`, every operand u64, called
//     at :958, :961, :964 and :967 for the four K8V4 pools (KC, KS, VC, VS),
//     QSA_LAYERS rows each. The widest leg there is
//     `d_kcode + 11 * 1_000_000 * 512` = 5.632e9 B, and the whole K8V4 session
//     at the 1M ceiling is 1_000_000 * 9648 = 9_648_000_000 B - both above
//     u32::MAX (4_294_967_295), which is exactly why the u64 form is load-bearing
//     and why the crossover numbers above are published next to it.
//   WORD space - u32 slot ids and word offsets, all bounded by
//     D_BASE (64, :140) x ARG_STRIDE (64, :138) = 4096 words, none a byte
//     offset: `D_BASE` :140, the stage ids `S_QSA_Q`/`S_QSA_KV`/`S_QSA_PREP`/
//     `S_OUT_PROJ` :148-:151, `OWNED: [u32; 4]` :285,
//     `QSA_SHARED_SLOTS: [(u32, usize); 3]` :325, and the three `as u32` casts
//     in the file (:1628, :1647, :1894), each of which casts a slot id against
//     `OWNED`/`D_BASE`, never a byte count.
//   POSITION space - usize throughout, widened only after saturating math:
//     :2250-:2252 (`n_rows`, `si_cbase`, `kv_pos`), whose operands `si`,
//     `cslot`, `agents` are usize at :2230-:2232 and pass `saturating_sub` /
//     `saturating_mul` before `as u64`, so they saturate and cannot wrap.
//   DEVICE side, outside this row's ownership: the prefill kernel walk
//     documented at :1929-:1937 (`cbase = q_idx * kv_pos + si_cbase`, then
//     `kc0.add(cbase * 512)`, citing fused_st_qsa_prep.rs:824-828). It is a
//     whole-pool base handed to the kernel, not a table site in this file.
//
// VERDICT: this file has NO u32-width byte-offset site at base 87829e0, so the
// audit changes no cast and fixes no defect - it publishes the census, the two
// crossovers and the reason the u64 legs must stay u64. Re-run it with:
//   grep -n ' as u32' crates/engine/src/fused_args_qsa.rs      # -> 1628,1647,1894 only
//   grep -nE 'u32[^(A-Za-z0-9_]*(kv_pos|byte|bytes)' crates/engine/src/fused_args_qsa.rs   # -> 0 hits
//   grep -n 'byte_cache_window' crates/engine/src/fused_args_qsa.rs  # -> 928 def, 958/961/964/967 uses
// A hit on the second command refutes this verdict and turns the row into a
// real widening fix, which would outrank the table publication above.
//
// CTX, AND THE 1M HALF OF THE ROW'S TITLE (finding text, deliberately not an
// assertion): the default is unchanged at this base and this row touches none
// of its sites - crates/core/src/yarn.rs:17 `pub const TRAINING_LEN: u64 =
// 262_144` -> crates/engine/src/lib.rs:591
// `pub const KV_WINDOW_TOKENS: usize = aks_core::yarn::TRAINING_LEN as usize`
// -> lib.rs:625 `const _: () = assert!(KV_LAYERS == 12 && KV_WINDOW_TOKENS ==
// 262_144)`, plus the rule rows lib.rs:1154 / :1158 / :1162
// `AllocatorRules { max_ctx: 262_144, .. }`. The 1000000 MAX has no site: no
// max-context clamp of 1000000 exists anywhere in crates/ or rustgpu/ at base
// 87829e0 in the sense that matters: no line ties a 1000000 literal to a
// context cap. The raw literal search is NOT empty - `grep -rnE
// '1000000|1_000_000' crates/ rustgpu/` returns thousands of lines, nearly all
// PTX float immediates (`0f41000000`) and `1_000_000_000` BYTE sizes
// (capacity.rs:2123, :2324) - so the deciding command is the join, run on this
// base at R2 and returning 0 lines:
// grep -rnE '(max_ctx|MAX_CTX|context_tokens)[^A-Za-z0-9_]*(1_000_000|1000000)|(1_000_000|1000000)[^A-Za-z0-9_]*(max_ctx|MAX_CTX)' crates/ rustgpu/
// The named near hits are not ctx caps either: fused_args_tail.rs:1398
// `TailTokenScalars::new(2, 1_000_000, 4, 0.9)` is a token id,
// dspine_serve.rs:1144 `assert!(hlen > 0 && hlen < 1_000_000)` is a length
// guard, graph_cache.rs:257 is an FNV constant. Asserting a clamp that is not
// there would be a false statement, and inventing one is a behaviour change in
// files F01 does not own, so the absence is the published result and the
// addressing consequence is stated in its place (see the crossover asserts).
//
// NOT IN THIS ROW: the served-token leg of the row's job moves to its gated
// twin in R7 (plan.md Done-when 9); nothing here computes served tokens.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Device pointer tables
// ---------------------------------------------------------------------------

/// Number of device `u64[]` pointer tables the QSA family needs. Table `i` is
/// described by [`qsa_table_name`] / [`qsa_table_slot`] / [`qsa_table_offset`]
/// and its content is [`qsa_table_words`]; all of them are ONE contiguous slice
/// of [`qsa_table_image`].
pub(crate) const QSA_TABLE_COUNT: usize = 13;

const T_KV_K: usize = 0;
const T_KV_K_S: usize = 1;
const T_KV_V: usize = 2;
const T_KV_V_S: usize = 3;
const T_Q_NORM: usize = 4;
const T_K_NORM: usize = 5;
const T_KCODE: usize = 6;
const T_KSCALE: usize = 7;
const T_VCODE: usize = 8;
const T_VSCALE: usize = 9;
const T_OP_W: usize = 10;
const T_OP_S: usize = 11;
const T_OP_X: usize = 12;

/// (name, stage, slot offset, length) per table id, indexed by table id.
const TABLE_META: [(&str, u32, usize, usize); QSA_TABLE_COUNT] = [
    ("cm.qsa_k[q_idx(l)] by l", S_QSA_KV, KV_KW, LAYERS),
    ("cm.qsa_k_s[q_idx(l)] by l", S_QSA_KV, KV_KS, LAYERS),
    ("cm.qsa_v[q_idx(l)] by l", S_QSA_KV, KV_VW, LAYERS),
    ("cm.qsa_v_s[q_idx(l)] by l", S_QSA_KV, KV_VS, LAYERS),
    ("d_q_norm[q_idx]", S_QSA_PREP, PR_QN, QSA_LAYERS),
    ("d_k_norm[q_idx]", S_QSA_PREP, PR_KN, QSA_LAYERS),
    ("d_kcode window[q_idx]", S_QSA_PREP, PR_KC, QSA_LAYERS),
    ("d_kscale window[q_idx]", S_QSA_PREP, PR_KSC, QSA_LAYERS),
    ("d_vcode window[q_idx]", S_QSA_PREP, PR_VC, QSA_LAYERS),
    ("d_vscale window[q_idx]", S_QSA_PREP, PR_VS, QSA_LAYERS),
    ("out_proj w by l (QSA rows)", S_OUT_PROJ, OP_W, LAYERS),
    ("out_proj s by l (QSA rows)", S_OUT_PROJ, OP_S, LAYERS),
    ("out_proj x by l (QSA rows)", S_OUT_PROJ, OP_X, LAYERS),
];

/// Words in the packed pointer-table upload: `4*48 + 2*12 + 4*12 + 3*48`.
pub(crate) const QSA_TABLE_TOTAL_WORDS: usize =
    4 * LAYERS + 2 * QSA_LAYERS + 4 * QSA_LAYERS + 3 * LAYERS;

/// First word of table `i` inside the packed image.
pub(crate) const fn qsa_table_offset(i: usize) -> usize {
    assert!(i < QSA_TABLE_COUNT, "qsa table id out of range");
    let mut n = 0usize;
    let mut k = 0usize;
    while k < i {
        n += TABLE_META[k].3;
        k += 1;
    }
    n
}

/// The args slot holding table `i`'s device base pointer.
pub(crate) const fn qsa_table_slot(i: usize) -> usize {
    let (_, stage, off, _) = TABLE_META[i];
    stage as usize * ARG_STRIDE + off
}

/// Words in table `i`.
pub(crate) const fn qsa_table_len(i: usize) -> usize {
    TABLE_META[i].3
}

const _: () = assert!(
    qsa_table_offset(0) == 0
        && qsa_table_slot(0) == S_QSA_KV as usize * ARG_STRIDE
        && qsa_table_len(0) == LAYERS
);

// ---------------------------------------------------------------------------
// Operands
// ---------------------------------------------------------------------------

/// Every host operand the QSA family needs, already resolved to device
/// addresses. Plain `u64`s and slices of `u64`s: no stream, no engine handle,
/// no CUDA call touches this struct.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct QsaFusedOperands {
    // ---- profile gate (see [`kv8_mega_admitted`]) -------------------------
    /// `model.kv8` — the K8V4 byte cache is installed.
    pub kv8: bool,
    /// `env_qsa_kv()` — `AKS_QSA_KV` is on, i.e. the mega stage order.
    pub aks_qsa_kv: bool,

    // ---- layer-invariant buffers (the single decode row) ------------------
    /// `model.mega.kv_pos`, the byte-pool stride of the K8V4 windows.
    pub kv_pos: u64,
    /// Per-session KV window (`backing_cslot`).
    pub cslot: u64,
    /// `d_kv_page_table` device pointer, or `0` for segmented mode.
    pub pagetbl: u64,
    /// Stride in `u32` entries per session in `d_kv_page_table`.
    pub max_pages: u64,
    /// Resident session slot count (`model.agents >= 1`).
    pub agents: u64,
    /// `model.d_cur` f32[2560] — the residual row every projection reads.
    pub d_cur: u64,
    /// `model.d_qfull` f32[12288] — q GEMV out / prep input.
    pub d_qfull: u64,
    /// `model.d_kv` f32[512] — k GEMV out / `k_stage_d` input.
    pub d_kv: u64,
    /// `model.d_vv` f32[512] — v GEMV out / `kv_pack_d` input.
    pub d_vv: u64,
    /// `model.d_kstage` f32[512] per row; the host passes `slice(0..512)`,
    /// whose device address equals the base, which is what goes in slot 771.
    pub d_kstage: u64,
    /// `model.d_qnormed` f32[12288] — `q_prep_rot_d` out.
    pub d_qnormed: u64,
    /// `model.d_tokpos`; slot 775 is `+ 4` bytes (the host's `slice(1..2)`).
    pub d_tokpos: u64,
    /// `model.d_qsa_attn` f32[2560] — out-proj input on QSA rows (table 12).
    pub d_qsa_attn: u64,
    /// `model.d_attn_out` f32[2560] — out-proj out, both arms.
    pub d_attn_out: u64,

    // ---- K8V4 byte-cache bases (window tables are derived from these) -----
    /// `model.d_kcode` (u8), whole buffer; windows are `q_idx*kv_pos*512`.
    pub d_kcode: u64,
    /// `model.d_kscale` (u8), windows `q_idx*kv_pos*4`.
    pub d_kscale: u64,
    /// `model.d_vcode` (u8), windows `q_idx*kv_pos*256`.
    pub d_vcode: u64,
    /// `model.d_vscale` (u8), windows `q_idx*kv_pos*32`.
    pub d_vscale: u64,

    // ---- q_idx-ordered banks (natural order, 12 entries) -----------------
    /// `cm.qsa_k[i].device_ptr()` (NVFP4 bytes).
    pub qsa_k: Vec<u64>,
    /// `cm.qsa_k_s[i]` (u8 per-16 scales).
    pub qsa_k_s: Vec<u64>,
    /// `cm.qsa_v[i]`.
    pub qsa_v: Vec<u64>,
    /// `cm.qsa_v_s[i]`.
    pub qsa_v_s: Vec<u64>,
    /// `d_q_norm[i]` f32[256] (the f32 conversion, not the BF16 container).
    pub q_norm: Vec<u64>,
    /// `d_k_norm[i]` f32[256].
    pub k_norm: Vec<u64>,
    /// `cm.qsa_o[i]` — out-proj weights, QSA rows.
    pub qsa_o: Vec<u64>,
    /// `cm.qsa_o_s[i]`.
    pub qsa_o_s: Vec<u64>,

    // ---- GDN half's out-proj rows (passed through, owned by row 45) -------
    /// `cm.gdn_out[g]`, 36 entries, for table 10's non-QSA rows.
    pub gdn_out: Vec<u64>,
    /// `cm.gdn_out_s[g]`, for table 11's non-QSA rows.
    pub gdn_out_s: Vec<u64>,
    /// `model.d_gdn_out` f32[2560], for table 12's non-QSA rows (a scalar, so
    /// every GDN row repeats it — that is what `attn_stages` launches).
    pub d_gdn_out: u64,
    /// `model.d_partials` — shared Split-K scratch for 376-CTA QSA Q & KV.
    pub d_partials: u64,
    /// `model.d_qsa_ctr` — `[832 * 16]` u32 arrival counters for QSA Q & KV.
    pub d_qsa_ctr: u64,

    // ---- uploaded table bases (slot values) ------------------------------
    /// Device base of each table after the ONE packed upload; index = table id.
    /// `base + qsa_table_offset(i) * 8`.
    pub table_dev: [u64; QSA_TABLE_COUNT],
}

impl QsaFusedOperands {
    /// Profile + completeness check as a one-line reason (`None` == satisfied).
    /// Cheap and pure: the delegating builder returns it as an `anyhow::Error`
    /// before touching the blob, so a mis-wired boot gets a message instead of
    /// a panic.
    pub(crate) fn check(&self) -> Option<&'static str> {
        if !kv8_mega_admitted(self.kv8, self.aks_qsa_kv) {
            return Some(
                "fused_args_qsa: the K8V4 profile is required \
                         (model.kv8 && AKS_QSA_KV=1); the f32-cache twins of \
                         qsa_prep/attn_part/attn_merge were never ported",
            );
        }
        if self.kv_pos == 0 || self.cslot == 0 || self.agents == 0 {
            return Some(
                "fused_args_qsa: kv_pos, cslot, and agents must all be non-zero",
            );
        }
        if self.pagetbl != 0 && (self.max_pages == 0 || self.cslot > self.max_pages * 512) {
            return Some(
                "fused_args_qsa: paged mode requires max_pages * 512 >= cslot",
            );
        }
        let banks = [
            &self.qsa_k,
            &self.qsa_k_s,
            &self.qsa_v,
            &self.qsa_v_s,
            &self.q_norm,
            &self.k_norm,
            &self.qsa_o,
            &self.qsa_o_s,
        ];
        for bank in banks {
            if bank.len() != QSA_LAYERS {
                return Some(
                    "fused_args_qsa: a QSA bank is not 12 entries, so the q_idx \
                     keying of the layer tables would read past it",
                );
            }
        }
        for bank in [&self.gdn_out, &self.gdn_out_s] {
            // Empty is allowed (row 45 not wired yet): the merged out-proj tables
            // then hold only the QSA rows.
            if !bank.is_empty() && bank.len() != GDN_LAYERS {
                return Some(
                    "fused_args_qsa: a GDN out-proj bank is neither empty nor 36 \
                     entries, so out row g could not be keyed",
                );
            }
        }
        for p in self.table_dev {
            if p == 0 {
                return Some(
                    "fused_args_qsa: a pointer table was never uploaded \
                     (qsa_table_image + alloc_zeros/memcpy_htod, then \
                     base + qsa_table_offset(i)*8 into table_dev)",
                );
            }
        }
        // Layer-invariant operands that every QSA layer reads unconditionally.
        if self.d_cur == 0
            || self.d_qfull == 0
            || self.d_kv == 0
            || self.d_vv == 0
            || self.d_kstage == 0
            || self.d_qnormed == 0
            || self.d_tokpos == 0
            || self.d_attn_out == 0
        {
            return Some("fused_args_qsa: a layer-invariant device operand is 0");
        }
        if self.d_qsa_attn == 0 || self.d_gdn_out == 0 {
            return Some(
                "fused_args_qsa: an out-proj input pointer is 0 (both arms \
                         of stage 15 read every row of table 12)",
            );
        }
        if self.d_partials == 0 || self.d_qsa_ctr == 0 {
            return Some("fused_args_qsa: d_partials or d_qsa_ctr is 0");
        }
        // GUARD: the four byte-cache bases are not covered by the layer-invariant
        // list above, and a 0 base does not fail loudly — `byte_cache_window`
        // adds `q_idx*kv_pos*elems` to it, so table rows 776..779 become small
        // non-null addresses that read real device memory belonging to whatever
        // lives at 0. Stage 12 has no way to tell that from a cache.
        if self.d_kcode == 0
            || self.d_kscale == 0
            || self.d_vcode == 0
            || self.d_vscale == 0
        {
            return Some(
                "fused_args_qsa: a K8V4 byte-cache base is 0, so the q_idx window \
                     tables at 776..779 are offset-only addresses (guard K05)",
            );
        }
        None
    }

    /// The device address the host puts in slot 775: `d_tokpos.slice(1..2)`,
    /// i.e. base + one i32. Exposed so the fill and its test cannot drift apart.
    #[inline]
    pub(crate) fn dpos_word(&self) -> u64 {
        // 4 bytes = the i32 row at index 1 of d_tokpos.
        self.d_tokpos + 4
    }
}

/// Free-function form of [`QsaFusedOperands::check`] for the delegating builder.
/// Wired: `fused_args.rs:3622` and `fused_args_attn.rs:1302` turn its `Some`
/// into the boot refusal before either fill runs.
#[inline]
pub(crate) fn qsa_fused_operand_error(ops: &QsaFusedOperands) -> Option<&'static str> {
    ops.check()
}

/// Rows of table `i` that are 0 AND that a kernel will dereference. The 36 GDN
/// rows of stage 11's four `l`-keyed tables are correct-by-design (the stage
/// returns first); stage 12's `q_idx` tables and stage 15's merged tables are
/// read on every row, so a zero there is a null device pointer on a live path.
/// Called on the boot path by [`qsa_ports_composable`] below, once per table.
pub(crate) fn qsa_zero_rows_read(i: usize, ops: &QsaFusedOperands) -> usize {
    let (name, stage, _off, len) = TABLE_META[i];
    let words = qsa_table_words(i, ops);
    assert!(
        words.len() == len,
        "qsa table {i} ({name}) built {} words, expected {len}",
        words.len()
    );
    let mut n = 0;
    let mut r = 0;
    while r < len {
        let read = if stage == S_QSA_KV {
            is_qsa_layer(r)
        } else {
            // stage 12 indexes with its own q_idx (all 12 rows); stage 15 is
            // read by BOTH arms on EVERY layer.
            true
        };
        if read && words[r] == 0 {
            n += 1;
        }
        r += 1;
    }
    n
}

/// COMPOSE GATE (K05): [`QsaFusedOperands::check`] plus the invariants that only
/// bite once these ports are merged into the one-launch program. `None` means
/// safe to compose: every row any arm reads is a live device address, the 13
/// tables came from one non-aliased packed upload, and row 45's half of stage 15
/// has landed.
///
/// Deliberately NOT called from [`fill_fused_args_qsa`]: pre-compose the GDN
/// half of the out-proj rows is legitimately absent, so this runs at the merge
/// instead and the boot path keeps the behaviour it has today. Guards only — it
/// reads `ops` and cannot change a byte of the blob. Wired at
/// `fused_args_attn.rs:1316`, so the compose refusal is a boot refusal today.
pub(crate) fn qsa_ports_composable(ops: &QsaFusedOperands) -> Option<&'static str> {
    if let Some(reason) = ops.check() {
        return Some(reason);
    }
    let banks = [
        &ops.qsa_k,
        &ops.qsa_k_s,
        &ops.qsa_v,
        &ops.qsa_v_s,
        &ops.q_norm,
        &ops.k_norm,
        &ops.qsa_o,
        &ops.qsa_o_s,
    ];
    for bank in banks {
        if bank.contains(&0) {
            return Some(
                "fused_args_qsa: a QSA bank entry is 0, so the table row keyed from \
                     it is a null device pointer (compose guard K05)",
            );
        }
    }
    for bank in [&ops.gdn_out, &ops.gdn_out_s] {
        if bank.contains(&0) {
            return Some(
                "fused_args_qsa: a GDN out-proj bank entry is 0, so stage 15 reads \
                     null on that layer (compose guard K05)",
            );
        }
    }
    if ops.gdn_out.len() != GDN_LAYERS || ops.gdn_out_s.len() != GDN_LAYERS {
        return Some(
            "fused_args_qsa: the GDN half of the merged out-proj rows (row 45) is not \
                 wired, so slots 960..962 read 0 on 36 of 48 layers (compose guard K05)",
        );
    }
    for i in 0..QSA_TABLE_COUNT {
        if qsa_zero_rows_read(i, ops) != 0 {
            return Some(
                "fused_args_qsa: a pointer-table row a kernel reads is 0 \
                     (compose guard K05)",
            );
        }
    }
    let mut i = 0;
    while i < QSA_TABLE_COUNT {
        let mut j = i + 1;
        while j < QSA_TABLE_COUNT {
            if ops.table_dev[i] == ops.table_dev[j] {
                return Some(
                    "fused_args_qsa: two pointer tables share one device base, so the \
                         packed upload aliased (compose guard K05)",
                );
            }
            j += 1;
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// Table content
// ---------------------------------------------------------------------------

/// Re-key a `q_idx`-ordered bank (12 entries) into a `l`-ordered table (48
/// entries): row `l` = `bank[(l+1)/4 - 1]` on QSA layers, 0 elsewhere. This is
/// what stage 11's `*kw_p.add(l as usize)` reads; the 36 GDN rows are never
/// touched (the stage returns first), and 0 makes that visible in a dump.
pub(crate) fn qsa_bank_by_layer(bank: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; LAYERS];
    for (l, row) in out.iter_mut().enumerate() {
        if is_qsa_layer(l) {
            let q = qsa_idx_of(l);
            *row = bank.get(q).copied().unwrap_or(0);
        }
    }
    out
}

/// A `q_idx`-ordered table (stage 12 indexes its tables with `q_idx` itself):
/// identity copy, length-checked by the caller.
pub(crate) fn qsa_table_by_idx(bank: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; QSA_LAYERS];
    for (i, row) in out.iter_mut().enumerate() {
        *row = bank.get(i).copied().unwrap_or(0);
    }
    out
}

/// The K8V4 byte-cache window of q_idx `i`: the host's
/// `d_kcode.slice(i*kv_pos*elems .. (i+1)*kv_pos*elems)` slices the device
/// address down to the layer's own window, so the table row IS
/// `base + i*kv_pos*elems` in bytes (u8 elements, so elems == bytes here).
pub(crate) fn byte_cache_window(base: u64, kv_pos: u64, elems_per_row: u64, i: usize) -> u64 {
    base + (i as u64) * kv_pos * elems_per_row
}

/// The merged out-proj row table (stage 15, indexed by `l` for EVERY layer
/// because both arms read it): the QSA rows from `qsa_bank`, the GDN rows from
/// `gdn_bank`. `gdn_bank` may be empty (the GDN half not wired yet), which
/// leaves the 36 GDN rows 0 rather than inventing pointers here.
pub(crate) fn out_proj_layer_table(qsa_bank: &[u64], gdn_bank: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; LAYERS];
    for (l, row) in out.iter_mut().enumerate() {
        *row = if is_qsa_layer(l) {
            qsa_bank.get(qsa_idx_of(l)).copied().unwrap_or(0)
        } else {
            gdn_bank.get(gdn_idx_of(l)).copied().unwrap_or(0)
        };
    }
    out
}

/// Table `i`'s words, in the same order the packed upload uses.
pub(crate) fn qsa_table_words(i: usize, ops: &QsaFusedOperands) -> Vec<u64> {
    match i {
        T_KV_K => qsa_bank_by_layer(&ops.qsa_k),
        T_KV_K_S => qsa_bank_by_layer(&ops.qsa_k_s),
        T_KV_V => qsa_bank_by_layer(&ops.qsa_v),
        T_KV_V_S => qsa_bank_by_layer(&ops.qsa_v_s),
        T_Q_NORM => qsa_table_by_idx(&ops.q_norm),
        T_K_NORM => qsa_table_by_idx(&ops.k_norm),
        T_KCODE => (0..QSA_LAYERS)
            .map(|q| byte_cache_window(ops.d_kcode, ops.kv_pos, BYTE_WINDOW_ELEMS[0], q))
            .collect(),
        T_KSCALE => (0..QSA_LAYERS)
            .map(|q| byte_cache_window(ops.d_kscale, ops.kv_pos, BYTE_WINDOW_ELEMS[1], q))
            .collect(),
        T_VCODE => (0..QSA_LAYERS)
            .map(|q| byte_cache_window(ops.d_vcode, ops.kv_pos, BYTE_WINDOW_ELEMS[2], q))
            .collect(),
        T_VSCALE => (0..QSA_LAYERS)
            .map(|q| byte_cache_window(ops.d_vscale, ops.kv_pos, BYTE_WINDOW_ELEMS[3], q))
            .collect(),
        T_OP_W => out_proj_layer_table(&ops.qsa_o, &ops.gdn_out),
        T_OP_S => out_proj_layer_table(&ops.qsa_o_s, &ops.gdn_out_s),
        T_OP_X => out_proj_layer_table(&dual(ops.d_qsa_attn), &dual(ops.d_gdn_out)),
        _ => unreachable!("qsa table id {i}"),
    }
}

/// One value repeated [`LAYERS`] times: the out-proj input pointers are
/// layer-invariant per arm, so the merged table is built with the same shape as
/// the weight banks.
fn dual(v: u64) -> Vec<u64> {
    vec![v; LAYERS]
}

// ---------------------------------------------------------------------------
// Slot writes
// ---------------------------------------------------------------------------

/// Write `val` to offset `off` inside stage `sid`'s window, aborting before the
/// store if the address would leave that window (CONTRACT: stage SID owns
/// `[SID*64, SID*64+64)`, and two stages must never collide) or land in the
/// drafter windows of the composed blob.
///
/// COMPOSITION GUARD (W07, release-live): `blob` here is the WHOLE frozen
/// 6144-word mirror, so a window guard that stops at `blob.len()` would still
/// let a drifted stage id scribble on SIDs 64..95 — the words the draft leg
/// binds first on the composed path, and whose corruption is silent. Both the
/// id and the resolved word are refused at or above `D_BASE`. Zero-triggered on
/// the lawful path: `OWNED` is 10/11/12/15 and the lease tops out at word 1024.
#[inline]
fn put(blob: &mut [u64; BLOB_WORDS], sid: u32, off: usize, val: u64) {
    assert!(
        (sid as usize) < D_BASE as usize,
        "compose guard W07: stage {sid} is a DRAFTER window (ids start at {D_BASE}); \
         the QSA lease owns only {OWNED:?}"
    );
    assert!(
        off < ARG_STRIDE,
        "stage {sid}: slot offset {off} exceeds ARG_STRIDE {ARG_STRIDE}"
    );
    let base = sid as usize * ARG_STRIDE;
    let i = base + off;
    assert!(
        i >= base && i < base + ARG_STRIDE && i < blob.len(),
        "stage {sid} slot {off}: write leaves its window ({i} of {} words)",
        blob.len()
    );
    assert!(
        i < DRAFT_REGION_WORDS,
        "compose guard W07: qsa write at word {i} (stage {sid}, slot {off}) lands in \
         the drafter region of the composed {BLOB_WORDS}-word blob, which starts at \
         {DRAFT_REGION_WORDS}"
    );
    blob[i] = val;
}

/// Zero every slot of `sid`'s window above `used` (inclusive bound `used+1`),
/// so retired and unused entries are deterministically 0 rather than whatever a
/// previous build left behind.
#[inline]
fn zero_tail(blob: &mut [u64; BLOB_WORDS], sid: u32, used: usize) {
    for o in (used + 1)..ARG_STRIDE {
        put(blob, sid, o, 0);
    }
}

/// Table `i`'s device base into the slot its stage reads.
#[inline]
fn put_table(blob: &mut [u64; BLOB_WORDS], ops: &QsaFusedOperands, i: usize) {
    let (name, sid, off, _) = TABLE_META[i];
    let p = ops.table_dev[i];
    assert!(p != 0, "qsa table {i} ({name}) was never uploaded");
    put(blob, sid, off, p);
}

/// Fill the QSA-family windows (`S_QSA_Q`, `S_QSA_KV`, `S_QSA_PREP`, and the
/// six slots of `S_OUT_PROJ` that both arms read) of the 6144-word host args
/// blob.
///
/// Pure: no CUDA, no stream, no allocation, no `unsafe`, and no read of any
/// device memory. `blob` is the engine-side copy that `FusedArgs::upload`
/// memcpy's to the device blob. Only the [`OWNED`] windows are written; every
/// word of each of them is written (operand or 0), so the result is a
/// deterministic function of `ops` alone — calling it twice, or on a dirty
/// blob, gives the same bytes (idempotent), which is what lets the lead call it
/// from either builder without an ordering hazard.
///
/// Preconditions ([`qsa_fused_operand_error`], asserted here):
///   * the K8V4 profile (`model.kv8 && AKS_QSA_KV=1`) — the only profile with
///     ported prep/attention bodies;
///   * [`QSA_TABLE_COUNT`] table bases installed, from one packed
///     [`qsa_table_image`] upload;
///   * the q_idx-ordered banks at their keying lengths (12 / 36) and
///     `kv_pos != 0`.
pub(crate) fn fill_fused_args_qsa(blob: &mut [u64; BLOB_WORDS], ops: &QsaFusedOperands) {
    if let Some(reason) = ops.check() {
        panic!("{reason}");
    }

    // ---- S_QSA_Q = 10, window 640..703 -----------------------------------
    // The kernel reads exactly 642/643 (`A_X`, `A_OUT`): its weights come from
    // cx.wt[l*84 + 41/42] and M = 12288 / K = 2560 are baked in `M_ROWS`/`K_DIM`,
    // so 640/641 (former W/S tables) and 644/645 (former A_M/A_K) stay 0 by
    // design — filling them would let a stale pointer look authoritative.
    put(blob, S_QSA_Q, 0, 0); // retired A_W
    put(blob, S_QSA_Q, 1, 0); // retired A_S
    put(blob, S_QSA_Q, QQ_X, ops.d_cur); // 642
    put(blob, S_QSA_Q, QQ_OUT, ops.d_qfull); // 643
    put(blob, S_QSA_Q, 4, 0); // retired A_M (baked 12288)
    put(blob, S_QSA_Q, 5, 0); // retired A_K (baked 2560)
    put(blob, S_QSA_Q, QQ_PART, ops.d_partials); // 646
    put(blob, S_QSA_Q, QQ_CTR, ops.d_qsa_ctr); // 647
    zero_tail(blob, S_QSA_Q, QQ_LAST);

    // ---- S_QSA_KV = 11, window 704..767 ----------------------------------
    // 704..707 are layer-keyed (`*kw_p.add(l)`), so the tables hold the q_idx
    // banks re-keyed by l; the 36 GDN rows are never read.
    put_table(blob, ops, T_KV_K); // 704
    put_table(blob, ops, T_KV_K_S); // 705
    put_table(blob, ops, T_KV_V); // 706
    put_table(blob, ops, T_KV_V_S); // 707
    put(blob, S_QSA_KV, KV_X, ops.d_cur); // 708
    put(blob, S_QSA_KV, KV_KO, ops.d_kv); // 709
    put(blob, S_QSA_KV, KV_VO, ops.d_vv); // 710
    put(blob, S_QSA_KV, KV_N, QSA_KV_M); // 711: m
    put(blob, S_QSA_KV, KV_K, QSA_KV_K); // 712: k
    put(blob, S_QSA_KV, KV_KSK, QSA_KV_KSPLIT); // 713: ks, the 20 serial slices
    put(blob, S_QSA_KV, KV_PART, ops.d_partials + QSA_KV_PART_BYTE_OFF); // 714
    put(blob, S_QSA_KV, KV_CTR, ops.d_qsa_ctr + QSA_KV_CTR_BYTE_OFF); // 715
    zero_tail(blob, S_QSA_KV, KV_LAST);

    // ---- S_QSA_PREP = 12, window 768..831 --------------------------------
    // 768/769 and 776..779 are q_idx-keyed device tables (the kernel computes
    // `q_idx = (l+1)/4 - 1` itself); 770..775 and 780/781 are the single decode
    // row and are layer-invariant. 775 carries the host slice offset already
    // applied (`d_tokpos.slice(1..2)`), which is why it is a word address here.
    put_table(blob, ops, T_Q_NORM); // 768
    put_table(blob, ops, T_K_NORM); // 769
    put(blob, S_QSA_PREP, PR_KV, ops.d_kv); // 770
    put(blob, S_QSA_PREP, PR_KST, ops.d_kstage); // 771: slice(0..512) == base
    put(blob, S_QSA_PREP, PR_VV, ops.d_vv); // 772
    put(blob, S_QSA_PREP, PR_QF, ops.d_qfull); // 773
    put(blob, S_QSA_PREP, PR_QOUT, ops.d_qnormed); // 774
    put(blob, S_QSA_PREP, PR_DPOS, ops.dpos_word()); // 775: d_tokpos[1]
    put_table(blob, ops, T_KCODE); // 776
    put_table(blob, ops, T_KSCALE); // 777
    put_table(blob, ops, T_VCODE); // 778
    put_table(blob, ops, T_VSCALE); // 779
    put(blob, S_QSA_PREP, PR_NKV, 2); // 780: the host's 2i32
    put(blob, S_QSA_PREP, PR_NH, 24); // 781: the host's 24i32
    put(blob, S_QSA_PREP, PR_CSLOT, ops.cslot); // 782
    put(blob, S_QSA_PREP, PR_PAGETBL, ops.pagetbl); // 783
    put(blob, S_QSA_PREP, PR_MAX_PAGES, ops.max_pages); // 784
    put(blob, S_QSA_PREP, PR_AGENTS, ops.agents); // 785
    zero_tail(blob, S_QSA_PREP, PR_LAST);

    // ---- S_OUT_PROJ = 15, window 960..1023 (ARM A' rows) -----------------
    // Both arms read these same six slots; 960..962 are layer-keyed tables read
    // for EVERY layer, so their GDN rows come from row 45's banks (passed
    // through `QsaFusedOperands`, or 0 until the lead wires them) and the QSA
    // rows from `cm.qsa_o[q_idx]`. The slot VALUES are identical to what
    // `fused_args_attn.rs` writes today, so whichever builder ends up owning the
    // window after the merge produces the same blob.
    put_table(blob, ops, T_OP_W); // 960
    put_table(blob, ops, T_OP_S); // 961
    put_table(blob, ops, T_OP_X); // 962
    put(blob, S_OUT_PROJ, OP_O, ops.d_attn_out); // 963
    put(blob, S_OUT_PROJ, OP_N, OUT_PROJ_N); // 964
    put(blob, S_OUT_PROJ, OP_K, OUT_PROJ_K); // 965
    zero_tail(blob, S_OUT_PROJ, OP_LAST);
}

// ══ PF11-QSA-PROJ — THE w-ROW PREFILL WINDOWS (P_QSA_Q, P_QSA_KV) ════════════
// BRIEF-P1 §2.4 hands the chunk lane the SID band [37, 64): 48 = P_QSA_Q,
// 49 = P_QSA_KV. Both live INSIDE the frozen 6,144-word blob (49*64+3 = 3,139
// < 6,144) and below D_BASE = 64, so no drafter window can alias them; `D_BASE`,
// `D_MAX` and `BLOB_WORDS` do not move, and `S_QSA_Q`/`S_QSA_KV` above keep their
// m=1 decode operands byte-for-byte. This split — a second window per stage
// rather than extra words in window 10/11 — is what stops a decode round and a
// prefill chunk round from aliasing each other's activation slab.
//
// THE OPERANDS ARE ALL POINTERS INTO BUFFERS THAT ALREADY EXIST, so this row
// allocates 0 new device bytes (BRIEF §5 rule 5):
//   * weights/scales: the SAME `wt` row `build_mega` publishes at
//     native_engine.rs:15951-15956 — 41/42 qsa_q(+_s), 43/44 qsa_k(+_s),
//     45/46 qsa_v(+_s). No new producer, and no read of the 704..707 tables the
//     m=1 twin needs.
//   * activations: `Batch::cur`  (t_max * HIDDEN    f32, native_engine.rs:4302)
//   * outputs:     `Batch::qfull` (t_max * 12288 f32,                :4305)
//                  `Batch::kv`    (t_max * 512   f32,                :4306)
//                  `Batch::vv`    (t_max * 512   f32,                :4307)
//     all at `t_max = PREFILL_CHUNK_MAX = 128` (:4299, :315), so a w = 16 slice
//     is 1/8 of what is already resident.
//
// WORD CLAIMS (the kernels' `PQ_*`/`PK_*` consts are the source; the fill writes
// EVERY word of both windows, so it stays idempotent like `fill_fused_args_qsa`):
//   3072 PQ_X     cur base      3136 PK_X    cur base
//   3073 PQ_OUT   qfull base    3137 PK_KO   kv base
//   3074 PQ_NROWS chunk rows    3138 PK_VO   vv base
//   3075..3135 0   unused        3139 PK_NROWS chunk rows
//                                 3140..3199 0 unused
pub(crate) const P_QSA_Q: u32 = 48;
pub(crate) const P_QSA_KV: u32 = 49;
/// BRIEF §2.3's frozen padded width, mirrored for the pins below (the device
/// authority is `fused::PRE_W`, which PF01 publishes; the twins assert 16 too).
pub(crate) const PRE_W: usize = 16;
/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.1).
pub(crate) const PRE_W_MAX: usize = 2048;
/// `PREFILL_CHUNK_MAX` (native_engine.rs:315) — the depth the tiles above are
/// already allocated at. `PRE_W <= PREFILL_CHUNK_MAX` is the whole 0-byte proof.
pub(crate) const PREFILL_CHUNK_MAX: usize = 128;
/// Trunk K, and the two projection output widths (BRIEF-P1 §2.4's operands).
pub(crate) const PRE_HIDDEN: usize = 2560;
pub(crate) const PRE_Q_ROWS: usize = 12288;
pub(crate) const PRE_KV_ROWS: usize = 512;
const PQ_X: usize = 0;
const PQ_OUT: usize = 1;
const PQ_NROWS: usize = 2;
const PQ_PART: usize = 3; // 3075
const PQ_CTR: usize = 4;  // 3076
const PQ_X_E4M3: usize = 5; // 3077 Wide-W b.cur_e4m3
const PQ_X_SC: usize = 6;   // 3078 Wide-W b.cur_sc
const PQ_LAST: usize = 6;
const PK_X: usize = 0;
const PK_KO: usize = 1;
const PK_VO: usize = 2;
const PK_NROWS: usize = 3;
const PK_PART: usize = 4; // 3140
const PK_CTR: usize = 5;  // 3141
const PK_X_E4M3: usize = 6;       // 3142 Wide-W b.cur_e4m3
const PK_X_SC: usize = 7;         // 3143 Wide-W b.cur_sc
const PK_IDX_QK_W_TAB: usize = 8; // 3144 Wide-W u64[12] qsa_index_qk
const PK_IDX_QK_S_TAB: usize = 9; // 3145 Wide-W u64[12] qsa_index_qk_s
const PK_IDX_Q_RAW: usize = 10;   // 3146 Wide-W b.idx_q_raw
const PK_IDX_K_RAW: usize = 11;   // 3147 Wide-W b.idx_k_raw
const PK_LAST: usize = 11;

// B10/B7/B8 pins, from this side: the ids must be the §2.4 band, the absolute
// words must be where the kernels' `PRE_BASE + off` arithmetic puts them, and
// the intervals the twins promise to fill must be the sizes their tile-exactness
// asserts (fused_st_qsa_q.rs G1-P, fused_st_qsa_kv.rs G1-K) count.
const _: () = assert!(P_QSA_Q as usize * ARG_STRIDE == 3072
    && P_QSA_KV as usize * ARG_STRIDE == 3136);
const _: () = assert!(P_QSA_Q >= 37 && P_QSA_Q < P_QSA_KV && P_QSA_KV < D_BASE);
const _: () = assert!(P_QSA_KV as usize * ARG_STRIDE + PK_NROWS < BLOB_WORDS);
const _: () = assert!(PRE_W <= PREFILL_CHUNK_MAX && PRE_HIDDEN == 2560);
const _: () = assert!(PRE_Q_ROWS * PRE_W == 196_608 && PRE_KV_ROWS * PRE_W == 8192);
const _: () = assert!((PRE_HIDDEN * 4).is_multiple_of(16),
    "the widened A_X row stride must stay a whole number of 16 B requests");

// ══ W12-D-qsa — THE THIRD WINDOW OF THE BAND: `P_QSA_PREP` = 50 ══════════════
// The PF11 comment block above claims 48 and 49; WAVE12 row D-qsa adds 50, and
// this block is the authority for the whole band now (25 words, and nothing
// else). Device authority for every line below is
// `rustgpu/src/kernels/fused_st_qsa_prep.rs`'s `run_pre` — const `PBASE =
// P_QSA_PREP * ARG_STRIDE` (:686), the fifteen operand reads at :756-772 and the
// refusal-stamp read inside `pre_refuse` at :726. Absolute words 3200..3217 of
// the 6144-word blob: inside F1's prefill band [2368, 4096), below `D_BASE`.
//
//   3200 PP_KV      b.kv      f32[PRE_W][512]    read      (= ops.kv_out)
//   3201 PP_VV      b.vv      f32[PRE_W][512]    read      (= ops.vv_out)
//   3202 PP_KST     b.kstage  f32[PRE_W][512]    WRITTEN by prep
//   3203 PP_QF      b.qfull   f32[PRE_W][12288]  read      (= ops.q_out)
//   3204 PP_QOUT    b.qsa     f32[PRE_W][6144]   WRITTEN by prep (24 x 256)
//   3205 PP_KNTAB   u64[QSA_LAYERS] d_k_norm[q_idx] table base
//   3206 PP_QNTAB   u64[QSA_LAYERS] d_q_norm[q_idx] table base
//   3207 PP_KCODE   d_kcode  pool base, UNWINDOWED  (512 B / position)
//   3208 PP_KSCALE  d_kscale pool base, UNWINDOWED  (4 B / position)
//   3209 PP_VCODE   d_vcode  pool base, UNWINDOWED  (256 B / position)
//   3210 PP_VSCALE  d_vscale pool base, UNWINDOWED  (32 B / position)
//   3211 PP_POSBANK d_pos_bank i32[PRE_W][2] — THIS chunk's row base
//   3212 PP_SICBASE si * cslot              (positions, this session)
//   3213 PP_KVPOS   cslot * agents          (positions per layer window)
//   3214 PP_G       the chunk's REAL rows   (<= PRE_W, tail masked)
//   3215 PP_NKV     2                       (b.kv is 2 x 256)
//   3216 PP_NH      24                      (b.qfull is 24 x 512)
//   3217 PP_REFUSE  &done[PART_OFF_REFUSE + 50] — this stage's refusal word
//
// WORDS 7-10 ARE THE UNWINDOWED POOL BASES, NOT PER-`q_idx` WINDOWS. `Ctx::ap`
// (`fused.rs`:872) is a bare `a64 as *mut T` — the SLOT is the window offset,
// the VALUE is the whole-pool device base, and the kernel walks it itself:
// `cbase = q_idx * kv_pos + si_cbase` then `kc0.add(cbase * 512)`
// (fused_st_qsa_prep.rs:824-828). The decode twin of this file therefore
// pre-bases its table entries (`PR_KC` slot 776 = `d_kcode + q_idx*kv_pos*512`),
// and doing that here instead would double-count the window: the prefill leg
// must hand over the pool untouched. Same for words 5/6 — ONE table base each,
// indexed by the kernel (`*kn_tab.add(q_idx)`, :817), not 12 slot writes.
//
// WORD 17 IS READ OUT OF THE BLOB, unlike every other prefill stage. Those
// compute their stamp address from `cx.done` (`refuse_stamp_pre` in
// fused_st_gdn_l2.rs:255, fused_st_ple_key.rs:315, …); this stage dereferences
// a pointer the host supplied (`let r = cx.a64(P_REFUSE) as *mut u64`, :726), so
// the fill must PRODUCE it — the `stage_sync` refusal slot of port 50 — and a
// null there is a stage that refuses silently.
pub(crate) const P_QSA_PREP: u32 = 50;
const PP_KV: usize = 0;
const PP_VV: usize = 1;
const PP_KST: usize = 2;
const PP_QF: usize = 3;
const PP_QOUT: usize = 4;
const PP_KNTAB: usize = 5;
const PP_QNTAB: usize = 6;
const PP_KCODE: usize = 7;
const PP_KSCALE: usize = 8;
const PP_VCODE: usize = 9;
const PP_VSCALE: usize = 10;
const PP_POSBANK: usize = 11;
const PP_SICBASE: usize = 12;
const PP_KVPOS: usize = 13;
const PP_G: usize = 14;
const PP_NKV: usize = 15;
const PP_NH: usize = 16;
const PP_REFUSE: usize = 17;
const PP_SI: usize = 18;
const PP_CSLOT: usize = 19;
const PP_PAGETBL: usize = 20;
const PP_MAX_PAGES: usize = 21;
const PP_AGENTS: usize = 22;
const PP_LAST: usize = PP_AGENTS;
// Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2) P_QSA_PREP Lightning Indexer slots (3223..=3230):
const PP_IDX_Q_RAW: usize = 23;
const PP_IDX_K_RAW: usize = 24;
const PP_IDX_QN_TAB: usize = 25;
const PP_IDX_KN_TAB: usize = 26;
const PP_IDX_Q_FP8: usize = 27;
const PP_IDX_KCACHE: usize = 28;
const PP_IDX_TAIL: usize = 29;
const PP_IDX_KSCALE: usize = 30;
const PP_WIDE_LAST: usize = PP_IDX_KSCALE;
/// The three windows of the band, in blob order. `PRE_OWNED` above stays the
/// PF11 pair (its lease census is keyed to it); this is the fill's own list.
const PRE_BAND_SIDS: [u32; 3] = [P_QSA_Q, P_QSA_KV, P_QSA_PREP];
/// The frozen K8V4 head shape the stage's guard 1 tests (`nk != 2 || nh != 24`
/// is a refusal there, :791), stated once here so no caller can invent a third.
pub(crate) const PRE_N_KV: u64 = 2;
/// See [`PRE_N_KV`].
pub(crate) const PRE_N_HEADS: u64 = 24;
/// THE READ-LIST AS A CENSUS: `(window, words the device dereferences)` —
/// 48 x5 (`fused_st_qsa_q.rs`), 49 x6 (`fused_st_qsa_kv.rs`),
/// 50 x23 (`fused_st_qsa_prep.rs`) = 34 words. Test
/// `prefill_read_list_and_write_list_are_the_same_25_words` grades it against
/// what the fill actually leaves non-zero, word for word.
pub(crate) const PRE_READ_LIST: [(u32, usize); 3] =
    [(P_QSA_Q, 5), (P_QSA_KV, 6), (P_QSA_PREP, 23)];

const _: () = assert!(P_QSA_PREP as usize * ARG_STRIDE == 3200 && PP_LAST == 22);
const _: () = assert!(P_QSA_PREP > P_QSA_KV && (P_QSA_PREP as usize) < D_BASE as usize);
const _: () = assert!(P_QSA_PREP as usize * ARG_STRIDE + PP_LAST < BLOB_WORDS);
const _: () = assert!(
    (P_QSA_PREP as usize) < 96,
    "word 17 points into the refusal-port region, which is PART_PORT_SLOTS = 96 wide"
);
const _: () = assert!(
    PRE_READ_LIST[0].1 + PRE_READ_LIST[1].1 + PRE_READ_LIST[2].1 == 34,
    "the QSA prefill band is 34 device reads (5 + 6 + 23)"
);

/// Refusal reasons of the scalar words (the pointer words name themselves, via
/// [`QsaPrefillOperands::pointer_operands`]).
const PRE_REF_ROWS_ZERO: &str = "fused_args_qsa: prefill g/n_rows is 0 — every store of \
                                 the qfull/kv/vv/kstage interval would be masked and all \
                                 three stages would report green while writing nothing";
/// See [`PRE_REF_ROWS_ZERO`].
const PRE_REF_ROWS_WIDE: &str = "fused_args_qsa: prefill g/n_rows exceeds PRE_W_MAX = 2048";
/// See [`PRE_REF_ROWS_ZERO`].
const PRE_REF_SHAPE: &str = "fused_args_qsa: n_kv/n_heads are not the frozen K8V4 2/24 — \
                             b.kv is 2 x 256 and b.qfull is 24 x 512, so any other pair \
                             means the operand table came from another model";
/// See [`PRE_REF_ROWS_ZERO`].
const PRE_REF_KVPOS: &str = "fused_args_qsa: kv_pos (cslot * agents, the positions per \
                             layer window) is 0 — the pool walk cbase = q_idx*kv_pos + \
                             si_cbase would collapse all 12 windows onto the same bytes";
/// See [`PRE_REF_ROWS_ZERO`].
const PRE_REF_WINDOW: &str = "fused_args_qsa: si_cbase (si * cslot) is not inside this \
                              session's window — the prep stage's own guard 1 refuses the \
                              same predicate, so a write here would be a pool overrun";
/// C2b, decided from the DEVICE (`fused_st_qsa_prep.rs`'s `run_pre`): word 3203 is
/// the RAW `Batch::qfull` base and word 3204 is the ROTATED `Batch::qsa` tile, and
/// they must never be the same bank. The arm applies RMS + (qn+1) + RoPE itself
/// (`q_prep_rot_d(qf.add(t * PRE_Q_ROW), qn, qo.add(t * PRE_QSA_ROW), posb.add(2 *
/// t), ..)`, fused_st_qsa_prep.rs:939-949), so a pre-rotated input would rotate
/// twice, and because the read steps 24 x 512 = 12288 f32 per row (`PRE_Q_ROW`,
/// :734) while the write steps 24 x 256 = 6144 (`PRE_QSA_ROW`, :735) under a job
/// map that hands different rows to different CTAs at once (`let t = v / nh`, :936;
/// `v += FUSED_CTAS`, :951) with no barrier inside the loop, an aliased pair lets
/// one CTA's rotated row overwrite another CTA's still-unread raw row: a cross-row
/// race that serves last chunk's bytes as fresh, i.e. the C4 class.
const PRE_REF_ALIAS: &str = "fused_args_qsa: prefill b.qsa (`Batch::qsa`, word 3204) \
                             is aliased onto b.qfull (`Batch::qfull`, words 3073/3203) \
                             — prep applies RMS + RoPE itself \
                             (fused_st_qsa_prep.rs:939-949), so the raw rows are its \
                             input and the rotated tile its output; one bank for both \
                             is a cross-row write/read race, not a rounding difference";

/// The chunk lane's QSA operands: one field per word the three prefill stages
/// read, every one of them either an existing buffer base, a derived position
/// count, or the real row count of THIS chunk.
///
/// Deliberately a separate struct from [`QsaFusedOperands`]: that one is built by
/// an exhaustive struct literal in `fused_args_attn.rs::qsa_ops` (a file this row
/// does not own), so growing it would break another row's build, and its decode
/// fields (`d_cur`, the q_idx-keyed pre-based byte tables) have no meaning for a
/// 16-row chunk — the prefill twin hands over the UNWINDOWED pool instead.
#[derive(Clone, Copy, Default)]
pub(crate) struct QsaPrefillOperands {
    /// `Batch::cur` base: f32[PRE_W][PRE_HIDDEN], the chunk's activation slab.
    /// Word 3072 and word 3136 (both projection twins read the same slab).
    pub x: u64,
    /// `Batch::qfull` base: f32[PRE_W][PRE_Q_ROWS] — P_QSA_Q's A_OUT, and word
    /// 3203 (`b.qfull`, prep's read side of the same slab).
    pub q_out: u64,
    /// `Batch::kv` base: f32[PRE_W][PRE_KV_ROWS] — P_QSA_KV's k out, word 3137,
    /// and prep's word 3200.
    pub kv_out: u64,
    /// `Batch::vv` base: f32[PRE_W][PRE_KV_ROWS] — P_QSA_KV's v out, word 3138,
    /// and prep's word 3201.
    pub vv_out: u64,
    /// The chunk's REAL row count, 1..=PRE_W: words 3074, 3139 and 3214 (`g`).
    /// Rows past it are masked by the twins' store arm (WAVE12 F5), never
    /// skipped, so this word changes the bytes written and never the boundaries
    /// executed. Built live from `t1 - t0` by [`qsa_pre_operands`].
    pub n_rows: u64,
    /// `Batch::kstage` base: f32[PRE_W][PRE_KV_ROWS] — word 3202, written by
    /// `k_stage_d` and re-read by `kv_pack_d` inside the same stage.
    pub kstage: u64,
    /// `Batch::qsa` base: f32[PRE_W][6144] — word 3204, `q_prep_rot_d`'s out
    /// (24 heads x 256), the decode leg's `d_qnormed` at the padded width.
    pub qsa_out: u64,
    /// Device base of the `u64[QSA_LAYERS]` table of `d_k_norm[q_idx]` f32[256]
    /// bases — word 3205. ONE pointer: the kernel does `*kn_tab.add(q_idx)`.
    pub k_norm_tab: u64,
    /// `d_q_norm[q_idx]` table base — word 3206.
    pub q_norm_tab: u64,
    /// `d_kcode` pool base, UNWINDOWED (no `q_idx*kv_pos*512` rebase) — word
    /// 3207. See the block comment above; the device rebases at :825.
    pub d_kcode: u64,
    /// `d_kscale` pool base, UNWINDOWED — word 3208 (4 B/position).
    pub d_kscale: u64,
    /// `d_vcode` pool base, UNWINDOWED — word 3209 (256 B/position).
    pub d_vcode: u64,
    /// `d_vscale` pool base, UNWINDOWED — word 3210 (32 B/position).
    pub d_vscale: u64,
    /// THIS chunk's `d_pos_bank` row base, i32[PRE_W][2] (word 2t = row t's
    /// absolute position) — word 3211. Not the decode leg's `d_tokpos + 4`:
    /// the prep stage reads row t at `posb.add(2 * t)` for every live row.
    pub pos_bank: u64,
    /// `si * cslot` in positions — word 3212, derived by [`qsa_pre_operands`].
    pub si_cbase: u64,
    /// `cslot * agents` in positions — word 3213, derived by [`qsa_pre_operands`]
    /// (the same product `model.mega.kv_pos` carries on the decode leg).
    pub kv_pos: u64,
    /// `n_kv` — word 3215. From the builder as [`PRE_N_KV`]; a hand-built struct
    /// defaults to 0 and therefore refuses, which is the point.
    pub n_kv: u64,
    /// `n_heads` — word 3216. See [`n_kv`](Self::n_kv).
    pub n_heads: u64,
    /// Word 3217: the DEVICE address of this stage's refusal stamp, derived by
    /// [`qsa_pre_refuse_word`]. Produced on every armed fill, never skipped.
    pub refuse_word: u64,
    /// Active session slot index `si` (`0..agents`) — word 3218.
    pub si: u64,
    /// Per-session KV window (`backing_cslot`) — word 3219.
    pub cslot: u64,
    /// `d_kv_page_table` device pointer, or `0` for segmented mode — word 3220.
    pub pagetbl: u64,
    /// Stride in `u32` entries per session in `d_kv_page_table` — word 3221.
    pub max_pages: u64,
    /// Resident session slot count (`model.agents >= 1`) — word 3222.
    pub agents: u64,
    /// `model.d_partials` — shared Split-K scratch for 376-CTA QSA Q & KV prefill/verify.
    pub d_partials: u64,
    /// `model.d_qsa_ctr` — `[832 * 16]` u32 arrival counters for QSA Q & KV prefill/verify.
    pub d_qsa_ctr: u64,
    // ---- Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2, default 0 = legacy path) ---
    /// `b.cur_e4m3` (P_QSA_Q + 5, P_QSA_KV + 6).
    pub pq_x_e4m3: u64,
    /// `b.cur_sc` (P_QSA_Q + 6, P_QSA_KV + 7).
    pub pq_x_sc: u64,
    /// `u64[12]` `qsa_index_qk` weight table (P_QSA_KV + 8).
    pub idx_qk_w_tab: u64,
    /// `u64[12]` `qsa_index_qk_s` scale table (P_QSA_KV + 9).
    pub idx_qk_s_tab: u64,
    /// `b.idx_q_raw` (P_QSA_KV + 10, P_QSA_PREP + 23).
    pub idx_q_raw: u64,
    /// `b.idx_k_raw` (P_QSA_KV + 11, P_QSA_PREP + 24).
    pub idx_k_raw: u64,
    /// `u64[12]` `qsa_index_q_norm` table (P_QSA_PREP + 25).
    pub idx_qn_tab: u64,
    /// `u64[12]` `qsa_index_k_norm` table (P_QSA_PREP + 26).
    pub idx_kn_tab: u64,
    /// `b.idx_q_fp8` (P_QSA_PREP + 27).
    pub idx_q_fp8: u64,
    /// `d_idx_k_cache` (P_QSA_PREP + 28).
    pub idx_kcache: u64,
    /// `d_idx_tail_state` (P_QSA_PREP + 29).
    pub idx_tail: u64,
    /// `d_idx_k_scale` (P_QSA_PREP + 30; 0 = unit 0x7F).
    pub idx_kscale: u64,
}

/// The refusal stamp's address for port [`P_QSA_PREP`]: `done` plus
/// `PART_OFF_REFUSE + 50` U64 WORDS (fused_args.rs:445, the same region the
/// other prefill stages index as `done.add(PART_OFF_REFUSE + sid)`, and the one
/// H4's WE1A dump reads back). A null `done` yields a null word, which the
/// compose guard turns into a cleared band rather than a silently unstampable
/// refusal.
pub(crate) const fn qsa_pre_refuse_word(done: u64) -> u64 {
    if done == 0 {
        0
    } else {
        done + ((crate::fused_args::PART_OFF_REFUSE + P_QSA_PREP as usize) as u64) * 8
    }
}

impl QsaPrefillOperands {
    /// The fourteen pointer-shaped words of the band, in blob order, each with
    /// the word it feeds. `check` and `missing_operands` are derived from THIS
    /// list, and test (a) proves the list covers every pointer the fill writes,
    /// so the compose guard cannot drift from the device's read-list.
    pub(crate) fn pointer_operands(&self) -> [(&'static str, u64); 16] {
        [
            ("fused_args_qsa: prefill A_X (`Batch::cur`) is 0 — the projection twins \
              read it unguarded and `Ctx::ap` does no sanity checking (words 3072/3136)",
             self.x),
            ("fused_args_qsa: prefill b.qfull (`Batch::qfull`) is 0 — both the q twin \
              and the prep stage write/read PRE_W rows of it (words 3073/3203)", self.q_out),
            ("fused_args_qsa: prefill b.kv (`Batch::kv`) is 0 — the kv twin writes and \
              the prep stage reads PRE_W rows of it (words 3137/3200)", self.kv_out),
            ("fused_args_qsa: prefill b.vv (`Batch::vv`) is 0 — same slab, v half \
              (words 3138/3201)", self.vv_out),
            ("fused_args_qsa: prefill b.kstage (`Batch::kstage`) is 0 — prep's only \
              intermediate, and `pre_refuse` would have nowhere to write its NaN \
              (word 3202)", self.kstage),
            ("fused_args_qsa: prefill b.qsa (`Batch::qsa`) is 0 — prep's 24 x 256 out \
              (word 3204)", self.qsa_out),
            ("fused_args_qsa: the d_k_norm[q_idx] table base is 0 — `*kn_tab.add(q_idx)` \
              is an unchecked device read (word 3205)", self.k_norm_tab),
            ("fused_args_qsa: the d_q_norm[q_idx] table base is 0 — word 3206",
             self.q_norm_tab),
            ("fused_args_qsa: the UNWINDOWED d_kcode pool base is 0 — word 3207",
             self.d_kcode),
            ("fused_args_qsa: the UNWINDOWED d_kscale pool base is 0 — word 3208",
             self.d_kscale),
            ("fused_args_qsa: the UNWINDOWED d_vcode pool base is 0 — word 3209",
             self.d_vcode),
            ("fused_args_qsa: the UNWINDOWED d_vscale pool base is 0 — word 3210",
             self.d_vscale),
            ("fused_args_qsa: `d_pos_bank`'s chunk row base is 0 — guard 2 dereferences \
              `posb.add(2 * t)` for every live row (word 3211)", self.pos_bank),
            ("fused_args_qsa: this stage's refusal stamp is 0 — the `done` base was never \
              handed over, so a refusal could not be recorded (word 3217)", self.refuse_word),
            ("fused_args_qsa: prefill d_partials is 0 (words 3075/3140)", self.d_partials),
            ("fused_args_qsa: prefill d_qsa_ctr is 0 (words 3076/3141)", self.d_qsa_ctr),
                    ]
    }

    /// The compose guard as a one-line reason (`None` == armed). A zero pointer
    /// is a refusal HERE, never a zero written into a blob the kernel trusts:
    /// the twins read their words unguarded, so a 0 base is a device read of
    /// address `row * 4` (the tier-2 fault class noted at fused_args.rs:1112).
    pub(crate) fn check(&self) -> Option<&'static str> {
        for (name, v) in self.pointer_operands() {
            if v == 0 {
                return Some(name);
            }
        }
        if self.n_rows == 0 {
            return Some(PRE_REF_ROWS_ZERO);
        }
        if self.n_rows > PRE_W_MAX as u64 {
            return Some(PRE_REF_ROWS_WIDE);
        }
        if self.n_kv != PRE_N_KV || self.n_heads != PRE_N_HEADS {
            return Some(PRE_REF_SHAPE);
        }
        if self.kv_pos == 0 || self.cslot == 0 || self.agents == 0 || self.si >= self.agents {
            return Some(PRE_REF_KVPOS);
        }
        // NOTE: In paged mode, `pool_pos` (`kv_pos`) can be smaller than `si * cslot`
        // (e.g. `1_480_704 < 2 * 1_000_448`), so `si_cbase < kv_pos` applies ONLY
        // when `pagetbl == 0` (segmented mode)!
        if self.pagetbl == 0 && self.si_cbase >= self.kv_pos {
            return Some(PRE_REF_WINDOW);
        }
        if self.pagetbl != 0
            && (self.max_pages == 0 || self.cslot > self.max_pages * 512 || !self.kv_pos.is_multiple_of(512))
        {
            return Some(PRE_REF_WINDOW);
        }
        // The two q banks must be different device objects: see PRE_REF_ALIAS for
        // the device proof. A zero `qsa_out` is already refused by
        // `pointer_operands`; this arm refuses the ALIAS, which is the shape that
        // would otherwise install two live, non-null, plausible pointers.
        if self.q_out != 0 && self.q_out == self.qsa_out {
            return Some(PRE_REF_ALIAS);
        }
        None
    }

    /// `true` when every word of the band has a real operand behind it.
    pub(crate) fn stage_armed(&self) -> bool {
        self.check().is_none()
    }
}

/// WAVE12 §1 item 2 — the plain-valued builder F4 asks for: fourteen device
/// pointers and five plain `usize`s in, a [`QsaPrefillOperands`] out. No
/// `&NativeModel`, no stream, no GPU call, so the per-chunk installer (row H)
/// can call it from `prefill_chunk_device` with values it already holds.
///
/// It re-derives the three facts that are true only for THIS chunk:
/// `g = t1 - t0` (the half-open token range, F5's real row count), `si_cbase =
/// si * cslot` and `kv_pos = cslot * agents`. All three saturate: an overflowing
/// product must land on the OUTSIDE of the device's own `si_cbase < kv_pos`
/// window law and refuse, never wrap into a legal-looking pair of words.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_pre_operands(
    x: u64,
    q_out: u64,
    kv_out: u64,
    vv_out: u64,
    kstage: u64,
    qsa_out: u64,
    q_norm_tab: u64,
    k_norm_tab: u64,
    d_kcode: u64,
    d_kscale: u64,
    d_vcode: u64,
    d_vscale: u64,
    pos_bank: u64,
    done: u64,
    si: usize,
    cslot: usize,
    agents: usize,
    kv_pos: usize,
    pagetbl: u64,
    max_pages: usize,
    t0: usize,
    t1: usize,
    d_partials: u64,
    d_qsa_ctr: u64,
) -> QsaPrefillOperands {
    QsaPrefillOperands {
        x,
        q_out,
        kv_out,
        vv_out,
        kstage,
        qsa_out,
        q_norm_tab,
        k_norm_tab,
        d_kcode,
        d_kscale,
        d_vcode,
        d_vscale,
        pos_bank,
        n_rows: t1.saturating_sub(t0) as u64,
        si_cbase: (si.saturating_mul(cslot)) as u64,
        kv_pos: kv_pos as u64,
        n_kv: PRE_N_KV,
        n_heads: PRE_N_HEADS,
        refuse_word: qsa_pre_refuse_word(done),
        si: si as u64,
        cslot: cslot as u64,
        pagetbl,
        max_pages: max_pages as u64,
        agents: agents as u64,
        d_partials,
        d_qsa_ctr,
        pq_x_e4m3: 0,
        pq_x_sc: 0,
        idx_qk_w_tab: 0,
        idx_qk_s_tab: 0,
        idx_q_raw: 0,
        idx_k_raw: 0,
        idx_qn_tab: 0,
        idx_kn_tab: 0,
        idx_q_fp8: 0,
        idx_kcache: 0,
        idx_tail: 0,
        idx_kscale: 0,
    }
}

/// Arm Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) MXFP8 Q/KV + Lightning Indexer slots
/// (`P_QSA_Q+5..=6`, `P_QSA_KV+6..=11`, `P_QSA_PREP+23..=30`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_pre_wide_operands(
    ops: QsaPrefillOperands,
    pq_x_e4m3: u64,
    pq_x_sc: u64,
    idx_qk_w_tab: u64,
    idx_qk_s_tab: u64,
    idx_q_raw: u64,
    idx_k_raw: u64,
    idx_qn_tab: u64,
    idx_kn_tab: u64,
    idx_q_fp8: u64,
    idx_kcache: u64,
    idx_tail: u64,
    idx_kscale: u64,
) -> QsaPrefillOperands {
    QsaPrefillOperands {
        pq_x_e4m3,
        pq_x_sc,
        idx_qk_w_tab,
        idx_qk_s_tab,
        idx_q_raw,
        idx_k_raw,
        idx_qn_tab,
        idx_kn_tab,
        idx_q_fp8,
        idx_kcache,
        idx_tail,
        idx_kscale,
        ..ops
    }
}

/// The 64-word window of a prefill-band SID as a mutable slice, so the fill can
/// clear the WHOLE band before it writes anything (a refused chunk then reaches
/// the device as zeros, the shape every stage's own guard is written for).
#[inline]
fn pre_window_mut(blob: &mut [u64; BLOB_WORDS], sid: u32) -> &mut [u64] {
    debug_assert!(
        PRE_BAND_SIDS.contains(&sid),
        "qsa prefill fill: stage {sid} is not a QSA prefill window ({PRE_BAND_SIDS:?})"
    );
    let lo = sid as usize * ARG_STRIDE;
    &mut blob[lo..lo + ARG_STRIDE]
}

/// Fill the three chunk-lane windows `P_QSA_Q` (3072..3135), `P_QSA_KV`
/// (3136..3199) and `P_QSA_PREP` (3200..3263) of the 6144-word blob: 25 words,
/// exactly the device's read-list and nothing more.
///
/// Pure, CUDA-free, allocation-free and idempotent in exactly the sense
/// [`fill_fused_args_qsa`] is: every word of all three windows is written, with
/// an operand or a 0, so a second call or a dirty blob gives the same bytes.
/// Called once per PREPARE for the geometry, plus once per chunk to restamp the
/// moving words — `g`/`n_rows` (3074 / 3139 / 3214), `si_cbase` (3212) and the
/// `d_pos_bank` row base (3211), since a chunk of 3 tokens still runs 16 rows.
///
/// REFUSAL, NOT PANIC (WAVE12 F6): when any operand is missing the band is
/// cleared to zeros and the fill returns — the stages' own guards (`pre_refuse`
/// at fused_st_qsa_prep.rs:722, the R7 traps of the twins) are the loud half,
/// and a host panic would take the whole launch down instead of the one stage.
/// The reason stays available from [`QsaPrefillOperands::check`] for the
/// installer to log. What IS a panic is a window id leaving `[37, 64)`: that is
/// a build bug, never a runtime state.
pub(crate) fn fill_fused_args_qsa_pre(blob: &mut [u64; BLOB_WORDS],
    ops: &QsaPrefillOperands) {
    for &sid in &PRE_BAND_SIDS {
        assert!(
            sid >= 37 && (sid as usize) * ARG_STRIDE + ARG_STRIDE <= BLOB_WORDS,
            "qsa prefill window {sid} is outside the [37, 64) chunk-lane band of the \
             {BLOB_WORDS}-word blob"
        );
        pre_window_mut(blob, sid).fill(0);
    }
    if !ops.stage_armed() {
        return; // all-zero band: the kernels' own guards fire, they do not skip
    }
    // ---- P_QSA_Q = 48, window 3072..3135 --------------------------
    put(blob, P_QSA_Q, PQ_X, ops.x);
    put(blob, P_QSA_Q, PQ_OUT, ops.q_out);
    put(blob, P_QSA_Q, PQ_NROWS, ops.n_rows);
    put(blob, P_QSA_Q, PQ_PART, ops.d_partials);
    put(blob, P_QSA_Q, PQ_CTR, ops.d_qsa_ctr);
    put(blob, P_QSA_Q, PQ_X_E4M3, ops.pq_x_e4m3);
    put(blob, P_QSA_Q, PQ_X_SC, ops.pq_x_sc);
    zero_tail(blob, P_QSA_Q, PQ_LAST);
    // ---- P_QSA_KV = 49, window 3136..3199 -------------------------
    // Both twins read the SAME activation slab, so PK_X repeats ops.x.
    put(blob, P_QSA_KV, PK_X, ops.x);
    put(blob, P_QSA_KV, PK_KO, ops.kv_out);
    put(blob, P_QSA_KV, PK_VO, ops.vv_out);
    put(blob, P_QSA_KV, PK_NROWS, ops.n_rows);
    put(blob, P_QSA_KV, PK_PART, ops.d_partials + QSA_KV_PART_BYTE_OFF);
    put(blob, P_QSA_KV, PK_CTR, ops.d_qsa_ctr + QSA_KV_CTR_BYTE_OFF);
    put(blob, P_QSA_KV, PK_X_E4M3, ops.pq_x_e4m3);
    put(blob, P_QSA_KV, PK_X_SC, ops.pq_x_sc);
    put(blob, P_QSA_KV, PK_IDX_QK_W_TAB, ops.idx_qk_w_tab);
    put(blob, P_QSA_KV, PK_IDX_QK_S_TAB, ops.idx_qk_s_tab);
    put(blob, P_QSA_KV, PK_IDX_Q_RAW, ops.idx_q_raw);
    put(blob, P_QSA_KV, PK_IDX_K_RAW, ops.idx_k_raw);
    zero_tail(blob, P_QSA_KV, PK_LAST);
    // ---- P_QSA_PREP = 50, window 3200..3263 ----------------------
    put(blob, P_QSA_PREP, PP_KV, ops.kv_out);
    put(blob, P_QSA_PREP, PP_VV, ops.vv_out);
    put(blob, P_QSA_PREP, PP_KST, ops.kstage);
    put(blob, P_QSA_PREP, PP_QF, ops.q_out);
    put(blob, P_QSA_PREP, PP_QOUT, ops.qsa_out);
    put(blob, P_QSA_PREP, PP_KNTAB, ops.k_norm_tab);
    put(blob, P_QSA_PREP, PP_QNTAB, ops.q_norm_tab);
    // 7..10: the pool bases AS THEY ARE — no q_idx rebase (the device adds
    // `q_idx * kv_pos + si_cbase` itself, fused_st_qsa_prep.rs:824).
    put(blob, P_QSA_PREP, PP_KCODE, ops.d_kcode);
    put(blob, P_QSA_PREP, PP_KSCALE, ops.d_kscale);
    put(blob, P_QSA_PREP, PP_VCODE, ops.d_vcode);
    put(blob, P_QSA_PREP, PP_VSCALE, ops.d_vscale);
    put(blob, P_QSA_PREP, PP_POSBANK, ops.pos_bank);
    put(blob, P_QSA_PREP, PP_SICBASE, ops.si_cbase);
    put(blob, P_QSA_PREP, PP_KVPOS, ops.kv_pos);
    put(blob, P_QSA_PREP, PP_G, ops.n_rows);
    put(blob, P_QSA_PREP, PP_NKV, ops.n_kv);
    put(blob, P_QSA_PREP, PP_NH, ops.n_heads);
    // Word 17 is produced, never skipped: the guard that fires because an
    // operand is null is only loud if this address is the real stamp slot.
    put(blob, P_QSA_PREP, PP_REFUSE, ops.refuse_word);
    put(blob, P_QSA_PREP, PP_SI, ops.si);
    put(blob, P_QSA_PREP, PP_CSLOT, ops.cslot);
    put(blob, P_QSA_PREP, PP_PAGETBL, ops.pagetbl);
    put(blob, P_QSA_PREP, PP_MAX_PAGES, ops.max_pages);
    put(blob, P_QSA_PREP, PP_AGENTS, ops.agents);
    put(blob, P_QSA_PREP, PP_IDX_Q_RAW, ops.idx_q_raw);
    put(blob, P_QSA_PREP, PP_IDX_K_RAW, ops.idx_k_raw);
    put(blob, P_QSA_PREP, PP_IDX_QN_TAB, ops.idx_qn_tab);
    put(blob, P_QSA_PREP, PP_IDX_KN_TAB, ops.idx_kn_tab);
    put(blob, P_QSA_PREP, PP_IDX_Q_FP8, ops.idx_q_fp8);
    put(blob, P_QSA_PREP, PP_IDX_KCACHE, ops.idx_kcache);
    put(blob, P_QSA_PREP, PP_IDX_TAIL, ops.idx_tail);
    put(blob, P_QSA_PREP, PP_IDX_KSCALE, ops.idx_kscale);
    zero_tail(blob, P_QSA_PREP, PP_WIDE_LAST);
    // NO scratch word: the k/v twins keep the m=1 leg's serialized split-K walk,
    // so `d_partials` is not a prefill operand and word 3140 stays 0 with the
    // rest of the tail (the ks=16 fold the census offers was declined — see
    // fused_st_qsa_kv.rs's header for the CTA arithmetic behind that).
}

// ---------------------------------------------------------------------------
// W12-D-qsa tests: (a) read-list == write-list, (b) a null operand yields
// ZEROS (never a partial install), (c) the fill is idempotent. Pure host code,
// no CUDA, no stream — `cargo test -p aks-engine --lib` on a machine with no GPU.
// ---------------------------------------------------------------------------
