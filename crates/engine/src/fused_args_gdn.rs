//! fused_args_gdn — the CUDA-free host fill for the GDN family of base stages.
//!
//! Contract (read first): `record/fuse/CONTRACT.md`, then
//! `rustgpu/src/kernels/fused.rs`. One `fused_decode` launch replays a decode
//! token and every stage reads its operands out of ONE device blob of u64
//! slots; stage `SID` owns the disjoint window `[SID*ARG_STRIDE,
//! SID*ARG_STRIDE + ARG_STRIDE)` with `ARG_STRIDE = 64`, and the frozen blob is
//! `D_MAX * ARG_STRIDE = 96 * 64 = 6144` u64 = 48 KB (CONTRACT "Stage ids and
//! the blob"). This file writes the windows of the five GDN stages and NOTHING
//! else, so the QSA/HC/MoE/PLE/tail fills can be built into the same blob
//! independently.
//!
//! # What "the GDN family" is
//!
//! `fused.rs`'s layer loop branches on `is_qsa = (l+1)%4 == 0` and runs, on the
//! other 36 of the 48 layers, exactly five stages (`fused.rs`, the `+4..+8`
//! block):
//!
//! | SID | stage id | kernel port | slots read |
//! |---|---|---|---|
//! | 5 | `S_QKV` | `fused_st_gdn_multi.rs` | 320..344 (25) |
//! | 6 | `S_GDN_CONV` | `fused_st_gdn_conv.rs` | none — window empty |
//! | 7 | `S_GDN_HIST` | `fused_st_gdn_hist.rs` | none — window empty |
//! | 8 | `S_GDN_L2` | `fused_st_gdn_l2.rs` | 512..514 (3) |
//! | 9 | `S_GDN_STEP` | `fused_st_gdn_step.rs` | 576..586 (11) |
//!
//! Every slot written below was cross-checked against that stage file's
//! `ARG PLAN` block and its `A_*` consts (the kernel file is authoritative;
//! `record/fuse/ARGS-SLOT-MAP.md` §S_QKV still calls the eight banks
//! `u64[48]` while the file says `u64[36]` — see the note under
//! `GdnFusedOperands::gdn_qkv`).
//!
//! # The `g` rule and why the fill is layer-invariant
//!
//! The GDN ordinal is `g = l - if l >= 3 { (l+1)/4 } else { 0 }`
//! (`native_engine.rs:8887`, restated in `fused_st_gdn_multi.rs:143`,
//! `fused_st_gdn_conv.rs:112`, `fused_st_gdn_hist.rs:80`,
//! `fused_st_gdn_step.rs:195`). For `l < 3` the integer `(l+1)/4` is 0, so the
//! guard is a no-op and both spellings give `g = l - (l+1)/4`, which maps the 36
//! non-QSA layers of 48 onto `g = 0..35` bijectively (asserted by
//! `test::gdn_ordinal_covers_the_36_layers`).
//!
//! That is exactly why ONE static fill serves all 48 layers: nothing here is
//! per-token, and everything per-layer travels either through a device `u64[36]`
//! pointer bank the kernel indexes with `g` (stage 5 slots 320..327, stage 9
//! slot 584), through the `wt`/`dt` descriptor tables the kernel reads itself
//! (stage 6, stage 7), or as a flat base the kernel offsets by `g` (slots
//! 333/334, slot 579). Stage 5/8/9 even re-check `(l+1)%4 == 0` and return, so
//! the fused program may call them unconditionally.
//!
//! # `GdnFusedOperands`: what the attn builder (slice 5) must supply
//!
//! Plain `u64` device addresses and nothing else — no `CudaStream`, no
//! `NativeEngine`, no `Vec`, no `Result`, no scalar the caller can get wrong:
//! the stage geometry (4120 CTAs, 48 heads, the M/K rows, 32x128 L2, the
//! q/k/v view offsets) is baked here because the ports bake the same numbers in
//! their `GRID`/`BLOCK` consts. The exact constructor inputs, all of them
//! already present in the installed `FusedAttnSources` snapshot:
//!
//! ```text
//! gdn_qkv_table   = src.table_dev[T_GDN_QKV]      d_qkv        = src.d_qkv
//! gdn_qkv_s_table = src.table_dev[T_GDN_QKV_S]    d_z          = src.d_z
//! gdn_z_table     = src.table_dev[T_GDN_Z]        d_alpha      = src.d_alpha
//! gdn_z_s_table   = src.table_dev[T_GDN_Z_S]      d_beta       = src.d_beta
//! gdn_alpha_table = src.table_dev[T_GDN_ALPHA]    d_cur        = src.d_cur
//! gdn_alpha_s_tab = src.table_dev[T_GDN_ALPHA_S]  d_a_log      = src.d_a_log
//! gdn_beta_table  = src.table_dev[T_GDN_BETA]     d_dt_bias    = src.d_dt_bias
//! gdn_beta_s_table= src.table_dev[T_GDN_BETA_S]   d_decay      = src.d_decay
//! d_gdn_gamma_tab = src.table_dev[T_GDN_GAMMA]    d_beta_s     = src.d_beta_s
//! d_gdn_tmp       = src.d_gdn_tmp                 d_gdn_ctr    = src.d_gdn_ctr
//! d_gdn_state     = src.d_gdn_state (sess[si],    d_gdn_out    = src.d_gdn_out
//!                     si = 0 on the decode path)  d_gdn_fused_ctr = src.d_gdn_fused_ctr
//! ```
//!
//! The nine `*_table` fields carry the DEVICE table base addresses — what the
//! slot actually holds — i.e. `src.table_dev[..]` after the orchestrator
//! uploaded the packed attn table image and called
//! `set_fused_attn_table_dev(id, base + offset*8)`; NOT the host `Vec<u64>`
//! banks, and NOT `fused_attn_table_words()` images.
//!
//! The lead wires it as `NativeEngine::build_fused_args_attn` delegating:
//! construct the struct from the installed snapshot, call
//! `fill_fused_args_gdn(blob.try_into()?, &ops)` (this fill takes
//! `&mut [u64; 6144]`, the builder receives a `&mut [u64]` slice — the mirror
//! is `D_MAX * ARG_STRIDE` words, so the conversion cannot fail once the blob
//! is resized per CONTRACT), then delete the five GDN blocks from
//! `fill_fused_args_attn`. The word-for-word results are identical by
//! construction: the slot indexes here are the same `QKV_*`/`L2_*`/`ST_*`
//! offsets `fused_args_attn.rs` uses, the baked constants are the same, and the
//! same 39 words come out non-zero (`test::zero_blob_matches_the_arg_plan`).
//!
//! # Purity
//!
//! No `unsafe`, no CUDA/cudarc type, no allocation in the fill itself, no
//! global state: `blob` is a fixed-size array, the operands are `Copy` fields,
//! and every write goes through `set`, which cannot leave the stage window it
//! owns. That is what lets `cargo test` (and plain `rustc --test`) run the whole
//! module on a machine with no GPU.

// ---------------------------------------------------------------------------
// Blob geometry (mirror of CONTRACT.md + rustgpu/src/kernels/fused.rs; the
// engine crate does not link the rustgpu workspace, so the constants are
// duplicated deliberately and asserted, never inferred).
// ---------------------------------------------------------------------------

/// U64 slots per stage (`ARG_STRIDE`, fused.rs:131, CONTRACT).
pub(crate) const ARG_STRIDE: usize = 64;
/// Highest stage window count the blob is sized for: drafter ids end at
/// `D_MAX = 96` (CONTRACT), so the blob never resizes when the drafter lands.
pub(crate) const D_MAX: usize = 96;
/// Frozen blob size in u64 words: `D_MAX * ARG_STRIDE` = 96 * 64 = 6144 = 48 KB.
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;

/// `S_QKV` = 5 — `gdn_multi_gemv` (the GDN QKV/z/alpha/beta GEMV + decay squash).
pub(crate) const S_QKV: usize = 5;
/// `S_GDN_CONV` = 6 — `gdn_conv_kernel`.
pub(crate) const S_GDN_CONV: usize = 6;
/// `S_GDN_HIST` = 7 — `gdn_hist_shift`.
pub(crate) const S_GDN_HIST: usize = 7;
/// `S_GDN_L2` = 8 — `l2norm_heads_kernel`.
pub(crate) const S_GDN_L2: usize = 8;
/// `S_GDN_STEP` = 9 — `gdn_step_fused`.
pub(crate) const S_GDN_STEP: usize = 9;

/// The stage ids whose windows this module owns, in fill order. 5..=9 are
/// contiguous, so the owned span of the blob is words 320..640 — but `set` and
/// the window clear work per SID, so a future non-contiguous GDN stage (e.g. a
/// split-K GDN twin) only has to join this list.
pub(crate) const GDN_WINDOW_SIDS: [usize; 5] =
    [S_QKV, S_GDN_CONV, S_GDN_HIST, S_GDN_L2, S_GDN_STEP];

/// Base model layer count (`native_engine.rs`'s `LAYERS`).
pub(crate) const LAYERS: usize = 48;
/// GDN layers: the 36 that are not QSA (`(l+1)%4 != 0`).
pub(crate) const GDN_LAYERS: usize = 36;
/// Words in every GDN-ordinal-keyed device table (stage 5 slots 320..327,
/// stage 9 slot 584): `g` never exceeds 35, so 36 rows is exact — the length
/// the kernel's ARG PLAN states and `GDN_TABLE_LEN` in fused_args_attn.rs uses.
pub(crate) const GDN_TABLE_U64: usize = GDN_LAYERS;

/// Bytes per f32 — the blob stores ADDRESSES, so slice views of an f32 buffer
/// are byte offsets here (`d_gdn_tmp.slice(2048..)` == base + 2048*4).
const F32_BYTES: u64 = 4;

// ---- baked stage geometry (must equal the ports' GRID/consts) -------------
/// Stage 5's `A_NCTAS` == its `GRID.0` (`fused_st_gdn_multi.rs:97`, host
/// `native_engine.rs:3621`). A value other than 4120 would silently decouple
/// the arrival-counter target from the virtual-CTA count.
const QKV_N_CTAS: u64 = (QKV_M0 + QKV_M1 + QKV_M2 + QKV_M3).div_ceil(4);
/// GDN head count (`A_NHEAD`, and the 48 heads `gdn_step`'s grid covers).
const GDN_N_HEADS: u64 = 48;
/// q rows / z rows / alpha rows / beta rows of stage 5's fused GEMV (`A_M0..3`).
const QKV_M0: u64 = 10240;
const QKV_M1: u64 = 6144;
const QKV_M2: u64 = 48;
const QKV_M3: u64 = 48;
/// GEMV reduction width, and the hidden size (`A_K`, stage 5 slot 344).
const QKV_K: u64 = 2560;
/// Stage 8's `A_HEADS` (16 q + 16 k) and `A_DIM`.
const L2_HEADS: u64 = 32;
const L2_DIM: u64 = 128;
/// `d_gdn_tmp` element offsets of stage 9's q/k/v views: `slice(0..2048)`,
/// `slice(2048..4096)`, `slice(4096..10240)` (`native_engine.rs:8905-8907`,
/// `fused_st_gdn_step.rs:26-28`), as element counts (the slots hold BYTE
/// addresses, so they are multiplied by `F32_BYTES` at fill time).
const ST_Q_ELEM: u64 = 0;
const ST_K_ELEM: u64 = 2048;
const ST_V_ELEM: u64 = 4096;
/// Elements of the v block `gdn_step` reads: `vh = v.add(h*128)` for the 48
/// heads (`fused_st_gdn_step.rs:131`), i.e. 48*128 = 6144.
const GDN_V_ELEMS: u64 = GDN_N_HEADS * L2_DIM;
/// Elements of the block stage 8 normalises in place: `heads * dim` = 32*128 =
/// 4096 = the q + k halves of `d_gdn_tmp` (`fused_st_gdn_l2.rs:68-70`, the
/// host's `slice(0..4096)` at `:8900`).
const L2_VIEW_ELEMS: u64 = L2_HEADS * L2_DIM;
/// `d_gdn_tmp` width in f32 elements — the conv output, the host's `ch10240`
/// (`native_engine.rs:8893`), also stage 5's `A_M0` q block width.
const GDN_TMP_ELEMS: u64 = QKV_M0;

const _: () = assert!(BLOB_U64 == 6144 && ARG_STRIDE == 64 && D_MAX == 96);
const _: () = assert!(QKV_N_CTAS == 4120);
const _: () = assert!(GDN_TABLE_U64 == 36 && GDN_LAYERS == 36 && LAYERS == 48);
/// The five GDN windows are disjoint and inside the frozen blob.
const _: () = assert!(S_GDN_STEP * ARG_STRIDE + ARG_STRIDE <= BLOB_U64);
/// The views stay inside `d_gdn_tmp`: the v block ends exactly at the buffer
/// end (4096 + 6144 = 10240) and the L2 block is q + k (2048 + 2048 = 4096), so
/// no filled slot can point the kernel past the conv output.
const _: () =
    assert!(ST_V_ELEM + GDN_V_ELEMS == GDN_TMP_ELEMS && ST_K_ELEM + L2_VIEW_ELEMS / 2 == ST_V_ELEM);

// ---------------------------------------------------------------------------
// Per-stage slot indexes (offset inside the stage's 64-slot window), named as
// in fused_args_attn.rs so delegating the blocks is a mechanical move, and
// cross-checked against each kernel file's A_* consts.
// ---------------------------------------------------------------------------

// S_QKV (base 320) — fused_st_gdn_multi.rs:115-140 (BASE, A_W0..A_K) + its ARG
// PLAN. Re-anchored on this tree at WAVE13: the block moved, the 25 words did
// not, and every offset below still equals its `A_* = BASE + n`.
const QKV_W0: usize = 0; // 320 device u64[36] by g: cm.gdn_qkv[g]      (u8 NVFP4)
const QKV_W0_S: usize = 1; // 321 cm.gdn_qkv_s[g]                       (u8 scales)
const QKV_W1: usize = 2; // 322 cm.gdn_z[g]
const QKV_W1_S: usize = 3; // 323 cm.gdn_z_s[g]
const QKV_W2: usize = 4; // 324 cm.gdn_alpha[g]
const QKV_W2_S: usize = 5; // 325 cm.gdn_alpha_s[g]
const QKV_W3: usize = 6; // 326 cm.gdn_beta[g]
const QKV_W3_S: usize = 7; // 327 cm.gdn_beta_s[g]
const QKV_O0: usize = 8; // 328 d_qkv    f32[10240] qkv out
const QKV_O1: usize = 9; // 329 d_z      f32[6144]  gate out
const QKV_O2: usize = 10; // 330 d_alpha  f32[48]
const QKV_O3: usize = 11; // 331 d_beta   f32[48]
const QKV_X: usize = 12; // 332 d_cur    f32[2560] GEMV input
const QKV_ALOG: usize = 13; // 333 d_a_log  FLAT base, body adds g*48
const QKV_DTBIAS: usize = 14; // 334 d_dt_bias FLAT base, body adds g*48
const QKV_DECAY: usize = 15; // 335 d_decay  f32[48]
const QKV_BS: usize = 16; // 336 d_beta_s f32[48]
const QKV_CTR: usize = 17; // 337 d_gdn_ctr u32[1], starts at 0, last arrival resets
const QKV_NCTAS: usize = 18; // 338 4120
const QKV_NHEAD: usize = 19; // 339 48
const QKV_M0S: usize = 20; // 340 10240
const QKV_M1S: usize = 21; // 341 6144
const QKV_M2S: usize = 22; // 342 48
const QKV_M3S: usize = 23; // 343 48
const QKV_KS: usize = 24; // 344 2560
/// Highest slot stage 5 reads, +1: offsets 25..63 are unused and written 0.
const QKV_USED: usize = 25;

// S_GDN_L2 (base 512) — fused_st_gdn_l2.rs:64-66 (A_X/A_HEADS/A_DIM).
const L2_X: usize = 0; // 512 d_gdn_tmp (slice(0..4096) keeps the base address)
const L2_HEADS_S: usize = 1; // 513 32
const L2_DIM_S: usize = 2; // 514 128
const L2_USED: usize = 3;

// S_GDN_STEP (base 576) — fused_st_gdn_step.rs:83-94 (BASE, A_Q..A_NCTR) + its
// ARG PLAN.
const ST_Q: usize = 0; // 576 d_gdn_tmp + 0
const ST_K: usize = 1; // 577 d_gdn_tmp + 2048 f32
const ST_V: usize = 2; // 578 d_gdn_tmp + 4096 f32
const ST_STATE: usize = 3; // 579 sess[si].gdn POOL base, body adds g*48*128*128
const ST_OO: usize = 4; // 580 d_gdn_out
const ST_DECAY: usize = 5; // 581 d_decay
const ST_BETA: usize = 6; // 582 d_beta_s
const ST_Z: usize = 7; // 583 d_z
const ST_GAMMA: usize = 8; // 584 device u64[36] by g: d_gdn_gamma[g]
const ST_OUT: usize = 9; // 585 d_gdn_out (same buffer as 580, as in the original)
const ST_NCTR: usize = 10; // 586 d_gdn_fused_ctr u64[48], monotone, never reset
const ST_USED: usize = 11;

// S_GDN_CONV (base 384) — `fused_st_gdn_conv.rs::A_HIST` (slot 384).
const CONV_HIST: usize = 0; // 384 model.sess[si].hist pool base, body adds gg*3*10240
// S_GDN_HIST (base 448) — `fused_st_gdn_hist.rs::A_HIST` (slot 448).
const HIST_RING: usize = 0; // 448 model.sess[si].hist pool base, body adds gg*3*10240
/// `used` slot count of stage SID 6 and SID 7: 1 each (`+0` = `sess[si].hist`).
const CONV_HIST_USED: usize = 1;

// ---------------------------------------------------------------------------
// The operands
// ---------------------------------------------------------------------------

/// Every device address the five GDN stages dereference, as plain `u64`.
///
/// Constructed by the attn builder from its installed `FusedAttnSources`
/// snapshot (`set_fused_attn_sources`), which already holds each of these
/// values; the field docs name the `NativeModel` expression that produced it.
/// The nine `*_table` fields are DEVICE `u64[36]` bases owned by the
/// orchestrator (`FusedArgs::add_device_table` / the packed attn table image +
/// `set_fused_attn_table_dev`), NOT host vectors: the slot value IS the table
/// address and the kernel indexes it with `g`.
///
/// None of it is per-token or per-layer, so `fill_fused_args_gdn` runs once at
/// load and its words survive every `stamp_token`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GdnFusedOperands {
    // ---- stage 5 (S_QKV) --------------------------------------------------
    /// 320 `cm.gdn_qkv[g]` for g in 0..36 (`native_engine.rs:3626`, the bank
    /// `wt[b+29]` mirrors). Device `u64[36]`; each entry is an NVFP4 u8 weight
    /// pointer. Length 36, not 48: `fused_st_gdn_multi.rs:38-46` spells all
    /// eight banks `u64[36]` and the body only ever reads entry `g`.
    pub(crate) gdn_qkv_table: u64,
    /// 321 `cm.gdn_qkv_s[g]` scale bank (`:3626`).
    pub(crate) gdn_qkv_s_table: u64,
    /// 322 `cm.gdn_z[g]` (`:3628`).
    pub(crate) gdn_z_table: u64,
    /// 323 `cm.gdn_z_s[g]`.
    pub(crate) gdn_z_s_table: u64,
    /// 324 `cm.gdn_alpha[g]` (`:3630`).
    pub(crate) gdn_alpha_table: u64,
    /// 325 `cm.gdn_alpha_s[g]`.
    pub(crate) gdn_alpha_s_table: u64,
    /// 326 `cm.gdn_beta[g]` (`:3632`).
    pub(crate) gdn_beta_table: u64,
    /// 327 `cm.gdn_beta_s[g]`.
    pub(crate) gdn_beta_s_table: u64,
    /// 328 `model.d_qkv.device_ptr()` — qkv out, f32[10240] (`dt[18]`).
    pub(crate) d_qkv: u64,
    /// 329 `model.d_z.device_ptr()` — gate out, f32[6144] (`dt[19]`).
    pub(crate) d_z: u64,
    /// 330 `model.d_alpha.device_ptr()` — f32[48] (`dt[20]`).
    pub(crate) d_alpha: u64,
    /// 331 `model.d_beta.device_ptr()` — f32[48] (`dt[21]`).
    pub(crate) d_beta: u64,
    /// 332 `model.d_cur.device_ptr()` — GEMV input, f32[2560] (`dt[2]`).
    pub(crate) d_cur: u64,
    /// 333 `model.d_a_log.device_ptr()` — the FLAT f32[GDN_LAYERS*48] base, NOT
    /// the host's `slice(g*48..g*48+48)` (`native_engine.rs:3619`): the port
    /// re-applies `g*48` itself (`fused_st_gdn_multi.rs:169`).
    pub(crate) d_a_log: u64,
    /// 334 `model.d_dt_bias.device_ptr()` — same flat-base rule
    /// (`native_engine.rs:3620`, `fused_st_gdn_multi.rs:170`).
    pub(crate) d_dt_bias: u64,
    /// 335 `model.d_decay.device_ptr()` — f32[48] (`dt[22]`, arg at `:3636`).
    pub(crate) d_decay: u64,
    /// 336 `model.d_beta_s.device_ptr()` — f32[48] sigmoid(beta) (arg at
    /// `:3636`, also stage 9 slot 582).
    pub(crate) d_beta_s: u64,
    /// 337 `model.d_gdn_ctr.device_ptr()` — u32[1] arrival counter,
    /// `alloc_zeros` once and never reset (`fused_st_gdn_multi.rs:57-59`).
    pub(crate) d_gdn_ctr: u64,

    // ---- stage 8 (S_GDN_L2) -----------------------------------------------
    /// 512 `model.d_gdn_tmp.device_ptr()` — conv output f32[10240] (`dt[24]`).
    /// One base serves the L2 view (`slice(0..4096)`, `:8900`) and all three
    /// stage 9 views, because a `CudaSlice` view keeps the device address.
    pub(crate) d_gdn_tmp: u64,

    // ---- stages 6 & 7 (S_GDN_CONV, S_GDN_HIST) ----------------------------
    /// 384 + 448 `model.sess[si].hist.device_ptr()` — the [36][3][10240] conv
    /// history ring for session `si` (booted at `si = 0`, re-stamped per token
    /// by `FusedArgs::stamp_token` from `model.sess[model.mega_si].hist`).
    pub(crate) d_gdn_hist: u64,

    // ---- stage 9 (S_GDN_STEP) ---------------------------------------------
    /// 579 `model.sess[si].gdn.device_ptr()` — the recurrent POOL base for the
    /// session this launch advances (`dt[16]` retired; the port adds `g*48*128*128`,
    /// `fused_st_gdn_step.rs:199`).
    pub(crate) d_gdn_state: u64,
    /// 580 + 585 `model.d_gdn_out.device_ptr()` — f32[6144] (`dt[23]`); the
    /// original hands the same buffer to `oo` and `out` (`:8912`, `:8916`).
    pub(crate) d_gdn_out: u64,
    /// 584 `d_gdn_gamma[g]` — device `u64[36]`, one f32[128] pointer per GDN
    /// layer (`native_engine.rs:8915`; `d_gdn_gamma` is a `Vec<CudaSlice>`, so
    /// it is not contiguous and travels as a table).
    pub(crate) d_gdn_gamma_table: u64,
    /// 586 `model.d_gdn_fused_ctr.device_ptr()` — u64[48], monotone, never
    /// reset; 4 increments per layer keep `old % 4 == 3` meaningful (`:8917`).
    pub(crate) d_gdn_fused_ctr: u64,
}

impl GdnFusedOperands {
    /// Stage-9 q view: `d_gdn_tmp.slice(0..2048)` — the base address.
    #[inline]
    pub(crate) fn q_view(&self) -> u64 {
        self.d_gdn_tmp + ST_Q_ELEM * F32_BYTES
    }
    /// Stage-9 k view: `d_gdn_tmp.slice(2048..4096)` (`native_engine.rs:8906`).
    #[inline]
    pub(crate) fn k_view(&self) -> u64 {
        self.d_gdn_tmp + ST_K_ELEM * F32_BYTES
    }
    /// Stage-9 v view: `d_gdn_tmp.slice(4096..10240)` (`:8907`); `gdn_step`
    /// reads `v[h*128 + c]` for h in 0..48, i.e. the 6144 words from here.
    #[inline]
    pub(crate) fn v_view(&self) -> u64 {
        self.d_gdn_tmp + ST_V_ELEM * F32_BYTES
    }

    /// Names of the operands that are still zero, in field order.
    ///
    /// Pure (no `Result`, no error formatting) so this module stays
    /// dependency-free and the builder that owns the error type can turn a
    /// non-empty list into its own `anyhow` message; the fill only takes the
    /// debug assert path.
    pub(crate) fn missing_operands(&self) -> Vec<&'static str> {
        let mut miss = Vec::new();
        let items: [(&str, u64); 24] = [
            ("gdn_qkv_table", self.gdn_qkv_table),
            ("gdn_qkv_s_table", self.gdn_qkv_s_table),
            ("gdn_z_table", self.gdn_z_table),
            ("gdn_z_s_table", self.gdn_z_s_table),
            ("gdn_alpha_table", self.gdn_alpha_table),
            ("gdn_alpha_s_table", self.gdn_alpha_s_table),
            ("gdn_beta_table", self.gdn_beta_table),
            ("gdn_beta_s_table", self.gdn_beta_s_table),
            ("d_qkv", self.d_qkv),
            ("d_z", self.d_z),
            ("d_alpha", self.d_alpha),
            ("d_beta", self.d_beta),
            ("d_cur", self.d_cur),
            ("d_a_log", self.d_a_log),
            ("d_dt_bias", self.d_dt_bias),
            ("d_decay", self.d_decay),
            ("d_beta_s", self.d_beta_s),
            ("d_gdn_ctr", self.d_gdn_ctr),
            ("d_gdn_tmp", self.d_gdn_tmp),
            ("d_gdn_hist", self.d_gdn_hist),
            ("d_gdn_state", self.d_gdn_state),
            ("d_gdn_out", self.d_gdn_out),
            ("d_gdn_gamma_table", self.d_gdn_gamma_table),
            ("d_gdn_fused_ctr", self.d_gdn_fused_ctr),
        ];
        for (name, v) in items {
            if v == 0 {
                miss.push(name);
            }
        }
        miss
    }

    /// THE COMPOSE GUARD, per stage: whether stage `sid` is safe to arm, i.e.
    /// whether EVERY device address its port dereferences is non-null.
    ///
    /// Half-wiring a GDN stage is the dangerous case, and stage 9 is the worst
    /// of them: with a live `d_gdn_state` (slot 579) and a null gamma table,
    /// the port would still read and write the recurrent state while gamma came
    /// out of address 0. That state is the speculation-sensitive one — the
    /// verify/rollback path re-reads it — so a partial image does not merely
    /// produce a wrong number, it reorders state against the reference path.
    /// The guard is therefore all-or-nothing per stage: an incomplete operand
    /// set takes the WHOLE stage out (window stays 0, the repo's no-op
    /// convention — `fused_args_draft.rs:912`, "the bound address, or 0 (= the
    /// port's own no-op guard)"), so no state read or write happens at all.
    ///
    /// Stages 6 and 7 dereference nothing (their ARG PLANs say "this stage
    /// needs NO args slots"), so they are vacuously armed and stay cleared
    /// either way. A SID outside the GDN set is never armed.
    #[inline]
    pub(crate) fn stage_armed(&self, sid: usize) -> bool {
        match sid {
            S_QKV => all_nonzero(&[
                self.gdn_qkv_table,
                self.gdn_qkv_s_table,
                self.gdn_z_table,
                self.gdn_z_s_table,
                self.gdn_alpha_table,
                self.gdn_alpha_s_table,
                self.gdn_beta_table,
                self.gdn_beta_s_table,
                self.d_qkv,
                self.d_z,
                self.d_alpha,
                self.d_beta,
                self.d_cur,
                self.d_a_log,
                self.d_dt_bias,
                self.d_decay,
                self.d_beta_s,
                self.d_gdn_ctr,
            ]),
            S_GDN_CONV | S_GDN_HIST => all_nonzero(&[self.d_gdn_hist]),
            S_GDN_L2 => all_nonzero(&[self.d_gdn_tmp]),
            // 576/577/578 are views of `d_gdn_tmp`, so that base guards them too.
            S_GDN_STEP => all_nonzero(&[
                self.d_gdn_tmp,
                self.d_gdn_state,
                self.d_gdn_out,
                self.d_decay,
                self.d_beta_s,
                self.d_z,
                self.d_gdn_gamma_table,
                self.d_gdn_fused_ctr,
            ]),
            _ => false,
        }
    }

    /// [`Self::stage_armed`] for every owned window, in `GDN_WINDOW_SIDS` order.
    /// Exported so the builder that owns the error type can report which GDN
    /// stages it is composing without re-deriving the operand sets.
    #[inline]
    pub(crate) fn gdn_stages_armed(&self) -> [bool; 5] {
        let mut armed = [false; 5];
        for (i, sid) in GDN_WINDOW_SIDS.iter().enumerate() {
            armed[i] = self.stage_armed(*sid);
        }
        armed
    }

    /// THE COMPOSE GUARD, second leg (W08): the TRANSITIVE arm — a stage is
    /// armed only when it AND every stage that produces its input DATA are
    /// armed. Index order is `GDN_WINDOW_SIDS` = `[5, 6, 7, 8, 9]`.
    ///
    /// [`Self::stage_armed`] tests addresses, and six of stage 9's operands are
    /// not inputs at all — they are stage 5's OUTPUTS. `d_z` (slot 583),
    /// `d_decay` (581) and `d_beta_s` (582) are written by the stage-5 epilogue
    /// (`fused_st_gdn_multi.rs:252-266`: the last arriving virtual CTA applies
    /// the decay/beta squash), and the q/k/v views 576..578 are the `d_gdn_tmp`
    /// block stages 6 and 8 fill from stage 5's `d_qkv`. Null one stage-5 weight
    /// bank and all eight of stage 9's addresses stay non-null, so the direct
    /// test arms stage 9 anyway — and stage 9 is the ONLY stage that writes the
    /// recurrent state pool (slot 579, `sess[si].gdn`). It would then advance
    /// the state for `g` on last round's gate/decay/beta, which is the
    /// state-ORDERING defect this guard exists to prevent: no reduction tree
    /// moved, so V4 stays green and only V7 catches it, after the speculation
    /// has already rolled back against a pool the reference path never wrote.
    ///
    /// Stages 6 and 7 stay out of the chain: their windows are empty by contract
    /// (`CONV_HIST_USED == 0`), so there is no word left to disarm, and chaining
    /// them would change no image while breaking K03's pinned census of an empty
    /// snapshot, `[false, true, true, false, false]`.
    ///
    /// For a fully wired snapshot this is `gdn_stages_armed()` exactly, so
    /// nothing about the served image moves: the chain only ever SUBTRACTS an
    /// arm, and it subtracts one precisely when a producer's operand set is
    /// incomplete.
    #[inline]
    pub(crate) fn gdn_stages_armed_composed(&self) -> [bool; 5] {
        let direct = self.gdn_stages_armed();
        let mut armed = direct;
        // Stage 6 (conv) reads stage 5's d_qkv and sess[si].hist.
        armed[1] = direct[1] && direct[0];
        // Stage 7 (hist shift) reads stage 5's d_qkv and mutates sess[si].hist;
        // never advance hist if conv or qkv is disarmed.
        armed[2] = direct[2] && direct[0] && armed[1];
        // Stage 8 l2-norms, in place, what stages 5 and 6 put into d_gdn_tmp.
        armed[3] = direct[3] && direct[0] && armed[1];
        // Stage 9 consumes stage 5's z/decay/beta_s and stage 8's normalised
        // tmp, and it is the state writer: it arms only on a complete chain.
        armed[4] = direct[4] && direct[0] && armed[3];
        armed
    }
}

/// Conjunction over device addresses; allocation-free so the guard is identical
/// in debug and release (a `debug_assert` is not — that is the defect).
#[inline]
fn all_nonzero(items: &[u64]) -> bool {
    !items.contains(&0)
}

// ---------------------------------------------------------------------------
// The fill
// ---------------------------------------------------------------------------

/// One slot of one stage window, with the containment invariant asserted:
/// `sid*ARG_STRIDE + off` can never land in a neighbouring stage's block, and
/// `off` alone can never select another SID (the `off` consts are 0-based).
#[inline]
fn set(blob: &mut [u64; BLOB_U64], sid: usize, off: usize, v: u64) {
    debug_assert!(
        (S_QKV..D_MAX).contains(&sid),
        "gdn fill: stage {sid} is not a GDN stage"
    );
    debug_assert!(off < ARG_STRIDE, "gdn fill: offset {off} leaves the window");
    let slot = sid * ARG_STRIDE + off;
    debug_assert_eq!(slot / ARG_STRIDE, sid, "gdn fill: slot crosses windows");
    debug_assert!(slot < BLOB_U64, "gdn fill: slot {slot} past the blob");
    blob[slot] = v;
}

/// The whole 64-word window of stage `sid`, as a mutable slice.
#[inline]
fn window_mut(blob: &mut [u64; BLOB_U64], sid: usize) -> &mut [u64] {
    debug_assert!(
        GDN_WINDOW_SIDS.contains(&sid),
        "gdn fill: stage {sid} is not owned by this module"
    );
    let lo = sid * ARG_STRIDE;
    &mut blob[lo..lo + ARG_STRIDE]
}

/// Fill the five GDN stage windows (words 320..640) of the args blob.
///
/// Pure host code: no CUDA call, no allocation, no `unsafe`, no global state.
/// `blob` is the pinned host mirror (or any `[u64; 6144]`) whose words must
/// equal the device blob byte for byte; the caller owns the `upload`.
///
/// Each owned window is CLEARED first and then written, so the whole of words
/// 320..640 is deterministic — a rebuilt blob cannot inherit a stale slot, and
/// the unused tails (stage 5 offsets 25..63, stage 8 offsets 3..63, stage 9
/// offsets 11..63) and the two operand-free windows (SID 6, SID 7) reach the
/// device as 0. Windows of every other SID — QSA 10..15, the HC/MoE blocks, the
/// head tail, the drafter ids — are never touched, so the sibling fills of
/// PLAN §2 rows 46..50 compose into this one blob.
///
/// A zero operand is not an error here: validation belongs to the builder that
/// owns the error type. [`GdnFusedOperands::missing_operands`] is debug-asserted
/// so a mis-wired snapshot fails loudly in a debug/test build, and
/// [`fill_gdn_windows`] applies the release-visible compose guard on top of it —
/// an assert that compiles out of a release build is not a guard.
pub(crate) fn fill_fused_args_gdn(blob: &mut [u64; BLOB_U64], ops: &GdnFusedOperands) {
    debug_assert!(
        ops.missing_operands().is_empty(),
        "gdn fill: unset operand(s) {:?}",
        ops.missing_operands()
    );
    fill_gdn_windows(blob, ops);
}

/// The guard-armed core of [`fill_fused_args_gdn`], without the "everything is
/// wired" debug assert (the same split `fused_args_draft_weights.rs:1798` uses
/// for its bind), so a builder that composes a subset of the GDN family gets a
/// deterministic image instead of a panic and debug == release word for word.
///
/// THE COMPOSE GUARD: a stage window is written only while
/// [`GdnFusedOperands::stage_armed`] holds for it AND for every stage that
/// produces its data ([`GdnFusedOperands::gdn_stages_armed_composed`]); a stage
/// that is not fully wired
/// keeps the all-zero window it got from the deterministic clear. Half operand
/// sets therefore never reach the device, which is what makes the GDN ports
/// safe to compose into one blob and one launch: the port's own null guard is
/// the only thing between a mis-wired snapshot and a dereference of address 0,
/// and it can only be trusted if the blob cannot carry a live state pointer
/// next to a dead weight table — nor a live state WRITER next to a disarmed
/// producer.
///
/// No ordering change, no value change: for a fully armed snapshot the words
/// are exactly the ARG PLAN's 39 operands (verified by
/// `test::guard_leaves_no_half_wired_stage`, and the chain by
/// `test::composed_guard_disarms_the_state_writer_with_its_producer`), and the
/// guard is pure host work
/// at load time — it does not touch `stamp_token`, the counters or the state
/// pool, so GDN state is written in the same order as before.
pub(crate) fn fill_gdn_windows(blob: &mut [u64; BLOB_U64], ops: &GdnFusedOperands) {
    // Deterministic start: clear exactly the windows this module owns.
    for sid in GDN_WINDOW_SIDS {
        window_mut(blob, sid).fill(0);
    }
    let armed = ops.gdn_stages_armed_composed();

    // ---- S_QKV = 5, slots 320..344 (`fused_st_gdn_multi.rs` ARG PLAN) -----
    // 320..327 hold the BASE of each device u64[36] bank; the body indexes it
    // with g = l - (l+1)/4 (`:146-161`), so the eight banks are the only
    // per-layer operands of this stage and one fill serves all 48 layers.
    set(blob, S_QKV, QKV_W0, ops.gdn_qkv_table);
    set(blob, S_QKV, QKV_W0_S, ops.gdn_qkv_s_table);
    set(blob, S_QKV, QKV_W1, ops.gdn_z_table);
    set(blob, S_QKV, QKV_W1_S, ops.gdn_z_s_table);
    set(blob, S_QKV, QKV_W2, ops.gdn_alpha_table);
    set(blob, S_QKV, QKV_W2_S, ops.gdn_alpha_s_table);
    set(blob, S_QKV, QKV_W3, ops.gdn_beta_table);
    set(blob, S_QKV, QKV_W3_S, ops.gdn_beta_s_table);
    set(blob, S_QKV, QKV_O0, ops.d_qkv); // 328 qkv out,  f32[10240]
    set(blob, S_QKV, QKV_O1, ops.d_z); // 329 gate out, f32[6144]
    set(blob, S_QKV, QKV_O2, ops.d_alpha); // 330 alpha out
    set(blob, S_QKV, QKV_O3, ops.d_beta); // 331 beta out
    set(blob, S_QKV, QKV_X, ops.d_cur); // 332 GEMV input
    set(blob, S_QKV, QKV_ALOG, ops.d_a_log); // 333 FLAT base + g*48 in-kernel
    set(blob, S_QKV, QKV_DTBIAS, ops.d_dt_bias); // 334 FLAT base + g*48
    set(blob, S_QKV, QKV_DECAY, ops.d_decay); // 335
    set(blob, S_QKV, QKV_BS, ops.d_beta_s); // 336
    set(blob, S_QKV, QKV_CTR, ops.d_gdn_ctr); // 337 u32[1] arrivals, never reset
    set(blob, S_QKV, QKV_NCTAS, QKV_N_CTAS); // 338 4120 == GRID.0
    set(blob, S_QKV, QKV_NHEAD, GDN_N_HEADS); // 339 48
    set(blob, S_QKV, QKV_M0S, QKV_M0); // 340 10240
    set(blob, S_QKV, QKV_M1S, QKV_M1); // 341 6144
    set(blob, S_QKV, QKV_M2S, QKV_M2); // 342 48
    set(blob, S_QKV, QKV_M3S, QKV_M3); // 343 48
    set(blob, S_QKV, QKV_KS, QKV_K); // 344 2560
    debug_assert_eq!(QKV_USED, 25);

    // ---- S_GDN_CONV = 6 (384) and S_GDN_HIST = 7 (448) ---------------------
    // Multi-session slot pointers: both windows carry `sess[si].hist` (dt[17]
    // is retired to 0), and `FusedArgs::stamp_token` re-stamps both when
    // `model.mega_si` switches sessions.
    set(blob, S_GDN_CONV, CONV_HIST, ops.d_gdn_hist);
    set(blob, S_GDN_HIST, HIST_RING, ops.d_gdn_hist);
    debug_assert_eq!(CONV_HIST_USED, 1);

    // ---- S_GDN_L2 = 8, slots 512..514 (`fused_st_gdn_l2.rs:64-66`) ---------
    // Layer-invariant: the conv stage rewrites d_gdn_tmp every GDN layer, so one
    // base serves all 36, and `slice(0..4096)` keeps that base.
    set(blob, S_GDN_L2, L2_X, ops.d_gdn_tmp);
    set(blob, S_GDN_L2, L2_HEADS_S, L2_HEADS); // 513 16 q + 16 k heads
    set(blob, S_GDN_L2, L2_DIM_S, L2_DIM); // 514
    debug_assert_eq!(L2_USED, 3);

    // ---- S_GDN_STEP = 9, slots 576..586 (`fused_st_gdn_step.rs:83-94`) -----
    // 576/577/578 are fixed byte views of d_gdn_tmp, 579 is the SESSION pool
    // base (the body adds g*48*128*128, `:199`), 584 is the device u64[36]
    // gamma table keyed by g (`*gtab.add(g)`, `:205`), and 585 repeats 580's
    // buffer exactly as the original launch does.
    set(blob, S_GDN_STEP, ST_Q, ops.q_view());
    set(blob, S_GDN_STEP, ST_K, ops.k_view());
    set(blob, S_GDN_STEP, ST_V, ops.v_view());
    set(blob, S_GDN_STEP, ST_STATE, ops.d_gdn_state);
    set(blob, S_GDN_STEP, ST_OO, ops.d_gdn_out);
    set(blob, S_GDN_STEP, ST_DECAY, ops.d_decay);
    set(blob, S_GDN_STEP, ST_BETA, ops.d_beta_s);
    set(blob, S_GDN_STEP, ST_Z, ops.d_z);
    set(blob, S_GDN_STEP, ST_GAMMA, ops.d_gdn_gamma_table);
    set(blob, S_GDN_STEP, ST_OUT, ops.d_gdn_out);
    set(blob, S_GDN_STEP, ST_NCTR, ops.d_gdn_fused_ctr);
    debug_assert_eq!(ST_USED, 11);

    // ---- the guard, applied -------------------------------------------------
    // Any stage that is not fully armed keeps its cleared window, so slot 579
    // (the state pool base) can never be live while 584 (gamma) is null, nor —
    // `armed` is the TRANSITIVE array — while a stage-5 weight bank is null. The
    // disarmed case is the all-zero image the ports' null guard expects; the
    // armed case is byte-identical to the pre-guard fill.
    for (i, sid) in GDN_WINDOW_SIDS.iter().enumerate() {
        if !armed[i] {
            window_mut(blob, *sid).fill(0);
        }
        debug_assert!(
            armed[i]
                || blob[*sid * ARG_STRIDE..(*sid + 1) * ARG_STRIDE]
                    .iter()
                    .all(|&w| w == 0),
            "gdn guard: stage {sid} is not armed but left a word behind"
        );
    }
}

// ---------------------------------------------------------------------------
// PF07-GDN-PROJ: the PREFILL band, `P_*` sids 43..47 (BRIEF-P1 2.4), and the
// `P_QKV` = 43 word map the w-row GDN stage (`fused_st_gdn_multi::run_pre`)
// reads. Same blob, same `ARG_STRIDE = 64`, same frozen `BLOB_WORDS = 6144`:
// the prefill band is the [37, 64) headroom the fused.rs comment at :1052-1053
// already declares unallocated, so these words cost ZERO new device bytes.
//
// P_QKV WORD MAP (offsets inside window 43; absolute word = 43*64 + off = 2752
// + off). The kernel's `PB_*` consts are the mirror and assert the identity.
//   0..7   the eight device u64[36] weight/scale banks, keyed by g -- IDENTICAL
//          layout and IDENTICAL table addresses to the decode lane's 320..327,
//          because FP4 weight bytes are read once per chunk by whichever lane
//          runs; nothing is re-uploaded.
//   8      b.qkv    f32 [128][10240]  (native_engine.rs:4313)
//   9      b.z      f32 [128][6144]   (:4314)
//   10     b.alpha  f32 [128][48]     (:4315)
//   11     b.beta   f32 [128][48]     (:4316)
//   12     x  = b.cur f32 [128][2560] (:4302); row stride IS QKV_K, so no
//          stride word exists -- the kernel uses `k` for it (see PRE_STRIDE_*).
//   13     d_a_log   FLAT base, kernel adds g*48 (same rule as slot 333)
//   14     d_dt_bias FLAT base, kernel adds g*48 (slot 334's rule)
//   15     b.decay  f32 [128][48] (:4317)  <- f_decay_b's producer, 0 new bytes
//   16     b.beta_s f32 [128][48] (:4318)
//   17     n_row  -- real rows in this chunk, 1..=PRE_W; rows past it are
//          MASKED, never skipped (BRIEF-P1 2.3). A value > 16 or 0 is a device
//          trap in run_pre, not a silent tail drop.
//   18     48     n_heads, and the b.decay/b.beta_s row stride
//   19..22 10240 / 6144 / 48 / 48  leg row counts == out-tile row strides
//   23     2560   QKV_K, and the x row stride
//   24     16     PRE_W as the HOST sees it; run_pre traps unless it equals
//          `fused::PRE_W`, so a host/kernel width drift is loud (R7).
//   25..63 unused, written 0 by the clear below.
//
// WORDS FOR THE OTHER GDN PREFILL ROWS (they own the kernel files, this file is
// the shared operand map -- they file their claims here, nothing else):
//   P_GDN_CONV = 44, P_GDN_HIST = 45, P_GDN_L2 = 46: PRODUCED below as of
//   WAVE12 row C-gdn, from the PW_* maps just above. The kernel FILES stay with
//   PF08/PF09/PF10 -- only their operand words moved here, which is what F1's
//   "one blob" and §1's "extend, do not duplicate" both ask for.
//   P_GDN_STEP = 47 (PF10) is PRODUCED here as of WAVE12B row S47: the fourteen
//   words `fused_st_gdn_step::run_pre` dereferences (window consts :425-460, read
//   once per launch at :781-796) come from the step fields of
//   `GdnPrefillOperands`, installed by the sibling builder
//   `gdn_step_pre_operands` -- the SEVEN words window 43 does not feed, the four
//   it shares by value (`b_z`, `b_decay`, `b_beta_s`, `n_row`) and the three it
//   shares by ADDRESS (WAVE13 §1.4): +0/+1/+2 are the q/k/v FIELDS of the packed
//   row 43+8 points at (`b_qkv + 0`, `+2048`, `+4096` f32), and the row walk
//   takes the packed width 10240 == `QKV_M0` == word 43+19, NOT the field widths
//   2048/2048/6144 the port had baked. There is no `b_qs`/`b_ks`/`b_vs` operand:
//   `Batch.qs/ks/vs` (`native_engine.rs:4326-4328`) are written by nothing in the
//   tree, so a live pointer to them defeats the port's own refusal and yields
//   wrong output instead of a trap. So a step image cannot disagree with its
//   producer. A chunk whose step words were never installed still reaches 47 as
//   zeros, which is what makes its `refuse_stamp_pre` the loud half.
// ---------------------------------------------------------------------------

/// `P_QKV` = 43 -- `fused_st_gdn_multi::run_pre`, the w-row twin of `S_QKV`.
pub(crate) const P_QKV: usize = 43;
/// `P_GDN_CONV` = 44 -- PF08's window (reserved and cleared here, not filled).
pub(crate) const P_GDN_CONV: usize = 44;
/// `P_GDN_HIST` = 45 -- PF09's window.
pub(crate) const P_GDN_HIST: usize = 45;
/// `P_GDN_L2` = 46 -- PF09's window.
pub(crate) const P_GDN_L2: usize = 46;
/// `P_GDN_STEP` = 47 -- PF10's window.
pub(crate) const P_GDN_STEP: usize = 47;
/// The five GDN prefill windows in fill order; only P_QKV is filled by this row.
pub(crate) const PRE_GDN_WINDOW_SIDS: [usize; 5] =
    [P_QKV, P_GDN_CONV, P_GDN_HIST, P_GDN_L2, P_GDN_STEP];
/// Program width: PRE_W rows per legacy chunk, masked tail (BRIEF-P1 2.3).
pub(crate) const PRE_W: u64 = 16;
/// Maximum Wide-`W` prefill chunk width (`WIDE_W_ABI_CONTRACT.md` §2.1).
pub(crate) const PRE_W_MAX: u64 = 2048;
/// Words of the P_QKV window that `run_pre` dereferences; 25..63 stay zero.
pub(crate) const PRE_QKV_USED: usize = 25;

// P_QKV (base 43*64 = 2752) -- fused_st_gdn_multi.rs `PB_*` consts.
const PQ_W0: usize = 0; // 2752 cm.gdn_qkv[g]      (u8 FP4 codes, 0.5 B/w)
const PQ_W0_S: usize = 1; // 2753 cm.gdn_qkv_s[g]   (E8M0, 1 byte per 32)
const PQ_W1: usize = 2; // 2754 cm.gdn_z[g]
const PQ_W1_S: usize = 3; // 2755
const PQ_W2: usize = 4; // 2756 cm.gdn_alpha[g]
const PQ_W2_S: usize = 5; // 2757
const PQ_W3: usize = 6; // 2758 cm.gdn_beta[g]
const PQ_W3_S: usize = 7; // 2759
const PQ_O0: usize = 8; // 2760 b.qkv   [t][10240]
const PQ_O1: usize = 9; // 2761 b.z     [t][6144]
const PQ_O2: usize = 10; // 2762 b.alpha [t][48]
const PQ_O3: usize = 11; // 2763 b.beta  [t][48]
const PQ_X: usize = 12; // 2764 b.cur    [t][2560]
const PQ_ALOG: usize = 13; // 2765 d_a_log  FLAT base, body adds g*48
const PQ_DTBIAS: usize = 14; // 2766 d_dt_bias FLAT base, body adds g*48
const PQ_DECAY: usize = 15; // 2767 b.decay [t][48]  (f_decay_b producer)
const PQ_BS: usize = 16; // 2768 b.beta_s [t][48]
const PQ_NROW: usize = 17; // 2769 real rows this chunk, 1..=PRE_W
const PQ_NHEAD: usize = 18; // 2770 48 == decay/beta_s row stride
const PQ_M0S: usize = 19; // 2771 10240 == b.qkv row stride
const PQ_M1S: usize = 20; // 2772 6144  == b.z row stride
const PQ_M2S: usize = 21; // 2773 48    == b.alpha row stride
const PQ_M3S: usize = 22; // 2774 48    == b.beta row stride
const PQ_KS: usize = 23; // 2775 2560   == b.cur row stride (HIDDEN)
const PQ_PREW: usize = 24; // 2776 16 (or n_row > 16 in Wide-W)
// Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2) P_QKV slots:
const PQ_CUR_E4M3: usize = 25; // 2777 b.cur_e4m3
const PQ_CUR_SC: usize = 26;   // 2778 b.cur_sc
const PQ_FLAGS: usize = 27;    // 2779 bit 0=wide_tc_mxfp8, bit 1=dual_e4m3_residual, bit 2=emit_log_decay_gamma

// P_GDN_CONV = 44 (base 44*64 = 2816) -- `fused_st_gdn_conv::run_pre` PW_*
// consts (:176-179), each read as `cx.a64(wbase + SLOT)` at :204-207.
const PC_CUR: usize = 0; // 2816 conv INPUT rows [r][10240] -- b.qkv, 43's out
const PC_HALO: usize = 1; // 2817 the [3][10240] rolling halo (read AND persisted)
const PC_OUT: usize = 2; // 2818 conv OUTPUT tile [r][10240] -- b.conv
const PC_ROWS: usize = 3; // 2819 real chunk rows, 1..=PRE_W_MAX
// Wide-W P_GDN_CONV slots:
const PC_OUT_BF16: usize = 4;  // 2820 b.conv_bf16 (0 = FP32 only)
const PC_HIST_POOL: usize = 5; // 2821 sess[si].hist for fused 2D conv+hist+l2
/// Words of the P_GDN_CONV window `run_pre` dereferences: 0..=3, never 4..63.
pub(crate) const PRE_GDN_CONV_USED: usize = 4;

// P_GDN_HIST = 45 (base 45*64 = 2880) -- `fused_st_gdn_hist::run_pre` PW_*
// consts (:183-196), read at :273-276 (`ap`/`a64`), :280 (`ap` res) and :223
// (`a64` done). SIX words. +3 is the row pitch the port compares against its
// own `DIM`; +5 is the `done` base its H3 refuse stamp writes into.
// NO RING, NO `si`, NO EXTRA STRIDE WORD: the per-session block IS the base
// the port gets (the layer offset `g*3*10240` is computed in-kernel at
// :287-288) and `si` is resolved host-side when the pool base is taken, so
// nothing in this window can drift out of step with the session.
const PH_HIST: usize = 0; // 2880 per-SESSION conv-history pool base [36][3][10240]
const PH_CUR: usize = 1; // 2881 conv-INPUT tile rows -- the same b.qkv as 2816
const PH_N: usize = 2; // 2882 real rows this chunk, 1..=PRE_W
const PH_STRIDE: usize = 3; // 2883 row pitch in f32 words; must equal the port's DIM
const PH_RES: usize = 4; // 2884 poison target (*mut f32) -- NEVER the history pool
const PH_DONE: usize = 5; // 2885 the `done` base, word for word the router's A_DONE_P
/// Words of the P_GDN_HIST window `run_pre` dereferences: 0..=5.
pub(crate) const PRE_GDN_HIST_USED: usize = 6;

// P_GDN_L2 = 46 (base 46*64 = 2944) -- `fused_st_gdn_l2::run_pre` PW_* consts
// (:222-232), read at :331-334, :339 (res) and :259 (done). SIX words, the same
// shape as 45 with x in place of hist, and again NO ring or `si` word.
const PL_X: usize = 0; // 2944 conv-OUTPUT tile, normalised IN PLACE -- b.conv
const PL_STRIDE: usize = 1; // 2945 per-token row pitch, must equal QKV_CH (10240)
const PL_N: usize = 2; // 2946 real rows this chunk, 1..=PRE_W
const PL_DIM: usize = 3; // 2947 head dim, must equal the port's HEAD_DIM (128)
const PL_RES: usize = 4; // 2948 poison target (*mut f32)
const PL_DONE: usize = 5; // 2949 the same `done` base as 2885
/// Words of the P_GDN_L2 window `run_pre` dereferences: 0..=5.
pub(crate) const PRE_GDN_L2_USED: usize = 6;

// P_GDN_STEP = 47 (base 47*64 = 3008) -- `fused_st_gdn_step::run_pre` (:767),
// whose whole operand set is the `W_*` const block at :425-460, read once into
// `PreOps` at :781-796 and refused by the `bad` predicate at :803. FOURTEEN words
// and no more. Nothing here is a ring/stride word INVENTED for this window:
// +10/+11 exist in the port (`W_RING` :454, `W_RING_STRIDE`) and the port's own
// law is that a null bank or a zero stride turns the ring leg OFF (`:580`
// `o.ring_stride > 0 && !o.ring.is_null()`), so 0/0 is a stated state, not a
// fabricated pointer (F6).
// The 15th blob word this stage touches is `W_DONE` (:463) = blob word 1024, the
// ROUTER's `done` base in the DECODE band, which the refusal stamp writes
// through (`refuse_stamp_pre`, called at :833). It is not window 47's word and
// this fill never touches it. Re-anchored at WAVE13: the device file shifted by
// 40 lines when §1.4/C1 landed, the 14 words did not. WAVE15 re-read the stamp
// itself: `fused_st_gdn_step.rs:535-544` reads 1024 at :539, RETURNS on a null
// base at :540-542, and otherwise stores 1 at `done + PART_OFF_REFUSE + 47` at
// :543. The producer of 1024 is `fused_args.rs:4185` (`blob[A_DONE] =
// self.done_ptr`), not this file -- which is why the census below pins
// blob[1024] == 0 for every GDN prefill image.
// BANK ASYMMETRY, found by this audit and NOT fixable from this anchor: 45+5 and
// 46+5 carry `GdnPrefillOperands::done`, and the seam fills that field from
// `args.prefill_done_ptr()` (`fused_args.rs:3303`, the accessor at `:4923`), the
// PREFILL counter bank -- while 47's stamp goes through 1024, i.e. `done_ptr()`
// (`:4907`), the DECODE bank. Both add the same `PART_OFF_REFUSE` (1184, `:445`)
// plus their own sid, so one prefill launch can leave its GDN refuse flags in
// two different banks, and a host collector that scans only the prefill bank
// (`:4845`) would read 45/46 and never see 47. Settling which bank a served
// prefill round collects is `fused_args.rs` / device work, so it is reported as
// NEEDS-LEAD here rather than fixed by re-pointing or zero-filling a word (F5).
// NO `dt[44]` CROSS-CHECK EXISTS for any word of 43..47, and none is claimed by
// the four ports. The only device-side agreement tests are against the ports'
// OWN baked geometry: the `PRE_W` width re-check documented at
// `fused_st_gdn_multi.rs:695` (trap at `:719`), the stride/DIM words read at
// `fused_st_gdn_hist.rs:342` and `fused_st_gdn_l2.rs:332` (each compared with
// that port's own `DIM` / `HEAD_DIM`), and the FIELD-VIEW law at
// `fused_st_gdn_step.rs:828-831`, which checks 47+0/+1/+2 against EACH OTHER by
// address arithmetic. `dt[44]` appears once in the tree, at
// `fused_st_ple_gate.rs:279`, where it names PLE gate's `gated` descriptor word.
// Every `W_*` number below is inside the :425-460 block; the ones this file
// names exactly are the four C1 retargeted and the two the guards turn on.
const PS_QS: usize = 0; // 3008 packed qkv row + 0    (W_QS :430, read :785)
const PS_KS: usize = 1; // 3009 packed qkv row +2048  (W_KS :433, k field)
const PS_VS: usize = 2; // 3010 packed qkv row +4096  (W_VS :437, v field)
const PS_STATE: usize = 3; // 3011 state POOL base; port adds g*786432 (W_STATE :439)
const PS_OUT: usize = 4; // 3012 b.gdn_out [t][6144] result tile (W_OUT, :788)
const PS_DECAY: usize = 5; // 3013 b.decay  [t][48]  == 43+15    (W_DECAY)
const PS_BETA: usize = 6; // 3014 b.beta_s  [t][48]  == 43+16    (W_BETA)
const PS_Z: usize = 7; // 3015 b.z      [t][6144] == 43+9     (W_Z)
const PS_GAMMA: usize = 8; // 3016 device u64[36] gamma table, reads [g] (:793)
const PS_NCTR: usize = 9; // 3017 u64[48] per-head arrivals (W_NCTR, read :794)
const PS_RING: usize = 10; // 3018 ring snapshot bank; NULL == leg disabled (:580)
const PS_RING_STRIDE: usize = 11; // 3019 ring row stride in f32; 0 disables (:580)
const PS_T0: usize = 12; // 3020 first row of THIS chunk inside the banks (:781)
const PS_TREAL: usize = 13; // 3021 real rows 1..=PRE_W_MAX, masked rest (W_TREAL :460)
// Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2) P_GDN_STEP slots:
const PS_CONV_BF16: usize = 14;  // 3022 b.conv_bf16
const PS_WY_SCRATCH: usize = 15; // 3023 b.gdn_wy (30 MiB)
const PS_OUT_E4M3: usize = 16;   // 3024 b.gdn_out_e4m3
const PS_OUT_SC: usize = 17;     // 3025 b.gdn_out_sc
const PS_SUB_DONE: usize = 18;   // 3026 d_pre_sub_done
const PS_SUB_GRP: usize = 19;    // 3027 d_pre_sub_grp
const PS_WY_FLAGS: usize = 20;   // 3028 bit 0=wy_enable, bit 1=wy_tf32_high_prec
/// Baseline words of the P_GDN_STEP window `run_pre` dereferences: 0..=13.
pub(crate) const PRE_GDN_STEP_USED: usize = 14;

/// The conv halo is `CONV_TAPS - 1 == 3` rows of 10240 f32 (`fused_st_gdn_conv
/// .rs:183-186` asserts the three on device), and one layer's history block in
/// the session pool is exactly one such halo (`HIST_STRIDE = 3 * DIM`,
/// `fused_st_gdn_hist.rs:60-62`). Named here so the halo word and the pool the
/// hist port strides cannot be sized apart by accident.
const GDN_CONV_HALO_ROWS: u64 = 3;
const GDN_HIST_LAYER_ELEMS: u64 = GDN_CONV_HALO_ROWS * GDN_TMP_ELEMS;

/// WAVE13 §1.4 -- the packed qkv row the prefill step leg walks. `b.qkv` is
/// f32 `[T][10240]` (`native_engine.rs:4313`, allocated `:4319`, published by
/// this map as word 43+8), so 47+0/+1/+2 are three VIEWS of that one row and the
/// row pitch is `QKV_M0`, not the 2048/2048/6144 field widths the port used to
/// bake. THE DEVICE HALF IS ON DISK: `QKV_STRIDE = 2*QK_STRIDE + V_STRIDE`
/// (`fused_st_gdn_step.rs:390`, pinned by the const assert on the same law) and
/// the walk reads `qh/kh/vh_base.add(row * QKV_STRIDE)` at `:633-635`, so the
/// host views above and the device pitch agree word for word — this row and row
/// GDN-STEP/P47-GDNSTEP report the SAME reading (WAVE13.md §1.4).
const PRE_QKV_ROW_ELEMS: u64 = QKV_M0;
/// The q and k field widths inside that row: `GDN_NUM_QK_HEADS * GDN_HEAD_DIM`
/// = 16*128 = 2048, which is exactly `ST_K_ELEM`, the decode lane's k offset.
const PRE_QK_FIELD_ELEMS: u64 = ST_K_ELEM;

/// The out-tile row strides are NOT separate words: every prefill tile this
/// stage writes is [t][m] with m the leg's own row count, and x is [t][2560]
/// with 2560 == QKV_K, so the kernel derives each stride from the geometry it
/// already reads. These asserts are that derivation, on the host side.
const _: () = assert!(QKV_M0 == 10240 && QKV_M1 == 6144 && QKV_M2 == 48 && QKV_M3 == 48);
const _: () = assert!(QKV_K == 2560 && GDN_N_HEADS == 48);
/// `P_QKV * ARG_STRIDE + PRE_QKV_USED` stays inside the window, and the whole
/// GDN prefill band stays inside the frozen blob: 48*64 = 3072 <= 6144 words.
const _: () = assert!(P_QKV * ARG_STRIDE == 2752 && PRE_QKV_USED <= ARG_STRIDE);
const _: () = assert!(P_GDN_STEP * ARG_STRIDE + ARG_STRIDE <= BLOB_U64);
/// The prefill band is headroom, not a resize: S_MAX 37 <= 43 < D_BASE 64 and
/// neither BLOB_U64 nor ARG_STRIDE moves.
const _: () = assert!(P_QKV > 36 && P_QKV < D_MAX && BLOB_U64 == 6144);
const _: () = assert!(
    P_GDN_CONV * ARG_STRIDE == 2816 && P_GDN_HIST * ARG_STRIDE == 2880 && P_GDN_L2 * ARG_STRIDE == 2944
);
const _: () = assert!(PRE_GDN_CONV_USED == 4 && PRE_GDN_HIST_USED == 6 && PRE_GDN_L2_USED == 6);
const _: () = assert!(GDN_CONV_HALO_ROWS == 3 && GDN_HIST_LAYER_ELEMS == 30720);
/// The two stride words 45/46 do read are the GDN channel count, and the one
/// dim word is the head dim: both are the values the ports refuse anything else
/// against, so they are geometry, never a per-chunk operand.
const _: () = assert!(GDN_TMP_ELEMS == 10240 && L2_DIM == 128);
/// The three prefill step views tile ONE packed row with no gap and no overlap:
/// q [0,2048), k [2048,4096), v [4096,10240). This is the arithmetic behind
/// `pre_q_view`/`pre_k_view`/`pre_v_view`; a pitch that is not 10240 cannot walk
/// them, so the port's row step is pinned here as well as in the device file.
const _: () = assert!(
    PRE_QKV_ROW_ELEMS == 10240
        && ST_Q_ELEM + PRE_QK_FIELD_ELEMS == ST_K_ELEM
        && ST_K_ELEM + PRE_QK_FIELD_ELEMS == ST_V_ELEM
        && ST_V_ELEM + GDN_V_ELEMS == PRE_QKV_ROW_ELEMS
);

/// The device addresses the w-row GDN projection stage dereferences. Plain
/// `u64`, CUDA-free, same discipline as [`GdnFusedOperands`]: nothing here is
/// per-token (the row axis is the operand `n_row`), and the eight weight banks
/// are the SAME device `u64[36]` tables the decode lane reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct GdnPrefillOperands {
    /// 0..7 -- the four (weight, scale) bank tables, g-keyed, identical values
    /// to [`GdnFusedOperands`]'s eight table fields (see `gdn_prefill_shared`).
    pub(crate) gdn_qkv_table: u64,
    pub(crate) gdn_qkv_s_table: u64,
    pub(crate) gdn_z_table: u64,
    pub(crate) gdn_z_s_table: u64,
    pub(crate) gdn_alpha_table: u64,
    pub(crate) gdn_alpha_s_table: u64,
    pub(crate) gdn_beta_table: u64,
    pub(crate) gdn_beta_s_table: u64,
    /// 13/14 -- per-layer scalar banks, FLAT bases, kernel adds g*48.
    pub(crate) d_a_log: u64,
    pub(crate) d_dt_bias: u64,
    /// 8..12, 15/16 -- the batch-lane tiles at PREFILL_CHUNK_MAX = 128 rows
    /// (`native_engine.rs:4302, 4313-4318`). All pre-existing: ZERO new bytes.
    pub(crate) b_cur: u64,
    pub(crate) b_qkv: u64,
    pub(crate) b_z: u64,
    pub(crate) b_alpha: u64,
    pub(crate) b_beta: u64,
    pub(crate) b_decay: u64,
    pub(crate) b_beta_s: u64,
    /// 17 -- real rows in the chunk this image is installed for, 1..=PRE_W.
    /// Re-stamped per chunk by the prefill installer (PF02's
    /// `install_fused_prefill_operands`); a chunk of 3 tokens writes 3.
    pub(crate) n_row: u64,
    // ---- P_GDN_CONV 44 / P_GDN_HIST 45 / P_GDN_L2 46 ----------------------
    // One field per word those three ports dereference that is not ALREADY in
    // this struct: 44+0 and 45+1 are `b_qkv`, 44+2 and 46+0 are `b_conv`, and
    // 44+3 / 45+2 / 46+2 are `n_row` -- the row word is one per-chunk value, not
    // four copies that can drift apart, and it is the same value 43+17 carries.
    /// 44+1 -- THE CONV-HALO FIELD: the rolling [3][10240] conv halo the conv
    /// port reads at the chunk start and persists at the chunk end
    /// (`fused_st_gdn_conv.rs:242-244`, `:269-271`). It is not the GDN
    /// recurrence state (PF10's tile) and it is not the session history pool at
    /// 45+0: it is the three raw pre-conv activation rows the next chunk
    /// resumes from.
    pub(crate) b_conv_halo: u64,
    /// 44+2 / 46+0 -- the w-row conv-OUTPUT tile, [128][10240] (`Batch.conv`,
    /// `native_engine.rs:4320`): the batch twin of `d_gdn_tmp`, written by conv
    /// and normalised in place by l2.
    pub(crate) b_conv: u64,
    /// 45+0 -- the per-SESSION conv-history pool base, [36][3][10240]
    /// (`Session.hist`, `native_engine.rs:622`; the flat twin `d_gdn_hist`,
    /// `:2445`), already resolved for the session this launch advances. The
    /// port adds the layer block itself, so this word is layer-invariant.
    pub(crate) d_gdn_hist_pool: u64,
    /// 45+4 -- the hist port's poison/res word. It must NOT be
    /// `d_gdn_hist_pool`: a refusal leaves the persistent history alone
    /// (`fused_st_gdn_hist.rs:277-284`), so the word it poisons has to be a
    /// downstream-visible result.
    pub(crate) gdn_hist_res: u64,
    /// 46+4 -- the l2 port's poison/res word, same rule.
    pub(crate) gdn_l2_res: u64,
    /// 45+5 / 46+5 -- the `done` allocation base the H3 refuse stamp writes
    /// through: the SAME value the router publishes at `A_DONE_P` (word 3712),
    /// because it is this launch's own counter bank.
    pub(crate) done: u64,

    // ---- P_GDN_STEP 47 (WAVE12B row S47; §1.4 retarget WAVE13) -----------
    // One field per word `fused_st_gdn_step::run_pre` dereferences that is not
    // already above: +5/+6/+7 are `b_decay`/`b_beta_s`/`b_z` and +13 is `n_row`,
    // the SAME fields windows 43..46 publish, so the step leg can never be
    // installed against a tile its producer did not write.
    //
    // +0/+1/+2 have NO field of their own: they are the q/k/v FIELDS of the
    // packed row `b_qkv` (43+8) points at, taken through `pre_q_view`,
    // `pre_k_view` and `pre_v_view` just below, with the row walk at the packed
    // width `PRE_QKV_ROW_ELEMS` = 10240. The three separate `Batch.qs/ks/vs`
    // banks (`native_engine.rs:4326-4328`) are allocated zeros that nothing in
    // the tree writes: a builder field naming one of them would hand window 47 a
    // NON-NULL pointer into an unfilled bank, which defeats the port's own loud
    // refusal (`fused_st_gdn_step.rs:803`) and produces wrong output instead
    // of a trap -- F5's silent zero in its most expensive form. Deleting the
    // fields deletes the route: the one base that can be armed here is a base
    // this chunk's projection stage actually wrote.
    /// 47+3 -- the RECURRENT state pool base for the session this launch
    /// advances: the port adds `g * 48 * 128 * 128` itself (:726, and the m=1
    /// lane hands the very same base at `fused_st_gdn_step.rs:225`), so this
    /// word is layer-invariant exactly like 45+0.
    pub(crate) d_gdn_state: u64,
    /// 47+4 -- the GDN result tile, fp32 [PRE_W][6144] (`Batch.gdn_out`,
    /// `:4323`): written on the good path and NaN-poisoned on the refusal path
    /// (:833-843), so it must be a downstream-visible bank, never a scratch.
    pub(crate) b_gdn_out: u64,
    /// 47+8 -- the device `u64[36]` table of the per-GDN-layer f32[128] gamma
    /// vectors (`d_gdn_gamma`, `native_engine.rs:2448`): not contiguous, so it
    /// travels as a table and the port dereferences entry `g` (:730). Same table
    /// the m=1 window word 584 holds.
    pub(crate) d_gdn_gamma_table: u64,
    /// 47+9 -- the u64[48] per-head arrival counter (`d_gdn_fused_ctr`,
    /// `native_engine.rs:2547`, `alloc_zeros` at `:4387`, never reset): the
    /// stage's only rendezvous, so the m=1 lane's counter cannot be reused.
    pub(crate) d_gdn_fused_ctr: u64,
    /// 47+10 -- the ring snapshot bank, `Option`-shaped by contract: 0 means the
    /// ring leg is OFF, which is the documented state of a boot without a
    /// drafter (`d_gdn_ring: None`, `native_engine.rs:4487`). Not a missing
    /// operand, and it pairs with 47+11 ([`Self::pre_ring_pair_ok`]).
    pub(crate) d_gdn_ring: u64,
    /// 47+11 -- the ring row stride in f32; 0 disables the leg (:580).
    pub(crate) gdn_ring_stride: u64,
    /// 47+12 -- the first row of THIS chunk inside the banks (the eager `t0`
    /// row axis). 0 is a LEGAL value -- it is the first chunk of the prompt --
    /// so this field is deliberately absent from every null-arm census.
    pub(crate) gdn_row0: u64,
    // ---- Wide-W (`WIDE_W_ABI_CONTRACT.md` §2.2, default 0 = legacy path) ---
    /// 43+25 -- `b.cur_e4m3` (MXFP8 E4M3 quantized input rows).
    pub(crate) pq_cur_e4m3: u64,
    /// 43+26 -- `b.cur_sc` (MXFP8 UE8M0 scale rows).
    pub(crate) pq_cur_sc: u64,
    /// 43+27 -- `PQ_FLAGS` (bit 0: wide_tc_mxfp8, bit 1: dual_e4m3_residual, bit 2: emit_log_decay_gamma).
    pub(crate) pq_flags: u64,
    /// 44+4 & 47+14 -- `b.conv_bf16` (BF16 conv output for WY TC; 0 = FP32 only).
    pub(crate) b_conv_bf16: u64,
    /// 44+5 -- `PC_HIST_POOL` (`sess[si].hist` for fused 2D conv+hist+l2; 0 = legacy).
    pub(crate) pc_hist_pool: u64,
    /// 47+15 -- `b.gdn_wy` (30 MiB WY chunked scratch).
    pub(crate) b_gdn_wy_scratch: u64,
    /// 47+16 -- `b.gdn_out_e4m3` (MXFP8 E4M3 GDN output for out_proj).
    pub(crate) b_gdn_out_e4m3: u64,
    /// 47+17 -- `b.gdn_out_sc` (MXFP8 UE8M0 scale for out_proj).
    pub(crate) b_gdn_out_sc: u64,
    /// 47+18 -- `d_pre_sub_done` (`sub_bar_sync` counter).
    pub(crate) d_pre_sub_done: u64,
    /// 47+19 -- `d_pre_sub_grp` (`sub_bar_sync` fold groups).
    pub(crate) d_pre_sub_grp: u64,
    /// 47+20 -- `PS_WY_FLAGS` (bit 0: wy_enable, bit 1: wy_tf32_high_prec).
    pub(crate) ps_wy_flags: u64,
}

impl GdnPrefillOperands {
    /// 47+0 -- the q field of the post-conv1d+SiLU+L2-norm packed row:
    /// `b_conv + 0`. `P_GDN_CONV` writes `b_conv` (44+2) and `P_GDN_L2`
    /// normalizes its q/k halves in place (46+0), and the step port walks it
    /// at `row0 + r` with the packed pitch (`PRE_QKV_ROW_ELEMS`).
    #[inline]
    pub(crate) fn pre_q_view(&self) -> u64 {
        self.b_conv + ST_Q_ELEM * F32_BYTES
    }
    /// 47+1 -- the k field: `b_conv + 2048` f32 (`native_engine.rs:4313`).
    #[inline]
    pub(crate) fn pre_k_view(&self) -> u64 {
        self.b_conv + ST_K_ELEM * F32_BYTES
    }
    /// 47+2 -- the v field: `b_conv + 4096` f32, 6144 elements wide, so the row
    /// ends exactly at the packed pitch (`ST_V_ELEM + GDN_V_ELEMS ==
    /// PRE_QKV_ROW_ELEMS`, asserted above).
    #[inline]
    pub(crate) fn pre_v_view(&self) -> u64 {
        self.b_conv + ST_V_ELEM * F32_BYTES
    }

    /// Names of every operand the w-row stage dereferences that is still zero,
    /// in field order -- the same pure list pattern as
    /// [`GdnFusedOperands::missing_operands`].
    pub(crate) fn missing_operands_pre(&self) -> Vec<&'static str> {
        let mut miss = Vec::new();
        let items: [(&str, u64); 17] = [
            ("gdn_qkv_table", self.gdn_qkv_table),
            ("gdn_qkv_s_table", self.gdn_qkv_s_table),
            ("gdn_z_table", self.gdn_z_table),
            ("gdn_z_s_table", self.gdn_z_s_table),
            ("gdn_alpha_table", self.gdn_alpha_table),
            ("gdn_alpha_s_table", self.gdn_alpha_s_table),
            ("gdn_beta_table", self.gdn_beta_table),
            ("gdn_beta_s_table", self.gdn_beta_s_table),
            ("d_a_log", self.d_a_log),
            ("d_dt_bias", self.d_dt_bias),
            ("b_cur", self.b_cur),
            ("b_qkv", self.b_qkv),
            ("b_z", self.b_z),
            ("b_alpha", self.b_alpha),
            ("b_beta", self.b_beta),
            ("b_decay", self.b_decay),
            ("b_beta_s", self.b_beta_s),
        ];
        for (name, v) in items {
            if v == 0 {
                miss.push(name);
            }
        }
        miss
    }

    /// THE COMPOSE GUARD for the prefill lane, same all-or-nothing discipline as
    /// [`GdnFusedOperands::stage_armed`] and one step stricter: a row count
    /// outside 1..=PRE_W is a refusal, not a shape. Half-installed tiles would
    /// otherwise leave `b.qkv` live next to a null weight bank, and the
    /// downstream GDN stages (conv, hist, l2, step) read `b.qkv`/`b.decay` --
    /// they would advance on a chunk the projection stage never wrote.
    pub(crate) fn pre_stage_armed(&self) -> bool {
        self.n_row >= 1
            && self.n_row <= PRE_W_MAX
            && all_nonzero(&[
                self.gdn_qkv_table,
                self.gdn_qkv_s_table,
                self.gdn_z_table,
                self.gdn_z_s_table,
                self.gdn_alpha_table,
                self.gdn_alpha_s_table,
                self.gdn_beta_table,
                self.gdn_beta_s_table,
                self.d_a_log,
                self.d_dt_bias,
                self.b_cur,
                self.b_qkv,
                self.b_z,
                self.b_alpha,
                self.b_beta,
                self.b_decay,
                self.b_beta_s,
            ])
    }

    /// The masked-row law (BRIEF-P1 2.3 / F5) for the three downstream windows:
    /// the SAME 1..=PRE_W_MAX row count 43 installs.
    #[inline]
    fn pre_rows_in_band(&self) -> bool {
        self.n_row >= 1 && self.n_row <= PRE_W_MAX
    }

    /// 44 `fused_st_gdn_conv::run_pre`: cur (b_qkv) + halo + out (b_conv) all
    /// live. The conv weight is not this window's business (it comes from `wt`).
    #[inline]
    pub(crate) fn pre_conv_armed(&self) -> bool {
        self.pre_rows_in_band() && all_nonzero(&[self.b_qkv, self.b_conv_halo, self.b_conv])
    }

    /// 45 `fused_st_gdn_hist::run_pre`: hist pool + cur + result + done. The
    /// pitch at +3 is host geometry the port re-checks against its own `DIM`,
    /// and `n` at +2 is the band-checked row count, so neither can be the word
    /// that breaks -- but both are still WRITTEN, because the port reads them.
    #[inline]
    pub(crate) fn pre_hist_armed(&self) -> bool {
        self.pre_rows_in_band()
            && all_nonzero(&[
                self.d_gdn_hist_pool,
                self.b_qkv,
                self.gdn_hist_res,
                self.done,
            ])
    }

    /// 46 `fused_st_gdn_l2::run_pre`: x (b_conv) + result + done.
    #[inline]
    pub(crate) fn pre_l2_armed(&self) -> bool {
        self.pre_rows_in_band() && all_nonzero(&[self.b_conv, self.gdn_l2_res, self.done])
    }

    /// 47 `fused_st_gdn_step::run_pre`: the packed row whose three fields ARE
    /// the q/k/v words, the state pool, the result tile, the gamma table, the
    /// arrival counter, and the three tiles window 43 wrote for it. That list IS
    /// the port's own `bad` predicate (:803 onward) once per OPERAND rather than
    /// once per word -- +0/+1/+2 collapse into the single base `b_qkv` they are
    /// views of, exactly as the decode lane's 576..578 collapse into `d_gdn_tmp`
    /// ([`GdnFusedOperands::stage_armed`]) -- and it is strictly STRONGER than
    /// the port on those three words: a non-null `b_qs` used to satisfy the
    /// device test while pointing at a bank nobody fills, which this guard now
    /// cannot be handed at all. It omits `d_gdn_ring`/`gdn_ring_stride`
    /// because the ring leg is optional by design (:580), and it omits 47+12
    /// because row 0 is a legal first chunk. The row-count band is
    /// [`Self::pre_rows_in_band`], matching the port's `live_rows` terms of the
    /// same `bad` predicate (:803).
    #[inline]
    pub(crate) fn pre_step_armed(&self) -> bool {
        self.pre_rows_in_band()
            && self.pre_ring_pair_ok()
            && all_nonzero(&[
                self.b_conv,
                self.d_gdn_state,
                self.b_gdn_out,
                self.b_z,
                self.b_decay,
                self.b_beta_s,
                self.d_gdn_gamma_table,
                self.d_gdn_fused_ctr,
            ])
    }

    /// The ring bank and its stride are ONE leg: both live (snapshot every row
    /// the walk touches) or both off, which is exactly what the port tests with
    /// `o.ring_stride > 0 && !o.ring.is_null()` (:580). A half pair is NOT the
    /// documented off state -- it is a bank nobody sized -- so the window is
    /// withheld and the port refuses instead of running a leg no one armed (F6).
    #[inline]
    pub(crate) fn pre_ring_pair_ok(&self) -> bool {
        (self.d_gdn_ring == 0) == (self.gdn_ring_stride == 0)
    }

    /// The per-window operand census: the still-zero fields of window `sid`, in
    /// the order that port reads them; empty means the window may be written.
    /// Window 43's list stays [`Self::missing_operands_pre`] (17 items) -- the
    /// projection arm must not depend on a halo that only 44 needs.
    pub(crate) fn pre_window_missing(&self, sid: usize) -> Vec<&'static str> {
        let items: &[(&str, u64)] = match sid {
            P_GDN_CONV => &[
                ("b_qkv", self.b_qkv),
                ("b_conv_halo", self.b_conv_halo),
                ("b_conv", self.b_conv),
            ],
            P_GDN_HIST => &[
                ("d_gdn_hist_pool", self.d_gdn_hist_pool),
                ("b_qkv", self.b_qkv),
                ("gdn_hist_res", self.gdn_hist_res),
                ("done", self.done),
            ],
            P_GDN_L2 => &[
                ("b_conv", self.b_conv),
                ("gdn_l2_res", self.gdn_l2_res),
                ("done", self.done),
            ],
            // W12B-S47, retargeted by WAVE13 §1.4: 47's own census, in the order
            // the port reads it (:781-796), with +0/+1/+2 collapsed into
            // `b_qkv` -- the packed row they are fields of, and the only name
            // that can be missing here. The ring pair and `gdn_row0` are absent
            // on purpose -- zero is their documented meaning (:580, first
            // chunk), not a gap.
            P_GDN_STEP => &[
                ("b_conv", self.b_conv),
                ("d_gdn_state", self.d_gdn_state),
                ("b_gdn_out", self.b_gdn_out),
                ("b_z", self.b_z),
                ("b_decay", self.b_decay),
                ("b_beta_s", self.b_beta_s),
                ("d_gdn_gamma_table", self.d_gdn_gamma_table),
                ("d_gdn_fused_ctr", self.d_gdn_fused_ctr),
            ],
            // 43 keeps its own 17-item list ([`Self::missing_operands_pre`]).
            _ => &[],
        };
        items
            .iter()
            .filter(|(_, v)| *v == 0)
            .map(|(name, _)| *name)
            .collect()
    }

    /// THE TRANSITIVE ARM of the prefill band, in `PRE_GDN_WINDOW_SIDS` order
    /// without 47: `[43, 44, 45, 46]`. 44 and 45 consume `b_qkv` -- the tile 43
    /// writes -- and 46 consumes `b_conv`, which only 44 fills, so a downstream
    /// window arms only when the projection stage arms: the same chain law the
    /// decode lane documents at [`GdnFusedOperands::gdn_stages_armed_composed`],
    /// with the producer edges the prefill ports actually have. It only ever
    /// SUBTRACTS an arm, so a fully wired snapshot writes the same words the
    /// unchained fill would.
    #[inline]
    pub(crate) fn pre_gdn_windows_armed(&self) -> [bool; 4] {
        let qkv = self.pre_stage_armed();
        [
            qkv,
            qkv && self.pre_conv_armed(),
            qkv && self.pre_hist_armed(),
            qkv && self.pre_l2_armed(),
        ]
    }
}

/// The 64-word window of a prefill-band SID as a mutable slice. `window_mut`
/// is left untouched so its GDN_WINDOW_SIDS census (and the pinned tests) stay
/// exactly as they were; `set` is shared, its own asserts already cover 43.
#[inline]
fn pre_window_mut(blob: &mut [u64; BLOB_U64], sid: usize) -> &mut [u64] {
    debug_assert!(
        PRE_GDN_WINDOW_SIDS.contains(&sid),
        "gdn prefill fill: stage {sid} is not a GDN prefill window"
    );
    let lo = sid * ARG_STRIDE;
    &mut blob[lo..lo + ARG_STRIDE]
}

/// Fill the `P_QKV` = 43 window of the prefill args image (words 2752..2815).
///
/// Pure host code, same contract as [`fill_gdn_windows`]: deterministic clear of
/// the whole GDN prefill band first, then write P_QKV only while the compose
/// guard holds; the four windows that belong to PF08/PF09/PF10 stay zeroed so an
/// uninstalled neighbour reaches the device as the zeros the
/// `fused_args.rs:2304` refusal is written to name, never as a stale word.
///
/// No `stamp_token`, no counter, no state pool is touched: the row axis travels
/// as operand 17, so one image per chunk and no per-token writes.
pub(crate) fn fill_fused_args_gdn_pre(blob: &mut [u64; BLOB_U64], ops: &GdnPrefillOperands) {
    // The agreement check sits AFTER the refusal, not before it, because an
    // unarmed struct is a LEGAL input here: the whole point of the guard is that
    // a null weight bank or an out-of-band row count clears the band and lets
    // the device's R7 trap be the loud half (doc-comment above, and the
    // `no_w`/`no_decay` cases of `prefill_guard_and_row_law`). Asserting before
    // the refusal turned that documented path into a host panic, and the refusal
    // would never have been reached at all. What IS a bug is an ARMED guard that
    // still names a missing operand: `pre_stage_armed` and
    // `missing_operands_pre` are derived from the same 17-item list, so the two
    // predicates must agree, and this is where that law is graded.
    for sid in PRE_GDN_WINDOW_SIDS {
        pre_window_mut(blob, sid).fill(0);
    }
    if !ops.pre_stage_armed() {
        return; // all-zero P_QKV: the kernel's R7 trap fires, it does not skip
    }
    debug_assert!(
        ops.missing_operands_pre().is_empty(),
        "gdn prefill fill: the compose guard armed the stage while its own operand \
         list still names {:?}",
        ops.missing_operands_pre()
    );
    set(blob, P_QKV, PQ_W0, ops.gdn_qkv_table);
    set(blob, P_QKV, PQ_W0_S, ops.gdn_qkv_s_table);
    set(blob, P_QKV, PQ_W1, ops.gdn_z_table);
    set(blob, P_QKV, PQ_W1_S, ops.gdn_z_s_table);
    set(blob, P_QKV, PQ_W2, ops.gdn_alpha_table);
    set(blob, P_QKV, PQ_W2_S, ops.gdn_alpha_s_table);
    set(blob, P_QKV, PQ_W3, ops.gdn_beta_table);
    set(blob, P_QKV, PQ_W3_S, ops.gdn_beta_s_table);
    set(blob, P_QKV, PQ_O0, ops.b_qkv);
    set(blob, P_QKV, PQ_O1, ops.b_z);
    set(blob, P_QKV, PQ_O2, ops.b_alpha);
    set(blob, P_QKV, PQ_O3, ops.b_beta);
    set(blob, P_QKV, PQ_X, ops.b_cur);
    set(blob, P_QKV, PQ_ALOG, ops.d_a_log);
    set(blob, P_QKV, PQ_DTBIAS, ops.d_dt_bias);
    set(blob, P_QKV, PQ_DECAY, ops.b_decay);
    set(blob, P_QKV, PQ_BS, ops.b_beta_s);
    set(blob, P_QKV, PQ_NROW, ops.n_row);
    set(blob, P_QKV, PQ_NHEAD, GDN_N_HEADS);
    set(blob, P_QKV, PQ_M0S, QKV_M0);
    set(blob, P_QKV, PQ_M1S, QKV_M1);
    set(blob, P_QKV, PQ_M2S, QKV_M2);
    set(blob, P_QKV, PQ_M3S, QKV_M3);
    set(blob, P_QKV, PQ_KS, QKV_K);
    set(blob, P_QKV, PQ_PREW, ops.n_row.max(PRE_W));
    set(blob, P_QKV, PQ_CUR_E4M3, ops.pq_cur_e4m3);
    set(blob, P_QKV, PQ_CUR_SC, ops.pq_cur_sc);
    set(blob, P_QKV, PQ_FLAGS, ops.pq_flags);
    debug_assert_eq!(PRE_QKV_USED, 25);

    // ---- P_GDN_CONV 44 / P_GDN_HIST 45 / P_GDN_L2 46 ----------------------
    // Reaching this line already means window 43 armed (the early return above
    // is the transitive leg: 44/45 read b_qkv, 46 reads b_conv). Each window
    // then writes EXACTLY its own read-list, and only on its own arm. The band
    // was cleared at the top of this function, so a withheld window reaches the
    // device as zeros and takes the port's own refusal: conv's `bad` poisons all
    // 16 rows of `out` with NaN and leaves the rolling halo untouched
    // (fused_st_gdn_conv.rs:226-236), hist/l2 stamp the H3 refuse flag through
    // `done` and poison `res` without rotating state (:277-285 / :335-343). No
    // word is ever zero-filled to keep a window alive (F6), and no word outside
    // the declared list is written.
    let armed = ops.pre_gdn_windows_armed();
    debug_assert!(armed[0], "gdn prefill: window 43 wrote words while unarmed");

    if armed[1] {
        debug_assert!(
            ops.pre_window_missing(P_GDN_CONV).is_empty(),
            "gdn prefill guard: P_GDN_CONV armed while its own census still names {:?}",
            ops.pre_window_missing(P_GDN_CONV)
        );
        set(blob, P_GDN_CONV, PC_CUR, ops.b_qkv); // 2816 conv input  = b.qkv rows
        set(blob, P_GDN_CONV, PC_HALO, ops.b_conv_halo); // 2817 [3][10240] halo
        set(blob, P_GDN_CONV, PC_OUT, ops.b_conv); // 2818 conv output = b.conv
        set(blob, P_GDN_CONV, PC_ROWS, ops.n_row); // 2819 real rows, masked tail
        set(blob, P_GDN_CONV, PC_OUT_BF16, ops.b_conv_bf16); // 2820 Wide-W BF16 conv out
        set(blob, P_GDN_CONV, PC_HIST_POOL, ops.pc_hist_pool); // 2821 Wide-W fused hist pool
    }

    if armed[2] {
        debug_assert!(
            ops.pre_window_missing(P_GDN_HIST).is_empty(),
            "gdn prefill guard: P_GDN_HIST armed while its own census still names {:?}",
            ops.pre_window_missing(P_GDN_HIST)
        );
        set(blob, P_GDN_HIST, PH_HIST, ops.d_gdn_hist_pool); // 2880 session pool
        set(blob, P_GDN_HIST, PH_CUR, ops.b_qkv); // 2881 conv-input rows
        set(blob, P_GDN_HIST, PH_N, ops.n_row); // 2882 real rows (same word value)
                                                   // 2883 the pitch the port compares with DIM:
        set(blob, P_GDN_HIST, PH_STRIDE, GDN_TMP_ELEMS); //      10240 channels, not a per-chunk operand
        set(blob, P_GDN_HIST, PH_RES, ops.gdn_hist_res); // 2884 poison target
        set(blob, P_GDN_HIST, PH_DONE, ops.done); // 2885 the router's `done` base
    }

    if armed[3] {
        debug_assert!(
            ops.pre_window_missing(P_GDN_L2).is_empty(),
            "gdn prefill guard: P_GDN_L2 armed while its own census still names {:?}",
            ops.pre_window_missing(P_GDN_L2)
        );
        set(blob, P_GDN_L2, PL_X, ops.b_conv); // 2944 conv output, in place
        set(blob, P_GDN_L2, PL_STRIDE, GDN_TMP_ELEMS); // 2945 QKV_CH == 10240
        set(blob, P_GDN_L2, PL_N, ops.n_row); // 2946 real rows
        set(blob, P_GDN_L2, PL_DIM, L2_DIM); // 2947 HEAD_DIM == 128
        set(blob, P_GDN_L2, PL_RES, ops.gdn_l2_res); // 2948 poison target
        set(blob, P_GDN_L2, PL_DONE, ops.done); // 2949 the router's `done` base
    }

    // ---- P_GDN_STEP 47 (`fused_st_gdn_step::run_pre`) ---------------------
    // The band's last consumer, and the only prefill GDN window with an OPTIONAL
    // operand pair (the ring leg). Its transitive leg is the projection arm:
    // 47+5/47+6/47+7 are the tiles 43 writes, so an uninstalled 43 must never
    // leave a step window pointing at half a chunk.
    let step_armed = armed[0] && ops.pre_step_armed();
    if step_armed {
        debug_assert!(
            ops.pre_window_missing(P_GDN_STEP).is_empty(),
            "gdn prefill guard: P_GDN_STEP armed while its own census still names {:?}",
            ops.pre_window_missing(P_GDN_STEP)
        );
        // +0/+1/+2: three FIELDS of the post-conv1d+SiLU+L2-norm packed row
        // `b_conv` published at 44+2 and normalized in place at 46+0.
        set(blob, P_GDN_STEP, PS_QS, ops.pre_q_view()); // 3008 b_conv + 0
        set(blob, P_GDN_STEP, PS_KS, ops.pre_k_view()); // 3009 b_conv + 2048 f32
        set(blob, P_GDN_STEP, PS_VS, ops.pre_v_view()); // 3010 b_conv + 4096 f32
        set(blob, P_GDN_STEP, PS_STATE, ops.d_gdn_state); // 3011 pool base (+g*786432)
        set(blob, P_GDN_STEP, PS_OUT, ops.b_gdn_out); // 3012 result tile [t][6144]
        set(blob, P_GDN_STEP, PS_DECAY, ops.b_decay); // 3013 == 43+15
        set(blob, P_GDN_STEP, PS_BETA, ops.b_beta_s); // 3014 == 43+16
        set(blob, P_GDN_STEP, PS_Z, ops.b_z); // 3015 == 43+9
        set(blob, P_GDN_STEP, PS_GAMMA, ops.d_gdn_gamma_table); // 3016 u64[36] table
        set(blob, P_GDN_STEP, PS_NCTR, ops.d_gdn_fused_ctr); // 3017 u64[48] arrivals
        set(blob, P_GDN_STEP, PS_RING, ops.d_gdn_ring); // 3018 0 == ring leg OFF
        set(blob, P_GDN_STEP, PS_RING_STRIDE, ops.gdn_ring_stride); // 3019 0 == OFF
        set(blob, P_GDN_STEP, PS_T0, ops.gdn_row0); // 3020 chunk's first row
        set(blob, P_GDN_STEP, PS_TREAL, ops.n_row); // 3021 == 43+17, one row word
        set(blob, P_GDN_STEP, PS_CONV_BF16, ops.b_conv_bf16); // 3022 Wide-W BF16 conv in
        set(blob, P_GDN_STEP, PS_WY_SCRATCH, ops.b_gdn_wy_scratch); // 3023 Wide-W WY scratch
        set(blob, P_GDN_STEP, PS_OUT_E4M3, ops.b_gdn_out_e4m3); // 3024 Wide-W E4M3 out
        set(blob, P_GDN_STEP, PS_OUT_SC, ops.b_gdn_out_sc); // 3025 Wide-W UE8M0 out scale
        set(blob, P_GDN_STEP, PS_SUB_DONE, ops.d_pre_sub_done); // 3026 sub_bar_sync done
        set(blob, P_GDN_STEP, PS_SUB_GRP, ops.d_pre_sub_grp); // 3027 sub_bar_sync grp
        set(blob, P_GDN_STEP, PS_WY_FLAGS, ops.ps_wy_flags); // 3028 Wide-W WY flags
        debug_assert_eq!(PRE_GDN_STEP_USED, 14);
    }

    // The guard, applied per window: a withheld window keeps the cleared image
    // its port's null guard expects -- asserted, not hoped, exactly as the
    // decode compose guard does below.
    for (i, sid) in [P_GDN_CONV, P_GDN_HIST, P_GDN_L2].iter().enumerate() {
        debug_assert!(
            armed[i + 1]
                || blob[*sid * ARG_STRIDE..(*sid + 1) * ARG_STRIDE]
                    .iter()
                    .all(|&w| w == 0),
            "gdn prefill guard: window {sid} is not armed but left a word behind"
        );
    }
    debug_assert!(
        step_armed
            || blob[P_GDN_STEP * ARG_STRIDE..(P_GDN_STEP + 1) * ARG_STRIDE]
                .iter()
                .all(|&w| w == 0),
        "gdn prefill guard: window {P_GDN_STEP} is not armed but left a word behind"
    );
}

/// PF07's builder for the GDN prefill band: plain `u64`/row-count in,
/// [`GdnPrefillOperands`] out (F4) -- no `&NativeModel`, no `CudaStream`, no
/// device call, no allocation, so row H's per-chunk installer can call it with
/// values it already holds and upload once.
///
/// `n_row` is the chunk's REAL row count (1..=PRE_W; a 3-token tail writes 3 and
/// still runs 16 rows, F5) and `done` must be the very base the router publishes
/// at word 3712, since 45+5 / 46+5 are this launch's own H3 refuse bank. A zero
/// input is legal and means "not installed": the matching window is withheld and
/// the port's refusal fires. The builder validates nothing, so it can never be
/// the silent half of a half-wired chunk -- that is the guard's job.
#[allow(clippy::too_many_arguments)] // 24 plain operands, one per device word (F4)
pub(crate) fn gdn_pre_operands(
    gdn_qkv_table: u64,
    gdn_qkv_s_table: u64,
    gdn_z_table: u64,
    gdn_z_s_table: u64,
    gdn_alpha_table: u64,
    gdn_alpha_s_table: u64,
    gdn_beta_table: u64,
    gdn_beta_s_table: u64,
    d_a_log: u64,
    d_dt_bias: u64,
    b_cur: u64,
    b_qkv: u64,
    b_z: u64,
    b_alpha: u64,
    b_beta: u64,
    b_decay: u64,
    b_beta_s: u64,
    b_conv: u64,
    b_conv_halo: u64,
    d_gdn_hist_pool: u64,
    gdn_hist_res: u64,
    gdn_l2_res: u64,
    done: u64,
    n_row: u64,
) -> GdnPrefillOperands {
    GdnPrefillOperands {
        gdn_qkv_table,
        gdn_qkv_s_table,
        gdn_z_table,
        gdn_z_s_table,
        gdn_alpha_table,
        gdn_alpha_s_table,
        gdn_beta_table,
        gdn_beta_s_table,
        d_a_log,
        d_dt_bias,
        b_cur,
        b_qkv,
        b_z,
        b_alpha,
        b_beta,
        b_decay,
        b_beta_s,
        n_row,
        b_conv_halo,
        b_conv,
        d_gdn_hist_pool,
        gdn_hist_res,
        gdn_l2_res,
        done,
        // W12B-S47: the 47 words this arity cannot carry. `gdn_pre_operands`
        // keeps its 24 parameters so the compiled seam call site
        // (`fused_args.rs:3235`) does not move; a caller that has the step
        // operands wraps them on with [`gdn_step_pre_operands`]. Left at 0 here
        // the WHOLE 47 window is withheld (compose guard, `fill_fused_args_gdn_pre`)
        // and the port takes its own loud path -- `refuse_stamp_pre` at
        // `fused_st_gdn_step.rs:833` plus the NaN poison of its `out` tile at
        // `:843` -- so this is a withheld window, never a zero-filled operand
        // word (F5), and no word below is stamped 0 to keep a stage alive.
        //
        // DELETED as of WAVE13 §1.4: the `b_qs: 0, b_ks: 0, b_vs: 0` triple that
        // used to sit here. 47+0/+1/+2 are now derived from `b_qkv`, which this
        // builder already takes, so the projection-only path writes those words
        // from a filled bank instead of zero-filling three operand fields that
        // only ever existed to carry `Batch.qs/ks/vs`.
        d_gdn_state: 0,
        b_gdn_out: 0,
        d_gdn_gamma_table: 0,
        d_gdn_fused_ctr: 0,
        d_gdn_ring: 0,
        gdn_ring_stride: 0,
        gdn_row0: 0,
        pq_cur_e4m3: 0,
        pq_cur_sc: 0,
        pq_flags: 0,
        b_conv_bf16: 0,
        pc_hist_pool: 0,
        b_gdn_wy_scratch: 0,
        b_gdn_out_e4m3: 0,
        b_gdn_out_sc: 0,
        d_pre_sub_done: 0,
        d_pre_sub_grp: 0,
        ps_wy_flags: 0,
    }
}

/// W12B-S47's sibling builder for the `P_GDN_STEP` = 47 words. Same F4 contract
/// as [`gdn_pre_operands`] -- `ops` is this module's own plain-valued struct and
/// every other parameter is a `u64`, so no `&NativeModel`, no stream, no device
/// call, no allocation crosses into it -- and it deliberately does NOT change
/// THAT builder's arity, because the seam at `fused_args.rs:3235` is compiled
/// against 24 arguments today.
///
/// WAVE13 §1.4 / C1 took this builder's leading `b_qs`/`b_ks`/`b_vs` parameters
/// OUT (7 plain values, not 10): the words they filled are the q/k/v fields of
/// the packed row `ops.b_qkv`, which the base builder already passes, so the seam
/// call drops three arguments and gains no way to name an unfilled bank. The
/// DEVICE half moved with it and is on disk (`fused_st_gdn_step.rs:390`
/// `QKV_STRIDE`, walked at `:633-635`); what still has to move is the HOST
/// carrier chain — `PrefillGdnInputs` still declares `b_qs/b_ks/b_vs`
/// (`fused_args.rs:2905-2911`, row ARGS-SEAM), still passes them positionally at
/// `fused_args.rs:3267-3269` (a 8-vs-11 arity break this file cannot fix from
/// inside its own anchor), and `native_engine.rs:17563-17565` (row NE-PREFILL-C)
/// still stamps them, now with `ds(&b.qkv)`.
///
/// `row0` is the chunk's FIRST ROW inside the banks (the eager `t0` row axis),
/// not a position id, and 0 is legal (first chunk of the prompt).
/// `ring`/`ring_stride` are one optional leg: pass `(0, 0)` to leave the ring
/// snapshot OFF, the state a boot without a drafter is in
/// (`d_gdn_ring: None`, `native_engine.rs:4487`). Passing exactly one of them
/// live is a half-wired leg and withholds the whole window
/// ([`GdnPrefillOperands::pre_ring_pair_ok`]).
/// `n_row` is NOT a parameter: 47+13 is the very same row word 43+17 / 44+3 /
/// 45+2 / 46+2 stamp, so it arrives on `ops` and cannot drift.
#[allow(clippy::too_many_arguments)] // base + 7 plain values, one per new word
pub(crate) fn gdn_step_pre_operands(
    ops: GdnPrefillOperands,
    d_gdn_state: u64,
    b_gdn_out: u64,
    d_gdn_gamma_table: u64,
    d_gdn_fused_ctr: u64,
    d_gdn_ring: u64,
    gdn_ring_stride: u64,
    row0: u64,
) -> GdnPrefillOperands {
    GdnPrefillOperands {
        d_gdn_state,
        b_gdn_out,
        d_gdn_gamma_table,
        d_gdn_fused_ctr,
        d_gdn_ring,
        gdn_ring_stride,
        gdn_row0: row0,
        ..ops
    }
}

/// Arm Wide-`W` (`WIDE_W_ABI_CONTRACT.md` §2.2) MXFP8 QKV (`43+25..=27`), 2D conv (`44+4..=5`),
/// and 3-phase WY GDN + `sub_bar_sync` (`47+14..=20`) slots on an existing `GdnPrefillOperands`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gdn_wide_pre_operands(
    ops: GdnPrefillOperands,
    pq_cur_e4m3: u64,
    pq_cur_sc: u64,
    pq_flags: u64,
    b_conv_bf16: u64,
    pc_hist_pool: u64,
    b_gdn_wy_scratch: u64,
    b_gdn_out_e4m3: u64,
    b_gdn_out_sc: u64,
    d_pre_sub_done: u64,
    d_pre_sub_grp: u64,
    ps_wy_flags: u64,
) -> GdnPrefillOperands {
    GdnPrefillOperands {
        pq_cur_e4m3,
        pq_cur_sc,
        pq_flags,
        b_conv_bf16,
        pc_hist_pool,
        b_gdn_wy_scratch,
        b_gdn_out_e4m3,
        b_gdn_out_sc,
        d_pre_sub_done,
        d_pre_sub_grp,
        ps_wy_flags,
        ..ops
    }
}

// ---------------------------------------------------------------------------
// Phase 2 Window 92 (`5888..5900`): Non-Mutating Verify GDN + Rollback/Commit
// ---------------------------------------------------------------------------

/// Verify program width (`VERIFY_W = 8`, matching `fused::VERIFY_W`).
pub(crate) const VERIFY_W: u64 = 8;
/// Standalone GDN pending-replay flush bit passed in `fused_verify(..., aux)`.
pub(crate) const VERIFY_AUX_FLUSH_GDN_ONLY: u64 = 1u64 << 60;
/// Window 92 base word (`92 * ARG_STRIDE = 5888`, matching `fused::VGDN_BASE`).
pub(crate) const VGDN_WORD_START: usize = 92 * ARG_STRIDE;
/// Number of active words in Window 92 (`5888..5901`).
pub(crate) const VGDN_USED: usize = 13;

const _: () = assert!(VGDN_WORD_START == 5888 && VGDN_WORD_START + VGDN_USED <= BLOB_U64);

/// Device pointers and layer strides for Phase 2 non-mutating speculative verify GDN
/// (`p2_11_gdn_rollback.md` §2.2 & §3.7) plus Wave-9 deferred accepted-prefix replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GdnVerifyWindowArgs {
    pub v_qkv_ptr: u64,
    pub v_conv_ptr: u64,
    pub v_decay_ptr: u64,
    pub v_beta_ptr: u64,
    /// Per-layer QKV scratch stride in f32 elements (`VERIFY_ROWS_MAX * 10_240 = 163_840`).
    pub v_qkv_stride: u32,
    /// Per-layer conv scratch stride in f32 elements (`VERIFY_ROWS_MAX * 10_240 = 163_840`).
    pub v_conv_stride: u32,
    /// Per-layer decay/beta scratch stride in f32 elements (`VERIFY_ROWS_MAX * 48 = 768`).
    pub v_stat_stride: u32,
    /// `model.sess[si].hist.device_ptr()`
    pub hist_pool_ptr: u64,
    /// `model.sess[si].gdn.device_ptr()` (BF16 `[36][48][128][128]` u16)
    pub gdn_pool_ptr: u64,
    /// `d_verify_accept_out.device_ptr()` (`u32[2]` `[accepted_drafts, correction_tok]`)
    pub accept_meta_ptr: u64,
    /// Optional Wave-9 per-session `*mut GdnPendingCtrl` (`u64[8] = 64 B`; `0` disables deferred replay).
    pub pending_ctrl_ptr: u64,
}

/// Clear Window 92 (`5888..5901`) to `0` so chunk `fused_prefill` never inherits
/// stale verify GDN strides or defer/skip-write flags from an earlier verify pass.
pub(crate) fn clear_gdn_verify_window(blob: &mut [u64]) {
    assert!(
        blob.len() >= VGDN_WORD_START + VGDN_USED,
        "clear_gdn_verify_window: blob too short ({} < {})",
        blob.len(),
        VGDN_WORD_START + VGDN_USED
    );
    blob[VGDN_WORD_START..VGDN_WORD_START + VGDN_USED].fill(0);
}

/// Populate Window 92 (`5888..5901`) for `fused_verify` (`VGDN_HIST_DEFER = 1`,
/// `VGDN_SKIP_WRITE = 1`, per-layer scratch strides, session commit pools, and `pending_ctrl_ptr`).
pub(crate) fn fill_gdn_verify_window(blob: &mut [u64], a: &GdnVerifyWindowArgs) {
    assert!(
        blob.len() >= VGDN_WORD_START + VGDN_USED,
        "fill_gdn_verify_window: blob too short ({} < {})",
        blob.len(),
        VGDN_WORD_START + VGDN_USED
    );
    blob[VGDN_WORD_START] = a.v_qkv_stride as u64;
    blob[VGDN_WORD_START + 1] = a.v_conv_stride as u64;
    blob[VGDN_WORD_START + 2] = a.v_stat_stride as u64;
    blob[VGDN_WORD_START + 3] = a.hist_pool_ptr;
    blob[VGDN_WORD_START + 4] = a.gdn_pool_ptr;
    blob[VGDN_WORD_START + 5] = a.v_qkv_ptr;
    blob[VGDN_WORD_START + 6] = a.v_conv_ptr;
    blob[VGDN_WORD_START + 7] = a.v_decay_ptr;
    blob[VGDN_WORD_START + 8] = a.v_beta_ptr;
    blob[VGDN_WORD_START + 9] = a.accept_meta_ptr;
    blob[VGDN_WORD_START + 10] = 1; // VGDN_HIST_DEFER
    blob[VGDN_WORD_START + 11] = 1; // VGDN_SKIP_WRITE
    blob[VGDN_WORD_START + 12] = a.pending_ctrl_ptr;
}

/// Populate GDN `[43..=47]` windows at verify width (`VERIFY_W = 8`) plus Window `92`
/// `VGDN_*` verify control scalars.
pub(crate) fn fill_fused_args_gdn_verify(
    blob: &mut [u64; BLOB_U64],
    ops: &GdnPrefillOperands,
    verify: &GdnVerifyWindowArgs,
) {
    if ops.n_row == 0 || ops.n_row > VERIFY_W {
        for sid in PRE_GDN_WINDOW_SIDS {
            pre_window_mut(blob, sid).fill(0);
        }
        clear_gdn_verify_window(blob);
        return;
    }
    fill_fused_args_gdn_pre(blob, ops);
    if ops.pre_stage_armed() {
        set(blob, P_QKV, PQ_PREW, VERIFY_W);
    }
    fill_gdn_verify_window(blob, verify);
}

// ---------------------------------------------------------------------------
// Tests (pure Rust; `cargo test` on a machine with no GPU)
// ---------------------------------------------------------------------------
