//! Host-side binding of DFlash2 drafter weight device pointers into the ONE
//! frozen 6144-word `fused_decode` / `fused_compose` argument blob
//! (`D_BASE = 64 .. D_MAX = 96`, words `4096..6144`).
//!
//! Pure std-only module (no CUDA handle, no `NativeModel`, no `unsafe`):
//! the caller extracts `device_ptr`s once at boot into [`DraftWeightBindings`]
//! and calls [`bind_draft_weights`].
//!
//! Wave-8 single-path drafter contract:
//! - Retired NVFP4 drafter path and retired eager/fallback drafter SIDs
//!   (`65, 66, 70, 71, 72, 74, 76, 78, 80, 82, 84, 86`) are deleted.
//! - DFlash2 loads `model.safetensors`, stream-quantizes `fc` + `5x[q,o,gate,up,down]`
//!   directly into MXFP8 (exposed via `W94_DRAFT_MXFP8_TBL` at word `6073`),
//!   keeps `k/v/conv2/norms` in BF16, and binds all 12 surviving `64..=87` stage
//!   windows here (plus `88..=91` owned by `fused_args_draft.rs`).

use std::sync::OnceLock;

/// u64 slots owned by one stage (`ARG_STRIDE`).
pub(crate) const ARG_STRIDE: usize = 64;
/// Base stage count (`S_QUANT_SHARED = 36`, `S_MAX = 37`).
pub(crate) const S_MAX: usize = 37;
/// First drafter stage id.
pub(crate) const D_BASE: usize = 64;
/// One past the last drafter stage id; sizes the blob.
pub(crate) const D_MAX: usize = 96;
/// Blob length in u64 words: 96 * 64 = 6144 = 48 KiB.
pub(crate) const BLOB_U64: usize = D_MAX * ARG_STRIDE;
/// Blob length in bytes.
pub(crate) const BLOB_BYTES: usize = BLOB_U64 * 8;

/// Layers of the drafter (`DFLASH2_NUM_LAYERS`), the band's row count.
pub(crate) const DRAFT_NUM_LAYERS: usize = 5;
/// Last word a band may ever occupy: the stamp region starts at 56.
/// Baked-geometry region `[48,56)` (eps, hidden, window, dims).
pub(crate) const D_CONST_LO: usize = 48;
/// Per-round stamp words `[56,62]`.
pub(crate) const D_STAMP_LO: usize = 56;
pub(crate) const D_STAMP_HI: usize = 62;
/// Stamp marker word (last stamped round + 1; 0 = never stamped).
pub(crate) const D_MARKER: usize = 63;
/// First drafter id with no stage producer (`92..=95` tail / slab).
pub(crate) const D_UNPRODUCED_LO: usize = 92;
/// Mirror of `D_DRAFT_OUT` (`spec_proposal::FUSED_DRAFT_OUT_SID = 95`).
pub(crate) const D_DRAFT_OUT_SID: usize = D_MAX - 1;

// DFlash2 geometry (mirrors `dflash2_forward.rs`).
pub(crate) const H: usize = 2560;
pub(crate) const Q_DIM: usize = 32 * 128;
pub(crate) const KV_DIM: usize = 8 * 128;
pub(crate) const HEAD_DIM: usize = 128;
pub(crate) const INTER: usize = 7680;
pub(crate) const CONV_P: usize = 640;
pub(crate) const CONV_BASE_ELEMS: usize = 2 * 2 * H;
pub(crate) const NUM_TAPS: usize = 5;
pub(crate) const TAP_BASE_LAYERS: [usize; NUM_TAPS] = [5, 15, 25, 35, 45];
pub(crate) const FEATURE_DIM: usize = NUM_TAPS * H;
pub(crate) const VOCAB: usize = 248_320;
pub(crate) const SELECTOR_RANK: usize = 256;

const _: () = assert!(BLOB_U64 == 6144 && BLOB_BYTES == 49152);
const _: () = assert!(S_MAX * ARG_STRIDE <= D_BASE * ARG_STRIDE);
const _: () = assert!(ARG_STRIDE == 64 && D_CONST_LO + 8 == D_STAMP_LO && D_STAMP_HI + 1 == D_MARKER);
const _: () = assert!(D_MARKER + 1 == ARG_STRIDE && D_UNPRODUCED_LO == 92 && D_DRAFT_OUT_SID == 95);
const _: () = assert!(FEATURE_DIM == 12800 && CONV_P == 640 && Q_DIM == 4096 && KV_DIM == 1024);
const _: () = assert!(NUM_TAPS == DRAFT_NUM_LAYERS && TAP_BASE_LAYERS.len() == 5);
const _: () = assert!(
    H == 2560
        && H / 32 == 80
        && VOCAB == 248_320
        && VOCAB.div_ceil(8) == 31_040
        && VOCAB as u64 * (H as u64 + (H / 32) as u64) == 655_564_800
        && VOCAB as u64 * H as u64 == 635_699_200
);

// ---------------------------------------------------------------------------
// 1. Drafter weight census (single-path, zero NVFP4 scale columns)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum T {
    // layer-blind globals
    Fc,
    HiddenNorm,
    FinalNorm,
    CandidateHiddenProj,
    // per drafter layer 0..4
    InputLayernorm,
    PostAttentionLayernorm,
    QNorm,
    KNorm,
    QProj,
    KProj,
    VProj,
    OProj,
    AttnConvBase,
    AttnConvProj,
    MlpConvBase,
    MlpConvProj,
    GateProj,
    UpProj,
    DownProj,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Shape {
    pub m: usize,
    pub k: usize,
}

/// Census index of a layer-blind tensor in [`DraftWeightBindings::global`].
pub(crate) const GW_FC: usize = 0;
pub(crate) const GW_HIDDEN_NORM: usize = 1;
pub(crate) const GW_NORM: usize = 2;
pub(crate) const GW_CANDIDATE_PROJ: usize = 3;
pub(crate) const GW_PRED_CODEBOOK: usize = 4;
pub(crate) const GW_SUCC_CODEBOOK: usize = 5;
pub(crate) const GW_LEN: usize = 6;

/// Census index of a per-layer tensor in [`DraftWeightBindings::layer`].
pub(crate) const LW_INPUT_NORM: usize = 0;
pub(crate) const LW_POST_NORM: usize = 1;
pub(crate) const LW_Q_NORM: usize = 2;
pub(crate) const LW_K_NORM: usize = 3;
pub(crate) const LW_Q_PROJ: usize = 4;
pub(crate) const LW_K_PROJ: usize = 5;
pub(crate) const LW_V_PROJ: usize = 6;
pub(crate) const LW_O_PROJ: usize = 7;
pub(crate) const LW_ATTN_CONV_BASE: usize = 8;
pub(crate) const LW_ATTN_CONV_PROJ: usize = 9;
pub(crate) const LW_MLP_CONV_BASE: usize = 10;
pub(crate) const LW_MLP_CONV_PROJ: usize = 11;
pub(crate) const LW_GATE_PROJ: usize = 12;
pub(crate) const LW_UP_PROJ: usize = 13;
pub(crate) const LW_DOWN_PROJ: usize = 14;
pub(crate) const LW_LEN: usize = 15;

const _: () = assert!(GW_LEN == 6 && LW_LEN == 15);

impl T {
    pub(crate) fn name(self) -> &'static str {
        use T::*;
        match self {
            Fc => "fc.weight",
            HiddenNorm => "hidden_norm.weight",
            FinalNorm => "norm.weight",
            CandidateHiddenProj => "candidate_selector.hidden_projection.weight",
            InputLayernorm => "layers.{l}.input_layernorm.weight",
            PostAttentionLayernorm => "layers.{l}.post_attention_layernorm.weight",
            QNorm => "layers.{l}.self_attn.q_norm.weight",
            KNorm => "layers.{l}.self_attn.k_norm.weight",
            QProj => "layers.{l}.self_attn.q_proj.weight",
            KProj => "layers.{l}.self_attn.k_proj.weight",
            VProj => "layers.{l}.self_attn.v_proj.weight",
            OProj => "layers.{l}.self_attn.o_proj.weight",
            AttnConvBase => "layers.{l}.attention_conv.base_kernel",
            AttnConvProj => "layers.{l}.attention_conv.kernel_projection.weight",
            MlpConvBase => "layers.{l}.mlp_conv.base_kernel",
            MlpConvProj => "layers.{l}.mlp_conv.kernel_projection.weight",
            GateProj => "layers.{l}.mlp.gate_proj.weight",
            UpProj => "layers.{l}.mlp.up_proj.weight",
            DownProj => "layers.{l}.mlp.down_proj.weight",
        }
    }

    pub(crate) const fn shape(self) -> Shape {
        use T::*;
        match self {
            Fc => Shape {
                m: H,
                k: FEATURE_DIM,
            },
            HiddenNorm | FinalNorm | InputLayernorm | PostAttentionLayernorm => {
                Shape { m: H, k: 1 }
            }
            QNorm | KNorm => Shape { m: HEAD_DIM, k: 1 },
            QProj => Shape { m: Q_DIM, k: H },
            KProj | VProj => Shape { m: KV_DIM, k: H },
            OProj => Shape { m: H, k: Q_DIM },
            AttnConvBase | MlpConvBase => Shape {
                m: CONV_BASE_ELEMS,
                k: 1,
            },
            AttnConvProj | MlpConvProj => Shape { m: CONV_P, k: H },
            GateProj | UpProj => Shape { m: INTER, k: H },
            DownProj => Shape { m: H, k: INTER },
            CandidateHiddenProj => Shape {
                m: SELECTOR_RANK,
                k: H,
            },
        }
    }

    pub(crate) const fn elems(self) -> usize {
        let s = self.shape();
        s.m * s.k
    }

    pub(crate) const fn layer_local(self) -> bool {
        !is_global(self)
    }

    /// True for the 6 weight families stream-quantized directly into MXFP8
    /// (`fc` + 5x`[q, o, gate, up, down]`): 1 B/param payload + 1/32 B/param UE8M0 scale.
    /// All other served tensors (`k/v/conv2/norms`) stay BF16 (2 B/param).
    pub(crate) const fn is_mxfp8_streamed(self) -> bool {
        matches!(
            self,
            T::Fc | T::QProj | T::OProj | T::GateProj | T::UpProj | T::DownProj
        )
    }

    /// Served GPU residency bytes of one instance (MXFP8 payload+scale for streamed linears,
    /// BF16 2 B/param for `k/v/conv2/norms`).
    pub(crate) const fn served_bytes(self) -> usize {
        if self.is_mxfp8_streamed() {
            self.elems() + self.elems() / 32
        } else {
            self.elems() * 2
        }
    }
}

pub(crate) const fn census_index(t: T) -> usize {
    use T::*;
    match t {
        Fc => GW_FC,
        HiddenNorm => GW_HIDDEN_NORM,
        FinalNorm => GW_NORM,
        CandidateHiddenProj => GW_CANDIDATE_PROJ,
        InputLayernorm => LW_INPUT_NORM,
        PostAttentionLayernorm => LW_POST_NORM,
        QNorm => LW_Q_NORM,
        KNorm => LW_K_NORM,
        QProj => LW_Q_PROJ,
        KProj => LW_K_PROJ,
        VProj => LW_V_PROJ,
        OProj => LW_O_PROJ,
        AttnConvBase => LW_ATTN_CONV_BASE,
        AttnConvProj => LW_ATTN_CONV_PROJ,
        MlpConvBase => LW_MLP_CONV_BASE,
        MlpConvProj => LW_MLP_CONV_PROJ,
        GateProj => LW_GATE_PROJ,
        UpProj => LW_UP_PROJ,
        DownProj => LW_DOWN_PROJ,
    }
}

pub(crate) const fn is_global(t: T) -> bool {
    matches!(
        t,
        T::Fc | T::HiddenNorm | T::FinalNorm | T::CandidateHiddenProj
    )
}

// ---------------------------------------------------------------------------
// 2. Surviving stage -> weight columns (strictly the 12 live 64..=87 SIDs)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Wired {
    /// Active served stage in the Wave-8 single-path fused drafter.
    Active,
    /// Optional stage whose weight may be unbound (`candidate_proj`, SID 81).
    Optional,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StageSpec {
    pub sid: usize,
    pub kernel: &'static str,
    pub wired: Wired,
    pub cols: &'static [T],
}

macro_rules! stage {
    ($sid:expr, $k:literal, $w:ident, [$($c:path),*]) => {
        StageSpec {
            sid: $sid,
            kernel: $k,
            wired: Wired::$w,
            cols: &[$($c),*],
        }
    };
}

/// Strictly the 12 surviving `64..=87` drafter stages (the 12 retired NVFP4 and
/// eager fallback SIDs `65, 66, 70, 71, 72, 74, 76, 78, 80, 82, 84, 86` are deleted).
pub(crate) const STAGES: &[StageSpec] = &[
    stage!(64, "dflash2_tap_proj", Active, [T::Fc, T::HiddenNorm]),
    stage!(
        67,
        "dflash2_rmsnorm",
        Active,
        [T::InputLayernorm, T::PostAttentionLayernorm]
    ),
    stage!(68, "dflash2_final_norm", Active, [T::FinalNorm]),
    stage!(
        69,
        "dflash2_conv2_step",
        Active,
        [
            T::AttnConvBase,
            T::AttnConvProj,
            T::MlpConvBase,
            T::MlpConvProj
        ]
    ),
    stage!(73, "dflash2_block_attn_dev", Active, []),
    stage!(
        75,
        "dflash2_qkv_prep_dev",
        Active,
        [T::QProj, T::KProj, T::VProj, T::QNorm, T::KNorm]
    ),
    stage!(77, "dflash2_out_proj", Active, [T::OProj]),
    stage!(
        79,
        "dflash2_mlp_swiglu",
        Active,
        [T::GateProj, T::UpProj, T::DownProj]
    ),
    stage!(
        81,
        "dflash2_candidate_proj",
        Optional,
        [T::CandidateHiddenProj]
    ),
    stage!(83, "dflash2_tap_hc_mean_batch", Active, []),
    stage!(85, "dflash2_extract_stream0", Active, []),
    stage!(
        87,
        "dflash2_kv_prep_bf16",
        Active,
        [T::KProj, T::VProj, T::KNorm]
    ),
];

pub(crate) fn stage_spec(sid: usize) -> Option<&'static StageSpec> {
    STAGES.iter().find(|s| s.sid == sid)
}

// ---------------------------------------------------------------------------
// 3. Slot map and static/stamp partition
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Band {
    None,
    One(u8),
    Runs { base: u8, stride: u8 },
}

pub(crate) const BANDS: &[(usize, Band)] = &[
    (64, Band::Runs { base: 16, stride: 5 }),
    (67, Band::Runs { base: 16, stride: 5 }),
    (68, Band::One(1)),
    (69, Band::Runs { base: 8, stride: 8 }),
    (73, Band::None),
    (75, Band::Runs { base: 16, stride: 5 }),
    (77, Band::Runs { base: 16, stride: 5 }),
    (79, Band::Runs { base: 16, stride: 5 }),
    (81, Band::One(1)),
    (83, Band::None),
    (85, Band::None),
    (87, Band::Runs { base: 5, stride: 5 }),
];

pub(crate) fn band_of(sid: usize) -> Band {
    BANDS
        .iter()
        .find(|(s, _)| *s == sid)
        .map(|(_, b)| *b)
        .unwrap_or(Band::None)
}

pub(crate) fn wslot(sid: usize, col: usize, layer: usize) -> usize {
    match band_of(sid) {
        Band::None => panic!("stage {sid} binds no weights"),
        Band::One(base) => sid * ARG_STRIDE + base as usize,
        Band::Runs { base, stride } => {
            sid * ARG_STRIDE + base as usize + col * stride as usize + layer
        }
    }
}

pub(crate) fn band_words(sid: usize, cols: usize) -> (usize, usize) {
    match band_of(sid) {
        Band::None => (0, 0),
        Band::One(base) => (base as usize, base as usize + cols.min(1)),
        Band::Runs { .. } if cols == 0 => (0, 0),
        Band::Runs { base, stride } => (
            base as usize,
            base as usize + (cols - 1) * stride as usize + DRAFT_NUM_LAYERS,
        ),
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SlotClass {
    Param,
    Const,
    Stamp,
    Marker,
    Weight,
    Reserved,
    Slab,
    Unowned,
}

pub(crate) fn slot_class(sid: usize, slot: usize) -> SlotClass {
    assert!(
        (D_BASE..D_MAX).contains(&sid),
        "not a drafter stage id: {sid}"
    );
    assert!(slot < ARG_STRIDE, "slot {slot} leaves the window");
    if sid == D_DRAFT_OUT_SID && slot < 4 {
        return SlotClass::Slab;
    }
    if sid >= D_UNPRODUCED_LO {
        return SlotClass::Unowned;
    }
    let cols = stage_spec(sid).map_or(0, |s| s.cols.len());
    let (lo, hi) = band_words(sid, cols);
    if slot >= lo && slot < hi {
        return match band_of(sid) {
            Band::One(_) => SlotClass::Weight,
            Band::Runs { base, stride } => {
                let off = slot - base as usize;
                if (off % stride as usize) < DRAFT_NUM_LAYERS && (off / stride as usize) < cols {
                    SlotClass::Weight
                } else {
                    SlotClass::Reserved
                }
            }
            Band::None => SlotClass::Reserved,
        };
    }
    if slot == D_MARKER {
        SlotClass::Marker
    } else if slot >= D_STAMP_LO {
        SlotClass::Stamp
    } else if slot >= D_CONST_LO {
        SlotClass::Const
    } else {
        SlotClass::Param
    }
}

/// Device read-list authority for every surviving drafter stage that binds weight columns.
pub(crate) const PORT_WEIGHT_READS: &[(usize, u8, u8, u8, &str)] = &[
    (64, 16, 5, 2, "fused_st_dq_tap_proj.rs: A_FC_W/A_NORM_W at BASE+16, stride 5"),
    (67, 16, 5, 2, "fused_st_dq_rmsnorm.rs: A_W_BAND at BASE+16, stride 5"),
    (68, 1, 0, 1, "fused_st_dq_final_norm.rs: A_W = BASE+1"),
    (69, 8, 8, 4, "fused_st_dq_conv2_step.rs: 4 conv weight groups at BASE+8, stride 8"),
    (75, 16, 5, 5, "fused_st_dq_qkv_prep_dev.rs: Q,K,V,QN,KN at BASE+16, stride 5"),
    (77, 16, 5, 1, "fused_st_dq_out_proj.rs: OProj at BASE+16, stride 5"),
    (79, 16, 5, 3, "fused_st_dq_mlp_swiglu.rs: Gate,Up,Down at BASE+16, stride 5"),
    (81, 1, 0, 1, "fused_st_dq_candidate_proj.rs: A_HP = BASE+1"),
    (87, 5, 5, 3, "fused_st_dq_kv_prep_bf16.rs: K,V,KNORM at BASE+5, stride 5"),
];

pub(crate) const fn band_has_port_reader(sid: usize) -> bool {
    let mut i = 0;
    while i < PORT_WEIGHT_READS.len() {
        if PORT_WEIGHT_READS[i].0 == sid {
            return true;
        }
        i += 1;
    }
    false
}

pub(crate) const fn unevidenced_band_claims() -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < STAGES.len() {
        if !STAGES[i].cols.is_empty() && !band_has_port_reader(STAGES[i].sid) {
            n += 1;
        }
        i += 1;
    }
    n
}

const _: () = assert!(unevidenced_band_claims() == 0);
const _: () = assert!(STAGES.len() == BANDS.len() && STAGES.len() == 12);

/// Admitted `Band::One(1)` single-word overlap between `fused_args_draft::fill_fused_args_draft`
/// and `bind_draft_weights` (both write the identical pointer).
pub(crate) const HOST42_MOVES_OUT: &[(usize, usize, usize, &str)] = &[
    (68, 1, 2, "final_norm mirror == Band::One(1)"),
    (81, 1, 2, "cand_hidden_proj mirror == Band::One(1)"),
];

/// The 15 served fused draft SIDs (11 in [`STAGES`] + 4 target/head-tail SIDs `88..=91`).
pub(crate) const SERVED_DRAFT_IDS: &[(usize, &str)] = &[
    (64, "draft_ctx_round: `fused_st_dq_tap_proj::run`"),
    (67, "draft_round layer loop: `fused_st_dq_rmsnorm::run`"),
    (68, "draft_round tail: `fused_st_dq_final_norm::run`"),
    (69, "draft_round layer loop: `fused_st_dq_conv2_step::run`"),
    (73, "draft_round layer loop: `fused_st_dq_block_attn_dev::run`"),
    (75, "draft_round layer loop: `fused_st_dq_qkv_prep_dev::run`"),
    (77, "draft_round layer loop: `fused_st_dq_out_proj::run`"),
    (79, "draft_round layer loop: `fused_st_dq_mlp_swiglu::run`"),
    (83, "draft_round tap loop: `fused_st_dq_tap_hc_mean_batch::run`"),
    (85, "draft_round: `fused_st_dq_extract_stream0::run`"),
    (87, "draft_ctx_round: `fused_st_dq_kv_prep_bf16::run`"),
    (88, "draft_round: `fused_st_dq_embed_batch::run`"),
    (89, "draft_round layer loop: `fused_st_dq_vec_add::run`"),
    (90, "draft_round head tail: `fused_st_dq_lm_head::run_logits` + `run`"),
    (91, "draft_round head tail: `fused_st_dq_lm_head::run_down`"),
];

const _: () = assert!(SERVED_DRAFT_IDS.len() == 15);

pub(crate) fn served_by_wired_round(sid: usize) -> bool {
    SERVED_DRAFT_IDS.iter().any(|&(s, _)| s == sid)
}

// ---------------------------------------------------------------------------
// 4. Bindings and the load-time bind
// ---------------------------------------------------------------------------

/// One drafter layer's pointer row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct LayerBindings {
    pub p: [u64; LW_LEN],
}

/// Every drafter weight device address extracted once at load. Zero means absent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct DraftWeightBindings {
    /// Layer-blind tensors, by `GW_*`.
    pub global: [u64; GW_LEN],
    /// Per-layer tensors, `layer[l].p[<LW_*>]`, `l` in `0..5`.
    pub layer: [LayerBindings; DRAFT_NUM_LAYERS],
}

impl Default for DraftWeightBindings {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl DraftWeightBindings {
    pub(crate) fn zeroed() -> Self {
        Self {
            global: [0u64; GW_LEN],
            layer: [LayerBindings { p: [0u64; LW_LEN] }; DRAFT_NUM_LAYERS],
        }
    }

    pub(crate) fn ptr(&self, t: T, layer: usize) -> u64 {
        let s = census_index(t);
        if t.layer_local() {
            self.layer[layer].p[s]
        } else {
            self.global[s]
        }
    }

    pub(crate) fn signature(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for g in self.global {
            h = (h ^ g).wrapping_mul(0x0000_0100_0000_01b3);
        }
        for l in &self.layer {
            for p in l.p {
                h = (h ^ p).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FillReport {
    pub bound_words: u32,
    pub zero_words: u32,
    pub stages_bound: u32,
    pub distinct_addresses: u32,
    pub referenced_bytes: u64,
    pub new_device_bytes: u64,
}

static BOUND_SIGNATURE: OnceLock<u64> = OnceLock::new();

pub(crate) fn bind_draft_weights(
    blob: &mut [u64],
    b: &DraftWeightBindings,
) -> Result<FillReport, String> {
    let sig = b.signature();
    if let Some(prev) = BOUND_SIGNATURE.get() {
        if *prev != sig {
            return Err(
                "fused_args_draft_weights: drafter weights were already bound once at load with \
                 different addresses; a rebind requires a new blob upload"
                    .to_string(),
            );
        }
        return fill_draft_weights_into(blob, b);
    }
    let rep = fill_draft_weights_into(blob, b)?;
    let _ = BOUND_SIGNATURE.set(sig);
    Ok(rep)
}

pub(crate) fn fill_draft_weights_into(
    blob: &mut [u64],
    b: &DraftWeightBindings,
) -> Result<FillReport, String> {
    if blob.len() != BLOB_U64 {
        return Err(format!(
            "fused args blob is {} words, drafter windows [{}, {}) need {BLOB_U64}",
            blob.len(),
            D_BASE * ARG_STRIDE,
            D_MAX * ARG_STRIDE,
        ));
    }
    for s in STAGES {
        let band = band_of(s.sid);
        if matches!(band, Band::None) != s.cols.is_empty() {
            return Err(format!(
                "stage {} ({}) binds {} columns but its band is {:?}",
                s.sid,
                s.kernel,
                s.cols.len(),
                band
            ));
        }
        if matches!(band, Band::One(_)) && s.cols.len() > 1 {
            return Err(format!(
                "stage {} ({}) reads one layer-blind weight word but binds {} columns",
                s.sid,
                s.kernel,
                s.cols.len()
            ));
        }
        if !s.cols.is_empty() && !band_has_port_reader(s.sid) {
            return Err(format!(
                "stage {} ({}) publishes {} weight column(s) with no PORT_WEIGHT_READS row",
                s.sid,
                s.kernel,
                s.cols.len()
            ));
        }
        let hi = band_words(s.sid, s.cols.len()).1;
        if hi > D_STAMP_LO {
            return Err(format!(
                "stage {} band reaches stamp region [56,63]",
                s.sid
            ));
        }
        let optional = s.wired == Wired::Optional;
        for (col, &t) in s.cols.iter().enumerate() {
            for l in 0..DRAFT_NUM_LAYERS {
                let p = b.ptr(t, if t.layer_local() { l } else { 0 });
                let slot = wslot(s.sid, col, l) - s.sid * ARG_STRIDE;
                if p == 0 {
                    if optional {
                        continue;
                    }
                    return Err(format!(
                        "stage {} ({}) publishes {} layer {} at word {}:{}, and the checkpoint \
                         has no address for it — refused, not zero-filled",
                        s.sid,
                        s.kernel,
                        t.name(),
                        l,
                        s.sid,
                        slot
                    ));
                }
            }
        }
    }

    let mut rep = FillReport::default();
    let mut seen: Vec<u64> = Vec::new();

    for s in STAGES {
        let win = &mut blob[s.sid * ARG_STRIDE..s.sid * ARG_STRIDE + ARG_STRIDE];
        let mut stage_has_bound = false;
        for (col, &t) in s.cols.iter().enumerate() {
            for l in 0..DRAFT_NUM_LAYERS {
                let p = b.ptr(t, if t.layer_local() { l } else { 0 });
                let slot = wslot(s.sid, col, l) - s.sid * ARG_STRIDE;
                if p == 0 {
                    win[slot] = 0;
                    continue;
                }
                win[slot] = p;
                rep.bound_words += 1;
                stage_has_bound = true;
                if !seen.contains(&p) {
                    seen.push(p);
                    rep.referenced_bytes += t.served_bytes() as u64;
                }
            }
        }
        if stage_has_bound {
            rep.stages_bound += 1;
        }
    }

    rep.distinct_addresses = seen.len() as u32;
    rep.new_device_bytes = 0;
    Ok(rep)
}
