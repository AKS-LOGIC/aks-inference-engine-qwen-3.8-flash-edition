//! Wave-8 single-path Blackwell `sm_120a` weight-format registry.
//!
//! Zero dependencies (`std` only, `#![forbid(unsafe_code)]`) so host loaders,
//! offline repackers, and device kernels share one canonical descriptor table.
//!
//! # Locked Container Schema (`DevelopingDad-opt-v1.aksie`)
//!
//! | family | payload | scale | block | global scale | layout | container labels | Blackwell MMA |
//! |---|---|---|---|---|---|---|---|
//! | `MXFP8` (dense trunk, `lm_head`, 97 HC `input_mix_weight_{down,up}`) | `E4M3` | `UE8M0` | 32 | absent | `RowMajor` | `F8_E4M3` + `U8` | `kind::mxf8f6f4` (`QMMA.SF.16832`) |
//! | `EXPERTS` (routed MoE) | `E2M1` (2/B) | `E4M3` | 16 | required | `Tiled64x64` | `NVFP4_TILED` + `E4M3_TILED` | `kind::mxf4nvf4` (`OMMA.SF.16864`) |
//! | `PLE` (n-gram table, host HMM) | `E2M1` (2/B) | `E4M3` | 16 | absent | `RowMajor` | `U8` + `F8_E4M3` | gathered (not GEMM'd) |
//! | `BF16` (embed, router, inject, convs, norms) | `BF16` | none | 0 | absent | `RowMajor` | `BF16` | BF16 TC / direct |
//!
//! All retired fallback paths — mislabeled `MXFP4` (`NVFP4`+`U8`) trunks, scalar SIMT
//! GEMV fallbacks, and lossy `UE8M0 -> E4M3` scale transcodes — are removed and
//! explicitly refused.

#![forbid(unsafe_code)]

use std::fmt;

// ---------------------------------------------------------------------------
// Dtypes
// ---------------------------------------------------------------------------

/// Payload dtype of a weight or activation tensor, in *logical* elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataDtype {
    /// FP4 E2M1, two nibbles per byte (low nibble first).
    E2m1Packed,
    /// FP8 E4M3FN, one byte per element.
    E4m3,
    /// bfloat16, two bytes per element.
    Bf16,
    /// IEEE single-precision float (F32 HC/PLE norms, expert global scales).
    F32,
}

impl DataDtype {
    /// Storage bits per logical element.
    pub const fn bits(self) -> u32 {
        match self {
            DataDtype::E2m1Packed => 4,
            DataDtype::E4m3 => 8,
            DataDtype::Bf16 => 16,
            DataDtype::F32 => 32,
        }
    }

    /// Container `dtype` strings accepted for this payload.
    pub const fn container_dtypes(self) -> &'static [&'static str] {
        match self {
            DataDtype::E2m1Packed => &["NVFP4_TILED", "NVFP4", "U8"],
            DataDtype::E4m3 => &["F8_E4M3"],
            DataDtype::Bf16 => &["BF16"],
            DataDtype::F32 => &["F32"],
        }
    }

    /// True for 4-bit E2M1 payloads consumed by `kind::mxf4nvf4`.
    pub const fn is_fp4(self) -> bool {
        matches!(self, DataDtype::E2m1Packed)
    }
}

/// Group-scale dtype. One byte per scale code for every scaled family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleDtype {
    /// No group scale (BF16 / F32).
    None,
    /// `UE8M0`: exponent only, bias 127, `0xFF` = NaN. Stored as `U8`.
    Ue8m0,
    /// `E4M3FN` / unsigned `UE4M3` (`< 0x80`), bias 7, `0x7F`/`0xFF` = NaN.
    E4m3,
}

impl ScaleDtype {
    /// Bits per scale code (`0` when unscaled).
    pub const fn bits(self) -> u32 {
        match self {
            ScaleDtype::None => 0,
            ScaleDtype::Ue8m0 | ScaleDtype::E4m3 => 8,
        }
    }

    /// Container `dtype` strings accepted for this scale.
    pub const fn container_dtypes(self) -> &'static [&'static str] {
        match self {
            ScaleDtype::None => &[""],
            ScaleDtype::Ue8m0 => &["U8", "UE8M0"],
            ScaleDtype::E4m3 => &["F8_E4M3", "E4M3", "E4M3_TILED"],
        }
    }

    /// PTX `block_scale` scale-vector type selector, or `None` for unscaled operands.
    pub const fn mma_scale_vec(self) -> Option<&'static str> {
        match self {
            ScaleDtype::None => None,
            ScaleDtype::Ue8m0 => Some("ue8m0"),
            ScaleDtype::E4m3 => Some("ue4m3"),
        }
    }

    /// Scale byte patterns that decode to NaN and are refused at load time.
    pub const fn nan_codes(self) -> &'static [u8] {
        match self {
            ScaleDtype::None => &[],
            ScaleDtype::Ue8m0 => &[0xFF],
            ScaleDtype::E4m3 => &[0x7F, 0xFF],
        }
    }
}

/// Whether a per-tensor global FP32 scale (`weight_scale_2`) must accompany the blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalScale {
    /// Block scales are complete on their own (`MXFP8`, `BF16`, `PLE`).
    Absent,
    /// `weight_scale_2` is mandatory (routed `NVFP4` experts).
    Required,
}

/// Storage permutation of payload and scales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Layout {
    /// Payload `[rows, k]` (packed) and scales `[rows, k / block]`, both row-major.
    RowMajor,
    /// Routed expert arena: `64 x 64` tiles (`2048 B` payload + `256 B` E4M3 scales per tile).
    Tiled64x64,
}

impl Layout {
    pub const fn name(self) -> &'static str {
        match self {
            Layout::RowMajor => "row-major",
            Layout::Tiled64x64 => "tiled-64x64",
        }
    }
}

// ---------------------------------------------------------------------------
// Descriptors (locked Wave-8 registry)
// ---------------------------------------------------------------------------

/// Canonical tensor family in `DevelopingDad-opt-v1.aksie`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// Native MXFP8: dense trunk, target `lm_head`, and all 97 HC `input_mix_weight_{down,up}`.
    Mxfp8,
    /// Routed MoE experts: true pre-tiled NVFP4 with mandatory `weight_scale_2`.
    Experts,
    /// PLE n-gram table rows: row-major NVFP4 gathered from host-RAM HMM.
    Ple,
    /// Unquantized BF16: embeddings, router gate, HC `block_inject`, conv1d, norms.
    Bf16,
}

impl Family {
    pub const fn name(self) -> &'static str {
        match self {
            Family::Mxfp8 => "mxfp8",
            Family::Experts => "experts",
            Family::Ple => "ple",
            Family::Bf16 => "bf16",
        }
    }

    pub const fn desc(self) -> &'static WeightDesc {
        match self {
            Family::Mxfp8 => &MXFP8,
            Family::Experts => &EXPERTS,
            Family::Ple => &PLE,
            Family::Bf16 => &BF16,
        }
    }
}

/// Canonical weight family descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightDesc {
    pub family: Family,
    pub data: DataDtype,
    pub scale: ScaleDtype,
    pub block: usize,
    pub global_scale: GlobalScale,
    pub layout: Layout,
    pub label: &'static str,
}

/// Native MXFP8: `F8_E4M3` payload + `U8` (`UE8M0`) per 32 (dense trunk, `lm_head`, 97 HC mixers).
pub const MXFP8: WeightDesc = WeightDesc {
    family: Family::Mxfp8,
    data: DataDtype::E4m3,
    scale: ScaleDtype::Ue8m0,
    block: 32,
    global_scale: GlobalScale::Absent,
    layout: Layout::RowMajor,
    label: "F8_E4M3",
};

/// Routed MoE experts: `E2M1` + `E4M3` per 16 (`NVFP4_TILED` / `E4M3_TILED`), `64x64` tiled,
/// global `weight_scale_2` required.
pub const EXPERTS: WeightDesc = WeightDesc {
    family: Family::Experts,
    data: DataDtype::E2m1Packed,
    scale: ScaleDtype::E4m3,
    block: 16,
    global_scale: GlobalScale::Required,
    layout: Layout::Tiled64x64,
    label: "NVFP4_TILED",
};

/// PLE n-gram rows: `160` logical values = `80 B` `U8` packed E2M1 + `10 B` `F8_E4M3` scales (`90 B/row`).
pub const PLE: WeightDesc = WeightDesc {
    family: Family::Ple,
    data: DataDtype::E2m1Packed,
    scale: ScaleDtype::E4m3,
    block: 16,
    global_scale: GlobalScale::Absent,
    layout: Layout::RowMajor,
    label: "U8",
};

/// Unquantized BF16: no group scale, no global scale.
pub const BF16: WeightDesc = WeightDesc {
    family: Family::Bf16,
    data: DataDtype::Bf16,
    scale: ScaleDtype::None,
    block: 0,
    global_scale: GlobalScale::Absent,
    layout: Layout::RowMajor,
    label: "BF16",
};

/// Complete Wave-8 weight-format registry.
pub const REGISTRY: &[WeightDesc] = &[MXFP8, EXPERTS, PLE, BF16];

impl WeightDesc {
    pub const fn canonical_name(&self) -> &'static str {
        match (self.data, self.scale, self.block) {
            (DataDtype::E4m3, ScaleDtype::Ue8m0, 32) => "MXFP8",
            (DataDtype::E2m1Packed, ScaleDtype::E4m3, 16) => "NVFP4",
            (DataDtype::Bf16, ScaleDtype::None, _) => "BF16",
            (DataDtype::F32, ScaleDtype::None, _) => "F32",
            _ => "UNKNOWN",
        }
    }

    /// Storage bits per logical element, scale amortized.
    pub fn bpw(&self) -> f64 {
        self.data.bits() as f64
            + if self.block == 0 {
                0.0
            } else {
                self.scale.bits() as f64 / self.block as f64
            }
    }

    /// Payload bytes for `numel` logical elements, or `None` if packing does not divide.
    pub const fn payload_bytes(&self, numel: usize) -> Option<usize> {
        match self.data {
            DataDtype::E2m1Packed => {
                if numel.is_multiple_of(2) {
                    Some(numel / 2)
                } else {
                    None
                }
            }
            DataDtype::E4m3 => Some(numel),
            DataDtype::Bf16 => Some(numel * 2),
            DataDtype::F32 => Some(numel * 4),
        }
    }

    /// Scale codes for `numel` logical elements (`numel / block`), or `None` if indivisible.
    pub const fn scale_len(&self, numel: usize) -> Option<usize> {
        expected_scale_len(numel, self.block)
    }

    /// Scale bytes (one byte per code for all scaled families).
    pub const fn scale_bytes(&self, numel: usize) -> Option<usize> {
        self.scale_len(numel)
    }

    /// Payload + scale bytes for a whole tensor.
    pub const fn total_bytes(&self, numel: usize) -> Option<usize> {
        match (self.payload_bytes(numel), self.scale_bytes(numel)) {
            (Some(p), Some(s)) => Some(p + s),
            _ => None,
        }
    }

    /// Bytes for one row of `k` logical elements.
    pub const fn row_bytes(&self, k: usize) -> Option<usize> {
        self.total_bytes(k)
    }

    pub fn accepts_payload_dtype(&self, dtype: &str) -> bool {
        let d = dtype.trim().to_ascii_uppercase();
        self.data.container_dtypes().iter().any(|s| *s == d)
    }

    pub fn accepts_scale_dtype(&self, dtype: &str) -> bool {
        let d = dtype.trim().to_ascii_uppercase();
        self.scale.container_dtypes().iter().any(|s| *s == d)
    }

    /// Byte offset of logical element `(row, k_elem)` in a `rows x k` tensor.
    pub const fn payload_offset(&self, row: usize, k_elem: usize, k: usize) -> Option<usize> {
        if k_elem >= k || k == 0 {
            return None;
        }
        match self.layout {
            Layout::RowMajor => {
                let bits = self.data.bits() as usize;
                Some((row * k + k_elem) * bits / 8)
            }
            Layout::Tiled64x64 => {
                if !k.is_multiple_of(64) || self.data.bits() != 4 {
                    return None;
                }
                let kc = k / 64;
                let (b, r64) = (row / 64, row % 64);
                let (ck, within) = (k_elem / 64, k_elem % 64);
                Some((b * kc + ck) * 2048 + r64 * 32 + within / 2)
            }
        }
    }

    /// Byte offset of scale group `k_group` for `row` in a `rows x k` tensor.
    pub const fn scale_offset(&self, row: usize, k_group: usize, k: usize) -> Option<usize> {
        if self.block == 0 || k == 0 || !k.is_multiple_of(self.block) {
            return None;
        }
        let groups = k / self.block;
        if k_group >= groups {
            return None;
        }
        match self.layout {
            Layout::RowMajor => Some(row * groups + k_group),
            Layout::Tiled64x64 => {
                if !k.is_multiple_of(64) || self.block != 16 {
                    return None;
                }
                let kc = k / 64;
                let (b, r64) = (row / 64, row % 64);
                let (ck, g) = (k_group / 4, k_group % 4);
                Some((b * kc + ck) * 256 + r64 * 4 + g)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Activations & Blackwell native MMA selection (zero scalar fallback)
// ---------------------------------------------------------------------------

/// Activation operand descriptor (quantized in registers/SMEM directly before MMA).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActDesc {
    pub data: DataDtype,
    pub scale: ScaleDtype,
    pub block: usize,
}

/// NVFP4 A4 activation operand (`e2m1` + `ue4m3/16`) for routed MoE experts.
pub const ACT_NVFP4: ActDesc = ActDesc {
    data: DataDtype::E2m1Packed,
    scale: ScaleDtype::E4m3,
    block: 16,
};

/// MXFP8 activation operand (`e4m3` + `ue8m0/32`) for dense trunk, `lm_head`, and HC.
pub const ACT_MXFP8: ActDesc = ActDesc {
    data: DataDtype::E4m3,
    scale: ScaleDtype::Ue8m0,
    block: 32,
};

/// Native Blackwell `sm_120a` block-scaled MMA instruction kind.
/// There is NO scalar fallback variant: operand mismatches are hard errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeOp {
    /// `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X`
    /// (SASS `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`).
    Mxf4NvF4,
    /// `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X`
    /// (SASS `QMMA.SF.16832.F32.E4M3.E4M3.E8`).
    Mxf8F6F4,
}

impl NativeOp {
    pub const fn ptx_kind(self) -> &'static str {
        match self {
            NativeOp::Mxf4NvF4 => "mxf4nvf4",
            NativeOp::Mxf8F6F4 => "mxf8f6f4",
        }
    }

    pub const fn scale_vec(self) -> &'static str {
        match self {
            NativeOp::Mxf4NvF4 => "4X",
            NativeOp::Mxf8F6F4 => "1X",
        }
    }
}

/// Select the exact Blackwell block-scaled MMA instruction, or refuse if the
/// `(weight, activation)` pair has no native block-scaled tensor-core kind.
pub const fn native_sel(weight: &WeightDesc, act: &ActDesc) -> Option<NativeOp> {
    if weight.block == 0 || weight.block != act.block {
        return None;
    }
    match (weight.data, weight.scale, weight.block, act.data, act.scale) {
        (
            DataDtype::E2m1Packed,
            ScaleDtype::E4m3,
            16,
            DataDtype::E2m1Packed,
            ScaleDtype::E4m3,
        ) => Some(NativeOp::Mxf4NvF4),
        (DataDtype::E4m3, ScaleDtype::Ue8m0, 32, DataDtype::E4m3, ScaleDtype::Ue8m0) => {
            Some(NativeOp::Mxf8F6F4)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Mirrored codecs (OCP MX / E4M3FN)
// ---------------------------------------------------------------------------

/// `UE8M0` NaN (PTX reserves `0xFF`).
pub const UE8M0_NAN: u8 = 0xFF;
/// `E4M3FN` NaN patterns (`S.1111.111`).
pub const E4M3_NAN: [u8; 2] = [0x7F, 0xFF];

/// `UE8M0 -> f32`: `2^(code - 127)`, `0` = `2^-127`, `0xFF` = `NaN`.
pub fn ue8m0_to_f32(code: u8) -> f32 {
    if code == UE8M0_NAN {
        return f32::NAN;
    }
    if code == 0 {
        return f32::from_bits(1u32 << 22);
    }
    f32::from_bits((code as u32) << 23)
}

/// `E4M3FN -> f32` (bias 7, `0x7F`/`0xFF` -> `NaN`).
pub fn e4m3_to_f32(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
    let e = (b >> 3) & 0x0f;
    let m = b & 0x07;
    let v = if e == 0 {
        (m as f32 / 8.0) * 2f32.powi(-6)
    } else if e == 15 && m == 7 {
        return f32::NAN;
    } else {
        (1.0 + m as f32 / 8.0) * 2f32.powi(e as i32 - 7)
    };
    s * v
}

// ---------------------------------------------------------------------------
// Loader-side strict validation
// ---------------------------------------------------------------------------

/// Descriptor / tensor mismatch refused by the loader or container validator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DescError {
    UnknownLabel { label: String },
    RetiredFormat { label: String, why: &'static str },
    LabelConflict { label: String, evidence: String },
    BadShape { numel: usize, block: usize },
    RowNotDivisible { k: usize, block: usize },
    BadTile { rows: usize, k: usize },
    PayloadDtype { expected: String, got: String },
    PayloadLen { expected: usize, got: usize },
    ScaleDtype { expected: String, got: String },
    ScaleLen { expected: usize, got: usize },
    GlobalScaleMissing { family: &'static str },
    NanScale { code: u8, count: usize },
}

impl fmt::Display for DescError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DescError::UnknownLabel { label } => write!(f, "unknown container label {label:?}"),
            DescError::RetiredFormat { label, why } => {
                write!(f, "retired format {label:?}: {why}")
            }
            DescError::LabelConflict { label, evidence } => {
                write!(f, "label {label:?} conflicts with scale evidence: {evidence}")
            }
            DescError::BadShape { numel, block } => {
                write!(f, "numel {numel} is not a positive multiple of block {block}")
            }
            DescError::RowNotDivisible { k, block } => {
                write!(f, "row length k={k} is not a multiple of scale block {block}")
            }
            DescError::BadTile { rows, k } => {
                write!(f, "tiled-64x64 needs rows%64==0 and k%64==0, got {rows}x{k}")
            }
            DescError::PayloadDtype { expected, got } => {
                write!(f, "payload dtype {got:?} not in [{expected}]")
            }
            DescError::PayloadLen { expected, got } => {
                write!(f, "payload length {got} B, expected {expected} B")
            }
            DescError::ScaleDtype { expected, got } => {
                write!(f, "scale dtype {got:?} not in [{expected}]")
            }
            DescError::ScaleLen { expected, got } => {
                write!(f, "scale_len {got}, expected numel/block = {expected}")
            }
            DescError::GlobalScaleMissing { family } => {
                write!(f, "{family} requires weight_scale_2 (global scale) and it is absent")
            }
            DescError::NanScale { code, count } => {
                write!(f, "NaN scale code 0x{code:02x} occurs {count} time(s)")
            }
        }
    }
}

impl std::error::Error for DescError {}

pub const fn expected_scale_len(numel: usize, block: usize) -> Option<usize> {
    if block == 0 {
        return Some(0);
    }
    if !numel.is_multiple_of(block) {
        None
    } else {
        Some(numel / block)
    }
}

pub fn validate_scale_len(
    desc: &WeightDesc,
    numel: usize,
    scale_len: usize,
) -> Result<(), DescError> {
    match desc.scale_len(numel) {
        Some(want) if want == scale_len => Ok(()),
        Some(want) => Err(DescError::ScaleLen {
            expected: want,
            got: scale_len,
        }),
        None => Err(DescError::BadShape {
            numel,
            block: desc.block,
        }),
    }
}

pub fn validate_scale_dtype(desc: &WeightDesc, container_dtype: &str) -> Result<(), DescError> {
    if desc.accepts_scale_dtype(container_dtype) {
        Ok(())
    } else {
        Err(DescError::ScaleDtype {
            expected: desc.scale.container_dtypes().join("|"),
            got: container_dtype.to_string(),
        })
    }
}

pub fn validate_payload_dtype(desc: &WeightDesc, container_dtype: &str) -> Result<(), DescError> {
    if desc.accepts_payload_dtype(container_dtype) {
        Ok(())
    } else {
        Err(DescError::PayloadDtype {
            expected: desc.data.container_dtypes().join("|"),
            got: container_dtype.to_string(),
        })
    }
}

pub fn validate_payload_len(
    desc: &WeightDesc,
    numel: usize,
    payload_len: usize,
) -> Result<(), DescError> {
    match desc.payload_bytes(numel) {
        Some(want) if want == payload_len => Ok(()),
        Some(want) => Err(DescError::PayloadLen {
            expected: want,
            got: payload_len,
        }),
        None => Err(DescError::BadShape {
            numel,
            block: desc.block,
        }),
    }
}

pub fn validate_global_scale(desc: &WeightDesc, present: bool) -> Result<(), DescError> {
    if desc.global_scale == GlobalScale::Required && !present {
        Err(DescError::GlobalScaleMissing {
            family: desc.family.name(),
        })
    } else {
        Ok(())
    }
}

pub fn audit_scale_codes(desc: &WeightDesc, codes: &[u8]) -> Vec<DescError> {
    let mut out = Vec::new();
    for &nan in desc.scale.nan_codes() {
        let count = codes.iter().filter(|c| **c == nan).count();
        if count > 0 {
            out.push(DescError::NanScale { code: nan, count });
        }
    }
    out
}

/// Borrowed container metadata view for one tensor.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub payload_len: usize,
    pub scale_dtype: &'a str,
    pub scale_len: usize,
    pub has_global_scale: bool,
}

impl TensorView<'_> {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Collect every descriptor mismatch for one tensor.
pub fn audit(desc: &WeightDesc, t: &TensorView<'_>) -> Vec<DescError> {
    let mut errs = Vec::new();
    let numel = t.numel();
    if numel == 0 || (desc.block > 0 && !numel.is_multiple_of(desc.block)) {
        errs.push(DescError::BadShape {
            numel,
            block: desc.block,
        });
    }
    if desc.block > 0 && t.shape.len() >= 2 {
        let (rows, k) = (t.shape[0], t.shape[1]);
        if !k.is_multiple_of(desc.block) {
            errs.push(DescError::RowNotDivisible {
                k,
                block: desc.block,
            });
        }
        if desc.layout == Layout::Tiled64x64 && (!rows.is_multiple_of(64) || !k.is_multiple_of(64)) {
            errs.push(DescError::BadTile { rows, k });
        }
    }
    if let Err(e) = validate_payload_dtype(desc, t.dtype) {
        errs.push(e);
    }
    if let Err(e) = validate_scale_dtype(desc, t.scale_dtype) {
        errs.push(e);
    }
    if numel > 0 && numel.is_multiple_of(desc.block.max(1)) {
        if let Err(e) = validate_payload_len(desc, numel, t.payload_len) {
            errs.push(e);
        }
        if let Err(e) = validate_scale_len(desc, numel, t.scale_len) {
            errs.push(e);
        }
    }
    if let Err(e) = validate_global_scale(desc, t.has_global_scale) {
        errs.push(e);
    }
    errs
}

pub fn validate_tensor(desc: &WeightDesc, t: &TensorView<'_>) -> Result<(), DescError> {
    match audit(desc, t).into_iter().next() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

fn scale_dtype_of(s: &str) -> Option<ScaleDtype> {
    let u = s.trim().to_ascii_uppercase();
    [ScaleDtype::Ue8m0, ScaleDtype::E4m3, ScaleDtype::None]
        .into_iter()
        .find(|d| d.container_dtypes().iter().any(|x| *x == u))
}

/// Strictly reconcile a container label against scale evidence under the Wave-8 schema.
/// Retired `MXFP4` (`NVFP4`/`U8` + `UE8M0/32`) trunks are refused explicitly.
pub fn reconcile_label(
    label: &str,
    scale_dtype: &str,
    block: usize,
) -> Result<&'static WeightDesc, DescError> {
    let l = label.trim().to_ascii_uppercase();
    let sd = scale_dtype_of(scale_dtype);
    let evidence = format!("scale_dtype={scale_dtype:?} block={block}");
    let conflict = || DescError::LabelConflict {
        label: label.to_string(),
        evidence: evidence.clone(),
    };
    match l.as_str() {
        "BF16" => {
            if sd == Some(ScaleDtype::None) && block == 0 {
                Ok(&BF16)
            } else {
                Err(conflict())
            }
        }
        "F8_E4M3" | "MXFP8" => {
            if sd == Some(ScaleDtype::Ue8m0) && block == 32 {
                Ok(&MXFP8)
            } else {
                Err(conflict())
            }
        }
        "NVFP4_TILED" => {
            if sd == Some(ScaleDtype::E4m3) && block == 16 {
                Ok(&EXPERTS)
            } else {
                Err(conflict())
            }
        }
        "NVFP4" | "U8" => match (sd, block) {
            (Some(ScaleDtype::E4m3), 16) => Ok(&PLE),
            (Some(ScaleDtype::Ue8m0), 32) => Err(DescError::RetiredFormat {
                label: label.to_string(),
                why: "MXFP4 (e2m1 + UE8M0/32) trunk_nvfp4 is retired in Wave-8; repack dense trunk/head/HC to native MXFP8 (F8_E4M3 + U8)",
            }),
            _ => Err(conflict()),
        },
        "MXFP4" => Err(DescError::RetiredFormat {
            label: label.to_string(),
            why: "MXFP4 trunk is retired in Wave-8; use native MXFP8 (F8_E4M3 + U8)",
        }),
        _ => Err(DescError::UnknownLabel {
            label: label.to_string(),
        }),
    }
}

// ---------------------------------------------------------------------------
// Compile-time invariants (replacing redundant example-based unit tests)
// ---------------------------------------------------------------------------

const _: () = {
    // Registry completeness and family -> desc bijection.
    assert!(REGISTRY.len() == 4);
    assert!(matches!(Family::Mxfp8.desc().family, Family::Mxfp8));
    assert!(matches!(Family::Experts.desc().family, Family::Experts));
    assert!(matches!(Family::Ple.desc().family, Family::Ple));
    assert!(matches!(Family::Bf16.desc().family, Family::Bf16));

    // Exact block / payload / scale geometry for every Wave-8 family.
    assert!(matches!(MXFP8.payload_bytes(248_320 * 2560), Some(635_699_200)));
    assert!(matches!(MXFP8.scale_len(248_320 * 2560), Some(19_865_600)));
    assert!(MXFP8.scale_len(31).is_none());

    assert!(matches!(EXPERTS.payload_bytes(640 * 2560), Some(819_200)));
    assert!(matches!(EXPERTS.scale_len(640 * 2560), Some(102_400)));
    assert!(matches!(EXPERTS.global_scale, GlobalScale::Required));
    assert!(EXPERTS.scale_len(17).is_none());

    assert!(matches!(PLE.row_bytes(160), Some(90)));
    assert!(matches!(PLE.payload_bytes(160), Some(80)));
    assert!(matches!(PLE.scale_len(160), Some(10)));

    assert!(matches!(BF16.payload_bytes(2560), Some(5120)));
    assert!(matches!(BF16.scale_len(2560), Some(0)));

    // Expert 64x64 tile offset bijection spot-checks (matches `nvfp4_row_dot` arithmetic).
    assert!(matches!(EXPERTS.payload_offset(0, 0, 2560), Some(0)));
    assert!(matches!(EXPERTS.payload_offset(64, 0, 2560), Some(v) if v == 40 * 2048));
    assert!(matches!(EXPERTS.scale_offset(64, 0, 2560), Some(v) if v == 40 * 256));
    assert!(EXPERTS.scale_offset(0, 160, 2560).is_none());

    // Blackwell sm_120a native MMA selection: exact matches ONLY, zero scalar fallback.
    assert!(matches!(native_sel(&MXFP8, &ACT_MXFP8), Some(NativeOp::Mxf8F6F4)));
    assert!(matches!(native_sel(&EXPERTS, &ACT_NVFP4), Some(NativeOp::Mxf4NvF4)));
    assert!(native_sel(&MXFP8, &ACT_NVFP4).is_none());
    assert!(native_sel(&EXPERTS, &ACT_MXFP8).is_none());
    assert!(native_sel(&BF16, &ACT_MXFP8).is_none());
    assert!(native_sel(&BF16, &ACT_NVFP4).is_none());
};
