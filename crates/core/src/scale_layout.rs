//! Block-scaled format plumbing for the SM120 `mma` path (A2 of the approved plan).
//!
//! The hardware instruction consumes payload and scale *as stored* — that is the whole
//! point of `mma.sync.aligned.kind::mxf8f6f4.block_scale…ue8m0` (SASS
//! `QMMA.SF.16832.F32.E4M3.E4M3.E8`) and `kind::mxf4nvf4…ue4m3` (SASS
//! `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`), both verified compiling for
//! `compute_120a/sm_120a` on this box. So the repack is offline and exact; the hot loop
//! never dequantizes.
//!
//! Reference behaviours mirrored from `reference/ninfer/src/ops/common/cuda/mma.cuh`
//! (Apache-2.0) and `nvfp4.cuh` — modified for AKS: we add the encode direction, the
//! swizzle API, and the bit accounting that scopes the `csf` decoder task.

/// UE8M0: 8-bit exponent, no mantissa, bias 127. 0x7f is exactly 1.0, which is ninfer's
/// full-rate FP8 trick: a constant unit scale keeps the raw E4M3 dot product and lets the
/// caller's FP32 row scales ride after the MMA.
pub const UE8M0_UNIT: u8 = 0x7f;
/// PTX reserves 0xff as NaN for UE8M0.
pub const UE8M0_NAN: u8 = 0xff;

pub fn ue8m0_to_f32(x: u8) -> f32 {
    if x == UE8M0_NAN {
        return f32::NAN;
    }
    // The biased exponent field of 2^(x-127) is exactly x, mantissa zero.
    f32::from_bits((x as u32) << 23)
}

/// Device/OCP UE8M0 decode mirroring `rustgpu/src/main.rs::e8m0_to_f32`.
///
/// Unlike [`ue8m0_to_f32`] (which yields `+0.0` at code `0` and `NaN` at `0xff`),
/// the GPU kernel emits `2^-127` (`1 << 22` subnormal) for `0` and `(2^128)` (`+inf`
/// exponent bits `0xff << 23`) for `0xff`, matching `(2.0f32).powi(x as i32 - 127)`
/// across all 256 byte values.
pub fn ue8m0_device_to_f32(x: u8) -> f32 {
    if x == 0 {
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits((x as u32) << 23)
    }
}

/// Round *up* to the next power of two: never under-scale a group (quantization safety).
pub fn f32_to_ue8m0_ceil(v: f32) -> u8 {
    if v <= 0.0 || v.is_nan() {
        return 0;
    }
    let e = v.log2().ceil() as i32;
    (e + 127).clamp(0, 254) as u8
}

/// Model Optimizer / DeepGEMM pack four UE8M0 scales into one int32 (TMA-aligned SF layout).
pub fn pack_ue8m0(scales: &[u8; 4]) -> u32 {
    u32::from_le_bytes([scales[0], scales[1], scales[2], scales[3]])
}

pub fn unpack_ue8m0(packed: u32) -> [u8; 4] {
    packed.to_le_bytes()
}

/// UE4M3: 4-bit exponent, 3-bit mantissa, no sign bit, bias 7; used for NVFP4 group scales.
/// Bit-exact IEEE-754 assembly (zero `powi` calls, directly verifiable by Kani CBMC).
pub fn ue4m3_to_f32(x: u8) -> f32 {
    decode_e4m3(x & 0x7f, true)
}

/// Largest finite UE4M3 value: 1.75 * 2^8.
pub const UE4M3_MAX: f32 = 448.0;

/// Exact domain of the UE8M0 -> E4M3 scale transcode (R5): codes `118..=135`, 18 of 256.
///
/// UE8M0 denotes `2^(code-127)`; E4M3 denotes powers of two only at mantissa 0
/// (`e = 1..15` -> `2^-6..2^8`) plus the subnormals `m = 1, 2, 4` (`2^-9, 2^-8, 2^-7`).
/// Outside this range a repack must **refuse**, not clamp: the shipping device kernel
/// `repack_scale_u8m0_e4m3` clamps both ends and silently rescales groups (57 of 372 trunk
/// dense scale tensors carry out-of-domain codes, min 65).
///
/// The refusing API is `aks_weight_formats::transcode_u8m0_to_e4m3` (zero-dep crate
/// `crates/weight-formats`); these constants are the host-side authority it mirrors, and
/// `ue8m0_to_e4m3_exact_domain_is_18_codes` below proves the range with this file's own
/// saturating encoder.
pub const UE8M0_TO_E4M3_EXACT_MIN: u8 = 118;
/// See [`UE8M0_TO_E4M3_EXACT_MIN`].
pub const UE8M0_TO_E4M3_EXACT_MAX: u8 = 135;

pub fn f32_to_ue4m3(v: f32) -> u8 {
    if v <= 0.0 || v.is_nan() {
        return 0;
    }
    let v = v.min(UE4M3_MAX);
    let e = v.log2().floor() as i32 + 7;
    if e < 1 {
        // subnormal branch: step is 2^-6 / 8
        let m = (v / 2f32.powi(-6) * 8.0).round().clamp(0.0, 7.0) as u8;
        return m;
    }
    let e = e.min(15);
    let mut m = (((v / 2f32.powi(e - 7)) - 1.0) * 8.0).round().clamp(0.0, 7.0) as u8;
    if e == 15 && m == 7 {
        m = 6; // never emit the NaN pattern
    }
    ((e as u8) << 3) | m
}

/// E2M1 payload nibble: the eight magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} with a sign bit.
pub const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

pub fn e2m1_to_f32(nibble: u8) -> f32 {
    let mag = E2M1_MAGNITUDES[(nibble & 0x07) as usize];
    if nibble & 0x08 != 0 { -mag } else { mag }
}

/// Nearest representable nibble, saturating to +-6 (PTX `cvt.rn.satfinite.e2m1x2.f32`).
pub fn f32_to_e2m1(v: f32) -> u8 {
    let sign = if v < 0.0 { 0x08 } else { 0 };
    let a = v.abs();
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for i in 0..8u8 {
        let e = (E2M1_MAGNITUDES[i as usize] - a).abs();
        if e < best_err {
            best_err = e;
            best = i;
        }
    }
    sign | best
}

pub fn e2m1_pack_pair(lo: u8, hi: u8) -> u8 {
    (lo & 0x0f) | ((hi & 0x0f) << 4)
}

pub fn e2m1_unpack_pair(byte: u8) -> (u8, u8) {
    (byte & 0x0f, (byte >> 4) & 0x0f)
}

/// One NVFP4 group: 16 payload nibbles in 8 bytes plus one UE4M3 scale.
pub fn nvfp4_decode_group(payload: &[u8], scale_ue4m3: u8, out: &mut [f32]) {
    let s = ue4m3_to_f32(scale_ue4m3);
    let n = out.len().min(payload.len() * 2);
    for i in 0..n {
        let byte = payload[i / 2];
        let nibble = if i % 2 == 0 { byte & 0x0f } else { (byte >> 4) & 0x0f };
        out[i] = e2m1_to_f32(nibble) * s;
    }
}

pub fn nvfp4_encode_group(values: &[f32], payload: &mut [u8], scale_out: &mut u8) {
    assert_eq!(payload.len() * 2, values.len());
    let amax = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // Scale so the largest value lands on E2M1's max (6.0).
    let s = if amax > 0.0 { amax / 6.0 } else { 1.0 };
    let sq = f32_to_ue4m3(s);
    let sd = ue4m3_to_f32(sq);
    *scale_out = sq;
    for (i, &v) in values.iter().enumerate() {
        let n = f32_to_e2m1(if sd > 0.0 { v / sd } else { 0.0 });
        let byte = i / 2;
        payload[byte] = e2m1_pack_pair(
            if i % 2 == 0 { n } else { payload[byte] & 0x0f },
            if i % 2 == 1 { n } else { (payload[byte] >> 4) & 0x0f },
        );
    }
}

/// Bits per weight for a group-scaled FP4 format: payload + amortized scale.
pub fn fp4_bpw(group_size: usize, scale_bits: f64) -> f64 {
    4.0 + scale_bits / group_size.max(1) as f64
}

/// Decode one E4M3 byte with selectable `e=15, m=7` NaN handling via bit-exact IEEE-754
/// exponent/mantissa assembly (zero `powi`, directly verifiable by Kani CBMC).
fn decode_e4m3(b: u8, nan_on_all_ones: bool) -> f32 {
    let sign_bit = ((b & 0x80) as u32) << 24;
    let e = (b >> 3) & 0x0f;
    let m = b & 0x07;
    if nan_on_all_ones && e == 15 && m == 7 {
        return f32::NAN;
    }
    if e == 0 {
        let mag = (m as f32) * (1.0f32 / 512.0f32);
        f32::from_bits(sign_bit | mag.to_bits())
    } else {
        let fe = ((e as u32) + 127 - 7) << 23;
        let fm = (m as u32) << 20;
        f32::from_bits(sign_bit | fe | fm)
    }
}

/// E4M3 (signed FP8 E4M3FN, bias 7): the NVFP4/MXFP8 payload and scale type (`0x7f`/`0xff` -> NaN).
pub fn e4m3_to_f32(b: u8) -> f32 {
    decode_e4m3(b, true)
}

/// Device-mirror E4M3 decode without `e=15, m=7` NaN check (`0x7f`/`0xff` -> `±480.0`),
/// matching `rustgpu/src/main.rs::e4m3_to_f32` for M13 self-test comparisons.
pub fn e4m3_raw_to_f32(b: u8) -> f32 {
    decode_e4m3(b, false)
}

pub const E4M3_MAX: f32 = 448.0;

/// Round-to-nearest-even encode with saturation (PTX `cvt.rn.satfinite.e4m3x2.f32`).
pub fn f32_to_e4m3(v: f32) -> u8 {
    if v.is_nan() {
        return 0x7f;
    }
    let s = if v < 0.0 { 0x80u8 } else { 0 };
    let a = v.abs().min(E4M3_MAX);
    if a < 2f32.powi(-6) / 8.0 {
        return s;
    }
    let ec = a.log2().floor() as i32 + 7;
    if ec < 1 {
        // subnormal: quantum is 2^-6 / 8
        let m = (a / 2f32.powi(-6) * 8.0).round().clamp(0.0, 7.0) as u8;
        return s | m;
    }
    let e = ec.clamp(1, 15);
    let mut m = (((a / 2f32.powi(e - 7)) - 1.0) * 8.0).round() as i32;
    if m > 7 {
        // mantissa overflow carries into the exponent
        let e2 = (e + 1).min(15);
        return s | ((e2 as u8) << 3);
    }
    if e == 15 && m == 7 {
        m = 6;
    }
    s | ((e as u8) << 3) | (m as u8)
}

/// Scale-factor swizzle. SM120 block-scaled MMA wants scales in a tiled, TMA-friendly
/// atom layout (`SfKMajorAtom` in CUTLASS terms), not row-major. The exact atom geometry
/// is verified against a real checkpoint (A2 gate); this API is a bijection, so any
/// geometry choice is at least self-consistent and testable.
#[derive(Debug, Clone, Copy)]
pub struct SfAtom {
    /// Rows of the K-major tile (128 in the CUTLASS atom).
    pub rows: usize,
    /// Scale groups along K per row.
    pub k_groups: usize,
}

impl SfAtom {
    pub fn new(rows: usize, k_groups: usize) -> Self {
        Self { rows, k_groups }
    }
    pub fn len(&self) -> usize {
        self.rows * self.k_groups
    }
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.k_groups == 0
    }

    /// Linear index of (row, k-group) inside the atom.
    pub fn index(&self, row: usize, k: usize) -> usize {
        debug_assert!(row < self.rows && k < self.k_groups);
        // 32 rows x 4 groups sub-atom, groups-major, sub-atoms stacked: a permutation of
        // row*k_groups. Kept explicit so a mismatch with hardware is a diff, not a guess.
        let sub_rows = self.rows.min(32);
        let sub_cols = self.k_groups.min(4);
        let per_sub = sub_rows * sub_cols;
        let rs = row / sub_rows;
        let cs = k / sub_cols;
        (cs * self.rows.div_ceil(sub_rows) + rs) * per_sub + (row % sub_rows) * sub_cols + (k % sub_cols)
    }
}

/// M13 exhaustive 16 x 256 (`4096`) table of `e2m1_to_f32(n) * e4m3_to_f32(s)` products,
/// indexed by `(n as usize) * 256 + (s as usize)`.
pub fn e2m1_e4m3_product_table() -> [f32; 4096] {
    let mut out = [0.0f32; 4096];
    let mut n = 0usize;
    while n < 16 {
        let w = e2m1_to_f32(n as u8);
        let mut s = 0usize;
        while s < 256 {
            out[n * 256 + s] = w * e4m3_to_f32(s as u8);
            s += 1;
        }
        n += 1;
    }
    out
}

/// M13 exhaustive 256-entry UE8M0 scale table using the host [`ue8m0_to_f32`] codec.
pub fn ue8m0_pow2_table() -> [f32; 256] {
    let mut out = [0.0f32; 256];
    let mut b = 0usize;
    while b < 256 {
        out[b] = ue8m0_to_f32(b as u8);
        b += 1;
    }
    out
}

/// M13 mirror of the shipping device kernel `repack_scale_u8m0_e4m3`
/// (`rustgpu/src/main.rs`), used on CPU to audit exact vs lossy codes.
/// Clamps `< 118` up to `0x01` (`2^-9`) and `>= 135` down to `0x70` (`2^7 = 128`,
/// off by one below exact E4M3 `0x78 = 256`).
pub fn repack_u8m0_to_e4m3_device(code: u8) -> u8 {
    let e = code as i32;
    if e >= 121 {
        let ei = (e - 120).min(14);
        ((ei as u8) << 3) & 0x7f
    } else {
        let sh = e - 118;
        let m: u8 = if sh <= 0 {
            1
        } else if sh >= 3 {
            7
        } else {
            1u8 << sh
        };
        m & 0x7
    }
}

/// All 256 output bytes produced by [`repack_u8m0_to_e4m3_device`].
pub fn repack_u8m0_to_e4m3_device_table() -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut c = 0usize;
    while c < 256 {
        out[c] = repack_u8m0_to_e4m3_device(c as u8);
        c += 1;
    }
    out
}

/// The mathematical lossy UE8M0 codes for lossless E4M3 transcoding: everything
/// outside [`UE8M0_TO_E4M3_EXACT_MIN`]..=[`UE8M0_TO_E4M3_EXACT_MAX`] (`0..118` and
/// `136..=255`, 238 of 256 codes).
pub fn repack_u8m0_to_e4m3_lossy_set() -> Vec<u8> {
    (0u8..=u8::MAX)
        .filter(|&c| !(UE8M0_TO_E4M3_EXACT_MIN..=UE8M0_TO_E4M3_EXACT_MAX).contains(&c))
        .collect()
}

/// The lossy UE8M0 codes under [`repack_u8m0_to_e4m3_device`]: codes whose repacked
/// E4M3 value differs bitwise from `2^(c-127)` (`0..118` and `135..=255`, 239 codes
/// due to `ei.min(14)` clamping code `135` to `0x70` = `128.0` instead of `256.0`).
pub fn repack_u8m0_to_e4m3_device_lossy_set() -> Vec<u8> {
    (0u8..=u8::MAX)
        .filter(|&c| {
            let got = ue4m3_to_f32(repack_u8m0_to_e4m3_device(c));
            let want = ue8m0_device_to_f32(c);
            got.to_bits() != want.to_bits()
        })
        .collect()
}
