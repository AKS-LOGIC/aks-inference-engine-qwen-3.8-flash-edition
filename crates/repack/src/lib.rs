//! Streaming `.aksie -> .aksie` repacker and schema validator for the Wave-8
//! single-path Blackwell `sm_120a` container (`DevelopingDad-opt-v1.aksie`).
//!
//! # Locked Container Schema (Wave-8)
//!
//! - **Target `lm_head.weight`**: native `MXFP8` (`F8_E4M3` `[vocab, hidden]` + `U8`
//!   `UE8M0/32` `lm_head.weight_scale` `[vocab, hidden / 32]`, `head_fp8 = true`).
//! - **All 97 target HC `input_mix_weight_{down,up}`** (`model.language_model.hyper_connection_mixer.*`
//!   and `model.language_model.layers.{0..L}.{attn,mlp}_hyper_connection.*`): native `MXFP8`
//!   (`F8_E4M3` + `U8` `UE8M0/32` `.weight_scale`, `hc_fp8 = true`). `hc_norm.weight` (`F32`)
//!   and `block_inject_weight.weight` (`BF16`) pass through bit-identical.
//! - **Dense trunk** (`linear_attn.{in_proj_qkv,in_proj_z,out_proj,in_proj_a,in_proj_b}`,
//!   `self_attn.{q_proj,k_proj,v_proj,o_proj}`, `self_attn.indexer.index_qk_proj`,
//!   `mlp.shared_expert.{gate_proj,up_proj,down_proj}`): native `MXFP8` (`F8_E4M3` + `U8`
//!   `UE8M0/32`, `trunk_nvfp4 = false`), validated and passed through bit-identical.
//! - **Routed MoE experts** (`NVFP4_TILED` + `E4M3_TILED` + `weight_scale_2` + `input_scale`),
//!   **PLE n-gram table** (`U8` + `F8_E4M3` + `weight_scale_2`), **PLE projs/norms**,
//!   **`embed_tokens.weight`** (`BF16`), **router gates**, **norms/convs**, and
//!   **`model.visual.*`**: bit-identical pass-through.
//! - **Dead `mtp.*` tensors**: dropped completely (0 `mtp.*` tensors in output).
//!
//! # Host Memory Bound (`<= 2 GiB` RSS, `0 B` swap)
//!
//! Input tensors are traversed strictly in ascending file-offset order (`desc.offset`),
//! copied/quantized in bounded `16 MiB` streaming chunks, and evicted immediately via
//! `AksieReader::drop_file_range` (`MADV_DONTNEED` + `POSIX_FADV_DONTNEED`). Output uses
//! an `8 MiB` `BufWriter` with periodic `sync_data()` every `1 GiB` written, keeping peak
//! process RSS well below `256 MiB` across the entire ~105 GB container.

use aks_core::container::{
    AKSIE_MAGIC, ALIGNMENT, AksieMetadata, AksieReader, TensorDescriptor,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Instant;

/// Elements per MXFP8 `UE8M0` scale block (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X`).
pub const MXFP8_GROUP_SIZE: usize = 32;
/// Largest finite `F8_E4M3` (`E4M3FN`) magnitude (`0x7E` / `0xFE`).
pub const E4M3_MAX: f32 = 448.0;
/// `UE8M0` unit scale (`2^(127 - 127) = 1.0`).
pub const UE8M0_UNIT: u8 = 127;

/// Streaming chunk budget for payload copy and BF16 -> MXFP8 quantization (`16 MiB`).
const STREAM_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// Input page-cache eviction batch threshold for small pass-through tensors (`64 MiB`).
const EVICT_BATCH_BYTES: u64 = 64 * 1024 * 1024;
/// Output `BufWriter` capacity (`8 MiB`).
const WRITE_BUF_BYTES: usize = 8 * 1024 * 1024;
/// Output `sync_data` cadence (`1 GiB`) to bound kernel dirty page cache on 0-swap hosts.
const SYNC_CADENCE_BYTES: u64 = 1024 * 1024 * 1024;
/// Minimum acceptable cosine similarity for BF16 -> MXFP8 quantization quality gate.
const MIN_MXFP8_COSINE: f64 = 0.995;

// Compile-time structural invariants on MXFP8 geometry and streaming bounds.
const _: () = assert!(MXFP8_GROUP_SIZE == 32);
const _: () = assert!(ALIGNMENT == 128);
const _: () = assert!(STREAM_CHUNK_BYTES <= 32 * 1024 * 1024);
const _: () = assert!(WRITE_BUF_BYTES <= 16 * 1024 * 1024);

/// Default source container path (`DevelopingDad-plan11-pristine.aksie`).
pub const DEFAULT_SRC_AKSIE: &str = "model-weights/DevelopingDad-plan11-pristine.aksie";
/// Default optimized output container path (`DevelopingDad-opt-v1.aksie`).
pub const DEFAULT_OUT_AKSIE: &str = "model-weights/DevelopingDad-opt-v1.aksie";

// ---------------------------------------------------------------------------
// Tensor classification (Wave-8 locked single-path schema)
// ---------------------------------------------------------------------------

/// Dense trunk weight suffixes that MUST be native `MXFP8` (`F8_E4M3` + `U8` `UE8M0/32`).
const DENSE_TRUNK_WEIGHT_SUFFIXES: [&str; 13] = [
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
];

/// Returns `true` for the target language-model `lm_head.weight`.
#[inline]
pub fn is_target_lm_head(name: &str) -> bool {
    name == "lm_head.weight"
}

/// Returns `true` for all 97 target HyperConnection `input_mix_weight_{down,up}.weight`
/// tensors (`1` head mixer + `48` attn mixers + `48` mlp mixers = `194` weight tensors).
/// Explicitly excludes `mtp.*`, `hc_norm.weight` (`F32`), and `block_inject_weight.weight` (`BF16`).
#[inline]
pub fn is_target_hc_mix_weight(name: &str) -> bool {
    name.starts_with("model.language_model.")
        && (name.ends_with(".input_mix_weight_down.weight")
            || name.ends_with(".input_mix_weight_up.weight"))
}

/// Returns `true` for every dense trunk projection weight that MUST be native `MXFP8`
/// (`trunk_nvfp4 = false`).
#[inline]
pub fn is_dense_trunk_weight(name: &str) -> bool {
    name.starts_with("model.language_model.layers.")
        && DENSE_TRUNK_WEIGHT_SUFFIXES
            .iter()
            .any(|suf| name.ends_with(suf))
}

/// Returns `true` for dead `mtp.*` tensors dropped from Wave-8 containers.
#[inline]
pub fn is_dead_mtp_tensor(name: &str) -> bool {
    name.starts_with("mtp.")
}

/// Scale companion name for a `.weight` tensor (`<name>_scale` -> `...weight_scale`).
#[inline]
pub fn weight_scale_name(weight_name: &str) -> String {
    format!("{weight_name}_scale")
}

// ---------------------------------------------------------------------------
// Exact BF16 -> MXFP8 (`F8_E4M3` + `UE8M0/32`) codec
// Matches `dflash2_runtime::online_mxfp8` and Blackwell `mxf8f6f4` bit-for-bit.
// ---------------------------------------------------------------------------

/// Decode a `UE8M0` scale byte (`2^(s - 127)`).
#[inline]
pub fn ue8m0_to_f32(s: u8) -> f32 {
    if s == 0 {
        f32::from_bits(1u32 << 22)
    } else if s == 0xFF {
        f32::NAN
    } else {
        f32::from_bits((s as u32) << 23)
    }
}

/// Compute the exact `UE8M0` scale byte for an `F8_E4M3` 32-element block given `amax`.
/// Always returns a valid finite code in `1..=254` (`127` for zero/non-finite blocks),
/// never emitting `0` or `0xFF` (`UE8M0_NAN`).
#[inline]
pub fn ue8m0_for_e4m3_amax(amax: f32) -> u8 {
    if amax == 0.0 || !amax.is_finite() {
        UE8M0_UNIT
    } else {
        let scaled = amax * (1.0f32 / E4M3_MAX);
        let exp = scaled.to_bits().wrapping_add(0x007F_FFFF) >> 23;
        exp.clamp(1, 254) as u8
    }
}

/// Compute the exact inverse `UE8M0` scale factor `2^(127 - s)` for `s in 1..=254`.
#[inline]
pub fn ue8m0_inv_scale(s: u8) -> f32 {
    if s >= 254 {
        f32::from_bits(1u32 << 22)
    } else {
        f32::from_bits((254u32 - (s as u32)) << 23)
    }
}

/// Exact round-to-nearest-even `f32 -> F8_E4M3` (`E4M3FN`, no Inf, never emits NaN `0x7F`/`0xFF`;
/// clamps magnitude to `±448.0` -> `0x7E`/`0xFE`), matching Blackwell `cvt.rn.satfinite.e4m3x2.f32`.
#[inline]
pub fn f32_to_e4m3_rne(v: f32) -> u8 {
    if !v.is_finite() {
        return 0u8;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_v = f32::from_bits(bits & 0x7FFF_FFFF);
    if abs_v >= E4M3_MAX {
        return sign | 0x7E;
    }
    if abs_v == 0.0 {
        return sign;
    }
    let abs_bits = abs_v.to_bits();
    let f32_exp = ((abs_bits >> 23) as i32) - 127;
    if f32_exp >= -6 {
        let e4 = (f32_exp + 7) as u32;
        let f32_mant = abs_bits & 0x007F_FFFF;
        let m3 = f32_mant >> 20;
        let rem = f32_mant & 0x000F_FFFF;
        let round_up = rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0);
        let code = (((e4 << 3) | m3) + u32::from(round_up)).min(0x7E);
        sign | (code as u8)
    } else {
        let scaled = abs_v * 512.0f32;
        let n = scaled as u32;
        let frac = scaled - (n as f32);
        let round_up = frac > 0.5 || (frac == 0.5 && (n & 1) != 0);
        let code = n + u32::from(round_up);
        sign | (code as u8)
    }
}

/// Decode a finite `F8_E4M3` (`E4M3FN`) byte back to `f32`.
#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32)
    } else {
        let scale = f32::from_bits(((exp as u32) + 120) << 23);
        sign * scale * (1.0f32 + (mant as f32) * 0.125f32)
    }
}

#[inline]
fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

/// Streaming quantization accuracy accumulator (`f64` dot/norm/error sums).
#[derive(Debug, Clone, Copy, Default)]
pub struct QuantMetrics {
    pub dot: f64,
    pub norm_orig_sq: f64,
    pub norm_rec_sq: f64,
    pub err_sq: f64,
}

impl QuantMetrics {
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.dot += other.dot;
        self.norm_orig_sq += other.norm_orig_sq;
        self.norm_rec_sq += other.norm_rec_sq;
        self.err_sq += other.err_sq;
    }

    pub fn cosine(&self) -> f64 {
        if self.norm_orig_sq == 0.0 && self.norm_rec_sq == 0.0 {
            return 1.0;
        }
        if self.norm_orig_sq == 0.0 || self.norm_rec_sq == 0.0 {
            return 0.0;
        }
        self.dot / (self.norm_orig_sq.sqrt() * self.norm_rec_sq.sqrt())
    }

    pub fn rms_rel(&self) -> f64 {
        if self.norm_orig_sq == 0.0 {
            return 0.0;
        }
        (self.err_sq / self.norm_orig_sq).sqrt()
    }

    pub fn snr_db(&self) -> f64 {
        let r = self.rms_rel();
        if r <= 0.0 {
            f64::INFINITY
        } else {
            -20.0 * r.log10()
        }
    }
}

#[inline]
fn quantize_bf16_single_row(
    bf16_row: &[u8],
    cols: usize,
    out_w: &mut [u8],
    out_s: &mut [u8],
    metrics: &mut QuantMetrics,
) {
    let groups = cols / MXFP8_GROUP_SIZE;
    let mut vals = [0.0f32; MXFP8_GROUP_SIZE];
    for (g, slot_s) in out_s.iter_mut().enumerate().take(groups) {
        let b_off = g * (MXFP8_GROUP_SIZE * 2);
        let w_off = g * MXFP8_GROUP_SIZE;
        let mut amax = 0.0f32;
        for i in 0..MXFP8_GROUP_SIZE {
            let x = bf16_le_to_f32(bf16_row[b_off + i * 2], bf16_row[b_off + i * 2 + 1]);
            let x_fin = if x.is_finite() { x } else { 0.0f32 };
            vals[i] = x_fin;
            let ax = x_fin.abs();
            if ax > amax {
                amax = ax;
            }
        }
        let sb = ue8m0_for_e4m3_amax(amax);
        let inv_s = ue8m0_inv_scale(sb);
        let scale_f = ue8m0_to_f32(sb);
        *slot_s = sb;
        for i in 0..MXFP8_GROUP_SIZE {
            let q = f32_to_e4m3_rne(vals[i] * inv_s);
            out_w[w_off + i] = q;
            let orig = vals[i] as f64;
            let rec = (e4m3_to_f32(q) * scale_f) as f64;
            let diff = rec - orig;
            metrics.dot += orig * rec;
            metrics.norm_orig_sq += orig * orig;
            metrics.norm_rec_sq += rec * rec;
            metrics.err_sq += diff * diff;
        }
    }
}

/// Multi-threaded BF16 -> MXFP8 (`F8_E4M3` + `UE8M0/32`) conversion into caller-owned
/// staging slices (`std::thread::scope`, zero extra heap allocation).
pub fn quantize_bf16_rows_into(
    bf16_raw: &[u8],
    rows: usize,
    cols: usize,
    out_w: &mut [u8],
    out_s: &mut [u8],
) -> Result<QuantMetrics> {
    ensure!(
        cols > 0 && cols.is_multiple_of(MXFP8_GROUP_SIZE),
        "MXFP8 cols={cols} must be a non-zero multiple of {MXFP8_GROUP_SIZE}"
    );
    let groups = cols / MXFP8_GROUP_SIZE;
    let row_bf16_b = cols.checked_mul(2).context("row_bf16_b overflow")?;
    ensure!(
        bf16_raw.len() == rows * row_bf16_b,
        "BF16 input len {} != rows({rows}) * cols({cols}) * 2",
        bf16_raw.len()
    );
    ensure!(
        out_w.len() == rows * cols && out_s.len() == rows * groups,
        "MXFP8 output buffer mismatch: w={} (want {}), s={} (want {})",
        out_w.len(),
        rows * cols,
        out_s.len(),
        rows * groups
    );
    if rows == 0 {
        return Ok(QuantMetrics::default());
    }
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let n_threads = if rows * cols < 65_536 {
        1
    } else {
        max_threads.min(rows.div_ceil(16)).max(1)
    };
    if n_threads <= 1 {
        let mut m = QuantMetrics::default();
        for r in 0..rows {
            quantize_bf16_single_row(
                &bf16_raw[r * row_bf16_b..(r + 1) * row_bf16_b],
                cols,
                &mut out_w[r * cols..(r + 1) * cols],
                &mut out_s[r * groups..(r + 1) * groups],
                &mut m,
            );
        }
        return Ok(m);
    }

    let rows_per_t = rows.div_ceil(n_threads);
    let mut partial = vec![QuantMetrics::default(); n_threads];
    std::thread::scope(|scope| {
        let mut rem_b = bf16_raw;
        let mut rem_w = out_w;
        let mut rem_s = out_s;
        for slot in partial.iter_mut() {
            if rem_w.is_empty() {
                break;
            }
            let take_rows = (rem_w.len() / cols).min(rows_per_t);
            let (b_chunk, b_rest) = rem_b.split_at(take_rows * row_bf16_b);
            let (w_chunk, w_rest) = rem_w.split_at_mut(take_rows * cols);
            let (s_chunk, s_rest) = rem_s.split_at_mut(take_rows * groups);
            rem_b = b_rest;
            rem_w = w_rest;
            rem_s = s_rest;
            scope.spawn(move || {
                let mut local = QuantMetrics::default();
                for r in 0..take_rows {
                    quantize_bf16_single_row(
                        &b_chunk[r * row_bf16_b..(r + 1) * row_bf16_b],
                        cols,
                        &mut w_chunk[r * cols..(r + 1) * cols],
                        &mut s_chunk[r * groups..(r + 1) * groups],
                        &mut local,
                    );
                }
                *slot = local;
            });
        }
    });
    let mut total = QuantMetrics::default();
    for m in partial {
        total.merge(m);
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// Streaming 128-byte aligned `.aksie` writer (bounded RAM + periodic sync)
// ---------------------------------------------------------------------------

struct StreamingAksieWriter {
    out: BufWriter<File>,
    tensors: BTreeMap<String, TensorDescriptor>,
    metadata: AksieMetadata,
    current_offset: u64,
    bytes_since_sync: u64,
}

impl StreamingAksieWriter {
    fn create(path: &Path, metadata: AksieMetadata) -> Result<Self> {
        let file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        let mut out = BufWriter::with_capacity(WRITE_BUF_BYTES, file);
        out.write_all(&[0u8; ALIGNMENT])?;
        Ok(Self {
            out,
            tensors: BTreeMap::new(),
            metadata,
            current_offset: ALIGNMENT as u64,
            bytes_since_sync: ALIGNMENT as u64,
        })
    }

    fn pad_to_alignment(&mut self) -> Result<()> {
        let pad = (ALIGNMENT - (self.current_offset as usize % ALIGNMENT)) % ALIGNMENT;
        if pad > 0 {
            let zeros = [0u8; ALIGNMENT];
            self.out.write_all(&zeros[..pad])?;
            self.current_offset += pad as u64;
            self.bytes_since_sync += pad as u64;
        }
        Ok(())
    }

    fn maybe_sync_dirty_pages(&mut self) -> Result<()> {
        if self.bytes_since_sync >= SYNC_CADENCE_BYTES {
            self.out.flush()?;
            self.out.get_ref().sync_data()?;
            self.bytes_since_sync = 0;
        }
        Ok(())
    }

    fn begin_tensor(&mut self) -> Result<u64> {
        self.pad_to_alignment()?;
        Ok(self.current_offset)
    }

    fn write_chunk(&mut self, bytes: &[u8]) -> Result<()> {
        self.out.write_all(bytes)?;
        let n = bytes.len() as u64;
        self.current_offset += n;
        self.bytes_since_sync += n;
        self.maybe_sync_dirty_pages()?;
        Ok(())
    }

    fn finish_tensor(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        start_offset: u64,
        expected_size: u64,
    ) -> Result<()> {
        let written = self.current_offset - start_offset;
        ensure!(
            written == expected_size,
            "streaming tensor {name}: wrote {written} B != expected {expected_size} B"
        );
        ensure!(
            self.tensors
                .insert(
                    name.clone(),
                    TensorDescriptor {
                        dtype,
                        shape,
                        offset: start_offset,
                        size: written,
                    },
                )
                .is_none(),
            "duplicate output tensor {name}"
        );
        Ok(())
    }

    fn write_tensor(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<()> {
        let off = self.begin_tensor()?;
        self.write_chunk(bytes)?;
        self.finish_tensor(
            name.to_string(),
            dtype.to_string(),
            shape.to_vec(),
            off,
            bytes.len() as u64,
        )
    }

    fn finish(mut self) -> Result<u64> {
        self.pad_to_alignment()?;
        let meta_offset = self.current_offset;
        self.metadata.tensors = self.tensors;
        let meta_json = serde_json::to_vec(&self.metadata)?;
        let meta_len = meta_json.len() as u64;

        self.out.write_all(&meta_json)?;
        self.out.flush()?;
        let mut file = self
            .out
            .into_inner()
            .map_err(|e| anyhow::anyhow!("flush writer before header write: {e}"))?;

        file.seek(SeekFrom::Start(0))?;
        file.write_all(AKSIE_MAGIC)?;
        file.write_all(&meta_offset.to_le_bytes())?;
        file.write_all(&meta_len.to_le_bytes())?;
        file.sync_all()?;

        Ok(meta_offset + meta_len)
    }
}

// ---------------------------------------------------------------------------
// Schema verification (header-only strict Wave-8 gate)
// ---------------------------------------------------------------------------

/// Verified header summary of a Wave-8 optimal `.aksie` container.
#[derive(Debug, Clone)]
pub struct OptV1Audit {
    pub model_name: String,
    pub arch: String,
    pub file_bytes: u64,
    pub tensor_count: usize,
    pub head_fp8: bool,
    pub hc_mixers_fp8: usize,
    pub trunk_mxfp8_weights: usize,
    pub routed_expert_tiled: usize,
    pub ple_ngram_shards: usize,
    pub mtp_tensors: usize,
}

fn validate_mxfp8_pair(
    tensors: &BTreeMap<String, TensorDescriptor>,
    w_name: &str,
    expected_shape: Option<[usize; 2]>,
) -> Result<()> {
    let w = tensors
        .get(w_name)
        .with_context(|| format!("missing MXFP8 weight tensor {w_name}"))?;
    ensure!(
        w.dtype == "F8_E4M3",
        "REFUSED: {w_name} must be F8_E4M3, got {}",
        w.dtype
    );
    ensure!(
        w.shape.len() == 2
            && w.shape[0] > 0
            && w.shape[1] > 0
            && w.shape[1].is_multiple_of(MXFP8_GROUP_SIZE),
        "REFUSED: {w_name} has invalid MXFP8 shape {:?}",
        w.shape
    );
    if let Some(exp) = expected_shape {
        ensure!(
            w.shape.as_slice() == exp,
            "REFUSED: {w_name} shape {:?} != expected {:?}",
            w.shape,
            exp
        );
    }
    let (rows, cols) = (w.shape[0], w.shape[1]);
    let groups = cols / MXFP8_GROUP_SIZE;
    ensure!(
        w.size == (rows * cols) as u64,
        "REFUSED: {w_name} byte size {} != {}x{}",
        w.size,
        rows,
        cols
    );

    let s_name = weight_scale_name(w_name);
    let s = tensors
        .get(&s_name)
        .with_context(|| format!("REFUSED: missing MXFP8 scale tensor {s_name}"))?;
    ensure!(
        s.dtype == "U8",
        "REFUSED: {s_name} must be U8 (UE8M0/32), got {}",
        s.dtype
    );
    ensure!(
        s.shape.as_slice() == [rows, groups],
        "REFUSED: {s_name} shape {:?} != [{rows}, {groups}]",
        s.shape
    );
    ensure!(
        s.size == (rows * groups) as u64,
        "REFUSED: {s_name} byte size {} != {}x{}",
        s.size,
        rows,
        groups
    );
    Ok(())
}

/// Strictly validate an `.aksie` container against the locked Wave-8 single-path schema
/// (`head_fp8 = true`, all `2*L + 1` HC mixers `hc_fp8 = true`, native `MXFP8` dense trunk
/// with `trunk_nvfp4 = false`, pre-tiled `NVFP4_TILED`/`E4M3_TILED` routed experts, PLE
/// n-gram shards, zero `mtp.*`, 128-byte aligned offsets, valid file bounds).
pub fn verify_opt_v1_container(path: &Path) -> Result<OptV1Audit> {
    let reader = AksieReader::open(path)?;
    let meta = &reader.metadata;
    let file_len = reader.mapping_len() as u64;

    ensure!(
        meta.hidden_size > 0 && meta.hidden_size.is_multiple_of(MXFP8_GROUP_SIZE),
        "invalid hidden_size {}",
        meta.hidden_size
    );
    ensure!(meta.num_layers > 0, "invalid num_layers 0");
    ensure!(meta.vocab_size > 0, "invalid vocab_size 0");

    // 1. Global alignment, bounds, and zero dead `mtp.*`.
    let mut mtp_tensors = 0usize;
    let mut trunk_mxfp8_weights = 0usize;
    let mut routed_expert_tiled = 0usize;
    let mut ple_ngram_shards = 0usize;

    for (name, desc) in &meta.tensors {
        ensure!(
            (desc.offset as usize).is_multiple_of(ALIGNMENT),
            "REFUSED: tensor {name} offset {} is not {ALIGNMENT}-byte aligned",
            desc.offset
        );
        let end = desc
            .offset
            .checked_add(desc.size)
            .with_context(|| format!("tensor {name} offset+size overflow"))?;
        ensure!(
            end <= file_len,
            "REFUSED: tensor {name} end {end} exceeds file length {file_len}"
        );
        if is_dead_mtp_tensor(name) {
            mtp_tensors += 1;
        }
        if is_dense_trunk_weight(name) {
            validate_mxfp8_pair(&meta.tensors, name, None)?;
            trunk_mxfp8_weights += 1;
        }
        if name.contains(".mlp.experts.") && name.ends_with(".weight_tiled") {
            ensure!(
                desc.dtype == "NVFP4_TILED",
                "REFUSED: expert {name} must be NVFP4_TILED, got {}",
                desc.dtype
            );
            let base = name.strip_suffix(".weight_tiled").unwrap();
            let s_name = format!("{base}.scale_tiled");
            let s = meta
                .tensors
                .get(&s_name)
                .with_context(|| format!("REFUSED: missing {s_name}"))?;
            ensure!(
                s.dtype == "E4M3_TILED",
                "REFUSED: expert scale {s_name} must be E4M3_TILED, got {}",
                s.dtype
            );
            let s2_name = format!("{base}.weight_scale_2");
            ensure!(
                meta.tensors.contains_key(&s2_name),
                "REFUSED: missing global scale {s2_name}"
            );
            routed_expert_tiled += 1;
        }
        if name.contains("ngram_embedding.shard_") && name.ends_with(".weight") {
            ple_ngram_shards += 1;
        }
    }

    ensure!(
        mtp_tensors == 0,
        "REFUSED: container contains {mtp_tensors} dead mtp.* tensors (Wave-8 requires 0)"
    );

    // 2. Target `lm_head.weight` must be native MXFP8 (`head_fp8 = true`).
    validate_mxfp8_pair(
        &meta.tensors,
        "lm_head.weight",
        Some([meta.vocab_size, meta.hidden_size]),
    )?;

    // 3. Target `embed_tokens.weight` must remain lossless BF16.
    let emb = meta
        .tensors
        .get("model.language_model.embed_tokens.weight")
        .context("REFUSED: missing model.language_model.embed_tokens.weight")?;
    ensure!(
        emb.dtype == "BF16" && emb.shape.as_slice() == [meta.vocab_size, meta.hidden_size],
        "REFUSED: embed_tokens must be BF16 [{}, {}], got {} {:?}",
        meta.vocab_size,
        meta.hidden_size,
        emb.dtype,
        emb.shape
    );

    // 4. All `2 * num_layers + 1` (= 97 for 48 layers) HC mixers must be native MXFP8 (`hc_fp8 = true`).
    let mut hc_mixers = Vec::with_capacity(2 * meta.num_layers + 1);
    hc_mixers.push("model.language_model.hyper_connection_mixer".to_string());
    for l in 0..meta.num_layers {
        hc_mixers.push(format!("model.language_model.layers.{l}.attn_hyper_connection"));
        hc_mixers.push(format!("model.language_model.layers.{l}.mlp_hyper_connection"));
    }
    for prefix in &hc_mixers {
        validate_mxfp8_pair(
            &meta.tensors,
            &format!("{prefix}.input_mix_weight_down.weight"),
            None,
        )?;
        validate_mxfp8_pair(
            &meta.tensors,
            &format!("{prefix}.input_mix_weight_up.weight"),
            None,
        )?;
    }

    // 5. Dense trunk must be 100% MXFP8 (`trunk_nvfp4 = false`).
    ensure!(
        trunk_mxfp8_weights > 0,
        "REFUSED: container has 0 dense trunk MXFP8 weights"
    );
    let expected_experts = meta.num_layers * meta.num_experts * 3;
    ensure!(
        routed_expert_tiled == expected_experts,
        "REFUSED: routed expert count {routed_expert_tiled} != expected {expected_experts}"
    );
    ensure!(
        ple_ngram_shards > 0,
        "REFUSED: container has 0 PLE n-gram shards"
    );

    Ok(OptV1Audit {
        model_name: meta.model_name.clone(),
        arch: meta.arch.clone(),
        file_bytes: file_len,
        tensor_count: meta.tensors.len(),
        head_fp8: true,
        hc_mixers_fp8: hc_mixers.len(),
        trunk_mxfp8_weights,
        routed_expert_tiled,
        ple_ngram_shards,
        mtp_tensors: 0,
    })
}

// ---------------------------------------------------------------------------
// Streaming `.aksie -> .aksie` repacker
// ---------------------------------------------------------------------------

/// Summary returned by [`repack_aksie_opt_v1`].
#[derive(Debug, Clone)]
pub struct RepackSummary {
    pub src_file_bytes: u64,
    pub out_file_bytes: u64,
    pub src_tensors: usize,
    pub out_tensors: usize,
    pub quantized_head: usize,
    pub quantized_hc: usize,
    pub passthrough_tensors: usize,
    pub dropped_mtp_tensors: usize,
    pub dropped_mtp_bytes: u64,
    pub head_metrics: Option<QuantMetrics>,
    pub hc_worst_cosine: f64,
    pub hc_worst_name: String,
    pub hc_worst_rms_rel: f64,
    pub elapsed_secs: f64,
    pub audit: OptV1Audit,
}

fn validate_repack_paths(src: &Path, out: &Path) -> Result<()> {
    ensure!(src.is_file(), "source .aksie does not exist: {}", src.display());
    ensure!(
        src.extension().and_then(|e| e.to_str()) == Some("aksie"),
        "source path must have .aksie extension: {}",
        src.display()
    );
    ensure!(
        out.extension().and_then(|e| e.to_str()) == Some("aksie"),
        "output path must have .aksie extension: {}",
        out.display()
    );
    ensure!(
        src != out,
        "refusing to overwrite source container in-place: {}",
        src.display()
    );
    if out.exists() {
        let c_src = std::fs::canonicalize(src)?;
        let c_out = std::fs::canonicalize(out)?;
        ensure!(
            c_src != c_out,
            "refusing to overwrite source container in-place (same canonical path): {}",
            c_src.display()
        );
    }
    Ok(())
}

fn preflight_validate_source(meta: &AksieMetadata) -> Result<()> {
    ensure!(
        meta.hidden_size > 0 && meta.hidden_size.is_multiple_of(MXFP8_GROUP_SIZE),
        "REFUSED: source hidden_size {} must be a positive multiple of {MXFP8_GROUP_SIZE}",
        meta.hidden_size
    );
    ensure!(meta.num_layers > 0, "REFUSED: source num_layers == 0");
    ensure!(meta.vocab_size > 0, "REFUSED: source vocab_size == 0");

    // Verify target `lm_head.weight` is BF16 (to quantize) or already valid MXFP8.
    let lm = meta
        .tensors
        .get("lm_head.weight")
        .context("REFUSED: source container missing lm_head.weight")?;
    ensure!(
        lm.shape.as_slice() == [meta.vocab_size, meta.hidden_size],
        "REFUSED: lm_head.weight shape {:?} != [{}, {}]",
        lm.shape,
        meta.vocab_size,
        meta.hidden_size
    );
    match lm.dtype.as_str() {
        "BF16" => {
            ensure!(
                !meta.tensors.contains_key("lm_head.weight_scale"),
                "REFUSED: BF16 lm_head.weight unexpectedly already has lm_head.weight_scale"
            );
            ensure!(
                lm.size == (meta.vocab_size * meta.hidden_size * 2) as u64,
                "REFUSED: BF16 lm_head.weight size {} mismatch",
                lm.size
            );
        }
        "F8_E4M3" => validate_mxfp8_pair(
            &meta.tensors,
            "lm_head.weight",
            Some([meta.vocab_size, meta.hidden_size]),
        )?,
        other => bail!("REFUSED: unsupported lm_head.weight dtype {other:?} (expected BF16 or F8_E4M3)"),
    }

    // Verify all 97 target HC mixers exist and are BF16 (to quantize) or already valid MXFP8.
    let mut hc_prefixes = Vec::with_capacity(2 * meta.num_layers + 1);
    hc_prefixes.push("model.language_model.hyper_connection_mixer".to_string());
    for l in 0..meta.num_layers {
        hc_prefixes.push(format!("model.language_model.layers.{l}.attn_hyper_connection"));
        hc_prefixes.push(format!("model.language_model.layers.{l}.mlp_hyper_connection"));
    }
    for prefix in &hc_prefixes {
        for side in ["input_mix_weight_down.weight", "input_mix_weight_up.weight"] {
            let name = format!("{prefix}.{side}");
            let d = meta
                .tensors
                .get(&name)
                .with_context(|| format!("REFUSED: missing target HC tensor {name}"))?;
            ensure!(
                d.shape.len() == 2
                    && d.shape[0] > 0
                    && d.shape[1] > 0
                    && d.shape[1].is_multiple_of(MXFP8_GROUP_SIZE),
                "REFUSED: HC tensor {name} shape {:?} incompatible with MXFP8 group {MXFP8_GROUP_SIZE}",
                d.shape
            );
            match d.dtype.as_str() {
                "BF16" => {
                    let s_name = weight_scale_name(&name);
                    ensure!(
                        !meta.tensors.contains_key(&s_name),
                        "REFUSED: BF16 HC tensor {name} unexpectedly already has {s_name}"
                    );
                    ensure!(
                        d.size == (d.shape[0] * d.shape[1] * 2) as u64,
                        "REFUSED: BF16 HC tensor {name} byte size {} mismatch",
                        d.size
                    );
                }
                "F8_E4M3" => validate_mxfp8_pair(&meta.tensors, &name, None)?,
                other => bail!("REFUSED: unsupported HC tensor {name} dtype {other:?}"),
            }
        }
    }

    // Verify EVERY dense trunk weight is ALREADY native MXFP8 (`trunk_nvfp4 = false`).
    let mut trunk_count = 0usize;
    for name in meta.tensors.keys() {
        if is_dense_trunk_weight(name) {
            validate_mxfp8_pair(&meta.tensors, name, None)?;
            trunk_count += 1;
        }
    }
    ensure!(
        trunk_count > 0,
        "REFUSED: source container has 0 dense trunk MXFP8 weights"
    );

    Ok(())
}

/// Stream-repack `src` (`.aksie`) -> `out` (`.aksie`) into the locked Wave-8 single-path
/// schema (`head_fp8 = true`, `hc_fp8 = true`, native `MXFP8` trunk, bit-identical routed
/// experts + PLE + norms + vision, zero `mtp.*`), keeping host RSS strictly `<= 2 GiB`.
pub fn repack_aksie_opt_v1(
    src: &Path,
    out: &Path,
    model_name_override: Option<&str>,
) -> Result<RepackSummary> {
    let t0 = Instant::now();
    validate_repack_paths(src, out)?;

    let reader = AksieReader::open(src)?;
    preflight_validate_source(&reader.metadata)?;

    let src_file_bytes = reader.mapping_len() as u64;
    let src_tensors = reader.metadata.tensors.len();

    let mut out_meta = reader.metadata.clone();
    out_meta.tensors = BTreeMap::new();
    if let Some(mn) = model_name_override {
        out_meta.model_name = mn.to_string();
    }

    if let Some(parent) = out.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_out = out.with_extension(format!("aksie.tmp.{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp_out);

    let run_result = (|| -> Result<RepackSummary> {
        let mut writer = StreamingAksieWriter::create(&tmp_out, out_meta)?;

        // Traverse strictly in ascending source file offset so the entire ~105 GB scan
        // is sequential NVMe I/O and contiguous input ranges evict cleanly from page cache.
        let mut ordered: Vec<(&str, &TensorDescriptor)> = reader
            .metadata
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        ordered.sort_unstable_by_key(|(_, d)| d.offset);

        let mut w_stage: Vec<u8> = Vec::new();
        let mut s_all: Vec<u8> = Vec::new();

        let mut quantized_head = 0usize;
        let mut quantized_hc = 0usize;
        let mut passthrough_tensors = 0usize;
        let mut dropped_mtp_tensors = 0usize;
        let mut dropped_mtp_bytes = 0u64;
        let mut head_metrics: Option<QuantMetrics> = None;
        let mut hc_worst_cosine = 1.0f64;
        let mut hc_worst_name = String::new();
        let mut hc_worst_rms_rel = 0.0f64;

        let mut evict_start: u64 = 0;
        let mut evict_end: u64 = 0;
        let mut progress_bytes: u64 = 0;
        let mut next_report_gb: u64 = 10;

        for (name, desc) in ordered {
            // 1. Drop all dead `mtp.*` tensors.
            if is_dead_mtp_tensor(name) {
                dropped_mtp_tensors += 1;
                dropped_mtp_bytes += desc.size;
                continue;
            }

            let is_head = is_target_lm_head(name);
            let is_hc = is_target_hc_mix_weight(name);

            if (is_head || is_hc) && desc.dtype == "BF16" {
                // Flush any pending small-tensor eviction range before streaming quantization.
                if evict_end > evict_start {
                    reader.drop_file_range(evict_start, evict_end - evict_start)?;
                    evict_start = 0;
                    evict_end = 0;
                }

                let rows = desc.shape[0];
                let cols = desc.shape[1];
                let groups = cols / MXFP8_GROUP_SIZE;
                let row_bf16_b = cols * 2;
                let w_total = (rows * cols) as u64;
                let s_total = rows * groups;
                let src_bytes = reader.tensor_bytes(name)?;

                s_all.resize(s_total, 0);
                let chunk_rows = (STREAM_CHUNK_BYTES / cols).max(1).min(rows);

                let w_off = writer.begin_tensor()?;
                let mut metrics = QuantMetrics::default();
                let mut r0 = 0usize;
                while r0 < rows {
                    let take = (rows - r0).min(chunk_rows);
                    let b_start = r0 * row_bf16_b;
                    let b_len = take * row_bf16_b;
                    let w_len = take * cols;
                    w_stage.resize(w_len, 0);
                    let m = quantize_bf16_rows_into(
                        &src_bytes[b_start..b_start + b_len],
                        take,
                        cols,
                        &mut w_stage[..w_len],
                        &mut s_all[r0 * groups..(r0 + take) * groups],
                    )?;
                    metrics.merge(m);
                    writer.write_chunk(&w_stage[..w_len])?;
                    // Evict just-consumed BF16 input pages immediately.
                    reader.drop_file_range(desc.offset + b_start as u64, b_len as u64)?;
                    r0 += take;
                }
                writer.finish_tensor(
                    name.to_string(),
                    "F8_E4M3".to_string(),
                    vec![rows, cols],
                    w_off,
                    w_total,
                )?;

                // Write companion `U8` (`UE8M0/32`) scale tensor immediately after payload.
                let s_name = weight_scale_name(name);
                writer.write_tensor(&s_name, "U8", &[rows, groups], &s_all[..s_total])?;

                let cos = metrics.cosine();
                let rr = metrics.rms_rel();
                ensure!(
                    cos >= MIN_MXFP8_COSINE && rr.is_finite(),
                    "REFUSED: MXFP8 quantization quality gate failed for {name}: cos={cos:.6} < {MIN_MXFP8_COSINE}, rms_rel={rr:.4}"
                );

                if is_head {
                    quantized_head += 1;
                    head_metrics = Some(metrics);
                    println!(
                        "  [mxfp8] {name}: BF16 {:.1} MB -> MXFP8 {:.1} MB (cos={:.6}, rms_rel={:.4}, snr={:.2} dB)",
                        desc.size as f64 / 1e6,
                        (w_total + s_total as u64) as f64 / 1e6,
                        cos,
                        rr,
                        metrics.snr_db()
                    );
                } else {
                    quantized_hc += 1;
                    if cos < hc_worst_cosine {
                        hc_worst_cosine = cos;
                        hc_worst_name = name.to_string();
                    }
                    if rr > hc_worst_rms_rel {
                        hc_worst_rms_rel = rr;
                    }
                }
                progress_bytes += desc.size;
                continue;
            }

            // 2. Lossless bit-identical pass-through (streaming in 16 MiB chunks for large tensors).
            let src_bytes = reader.tensor_bytes(name)?;
            if src_bytes.len() > STREAM_CHUNK_BYTES {
                if evict_end > evict_start {
                    reader.drop_file_range(evict_start, evict_end - evict_start)?;
                    evict_start = 0;
                    evict_end = 0;
                }
                let off = writer.begin_tensor()?;
                let mut pos = 0usize;
                while pos < src_bytes.len() {
                    let take = (src_bytes.len() - pos).min(STREAM_CHUNK_BYTES);
                    writer.write_chunk(&src_bytes[pos..pos + take])?;
                    reader.drop_file_range(desc.offset + pos as u64, take as u64)?;
                    pos += take;
                }
                writer.finish_tensor(
                    name.to_string(),
                    desc.dtype.clone(),
                    desc.shape.clone(),
                    off,
                    desc.size,
                )?;
            } else {
                writer.write_tensor(name, &desc.dtype, &desc.shape, src_bytes)?;
                let t_end = desc.offset + desc.size;
                if evict_end == 0 {
                    evict_start = desc.offset;
                    evict_end = t_end;
                } else {
                    evict_end = evict_end.max(t_end);
                }
                if evict_end.saturating_sub(evict_start) >= EVICT_BATCH_BYTES {
                    reader.drop_file_range(evict_start, evict_end - evict_start)?;
                    evict_start = 0;
                    evict_end = 0;
                }
            }
            passthrough_tensors += 1;
            progress_bytes += desc.size;

            let gb = progress_bytes / 1_000_000_000;
            if gb >= next_report_gb {
                let dt = t0.elapsed().as_secs_f64().max(1e-6);
                println!(
                    "  [stream] {:.1} / {:.1} GB processed ({:.2} GB/s, pass={}, q_head={}, q_hc={}, drop_mtp={})",
                    progress_bytes as f64 / 1e9,
                    src_file_bytes as f64 / 1e9,
                    (progress_bytes as f64 / 1e9) / dt,
                    passthrough_tensors,
                    quantized_head,
                    quantized_hc,
                    dropped_mtp_tensors,
                );
                next_report_gb = gb + 10;
            }
        }

        if evict_end > evict_start {
            reader.drop_file_range(evict_start, evict_end - evict_start)?;
        }
        drop(w_stage);
        drop(s_all);

        let out_file_bytes = writer.finish()?;
        drop(reader);

        // Strict post-write header & schema verification BEFORE atomic rename.
        let audit = verify_opt_v1_container(&tmp_out)?;
        ensure!(
            audit.file_bytes == out_file_bytes,
            "verified file_bytes {} != writer total {out_file_bytes}",
            audit.file_bytes
        );

        std::fs::rename(&tmp_out, out)
            .with_context(|| format!("atomic rename {} -> {}", tmp_out.display(), out.display()))?;

        let elapsed_secs = t0.elapsed().as_secs_f64();
        Ok(RepackSummary {
            src_file_bytes,
            out_file_bytes,
            src_tensors,
            out_tensors: audit.tensor_count,
            quantized_head,
            quantized_hc,
            passthrough_tensors,
            dropped_mtp_tensors,
            dropped_mtp_bytes,
            head_metrics,
            hc_worst_cosine,
            hc_worst_name,
            hc_worst_rms_rel,
            elapsed_secs,
            audit,
        })
    })();

    if run_result.is_err() {
        let _ = std::fs::remove_file(&tmp_out);
    }
    run_result
}
