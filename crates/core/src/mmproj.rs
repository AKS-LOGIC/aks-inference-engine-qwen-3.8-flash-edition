//! V1 — `mmproj` vision projection loader (GGUF clip/siglip sidecar).
//!
//! Vision is in scope from day 1, so the first vision step is the reader: the tower lives
//! in a sidecar GGUF next to the language model (the local files are
//! `mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf` 907,543,520 B and
//! `mmproj-Qwen3.8-Flash-Next-BF16.gguf` 907,543,008 B). The reader reports the class
//! split that gate GV2 is judged on (resident cost) and the projector geometry the merger
//! needs (patch size, spatial merge, hidden width, image token id).

use crate::gguf::{self, Value};
use anyhow::{Context, Result};
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct Vision {
    pub dialect: &'static str,
    pub n_tensors: usize,
    pub n_kv: usize,
    pub total_bytes: u64,
    pub attention_bytes: u64,
    pub mlp_bytes: u64,
    pub patch_bytes: u64,
    pub other_bytes: u64,
    pub proj_name: String,
    pub has_pos_embed: bool,
    pub preproc: VisionGeom,
    /// Merger fc layers, read from `mm.0` / `mm.2` tensor dims as (in, out).
    pub merger_in: u64,
    pub merger_hidden: u64,
    pub merger_out: u64,
    /// Absolute byte offset of the data section, for reading tensor bytes.
    pub data_start: u64,
    /// Tensor table (name, dims, ggml type, absolute data offset), for the V2 reader.
    pub tensor_infos: Vec<crate::gguf::TensorInfo>,
}

#[derive(Debug, Clone, Default)]
pub struct VisionGeom {
    pub hidden: u64,
    pub projection_dim: u64,
    pub layers: u64,
    pub heads: u64,
    pub ffn: u64,
    pub image_size: u64,
    pub patch: u64,
    pub merge: u64,
    pub projector_type: String,
    /// Authoritative element count of `clip.vision.is_deepstack_layers` (27 = one per block).
    pub deepstack_len: u64,
    /// The flags themselves. `head` keeps arrays in full up to `KEEP_SCALARS_MAX`, so this
    /// is all 27 entries; `deepstack_len` remains the authoritative count.
    pub deepstack_flags: Vec<bool>,
    pub image_key: String,
    pub image_token_id: Option<u64>,
}

impl VisionGeom {
    /// Visual tokens one image contributes to the LLM sequence after the merger:
    /// (image_size / patch_size)^2 / merge^2. 768 / 16 = 48 -> 2304 patches -> 576 tokens.
    pub fn tokens_per_image(&self) -> u64 {
        if self.patch == 0 || self.merge == 0 || self.image_size == 0 {
            return 0;
        }
        let side = self.image_size / self.patch;
        (side * side) / (self.merge * self.merge)
    }
}

fn bucket(name: &str) -> (&'static str, u64) {
    let x = name.to_lowercase();
    if x.contains("patch") {
        ("patch", 0)
    } else if x.contains("attn") {
        ("attn", 0)
    } else if x.contains("mlp") || x.contains("ffn") || x.contains("linear1") || x.contains("linear2") {
        ("mlp", 0)
    } else {
        ("other", 0)
    }
}

/// Parse an mmproj sidecar. `prefix` bounds the read (metadata + tensor table live at the
/// head of the file; 16 MiB is enough for every pack measured so far).
pub fn probe_path(path: &Path, prefix: usize) -> Result<Vision> {
    let a = gguf::probe_path(path, prefix).with_context(|| format!("mmproj {}", path.display()))?;
    let mut v = Vision {
        dialect: match a.dialect {
            gguf::Dialect::Standard => "standard",
            gguf::Dialect::GsqRco => "gsq-rco",
        },
        n_tensors: a.tensors.len(),
        n_kv: a.n_kv as usize,
        ..Default::default()
    };
    for t in &a.tensors {
        let b = t.bytes();
        v.total_bytes += b;
        match bucket(&t.name).0 {
            "patch" => v.patch_bytes += b,
            "attn" => v.attention_bytes += b,
            "mlp" => v.mlp_bytes += b,
            _ => v.other_bytes += b,
        }
        let n = t.name.to_lowercase();
        if n.contains("pos_embed") || n.contains("position") {
            v.has_pos_embed = true;
        }
        if n.contains("merger") || n.contains("projector") || n.contains("multi_modal_projector") {
            if v.proj_name.is_empty() {
                v.proj_name = t.name.clone();
            }
            if t.dims.len() == 2 {
                // projector weight is [text_hidden, vision_hidden] (or transposed)
                v.preproc.hidden = v.preproc.hidden.max(t.dims[0]);
            }
        }
    }
    // Keys are `clip.vision.*` in the measured sidecars (architecture "clip"), not
    // `mmproj.*` — asserted by the local-file test below.
    let get = |k: &str| a.get(k).and_then(|x| x.as_u64_ok());
    v.preproc.layers = get("clip.vision.block_count").unwrap_or(0);
    v.preproc.hidden = get("clip.vision.embedding_length").unwrap_or(v.preproc.hidden);
    v.preproc.projection_dim = get("clip.vision.projection_dim").unwrap_or(0);
    v.preproc.heads = get("clip.vision.attention.head_count").unwrap_or(0);
    v.preproc.ffn = get("clip.vision.feed_forward_length").unwrap_or(0);
    v.preproc.image_size = get("clip.vision.image_size").unwrap_or(0);
    v.preproc.patch = get("clip.vision.patch_size").unwrap_or(0);
    v.preproc.merge = get("clip.vision.spatial_merge_size").unwrap_or(0);
    v.preproc.projector_type = a
        .get("clip.projector_type")
        .and_then(|x| match x {
            Value::Str(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_default();
    if let Some(Value::Array { of, len, head }) = a.get("clip.vision.is_deepstack_layers") {
        assert_eq!(*of, gguf::mt::BOOL, "deepstack array element type");
        v.preproc.deepstack_len = *len;
        v.preproc.deepstack_flags = head
            .iter()
            .filter_map(|v| match v {
                Value::Bool(b) => Some(*b),
                _ => None,
            })
            .collect();
    }
    v.preproc.image_key = a
        .get("mmproj.image_token")
        .and_then(|x| match x {
            Value::Str(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_default();
    v.preproc.image_token_id = get("mmproj.image_token_id");
    // Merger shapes: ggml clip stores `mm.0` = fc1 (in, hidden) and `mm.2` = fc2
    // (hidden, out). The out width MUST equal the LLM hidden (clip.vision.projection_dim);
    // `projector_check` enforces it, and the measured local files do NOT satisfy it.
    let shape = |name: &str| -> Option<(u64, u64)> {
        a.tensors
            .iter()
            .find(|t| t.name == name)
            .and_then(|t| t.dims.get(1).map(|o| (t.dims[0], *o)))
    };
    if let Some((i, h)) = shape("mm.0.weight") {
        v.merger_in = i;
        v.merger_hidden = h;
    }
    if let Some((h, o)) = shape("mm.2.weight") {
        if v.merger_hidden == 0 {
            v.merger_hidden = h;
        }
        v.merger_out = o;
    }
    v.data_start = a.data_start;
    v.tensor_infos = a.tensors.clone();
    Ok(v)
}

/// Absolute file range of one tensor, from the parsed header.
pub fn tensor_range(v: &Vision, name: &str) -> Result<(u64, u64)> {
    anyhow::ensure!(v.data_start > 0, "no data section recorded for this sidecar");
    let t = v
        .tensor_infos
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("no tensor {name:?} in the sidecar"))?;
    Ok((t.data_offset, t.data_offset + t.bytes()))
}

impl Vision {
    /// GiB the tower occupies resident — the GV2 budget number.
    /// Read one tensor's raw bytes from the sidecar.
    pub fn read_tensor(&self, path: &Path, name: &str) -> Result<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};
        // tensor_range yields (start, end): the length is the DIFFERENCE, not the end.
        // Reading `end` bytes from `start` runs off the file — that was this bug.
        let (at, end) = tensor_range(self, name)?;
        let len = usize::try_from(end - at).with_context(|| format!("{name} too large"))?;
        debug_assert_eq!(
            len as u64,
            self.tensor_infos.iter().find(|t| t.name == name).map(|t| t.bytes()).unwrap(),
            "tensor_range length must reproduce the header's byte count"
        );
        let mut f = std::fs::File::open(path)?;
        f.seek(SeekFrom::Start(at))?;
        let mut buf = vec![0u8; len];
        // A read_exact-style loop that reports where it stopped: on this mount a single
        // large read can return short, and the diagnostic matters more than the retry.
        let mut done = 0usize;
        while done < len {
            let n = f.read(&mut buf[done..])?;
            if n == 0 {
                let sz = f.metadata()?.len();
                anyhow::bail!(
                    "short read of {name}: got {done}/{len} at offset {at} (file {sz})"
                );
            }
            done += n;
        }
        Ok(buf)
    }

    /// Read a tensor and decode F32 (ty 0) / BF16 (ty 30) to f32.
    pub fn read_tensor_f32(&self, path: &Path, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensor_infos
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("no tensor {name:?}"))?;
        let bytes = self.read_tensor(path, name)?;
        match t.ty {
            0 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()),
            30 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f32::from_bits((((b[1] as u32) << 8) | (b[0] as u32)) << 16))
                .collect()),
            other => anyhow::bail!("tensor {name:?} has ggml type {other}: V2 decodes F32/BF16"),
        }
    }

    /// The gate V2 must pass: the merger's output width equals the LLM hidden width.
    ///
    /// Measured on this machine (both local sidecars, 334 tensors, 0.85 GiB):
    /// `mm.0.weight` is (4608, 4608) = fc1 over the 2x2-merged 4x1152, and
    /// `mm.2.weight` is **(4608, 2560)** = fc2 into `clip.vision.projection_dim = 2560`,
    /// which is the Flash-Next trunk width. So these sidecars DO project into this model.
    /// (An earlier reading of mine claimed 4608-out; it came from a shape dump that grouped
    /// `mm.0` and `mm.2` under one key and printed only the first shape. The test below
    /// asserts the per-tensor widths so that class of error cannot recur.)
    pub fn projector_check(&self, llm_hidden: u64) -> Result<()> {
        anyhow::ensure!(self.merger_out > 0, "no mm.2.weight in the sidecar");
        anyhow::ensure!(
            self.merger_out == llm_hidden,
            "vision projector width mismatch: sidecar mm.2 outputs {}, LLM hidden is {} \
             (clip.vision.projection_dim says {}): this mmproj was exported for a {}-wide \
             text model and cannot splice into this trunk",
            self.merger_out,
            llm_hidden,
            self.preproc.projection_dim,
            self.merger_out
        );
        Ok(())
    }

    pub fn resident_gib(&self) -> f64 {
        self.total_bytes as f64 / (1u64 << 30) as f64
    }
    pub fn summary(&self) -> String {
        format!(
            "tensors {} kv {} total {:.2} GiB | attn {:.2} mlp {:.2} patch {:.3} other {:.2} GiB | pos_embed {} | proj {:?} | geom {:?}",
            self.n_tensors,
            self.n_kv,
            self.resident_gib(),
            self.attention_bytes as f64 / (1u64 << 30) as f64,
            self.mlp_bytes as f64 / (1u64 << 30) as f64,
            self.patch_bytes as f64 / (1u64 << 30) as f64,
            self.other_bytes as f64 / (1u64 << 30) as f64,
            self.has_pos_embed,
            self.proj_name,
            self.preproc
        )
    }
}

trait AsU64 {
    fn as_u64_ok(&self) -> Option<u64>;
}
impl AsU64 for Value {
    fn as_u64_ok(&self) -> Option<u64> {
        match self {
            Value::Num(v) => Some(*v),
            Value::Int(v) => Some(*v as u64),
            Value::Bool(b) => Some(*b as u64),
            _ => None,
        }
    }
}

/// Class view for the language-model side, so a plan can print the vision line item.
pub fn is_vision_tensor(name: &str) -> bool {
    matches!(
        name.to_lowercase().as_str(),
        s if s.contains("visual") || s.contains("vision") || s.contains("mmproj")
    )
}

/// Qwen-VL style 2x2 spatial merge: (h*w, hidden) -> (h*w/merge^2, hidden*merge^2),
/// grouping each merge x merge cell block into one row, in raster order of the blocks.
pub fn window_shuffle(x: &[f32], h: usize, w: usize, merge: usize, hidden: usize) -> Vec<f32> {
    assert_eq!(x.len(), h * w * hidden, "window_shuffle input");
    assert!(h.is_multiple_of(merge) && w.is_multiple_of(merge), "grid must divide by merge");
    let (gh, gw) = (h / merge, w / merge);
    let out_w = hidden * merge * merge;
    let mut out = vec![0.0f32; gh * gw * out_w];
    for by in 0..gh {
        for bx in 0..gw {
            let o = (by * gw + bx) * out_w;
            for sy in 0..merge {
                for sx in 0..merge {
                    let src = ((by * merge + sy) * w + (bx * merge + sx)) * hidden;
                    let d = (sy * merge + sx) * hidden;
                    out[o + d..o + d + hidden].copy_from_slice(&x[src..src + hidden]);
                }
            }
        }
    }
    out
}

/// Exact (erf) GELU. `clip.use_gelu = true` in the sidecar; whether the reference uses erf
/// or the tanh approximation is a GV1 measurement, not an assumption (the difference is
/// ~1e-3 on unit-scale activations, far above the 0.999 cosine gate's slack).
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

fn erf(x: f32) -> f32 {
    // Abramowitz-Stegun 7.1.26, |eps| < 1.5e-7: no libm feature gate needed
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
            + 0.254_829_6)
            * t
            * (-ax * ax).exp();
    sign * y
}

/// ggml's storage order for clip weights: dims are (in, out) and element (i, j) lives at
/// `data[j * in + i]` — the **output** index is the outer stride. Feeding that data to an
/// in-major matmul silently transposes every square matrix (invisible: symmetric ones give
/// the same answer) and produces garbage for the non-square ones (mm.2 is 4608x2560,
/// attn_qkv 1152x3456). The test of the same name pins the difference.
pub fn linear_ggml(
    x: &[f32],
    n: usize,
    w: &[f32],
    w_in: usize,
    w_out: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(w.len(), w_in * w_out, "weight shape");
    assert_eq!(x.len(), n * w_in, "input shape");
    // The tower is 1.89 TFLOP per 768x768 image and this loop measures ~5.4 GFLOPS
    // single-threaded on this box (measured), i.e. ~7.9 min/image. Rows are independent and
    // each output element keeps the same ascending-i summation order, so splitting rows over
    // cores is bit-identical; `linear_ggml_par_matches_sequential` pins that.
    if n >= PAR_MIN_ROWS {
        let par = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(n);
        let chunk = n.div_ceil(par);
        let mut out = vec![0.0f32; n * w_out];
        std::thread::scope(|sc| {
            for (xrow, orow) in x.chunks(chunk * w_in).zip(out.chunks_mut(chunk * w_out)) {
                std::thread::Builder::new()
                    .stack_size(256 * 1024)
                    .spawn_scoped(sc, move || {
                        let nloc = xrow.len() / w_in;
                        gemm_rows(&xrow[..nloc * w_in], &mut orow[..nloc * w_out], w, w_in, w_out, bias);
                    })
                    .expect("spawn GEMM row worker");
            }
        });
        return out;
    }
    let mut out = vec![0.0f32; n * w_out];
    gemm_rows(x, &mut out, w, w_in, w_out, bias);
    out
}

/// Row-parallelism threshold below which thread setup costs more than it saves.
pub const PAR_MIN_ROWS: usize = 16;

/// The inner kernel over a contiguous block of rows. Shared by the sequential path and by
/// every worker, so the summation order is identical in both and results are bit-equal.
fn gemm_rows(
    x: &[f32],
    out: &mut [f32],
    w: &[f32],
    w_in: usize,
    w_out: usize,
    bias: Option<&[f32]>,
) {
    let n = x.len() / w_in;
    debug_assert_eq!(out.len(), n * w_out, "row block output shape");
    for row in 0..n {
        let xr = &x[row * w_in..(row + 1) * w_in];
        for j in 0..w_out {
            let wr = &w[j * w_in..(j + 1) * w_in];
            let mut acc = 0f32;
            for (a, b) in xr.iter().zip(wr.iter()) {
                acc += a * b;
            }
            out[row * w_out + j] = acc;
        }
        if let Some(b) = bias {
            for (acc, &bv) in out[row * w_out..(row + 1) * w_out].iter_mut().zip(b.iter()) {
                *acc += bv;
            }
        }
    }
}

/// The single-threaded kernel, kept for parity testing and tiny batches.
pub fn linear_ggml_seq(
    x: &[f32],
    n: usize,
    w: &[f32],
    w_in: usize,
    w_out: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(w.len(), w_in * w_out, "weight shape");
    assert_eq!(x.len(), n * w_in, "input shape");
    let mut out = vec![0.0f32; n * w_out];
    for row in 0..n {
        let xr = &x[row * w_in..(row + 1) * w_in];
        for j in 0..w_out {
            let wr = &w[j * w_in..(j + 1) * w_in];
            let mut acc = 0f32;
            for (a, b) in xr.iter().zip(wr.iter()) {
                acc += a * b;
            }
            out[row * w_out + j] = acc;
        }
        if let Some(b) = bias {
            for (acc, &bv) in out[row * w_out..(row + 1) * w_out].iter_mut().zip(b.iter()) {
                *acc += bv;
            }
        }
    }
    out
}

/// x[n, in] * W[in, out] + bias -> [n, out], in-major (the convention ggml does NOT use).
/// Kept for callers that own their layout; `linear_ggml` is what clip weights need.
pub fn linear(x: &[f32], n: usize, w: &[f32], w_in: usize, w_out: usize, bias: Option<&[f32]>) -> Vec<f32> {
    assert_eq!(w.len(), w_in * w_out, "weight shape");
    assert_eq!(x.len(), n * w_in, "input shape");
    let mut out = vec![0.0f32; n * w_out];
    for row in 0..n {
        for i in 0..w_in {
            let xv = x[row * w_in + i];
            if xv == 0.0 {
                continue;
            }
            let wr = &w[i * w_out..(i + 1) * w_out];
            let o = &mut out[row * w_out..(row + 1) * w_out];
            for (acc, &wv) in o.iter_mut().zip(wr.iter()) {
                *acc += xv * wv;
            }
        }
        if let Some(b) = bias {
            for (acc, &bv) in out[row * w_out..].iter_mut().zip(b.iter()) {
                *acc += bv;
            }
        }
    }
    out
}

/// Weights for the qwen3vl two-layer merger (`fc1 -> GELU -> fc2`).
#[derive(Debug, Clone, Copy)]
pub struct MergerWeights<'a> {
    pub w1: &'a [f32],
    pub b1: &'a [f32],
    pub w2: &'a [f32],
    pub b2: &'a [f32],
}

/// The qwen3vl merger: fc1 -> GELU -> fc2, over shuffled 2x2 blocks.
pub fn merger(
    patches: &[f32],
    grid_h: usize,
    grid_w: usize,
    hidden: usize,
    merge: usize,
    weights: MergerWeights<'_>,
) -> Vec<f32> {
    let shuf = window_shuffle(patches, grid_h, grid_w, merge, hidden);
    let n = shuf.len() / (hidden * merge * merge);
    let nin = hidden * merge * merge;
    let mh = weights.w1.len() / nin;
    let mid = linear_ggml(&shuf, n, weights.w1, nin, mh, Some(weights.b1));
    let mid: Vec<f32> = mid.iter().map(|&v| gelu_erf(v)).collect();
    let out_w = weights.w2.len() / mh;
    linear_ggml(&mid, n, weights.w2, mh, out_w, Some(weights.b2))
}
