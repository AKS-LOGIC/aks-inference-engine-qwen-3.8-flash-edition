//! The Qwen3-VL vision tower in Rust (V2), for CPU parity runs ahead of the GPU kernels.
//!
//! Structure taken from the measured sidecar (names, dims, dtypes), not from a prose spec:
//!   v.patch_embd.weight [16,16,3,1152] F32  (+ .1, the second temporal slice for video)
//!   v.patch_embd.bias   [1152]
//!   v.position_embd.weight [1152, 2304]      2304 = (768/16)^2, one row per patch
//!   v.blk.{0..26}.ln1 / attn_qkv [1152,3456] / attn_out [1152,1152] / ln2 /
//!            ffn_up [1152,4304] / ffn_down [4304,1152]   (BF16, with biases)
//!   v.post_ln.{weight,bias} [1152]
//!   mm.0 [4608,4608] -> GELU -> mm.2 [4608,2560]          the qwen3vl_merger
//! All ggml weights are stored (in, out) with the output index outer, so every matmul here
//! goes through `mmproj::linear_ggml`. Attention is bidirectional (image tokens attend to
//! every patch), `clip.vision.attention.layer_norm_epsilon = 1e-6`, `clip.use_gelu = true`.
//!
//! Cost, measured on this box: the tower is 1.89 TFLOP per 768x768 image, so a full
//! single-threaded CPU encode is tens of seconds (the batching lesson: run all 2304 patches
//! as GEMM rows, never as per-patch GEMV, which costs 3,528 GiB of weight traffic).

use crate::mmproj::{self, Vision};
use anyhow::Result;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Block {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub qkv_w: Vec<f32>, // (1152, 3456)
    pub qkv_b: Vec<f32>,
    pub out_w: Vec<f32>, // (1152, 1152)
    pub out_b: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub up_w: Vec<f32>, // (1152, 4304)
    pub up_b: Vec<f32>,
    pub down_w: Vec<f32>, // (4304, 1152)
    pub down_b: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Tower {
    pub hidden: usize,
    pub heads: usize,
    pub ffn: usize,
    pub patch: usize,
    pub merge: usize,
    pub eps: f32,
    pub gelu: bool,
    pub conv: Vec<f32>, // (768, 1152) viewed from [16,16,3,1152]
    pub conv_b: Vec<f32>,
    pub pos: Vec<f32>, // (1152, n_positions) -> row p at p*1152
    pub n_positions: usize,
    pub post_ln_w: Vec<f32>,
    pub post_ln_b: Vec<f32>,
    pub blocks: Vec<Block>,
    pub mm0_w: Vec<f32>,
    pub mm0_b: Vec<f32>,
    pub mm2_w: Vec<f32>,
    pub mm2_b: Vec<f32>,
}

impl Tower {
    /// Load every vision tensor from a sidecar into f32. ~1.7 GiB resident (BF16 on disk is
    /// 0.85 GiB and F32 tensors stay 4 bytes), which is the solo-profile cost; the team
    /// profile wants the FP8 tower.
    pub fn load(v: &Vision, path: &Path) -> Result<Tower> {
        let g = |n: &str| v.read_tensor_f32(path, n);
        let geom = &v.preproc;
        anyhow::ensure!(geom.layers > 0, "vision block_count missing");
        let mut blocks = Vec::with_capacity(geom.layers as usize);
        for b in 0..geom.layers as usize {
            blocks.push(Block {
                ln1_w: g(&format!("v.blk.{b}.ln1.weight"))?,
                ln1_b: g(&format!("v.blk.{b}.ln1.bias"))?,
                qkv_w: g(&format!("v.blk.{b}.attn_qkv.weight"))?,
                qkv_b: g(&format!("v.blk.{b}.attn_qkv.bias"))?,
                out_w: g(&format!("v.blk.{b}.attn_out.weight"))?,
                out_b: g(&format!("v.blk.{b}.attn_out.bias"))?,
                ln2_w: g(&format!("v.blk.{b}.ln2.weight"))?,
                ln2_b: g(&format!("v.blk.{b}.ln2.bias"))?,
                up_w: g(&format!("v.blk.{b}.ffn_up.weight"))?,
                up_b: g(&format!("v.blk.{b}.ffn_up.bias"))?,
                down_w: g(&format!("v.blk.{b}.ffn_down.weight"))?,
                down_b: g(&format!("v.blk.{b}.ffn_down.bias"))?,
            });
        }
        Ok(Tower {
            hidden: geom.hidden as usize,
            heads: geom.heads as usize,
            ffn: geom.ffn as usize,
            patch: geom.patch as usize,
            merge: geom.merge as usize,
            eps: 1e-6,
            gelu: true,
            conv: g("v.patch_embd.weight")?,
            conv_b: g("v.patch_embd.bias")?,
            pos: g("v.position_embd.weight")?,
            n_positions: (geom.image_size / geom.patch) as usize
                * (geom.image_size / geom.patch) as usize,
            post_ln_w: g("v.post_ln.weight")?,
            post_ln_b: g("v.post_ln.bias")?,
            blocks,
            mm0_w: g("mm.0.weight")?,
            mm0_b: g("mm.0.bias")?,
            mm2_w: g("mm.2.weight")?,
            mm2_b: g("mm.2.bias")?,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }

    /// Patchify a normalized RGB image (rows of H*W*3, values already in [mean/std] form)
    /// into (gh*gw, patch*patch*3) rows, ggml's element order for the conv weight:
    /// index = ky + patch*(kx + patch*ch), so ky varies fastest.
    pub fn patchify(&self, pixels: &[f32], h: usize, w: usize) -> Vec<f32> {
        let p = self.patch;
        assert_eq!(pixels.len(), h * w * 3, "RGB image");
        assert!(h.is_multiple_of(p) && w.is_multiple_of(p), "grid must divide by patch");
        let (gh, gw) = (h / p, w / p);
        let nin = p * p * 3;
        let mut out = vec![0.0f32; gh * gw * nin];
        for ty in 0..gh {
            for tx in 0..gw {
                let row = (ty * gw + tx) * nin;
                for ky in 0..p {
                    for kx in 0..p {
                        for ch in 0..3 {
                            let src = (((ty * p + ky) * w) + tx * p + kx) * 3 + ch;
                            let dst = row + ky + p * (kx + p * ch);
                            out[dst] = pixels[src];
                        }
                    }
                }
            }
        }
        out
    }

    /// CLIP LayerNorm: mean/variance, then affine.
    pub fn layer_norm(&self, x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
        let n = x.len();
        let mean = x.iter().sum::<f32>() / n as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let d = 1.0 / (var + self.eps).sqrt();
        x.iter()
            .zip(w.iter())
            .zip(b.iter())
            .map(|((v, ww), bb)| (v - mean) * d * ww + bb)
            .collect()
    }

    fn softmax(v: &mut [f32]) {
        let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for x in v.iter_mut() {
            *x = (*x - m).exp();
            s += *x;
        }
        for x in v.iter_mut() {
            *x /= s;
        }
    }

    /// Attention for a single query token across all heads, writing `row` (hidden wide).
    /// Split out so the parallel and sequential paths run identical code.
    fn attend_one(&self, qkv: &[f32], t: usize, row: &mut [f32], scores: &mut [f32], scale: f32) {
        let h = self.hidden;
        let hd = self.head_dim();
        let n = qkv.len() / (3 * h);
        scores.fill(0.0);
        for head in 0..self.heads {
            let qo = head * hd;
            let ko = h + head * hd;
            let vo = 2 * h + head * hd;
            let q = &qkv[t * 3 * h + qo..t * 3 * h + qo + hd];
            for j in 0..n {
                let k = &qkv[j * 3 * h + ko..j * 3 * h + ko + hd];
                scores[j] = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
            }
            Self::softmax(scores);
            for d in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..n {
                    acc += scores[j] * qkv[j * 3 * h + vo + d];
                }
                row[head * hd + d] = acc;
            }
        }
    }

    /// One transformer block over `n` tokens of `hidden` features, in place + residual.
    pub fn block(&self, blk: &Block, x: &mut [f32], n: usize) {
        let h = self.hidden;
        let hd = self.head_dim();
        // ln1 -> qkv
        let normed: Vec<f32> = (0..n)
            .flat_map(|t| self.layer_norm(&x[t * h..(t + 1) * h], &blk.ln1_w, &blk.ln1_b))
            .collect();
        let qkv = mmproj::linear_ggml(&normed, n, &blk.qkv_w, h, 3 * h, Some(&blk.qkv_b));
        // Attention, bidirectional. Each query token writes only its own row, so tokens are
        // split across cores; scores are per-token locals, so the summation order (and the
        // result) does not depend on the split. At 2304 patches this term is 330 GMAC —
        // the same order as the GEMMs, so leaving it serial caps the speedup.
        let mut attn = vec![0.0f32; n * h];
        let scale = 1.0 / (hd as f32).sqrt();
        // a slice is Copy, so each worker closure captures the same view (a Vec would be
        // moved into the first closure)
        let qkv: &[f32] = &qkv;
        let par = (n / 8).clamp(1, 32).min(n);
        let chunk = n.div_ceil(par);
        std::thread::scope(|sc| {
            for (ti, rows) in attn.chunks_mut(chunk * h).enumerate() {
                std::thread::Builder::new()
                    .stack_size(512 * 1024)
                    .spawn_scoped(sc, move || {
                        let nt = rows.len() / h;
                        let mut scores = vec![0.0f32; n];
                        for li in 0..nt {
                            let t = ti * chunk + li;
                            if t >= n {
                                break;
                            }
                            let row = &mut rows[li * h..(li + 1) * h];
                            self.attend_one(qkv, t, row, &mut scores, scale);
                        }
                    })
                    .expect("spawn attention worker");
            }
        });
        // out projection + residual
        let proj = mmproj::linear_ggml(&attn, n, &blk.out_w, h, h, Some(&blk.out_b));
        for t in 0..n {
            for d in 0..h {
                x[t * h + d] += proj[t * h + d];
            }
        }
        // ln2 -> ffn -> residual
        let normed: Vec<f32> = (0..n)
            .flat_map(|t| self.layer_norm(&x[t * h..(t + 1) * h], &blk.ln2_w, &blk.ln2_b))
            .collect();
        let up = mmproj::linear_ggml(&normed, n, &blk.up_w, h, self.ffn, Some(&blk.up_b));
        let act: Vec<f32> = if self.gelu {
            up.iter().map(|&v| mmproj::gelu_erf(v)).collect()
        } else {
            up
        };
        let down = mmproj::linear_ggml(&act, n, &blk.down_w, self.ffn, h, Some(&blk.down_b));
        for t in 0..n {
            for d in 0..h {
                x[t * h + d] += down[t * h + d];
            }
        }
    }

    /// Pixels (normalized RGB, h x w) -> visual tokens the LLM consumes: patch embed,
    /// position embed, 27 blocks, post-LN, 2x2 merger. gh*gw/merge^2 tokens of
    /// `mm2` output width (2560 for this trunk).
    pub fn encode(&self, pixels: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let p = self.patch;
        let (gh, gw) = (h / p, w / p);
        let nin = p * p * 3;
        let n = gh * gw;
        anyhow::ensure!(
            n <= self.n_positions,
            "{} patches exceeds the {} position embeddings",
            n,
            self.n_positions
        );
        let mut x = mmproj::linear_ggml(&self.patchify(pixels, h, w), n, &self.conv, nin, self.hidden, Some(&self.conv_b));
        // position embeddings: row `pos` of the (hidden, n_positions) table
        for t in 0..n {
            for d in 0..self.hidden {
                x[t * self.hidden + d] += self.pos[t * self.hidden + d];
            }
        }
        for blk in &self.blocks {
            self.block(blk, &mut x, n);
        }
        for t in 0..n {
            let y = self.layer_norm(&x[t * self.hidden..(t + 1) * self.hidden], &self.post_ln_w, &self.post_ln_b);
            x[t * self.hidden..(t + 1) * self.hidden].copy_from_slice(&y);
        }
        Ok(mmproj::merger(
            &x,
            gh,
            gw,
            self.hidden,
            self.merge,
            mmproj::MergerWeights {
                w1: &self.mm0_w,
                b1: &self.mm0_b,
                w2: &self.mm2_w,
                b2: &self.mm2_b,
            },
        ))
    }
}
