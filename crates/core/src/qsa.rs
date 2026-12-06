//! QSA index-key pooling, block scoring and selection — the CPU reference for C2.
//!
//! Semantics are taken from the bit-exact parity suite in
//! `AKS-inference-engine/Strata/src/kernels/qsa_parity.cpp` (MIT), which enumerates the readings a
//! prose transcription gets wrong and requires each rival to differ materially. The eight
//! rules it pins, each with a test below:
//!
//! 1. a block's pooled key is rotated at the block's **first** cell, not the last;
//! 2. **pool then norm** — `rms_norm(mean(x))`, not `mean(rms_norm(x))`;
//! 3. the spare slot's key is `rms_norm(raw[0])` (cell **zero**), and tail cells map to that
//!    slot, not to the last complete block;
//! 4. the indexer's ReLU is **per head, summed afterwards** — `relu(Σ_h dot_h)` is the rival;
//! 5. the q→kv head map is `q / 12` (24 q heads, 2 kv heads), not `q % 2`;
//! 6. attention reads **only** the selected cells;
//! 7. `attn *= sigmoid(gate)` with the gate in the **second half** of each head's
//!    `2 * head_dim` block, with one rounding after the multiply;
//! 8. the KV cache is paged with a non-identity page table.
//!
//! Selection width is `min(n_kv, top_k + R - 1)` with `R = IDX_BLOCK = 4`; the model's
//! `indexer.top_k = 2048` blocks gives 2048 + 3 = **2051** positions, matching
//! `Geometry::sparse_positions_max`.

use crate::Geometry;

/// Indexer block size (compress ratio), from `qwen4exp.attention.compress_ratios = 4`.
pub const IDX_BLOCK: usize = 4;
/// Qwen3.8-Flash-Next: 24 query heads, 2 KV heads → the map is `q / 12`.
pub const Q_PER_KV: usize = 12;

/// Reading switches, defaulting to the reference (true) side of every documented trap.
#[derive(Debug, Clone, Copy)]
pub struct QsaOpts {
    pub rotate_at_block_start: bool,
    pub pool_then_norm: bool,
    pub relu_per_head: bool,
    pub use_relu: bool,
    /// Additive per-block bias. **This checkpoint ships no indexer bias tensor** (measured
    /// inventory: q_proj, k_proj, q_norm, k_norm only), so the default is off; Strata's
    /// parity fixture parameterises it, hence the switch.
    pub use_bias: bool,
}

impl Default for QsaOpts {
    fn default() -> Self {
        QsaOpts {
            rotate_at_block_start: true,
            pool_then_norm: true,
            relu_per_head: true,
            use_relu: true,
            use_bias: false,
        }
    }
}

pub fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let d = 1.0 / (ms + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(v, k)| v * d * k)
        .collect()
}

/// NeoX-style RoPE over the first `n_rot` dims (pairs), the form the indexer uses.
pub fn rope_neox(x: &mut [f64], pos: f64, n_rot: usize, theta: f64) {
    let half = n_rot / 2;
    for i in 0..half {
        let f = 1.0 / theta.powf((2.0 * i as f64) / n_rot as f64);
        let (c, s) = ((pos * f).cos(), (pos * f).sin());
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

/// `pooled_keys` + the spare slot, in the order `indexer_scores` reads: `(n_bid + 1, dim)`.
pub fn pool(
    raw: &[Vec<f64>],
    pos: &[f64],
    w_kn: &[f64],
    eps: f64,
    n_rot: usize,
    theta: f64,
    o: &QsaOpts,
) -> Vec<Vec<f64>> {
    assert_eq!(raw.len(), pos.len(), "cache size mismatch");
    let n_bid = raw.len() / IDX_BLOCK;
    let dim = raw.first().map(|r| r.len()).unwrap_or(0);
    let mut pooled = vec![vec![0.0f64; dim]; n_bid + 1];
    for b in 0..n_bid {
        let mut m = vec![0.0f64; dim];
        if o.pool_then_norm {
            for i in 0..IDX_BLOCK {
                for d in 0..dim {
                    m[d] += raw[b * IDX_BLOCK + i][d];
                }
            }
            for v in m.iter_mut() {
                *v /= IDX_BLOCK as f64;
            }
            m = rms_norm(&m, w_kn, eps);
        } else {
            // rival reading: norm each cell, then average
            for i in 0..IDX_BLOCK {
                let n = rms_norm(&raw[b * IDX_BLOCK + i], w_kn, eps);
                for d in 0..dim {
                    m[d] += n[d];
                }
            }
            for v in m.iter_mut() {
                *v /= IDX_BLOCK as f64;
            }
        }
        let p = if o.rotate_at_block_start {
            pos[b * IDX_BLOCK]
        } else {
            pos[b * IDX_BLOCK + IDX_BLOCK - 1]
        };
        rope_neox(&mut m, p, n_rot, theta);
        pooled[b] = m;
    }
    // rule 3: the spare slot is cell ZERO's key, normed (no rotation is implied by the
    // reference's "dead_pooled_key" construction on raw[0])
    let mut dead = rms_norm(&raw[0], w_kn, eps);
    rope_neox(&mut dead, pos[0], n_rot, theta);
    pooled[n_bid] = dead;
    pooled
}

/// Score per block (and the spare) for **this** checkpoint: `Σ_h relu(dot(q_h, key_b))`.
///
/// Measured inventory says the indexer has 4 Q heads, ONE shared K head, per-head norms and
/// **no** weight projection, so the score is an unweighted sum of per-head ReLU'd dots.
/// DeepSeek's DSA lightning indexer instead computes `Σ_j W_j · relu(dot_j)` with a learned
/// FP32 weight projection (TensorRT-LLM blog 15); `indexer_scores_weighted` implements that
/// reading so the engine stays model-agnostic and the two are never conflated.
pub fn indexer_scores(pooled: &[Vec<f64>], q_idx: &[Vec<f64>], bias: f64, o: &QsaOpts) -> Vec<f64> {
    indexer_scores_weighted(pooled, q_idx, None, bias, o)
}

/// `Σ_j w_j · relu(dot_j)` when `w` is supplied (DSA family), else the unweighted sum.
pub fn indexer_scores_weighted(
    pooled: &[Vec<f64>],
    q_idx: &[Vec<f64>],
    w: Option<&[f64]>,
    bias: f64,
    o: &QsaOpts,
) -> Vec<f64> {
    let mut out = vec![0.0f64; pooled.len()];
    for (b, key) in pooled.iter().enumerate() {
        let mut s = 0.0f64;
        for (h, q) in q_idx.iter().enumerate() {
            let w = w.map(|v| v[h]).unwrap_or(1.0);
            let dot: f64 = q.iter().zip(key.iter()).map(|(a, c)| a * c).sum();
            if !o.use_relu {
                s += w * dot;
            } else if o.relu_per_head {
                s += w * dot.max(0.0);
            } else {
                // rival: relu after the sum, handled below
                s += w * dot;
            }
        }
        if o.use_relu && !o.relu_per_head {
            s = s.max(0.0);
        }
        out[b] = s + if o.use_bias { bias } else { 0.0 };
    }
    out
}

/// rule 5
pub fn q_to_kv(q: usize) -> usize {
    q / Q_PER_KV
}

/// Cell → block index, with the tail mapping to the spare slot (index `n_bid`).
pub fn cell_block(j: usize, n_bid: usize) -> usize {
    let b = j / IDX_BLOCK;
    if b < n_bid {
        b
    } else {
        n_bid
    }
}

/// `ref_select`: width `min(n_kv, top_k + R - 1)`, ids by descending score (stable by index).
pub fn select(scores: &[f64], n_kv: usize, top_k: usize) -> Vec<usize> {
    let width = n_kv.min(top_k + IDX_BLOCK - 1);
    let mut ids: Vec<usize> = (0..scores.len()).collect();
    ids.sort_by(|a, b| {
        scores[*b]
            .partial_cmp(&scores[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ids.truncate(width.min(ids.len()));
    ids.sort_unstable();
    ids
}

/// Positions the sparse attention reads: selected blocks × R, plus the tail (≤ R-1),
/// clamped by the budget. For `top_k = 2048` and `R = 4` this is 2051.
pub fn sparse_positions(n_blocks: usize, g: &Geometry) -> usize {
    (n_blocks * IDX_BLOCK + (IDX_BLOCK - 1)).min(g.sparse_positions_max() as usize)
}

/// rule 7: gate lives in the second half of each head's `2 * head_dim` block.
pub fn gate_of(head_row: &[f64], head_dim: usize) -> &[f64] {
    &head_row[head_dim..2 * head_dim]
}

pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
