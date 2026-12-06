//! Independent Spec-First GPU Self-Test & Production-PTX Cross-Check for Track P9 (`sample_leaf`).
//!
//! Anti-circularity architecture (Directive #153):
//! 1. **Independent `FLASH_NEXT` Spec (`crates/core/src/lib.rs` + `crates/engine/src/native_engine.rs`)**:
//!    All dimensions (`HIDDEN=2560`, `VOCAB=248_320`, `HC_COUNT=4`, `HC_DIM=10_240`, `HC_LR=320`,
//!    `GDN_QKV_CHANNELS=10_240`, `FUSED_CTAS=376`, `VERIFY_W=8`, `M4_MAX_COLS=16`, `BATCH_MAX=16`,
//!    `RC_KS_HC_DOWN=10`) and host buffer sizes are pinned independently from the model spec and
//!    engine allocations — NEVER derived from the verified kernel code.
//! 2. **Independent Textbook `f64` Mathematical Reference (`mod textbook_flash_next`)**:
//!    Computes every stage from first-principles `f64` equations (zero imports of helper functions
//!    from `verified::sample_leaf`), testing `M=1`, `M=5` (`B5`), `W=1..=8`, non-aligned tails,
//!    zero/large/NaN/tie edge cases, and negative launch-contract enforcement.
//! 3. **Live 3-Way Production Pipeline Cross-Check (`aks_rustgpu.ptx`)**:
//!    When production `aks_rustgpu.ptx` is present, launches the ORIGINAL production PTX kernels
//!    (`silu_scale`, `rc_sample_rows`, `lm_head_reduce_batch_rows`, `lm_head_reduce_batch_rows_mapped`,
//!    `lm_head_accept_walk`, `gdn_conv_replay_accepted`) on the RTX PRO 6000 and asserts 3-way
//!    agreement: `Lean-verified kernel == Production aks_rustgpu.ptx == Textbook f64 FLASH_NEXT`.

#[path = "../verified/sample_leaf.rs"]
pub mod sample_leaf;

use std::path::Path;
use std::sync::Arc;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};

/// Independent `Qwen3.8-Flash-Next` (`FLASH_NEXT`, `crates/core/src/lib.rs:44-71`)
/// & `native_engine.rs` host allocation constants.
mod flash_next_spec {
    pub const HIDDEN: usize = 2560;
    pub const VOCAB: usize = 248_320;
    pub const HC_COUNT: usize = 4;
    pub const HC_DIM: usize = HC_COUNT * HIDDEN; // 10_240
    pub const HC_LR: usize = 320;
    pub const GDN_QKV_CHANNELS: usize = 10_240; // `native_engine.rs:5949` 3-tap hist width
    pub const FUSED_CTAS: usize = 376; // 188 SMs x 2 CTAs/SM
    pub const VERIFY_W: usize = 8;
    pub const M4_MAX_COLS: usize = 16;
    pub const BATCH_MAX_ROWS: usize = 16;
    pub const GRAMMAR_MASK_WORDS: usize = VOCAB / 32; // 7_760 (`native_engine.rs:5796`)
    pub const RC_KS_HC_DOWN: usize = 10; // `ks_canonical(320, 10240) = 10`
    pub const TOP_P_CANDS: usize = 256;
    pub const BLOCK_256: u32 = 256;
    pub const BLOCK_1024: u32 = 1024;
    pub const SILU_HEAD_SCALE: f32 = 0.25; // `fused_args_head.rs:1099`
    // Wave-6 canonical 8-node distinct-child Gumbel-Tree (`TREE2`) spec constants
    pub const TREE2_NODES: usize = 8;
    pub const TREE2_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
    pub const TREE2_DELTAS: u64 = 0x1040_2100_2121_3210;
    pub const TREE2_STATE_WIDTH: usize = 4;
}

/// Independent textbook `f64` mathematical reference for every Track P9 operation.
/// Contains ZERO calls into `sample_leaf::*`.
mod textbook_flash_next {
    use super::flash_next_spec::*;

    /// Textbook deterministic pseudo-random generator for test inputs (SplitMix-like).
    pub fn det_input(idx: usize, amp: f32) -> f32 {
        let mut z = (idx as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f64) / ((1u64 << 24) as f64); // [0, 1)
        ((u * 2.0 - 1.0) * (amp as f64)) as f32
    }

    /// Textbook logistic sigmoid `1 / (1 + e^{-x})` in `f64`.
    pub fn sigmoid_f64(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// Textbook SiLU-scale: `y = (s * x) * sigma(s * x)` in `f64`.
    pub fn silu_scale_f64(x: f32, scale: f32) -> f64 {
        let v = (x as f64) * (scale as f64);
        v * sigmoid_f64(v)
    }

    /// Textbook 4-stream hyper-connection gated collapse:
    /// `cur[i] = (1 / HC_COUNT) * sum_{c=0}^{HC_COUNT-1} xn[c, i] * sigma(gate[c, i])`.
    pub fn collapse_4stream_f64(xn_row: &[f32], gate_row: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; HIDDEN];
        for i in 0..HIDDEN {
            let mut acc = 0.0f64;
            for c in 0..HC_COUNT {
                let off = c * HIDDEN + i;
                acc += (xn_row[off] as f64) * sigmoid_f64(gate_row[off] as f64);
            }
            out[i] = acc / (HC_COUNT as f64);
        }
        out
    }

    /// Textbook argmax with lowest-index tie-break, ignoring NaN and negative indices.
    pub fn argmax_lowest_idx(vals: &[f32], idx: Option<&[i32]>) -> u32 {
        let mut best_v: Option<f64> = None;
        let mut best_i: i32 = -1;
        for (pos, &v_f32) in vals.iter().enumerate() {
            let i = idx.map_or(pos as i32, |ix| ix[pos]);
            let v = v_f32 as f64;
            if i < 0 || v.is_nan() {
                continue;
            }
            match best_v {
                None => {
                    best_v = Some(v);
                    best_i = i;
                }
                Some(bv) => {
                    if v > bv || (v == bv && i < best_i) {
                        best_v = Some(v);
                        best_i = i;
                    }
                }
            }
        }
        if best_i >= 0 { best_i as u32 } else { 0 }
    }

    /// Textbook Gumbel(0, 1) draw `-ln(-ln(U))` using the engine's specified LCG+xxHash32 uniform.
    pub fn gumbel_f64(seed: u32, pos: u32, token: u32) -> f64 {
        let mut h = seed
            .wrapping_mul(1_664_525)
            .wrapping_add(pos.wrapping_mul(1_013_904_223))
            .wrapping_add(token.wrapping_mul(2_654_435_761));
        h ^= h >> 16;
        h = h.wrapping_mul(2_246_822_519);
        h ^= h >> 13;
        h = h.wrapping_mul(3_266_489_917);
        h ^= h >> 16;
        let u = (((h >> 8) as f64) / 16_777_216.0).max(1e-7);
        -(-u.ln()).ln()
    }

    /// Textbook full-vocab Gumbel-Max + repetition penalty + grammar bitmask sampler in `f64`.
    pub fn sample_gumbel_vocab_f64(
        logits: &[f32],
        grammar_mask: Option<&[u32]>,
        last_token: u32,
        penalty: f32,
        temperature: f32,
        seed: u32,
        pos: u32,
    ) -> u32 {
        let mut best_s = f64::NEG_INFINITY;
        let mut best_v = 0u32;
        let mut have = false;
        for (v, &raw) in logits.iter().enumerate() {
            if let Some(mask) = grammar_mask {
                if ((mask[v >> 5] >> ((v & 31) as u32)) & 1) == 0 {
                    continue;
                }
            }
            let mut s = raw as f64;
            if (v as u32) == last_token {
                s -= penalty as f64;
            }
            if temperature > 0.0 {
                s = s / (temperature as f64) + gumbel_f64(seed, pos, v as u32);
            }
            if !s.is_nan() && (!have || s > best_s) {
                best_s = s;
                best_v = v as u32;
                have = true;
            }
        }
        best_v
    }

    /// Textbook temperature-scaled softmax + top-p nucleus truncation + inverse-CDF draw in `f64`.
    pub fn softmax_top_p_f64(
        logits: &[f32],
        last_token: u32,
        penalty: f32,
        temperature: f32,
        top_p: f32,
        u_draw: f32,
    ) -> (Vec<f64>, u32) {
        let n = logits.len();
        let mut z = vec![0.0f64; n];
        let mut max_z = f64::NEG_INFINITY;
        for i in 0..n {
            let mut v = logits[i] as f64;
            if (i as u32) == last_token {
                v -= penalty as f64;
            }
            if temperature > 0.0 {
                v /= temperature as f64;
            }
            z[i] = v;
            if v > max_z {
                max_z = v;
            }
        }
        let exps: Vec<f64> = z.iter().map(|&v| (v - max_z).exp()).collect();
        let denom: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|&e| e / denom).collect();

        // Nucleus filter: keep index 0 and every index whose strictly-preceding CDF < top_p.
        let mut masked = vec![0.0f64; n];
        let mut cdf = 0.0f64;
        for i in 0..n {
            if i == 0 || cdf < (top_p as f64) {
                masked[i] = probs[i];
            }
            cdf += probs[i];
        }
        let nuc_denom: f64 = masked.iter().sum();
        let renorm: Vec<f64> = masked.iter().map(|&p| p / nuc_denom).collect();

        let mut acc = 0.0f64;
        let mut chosen = 0u32;
        for (i, &p) in renorm.iter().enumerate() {
            acc += p;
            if acc >= (u_draw as f64) {
                chosen = i as u32;
                break;
            }
        }
        (renorm, chosen)
    }

    /// Textbook speculative tree greedy accept walk (parent-pointer graph traversal).
    /// Returns `(accepted_drafts, correction_token, accepted_path_cols, committed_tokens)`.
    pub fn spec_tree_accept_walk(
        target_tokens: &[u32],
        proposal_tokens: &[u32],
        parents: Option<&[i32]>,
        active_cols: usize,
        force_miss: bool,
    ) -> (u32, u32, Vec<u32>, Vec<u32>) {
        let cols = active_cols.clamp(1, M4_MAX_COLS);
        let mut cur = 0usize;
        let mut path = vec![0u32];
        let mut committed = Vec::new();
        if !force_miss {
            loop {
                let want = target_tokens[cur];
                let next_child = (1..cols).find(|&c| {
                    let par = parents.map_or((c as i32) - 1, |p| p[c]);
                    par == (cur as i32) && proposal_tokens[c] == want
                });
                match next_child {
                    Some(c) => {
                        committed.push(want);
                        path.push(c as u32);
                        cur = c;
                    }
                    None => break,
                }
            }
        }
        let correction = target_tokens[cur];
        committed.push(correction);
        let depth = (path.len() - 1) as u32;
        (depth, correction, path, committed)
    }

    /// Textbook 3-tap FIFO sliding history shift over a sequence of accepted columns.
    pub fn conv_3tap_fifo_shift(
        hist0_init: &[f32],
        hist1_init: &[f32],
        hist2_init: &[f32],
        cur_rows: &[f32],
        channels: usize,
        accepted_cols: &[u32],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut h0 = hist0_init.to_vec();
        let mut h1 = hist1_init.to_vec();
        let mut h2 = hist2_init.to_vec();
        for &col in accepted_cols {
            let row = &cur_rows[(col as usize) * channels..(col as usize + 1) * channels];
            h0.copy_from_slice(&h1);
            h1.copy_from_slice(&h2);
            h2.copy_from_slice(row);
        }
        (h0, h1, h2)
    }

    /// Independent textbook Wave-6 8-node distinct-child Gumbel-Tree (`TREE2`) accept walk
    /// + parallel-snapshot state relocation reference (ZERO calls into `sample_leaf`).
    pub fn tree2_accept_walk_and_relocate_ref(
        prop: &[u32],
        tgt: &[u32],
        tree_mask: u64,
        tree_deltas: u64,
        orig_state: &[u32],
    ) -> (u32, u32, u32, Vec<u32>) {
        let mut delta = [0usize; TREE2_NODES];
        let mut parent = [0usize; TREE2_NODES];
        let mut mask = [0u8; TREE2_NODES];
        for r in 0..TREE2_NODES {
            delta[r] = ((tree_deltas >> (r * 4)) & 0xF) as usize;
            parent[r] = ((tree_deltas >> (32 + r * 4)) & 0xF) as usize;
            mask[r] = ((tree_mask >> (r * 8)) & 0xFF) as u8;
        }

        let mut valid = parent[0] == 0 && delta[0] == 0 && mask[0] == 1;
        for r in 1..TREE2_NODES {
            let p = parent[r];
            if p >= r || delta[r] != delta[p] + 1 || delta[r] > 3 || mask[r] != (mask[p] | (1u8 << r))
            {
                valid = false;
            }
        }
        for i in 1..TREE2_NODES {
            for j in (i + 1)..TREE2_NODES {
                if parent[i] == parent[j] && prop[i] == prop[j] {
                    valid = false;
                }
            }
        }

        let mut cur = 0usize;
        let mut depth = 0usize;
        let mut win_rows = [0usize; 4];
        if valid {
            for _ in 0..3 {
                let want = tgt[cur];
                let mut found = None;
                for c in (cur + 1)..TREE2_NODES {
                    if parent[c] == cur && delta[c] == depth + 1 && prop[c] == want {
                        found = Some(c);
                        break;
                    }
                }
                match found {
                    Some(c) => {
                        depth += 1;
                        win_rows[depth] = c;
                        assert!(c >= depth, "TREE2 invariant win_row[d] >= d violated");
                        cur = c;
                    }
                    None => break,
                }
            }
        }

        let correction = tgt[cur];
        let packed_win_rows = (win_rows[0] as u32 & 0xF)
            | ((win_rows[1] as u32 & 0xF) << 4)
            | ((win_rows[2] as u32 & 0xF) << 8)
            | ((win_rows[3] as u32 & 0xF) << 12);

        // Parallel-snapshot reference copy (reads exclusively from immutable `orig_state`).
        let mut expected_state = orig_state.to_vec();
        for d in 1..=depth {
            let src_r = win_rows[d];
            let src_slice = &orig_state[src_r * TREE2_STATE_WIDTH..(src_r + 1) * TREE2_STATE_WIDTH];
            expected_state[d * TREE2_STATE_WIDTH..(d + 1) * TREE2_STATE_WIDTH]
                .copy_from_slice(src_slice);
        }
        (depth as u32, correction, packed_win_rows, expected_state)
    }
}

/// Launch a raw production PTX function from `aks_rustgpu.ptx` for 3-way pipeline cross-check.
unsafe fn launch_prod_slots(
    f: &cuda_core::Function,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    stream: &cuda_core::Stream,
    vals: &mut [u64],
) -> Result<(), cuda_core::DriverError> {
    let mut params: Vec<*mut std::ffi::c_void> = vals
        .iter_mut()
        .map(|v| v as *mut u64 as *mut std::ffi::c_void)
        .collect();
    unsafe { cuda_core::launch_kernel_on_stream(f, grid, block, 0, stream, &mut params) }
}

fn try_load_prod_ptx(ctx: &Arc<CudaContext>) -> Option<Arc<cuda_core::Module>> {
    for candidate in [
        "aks_rustgpu.ptx",
        "rustgpu/aks_rustgpu.ptx",
    ] {
        if Path::new(candidate).exists() {
            if let Ok(m) = ctx.load_module_from_file(candidate) {
                return Some(m);
            }
        }
    }
    None
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    use flash_next_spec::*;
    use textbook_flash_next as ref_math;

    // Pin verified module constants directly against independent FLASH_NEXT spec.
    assert_eq!(sample_leaf::MODEL_DIM, HIDDEN);
    assert_eq!(sample_leaf::VOCAB_ROWS, VOCAB);
    assert_eq!(sample_leaf::HC_LR, HC_LR);
    assert_eq!(sample_leaf::FUSED_CTAS, FUSED_CTAS);
    assert_eq!(sample_leaf::VERIFY_ROWS_MAX, VERIFY_W);
    assert_eq!(sample_leaf::M4_MAX_VERIFY_COLS, M4_MAX_COLS);
    assert_eq!(sample_leaf::RC_KS_HC_DOWN, RC_KS_HC_DOWN);
    assert_eq!(sample_leaf::TOP_P_CANDS, TOP_P_CANDS);
    assert_eq!(sample_leaf::TREE2_NODES, TREE2_NODES);
    assert_eq!(sample_leaf::TREE2_MASK, TREE2_MASK);
    assert_eq!(sample_leaf::TREE2_DELTAS, TREE2_DELTAS);
    assert_eq!(sample_leaf::TREE2_STATE_WIDTH, TREE2_STATE_WIDTH);

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { sample_leaf::kernels::load(&ctx) }?;
    let prod_mod = try_load_prod_ptx(&ctx);
    let mut prod_cross_checks = 0usize;

    // =========================================================================
    // 1. `lm_reduce_cta_tree`: M=1, M=5 (B5), W=8, M=16 x 376 CTA-fold slots
    //    + 3-way cross-check against prod `lm_head_reduce_batch_rows`
    // =========================================================================
    {
        for n_rows in [1usize, 5, VERIFY_W, BATCH_MAX_ROWS] {
            let mut vals = vec![0.0f32; n_rows * FUSED_CTAS];
            let mut idx = vec![0i32; n_rows * FUSED_CTAS];
            for r in 0..n_rows {
                for j in 0..FUSED_CTAS {
                    let off = r * FUSED_CTAS + j;
                    vals[off] = ref_math::det_input(off * 13 + 7, 12.0);
                    idx[off] = ((r * 1009 + j * 659) % VOCAB) as i32;
                }
                // Edge cases: NaN, negative idx sentinel, exact tie (lowest token idx must win).
                vals[r * FUSED_CTAS + 5] = f32::NAN;
                vals[r * FUSED_CTAS + 11] = 1e6;
                idx[r * FUSED_CTAS + 11] = -1;
                vals[r * FUSED_CTAS + 42] = 42.5;
                idx[r * FUSED_CTAS + 42] = 5000 + (r as i32);
                vals[r * FUSED_CTAS + 301] = 42.5;
                idx[r * FUSED_CTAS + 301] = 100 + (r as i32);
            }

            let d_vals = DeviceBuffer::from_host(&stream, &vals)?;
            let d_idx = DeviceBuffer::from_host(&stream, &idx)?;
            let mut d_out = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;

            let cfg = LaunchConfig1D::new(n_rows as u32, BLOCK_256, 0);
            let prep = module.prepare_lm_reduce_cta_tree(cfg)?;
            module.lm_reduce_cta_tree(&stream, &prep, &d_vals, &d_idx, &mut d_out)?;
            stream.synchronize()?;

            let got = d_out.to_host_vec(&stream)?;
            for r in 0..n_rows {
                let exp = ref_math::argmax_lowest_idx(
                    &vals[r * FUSED_CTAS..(r + 1) * FUSED_CTAS],
                    Some(&idx[r * FUSED_CTAS..(r + 1) * FUSED_CTAS]),
                );
                assert_eq!(got[r], exp, "lm_reduce_cta_tree mismatch (n_rows={n_rows}, r={r})");
                assert_eq!(exp, (100 + r) as u32);
            }

            // 3-way check with production `lm_head_reduce_batch_rows` on non-NaN inputs (matching prod contract)
            if n_rows == 5 {
                if let Some(ref pm) = prod_mod {
                    if let Ok(pf) = pm.load_function("lm_head_reduce_batch_rows") {
                        let mut clean_vals = vals.clone();
                        for r in 0..n_rows {
                            clean_vals[r * FUSED_CTAS + 5] = -100.0;
                        }
                        let d_cv = DeviceBuffer::from_host(&stream, &clean_vals)?;
                        let d_pout = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;
                        let mut args = [
                            d_cv.cu_deviceptr() as u64,
                            d_idx.cu_deviceptr() as u64,
                            d_pout.cu_deviceptr() as u64,
                            n_rows as u64,
                            FUSED_CTAS as u64,
                        ];
                        unsafe {
                            launch_prod_slots(&pf, (n_rows as u32, 1, 1), (256, 1, 1), &stream, &mut args)?;
                        }
                        stream.synchronize()?;
                        let pgot = d_pout.to_host_vec(&stream)?;
                        assert_eq!(pgot, got, "3-way prod mismatch: lm_head_reduce_batch_rows");
                        prod_cross_checks += 1;
                    }
                }
            }
        }

        // Negative launch-contract checks: wrong block size & violated `idx.len() >= vals.len()`.
        assert!(module.prepare_lm_reduce_cta_tree(LaunchConfig1D::new(1, 128, 0)).is_err());
        let d_v = DeviceBuffer::<f32>::zeroed(&stream, FUSED_CTAS)?;
        let d_i_short = DeviceBuffer::<i32>::zeroed(&stream, 10)?;
        let mut d_o = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
        let prep1 = module.prepare_lm_reduce_cta_tree(LaunchConfig1D::new(1, BLOCK_256, 0))?;
        assert!(module.lm_reduce_cta_tree(&stream, &prep1, &d_v, &d_i_short, &mut d_o).is_err());
        println!("  [1/12] PASS lm_reduce_cta_tree (M=1,5,8,16 x 376 slots, NaN/tie + neg contract)");
    }

    // =========================================================================
    // 2. `lm_reduce_verify_8warp`: W=1..=8 parallel verify warps x 376 slots
    // =========================================================================
    {
        for live_rows in 1..=VERIFY_W {
            let mut vals = vec![0.0f32; live_rows * FUSED_CTAS];
            let mut idx = vec![0i32; live_rows * FUSED_CTAS];
            for r in 0..live_rows {
                for j in 0..FUSED_CTAS {
                    let off = r * FUSED_CTAS + j;
                    vals[off] = ref_math::det_input(off * 29 + 3, 9.0);
                    idx[off] = ((j * 659 + r * 31) % VOCAB) as i32;
                }
                vals[r * FUSED_CTAS + 200] = 55.25;
                idx[r * FUSED_CTAS + 200] = 888 + (r as i32);
                vals[r * FUSED_CTAS + 375] = 55.25;
                idx[r * FUSED_CTAS + 375] = 77 + (r as i32);
            }
            let d_vals = DeviceBuffer::from_host(&stream, &vals)?;
            let d_idx = DeviceBuffer::from_host(&stream, &idx)?;
            let mut d_out = DeviceBuffer::<u32>::zeroed(&stream, live_rows)?;

            let prep = module.prepare_lm_reduce_verify_8warp(LaunchConfig1D::new(1, BLOCK_256, 0))?;
            module.lm_reduce_verify_8warp(
                &stream,
                &prep,
                &d_vals,
                &d_idx,
                live_rows as u32,
                &mut d_out,
            )?;
            stream.synchronize()?;

            let got = d_out.to_host_vec(&stream)?;
            for r in 0..live_rows {
                let exp = ref_math::argmax_lowest_idx(
                    &vals[r * FUSED_CTAS..(r + 1) * FUSED_CTAS],
                    Some(&idx[r * FUSED_CTAS..(r + 1) * FUSED_CTAS]),
                );
                assert_eq!(got[r], exp, "lm_reduce_verify_8warp mismatch W={live_rows} r={r}");
            }
        }
        println!("  [2/12] PASS lm_reduce_verify_8warp (all W=1..=8 x 376 slots exact)");
    }

    // =========================================================================
    // 3. `sample_gumbel_cta_fold` -> `lm_reduce_cta_tree`: full 248,320 VOCAB!
    // =========================================================================
    {
        let mut logits = vec![0.0f32; VOCAB];
        for (v, slot) in logits.iter_mut().enumerate() {
            *slot = ref_math::det_input(v * 5 + 11, 6.0);
        }
        let mut gmask = vec![0xBBBB_BBBBu32; GRAMMAR_MASK_WORDS];
        logits[123_456] = 100.0;
        gmask[123_456 >> 5] &= !(1u32 << (123_456 & 31)); // masked out by grammar
        logits[100_001] = 25.0;
        gmask[100_001 >> 5] |= 1u32 << (100_001 & 31);
        logits[200_001] = 22.0;
        gmask[200_001 >> 5] |= 1u32 << (200_001 & 31);

        let last_token = 100_001u32;
        let penalty = 5.0f32;
        let seed = 0x1357_9BDFu32;
        let step = 42u32;

        let d_logits = DeviceBuffer::from_host(&stream, &logits)?;
        let d_gmask = DeviceBuffer::from_host(&stream, &gmask)?;
        let mut d_bmaxv = DeviceBuffer::<f32>::zeroed(&stream, FUSED_CTAS)?;
        let mut d_bmaxi = DeviceBuffer::<i32>::zeroed(&stream, FUSED_CTAS)?;
        let mut d_tok = DeviceBuffer::<u32>::zeroed(&stream, 1)?;

        let prep_s = module.prepare_sample_gumbel_cta_fold(LaunchConfig1D::new(
            FUSED_CTAS as u32,
            BLOCK_256,
            0,
        ))?;
        let prep_r = module.prepare_lm_reduce_cta_tree(LaunchConfig1D::new(1, BLOCK_256, 0))?;

        // Test BOTH greedy (T = 0.0) and stochastic Gumbel-Max (T = 0.8)
        for temp in [0.0f32, 0.8f32] {
            module.sample_gumbel_cta_fold(
                &stream,
                &prep_s,
                &d_logits,
                &d_gmask,
                1u32,
                last_token,
                penalty,
                temp,
                seed,
                step,
                &mut d_bmaxv,
                &mut d_bmaxi,
            )?;
            module.lm_reduce_cta_tree(&stream, &prep_r, &d_bmaxv, &d_bmaxi, &mut d_tok)?;
            stream.synchronize()?;

            let got_tok = d_tok.to_host_vec(&stream)?[0];
            let exp_tok = ref_math::sample_gumbel_vocab_f64(
                &logits,
                Some(&gmask),
                last_token,
                penalty,
                temp,
                seed,
                step,
            );
            assert_eq!(got_tok, exp_tok, "sample_gumbel_cta_fold mismatch at temp={temp}");
            assert_ne!(got_tok, 123_456, "grammar-masked token leaked!");
        }
        println!(
            "  [3/12] PASS sample_gumbel_cta_fold -> lm_reduce_cta_tree (248,320 vocab x 376 CTAs, T=0.0 & T=0.8 + grammar)"
        );
    }

    // =========================================================================
    // 4. `sample_softmax_top_p_stage`: M=5 (B5) rows x 256 cands, top-p = 0.85
    // =========================================================================
    {
        let n_rows = 5usize; // M=5 (B5)
        let mut logits = vec![0.0f32; n_rows * TOP_P_CANDS];
        for r in 0..n_rows {
            for k in 0..TOP_P_CANDS {
                // Include large magnitude offset (tests numerical stability of max-subtraction).
                logits[r * TOP_P_CANDS + k] = 50.0 - (k as f32) * (0.07 + 0.02 * (r as f32));
            }
        }
        let last_token = 0u32;
        let penalty = 0.5f32;
        let temperature = 0.9f32;
        let top_p = 0.85f32;
        let u_draw = 0.62f32;

        let d_logits = DeviceBuffer::from_host(&stream, &logits)?;
        let mut d_probs = DeviceBuffer::<f32>::zeroed(&stream, n_rows * TOP_P_CANDS)?;
        let mut d_toks = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;

        let prep = module.prepare_sample_softmax_top_p_stage(LaunchConfig1D::new(
            n_rows as u32,
            BLOCK_256,
            0,
        ))?;
        module.sample_softmax_top_p_stage(
            &stream,
            &prep,
            &d_logits,
            last_token,
            penalty,
            temperature,
            top_p,
            u_draw,
            &mut d_probs,
            &mut d_toks,
        )?;
        stream.synchronize()?;

        let got_probs = d_probs.to_host_vec(&stream)?;
        let got_toks = d_toks.to_host_vec(&stream)?;
        let mut max_err = 0.0f64;
        for r in 0..n_rows {
            let (exp_probs, exp_tok) = ref_math::softmax_top_p_f64(
                &logits[r * TOP_P_CANDS..(r + 1) * TOP_P_CANDS],
                last_token,
                penalty,
                temperature,
                top_p,
                u_draw,
            );
            for k in 0..TOP_P_CANDS {
                let err = (got_probs[r * TOP_P_CANDS + k] as f64 - exp_probs[k]).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(err < 1e-5, "softmax_top_p prob err {err} at r={r} k={k}");
            }
            assert_eq!(got_toks[r], exp_tok, "softmax_top_p tok mismatch at r={r}");
        }
        println!(
            "  [4/12] PASS sample_softmax_top_p_stage (M=5 x 256 cands, top_p=0.85, max_err={max_err:.2e})"
        );
    }

    // =========================================================================
    // 5. `sample_collapse_transpose_stage`: W=8 rows x 4x2560 (HC_DIM=10_240)
    // =========================================================================
    {
        let n_rows = VERIFY_W;
        let mut xn = vec![0.0f32; n_rows * HC_DIM];
        let mut gate = vec![0.0f32; n_rows * HC_DIM];
        for i in 0..xn.len() {
            xn[i] = ref_math::det_input(i * 3 + 5, 3.0);
            gate[i] = ref_math::det_input(i * 7 + 19, 4.0);
        }
        let d_xn = DeviceBuffer::from_host(&stream, &xn)?;
        let d_gate = DeviceBuffer::from_host(&stream, &gate)?;
        let mut d_out = DeviceBuffer::<f32>::zeroed(&stream, n_rows * HIDDEN)?;

        let prep = module.prepare_sample_collapse_transpose_stage(LaunchConfig1D::new(
            1,
            BLOCK_256,
            0,
        ))?;
        for r in 0..n_rows {
            module.sample_collapse_transpose_stage(
                &stream,
                &prep,
                &d_xn,
                &d_gate,
                (r * HC_DIM) as u32,
                (r * HIDDEN) as u32,
                &mut d_out,
            )?;
        }
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        let mut max_err = 0.0f64;
        for r in 0..n_rows {
            let linear_ref = ref_math::collapse_4stream_f64(
                &xn[r * HC_DIM..(r + 1) * HC_DIM],
                &gate[r * HC_DIM..(r + 1) * HC_DIM],
            );
            // Verify exact inverse-swizzle bijection: every logical element `i` in `0..2560`
            // lands at its unique transposed-v4 bank-conflict-free LDS slot!
            let mut seen = vec![false; HIDDEN];
            for i in 0..HIDDEN {
                let kc = i / 512;
                let lane = (i % 512) / 16;
                let q = (i % 16) / 4;
                let rem = i % 4;
                let dst = (kc * 4 + q) * 128 + lane * 4 + rem;
                assert!(!seen[dst], "transpose swizzle collision at {dst}");
                seen[dst] = true;
                let err = (got[r * HIDDEN + dst] as f64 - linear_ref[i]).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(err < 1e-5, "collapse_transpose mismatch r={r} i={i} err={err}");
            }
            assert!(seen.iter().all(|&b| b));
        }
        println!(
            "  [5/12] PASS sample_collapse_transpose_stage (W=8 x 4x2560 bijection, max_err={max_err:.2e})"
        );
    }

    // =========================================================================
    // 6. `silu_scale_inplace` + 7. `silu_scale_vec4_inplace`:
    //    d_lo[320], b.lo[8*320], M=5*320, tail=323, zeros/extremes + prod `silu_scale`
    // =========================================================================
    {
        for n in [HC_LR, 5 * HC_LR, VERIFY_W * HC_LR, HC_LR + 3] {
            let mut host_x: Vec<f32> = (0..n).map(|i| ref_math::det_input(i * 11 + 1, 8.0)).collect();
            host_x[0] = 0.0;
            host_x[1] = -40.0;
            host_x[2] = 40.0;
            let mut d_x1 = DeviceBuffer::from_host(&stream, &host_x)?;
            let mut d_x4 = DeviceBuffer::from_host(&stream, &host_x)?;

            let blocks = (n as u32).div_ceil(BLOCK_256);
            let cfg = LaunchConfig1D::new(blocks, BLOCK_256, 0);
            let prep1 = module.prepare_silu_scale_inplace(cfg)?;
            module.silu_scale_inplace(&stream, &prep1, &mut d_x1, SILU_HEAD_SCALE)?;
            let prep4 = module.prepare_silu_scale_vec4_inplace(cfg)?;
            module.silu_scale_vec4_inplace(&stream, &prep4, &mut d_x4, SILU_HEAD_SCALE)?;
            stream.synchronize()?;

            let got1 = d_x1.to_host_vec(&stream)?;
            let got4 = d_x4.to_host_vec(&stream)?;
            for i in 0..n {
                let exp = ref_math::silu_scale_f64(host_x[i], SILU_HEAD_SCALE);
                let err = (got1[i] as f64 - exp).abs();
                assert!(err < 1e-5, "silu_scale_inplace n={n} i={i} err={err}");
                assert_eq!(got1[i].to_bits(), got4[i].to_bits(), "vec4 vs scalar bit parity");
            }

            // 3-way check with production `silu_scale` in `aks_rustgpu.ptx` at `HC_LR = 320`
            if n == HC_LR {
                if let Some(ref pm) = prod_mod {
                    if let Ok(pf) = pm.load_function("silu_scale") {
                        let d_xp = DeviceBuffer::from_host(&stream, &host_x)?;
                        let mut args = [
                            d_xp.cu_deviceptr() as u64,
                            SILU_HEAD_SCALE.to_bits() as u64,
                            n as u64,
                        ];
                        unsafe {
                            launch_prod_slots(&pf, (blocks, 1, 1), (256, 1, 1), &stream, &mut args)?;
                        }
                        stream.synchronize()?;
                        let pgot = d_xp.to_host_vec(&stream)?;
                        for i in 0..n {
                            assert!(
                                (pgot[i] - got1[i]).abs() < 1e-5,
                                "3-way prod silu_scale mismatch at {i}: {} vs {}",
                                pgot[i],
                                got1[i]
                            );
                        }
                        prod_cross_checks += 1;
                    }
                }
            }
        }
        println!("  [6/12] PASS silu_scale_inplace (320, 5*320, 8*320, 323 + zero/extreme)");
        println!("  [7/12] PASS silu_scale_vec4_inplace (K23 4-wide + tail 0-ULP scalar parity)");
    }

    // =========================================================================
    // 8. `silu_gate_residual`: `HIDDEN = 2560` + tail `2563`
    // =========================================================================
    {
        let n = HIDDEN + 3;
        let scale = 0.5f32;
        let gate: Vec<f32> = (0..n).map(|i| ref_math::det_input(i * 5 + 2, 5.0)).collect();
        let up: Vec<f32> = (0..n).map(|i| ref_math::det_input(i * 9 + 4, 3.0)).collect();
        let residual: Vec<f32> = (0..n).map(|i| ref_math::det_input(i * 15 + 8, 2.0)).collect();
        let d_g = DeviceBuffer::from_host(&stream, &gate)?;
        let d_u = DeviceBuffer::from_host(&stream, &up)?;
        let d_r = DeviceBuffer::from_host(&stream, &residual)?;
        let mut d_o = DeviceBuffer::<f32>::zeroed(&stream, n)?;

        let cfg = LaunchConfig1D::new((n as u32).div_ceil(BLOCK_256), BLOCK_256, 0);
        let prep = module.prepare_silu_gate_residual(cfg)?;
        module.silu_gate_residual(&stream, &prep, &d_g, &d_u, &d_r, scale, &mut d_o)?;
        stream.synchronize()?;

        let got = d_o.to_host_vec(&stream)?;
        for i in 0..n {
            let exp = ref_math::silu_scale_f64(gate[i], scale) * (up[i] as f64) + (residual[i] as f64);
            assert!((got[i] as f64 - exp).abs() < 1e-5, "silu_gate_residual mismatch at {i}");
        }
        println!("  [8/12] PASS silu_gate_residual (n={n}, full writes_all_elems)");
    }

    // =========================================================================
    // 9. `rc_canon_sample_rows`: 1024-thread canonical sampler on FULL 248,320 VOCAB!
    //    Tests M=5 (B5) vs solo M=1 batch invariance + 3-way check vs prod `rc_sample_rows`
    // =========================================================================
    {
        let n_rows = 5usize; // M=5 (B5)
        let mut logits = vec![0.0f32; n_rows * VOCAB];
        for i in 0..logits.len() {
            logits[i] = ref_math::det_input(i * 17 + 13, 4.0);
        }
        let last = vec![100u32, 200, 300, 400, 500];
        let pos_bank = vec![10i32, 11, 11, 12, 12, 13, 13, 14, 14, 15];
        let temperature = 0.7f32;
        let penalty = 1.25f32;
        let seed = 0xCAFE_BABEu32;

        let d_logits = DeviceBuffer::from_host(&stream, &logits)?;
        let d_last = DeviceBuffer::from_host(&stream, &last)?;
        let d_pos = DeviceBuffer::from_host(&stream, &pos_bank)?;
        let mut d_toks = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;

        let prep = module.prepare_rc_canon_sample_rows(LaunchConfig1D::new(
            n_rows as u32,
            BLOCK_1024,
            0,
        ))?;
        module.rc_canon_sample_rows(
            &stream,
            &prep,
            &d_logits,
            &d_last,
            &d_pos,
            VOCAB as u32,
            temperature,
            penalty,
            seed,
            &mut d_toks,
        )?;
        stream.synchronize()?;

        let got = d_toks.to_host_vec(&stream)?;
        for r in 0..n_rows {
            let exp = ref_math::sample_gumbel_vocab_f64(
                &logits[r * VOCAB..(r + 1) * VOCAB],
                None,
                last[r],
                penalty,
                temperature,
                seed,
                pos_bank[2 * r] as u32,
            );
            assert_eq!(got[r], exp, "rc_canon_sample_rows mismatch at row {r}");
        }

        // Batch-invariance check: row 3 solo (`M=1`) must emit the exact same token as inside `M=5`!
        let d_l3 = DeviceBuffer::from_host(&stream, &logits[3 * VOCAB..4 * VOCAB])?;
        let d_last3 = DeviceBuffer::from_host(&stream, &[last[3]])?;
        let d_pos3 = DeviceBuffer::from_host(&stream, &[pos_bank[6], pos_bank[7]])?;
        let mut d_tok3 = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
        let prep1 = module.prepare_rc_canon_sample_rows(LaunchConfig1D::new(1, BLOCK_1024, 0))?;
        module.rc_canon_sample_rows(
            &stream,
            &prep1,
            &d_l3,
            &d_last3,
            &d_pos3,
            VOCAB as u32,
            temperature,
            penalty,
            seed,
            &mut d_tok3,
        )?;
        stream.synchronize()?;
        assert_eq!(d_tok3.to_host_vec(&stream)?[0], got[3], "batch invariance violated!");

        // 3-way check against production `rc_sample_rows` in `aks_rustgpu.ptx`
        if let Some(ref pm) = prod_mod {
            if let Ok(pf) = pm.load_function("rc_sample_rows") {
                let d_ptoks = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;
                let mut args = [
                    d_logits.cu_deviceptr() as u64,
                    d_ptoks.cu_deviceptr() as u64,
                    d_last.cu_deviceptr() as u64,
                    VOCAB as u64,
                    temperature.to_bits() as u64,
                    penalty.to_bits() as u64,
                    seed as u64,
                    d_pos.cu_deviceptr() as u64,
                    n_rows as u64,
                ];
                unsafe {
                    launch_prod_slots(&pf, (n_rows as u32, 1, 1), (1024, 1, 1), &stream, &mut args)?;
                }
                stream.synchronize()?;
                let pgot = d_ptoks.to_host_vec(&stream)?;
                assert_eq!(pgot, got, "3-way prod mismatch: rc_sample_rows");
                prod_cross_checks += 1;
            }
        }
        println!("  [9/12] PASS rc_canon_sample_rows (1024-thr, M=5 x 248,320 full vocab + M=1 invariance)");
    }

    // =========================================================================
    // 10. `rc_splitk_canon_reduce`: W=8 x HC_LR=320 rows x ks=10 ascending sum
    // =========================================================================
    {
        let n_rows = VERIFY_W * HC_LR; // 2,560 rows = 8 verify rows x 320 HC_LR
        let part: Vec<f32> = (0..n_rows * RC_KS_HC_DOWN)
            .map(|i| ref_math::det_input(i * 23 + 3, 2.5))
            .collect();
        let d_part = DeviceBuffer::from_host(&stream, &part)?;
        let mut d_out = DeviceBuffer::<f32>::zeroed(&stream, n_rows)?;

        let prep = module.prepare_rc_splitk_canon_reduce(LaunchConfig1D::new(
            (n_rows as u32).div_ceil(BLOCK_256),
            BLOCK_256,
            0,
        ))?;
        module.rc_splitk_canon_reduce(&stream, &prep, &d_part, &mut d_out)?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        for r in 0..n_rows {
            // Check BOTH accuracy against f64 textbook sum AND 0-ULP canonical ascending f32 sum!
            let f64_sum: f64 = (0..RC_KS_HC_DOWN)
                .map(|s| part[r * RC_KS_HC_DOWN + s] as f64)
                .sum();
            let f32_asc: f32 = (0..RC_KS_HC_DOWN)
                .fold(0.0f32, |acc, s| acc + part[r * RC_KS_HC_DOWN + s]);
            assert!((got[r] as f64 - f64_sum).abs() < 1e-5);
            assert_eq!(got[r].to_bits(), f32_asc.to_bits());
        }
        println!("  [10/12] PASS rc_splitk_canon_reduce (W=8 x 320 rows x ks=10, 0-ULP ascending exact)");
    }

    // =========================================================================
    // 11. `m4_accept_walk_and_tok_bank`: 16-col branching tree + causal + force_miss
    //     + 3-way check against prod `lm_head_accept_walk`
    // =========================================================================
    {
        let n_batch = 2usize;
        let mut tgt = vec![0u32; n_batch * M4_MAX_COLS];
        let mut prop = vec![0u32; n_batch * M4_MAX_COLS];
        let mut parents = vec![-1i32; n_batch * M4_MAX_COLS];

        // Batch 0: branching tree `0 -> 1 -> 2 (miss), 0 -> 1 -> 3 -> 4 (hit)`
        parents[0..6].copy_from_slice(&[-1, 0, 1, 1, 3, 0]);
        prop[0..6].copy_from_slice(&[999, 101, 202, 303, 404, 505]);
        tgt[0..6].copy_from_slice(&[101, 303, 777, 404, 888, 666]);

        // Batch 1: 6-col chain all hit
        let b1 = M4_MAX_COLS;
        parents[b1..b1 + 6].copy_from_slice(&[-1, 0, 1, 2, 3, 4]);
        prop[b1..b1 + 6].copy_from_slice(&[999, 11, 22, 33, 44, 55]);
        tgt[b1..b1 + 6].copy_from_slice(&[11, 22, 33, 44, 55, 66]);

        let d_tgt = DeviceBuffer::from_host(&stream, &tgt)?;
        let d_prop = DeviceBuffer::from_host(&stream, &prop)?;
        let d_par = DeviceBuffer::from_host(&stream, &parents)?;
        let mut d_meta = DeviceBuffer::<u32>::zeroed(&stream, n_batch * 2)?;
        let mut d_path = DeviceBuffer::<u32>::zeroed(&stream, n_batch * M4_MAX_COLS)?;
        let mut d_bank = DeviceBuffer::<u32>::zeroed(&stream, n_batch * M4_MAX_COLS)?;

        let prep = module.prepare_m4_accept_walk_and_tok_bank(LaunchConfig1D::new(
            n_batch as u32,
            32,
            0,
        ))?;

        for force_miss in [false, true] {
            module.m4_accept_walk_and_tok_bank(
                &stream,
                &prep,
                &d_tgt,
                &d_prop,
                &d_par,
                6u32,
                1u32,
                u32::from(force_miss),
                &mut d_meta,
                &mut d_path,
                &mut d_bank,
            )?;
            stream.synchronize()?;

            let meta = d_meta.to_host_vec(&stream)?;
            let path = d_path.to_host_vec(&stream)?;
            let bank = d_bank.to_host_vec(&stream)?;
            for b in 0..n_batch {
                let off = b * M4_MAX_COLS;
                let (exp_depth, exp_corr, exp_path, exp_comm) = ref_math::spec_tree_accept_walk(
                    &tgt[off..off + M4_MAX_COLS],
                    &prop[off..off + M4_MAX_COLS],
                    Some(&parents[off..off + M4_MAX_COLS]),
                    6,
                    force_miss,
                );
                assert_eq!(meta[b * 2], exp_depth);
                assert_eq!(meta[b * 2 + 1], exp_corr);
                assert_eq!(&path[off..off + exp_path.len()], exp_path.as_slice());
                assert_eq!(&bank[off..off + exp_comm.len()], exp_comm.as_slice());
            }

            // 3-way check with production `lm_head_accept_walk`
            if !force_miss {
                if let Some(ref pm) = prod_mod {
                    if let Ok(pf) = pm.load_function("lm_head_accept_walk") {
                        let d_pmeta = DeviceBuffer::<u32>::zeroed(&stream, n_batch * 2)?;
                        let d_ppath = DeviceBuffer::<u32>::zeroed(&stream, n_batch * M4_MAX_COLS)?;
                        let mut args = [
                            d_tgt.cu_deviceptr() as u64,
                            d_prop.cu_deviceptr() as u64,
                            d_par.cu_deviceptr() as u64,
                            6u64,
                            M4_MAX_COLS as u64,
                            0u64,
                            d_pmeta.cu_deviceptr() as u64,
                            d_ppath.cu_deviceptr() as u64,
                        ];
                        unsafe {
                            launch_prod_slots(&pf, (n_batch as u32, 1, 1), (32, 1, 1), &stream, &mut args)?;
                        }
                        stream.synchronize()?;
                        assert_eq!(d_pmeta.to_host_vec(&stream)?, meta);
                        assert_eq!(d_ppath.to_host_vec(&stream)?, path);
                        prod_cross_checks += 1;
                    }
                }
            }
        }
        println!(
            "  [11/12] PASS m4_accept_walk_and_tok_bank (16-col tree + token-bank commit + force_miss)"
        );
    }

    // =========================================================================
    // 12. `m4_lm_reduce_mapped` (DraftVocab LUT) + `m4_conv_replay_accepted` (`10_240` GDN ch!)
    //     + 3-way check vs prod `lm_head_reduce_batch_rows_mapped` & `gdn_conv_replay_accepted`
    // =========================================================================
    {
        // 12a. `m4_lm_reduce_mapped` (W=8 verify rows x 4096 DraftVocab)
        let n_rows = VERIFY_W;
        let n_elems = 4096usize;
        let mut vals = vec![0.0f32; n_rows * n_elems];
        let idx = vec![0i32; n_rows * n_elems];
        let lut: Vec<u32> = (0..n_elems).map(|i| ((i * 59 + 17) % VOCAB) as u32).collect();
        for r in 0..n_rows {
            for j in 0..n_elems {
                vals[r * n_elems + j] = ref_math::det_input((r * n_elems + j) * 7 + 1, 5.0);
            }
            vals[r * n_elems + (17 + r * 131)] = 44.0;
        }
        let d_vals = DeviceBuffer::from_host(&stream, &vals)?;
        let d_idx = DeviceBuffer::from_host(&stream, &idx)?;
        let d_lut = DeviceBuffer::from_host(&stream, &lut)?;
        let mut d_out = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;

        let prep_m = module.prepare_m4_lm_reduce_mapped(LaunchConfig1D::new(
            n_rows as u32,
            BLOCK_256,
            0,
        ))?;
        module.m4_lm_reduce_mapped(
            &stream,
            &prep_m,
            &d_vals,
            &d_idx,
            &d_lut,
            n_elems as u32,
            0u32,
            1u32,
            &mut d_out,
        )?;
        stream.synchronize()?;
        let got_mapped = d_out.to_host_vec(&stream)?;
        for r in 0..n_rows {
            let local_win = ref_math::argmax_lowest_idx(&vals[r * n_elems..(r + 1) * n_elems], None);
            assert_eq!(got_mapped[r], lut[local_win as usize]);
        }
        if let Some(ref pm) = prod_mod {
            if let Ok(pf) = pm.load_function("lm_head_reduce_batch_rows_mapped") {
                let d_pout = DeviceBuffer::<u32>::zeroed(&stream, n_rows)?;
                let mut args = [
                    d_vals.cu_deviceptr() as u64,
                    0u64, // idx == null
                    d_lut.cu_deviceptr() as u64,
                    d_pout.cu_deviceptr() as u64,
                    n_rows as u64,
                    n_elems as u64,
                ];
                unsafe {
                    launch_prod_slots(&pf, (n_rows as u32, 1, 1), (256, 1, 1), &stream, &mut args)?;
                }
                stream.synchronize()?;
                assert_eq!(d_pout.to_host_vec(&stream)?, got_mapped);
                prod_cross_checks += 1;
            }
        }

        // 12b. `m4_conv_replay_accepted` on REAL `GDN_QKV_CHANNELS = 10_240` (`native_engine.rs:5949`)
        let channels = GDN_QKV_CHANNELS;
        let cur: Vec<f32> = (0..M4_MAX_COLS * channels)
            .map(|i| ref_math::det_input(i * 3 + 1, 4.0))
            .collect();
        let path: Vec<u32> = vec![0, 1, 3, 4, 7, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let d_cur = DeviceBuffer::from_host(&stream, &cur)?;
        let d_path = DeviceBuffer::from_host(&stream, &path)?;
        let prep_c = module.prepare_m4_conv_replay_accepted(LaunchConfig1D::new(
            (channels as u32).div_ceil(BLOCK_256),
            BLOCK_256,
            0,
        ))?;

        for depth in [0u32, 1u32, 3u32, 5u32] {
            let h0_init: Vec<f32> = (0..channels).map(|c| 100.0 + (c % 97) as f32).collect();
            let h1_init: Vec<f32> = (0..channels).map(|c| 200.0 + (c % 89) as f32).collect();
            let h2_init: Vec<f32> = (0..channels).map(|c| 300.0 + (c % 83) as f32).collect();
            let d_meta = DeviceBuffer::from_host(&stream, &[depth, 0u32])?;
            let mut d_h0 = DeviceBuffer::from_host(&stream, &h0_init)?;
            let mut d_h1 = DeviceBuffer::from_host(&stream, &h1_init)?;
            let mut d_h2 = DeviceBuffer::from_host(&stream, &h2_init)?;

            module.m4_conv_replay_accepted(
                &stream,
                &prep_c,
                &d_cur,
                &d_meta,
                &d_path,
                1u32,
                &mut d_h0,
                &mut d_h1,
                &mut d_h2,
            )?;
            stream.synchronize()?;

            let gh0 = d_h0.to_host_vec(&stream)?;
            let gh1 = d_h1.to_host_vec(&stream)?;
            let gh2 = d_h2.to_host_vec(&stream)?;
            let (eh0, eh1, eh2) = ref_math::conv_3tap_fifo_shift(
                &h0_init,
                &h1_init,
                &h2_init,
                &cur,
                channels,
                &path[0..=(depth as usize)],
            );
            assert_eq!(gh0, eh0);
            assert_eq!(gh1, eh1);
            assert_eq!(gh2, eh2);

            if depth == 3 {
                if let Some(ref pm) = prod_mod {
                    if let Ok(pf) = pm.load_function("gdn_conv_replay_accepted") {
                        let mut hist_packed = Vec::with_capacity(3 * channels);
                        hist_packed.extend_from_slice(&h0_init);
                        hist_packed.extend_from_slice(&h1_init);
                        hist_packed.extend_from_slice(&h2_init);
                        let d_phist = DeviceBuffer::from_host(&stream, &hist_packed)?;
                        let mut args = [
                            d_phist.cu_deviceptr() as u64,
                            d_cur.cu_deviceptr() as u64,
                            channels as u64,
                            d_meta.cu_deviceptr() as u64,
                            d_path.cu_deviceptr() as u64,
                        ];
                        unsafe {
                            launch_prod_slots(
                                &pf,
                                ((channels as u32).div_ceil(256), 1, 1),
                                (256, 1, 1),
                                &stream,
                                &mut args,
                            )?;
                        }
                        stream.synchronize()?;
                        let pgot = d_phist.to_host_vec(&stream)?;
                        assert_eq!(&pgot[0..channels], gh0.as_slice());
                        assert_eq!(&pgot[channels..2 * channels], gh1.as_slice());
                        assert_eq!(&pgot[2 * channels..3 * channels], gh2.as_slice());
                        prod_cross_checks += 1;
                    }
                }
            }
        }
        println!(
            "  [12/13] PASS m4_lm_reduce_mapped (W=8 x 4096 DraftVocab LUT) + m4_conv_replay_accepted (10,240 GDN ch, depth=0/1/3/5)"
        );
    }

    // =========================================================================
    // 13. `tree2_accept_walk_and_relocate`: Wave-6 8-node distinct-child Gumbel-Tree
    //     all 8 reachable paths + duplicate-sibling rejection + in-place == parallel copy
    // =========================================================================
    {
        // 9 batch cases:
        //   0: depth 0 miss `[0]`
        //   1: `0 -> 1` (depth 1)
        //   2: `0 -> 1 -> 2` (depth 2)
        //   3: `0 -> 1 -> 2 -> 3` (depth 3, full trunk)
        //   4: `0 -> 1 -> 7` (depth 2, non-contiguous jump win_row[2]=7 >= 2)
        //   5: `0 -> 4` (depth 1, win_row[1]=4 >= 1)
        //   6: `0 -> 4 -> 5` (depth 2, win_row=[0,4,5])
        //   7: `0 -> 6` (depth 1, win_row[1]=6 >= 1)
        //   8: duplicate sibling violation (`prop[1] == prop[4]`), must fail closed to depth=0
        let n_batch = 9usize;
        let base_prop: [u32; TREE2_NODES] = [900, 101, 202, 303, 404, 505, 606, 707];
        let mut prop = vec![0u32; n_batch * TREE2_NODES];
        let mut tgt = vec![0u32; n_batch * TREE2_NODES];
        let mut state_init = vec![0u32; n_batch * TREE2_NODES * TREE2_STATE_WIDTH];

        let tgt_cases: [[u32; TREE2_NODES]; 9] = [
            [999, 800, 801, 802, 803, 804, 805, 806], // 0: miss at root
            [101, 888, 801, 802, 803, 804, 805, 806], // 1: 0 -> 1
            [101, 202, 888, 802, 803, 804, 805, 806], // 2: 0 -> 1 -> 2
            [101, 202, 303, 888, 803, 804, 805, 806], // 3: 0 -> 1 -> 2 -> 3
            [101, 707, 801, 802, 803, 804, 805, 888], // 4: 0 -> 1 -> 7
            [404, 800, 801, 802, 888, 804, 805, 806], // 5: 0 -> 4
            [404, 800, 801, 802, 505, 888, 805, 806], // 6: 0 -> 4 -> 5
            [606, 800, 801, 802, 803, 804, 888, 806], // 7: 0 -> 6
            [101, 202, 303, 888, 803, 804, 805, 806], // 8: dup sibling (prop[4]=101)
        ];

        for b in 0..n_batch {
            let off = b * TREE2_NODES;
            prop[off..off + TREE2_NODES].copy_from_slice(&base_prop);
            if b == 8 {
                prop[off + 4] = prop[off + 1]; // violate sibling distinctness under root 0
            }
            tgt[off..off + TREE2_NODES].copy_from_slice(&tgt_cases[b]);
            for r in 0..TREE2_NODES {
                for l in 0..TREE2_STATE_WIDTH {
                    let idx = (b * TREE2_NODES + r) * TREE2_STATE_WIDTH + l;
                    state_init[idx] = ((b as u32) << 16) | ((r as u32) << 8) | (l as u32);
                }
            }
        }

        let d_prop = DeviceBuffer::from_host(&stream, &prop)?;
        let d_tgt = DeviceBuffer::from_host(&stream, &tgt)?;
        let mut d_meta = DeviceBuffer::<u32>::zeroed(&stream, n_batch * 4)?;
        let mut d_state = DeviceBuffer::from_host(&stream, &state_init)?;

        let prep = module.prepare_tree2_accept_walk_and_relocate(LaunchConfig1D::new(
            n_batch as u32,
            32,
            0,
        ))?;
        module.tree2_accept_walk_and_relocate(
            &stream,
            &prep,
            &d_prop,
            &d_tgt,
            TREE2_MASK,
            TREE2_DELTAS,
            &mut d_meta,
            &mut d_state,
        )?;
        stream.synchronize()?;

        let got_meta = d_meta.to_host_vec(&stream)?;
        let got_state = d_state.to_host_vec(&stream)?;
        let expected_depths = [0u32, 1, 2, 3, 2, 1, 2, 1, 0];
        for b in 0..n_batch {
            let p_off = b * TREE2_NODES;
            let s_off = b * TREE2_NODES * TREE2_STATE_WIDTH;
            let (exp_depth, exp_corr, exp_packed, exp_state) =
                ref_math::tree2_accept_walk_and_relocate_ref(
                    &prop[p_off..p_off + TREE2_NODES],
                    &tgt[p_off..p_off + TREE2_NODES],
                    TREE2_MASK,
                    TREE2_DELTAS,
                    &state_init[s_off..s_off + TREE2_NODES * TREE2_STATE_WIDTH],
                );
            assert_eq!(exp_depth, expected_depths[b], "ref depth mismatch at b={b}");
            assert_eq!(got_meta[b * 4], exp_depth, "tree2 depth mismatch at b={b}");
            assert_eq!(got_meta[b * 4 + 1], exp_corr, "tree2 correction mismatch at b={b}");
            assert_eq!(got_meta[b * 4 + 2], exp_packed, "tree2 packed_win_rows mismatch at b={b}");
            assert_eq!(
                &got_state[s_off..s_off + TREE2_NODES * TREE2_STATE_WIDTH],
                exp_state.as_slice(),
                "tree2 in-place ascending relocation diverged from parallel copy at b={b}"
            );
        }

        // Negative launch-contract checks: wrong block size & prop.len() < 8.
        assert!(
            module
                .prepare_tree2_accept_walk_and_relocate(LaunchConfig1D::new(1, 64, 0))
                .is_err()
        );
        let d_short = DeviceBuffer::<u32>::zeroed(&stream, 4)?;
        let prep1 = module.prepare_tree2_accept_walk_and_relocate(LaunchConfig1D::new(1, 32, 0))?;
        assert!(
            module
                .tree2_accept_walk_and_relocate(
                    &stream,
                    &prep1,
                    &d_short,
                    &d_tgt,
                    TREE2_MASK,
                    TREE2_DELTAS,
                    &mut d_meta,
                    &mut d_state,
                )
                .is_err()
        );
        println!(
            "  [13/13] PASS tree2_accept_walk_and_relocate (all 8 canonical paths + dup-sibling guard + alias-free relocation)"
        );
    }

    println!(
        "\nALL 14 LEAN-4 VERIFIED KERNELS IN `prove_sample_leaf` PASSED RTX PRO 6000 SELF-TESTS (independent textbook f64 FLASH_NEXT oracle + {prod_cross_checks}/6 live aks_rustgpu.ptx 3-way checks)!"
    );
    Ok(())
}
