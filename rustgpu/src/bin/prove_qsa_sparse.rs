//! Host driver & independent textbook-math GPU oracle for `verified::qsa_sparse`.
//!
//! Per anti-circularity verification rules:
//! - Every shape, page size, head count, and partial-slot budget is taken from the
//!   independent `FLASH_NEXT` architecture (`crates/core/src/lib.rs`) and host buffer
//!   allocations (`crates/engine/src/native_engine.rs`), including real 47K context
//!   (`prefix = 47,054`, `n_blocks = 11,763`, `92` KV pages, `QSA_HEADS = 24`,
//!   `QSA_HEAD_DIM = 256`, `PART_SLOTS = 24,576`, `chunks in {188, 94, 47}`).
//! - Every CPU oracle implements the textbook mathematical equation in `f64` (never
//!   calling device bit-tricks or kernel loops!).
//! - Negative launch-contract checks confirm invalid block dims & violated `requires`
//!   buffer lengths are rejected before launch.

#[path = "../verified/qsa_sparse.rs"]
pub mod qsa_sparse;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};

/// Deterministic SplitMix64 PRNG (zero external crate dependencies).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xFF) as u8
    }
    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

/// Independent textbook FP8 E4M3FN mathematical definition in `f64`
/// (`(-1)^s * 2^(e-7) * (1 + m/8)` for normal, `(-1)^s * 2^-9 * m` for subnormal,
/// NaN `0x7F`/`0xFF` -> `0.0`). Does NOT call `qsa_sparse::decode_e4m3_byte`.
fn textbook_e4m3_f64(bits: u8) -> f64 {
    let sign = if (bits & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as f64;
    if exp == 15 && (bits & 0x07) == 7 {
        return 0.0;
    }
    if exp == 0 {
        sign * mant * 2.0f64.powi(-9)
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f64.powi(exp - 7)
    }
}

/// Independent textbook Lightning Indexer equation:
/// `score(g) = (1 / sqrt(128)) * sum_{h=0..4} max(0, dot(Q[h], K[phys(g)]))`.
fn textbook_indexer_scores(
    q_e4m3: &[u8],
    k_cache_e4m3: &[u8],
    page_table: &[u32],
    use_paged: bool,
    n_blocks: usize,
) -> Vec<f64> {
    let scale = 1.0f64 / (128.0f64).sqrt();
    let mut out = vec![0.0f64; n_blocks];
    for g in 0..n_blocks {
        let phys_blk = if use_paged {
            let pg = g / 128;
            let pp = page_table[pg] as usize;
            pp * 128 + (g % 128)
        } else {
            g
        };
        let mut relu_sum = 0.0f64;
        for h in 0..4 {
            let mut dot = 0.0f64;
            for d in 0..128 {
                let qv = textbook_e4m3_f64(q_e4m3[h * 128 + d]);
                let kv = textbook_e4m3_f64(k_cache_e4m3[phys_blk * 128 + d]);
                dot += qv * kv;
            }
            if dot > 0.0 {
                relu_sum += dot;
            }
        }
        out[g] = relu_sum * scale;
    }
    out
}

/// Independent textbook Top-K selection: sort directly on floating-point values
/// descending (NaNs lowest), tie-break by smallest block index, then return
/// ascending block IDs. Never uses `float_to_ordered_bits` or radix passes.
fn textbook_top_k(scores: &[f32], k: usize) -> Vec<i32> {
    if scores.len() <= k {
        return (0..scores.len() as i32).collect();
    }
    let mut pairs: Vec<(f32, usize)> = scores.iter().copied().enumerate().map(|(i, s)| (s, i)).collect();
    pairs.sort_by(|&(sa, ia), &(sb, ib)| {
        let na = sa.is_nan();
        let nb = sb.is_nan();
        match (na, nb) {
            (true, true) => ia.cmp(&ib),
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => sb
                .total_cmp(&sa)
                .then_with(|| ia.cmp(&ib)),
        }
    });
    let mut ids: Vec<i32> = pairs[..k].iter().map(|&(_, id)| id as i32).collect();
    ids.sort_unstable();
    ids
}

/// Independent textbook multi-chunk FlashAttention partial merge + sigmoid output gate in `f64`.
fn textbook_merge_quad4(
    part_o: &[f32],
    part_m: &[f32],
    part_l: &[f32],
    gates: &[f32],
    live_rows: usize,
    padded_rows: usize,
    heads: usize,
    chunks: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; padded_rows * heads * 256];
    for r in 0..live_rows {
        for h in 0..heads {
            let base = (r * heads + h) * chunks;
            let mut m_glob = f64::NEG_INFINITY;
            for c in 0..chunks {
                let mv = part_m[base + c] as f64;
                if mv > m_glob {
                    m_glob = mv;
                }
            }
            let mut l_tot = 0.0f64;
            let mut acc = [0.0f64; 256];
            for c in 0..chunks {
                let w = ((part_m[base + c] as f64) - m_glob).exp();
                l_tot += (part_l[base + c] as f64) * w;
                let p_off = (base + c) * 256;
                for d in 0..256 {
                    acc[d] += (part_o[p_off + d] as f64) * w;
                }
            }
            let o_off = (r * heads + h) * 256;
            for d in 0..256 {
                let norm = if l_tot > 0.0 { acc[d] / l_tot } else { 0.0 };
                let g = gates[o_off + d] as f64;
                let sig = 1.0 / (1.0 + (-g).exp());
                out[o_off + d] = norm * sig;
            }
        }
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { qsa_sparse::kernels::load(&ctx) }?;
    let mut rng = Rng(0x474B_5153_4150_3301);

    // =========================================================================
    // Test 1: `qsa_idx_score_anchor_e4m3` at real 47K context (`n_blocks=11,763`)
    //         in BOTH paged (92 shuffled KV pages) and contiguous layouts!
    // =========================================================================
    let n_blocks_47k: usize = 11_763; // floor(47,054 / 4)
    let n_pages_47k: usize = n_blocks_47k.div_ceil(qsa_sparse::KV_PAGE_BLOCKS); // 92
    let pool_blocks = n_pages_47k * qsa_sparse::KV_PAGE_BLOCKS; // 11,776

    let mut q_e4m3 = vec![0u8; qsa_sparse::QSA_INDEX_Q_DIM];
    for b in &mut q_e4m3 {
        // Avoid exponent=15 mant=7 (NaN) on most dims, include subnormals & negatives.
        let v = rng.next_u8();
        *b = if (v & 0x7F) == 0x7F { 0x38 } else { v & 0xBF };
    }
    // Explicitly test NaN E4M3 codes (0x7F, 0xFF) and subnormals (0x01, 0x81) on head 0.
    q_e4m3[0] = 0x7F;
    q_e4m3[1] = 0xFF;
    q_e4m3[2] = 0x01;
    q_e4m3[3] = 0x81;

    let mut k_cache = vec![0u8; pool_blocks * qsa_sparse::QSA_INDEX_HEAD_DIM];
    for b in &mut k_cache {
        let v = rng.next_u8();
        *b = if (v & 0x7F) == 0x7F { 0x00 } else { v & 0xBF };
    }
    // Non-trivial shuffled physical page table (92 pages).
    let mut page_table: Vec<u32> = (0..n_pages_47k as u32).collect();
    for i in (1..n_pages_47k).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        page_table.swap(i, j);
    }

    let d_q = DeviceBuffer::from_host(&stream, &q_e4m3)?;
    let d_k = DeviceBuffer::from_host(&stream, &k_cache)?;
    let d_pt = DeviceBuffer::from_host(&stream, &page_table)?;
    let mut d_scores = DeviceBuffer::from_host(&stream, &vec![0.0f32; n_blocks_47k])?;

    let grid_idx = (n_blocks_47k as u32).div_ceil(8);
    let cfg_idx = LaunchConfig1D::new(grid_idx, qsa_sparse::BLOCK_SIZE, 0);
    let prep_idx = module.prepare_qsa_idx_score_anchor_e4m3(cfg_idx)?;

    // Paged mode (`use_paged = 1`).
    module.qsa_idx_score_anchor_e4m3(
        &stream,
        &prep_idx,
        &d_q,
        &d_k,
        &d_pt,
        1u32,
        n_blocks_47k as u32,
        &mut d_scores,
    )?;
    stream.synchronize()?;
    let got_paged = d_scores.to_host_vec(&stream)?;
    let exp_paged = textbook_indexer_scores(&q_e4m3, &k_cache, &page_table, true, n_blocks_47k);
    let mut max_err_idx = 0.0f64;
    for i in 0..n_blocks_47k {
        let err = ((got_paged[i] as f64) - exp_paged[i]).abs();
        if err > max_err_idx {
            max_err_idx = err;
        }
        assert!(
            err <= 2e-3 + 1e-5 * exp_paged[i].abs(),
            "qsa_idx_score_anchor_e4m3 paged mismatch at {i}: got {}, exp {}",
            got_paged[i],
            exp_paged[i]
        );
    }

    // Contiguous mode (`use_paged = 0`).
    module.qsa_idx_score_anchor_e4m3(
        &stream,
        &prep_idx,
        &d_q,
        &d_k,
        &d_pt,
        0u32,
        n_blocks_47k as u32,
        &mut d_scores,
    )?;
    stream.synchronize()?;
    let got_contig = d_scores.to_host_vec(&stream)?;
    let exp_contig = textbook_indexer_scores(&q_e4m3, &k_cache, &page_table, false, n_blocks_47k);
    for i in 0..n_blocks_47k {
        let err = ((got_contig[i] as f64) - exp_contig[i]).abs();
        assert!(
            err <= 2e-3 + 1e-5 * exp_contig[i].abs(),
            "qsa_idx_score_anchor_e4m3 contig mismatch at {i}: got {}, exp {}",
            got_contig[i],
            exp_contig[i]
        );
    }

    // Negative launch-contract check: wrong block size 128 != 256 must fail before launch.
    assert!(
        module
            .prepare_qsa_idx_score_anchor_e4m3(LaunchConfig1D::new(grid_idx, 128, 0))
            .is_err(),
        "qsa_idx_score_anchor_e4m3 failed to reject block size 128"
    );
    println!(
        "PASS [1/6] qsa_idx_score_anchor_e4m3: 47K n_blocks={n_blocks_47k} (92 shuffled pages + contig, max_err={max_err_idx:.3e})"
    );

    // =========================================================================
    // Test 2 & 3: Full 4-Pass Radix Top-512 (`qsa_top512_radix_hist_pivot`) +
    //             Deterministic Pull-Compaction (`qsa_top512_compact_scan`)
    //             on 47K scores (real scores + adversarial tie-heavy scores!)
    // =========================================================================
    let test_distributions: Vec<(&str, Vec<f32>)> = vec![
        ("47K-indexer-scores", got_paged.clone()),
        ("47K-tie-heavy+neg+nan", {
            let mut v = vec![0.0f32; n_blocks_47k];
            for (i, slot) in v.iter_mut().enumerate() {
                *slot = if i % 29 == 0 {
                    // 406 blocks above tie threshold
                    10.0 + (i as f32) * 1e-3
                } else if i % 7 == 0 {
                    // >1,600 exact ties right at threshold 3.5!
                    3.5f32
                } else if i % 101 == 0 {
                    f32::NAN
                } else if i % 3 == 0 {
                    -rng.next_f32_range(0.0, 50.0)
                } else {
                    rng.next_f32_range(-2.0, 3.49)
                };
            }
            v
        }),
    ];

    for (label, scores_vec) in &test_distributions {
        let n_sc = scores_vec.len();
        let d_sc = DeviceBuffer::from_host(&stream, scores_vec)?;
        let mut d_hist = DeviceBuffer::from_host(&stream, &vec![0u32; 256])?;
        let mut d_desc = DeviceBuffer::from_host(&stream, &vec![0u32; 256])?;
        let mut d_piv = DeviceBuffer::from_host(&stream, &vec![0u32; 4])?;

        let cfg_rad = LaunchConfig1D::new(1, qsa_sparse::BLOCK_SIZE, 0);
        let prep_rad = module.prepare_qsa_top512_radix_hist_pivot(cfg_rad)?;

        let mut prefix = 0u32;
        let mut mask = 0u32;
        let mut rem_k = qsa_sparse::IDX_TOP_K as u32;
        let mut done = false;

        for pass in 0..4u32 {
            if done {
                break;
            }
            let shift = 24 - pass * 8;
            module.qsa_top512_radix_hist_pivot(
                &stream,
                &prep_rad,
                &d_sc,
                prefix,
                mask,
                shift,
                rem_k,
                n_sc as u32,
                n_sc as u32,
                &mut d_hist,
                &mut d_desc,
                &mut d_piv,
            )?;
            stream.synchronize()?;

            let piv = d_piv.to_host_vec(&stream)?;
            let hist = d_hist.to_host_vec(&stream)?;
            let desc = d_desc.to_host_vec(&stream)?;
            let piv_b = piv[0];
            let new_rem = piv[1];
            let acc_ge = piv[2];
            let total_active = piv[3];

            // Verify histogram sum == total_active and descending exclusive prefix consistency.
            let h_sum: u32 = hist.iter().sum();
            assert_eq!(h_sum, total_active, "{label} pass {pass}: hist sum mismatch");
            let mut running = 0u32;
            for b in (0..256usize).rev() {
                assert_eq!(desc[b], running, "{label} pass {pass}: desc_exc[{b}] mismatch");
                running += hist[b];
            }
            assert!(piv_b < 256, "{label} pass {pass}: expected valid pivot bucket");

            prefix |= piv_b << shift;
            mask |= 0xFFu32 << shift;
            if pass < 3 && acc_ge != 0 {
                // Exact boundary: all `>= prefix` fit exactly 512 elements.
                rem_k = qsa_sparse::IDX_TOP_K as u32;
                done = true;
            } else {
                rem_k = new_rem;
            }
        }
        let threshold_bits = prefix;
        let needed_equal = rem_k;

        // Run multi-CTA `qsa_top512_compact_scan`:
        // Pass A: gather per-CTA `eq_counts` (with zeroed `eq_before_cta`), compute
        // exclusive prefix sum across CTAs, then Pass B: pull-compact deterministic Top-512!
        let n_ctas = n_sc.div_ceil(256);
        let cfg_cmp = LaunchConfig1D::new(n_ctas as u32, qsa_sparse::BLOCK_SIZE, 0);
        let prep_cmp = module.prepare_qsa_top512_compact_scan(cfg_cmp)?;

        let d_eq_zero = DeviceBuffer::from_host(&stream, &vec![0u32; n_ctas])?;
        let mut d_ids = DeviceBuffer::from_host(&stream, &vec![-1i32; n_ctas * 256])?;
        let mut d_cnts = DeviceBuffer::from_host(&stream, &vec![0u32; n_ctas])?;
        let mut d_eq_cnts = DeviceBuffer::from_host(&stream, &vec![0u32; n_ctas])?;

        module.qsa_top512_compact_scan(
            &stream,
            &prep_cmp,
            &d_sc,
            &d_eq_zero,
            threshold_bits,
            needed_equal,
            n_sc as u32,
            &mut d_ids,
            &mut d_cnts,
            &mut d_eq_cnts,
        )?;
        stream.synchronize()?;

        let eq_cnts = d_eq_cnts.to_host_vec(&stream)?;
        let mut eq_before = vec![0u32; n_ctas];
        let mut acc_eq = 0u32;
        for c in 0..n_ctas {
            eq_before[c] = acc_eq;
            acc_eq += eq_cnts[c];
        }
        let d_eq_before = DeviceBuffer::from_host(&stream, &eq_before)?;

        module.qsa_top512_compact_scan(
            &stream,
            &prep_cmp,
            &d_sc,
            &d_eq_before,
            threshold_bits,
            needed_equal,
            n_sc as u32,
            &mut d_ids,
            &mut d_cnts,
            &mut d_eq_cnts,
        )?;
        stream.synchronize()?;

        let raw_ids = d_ids.to_host_vec(&stream)?;
        let cnts = d_cnts.to_host_vec(&stream)?;
        let mut got_top512 = Vec::with_capacity(qsa_sparse::IDX_TOP_K);
        for c in 0..n_ctas {
            let take_c = cnts[c] as usize;
            for j in 0..take_c {
                let id = raw_ids[c * 256 + j];
                assert!(id >= 0, "{label}: negative compacted ID at cta={c} j={j}");
                got_top512.push(id);
            }
            for j in take_c..256 {
                assert_eq!(raw_ids[c * 256 + j], -1, "{label}: expected -1 sentinel");
            }
        }
        let exp_top512 = textbook_top_k(scores_vec, qsa_sparse::IDX_TOP_K);
        assert_eq!(
            got_top512.len(),
            qsa_sparse::IDX_TOP_K,
            "{label}: expected 512 selected blocks, got {}",
            got_top512.len()
        );
        assert_eq!(
            got_top512, exp_top512,
            "{label}: GPU 4-pass radix + pull-compaction Top-512 diverged from textbook CPU sort!"
        );
    }
    println!(
        "PASS [2&3/6] qsa_top512_radix_hist_pivot + qsa_top512_compact_scan: exact 512/512 ascending-ID match on 47K real scores & tie-heavy+NaN distribution"
    );

    // =========================================================================
    // Test 4: `qsa_sparse_dyn_part_bounds` across ALL `live_rows in 1..=8`
    //         (`W=1..2 -> 188`, `W=3..4 -> 94`, `W=5..8 -> 47`) + negative `requires` check
    // =========================================================================
    for live_rows in 1..=8u32 {
        let chunks = qsa_sparse::dyn_verify_chunks(live_rows) as usize;
        let total_slots = (live_rows as usize) * qsa_sparse::QSA_HEADS * chunks;
        assert!(total_slots <= qsa_sparse::VERIFY_PART_USED);
        assert!(total_slots <= qsa_sparse::PART_SLOTS);

        let pm: Vec<f32> = (0..total_slots).map(|i| -5.0 + (i % 13) as f32).collect();
        let pl: Vec<f32> = (0..total_slots).map(|i| 0.25 + (i % 7) as f32 * 0.5).collect();
        let d_pm = DeviceBuffer::from_host(&stream, &pm)?;
        let d_pl = DeviceBuffer::from_host(&stream, &pl)?;
        let mut d_slot = DeviceBuffer::from_host(&stream, &vec![0u32; total_slots])?;
        let mut d_sl = DeviceBuffer::from_host(&stream, &vec![0.0f32; total_slots])?;

        let grid = (total_slots as u32).div_ceil(qsa_sparse::BLOCK_SIZE);
        let prep = module.prepare_qsa_sparse_dyn_part_bounds(LaunchConfig1D::new(
            grid,
            qsa_sparse::BLOCK_SIZE,
            0,
        ))?;
        module.qsa_sparse_dyn_part_bounds(&stream, &prep, &d_pm, &d_pl, live_rows, &mut d_slot, &mut d_sl)?;
        stream.synchronize()?;

        let got_slot = d_slot.to_host_vec(&stream)?;
        let got_sl = d_sl.to_host_vec(&stream)?;
        for i in 0..total_slots {
            assert_eq!(
                got_slot[i],
                (1u32 << 31) | (i as u32),
                "dyn_part_bounds slot mismatch W={live_rows} chunks={chunks} i={i}"
            );
            assert!((got_sl[i] - pl[i]).abs() < 1e-6);
        }

        // Negative `requires` check on W=8: undersized `part_m_in` must be rejected by contract!
        if live_rows == 8 {
            let short_pm = DeviceBuffer::from_host(&stream, &pm[..total_slots - 1])?;
            assert!(
                module
                    .qsa_sparse_dyn_part_bounds(
                        &stream,
                        &prep,
                        &short_pm,
                        &d_pl,
                        live_rows,
                        &mut d_slot,
                        &mut d_sl
                    )
                    .is_err(),
                "launch contract failed to reject undersized part_m_in"
            );
        }
    }
    println!(
        "PASS [4/6] qsa_sparse_dyn_part_bounds: all W=1..=8 regimes (188/94/47 chunks, max 9,024 <= 24,576 PART_SLOTS, negative `requires` rejected)"
    );

    // =========================================================================
    // Test 5: `qsa_merge_quad4_verified` across ALL 3 chunk regimes + W=5 tail
    //         (`W=2/188`, `W=4/94`, `W=5/47` padded-tail zero, `W=8/47`)
    // =========================================================================
    let mut max_err_merge = 0.0f64;
    for &(live_rows, chunks) in &[(2usize, 188usize), (4, 94), (5, 47), (8, 47)] {
        let row_groups = live_rows.div_ceil(4);
        let padded_rows = row_groups * 4;
        let heads = qsa_sparse::QSA_HEADS; // 24
        let total_slots = live_rows * heads * chunks;

        let mut part_o = vec![0.0f32; total_slots * qsa_sparse::QSA_HEAD_DIM];
        let mut part_m = vec![0.0f32; total_slots];
        let mut part_l = vec![0.0f32; total_slots];
        let mut gates = vec![0.0f32; padded_rows * heads * qsa_sparse::QSA_HEAD_DIM];

        for v in &mut part_o {
            *v = rng.next_f32_range(-2.0, 2.0);
        }
        for (i, m) in part_m.iter_mut().enumerate() {
            // Mix large dynamic range logits + masked chunks (`-1e30`).
            *m = if i % 17 == 0 {
                -1e30f32
            } else {
                rng.next_f32_range(-40.0, 40.0)
            };
        }
        for (i, l) in part_l.iter_mut().enumerate() {
            *l = if part_m[i] < -1e20 {
                0.0f32
            } else {
                rng.next_f32_range(0.1, 10.0)
            };
        }
        // Edge case on row 0, head 23: all chunks masked (`l = 0`) -> must output exact `0.0` (no NaN!).
        for c in 0..chunks {
            let slot = (0 * heads + 23) * chunks + c;
            part_m[slot] = -1e30f32;
            part_l[slot] = 0.0f32;
        }
        for g in &mut gates {
            *g = rng.next_f32_range(-6.0, 6.0);
        }

        let d_po = DeviceBuffer::from_host(&stream, &part_o)?;
        let d_pm = DeviceBuffer::from_host(&stream, &part_m)?;
        let d_pl = DeviceBuffer::from_host(&stream, &part_l)?;
        let d_gates = DeviceBuffer::from_host(&stream, &gates)?;
        // Pre-fill output with non-zero sentinel so padded-tail zeroing on W=5 is truly tested!
        let mut d_out = DeviceBuffer::from_host(
            &stream,
            &vec![999.0f32; padded_rows * heads * qsa_sparse::QSA_HEAD_DIM],
        )?;

        let grid_m = (heads * row_groups) as u32;
        let prep_m = module.prepare_qsa_merge_quad4_verified(LaunchConfig1D::new(
            grid_m,
            qsa_sparse::BLOCK_SIZE,
            0,
        ))?;
        module.qsa_merge_quad4_verified(
            &stream,
            &prep_m,
            &d_po,
            &d_pm,
            &d_pl,
            &d_gates,
            live_rows as u32,
            chunks as u32,
            &mut d_out,
        )?;
        stream.synchronize()?;

        let got = d_out.to_host_vec(&stream)?;
        let exp = textbook_merge_quad4(&part_o, &part_m, &part_l, &gates, live_rows, padded_rows, heads, chunks);
        for rg in 0..row_groups {
            for h in 0..heads {
                let cta_base = (rg * heads + h) * 1024;
                for j in 0..4 {
                    let r = rg * 4 + j;
                    for d in 0..256 {
                        let got_v = got[cta_base + j * 256 + d];
                        let exp_v = exp[(r * heads + h) * 256 + d];
                        assert!(
                            !got_v.is_nan(),
                            "NaN in qsa_merge_quad4_verified W={live_rows} chunks={chunks} r={r} h={h} d={d}"
                        );
                        let err = ((got_v as f64) - exp_v).abs();
                        if err > max_err_merge {
                            max_err_merge = err;
                        }
                        assert!(
                            err <= 2e-4 + 1e-4 * exp_v.abs(),
                            "qsa_merge_quad4_verified mismatch W={live_rows} chunks={chunks} r={r} h={h} d={d}: got {got_v}, exp {exp_v}"
                        );
                        if r >= live_rows {
                            assert_eq!(got_v, 0.0f32, "padded row {r} not zeroed at h={h} d={d}");
                        }
                    }
                }
            }
        }
    }
    println!(
        "PASS [5/6] qsa_merge_quad4_verified: W=2/188, W=4/94, W=5/47 (padded-tail zero), W=8/47 across 24 heads x 256 dims (max_err={max_err_merge:.3e})"
    );

    // =========================================================================
    // Test 6: `qsa_sparse_vpos_causal_map` at 47K context (`prefix=47,054`,
    //         `k_cnt=512`, unpooled causal tail + future-row causal clamp + paged KV)
    // =========================================================================
    let prefix_47k = 47_054usize;
    let tail_start = (prefix_47k / 4) * 4; // 47,052
    let top512_ids = textbook_top_k(&got_paged, qsa_sparse::IDX_TOP_K);
    let d_bids = DeviceBuffer::from_host(&stream, &top512_ids)?;
    // Test verify row `r = 3` (`raw_npos = prefix + 4 = 47,058`), plus out-of-range virtual tail positions!
    let raw_npos = prefix_47k + 4;
    let v_len = 512 * 4 + 16; // 2,064 virtual slots (2,048 selected + 6 valid tail + 10 masked future)
    let mut d_phys = DeviceBuffer::from_host(&stream, &vec![0u32; v_len])?;

    let cfg_vm = LaunchConfig1D::new((v_len as u32).div_ceil(qsa_sparse::BLOCK_SIZE), qsa_sparse::BLOCK_SIZE, 0);
    let prep_vm = module.prepare_qsa_sparse_vpos_causal_map(cfg_vm)?;
    module.qsa_sparse_vpos_causal_map(
        &stream,
        &prep_vm,
        &d_bids,
        &d_pt,
        qsa_sparse::IDX_TOP_K as u32,
        tail_start as u32,
        raw_npos as u32,
        1u32,
        &mut d_phys,
    )?;
    stream.synchronize()?;

    let got_phys = d_phys.to_host_vec(&stream)?;
    for vi in 0..v_len {
        let p = if vi < 512 * 4 {
            let bid = top512_ids[vi / 4];
            (bid as usize) * 4 + (vi % 4)
        } else {
            tail_start + (vi - 512 * 4)
        };
        let exp = if p < raw_npos {
            let pg = p / 512;
            page_table[pg] * 512 + (p % 512) as u32
        } else {
            u32::MAX
        };
        assert_eq!(got_phys[vi], exp, "vpos_causal_map mismatch at vi={vi} (p={p})");
    }
    println!(
        "PASS [6/6] qsa_sparse_vpos_causal_map: 47K prefix={prefix_47k} raw_npos={raw_npos} (2,048 Top-512 + 6 tail + 10 causal-masked slots, paged 92 pages)"
    );

    println!(
        "\nALL 6/6 VERIFIED QSA SPARSE KERNELS PASSED LIVE RTX PRO 6000 ORACLE!"
    );
    Ok(())
}
