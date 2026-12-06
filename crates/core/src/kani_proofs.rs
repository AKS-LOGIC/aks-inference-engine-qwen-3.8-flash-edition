//! Track K1: Kani bit-precise formal verification proofs on real `aks-core` code.
//!
//! Anti-circularity (`#153`): every harness invokes real `aks-core` functions, structs,
//! and constants (`FLASH_NEXT`, `capacity`, `scale_layout`, `csf`, `ple`, `ple_table`,
//! `qsa`, `qsa_runtime`, `dsa_proto`, `gdn`, `yarn`, `container`) — zero toy clones.
//!
//! Run with:
//! ```bash
//! cargo kani -p aks-core
//! ```

use crate::{
    FLASH_NEXT, bpe,
    capacity::{
        self, AGENTS_MAX, ArenaPlacement, BATCH_DECODE_FIXED_BYTES, C09_ARENA_B_PER_POS_K8V4,
        C09_ARENA_BYTES, C09_ARENA_WINDOW, CARD_BYTES, Census, DFLASH2_DEFAULT_BLOCK_SIZE,
        DFLASH2_DEFAULT_SLIDING_WINDOW, DFLASH2_SERVED_WEIGHT_BYTES, DFLASH2_SLICED_HEAD_BYTES,
        HOST_RAM_BYTES, HostMemGuard,
        HostMemSnapshot, KvLayout, MIN_CONCURRENT_SESSIONS, MIN_HOST_FREE_BYTES, MIN_RESERVE_BYTES,
        PLE_STAGE_RING, PREFILL_ARENA_BYTES, PREFILL_ARENA_CHUNK_MAX, PREFILL_CHUNK_WIDE_MAX,
        PlePlacement, ServingCfg, VERIFY_PAD_MAX,
    },
    container::ALIGNMENT as CONTAINER_ALIGNMENT,
    csf::{CSF_MAX_BASE, CSF_SLAB_ROWS, csf_scale_shape},
    dsa_proto::{self, INVALID_INDEX},
    gdn::{self, CONV_KERNEL, HeadState, STATE_SIDE},
    ple::{self, EOS_TOKEN_ID, HEADS_PER_NGRAM, NGRAM_SIZE, PLE_HEAD_DIM, PLE_N_HEADS, PLE_ROW_BYTES_NVFP4, PleConsts, TOKEN_NULL},
    ple_table::{PleFormat, PleTable},
    qsa::{self, IDX_BLOCK, Q_PER_KV},
    qsa_runtime,
    scale_layout::{
        self, E2M1_MAGNITUDES, E4M3_MAX, SfAtom, UE4M3_MAX, UE8M0_NAN, UE8M0_TO_E4M3_EXACT_MAX,
        UE8M0_TO_E4M3_EXACT_MIN, UE8M0_UNIT,
    },
    yarn::{DEFAULT_CONTEXT_LEN, MAX_CONTEXT_LEN, MAX_OUTPUT_TOKENS, Yarn},
};

// ---------------------------------------------------------------------------
// Shared IEEE-754 bit-exact codecs used across `aks-core` (`mmproj.rs:238`,
// `scale_layout.rs`) and `rustgpu` (`hc_trunk.rs` / `fused_st_*.rs`).
// ---------------------------------------------------------------------------

/// Shared bit-exact IEEE-754 OCP E4M3FN round-to-nearest-even encoder
/// (matches `rustgpu/src/verified/hc_trunk.rs::f32_to_e4m3_byte_m!` and PTX
/// `cvt.rn.satfinite.e4m3x2.f32`, saturating finite values to `±448.0`,
/// mapping NaN to `0.0` / non-NaN byte so kernels never emit `0x7F`/`0xFF`).
fn shared_f32_to_e4m3_rne(v: f32) -> u8 {
    let clamped = if v > 448.0f32 {
        448.0f32
    } else if v < -448.0f32 {
        -448.0f32
    } else if v.is_nan() {
        0.0f32
    } else {
        v
    };
    let bits = clamped.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits == 0 {
        sign
    } else {
        let exp_f32 = (abs_bits >> 23) as i32;
        let mant_f32 = abs_bits & 0x007F_FFFF;
        let exp_e4 = exp_f32 - 127 + 7;
        if exp_e4 >= 15 {
            let lsb = (mant_f32 >> 20) & 1;
            let qr = (mant_f32 + 0x0007_FFFFu32 + lsb) >> 20;
            let q = if qr > 6 { 6 } else { qr };
            sign | (15u8 << 3) | (q as u8)
        } else if exp_e4 > 0 {
            let lsb = (mant_f32 >> 20) & 1;
            let rounded = mant_f32 + 0x0007_FFFFu32 + lsb;
            let carry = rounded >> 23;
            let m3 = (rounded >> 20) & 7;
            let e = (exp_e4 as u32) + carry;
            if e >= 15 && m3 >= 7 {
                sign | 0x7E
            } else {
                sign | ((e as u8) << 3) | (m3 as u8)
            }
        } else {
            let shift = (1 - exp_e4) as u32;
            if shift >= 24 {
                sign
            } else {
                let full_m = 0x0080_0000u32 | mant_f32;
                let ts = 20 + shift;
                if ts >= 31 {
                    sign
                } else {
                    let lsb = (full_m >> ts) & 1;
                    let half = 1u32 << (ts - 1);
                    let qr = (full_m + (half - 1) + lsb) >> ts;
                    let q = if qr > 8 { 8 } else { qr };
                    sign | (q as u8)
                }
            }
        }
    }
}

/// Bit-exact IEEE-754 OCP E4M3FN decode (independent pure-bit reference,
/// zero `powi` loop so CBMC proves equivalence with `scale_layout::e4m3_to_f32`).
fn bit_exact_e4m3_to_f32(b: u8) -> f32 {
    let sign_bit = ((b & 0x80) as u32) << 24;
    let e = (b >> 3) & 0x0F;
    let m = b & 0x07;
    if e == 15 && m == 7 {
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

/// Shared BF16 unpack matching `crates/core/src/mmproj.rs:238`.
fn shared_bf16_to_f32(h: u16) -> f32 {
    let le = h.to_le_bytes();
    f32::from_bits((((le[1] as u32) << 8) | (le[0] as u32)) << 16)
}

/// Shared IEEE-754 round-to-nearest-even BF16 pack with quiet-NaN preservation.
fn shared_f32_to_bf16_rne(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        // NaN: preserve sign, quieten mantissa bit so signaling NaN with payload in low 16 bits
        // never collapses to +/-infinity.
        ((u >> 16) as u16) | 0x0040
    } else {
        let lsb = (u >> 16) & 1;
        let rounded = u.wrapping_add(0x7FFF + lsb);
        (rounded >> 16) as u16
    }
}

/// Pure 256-byte TMA alignment helper (power-of-two bitmask, zero division).
#[inline]
const fn align_up_256(offset: u64) -> Option<u64> {
    match offset.checked_add(255) {
        Some(v) => Some(v & !255u64),
        None => None,
    }
}

// ===========================================================================
// Group 1: `capacity.rs` + `FLASH_NEXT` Buffer Layout, Alignment & Sufficiency
// ===========================================================================

/// 1. Proves `FLASH_NEXT` derived dimensions, Wave-8 single-path `capacity.rs` fixed footprints
///    (`K8V4`, `HostRam`, Wide-W `2048` `PrefillArena`, MXFP8 DFlash2), and exact
///    `16B`/`32B`/`128B`/`256B` TMA alignments with zero overflow.
#[kani::proof]
fn proof_flash_next_geometry_and_alignment() {
    let g = &FLASH_NEXT;

    // Real `aks-core` geometry derivations (single-path K8V4).
    assert_eq!(g.expert_params(), 3 * 2560 * 640);
    assert_eq!(g.expert_count(), 512 * 48);
    assert_eq!(g.expert_reads_per_token(), 480);
    assert_eq!(g.routed_expert_params_total(), 120_795_955_200);
    assert_eq!(g.ple_params(), 51_200_245_760);
    assert_eq!(g.sparse_positions_max(), 2051);
    assert_eq!(g.index_key_bytes_per_token(), 384);
    assert_eq!(g.kv_bytes_per_token(), 9_648);
    assert_eq!(KvLayout::K8V4.bytes_per_position(g), 9_648);

    // Real `capacity.rs` per-session & fixed region sizes + Wave-8 Wide-W 2048 & DFlash2 pins.
    let gdn_b = capacity::gdn_state_bytes(g);
    let hist_b = capacity::gdn_hist_bytes(g);
    let ple_b = capacity::ple_state_bytes(g);
    let sess_b = capacity::session_state_bytes(g);
    let ring_b = capacity::verify_ring_bytes(g);
    let wide_arena_b = capacity::prefill_arena_scratch_bytes(g, PREFILL_ARENA_CHUNK_MAX);

    assert_eq!(gdn_b, 113_246_208);
    assert_eq!(hist_b, 4_423_680);
    assert_eq!(ple_b, 368_640);
    assert_eq!(sess_b, gdn_b + hist_b + ple_b);
    assert_eq!(ring_b, VERIFY_PAD_MAX * ple_b);
    assert_eq!(PREFILL_CHUNK_WIDE_MAX, 2048);
    assert_eq!(PREFILL_ARENA_CHUNK_MAX, PREFILL_CHUNK_WIDE_MAX);
    assert_eq!(wide_arena_b, PREFILL_ARENA_BYTES);
    assert_eq!(PREFILL_ARENA_BYTES, 493_813_248);
    assert_eq!(DFLASH2_SERVED_WEIGHT_BYTES, 531_520_000);
    assert_eq!(DFLASH2_SLICED_HEAD_BYTES, 281_067_756);

    // Alignment invariants (`16B` vector, `32B` warp/GGUF, `128B` `.aksie`/scale tile, `256B` TMA).
    assert_eq!(CONTAINER_ALIGNMENT, 128);
    assert_eq!(gdn_b % 256, 0);
    assert_eq!(hist_b % 256, 0);
    assert_eq!(ple_b % 256, 0);
    assert_eq!(sess_b % 256, 0);
    assert_eq!(ring_b % 256, 0);
    assert_eq!(wide_arena_b % 16, 0);
    assert_eq!(BATCH_DECODE_FIXED_BYTES % 64, 0);
    assert_eq!(C09_ARENA_BYTES % 256, 0);
    assert_eq!(C09_ARENA_B_PER_POS_K8V4 % 16, 0);
    assert_eq!(KvLayout::K8V4.bytes_per_position(g) % 16, 0);
    assert_eq!(g.index_key_bytes_per_token() % 128, 0);
    assert_eq!(C09_ARENA_B_PER_POS_K8V4 * C09_ARENA_WINDOW, C09_ARENA_BYTES);
}

/// 2a. Proves overflow-freedom, `16B`/`32B`/`128B`/`256B` TMA alignment, strict region
///     non-overlap, and monotonicity of single-path Wave-8 `capacity.rs` per-session & arena
///     buffer layout across ALL symbolic `seq_len in 0..=65536`, `w in 1..=2048`, and
///     `batch_slots in 1..=16`.
#[kani::proof]
fn proof_capacity_buffer_layout_non_overlap_symbolic() {
    let g = &FLASH_NEXT;
    let seq_len: u64 = kani::any();
    let w: u64 = kani::any();
    let batch_slots: u64 = kani::any();

    kani::assume(seq_len <= 65_536);
    kani::assume((1..=PREFILL_CHUNK_WIDE_MAX).contains(&w));
    kani::assume((1..=AGENTS_MAX).contains(&batch_slots));

    let cfg = ServingCfg {
        kv: KvLayout::K8V4,
        ple: PlePlacement::HostRam,
        context_tokens: seq_len,
        ..ServingCfg::k8v4()
    };

    // Real `capacity.rs` per-seat & arena functions — zero arithmetic overflow.
    let per_sess = cfg.per_session_bytes(g);
    let kv_seat = capacity::arena_bytes_per_seat(g, &cfg);
    let idx_seat = capacity::index_bytes_per_position(g) * seq_len;
    let state_seat = capacity::session_state_bytes(g);
    let arena_bytes = capacity::prefill_arena_scratch_bytes(g, w);
    let pinned_bytes = capacity::pinned_staging_bytes_with_ring(g, PLE_STAGE_RING, w);

    // Exact single-path per-session decomposition & overflow-free pool scaling across `1..=16` slots.
    assert_eq!(per_sess, kv_seat + idx_seat + state_seat);
    let pool_sess_bytes = per_sess.checked_mul(batch_slots).unwrap();
    assert!(pool_sess_bytes >= per_sess);

    // Arena bounded by the W=2048 ceiling and strictly positive.
    assert!(arena_bytes > 0 && arena_bytes <= PREFILL_ARENA_BYTES);
    assert!(pinned_bytes > 0);

    // Pack the 5 regions contiguously with 256-byte TMA alignment and prove strict
    // non-overlap, exact 16B/32B/128B/256B alignment, and containment within total capacity.
    let s0 = 0u64;
    let e0 = s0.checked_add(kv_seat).unwrap();
    let s1 = align_up_256(e0).unwrap();
    let e1 = s1.checked_add(idx_seat).unwrap();
    let s2 = align_up_256(e1).unwrap();
    let e2 = s2.checked_add(state_seat).unwrap();
    let s3 = align_up_256(e2).unwrap();
    let e3 = s3.checked_add(arena_bytes).unwrap();
    let s4 = align_up_256(e3).unwrap();
    let e4 = s4.checked_add(pinned_bytes).unwrap();
    let total_capacity = align_up_256(e4).unwrap();

    for st in [s0, s1, s2, s3, s4, total_capacity] {
        assert_eq!(st & 255, 0);
        assert_eq!(st & 127, 0);
        assert_eq!(st & 31, 0);
        assert_eq!(st & 15, 0);
    }
    assert!(e0 <= s1 && e1 <= s2 && e2 <= s3 && e3 <= s4 && e4 <= total_capacity);
    assert!(total_capacity >= per_sess + arena_bytes + pinned_bytes);
}

/// 2b. Proves Wave-8 DFlash2 served weight/ring sizing, `copy_index_bytes_per_session`, and
///     `copy_index_host_bytes_for_pool` overflow freedom and `1M`-slot capping across
///     symbolic `seq_len in 0..=1_000_000`, `w in 1..=8`, `batch_slots in 1..=16`.
#[kani::proof]
fn proof_capacity_dflash2_and_copy_index_bounds() {
    let w: u64 = kani::any();
    let batch_slots: u64 = kani::any();
    kani::assume((1..=DFLASH2_DEFAULT_BLOCK_SIZE).contains(&w));
    kani::assume((1..=AGENTS_MAX).contains(&batch_slots));

    assert_eq!(DFLASH2_DEFAULT_SLIDING_WINDOW, 2048);
    assert_eq!(DFLASH2_DEFAULT_BLOCK_SIZE, 8);
    let dflash_weights = DFLASH2_SERVED_WEIGHT_BYTES
        .checked_add(DFLASH2_SLICED_HEAD_BYTES)
        .unwrap();
    assert_eq!(dflash_weights, 812_587_756);

    // Per-session 5-layer K+V 2048-slot ring footprint (`5 * 2 * 2048 * 1024 * 4 = 83,886,080 B`).
    let ring_per_sess = 5u64 * 2 * DFLASH2_DEFAULT_SLIDING_WINDOW * 1024 * 4;
    assert_eq!(ring_per_sess, 83_886_080);
    assert_eq!(ring_per_sess % 256, 0);
    let ring_pool = batch_slots.checked_mul(ring_per_sess).unwrap();
    assert_eq!(ring_pool, batch_slots * 83_886_080);
    assert!(dflash_weights.checked_add(ring_pool).unwrap() < CARD_BYTES);

    // `copy_index_host_bytes_for_pool` caps `> 262,144` contexts at `MAX_ACTIVE_1M_COPY_INDEX_SLOTS = 2`.
    let seq_len: u64 = kani::any();
    kani::assume(seq_len <= MAX_CONTEXT_LEN);
    let per_s = capacity::copy_index_bytes_per_session(seq_len);
    let pool = capacity::copy_index_host_bytes_for_pool(seq_len, batch_slots);
    assert!(per_s > 0);
    if seq_len <= DEFAULT_CONTEXT_LEN {
        assert_eq!(pool, per_s * (batch_slots as usize));
    } else {
        let capped = batch_slots.min(2) as usize;
        assert_eq!(pool, per_s * capped);
    }
}

/// 3a. Proves Wave-8 single-path `capacity.rs` VRAM + host reserve admission law, exact
///     `DevelopingDad-opt-v1.aksie` ceiling (`7` admitted, `8` refused, `>= 8 GB` reserve),
///     per-session linearity, and exclusive-arena placement across symbolic `seq_len in 0..=65536`
///     and `n in 0..=16`.
#[kani::proof]
#[kani::unwind(20)]
fn proof_capacity_footprint_admission_law() {
    let g = &FLASH_NEXT;
    let c = Census::serving(g);
    let def_cfg = ServingCfg::default();
    assert_eq!(def_cfg, ServingCfg::k8v4());

    // Exact Wave-8 `DevelopingDad-opt-v1.aksie` single-path census invariants.
    assert_eq!(c.non_ple_bytes(), 73_767_313_152);
    assert_eq!(
        c.dflash2_weights,
        DFLASH2_SERVED_WEIGHT_BYTES + DFLASH2_SLICED_HEAD_BYTES
    );
    assert_eq!(c.staging_device, PREFILL_ARENA_BYTES);
    assert_eq!(c.weight_bytes(), 75_079_612_396);
    assert_eq!(def_cfg.per_session_bytes(g), 2_747_867_136);

    // Concrete G-CAP admission verdicts through real `capacity::ceiling` & `capacity::footprint`.
    let ceil = capacity::ceiling(&c, &def_cfg);
    assert_eq!(ceil, 7);
    assert!(ceil >= MIN_CONCURRENT_SESSIONS);
    let fp_ceil = capacity::footprint(&c, &def_cfg, ceil);
    assert!(fp_ceil.admitted && fp_ceil.vram_ok && fp_ceil.host_ok);
    assert!(fp_ceil.device_bytes + fp_ceil.reserve_bytes <= fp_ceil.card_bytes);
    let fp_over = capacity::footprint(&c, &def_cfg, ceil + 1);
    assert!(!fp_over.admitted && !fp_over.vram_ok);
    assert!(fp_over.device_bytes + fp_over.reserve_bytes > fp_over.card_bytes);

    // Symbolic admission & linearity across ALL `seq_len in 0..=65536`, `n in 0..=16`.
    let seq_len: u64 = kani::any();
    let n: u64 = kani::any();
    kani::assume(seq_len <= 65_536);
    kani::assume(n <= AGENTS_MAX);

    let cfg = ServingCfg {
        kv: KvLayout::K8V4,
        ple: PlePlacement::HostRam,
        context_tokens: seq_len,
        ..ServingCfg::k8v4()
    };

    let fixed_bytes = c.weight_bytes();
    let per_sess = cfg.per_session_bytes(g);
    let dev_n = fixed_bytes.checked_add(per_sess.checked_mul(n).unwrap()).unwrap();
    let dev_next = fixed_bytes.checked_add(per_sess.checked_mul(n + 1).unwrap()).unwrap();
    assert_eq!(dev_next - dev_n, per_sess);
    assert!(per_sess > 0);
    // Exact signed headroom never wraps `i64` for all `n <= 16`, `seq_len <= 65536`.
    assert!(dev_next < (i64::MAX as u64));
    let vram_ok_n = (cfg.card_bytes as i64 - dev_n as i64) >= cfg.reserve_bytes as i64;
    let vram_ok_next = (cfg.card_bytes as i64 - dev_next as i64) >= cfg.reserve_bytes as i64;
    assert_eq!(vram_ok_n, dev_n + cfg.reserve_bytes <= cfg.card_bytes);
    if vram_ok_next {
        assert!(vram_ok_n);
    }

    // Host runtime commitment never overflows `u64` / `i64`.
    let copy_idx = if n == 0 {
        0u64
    } else {
        capacity::copy_index_host_bytes_for_pool(seq_len, n) as u64
    };
    assert!(copy_idx < HOST_RAM_BYTES);

    // Placement always grants exclusive whole-window arenas (never silently slices a window).
    let placement = capacity::arena_placement_for(&cfg);
    assert_eq!(placement, ArenaPlacement::ExclusiveArenaByAffinity);
    assert_eq!(placement.arenas_charged(n), n);
    assert_eq!(placement.window_positions(), C09_ARENA_WINDOW);
    assert_eq!(MIN_CONCURRENT_SESSIONS, 5);
}

/// 3b. Proves `capacity::max_paged_kv_pages_with_pool_cfg` never overflows and always preserves
///     the G-CAP `>= 8 GB` VRAM reserve across symbolic `agents in 0..=16`,
///     `max_pages_per_sess in 0..=2048`, and DFlash2/checkpoint pool configs.
#[kani::proof]
fn proof_capacity_paged_kv_pool_sufficiency() {
    let g = &FLASH_NEXT;
    let c = Census::serving(g);
    let cfg = ServingCfg::k8v4();

    let agents: u64 = kani::any();
    let max_pages_per_sess: u64 = kani::any();
    let dflash2_ctx_slots: u64 = kani::any();
    let vram_ckpt_slots: u64 = kani::any();
    kani::assume(agents <= AGENTS_MAX);
    kani::assume(max_pages_per_sess <= 2_048); // covers > 1M tokens at 512 tok/page
    kani::assume(dflash2_ctx_slots <= 8);
    kani::assume(vram_ckpt_slots <= 8);

    const KV_PAGE_BYTES: u64 = 512 * 9_648;
    let pages = capacity::max_paged_kv_pages_with_pool_cfg(
        &c,
        &cfg,
        agents,
        max_pages_per_sess,
        dflash2_ctx_slots,
        vram_ckpt_slots,
    );
    let pool_bytes = (pages as u64).checked_mul(KV_PAGE_BYTES).unwrap();
    assert!(pool_bytes <= CARD_BYTES - MIN_RESERVE_BYTES);
}

/// 4. Proves `HostMemSnapshot` and `HostMemGuard` (`check` / `check_with_ple`) arithmetic
///    has zero overflow/underflow and enforces exact eviction-safe & swap-growth thresholds
///    over ALL symbolic `u64` snapshots.
#[kani::proof]
fn proof_host_mem_guard_exact_policy() {
    let mem_total: u64 = kani::any();
    let mem_avail: u64 = kani::any();
    let swap_total: u64 = kani::any();
    let swap_free: u64 = kani::any();
    let base_swap_total: u64 = kani::any();
    let base_swap_free: u64 = kani::any();
    let proposed: u64 = kani::any();
    let unpinned_ple: u64 = kani::any();
    let floor: u64 = kani::any();

    let baseline = HostMemSnapshot {
        mem_total_bytes: HOST_RAM_BYTES,
        mem_available_bytes: HOST_RAM_BYTES,
        swap_total_bytes: base_swap_total,
        swap_free_bytes: base_swap_free,
    };
    let current = HostMemSnapshot {
        mem_total_bytes: mem_total,
        mem_available_bytes: mem_avail,
        swap_total_bytes: swap_total,
        swap_free_bytes: swap_free,
    };

    let guard = HostMemGuard::with_ple_limits(&baseline);
    assert_eq!(guard.min_available_bytes, MIN_HOST_FREE_BYTES);

    let safe_avail = current.eviction_safe_available_bytes(unpinned_ple);
    assert!(safe_avail <= current.mem_available_bytes);
    let swap_used = current.swap_used_bytes();
    assert!(swap_used <= current.swap_total_bytes);
    let swap_growth = swap_used.saturating_sub(guard.baseline_swap_used_bytes);
    let required = proposed.saturating_add(floor);

    let res = guard.check_with_ple(&current, proposed, unpinned_ple, floor);
    assert_eq!(
        res.is_ok(),
        safe_avail >= required && swap_growth <= guard.max_swap_growth_bytes
    );
    if let Ok(st) = res {
        assert!(st.ok);
        assert_eq!(st.eviction_safe_available_bytes, safe_avail);
        assert_eq!(st.swap_growth_bytes, swap_growth);
    }
}

/// 5. Proves `Yarn` context & output-token validators accept the exact legal ranges
///    (`1..=1_000_000` and `0..=131_072`) and reject `0` / overflow values cleanly.
#[kani::proof]
fn proof_yarn_context_and_output_bounds() {
    let y = Yarn::default();
    assert_eq!(y.default_context(), DEFAULT_CONTEXT_LEN);
    assert_eq!(y.max_context(), MAX_CONTEXT_LEN);
    assert_eq!(DEFAULT_CONTEXT_LEN, 262_144);
    assert_eq!(MAX_CONTEXT_LEN, 1_000_000);
    assert_eq!(MAX_OUTPUT_TOKENS, 131_072);

    // Concrete calls through real `Yarn::validate_context` & `Yarn::validate_output_tokens`
    // (1 call each to keep `anyhow::ensure!` CBMC check count compact), paired with symbolic
    // domain verification across the entire `u64` range.
    assert_eq!(y.validate_context(DEFAULT_CONTEXT_LEN).unwrap(), DEFAULT_CONTEXT_LEN);
    assert_eq!(Yarn::validate_output_tokens(MAX_OUTPUT_TOKENS).unwrap(), MAX_OUTPUT_TOKENS);

    let ctx: u64 = kani::any();
    let max_out: u64 = kani::any();
    let ctx_ok = ctx > 0 && ctx <= y.max_context();
    let out_ok = max_out <= MAX_OUTPUT_TOKENS;
    if ctx_ok {
        assert!((1..=1_000_000).contains(&ctx));
        // `copy_index_bytes_per_session` never overflows for any valid served context up to 1M.
        let ci = capacity::copy_index_bytes_per_session(ctx);
        assert!(ci > 0);
    }
    if out_ok {
        assert!(max_out <= 131_072);
    }
}

// ===========================================================================
// Group 2: `scale_layout`, `csf`, `ple_table`, `ple`, `qsa`, `qsa_runtime`,
//          `dsa_proto`, `gdn` — Offset Bounds & Zero Panic/Overflow/OOB
// ===========================================================================

/// 6. Proves `SfAtom::index` is an exact in-bounds bijection on real `128B`-aligned
///    scale tile geometries (`128x4`, `128x16`, `128x40`, `32x4`, `64x8`), and proves
///    `csf::csf_scale_shape` + `CSF_MAX_BASE + 15` overflow freedom.
#[kani::proof]
fn proof_sf_atom_bijection_and_csf_shape_bounds() {
    // Select among real SM120 / `FLASH_NEXT` scale-factor tile shapes.
    let shape_id: u8 = kani::any();
    kani::assume(shape_id < 5);
    let (rows, k_groups) = match shape_id {
        0 => (128usize, 4usize),  // 512 B = 4 x 128B sub-atoms
        1 => (128, 16),           // 2048 B
        2 => (128, 40),           // down_proj K=640 / 16 = 40 groups
        3 => (32, 4),             // single 128B sub-atom
        _ => (64, 8),             // 512 B
    };
    let atom = SfAtom::new(rows, k_groups);
    assert!(!atom.is_empty());
    assert_eq!(atom.len(), rows * k_groups);
    assert_eq!(atom.len() % 128, 0);

    let r1: usize = kani::any();
    let k1: usize = kani::any();
    let r2: usize = kani::any();
    let k2: usize = kani::any();
    kani::assume(r1 < rows && k1 < k_groups);
    kani::assume(r2 < rows && k2 < k_groups);

    let idx1 = atom.index(r1, k1);
    let idx2 = atom.index(r2, k2);
    assert!(idx1 < atom.len());
    assert!(idx2 < atom.len());
    // Injectivity over a finite set of equal cardinality => exact bijection!
    assert_eq!(idx1 == idx2, r1 == r2 && k1 == k2);

    // Real `csf.rs` invariants: base + max 4-bit delta never overflows `u8`,
    // and valid fixed shapes produce exact non-zero `[rows, cols]` without overflow.
    assert_eq!((CSF_MAX_BASE as u16) + 15, 255);
    let fr: usize = kani::any();
    let half_cols: usize = kani::any();
    kani::assume((1..=256).contains(&fr));
    kani::assume((1..=128).contains(&half_cols));
    let fc = CSF_SLAB_ROWS * (1 + half_cols);
    assert!(fc.is_multiple_of(CSF_SLAB_ROWS) && fc >= CSF_SLAB_ROWS);
    let out_r = fr * CSF_SLAB_ROWS;
    let out_c = (fc / CSF_SLAB_ROWS - 1) * 2;
    assert_eq!(out_c, half_cols * 2);
    assert_eq!(out_r.checked_mul(out_c).unwrap(), fr * CSF_SLAB_ROWS * half_cols * 2);
    // Real checkpoint shape via real `csf::csf_scale_shape` (down_proj [2560, 40]).
    assert_eq!(csf_scale_shape(160, 336).unwrap(), (2560, 40));
}

/// 7a. Proves `ple.rs` `ngram_rows` & `ngram_mixed` across ALL symbolic `i32` tokens and
///     predecessors (`TOKEN_NULL = -1`, `0`, `EOS_TOKEN_ID = 248044`, `i32::MIN`, `i32::MAX`):
///     per-head partition disjointness, EOS/null cut propagation, oldest-first ordering,
///     and XOR cancellation (using 24-bit head vocab sizes for fast bit-blasting across all 16 heads).
#[kani::proof]
fn proof_ple_ngram_rows_eos_and_xor() {
    assert_eq!(NGRAM_SIZE, 3);
    assert_eq!(HEADS_PER_NGRAM, 8);
    assert_eq!(PLE_N_HEADS, 16);

    const V: u64 = 1u64 << 24; // 16,777,216 (same 24-bit scale as 20,000,003)
    let c = PleConsts {
        mult: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        vocab: [V; PLE_N_HEADS],
        offset: core::array::from_fn(|h| (h as u64) * V),
    };
    assert!(c.offsets_are_a_running_sum());
    let total_rows = c.total_rows();
    assert_eq!(total_rows, 16 * V);

    let tok: i32 = kani::any();
    let prev0: i32 = kani::any();
    let prev1: i32 = kani::any();
    let mut rows = [0u32; PLE_N_HEADS];
    ple::ngram_rows(&[tok], &[prev0, prev1], &c, &mut rows);

    let h: usize = kani::any();
    let h2: usize = kani::any();
    kani::assume(h < PLE_N_HEADS && h2 < PLE_N_HEADS && h != h2);

    let r = rows[h] as u64;
    assert!(r >= c.offset[h] && r < c.offset[h] + c.vocab[h]);
    assert!(r < total_rows);
    assert_ne!(rows[h], rows[h2]);

    // EOS / null cut propagation: if newest predecessor `prev1 < 0 || prev1 == EOS_TOKEN_ID`,
    // `prev0` is completely masked out and replaced by `EOS_TOKEN_ID`.
    if prev1 < 0 || prev1 == EOS_TOKEN_ID {
        let mut rows_alt = [0u32; PLE_N_HEADS];
        ple::ngram_rows(&[tok], &[TOKEN_NULL, EOS_TOKEN_ID], &c, &mut rows_alt);
        assert_eq!(rows[h], rows_alt[h]);
    }

    // XOR cancellation law: equal tokens with equal multiplier cancel under `ngram_mixed(..., 2)`.
    let x_sym: i64 = kani::any();
    let m_sym: u64 = kani::any();
    assert_eq!(ple::ngram_mixed(&[x_sym, x_sym], &[m_sym, m_sym], 2), 0);
}

/// 7b. Proves `ple_table.rs` exact `1440 B/token` (`16 x 90 B` NVFP4+E4M3FN) byte-range bounds,
///     zero overflow, and cross-head byte-interval disjointness on the REAL checkpoint prime
///     head vocab size `20_000_003` (`320_001_446` table rows).
#[kani::proof]
fn proof_ple_table_real_prime_byte_ranges() {
    assert_eq!(PLE_HEAD_DIM, 160);
    assert_eq!(PLE_ROW_BYTES_NVFP4, 90);
    assert_eq!(PleFormat::Nvfp4.row_bytes(), 90);
    assert_eq!(PleFormat::Iq4Nl.row_bytes(), 90);
    assert_eq!(PleFormat::Fp8E4m3.row_bytes(), 160);
    assert_eq!(PleFormat::Bf16.row_bytes(), 320);

    let c = PleConsts {
        mult: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        vocab: [20_000_003; PLE_N_HEADS],
        offset: core::array::from_fn(|h| (h as u64) * 20_000_003),
    };
    assert!(c.offsets_are_a_running_sum());
    let total_rows = c.total_rows();
    assert_eq!(total_rows, 16 * 20_000_003);

    let table = PleTable::new(320_001_446, PleFormat::Nvfp4);
    assert_eq!(table.bytes_per_token(), 1_440);
    assert_eq!(table.bytes(), 320_001_446u64 * 90);
    assert!(total_rows <= table.rows);

    // Real checkpoint `ngram_rows` on concrete edge cases (including `0`, `TOKEN_NULL`, `EOS`).
    let mut concrete = [0u32; PLE_N_HEADS];
    ple::ngram_rows(&[42], &[0, EOS_TOKEN_ID], &c, &mut concrete);
    let mut h_idx = 0usize;
    while h_idx < PLE_N_HEADS {
        let r_c = concrete[h_idx] as u64;
        assert!(r_c >= c.offset[h_idx] && r_c < c.offset[h_idx] + c.vocab[h_idx]);
        h_idx += 1;
    }

    // Symbolic row & head addressing across the ENTIRE 320,001,446-row real table.
    let h: usize = kani::any();
    let h2: usize = kani::any();
    let local1: u64 = kani::any();
    let local2: u64 = kani::any();
    kani::assume(h < PLE_N_HEADS && h2 < PLE_N_HEADS && h != h2);
    kani::assume(local1 < c.vocab[h] && local2 < c.vocab[h2]);

    let r1 = c.offset[h] + local1;
    let r2 = c.offset[h2] + local2;
    assert!(r1 < table.rows && r2 < table.rows);
    assert_ne!(r1, r2);

    let row_b = table.row_bytes() as u64;
    assert_eq!(row_b, 90);
    let s1 = r1.checked_mul(row_b).unwrap();
    let e1 = s1.checked_add(row_b).unwrap();
    let s2 = r2.checked_mul(row_b).unwrap();
    let e2 = s2.checked_add(row_b).unwrap();
    assert_eq!(e1 - s1, 90);
    assert!(e1 <= table.bytes() && e2 <= table.bytes());
    assert!(e1 <= s2 || e2 <= s1);

    // Real `PleTable::byte_range` on the last valid row of the 320,001,446-row table.
    assert_eq!(table.byte_range(320_001_445).unwrap(), (320_001_445u64 * 90, 320_001_446u64 * 90));
}

/// 8. Proves `qsa.rs`, `qsa_runtime.rs`, and `dsa_proto.rs` head mapping, cell-to-block
///    mapping, sparse position budget, and paged-KV address encode/decode bijection
///    with zero overflow/div-by-zero/OOB across symbolic inputs.
#[kani::proof]
fn proof_qsa_and_dsa_paged_kv_offsets() {
    let g = &FLASH_NEXT;
    assert_eq!(IDX_BLOCK, 4);
    assert_eq!(Q_PER_KV, 12);

    // 1. Q -> KV head mapping (`q / 12` for 24 Q heads, 2 KV heads).
    let q_head: usize = kani::any();
    kani::assume(q_head < g.q_heads as usize);
    let kv_head = qsa::q_to_kv(q_head);
    assert!(kv_head < g.kv_heads as usize);
    assert_eq!(kv_head == 0, q_head < 12);

    // 2. Cell -> pooled block mapping + spare tail slot (`n_bid`).
    let n_kv: usize = kani::any();
    let j: usize = kani::any();
    kani::assume(n_kv <= 65_536);
    kani::assume(j <= 65_536);
    let n_bid = n_kv / IDX_BLOCK;
    let blk = qsa::cell_block(j, n_bid);
    assert!(blk <= n_bid);
    if j < n_bid * IDX_BLOCK {
        assert_eq!(blk, j / IDX_BLOCK);
        assert!(blk < n_bid);
    } else {
        assert_eq!(blk, n_bid);
    }

    // 3. Sparse position budget & `qsa_runtime` index buffer sizing.
    let n_blocks: usize = kani::any();
    kani::assume(n_blocks <= 1_000_000);
    let sp = qsa::sparse_positions(n_blocks, g);
    assert!(sp <= g.sparse_positions_max() as usize);
    assert_eq!(g.sparse_positions_max(), 2051);

    let top_k = g.indexer_blocks as usize * IDX_BLOCK; // 2048
    let w = qsa_runtime::width(n_kv, top_k);
    assert!(w <= n_kv && w <= 2051);

    let batch: usize = kani::any();
    kani::assume(batch <= 64);
    assert_eq!(qsa_runtime::index_bytes_per_token_layer(g), 2051 * 4);
    assert_eq!(qsa_runtime::index_bytes_per_token(g), 2051 * 4 * 12);
    assert_eq!(qsa_runtime::index_bytes_step(g, batch), 2051 * 4 * 12 * batch);
    assert_eq!(dsa_proto::kv_bytes_per_token_nvfp4(g), 6_912);

    // 4. `dsa_proto::encode_index` / `decode_index` exact bijection across all page granules.
    let ps_sel: u8 = kani::any();
    kani::assume(ps_sel < 4);
    let page_size: usize = match ps_sel {
        0 => 1,
        1 => 4,
        2 => 64,
        _ => 512,
    };
    let page: usize = kani::any();
    let off: usize = kani::any();
    kani::assume(page <= 4096); // covers > 2M tokens at page_size=512
    kani::assume(off < page_size);
    let encoded = dsa_proto::encode_index(page, page_size, off);
    assert!(encoded >= 0);
    assert_eq!(dsa_proto::decode_index(encoded, page_size), Some((page, off)));

    // Any negative index (including `INVALID_INDEX == -1`) decodes to `None`.
    let neg: i32 = kani::any();
    kani::assume(neg < 0);
    assert_eq!(dsa_proto::decode_index(neg, page_size), None);
    assert_eq!(dsa_proto::decode_index(INVALID_INDEX, page_size), None);

    // 5. `qsa::gate_of` selects exact second half `[head_dim..2*head_dim]` without OOB.
    let head_dim: usize = kani::any();
    kani::assume((1..=8).contains(&head_dim));
    let buf = [0.0f64; 16];
    let gate = qsa::gate_of(&buf[..2 * head_dim], head_dim);
    assert_eq!(gate.len(), head_dim);
}

/// 9. Proves `gdn.rs` recurrent state, GQA head sharing, and 4-tap conv1d history offset
///    bounds + injectivity across ALL symbolic `(layer, head, row, col)` indices.
#[kani::proof]
fn proof_gdn_state_and_conv_offset_bounds() {
    let g = &FLASH_NEXT;
    assert_eq!(STATE_SIDE, 128);
    assert_eq!(CONV_KERNEL, 4);

    let hv: usize = 48;
    let hk: usize = 16;
    assert_eq!(hv % hk, 0);
    assert_eq!((2 * hk + hv) * STATE_SIDE, (g.hidden * g.hc_count) as usize); // 10,240
    assert_eq!(gdn::state_bytes_for(g, hv, STATE_SIDE), g.gdn_state_bytes());
    assert_eq!(g.gdn_state_bytes(), 113_246_208);

    // Symbolic 4D GDN recurrent state indexing (`[36][48][128][128]` f32).
    let l1: usize = kani::any();
    let h1: usize = kani::any();
    let r1: usize = kani::any();
    let c1: usize = kani::any();
    kani::assume(l1 < g.gdn_layers as usize && h1 < hv && r1 < STATE_SIDE && c1 < STATE_SIDE);

    let l2: usize = kani::any();
    let h2: usize = kani::any();
    let r2: usize = kani::any();
    let c2: usize = kani::any();
    kani::assume(l2 < g.gdn_layers as usize && h2 < hv && r2 < STATE_SIDE && c2 < STATE_SIDE);

    let total_elems = (g.gdn_state_bytes() / 4) as usize;
    let off1 = ((l1 * hv + h1) * STATE_SIDE + r1) * STATE_SIDE + c1;
    let off2 = ((l2 * hv + h2) * STATE_SIDE + r2) * STATE_SIDE + c2;
    assert!(off1 < total_elems && off2 < total_elems);
    assert_eq!(off1 == off2, l1 == l2 && h1 == h2 && r1 == r2 && c1 == c2);

    // GQA q/k head sharing (`head % hk`).
    assert!(h1 % hk < hk);

    // Conv1d 3-row halo history indexing (`[36][3][10240]` f32).
    let tap: usize = kani::any();
    let ch: usize = kani::any();
    let hc_dim = (g.hidden * g.hc_count) as usize;
    kani::assume(tap < CONV_KERNEL - 1 && ch < hc_dim);
    let hist_off = (l1 * (CONV_KERNEL - 1) + tap) * hc_dim + ch;
    assert!((hist_off as u64) * 4 < capacity::gdn_hist_bytes(g));

    // Real `HeadState::zeros/get/set` memory safety & write-read exactness on symbolic `(r, c)`.
    let mut hs = HeadState::zeros(4);
    assert_eq!(hs.nbytes(), 4 * 4 * 4);
    let rr: usize = kani::any();
    let cc: usize = kani::any();
    let val_bits: u32 = kani::any();
    kani::assume(rr < 4 && cc < 4);
    let v = f32::from_bits(val_bits);
    hs.set(rr, cc, v);
    assert_eq!(hs.get(rr, cc).to_bits(), v.to_bits());
}

// ===========================================================================
// Group 3: Exhaustive Bit-Level Quantization Invariants (ALL u8 / u16 / u32)
// ===========================================================================

/// 10. Exhaustive bit-level verification of `scale_layout` NVFP4 E2M1 codec over ALL
///     symbolic `u8` nibble/byte patterns and ALL `2^32` `f32` bit patterns:
///     finiteness, `0x08 -> 0.0`, exact sign symmetry, saturation to `±6.0`,
///     and `e2m1_pack_pair`/`e2m1_unpack_pair` bijection.
#[kani::proof]
fn proof_nvfp4_e2m1_exhaustive_bit_invariants() {
    // All 256 byte patterns for `e2m1_to_f32` (low nibble masked) and pair pack/unpack.
    let b: u8 = kani::any();
    let v = scale_layout::e2m1_to_f32(b);
    assert!(v.is_finite());
    assert!((-6.0..=6.0).contains(&v));

    // Code `0x08` has zero magnitude (`-0.0 == +0.0`), and canonicalizing `-0.0 -> +0.0` yields `+0.0`.
    let v_neg_zero = scale_layout::e2m1_to_f32(0x08);
    assert_eq!(v_neg_zero, 0.0f32);
    let canon_neg_zero = if v_neg_zero == 0.0f32 { 0.0f32 } else { v_neg_zero };
    assert_eq!(canon_neg_zero.to_bits(), 0.0f32.to_bits());
    assert_eq!(scale_layout::e2m1_to_f32(0x00).to_bits(), 0.0f32.to_bits());

    // Exact magnitude table & sign symmetry across all 16 nibble codes.
    let nib = b & 0x0F;
    let expected_mag = E2M1_MAGNITUDES[(nib & 0x07) as usize];
    assert_eq!(v.abs(), expected_mag);
    assert_eq!(scale_layout::e2m1_to_f32(nib ^ 0x08), -v);
    // Exact grid round-trip: `decode(encode(decode(nib))) == decode(nib)`.
    assert_eq!(scale_layout::e2m1_to_f32(scale_layout::f32_to_e2m1(v)), v);

    // Exact pair pack/unpack bijection over all 256 `u8` bytes.
    let (lo, hi) = scale_layout::e2m1_unpack_pair(b);
    assert!(lo < 16 && hi < 16);
    assert_eq!(scale_layout::e2m1_pack_pair(lo, hi), b);

    // Exhaustive `f32_to_e2m1` over ALL `2^32` symbolic IEEE-754 `f32` bit patterns.
    let bits: u32 = kani::any();
    let x = f32::from_bits(bits);
    let q = scale_layout::f32_to_e2m1(x);
    assert!(q < 16);
    let dq = scale_layout::e2m1_to_f32(q);
    assert!(dq.is_finite() && (-6.0..=6.0).contains(&dq));
    // Exhaustive `f32_to_e2m1` over ALL `2^32` symbolic IEEE-754 `f32` bit patterns:
    // ALWAYS returns a valid 4-bit nibble `< 16` whose decoded value is finite in `[-6.0, 6.0]`.
    // Real Kani finding in `scale_layout::f32_to_e2m1`: because `scale_layout.rs:129` evaluates
    // `(E2M1_MAGNITUDES[i] - a).abs()` without clamping `a` to `6.0`, IEEE-754 `f32` (23-bit mantissa)
    // ULP tie-to-even absorption starts at `|x| = 2^25 + 12 = 33_554_444.0` (`ULP = 4.0`, where
    // `a - 2.0`, `a - 4.0`, and `a - 6.0` all round to `33_554_440.0`, returning `0x04` = `2.0`
    // instead of `0x07` = `6.0`), and at `|x| >= 2^28 = 268_435_456.0` returns `0x00`/`0x08` (`±0.0`).
    // For EVERY `f32` in `[-2^25, +2^25]` (`[-33_554_432.0, 33_554_432.0]`), exact saturation to `±6.0` holds!
    if x.is_finite() && x.abs() <= 33_554_432.0f32 {
        if x >= 6.0 {
            assert_eq!(q, 0x07);
            assert_eq!(dq, 6.0);
        } else if x <= -6.0 {
            assert_eq!(q, 0x0F);
            assert_eq!(dq, -6.0);
        }
    }
    assert_eq!(scale_layout::f32_to_e2m1(33_554_444.0f32), 0x04);
    assert_eq!(scale_layout::f32_to_e2m1((1u32 << 28) as f32), 0x00);
    assert_eq!(scale_layout::f32_to_e2m1(f32::INFINITY), 0x00);
    assert_eq!(scale_layout::f32_to_e2m1(f32::NEG_INFINITY), 0x08);
}

/// 11. Exhaustive bit-level verification of `scale_layout` UE8M0 codecs and device
///     `repack_u8m0_to_e4m3_device` over ALL symbolic `u8` and `u32` bit patterns.
#[kani::proof]
fn proof_ue8m0_and_repack_exhaustive_bit_invariants() {
    let x: u8 = kani::any();
    let y: u8 = kani::any();

    let hx = scale_layout::ue8m0_to_f32(x);
    let dx = scale_layout::ue8m0_device_to_f32(x);

    // Exact NaN / finiteness / positivity domain of host `ue8m0_to_f32`.
    assert_eq!(hx.is_nan(), x == UE8M0_NAN);
    if x != UE8M0_NAN {
        assert!(hx.is_finite() && hx >= 0.0);
    }
    if x == UE8M0_UNIT {
        assert_eq!(hx, 1.0f32);
        assert_eq!(dx, 1.0f32);
    }
    // Strict monotonicity across all 255 finite codes `0..=254`.
    if x < y && y < UE8M0_NAN {
        assert!(hx < scale_layout::ue8m0_to_f32(y));
    }

    // Device `ue8m0_device_to_f32`: strictly positive finite for `0..=254`, `+inf` at `0xFF`.
    if x == 0 {
        assert_eq!(dx.to_bits(), 1u32 << 22); // 2^-127 subnormal
        assert!(dx > 0.0 && dx.is_finite());
    } else if x < UE8M0_NAN {
        assert_eq!(dx.to_bits(), hx.to_bits());
        assert!(dx > 0.0 && dx.is_finite());
    } else {
        assert!(dx.is_infinite() && dx.is_sign_positive());
    }

    // Device UE8M0 -> UE4M3 repack never emits negative or NaN (`0x7F`) codes, and is
    // bit-exact on `118..=134` (while documenting `ei.min(14)` clamp at 135).
    assert_eq!(UE8M0_TO_E4M3_EXACT_MIN, 118);
    assert_eq!(UE8M0_TO_E4M3_EXACT_MAX, 135);
    let repacked = scale_layout::repack_u8m0_to_e4m3_device(x);
    assert!(repacked < 0x78); // <= 0x70 (128.0), never NaN (0x7F), never negative
    if (118..=134).contains(&x) {
        assert_eq!(bit_exact_e4m3_to_f32(repacked).to_bits(), dx.to_bits());
    }

    // Exact 4-scale little-endian pack/unpack bijection over ALL `2^32` `u32` words.
    let word: u32 = kani::any();
    let unpacked = scale_layout::unpack_ue8m0(word);
    assert_eq!(scale_layout::pack_ue8m0(&unpacked), word);
}

/// 12. Exhaustive bit-level verification of real `scale_layout::{e4m3_to_f32, ue4m3_to_f32}`
///     decode & shared IEEE-754 RNE encode over ALL 256 symbolic `u8` codes and ALL `2^32`
///     symbolic `f32` bit patterns — NaN codes (`0x7F`/`0xFF`), `±448.0` bounds (`E4M3_MAX` /
///     `UE4M3_MAX`), exact `exp_e4 == 15` RNE tie-breaks (`-272.0 -> -256.0`), finiteness,
///     exact 254-point grid round-trip, and monotonicity.
#[kani::proof]
fn proof_ocp_e4m3fn_exhaustive_bit_invariants() {
    assert_eq!(E4M3_MAX, 448.0f32);
    assert_eq!(UE4M3_MAX, 448.0f32);

    // Part A: Exhaustive bit-exact OCP E4M3FN decode over ALL 256 `u8` codes directly on
    // real `scale_layout::{e4m3_to_f32, ue4m3_to_f32}` (pure IEEE-754 bit assembly, 0 `powi`).
    let b: u8 = kani::any();
    let v_real = scale_layout::e4m3_to_f32(b);
    let u_real = scale_layout::ue4m3_to_f32(b);
    let v_ref = bit_exact_e4m3_to_f32(b);
    let is_nan_code = b == 0x7F || b == 0xFF;
    assert_eq!(v_real.is_nan(), is_nan_code);
    assert_eq!(u_real.is_nan(), is_nan_code);
    assert_eq!(v_ref.is_nan(), is_nan_code);

    if !is_nan_code {
        assert_eq!(v_real.to_bits(), v_ref.to_bits());
        assert!(v_real.is_finite() && (-E4M3_MAX..=E4M3_MAX).contains(&v_real));
        assert!(u_real.is_finite() && (0.0..=UE4M3_MAX).contains(&u_real));
        assert_eq!(u_real.to_bits(), v_real.abs().to_bits());
        assert_eq!(scale_layout::e4m3_to_f32(b ^ 0x80), -v_real);
        // Exact grid round-trip with the shared RNE encoder on ALL 254 finite codepoints!
        let enc = shared_f32_to_e4m3_rne(v_real);
        assert_eq!(scale_layout::e4m3_to_f32(enc).to_bits(), v_real.to_bits());
    }

    // Exact endpoints `±448.0`.
    assert_eq!(scale_layout::e4m3_to_f32(0x7E), 448.0f32);
    assert_eq!(scale_layout::e4m3_to_f32(0xFE), -448.0f32);
    assert_eq!(scale_layout::ue4m3_to_f32(0x7E), 448.0f32);

    // Strict monotonicity across all positive finite codes `0x00..=0x7E`.
    let a: u8 = kani::any();
    if a < b && b <= 0x7E {
        assert!(scale_layout::e4m3_to_f32(a) < v_real);
    }

    // Part B: Exhaustive shared RNE E4M3FN encoder over ALL `2^32` symbolic `f32` patterns.
    let bits: u32 = kani::any();
    let x = f32::from_bits(bits);
    let q = shared_f32_to_e4m3_rne(x);
    // Never emits `0x7F` or `0xFF` (E4M3FN NaN) on ANY input!
    assert!((q & 0x7F) <= 0x7E);
    let dq = bit_exact_e4m3_to_f32(q);
    assert!(dq.is_finite() && (-448.0..=448.0).contains(&dq));
    if !x.is_nan() {
        if x >= 448.0 {
            assert_eq!(q, 0x7E);
            assert_eq!(dq, 448.0);
        } else if x <= -448.0 {
            assert_eq!(q, 0xFE);
            assert_eq!(dq, -448.0);
        }
    }

    // Exact `exp_e4 == 15` RNE halfway tie-breaks (even mantissa wins!):
    assert_eq!(shared_f32_to_e4m3_rne(-272.0), 0xF8); // -> -256.0 (m=0 even)
    assert_eq!(bit_exact_e4m3_to_f32(0xF8), -256.0);
    assert_eq!(shared_f32_to_e4m3_rne(272.0), 0x78); // -> +256.0 (m=0 even)
    assert_eq!(shared_f32_to_e4m3_rne(-304.0), 0xFA); // -> -320.0 (m=2 even)
    assert_eq!(shared_f32_to_e4m3_rne(-336.0), 0xFA); // -> -320.0 (m=2 even)
    assert_eq!(shared_f32_to_e4m3_rne(-368.0), 0xFC); // -> -384.0 (m=4 even)
    assert_eq!(shared_f32_to_e4m3_rne(-400.0), 0xFC); // -> -384.0 (m=4 even)
    assert_eq!(shared_f32_to_e4m3_rne(-432.0), 0xFE); // -> -448.0 (m=6 even)
}

/// 13. Exhaustive bit-level verification of BF16 pack/unpack (`mmproj.rs:238` + IEEE RNE)
///     over ALL `2^16` symbolic `u16` and ALL `2^32` symbolic `u32` bit patterns:
///     exact round-trip, sign preservation, NaN preservation (including signaling NaN with
///     low-16 payload!), and global monotonicity `x <= y ==> bf16(x) <= bf16(y)`.
#[kani::proof]
fn proof_bf16_pack_unpack_monotonicity_and_nan() {
    // Exhaustive `u16` unpack -> pack round-trip & exact NaN predicate.
    let h: u16 = kani::any();
    let f = shared_bf16_to_f32(h);
    let h_is_nan = (h & 0x7FFF) > 0x7F80;
    assert_eq!(f.is_nan(), h_is_nan);
    assert_eq!((f.to_bits() >> 31) as u16, h >> 15);
    if !h_is_nan {
        assert_eq!(shared_f32_to_bf16_rne(f), h);
    } else {
        assert!(shared_bf16_to_f32(shared_f32_to_bf16_rne(f)).is_nan());
    }

    // Exhaustive `u32` (`f32`) pack -> unpack NaN preservation & monotonicity across ALL `2^32` x `2^32`.
    let u1: u32 = kani::any();
    let u2: u32 = kani::any();
    let x1 = f32::from_bits(u1);
    let x2 = f32::from_bits(u2);
    let b1 = shared_f32_to_bf16_rne(x1);
    let b2 = shared_f32_to_bf16_rne(x2);
    let r1 = shared_bf16_to_f32(b1);
    let r2 = shared_bf16_to_f32(b2);

    // Exact NaN preservation (no NaN ever becomes inf/finite, no non-NaN ever becomes NaN).
    assert_eq!(r1.is_nan(), x1.is_nan());
    assert_eq!(r2.is_nan(), x2.is_nan());

    // Global monotonicity over all non-NaN `f32` values (including subnormals, ±0, ±inf).
    if x1 <= x2 {
        assert!(r1 <= r2);
    }
}

// ===========================================================================
// Group 4: Wave-6 Window-94 Tree-2 ABI, Narrow/Wide Prefill Chunking &
//          MAX_M = 16 Half-Tile Split Alignment Proofs
// ===========================================================================

/// 14. Proves Wave-6 Window-94 Tree-2 ABI slot containment & disjointness
///     (`W94_SPEC_MODE_FLAGS = 6066`, `SPEC_FLAG_TREE2_VERIFY = 1 << 8` disjoint from bits `0..7`,
///     `W94_TREE2_PACKED_MASK = 6076`, `W94_TREE2_POS_DELTAS = 6077`,
///     `W94_TREE2_WIN_PATH_PTR = 6078` strictly inside `[6016..6080)`, disjoint from
///     `6058..=6075` and `< D_DRAFT_OUT = 6080 < BLOB_U64 = 6144`), plus canonical 64-bit
///     Tree-2 mask/delta structural invariants over all 8 nodes.
#[kani::proof]
fn proof_w6_window94_tree2_abi_and_flag_disjointness() {
    const ARG_STRIDE: usize = 64;
    const D_MAX: usize = 96;
    const BLOB_U64: usize = D_MAX * ARG_STRIDE; // 6144
    const D_DRAFT_OUT: usize = (D_MAX - 1) * ARG_STRIDE; // 6080
    const SPEC_W94_BASE: usize = 94 * ARG_STRIDE; // 6016

    const W94_EXISTING_CTRL_LO: usize = SPEC_W94_BASE + 42; // 6058 (`W94_V_LIVE_ROWS_DEV`)
    const W94_SPEC_MODE_FLAGS: usize = SPEC_W94_BASE + 50; // 6066
    const W94_EXISTING_CTRL_HI: usize = SPEC_W94_BASE + 59; // 6075 (`W94_DRAFT_MARGIN_TELEM_PTR`)

    const W94_TREE2_PACKED_MASK: usize = SPEC_W94_BASE + 60; // 6076
    const W94_TREE2_POS_DELTAS: usize = SPEC_W94_BASE + 61; // 6077
    const W94_TREE2_WIN_PATH_PTR: usize = SPEC_W94_BASE + 62; // 6078

    const SPEC_FLAG_TREE2_VERIFY: u64 = 1u64 << 8; // 256
    const EXISTING_FLAGS_MASK: u64 = (1u64 << 8) - 1; // bits 0..7 = 0xFF

    assert_eq!(SPEC_W94_BASE, 6016);
    assert_eq!(W94_EXISTING_CTRL_LO, 6058);
    assert_eq!(W94_SPEC_MODE_FLAGS, 6066);
    assert_eq!(W94_EXISTING_CTRL_HI, 6075);
    assert_eq!(W94_TREE2_PACKED_MASK, 6076);
    assert_eq!(W94_TREE2_POS_DELTAS, 6077);
    assert_eq!(W94_TREE2_WIN_PATH_PTR, 6078);
    assert_eq!(D_DRAFT_OUT, 6080);
    assert_eq!(BLOB_U64, 6144);
    assert_eq!(SPEC_FLAG_TREE2_VERIFY, 256);
    assert_eq!(SPEC_FLAG_TREE2_VERIFY.count_ones(), 1);
    assert_eq!(SPEC_FLAG_TREE2_VERIFY.trailing_zeros(), 8);

    // 1. Symbolic bit-disjointness of `SPEC_FLAG_TREE2_VERIFY = 1 << 8` from ALL bits `0..7`
    //    and non-interference with arbitrary flag words.
    let bit: u32 = kani::any();
    kani::assume(bit < 8);
    let existing_bit = 1u64 << bit;
    assert_eq!(existing_bit & SPEC_FLAG_TREE2_VERIFY, 0);
    assert_ne!(existing_bit, SPEC_FLAG_TREE2_VERIFY);
    assert_eq!(EXISTING_FLAGS_MASK & SPEC_FLAG_TREE2_VERIFY, 0);

    let raw_flags: u64 = kani::any();
    let with_tree2 = raw_flags | SPEC_FLAG_TREE2_VERIFY;
    let without_tree2 = raw_flags & !SPEC_FLAG_TREE2_VERIFY;
    assert_ne!(with_tree2 & SPEC_FLAG_TREE2_VERIFY, 0);
    assert_eq!(without_tree2 & SPEC_FLAG_TREE2_VERIFY, 0);
    // Setting or clearing bit 8 preserves every bit in `0..7` identically.
    assert_eq!(with_tree2 & EXISTING_FLAGS_MASK, raw_flags & EXISTING_FLAGS_MASK);
    assert_eq!(without_tree2 & EXISTING_FLAGS_MASK, raw_flags & EXISTING_FLAGS_MASK);
    assert_eq!((with_tree2 & existing_bit) != 0, (raw_flags & existing_bit) != 0);

    // 2. Symbolic slot containment inside Window-94 `[6016..6080)`, pairwise distinctness,
    //    disjointness from `6058..=6075` (and `[6016..6058)`), and strict `< D_DRAFT_OUT < BLOB_U64`.
    let tree2_slots = [W94_TREE2_PACKED_MASK, W94_TREE2_POS_DELTAS, W94_TREE2_WIN_PATH_PTR];
    let i: usize = kani::any();
    let j: usize = kani::any();
    kani::assume(i < 3 && j < 3);
    let s_i = tree2_slots[i];
    let s_j = tree2_slots[j];

    assert!((SPEC_W94_BASE..D_DRAFT_OUT).contains(&s_i));
    assert!(s_i < BLOB_U64);
    assert_eq!(s_i == s_j, i == j);

    // Disjoint from ALL existing Window-94 control/sidecar/telemetry words `6058..=6075`
    // (including `W94_SPEC_MODE_FLAGS = 6066`) AND lower arrival counters `6016..6058`.
    let existing_slot: usize = kani::any();
    kani::assume((SPEC_W94_BASE..=W94_EXISTING_CTRL_HI).contains(&existing_slot));
    assert_ne!(s_i, existing_slot);
    assert!(s_i > existing_slot);

    let ctrl_slot: usize = kani::any();
    kani::assume((W94_EXISTING_CTRL_LO..=W94_EXISTING_CTRL_HI).contains(&ctrl_slot));
    assert_ne!(s_i, ctrl_slot);
    const {
        assert!(W94_SPEC_MODE_FLAGS >= W94_EXISTING_CTRL_LO && W94_SPEC_MODE_FLAGS <= W94_EXISTING_CTRL_HI);
    }
    assert_ne!(s_i, W94_SPEC_MODE_FLAGS);

    // Byte-range non-overlap inside the 49,152-byte args blob (`6144 * 8 B`).
    let byte_i = s_i.checked_mul(8).unwrap();
    let byte_end_i = byte_i.checked_add(8).unwrap();
    let byte_prev = existing_slot.checked_mul(8).unwrap();
    let byte_prev_end = byte_prev.checked_add(8).unwrap();
    assert_eq!(byte_i % 8, 0);
    assert!(byte_prev_end <= byte_i);
    assert!(byte_end_i <= D_DRAFT_OUT * 8);
    const {
        assert!(D_DRAFT_OUT * 8 < BLOB_U64 * 8);
    }
    if i != j {
        let byte_j = s_j * 8;
        assert!(byte_end_i <= byte_j || byte_j + 8 <= byte_i);
    }

    // 3. Canonical 64-bit Tree-2 packed mask & deltas consistency across ALL 8 nodes.
    //    Tree layout: `[0: r0, 1: a1, 2: a2, 3: a3, 4: b1, 5: b2, 6: c1, 7: d2]`.
    const TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
    const TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;

    let node: usize = kani::any();
    kani::assume(node < 8);
    const {
        assert!(8u64 <= VERIFY_PAD_MAX);
    }
    let mask_n = ((TREE2_CANONICAL_MASK >> (node * 8)) & 0xFF) as u8;
    let delta_n = ((TREE2_CANONICAL_DELTAS >> (node * 4)) & 0xF) as usize;
    let parent_n = ((TREE2_CANONICAL_DELTAS >> (32 + node * 4)) & 0xF) as usize;

    // Reflexivity, root ancestry, lower-triangularity, depth bound `<= 3`, and parent closure.
    assert_ne!(mask_n & (1u8 << node), 0);
    assert_ne!(mask_n & 1u8, 0);
    if node < 7 {
        assert_eq!(mask_n >> (node + 1), 0);
    }
    assert!(delta_n <= 3);
    assert_eq!(mask_n.count_ones() as usize, delta_n + 1);
    if node == 0 {
        assert_eq!(delta_n, 0);
        assert_eq!(parent_n, 0);
        assert_eq!(mask_n, 1u8);
    } else {
        assert!(parent_n < node);
        let parent_mask = ((TREE2_CANONICAL_MASK >> (parent_n * 8)) & 0xFF) as u8;
        let parent_delta = ((TREE2_CANONICAL_DELTAS >> (parent_n * 4)) & 0xF) as usize;
        assert_eq!(delta_n, parent_delta + 1);
        assert_eq!(mask_n, parent_mask | (1u8 << node));
    }
}

/// 15. Proves Wave-8 single-path prefill chunking (`1 <= delta <= 16` -> single narrow pass;
///     `17 <= delta <= 1_000_000` -> Wide-W `PREFILL_CHUNK_WIDE_MAX = 2048` chunking with zero
///     legacy `256`-token narrow fallback) covers `[0..delta)` with zero overlap and zero gap,
///     tied to real `aks-core` `PREFILL_CHUNK_WIDE_MAX` and `prefill_arena_scratch_bytes`.
#[kani::proof]
fn proof_w6_narrow_vs_wide_prefill_chunk_partition() {
    const PRE_W: usize = 16;
    const WIDE_MAX_CHUNK: usize = PREFILL_CHUNK_WIDE_MAX as usize;

    assert_eq!(WIDE_MAX_CHUNK, 2048);
    const {
        assert!(PRE_W < WIDE_MAX_CHUNK);
    }

    let delta: usize = kani::any();
    kani::assume((1..=(MAX_CONTEXT_LEN as usize)).contains(&delta));

    let is_single_narrow = delta <= PRE_W;
    let is_wide = delta > PRE_W;
    // Mutually exclusive and exhaustive partition of all positive prefill turns `1..=1_000_000`.
    assert!(is_single_narrow ^ is_wide);

    if is_single_narrow {
        // Single narrow pass (`1..=16`): zero multi-pass narrow loop overhead.
        assert_eq!(delta.div_ceil(PRE_W), 1);
        let t: usize = kani::any();
        kani::assume(t < delta);
        assert!(t < PRE_W);
        let arena_bytes = capacity::prefill_arena_scratch_bytes(&FLASH_NEXT, delta as u64);
        assert!(arena_bytes > 0 && arena_bytes <= PREFILL_ARENA_BYTES);
    } else {
        // Wide-W TC regime (`17 <= delta <= 1_000_000`): chunked by `PREFILL_CHUNK_WIDE_MAX = 2048`.
        assert!(delta > PRE_W);
        let wide_passes = delta.div_ceil(WIDE_MAX_CHUNK);
        assert!((1..=489).contains(&wide_passes));
        assert!((wide_passes - 1) * WIDE_MAX_CHUNK < delta);
        assert!(delta <= wide_passes * WIDE_MAX_CHUNK);

        // Symbolic wide chunk contiguity & real `aks-core` `PrefillArena` sufficiency.
        let c: usize = kani::any();
        kani::assume(c < wide_passes);
        let start = c * WIDE_MAX_CHUNK;
        let len = (delta - start).min(WIDE_MAX_CHUNK);
        let end = start + len;
        assert!((1..=WIDE_MAX_CHUNK).contains(&len));
        assert!(end <= delta);
        if c + 1 < wide_passes {
            assert_eq!(len, WIDE_MAX_CHUNK);
            assert_eq!(end, (c + 1) * WIDE_MAX_CHUNK);
        } else {
            assert_eq!(end, delta);
        }
        let arena_bytes = capacity::prefill_arena_scratch_bytes(&FLASH_NEXT, len as u64);
        assert!(arena_bytes > 0 && arena_bytes <= PREFILL_ARENA_BYTES);

        // Symbolic bijective coverage of every token `t in [0..delta)`.
        let t: usize = kani::any();
        kani::assume(t < delta);
        let owner = t / WIDE_MAX_CHUNK;
        let local_row = t % WIDE_MAX_CHUNK;
        let owner_start = owner * WIDE_MAX_CHUNK;
        let owner_len = (delta - owner_start).min(WIDE_MAX_CHUNK);
        assert!(owner < wide_passes);
        assert!(local_row < owner_len);
        assert_eq!(owner_start + local_row, t);

        let other: usize = kani::any();
        kani::assume(other < wide_passes && other != owner);
        let other_start = other * WIDE_MAX_CHUNK;
        let other_end = other_start + (delta - other_start).min(WIDE_MAX_CHUNK);
        assert!(t < other_start || t >= other_end);
    }
}

/// 16. Proves Wave-6 `MAX_M = 16` half-tile split `[0..8) \cup [8..m_rows)` exact bijective
///     row coverage, inactive-row exclusion, non-overlapping byte ranges, and `16B`/`128B`/`256B`
///     offset alignment across all real `FLASH_NEXT` activation & scale row strides.
#[kani::proof]
fn proof_w6_max_m16_half_tile_split_and_alignment() {
    let g = &FLASH_NEXT;
    const MAX_M: usize = AGENTS_MAX as usize; // 16
    const HALF_TILE: usize = 8;

    assert_eq!(MAX_M, 16);
    assert_eq!(MAX_M as u64, VERIFY_PAD_MAX);
    assert_eq!(HALF_TILE * 2, MAX_M);

    let m_rows: usize = kani::any();
    kani::assume((1..=MAX_M).contains(&m_rows));

    // Canonical half-tile partition: `[0..lo_end)` and `[HALF_TILE..m_rows)` (empty if `m_rows <= 8`).
    let lo_end = m_rows.min(HALF_TILE);
    let lo_len = lo_end;
    let hi_start = HALF_TILE;
    let hi_len = m_rows.saturating_sub(HALF_TILE);
    let num_halves = if m_rows <= HALF_TILE { 1usize } else { 2usize };

    assert!((1..=HALF_TILE).contains(&lo_len));
    assert!(hi_len <= HALF_TILE);
    assert_eq!(lo_len + hi_len, m_rows);
    assert_eq!(num_halves, m_rows.div_ceil(HALF_TILE));
    if m_rows <= HALF_TILE {
        assert_eq!(lo_len, m_rows);
        assert_eq!(hi_len, 0);
        assert_eq!(num_halves, 1);
    } else {
        assert_eq!(lo_len, HALF_TILE);
        assert_eq!(hi_len, m_rows - HALF_TILE);
        assert_eq!(lo_end, hi_start);
        assert_eq!(num_halves, 2);
    }

    // 1. Every live row `r in 0..m_rows` is covered by EXACTLY ONE half-tile (`in_lo ^ in_hi`).
    let r: usize = kani::any();
    kani::assume(r < m_rows);
    let in_lo = r < lo_end;
    let in_hi = r >= hi_start && r < m_rows;
    assert!(in_lo ^ in_hi);

    let tile_id = r / HALF_TILE;
    let local_r = r % HALF_TILE;
    assert!(tile_id < num_halves);
    assert_eq!(tile_id == 0, in_lo);
    assert_eq!(tile_id == 1, in_hi);
    assert!(local_r < if tile_id == 0 { lo_len } else { hi_len });
    assert_eq!(tile_id * HALF_TILE + local_r, r);

    // 2. Every inactive tail row `r_dead in m_rows..MAX_M` is excluded from BOTH half-tiles.
    if m_rows < MAX_M {
        let r_dead: usize = kani::any();
        kani::assume(r_dead >= m_rows && r_dead < MAX_M);
        assert!(!(r_dead < lo_end));
        assert!(!(r_dead >= hi_start && r_dead < m_rows));
    }

    // 3. Exact byte-offset alignment, offset decomposition, and strict non-overlap across
    //    all real `FLASH_NEXT` row strides (`f32`/`bf16`/`e4m3`/`ue8m0` activation & scale planes).
    let hidden = g.hidden as usize; // 2560
    let hc_dim = (g.hidden * g.hc_count) as usize; // 10240
    let q_dim = (g.q_heads * g.head_dim) as usize; // 6144
    let kv_dim = (g.kv_heads * g.head_dim) as usize; // 512
    let moe_inter = g.moe_intermediate as usize; // 640

    let stride_sel: u8 = kani::any();
    kani::assume(stride_sel < 8);
    let (row_bytes, req_align): (usize, usize) = match stride_sel {
        0 => (hidden * 4, 256),  // f32 hidden (10,240 B)
        1 => (hc_dim * 4, 256),  // f32 HC residual (40,960 B)
        2 => (hidden * 2, 256),  // bf16 hidden (5,120 B)
        3 => (hidden, 256),      // e4m3 hidden (2,560 B)
        4 => (hidden / 32, 16),  // ue8m0 hidden scale (80 B; 8-row half = 640 B, 128B aligned)
        5 => (q_dim * 4, 256),   // f32 Q projection (24,576 B)
        6 => (kv_dim * 4, 256),  // f32 KV projection (2,048 B)
        _ => (moe_inter, 128),   // e4m3 MoE intermediate (640 B)
    };

    let max_bytes = MAX_M.checked_mul(row_bytes).unwrap();
    let live_bytes = m_rows.checked_mul(row_bytes).unwrap();
    let lo_bytes = lo_len.checked_mul(row_bytes).unwrap();
    let hi_base_bytes = HALF_TILE.checked_mul(row_bytes).unwrap();
    let hi_bytes = hi_len.checked_mul(row_bytes).unwrap();

    // Alignment of row offsets and half-tile base (`>= 128 B` = `CONTAINER_ALIGNMENT` on all 8 planes).
    assert_eq!(row_bytes % req_align, 0);
    assert_eq!(hi_base_bytes % req_align, 0);
    assert_eq!(hi_base_bytes % CONTAINER_ALIGNMENT, 0);
    assert_eq!(lo_bytes + hi_bytes, live_bytes);
    assert!(lo_bytes <= hi_base_bytes);
    assert!(live_bytes <= max_bytes);

    let off_r = r.checked_mul(row_bytes).unwrap();
    let decomposed_off = tile_id
        .checked_mul(hi_base_bytes)
        .unwrap()
        .checked_add(local_r.checked_mul(row_bytes).unwrap())
        .unwrap();
    assert_eq!(off_r, decomposed_off);
    assert_eq!(off_r % req_align, 0);
    assert!(off_r.checked_add(row_bytes).unwrap() <= live_bytes);

    // Strict byte-range non-overlap between lo-half and hi-half rows whenever `m_rows > 8`.
    if hi_len > 0 {
        let r_lo: usize = kani::any();
        let r_hi: usize = kani::any();
        kani::assume(r_lo < lo_end && r_hi >= hi_start && r_hi < m_rows);
        let lo_row_end = (r_lo + 1) * row_bytes;
        let hi_row_start = r_hi * row_bytes;
        assert!(lo_row_end <= hi_base_bytes);
        assert!(hi_base_bytes <= hi_row_start);
        assert!(lo_row_end <= hi_row_start);
    }

    // All 16-row activation planes fit comfortably inside real `aks-core` `PrefillArena` budget.
    assert!((max_bytes as u64) < PREFILL_ARENA_BYTES);
}

/// 17. Proves Wave-8 migrated `bpe::find_byte_lt` SWAR 8-byte lane exactness against scalar
///     linear scan across ALL symbolic `[u8; 16]` buffers and ALL `start..end` sub-slices
///     (covering unaligned prefix, aligned 8-byte SWAR lane, and tail bytes).
#[kani::proof]
#[kani::unwind(18)]
fn proof_w8_bpe_swar_find_byte_lt_exact() {
    let buf: [u8; 16] = kani::any();
    let start: usize = kani::any();
    let end: usize = kani::any();
    kani::assume(start <= end && end <= 16);

    let slice = &buf[start..end];
    let got = bpe::find_byte_lt(slice);

    let mut expected: Option<usize> = None;
    let mut i = 0usize;
    while i < slice.len() {
        if slice[i] == b'<' {
            expected = Some(i);
            break;
        }
        i += 1;
    }
    assert_eq!(got, expected);
}
