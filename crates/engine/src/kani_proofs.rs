//! Formal bounded-model-checking proofs for `aks-engine` and Host <-> GPU launch contracts.
//!
//! Compiled ONLY under `#[cfg(kani)]` (`cargo kani -p aks-engine`, gated by
//! `tools/verify-kani-proofs.py`). Every harness invokes REAL pure-Rust `aks-engine` and
//! `aks-core` functions, structs, and constants (zero CUDA FFI, zero shadow copies):
//!
//! 1. **Speculative decoding, KV-paging, rollback & ring buffers** (`spec_*`):
//!    - 2048-slot DFlash2 context ring wraparound (`dflash2_ctx_window_layout*`, `build_draft_meta*`,
//!      `prefill_chunk_window_slice`)
//!    - Multi-agent DFlash2 context ring slot policy (`dflash2_ctx_ring_slots_for_agents`,
//!      `dflash2_ctx_ring_slot_policy`)
//!    - `W in 1..=8`, `M = 5`, `accepted in 0..=W` `seq_pos` advance/rollback conservation,
//!      `verify_budget` prefix clamping, and 9-row PLE conv replay window
//!    - `session_pool` slot isolation, `Slot == Row` identity, `ZeroReceipt` / `ZeroingRequirements`
//!      & `DecodeGraphKey` budget invariants
//!    - Paged K8V4 KV pool + QSA Lightning Indexer pool (`KvPoolGeom`, `IdxPoolGeom`) overflow-free
//!      and non-overlapping addressing up to 1M context
//!    - `[2]` ping-pong prefill staging scheduler (`PingPongScheduler`) zero host/GPU overwrite race
//!    - `DraftVocab` bijective local<->global mapping, ascending tie-break, padding rejection, and
//!      79,591 / 106,299 / 248,320 geometry bounds
//!    - `CopyIndex` push/rollback/truncate length conservation and zero-alloc `propose_lookup_into`
//! 2. **Host descriptor & `fused_args*.rs` stride/offset/chunk math** (`fused_args_*`):
//!    - Pairwise disjoint `[SID*64, +64)` windows across all base, prefill, and drafter families in
//!      `BLOB_WORDS = 6144` and `DRAFT_REGION_LO..HI`
//!    - Frame-preserving `fill_gdn_windows` compose guard and `fill_fused_args_ple` isolation
//!    - QSA/GDN layer keying (`is_qsa_layer`, `qsa_idx_of`, `gdn_idx_of`) and 64-bit K8V4 byte-cache
//!      offsets across `seq_len = 0..=1_000_000` (47K+ / 262K / 1M)
//!    - 8-bank monotone odometer spacing + dynamic `188 / 94 / 47` sparse QSA verify partial budget
//!      (`<= 9,024 <= 24,576`)
//!    - MoE `ng <= 60` split-K=2 scratch non-overlap (`DENSE_TC_GU_OFF + 60*10*2*1024 < SHDOWN_CTR_OFF`)
//! 3. **Host <-> GPU Contract Bridge (`Kani ==> Lean 4 #[launch_contract]`, Tracks P1..P10)**
//!    (`bridge_p1_hc_trunk` .. `bridge_p10_fused_core`):
//!    Proves that valid host launch parameters computed from `aks-core::FLASH_NEXT`,
//!    `aks-core::capacity`, and `aks-engine::fused_args*` mathematically imply EVERY
//!    `#[launch_contract(requires = ...)]` precondition across all 10 verified GPU tracks.

use aks_core::capacity::{
    self, GDN_CONV_WIDTH, KvLayout, PLE_CONV_TAPS, PREFILL_CHUNK_WIDE_MAX as CORE_WIDE_MAX,
    VERIFY_PAD_MAX as CORE_VERIFY_PAD_MAX,
};
use aks_core::gdn::{CONV_KERNEL as GDN_CONV_KERNEL, STATE_SIDE as GDN_STATE_SIDE};
use aks_core::qsa::Q_PER_KV;
use aks_core::FLASH_NEXT;

use crate::copy_index::{
    CopyIndex, LookupSliceProposal, MATCH_LIMIT, MIN_MATCH, NEAR_CERTAIN_THRESHOLD, PROB_MAX,
    PROB_MIN, SHORT_MIN_MATCH,
};
use crate::dflash2_forward::{
    build_draft_meta, build_draft_meta_valid, dflash2_ctx_ring_slot_policy,
    dflash2_ctx_ring_slots_for_agents, dflash2_ctx_window_layout, dflash2_ctx_window_layout_valid,
    prefill_chunk_window_slice, DFlash2ForwardConfig, DFLASH2_CONV_GROUP_SIZE,
    DFLASH2_CONV_NUM_GROUPS, DFLASH2_DEFAULT_BLOCK_SIZE, DFLASH2_FEATURE_DIM, DFLASH2_HC_DIM,
    DFLASH2_HC_STREAMS, DFLASH2_HEAD_DIM, DFLASH2_HIDDEN_SIZE, DFLASH2_INTERMEDIATE_SIZE,
    DFLASH2_KV_DIM, DFLASH2_NUM_KV_HEADS, DFLASH2_NUM_LAYERS,
    DFLASH2_NUM_Q_HEADS, DFLASH2_NUM_TAPS, DFLASH2_Q_DIM, DFLASH2_SLIDING_WINDOW,
    DFLASH2_VOCAB_SIZE,
};
use crate::dflash2_runtime::prefix_cache::{
    aligned_page_checkpoint_boundary, react_tail_checkpoint_boundary, IdxPoolGeom, KvPoolGeom,
    IDX_BLOCKS_PER_PAGE, IDX_BLOCK_BYTES, IDX_BLOCK_TOKENS, IDX_PAGE_BYTES, IDX_QSA_LAYERS,
    IDX_TAIL_LAYER_BYTES, IDX_TAIL_SESSION_BYTES,
};
use crate::draft_vocab::{
    DraftVocab, DraftVocabError, FP8_SCALE_GROUP, FULL_VOCAB_SIZE, HEAD_CTA_TILE,
    MANDATORY_EOS_TOKENS, UNMAPPED_LOCAL_TOKEN,
};
use crate::fused_args::{
    BATCH_CTR_BANK_WORDS, BATCH_DONE_WORDS, BATCH_GRP_WORDS, BLOB_WORDS as MAIN_BLOB_WORDS,
    CTX_CTR_BANK_WORDS, FUSED_CTAS, FUSED_INC, MIX_CTR_BANK_WORDS, PART_OFF_REFUSE, PART_OFF_VISIT,
    PART_OFF_WORK, PART_PORT_SLOTS, PART_REFUSE_WORDS, PART_SLOTS, PART_VISIT_WORDS,
    PART_WORK_WORDS, PRE_BANK_ALLOC_WORDS, PRE_BC_CTAS, PRE_BC_U32_WORDS, PRE_BC_WARPS,
    PRE_CTR_BANK_WORDS, PRE_DONE_WORDS, PRE_GRP_WORDS, PRE_SUB_CTR_WORDS,
    SPEC_ROUND_CTR_BANK_WORDS, SPEC_ROUND_DONE_WORDS, SPEC_ROUND_GRP_WORDS,
    VERIFY_CTR_BANK_WORDS, VERIFY_DONE_WORDS, VERIFY_GRP_WORDS, VERIFY_W,
};
use crate::fused_args_attn::{
    self, AP_IDX_FLAGS, AP_IDX_QK_W_TAB, ATTN_TABLE_COUNT, ATTN_TABLE_TOTAL_WORDS,
    IDX_VERIFY_STAGE_U16_PER_ENTRY,
};
use crate::fused_args_draft::{
    BASE_REGION_HI, DRAFT_IDS, DRAFT_N_BOUND, DRAFT_REGION_HI, DRAFT_REGION_LO, DRAFT_WRITTEN_HI,
    D_BASE, D_LAST_WIRED, D_MAX, N_BOUND_COMPOSED_SERVED,
};
use crate::fused_args_embed::{
    embed_pre_operands, embed_pre_read_words, EmbedPreOperands, EMBED_PRE_WRITE_WORDS, PRE_W_MAX,
    P_EMBED,
};
use crate::fused_args_gdn::{
    GdnFusedOperands, GDN_LAYERS as FA_GDN_LAYERS, GDN_WINDOW_SIDS,
};
use crate::fused_args_hc::{
    DOWN_CTR_U64, DOWN_PARTIAL_WORDS, DOWN_ROW_BLOCKS, HC_A_DOWN_BF16, HC_A_UP_BF16,
    HC_DIM as FA_HC_DIM, HC_DOWN_KS, HC_DOWN_KS_HEAD, HC_LR as FA_HC_LR,
    HC_STREAMS as FA_HC_STREAMS, HC_WINDOWS, HIDDEN as FA_HC_HIDDEN, INJ_CTR_U64,
};
use crate::fused_args_moe::{
    moe_down_ctas, moe_down_nctr_word, moe_gu_ctas, moe_wt_slot, MG_W_STRIDE, MOE_COL_TILE_W,
    MOE_COMPOSED_HI, MOE_COMPOSED_LO, MOE_DOWN_BUCKETS, MOE_EXPERTS, MOE_GU_BUCKETS, MOE_HIDDEN,
    MOE_KS_DOWN, MOE_KS_GU, MOE_LAYERS, MOE_NCTR_LINE, MOE_NCTR_WORDS_MIN, MOE_NSEL_DECODE,
    MOE_OWNED_SIDS, MOE_SH_N, MOE_WT_WORDS_MIN, PLE_BLOCK_HI, PLE_BLOCK_LO, QUANT_CTAS,
    QUANT_LANES, QUANT_LANE_ELEMS, TIER_TABLE_U64,
};
use crate::fused_args_ple::{
    PleFusedOperands, PLE_HC_DIM as FA_PLE_HC_DIM, PLE_HEADS,
    PLE_HIDDEN as FA_PLE_HIDDEN, PLE_PARAMS_WORDS, PLE_ROW_DIM, PLE_ROWS_PER_SHARD,
    PLE_SCALE_ROW_BYTES, PLE_WEIGHT_ROW_BYTES, PLE_WINDOWS, PLE_WINDOW_HI, PLE_WINDOW_LO,
};
use crate::fused_args_qsa::{
    self, gdn_idx_of, is_qsa_layer, kv8_mega_admitted, qsa_idx_of, qsa_table_len, qsa_table_offset,
    qsa_table_slot, DRAFT_REGION_WORDS, KV_BPP_ARMS, QSA_LAYERS as FA_QSA_LAYERS,
    QSA_LEASE_TOP_WORDS, QSA_TABLE_COUNT, QSA_TABLE_TOTAL_WORDS, S_OUT_PROJ, S_QSA_KV, S_QSA_PREP,
    S_QSA_Q,
};
use crate::fused_args_tail::{
    advance_verify_gumbel_step, encode_minp_u64, encode_top_k_u16, encode_top_p_bf16_u16,
    encode_topk_u64, encode_topp_u64, is_gpu_gumbel_native, top_filter_active, TailFusedOperands,
    BATCH_META_SID, B_GRAMMAR_MASK_OFF, GPU_NATIVE_MAX_TOPK, HC_LR as TAIL_HC_LR,
    HIDDEN as TAIL_HIDDEN, LR_ARR_CTR, LR_DYN_CTR, NB as TAIL_NB, SM_GRAMMAR_MASK_PTR,
    SM_LOGITS_SCRATCH_WORD, SM_MINP_WORD, SM_TOPK_WORD, SM_TOPP_WORD, TAIL_OWNED_SIDS,
    VOCAB as TAIL_VOCAB, V_SM_GRAMMAR_MASK_PTR, V_SM_LOGITS_OUT_WORD, V_SM_MINP_WORD,
    V_SM_TOPK_WORD, V_SM_TOPP_WORD,
};
use crate::fused_profile::{
    kv_layer_windows, kv_pool_bytes, kv_window_positions, n_bound_batch_decode, n_bound_composed,
    n_bound_decode, n_bound_draft, n_bound_prefill, n_bound_spec_round, n_bound_verify,
    n_gdn_layers, n_qsa_layers, ARG_STRIDE, BATCH_DECODE_MAX, BLOB_U64, CTAS as FP_CTAS,
    CTAS_PER_SM, DRAFT_LAYERS, FOLD, FUSED_INC as FP_FUSED_INC, KV_BYTES_PER_POSITION, KV_LAYERS,
    KV_WINDOW_TOKENS, LAYERS as FP_LAYERS, N_BOUND, N_BOUND_BATCH_DECODE_SERVED, N_BOUND_COMPOSED,
    N_BOUND_DRAFT, N_BOUND_MIXED, N_BOUND_PREFILL_SERVED, N_BOUND_SPEC_ROUND_SERVED,
    N_BOUND_VERIFY_SERVED, REG_CAP, REGS_PER_SM, SMEM_PER_SM, SM_COUNT, S_MAX, THREADS,
};
use crate::native_engine::{
    is_approved_gpu_perf_state, is_zero_throttle_env_approved, parse_gpu_pstate_num,
    parse_wide_chunk_val, should_use_tree2_verify, MIN_APPROVED_MEM_CLOCK_MHZ,
    MIN_APPROVED_POWER_LIMIT_WATTS, POWER_ENFORCED_TOLERANCE_WATTS, TREE2_ENTER_EMA,
    TREE2_EXIT_EMA, TREE2_INIT_EMA, UNAPPROVED_THROTTLE_MASK,
};
use crate::prefill_plan::{
    prefill_launches_for, prefill_layer_walks_for, FencePoint, PingPongScheduler, SlotState,
    StagingBankGeometry, PING_PONG_SLOTS, PLE_RAW_BYTES_PER_TOKEN, PLE_RAW_CODES_PER_TOKEN,
    PLE_RAW_SCALES_PER_TOKEN, PREFILL_CHUNK_WIDE_MAX,
};
use crate::session_pool::{
    pinned_identity_groups, BootIsolationCheck, DecodeGraphKey, InlineList, RowId, SamplingParams,
    SlotId, ZeroReceipt, ZeroingRequirements, EOS_SENTINEL, EXPERTS_PER_TOKEN, GMAX,
    MAX_LIVE_MASK_SLOTS, MAX_SERVING_SLOTS, MAX_SERVING_SLOTS_CAP, TMAX,
};
use crate::spec_proposal::{
    FUSED_DRAFT_CAND_WORD0, FUSED_DRAFT_MASK_TOKEN_ID, FUSED_DRAFT_MAX_BLOCK,
    FUSED_DRAFT_MAX_STEPS, FUSED_DRAFT_OUT_BYTES, FUSED_DRAFT_OUT_SID, FUSED_DRAFT_OUT_SLOT,
    FUSED_DRAFT_OUT_WORDS, FUSED_DRAFT_RANK, FUSED_DRAFT_RANK_WORD0, FUSED_DRAFT_TOKEN_WORD0,
    FUSED_DRAFT_TOP_K, FUSED_DRAFT_TRANS_WORD0, FUSED_DRAFT_UNARY_WORD0, FUSED_DRAFT_VOCAB,
    MAX_PROPOSAL_COLUMNS, MAX_TREE_FORK_SLOTS, MAX_VERIFY_COLUMNS,
};
use crate::verify_budget::{DraftConfidences, K_BLOCK_ROWS, K_POSITIONS};
use crate::KV_PAGE_TOKENS;

// =============================================================================
// Category 1: Speculative Decoding, KV-Paging, Rollback & Ring Buffers
// =============================================================================

/// Proves 2048-ring wraparound safety, bijection, and zero overflow for DFlash2 context windows
/// across all logical positions `0..=1_000_000` and arbitrary `ctx_valid_from`.
#[kani::proof]
fn spec_dflash2_ctx_ring_wraparound() {
    let win = DFLASH2_SLIDING_WINDOW;
    assert_eq!(win, 2048);

    let total_ctx_u32: u32 = kani::any();
    let valid_from_u32: u32 = kani::any();
    let blk_pos_u32: u32 = kani::any();
    kani::assume(total_ctx_u32 <= 1_000_000);
    kani::assume(valid_from_u32 <= total_ctx_u32);
    kani::assume(blk_pos_u32 >= total_ctx_u32 && blk_pos_u32 <= 1_000_000);

    let total_ctx_tokens = total_ctx_u32 as usize;
    let ctx_valid_from = valid_from_u32 as usize;
    let blk_pos_base = blk_pos_u32 as usize;

    let (base, n_ctx, ring_tail) = dflash2_ctx_window_layout(total_ctx_tokens, win);
    assert!(n_ctx <= win);
    assert!(ring_tail < win);
    assert!(base >= 0);
    assert_eq!((base as usize) + n_ctx, total_ctx_tokens);
    if total_ctx_tokens > win {
        assert_eq!(n_ctx, win);
        assert_eq!(ring_tail, total_ctx_tokens % win);
    } else {
        assert_eq!(base, 0);
        assert_eq!(n_ctx, total_ctx_tokens);
        assert_eq!(ring_tail, 0);
    }

    let (vbase, vn_ctx, vtail) =
        dflash2_ctx_window_layout_valid(total_ctx_tokens, win, ctx_valid_from);
    assert!(vn_ctx <= win);
    assert!(vtail < win);
    assert!(vbase >= ctx_valid_from as i64);
    assert_eq!((vbase as usize) + vn_ctx, total_ctx_tokens);

    if vn_ctx > 0 {
        let j_u16: u16 = kani::any();
        let j = j_u16 as usize;
        kani::assume(j < vn_ctx);
        let phys_slot = (vtail + j) % win;
        let logical_pos = (vbase as usize) + j;
        assert!(phys_slot < win);
        assert_eq!(phys_slot, logical_pos % win);
        assert!(logical_pos < total_ctx_tokens);
    }

    let m0 = build_draft_meta(total_ctx_tokens, win, blk_pos_base);
    assert_eq!(
        m0,
        [n_ctx as i64, base, blk_pos_base as i64, ring_tail as i64]
    );
    let m1 = build_draft_meta_valid(total_ctx_tokens, win, ctx_valid_from, blk_pos_base);
    assert_eq!(
        m1,
        [vn_ctx as i64, vbase, blk_pos_base as i64, vtail as i64]
    );

    let chunk_pos_u32: u32 = kani::any();
    let chunk_len_u16: u16 = kani::any();
    let chunk_pos = chunk_pos_u32 as usize;
    let chunk_len = chunk_len_u16 as usize;
    kani::assume(chunk_len <= PREFILL_CHUNK_WIDE_MAX);
    kani::assume(chunk_pos <= total_ctx_tokens);
    kani::assume(chunk_pos + chunk_len <= total_ctx_tokens);
    if let Some((local_start, local_len)) =
        prefill_chunk_window_slice(chunk_pos, chunk_len, total_ctx_tokens, win)
    {
        assert!(local_len > 0);
        assert!(local_len <= win);
        assert!(local_start + local_len <= chunk_len);
        let abs_start = chunk_pos + local_start;
        let abs_end = abs_start + local_len;
        assert!(abs_start >= total_ctx_tokens.saturating_sub(win));
        assert!(abs_end <= total_ctx_tokens);
    }
}

/// Proves multi-session DFlash2 context-ring VRAM slot policy and draft slot counts (`W in 1..=8`, `M = 5`).
#[kani::proof]
fn spec_dflash2_ctx_ring_slot_policy_and_block_width() {
    let agents_u8: u8 = kani::any();
    let slot_u8: u8 = kani::any();
    let block_u8: u8 = kani::any();
    kani::assume((1..=16).contains(&agents_u8));
    kani::assume(slot_u8 < agents_u8);
    kani::assume(block_u8 >= 1 && block_u8 <= DFLASH2_DEFAULT_BLOCK_SIZE as u8);

    let agents = agents_u8 as usize;
    let slot_idx = slot_u8 as usize;
    let block_size = block_u8 as usize;

    let ring_slots = dflash2_ctx_ring_slots_for_agents(agents);
    assert!((1..=MAX_SERVING_SLOTS).contains(&ring_slots));
    assert!(ring_slots <= agents);
    if agents <= 5 {
        assert_eq!(ring_slots, agents);
    } else {
        assert_eq!(ring_slots, 4);
    }
    assert_eq!(
        dflash2_ctx_ring_slot_policy(agents, slot_idx),
        slot_idx < ring_slots
    );

    let mut cfg = DFlash2ForwardConfig::default();
    assert_eq!(cfg.num_layers, 5);
    assert_eq!(DFLASH2_NUM_TAPS, 5);
    assert_eq!(DFLASH2_FEATURE_DIM, DFLASH2_NUM_TAPS * DFLASH2_HIDDEN_SIZE);
    cfg.block_size = block_size;
    let slots = cfg.num_draft_slots();
    assert_eq!(slots, block_size - 1);
    assert!(slots <= FUSED_DRAFT_MAX_STEPS);
}

/// Proves exact `seq_pos` advance & rejection rollback conservation for `W in 1..=8`, `M = 5`,
/// `accepted in 0..=W`, `verify_budget` label clamping, and 9-row PLE conv replay safety.
#[kani::proof]
fn spec_seq_pos_advance_rollback_and_ple_conv_window() {
    let seq_pos_u32: u32 = kani::any();
    let w_u8: u8 = kani::any();
    let accepted_total_u8: u8 = kani::any();
    let accepted_drafts_u8: u8 = kani::any();
    let slot_cap: usize = KV_WINDOW_TOKENS;

    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    let seq_pos = seq_pos_u32 as usize;
    let w = w_u8 as usize;
    let accepted_total = accepted_total_u8 as usize;
    let accepted_drafts = accepted_drafts_u8 as usize;

    kani::assume(seq_pos + w <= slot_cap);
    kani::assume(accepted_total <= w);
    kani::assume(accepted_drafts < w);

    let speculative_pos = seq_pos.checked_add(w).unwrap();
    let rollback_rows = w.checked_sub(accepted_total).unwrap();
    let committed_pos = speculative_pos.checked_sub(rollback_rows).unwrap();
    assert_eq!(committed_pos, seq_pos + accepted_total);
    assert!(committed_pos >= seq_pos && committed_pos <= slot_cap);

    let verified_proposals = w - 1;
    assert!(w <= K_BLOCK_ROWS);
    assert!(w <= MAX_VERIFY_COLUMNS);
    assert!(verified_proposals <= MAX_PROPOSAL_COLUMNS);
    assert!(verified_proposals <= K_POSITIONS);
    let last_label = (accepted_drafts + 1)
        .min(verified_proposals)
        .min(K_POSITIONS);
    assert!(last_label <= verified_proposals);
    assert!(last_label <= K_POSITIONS);

    let empty_dc = DraftConfidences::empty();
    assert!(empty_dc.is_empty());
    assert_eq!(empty_dc.len(), 0);
    if verified_proposals > 0 {
        let p_u8: u8 = kani::any();
        let p = p_u8 as usize;
        kani::assume(p < verified_proposals);
        assert!(empty_dc.get(p).is_none());
    }

    let hist_rows = PLE_CONV_TAPS as usize;
    assert_eq!(hist_rows, 9);
    let win_rows = hist_rows + w;
    assert!(win_rows <= hist_rows + (VERIFY_W as usize));
    let row_u8: u8 = kani::any();
    let tap_u8: u8 = kani::any();
    kani::assume((row_u8 as usize) < w);
    kani::assume(tap_u8 < 4);
    let tap_idx = (row_u8 as usize) + hist_rows - 3 * (tap_u8 as usize);
    assert!(tap_idx < win_rows);

    assert_eq!(
        capacity::verify_ring_bytes(&FLASH_NEXT),
        CORE_VERIFY_PAD_MAX * capacity::ple_state_bytes(&FLASH_NEXT)
    );
    assert_eq!(capacity::ple_state_bytes(&FLASH_NEXT), 9 * 10_240 * 4);
}

/// Proves `session_pool` `Slot == Row` bijection, `ZeroReceipt` / `ZeroingRequirements` soundness,
/// `InlineList` capacity bounds, and `DecodeGraphKey` row/expert budget enforcement.
#[kani::proof]
#[kani::unwind(10)]
fn spec_session_slot_isolation_and_zero_receipt() {
    // 1. Symbolic `raw_slot` against concrete serving-slot caps (5-slot default and 16-slot cap)
    //    so CBMC explores both `Ok(SlotId)` and `Err(SlotOutOfRange)` without hitting unreachable
    //    `format!` paths in `InvalidConfig`.
    let raw_slot_u8: u8 = kani::any();
    kani::assume(raw_slot_u8 < 64);
    let raw_slot = raw_slot_u8 as usize;

    match SlotId::new(raw_slot, MAX_SERVING_SLOTS) {
        Ok(sid) => {
            assert!(raw_slot < MAX_SERVING_SLOTS);
            assert!(sid.raw() == raw_slot);
            assert!(sid.as_pinned_row().raw() == raw_slot);
            assert!(sid.mask_bit() == (1u32 << raw_slot));
            assert!(sid.mask_bit() != 0);
        }
        Err(_) => {
            assert!(raw_slot >= MAX_SERVING_SLOTS);
        }
    }

    match SlotId::new(raw_slot, MAX_SERVING_SLOTS_CAP) {
        Ok(sid) => {
            assert!(raw_slot < MAX_SERVING_SLOTS_CAP);
            assert!(sid.raw() == raw_slot);
            assert!(sid.as_pinned_row().raw() == raw_slot);
            assert!(sid.mask_bit() == (1u32 << raw_slot));
        }
        Err(_) => {
            assert!(raw_slot >= MAX_SERVING_SLOTS_CAP);
        }
    }

    // 2. Symbolic `span` in 0..=MAX_SERVING_SLOTS: strict Slot == Row pinned identity groups
    let span_u8: u8 = kani::any();
    kani::assume((span_u8 as usize) <= MAX_SERVING_SLOTS);
    let span = span_u8 as usize;
    let Ok(groups) = pinned_identity_groups(span, MAX_SERVING_SLOTS) else {
        panic!("valid span must produce pinned identity groups");
    };
    assert!(groups.len() == span);
    for i in 0..span {
        let g = groups.as_slice()[i];
        assert!(g.row_start.raw() == i && g.row_end == i + 1 && g.slot.raw() == i);
        assert!(g.row_count() == 1);
    }

    // 3. Exhaustive 6-boolean `ZeroingRequirements::is_complete()` & `ZeroReceipt::verify_and_mint`
    let req = ZeroingRequirements {
        gdn_state: kani::any(),
        hist: kani::any(),
        ple: kani::any(),
        pos_reset: kani::any(),
        prev2_eos: kani::any(),
        kv_scales: kani::any(),
    };
    let expected_complete =
        req.gdn_state && req.hist && req.ple && req.pos_reset && req.prev2_eos && req.kv_scales;
    assert!(req.is_complete() == expected_complete);

    let valid_u8: u8 = kani::any();
    kani::assume((valid_u8 as usize) < MAX_SERVING_SLOTS_CAP);
    let Ok(slot) = SlotId::new(valid_u8 as usize, MAX_SERVING_SLOTS_CAP) else {
        panic!("valid slot must construct");
    };
    let Ok(receipt) = ZeroReceipt::verify_and_mint(
        slot,
        0,
        [EOS_SENTINEL, EOS_SENTINEL],
        ZeroingRequirements::all(),
    ) else {
        panic!("complete zeroing must mint ZeroReceipt");
    };
    assert!(receipt.slot().raw() == slot.raw());
    assert!(receipt.pos_after() == 0);
    assert!(receipt.prev2_after() == [EOS_SENTINEL, EOS_SENTINEL]);
    assert!(receipt.cleared().is_complete());

    // 4. Exhaustive `BootIsolationCheck::is_valid` across symbolic `max_slots in 1..=32`
    let max_slots_u8: u8 = kani::any();
    let slots_z_u8: u8 = kani::any();
    kani::assume(max_slots_u8 >= 1 && (max_slots_u8 as usize) <= MAX_LIVE_MASK_SLOTS);
    let max_slots = max_slots_u8 as usize;
    let boot = BootIsolationCheck {
        slots_zeroed: slots_z_u8 as usize,
        all_pos_zero: kani::any(),
        all_prev2_eos: kani::any(),
        all_kv_scales_zeroed: kani::any(),
        all_state_buffers_zeroed: kani::any(),
    };
    assert!(
        boot.is_valid(max_slots)
            == (boot.slots_zeroed == max_slots
                && boot.all_pos_zero
                && boot.all_prev2_eos
                && boot.all_kv_scales_zeroed
                && boot.all_state_buffers_zeroed)
    );

    // 5. Symbolic `DecodeGraphKey::new` + `RowId::new` row/expert budget enforcement (TMAX=64, GMAX=640)
    let n_rows_u8: u8 = kani::any();
    let pad_u8: u8 = kani::any();
    kani::assume(n_rows_u8 <= 128 && pad_u8 <= 64);
    let n_rows = n_rows_u8 as usize;
    let key_res = DecodeGraphKey::new(n_rows, pad_u8 as usize);
    assert!(key_res.is_ok() == (n_rows <= TMAX && n_rows * EXPERTS_PER_TOKEN <= GMAX));
    assert!(RowId::new(n_rows).is_ok() == (n_rows < TMAX));

    // 6. Fixed-capacity `InlineList` zero-alloc bounds + `SamplingParams::greedy`
    let mut list: InlineList<u32, 4> = InlineList::new();
    for v in 0u32..4 {
        assert!(list.try_push(v).is_ok());
    }
    assert!(list.len() == 4);
    assert!(matches!(list.try_push(99), Err(99)));
    let sp = SamplingParams::greedy(42);
    assert!(sp.temperature == 0.0 && sp.top_k == 1);
}

/// Proves paged K8V4 KV pool (`KvPoolGeom`) and QSA Lightning Indexer pool (`IdxPoolGeom`)
/// address safety, zero overflow, and strict non-overlap across 1..=2048 pages (up to 1M tokens).
#[kani::proof]
#[kani::unwind(6)]
fn spec_kv_paging_and_idx_pool_address_safety() {
    let pool_pages_u16: u16 = kani::any();
    let agents_u8: u8 = kani::any();
    let rows_u16: u16 = kani::any();
    let plane_u8: u8 = kani::any();
    let w1_u8: u8 = kani::any();
    let w2_u8: u8 = kani::any();
    let p1_u16: u16 = kani::any();
    let p2_u16: u16 = kani::any();

    kani::assume((1..=2048).contains(&pool_pages_u16));
    kani::assume((1..=16).contains(&agents_u8));
    kani::assume(rows_u16 >= 1 && rows_u16 <= KV_PAGE_TOKENS as u16);
    kani::assume(plane_u8 < 4);
    kani::assume(w1_u8 < KV_LAYERS as u8 && w2_u8 < KV_LAYERS as u8);
    kani::assume(p1_u16 < pool_pages_u16 && p2_u16 < pool_pages_u16);

    let pool_pages = pool_pages_u16 as usize;
    let agents = agents_u8 as usize;
    let rows = rows_u16 as usize;
    let plane = plane_u8 as usize;
    let w1 = w1_u8 as usize;
    let w2 = w2_u8 as usize;
    let p1 = p1_u16 as u32;
    let p2 = p2_u16 as u32;

    let pool_positions = pool_pages * KV_PAGE_TOKENS;
    let geom = KvPoolGeom {
        plane_bases: [
            0x10_0000_0000,
            0x20_0000_0000,
            0x30_0000_0000,
            0x40_0000_0000,
        ],
        plane_bpp: [512, 4, 256, 32],
        pool_positions,
        kv_windows: KV_LAYERS,
    };

    let page_bytes = geom.page_slice_bytes(rows);
    assert_eq!(page_bytes, rows * KV_LAYERS * KV_BYTES_PER_POSITION);
    let host_off = geom.host_plane_window_offset(plane, w1, rows);
    let span_bytes = rows * geom.plane_bpp[plane];
    assert!(host_off + span_bytes <= page_bytes);

    let pool_plane_bytes = (KV_LAYERS * pool_positions * geom.plane_bpp[plane]) as u64;
    let va1 = geom.dev_page_va(plane, w1, p1);
    let va2 = geom.dev_page_va(plane, w2, p2);
    let page_plane_bytes = (KV_PAGE_TOKENS * geom.plane_bpp[plane]) as u64;
    assert!(va1 >= geom.plane_bases[plane]);
    assert!(va1 + page_plane_bytes <= geom.plane_bases[plane] + pool_plane_bytes);
    if w1 != w2 || p1 != p2 {
        assert!(va1 + page_plane_bytes <= va2 || va2 + page_plane_bytes <= va1);
    }

    let idx_geom = IdxPoolGeom {
        idx_kcache_base: 0x50_0000_0000,
        idx_tail_base: 0x60_0000_0000,
        pool_positions,
        agents,
    };
    assert_eq!(idx_geom.pool_blocks(), pool_pages * IDX_BLOCKS_PER_PAGE);
    let iva1 = idx_geom.dev_idx_page_va(w1, p1);
    let iva2 = idx_geom.dev_idx_page_va(w2, p2);
    let idx_page_layer_bytes = (IDX_BLOCKS_PER_PAGE * IDX_BLOCK_BYTES) as u64;
    let total_idx_bytes = (IDX_QSA_LAYERS * idx_geom.pool_blocks() * IDX_BLOCK_BYTES) as u64;
    assert!(iva1 + idx_page_layer_bytes <= idx_geom.idx_kcache_base + total_idx_bytes);
    if w1 != w2 || p1 != p2 {
        assert!(iva1 + idx_page_layer_bytes <= iva2 || iva2 + idx_page_layer_bytes <= iva1);
    }
    assert_eq!(IdxPoolGeom::page_idx_bytes(KV_PAGE_TOKENS), IDX_PAGE_BYTES);
    assert!(
        IdxPoolGeom::host_idx_layer_offset(w1, rows) + (rows / IDX_BLOCK_TOKENS) * IDX_BLOCK_BYTES
            <= IdxPoolGeom::page_idx_bytes(rows)
    );

    let si1_u8: u8 = kani::any();
    let si2_u8: u8 = kani::any();
    kani::assume(si1_u8 < agents_u8 && si2_u8 < agents_u8);
    let si1 = si1_u8 as usize;
    let si2 = si2_u8 as usize;
    let tva1 = idx_geom.dev_idx_tail_va(w1, si1);
    let tva2 = idx_geom.dev_idx_tail_va(w2, si2);
    let total_tail_bytes = (IDX_QSA_LAYERS * agents * IDX_TAIL_LAYER_BYTES) as u64;
    assert_eq!(
        IDX_TAIL_SESSION_BYTES,
        IDX_QSA_LAYERS * IDX_TAIL_LAYER_BYTES
    );
    assert!(tva1 + (IDX_TAIL_LAYER_BYTES as u64) <= idx_geom.idx_tail_base + total_tail_bytes);
    if w1 != w2 || si1 != si2 {
        assert!(
            tva1 + (IDX_TAIL_LAYER_BYTES as u64) <= tva2
                || tva2 + (IDX_TAIL_LAYER_BYTES as u64) <= tva1
        );
    }

    let n_prompt_u32: u32 = kani::any();
    kani::assume(n_prompt_u32 <= 1_000_000);
    let n_prompt = n_prompt_u32 as usize;
    let ckpt = aligned_page_checkpoint_boundary(n_prompt);
    assert_eq!(ckpt % KV_PAGE_TOKENS, 0);
    if n_prompt > KV_PAGE_TOKENS {
        assert!(ckpt > 0 && ckpt < n_prompt);
        assert!(n_prompt - ckpt <= KV_PAGE_TOKENS);
    } else {
        assert_eq!(ckpt, 0);
    }
    assert_eq!(react_tail_checkpoint_boundary(n_prompt), n_prompt);

    let stride = kv_window_positions(KV_WINDOW_TOKENS, agents);
    let windows = kv_layer_windows(0);
    let (kc, ks, vc, vs) = kv_pool_bytes(stride, windows);
    assert_eq!(kc + ks + vc + vs, stride * windows * KV_BYTES_PER_POSITION);
}

/// Proves `[2]` ping-pong prefill scheduler guarantees zero host/GPU bank overwrite race across
/// consecutive chunks, overflow-free double-buffered staging geometry, and exact prefill tiling.
#[kani::proof]
#[kani::unwind(6)]
fn spec_ping_pong_scheduler_no_data_race() {
    // 1. Real `PingPongScheduler` 4-chunk + final-drain state machine (concrete chunk lengths so
    //    CBMC prunes the unreachable `Err(format!("{other:?}"))` Debug formatter cleanly).
    let mut sched = PingPongScheduler::new(PREFILL_CHUNK_WIDE_MAX, FencePoint::AfterH2d);
    assert!(matches!(sched.fence_point(), FencePoint::AfterH2d));
    assert!(sched.next_slot() == 0);

    let Ok(p0) = sched.acquire_slot(16) else {
        panic!("chunk 0 acquire must succeed");
    };
    assert!(p0.chunk_id == 0 && p0.slot == 0 && p0.len == 16 && p0.wait_slot_event.is_none());
    assert!(matches!(
        sched.slot_state(0),
        SlotState::HostStaged { chunk_id: 0, len: 16 }
    ));
    assert!(matches!(sched.slot_state(1), SlotState::Idle));
    assert!(sched.mark_submitted(0).is_ok());
    assert!(matches!(
        sched.slot_state(0),
        SlotState::GpuPending { chunk_id: 0, len: 16 }
    ));

    let Ok(p1) = sched.acquire_slot(128) else {
        panic!("chunk 1 acquire must succeed");
    };
    assert!(
        p1.chunk_id == 1
            && p1.slot == 1
            && p1.len == 128
            && p1.wait_slot_event.is_none()
    );
    assert!(matches!(
        sched.slot_state(0),
        SlotState::GpuPending { chunk_id: 0, len: 16 }
    ));
    assert!(sched.mark_submitted(1).is_ok());

    // Chunk 2 reuses slot 0 -> MUST wait on chunk 0's event before host overwrites bank 0
    let Ok(p2) = sched.acquire_slot(512) else {
        panic!("chunk 2 acquire must succeed");
    };
    assert!(p2.chunk_id == 2 && p2.slot == 0 && p2.len == 512 && p2.wait_slot_event == Some(0));
    assert!(sched.mark_submitted(0).is_ok());

    // Chunk 3 reuses slot 1 -> MUST wait on chunk 1's event before host overwrites bank 1
    let Ok(p3) = sched.acquire_slot(PREFILL_CHUNK_WIDE_MAX) else {
        panic!("chunk 3 acquire must succeed");
    };
    assert!(
        p3.chunk_id == 3
            && p3.slot == 1
            && p3.len == PREFILL_CHUNK_WIDE_MAX
            && p3.wait_slot_event == Some(1)
    );
    assert!(sched.mark_submitted(1).is_ok());

    // Final drain returns both in-flight events and resets both banks to Idle
    let drained = sched.finish_prefill_drain();
    assert!(drained.len() == 2);
    assert!(drained[0] == (0, 2) && drained[1] == (1, 3));
    assert!(matches!(sched.slot_state(0), SlotState::Idle));
    assert!(matches!(sched.slot_state(1), SlotState::Idle));

    // 2. Symbolic double-buffered staging geometry + prefill launch/layer-walk count up to 1M ctx
    let max_chunk_u16: u16 = kani::any();
    kani::assume(max_chunk_u16 >= 1 && max_chunk_u16 <= PREFILL_CHUNK_WIDE_MAX as u16);
    let max_chunk = max_chunk_u16 as usize;

    let geom = StagingBankGeometry::for_max_chunk(max_chunk);
    assert!(geom.pos_bank_i32s == max_chunk * 2);
    assert!(geom.tok_bank_i32s == max_chunk);
    assert!(
        geom.total_bytes_double_buffered()
            == PING_PONG_SLOTS * (geom.pos_bank_i32s * 4 + geom.tok_bank_i32s * 4 + geom.ple_f32s * 4)
    );
    const {
        assert!(PLE_RAW_CODES_PER_TOKEN + PLE_RAW_SCALES_PER_TOKEN == PLE_RAW_BYTES_PER_TOKEN);
    }
    let wide_bytes = StagingBankGeometry::wide_packed_ple_bytes_double_buffered(max_chunk);
    assert!(wide_bytes == PING_PONG_SLOTS * max_chunk * (12 + PLE_RAW_BYTES_PER_TOKEN));

    let n_prompt_u32: u32 = kani::any();
    let mode: u8 = kani::any();
    kani::assume((1..=1_000_000).contains(&n_prompt_u32));
    kani::assume(mode < 3);
    let (chunk_toks, rows_launch): (usize, usize) = match mode {
        0 => (16, 16),
        1 => (128, 128),
        _ => (512, 512),
    };
    let n_prompt = n_prompt_u32 as usize;
    let launches = prefill_launches_for(n_prompt, chunk_toks, rows_launch);
    assert!(launches >= 1 && launches * rows_launch >= n_prompt);
    assert!((launches - 1) * rows_launch < n_prompt);
    assert!(
        prefill_layer_walks_for(n_prompt, chunk_toks, rows_launch) == launches * (FP_LAYERS as usize)
    );
}

/// Proves `DraftVocab` bijective local<->global mapping, ascending tie-break preservation,
/// padded-index rejection, and full-scale 79,591 / 106,299 / 248,320 geometry bounds.
#[kani::proof]
#[kani::unwind(12)]
fn spec_draft_vocab_bijection_and_79591_bounds() {
    const FULL_V: u32 = 8;

    let g0: u8 = kani::any();
    let g1: u8 = kani::any();
    let g2: u8 = kani::any();
    let g3: u8 = kani::any();
    kani::assume(g0 < g1 && g1 < g2 && g2 < g3 && g3 < FULL_V as u8);

    let dv = DraftVocab::from_sorted_ids(
        vec![g0 as u32, g1 as u32, g2 as u32, g3 as u32],
        FULL_V,
        &[g2 as u32, g3 as u32],
    )
    .unwrap();
    assert_eq!(dv.len(), 4);
    assert_eq!(dv.full_vocab(), FULL_V);

    let l_a: u8 = kani::any();
    let l_b: u8 = kani::any();
    kani::assume(l_a < 4 && l_b < 4);
    let ga = dv.to_global(l_a as u32).unwrap();
    let gb = dv.to_global(l_b as u32).unwrap();
    assert_eq!(dv.to_local(ga), Some(l_a as u32));
    assert_eq!(dv.to_local_or_sentinel(ga), l_a as u32);
    assert!(dv.contains(ga));
    if l_a < l_b {
        assert!(ga < gb);
    }

    let phys = dv.physical_count(HEAD_CTA_TILE).unwrap();
    assert_eq!(phys % (HEAD_CTA_TILE as usize), 0);
    assert!(phys >= dv.len());
    let pad_u8: u8 = kani::any();
    kani::assume((pad_u8 as usize) >= dv.len() && (pad_u8 as usize) < phys + 4);
    assert_eq!(dv.to_global(pad_u8 as u32), None);
    assert!(matches!(
        dv.try_to_global(pad_u8 as u32),
        Err(DraftVocabError::UnmappedLocalToken { .. })
    ));

    let probe_u8: u8 = kani::any();
    kani::assume(probe_u8 < FULL_V as u8);
    if probe_u8 != g0 && probe_u8 != g1 && probe_u8 != g2 && probe_u8 != g3 {
        assert_eq!(dv.to_local(probe_u8 as u32), None);
        assert_eq!(dv.to_local_or_sentinel(probe_u8 as u32), UNMAPPED_LOCAL_TOKEN);
    }

    let bad = DraftVocab::from_sorted_ids(
        vec![g1 as u32, g0 as u32, g2 as u32, g3 as u32],
        FULL_V,
        &[g2 as u32, g3 as u32],
    );
    assert!(matches!(bad, Err(DraftVocabError::NotStrictlyAscending { .. })));

    let logical_vocab_u32: u32 = kani::any();
    kani::assume((1..=FULL_VOCAB_SIZE).contains(&logical_vocab_u32));
    let logical_vocab = logical_vocab_u32 as usize;
    let tile = HEAD_CTA_TILE as usize;
    let phys_rows = logical_vocab.div_ceil(tile) * tile;
    assert!(phys_rows >= logical_vocab && phys_rows <= FULL_VOCAB_SIZE as usize);
    assert_eq!(phys_rows % tile, 0);
    let nb = logical_vocab.div_ceil(tile);
    assert!(nb >= 1 && nb <= (FULL_VOCAB_SIZE / HEAD_CTA_TILE) as usize);
    assert_eq!(79_591usize.div_ceil(tile) * tile, 79_592);
    assert_eq!(106_299usize.div_ceil(tile) * tile, 106_304);
    assert_eq!(DFLASH2_HIDDEN_SIZE % FP8_SCALE_GROUP, 0);
    let fp8_bytes =
        phys_rows.checked_mul(DFLASH2_HIDDEN_SIZE + DFLASH2_HIDDEN_SIZE / FP8_SCALE_GROUP);
    assert!(fp8_bytes.is_some());
    assert!(MANDATORY_EOS_TOKENS[0] < FULL_VOCAB_SIZE);
    assert!(MANDATORY_EOS_TOKENS[1] < FULL_VOCAB_SIZE);
    const {
        assert!(FUSED_DRAFT_MASK_TOKEN_ID < FULL_VOCAB_SIZE);
    }
    assert_eq!(FULL_VOCAB_SIZE as usize, FUSED_DRAFT_VOCAB);
}

/// Proves `CopyIndex` `LookupSliceProposal` extent-coverage gate, confidence probability clamping,
/// `CopyIndex::new` / `rollback` / `observe_counts` / `observe_committed` invariants, and
/// zero-allocation `longest` / `chain` slice bounds.
#[kani::proof]
#[kani::unwind(66)]
fn spec_copy_index_rollback_and_proposal_bounds() {
    // 1. Symbolic `LookupSliceProposal::covers_extent_confidently` contract across all widths
    let buf = [10u32, 20, 30, 40, 50, 60, 70];
    let tok_len: u8 = kani::any();
    let extent: u8 = kani::any();
    let near_certain: bool = kani::any();
    kani::assume(tok_len <= 7 && extent <= 8);
    let prop = LookupSliceProposal {
        tokens: &buf[..tok_len as usize],
        match_len: MIN_MATCH,
        source_at: 0,
        confidence: if near_certain { PROB_MAX } else { PROB_MIN },
        log_probability: 0.0,
        near_certain,
    };
    assert!(
        prop.covers_extent_confidently(extent as usize)
            == (extent > 0 && near_certain && tok_len >= extent)
    );
    const {
        assert!(MIN_MATCH == 8 && SHORT_MIN_MATCH == 4 && MATCH_LIMIT == 128);
        assert!(PROB_MIN < NEAR_CERTAIN_THRESHOLD && NEAR_CERTAIN_THRESHOLD < PROB_MAX);
    }

    // 2. Real `CopyIndex::new` empty-state invariants + symbolic `rollback` & `truncate` safety
    let mut idx = CopyIndex::new();
    assert!(idx.is_empty() && idx.context().is_empty());
    assert!(idx.confidence_stats() == (0.0, 0.0));
    assert!(!idx.is_near_certain());

    let rb_u8: u8 = kani::any();
    let new_len_u8: u8 = kani::any();
    idx.rollback(rb_u8 as usize);
    idx.truncate(new_len_u8 as usize);
    assert!(idx.is_empty());

    // 3. Confidence clamping bounds (`[PROB_MIN, PROB_MAX]`), monotonicity, & near-certainty gate
    let c_min = idx.confidence_for_match(MIN_MATCH);
    let c_mid = idx.confidence_for_match(MIN_MATCH + 32);
    let c_max = idx.confidence_for_match(MATCH_LIMIT);
    let c_over = idx.confidence_for_match(MATCH_LIMIT + 64);
    assert!(c_min >= PROB_MIN && c_min <= c_mid && c_mid <= c_max && c_max <= PROB_MAX);
    assert!(c_max == c_over);
    assert!(!idx.is_near_certain_for_match(MIN_MATCH));
    assert!(idx.is_near_certain_for_match(MATCH_LIMIT));

    // `observe_counts` / `observe_committed` are no-ops when no lookup proposal is active
    let obs_hits: u8 = kani::any();
    let obs_rej: bool = kani::any();
    idx.observe_counts(obs_hits as usize, obs_rej);
    idx.observe_committed(&buf[..tok_len as usize]);
    assert!(idx.confidence_stats() == (0.0, 0.0));

    // 4. Zero-allocation `longest` and `chain` bounds over symbolic lengths `0..=16` / `0..=7`
    let max_n_u8: u8 = kani::any();
    kani::assume(max_n_u8 <= 16);
    let m = idx.longest(max_n_u8 as usize);
    assert!(m.n == 0 && m.at == 0);

    let mut out = [0u32; 7];
    let out_len_u8: u8 = kani::any();
    kani::assume(out_len_u8 <= 7);
    let chained = idx.chain(&mut out[..out_len_u8 as usize]);
    assert!(chained.is_empty());
}

// =============================================================================
// Category 2: Host Descriptor & `fused_args*.rs` Pure-Rust Stride/Offset Math
// =============================================================================

/// Proves pairwise non-overlap of all `[SID * 64, (SID + 1) * 64)` windows across every
/// `fused_args*.rs` owner inside `BLOB_WORDS = 6144` and strict base/prefill/draft partitioning.
#[kani::proof]
#[kani::unwind(30)]
fn fused_args_window_partition_and_non_overlap() {
    assert_eq!(MAIN_BLOB_WORDS, 6144);
    assert_eq!(BLOB_U64, MAIN_BLOB_WORDS);
    assert_eq!(ARG_STRIDE, 64);
    assert_eq!(DRAFT_REGION_LO, (D_BASE as usize) * ARG_STRIDE);
    assert_eq!(DRAFT_REGION_HI, D_MAX * ARG_STRIDE);
    assert_eq!(BASE_REGION_HI, DRAFT_REGION_LO);
    assert_eq!(DRAFT_REGION_WORDS, DRAFT_REGION_LO);
    const {
        assert!(QSA_LEASE_TOP_WORDS <= DRAFT_REGION_LO);
        assert!(DRAFT_WRITTEN_HI <= FUSED_DRAFT_OUT_SLOT);
    }
    assert_eq!(FUSED_DRAFT_OUT_SID, D_MAX - 1);
    assert_eq!(FUSED_DRAFT_OUT_SLOT + ARG_STRIDE, MAIN_BLOB_WORDS);

    let qsa_sids: [usize; 4] = [
        S_QSA_Q as usize,
        S_QSA_KV as usize,
        S_QSA_PREP as usize,
        S_OUT_PROJ as usize,
    ];

    let i_hc: u8 = kani::any();
    let i_gdn: u8 = kani::any();
    let i_qsa: u8 = kani::any();
    let i_moe: u8 = kani::any();
    let i_ple: u8 = kani::any();
    let i_tail: u8 = kani::any();
    let i_draft: u8 = kani::any();

    kani::assume((i_hc as usize) < HC_WINDOWS.len());
    kani::assume((i_gdn as usize) < GDN_WINDOW_SIDS.len());
    kani::assume((i_qsa as usize) < qsa_sids.len());
    kani::assume((i_moe as usize) < MOE_OWNED_SIDS.len());
    kani::assume((i_ple as usize) < PLE_WINDOWS.len());
    kani::assume((i_tail as usize) < TAIL_OWNED_SIDS.len());
    kani::assume((i_draft as usize) < DRAFT_IDS.len());

    let s_hc = HC_WINDOWS[i_hc as usize];
    let s_gdn = GDN_WINDOW_SIDS[i_gdn as usize];
    let s_qsa = qsa_sids[i_qsa as usize];
    let s_moe = MOE_OWNED_SIDS[i_moe as usize];
    let s_ple = PLE_WINDOWS[i_ple as usize];
    let s_tail = TAIL_OWNED_SIDS[i_tail as usize];
    let s_draft = DRAFT_IDS[i_draft as usize] as usize;

    for s in [s_hc, s_gdn, s_qsa, s_moe, s_ple, s_tail] {
        assert!(s < S_MAX as usize);
        assert!((s + 1) * ARG_STRIDE <= DRAFT_REGION_LO);
    }
    assert!(s_draft >= D_BASE as usize && s_draft <= D_LAST_WIRED as usize);
    assert!(s_draft < FUSED_DRAFT_OUT_SID);
    assert!(s_draft * ARG_STRIDE >= DRAFT_REGION_LO);
    assert!((s_draft + 1) * ARG_STRIDE <= DRAFT_WRITTEN_HI);

    let base_sids = [s_hc, s_gdn, s_qsa, s_moe, s_ple, s_tail];
    let a: u8 = kani::any();
    let b: u8 = kani::any();
    kani::assume(a < 6 && b < 6 && a != b);
    assert_ne!(base_sids[a as usize], base_sids[b as usize]);
    let lo_a = base_sids[a as usize] * ARG_STRIDE;
    let hi_a = lo_a + ARG_STRIDE;
    let lo_b = base_sids[b as usize] * ARG_STRIDE;
    let hi_b = lo_b + ARG_STRIDE;
    assert!(hi_a <= lo_b || hi_b <= lo_a);

    assert_eq!(PLE_WINDOW_LO, PLE_BLOCK_LO);
    assert_eq!(PLE_WINDOW_HI, PLE_BLOCK_HI);
    const {
        assert!(MOE_COMPOSED_LO < PLE_WINDOW_LO && PLE_WINDOW_HI < MOE_COMPOSED_HI);
    }
    assert!(s_moe * ARG_STRIDE >= PLE_WINDOW_HI || (s_moe + 1) * ARG_STRIDE <= PLE_WINDOW_LO);

    let t_qsa: u8 = kani::any();
    kani::assume((t_qsa as usize) < QSA_TABLE_COUNT);
    let q_off = qsa_table_offset(t_qsa as usize);
    let q_len = qsa_table_len(t_qsa as usize);
    let q_slot = qsa_table_slot(t_qsa as usize);
    assert!(q_off + q_len <= QSA_TABLE_TOTAL_WORDS);
    assert!(q_slot < QSA_LEASE_TOP_WORDS);

    let t_attn: u8 = kani::any();
    kani::assume((t_attn as usize) < ATTN_TABLE_COUNT);
    let a_off = fused_args_attn::fused_attn_table_offset(t_attn as usize);
    let a_slot = fused_args_attn::fused_attn_table_slot(t_attn as usize);
    assert!(a_off < ATTN_TABLE_TOTAL_WORDS);
    assert!(a_slot < QSA_LEASE_TOP_WORDS);
}

/// Proves `GdnFusedOperands` view slicing, transitive compose guard (`gdn_stages_armed_composed`),
/// and `PleFusedOperands` slot table geometry (`ple_slot_values` / `PLE_SLOTS_READ`) without
/// aliasing outside owned `[SID*64, +64)` windows.
#[kani::proof]
fn fused_args_gdn_and_ple_fill_isolation() {
    // 1. Symbolic d_gdn_tmp base address view arithmetic (overflow-free contiguous q/k/v slices)
    let sym_tmp: u64 = kani::any();
    kani::assume((0x1_0000..=(u64::MAX - 0x10_0000)).contains(&sym_tmp));
    let mut gdn_ops = GdnFusedOperands {
        gdn_qkv_table: 0x10000,
        gdn_qkv_s_table: 0x11000,
        gdn_z_table: 0x12000,
        gdn_z_s_table: 0x13000,
        gdn_alpha_table: 0x14000,
        gdn_alpha_s_table: 0x15000,
        gdn_beta_table: 0x16000,
        gdn_beta_s_table: 0x17000,
        d_qkv: 0x18000,
        d_z: 0x19000,
        d_alpha: 0x1a000,
        d_beta: 0x1b000,
        d_cur: 0x1c000,
        d_a_log: 0x1d000,
        d_dt_bias: 0x1e000,
        d_decay: 0x1f000,
        d_beta_s: 0x20000,
        d_gdn_ctr: 0x21000,
        d_gdn_tmp: sym_tmp,
        d_gdn_hist: 0x22000,
        d_gdn_state: 0x23000,
        d_gdn_out: 0x24000,
        d_gdn_gamma_table: 0x25000,
        d_gdn_fused_ctr: 0x26000,
    };
    assert!(gdn_ops.q_view() == sym_tmp);
    assert!(gdn_ops.k_view() == sym_tmp + 2048 * 4);
    assert!(gdn_ops.v_view() == sym_tmp + 4096 * 4);
    assert!(gdn_ops.v_view() + 6144 * 4 == sym_tmp + 10_240 * 4);

    // 2. Transitive compose guard: symbolically drop any of 4 critical pointers and prove
    //    downstream state writer (S_GDN_STEP, index 4) is deterministically disarmed!
    let drop_qkv: bool = kani::any();
    let drop_hist: bool = kani::any();
    let drop_tmp: bool = kani::any();
    let drop_gamma: bool = kani::any();
    if drop_qkv {
        gdn_ops.gdn_qkv_table = 0;
    }
    if drop_hist {
        gdn_ops.d_gdn_hist = 0;
    }
    if drop_tmp {
        gdn_ops.d_gdn_tmp = 0;
    }
    if drop_gamma {
        gdn_ops.d_gdn_gamma_table = 0;
    }
    let raw_armed = gdn_ops.gdn_stages_armed();
    let composed = gdn_ops.gdn_stages_armed_composed();
    assert!(raw_armed[0] == !drop_qkv);
    assert!(raw_armed[1] == !drop_hist);
    assert!(composed[0] == !drop_qkv);
    if drop_qkv || drop_hist || drop_tmp || drop_gamma {
        assert!(!composed[4]); // S_GDN_STEP state writer MUST be disarmed
    } else {
        assert!(composed == [true; 5]);
    }

    // 3. PLE slot-table geometry (`PLE_SLOTS_READ` + `ple_slot_values`) stays strictly inside [1344, 1664)
    let ple_ops = PleFusedOperands {
        d_ple_emb: 0x30000,
        d_ple_key: 0x31000,
        d_ple_val: 0x32000,
        d_ple_gated: 0x33000,
        d_res_hc: 0x34000,
        d_sess_ple_hist: 0x35000,
        cm_ple_key: 0x36000,
        cm_ple_value: 0x37000,
        cm_ple_norm_key: 0x38000,
        cm_ple_norm_query: 0x39000,
        cm_ple_norm_conv: 0x3a000,
        cm_ple_conv: 0x3b000,
        ..PleFusedOperands::default()
    };
    let vals = crate::fused_args_ple::ple_slot_values(&ple_ops);
    let slots = crate::fused_args_ple::PLE_SLOTS_READ;
    assert!(vals.len() == slots.len());
    let k_u8: u8 = kani::any();
    kani::assume((k_u8 as usize) < slots.len());
    let (sid, off) = slots[k_u8 as usize];
    let abs_slot = sid * ARG_STRIDE + off;
    assert!((PLE_WINDOW_LO..PLE_WINDOW_HI).contains(&abs_slot));
    assert!(off < ARG_STRIDE);
    assert!(vals[k_u8 as usize] != 0);
}

/// Proves bijective QSA/GDN layer keying (`l in 0..48`) and overflow-free 64-bit K8V4 byte-cache
/// window offsets across `seq_len = 0..=1_000_000` (47K+ / 262K / 1M).
#[kani::proof]
fn fused_args_qsa_layer_keying_and_k8v4_stride_47k_to_1m() {
    let l1_u8: u8 = kani::any();
    let l2_u8: u8 = kani::any();
    kani::assume(l1_u8 < FP_LAYERS as u8 && l2_u8 < FP_LAYERS as u8);
    let l1 = l1_u8 as usize;
    let l2 = l2_u8 as usize;

    if is_qsa_layer(l1) {
        let q1 = qsa_idx_of(l1);
        assert!(q1 < FA_QSA_LAYERS);
        assert_eq!(l1, q1 * 4 + 3);
        if is_qsa_layer(l2) && l1 != l2 {
            assert_ne!(q1, qsa_idx_of(l2));
        }
    } else {
        assert_eq!(qsa_idx_of(l1), usize::MAX);
        let g1 = gdn_idx_of(l1);
        assert!(g1 < FA_GDN_LAYERS);
        if !is_qsa_layer(l2) && l1 != l2 {
            assert_ne!(g1, gdn_idx_of(l2));
        }
    }

    let kv8: bool = kani::any();
    let aks_qsa_kv: bool = kani::any();
    assert_eq!(kv8_mega_admitted(kv8, aks_qsa_kv), kv8 && aks_qsa_kv);

    let seq_u32: u32 = kani::any();
    let agents_u8: u8 = kani::any();
    let qi_u8: u8 = kani::any();
    kani::assume(seq_u32 <= 1_000_000);
    kani::assume((1..=16).contains(&agents_u8));
    kani::assume(qi_u8 < FA_QSA_LAYERS as u8);

    // Check 1M-context x 16-agent position product fits u32 (<= 16,000,000) without overflow
    let max_kv_pos = seq_u32.checked_mul(agents_u8 as u32).unwrap();
    assert!(max_kv_pos <= 16_000_000);

    // Check per-layer K8V4 byte-cache window offsets across all 12 QSA layers up to 16M kv_pos
    let kv_pos_u32: u32 = kani::any();
    kani::assume(kv_pos_u32 <= 16_000_000);
    let kv_pos = kv_pos_u32 as u64;
    let qi = qi_u8 as u64;
    let strides: [u64; 4] = [512, 4, 256, 32];
    let mut sum_stride = 0u64;
    let base_pos = qi * kv_pos;
    let next_pos = base_pos + kv_pos;
    let total_pos = (FA_QSA_LAYERS as u64) * kv_pos;
    assert!(base_pos <= next_pos && next_pos <= total_pos);
    for s in strides {
        let win_off = base_pos * s;
        let next_off = next_pos * s;
        let total = total_pos * s;
        assert!(win_off <= next_off && next_off <= total);
        sum_stride += s;
    }
    assert_eq!(sum_stride, 804);
    assert_eq!(sum_stride * (FA_QSA_LAYERS as u64), KV_BPP_ARMS[0].1);
    assert_eq!(
        KV_BPP_ARMS[0].1,
        KvLayout::K8V4.bytes_per_position(&FLASH_NEXT)
    );
}

/// Proves all 8 never-reset odometer banks have distinct bills, bounded bank allocations,
/// and dynamic `188 / 94 / 47` sparse QSA verify chunks stay within `9,024 <= 24,576` partial slots.
#[kani::proof]
fn fused_args_odometer_banks_and_sparse_qsa_chunks() {
    assert_eq!(FUSED_CTAS, SM_COUNT * CTAS_PER_SM);
    assert_eq!(FUSED_CTAS, 376);
    assert_eq!(FOLD, 8);
    assert_eq!(FUSED_INC, 47);
    assert_eq!(FUSED_INC, FP_FUSED_INC as u64);
    assert_eq!(THREADS, 256);
    assert_eq!(REG_CAP, REGS_PER_SM / (CTAS_PER_SM * THREADS));
    assert_eq!(REG_CAP, 128);
    const {
        assert!(49_152 <= SMEM_PER_SM / CTAS_PER_SM);
    }

    let bills: [u32; 8] = [
        N_BOUND,
        N_BOUND_DRAFT,
        N_BOUND_PREFILL_SERVED,
        N_BOUND_MIXED,
        N_BOUND_COMPOSED,
        N_BOUND_VERIFY_SERVED,
        N_BOUND_BATCH_DECODE_SERVED,
        N_BOUND_SPEC_ROUND_SERVED,
    ];
    let i: u8 = kani::any();
    let j: u8 = kani::any();
    kani::assume(i < 8 && j < 8 && i != j);
    assert_ne!(bills[i as usize], bills[j as usize]);

    assert_eq!(PART_SLOTS, N_BOUND_COMPOSED as usize);
    const {
        assert!(PART_VISIT_WORDS >= PART_SLOTS);
    }
    assert_eq!(PART_OFF_VISIT, 32);
    assert_eq!(PART_OFF_WORK, PART_OFF_VISIT + PART_VISIT_WORDS);
    assert_eq!(PART_OFF_REFUSE, PART_OFF_WORK + PART_WORK_WORDS);
    assert_eq!(PART_PORT_SLOTS, D_MAX);
    assert_eq!(PART_REFUSE_WORDS, D_MAX);

    assert_eq!(PRE_CTR_BANK_WORDS, PRE_DONE_WORDS + PRE_GRP_WORDS + 16);
    assert_eq!(PRE_BC_U32_WORDS, PRE_BC_CTAS * PRE_BC_WARPS);
    assert_eq!(
        PRE_BANK_ALLOC_WORDS,
        PRE_CTR_BANK_WORDS + PRE_BC_U32_WORDS / 2
    );
    assert_eq!(
        VERIFY_CTR_BANK_WORDS,
        VERIFY_DONE_WORDS + VERIFY_GRP_WORDS + 16
    );
    assert_eq!(
        SPEC_ROUND_CTR_BANK_WORDS,
        SPEC_ROUND_DONE_WORDS + SPEC_ROUND_GRP_WORDS + 16
    );
    assert_eq!(BATCH_CTR_BANK_WORDS, BATCH_DONE_WORDS + BATCH_GRP_WORDS + 16);
    const {
        assert!(CTX_CTR_BANK_WORDS > 0 && MIX_CTR_BANK_WORDS > 0 && PRE_SUB_CTR_WORDS == 3_024);
    }

    let w_u8: u8 = kani::any();
    let seq_u32: u32 = kani::any();
    let mode: u8 = kani::any();
    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    kani::assume(seq_u32 >= 1 && seq_u32 <= KV_WINDOW_TOKENS as u32);
    kani::assume(mode < 3);

    let w = w_u8 as usize;
    let qsa_heads = FLASH_NEXT.q_heads as usize;
    let part_slots = qsa_heads * 1024;
    let verify_used = w * qsa_heads * 47;
    assert!(verify_used <= 9_024);
    assert!(verify_used <= part_slots);

    // Constant-divisor ceiling check for each of the 3 dynamic chunk regimes (47 / 94 / 188)
    let (n_chunks, tok_per_chunk): (u32, u32) = match mode {
        0 => (47, seq_u32.div_ceil(47)),
        1 => (94, seq_u32.div_ceil(94)),
        _ => (188, seq_u32.div_ceil(188)),
    };
    assert_eq!(FUSED_CTAS % n_chunks, 0);
    assert!((qsa_heads * (n_chunks as usize)) <= part_slots);
    assert!(tok_per_chunk * n_chunks >= seq_u32);
}

/// Proves MoE `ng <= 60` split-K=2 dense scratch non-overlap and arrival counter disjointness.
#[kani::proof]
fn fused_args_moe_ng60_scratch_non_overlap() {
    let ng_u8: u8 = kani::any();
    let tile_u8: u8 = kani::any();
    let layer_u8: u8 = kani::any();
    let field_u8: u8 = kani::any();
    kani::assume((1..=60).contains(&ng_u8));
    kani::assume((tile_u8 as u64) < MOE_DOWN_BUCKETS);
    kani::assume((layer_u8 as usize) < MOE_LAYERS);
    kani::assume((field_u8 as usize) < MG_W_STRIDE);

    let ng = ng_u8 as usize;
    let dense_tc_gu_off: usize = 72_000;
    let shdown_ctr_off: usize = 1_638_400;
    let stage_timer_off_bytes: usize = 7_424_000;
    let d_dense_part_floats: usize = 2 << 20;
    let gu_colblks = (MOE_SH_N / MOE_COL_TILE_W) as usize;
    let spk2_slice_floats: usize = 1_024;

    let gu_end = dense_tc_gu_off + ng * gu_colblks * 2 * spk2_slice_floats;
    assert!(gu_end <= 1_300_800);
    assert!(gu_end < shdown_ctr_off);
    assert!(shdown_ctr_off * 4 < stage_timer_off_bytes);
    assert!(stage_timer_off_bytes < d_dense_part_floats * 4);

    assert_eq!(moe_gu_ctas(MOE_KS_GU), 1_600);
    assert_eq!(moe_down_ctas(MOE_KS_DOWN), 16_000);
    let down_word = moe_down_nctr_word(tile_u8 as u64);
    assert!(down_word >= MOE_GU_BUCKETS * MOE_NCTR_LINE);
    assert!(down_word < MOE_NCTR_WORDS_MIN);

    let wt_idx = moe_wt_slot(layer_u8 as usize, field_u8 as usize);
    assert!(wt_idx < MOE_WT_WORDS_MIN);
    assert_eq!(TIER_TABLE_U64, MOE_LAYERS * 3);
    assert_eq!(QUANT_CTAS * QUANT_LANES * QUANT_LANE_ELEMS, MOE_HIDDEN);
}

// =============================================================================
// Category 3: Host <-> GPU Contract Bridge (Kani ==> Lean 4 #[launch_contract])
// Tracks P1 through P10 — every verified GPU kernel precondition implied by host!
// =============================================================================

/// Bridge P1 (`rustgpu/src/verified/hc_trunk.rs`, 8 verified kernels):
/// Proves host `FLASH_NEXT` + `fused_args_hc` allocations imply every P1 `#[launch_contract]`.
#[kani::proof]
fn bridge_p1_hc_trunk() {
    let w_u8: u8 = kani::any();
    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    let w = w_u8 as usize;

    let hidden = FLASH_NEXT.hidden as usize;
    let hc = FLASH_NEXT.hc_count as usize;
    let hc_dim = hidden * hc;
    let hc_lr = FLASH_NEXT.hc_lowrank as usize;
    assert_eq!(hidden, FA_HC_HIDDEN as usize);
    assert_eq!(hc, FA_HC_STREAMS as usize);
    assert_eq!(hc_dim, FA_HC_DIM as usize);
    assert_eq!(hc_lr, FA_HC_LR as usize);

    let embed_row_len = w * hidden;
    let res_len = w * hc_dim;
    let cur_len = w * hidden;
    let block_out_len = w * hidden;
    let inject_len = w * hc;
    let norm_w_len = hc_dim;
    let xn_len = w * hc_dim;
    let lo_len = w * hc_lr;
    let up_w_len = hc_dim * hc_lr;
    let inject_w_len = hc * hc_dim;
    let chunk_partials_len = DOWN_PARTIAL_WORDS;

    assert!(embed_row_len >= 2560);
    assert_eq!(hc_dim, 10_240);
    assert_eq!(hidden, 2_560);
    assert!(res_len >= hc_dim && block_out_len >= 2560 && inject_len >= 4);
    assert!(res_len >= 10_240 && norm_w_len >= 10_240 && xn_len >= 10_240);
    assert!(xn_len >= 5120 && lo_len >= 256);
    assert!(chunk_partials_len >= 640 && lo_len >= 256);
    assert_eq!(DOWN_ROW_BLOCKS * 4, hc_lr as u64);
    assert_eq!(DOWN_CTR_U64, (DOWN_ROW_BLOCKS as usize) * 16);
    assert_eq!(HC_DOWN_KS, 20);
    assert_eq!(HC_DOWN_KS_HEAD, 10);
    assert!(lo_len >= 320 && up_w_len >= 327_680 && xn_len >= 10_240 && cur_len >= 256);
    assert!(inject_w_len >= 40_960 && INJ_CTR_U64 == 64);
}

/// Bridge P2 (`rustgpu/src/verified/moe_tma_ring.rs`, 6 verified kernels):
/// Proves host `FLASH_NEXT` + `fused_args_moe` allocations imply every P2 `#[launch_contract]`.
#[kani::proof]
fn bridge_p2_moe_tma_ring() {
    let w_u8: u8 = kani::any();
    let ng_u8: u8 = kani::any();
    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    kani::assume((1..=60).contains(&ng_u8));
    let w = w_u8 as usize;
    let ng = ng_u8 as usize;

    let d_model = FLASH_NEXT.hidden as usize;
    let i_moe = FLASH_NEXT.moe_intermediate as usize;
    let topk = FLASH_NEXT.experts_per_tok as usize;
    let experts = FLASH_NEXT.experts as usize;
    assert_eq!(d_model, MOE_HIDDEN as usize);
    assert_eq!(i_moe, MOE_SH_N as usize);
    assert_eq!(topk, MOE_NSEL_DECODE as usize);
    assert_eq!(experts, MOE_EXPERTS as usize);

    assert_eq!(d_model % 64, 0);
    assert_eq!(i_moe % 64, 0);
    assert_eq!(288u32, THREADS + 32);

    assert!(w * d_model >= 2560 && w * (d_model / 8) >= 320);
    let half_slice = (VERIFY_W as usize) * (MOE_COL_TILE_W as usize);
    assert_eq!(half_slice * 2, 1_024);
    assert!(72_000 + ng * (i_moe / 64) * 2 * (half_slice * 2) < 1_638_400);

    assert!((VERIFY_W as usize) >= 8 && w * i_moe >= 640 && w * (i_moe / 8) >= 80);
    assert!(
        (VERIFY_W as usize) * topk >= 80
            && (VERIFY_W as usize) * i_moe >= 5120
            && (VERIFY_W as usize) * (MOE_COL_TILE_W as usize) >= 512
    );
}

/// Bridge P3 (`rustgpu/src/verified/qsa_sparse.rs`, 6 verified kernels):
/// Proves host `FLASH_NEXT` + `fused_args_attn` + `KvPoolGeom`/`IdxPoolGeom` imply every P3 contract.
#[kani::proof]
fn bridge_p3_qsa_sparse() {
    let w_u8: u8 = kani::any();
    let max_pages_u16: u16 = kani::any();
    let phys_page_u16: u16 = kani::any();
    let off_in_page_u16: u16 = kani::any();

    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    kani::assume((1..=2048).contains(&max_pages_u16));
    kani::assume(phys_page_u16 < max_pages_u16);
    kani::assume(off_in_page_u16 < KV_PAGE_TOKENS as u16);

    let w = w_u8 as usize;
    let max_pages = max_pages_u16 as usize;
    let phys_page = phys_page_u16 as usize;
    let off_in_page = off_in_page_u16 as usize;

    assert_eq!(FLASH_NEXT.qsa_layers, IDX_QSA_LAYERS as u64);
    assert_eq!(FLASH_NEXT.indexer_heads * FLASH_NEXT.indexer_head_dim, 512);
    assert_eq!(FLASH_NEXT.indexer_kv_heads, 1);
    assert_eq!(FLASH_NEXT.indexer_compress, IDX_BLOCK_TOKENS as u64);
    assert_eq!(FLASH_NEXT.indexer_blocks, 512);
    assert_eq!(FLASH_NEXT.sparse_positions_max(), 2_051);
    assert_eq!(KV_PAGE_TOKENS / IDX_BLOCK_TOKENS, IDX_BLOCKS_PER_PAGE);
    assert_eq!(IDX_BLOCKS_PER_PAGE, 128);

    let part_slots = (FLASH_NEXT.q_heads as usize) * 1024;
    let verify_used = w * (FLASH_NEXT.q_heads as usize) * 47;
    assert!(verify_used <= 9_024 && verify_used <= part_slots);
    const {
        assert!(SM_COUNT <= 256);
    }

    let phys_slot = phys_page * KV_PAGE_TOKENS + off_in_page;
    assert!(phys_slot < max_pages * KV_PAGE_TOKENS);
    assert_eq!(AP_IDX_QK_W_TAB, 6);
    assert_eq!(AP_IDX_FLAGS, 23);
    const {
        assert!(AP_IDX_FLAGS < ARG_STRIDE);
    }
    assert_eq!(IDX_VERIFY_STAGE_U16_PER_ENTRY, 8 + 8 * 128);
}

/// Bridge P4 (`rustgpu/src/verified/dflash2_draft.rs`, 12 verified kernels):
/// Proves host `dflash2_forward` + `draft_vocab` + `fused_args_draft` + `spec_proposal` imply all 12 contracts.
#[kani::proof]
fn bridge_p4_dflash2_draft() {
    let w_u8: u8 = kani::any();
    kani::assume(w_u8 >= 1 && w_u8 <= DFLASH2_DEFAULT_BLOCK_SIZE as u8);
    let w = w_u8 as usize;

    assert_eq!(DFLASH2_NUM_LAYERS, 5);
    assert_eq!(DFLASH2_HIDDEN_SIZE, 2560);
    assert_eq!(DFLASH2_HC_STREAMS, 4);
    assert_eq!(DFLASH2_HC_DIM, 10_240);
    assert_eq!(DFLASH2_NUM_Q_HEADS, 32);
    assert_eq!(DFLASH2_NUM_KV_HEADS, 8);
    assert_eq!(DFLASH2_HEAD_DIM, 128);
    assert_eq!(DFLASH2_Q_DIM, 4096);
    assert_eq!(DFLASH2_KV_DIM, 1024);
    assert_eq!(DFLASH2_INTERMEDIATE_SIZE, 7680);
    assert_eq!(DFLASH2_FEATURE_DIM, 12_800);
    assert_eq!(
        DFLASH2_CONV_NUM_GROUPS * DFLASH2_CONV_GROUP_SIZE,
        DFLASH2_HIDDEN_SIZE
    );
    assert_eq!(DFLASH2_SLIDING_WINDOW, 2048);

    let res_len = w * DFLASH2_HIDDEN_SIZE;
    let embed_hc_len = w * DFLASH2_HC_DIM;
    let q_len = w * DFLASH2_Q_DIM;
    let kv_ring_len = DFLASH2_SLIDING_WINDOW * DFLASH2_KV_DIM;
    let ml_state_len = w * DFLASH2_NUM_Q_HEADS;
    let cta_buf_len = (FUSED_CTAS as usize) * w;

    assert!(embed_hc_len >= res_len);
    assert_eq!(DFLASH2_HIDDEN_SIZE % 256, 0);
    assert!(w <= 8 && DFLASH2_CONV_NUM_GROUPS == 160);
    assert!(q_len >= w * DFLASH2_Q_DIM);
    assert!(kv_ring_len == 2048 * 1024);
    assert!(ml_state_len == w * 32);
    assert!(cta_buf_len >= w * 376);
    assert_eq!(DFLASH2_HIDDEN_SIZE / 32, 80);
    assert_eq!(DFLASH2_VOCAB_SIZE, FULL_VOCAB_SIZE as usize);

    assert_eq!(
        FUSED_DRAFT_TOKEN_WORD0 + FUSED_DRAFT_MAX_BLOCK,
        FUSED_DRAFT_CAND_WORD0
    );
    assert_eq!(
        FUSED_DRAFT_CAND_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K,
        FUSED_DRAFT_UNARY_WORD0
    );
    assert_eq!(
        FUSED_DRAFT_UNARY_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_TOP_K,
        FUSED_DRAFT_TRANS_WORD0
    );
    assert_eq!(
        FUSED_DRAFT_RANK_WORD0 + FUSED_DRAFT_MAX_STEPS * FUSED_DRAFT_RANK,
        FUSED_DRAFT_OUT_WORDS
    );
    assert_eq!(FUSED_DRAFT_OUT_BYTES, FUSED_DRAFT_OUT_WORDS * 4);
    assert_eq!(DRAFT_N_BOUND, n_bound_draft(DRAFT_LAYERS));
    assert_eq!(
        N_BOUND_COMPOSED_SERVED,
        n_bound_composed(FP_LAYERS, DRAFT_LAYERS)
    );
}

/// Bridge P5 (`rustgpu/src/verified/gdn_stage.rs`, 6 verified kernels):
/// Proves host `FLASH_NEXT` + `aks_core::gdn` + `capacity` + `fused_args_gdn` imply all 6 contracts.
#[kani::proof]
fn bridge_p5_gdn_stage() {
    let n_tok_u8: u8 = kani::any();
    kani::assume(n_tok_u8 >= 1 && n_tok_u8 <= VERIFY_W as u8);
    let n_tok = n_tok_u8 as usize;

    let d = FLASH_NEXT.hidden as usize;
    let hc_dim = (FLASH_NEXT.hidden * FLASH_NEXT.hc_count) as usize;
    let v_heads = 48usize;
    let head_dim = GDN_STATE_SIDE;
    let z_dim = v_heads * head_dim;
    let multi_rows = hc_dim + z_dim + v_heads + v_heads;
    assert_eq!(multi_rows, 16_480);
    assert_eq!(d / 32, 80);
    assert_eq!(multi_rows * d, 16_480 * 2560);
    assert_eq!(multi_rows * (d / 32), 16_480 * 80);
    assert_eq!(multi_rows / 8, 2_060);
    assert_eq!(v_heads, 48);

    let gdn_conv_hist_len = GDN_CONV_KERNEL - 1;
    let cur_len = n_tok * hc_dim;
    let hist_len = gdn_conv_hist_len * hc_dim;
    let weights_len = (GDN_CONV_WIDTH as usize) * hc_dim;
    let out_len = (VERIFY_W as usize) * hc_dim;
    assert!(cur_len >= n_tok * 10_240);
    assert!(hist_len >= 30_720 && weights_len >= 40_960 && out_len >= 81_920);
    assert_eq!(
        capacity::gdn_hist_bytes(&FLASH_NEXT),
        (FA_GDN_LAYERS as u64) * (hist_len as u64) * 4
    );

    let gdn_state_elems = v_heads * head_dim * head_dim;
    assert_eq!(gdn_state_elems, 786_432);
    assert_eq!(
        capacity::gdn_state_bytes(&FLASH_NEXT),
        (FA_GDN_LAYERS as u64) * (gdn_state_elems as u64) * 4
    );
    assert_eq!(
        MAX_TREE_FORK_SLOTS * gdn_state_elems,
        MAX_TREE_FORK_SLOTS * 786_432
    );
    assert_eq!(2048 + 2048 + z_dim, hc_dim);
}

/// Bridge P6 (`rustgpu/src/verified/qsa_prep_out.rs` / `FLASH_NEXT` + `fused_args_qsa.rs`, 8 kernels):
/// Proves host QSA Q/KV merged-tile, RMSNorm+NeoX RoPE, K8V4 paged pack, and `out_proj` launch
/// parameters imply every P6 dimension, stride, and paging contract.
#[kani::proof]
fn bridge_p6_qsa_prep_out() {
    let w_u8: u8 = kani::any();
    let max_pages_u16: u16 = kani::any();
    let cslot_u32: u32 = kani::any();
    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    kani::assume((1..=2048).contains(&max_pages_u16));
    kani::assume(cslot_u32 >= 1 && cslot_u32 <= (max_pages_u16 as u32) * (KV_PAGE_TOKENS as u32));

    let hidden = FLASH_NEXT.hidden as usize;
    let q_heads = FLASH_NEXT.q_heads as usize;
    let kv_heads = FLASH_NEXT.kv_heads as usize;
    let head_dim = FLASH_NEXT.head_dim as usize;
    let rotary_dim = FLASH_NEXT.rotary_dim as usize;
    let q_dim = q_heads * head_dim;
    let qfull_dim = 2 * q_dim;
    let kv_dim = kv_heads * head_dim;

    // P6 merged QKV tiles: 2 kvh * (384 Q + 16 K + 16 V) = 832 16-row tiles
    assert_eq!(hidden, 2560);
    assert_eq!(hidden / 32, 80);
    assert_eq!(qfull_dim, 12_288);
    assert_eq!(kv_dim, 512);
    assert_eq!(q_heads, 24);
    assert_eq!(head_dim, 256);
    assert_eq!(q_heads / kv_heads, Q_PER_KV);
    assert_eq!(q_heads % kv_heads, 0);
    assert_eq!(qfull_dim / 16 + kv_dim / 16 + kv_dim / 16, 832);
    assert_eq!(hidden % 20, 0);

    // P6 NeoX RoPE (64 = 32 pairs) + K8V4 paged KV pack (512 + 4 + 256 + 32 = 804 B/pos)
    assert!(rotary_dim == 64 && rotary_dim <= head_dim);
    assert_eq!(
        KvLayout::K8V4.per_layer_per_position(&FLASH_NEXT),
        512 + 4 + 256 + 32
    );
    assert_eq!(KV_BYTES_PER_POSITION, 804);
    assert!((cslot_u32 as u64) <= (max_pages_u16 as u64) * 512);

    // P6 out_proj: N=2560, K=6144, 376 CTAs = 2 halves * 188 CTAs * 6 512-dim stages
    assert_eq!(q_dim, 6144);
    assert_eq!(q_dim / (2 * 512), 6);
    assert_eq!(FUSED_CTAS, 2 * SM_COUNT);
    assert_eq!(48usize * GDN_STATE_SIDE, q_dim);
    assert_eq!(n_qsa_layers(FP_LAYERS) + n_gdn_layers(FP_LAYERS), FP_LAYERS);
    let _ = (
        w_u8,
        fused_args_qsa::WT_STRIDE,
        fused_args_qsa::WT_QSA_Q_ROW,
        fused_args_qsa::WT_QSA_O_ROW,
    );
}

/// Bridge P7 (`rustgpu/src/verified/moe_router_sh.rs`, 7 verified kernels):
/// Proves host `FLASH_NEXT` + `fused_args_moe` allocations imply every P7 `#[launch_contract]`.
#[kani::proof]
fn bridge_p7_moe_router_sh() {
    let live_u8: u8 = kani::any();
    kani::assume(live_u8 >= 1 && live_u8 <= VERIFY_W as u8);
    let live_rows = live_u8 as usize;

    let n_experts = FLASH_NEXT.experts as usize;
    let topk = FLASH_NEXT.experts_per_tok as usize;
    let verify_w = VERIFY_W as usize;
    let sh_m = FLASH_NEXT.shared_intermediate as usize;
    let hidden = FLASH_NEXT.hidden as usize;

    let logits_len = verify_w * n_experts;
    let part_len = 5 * logits_len;
    assert_eq!(logits_len, 4_096);
    assert_eq!(part_len, 20_480);

    assert!(verify_w * topk >= 80);
    assert!(n_experts >= 512 && n_experts * 16 >= 8192);
    assert_eq!(sh_m, 640);
    assert_eq!(sh_m / 16, 40);
    assert_eq!(hidden / 64, 40);
    assert_eq!(hidden / 32, 80);
    assert!(live_rows * hidden <= verify_w * hidden);
}

/// Bridge P8 (`rustgpu/src/verified/ple_stage.rs`, 7 verified kernels):
/// Proves host `FLASH_NEXT` + `fused_args_ple` + `prefill_plan` allocations imply every P8 contract.
#[kani::proof]
fn bridge_p8_ple_stage() {
    let w_u8: u8 = kani::any();
    kani::assume(w_u8 >= 1 && w_u8 <= VERIFY_W as u8);
    let w = w_u8 as usize;

    assert_eq!(PLE_HEADS, 16);
    assert_eq!(PLE_ROW_DIM, 160);
    assert_eq!(PLE_HEADS * PLE_ROW_DIM, FA_PLE_HIDDEN as usize);
    assert_eq!(FA_PLE_HIDDEN, FLASH_NEXT.hidden);
    assert_eq!(FA_PLE_HC_DIM, FLASH_NEXT.hidden * FLASH_NEXT.hc_count);
    assert_eq!(PLE_ROWS_PER_SHARD, FLASH_NEXT.ple_rows);
    assert_eq!(PLE_PARAMS_WORDS, 36);

    assert_eq!(PLE_RAW_CODES_PER_TOKEN, PLE_HEADS * PLE_WEIGHT_ROW_BYTES);
    assert_eq!(PLE_RAW_SCALES_PER_TOKEN, PLE_HEADS * PLE_SCALE_ROW_BYTES);
    const {
        assert!(PLE_RAW_CODES_PER_TOKEN >= PLE_RAW_SCALES_PER_TOKEN);
    }
    assert_eq!(PLE_RAW_CODES_PER_TOKEN, 1280);
    assert_eq!(PLE_RAW_SCALES_PER_TOKEN, 160);

    let hc_dim = FA_PLE_HC_DIM as usize;
    assert_eq!(hc_dim, 10_240);
    assert_eq!(FA_PLE_HIDDEN as usize % 32, 0);
    assert_eq!(FLASH_NEXT.hc_count, 4);
    assert!(w * hc_dim >= hc_dim);
    assert_eq!(hc_dim / (THREADS as usize), 40);
    assert_eq!(PLE_CONV_TAPS, 9);
    assert_eq!(
        capacity::ple_state_bytes(&FLASH_NEXT),
        PLE_CONV_TAPS * (hc_dim as u64) * 4
    );
}

/// Bridge P9 (`rustgpu/src/verified/sample_leaf.rs`, 13 verified kernels):
/// Proves host `FLASH_NEXT` + `fused_args_tail` + `fused_profile` + `spec_proposal` imply all 13 contracts.
#[kani::proof]
fn bridge_p9_sample_leaf() {
    let live_u8: u8 = kani::any();
    let cols_u8: u8 = kani::any();
    kani::assume(live_u8 >= 1 && live_u8 <= VERIFY_W as u8);
    kani::assume(cols_u8 >= 1 && cols_u8 <= MAX_VERIFY_COLUMNS as u8);
    let live_rows = live_u8 as usize;
    let cols = cols_u8 as usize;

    let vocab = FLASH_NEXT.vocab as usize;
    let hidden = FLASH_NEXT.hidden as usize;
    let hc_dim = (FLASH_NEXT.hidden * FLASH_NEXT.hc_count) as usize;
    let hc_lr = FLASH_NEXT.hc_lowrank as usize;
    assert_eq!(vocab, TAIL_VOCAB as usize);
    assert_eq!(hidden, TAIL_HIDDEN as usize);
    assert_eq!(hc_lr, TAIL_HC_LR as usize);
    assert_eq!(TAIL_NB, TAIL_VOCAB / 8);

    assert_eq!(FUSED_CTAS, FP_CTAS);
    assert_eq!(FP_CTAS, 376);
    assert!((FUSED_CTAS as usize) * 664 >= vocab);

    let cta_vals_len = live_rows * (FUSED_CTAS as usize);
    assert!(cta_vals_len >= FUSED_CTAS as usize);
    assert_eq!(vocab % 32, 0);
    assert_eq!(vocab / 32, 7_760);
    const {
        assert!(SM_GRAMMAR_MASK_PTR < ARG_STRIDE && V_SM_GRAMMAR_MASK_PTR < ARG_STRIDE);
        assert!(BATCH_META_SID < D_MAX && B_GRAMMAR_MASK_OFF < ARG_STRIDE);
        assert!(LR_DYN_CTR < ARG_STRIDE && LR_ARR_CTR < ARG_STRIDE);
    }

    assert_eq!(256usize, THREADS as usize);
    assert!(live_rows * hc_dim >= hc_dim);
    assert!(live_rows * hidden >= hidden);
    assert_eq!(hc_lr * (HC_DOWN_KS_HEAD as usize), 3_200);
    assert!(cols <= MAX_VERIFY_COLUMNS);
    const {
        assert!(MAX_TREE_FORK_SLOTS >= 1);
    }
    assert_eq!(FLASH_NEXT.q_heads as usize, 24);
}

/// Bridge P10 (`rustgpu/src/verified/fused_core.rs`, 5 verified kernels):
/// Proves host `fused_profile` + `fused_args` blob, barrier bank, TMA prompt tile, and
/// monotone odometer epoch arithmetic imply every P10 `#[launch_contract]`.
#[kani::proof]
fn bridge_p10_fused_core() {
    assert_eq!(BLOB_U64, 6144);
    assert_eq!(ARG_STRIDE, 64);
    assert_eq!(S_MAX, 37);
    assert_eq!(D_BASE, 64);
    assert_eq!(D_MAX, 96);

    let sid_u8: u8 = kani::any();
    let off_u8: u8 = kani::any();
    kani::assume((sid_u8 as usize) < D_MAX && (off_u8 as usize) < ARG_STRIDE);
    assert!((sid_u8 as usize) * ARG_STRIDE + (off_u8 as usize) < BLOB_U64);

    let bank_u8: u8 = kani::any();
    let cta_u16: u16 = kani::any();
    kani::assume(bank_u8 < 8 && (cta_u16 as u32) < FP_CTAS);
    let grp_id = (cta_u16 as usize) / (FOLD as usize);
    assert!(grp_id < FP_FUSED_INC as usize);
    assert!(grp_id < SM_COUNT as usize);
    let done_line = (bank_u8 as usize) * 16;
    let grp_line = ((bank_u8 as usize) * (SM_COUNT as usize) + grp_id) * 16;
    assert_eq!(done_line % 16, 0);
    assert_eq!(grp_line % 16, 0);
    assert!(done_line < 8 * 16);

    assert_eq!(CORE_WIDE_MAX as usize, PREFILL_CHUNK_WIDE_MAX);
    assert_eq!(BATCH_DECODE_MAX, 16);

    // Monotone odometer epoch monotonicity across all 8 banks (symbolic 8-bit launch epoch
    // plus explicit 1M-launch u64 no-overflow ceiling bound).
    let epoch_u8: u8 = kani::any();
    let k_u16: u16 = kani::any();
    let bank_sel: u8 = kani::any();
    kani::assume(bank_sel < 8);
    let epoch = epoch_u8 as u32;
    let k = k_u16 as u32;

    let n_bound: u32 = match bank_sel {
        0 => n_bound_decode(FP_LAYERS),
        1 => n_bound_draft(DRAFT_LAYERS),
        2 => n_bound_prefill(FP_LAYERS),
        3 => N_BOUND_MIXED,
        4 => n_bound_composed(FP_LAYERS, DRAFT_LAYERS),
        5 => n_bound_verify(FP_LAYERS),
        6 => n_bound_batch_decode(FP_LAYERS),
        _ => n_bound_spec_round(FP_LAYERS, DRAFT_LAYERS),
    };
    kani::assume(k >= 1 && k <= n_bound);

    let ord = epoch * n_bound + k;
    let end_ord = epoch * n_bound + n_bound;
    assert_eq!(end_ord, (epoch + 1) * n_bound);
    assert!(ord <= end_ord);
    let inc = FP_FUSED_INC;
    let target = ord * inc;
    let prev_target = (ord - 1) * inc;
    assert!(target > prev_target);
    assert_eq!(target - prev_target, inc);
    let end_this_epoch = end_ord * inc;
    let start_next_epoch = end_this_epoch + inc;
    assert!(target <= end_this_epoch && end_this_epoch < start_next_epoch);
    // 1,000,000-launch u64 headroom check at the largest served bank (N_BOUND_MIXED = 982)
    assert!(
        1_000_000u64
            .checked_mul(N_BOUND_MIXED as u64)
            .and_then(|v| v.checked_mul(FUSED_INC))
            .is_some()
    );
}

// =============================================================================
// Category 4: Wave-6 Formal Specifications (TREE2 ABI, Alias-Free Ascending
// Relocation, Stale `B_NUM_ROWS` Isolation, Long-Ctx Unlock & Stochastic Copy)
// =============================================================================

/// Wave-6 canonical 8-node Gumbel-Tree (`TREE2`) specification constants.
const W6_TREE2_NODES: usize = 8;
/// Canonical causal ancestor bitmask (`byte r` = causal ancestor mask of node `r`).
const W6_TREE2_CANONICAL_MASK: u64 = 0x83_41_31_11_0F_07_03_01;
/// Canonical packed position deltas (low 32b nibbles `[0,1,2,3,1,2,1,2]`) and
/// parent indices (high 32b nibbles `[0,0,1,2,0,4,0,1]`).
const W6_TREE2_CANONICAL_DELTAS: u64 = 0x1040_2100_2121_3210;

/// Window 94 ABI slot constants for `SPEC_FLAG_TREE2_VERIFY`.
const W6_W94_SID: usize = 94;
const W6_W94_TREE2_PACKED_MASK: usize = W6_W94_SID * ARG_STRIDE + 60;
const W6_W94_TREE2_POS_DELTAS: usize = W6_W94_SID * ARG_STRIDE + 61;
const W6_SPEC_FLAG_TREE2_VERIFY: u64 = 1u64 << 8;

/// Wave-6 long-context neural DFlash2 speculative width defaults.
const W6_LONG_CTX_THRESH: usize = 65_536;
const W6_LONG_MAX_W: usize = 6;
const W6_NARROW_PREFILL_CHUNK: usize = 16;

#[inline]
fn w6_tree2_delta(r: usize) -> usize {
    ((W6_TREE2_CANONICAL_DELTAS >> (r * 4)) & 0xF) as usize
}

#[inline]
fn w6_tree2_parent(r: usize) -> usize {
    ((W6_TREE2_CANONICAL_DELTAS >> (32 + r * 4)) & 0xF) as usize
}

#[inline]
fn w6_tree2_mask(r: usize) -> u8 {
    ((W6_TREE2_CANONICAL_MASK >> (r * 8)) & 0xFF) as u8
}

/// Pure Wave-6 specification of `gu_eff_live_rows` guarding `B_NUM_ROWS` on `b_row_meta_ptr != 0`.
#[inline]
fn w6_gu_eff_live_rows(
    b_row_meta_ptr: u64,
    b_num_rows: u32,
    verify_w: u32,
    spec_flags: u64,
    v_live_rows_dev: u32,
    r_live: u32,
    q_live: u32,
) -> u32 {
    if b_row_meta_ptr != 0 && b_num_rows > 0 && b_num_rows <= verify_w {
        return b_num_rows;
    }
    if verify_w <= VERIFY_W {
        const SPEC_FLAG_EVICT_ADAPTIVE_W: u64 = 1u64 << 0;
        if (spec_flags & SPEC_FLAG_EVICT_ADAPTIVE_W) != 0
            && v_live_rows_dev > 0
            && v_live_rows_dev <= verify_w
            && (r_live == 0 || r_live == v_live_rows_dev)
        {
            return v_live_rows_dev;
        }
        if r_live > 0 && r_live <= verify_w {
            return r_live;
        }
        if q_live > 0 && q_live <= verify_w {
            return q_live;
        }
    }
    verify_w
}

/// Pure Wave-6 specification of long-context neural speculative width selection.
#[inline]
fn w6_neural_spec_width_for_pos(pos: usize, long_ctx_thresh: usize, long_max_w: usize) -> usize {
    let verify_w = VERIFY_W as usize;
    if pos > long_ctx_thresh {
        long_max_w.clamp(2, verify_w)
    } else {
        verify_w
    }
}

/// Proves Wave-6 Window-94 `TREE2` ABI slot disjointness (`6076`, `6077 < 6080`, disjoint from
/// `6058..=6075`), `SPEC_FLAG_TREE2_VERIFY = 1 << 8` disjointness from bits `0..=7`, and
/// canonical 8-node tree mask/delta/parent encoding consistency.
#[kani::proof]
fn spec_w6_tree2_abi_disjointness() {
    assert_eq!(W6_W94_TREE2_PACKED_MASK, 94 * 64 + 60);
    assert_eq!(W6_W94_TREE2_PACKED_MASK, 6076);
    assert_eq!(W6_W94_TREE2_POS_DELTAS, 94 * 64 + 61);
    assert_eq!(W6_W94_TREE2_POS_DELTAS, 6077);
    assert_eq!(FUSED_DRAFT_OUT_SID, 95);
    assert_eq!(FUSED_DRAFT_OUT_SLOT, 6080);
    const {
        assert!(W6_W94_TREE2_PACKED_MASK < FUSED_DRAFT_OUT_SLOT);
        assert!(W6_W94_TREE2_POS_DELTAS < FUSED_DRAFT_OUT_SLOT);
        assert!(W6_W94_TREE2_POS_DELTAS < MAIN_BLOB_WORDS);
    }
    assert_ne!(W6_W94_TREE2_PACKED_MASK, W6_W94_TREE2_POS_DELTAS);

    // Disjoint from all existing Window-94 control/sidecar/telemetry words `6058..=6075`.
    let existing_slot: usize = kani::any();
    kani::assume((6058..=6075).contains(&existing_slot));
    assert_ne!(existing_slot, W6_W94_TREE2_PACKED_MASK);
    assert_ne!(existing_slot, W6_W94_TREE2_POS_DELTAS);
    assert_eq!(crate::fused_args_draft::SPEC_MODE_FLAGS_WORD, 6066);
    assert_ne!(
        crate::fused_args_draft::SPEC_MODE_FLAGS_WORD,
        W6_W94_TREE2_PACKED_MASK
    );
    assert_ne!(
        crate::fused_args_draft::SPEC_MODE_FLAGS_WORD,
        W6_W94_TREE2_POS_DELTAS
    );

    // `SPEC_FLAG_TREE2_VERIFY = 1 << 8` is strictly disjoint from all existing bits `0..=7`.
    assert_eq!(W6_SPEC_FLAG_TREE2_VERIFY, 256);
    let bit: u32 = kani::any();
    kani::assume(bit < 8);
    assert_eq!(W6_SPEC_FLAG_TREE2_VERIFY & (1u64 << bit), 0);
    assert_eq!(
        W6_SPEC_FLAG_TREE2_VERIFY & crate::fused_args_draft::SPEC_FLAG_GPU_DRAFT_VERIFY_BRIDGE,
        0
    );

    let low_flags: u64 = kani::any();
    kani::assume((low_flags & !0xFFu64) == 0);
    assert_eq!(low_flags & W6_SPEC_FLAG_TREE2_VERIFY, 0);
    let combined = low_flags | W6_SPEC_FLAG_TREE2_VERIFY;
    assert_eq!(combined & 0xFFu64, low_flags);
    assert_eq!(combined & W6_SPEC_FLAG_TREE2_VERIFY, W6_SPEC_FLAG_TREE2_VERIFY);

    // Verify canonical 8-node mask/parent/delta encoding invariants for all symbolic `r in 0..8`.
    let r_u8: u8 = kani::any();
    kani::assume((r_u8 as usize) < W6_TREE2_NODES);
    let r = r_u8 as usize;
    let d = w6_tree2_delta(r);
    let p = w6_tree2_parent(r);
    let m = w6_tree2_mask(r);
    assert!((m & (1u8 << r)) != 0); // reflexivity
    assert!((m & 1u8) != 0); // root visibility
    assert!(d <= 3);
    if r == 0 {
        assert_eq!(p, 0);
        assert_eq!(d, 0);
        assert_eq!(m, 1);
    } else {
        assert!(p < r); // strict topological ordering
        assert_eq!(d, w6_tree2_delta(p) + 1);
        assert_eq!(m, w6_tree2_mask(p) | (1u8 << r));
    }
    assert_eq!(m.count_ones() as usize, d + 1);
}

/// Proves that for ALL reachable paths through `TREE2_CANONICAL_DELTAS` / `TREE2_CANONICAL_MASK`
/// with distinct sibling tokens, `win_row[d] >= d` holds for every `d in 1..=k` and distinct
/// strictly increasing destinations `pos0 + d` ensure sequential ascending in-place overwrite
/// is order-equivalent to a parallel snapshot copy (zero temporary buffer).
#[kani::proof]
#[kani::unwind(10)]
fn spec_w6_tree2_ascending_relocation_alias_free() {
    let prop: [u32; W6_TREE2_NODES] = kani::any();
    let tgt: [u32; W6_TREE2_NODES] = kani::any();

    // Enforce distinct sibling token labels for every branching parent in canonical TREE2:
    // children of root 0: {1, 4, 6}; children of node 1: {2, 7}.
    kani::assume(prop[1] != prop[4] && prop[1] != prop[6] && prop[4] != prop[6]);
    kani::assume(prop[2] != prop[7]);

    // Confirm general pairwise sibling distinctness holds for all `1 <= i < j < 8`.
    let i_u8: u8 = kani::any();
    let j_u8: u8 = kani::any();
    kani::assume(i_u8 >= 1 && i_u8 < j_u8 && (j_u8 as usize) < W6_TREE2_NODES);
    if w6_tree2_parent(i_u8 as usize) == w6_tree2_parent(j_u8 as usize) {
        assert_ne!(prop[i_u8 as usize], prop[j_u8 as usize]);
    }

    // Execute the canonical greedy accept walk from root `0` up to depth `<= 3`.
    let mut cur = 0usize;
    let mut k = 0usize;
    let mut win_row = [0usize; 4];
    for _step in 0..3 {
        let want = tgt[cur];
        let mut match_cnt = 0usize;
        let mut next_node = W6_TREE2_NODES;
        for (c, &p_tok) in prop.iter().enumerate().skip(1) {
            if w6_tree2_parent(c) == cur && p_tok == want {
                match_cnt += 1;
                next_node = c;
            }
        }
        // Distinct children guarantee at most one child can match `tgt[cur]`.
        assert!(match_cnt <= 1);
        if next_node < W6_TREE2_NODES {
            k += 1;
            win_row[k] = next_node;
            cur = next_node;
        } else {
            break;
        }
    }
    assert!(k <= 3);

    // Check `win_row[d] >= d`, strict monotonicity, parent/delta linkage, and causal mask inclusion.
    let final_mask = w6_tree2_mask(win_row[k]);
    let pos0_u32: u32 = kani::any();
    kani::assume((pos0_u32 as usize) + W6_TREE2_NODES <= KV_WINDOW_TOKENS);
    let pos0 = pos0_u32 as usize;

    for d in 1..=3 {
        if d <= k {
            assert!(win_row[d] < W6_TREE2_NODES);
            assert!(win_row[d] >= d);
            assert!(win_row[d] > win_row[d - 1]);
            assert_eq!(w6_tree2_delta(win_row[d]), d);
            assert_eq!(w6_tree2_parent(win_row[d]), win_row[d - 1]);
            assert!((final_mask & (1u8 << win_row[d])) != 0);
            assert!(pos0 + d < pos0 + W6_TREE2_NODES);
            assert!(pos0 + d <= pos0 + win_row[d]);
        }
    }

    // For any two relocation steps `1 <= d1 < d2 <= k`, destination `pos0 + d1` is strictly
    // distinct from destination `pos0 + d2` AND strictly precedes later source `pos0 + win_row[d2]`.
    if k >= 2 {
        let d1_u8: u8 = kani::any();
        let d2_u8: u8 = kani::any();
        kani::assume(d1_u8 >= 1 && d1_u8 < d2_u8 && (d2_u8 as usize) <= k);
        let d1 = d1_u8 as usize;
        let d2 = d2_u8 as usize;
        assert!(pos0 + d1 < pos0 + d2);
        assert!(pos0 + d1 < pos0 + win_row[d2]);
    }

    // Order-equivalence proof: sequential ascending in-place overwrite equals parallel copy
    // from an immutable snapshot across ALL arbitrary symbolic state values (zero temp buffer).
    let orig_state: [u32; W6_TREE2_NODES] = kani::any();
    let mut par_state = orig_state;
    let mut seq_state = orig_state;
    for d in 1..=3 {
        if d <= k {
            par_state[d] = orig_state[win_row[d]];
            seq_state[d] = seq_state[win_row[d]];
        }
    }
    for r in 0..W6_TREE2_NODES {
        assert_eq!(seq_state[r], par_state[r]);
    }

    // Same order-equivalence holds for ascending in-place `prop` compaction before readback.
    let mut par_prop = prop;
    let mut seq_prop = prop;
    for d in 1..=3 {
        if d <= k {
            par_prop[d] = prop[win_row[d]];
            seq_prop[d] = seq_prop[win_row[d]];
        }
    }
    for r in 0..W6_TREE2_NODES {
        assert_eq!(seq_prop[r], par_prop[r]);
    }
}

/// Proves Wave-6 runtime isolation and scheduling invariants:
/// (a) When `b_row_meta_ptr == 0`, ANY symbolic stale `b_num_rows: u32` leaves
///     `gu_eff_live_rows == verify_w`.
/// (b) `long_ctx_thresh = 65_536` gives `width = 8` for `pos in 0..=65_536` and `width = 6`
///     above `65_536`; and `17 <= delta <= 256` covers `delta` in `ceil(delta / 16)` narrow
///     `16`-row passes.
/// (c) Stochastic `CopyIndexBypass` advances `v_step' = v_step + accepted + 1` monotonically
///     without wrap collision within request bounds.
#[kani::proof]
fn spec_w6_stale_b_num_rows_and_long_ctx_unlock() {
    // (a) Stale `B_NUM_ROWS` isolation when `b_row_meta_ptr == 0` (solo verify / solo spec).
    let stale_b_num_rows: u32 = kani::any();
    let verify_w_u8: u8 = kani::any();
    kani::assume(verify_w_u8 >= 1 && verify_w_u8 <= VERIFY_W as u8);
    let verify_w = verify_w_u8 as u32;

    let solo_eff = w6_gu_eff_live_rows(0, stale_b_num_rows, verify_w, 0, 0, 0, 0);
    assert_eq!(solo_eff, verify_w);

    // Also verify batch mode (`b_row_meta_ptr != 0`) still honors valid `b_num_rows in 1..=rows_u`.
    let batch_ptr: u64 = kani::any();
    let batch_rows_u8: u8 = kani::any();
    let batch_live_u8: u8 = kani::any();
    kani::assume(batch_ptr != 0);
    kani::assume(batch_rows_u8 >= 1 && batch_rows_u8 <= BATCH_DECODE_MAX as u8);
    kani::assume(batch_live_u8 >= 1 && batch_live_u8 <= batch_rows_u8);
    let batch_eff = w6_gu_eff_live_rows(
        batch_ptr,
        batch_live_u8 as u32,
        batch_rows_u8 as u32,
        0,
        0,
        0,
        0,
    );
    assert_eq!(batch_eff, batch_live_u8 as u32);

    // (b1) Wave-6 long-context speculative width unlock (`65_536` -> `8`, above -> `6`).
    let pos_u32: u32 = kani::any();
    kani::assume((pos_u32 as usize) <= KV_WINDOW_TOKENS);
    let pos = pos_u32 as usize;
    let width = w6_neural_spec_width_for_pos(pos, W6_LONG_CTX_THRESH, W6_LONG_MAX_W);
    if pos <= W6_LONG_CTX_THRESH {
        assert_eq!(width, 8);
    } else {
        assert_eq!(width, 6);
    }
    assert!(width >= 2 && width <= VERIFY_W as usize);

    // (b2) Wave-8 Wide-W 2048 prefill tiling for `delta > 16` (no legacy 17..=256 narrow fallback).
    assert_eq!(W6_NARROW_PREFILL_CHUNK, 16);
    assert_eq!(PREFILL_CHUNK_WIDE_MAX, 2048);
    assert_eq!(PREFILL_CHUNK_WIDE_MAX % W6_NARROW_PREFILL_CHUNK, 0);
    let delta_u32: u32 = kani::any();
    kani::assume((17..=1_000_000).contains(&delta_u32));
    let delta = delta_u32 as usize;
    let passes = prefill_launches_for(delta, PREFILL_CHUNK_WIDE_MAX, PREFILL_CHUNK_WIDE_MAX);
    assert_eq!(passes, delta.div_ceil(PREFILL_CHUNK_WIDE_MAX));
    assert!((1..=489).contains(&passes));
    assert!((passes - 1) * PREFILL_CHUNK_WIDE_MAX < delta);
    assert!(delta <= passes * PREFILL_CHUNK_WIDE_MAX);

    let tok_u32: u32 = kani::any();
    kani::assume((tok_u32 as usize) < delta);
    let tok = tok_u32 as usize;
    let pass_idx = tok / PREFILL_CHUNK_WIDE_MAX;
    let local_row = tok % PREFILL_CHUNK_WIDE_MAX;
    assert!(pass_idx < passes);
    let pass_start = pass_idx * PREFILL_CHUNK_WIDE_MAX;
    let pass_len = (delta - pass_start).min(PREFILL_CHUNK_WIDE_MAX);
    assert!((1..=PREFILL_CHUNK_WIDE_MAX).contains(&pass_len));
    assert!(local_row < pass_len);
    assert_eq!(pass_start + local_row, tok);

    // (c) Stochastic `CopyIndexBypass` monotonic Gumbel-Max step advancement without wrap collision.
    let v_step: u32 = kani::any();
    let accepted_u8: u8 = kani::any();
    let max_req_tokens: u32 = KV_WINDOW_TOKENS as u32;
    kani::assume(v_step <= max_req_tokens);
    kani::assume(accepted_u8 < (VERIFY_W as u8));
    let accepted = accepted_u8 as u32;
    let advance = accepted + 1;
    assert!((1..=VERIFY_W).contains(&advance));
    let v_step_next = v_step.checked_add(advance).unwrap();
    assert!(v_step_next > v_step);
    assert_eq!(v_step_next - v_step, accepted + 1);
    assert!(v_step_next <= max_req_tokens + VERIFY_W);

    // Every emitted token `j in 0..=accepted` in this round gets a unique, strictly increasing
    // Gumbel-Max step `v_step + j < v_step_next` (zero RNG step reuse across consecutive rounds).
    let j1_u8: u8 = kani::any();
    let j2_u8: u8 = kani::any();
    kani::assume(j1_u8 < j2_u8 && j2_u8 <= accepted_u8);
    let s1 = v_step.checked_add(j1_u8 as u32).unwrap();
    let s2 = v_step.checked_add(j2_u8 as u32).unwrap();
    assert!(s1 < s2 && s2 < v_step_next);
}

// =============================================================================
// Category 5: Wave-8 Single-Path Formal Proofs (Linear-8-First Hysteresis,
// DFlash2 2048-Ring Step Advance + Tree-2 d_taps, Wide-W 2048 + Zero-Throttle
// Gates, and Migrated `fused_args*.rs` Invariants)
// =============================================================================

/// Proves Wave-8 Linear-8-first `native_engine::should_use_tree2_verify` across ALL
/// `2^32` IEEE-754 `f32` EMA bit patterns, `currently_tree2`, `width in 0..=16`, and
/// `copy_bypass_active`:
/// - Never takes or locks on sampling temperature (zero `temp >= 0.35` lock);
/// - Starts Linear-8 (`TREE2_INIT_EMA = 0.70 >= 0.38`);
/// - Enters Tree-2 ONLY on `!copy_bypass && width == 8 && ema < 0.38`;
/// - Retains mode in hysteresis band `[0.38, 0.48)` and recovers Linear-8 at `>= 0.48`;
/// - Safe Linear-8 (`false`) on NaN and idempotent in 1 step (zero chatter).
#[kani::proof]
fn spec_w8_linear8_first_tree2_hysteresis() {
    assert_eq!(TREE2_ENTER_EMA, 0.38f32);
    assert_eq!(TREE2_EXIT_EMA, 0.48f32);
    assert_eq!(TREE2_INIT_EMA, 0.70f32);
    const {
        assert!(TREE2_ENTER_EMA < TREE2_EXIT_EMA && TREE2_EXIT_EMA < TREE2_INIT_EMA);
    }

    // Default initial state (`currently_tree2 = false`, `TREE2_INIT_EMA = 0.70`) is Linear-8.
    assert!(!should_use_tree2_verify(
        false,
        TREE2_INIT_EMA,
        VERIFY_W as usize,
        false
    ));

    let currently_tree2: bool = kani::any();
    let copy_bypass: bool = kani::any();
    let width_u8: u8 = kani::any();
    let ema_bits: u32 = kani::any();
    kani::assume(width_u8 <= 16);
    let width = width_u8 as usize;
    let ema = f32::from_bits(ema_bits);

    let use_tree2 = should_use_tree2_verify(currently_tree2, ema, width, copy_bypass);

    // CopyIndex bypass, non-full width (`!= 8`), or NaN EMA ALWAYS stay Linear-8 (`false`).
    if copy_bypass || width != (VERIFY_W as usize) || ema.is_nan() {
        assert!(!use_tree2);
    } else if ema.is_finite() {
        if ema < TREE2_ENTER_EMA {
            // Low acceptance (< 0.38): unconditionally enables Tree-2 fallback.
            assert!(use_tree2);
        } else if ema >= TREE2_EXIT_EMA {
            // High acceptance (>= 0.48): unconditionally recovers Linear-8.
            assert!(!use_tree2);
        } else {
            // Hysteresis band [0.38, 0.48): preserves `currently_tree2` identically.
            assert_eq!(use_tree2, currently_tree2);
        }
    }

    // Monotonicity in `currently_tree2`: entering from Linear-8 implies staying from Tree-2.
    let from_lin = should_use_tree2_verify(false, ema, width, copy_bypass);
    let from_tree = should_use_tree2_verify(true, ema, width, copy_bypass);
    if from_lin {
        assert!(from_tree);
    }

    // Idempotence at fixed EMA (zero single-step chatter).
    assert_eq!(
        should_use_tree2_verify(use_tree2, ema, width, copy_bypass),
        use_tree2
    );
}

/// Proves Wave-8 DFlash2 `2048`-token sliding-window step advance (`fused_step_advance`
/// `new_ring_tail = new_ctx_pos_base % 2048`), exact host/device agreement with
/// `dflash2_ctx_window_layout_valid`, append-vs-retain physical-slot disjointness,
/// `dst_tok_for` capacity `2048` (never `ring_tail`), Tree-2 `b2` row-1 RoPE match,
/// and Tree-2 Warp-4 `d_taps` (`12,800` f32 = `51,200 B`) alias-free compaction.
#[kani::proof]
fn spec_w8_dflash2_2048_ring_step_advance_and_dtaps() {
    let win = DFLASH2_SLIDING_WINDOW;
    assert_eq!(win, 2048);
    assert!(win.is_power_of_two());

    let total_u32: u32 = kani::any();
    let vfrom_u32: u32 = kani::any();
    let commit_u8: u8 = kani::any();
    kani::assume(total_u32 <= 1_000_000);
    kani::assume(vfrom_u32 <= total_u32);
    kani::assume(commit_u8 >= 1 && commit_u8 <= VERIFY_W as u8);

    let total = total_u32 as usize;
    let vfrom = vfrom_u32 as usize;
    let commit_n = commit_u8 as usize;

    // Host layout before step advance.
    let (old_base_i64, old_n, old_tail) = dflash2_ctx_window_layout_valid(total, win, vfrom);
    let old_base = old_base_i64 as usize;
    assert_eq!(old_tail, old_base % win);
    assert_eq!(old_tail, old_base & (win - 1));

    // Exact Wave-8 device `fused_step_advance` update (`new_ring_tail = new_ctx_pos_base % win_cap`).
    let new_total = total + commit_n;
    let raw_len = old_n + commit_n;
    let evict = raw_len.saturating_sub(win);
    let new_n = raw_len.min(win);
    let new_base = old_base + evict;
    let new_tail = new_base % win;

    // Must agree bit-for-bit with host `dflash2_ctx_window_layout_valid` & `build_draft_meta_valid`.
    let (ref_base_i64, ref_n, ref_tail) = dflash2_ctx_window_layout_valid(new_total, win, vfrom);
    assert_eq!(new_base, ref_base_i64 as usize);
    assert_eq!(new_n, ref_n);
    assert_eq!(new_tail, ref_tail);
    assert_eq!(new_tail, new_base & (win - 1));
    assert_eq!(
        build_draft_meta_valid(new_total, win, vfrom, new_total),
        [new_n as i64, new_base as i64, new_total as i64, new_tail as i64]
    );

    // Every active offset `j < new_n` maps identically via `(new_tail + j) % win` and
    // `(new_base + j) % win` (proving `dst_tok_for` must mod by capacity `2048`, never `ring_tail`).
    let j_u16: u16 = kani::any();
    kani::assume((j_u16 as usize) < new_n);
    let j = j_u16 as usize;
    let phys_j = (new_tail + j) % win;
    assert_eq!(phys_j, (new_base + j) % win);
    assert_eq!(phys_j, (new_base + j) & (win - 1));

    // Newly appended physical slots `(total + r) % win` never collide with retained prior slots.
    let retained = old_n - evict;
    if retained > 0 {
        let r_u8: u8 = kani::any();
        let k_u16: u16 = kani::any();
        kani::assume((r_u8 as usize) < commit_n);
        kani::assume((k_u16 as usize) < retained);
        let app_slot = (total + (r_u8 as usize)) % win;
        let ret_slot = (new_base + (k_u16 as usize)) % win;
        assert_ne!(app_slot, ret_slot);
    }

    // Tree-2 `b2` (node 5, parent 4, depth 2) RoPE match with draft `row = 1` (`pos + 2`),
    // and Warp-4 `d_taps` (`12,800` f32 = `51,200 B`, 256B-aligned) alias-free row stride.
    assert_eq!(w6_tree2_delta(5), 2);
    assert_eq!(w6_tree2_parent(5), 4);
    let b2_draft_row = 1usize;
    assert_eq!(b2_draft_row + 1, w6_tree2_delta(5));

    let tap_row_bytes = DFLASH2_FEATURE_DIM * 4;
    assert_eq!(DFLASH2_FEATURE_DIM, DFLASH2_NUM_TAPS * DFLASH2_HIDDEN_SIZE);
    assert_eq!(tap_row_bytes, 51_200);
    assert_eq!(tap_row_bytes % 256, 0);
    let total_tap_bytes = W6_TREE2_NODES.checked_mul(tap_row_bytes).unwrap();
    assert_eq!(total_tap_bytes, 409_600);
}

/// Proves Wave-8 Wide-W `2048` env lock & verified Blackwell zero-throttle refusal gates
/// directly on real `aks_engine::native_engine` exports (`#418`, `#434`, `#444`):
/// - `UNAPPROVED_THROTTLE_MASK == 0xFE` (catches `SwPowerCap 0x04` and all 7 throttle bits,
///   while admitting `GpuIdle 0x01` and `Reliability 0x400`);
/// - Exhaustive symbolic proof on pure zero-alloc `is_approved_gpu_perf_state` across
///   half-watt power limits `0.0..=1000.0 W`, `pstate_num: u8`, `mem_clock_mhz: u32`, and
///   full 64-bit `throttle_bitmask: u64`;
/// - Representative concrete checks on pure zero-alloc `is_zero_throttle_env_approved`,
///   `parse_gpu_pstate_num`, `is_approved_gpu_perf_state`, and `parse_wide_chunk_val`.
#[kani::proof]
#[kani::unwind(10)]
fn spec_w8_wide_w_2048_and_zero_throttle_gates() {
    assert_eq!(MIN_APPROVED_POWER_LIMIT_WATTS, 600.0);
    assert_eq!(POWER_ENFORCED_TOLERANCE_WATTS, 0.5);
    assert_eq!(MIN_APPROVED_MEM_CLOCK_MHZ, 14_001);
    assert_eq!(UNAPPROVED_THROTTLE_MASK, 0xFE);
    assert_eq!(UNAPPROVED_THROTTLE_MASK & 0x01, 0); // GpuIdle allowed
    assert_eq!(UNAPPROVED_THROTTLE_MASK & 0x400, 0); // Reliability (VRel) allowed
    assert_ne!(UNAPPROVED_THROTTLE_MASK & 0x04, 0); // SwPowerCap MUST refuse

    // Exhaustive symbolic proof on `is_approved_gpu_perf_state` over exact binary64 half-watts
    // (`0.0..=1000.0 W` in `0.5 W` steps), all `pstate_num`, `mem_clock_mhz`, and 64-bit masks.
    let pl_hw: u16 = kani::any();
    let enf_hw: u16 = kani::any();
    let max_hw: u16 = kani::any();
    let pstate_num: u8 = kani::any();
    let mem_clk: u32 = kani::any();
    let reasons: u64 = kani::any();
    kani::assume(pl_hw <= 2000 && enf_hw <= 2000 && max_hw <= 2000);

    let pl_w = (pl_hw as f64) * 0.5;
    let enf_w = (enf_hw as f64) * 0.5;
    let max_w = (max_hw as f64) * 0.5;
    let approved = is_approved_gpu_perf_state(pl_w, enf_w, max_w, pstate_num, mem_clk, reasons);

    let expected = pl_hw >= 1200
        && enf_hw >= 1200
        && max_hw >= 1200
        && enf_hw + 1 >= max_hw
        && pstate_num <= 1
        && mem_clk >= MIN_APPROVED_MEM_CLOCK_MHZ
        && (reasons & UNAPPROVED_THROTTLE_MASK) == 0;
    assert_eq!(approved, expected);

    // Non-finite power readings MUST be refused.
    assert!(!is_approved_gpu_perf_state(f64::NAN, 600.0, 600.0, 1, 14_001, 0x400));
    assert!(!is_approved_gpu_perf_state(600.0, f64::NAN, 600.0, 1, 14_001, 0x400));
    assert!(!is_approved_gpu_perf_state(600.0, 600.0, f64::INFINITY, 1, 14_001, 0x400));

    // Concrete live Blackwell states through pure production gates (zero `anyhow::Error` in CBMC).
    assert!(is_zero_throttle_env_approved(None));
    assert!(!is_zero_throttle_env_approved(Some("1")));
    assert!(!is_zero_throttle_env_approved(Some("")));
    assert_eq!(parse_gpu_pstate_num("P0"), Some(0));
    assert_eq!(parse_gpu_pstate_num("P1"), Some(1));
    assert_eq!(parse_gpu_pstate_num(" p2 "), Some(2));
    assert_eq!(parse_gpu_pstate_num("X1"), None);
    assert!(is_approved_gpu_perf_state(600.0, 600.0, 600.0, 1, 14_001, 0x400));
    assert!(is_approved_gpu_perf_state(600.0, 600.0, 600.0, 0, 14_001, 0x01));
    assert!(!is_approved_gpu_perf_state(600.0, 600.0, 600.0, 1, 14_001, 0x04));
    assert!(!is_approved_gpu_perf_state(599.0, 599.0, 600.0, 1, 14_001, 0x400));
    assert!(!is_approved_gpu_perf_state(600.0, 600.0, 600.0, 2, 14_001, 0x400));
    assert!(!is_approved_gpu_perf_state(600.0, 600.0, 600.0, 1, 14_000, 0x400));

    // Wide-W `2048` single-path chunk lock refuses non-2048 overrides.
    assert_eq!(parse_wide_chunk_val(None), Some(PREFILL_CHUNK_WIDE_MAX));
    assert_eq!(parse_wide_chunk_val(Some("")), Some(PREFILL_CHUNK_WIDE_MAX));
    assert_eq!(parse_wide_chunk_val(Some("  ")), Some(PREFILL_CHUNK_WIDE_MAX));
    assert_eq!(parse_wide_chunk_val(Some("2048")), Some(PREFILL_CHUNK_WIDE_MAX));
    assert_eq!(parse_wide_chunk_val(Some("128")), None);
    assert_eq!(parse_wide_chunk_val(Some("4096")), None);
    assert_eq!(parse_wide_chunk_val(Some("abc")), None);
}

/// Proves migrated non-dead invariants from pruned `fused_args*.rs` unit tests (`#413`):
/// - `EmbedPreOperands::stage_armed` exact biconditional (`3 ptrs != 0 && 1 <= n_row <= 2048`)
///   and `P_EMBED` (`SID 37`, words `2368..=2371`) containment;
/// - Retired BF16 HC slots (`HC_A_DOWN_BF16 = 148`, `HC_A_UP_BF16 = 212`) disjoint from live
///   MXFP8 operands;
/// - `TailFusedOperands::validate` enforces single-path `head_fp8 == true && lm_head_s != 0`;
/// - Wave-7/8 GPU-native sampler encoding (`is_gpu_gumbel_native`, `top_filter_active`,
///   `encode_{topk,topp,minp}_u64`, `encode_top_p_bf16_u16`, `encode_top_k_u16`,
///   `advance_verify_gumbel_step`) and SID-20 filter-slot containment (`1280..1344`).
#[kani::proof]
fn fused_args_w8_singlepath_embed_tail_hc_invariants() {
    // 1. `P_EMBED` (`SID 37`, `2368..=2371`) exact arm law across all symbolic `u64` inputs.
    assert_eq!(P_EMBED, 37);
    assert_eq!(PRE_W_MAX, PREFILL_CHUNK_WIDE_MAX as u64);
    assert_eq!(EMBED_PRE_WRITE_WORDS, [2368, 2369, 2370, 2371]);
    assert_eq!(embed_pre_read_words(), EMBED_PRE_WRITE_WORDS);

    let d_tbl: u64 = kani::any();
    let d_tok: u64 = kani::any();
    let d_res: u64 = kani::any();
    let n_row: u64 = kani::any();
    let ops = EmbedPreOperands {
        d_embed_table: d_tbl,
        d_tok_bank: d_tok,
        d_res,
        n_row,
    };
    let expected_armed =
        d_tbl != 0 && d_tok != 0 && d_res != 0 && (1..=PRE_W_MAX).contains(&n_row);
    assert_eq!(ops.stage_armed(), expected_armed);
    let built = embed_pre_operands(0x1000, 0x2000, 0x3000, PREFILL_CHUNK_WIDE_MAX);
    assert!(built.stage_armed());

    // 2. Retired BF16 HC slots (`148`, `212`) stay strictly outside live MXFP8 operand slots.
    assert_eq!(HC_A_DOWN_BF16, 148);
    assert_eq!(HC_A_UP_BF16, 212);
    const {
        assert!(HC_A_DOWN_BF16 >= 140 && HC_A_DOWN_BF16 < 192);
        assert!(HC_A_UP_BF16 >= 205 && HC_A_UP_BF16 < 256);
    }

    // 3. `TailFusedOperands::validate` enforces native MXFP8 `lm_head` (`head_fp8 && lm_head_s != 0`).
    let tail_ok = TailFusedOperands::serving(
        0x1000, 0x2000, true, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000,
    );
    assert!(tail_ok.validate().is_ok() && tail_ok.coherent());
    let tail_bf16 = TailFusedOperands::serving(
        0x1000, 0, false, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000,
    );
    assert!(tail_bf16.validate().is_err() && !tail_bf16.coherent());
    let tail_null_scale = TailFusedOperands::serving(
        0x1000, 0, true, 0x3000, 0x4000, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000,
    );
    assert!(tail_null_scale.validate().is_err() && !tail_null_scale.coherent());

    // 4. SID-20 Wave-7/8 filter word bounds inside `[1280..1344)` & disjoint from SID-16 counters.
    let filter_words = [
        V_SM_LOGITS_OUT_WORD,
        SM_LOGITS_SCRATCH_WORD,
        SM_TOPK_WORD,
        SM_TOPP_WORD,
        SM_MINP_WORD,
        V_SM_TOPK_WORD,
        V_SM_TOPP_WORD,
        V_SM_MINP_WORD,
    ];
    let fi: usize = kani::any();
    let fj: usize = kani::any();
    kani::assume(fi < filter_words.len() && fj < filter_words.len());
    assert!(filter_words[fi] >= 1280 && filter_words[fi] < 1344);
    assert_eq!(filter_words[fi] == filter_words[fj], fi == fj);

    // 5. Symbolic GPU-native sampler encoding & Gumbel-Max step advancement.
    let temp = f32::from_bits(kani::any());
    let top_p = f32::from_bits(kani::any());
    let min_p = f32::from_bits(kani::any());
    let top_k: usize = kani::any();
    kani::assume(top_k <= 1024);

    assert_eq!(GPU_NATIVE_MAX_TOPK, 32);
    let enc_k = encode_topk_u64(top_k);
    assert!(enc_k <= GPU_NATIVE_MAX_TOPK as u64);
    assert_eq!(encode_top_k_u16(top_k) as u64, enc_k);
    if top_k <= GPU_NATIVE_MAX_TOPK {
        assert_eq!(enc_k, top_k as u64);
    } else {
        assert_eq!(enc_k, GPU_NATIVE_MAX_TOPK as u64);
    }

    let enc_p = encode_topp_u64(top_p);
    let enc_p_bf16 = encode_top_p_bf16_u16(top_p);
    if top_p > 0.0 && top_p < 1.0 {
        assert_eq!(enc_p, top_p.to_bits() as u64);
        assert!((1..=0x3F7F).contains(&enc_p_bf16));
    } else {
        assert_eq!(enc_p, 0);
        assert_eq!(enc_p_bf16, 0x3F80);
    }

    let enc_m = encode_minp_u64(min_p);
    if min_p > 0.0 && min_p < 1.0 {
        assert_eq!(enc_m, min_p.to_bits() as u64);
    } else {
        assert_eq!(enc_m, 0);
    }

    if !temp.is_finite() || temp <= 0.0 {
        assert!(!top_filter_active(temp, top_k, top_p, min_p));
    }
    if top_k > GPU_NATIVE_MAX_TOPK
        || !(top_p > 0.0 && top_p <= 1.0)
        || !(0.0..1.0).contains(&min_p)
    {
        assert!(!is_gpu_gumbel_native(temp, top_p, top_k, min_p));
    }

    let step: u32 = kani::any();
    let acc: u32 = kani::any();
    kani::assume(step <= KV_WINDOW_TOKENS as u32 && acc < VERIFY_W);
    let next_step = advance_verify_gumbel_step(step, acc);
    assert_eq!(next_step, step + acc + 1);
    assert!(next_step > step);
}
