//! R11 — **one capacity function**: measured census -> attributed footprint -> one ceiling.
//!
//! Single optimal Wave-8 serving path (`DevelopingDad-opt-v1.aksie`):
//! * Target trunk: native `MXFP8` (`F8_E4M3` + `UE8M0/32`), native `MXFP8` `lm_head`
//!   (`head_fp8 = true`), native `MXFP8` 97 HC mixers (`hc_fp8 = true`), `NVFP4` routed MoE
//!   experts, `0` `mtp.*` tensors.
//! * Drafter: native `MXFP8` DFlash2 (`531,520,000 B`) + native `MXFP8` sliced target head
//!   (`281,067,756 B`) = `812,587,756 B`.
//! * Session KV: `K8V4` (`9,648 B/pos` across 12 QSA layers, scale planes included).
//! * PLE n-gram table (`28,800,138,524 B`): `HostRam` / HMM ONLY (`0 B` in VRAM).
//! * Prefill scratch: lifetime-aliased Wide-`W` `2048` `PrefillArena` (`493,813,248 B`).
//!
//! There is exactly one [`ceiling`], called by the planner and by the allocator before
//! allocating. Admission is refuse-before-allocate at the worst case `cslot = max_ctx`.
//!
//! Load-bearing arithmetic (G-CAP, card `97,887 MiB` = `102.642 GB`, reserve `>= 8 GB`):
//! * fixed `75.080 GB` (`75,079,612,396 B`) = non-PLE `73.767 GB` + MXFP8 DFlash2 `0.813 GB`
//!   + verify ring `0.006 GB` + Wide-`W` 2048 `PrefillArena` `0.494 GB`
//! * per-session K8V4 (`262,144` ctx): `2.691 GB` (`2,691,244,032 B` = KV `2.529` + index
//!   `0.101` + state `0.061`, BF16 GDN state `-56.62 MB/session`)
//! * `7` sessions -> `93.918 GB`, headroom `8.724 GB >= 8.000 GB` -> **ADMITTED**
//! * `8` sessions -> `96.610 GB`, headroom `6.032 GB < 8.000 GB` -> **REFUSED** (ceiling `7`).

use crate::Geometry;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;

// ---------------------------------------------------------------------------
// The machine, measured. SOURCE-OF-TRUTH.md §3.1.
// ---------------------------------------------------------------------------

/// RTX PRO 6000 Blackwell Workstation Edition, `nvidia-smi` total = `97,887 MiB`.
pub const CARD_MIB: u64 = 97_887;
/// `102,641,958,912 B` = **102.642 GB decimal** (`95.59 GiB`). Capacity is priced in decimal
/// bytes because every census number (loader DMA, `mem_get_info`) is decimal.
pub const CARD_BYTES: u64 = CARD_MIB * 1024 * 1024;
/// Host RAM: `60.1 GiB` = `64,543,000,000` decimal B (§3.1). The PLE table lives here.
pub const HOST_RAM_BYTES: u64 = 64_543_000_000;
/// G-CAP reserve rule: admit only with `>= 8 GB` of VRAM left after every charged line.
pub const MIN_RESERVE_BYTES: u64 = 8_000_000_000;
/// G-CAP host rule: `>= 6 GB` of host RAM free after the table and pinned staging.
pub const MIN_HOST_FREE_BYTES: u64 = 6_000_000_000;
/// `AGENTS_MAX` — the allocator clamps concurrent sessions to this.
pub const AGENTS_MAX: u64 = 16;
/// Wide-`W` Blackwell `sm_120a` Tensor Core prefill chunk ceiling (`WIDE_W_ABI_CONTRACT.md` §1.1).
pub const PREFILL_CHUNK_WIDE_MAX: u64 = 2048;
/// Alias for `PREFILL_CHUNK_WIDE_MAX` naming the `PrefillArena` allocation width (`2048` tokens).
pub const PREFILL_ARENA_CHUNK_MAX: u64 = PREFILL_CHUNK_WIDE_MAX;
/// Exact `PrefillArena` VRAM footprint at `W = 2048` (`WIDE_W_ABI_CONTRACT.md` §1.2):
/// Slab A (`131,284,992 B`) + Slab B 5-phase union peak (`346,062,848 B`, SB4 GDN+WY)
/// + Aux (`16,465,408 B`) = **`493,813,248 B`** (`0.4938 GB`).
pub const PREFILL_ARENA_BYTES: u64 = 493_813_248;
/// Fixed device allocations for `fused_batch_decode` (`BATCH_BANK = 6`, `M <= 16`):
/// `batch_ctr` (`151,424`) + `BatchRowMeta[16]` (`1,024`) + `d_batch_tokens_out` (`64`)
/// + `maxv/maxi` (`48,128`) + `hc_down_head_ctr` (`10,240`) + `gdn_ctr` (`6,144`) = `217,024 B`.
pub const BATCH_DECODE_FIXED_BYTES: u64 = 217_024;
/// `VERIFY_PAD_MAX` — the verify ring row count.
pub const VERIFY_PAD_MAX: u64 = 16;
/// GDN conv1d width, container `linear_attn.conv1d.weight` BF16 `[10240,1,4]`: 3 history slots.
pub const GDN_CONV_WIDTH: u64 = 4;
/// PLE conv history taps (`ple: 9 * 10240` f32).
pub const PLE_CONV_TAPS: u64 = 9;
/// `PLE_STAGE_RING` — pinned host staging rings.
pub const PLE_STAGE_RING: u64 = 128;
/// Shared `PrefillPingPongStaging` pinned host bytes (`2` banks x `(128*2*4 + 128*4 + 128*2560*4)`).
pub const PREFILL_PING_PONG_PINNED_BYTES: usize = 2_624_512;
/// Steady-state fixed `aksie` process RSS (`AksieMetadata`, CUDA UVM/driver shadow, BPE maps,
/// Tokio runtime — measured `2.412 GiB`).
pub const FIXED_PROCESS_RSS_BYTES: usize = 2_600_000_000;
/// Default host-RAM prefix cache hard cap (`AKS_PREFIX_LRU_MB = 2048` MiB, pageable only).
pub const DEFAULT_PREFIX_CACHE_HOST_BYTES: usize = 2_048 * 1024 * 1024;
/// Worst-case concurrent HTTP/JSON/tokenizer/SSE host buffer budget (`5 x 64 MiB` peak).
pub const DEFAULT_HTTP_HOST_BUDGET_BYTES: usize = 1_288_490_188;
/// Default `/dev/zram0` swap growth tolerance (`64 MiB`) for background OS jitter under PLE guard.
pub const DEFAULT_SWAP_JITTER_TOLERANCE_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum concurrent `1M`-context `CopyIndex` allocations (`p4_14` §5.1, §7.5).
pub const MAX_ACTIVE_1M_COPY_INDEX_SLOTS: u64 = 2;

// ---------------------------------------------------------------------------
// DFlash2 MXFP8 drafter constants (single optimal speculative path, MTP retired).
// ---------------------------------------------------------------------------

/// Native MXFP8 DFlash2 `CandidateSelector` weights (`hidden_projection` `[256, 2560]` = `675,840 B`
/// + `predecessor_codebook` `[248320, 256]` = `65,556,480 B`
/// + `successor_codebook` `[248320, 256]` = `65,556,480 B`).
pub const DFLASH2_SELECTOR_MXFP8_BYTES: u64 = 131_788_800;
/// Active served MXFP8 DFlash2 weights (`26` MXFP8 weights+scales `446,054,400 B` +
/// `52` BF16 `k/v/conv2/norms` `85,465,600 B` + native MXFP8 `CandidateSelector` `131,788,800 B`).
pub const DFLASH2_SERVED_WEIGHT_BYTES: u64 = 663_308_800;
/// Sliced native MXFP8 target LM head (`106,304` physical rows x `2560 B` codes +
/// `106,304` x `80 B` UE8M0 scales + `106,299` x `4 B` LUT = `281,067,756 B`).
pub const DFLASH2_SLICED_HEAD_BYTES: u64 = 281_067_756;
/// Default DFlash2 sliding context window (`2048` tokens).
pub const DFLASH2_DEFAULT_SLIDING_WINDOW: u64 = 2048;
/// Default DFlash2 speculative block size (`8` tokens).
pub const DFLASH2_DEFAULT_BLOCK_SIZE: u64 = 8;

const _: () = assert!(DFLASH2_SELECTOR_MXFP8_BYTES == 675_840 + 65_556_480 + 65_556_480);
const _: () = assert!(
    DFLASH2_SERVED_WEIGHT_BYTES == 446_054_400 + 85_465_600 + DFLASH2_SELECTOR_MXFP8_BYTES
);
const _: () = assert!(
    DFLASH2_SLICED_HEAD_BYTES == 106_304 * 2560 + 106_304 * 80 + 106_299 * 4
);

// ---------------------------------------------------------------------------
// KV & PLE placement: single optimal serving path (`K8V4` + `HostRam`/HMM).
// ---------------------------------------------------------------------------

/// The single serving session KV layout: `K8V4` byte caches with per-position-per-layer
/// strides `512` (K FP8) + `4` (K scale) + `256` (V 4-bit) + `32` (V scale) = `804 B`,
/// `12 * 804 = 9,648 B/position`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvLayout {
    K8V4,
}

impl KvLayout {
    pub const fn label(self) -> &'static str {
        match self {
            KvLayout::K8V4 => "K8V4",
        }
    }

    /// Bytes per position **per QSA layer**, including the scale planes (`804 B`).
    pub const fn per_layer_per_position(self, g: &Geometry) -> u64 {
        let elems = g.kv_heads * g.head_dim; // 2 x 256 = 512 elements per layer per position
        match self {
            KvLayout::K8V4 => elems + elems / 128 + elems / 2 + elems / 16,
        }
    }

    /// Bytes per position for the whole trunk: `12` QSA layers (`9,648 B/position`).
    pub const fn bytes_per_position(self, g: &Geometry) -> u64 {
        g.qsa_layers * self.per_layer_per_position(g)
    }
}

/// Where the `28.8 GB` PLE n-gram table lives: `HostRam` / HMM ONLY (`0 B` in VRAM, G-PLE).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlePlacement {
    /// Table stays in host RAM / HMM (`PleResidency::Hmm`), `0 B` VRAM.
    HostRam,
}

// ---------------------------------------------------------------------------
// Per-session state and fixed allocator scratch, derived from geometry.
// ---------------------------------------------------------------------------

/// GDN recurrent state: BF16 (`u16`) `[128,128]` per value head, `36` layers = `56,623,104 B`.
pub const fn gdn_state_bytes(g: &Geometry) -> u64 {
    g.gdn_layers * 48 * 128 * 128 * 2
}
/// GDN conv history: `GDN_LAYERS * 3 * 10240` f32 = `4,423,680 B`.
pub const fn gdn_hist_bytes(g: &Geometry) -> u64 {
    g.gdn_layers * (GDN_CONV_WIDTH - 1) * g.hidden * g.hc_count * 4
}
/// PLE conv history: `9 * 10240` f32 = `368,640 B`.
pub const fn ple_state_bytes(g: &Geometry) -> u64 {
    PLE_CONV_TAPS * g.hidden * g.hc_count * 4
}
/// **`61,415,424 B/session`** (`~61.42 MB`): BF16 GDN state + conv history + PLE state.
pub const fn session_state_bytes(g: &Geometry) -> u64 {
    gdn_state_bytes(g) + gdn_hist_bytes(g) + ple_state_bytes(g)
}
/// QSA index keys: FP8, `12` layers x `1` shared K head x `128` dims, pooled every `4` tokens
/// = `384 B/position` = `0.1007 GB/session` at `262,144`.
pub const fn index_bytes_per_position(g: &Geometry) -> u64 {
    g.qsa_layers * g.indexer_kv_heads * g.indexer_head_dim / g.indexer_compress
}
/// Verify snapshot ring: `VERIFY_PAD_MAX` copies of the PLE conv history (`d_ple_ring`,
/// **`5,898,240 B`**).
pub const fn verify_ring_bytes(g: &Geometry) -> u64 {
    VERIFY_PAD_MAX * ple_state_bytes(g)
}

/// Lifetime-aliased Wide-`W` `PrefillArena` VRAM footprint (`WIDE_W_ABI_CONTRACT.md` §1.2).
///
/// Derived field-by-field from geometry: Slab A core persistent buffers + Slab B
/// barrier-separated 5-phase union (`max(QSA, GDN, MoE)`) + Aux. At `FLASH_NEXT` and
/// `wide_w = 2048` (`PREFILL_ARENA_CHUNK_MAX`), evaluates exactly to
/// [`PREFILL_ARENA_BYTES`] (`493,813,248 B`).
pub const fn prefill_arena_scratch_bytes(g: &Geometry, wide_w: u64) -> u64 {
    let w = if wide_w > 1 { wide_w } else { 1 };
    let hc = g.hidden * g.hc_count; // 10_240
    let q = g.q_heads * g.head_dim; // 6_144
    let kv = g.kv_heads * g.head_dim; // 512
    let e = g.experts_per_tok; // 10
    let i = g.moe_intermediate; // 640

    // Slab A: res (4*hc) + cur (4*hidden) + cur_e4m3 (hidden) + cur_sc (hidden/32)
    //       + branch_out (4*hidden) + inject (16) + toks/last (8) = 64,104 B/tok.
    let slab_a = w * (4 * hc + 8 * g.hidden + g.hidden + g.hidden / 32 + 16 + 8);

    // Slab B3 (QSA): per-token Q/K/V/indexer buffers + 82 MiB fixed L2-windowed scores & radix.
    let slab_b_qsa = w
        * (4 * (2 * q)
            + 4 * q
            + q
            + q / 32
            + 3 * 4 * kv
            + 4 * 512
            + 4 * 128
            + 512
            + 4 * 512
            + 4)
        + (64 + 16 + 2) * 1024 * 1024;

    // Slab B4 (GDN): qkv/z/conv/gdn_out/e4m3/sc/scalars + 4-row halo + WY chunks (48*40 KiB/chunk).
    let slab_b_gdn = w * (4 * hc + 4 * q + 4 * hc + 4 * q + q + q / 32 + 4 * 4 * 48)
        + 4 * 4 * hc
        + w.div_ceil(64) * 48 * 40_960;

    // Slab B5 (MoE): routing + shared + compact 1x a4/asc + grouped a4d/ascd + spk=1 dk1 + mu_csr.
    let slab_b_moe = w
        * (2 * 4 * e
            + 4 * g.experts
            + 4 * g.hidden
            + 3 * 4 * i
            + i
            + i / 32
            + 4
            + (g.hidden / 64) * 36
            + e * (i / 64) * 36
            + 4 * e * g.hidden)
        + 65_536;

    let slab_b_qg = if slab_b_qsa > slab_b_gdn { slab_b_qsa } else { slab_b_gdn };
    let slab_b = if slab_b_qg > slab_b_moe { slab_b_qg } else { slab_b_moe };

    // Aux: d_ple_raw[2] + tok/pos banks + pre_sub_bar + batch_row_meta[2]/part + idx_tail_state
    // + ple_hist_alt + verify_logits[8] + head-tap gate[16].
    let aux = w * (2 * 1_440 + 2 * 12)
        + 24_576
        + 2_560
        + 46_080
        + 1_843_200
        + 8 * g.vocab * 4
        + 16 * hc * 4;

    slab_a + slab_b + aux
}

const _: () = assert!(
    prefill_arena_scratch_bytes(&crate::FLASH_NEXT, PREFILL_ARENA_CHUNK_MAX)
        == PREFILL_ARENA_BYTES
);

/// Pinned host staging: PLE ring + Wide-`W` token/position banks + step.
pub const fn pinned_staging_bytes(g: &Geometry) -> u64 {
    pinned_staging_bytes_with_ring(g, PLE_STAGE_RING, PREFILL_ARENA_CHUNK_MAX)
}

/// Pinned host staging with explicit ring size and chunk width.
pub const fn pinned_staging_bytes_with_ring(g: &Geometry, ring_size: u64, chunk_size: u64) -> u64 {
    ring_size * g.hidden * 4 + chunk_size * 4 + chunk_size * 2 * 4 + 2 * 4 * 4 + 4
}

/// Host-side norm vectors kept as `Vec<f32>`.
pub const fn host_norm_bytes(g: &Geometry) -> u64 {
    g.qsa_layers * g.head_dim * 4 * 2 + g.gdn_layers * 48 * 4 * 2
}

/// Host RAM allocated by a pre-sized `CopyIndex::with_capacity(max_ctx)`:
/// `ctx + prev_occ + prev_ngram` (`3 * 4 * max_ctx`) + `head_table` (`next_pow2(2 * max_ctx) * 8`)
/// + `ngram_head` (`next_pow2(max_ctx.clamp(64, 262_144)) * 4`).
pub fn copy_index_bytes_per_session(max_ctx: u64) -> usize {
    let ctx = max_ctx as usize;
    let vecs = ctx.saturating_mul(12);
    let head_cap = ctx.saturating_mul(2).max(64).next_power_of_two();
    let ngram_cap = ctx.clamp(64, 262_144).next_power_of_two();
    vecs.saturating_add(head_cap.saturating_mul(8))
        .saturating_add(ngram_cap.saturating_mul(4))
}

/// Host RAM for `CopyIndex` across `n` sessions at `max_ctx`, capping `1M`-class
/// allocations at `MAX_ACTIVE_1M_COPY_INDEX_SLOTS` (`<= 2`) per `p4_14` §7.5.
pub fn copy_index_host_bytes_for_pool(max_ctx: u64, n: u64) -> usize {
    let effective_slots = if max_ctx > crate::yarn::DEFAULT_CONTEXT_LEN {
        n.min(MAX_ACTIVE_1M_COPY_INDEX_SLOTS)
    } else {
        n
    };
    copy_index_bytes_per_session(max_ctx).saturating_mul(effective_slots as usize)
}

// ---------------------------------------------------------------------------
// Census — populated by measurement, one field per upload category.
// ---------------------------------------------------------------------------

/// The loader's per-family uploaded byte totals (R6 `ByteCensus::family_bytes`).
/// PLE table bytes are strictly host-resident (`ple_table_host`); `mtp.*` is retired.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoaderFamilies {
    pub experts_nvfp4: u64,
    pub embed_head: u64,
    pub hc_head: u64,
    pub hc_layer: u64,
    pub router: u64,
    pub shared_expert: u64,
    pub gdn: u64,
    pub qsa: u64,
    pub ple_proj: u64,
    pub ple_params: u64,
    pub ple_table_host: u64,
    pub dflash2_weights: u64,
    pub visual: u64,
    pub other: u64,
}

/// Bytes uploaded per category for the single optimal Wave-8 serving path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Census {
    /// Routed expert tiers: `weight_tiled` + `scale_tiled`, `48 x 512 x 3`, NVFP4 g16.
    pub experts: u64,
    /// Per-expert global `weight_scale_2` uploaded as f32 `[48*3][512]`.
    pub expert_wscale: u64,
    /// Dense language-model uploads **including embed_tokens**: MXFP8 trunk, 97 MXFP8 HC mixers,
    /// router, norms, indexer.
    pub dense_lm: u64,
    /// Native MXFP8 `lm_head.weight` (`F8_E4M3`) + `lm_head.weight_scale` (`UE8M0/32`).
    pub lm_head: u64,
    /// PLE key/value projections, norms and conv — not the table.
    pub ple_projs: u64,
    /// The n-gram table: `128` shards, `4.5 bpw`. Strictly host RAM / HMM (`0 B` in VRAM).
    pub ple_table: u64,
    /// Native MXFP8 DFlash2 drafter + native MXFP8 sliced target LM head.
    pub dflash2_weights: u64,
    /// Verify snapshot ring (`d_ple_ring`, `VERIFY_PAD_MAX` rows).
    pub verify_rings: u64,
    /// Device prefill/decode scratch (`PrefillArena` at Wide-`W = 2048`).
    pub staging_device: u64,
    /// Pinned host staging rings.
    pub staging_host: u64,
    /// Host norm vectors.
    pub host_norms: u64,
    /// Vision tower (`0 B` on text-only boot).
    pub vision: u64,
}

impl Census {
    pub const fn zero() -> Self {
        Self {
            experts: 0,
            expert_wscale: 0,
            dense_lm: 0,
            lm_head: 0,
            ple_projs: 0,
            ple_table: 0,
            dflash2_weights: 0,
            verify_rings: 0,
            staging_device: 0,
            staging_host: 0,
            host_norms: 0,
            vision: 0,
        }
    }

    /// The measured Wave-8 optimal serving census for `DevelopingDad-opt-v1.aksie`
    /// (`head_fp8 = true`, `hc_fp8 = true`, `MXFP8` trunk, `NVFP4` experts, `0` `mtp.*`,
    /// native `MXFP8` DFlash2 + sliced head, Wide-`W = 2048` `PrefillArena`).
    pub const fn serving(g: &Geometry) -> Self {
        Self {
            // census:experts_nvfp4@aksie_loader.rs — 3*(20,132,659,200 + 2,516,582,400)
            experts: 67_947_724_800,
            // census:experts_nvfp4@aksie_loader.rs (tier_wscale) — 48*3*512 f32
            expert_wscale: g.layers * 3 * g.experts * 4,
            // census:dense_lm@aksie_loader.rs — MXFP8 trunk + 97 MXFP8 HC mixers + embed_tokens
            // (pristine 5,713,821,440 B minus 615,833,600 B HC BF16->MXFP8 savings)
            dense_lm: 5_097_987_840,
            // census:embed_head@aksie_loader.rs — native MXFP8 lm_head (635,699,200 + 19,865,600)
            lm_head: 655_564_800,
            // census:ple_proj@aksie_loader.rs — key 52,428,800 + value 13,107,200 + norms + conv
            ple_projs: 65_740_800,
            // census:ple_table@aksie_loader.rs — 128 shards x (80 + 10) B x 2,500,012 rows + params
            ple_table: crate::PLE_TABLE_BYTES,
            // census:dflash2@dflash2_runtime.rs — MXFP8 DFlash2 + CandidateSelector (663,308,800) +
            // MXFP8 sliced target LM head (281,067,756)
            dflash2_weights: DFLASH2_SERVED_WEIGHT_BYTES + DFLASH2_SLICED_HEAD_BYTES,
            // census:rings@native_engine.rs — d_ple_ring
            verify_rings: verify_ring_bytes(g),
            // derived:prefill_arena@native_engine.rs — Wide-W 2048 PrefillArena (493,813,248 B)
            staging_device: prefill_arena_scratch_bytes(g, PREFILL_ARENA_CHUNK_MAX),
            // derived:pinned@native_engine.rs
            staging_host: pinned_staging_bytes(g),
            // derived:host_norms@native_engine.rs
            host_norms: host_norm_bytes(g),
            // census:visual@aksie_loader.rs — text loader does not upload model.visual.*
            vision: 0,
        }
    }

    /// Bridge from the loader's per-family byte census (`ByteCensus` -> `Census`).
    pub const fn from_loader(f: &LoaderFamilies, g: &Geometry) -> Self {
        Self {
            experts: f.experts_nvfp4,
            // loader charges tier_wscale inside experts_nvfp4; do not double-count
            expert_wscale: 0,
            dense_lm: f.embed_head
                + f.hc_head
                + f.hc_layer
                + f.router
                + f.shared_expert
                + f.gdn
                + f.qsa
                + f.other,
            lm_head: 0,
            ple_projs: f.ple_proj,
            ple_table: f.ple_table_host,
            dflash2_weights: f.dflash2_weights,
            verify_rings: verify_ring_bytes(g),
            staging_device: prefill_arena_scratch_bytes(g, PREFILL_ARENA_CHUNK_MAX),
            staging_host: pinned_staging_bytes(g),
            host_norms: host_norm_bytes(g) + f.ple_params,
            vision: 0,
        }
    }

    /// Measure the weight categories straight off a `.aksie` container's tensor table
    /// (host-only: mmap + metadata JSON, **no GPU**). Refuses containers that still carry
    /// retired `mtp.*` tensors.
    pub fn from_container(path: &Path, g: &Geometry) -> Result<Self> {
        let reader = crate::container::AksieReader::open(path)?;
        let mut c = Self::zero();
        for (name, d) in reader.metadata.tensors.iter() {
            let b = d.size;
            if name.starts_with("mtp.") {
                bail!(
                    "container {} contains retired mtp.* tensor `{name}`; repack with `aks-repack opt-aksie`",
                    path.display()
                );
            } else if name.contains(".mlp.experts.") {
                if name.ends_with(".weight_tiled") || name.ends_with(".scale_tiled") {
                    c.experts += b;
                }
            } else if name.contains("ple_embedding") {
                c.ple_table += b;
            } else if name.contains(".ple.") {
                c.ple_projs += b;
            } else if name.starts_with("lm_head") {
                c.lm_head += b;
            } else if name.starts_with("model.visual") {
                // Present in container, not uploaded by text loader.
            } else if name.starts_with("model.language_model") {
                c.dense_lm += b;
            }
        }
        c.expert_wscale = g.layers * 3 * g.experts * 4;
        c.dflash2_weights = DFLASH2_SERVED_WEIGHT_BYTES + DFLASH2_SLICED_HEAD_BYTES;
        c.verify_rings = verify_ring_bytes(g);
        c.staging_device = prefill_arena_scratch_bytes(g, PREFILL_ARENA_CHUNK_MAX);
        c.staging_host = pinned_staging_bytes(g);
        c.host_norms = host_norm_bytes(g);
        c.vision = 0;
        Ok(c)
    }

    /// Override `staging_device` (e.g. from allocator runtime sizing).
    pub const fn with_staging_device(mut self, staging_device: u64) -> Self {
        self.staging_device = staging_device;
        self
    }

    /// Target non-PLE weight bytes uploaded from the `.aksie` container (`73,767,313,152 B`).
    pub const fn non_ple_bytes(&self) -> u64 {
        self.experts + self.expert_wscale + self.dense_lm + self.lm_head + self.ple_projs
    }

    /// Total fixed VRAM weight & scratch bytes independent of session count
    /// (`PLE` is strictly host-resident and contributes `0 B` to VRAM).
    pub const fn weight_bytes(&self) -> u64 {
        self.non_ple_bytes()
            + self.dflash2_weights
            + self.verify_rings
            + self.staging_device
            + self.vision
    }
}

// ---------------------------------------------------------------------------
// Serving configuration — single optimal Wave-8 path.
// ---------------------------------------------------------------------------

/// The serving configuration capacity is priced against (`K8V4` KV, `HostRam`/HMM PLE,
/// `MTP = off`, worst-case `cslot = max_ctx`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServingCfg {
    pub kv: KvLayout,
    pub ple: PlePlacement,
    pub context_tokens: u64,
    /// Verify ring allocated (`AKS_SPEC` / DFlash2 speculative verify on).
    pub verify_rings: bool,
    pub vision: bool,
    pub reserve_bytes: u64,
    pub card_bytes: u64,
    pub host_ram_bytes: u64,
    pub host_free_min_bytes: u64,
}

impl Default for ServingCfg {
    /// Single optimal Wave-8 serving path: `K8V4` session KV, `HostRam`/HMM PLE, `262,144`
    /// default context window, verify ring on, `>= 8 GB` VRAM reserve, `>= 6 GB` host reserve.
    fn default() -> Self {
        Self {
            kv: KvLayout::K8V4,
            ple: PlePlacement::HostRam,
            context_tokens: crate::yarn::DEFAULT_CONTEXT_LEN,
            verify_rings: true,
            vision: false,
            reserve_bytes: MIN_RESERVE_BYTES,
            card_bytes: CARD_BYTES,
            host_ram_bytes: HOST_RAM_BYTES,
            host_free_min_bytes: MIN_HOST_FREE_BYTES,
        }
    }
}

/// The allocator's resolved boot rules for the single optimal path (`K8V4`, `HostRam` PLE,
/// `MTP = off`).
#[derive(Debug, Clone, Copy)]
pub struct AllocatorRules {
    pub max_ctx: usize,
    pub spec_on: bool,
}

impl ServingCfg {
    /// Named constructor for the canonical `K8V4` serving configuration (identical to `Default`).
    pub fn k8v4() -> Self {
        Self::default()
    }

    pub fn from_allocator(r: &AllocatorRules) -> Self {
        Self {
            context_tokens: r.max_ctx as u64,
            verify_rings: r.spec_on,
            ..Self::default()
        }
    }

    /// Per-session VRAM bytes: `K8V4` KV + FP8 index + GDN/conv/PLE state.
    pub const fn per_session_bytes(&self, g: &Geometry) -> u64 {
        self.kv.bytes_per_position(g) * self.context_tokens
            + index_bytes_per_position(g) * self.context_tokens
            + session_state_bytes(g)
    }
}

// ---------------------------------------------------------------------------
// C09 arena width and placement rule for >= 5 concurrent requests.
// ---------------------------------------------------------------------------

/// The C09 KV arena: `9,648 B/pos * 262,144 pos = 2,529,165,312 B` charged == allocated.
pub const C09_ARENA_BYTES: u64 = 2_529_165_312;
/// `K8V4` session KV bytes per position: `12` QSA layers x `804 B` = `9,648`.
pub const C09_ARENA_B_PER_POS_K8V4: u64 = 9_648;
/// Default serving window: `262,144` positions (`cslot = max_ctx`).
pub const C09_ARENA_WINDOW: u64 = crate::yarn::DEFAULT_CONTEXT_LEN;
/// Minimum concurrent session floor (`>= 5` concurrent requests).
pub const MIN_CONCURRENT_SESSIONS: u64 = 5;

const _: () = assert!(C09_ARENA_B_PER_POS_K8V4 == KvLayout::K8V4.bytes_per_position(&crate::FLASH_NEXT));
const _: () = assert!(C09_ARENA_B_PER_POS_K8V4 * C09_ARENA_WINDOW == C09_ARENA_BYTES);
const _: () = assert!(C09_ARENA_WINDOW == 262_144);
const _: () = assert!(MIN_CONCURRENT_SESSIONS >= 5);

// Compile-time pins for the Wave-8 `DevelopingDad-opt-v1.aksie` single-path VRAM budget.
const SERVING_REF: Census = Census::serving(&crate::FLASH_NEXT);
const PER_SESS_262K: u64 =
    C09_ARENA_BYTES + index_bytes_per_position(&crate::FLASH_NEXT) * C09_ARENA_WINDOW
        + session_state_bytes(&crate::FLASH_NEXT);
const _: () = assert!(SERVING_REF.non_ple_bytes() == 73_767_313_152);
const _: () = assert!(SERVING_REF.dflash2_weights == 944_376_556);
const _: () = assert!(SERVING_REF.verify_rings == 5_898_240);
const _: () = assert!(SERVING_REF.staging_device == 493_813_248);
const _: () = assert!(SERVING_REF.weight_bytes() == 75_211_401_196);
const _: () = assert!(PER_SESS_262K == 2_691_244_032);
const _: () = assert!(SERVING_REF.weight_bytes() + 7 * PER_SESS_262K + MIN_RESERVE_BYTES <= CARD_BYTES);
const _: () = assert!(SERVING_REF.weight_bytes() + 8 * PER_SESS_262K + MIN_RESERVE_BYTES > CARD_BYTES);

/// How the `262,144`-position KV arenas are assigned to live seats: one whole arena per seat,
/// routed by session affinity (no window slicing).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaPlacement {
    ExclusiveArenaByAffinity,
}

impl ArenaPlacement {
    pub const fn window_positions(self) -> u64 {
        match self {
            ArenaPlacement::ExclusiveArenaByAffinity => C09_ARENA_WINDOW,
        }
    }

    pub const fn arenas_charged(self, n: u64) -> u64 {
        match self {
            ArenaPlacement::ExclusiveArenaByAffinity => n,
        }
    }
}

pub const fn arena_placement_for(_cfg: &ServingCfg) -> ArenaPlacement {
    ArenaPlacement::ExclusiveArenaByAffinity
}

pub const fn arena_bytes_per_seat(g: &Geometry, cfg: &ServingCfg) -> u64 {
    cfg.kv.bytes_per_position(g) * cfg.context_tokens
}

pub struct PlacementDecision {
    pub n: u64,
    pub placement: ArenaPlacement,
    pub arena_per_seat_bytes: u64,
    pub arenas_charged: u64,
    pub device_bytes: u64,
    pub headroom_bytes: i64,
    pub reserve_bytes: u64,
    pub admitted: bool,
}

impl PlacementDecision {
    pub fn render(&self) -> String {
        format!(
            "[capacity] n={} {}: arena/seat {} B x {} arenas ({:?}) device {} B headroom {} B reserve {} B",
            self.n,
            if self.admitted { "ADMIT" } else { "REFUSE" },
            self.arena_per_seat_bytes,
            self.arenas_charged,
            self.placement,
            self.device_bytes,
            self.headroom_bytes,
            self.reserve_bytes,
        )
    }
}

pub fn placement_decision(c: &Census, cfg: &ServingCfg, g: &Geometry, n: u64) -> PlacementDecision {
    let fp = footprint_with(c, cfg, n, g);
    let p = arena_placement_for(cfg);
    PlacementDecision {
        n,
        placement: p,
        arena_per_seat_bytes: arena_bytes_per_seat(g, cfg),
        arenas_charged: p.arenas_charged(n),
        device_bytes: fp.device_bytes,
        headroom_bytes: fp.headroom_bytes,
        reserve_bytes: fp.reserve_bytes,
        admitted: fp.admitted,
    }
}

// ---------------------------------------------------------------------------
// Footprint — attributed lines, device and host.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Kind {
    /// A charged allocation.
    Alloc,
    /// The declared reserve: committed, not allocated.
    Reserve,
}

/// One attributed line carrying a static provenance tag (`census:`, `derived:`, `geometry:`, `rule:`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Line {
    pub label: &'static str,
    pub bytes: u64,
    pub source: &'static str,
    pub kind: Kind,
    /// True when the line scales with the session count.
    pub per_session: bool,
}

impl Line {
    pub fn gb(&self) -> f64 {
        self.bytes as f64 / 1e9
    }
}

/// The full attributed arithmetic for `n` sessions, plus the host ledger.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Footprint {
    pub n: u64,
    pub cfg: ServingCfg,
    pub device: Vec<Line>,
    pub host: Vec<Line>,
    /// Sum of the device `Alloc` lines (reserve excluded).
    pub device_bytes: u64,
    /// Sum of the container/allocator `host` `Alloc` lines (`ple_table + pinned_staging + host_norms`).
    pub host_bytes: u64,
    /// Shared `PrefillPingPongStaging` pinned host bytes.
    pub prefill_ping_pong_bytes: usize,
    /// Steady-state fixed process RSS (`AksieMetadata`, CUDA UVM/driver, BPE, Tokio).
    pub fixed_process_rss_bytes: usize,
    /// Host `CopyIndex` allocation bytes across active slots.
    pub copy_index_host_bytes: usize,
    /// Host-RAM prefix cache hard cap (`AKS_PREFIX_LRU_MB`, default `2048 MiB`).
    pub prefix_cache_host_bytes: usize,
    /// Worst-case HTTP/JSON/tokenizer/SSE host buffer budget.
    pub http_host_budget_bytes: usize,
    /// Full host physical RAM commitment.
    pub host_total_bytes: u64,
    pub reserve_bytes: u64,
    pub card_bytes: u64,
    /// `card_bytes - device_bytes` (may be negative).
    pub headroom_bytes: i64,
    /// `host_ram_bytes - host_total_bytes` (full runtime host headroom).
    pub host_headroom_bytes: i64,
    pub vram_ok: bool,
    pub host_ok: bool,
    pub admitted: bool,
}

impl Footprint {
    pub fn line(&self, label: &str) -> Option<&Line> {
        self.device.iter().chain(self.host.iter()).find(|l| l.label == label)
    }

    pub fn device_line(&self, label: &str) -> u64 {
        self.device.iter().find(|l| l.label == label).map(|l| l.bytes).unwrap_or(0)
    }

    /// Baseline resident host RAM comparable directly to `VmRSS + ple_table_bytes`.
    pub fn host_baseline_resident_bytes(&self) -> u64 {
        self.host_bytes
            + self.prefill_ping_pong_bytes as u64
            + self.fixed_process_rss_bytes as u64
    }

    /// Line-by-line printable arithmetic, weights -> per-session -> extras -> reserve -> verdict.
    pub fn render(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "[capacity] n={} kv={} ple={:?} ctx={} card={:.2} GB reserve={:.2} GB\n",
            self.n,
            self.cfg.kv.label(),
            self.cfg.ple,
            self.cfg.context_tokens,
            self.card_bytes as f64 / 1e9,
            self.reserve_bytes as f64 / 1e9,
        ));
        for l in &self.device {
            s.push_str(&format!(
                "  VRAM {:<18} {:>14} B  {:>8.3} GB  {}{}\n",
                l.label,
                l.bytes,
                l.gb(),
                l.source,
                if l.per_session { format!("  (x{} sessions)", self.n) } else { String::new() },
            ));
        }
        s.push_str(&format!(
            "  VRAM {:<18} {:>14} B  {:>8.3} GB  sum of allocations\n",
            "TOTAL", self.device_bytes, self.device_bytes as f64 / 1e9
        ));
        s.push_str(&format!(
            "  VRAM {:<18} {:>14} B  {:>8.3} GB  card - TOTAL\n",
            "headroom", self.headroom_bytes, self.headroom_bytes as f64 / 1e9
        ));
        for l in &self.host {
            s.push_str(&format!(
                "  HOST {:<18} {:>14} B  {:>8.3} GB  {}\n",
                l.label, l.bytes, l.gb(), l.source
            ));
        }
        s.push_str(&format!(
            "  HOST {:<18} {:>14} B  {:>8.3} GB  derived:ping_pong+rss+copy_idx+prefix_lru+http\n",
            "RUNTIME_EXTRAS",
            self.host_total_bytes.saturating_sub(self.host_bytes),
            self.host_total_bytes.saturating_sub(self.host_bytes) as f64 / 1e9,
        ));
        s.push_str(&format!(
            "  HOST {:<18} {:>14} B  {:>8.3} GB  free {:.3} GB (min {:.2} GB)\n",
            "TOTAL",
            self.host_total_bytes,
            self.host_total_bytes as f64 / 1e9,
            self.host_headroom_bytes as f64 / 1e9,
            self.cfg.host_free_min_bytes as f64 / 1e9,
        ));
        s.push_str(&format!(
            "  verdict: {} (VRAM {}, host {})\n",
            if self.admitted { "ADMITTED" } else { "REFUSED" },
            if self.vram_ok { "ok" } else { "over" },
            if self.host_ok { "ok" } else { "over" },
        ));
        s
    }

    pub fn refusal(&self) -> String {
        format!(
            "capacity refused: {} sessions need {:.3} GB of {:.3} GB (headroom {:.3} GB, \
             reserve {:.3} GB); host {:.3} GB of {:.3} GB\n{}",
            self.n,
            self.device_bytes as f64 / 1e9,
            self.card_bytes as f64 / 1e9,
            self.headroom_bytes as f64 / 1e9,
            self.reserve_bytes as f64 / 1e9,
            self.host_total_bytes as f64 / 1e9,
            self.cfg.host_ram_bytes as f64 / 1e9,
            self.render(),
        )
    }

    /// Charges the allocator must reproduce (`Ledger::reconcile` against `mem_get_info`).
    pub fn expected_ledger(&self) -> Ledger {
        let mut l = Ledger::new();
        for line in &self.device {
            if line.kind == Kind::Alloc {
                l.charge(line.label, line.bytes, line.source);
            }
        }
        for line in &self.host {
            if line.kind == Kind::Alloc {
                l.charge_host(line.label, line.bytes, line.source);
            }
        }
        l
    }
}

/// The attributed footprint of `n` sessions on the single Wave-8 optimal serving path.
pub fn footprint(c: &Census, cfg: &ServingCfg, n: u64) -> Footprint {
    footprint_with(c, cfg, n, &crate::FLASH_NEXT)
}

/// As [`footprint`], for an explicit geometry.
pub fn footprint_with(c: &Census, cfg: &ServingCfg, n: u64, g: &Geometry) -> Footprint {
    let ctx = cfg.context_tokens;
    let mut device: Vec<Line> = Vec::with_capacity(12);
    let mut host: Vec<Line> = Vec::with_capacity(4);

    // --- weights, one line per upload category ---
    device.push(Line {
        label: "experts",
        bytes: c.experts,
        source: "census:experts_nvfp4@aksie_loader.rs (ByteCensus, weight_tiled+scale_tiled)",
        kind: Kind::Alloc,
        per_session: false,
    });
    device.push(Line {
        label: "expert_wscale",
        bytes: c.expert_wscale,
        source: "census:experts_nvfp4@aksie_loader.rs (tier_wscale f32)",
        kind: Kind::Alloc,
        per_session: false,
    });
    device.push(Line {
        label: "dense_lm",
        bytes: c.dense_lm,
        source: "census:dense_lm@aksie_loader.rs (MXFP8 trunk + 97 MXFP8 HC + embed + router + norms)",
        kind: Kind::Alloc,
        per_session: false,
    });
    device.push(Line {
        label: "lm_head",
        bytes: c.lm_head,
        source: "census:embed_head@aksie_loader.rs (native MXFP8 lm_head + weight_scale)",
        kind: Kind::Alloc,
        per_session: false,
    });
    device.push(Line {
        label: "ple_projs",
        bytes: c.ple_projs,
        source: "census:ple_proj@aksie_loader.rs (key/value/norms/conv)",
        kind: Kind::Alloc,
        per_session: false,
    });
    device.push(Line {
        label: "dflash2_weights",
        bytes: c.dflash2_weights,
        source: "census:dflash2@dflash2_runtime.rs (MXFP8 DFlash2 + MXFP8 sliced target head)",
        kind: Kind::Alloc,
        per_session: false,
    });
    // G-PLE: table lives strictly in host RAM / HMM, 0 B in VRAM.
    host.push(Line {
        label: "ple_table",
        bytes: c.ple_table,
        source: "census:ple_table@aksie_loader.rs (PleResidency::Hmm host resident, 0 B VRAM)",
        kind: Kind::Alloc,
        per_session: false,
    });
    if cfg.vision {
        device.push(Line {
            label: "vision",
            bytes: c.vision,
            source: "census:visual@aksie_loader.rs (vision tower)",
            kind: Kind::Alloc,
            per_session: false,
        });
    }

    // --- per-session pools (K8V4 + FP8 index + GDN/conv/PLE state) ---
    device.push(Line {
        label: "kv",
        bytes: cfg.kv.bytes_per_position(g) * ctx * n,
        source: "geometry:kv_k8v4@native_engine.rs (12*(512+4+256+32) = 9648 B/pos)",
        kind: Kind::Alloc,
        per_session: true,
    });
    device.push(Line {
        label: "index",
        bytes: index_bytes_per_position(g) * ctx * n,
        source: "geometry:index@core/lib.rs (FP8 12*1*128/4 = 384 B/pos)",
        kind: Kind::Alloc,
        per_session: true,
    });
    device.push(Line {
        label: "state",
        bytes: session_state_bytes(g) * n,
        source: "geometry:state@native_engine.rs (gdn bf16 56.62 MB + hist 4.42 MB + ple 0.37 MB)",
        kind: Kind::Alloc,
        per_session: true,
    });

    // --- fixed extras ---
    if cfg.verify_rings {
        device.push(Line {
            label: "rings",
            bytes: c.verify_rings,
            source: "census:rings@native_engine.rs (VERIFY_PAD_MAX 16 x ple_state)",
            kind: Kind::Alloc,
            per_session: false,
        });
    }
    device.push(Line {
        label: "staging",
        bytes: c.staging_device,
        source: "derived:prefill_arena@native_engine.rs (Wide-W 2048 PrefillArena)",
        kind: Kind::Alloc,
        per_session: false,
    });
    device.push(Line {
        label: "reserve",
        bytes: cfg.reserve_bytes,
        source: "rule:reserve>=get(capacity.reserve_bytes)#R11 (G-CAP)",
        kind: Kind::Reserve,
        per_session: false,
    });

    // --- host ledger ---
    host.push(Line {
        label: "pinned_staging",
        bytes: c.staging_host,
        source: "derived:pinned@native_engine.rs (ple_stage/tok_bank_stage/pos_bank_stage/step_stage)",
        kind: Kind::Alloc,
        per_session: false,
    });
    host.push(Line {
        label: "host_norms",
        bytes: c.host_norms,
        source: "derived:host_norms@native_engine.rs (host_q_norm/host_k_norm/host_a_log/host_dt_bias)",
        kind: Kind::Alloc,
        per_session: false,
    });
    host.push(Line {
        label: "host_free_min",
        bytes: cfg.host_free_min_bytes,
        source: "rule:host_free>=get(capacity.host_free_min_bytes)#R11 (G-CAP)",
        kind: Kind::Reserve,
        per_session: false,
    });

    let device_bytes: u64 = device.iter().filter(|l| l.kind == Kind::Alloc).map(|l| l.bytes).sum();
    let host_bytes: u64 = host.iter().filter(|l| l.kind == Kind::Alloc).map(|l| l.bytes).sum();
    let prefill_ping_pong_bytes = PREFILL_PING_PONG_PINNED_BYTES;
    let fixed_process_rss_bytes = FIXED_PROCESS_RSS_BYTES;
    let copy_index_host_bytes = if n == 0 {
        0
    } else {
        copy_index_host_bytes_for_pool(ctx, n)
    };
    let prefix_cache_host_bytes = if n == 0 { 0 } else { DEFAULT_PREFIX_CACHE_HOST_BYTES };
    let http_host_budget_bytes = if n == 0 { 0 } else { DEFAULT_HTTP_HOST_BUDGET_BYTES };
    let host_total_bytes = host_bytes
        + prefill_ping_pong_bytes as u64
        + fixed_process_rss_bytes as u64
        + copy_index_host_bytes as u64
        + prefix_cache_host_bytes as u64
        + http_host_budget_bytes as u64;
    let headroom_bytes = cfg.card_bytes as i64 - device_bytes as i64;
    let host_headroom_bytes = cfg.host_ram_bytes as i64 - host_total_bytes as i64;
    let vram_ok = headroom_bytes >= cfg.reserve_bytes as i64;
    let host_ok = host_headroom_bytes >= cfg.host_free_min_bytes as i64;

    Footprint {
        n,
        cfg: *cfg,
        device,
        host,
        device_bytes,
        host_bytes,
        prefill_ping_pong_bytes,
        fixed_process_rss_bytes,
        copy_index_host_bytes,
        prefix_cache_host_bytes,
        http_host_budget_bytes,
        host_total_bytes,
        reserve_bytes: cfg.reserve_bytes,
        card_bytes: cfg.card_bytes,
        headroom_bytes,
        host_headroom_bytes,
        vram_ok,
        host_ok,
        admitted: vram_ok && host_ok,
    }
}

/// **The one ceiling.** Largest session count admitted with both VRAM and host reserves intact.
pub fn ceiling(c: &Census, cfg: &ServingCfg) -> u64 {
    ceiling_with(c, cfg, &crate::FLASH_NEXT)
}

pub fn ceiling_with(c: &Census, cfg: &ServingCfg, g: &Geometry) -> u64 {
    let mut best = 0u64;
    for n in 1..=AGENTS_MAX.max(64) {
        if footprint_with(c, cfg, n, g).admitted {
            best = n;
        } else {
            break;
        }
    }
    best
}

/// The ceiling plus the arithmetic on both sides of it: `at` is admitted, `next` is refused.
pub struct CeilingReport {
    pub ceiling: u64,
    pub at: Footprint,
    pub next: Footprint,
}

pub fn ceiling_report(c: &Census, cfg: &ServingCfg) -> CeilingReport {
    let n = ceiling(c, cfg);
    CeilingReport {
        ceiling: n,
        at: footprint(c, cfg, n),
        next: footprint(c, cfg, n + 1),
    }
}

impl CeilingReport {
    pub fn render(&self) -> String {
        let mut s = format!(
            "[capacity] ceiling {} sessions (card {:.2} GB, reserve {:.2} GB)\n",
            self.ceiling,
            self.at.card_bytes as f64 / 1e9,
            self.at.reserve_bytes as f64 / 1e9,
        );
        s.push_str(&format!("--- last admitted (n={}) ---\n", self.ceiling));
        s.push_str(&self.at.render());
        s.push_str(&format!("--- first refused (n={}) ---\n", self.ceiling + 1));
        s.push_str(&self.next.render());
        s
    }
}

/// **Refuse before allocating.** Returns the footprint when `n` sessions fit, otherwise fails.
pub fn refuse_before_allocate(c: &Census, cfg: &ServingCfg, n: u64) -> Result<Footprint> {
    let fp = footprint(c, cfg, n);
    if !fp.admitted {
        let msg = fp.refusal();
        eprintln!("{msg}");
        bail!(
            "capacity: {} sessions do not fit ({:.3} GB needed, {:.3} GB headroom, {:.3} GB reserve)",
            n,
            fp.device_bytes as f64 / 1e9,
            fp.headroom_bytes as f64 / 1e9,
            fp.reserve_bytes as f64 / 1e9
        );
    }
    Ok(fp)
}

// ---------------------------------------------------------------------------
// Ledger — every allocation attributed to a label and a site.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Charge {
    pub label: String,
    pub bytes: u64,
    pub site: String,
}

#[derive(Debug, Clone, Default)]
pub struct Ledger {
    device: Vec<Charge>,
    host: Vec<Charge>,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn charge(&mut self, label: &str, bytes: u64, site: &str) -> &mut Self {
        self.device.push(Charge {
            label: label.to_string(),
            bytes,
            site: site.to_string(),
        });
        self
    }

    pub fn charge_host(&mut self, label: &str, bytes: u64, site: &str) -> &mut Self {
        self.host.push(Charge {
            label: label.to_string(),
            bytes,
            site: site.to_string(),
        });
        self
    }

    pub fn device(&self) -> &[Charge] {
        &self.device
    }
    pub fn host(&self) -> &[Charge] {
        &self.host
    }
    pub fn device_bytes(&self) -> u64 {
        self.device.iter().map(|c| c.bytes).sum()
    }
    pub fn host_bytes(&self) -> u64 {
        self.host.iter().map(|c| c.bytes).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.device.is_empty() && self.host.is_empty()
    }

    pub fn unattributed(&self, observed_device_bytes: u64) -> i64 {
        observed_device_bytes as i64 - self.device_bytes() as i64
    }

    pub fn reconcile(&self, observed_device_bytes: u64, observed_host_bytes: u64) -> Reconciliation {
        let charged = self.device_bytes();
        let unattributed = self.unattributed(observed_device_bytes);
        let tol = (observed_device_bytes as f64 * 0.01).max(1.0) as i64;
        Reconciliation {
            charged_device: charged,
            observed_device: observed_device_bytes,
            unattributed_device: unattributed,
            device_within_1pct: unattributed.abs() <= tol,
            charged_host: self.host_bytes(),
            observed_host: observed_host_bytes,
            unattributed_host: observed_host_bytes as i64 - self.host_bytes() as i64,
        }
    }

    pub fn diff(&self, planned: &Ledger) -> Vec<(String, u64, u64)> {
        let mut labels: Vec<&str> = planned.device().iter().map(|c| c.label.as_str()).collect();
        for c in self.device() {
            if !labels.contains(&c.label.as_str()) {
                labels.push(c.label.as_str());
            }
        }
        let mut out = Vec::new();
        for label in labels {
            let p: u64 = planned.device().iter().filter(|c| c.label == label).map(|c| c.bytes).sum();
            let a: u64 = self.device().iter().filter(|c| c.label == label).map(|c| c.bytes).sum();
            if p != a {
                out.push((label.to_string(), p, a));
            }
        }
        out
    }

    pub fn render(&self) -> String {
        let mut s = String::from("[ledger]\n");
        for c in &self.device {
            s.push_str(&format!("  VRAM {:<18} {:>14} B  {}\n", c.label, c.bytes, c.site));
        }
        s.push_str(&format!("  VRAM TOTAL {:>14} B\n", self.device_bytes()));
        for c in &self.host {
            s.push_str(&format!("  HOST {:<18} {:>14} B  {}\n", c.label, c.bytes, c.site));
        }
        s.push_str(&format!("  HOST TOTAL {:>14} B\n", self.host_bytes()));
        s
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reconciliation {
    pub charged_device: u64,
    pub observed_device: u64,
    pub unattributed_device: i64,
    pub device_within_1pct: bool,
    pub charged_host: u64,
    pub observed_host: u64,
    pub unattributed_host: i64,
}

impl Reconciliation {
    pub fn is_clean(&self) -> bool {
        self.device_within_1pct && self.unattributed_device == 0 && self.unattributed_host == 0
    }
}

// ---------------------------------------------------------------------------
// M7 Host memory / swap guard (`MemAvailable >= 6 GB`, swap flat).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostMemSnapshot {
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub swap_free_bytes: u64,
}

impl HostMemSnapshot {
    pub fn swap_used_bytes(&self) -> u64 {
        self.swap_total_bytes.saturating_sub(self.swap_free_bytes)
    }

    pub fn eviction_safe_available_bytes(&self, unpinned_ple_bytes: u64) -> u64 {
        self.mem_available_bytes.saturating_sub(unpinned_ple_bytes)
    }

    pub fn parse_proc_meminfo(contents: &str) -> Result<Self> {
        let mut mem_total = None;
        let mut mem_avail = None;
        let mut swap_total = None;
        let mut swap_free = None;
        for line in contents.lines() {
            let Some((key, rest)) = line.split_once(':') else { continue };
            let kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok());
            let Some(bytes) = kb.and_then(|k| k.checked_mul(1024)) else { continue };
            match key {
                "MemTotal" => mem_total = Some(bytes),
                "MemAvailable" => mem_avail = Some(bytes),
                "SwapTotal" => swap_total = Some(bytes),
                "SwapFree" => swap_free = Some(bytes),
                _ => {}
            }
        }
        Ok(Self {
            mem_total_bytes: mem_total.ok_or_else(|| anyhow::anyhow!("meminfo missing MemTotal"))?,
            mem_available_bytes: mem_avail.ok_or_else(|| anyhow::anyhow!("meminfo missing MemAvailable"))?,
            swap_total_bytes: swap_total.unwrap_or(0),
            swap_free_bytes: swap_free.unwrap_or(0),
        })
    }

    pub fn read_proc() -> Result<Self> {
        let raw = std::fs::read_to_string("/proc/meminfo")?;
        Self::parse_proc_meminfo(&raw)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMemViolation {
    MemAvailableBelowMinimum {
        available_bytes: u64,
        min_bytes: u64,
    },
    EvictionSafeAvailableBelowMinimum {
        eviction_safe_bytes: u64,
        proposed_bytes: u64,
        floor_bytes: u64,
        required_bytes: u64,
    },
    SwapGrowthDetected {
        swap_growth_bytes: u64,
        max_growth_bytes: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemStatus {
    pub mem_available_bytes: u64,
    pub swap_used_bytes: u64,
    pub swap_growth_bytes: u64,
    pub ok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemPleStatus {
    pub mem_available_bytes: u64,
    pub unpinned_ple_bytes: u64,
    pub eviction_safe_available_bytes: u64,
    pub proposed_anon_bytes: u64,
    pub floor_bytes: u64,
    pub swap_used_bytes: u64,
    pub swap_growth_bytes: u64,
    pub ok: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemGuard {
    pub baseline_swap_used_bytes: u64,
    pub min_available_bytes: u64,
    pub max_swap_growth_bytes: u64,
}

impl HostMemGuard {
    pub fn from_baseline(baseline: &HostMemSnapshot) -> Self {
        Self::with_limits(baseline, MIN_HOST_FREE_BYTES, 0)
    }

    pub fn with_ple_limits(baseline: &HostMemSnapshot) -> Self {
        Self::with_limits(
            baseline,
            MIN_HOST_FREE_BYTES,
            DEFAULT_SWAP_JITTER_TOLERANCE_BYTES,
        )
    }

    pub fn with_limits(
        baseline: &HostMemSnapshot,
        min_available_bytes: u64,
        max_swap_growth_bytes: u64,
    ) -> Self {
        Self {
            baseline_swap_used_bytes: baseline.swap_used_bytes(),
            min_available_bytes,
            max_swap_growth_bytes,
        }
    }

    pub fn check(
        &self,
        current: &HostMemSnapshot,
    ) -> std::result::Result<HostMemStatus, Vec<HostMemViolation>> {
        let swap_used = current.swap_used_bytes();
        let swap_growth = swap_used.saturating_sub(self.baseline_swap_used_bytes);
        let mut violations = Vec::new();
        if current.mem_available_bytes < self.min_available_bytes {
            violations.push(HostMemViolation::MemAvailableBelowMinimum {
                available_bytes: current.mem_available_bytes,
                min_bytes: self.min_available_bytes,
            });
        }
        if swap_growth > self.max_swap_growth_bytes {
            violations.push(HostMemViolation::SwapGrowthDetected {
                swap_growth_bytes: swap_growth,
                max_growth_bytes: self.max_swap_growth_bytes,
            });
        }
        if violations.is_empty() {
            Ok(HostMemStatus {
                mem_available_bytes: current.mem_available_bytes,
                swap_used_bytes: swap_used,
                swap_growth_bytes: swap_growth,
                ok: true,
            })
        } else {
            Err(violations)
        }
    }

    pub fn check_with_ple(
        &self,
        current: &HostMemSnapshot,
        proposed_anon_bytes: u64,
        unpinned_ple_bytes: u64,
        floor_bytes: u64,
    ) -> std::result::Result<HostMemPleStatus, Vec<HostMemViolation>> {
        let eviction_safe = current.eviction_safe_available_bytes(unpinned_ple_bytes);
        let required = proposed_anon_bytes.saturating_add(floor_bytes);
        let swap_used = current.swap_used_bytes();
        let swap_growth = swap_used.saturating_sub(self.baseline_swap_used_bytes);
        let mut violations = Vec::new();
        if eviction_safe < required {
            violations.push(HostMemViolation::EvictionSafeAvailableBelowMinimum {
                eviction_safe_bytes: eviction_safe,
                proposed_bytes: proposed_anon_bytes,
                floor_bytes,
                required_bytes: required,
            });
        }
        if swap_growth > self.max_swap_growth_bytes {
            violations.push(HostMemViolation::SwapGrowthDetected {
                swap_growth_bytes: swap_growth,
                max_growth_bytes: self.max_swap_growth_bytes,
            });
        }
        if violations.is_empty() {
            Ok(HostMemPleStatus {
                mem_available_bytes: current.mem_available_bytes,
                unpinned_ple_bytes,
                eviction_safe_available_bytes: eviction_safe,
                proposed_anon_bytes,
                floor_bytes,
                swap_used_bytes: swap_used,
                swap_growth_bytes: swap_growth,
                ok: true,
            })
        } else {
            Err(violations)
        }
    }

    pub fn assert_safe(&self, current: &HostMemSnapshot) -> Result<HostMemStatus> {
        match self.check(current) {
            Ok(st) => Ok(st),
            Err(vs) => bail!(
                "host memory guard refused (available={:.3} GB, swap_used={:.3} GB, baseline_swap={:.3} GB): {:?}",
                current.mem_available_bytes as f64 / 1e9,
                current.swap_used_bytes() as f64 / 1e9,
                self.baseline_swap_used_bytes as f64 / 1e9,
                vs,
            ),
        }
    }

    pub fn assert_safe_with_ple(
        &self,
        current: &HostMemSnapshot,
        proposed_anon_bytes: u64,
        unpinned_ple_bytes: u64,
        floor_bytes: u64,
    ) -> Result<HostMemPleStatus> {
        match self.check_with_ple(current, proposed_anon_bytes, unpinned_ple_bytes, floor_bytes) {
            Ok(st) => Ok(st),
            Err(vs) => bail!(
                "PLE-aware host memory guard refused (mem_available={:.3} GB, unpinned_ple={:.3} GB, eviction_safe={:.3} GB, proposed={:.3} GB, floor={:.3} GB, swap_used={:.3} GB, baseline_swap={:.3} GB): {:?}",
                current.mem_available_bytes as f64 / 1e9,
                unpinned_ple_bytes as f64 / 1e9,
                current.eviction_safe_available_bytes(unpinned_ple_bytes) as f64 / 1e9,
                proposed_anon_bytes as f64 / 1e9,
                floor_bytes as f64 / 1e9,
                current.swap_used_bytes() as f64 / 1e9,
                self.baseline_swap_used_bytes as f64 / 1e9,
                vs,
            ),
        }
    }
}

/// M7 startup refusal rule: full line-by-line VRAM+host arithmetic via
/// [`refuse_before_allocate`] plus optional live [`HostMemSnapshot`] check.
pub fn enforce_m7_startup_budget(
    c: &Census,
    cfg: &ServingCfg,
    requested_sessions: u64,
    host_mem: Option<&HostMemSnapshot>,
) -> Result<Footprint> {
    enforce_m7_startup_budget_with_ple(c, cfg, requested_sessions, host_mem, 0, None)
}

/// PLE-aware M7 startup refusal rule: deducts `unpinned_ple_bytes` from Linux `MemAvailable`
/// and optionally enforces `/dev/zram0` swap stability against `guard`.
pub fn enforce_m7_startup_budget_with_ple(
    c: &Census,
    cfg: &ServingCfg,
    requested_sessions: u64,
    host_mem: Option<&HostMemSnapshot>,
    unpinned_ple_bytes: u64,
    guard: Option<&HostMemGuard>,
) -> Result<Footprint> {
    let fp = refuse_before_allocate(c, cfg, requested_sessions)?;
    if let Some(snap) = host_mem {
        if let Some(g) = guard {
            g.assert_safe_with_ple(snap, 0, unpinned_ple_bytes, cfg.host_free_min_bytes)?;
        } else {
            let safe_avail = snap.eviction_safe_available_bytes(unpinned_ple_bytes);
            if safe_avail < cfg.host_free_min_bytes {
                bail!(
                    "capacity: live host MemAvailable {:.3} GB (eviction-safe {:.3} GB after {:.3} GB unpinned PLE) < required {:.3} GB",
                    snap.mem_available_bytes as f64 / 1e9,
                    safe_avail as f64 / 1e9,
                    unpinned_ple_bytes as f64 / 1e9,
                    cfg.host_free_min_bytes as f64 / 1e9
                );
            }
        }
    }
    Ok(fp)
}

// ---------------------------------------------------------------------------
// M7 Runtime pool reservation (`prompt + max_tokens` per stream).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamReservation {
    pub stream_id: u64,
    pub slot: usize,
    pub prompt_tokens: usize,
    pub max_tokens: usize,
    pub reserved_tokens: usize,
    pub committed_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct PoolReservation {
    max_slots: usize,
    slot_capacity: usize,
    total_pool_capacity: usize,
    bytes_per_position: u64,
    slots: Vec<Option<StreamReservation>>,
}

impl PoolReservation {
    pub fn new(
        max_slots: usize,
        slot_capacity: usize,
        cfg: &ServingCfg,
        g: &Geometry,
    ) -> Result<Self> {
        if max_slots == 0 || slot_capacity == 0 {
            bail!("runtime pool requires max_slots > 0 and slot_capacity > 0");
        }
        if slot_capacity > crate::yarn::MAX_CONTEXT_LEN as usize {
            bail!(
                "runtime pool slot_capacity {slot_capacity} exceeds hard max context {}",
                crate::yarn::MAX_CONTEXT_LEN
            );
        }
        let total_pool_capacity = max_slots
            .checked_mul(slot_capacity)
            .ok_or_else(|| anyhow::anyhow!("pool position capacity overflow"))?;
        let bytes_per_position = cfg.kv.bytes_per_position(g) + index_bytes_per_position(g);
        Ok(Self {
            max_slots,
            slot_capacity,
            total_pool_capacity,
            bytes_per_position,
            slots: vec![None; max_slots],
        })
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn slot_capacity(&self) -> usize {
        self.slot_capacity
    }

    pub fn total_pool_capacity(&self) -> usize {
        self.total_pool_capacity
    }

    pub fn active_streams(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn reserved_positions(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref())
            .map(|r| r.reserved_tokens)
            .sum()
    }

    pub fn available_positions(&self) -> usize {
        self.total_pool_capacity.saturating_sub(self.reserved_positions())
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_positions() as u64 * self.bytes_per_position
    }

    pub fn get(&self, slot: usize) -> Option<&StreamReservation> {
        self.slots.get(slot).and_then(|s| s.as_ref())
    }

    pub fn validate_budget(
        &self,
        prompt_tokens: usize,
        max_tokens: u64,
    ) -> Result<usize> {
        anyhow::ensure!(
            max_tokens <= crate::yarn::MAX_OUTPUT_TOKENS,
            "max_tokens {max_tokens} exceeds hard output limit {}",
            crate::yarn::MAX_OUTPUT_TOKENS
        );
        let max_tok = usize::try_from(max_tokens)
            .map_err(|_| anyhow::anyhow!("max_tokens {max_tokens} overflows usize"))?;
        let need = prompt_tokens
            .checked_add(max_tok)
            .ok_or_else(|| anyhow::anyhow!("prompt {prompt_tokens} + max_tokens {max_tokens} overflows"))?;
        if need > self.slot_capacity {
            bail!(
                "prompt {prompt_tokens} + max_tokens {max_tokens} = {need} exceeds slot capacity {}",
                self.slot_capacity
            );
        }
        Ok(need)
    }

    pub fn reserve(
        &mut self,
        stream_id: u64,
        slot: usize,
        prompt_tokens: usize,
        max_tokens: u64,
    ) -> Result<StreamReservation> {
        if slot >= self.max_slots {
            bail!("slot {slot} >= max_slots {}", self.max_slots);
        }
        if self.slots[slot].is_some() {
            bail!("slot {slot} already has an active reservation");
        }
        let reserved_tokens = self.validate_budget(prompt_tokens, max_tokens)?;
        if reserved_tokens > self.available_positions() {
            bail!(
                "pool reservation refused: need {reserved_tokens} positions, only {} available",
                self.available_positions()
            );
        }
        let res = StreamReservation {
            stream_id,
            slot,
            prompt_tokens,
            max_tokens: max_tokens as usize,
            reserved_tokens,
            committed_tokens: 0,
        };
        self.slots[slot] = Some(res);
        Ok(res)
    }

    pub fn advance_committed(&mut self, slot: usize, delta_tokens: usize) -> Result<usize> {
        let entry = self
            .slots
            .get_mut(slot)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| anyhow::anyhow!("slot {slot} has no active reservation"))?;
        let next = entry
            .committed_tokens
            .checked_add(delta_tokens)
            .ok_or_else(|| anyhow::anyhow!("committed token count overflow on slot {slot}"))?;
        if next > entry.reserved_tokens {
            bail!(
                "slot {slot} committed {next} exceeds reserved {} positions",
                entry.reserved_tokens
            );
        }
        entry.committed_tokens = next;
        Ok(next)
    }

    pub fn release(&mut self, slot: usize) -> Option<StreamReservation> {
        self.slots.get_mut(slot).and_then(Option::take)
    }
}

// ---------------------------------------------------------------------------
// Paged KV pool sizing (single optimal MXFP8 DFlash2 + Wide-W 2048 PrefillArena).
// ---------------------------------------------------------------------------

/// Paged `512`-token `K8V4` KV pool sizing with explicit DFlash2 ctx-ring pool,
/// Tier-L1 VRAM CoW recurrence slots (`vram_ckpt_slots`), and `BATCH_DECODE_FIXED_BYTES`.
pub fn max_paged_kv_pages_with_pool_cfg(
    c: &Census,
    cfg: &ServingCfg,
    agents: u64,
    max_pages_per_sess: u64,
    dflash2_ctx_slots: u64,
    vram_ckpt_slots: u64,
) -> usize {
    const KV_PAGE_BYTES: u64 = 512 * C09_ARENA_B_PER_POS_K8V4; // 4_939_776 B
    const DFLASH2_CTX_RING_PER_SESS: u64 = 83_886_080;
    const DFLASH2_SCRATCH_SHARED: u64 = 12_090_580;
    const CLEAN_DECODE_AND_RINGS_BYTES: u64 = 50_372_036;
    const ATTN_PART_24X1024_BYTES: u64 = 25_362_432;

    let g = &crate::FLASH_NEXT;
    let dflash2_bytes = if c.dflash2_weights > 0 {
        c.dflash2_weights
    } else {
        DFLASH2_SERVED_WEIGHT_BYTES + DFLASH2_SLICED_HEAD_BYTES
    };
    let fixed_bytes = c.non_ple_bytes()
        + dflash2_bytes
        + c.staging_device
        + CLEAN_DECODE_AND_RINGS_BYTES
        + ATTN_PART_24X1024_BYTES
        + DFLASH2_SCRATCH_SHARED
        + BATCH_DECODE_FIXED_BYTES;
    let dflash2_ctx_bytes = dflash2_ctx_slots.saturating_mul(DFLASH2_CTX_RING_PER_SESS);
    let vram_ckpt_bytes = vram_ckpt_slots.saturating_mul(session_state_bytes(g));
    let per_sess_fixed = session_state_bytes(g) + max_pages_per_sess * 4;
    let avail = cfg
        .card_bytes
        .saturating_sub(cfg.reserve_bytes)
        .saturating_sub(fixed_bytes)
        .saturating_sub(dflash2_ctx_bytes)
        .saturating_sub(vram_ckpt_bytes)
        .saturating_sub(agents.saturating_mul(per_sess_fixed));
    (avail / KV_PAGE_BYTES) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FLASH_NEXT;

    /// Pure-Rust Miri UB / leak harness covering Wave-8 single-path capacity census,
    /// ceiling/footprint/placement, ledger reconciliation, host memory guard, and
    /// `PoolReservation` lifecycle (zero filesystem I/O).
    #[test]
    fn miri_capacity_ledger_pool_ub() {
        let g = &FLASH_NEXT;
        let c = Census::serving(g);
        let cfg = ServingCfg::from_allocator(&AllocatorRules {
            max_ctx: C09_ARENA_WINDOW as usize,
            spec_on: true,
        });
        assert_eq!(cfg, ServingCfg::default());
        assert_eq!(ceiling(&c, &cfg), 7);
        let rep = ceiling_report(&c, &cfg);
        assert!(rep.at.admitted && !rep.next.admitted);
        assert!(refuse_before_allocate(&c, &cfg, 7).is_ok());
        assert!(refuse_before_allocate(&c, &cfg, 8).is_err());

        let d = placement_decision(&c, &cfg, g, 5);
        assert!(d.admitted && d.render().contains("ADMIT"));
        assert!(max_paged_kv_pages_with_pool_cfg(&c, &cfg, 5, 1954, 5, 4) >= 2_560);

        // Ledger reconcile + diff.
        let planned = rep.at.expected_ledger();
        let mut actual = planned.clone();
        assert!(actual.reconcile(rep.at.device_bytes, rep.at.host_bytes).is_clean());
        actual.charge("extra", 4096, "test:1");
        assert!(!actual.diff(&planned).is_empty());

        // HostMemSnapshot parser + PLE-aware HostMemGuard + M7 startup gate.
        let raw = "MemTotal: 63056940 kB\nMemAvailable: 40000000 kB\nSwapTotal: 6291452 kB\nSwapFree: 2085028 kB\n";
        let snap = HostMemSnapshot::parse_proc_meminfo(raw).expect("parse meminfo");
        let guard = HostMemGuard::with_ple_limits(&snap);
        assert!(guard.assert_safe(&snap).is_ok());
        assert!(
            enforce_m7_startup_budget_with_ple(
                &c,
                &cfg,
                5,
                Some(&snap),
                crate::PLE_TABLE_BYTES,
                Some(&guard),
            )
            .is_ok()
        );
        let tight = HostMemSnapshot { mem_available_bytes: crate::PLE_TABLE_BYTES, ..snap };
        assert!(
            enforce_m7_startup_budget_with_ple(
                &c,
                &cfg,
                5,
                Some(&tight),
                crate::PLE_TABLE_BYTES,
                Some(&guard),
            )
            .is_err()
        );

        // Runtime PoolReservation lifecycle.
        let mut pool = PoolReservation::new(5, C09_ARENA_WINDOW as usize, &cfg, g).expect("pool");
        let r0 = pool.reserve(1, 0, 1024, 256).expect("reserve");
        assert_eq!(r0.reserved_tokens, 1280);
        assert_eq!(pool.advance_committed(0, 64).unwrap(), 64);
        assert!(pool.advance_committed(0, 2000).is_err());
        assert_eq!(pool.release(0).unwrap().stream_id, 1);
        assert_eq!(pool.active_streams(), 0);
    }
}
