//! Real CUDA Runtime Weights & Fused Draft Launcher for DFlash 2 (`dflash2_runtime.rs`).
//!
//! Streams `model.safetensors` ONCE at boot via header-only validation + bounded `pread`
//! (`<= 48 MiB` host staging RAM):
//! - `fc` + 5x`[q_proj, o_proj, gate_proj, up_proj, down_proj]` are stream-quantized directly
//!   into native MXFP8 (`F8_E4M3` + `UE8M0/32`) with ZERO duplicate BF16 copies kept in VRAM.
//! - `k_proj`, `v_proj`, `attention_conv_*`, `mlp_conv_*`, and norms stay in native BF16.
//! - Active `candidate_selector.*` tensors (`hidden_projection`, `predecessor_codebook`,
//!   `successor_codebook`) are stream-quantized at boot into native MXFP8 (`131,788,800 B` VRAM,
//!   total served drafter `663,308,800 B` excluding sliced target head).
//! - Retired NVFP4 `.aksie` drafter checkpoints fail fast on load.
//!
//! Path override: set `AKS_DFLASH2_WEIGHTS` to either a `.safetensors` file or a directory
//! containing `model.safetensors` + `config.json`.

use std::fs::File;
use std::io::Read;
#[cfg(unix)]
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};

use crate::dflash2_loader::{DFlash2Config, SafeTensorsHeader, read_bf16_tensor_into};

/// Default location of the DFlash 2 BF16 safetensors checkpoint.
pub const DEFAULT_DFLASH2_WEIGHTS_PATH: &str = "model-weights/dflash2/model.safetensors";

/// Resolution-order step 2: upstream DFlash 2 download directory.
pub const DOWNLOADED_DFLASH2_DIR: &str = "model-weights/AKS-inference-engine/Qwen3.8-Flash-Next-DFlash2";

/// Filename of the upstream BF16 container inside a checkpoint directory.
pub const DFLASH2_SAFETENSORS_FILENAME: &str = "model.safetensors";

/// Resolution-order step 2: the downloaded BF16 `model.safetensors`.
pub const DOWNLOADED_DFLASH2_WEIGHTS_PATH: &str =
    "model-weights/AKS-inference-engine/Qwen3.8-Flash-Next-DFlash2/model.safetensors";

/// One entry of the drafter checkpoint resolution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftCheckpointCandidate {
    /// Absolute path the resolver tests with `is_file()`.
    pub path: &'static str,
    /// On-disk source format (`"bf16-safetensors"`).
    pub precision: &'static str,
    /// Which location family this is, for the boot line.
    pub location: &'static str,
    /// Resolution-order rule: 1 = engine weights dir, 2 = downloaded location.
    pub order: u8,
}

const DRAFT_PREC_BF16: &str = "bf16-safetensors";
const DRAFT_LOC_LOCAL: &str = "engine weights dir";
const DRAFT_LOC_DOWNLOADED: &str = "downloaded location";

static DRAFT_CANDIDATES: [DraftCheckpointCandidate; 2] = [
    DraftCheckpointCandidate {
        path: DEFAULT_DFLASH2_WEIGHTS_PATH,
        precision: DRAFT_PREC_BF16,
        location: DRAFT_LOC_LOCAL,
        order: 1,
    },
    DraftCheckpointCandidate {
        path: DOWNLOADED_DFLASH2_WEIGHTS_PATH,
        precision: DRAFT_PREC_BF16,
        location: DRAFT_LOC_DOWNLOADED,
        order: 2,
    },
];

/// Pure resolution-order table for DFlash 2 `model.safetensors` (no filesystem reads).
pub fn draft_checkpoint_candidates() -> &'static [DraftCheckpointCandidate] {
    &DRAFT_CANDIDATES
}

/// Environment variable overriding the DFlash 2 checkpoint file or directory path.
pub const ENV_DFLASH2_WEIGHTS: &str = "AKS_DFLASH2_WEIGHTS";

/// Served GPU precision mode of a loaded DFlash 2 checkpoint (stream-quantized MXFP8 hybrid:
/// `fc` + 5x`[q, o, gate, up, down]` in native MXFP8 `F8_E4M3` + `UE8M0/32`, `k/v/conv2/norms`
/// in BF16; zero duplicate BF16 copies in VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2PrecisionKind {
    Mxfp8,
}

/// Pure, filesystem-abstracted drafter path resolver:
/// 1. Explicit `AKS_DFLASH2_WEIGHTS` file or directory (existence-blind so missing overrides fail loudly).
/// 2. `draft_checkpoint_candidates()` in order 1 -> 2.
pub fn resolve_weights_path_with<F>(weights_env: Option<&str>, mut is_file: F) -> PathBuf
where
    F: FnMut(&Path) -> bool,
{
    if let Some(raw) = weights_env.map(str::trim).filter(|s| !s.is_empty()) {
        return resolve_weights_path_from(Some(raw));
    }
    if let Some(found) = draft_checkpoint_candidates()
        .iter()
        .map(|c| PathBuf::from(c.path))
        .find(|p| is_file(p))
    {
        return found;
    }
    resolve_weights_path_from(None)
}

/// Resolves the DFlash 2 `model.safetensors` path from `AKS_DFLASH2_WEIGHTS` or the default order.
pub fn resolve_weights_path() -> PathBuf {
    let weights_env = std::env::var(ENV_DFLASH2_WEIGHTS).ok();
    resolve_weights_path_with(weights_env.as_deref(), |p| p.is_file())
}

/// Resolves the DFlash 2 `model.safetensors` checkpoint for engine boot, returning `None` if no
/// candidate exists on disk (or `Some(explicit_path)` when `AKS_DFLASH2_WEIGHTS` is set).
pub fn resolve_boot_weights_path() -> Option<PathBuf> {
    let weights_env = std::env::var(ENV_DFLASH2_WEIGHTS).ok();
    if let Some(raw) = weights_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let p = resolve_weights_path_from(Some(raw));
        eprintln!(
            "[dflash2] drafter source: explicit {} override -> {}",
            ENV_DFLASH2_WEIGHTS,
            p.display()
        );
        return Some(p);
    }
    let cands = draft_checkpoint_candidates();
    let chosen = cands.iter().find(|c| Path::new(c.path).is_file());
    match chosen {
        Some(c) => {
            eprintln!(
                "[dflash2] drafter source: order {}, {} in the {} -> {}",
                c.order, c.precision, c.location, c.path
            );
            Some(PathBuf::from(c.path))
        }
        None => {
            eprintln!(
                "[dflash2] drafter source: NONE — no safetensors candidate is a file: {}",
                cands.iter().map(|c| c.path).collect::<Vec<_>>().join(" | ")
            );
            None
        }
    }
}

/// Pure helper for resolving DFlash 2 weights path from explicit env values.
pub fn resolve_weights_path_from(weights_env: Option<&str>) -> PathBuf {
    if let Some(raw) = weights_env {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_dir() {
                return p.join(DFLASH2_SAFETENSORS_FILENAME);
            }
            return p;
        }
    }
    PathBuf::from(DEFAULT_DFLASH2_WEIGHTS_PATH)
}

/// Resolves and strictly parses `config.json` adjacent to the safetensors file (unless
/// `config_override` is explicitly supplied). Fails fast if `config.json` is absent or malformed.
pub fn load_config_for_weights(
    weights_path: &Path,
    config_override: Option<DFlash2Config>,
) -> Result<DFlash2Config> {
    if let Some(cfg) = config_override {
        return Ok(cfg);
    }
    let config_path = weights_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("config.json");
    ensure!(
        config_path.is_file(),
        "missing DFlash 2 config.json adjacent to {}: expected {}",
        weights_path.display(),
        config_path.display()
    );
    DFlash2Config::from_json_file(&config_path)
        .map_err(|e| anyhow::anyhow!("failed to parse {}: {}", config_path.display(), e))
}

/// Allocates a device buffer via `graph_cache::alloc_zeros` and uploads raw bytes.
fn upload_raw_bytes(
    stream: &Arc<CudaStream>,
    name: &str,
    raw: &[u8],
    bytes_acc: &mut usize,
) -> Result<CudaSlice<u8>> {
    let mut dev = crate::graph_cache::alloc_zeros::<u8>(stream, raw.len())
        .with_context(|| format!("alloc_zeros for `{name}` ({} bytes)", raw.len()))?;
    stream
        .memcpy_htod(raw, &mut dev)
        .with_context(|| format!("memcpy_htod for `{name}` ({} bytes)", raw.len()))?;
    *bytes_acc += raw.len();
    Ok(dev)
}

/// Streams a validated BF16 tensor from `file` via `read_bf16_tensor_into` into `scratch`
/// and uploads it to the GPU (`<= 65.5 MB` reusable staging buffer).
#[allow(clippy::too_many_arguments)]
fn upload_bf16_tensor_from_file(
    stream: &Arc<CudaStream>,
    file: &File,
    header: &SafeTensorsHeader,
    data_offset: u64,
    name: &str,
    expected_shape: &[usize],
    scratch: &mut Vec<u8>,
    bytes_acc: &mut usize,
) -> Result<CudaSlice<u8>> {
    let raw = read_bf16_tensor_into(file, header, data_offset, name, expected_shape, scratch)
        .map_err(|e| anyhow::anyhow!("read BF16 tensor `{name}`: {e}"))?;
    upload_raw_bytes(stream, name, raw, bytes_acc)
}

/// Per-layer DFlash 2 GPU weights:
/// - `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`: native MXFP8 (`F8_E4M3` + `UE8M0/32` scales).
/// - `k_proj`, `v_proj`, `attention_conv_*`, `mlp_conv_*`, and norms: native BF16.
///
/// Zero duplicate BF16 copies of MXFP8 projections are retained in VRAM.
pub struct DFlash2LayerGpuWeights {
    pub layer_idx: usize,
    pub precision: DFlash2PrecisionKind,
    pub total_bytes: usize,
    // Norms (BF16)
    pub input_layernorm: CudaSlice<u8>,          // [hidden_size] BF16
    pub post_attention_layernorm: CudaSlice<u8>, // [hidden_size] BF16
    pub q_norm: CudaSlice<u8>,                   // [head_dim] BF16
    pub k_norm: CudaSlice<u8>,                   // [head_dim] BF16
    // Attention projections (Q/O in MXFP8, K/V in BF16)
    pub q_proj: CudaSlice<u8>,       // [q_dim, hidden_size] F8_E4M3
    pub q_proj_scale: CudaSlice<u8>, // [q_dim, hidden_size/32] UE8M0
    pub k_proj: CudaSlice<u8>,       // [kv_dim, hidden_size] BF16
    pub v_proj: CudaSlice<u8>,       // [kv_dim, hidden_size] BF16
    pub o_proj: CudaSlice<u8>,       // [hidden_size, q_dim] F8_E4M3
    pub o_proj_scale: CudaSlice<u8>, // [hidden_size, q_dim/32] UE8M0
    // Dynamic 2-tap depthwise convolutions (BF16)
    pub attention_conv_base: CudaSlice<u8>, // [conv_kernel_size, conv_kernel_size, hidden_size] BF16
    pub attention_conv_proj: CudaSlice<u8>, // [conv_proj_rows, hidden_size] BF16
    pub mlp_conv_base: CudaSlice<u8>,       // [conv_kernel_size, conv_kernel_size, hidden_size] BF16
    pub mlp_conv_proj: CudaSlice<u8>,       // [conv_proj_rows, hidden_size] BF16
    // SwiGLU MLP projections (MXFP8)
    pub gate_proj: CudaSlice<u8>,       // [intermediate_size, hidden_size] F8_E4M3
    pub gate_proj_scale: CudaSlice<u8>, // [intermediate_size, hidden_size/32] UE8M0
    pub up_proj: CudaSlice<u8>,         // [intermediate_size, hidden_size] F8_E4M3
    pub up_proj_scale: CudaSlice<u8>,   // [intermediate_size, hidden_size/32] UE8M0
    pub down_proj: CudaSlice<u8>,       // [hidden_size, intermediate_size] F8_E4M3
    pub down_proj_scale: CudaSlice<u8>, // [hidden_size, intermediate_size/32] UE8M0
}

impl DFlash2LayerGpuWeights {
    #[allow(clippy::too_many_arguments)]
    fn upload_from_safetensors_file(
        stream: &Arc<CudaStream>,
        file: &File,
        header: &SafeTensorsHeader,
        data_offset: u64,
        cfg: &DFlash2Config,
        layer_idx: usize,
        bf16_stage: &mut Vec<u8>,
        w_stage: &mut Vec<u8>,
        s_stage: &mut Vec<u8>,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let conv_p = cfg.conv_proj_rows();
        let inter = cfg.intermediate_size;
        let ksz = cfg.conv_kernel_size;
        let pfx = format!("layers.{layer_idx}.");

        let mut total_bytes = 0usize;
        let up_bf16 = |suffix: &str,
                       shape: &[usize],
                       stage: &mut Vec<u8>,
                       acc: &mut usize|
         -> Result<CudaSlice<u8>> {
            let full = format!("{pfx}{suffix}");
            upload_bf16_tensor_from_file(stream, file, header, data_offset, &full, shape, stage, acc)
        };
        let up_mxfp8 = |suffix: &str,
                        rows: usize,
                        cols: usize,
                        b_st: &mut Vec<u8>,
                        w_st: &mut Vec<u8>,
                        s_st: &mut Vec<u8>,
                        acc: &mut usize|
         -> Result<(CudaSlice<u8>, CudaSlice<u8>)> {
            let full = format!("{pfx}{suffix}");
            let (dw, ds) = online_mxfp8::upload_safetensors_bf16_as_mxfp8(
                stream,
                file,
                header,
                data_offset,
                &full,
                rows,
                cols,
                b_st,
                w_st,
                s_st,
            )?;
            *acc += dw.len() + ds.len();
            Ok((dw, ds))
        };

        let input_layernorm = up_bf16("input_layernorm.weight", &[h], bf16_stage, &mut total_bytes)?;
        let post_attention_layernorm = up_bf16(
            "post_attention_layernorm.weight",
            &[h],
            bf16_stage,
            &mut total_bytes,
        )?;
        let q_norm = up_bf16("self_attn.q_norm.weight", &[cfg.head_dim], bf16_stage, &mut total_bytes)?;
        let k_norm = up_bf16("self_attn.k_norm.weight", &[cfg.head_dim], bf16_stage, &mut total_bytes)?;

        let (q_proj, q_proj_scale) = up_mxfp8(
            "self_attn.q_proj.weight",
            q_dim,
            h,
            bf16_stage,
            w_stage,
            s_stage,
            &mut total_bytes,
        )?;
        let k_proj = up_bf16("self_attn.k_proj.weight", &[kv_dim, h], bf16_stage, &mut total_bytes)?;
        let v_proj = up_bf16("self_attn.v_proj.weight", &[kv_dim, h], bf16_stage, &mut total_bytes)?;
        let (o_proj, o_proj_scale) = up_mxfp8(
            "self_attn.o_proj.weight",
            h,
            q_dim,
            bf16_stage,
            w_stage,
            s_stage,
            &mut total_bytes,
        )?;

        let attention_conv_base = up_bf16(
            "attention_conv.base_kernel",
            &[ksz, ksz, h],
            bf16_stage,
            &mut total_bytes,
        )?;
        let attention_conv_proj = up_bf16(
            "attention_conv.kernel_projection.weight",
            &[conv_p, h],
            bf16_stage,
            &mut total_bytes,
        )?;
        let mlp_conv_base = up_bf16(
            "mlp_conv.base_kernel",
            &[ksz, ksz, h],
            bf16_stage,
            &mut total_bytes,
        )?;
        let mlp_conv_proj = up_bf16(
            "mlp_conv.kernel_projection.weight",
            &[conv_p, h],
            bf16_stage,
            &mut total_bytes,
        )?;

        let (gate_proj, gate_proj_scale) = up_mxfp8(
            "mlp.gate_proj.weight",
            inter,
            h,
            bf16_stage,
            w_stage,
            s_stage,
            &mut total_bytes,
        )?;
        let (up_proj, up_proj_scale) = up_mxfp8(
            "mlp.up_proj.weight",
            inter,
            h,
            bf16_stage,
            w_stage,
            s_stage,
            &mut total_bytes,
        )?;
        let (down_proj, down_proj_scale) = up_mxfp8(
            "mlp.down_proj.weight",
            h,
            inter,
            bf16_stage,
            w_stage,
            s_stage,
            &mut total_bytes,
        )?;

        Ok(Self {
            layer_idx,
            precision: DFlash2PrecisionKind::Mxfp8,
            total_bytes,
            input_layernorm,
            post_attention_layernorm,
            q_norm,
            k_norm,
            q_proj,
            q_proj_scale,
            k_proj,
            v_proj,
            o_proj,
            o_proj_scale,
            attention_conv_base,
            attention_conv_proj,
            mlp_conv_base,
            mlp_conv_proj,
            gate_proj,
            gate_proj_scale,
            up_proj,
            up_proj_scale,
            down_proj,
            down_proj_scale,
        })
    }
}

/// Complete DFlash 2 drafter weights resident on GPU (`531,520,000 B` served MXFP8 hybrid:
/// `446,054,400 B` across 26 MXFP8 weights+scales + `85,465,600 B` across 52 BF16 tensors;
/// zero duplicate BF16 copies kept in VRAM).
pub struct DFlash2GpuWeights {
    pub config: DFlash2Config,
    pub weights_path: PathBuf,
    pub precision: DFlash2PrecisionKind,
    pub total_bytes: usize,
    // Tap projection (MXFP8 `fc` + BF16 `hidden_norm`)
    pub fc: CudaSlice<u8>,          // [hidden_size, 5 * hidden_size] F8_E4M3
    pub fc_scale: CudaSlice<u8>,    // [hidden_size, 5 * hidden_size / 32] UE8M0
    pub hidden_norm: CudaSlice<u8>, // [hidden_size] BF16
    // 5 Transformer layers
    pub layers: Vec<DFlash2LayerGpuWeights>,
    // Final norm
    pub norm: CudaSlice<u8>, // [hidden_size] BF16
    // CandidateSelector native MXFP8 weights & codebooks (`131,788,800 B` total; zero BF16 copies)
    pub candidate_hidden_proj: Option<CudaSlice<u8>>, // [256, 2560] F8_E4M3
    pub candidate_hidden_proj_scale: Option<CudaSlice<u8>>, // [256, 80] UE8M0
    pub predecessor_codebook: Option<CudaSlice<u8>>,  // [248320, 256] F8_E4M3
    pub predecessor_codebook_scale: Option<CudaSlice<u8>>, // [248320, 8] UE8M0
    pub successor_codebook: Option<CudaSlice<u8>>,    // [248320, 256] F8_E4M3
    pub successor_codebook_scale: Option<CudaSlice<u8>>, // [248320, 8] UE8M0
}

impl DFlash2GpuWeights {
    /// Expected total on-disk BF16 safetensors byte count for a given config.
    pub fn expected_bf16_bytes(cfg: &DFlash2Config, include_codebooks: bool) -> usize {
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let conv_p = cfg.conv_proj_rows();
        let ksz = cfg.conv_kernel_size;
        let inter = cfg.intermediate_size;

        let tap_proj = h * cfg.feature_dim() + h;
        let per_layer = 2 * h
            + 2 * cfg.head_dim
            + (q_dim * h + 2 * kv_dim * h + h * q_dim)
            + 2 * (ksz * ksz * h + conv_p * h)
            + 3 * (inter * h);
        let final_norm = h;
        let selector = if include_codebooks {
            cfg.selector_rank * h + 2 * cfg.vocab_size * cfg.selector_rank
        } else {
            cfg.selector_rank * h
        };
        (tap_proj + cfg.num_hidden_layers * per_layer + final_norm + selector) * 2
    }

    /// Byte footprint of one MXFP8 weight + UE8M0/32 scale pair `[M, K]`.
    pub const fn mxfp8_pair_bytes(m: usize, k: usize) -> usize {
        (m * k) + (m * (k / 32))
    }

    /// Served GPU weight bytes of ONE Wave-8 MXFP8-hybrid draft round from config geometry:
    /// - MXFP8 (`fc` + 5x`[q, o, gate, up, down]`): `446,054,400 B`
    /// - BF16 (`hidden_norm`, `norm`, + 5x`[k, v, conv_base/proj, 4 norms]`): `85,465,600 B`
    /// - Total served VRAM = `531,520,000 B` (`candidate_selector.*` never uploaded).
    const fn draft_round_mxfp8_byte_floor_geom(dims: [usize; 9]) -> usize {
        let [n_layers, h, feature_dim, q_dim, kv_dim, conv_p, ksz, head_dim, inter] = dims;
        let per_layer_mxfp8 = Self::mxfp8_pair_bytes(q_dim, h)
            + Self::mxfp8_pair_bytes(h, q_dim)
            + 2 * Self::mxfp8_pair_bytes(inter, h)
            + Self::mxfp8_pair_bytes(h, inter);
        let per_layer_bf16 =
            (2 * h + 2 * head_dim + 2 * kv_dim * h + 2 * (ksz * ksz * h + conv_p * h)) * 2;
        n_layers * (per_layer_mxfp8 + per_layer_bf16)
            + Self::mxfp8_pair_bytes(h, feature_dim)
            + 4 * h
    }

    /// Served GPU weight bytes of ONE Wave-8 MXFP8-hybrid draft round (`531,520,000 B`),
    /// matching `aks_core::capacity::DFLASH2_SERVED_WEIGHT_BYTES`.
    pub const DRAFT_ROUND_MXFP8_BYTE_FLOOR: usize = 531_520_000;

    /// Computes exact MXFP8 `candidate_selector.*` VRAM footprint `[selector_rank, hidden_size, vocab_size]`:
    /// - `hidden_projection.weight`: `[256, 2560]` MXFP8 (`655,360 + 20,480 = 675,840 B`)
    /// - `predecessor_codebook`: `[248320, 256]` MXFP8 (`63,569,920 + 1,986,560 = 65,556,480 B`)
    /// - `successor_codebook`: `[248320, 256]` MXFP8 (`63,569,920 + 1,986,560 = 65,556,480 B`)
    /// - Total selector VRAM = `131,788,800 B` (`~125.68 MiB`, zero duplicate BF16 copies).
    const fn selector_mxfp8_bytes_geom(dims: [usize; 3]) -> usize {
        let [rank, hidden, vocab] = dims;
        Self::mxfp8_pair_bytes(rank, hidden) + 2 * Self::mxfp8_pair_bytes(vocab, rank)
    }

    /// Resident GPU weight bytes for native MXFP8 `candidate_selector.*` (`131,788,800 B`).
    pub const SELECTOR_MXFP8_BYTES: usize = Self::selector_mxfp8_bytes_geom([256, 2560, 248_320]);

    /// Served MXFP8-hybrid weight floor from a runtime config.
    pub fn draft_round_mxfp8_floor_bytes(cfg: &DFlash2Config) -> usize {
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        Self::draft_round_mxfp8_byte_floor_geom([
            cfg.num_hidden_layers,
            cfg.hidden_size,
            cfg.feature_dim(),
            q_dim,
            kv_dim,
            cfg.conv_proj_rows(),
            cfg.conv_kernel_size,
            cfg.head_dim,
            cfg.intermediate_size,
        ])
    }

    /// Native MXFP8 `candidate_selector.*` VRAM bytes for a runtime config.
    pub fn selector_mxfp8_bytes(cfg: &DFlash2Config) -> usize {
        Self::selector_mxfp8_bytes_geom([cfg.selector_rank, cfg.hidden_size, cfg.vocab_size])
    }

    const _DRAFT_ROUND_MXFP8_GEOM_EQ_FLOOR: () = assert!(
        Self::draft_round_mxfp8_byte_floor_geom([5, 2560, 12800, 4096, 1024, 640, 2, 128, 7680])
            == Self::DRAFT_ROUND_MXFP8_BYTE_FLOOR
            && Self::SELECTOR_MXFP8_BYTES == 131_788_800
    );

    /// Loads DFlash 2 weights from a `.safetensors` checkpoint onto the GPU (stream-quantizing
    /// `fc` + 5x`[q, o, gate, up, down]` directly into MXFP8 with zero duplicate BF16 in VRAM).
    ///
    /// Fails fast on retired NVFP4 `.aksie` containers (checked by extension and file magic)
    /// and propagates all I/O errors directly.
    pub fn load_from_path(
        path: impl AsRef<Path>,
        stream: &Arc<CudaStream>,
        config_override: Option<DFlash2Config>,
    ) -> Result<Self> {
        let path = path.as_ref();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("aksie"))
        {
            bail!(
                "DFlash 2 NVFP4 .aksie checkpoint {} is retired; supply native BF16 model.safetensors",
                path.display()
            );
        }
        {
            let mut f = File::open(path)
                .with_context(|| format!("open DFlash 2 weights {}", path.display()))?;
            let mut magic = [0u8; 8];
            f.read_exact(&mut magic)
                .with_context(|| format!("read DFlash 2 header magic from {}", path.display()))?;
            if &magic == b"AKSIE\x01\x00\x00" {
                bail!(
                    "DFlash 2 NVFP4 .aksie container {} (AKSIE magic) is retired; supply native BF16 model.safetensors",
                    path.display()
                );
            }
        }
        Self::load_from_safetensors(path, stream, config_override)
    }

    /// Streams active served tensors (`531,520,000 B` == `DRAFT_ROUND_MXFP8_BYTE_FLOOR`) from
    /// `model.safetensors` onto the GPU in ONE pass (`<= 48 MiB` reusable host staging RAM +
    /// `POSIX_FADV_DONTNEED`):
    /// - `fc` + 5x`[q, o, gate, up, down]` -> stream-quantized directly into MXFP8 (`F8_E4M3` + `UE8M0/32`).
    /// - `k`, `v`, `conv2`, norms -> uploaded as BF16.
    /// - Dormant `candidate_selector.*` tensors (`255,590,400 B`) are skipped.
    pub fn load_from_safetensors(
        path: impl AsRef<Path>,
        stream: &Arc<CudaStream>,
        config_override: Option<DFlash2Config>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (header, data_offset, file_len) =
            SafeTensorsHeader::read_from_file(&path).map_err(|e| {
                anyhow::anyhow!(
                    "read DFlash 2 safetensors header {}: {}",
                    path.display(),
                    e
                )
            })?;
        let config = load_config_for_weights(&path, config_override)?;
        header.validate_dflash2(&config).map_err(|e| {
            anyhow::anyhow!("validate DFlash 2 safetensors {}: {}", path.display(), e)
        })?;
        header.validate_file_bounds(file_len).map_err(|e| {
            anyhow::anyhow!(
                "validate DFlash 2 safetensors bounds {}: {}",
                path.display(),
                e
            )
        })?;

        let file = File::open(&path)
            .with_context(|| format!("open DFlash 2 safetensors {}", path.display()))?;
        #[cfg(unix)]
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                0,
                file_len as libc::off_t,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }

        let h = config.hidden_size;
        let mut bf16_stage = Vec::new();
        let mut w_stage = Vec::new();
        let mut s_stage = Vec::new();

        let mut total_bytes = 0usize;
        let (fc, fc_scale) = online_mxfp8::upload_safetensors_bf16_as_mxfp8(
            stream,
            &file,
            &header,
            data_offset,
            "fc.weight",
            h,
            config.feature_dim(),
            &mut bf16_stage,
            &mut w_stage,
            &mut s_stage,
        )?;
        total_bytes += fc.len() + fc_scale.len();

        let hidden_norm = upload_bf16_tensor_from_file(
            stream,
            &file,
            &header,
            data_offset,
            "hidden_norm.weight",
            &[h],
            &mut bf16_stage,
            &mut total_bytes,
        )?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let layer = DFlash2LayerGpuWeights::upload_from_safetensors_file(
                stream,
                &file,
                &header,
                data_offset,
                &config,
                l,
                &mut bf16_stage,
                &mut w_stage,
                &mut s_stage,
            )?;
            total_bytes += layer.total_bytes;
            layers.push(layer);
        }

        let norm = upload_bf16_tensor_from_file(
            stream,
            &file,
            &header,
            data_offset,
            "norm.weight",
            &[h],
            &mut bf16_stage,
            &mut total_bytes,
        )?;

        let r = config.selector_rank;
        let v = config.vocab_size;
        let (candidate_hidden_proj, candidate_hidden_proj_scale) =
            online_mxfp8::upload_safetensors_bf16_as_mxfp8(
                stream,
                &file,
                &header,
                data_offset,
                "candidate_selector.hidden_projection.weight",
                r,
                h,
                &mut bf16_stage,
                &mut w_stage,
                &mut s_stage,
            )?;
        total_bytes += candidate_hidden_proj.len() + candidate_hidden_proj_scale.len();

        let (predecessor_codebook, predecessor_codebook_scale) =
            online_mxfp8::upload_safetensors_bf16_as_mxfp8(
                stream,
                &file,
                &header,
                data_offset,
                "candidate_selector.predecessor_codebook",
                v,
                r,
                &mut bf16_stage,
                &mut w_stage,
                &mut s_stage,
            )?;
        total_bytes += predecessor_codebook.len() + predecessor_codebook_scale.len();

        let (successor_codebook, successor_codebook_scale) =
            online_mxfp8::upload_safetensors_bf16_as_mxfp8(
                stream,
                &file,
                &header,
                data_offset,
                "candidate_selector.successor_codebook",
                v,
                r,
                &mut bf16_stage,
                &mut w_stage,
                &mut s_stage,
            )?;
        total_bytes += successor_codebook.len() + successor_codebook_scale.len();

        drop(bf16_stage);
        drop(w_stage);
        drop(s_stage);

        stream
            .synchronize()
            .context("synchronize stream after DFlash 2 weight upload")?;

        #[cfg(unix)]
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                0,
                file_len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }

        let expected_bytes =
            Self::draft_round_mxfp8_floor_bytes(&config) + Self::selector_mxfp8_bytes(&config);
        ensure!(
            total_bytes == expected_bytes,
            "DFlash 2 MXFP8-hybrid VRAM mismatch: uploaded {total_bytes} B != expected {expected_bytes} B"
        );

        Ok(Self {
            config,
            weights_path: path,
            precision: DFlash2PrecisionKind::Mxfp8,
            total_bytes,
            fc,
            fc_scale,
            hidden_norm,
            layers,
            norm,
            candidate_hidden_proj: Some(candidate_hidden_proj),
            candidate_hidden_proj_scale: Some(candidate_hidden_proj_scale),
            predecessor_codebook: Some(predecessor_codebook),
            predecessor_codebook_scale: Some(predecessor_codebook_scale),
            successor_codebook: Some(successor_codebook),
            successor_codebook_scale: Some(successor_codebook_scale),
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }
}

// =============================================================================
// Fused draft round — the AKS_FUSED serving path for the DFlash 2 draft round
// =============================================================================

// --- launch geometry: mirror of rustgpu `kernels/fused.rs`, asserted not inferred.
// A grid other than FUSED_CTAS at FUSED_BLOCK is not a tuning knob: the grid
// barrier only works with every CTA resident (CONTRACT.md "Host API").

/// Resident CTAs of the fused program (`FUSED_CTAS`, fused.rs:51).
/// K07: DERIVED from `fused_profile::CTAS` (SM_COUNT x CTAS_PER_SM), the same
/// host authority `n_bound_composed` and `FUSED_INC` resolve through, so a shape
/// change moves this mirror instead of leaving it to drift at 376.
pub const FUSED_DRAFT_CTAS: u32 = crate::fused_profile::CTAS;
/// Block shape `(32,8,1)` (FUSED_TX/FUSED_TY, fused.rs:52-53; block is 32*8 = 256 threads).
pub const FUSED_DRAFT_BLOCK: (u32, u32, u32) = (32, 8, 1);
/// Arrivals folded per published bump: `FUSED_INC`, CONTRACT.md.
/// K07: DERIVED, never typed -- the draft arm's copy of the ONE folded bump
/// count (`fused_profile::FUSED_INC` == rustgpu `fused.rs::FUSED_INC`); the
/// `== 47` below stays a CHECK that both arms agree, not a source.
pub const FUSED_DRAFT_INC: u64 = crate::fused_profile::FUSED_INC as u64;
// The counter-line geometry the draft bank uses is derived once, next to the
// bank itself: `DRAFT_CTR_LINE_WORDS` / `DRAFT_GRP_LINES` / `DRAFT_BANK` and
// the resulting `DRAFT_CTR_BANK_WORDS`.

// --- blob geometry (CONTRACT.md "Stage ids and the blob", frozen) ------------

/// u64 slots per stage window (`ARG_STRIDE`).
const DRAFT_ARG_STRIDE: usize = 64;
/// First drafter stage id (`D_BASE`).
pub const DRAFT_D_BASE: u32 = 64;
/// One past the last drafter stage id (`D_MAX`).
pub const DRAFT_D_MAX: usize = 96;
/// Drafter layers fused into the unified weight space (`DFLASH2_NUM_LAYERS`).
/// This is not a free parameter: the blob's weight band bakes exactly 5 rows
/// per column — host `wslot(sid, col, l) = sid*64 + 16 + col*5 + l`
/// (`fused_args_draft_weights.rs:1004`, stride from `DRAFT_NUM_LAYERS` at
/// `:214`) and the device ports dereference `u64[5]` arrays at window slots
/// 16/21/26/31/36/41/46/51 (`fused_st_dq_qkv_prep_nvfp4.rs`, "run returns for
/// `l >= 5`"). [`DFlash2FusedDraftSpec::check`] refuses any other count, and
/// `fused_draft.rs` mirrors the same number device-side (`DRAFT_BAND_ROWS`).
pub const DRAFT_UNIFIED_LAYERS: u32 = 5;

const _: () = assert!(n_bound_draft_host(DRAFT_UNIFIED_LAYERS) == 2);
/// The whole-program blob: `D_MAX * ARG_STRIDE` = 96 * 64 = 6144 u64 = 48 KB,
/// allocated once and shared with the base decode program. Drafter windows live
/// in `[64*64, 96*64) = [4096, 6144)`. `fused_args.rs` still sizes the blob at
/// 2304 (S_MAX 36 * 64) until PLAN row 4 lands the frozen size; until then this
/// gate makes AKS_FUSED=1 + drafter a loud refusal, which is the correct
/// behavior — it must NOT quietly pass on a too-small blob.
pub const DRAFT_BLOB_U64: usize = DRAFT_D_MAX * DRAFT_ARG_STRIDE;

const _: () = assert!(DRAFT_BLOB_U64 == 6144);
const _: () = assert!((FUSED_DRAFT_CTAS as usize).is_multiple_of(8) && FUSED_DRAFT_INC == 47);

// --- draft boundary arithmetic (record/fuse/NBOUND.md, DRAFT-ORDER.md §2) ----
// One source of the counting rule, three uses of it: `fused_draft.rs`'s
// `n_bound_draft()` walks the `b!()` sites of the served body statement by
// statement, this host mirror derives the same number from the same interval
// decomposition, and `DFlash2FusedDraftSpec::check` compares the two (device vs
// host) at boot so a drift is a refusal instead of a spin. There is no third
// literal: the superseded copies were this mirror's `n_layers * 20 + 5 + 19 + 8`
// = 132 (which counted 50 CTA-local `sync_threads` convergences as boundaries
// they are not), `DRAFT-ORDER.md` §4's 82 intervals + 50, and the device's
// pre-head-tail 79.

/// Intervals of device work per drafter LAYER under Stage-7D counter-chained draft (`0` grid
/// barriers per layer; all 5 layers chain via `d_ctr_base` counters inside `draft_round_bf16`).
pub const DRAFT_INTERVALS_PER_LAYER: u32 = 0;
/// Boundaries per drafter layer under Stage-7D counter-chained draft (`0` per layer).
pub const DRAFT_BOUNDARIES_PER_LAYER: u32 = 0;
/// Round-fixed boundaries under Stage-7D fused draft: `1` prologue barrier + `1` epilogue
/// closing barrier = `2` (`n_bound_draft(5) == 2`, `n_bound_draft(1) == 2`).
pub const DRAFT_PHASE_BOUNDARIES: u32 = 2;
/// Separate `kv_prep` boundaries per drafter layer outside the layer loop (`0` under
/// Stage-7D; `kv_prep` runs inline inside L.1).
pub const DRAFT_KV_PREP_INTERVALS_PER_LAYER: u32 = 0;

/// Total intervals the served draft round executes per launch. Equal to the
/// boundary count BY CONSTRUCTION — every served interval carries exactly one
/// `b!()`, and a stage's internal `sync_n`/`sync_n_id` convergences are CTA-
/// local work inside that one interval, not boundaries. Kept as its own
/// function because `DRAFT-ORDER.md`'s census is per-interval.
pub const fn n_intervals_draft_host(n_layers: u32) -> u32 {
    n_layers * (DRAFT_INTERVALS_PER_LAYER + DRAFT_KV_PREP_INTERVALS_PER_LAYER)
        + DRAFT_PHASE_BOUNDARIES
}

/// Host mirror of `fused_draft.rs` `n_bound_draft()`, DERIVED from the interval
/// walk above: `0 * n_layers + 2`, i.e. 2 at the served 5 layers. The value
/// handed in through `DFlash2FusedDraftSpec::n_bound` is what the launch
/// actually uses; this mirror exists only so boot can compare device against
/// host and refuse on disagreement.
pub const fn n_bound_draft_host(n_layers: u32) -> u32 {
    n_layers * DRAFT_BOUNDARIES_PER_LAYER + DRAFT_PHASE_BOUNDARIES
}

const _: () = assert!(n_bound_draft_host(5) == 2);
const _: () = assert!(n_bound_draft_host(1) == 2);
const _: () = assert!(
    DRAFT_BOUNDARIES_PER_LAYER
        == DRAFT_INTERVALS_PER_LAYER + DRAFT_KV_PREP_INTERVALS_PER_LAYER,
    "the per-layer boundary term must equal loop intervals plus kv_prep intervals"
);
const _: () = assert!(
    n_bound_draft_host(5) == n_intervals_draft_host(5),
    "NBOUND.md: one boundary per served interval — a drift here means an interval \
     lost its b!() or a CTA-local convergence was billed as a boundary"
);


/// PTX entry the fused draft program exports.
pub const FUSED_DRAFT_ENTRY: &str = "fused_draft";

/// PTX entry the composed target+drafter launch exports.
pub const FUSED_COMPOSE_ENTRY: &str = "fused_compose";

/// Everything `fused_args_draft.rs` (row 42) + `fused_args_draft_weights.rs`
/// (row 43) must expose to the host before the draft path can boot. Handed to
/// [`DFlash2Runtime::init`] by the boot wiring (row 1).
#[derive(Debug, Clone, Copy)]
pub struct DFlash2FusedDraftSpec {
    /// Device base of the ONE 6144-u64 blob (== `FusedArgs::args_ptr()`: the
    /// drafter windows live inside the blob the base launch uses — allocating a
    /// second blob would put the draft stages' slots where no barrier target
    /// waits).
    pub blob_ptr: u64,
    /// Blob length in u64; must be exactly [`DRAFT_BLOB_U64`].
    pub blob_u64_len: usize,
    /// Drafter layer count (5 for `DFLASH2_NUM_LAYERS`).
    pub n_layers: u32,
    /// Boundaries the draft program executes per launch (`n_bound_draft()`).
    pub n_bound: u32,
    /// Session count the row-42 session table was bound for; rounds must stay
    /// under it. Filled in by `init`.
    ///
    /// G-SESSIONS (P1-KERNEL W2): this is the number `launch_round` indexes sessions
    /// by, so `check()` refuses a zero like every other field of this struct.
    /// What it is NOT: the admitted-session ledger. Both producers count the
    /// drafter's ALLOCATED forward-buffer vec (`rt.bufs.len()` —
    /// `native_engine::install_fused_draft_side`'s
    /// `let n_sess = rt.bufs.len().max(1);`, over the sets built by
    /// `let n_sess = me.agents.max(1);` from `me.agents`, itself
    /// `batch_size()` clamped to `[1, AGENTS_MAX]`), and both floor it, which
    /// is why the live zero is masked rather than visible; the floors are the
    /// DEFER'd lines and `DFlash2Runtime::init` no longer carries one. (Those
    /// native_engine.rs lines move under this wave — anchor on the symbols.)
    pub n_sessions: usize,
    /// Base of the draft program's `done` line. Owned by
    /// `native_engine::install_fused_draft_side`, which allocates the WHOLE bank
    /// as one `alloc_zeros` and publishes its three bases into SID 95's blob
    /// window too: two banks would mean the launch args and the blob disagree
    /// about which counter a boundary publishes to, and `stage_sync` would then
    /// release a bank nobody reads.
    pub done_ptr: u64,
    /// Base of the draft bank's group lines = `done_ptr + 32 words`.
    pub grp_ptr: u64,
    /// Base of the draft bank's epoch line = the bank's last 16 words.
    pub epoch_ptr: u64,
    /// Device base of the SID-95 draft-output slab (`d_fused_draft_out`), the
    /// handoff the verify pass reads. Same owner as the counters, same reason.
    pub draft_out_ptr: u64,
}

/// u64 words of one counter line (rustgpu `STAGE_STRIDE`, which `stage_sync`
/// indexes as `stage * STAGE_STRIDE`).
const DRAFT_CTR_LINE_WORDS: usize = 16;
/// Group lines reserved per stage index (rustgpu `STAGE_GROUPS`).
const DRAFT_GRP_LINES: usize = 188;
/// Group lines the draft leg indexes: 376 resident CTAs folded 8:1.
const DRAFT_GRP_ACTIVE_LINES: usize = 47;
/// The stage index the draft program arrives on (CONTRACT.md `DRAFT_BANK`).
const DRAFT_BANK: usize = 1;
/// Words the `done` region spans so `done[DRAFT_BANK * STAGE_STRIDE]` lands
/// inside the allocation. The bank's owner (`native_engine`) puts `grp` here.
pub const DRAFT_DONE_WORDS: usize = (DRAFT_BANK + 1) * DRAFT_CTR_LINE_WORDS;
/// Words the `grp` region spans so
/// `grp[(DRAFT_BANK * STAGE_GROUPS + 46) * STAGE_STRIDE]` lands inside it. The
/// bank's owner puts `epoch` after this many words.
pub const DRAFT_GRP_WORDS: usize =
    (DRAFT_BANK * DRAFT_GRP_LINES + DRAFT_GRP_ACTIVE_LINES) * DRAFT_CTR_LINE_WORDS;
/// The whole bank its owner allocates: done + grp + one epoch line.
pub const DRAFT_CTR_BANK_WORDS: usize =
    DRAFT_DONE_WORDS + DRAFT_GRP_WORDS + DRAFT_CTR_LINE_WORDS;

const _: () = assert!(
    DRAFT_DONE_WORDS == 32 && DRAFT_GRP_WORDS == 3760 && DRAFT_CTR_BANK_WORDS == 3808,
    "draft bank = 32 done + 3760 grp + 16 epoch u64 (30,464 B); stage_sync's \
     `stage * STRIDE` addressing at DRAFT_BANK=1 is what sets these"
);

impl DFlash2FusedDraftSpec {
    /// Pure boot-time profile gate — the "blob/bind/profile" of the
    /// refuse-or-fallback rule. Every refusal names its cause loudly so nobody
    /// mistakes it for a transient and reboots into the eager ladder.
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.blob_ptr != 0,
            "AKS_FUSED=1 refuses to start: fused-draft spec blob_ptr is null — the blob \
             base must come from the same FusedArgs that owns the base launch (row 1 wiring), \
             two blobs means two disagreeing barrier windows."
        );
        ensure!(
            self.done_ptr != 0 && self.grp_ptr != 0 && self.epoch_ptr != 0,
            "AKS_FUSED=1 refuses to start: fused-draft counters were not handed over \
             (done={:#x} grp={:#x} epoch={:#x}) — `install_fused_draft_side` owns the one \
             {DRAFT_CTR_BANK_WORDS}-word bank and must pass its three bases here; a draft \
             round that allocates its own bank arrives at counters the blob never published \
             to.",
            self.done_ptr,
            self.grp_ptr,
            self.epoch_ptr
        );
        ensure!(
            self.grp_ptr == self.done_ptr + (DRAFT_DONE_WORDS * 8) as u64
                && self.epoch_ptr
                    == self.done_ptr + ((DRAFT_DONE_WORDS + DRAFT_GRP_WORDS) * 8) as u64,
            "AKS_FUSED=1 refuses to start: fused-draft counter bases are not one bank \
             (done={:#x} grp={:#x} epoch={:#x}; grp must be done+{} B and epoch done+{} B). \
             Three separate allocations let the group atomics land on the epoch line, which \
             is how a barrier releases on a stage that never ran.",
            self.done_ptr,
            self.grp_ptr,
            self.epoch_ptr,
            DRAFT_DONE_WORDS * 8,
            (DRAFT_DONE_WORDS + DRAFT_GRP_WORDS) * 8
        );
        ensure!(
            self.draft_out_ptr != 0,
            "AKS_FUSED=1 refuses to start: SID 95's draft-output slab is null — the verify \
             pass would read the proposal from whatever the allocator left there."
        );
        ensure!(
            self.blob_u64_len == DRAFT_BLOB_U64,
            "AKS_FUSED=1 refuses to start: fused-draft blob length {blob_u64_len} != the frozen \
             CONTRACT.md size {DRAFT_BLOB_U64} u64 (D_MAX 96 x ARG_STRIDE 64). fused_args.rs is \
             still on the pre-drafter size until PLAN row 4 lands — the draft windows \
             [4096, 6144) do not exist yet, so booting would bind weights into nothing.",
            blob_u64_len = self.blob_u64_len
        );
        ensure!(
            self.n_layers == DRAFT_UNIFIED_LAYERS,
            "AKS_FUSED=1 refuses to start: drafter n_layers={} != DRAFT_UNIFIED_LAYERS {} — \
             the unified weight space bakes exactly 5 rows per weight column (`wslot` = \
             16 + col*5 + l, fused_args_draft_weights.rs; the per-layer `u64[5]` arrays the \
             fused_st_dq_* ports dereference). Below 5 the bind hosts columns no layer loop \
             walks; above 5 the ports RETURN for `l >= 5` (their frozen contract: 'every \
             per-layer table has exactly 5 entries'), so the extra layers would bill \
             boundaries while reading NO weights — the silent work-skip the Phase-1 gate \
             exists to refuse, and the 82-pin of n_bound_draft_host/DRAFT-ORDER would price \
             a different program than the blob binds.",
            self.n_layers,
            DRAFT_UNIFIED_LAYERS
        );
        ensure!(
            self.n_bound > 0,
            "AKS_FUSED=1 refuses to start: fused-draft n_bound is 0 — a program with no \
             boundaries has no barrier and no DRAFT-ORDER.md line count."
        );
        // G-SESSIONS (P1-KERNEL W2): `n_sessions` was the one field of this spec no
        // gate read, and it is the number `DFlash2FusedDraft::launch_round`
        // indexes sessions by (its `session >= n_sessions` refusal, which
        // builds [`draft_session_gate_error`], plus the K10 `session == 0`
        // arm right after it).
        // Read what a zero actually looks like here: every live producer floors
        // the count before it reaches this struct — `batch_size()`'s
        // `clamp(1, AGENTS_MAX)` (native_engine.rs:327-334, a stable anchor),
        // `let n_sess = me.agents.max(1);` feeding the forward-buffer-vec build
        // (native_engine.rs:4268), and `let n_sess = rt.bufs.len().max(1);` in
        // `install_fused_draft_side` feeding the spec literal's
        // `n_sessions: n_sess` — and that function already bails when
        // `rt.bufs.first()` is None (its "the drafter has no session 0
        // buffers" context), so its floor is a no-op over a non-empty vec. So
        // THIS arm does not fire on today's served boot — the masked zero
        // arrives as 1; it is the gate the boot lands on the moment those floors
        // are dropped or the count is derived from the ledger, and the unit test
        // `fused_draft_spec_refuses_zero_sessions` is the proof it fires at all.
        // The floors are in G-NATIVE's file (DEFER; the two `let n_sess` lines
        // above are where they sat at measurement time, and they move under this
        // wave — anchor on the symbols). The `DFlash2Runtime::init` floor, which
        // this file did own, is gone: that arm now refuses instead of inventing
        // a phantom session 0.
        ensure!(
            self.n_sessions > 0,
            "AKS_FUSED=1 refuses to start: fused-draft n_sessions is 0 — a launch with no \
             session to index. Every round would die at `launch_round`'s session gate \
             (`session 0 >= 0`) with a message that reads like a batch bug rather than a boot \
             wiring bug, and the windows it would have used are session 0's — which do not \
             exist at zero. NOTE what this arm cannot see from inside a pure \
             check: `n_sessions` is the drafter's ALLOCATED forward-buffer-set count \
             (`rt.bufs.len()`, in `native_engine::install_fused_draft_side`), not the \
             admitted-session ledger, and three `.max(1)`/`clamp(1, ..)` floors upstream \
             (`batch_size()`, the `me.agents.max(1)` that builds `rt.bufs`, and \
             `rt.bufs.len().max(1)` at the spec literal) mean a zero-admission boot arrives \
             here as 1, not 0. Drop those floors and derive the count from the ledger; this \
             arm is what refuses then."
        );
        let derived = n_bound_draft_host(self.n_layers);
        ensure!(
            self.n_bound == derived,
            "AKS_FUSED=1 refuses to start: fused-draft n_bound disagrees device-vs-host — \
             device/blob value {device} vs host derivation {derived} (= {DRAFT_BOUNDARIES_PER_LAYER} \
             boundaries x {n_layers} layers + {DRAFT_PHASE_BOUNDARIES} round-fixed; the same \
             walk also counts {n_intervals} intervals, and boundaries == intervals because every \
             served interval carries exactly one b!() — NBOUND.md / DRAFT-ORDER.md §4). The barrier target and the \
             V6 expectation come from different numbers, so the round either spins at the first \
             boundary the device never publishes or releases early on a stage that never ran — \
             and every ms/round number would measure the wrong program. Fallback to the eager \
             ladder is NOT allowed here.",
            device = self.n_bound,
            n_layers = self.n_layers,
            n_intervals = n_intervals_draft_host(self.n_layers)
        );
        Ok(())
    }
}

/// The ONE-launch DFlash 2 draft round: `fused_draft` entry + the blob handle +
/// its own monotone barrier counters. Deliberately `'static` (no model/engine
/// references) so it lives inside `DFlash2Runtime` inside `NativeModel`.
pub struct DFlash2FusedDraft {
    /// The `fused_draft` PTX entry from the shared rust-gpu module.
    f: CudaFunction,
    /// Barrier counters, ONE bank `alloc_zeros`-ed by
    /// `native_engine::install_fused_draft_side` and never written by host code
    /// again — there is deliberately no reset method (rule 4: no per-launch
    /// resets; resetting them re-targets a boundary that already passed and the
    /// next barrier releases early on a stage that never ran).
    ///
    /// The draft program gets its OWN bank because its launch index `L` counts
    /// draft rounds, not base tokens: sharing the base `done`/`grp`/`epoch`
    /// lines would make launch L's boundary k wait on `(L*n_bound_draft + k)`
    /// against a counter fed with `(L*n_bound_decode + k)` — a guaranteed spin.
    /// Inside that bank it arrives on stage index `DRAFT_BANK`, which is why the
    /// three bases are one allocation's offsets and not three allocations: the
    /// device addresses `done[stage*16]` and `grp[(stage*188 + bx/8)*16]`, so
    /// separate buffers would put the group atomics on the epoch line.
    /// Validated geometry (kept for `n_bound()`/session bounds/audit, and the
    /// source of the three counter bases + the SID-95 slab).
    spec: DFlash2FusedDraftSpec,
    /// Host-side launch counter: monotone, used only for the V6 expectation
    /// (`launches * n_bound`) — never read by the device.
    launches: u64,
}

/// The `launch_round` session-gate message, split out as a pure `fn` so the
/// zero-session case is provable without a device (see
/// `fused_draft_spec_refuses_zero_sessions`). Two shapes, deliberately not one:
/// `n_sessions == 0` is a boot-wiring failure — a spec whose session count came
/// from an empty/floored `rt.bufs.len()` rather than the admitted-session ledger
/// — while `session >= n_sessions` with `n_sessions > 0` is a real batch bug.
/// Collapsing them is how a phantom session reaches a launch unnoticed.
pub(crate) fn draft_session_gate_error(session: usize, n_sessions: usize) -> String {
    if n_sessions == 0 {
        format!(
            "fused draft round: session {session} >= allocated session buffer count 0 — the \
             spec carries ZERO sessions, so no index can ever be legal. This is a boot-wiring \
             failure, not a batch bug: `n_sessions` counts the drafter's allocated \
             forward-buffer sets (`rt.bufs.len()` in `native_engine::install_fused_draft_side`, \
             handed to the spec literal), and the `.max(1)`/`clamp(1, AGENTS_MAX)` floors \
             upstream (`batch_size()`, the `me.agents.max(1)` that builds `rt.bufs`, and \
             `rt.bufs.len().max(1)`) mean a zero-admission boot normally arrives as 1 rather \
             than 0. `DFlash2FusedDraftSpec::check()`'s `n_sessions > 0` arm is the gate meant \
             to refuse this before any launch exists."
        )
    } else {
        format!(
            "fused draft round: session {session} >= allocated session buffer count {n_sessions}"
        )
    }
}

impl DFlash2FusedDraft {
    /// Validate the profile, load the entry, adopt the blob AND the one counter
    /// bank the engine owns. Any failure is fatal to `AKS_FUSED=1` boot by
    /// construction: this returns `Err`, [`DFlash2Runtime::init`] propagates it,
    /// and the caller must not recover.
    ///
    /// # Safety
    /// All device pointers in `spec` must refer to valid, live CUDA allocations owned by
    /// the same context as `stream` and `module` for the entire lifetime of the returned handle.
    pub unsafe fn build(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        spec: &DFlash2FusedDraftSpec,
    ) -> Result<Self> {
        spec.check()?;
        let f = module.load_function(FUSED_DRAFT_ENTRY).map_err(|e| {
            anyhow::anyhow!(
                "AKS_FUSED=1 refuses to start: `{FUSED_DRAFT_ENTRY}` is not exported by this \
                 build's ptx/rustgpu_sm120a.ptx (no eager fallback exists): {e}"
            )
        })?;
        let _ = stream;
        eprintln!(
            "[fused-draft] draft round = ONE `{FUSED_DRAFT_ENTRY}` launch: grid {}x{:?}, \
             n_bound={} (host-derived {} over {} layers; boot gate proved them equal), blob \
             {DRAFT_BLOB_U64} u64 shared with the base program (draft windows [{}, {DRAFT_D_MAX}) \
             x {DRAFT_ARG_STRIDE}), counters monotone (one {DRAFT_CTR_BANK_WORDS}-word bank)",
            FUSED_DRAFT_CTAS,
            FUSED_DRAFT_BLOCK,
            spec.n_bound,
            n_bound_draft_host(spec.n_layers),
            spec.n_layers,
            DRAFT_D_BASE,
        );
        Ok(Self {
            f,
            spec: *spec,
            launches: 0,
        })
    }

    /// The single launch of one whole draft round. Argument order mirrors
    /// `native_engine.rs` `FusedDecode::launch` (fused.rs:161-165): the two
    /// descriptor tables, the argument blob, `aux`, geometry, then the three
    /// counters. Plain `launch_builder`, NOT `launch_ex`: the fused program has
    /// no `griddepcontrol`, and the programmatic-serialization attribute would
    /// let the round start ahead of the staging copies that feed it.
    ///
    /// `aux` carries the session slot (see the report: row 41 must confirm the
    /// drafter reads the session index from `aux`, exactly where the base
    /// passes 0 for decode).
    ///
    /// `bufs`/`anchor_tok`/`blk_pos_base`/`block` mirror the tail of
    /// `dflash2_forward::launch_dflash2_draft_round`'s signature (`:3402-3405`)
    /// and are consumed BEFORE the launch by `stage_fused_draft_round`: the eager
    /// launchers narrow `bufs.draft_block` and stage the anchor + the
    /// `d_draft_meta` window quad inside their own bodies, and this arm runs no
    /// body, so it must do both or the round replays the previous window
    /// (`record/fuse/cert/dq-pos_stamp.md` §1.1 items 1/4).
    ///
    /// Capture-safety (rule 4): all scalar/device arguments are fixed addresses
    /// owned by this struct or passed by the caller at boot; nothing allocates,
    /// syncs, or reads back here — the staging is the same pinned-buffer write +
    /// async H2D the eager graph round enqueues ahead of its replay
    /// (`dflash2_forward.rs:3473`) — so a round captured as a graph node replays
    /// like `mode::FUSED` does, and correctness comes from the counters being
    /// the generation, not from host state.
    ///
    /// # Safety
    /// `dt`, `wt`, `self.spec` device pointers, and `bufs` must remain valid on `stream`'s
    /// CUDA context until the launched `fused_draft` grid completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_round(
        &mut self,
        stream: &Arc<CudaStream>,
        dt: u64,
        wt: u64,
        session: usize,
        bufs: &mut crate::dflash2_forward::DFlash2ForwardBuffers,
        anchor_tok: u32,
        blk_pos_base: usize,
        block: usize,
    ) -> Result<()> {
        // The session gate lives HERE, not only in
        // `DFlash2Runtime::run_draft_round_fused`: the engine's own runtime
        // (`native_engine.rs` `DFlash2EngineRuntime`) owns `fused_draft` plus
        // `bufs: Vec<DFlash2ForwardBuffers>` and does NOT embed
        // `DFlash2Runtime` (whose sessions are `DFlash2GpuState`), so the
        // serving round cannot route through that wrapper at all — this is the
        // one place both entries pass. `record/fuse/cert/dq-pos_stamp.md` §3:
        // every operand word was snapshotted from session 0
        // (`install_fused_draft_side` takes `rt.bufs.first()`), so an unbound
        // `session` would silently share one window set.
        // G-SESSIONS: the zero case gets its own words — `n_sessions == 0` is a boot
        // wiring failure, not "this session index is out of this batch", and a
        // message that conflates the two is how a phantom session reaches a
        // launch unnoticed. The message is a pure fn so the host-only unit test
        // can prove it.
        if session >= self.spec.n_sessions {
            return Err(anyhow::anyhow!(
                "{}",
                draft_session_gate_error(session, self.spec.n_sessions)
            ));
        }
        // Multi-session bind: `FusedArgs::stamp_token` rebinds windows 64..=91 to
        // `rt.bufs[session]` via `rebind_draft_session` before each launch, and
        // `stage_fused_draft_round` below updates `bufs.d_draft_meta` / `d_block_ids`
        // / `d_draft_ids` for `session`.
        // The round's row count, anchor and context window reach the device the
        // same way they do on the eager ladder — through `bufs`, which the
        // launcher narrows and stages itself. This arm runs no launcher body,
        // so it runs `stage_fused_draft_round` (see its doc for why
        // `bufs.ctx_len` is read, never advanced, here) BEFORE the launch: the
        // `d_draft_meta` quad is what served ids 73/75/76 read their window
        // through, and `d_block_ids[0]` is the anchor the slab echoes back.
        unsafe {
            crate::dflash2_forward::stage_fused_draft_round(
                stream,
                bufs,
                anchor_tok,
                blk_pos_base,
                block,
            )?;
        }
        let args = self.spec.blob_ptr;
        let aux = session as u64;
        let (nl, nb) = (self.spec.n_layers, self.spec.n_bound);
        // The three counter bases are the engine bank's offsets, adopted at
        // build; they are the same addresses the blob's SID-95 window carries,
        // so a boundary published by the launch is visible to anything that
        // reads the bank through the blob.
        let (done, grp, epoch) = (
            self.spec.done_ptr,
            self.spec.grp_ptr,
            self.spec.epoch_ptr,
        );
        // `Ctx::is_barrier_walk` (rustgpu) treats a null weight table as the
        // build's body-free boundary walk, whose blob is zeroed on purpose. This
        // launch is a served round, so a zero `wt` here would disarm every
        // condition-3 refusal in the drafter's ports and turn a lost operand
        // install back into the silent no-op those refusals exist to kill.
        anyhow::ensure!(
            dt != 0 && wt != 0,
            "fused_draft refuses to launch with a null descriptor/weight table (dt={dt} wt={wt}): \
             the ports would read it as the build's barrier walk and stay silent on unfilled windows"
        );
        unsafe {
            stream
                .launch_builder(&self.f)
                .arg(&dt)
                .arg(&wt)
                .arg(&args)
                .arg(&aux)
                .arg(&nl)
                .arg(&nb)
                .arg(&done)
                .arg(&grp)
                .arg(&epoch)
                .launch(LaunchConfig {
                    grid_dim: (FUSED_DRAFT_CTAS, 1, 1),
                    block_dim: FUSED_DRAFT_BLOCK,
                    shared_mem_bytes: 0,
                })
        }
        .context("fused_draft launch (one DFlash 2 draft round)")?;
        self.launches += 1;
        Ok(())
    }

    /// Session gate + optional host draft staging for a composed `fused_spec_round`
    /// launch (`SPEC_ROUND_BANK = 7`), valid for both greedy (`temperature <= 0.0`) and
    /// GPU-native stochastic Gumbel-Max (`temperature > 0.0`, `top_p >= 1.0 && top_k == 0 && min_p <= 0.0`),
    /// as well as both Linear-`W` and `SPEC_FLAG_TREE2_VERIFY` (`block == 8`) solo rounds.
    /// When `skip_stage` is true, the preceding round's GPU `SPEC_FLAG_GPU_SPEC_ADVANCE` (`1 << 6`)
    /// already updated `d_block_ids_i32[0]`, `d_draft_ids[0]`, and `d_draft_meta[0..4]` on device,
    /// so all 3 host H2D copies are elided.
    ///
    /// # Safety
    /// `bufs` and its pinned staging buffers must outlive all work enqueued on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_spec_round(
        &mut self,
        stream: &Arc<CudaStream>,
        session: usize,
        bufs: &mut crate::dflash2_forward::DFlash2ForwardBuffers,
        anchor_tok: u32,
        blk_pos_base: usize,
        block: usize,
        skip_stage: bool,
    ) -> Result<()> {
        if session >= self.spec.n_sessions {
            return Err(anyhow::anyhow!(
                "{}",
                draft_session_gate_error(session, self.spec.n_sessions)
            ));
        }
        if !skip_stage {
            unsafe {
                crate::dflash2_forward::stage_fused_draft_round(
                    stream,
                    bufs,
                    anchor_tok,
                    blk_pos_base,
                    block,
                )?;
            }
        } else {
            bufs.draft_block = block.clamp(2, bufs.config.block_size);
        }
        self.launches += 1;
        Ok(())
    }

    /// Session gate + width-8 staging for a solo `SPEC_FLAG_TREE2_VERIFY`-armed
    /// `fused_spec_round` launch (`TREE2_VERIFY_WIDTH = 8`), compatible with
    /// `SPEC_FLAG_GPU_SPEC_ADVANCE` (`skip_stage = true`) and both greedy (`temperature <= 0.0`)
    /// and GPU-native stochastic Gumbel-Max (`temperature > 0.0`) sampling.
    ///
    /// # Safety
    /// `bufs` and its pinned staging buffers must outlive all work enqueued on `stream`.
    pub unsafe fn prepare_spec_round_tree2(
        &mut self,
        stream: &Arc<CudaStream>,
        session: usize,
        bufs: &mut crate::dflash2_forward::DFlash2ForwardBuffers,
        anchor_tok: u32,
        blk_pos_base: usize,
        skip_stage: bool,
    ) -> Result<()> {
        let tree_w = validate_spec_round_mode(
            crate::fused_args_draft::TREE2_VERIFY_WIDTH,
            bufs.config.block_size,
            crate::fused_args_draft::SPEC_FLAG_TREE2_VERIFY,
        )?;
        unsafe {
            self.prepare_spec_round(
                stream,
                session,
                bufs,
                anchor_tok,
                blk_pos_base,
                tree_w,
                skip_stage,
            )
        }
    }

    /// Session gate + `CopyIndex` token staging for a `SPEC_FLAG_COPY_INDEX_BYPASS`-armed
    /// `fused_spec_round` launch (valid for BOTH greedy `temperature <= 0.0` AND GPU-native
    /// stochastic Gumbel-Max `temperature > 0.0` with `top_p >= 1.0 && top_k == 0 && min_p <= 0.0`;
    /// always linear suffix tokens, never `SPEC_FLAG_TREE2_VERIFY`). Stages
    /// `[anchor_tok, copy_toks...]` into `d_block_ids_i32` (`<= 32 B` async H2D) and omits
    /// `d_draft_ids`/`d_draft_meta` H2D when `skip_meta_stage` is true
    /// (`SPEC_FLAG_GPU_SPEC_ADVANCE` already advanced them on GPU).
    ///
    /// # Safety
    /// `bufs` and its pinned staging buffers must outlive all work enqueued on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prepare_spec_round_copy_index(
        &mut self,
        stream: &Arc<CudaStream>,
        session: usize,
        bufs: &mut crate::dflash2_forward::DFlash2ForwardBuffers,
        anchor_tok: u32,
        copy_toks: &[u32],
        blk_pos_base: usize,
        skip_meta_stage: bool,
    ) -> Result<()> {
        if session >= self.spec.n_sessions {
            return Err(anyhow::anyhow!(
                "{}",
                draft_session_gate_error(session, self.spec.n_sessions)
            ));
        }
        unsafe {
            crate::dflash2_forward::stage_copy_index_round(
                stream,
                bufs,
                anchor_tok,
                copy_toks,
                blk_pos_base,
                skip_meta_stage,
            )?;
        }
        self.launches += 1;
        Ok(())
    }

    #[inline]
    pub fn n_bound(&self) -> u32 {
        self.spec.n_bound
    }
    #[inline]
    pub fn launches(&self) -> u64 {
        self.launches
    }
    #[inline]
    pub fn blob_ptr(&self) -> u64 {
        self.spec.blob_ptr
    }
    /// The three counter bases. Exposed so the boot wiring (row 1) can hand
    /// them to the row-42 builder for any draft stage with *internal*
    /// boundaries (the router pattern, fused_args.rs A_DONE/A_GRP/A_EPOCH):
    /// the blob window those stages read must name THESE counters, and that
    /// bake has to happen before the final static upload.
    #[inline]
    pub fn done_ptr(&self) -> u64 {
        self.spec.done_ptr
    }
    #[inline]
    pub fn grp_ptr(&self) -> u64 {
        self.spec.grp_ptr
    }
    #[inline]
    pub fn epoch_ptr(&self) -> u64 {
        self.spec.epoch_ptr
    }
    /// The SID-95 draft-output slab, so the verify path reads the same buffer
    /// the fused round wrote (and the same one the blob's window carries).
    #[inline]
    pub fn draft_out_ptr(&self) -> u64 {
        self.spec.draft_out_ptr
    }

    /// Cumulative boundaries the device has actually published, from the
    /// monotone `done` line (`done[k] / FUSED_INC` summed). NOT capture-safe —
    /// it syncs and copies the whole done region — so it is the V6 harness call
    /// (`DFlash2Runtime::audit_draft_boundaries`), never a per-round serving
    /// cost. The counters are never reset, so the cumulative value IS the
    /// generation, which is what makes a captured replay auditable after the
    /// fact (CONTRACT.md "never reset").
    ///
    /// The copy spans all `DRAFT_DONE_WORDS` (2 stage lines) rather than the one
    /// the draft leg uses, because `stage_sync` addresses `done[stage *
    /// STAGE_STRIDE]` with `stage = DRAFT_BANK`: reading only line 0 would sum
    /// the unused stage-0 stripe and report 0 for a round that ran.
    ///
    /// # Safety
    /// `self.done_ptr()` must point to a valid device buffer of at least `DRAFT_DONE_WORDS` `u64`s
    /// on `stream`'s CUDA context.
    pub unsafe fn executed_boundaries(&self, stream: &Arc<CudaStream>) -> Result<u64> {
        let mut words = [0u64; DRAFT_DONE_WORDS];
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut words, self.done_ptr()) }
            .map_err(|e| anyhow::anyhow!("fused draft done readback: {e:?}"))?;
        stream
            .synchronize()
            .context("fused draft done readback sync")?;
        Ok(boundaries_from_done_words(&words))
    }
}

/// Pure half of [`DFlash2FusedDraft::executed_boundaries`]: each published
/// boundary bumps the `done` line by `FUSED_INC` (376 CTAs / 8-fold arrival),
/// so executed boundaries = sum(words) / 47.
pub fn boundaries_from_done_words(words: &[u64]) -> u64 {
    words.iter().sum::<u64>() / FUSED_DRAFT_INC
}

/// Returns `true` when `AKS_DRAFT_TIME` diagnostic logging is enabled in the environment.
#[inline]
pub fn draft_timing_enabled() -> bool {
    std::env::var("AKS_DRAFT_TIME").is_ok()
}

/// Validate a solo speculative round's `(block, max_block, spec_mode_flags)` contract and
/// return the effective verify width:
/// - Refuses `SPEC_FLAG_TREE2_VERIFY` combined with `SPEC_FLAG_COPY_INDEX_BYPASS`
///   (`CopyIndex` verifies linear suffix tokens, never Tree-2).
/// - When `SPEC_FLAG_TREE2_VERIFY` is armed (with or without `SPEC_FLAG_GPU_SPEC_ADVANCE`),
///   requires `max_block >= 8` and `block == 8` (`TREE2_VERIFY_WIDTH`).
/// - On linear / `CopyIndex` rounds, clamps `block` into `2..=max_block.max(2)`.
pub fn validate_spec_round_mode(
    block: usize,
    max_block: usize,
    spec_mode_flags: u64,
) -> Result<usize> {
    let tree2_on = (spec_mode_flags & crate::fused_args_draft::SPEC_FLAG_TREE2_VERIFY) != 0;
    let copy_on = (spec_mode_flags & crate::fused_args_draft::SPEC_FLAG_COPY_INDEX_BYPASS) != 0;
    if tree2_on {
        ensure!(
            !copy_on,
            "fused_spec_round refuses SPEC_FLAG_TREE2_VERIFY combined with SPEC_FLAG_COPY_INDEX_BYPASS: \
             CopyIndex bypass carries linear suffix tokens and must clear SPEC_FLAG_TREE2_VERIFY"
        );
        let req_w = crate::fused_args_draft::TREE2_VERIFY_WIDTH;
        ensure!(
            max_block >= req_w && block == req_w,
            "fused_spec_round refuses SPEC_FLAG_TREE2_VERIFY with block={block} (max_block={max_block}): \
             canonical Tree-2 solo verification requires width {req_w}"
        );
        return Ok(req_w);
    }
    Ok(block.clamp(2, max_block.max(2)))
}

/// Public facade over [`crate::fused_args_draft::arm_tree2_verify_blob`]: stamps Window-94
/// Tree-2 ABI words (`6076`, `6077`, `6078`) and toggles `SPEC_FLAG_TREE2_VERIFY` in `6066`.
#[inline]
pub fn arm_tree2_verify_blob(blob: &mut [u64], win_path_ptr: u64, enable: bool) -> Result<()> {
    crate::fused_args_draft::arm_tree2_verify_blob(blob, win_path_ptr, enable)
}

/// Public facade over [`crate::fused_args_tail::is_gpu_gumbel_native`]: returns `true` for
/// BOTH greedy (`temperature <= 0.0`) AND stochastic (`temperature > 0.0`) configs whenever
/// `top_k <= 32 && top_p > 0.0 && top_p <= 1.0 && min_p >= 0.0 && min_p < 1.0` (so `CopyIndex`
/// bypass, `Tree-2`, and `GPU_SPEC_ADVANCE` run 100% on the fused GPU sampler).
#[inline]
pub const fn spec_round_sampling_gpu_native(
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
) -> bool {
    crate::fused_args_tail::is_gpu_gumbel_native(temperature, top_p, top_k, min_p)
}

/// Public facade over [`crate::fused_args_tail::stamp_verify_top_filter`]: stamps
/// `V_SM_LOGITS_OUT` (`1317`) and `V_SM_TOPK..=V_SM_MINP` (`1336..=1338`) in the verify tail shadow.
#[inline]
pub fn stamp_spec_round_top_filter(
    blob: &mut [u64; crate::fused_args_tail::BLOB_U64],
    d_verify_logits_scratch: u64,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
) {
    crate::fused_args_tail::stamp_verify_top_filter(
        blob,
        d_verify_logits_scratch,
        temperature,
        top_k,
        top_p,
        min_p,
    );
}

/// Public facade over [`crate::fused_args_tail::advance_verify_gumbel_step`]: monotonically
/// advances the Gumbel-Max verify step by `accepted_drafts + 1`.
#[inline]
pub const fn spec_round_advance_gumbel_step(step: u32, accepted_drafts: u32) -> u32 {
    crate::fused_args_tail::advance_verify_gumbel_step(step, accepted_drafts)
}

/// Public facade over [`crate::fused_args_tail::stamp_verify_tail_sampling`]: stamps
/// `(V_SM_STEP, V_SM_SEED, V_SM_TEMP)` (`1318..=1320`) in the verify tail shadow with zero allocations.
#[inline]
pub fn stamp_spec_round_tail_sampling(
    blob: &mut [u64; crate::fused_args_tail::BLOB_U64],
    step: u32,
    seed: u32,
    temperature: f32,
) {
    crate::fused_args_tail::stamp_verify_tail_sampling(blob, step, seed, temperature);
}

/// Public facade over [`crate::fused_args_tail::advance_verify_tail_step`]: advances
/// `V_SM_STEP` (`1318`) in place by `accepted_drafts + 1` and returns the updated step.
#[inline]
pub fn advance_spec_round_tail_step(
    blob: &mut [u64; crate::fused_args_tail::BLOB_U64],
    accepted_drafts: u32,
) -> u32 {
    crate::fused_args_tail::advance_verify_tail_step(blob, accepted_drafts)
}

pub mod prefix_cache {
    use std::collections::{HashMap, VecDeque};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{SystemTime, UNIX_EPOCH};

    use anyhow::{Result, ensure};
    use cudarc::driver::sys;

    pub use crate::dflash2_forward::DraftCtxTransferDesc;

    /// Tokens per paged K8V4 KV page (`crate::KV_PAGE_TOKENS == 512`).
    pub const KV_PAGE_TOKENS: usize = crate::KV_PAGE_TOKENS;

    /// Bytes per position per window for the 4 K8V4 planes (`[kcode, kscale, vcode, vscale]`).
    pub const K8V4_PLANE_BPP: [usize; 4] = [512, 4, 256, 32];

    /// Total bytes per position per QSA window across all 4 K8V4 planes (`804 B`).
    pub const K8V4_BYTES_PER_POS_PER_WINDOW: usize = 512 + 4 + 256 + 32;

    /// Number of QSA layers carrying Lightning Indexer state (`d_idx_k_cache` & `d_idx_tail_state`).
    pub const IDX_QSA_LAYERS: usize = 12;

    /// Tokens compressed into one E4M3 QSA Lightning Indexer block (`fused_st_qsa_prep.rs:1209`).
    pub const IDX_BLOCK_TOKENS: usize = 4;

    /// Bytes per compressed E4M3 indexer key vector (`128` dims x `1 B`).
    pub const IDX_BLOCK_BYTES: usize = 128;

    /// Compressed indexer blocks per `512`-token KV page (`512 / 4 = 128`).
    pub const IDX_BLOCKS_PER_PAGE: usize = KV_PAGE_TOKENS / IDX_BLOCK_TOKENS;

    /// Bytes of `d_idx_k_cache` per QSA layer for one full `512`-token page (`16,384 B` = `16 KiB`).
    pub const IDX_PAGE_BYTES_PER_LAYER: usize = IDX_BLOCKS_PER_PAGE * IDX_BLOCK_BYTES;

    /// Total `d_idx_k_cache` bytes across all `12` QSA layers for one full `512`-token page (`196,608 B` = `192 KiB`).
    pub const IDX_PAGE_BYTES: usize = IDX_QSA_LAYERS * IDX_PAGE_BYTES_PER_LAYER;

    /// Partial-block carry slots per QSA layer in `d_idx_tail_state` (`[12, agents, 3, 128]` BF16).
    pub const IDX_TAIL_SLOTS: usize = 3;

    /// Bytes per QSA layer per session in `d_idx_tail_state` (`3 * 128 * 2 = 768 B`).
    pub const IDX_TAIL_LAYER_BYTES: usize = IDX_TAIL_SLOTS * IDX_BLOCK_BYTES * 2;

    /// Total `d_idx_tail_state` bytes for one session across all `12` QSA layers (`9,216 B`).
    pub const IDX_TAIL_SESSION_BYTES: usize = IDX_QSA_LAYERS * IDX_TAIL_LAYER_BYTES;

    /// Minimum `/proc/meminfo` refresh interval (`100 ms` = `10 Hz`) in [`CachedHostMemMonitor`] (`L5-A2`).
    pub const HOST_MEM_POLL_INTERVAL_MS: u64 = 100;

    /// Default Tier-L1 VRAM CoW recurrence checkpoint slots (`K_vram = 4` -> `472 MB`
    /// funded from `PrefillArena` / `Batch::k1` reclaim; active for ALL `agents >= 1`).
    pub const DEFAULT_VRAM_CKPT_SLOTS: usize = 4;

    /// Upper bound on `AKS_VRAM_CKPT_SLOTS` (`8` slots = `944 MB`, preserving `>= 8 GB` G-CAP).
    pub const MAX_VRAM_CKPT_SLOTS: usize = 8;

    /// Default Tier-L2 pinned host slab budget (`2 GiB`) when `eviction_safe >= 10 GiB` post-PLE
    /// (e.g. `40+ GiB` free host RAM with `28.80 GB` unpinned PLE, or `>= 10 GiB` with pinned PLE).
    pub const DEFAULT_PINNED_SLAB_BYTES: usize = 2_048 * 1024 * 1024;

    /// Tight-RAM Tier-L2 pinned slab budget (`1 GiB`) when `eviction_safe` is between
    /// `MIN_HOST_FREE_BYTES + 1 GiB` and `10 GiB` post-PLE — sufficient for a full `47K`
    /// multi-turn KV+recurrence+draft-ctx snapshot (`~680..900 MiB`) without exhausting the slab.
    pub const TIGHT_PINNED_RING_BYTES: usize = 1_024 * 1024 * 1024;

    /// Low-RAM fallback pinned double-buffered transfer ring cap (`256 MiB`) when host headroom
    /// is too tight for `TIGHT_PINNED_RING_BYTES` (`>= 6.0 GB + 256 MiB` post-PLE).
    pub const LOW_RAM_PINNED_RING_BYTES: usize = 256 * 1024 * 1024;

    /// Minimum post-PLE `eviction_safe` headroom (`10 GiB`) required to arm the full `2 GiB` pinned slab
    /// while staying strictly under the `< 60 GiB` Host RAM cap (`28.80 GB` PLE + `>= 6 GB` floor).
    pub const POST_PLE_COMFORT_AVAILABLE_BYTES: u64 = 10 * 1024 * 1024 * 1024;

    /// Exact unpinned Host-RAM PLE n-gram table size (`28,800,138,524 B`, matching `aksie_loader.rs` & `ple_pin_leg.sh`).
    pub const PLE_HOST_TABLE_EXACT_BYTES: u64 = 28_800_138_524;

    /// Resolve Tier-L1 VRAM recurrence slot count (`AKS_VRAM_CKPT_SLOTS`, default `4`, `0..=8`).
    /// Fails fast on non-UTF-8, unparseable, or out-of-range values instead of silently ignoring/clamping.
    pub fn vram_ckpt_slot_budget() -> usize {
        match std::env::var("AKS_VRAM_CKPT_SLOTS") {
            Err(std::env::VarError::NotPresent) => DEFAULT_VRAM_CKPT_SLOTS,
            Err(std::env::VarError::NotUnicode(raw)) => {
                panic!("AKS_VRAM_CKPT_SLOTS is not valid UTF-8: {raw:?}")
            }
            Ok(raw) => {
                let n = raw.trim().parse::<usize>().unwrap_or_else(|e| {
                    panic!("AKS_VRAM_CKPT_SLOTS={raw:?} is not a valid usize: {e}")
                });
                assert!(
                    n <= MAX_VRAM_CKPT_SLOTS,
                    "AKS_VRAM_CKPT_SLOTS={n} exceeds MAX_VRAM_CKPT_SLOTS={MAX_VRAM_CKPT_SLOTS}"
                );
                n
            }
        }
    }

    #[inline]
    fn now_epoch_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    /// Lock-free `10 Hz` TTL-cached `/proc/meminfo` monitor (`L5-A2`) avoiding synchronous procfs
    /// reads on every Tier-L2 prefix insert/eviction while supporting deterministic snapshots in tests.
    pub struct CachedHostMemMonitor {
        mem_total: AtomicU64,
        mem_available: AtomicU64,
        swap_total: AtomicU64,
        swap_free: AtomicU64,
        last_refresh_ms: AtomicU64,
        valid: AtomicBool,
        static_override: bool,
    }

    impl CachedHostMemMonitor {
        fn new_live() -> Self {
            Self {
                mem_total: AtomicU64::new(0),
                mem_available: AtomicU64::new(0),
                swap_total: AtomicU64::new(0),
                swap_free: AtomicU64::new(0),
                last_refresh_ms: AtomicU64::new(0),
                valid: AtomicBool::new(false),
                static_override: false,
            }
        }

        /// Process-wide shared `10 Hz` `/proc/meminfo` monitor (zero per-cache threads).
        pub fn global() -> &'static Self {
            static GLOBAL: OnceLock<CachedHostMemMonitor> = OnceLock::new();
            GLOBAL.get_or_init(Self::new_live)
        }

        /// Deterministic monitor pinned to `snap` (never reads `/proc/meminfo`, for unit tests).
        pub fn with_static_snapshot(snap: aks_core::capacity::HostMemSnapshot) -> Self {
            Self {
                mem_total: AtomicU64::new(snap.mem_total_bytes),
                mem_available: AtomicU64::new(snap.mem_available_bytes),
                swap_total: AtomicU64::new(snap.swap_total_bytes),
                swap_free: AtomicU64::new(snap.swap_free_bytes),
                last_refresh_ms: AtomicU64::new(u64::MAX),
                valid: AtomicBool::new(true),
                static_override: true,
            }
        }

        /// Update a static test snapshot atomically (e.g., to simulate host RAM pressure).
        pub fn update_static_snapshot(&self, snap: aks_core::capacity::HostMemSnapshot) {
            self.mem_total.store(snap.mem_total_bytes, Ordering::Relaxed);
            self.mem_available
                .store(snap.mem_available_bytes, Ordering::Relaxed);
            self.swap_total.store(snap.swap_total_bytes, Ordering::Relaxed);
            self.swap_free.store(snap.swap_free_bytes, Ordering::Relaxed);
            self.valid.store(true, Ordering::Release);
        }

        fn load_cached(&self) -> Option<aks_core::capacity::HostMemSnapshot> {
            if !self.valid.load(Ordering::Acquire) {
                return None;
            }
            Some(aks_core::capacity::HostMemSnapshot {
                mem_total_bytes: self.mem_total.load(Ordering::Relaxed),
                mem_available_bytes: self.mem_available.load(Ordering::Relaxed),
                swap_total_bytes: self.swap_total.load(Ordering::Relaxed),
                swap_free_bytes: self.swap_free.load(Ordering::Relaxed),
            })
        }

        /// Force a fresh `/proc/meminfo` read (returns the pinned snapshot on static test monitors).
        /// Fails fast with `Err` and invalidates the cache on procfs failure instead of silently
        /// returning stale host-memory numbers.
        pub fn force_refresh(&self) -> Result<aks_core::capacity::HostMemSnapshot> {
            if self.static_override {
                return self.load_cached().ok_or_else(|| {
                    anyhow::anyhow!("CachedHostMemMonitor: static test snapshot is uninitialized")
                });
            }
            match aks_core::capacity::HostMemSnapshot::read_proc() {
                Ok(snap) => {
                    self.mem_total.store(snap.mem_total_bytes, Ordering::Relaxed);
                    self.mem_available
                        .store(snap.mem_available_bytes, Ordering::Relaxed);
                    self.swap_total.store(snap.swap_total_bytes, Ordering::Relaxed);
                    self.swap_free.store(snap.swap_free_bytes, Ordering::Relaxed);
                    self.last_refresh_ms.store(now_epoch_ms(), Ordering::Relaxed);
                    self.valid.store(true, Ordering::Release);
                    Ok(snap)
                }
                Err(e) => {
                    self.valid.store(false, Ordering::Release);
                    Err(anyhow::anyhow!(
                        "CachedHostMemMonitor::force_refresh failed reading /proc/meminfo: {e}"
                    ))
                }
            }
        }

        /// Read the cached snapshot (refreshing at most once per `HOST_MEM_POLL_INTERVAL_MS = 100 ms`).
        /// Returns `None` if a refresh fails (never serves stale numbers after a failed refresh).
        pub fn snapshot(&self) -> Option<aks_core::capacity::HostMemSnapshot> {
            if self.static_override {
                return self.load_cached();
            }
            let now = now_epoch_ms();
            let last = self.last_refresh_ms.load(Ordering::Relaxed);
            if self.valid.load(Ordering::Acquire)
                && now.saturating_sub(last) < HOST_MEM_POLL_INTERVAL_MS
            {
                return self.load_cached();
            }
            self.force_refresh().ok()
        }
    }

    /// Compute the PLE-safe Tier-L2 pinned slab budget from `snap` after deducting `unpinned_ple_bytes`
    /// (`capacity.rs::HostMemSnapshot::eviction_safe_available_bytes`, `L5-A2`).
    ///
    /// Guarantees we never pin KV pages into the `28.80 GB` unpinned Host-RAM PLE page cache or the
    /// `6.0 GB` `MIN_HOST_FREE_BYTES` floor (`< 60 GiB` Host RAM invariant).
    pub fn pinned_slab_budget_bytes_for(
        snap: &aks_core::capacity::HostMemSnapshot,
        unpinned_ple_bytes: u64,
    ) -> usize {
        let safe = snap.eviction_safe_available_bytes(unpinned_ple_bytes);
        if safe >= POST_PLE_COMFORT_AVAILABLE_BYTES {
            DEFAULT_PINNED_SLAB_BYTES
        } else if safe >= aks_core::capacity::MIN_HOST_FREE_BYTES + TIGHT_PINNED_RING_BYTES as u64 {
            TIGHT_PINNED_RING_BYTES
        } else if safe
            >= aks_core::capacity::MIN_HOST_FREE_BYTES + LOW_RAM_PINNED_RING_BYTES as u64
        {
            LOW_RAM_PINNED_RING_BYTES
        } else {
            0
        }
    }

    fn parse_pinned_mb_env(var_name: &str) -> Option<usize> {
        match std::env::var(var_name) {
            Err(std::env::VarError::NotPresent) => None,
            Err(std::env::VarError::NotUnicode(raw)) => {
                panic!("{var_name} is not valid UTF-8: {raw:?}")
            }
            Ok(raw) => {
                let mb = raw.trim().parse::<usize>().unwrap_or_else(|e| {
                    panic!("{var_name}={raw:?} is not a valid usize: {e}")
                });
                Some(mb.checked_mul(1024 * 1024).unwrap_or_else(|| {
                    panic!("{var_name}={mb} overflows usize bytes")
                }))
            }
        }
    }

    /// Resolve Tier-L2 pinned host slab budget using the live `unpinned_ple_bytes` footprint.
    /// Honors `AKS_PREFIX_PINNED_MB` (primary) and additive `AKS_PINNED_SLAB_MB` override;
    /// otherwise defaults to `2048 MiB` when post-PLE headroom `>= 10 GiB` (e.g. `40+ GiB` free
    /// host RAM or `>= 16 GiB` with pinned PLE), degrading smoothly to `1024 MiB` -> `256 MiB` ->
    /// `0` on tight/low-RAM hosts so PLE shards are never evicted into `6.8 ms/tok` NVMe faults.
    /// Fails fast on invalid env overrides or unreadable `/proc/meminfo`.
    pub fn pinned_slab_budget_bytes_with_ple(unpinned_ple_bytes: u64) -> usize {
        if let Some(bytes) = parse_pinned_mb_env("AKS_PREFIX_PINNED_MB") {
            return bytes;
        }
        if let Some(bytes) = parse_pinned_mb_env("AKS_PINNED_SLAB_MB") {
            return bytes;
        }
        let snap = CachedHostMemMonitor::global()
            .force_refresh()
            .expect("pinned_slab_budget_bytes: failed reading /proc/meminfo for PLE-safe slab sizing");
        pinned_slab_budget_bytes_for(&snap, unpinned_ple_bytes)
    }

    /// Resolve Tier-L2 pinned host slab budget (`AKS_PREFIX_PINNED_MB` / `AKS_PINNED_SLAB_MB`,
    /// default `2048 MiB` when `eviction_safe_available_bytes(28.80 GB PLE) >= 10 GiB`,
    /// auto-degrading to `1024 MiB` -> `256 MiB` -> `0` on tight/low-RAM hosts so PLE shards are
    /// never evicted into `6.8 ms/tok` NVMe faults).
    /// Fails fast on invalid env overrides or unreadable `/proc/meminfo`.
    pub fn pinned_slab_budget_bytes() -> usize {
        pinned_slab_budget_bytes_with_ple(PLE_HOST_TABLE_EXACT_BYTES)
    }

    /// Largest `512`-token KV page boundary strictly below `n_prompt` (`L5-A2`).
    /// Exact `512`-token pages satisfy `pos % 4 == 0` (`d_idx_tail_state` empty) and match
    /// `KV_PAGE_TOKENS` cleanly without wasting up to `1,023` tokens on `chunk_align = 1024`.
    #[inline]
    pub const fn aligned_page_checkpoint_boundary(n_prompt: usize) -> usize {
        if n_prompt <= KV_PAGE_TOKENS {
            0
        } else {
            ((n_prompt - 1) / KV_PAGE_TOKENS) * KV_PAGE_TOKENS
        }
    }

    /// Exact ReAct end-of-prefill checkpoint boundary (`n_prompt`, captured after the final
    /// Wide-W prefill chunk completes without splitting `(n_prompt - 1) + 1`, `#1291` #2).
    /// Next-turn ReAct continuations are strictly longer (`turn_next.len() > n_prompt`) and
    /// reuse `100%` of the prior prompt via `longest_prefix_match_exact` (preserving
    /// `d_idx_tail_state` when `n_prompt % 4 != 0`).
    #[inline]
    pub const fn react_tail_checkpoint_boundary(n_prompt: usize) -> usize {
        n_prompt
    }

    /// Recommended checkpoint boundaries for a prompt of `n_prompt` tokens (`L5-A2`, `#1291` #2):
    /// - Emits the largest `512`-token KV page boundary strictly below `n_prompt` when
    ///   `n_prompt > 512` (or `128` when `192 <= n_prompt <= 512`, keeping both halves
    ///   `>= 64` Wide-W rows so short identical/branched prefix probes hit while never
    ///   creating a `(n_prompt - 1) + 1` 1-row masked tail).
    /// - When `save_react_tail` is true and `n_prompt >= 128` with at least `64` tokens past
    ///   the aligned boundary, also emits `n_prompt` (`== end_off`, so prefill is never split
    ///   and the snapshot is taken cleanly after the final Wide-W chunk completes).
    pub fn recommended_checkpoint_boundaries(n_prompt: usize, save_react_tail: bool) -> Vec<usize> {
        let mut out = Vec::with_capacity(2);
        let page_ckpt = aligned_page_checkpoint_boundary(n_prompt);
        let aligned_ckpt = if page_ckpt > 0 {
            page_ckpt
        } else if n_prompt >= 192 {
            128
        } else {
            0
        };
        if aligned_ckpt > 0 {
            out.push(aligned_ckpt);
        }
        if save_react_tail && n_prompt >= 128 {
            let tail_ckpt = react_tail_checkpoint_boundary(n_prompt);
            if tail_ckpt >= aligned_ckpt + 64 {
                out.push(tail_ckpt);
            }
        }
        out.sort_unstable();
        out
    }

    #[inline]
    const fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// 64-bit content hash chaining `(parent_hash, page_tokens[0..512])` (splitmix64 / xxHash64
    /// style avalanche mixer, zero external dependencies).
    #[inline]
    pub fn hash_kv_page(parent_hash: u64, page_tokens: &[u32]) -> u64 {
        const PRIME1: u64 = 0x9E37_79B1_85EB_CA87;
        const PRIME2: u64 = 0xC2B2_AE3D_27D4_EB4F;
        const PRIME3: u64 = 0x1656_67B1_9E37_79F9;

        let mut h = splitmix64(parent_hash ^ ((page_tokens.len() as u64).wrapping_mul(PRIME1)));
        let (pairs, rem) = page_tokens.as_chunks::<2>();
        for &[a, b] in pairs {
            let lane = (a as u64) | ((b as u64) << 32);
            h ^= lane.wrapping_mul(PRIME2).rotate_left(31).wrapping_mul(PRIME1);
            h = h.rotate_left(27).wrapping_mul(PRIME1).wrapping_add(PRIME3);
        }
        if let Some(&tail) = rem.first() {
            h ^= (tail as u64).wrapping_mul(PRIME1);
            h = h.rotate_left(23).wrapping_mul(PRIME2).wrapping_add(PRIME3);
        }
        splitmix64(h ^ (page_tokens.len() as u64))
    }

    /// Compute rolling page content hashes for every full `512`-token page of `tokens`
    /// plus the final exact prefix hash (incorporating any partial tail `< 512` tokens).
    pub fn hash_prefix_chain(tokens: &[u32]) -> (Vec<u64>, u64) {
        let full_pages = tokens.len() / KV_PAGE_TOKENS;
        let mut page_hashes = Vec::with_capacity(full_pages);
        let mut h = 0u64;
        for lp in 0..full_pages {
            let start = lp * KV_PAGE_TOKENS;
            h = hash_kv_page(h, &tokens[start..start + KV_PAGE_TOKENS]);
            page_hashes.push(h);
        }
        let rem_start = full_pages * KV_PAGE_TOKENS;
        let exact_key = if rem_start < tokens.len() {
            hash_kv_page(h, &tokens[rem_start..])
        } else {
            h
        };
        (page_hashes, exact_key)
    }

    /// A single contiguous (or coalesced multi-page) H2D/D2H transfer descriptor for CUDA 13.5
    /// `cuMemcpyBatchAsync_v2`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct CopySpan {
        pub dst: u64,
        pub src: u64,
        pub bytes: usize,
    }

    /// Page-aligned K8V4 plane geometry passed once from `NativeModel`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct KvPoolGeom {
        /// `[d_kcode, d_kscale, d_vcode, d_vscale]` device base pointers.
        pub plane_bases: [u64; 4],
        /// `[512, 4, 256, 32]` bytes per position per window.
        pub plane_bpp: [usize; 4],
        /// `pool_pages * KV_PAGE_TOKENS` total positions per QSA window in the paged pool.
        pub pool_positions: usize,
        /// Number of QSA windows (`12`, or `13` when MTP KV window is active).
        pub kv_windows: usize,
    }

    impl KvPoolGeom {
        /// Total bytes of one `rows`-position page slice across all 4 planes and `kv_windows`.
        #[inline]
        pub const fn page_slice_bytes(&self, rows: usize) -> usize {
            let bpp_sum =
                self.plane_bpp[0] + self.plane_bpp[1] + self.plane_bpp[2] + self.plane_bpp[3];
            rows * self.kv_windows * bpp_sum
        }

        /// Byte offset of `(plane, window)` within a plane-major `PinnedKvPage` holding `page_rows`.
        #[inline]
        pub const fn host_plane_window_offset(
            &self,
            plane: usize,
            window: usize,
            page_rows: usize,
        ) -> usize {
            let mut off = 0usize;
            let mut p = 0usize;
            while p < plane {
                off += self.kv_windows * page_rows * self.plane_bpp[p];
                p += 1;
            }
            off + window * page_rows * self.plane_bpp[plane]
        }

        /// Device VA of `(plane, window, phys_page)` in the paged KV pool.
        #[inline]
        pub const fn dev_page_va(&self, plane: usize, window: usize, phys_page: u32) -> u64 {
            let pos_off = window * self.pool_positions + (phys_page as usize) * KV_PAGE_TOKENS;
            self.plane_bases[plane] + (pos_off * self.plane_bpp[plane]) as u64
        }
    }

    /// Coalesce adjacent contiguous `CopySpan` entries (`prev.dst + prev.bytes == next.dst` AND
    /// `prev.src + prev.bytes == next.src`) and drop empty zero-byte spans.
    pub fn coalesce_copy_spans(spans: &[CopySpan]) -> Vec<CopySpan> {
        let mut out: Vec<CopySpan> = Vec::with_capacity(spans.len());
        for &s in spans {
            if s.bytes == 0 {
                continue;
            }
            if let Some(last) = out.last_mut()
                && last.dst.saturating_add(last.bytes as u64) == s.dst
                && last.src.saturating_add(last.bytes as u64) == s.src
            {
                last.bytes = last.bytes.saturating_add(s.bytes);
                continue;
            }
            out.push(s);
        }
        out
    }

    /// Build coalesced K8V4 page transfer spans between paged VRAM `phys_pages` and
    /// plane-major pinned host pages `host_page_ptrs` (`rows_total` positions across
    /// `ceil(rows_total / 512)` pages; `h2d = true` copies Host -> Device, `false` Device -> Host).
    pub fn build_kv_page_copy_spans(
        geom: &KvPoolGeom,
        phys_pages: &[u32],
        host_page_ptrs: &[u64],
        rows_total: usize,
        h2d: bool,
    ) -> Result<Vec<CopySpan>> {
        if rows_total == 0 {
            return Ok(Vec::new());
        }
        let n_pages = rows_total.div_ceil(KV_PAGE_TOKENS);
        ensure!(
            phys_pages.len() >= n_pages && host_page_ptrs.len() >= n_pages,
            "build_kv_page_copy_spans: need {n_pages} pages (got phys={}, host={})",
            phys_pages.len(),
            host_page_ptrs.len(),
        );
        let mut raw = Vec::with_capacity(4 * geom.kv_windows * n_pages);
        for plane in 0..4 {
            let bpp = geom.plane_bpp[plane];
            if bpp == 0 {
                continue;
            }
            for w in 0..geom.kv_windows {
                for lp in 0..n_pages {
                    let rows = (rows_total - lp * KV_PAGE_TOKENS).min(KV_PAGE_TOKENS);
                    let bytes = rows * bpp;
                    let dev_va = geom.dev_page_va(plane, w, phys_pages[lp]);
                    let host_va = host_page_ptrs[lp]
                        + geom.host_plane_window_offset(plane, w, rows) as u64;
                    let (dst, src) = if h2d {
                        (dev_va, host_va)
                    } else {
                        (host_va, dev_va)
                    };
                    raw.push(CopySpan { dst, src, bytes });
                }
            }
        }
        // Never coalesce across distinct `KvPool` plane allocations or distinct `PinnedKvPage`
        // `cuMemHostAlloc` allocations: CUDA rejects a single memcpy span crossing two
        // VA-adjacent allocation objects with `CUDA_ERROR_INVALID_VALUE`.
        Ok(raw)
    }

    /// QSA Lightning Indexer device buffer geometry (`d_idx_k_cache` + `d_idx_tail_state`, `L5-A2`).
    ///
    /// Exact device layouts (verified against `native_engine.rs:5566-5573`,
    /// `fused_st_qsa_prep.rs:1209-1317`, `fused_st_attn_part.rs:768-800`):
    /// - `d_idx_k_cache`: `[12, pool_blocks, 128]` E4M3 (`pool_blocks = pool_positions / 4`;
    ///   physical page `pp` owns `128` contiguous blocks `[pp * 128 .. pp * 128 + 128)` -> `16 KiB/layer`,
    ///   `192 KiB` per full `512`-token page across `12` QSA layers).
    /// - `d_idx_tail_state`: `[12, agents, 3, 128]` BF16 (`u16`); session `si`'s `12` QSA layers are
    ///   strided by `agents * 768 B` (`768 B/layer`, `9,216 B` total per session).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct IdxPoolGeom {
        /// Base device VA of `d_idx_k_cache` (`0` disables indexer K spans).
        pub idx_kcache_base: u64,
        /// Base device VA of `d_idx_tail_state` (`0` disables indexer tail spans).
        pub idx_tail_base: u64,
        /// `pool_pages * KV_PAGE_TOKENS` (must match `KvPoolGeom::pool_positions`).
        pub pool_positions: usize,
        /// Number of resident session slots (`model.agents`), for `[qi][si][3][128]` striding.
        pub agents: usize,
    }

    impl IdxPoolGeom {
        #[inline]
        pub const fn pool_blocks(&self) -> usize {
            self.pool_positions / IDX_BLOCK_TOKENS
        }

        /// Total `d_idx_k_cache` bytes across `12` QSA layers for a page holding `rows` tokens.
        #[inline]
        pub const fn page_idx_bytes(rows: usize) -> usize {
            IDX_QSA_LAYERS * (rows / IDX_BLOCK_TOKENS) * IDX_BLOCK_BYTES
        }

        /// Byte offset of QSA layer `qi` inside the indexer suffix of a `PinnedKvPage` holding `page_rows`.
        #[inline]
        pub const fn host_idx_layer_offset(qi: usize, page_rows: usize) -> usize {
            qi * (page_rows / IDX_BLOCK_TOKENS) * IDX_BLOCK_BYTES
        }

        /// Device VA of `(qi, phys_page)` in `d_idx_k_cache` (`[12, pool_blocks, 128]` E4M3).
        #[inline]
        pub const fn dev_idx_page_va(&self, qi: usize, phys_page: u32) -> u64 {
            let blk_off = qi * self.pool_blocks() + (phys_page as usize) * IDX_BLOCKS_PER_PAGE;
            self.idx_kcache_base + (blk_off * IDX_BLOCK_BYTES) as u64
        }

        /// Device VA of `(qi, si)` in `d_idx_tail_state` (`[12, agents, 3, 128]` BF16 `u16`).
        #[inline]
        pub const fn dev_idx_tail_va(&self, qi: usize, si: usize) -> u64 {
            let elem_off = (qi * self.agents + si) * IDX_TAIL_SLOTS * IDX_BLOCK_BYTES;
            self.idx_tail_base + (elem_off * std::mem::size_of::<u16>()) as u64
        }

        /// Build coalesced `d_idx_k_cache` copy spans for `rows_total` tokens across `phys_pages`
        /// and per-page host indexer base pointers `host_idx_ptrs` (`0` skips that page).
        pub fn build_idx_kcache_copy_spans(
            &self,
            phys_pages: &[u32],
            host_idx_ptrs: &[u64],
            rows_total: usize,
            h2d: bool,
        ) -> Result<Vec<CopySpan>> {
            if self.idx_kcache_base == 0 || rows_total < IDX_BLOCK_TOKENS {
                return Ok(Vec::new());
            }
            let n_pages = rows_total.div_ceil(KV_PAGE_TOKENS);
            ensure!(
                phys_pages.len() >= n_pages && host_idx_ptrs.len() >= n_pages,
                "build_idx_kcache_copy_spans: need {n_pages} pages (got phys={}, host={})",
                phys_pages.len(),
                host_idx_ptrs.len(),
            );
            let mut raw = Vec::with_capacity(IDX_QSA_LAYERS * n_pages);
            for qi in 0..IDX_QSA_LAYERS {
                for lp in 0..n_pages {
                    let host_base = host_idx_ptrs[lp];
                    if host_base == 0 {
                        continue;
                    }
                    let rows = (rows_total - lp * KV_PAGE_TOKENS).min(KV_PAGE_TOKENS);
                    let blocks = rows / IDX_BLOCK_TOKENS;
                    if blocks == 0 {
                        continue;
                    }
                    let bytes = blocks * IDX_BLOCK_BYTES;
                    let dev_va = self.dev_idx_page_va(qi, phys_pages[lp]);
                    let host_va = host_base + Self::host_idx_layer_offset(qi, rows) as u64;
                    let (dst, src) = if h2d {
                        (dev_va, host_va)
                    } else {
                        (host_va, dev_va)
                    };
                    raw.push(CopySpan { dst, src, bytes });
                }
            }
            // Never coalesce across distinct `PinnedKvPage` host allocations (`lp`).
            Ok(raw)
        }

        /// Build the `12` strided `d_idx_tail_state` (`768 B/layer`, `9,216 B` total) spans for
        /// session `si` (exact `[qi][si][3][128]` striding, safe across `agents > 1`).
        pub fn build_idx_tail_copy_spans(
            &self,
            si: usize,
            host_tail_va: u64,
            h2d: bool,
        ) -> Result<Vec<CopySpan>> {
            if self.idx_tail_base == 0 || host_tail_va == 0 {
                return Ok(Vec::new());
            }
            ensure!(
                si < self.agents,
                "build_idx_tail_copy_spans: session {si} >= agents {}",
                self.agents
            );
            let mut raw = Vec::with_capacity(IDX_QSA_LAYERS);
            for qi in 0..IDX_QSA_LAYERS {
                let dev_va = self.dev_idx_tail_va(qi, si);
                let host_va = host_tail_va + (qi * IDX_TAIL_LAYER_BYTES) as u64;
                let (dst, src) = if h2d {
                    (dev_va, host_va)
                } else {
                    (host_va, dev_va)
                };
                raw.push(CopySpan {
                    dst,
                    src,
                    bytes: IDX_TAIL_LAYER_BYTES,
                });
            }
            // Safe to coalesce: all 12 spans belong to ONE `d_idx_tail_state` device allocation
            // and ONE `PinnedRecurrence` host allocation (`agents == 1` collapses 12 -> 1).
            Ok(coalesce_copy_spans(&raw))
        }
    }

    /// Submit ALL non-empty spans in ONE `cudarc::driver::sys::cuMemcpyBatchAsync_v2` call
    /// (8 args, CUDA 13.5 `cuda-13010`, NO `failIdx`,
    /// `CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE`, `CUmemLocation { type_: DEVICE/HOST, id }`).
    ///
    /// Preserves caller span boundaries (never coalesces across separate `cuMemAllocAsync` /
    /// `cuMemHostAlloc` allocations such as `gdn`/`hist`/`ple`, because VA-adjacent distinct
    /// CUDA allocations merged into one span fail with `CUDA_ERROR_INVALID_VALUE`).
    /// Callers may coalesce strictly within a single allocation (e.g. `build_idx_tail_copy_spans`).
    ///
    /// Fails fast on any non-`CUDA_SUCCESS` return (including `CUDA_ERROR_NOT_SUPPORTED` /
    /// `CUDA_ERROR_INVALID_VALUE`) instead of silently degrading to per-span `cuMemcpyAsync`.
    ///
    /// # Safety
    /// Every non-empty `CopySpan` must reference valid, non-overlapping host/device memory
    /// ranges that remain live until `cu_stream` finishes executing the batch copy.
    pub unsafe fn submit_batch_memcpy_async(
        spans: &[CopySpan],
        h2d: bool,
        device_ordinal: i32,
        cu_stream: sys::CUstream,
    ) -> Result<()> {
        let mut dsts: Vec<sys::CUdeviceptr> = Vec::with_capacity(spans.len());
        let mut srcs: Vec<sys::CUdeviceptr> = Vec::with_capacity(spans.len());
        let mut sizes: Vec<usize> = Vec::with_capacity(spans.len());
        for s in spans {
            if s.bytes == 0 {
                continue;
            }
            dsts.push(s.dst as sys::CUdeviceptr);
            srcs.push(s.src as sys::CUdeviceptr);
            sizes.push(s.bytes);
        }
        let count = sizes.len();
        if count == 0 {
            return Ok(());
        }

        let host_loc = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST,
            id: 0,
        };
        let dev_loc = sys::CUmemLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: device_ordinal,
        };
        let mut attr = sys::CUmemcpyAttributes {
            srcAccessOrder: sys::CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
            srcLocHint: if h2d { host_loc } else { dev_loc },
            dstLocHint: if h2d { dev_loc } else { host_loc },
            flags: sys::CUmemcpyFlags::CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE as u32,
        };
        let mut attr_idxs: [usize; 1] = [0];

        let rc = unsafe {
            sys::cuMemcpyBatchAsync_v2(
                dsts.as_mut_ptr(),
                srcs.as_mut_ptr(),
                sizes.as_mut_ptr(),
                count,
                &mut attr,
                attr_idxs.as_mut_ptr(),
                1,
                cu_stream,
            )
        };
        ensure!(
            rc == sys::CUresult::CUDA_SUCCESS,
            "cuMemcpyBatchAsync_v2 (h2d={h2d}, count={count}) failed: {rc:?}"
        );
        Ok(())
    }

    /// Create a low-overhead `CU_EVENT_DISABLE_TIMING` driver event.
    ///
    /// # Safety
    /// A valid CUDA context must be current on the calling thread; the caller owns destroying
    /// the returned `CUevent`.
    pub unsafe fn create_no_timing_event() -> Result<sys::CUevent> {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        let rc = unsafe {
            sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32)
        };
        ensure!(
            rc == sys::CUresult::CUDA_SUCCESS && !ev.is_null(),
            "cuEventCreate(DISABLE_TIMING) failed: {rc:?}"
        );
        Ok(ev)
    }

    /// Record `ev` on `cu_stream`.
    ///
    /// # Safety
    /// `ev` and `cu_stream` must be valid, live CUDA driver handles in the active context.
    pub unsafe fn record_event_on_stream(ev: sys::CUevent, cu_stream: sys::CUstream) -> Result<()> {
        ensure!(!ev.is_null(), "record_event_on_stream: null CUevent");
        let rc = unsafe { sys::cuEventRecord(ev, cu_stream) };
        ensure!(
            rc == sys::CUresult::CUDA_SUCCESS,
            "cuEventRecord failed: {rc:?}"
        );
        Ok(())
    }

    /// Order `cu_stream` on GPU (zero host stall) to wait on `ev`.
    ///
    /// # Safety
    /// `cu_stream` and `ev` must be valid, live CUDA driver handles in the active context.
    pub unsafe fn stream_wait_event(cu_stream: sys::CUstream, ev: sys::CUevent) -> Result<()> {
        ensure!(!ev.is_null(), "stream_wait_event: null CUevent");
        let rc = unsafe { sys::cuStreamWaitEvent(cu_stream, ev, 0) };
        ensure!(
            rc == sys::CUresult::CUDA_SUCCESS,
            "cuStreamWaitEvent failed: {rc:?}"
        );
        Ok(())
    }

    /// Non-blocking driver event poll: `Ok(true)` = retired, `Ok(false)` = in flight.
    ///
    /// # Safety
    /// `ev` must either be null or a valid, live `CUevent` created in the active CUDA context.
    #[inline]
    pub unsafe fn poll_cu_event(ev: sys::CUevent) -> Result<bool> {
        if ev.is_null() {
            return Ok(true);
        }
        let rc = unsafe { sys::cuEventQuery(ev) };
        match rc {
            sys::CUresult::CUDA_SUCCESS => Ok(true),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
            other => anyhow::bail!("cuEventQuery failed: {other:?}"),
        }
    }

    struct PinnedRawBlock {
        ptr: *mut u8,
        cap: usize,
    }

    unsafe impl Send for PinnedRawBlock {}

    /// Lazy on-demand pooled host slab allocator (`L5-A2`) eliminating steady-state `cuMemHostAlloc` /
    /// `cuMemFreeHost` driver ioctls on the serving path while keeping idle boot RSS at `0 B` and
    /// enforcing strict `max_bytes` + `eviction_safe_available_bytes(unpinned_ple)` bounds.
    ///
    /// Freed `PinnedKvPage` and `PinnedRecurrence` frames recycle directly into exact-size buckets
    /// (`O(1)` pop/push) and can be immediately released back to the OS via [`Self::drain_freelist`].
    pub struct PinnedSlabAllocator {
        max_bytes: usize,
        allocated_bytes: AtomicUsize,
        pooled_free_bytes: AtomicUsize,
        reused_hits: AtomicU64,
        fresh_allocs: AtomicU64,
        free_pinned: Mutex<HashMap<usize, Vec<PinnedRawBlock>>>,
    }

    impl PinnedSlabAllocator {
        /// Create a CUDA page-locked (`cuMemHostAlloc`) lazy slab pool bounded by `max_bytes`.
        pub fn new_pinned(max_bytes: usize) -> Arc<Self> {
            Arc::new(Self {
                max_bytes,
                allocated_bytes: AtomicUsize::new(0),
                pooled_free_bytes: AtomicUsize::new(0),
                reused_hits: AtomicU64::new(0),
                fresh_allocs: AtomicU64::new(0),
                free_pinned: Mutex::new(HashMap::new()),
            })
        }

        #[inline]
        pub fn max_bytes(&self) -> usize {
            self.max_bytes
        }

        #[inline]
        pub fn is_pinned_mode(&self) -> bool {
            true
        }

        #[inline]
        pub fn allocated_bytes(&self) -> usize {
            self.allocated_bytes.load(Ordering::Relaxed)
        }

        #[inline]
        pub fn pooled_free_bytes(&self) -> usize {
            self.pooled_free_bytes.load(Ordering::Relaxed)
        }

        #[inline]
        pub fn reused_hits(&self) -> u64 {
            self.reused_hits.load(Ordering::Relaxed)
        }

        #[inline]
        pub fn fresh_allocs(&self) -> u64 {
            self.fresh_allocs.load(Ordering::Relaxed)
        }

        fn try_reserve_bytes(&self, bytes: usize) -> bool {
            let mut cur = self.allocated_bytes.load(Ordering::Relaxed);
            loop {
                let Some(next) = cur.checked_add(bytes) else {
                    return false;
                };
                if next > self.max_bytes {
                    return false;
                }
                match self.allocated_bytes.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }

        /// Acquire a pinned block of exact size `len` from the freelist or via `cuMemHostAlloc`
        /// (if within `max_bytes`). Returns `Ok(Some(ptr))` on slab hit/alloc, `Ok(None)` if full.
        unsafe fn acquire_pinned(&self, len: usize) -> Result<Option<*mut u8>> {
            if len == 0 {
                return Ok(None);
            }
            {
                let mut map = self
                    .free_pinned
                    .lock()
                    .expect("PinnedSlabAllocator::free_pinned mutex poisoned");
                if let Some(bucket) = map.get_mut(&len)
                    && let Some(blk) = bucket.pop()
                {
                    self.pooled_free_bytes.fetch_sub(blk.cap, Ordering::Relaxed);
                    self.reused_hits.fetch_add(1, Ordering::Relaxed);
                    return Ok(Some(blk.ptr));
                }
            }
            if !self.try_reserve_bytes(len) {
                if self.pooled_free_bytes() > 0 {
                    let _ = self.drain_freelist();
                }
                if !self.try_reserve_bytes(len) {
                    return Ok(None);
                }
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, sys::CU_MEMHOSTALLOC_PORTABLE) };
            if rc != sys::CUresult::CUDA_SUCCESS || raw.is_null() {
                self.allocated_bytes.fetch_sub(len, Ordering::AcqRel);
                anyhow::bail!("cuMemHostAlloc(PinnedSlabAllocator, {len} B) failed: {rc:?}");
            }
            self.fresh_allocs.fetch_add(1, Ordering::Relaxed);
            Ok(Some(raw as *mut u8))
        }

        /// Recycle a pinned buffer back to the freelist; returns `true` if retained by slab.
        fn recycle_pinned(&self, ptr: *mut u8, cap: usize) -> bool {
            if ptr.is_null() || cap == 0 {
                return false;
            }
            let mut map = self
                .free_pinned
                .lock()
                .expect("PinnedSlabAllocator::free_pinned mutex poisoned");
            map.entry(cap).or_default().push(PinnedRawBlock { ptr, cap });
            self.pooled_free_bytes.fetch_add(cap, Ordering::Relaxed);
            true
        }

        /// Release ALL idle pooled buffers back to CUDA immediately (e.g., under Host RAM
        /// pressure to preserve the `28.80 GB` PLE page cache and `6.0 GB` floor). Returns bytes freed.
        pub fn drain_freelist(&self) -> usize {
            let mut freed = 0usize;
            {
                let mut map = self
                    .free_pinned
                    .lock()
                    .expect("PinnedSlabAllocator::free_pinned mutex poisoned");
                for (_, bucket) in map.drain() {
                    for blk in bucket {
                        unsafe {
                            let _ = sys::cuMemFreeHost(blk.ptr as *mut c_void);
                        }
                        freed = freed.saturating_add(blk.cap);
                    }
                }
            }
            if freed > 0 {
                self.pooled_free_bytes.fetch_sub(freed, Ordering::Relaxed);
                self.allocated_bytes.fetch_sub(freed, Ordering::AcqRel);
            }
            freed
        }
    }

    impl Drop for PinnedSlabAllocator {
        fn drop(&mut self) {
            let _ = self.drain_freelist();
        }
    }

    /// Tier-L2 pinned host KV page (`512` tokens x `12` windows x `804 B` = `4,939,776 B`,
    /// plane-major layout, optionally followed by `196,608 B` `d_idx_k_cache` for bit-exact
    /// `>= 2K` `cold == hit` restore!) allocated via [`PinnedSlabAllocator`] or
    /// `cuMemHostAlloc(..., CU_MEMHOSTALLOC_PORTABLE)`, wrapped in `Arc` -> **0 B CPU `.clone()`**.
    pub struct PinnedKvPage {
        ptr: *mut u8,
        len: usize,
        kv_bytes: usize,
        idx_bytes: usize,
        pinned: bool,
        slab: Option<Arc<PinnedSlabAllocator>>,
        kv_windows: usize,
        valid_rows: usize,
    }

    unsafe impl Send for PinnedKvPage {}
    unsafe impl Sync for PinnedKvPage {}

    impl PinnedKvPage {
        /// Allocate a page-locked portable host KV page (`cuMemHostAlloc`) sized for
        /// `valid_rows <= KV_PAGE_TOKENS` positions across `kv_windows` QSA windows.
        ///
        /// # Safety
        /// A valid CUDA context must be current on the calling thread.
        pub unsafe fn alloc_pinned(kv_windows: usize, valid_rows: usize) -> Result<Self> {
            ensure!(
                kv_windows > 0 && valid_rows > 0 && valid_rows <= KV_PAGE_TOKENS,
                "PinnedKvPage::alloc_pinned: bad geometry windows={kv_windows} rows={valid_rows}"
            );
            let len = valid_rows * kv_windows * K8V4_BYTES_PER_POS_PER_WINDOW;
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, sys::CU_MEMHOSTALLOC_PORTABLE) };
            ensure!(
                rc == sys::CUresult::CUDA_SUCCESS && !raw.is_null(),
                "cuMemHostAlloc(PinnedKvPage, {len} B) failed: {rc:?}"
            );
            Ok(Self {
                ptr: raw as *mut u8,
                len,
                kv_bytes: len,
                idx_bytes: 0,
                pinned: true,
                slab: None,
                kv_windows,
                valid_rows,
            })
        }

        /// Allocate a page-locked KV + `d_idx_k_cache` (`+192 KiB` per full `512`-tok page) frame
        /// (`L5-A2`), reusing a pooled frame from `slab` when provided (`0` driver ioctls on hit!).
        /// Fails fast if `slab` is provided and its pinned budget is exhausted (never silently bypasses cap).
        ///
        /// # Safety
        /// A valid CUDA context must be current on the calling thread.
        pub unsafe fn alloc_pinned_with_idx(
            kv_windows: usize,
            valid_rows: usize,
            slab: Option<&Arc<PinnedSlabAllocator>>,
        ) -> Result<Self> {
            ensure!(
                kv_windows > 0 && valid_rows > 0 && valid_rows <= KV_PAGE_TOKENS,
                "PinnedKvPage::alloc_pinned_with_idx: bad geometry windows={kv_windows} rows={valid_rows}"
            );
            let kv_bytes = valid_rows * kv_windows * K8V4_BYTES_PER_POS_PER_WINDOW;
            let idx_bytes = IdxPoolGeom::page_idx_bytes(valid_rows);
            let len = kv_bytes + idx_bytes;
            if let Some(pool) = slab {
                let ptr = unsafe { pool.acquire_pinned(len)? }.ok_or_else(|| {
                    anyhow::anyhow!(
                        "PinnedSlabAllocator pinned budget exhausted for PinnedKvPage+idx \
                         ({len} B; allocated={} B, max={} B)",
                        pool.allocated_bytes(),
                        pool.max_bytes()
                    )
                })?;
                return Ok(Self {
                    ptr,
                    len,
                    kv_bytes,
                    idx_bytes,
                    pinned: true,
                    slab: Some(Arc::clone(pool)),
                    kv_windows,
                    valid_rows,
                });
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { sys::cuMemHostAlloc(&mut raw, len, sys::CU_MEMHOSTALLOC_PORTABLE) };
            ensure!(
                rc == sys::CUresult::CUDA_SUCCESS && !raw.is_null(),
                "cuMemHostAlloc(PinnedKvPage+idx, {len} B) failed: {rc:?}"
            );
            Ok(Self {
                ptr: raw as *mut u8,
                len,
                kv_bytes,
                idx_bytes,
                pinned: true,
                slab: None,
                kv_windows,
                valid_rows,
            })
        }

        /// Allocate a pinned KV + `d_idx_k_cache` page backed by `slab`.
        /// Fails fast if `slab` budget is exhausted instead of silently bypassing `max_bytes`.
        pub fn alloc_from_slab_with_idx(
            kv_windows: usize,
            valid_rows: usize,
            slab: &Arc<PinnedSlabAllocator>,
        ) -> Result<Self> {
            unsafe { Self::alloc_pinned_with_idx(kv_windows, valid_rows, Some(slab)) }
        }

        #[inline]
        pub fn as_ptr_u64(&self) -> u64 {
            self.ptr as u64
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn kv_bytes(&self) -> usize {
            self.kv_bytes
        }

        #[inline]
        pub fn idx_bytes(&self) -> usize {
            self.idx_bytes
        }

        #[inline]
        pub fn has_idx_kcache(&self) -> bool {
            self.idx_bytes > 0
        }

        /// Host VA of the contiguous `d_idx_k_cache` suffix (`0` if not allocated with indexer data).
        #[inline]
        pub fn idx_ptr_u64(&self) -> u64 {
            if self.idx_bytes == 0 {
                0
            } else {
                (self.ptr as u64) + self.kv_bytes as u64
            }
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[inline]
        pub fn is_pinned(&self) -> bool {
            self.pinned
        }

        #[inline]
        pub fn kv_windows(&self) -> usize {
            self.kv_windows
        }

        #[inline]
        pub fn valid_rows(&self) -> usize {
            self.valid_rows
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for PinnedKvPage {
        fn drop(&mut self) {
            if self.pinned && !self.ptr.is_null() {
                if let Some(slab) = self.slab.take()
                    && slab.recycle_pinned(self.ptr, self.len)
                {
                    self.ptr = std::ptr::null_mut();
                    return;
                }
                unsafe {
                    let _ = sys::cuMemFreeHost(self.ptr as *mut c_void);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Page-locked portable host snapshot of a session's DFlash2 sliding-window context KV rings
    /// (`num_layers` K rings followed by `num_layers` V rings, each `rows_captured * 1024 * 4 B`;
    /// `83,886,080 B` = `80 MiB` at `5` layers x `2048` rows, `Arc`-shared, `0 B` CPU clone,
    /// pooled via [`PinnedSlabAllocator`]).
    pub struct PinnedDraftCtx {
        ptr: *mut u8,
        byte_len: usize,
        pinned: bool,
        slab: Option<Arc<PinnedSlabAllocator>>,
        pub win: usize,
        pub ctx_len: usize,
        pub ctx_valid_from: usize,
        pub rows_captured: usize,
        pub num_layers: usize,
        per_ring_bytes: usize,
    }

    unsafe impl Send for PinnedDraftCtx {}
    unsafe impl Sync for PinnedDraftCtx {}

    impl PinnedDraftCtx {
        fn compute_layout(
            win: usize,
            ctx_len: usize,
            ctx_valid_from: usize,
            rows_captured: usize,
            num_layers: usize,
        ) -> Result<(usize, usize)> {
            ensure!(
                win > 0
                    && rows_captured > 0
                    && rows_captured <= win
                    && num_layers > 0
                    && ctx_valid_from < ctx_len,
                "PinnedDraftCtx: invalid layout win={win} ctx_len={ctx_len} \
                 ctx_valid_from={ctx_valid_from} rows_captured={rows_captured} num_layers={num_layers}"
            );
            let per_ring_bytes = rows_captured
                .checked_mul(crate::dflash2_forward::DFLASH2_KV_DIM)
                .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| anyhow::anyhow!("PinnedDraftCtx: per_ring_bytes overflow"))?;
            let byte_len = per_ring_bytes
                .checked_mul(num_layers)
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| anyhow::anyhow!("PinnedDraftCtx: total byte_len overflow"))?;
            Ok((per_ring_bytes, byte_len))
        }

        /// Allocate page-locked DFlash2 context KV ring storage, reusing a pooled frame from
        /// `slab` when provided (`0` driver ioctls on hit). Fails fast if `slab` is exhausted.
        ///
        /// # Safety
        /// A valid CUDA context must be current on the calling thread.
        pub unsafe fn alloc_pinned(
            win: usize,
            ctx_len: usize,
            ctx_valid_from: usize,
            rows_captured: usize,
            num_layers: usize,
            slab: Option<&Arc<PinnedSlabAllocator>>,
        ) -> Result<Self> {
            let (per_ring_bytes, byte_len) =
                Self::compute_layout(win, ctx_len, ctx_valid_from, rows_captured, num_layers)?;
            if let Some(pool) = slab {
                let ptr = unsafe { pool.acquire_pinned(byte_len)? }.ok_or_else(|| {
                    anyhow::anyhow!(
                        "PinnedSlabAllocator pinned budget exhausted for PinnedDraftCtx \
                         ({byte_len} B; allocated={} B, max={} B)",
                        pool.allocated_bytes(),
                        pool.max_bytes()
                    )
                })?;
                return Ok(Self {
                    ptr,
                    byte_len,
                    pinned: true,
                    slab: Some(Arc::clone(pool)),
                    win,
                    ctx_len,
                    ctx_valid_from,
                    rows_captured,
                    num_layers,
                    per_ring_bytes,
                });
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc =
                unsafe { sys::cuMemHostAlloc(&mut raw, byte_len, sys::CU_MEMHOSTALLOC_PORTABLE) };
            ensure!(
                rc == sys::CUresult::CUDA_SUCCESS && !raw.is_null(),
                "cuMemHostAlloc(PinnedDraftCtx, {byte_len} B) failed: {rc:?}"
            );
            Ok(Self {
                ptr: raw as *mut u8,
                byte_len,
                pinned: true,
                slab: None,
                win,
                ctx_len,
                ctx_valid_from,
                rows_captured,
                num_layers,
                per_ring_bytes,
            })
        }

        /// Allocate pinned DFlash2 context KV ring storage backed by `slab`.
        pub fn alloc_from_slab(
            win: usize,
            ctx_len: usize,
            ctx_valid_from: usize,
            rows_captured: usize,
            num_layers: usize,
            slab: &Arc<PinnedSlabAllocator>,
        ) -> Result<Self> {
            unsafe {
                Self::alloc_pinned(
                    win,
                    ctx_len,
                    ctx_valid_from,
                    rows_captured,
                    num_layers,
                    Some(slab),
                )
            }
        }

        #[inline]
        pub fn byte_len(&self) -> usize {
            self.byte_len
        }

        #[inline]
        pub fn per_ring_bytes(&self) -> usize {
            self.per_ring_bytes
        }

        #[inline]
        pub fn is_pinned(&self) -> bool {
            self.pinned
        }

        #[inline]
        pub fn k_ring_ptr_u64(&self, layer: usize) -> u64 {
            debug_assert!(layer < self.num_layers);
            (self.ptr as u64) + (layer * self.per_ring_bytes) as u64
        }

        #[inline]
        pub fn v_ring_ptr_u64(&self, layer: usize) -> u64 {
            debug_assert!(layer < self.num_layers);
            (self.ptr as u64) + ((self.num_layers + layer) * self.per_ring_bytes) as u64
        }

        /// Build `2 * num_layers` `CopySpan` entries (`K[0..L]`, `V[0..L]`) for
        /// `cuMemcpyBatchAsync_v2` (never coalesces across distinct per-layer device buffers).
        pub fn copy_spans(
            &self,
            desc: &DraftCtxTransferDesc,
            h2d: bool,
        ) -> Result<Vec<CopySpan>> {
            ensure!(
                desc.win == self.win
                    && desc.k_ptrs.len() == self.num_layers
                    && desc.v_ptrs.len() == self.num_layers
                    && self.rows_captured > 0
                    && self.rows_captured <= desc.win,
                "PinnedDraftCtx::copy_spans geometry mismatch: host(win={}, layers={}, rows={}) \
                 vs dev(win={}, k_layers={}, v_layers={})",
                self.win,
                self.num_layers,
                self.rows_captured,
                desc.win,
                desc.k_ptrs.len(),
                desc.v_ptrs.len(),
            );
            let mut spans = Vec::with_capacity(self.num_layers * 2);
            for (li, &dev_k) in desc.k_ptrs.iter().enumerate().take(self.num_layers) {
                ensure!(dev_k != 0, "PinnedDraftCtx::copy_spans: null k_ptrs[{li}]");
                let host_k = self.k_ring_ptr_u64(li);
                spans.push(if h2d {
                    CopySpan { dst: dev_k, src: host_k, bytes: self.per_ring_bytes }
                } else {
                    CopySpan { dst: host_k, src: dev_k, bytes: self.per_ring_bytes }
                });
            }
            for (li, &dev_v) in desc.v_ptrs.iter().enumerate().take(self.num_layers) {
                ensure!(dev_v != 0, "PinnedDraftCtx::copy_spans: null v_ptrs[{li}]");
                let host_v = self.v_ring_ptr_u64(li);
                spans.push(if h2d {
                    CopySpan { dst: dev_v, src: host_v, bytes: self.per_ring_bytes }
                } else {
                    CopySpan { dst: host_v, src: dev_v, bytes: self.per_ring_bytes }
                });
            }
            Ok(spans)
        }
    }

    impl Drop for PinnedDraftCtx {
        fn drop(&mut self) {
            if self.pinned && !self.ptr.is_null() {
                if let Some(slab) = self.slab.take()
                    && slab.recycle_pinned(self.ptr, self.byte_len)
                {
                    self.ptr = std::ptr::null_mut();
                    return;
                }
                unsafe {
                    let _ = sys::cuMemFreeHost(self.ptr as *mut c_void);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Exact recurrence state snapshot (`BF16 gdn` + `FP32 hist` + `FP32 ple`, `61,415,424 B`,
    /// optionally followed by `9,216 B` `d_idx_tail_state` for bit-exact `cold == hit` across
    /// arbitrary ReAct boundaries, plus optional [`PinnedDraftCtx`] DFlash2 context KV rings)
    /// stored in page-locked portable host memory (`Arc`-shared, `0 B` CPU clone!, pooled via
    /// [`PinnedSlabAllocator`]).
    pub struct PinnedRecurrence {
        ptr: *mut u8,
        rec_byte_len: usize,
        pinned: bool,
        slab: Option<Arc<PinnedSlabAllocator>>,
        gdn_bytes: usize,
        hist_bytes: usize,
        ple_bytes: usize,
        idx_tail_bytes: usize,
        draft_ctx: Option<Arc<PinnedDraftCtx>>,
    }

    unsafe impl Send for PinnedRecurrence {}
    unsafe impl Sync for PinnedRecurrence {}

    impl PinnedRecurrence {
        /// Allocate contiguous page-locked storage for `(gdn: u16, hist: f32, ple: f32)` slices.
        ///
        /// # Safety
        /// A valid CUDA context must be current on the calling thread.
        pub unsafe fn alloc_pinned(
            gdn_elems: usize,
            hist_elems: usize,
            ple_elems: usize,
        ) -> Result<Self> {
            let gdn_bytes = gdn_elems * std::mem::size_of::<u16>();
            let hist_bytes = hist_elems * std::mem::size_of::<f32>();
            let ple_bytes = ple_elems * std::mem::size_of::<f32>();
            let rec_byte_len = gdn_bytes + hist_bytes + ple_bytes;
            ensure!(rec_byte_len > 0, "PinnedRecurrence::alloc_pinned: zero total bytes");
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                sys::cuMemHostAlloc(&mut raw, rec_byte_len, sys::CU_MEMHOSTALLOC_PORTABLE)
            };
            ensure!(
                rc == sys::CUresult::CUDA_SUCCESS && !raw.is_null(),
                "cuMemHostAlloc(PinnedRecurrence, {rec_byte_len} B) failed: {rc:?}"
            );
            Ok(Self {
                ptr: raw as *mut u8,
                rec_byte_len,
                pinned: true,
                slab: None,
                gdn_bytes,
                hist_bytes,
                ple_bytes,
                idx_tail_bytes: 0,
                draft_ctx: None,
            })
        }

        /// Allocate page-locked `(gdn: u16, hist: f32, ple: f32)` + `9,216 B` `d_idx_tail_state` (`L5-A2`),
        /// reusing a pooled frame from `slab` when provided (`0` driver ioctls on hit!).
        /// Fails fast if `slab` is provided and its pinned budget is exhausted.
        ///
        /// # Safety
        /// A valid CUDA context must be current on the calling thread.
        pub unsafe fn alloc_pinned_with_idx_tail(
            gdn_elems: usize,
            hist_elems: usize,
            ple_elems: usize,
            slab: Option<&Arc<PinnedSlabAllocator>>,
        ) -> Result<Self> {
            let gdn_bytes = gdn_elems * std::mem::size_of::<u16>();
            let hist_bytes = hist_elems * std::mem::size_of::<f32>();
            let ple_bytes = ple_elems * std::mem::size_of::<f32>();
            let idx_tail_bytes = IDX_TAIL_SESSION_BYTES;
            let rec_byte_len = gdn_bytes + hist_bytes + ple_bytes + idx_tail_bytes;
            ensure!(
                rec_byte_len > idx_tail_bytes,
                "PinnedRecurrence::alloc_pinned_with_idx_tail: zero recurrence bytes"
            );
            if let Some(pool) = slab {
                let ptr = unsafe { pool.acquire_pinned(rec_byte_len)? }.ok_or_else(|| {
                    anyhow::anyhow!(
                        "PinnedSlabAllocator pinned budget exhausted for PinnedRecurrence+idx_tail \
                         ({rec_byte_len} B; allocated={} B, max={} B)",
                        pool.allocated_bytes(),
                        pool.max_bytes()
                    )
                })?;
                return Ok(Self {
                    ptr,
                    rec_byte_len,
                    pinned: true,
                    slab: Some(Arc::clone(pool)),
                    gdn_bytes,
                    hist_bytes,
                    ple_bytes,
                    idx_tail_bytes,
                    draft_ctx: None,
                });
            }
            let mut raw: *mut c_void = std::ptr::null_mut();
            let rc = unsafe {
                sys::cuMemHostAlloc(&mut raw, rec_byte_len, sys::CU_MEMHOSTALLOC_PORTABLE)
            };
            ensure!(
                rc == sys::CUresult::CUDA_SUCCESS && !raw.is_null(),
                "cuMemHostAlloc(PinnedRecurrence+idx_tail, {rec_byte_len} B) failed: {rc:?}"
            );
            Ok(Self {
                ptr: raw as *mut u8,
                rec_byte_len,
                pinned: true,
                slab: None,
                gdn_bytes,
                hist_bytes,
                ple_bytes,
                idx_tail_bytes,
                draft_ctx: None,
            })
        }

        /// Allocate pinned `(gdn, hist, ple)` + `d_idx_tail_state` backed by `slab`.
        /// Fails fast if `slab` budget is exhausted instead of silently bypassing `max_bytes`.
        pub fn alloc_from_slab_with_idx_tail(
            gdn_elems: usize,
            hist_elems: usize,
            ple_elems: usize,
            slab: &Arc<PinnedSlabAllocator>,
        ) -> Result<Self> {
            unsafe {
                Self::alloc_pinned_with_idx_tail(gdn_elems, hist_elems, ple_elems, Some(slab))
            }
        }

        #[inline]
        pub fn gdn_ptr_u64(&self) -> u64 {
            self.ptr as u64
        }

        #[inline]
        pub fn hist_ptr_u64(&self) -> u64 {
            (self.ptr as u64) + self.gdn_bytes as u64
        }

        #[inline]
        pub fn ple_ptr_u64(&self) -> u64 {
            (self.ptr as u64) + (self.gdn_bytes + self.hist_bytes) as u64
        }

        /// Host VA of the contiguous `9,216 B` `d_idx_tail_state` suffix (`0` if absent).
        #[inline]
        pub fn idx_tail_ptr_u64(&self) -> u64 {
            if self.idx_tail_bytes == 0 {
                0
            } else {
                (self.ptr as u64) + (self.gdn_bytes + self.hist_bytes + self.ple_bytes) as u64
            }
        }

        #[inline]
        pub fn gdn_bytes(&self) -> usize {
            self.gdn_bytes
        }

        #[inline]
        pub fn hist_bytes(&self) -> usize {
            self.hist_bytes
        }

        #[inline]
        pub fn ple_bytes(&self) -> usize {
            self.ple_bytes
        }

        #[inline]
        pub fn idx_tail_bytes(&self) -> usize {
            self.idx_tail_bytes
        }

        #[inline]
        pub fn has_idx_tail(&self) -> bool {
            self.idx_tail_bytes > 0
        }

        #[inline]
        pub fn byte_len(&self) -> usize {
            self.rec_byte_len
                .saturating_add(self.draft_ctx.as_ref().map_or(0, |d| d.byte_len()))
        }

        #[inline]
        pub fn rec_byte_len(&self) -> usize {
            self.rec_byte_len
        }

        #[inline]
        pub fn draft_ctx(&self) -> Option<&Arc<PinnedDraftCtx>> {
            self.draft_ctx.as_ref()
        }

        #[inline]
        pub fn has_draft_ctx(&self) -> bool {
            self.draft_ctx.is_some()
        }

        #[inline]
        pub fn with_draft_ctx(mut self, draft_ctx: Option<Arc<PinnedDraftCtx>>) -> Self {
            self.draft_ctx = draft_ctx;
            self
        }

        #[inline]
        pub fn set_draft_ctx(&mut self, draft_ctx: Option<Arc<PinnedDraftCtx>>) {
            self.draft_ctx = draft_ctx;
        }

        #[inline]
        pub fn is_pinned(&self) -> bool {
            self.pinned
        }

        /// Build the 3 recurrence `CopySpan` entries (`gdn`, `hist`, `ple`) for `cuMemcpyBatchAsync_v2`.
        #[inline]
        pub fn copy_spans(
            &self,
            dev_gdn: u64,
            dev_hist: u64,
            dev_ple: u64,
            h2d: bool,
        ) -> [CopySpan; 3] {
            if h2d {
                [
                    CopySpan { dst: dev_gdn, src: self.gdn_ptr_u64(), bytes: self.gdn_bytes },
                    CopySpan { dst: dev_hist, src: self.hist_ptr_u64(), bytes: self.hist_bytes },
                    CopySpan { dst: dev_ple, src: self.ple_ptr_u64(), bytes: self.ple_bytes },
                ]
            } else {
                [
                    CopySpan { dst: self.gdn_ptr_u64(), src: dev_gdn, bytes: self.gdn_bytes },
                    CopySpan { dst: self.hist_ptr_u64(), src: dev_hist, bytes: self.hist_bytes },
                    CopySpan { dst: self.ple_ptr_u64(), src: dev_ple, bytes: self.ple_bytes },
                ]
            }
        }

        /// Build recurrence + strided `12 x 768 B` `d_idx_tail_state` spans for session `si` (`L5-A2`).
        pub fn copy_spans_with_idx_tail(
            &self,
            dev_gdn: u64,
            dev_hist: u64,
            dev_ple: u64,
            idx_geom: Option<&IdxPoolGeom>,
            si: usize,
            h2d: bool,
        ) -> Result<Vec<CopySpan>> {
            let mut spans = Vec::with_capacity(3 + IDX_QSA_LAYERS);
            spans.extend_from_slice(&self.copy_spans(dev_gdn, dev_hist, dev_ple, h2d));
            if let Some(ig) = idx_geom
                && self.has_idx_tail()
                && ig.idx_tail_base != 0
            {
                let tail_spans = ig.build_idx_tail_copy_spans(si, self.idx_tail_ptr_u64(), h2d)?;
                spans.extend_from_slice(&tail_spans);
            }
            Ok(spans)
        }
    }

    impl Drop for PinnedRecurrence {
        fn drop(&mut self) {
            if self.pinned && !self.ptr.is_null() {
                if let Some(slab) = self.slab.take()
                    && slab.recycle_pinned(self.ptr, self.rec_byte_len)
                {
                    self.ptr = std::ptr::null_mut();
                    return;
                }
                unsafe {
                    let _ = sys::cuMemFreeHost(self.ptr as *mut c_void);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Handle for a non-blocking `h2d_stream` prefix restore (`SlotPhase::Restoring`).
    /// Keeps `Arc<PinnedKvPage>`, `Arc<PinnedRecurrence>`, and optional `Arc<PinnedDraftCtx>`
    /// DMA sources pinned until `done_ev` retires (zero host stall on active sibling decode streams!).
    pub struct PendingRestore {
        pub slot_idx: usize,
        pub matched_tokens: usize,
        pub from_slot: usize,
        pub done_ev: sys::CUevent,
        /// `(ctx_len, ctx_valid_from)` iff DFlash2 context KV rings were enqueued in this H2D restore.
        pub restored_draft_ctx: Option<(usize, usize)>,
        pub _keep_pages: Vec<Arc<PinnedKvPage>>,
        pub _keep_rec: Arc<PinnedRecurrence>,
        pub _keep_draft_ctx: Option<Arc<PinnedDraftCtx>>,
    }

    unsafe impl Send for PendingRestore {}

    impl PendingRestore {
        /// Non-blocking poll via `cuEventQuery(self.done_ev)`:
        /// `Ok(true)` = DMA complete (ready for `pool.complete_restore`), `Ok(false)` = in flight.
        ///
        /// # Safety
        /// Must be called while the CUDA context that created `self.done_ev` is active.
        pub unsafe fn poll_complete(&self) -> Result<bool> {
            unsafe { poll_cu_event(self.done_ev) }
        }
    }

    impl Drop for PendingRestore {
        fn drop(&mut self) {
            if !self.done_ev.is_null() {
                unsafe {
                    let _ = sys::cuEventDestroy_v2(self.done_ev);
                }
                self.done_ev = std::ptr::null_mut();
            }
        }
    }

    /// Handle for a non-blocking `d2h_stream` prefix snapshot (waits on `ckpt_ready_ev`
    /// recorded on `compute_stream`). Holds `pinned_vram_pages` refcount+1 and staged host
    /// `Arc` buffers until `d2h_done_ev` retires, then inserts into `RadixPrefixCache`.
    pub struct PendingSnapshot {
        pub pinned_vram_pages: Vec<u32>,
        pub d2h_done_ev: sys::CUevent,
        pub entry_key: u64,
        pub tokens: Vec<u32>,
        pub from_slot: usize,
        pub kv_windows: usize,
        pub staged_pages: Vec<Arc<PinnedKvPage>>,
        pub staged_rec: Option<Arc<PinnedRecurrence>>,
        pub staged_draft_ctx: Option<Arc<PinnedDraftCtx>>,
    }

    unsafe impl Send for PendingSnapshot {}

    impl PendingSnapshot {
        /// Non-blocking poll via `cuEventQuery(self.d2h_done_ev)`:
        /// `Ok(true)` = D2H complete (safe to insert into `RadixPrefixCache` & drop VRAM pins),
        /// `Ok(false)` = in flight.
        ///
        /// # Safety
        /// Must be called while the CUDA context that created `self.d2h_done_ev` is active.
        pub unsafe fn poll_complete(&self) -> Result<bool> {
            unsafe { poll_cu_event(self.d2h_done_ev) }
        }
    }

    impl Drop for PendingSnapshot {
        fn drop(&mut self) {
            if !self.d2h_done_ev.is_null() {
                unsafe {
                    let _ = sys::cuEventDestroy_v2(self.d2h_done_ev);
                }
                self.d2h_done_ev = std::ptr::null_mut();
            }
        }
    }

    /// Bit-exact Tier-L2 async prefix restore (`L5-A2`): copies recurrence (`gdn`/`hist`/`ple`),
    /// strided `d_idx_tail_state` (`12 x 768 B`), all K8V4 planes, AND `d_idx_k_cache`
    /// (`192 KiB/full page`) in ONE `cuMemcpyBatchAsync_v2` call on `h2d_stream`.
    /// Wrapper forwarding `dst_draft_ctx = None` to [`launch_async_host_restore_with_idx_and_draft`].
    ///
    /// # Safety
    /// All destination device pointers, `geom`/`idx_geom`, and `h2d_stream` must remain valid
    /// on the active CUDA context until the returned [`PendingRestore`] completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_async_host_restore_with_idx(
        slot_idx: usize,
        matched_tokens: usize,
        from_slot: usize,
        geom: &KvPoolGeom,
        idx_geom: Option<&IdxPoolGeom>,
        dst_phys_pages: &[u32],
        dst_rec_ptrs: (u64, u64, u64),
        pages: Vec<Arc<PinnedKvPage>>,
        recurrence: Arc<PinnedRecurrence>,
        device_ordinal: i32,
        h2d_stream: sys::CUstream,
    ) -> Result<PendingRestore> {
        unsafe {
            launch_async_host_restore_with_idx_and_draft(
                slot_idx,
                matched_tokens,
                from_slot,
                geom,
                idx_geom,
                dst_phys_pages,
                dst_rec_ptrs,
                None,
                pages,
                recurrence,
                device_ordinal,
                h2d_stream,
            )
        }
    }

    /// Bit-exact Tier-L2 async prefix restore with optional DFlash2 sliding-window context KV
    /// ring restoration (`Wave 3A`): copies K8V4 planes, `d_idx_k_cache`, recurrence,
    /// `d_idx_tail_state`, AND `5 x 2` DFlash2 context KV rings (when `dst_draft_ctx` is `Some`
    /// and `recurrence.draft_ctx()` holds matching geometry) in ONE `cuMemcpyBatchAsync_v2` call
    /// on `h2d_stream`. Sets `PendingRestore.restored_draft_ctx = Some((ctx_len, ctx_valid_from))`
    /// iff DFlash2 ring spans were enqueued.
    ///
    /// # Safety
    /// All destination device pointers, `geom`/`idx_geom`/`dst_draft_ctx`, and `h2d_stream`
    /// must remain valid on the active CUDA context until the returned [`PendingRestore`] retires.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_async_host_restore_with_idx_and_draft(
        slot_idx: usize,
        matched_tokens: usize,
        from_slot: usize,
        geom: &KvPoolGeom,
        idx_geom: Option<&IdxPoolGeom>,
        dst_phys_pages: &[u32],
        dst_rec_ptrs: (u64, u64, u64),
        dst_draft_ctx: Option<&DraftCtxTransferDesc>,
        pages: Vec<Arc<PinnedKvPage>>,
        recurrence: Arc<PinnedRecurrence>,
        device_ordinal: i32,
        h2d_stream: sys::CUstream,
    ) -> Result<PendingRestore> {
        let host_ptrs: Vec<u64> = pages.iter().map(|p| p.as_ptr_u64()).collect();
        let mut spans =
            build_kv_page_copy_spans(geom, dst_phys_pages, &host_ptrs, matched_tokens, true)?;
        if let Some(ig) = idx_geom {
            let host_idx_ptrs: Vec<u64> = pages.iter().map(|p| p.idx_ptr_u64()).collect();
            let idx_spans =
                ig.build_idx_kcache_copy_spans(dst_phys_pages, &host_idx_ptrs, matched_tokens, true)?;
            spans.extend_from_slice(&idx_spans);
        }
        let rec_spans = recurrence.copy_spans_with_idx_tail(
            dst_rec_ptrs.0,
            dst_rec_ptrs.1,
            dst_rec_ptrs.2,
            idx_geom,
            slot_idx,
            true,
        )?;
        spans.extend_from_slice(&rec_spans);
        let mut restored_draft_ctx: Option<(usize, usize)> = None;
        let mut keep_draft_ctx: Option<Arc<PinnedDraftCtx>> = None;
        if let (Some(dst_desc), Some(pinned_draft)) = (dst_draft_ctx, recurrence.draft_ctx())
            && pinned_draft.ctx_len == matched_tokens
            && pinned_draft.ctx_valid_from < pinned_draft.ctx_len
            && pinned_draft.rows_captured > 0
            && pinned_draft.rows_captured <= dst_desc.win
            && pinned_draft.win == dst_desc.win
            && pinned_draft.num_layers == dst_desc.k_ptrs.len()
            && pinned_draft.num_layers == dst_desc.v_ptrs.len()
        {
            let draft_spans = pinned_draft.copy_spans(dst_desc, true)?;
            spans.extend_from_slice(&draft_spans);
            restored_draft_ctx = Some((pinned_draft.ctx_len, pinned_draft.ctx_valid_from));
            keep_draft_ctx = Some(Arc::clone(pinned_draft));
        }
        unsafe {
            submit_batch_memcpy_async(&spans, true, device_ordinal, h2d_stream)?;
            let done_ev = create_no_timing_event()?;
            if let Err(e) = record_event_on_stream(done_ev, h2d_stream) {
                let _ = sys::cuEventDestroy_v2(done_ev);
                return Err(e);
            }
            Ok(PendingRestore {
                slot_idx,
                matched_tokens,
                from_slot,
                done_ev,
                restored_draft_ctx,
                _keep_pages: pages,
                _keep_rec: recurrence,
                _keep_draft_ctx: keep_draft_ctx,
            })
        }
    }

    /// Bit-exact Tier-L2 async prefix snapshot (`L5-A2`): captures recurrence (`gdn`/`hist`/`ple`),
    /// strided `d_idx_tail_state` (`12 x 768 B`), all K8V4 planes, AND `d_idx_k_cache`
    /// (`192 KiB/full page`) via `PinnedSlabAllocator` (`0` steady-state `cuMemHostAlloc` stalls!)
    /// in ONE `cuMemcpyBatchAsync_v2` call on `d2h_stream`.
    /// Wrapper forwarding `src_draft_ctx = None` to [`launch_async_host_snapshot_with_idx_and_draft`].
    ///
    /// # Safety
    /// All source device pointers, `geom`/`idx_geom`, `ckpt_ready_ev`, and `d2h_stream` must
    /// remain valid on the active CUDA context until the returned [`PendingSnapshot`] retires.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_async_host_snapshot_with_idx(
        tokens: Vec<u32>,
        from_slot: usize,
        geom: &KvPoolGeom,
        idx_geom: Option<&IdxPoolGeom>,
        src_phys_pages: Vec<u32>,
        src_rec_ptrs: (u64, u64, u64),
        rec_elems: (usize, usize, usize),
        reuse_pages: &[Option<Arc<PinnedKvPage>>],
        slab: Option<&Arc<PinnedSlabAllocator>>,
        use_pinned: bool,
        device_ordinal: i32,
        ckpt_ready_ev: Option<sys::CUevent>,
        d2h_stream: sys::CUstream,
    ) -> Result<PendingSnapshot> {
        unsafe {
            launch_async_host_snapshot_with_idx_and_draft(
                tokens,
                from_slot,
                geom,
                idx_geom,
                src_phys_pages,
                src_rec_ptrs,
                rec_elems,
                None,
                reuse_pages,
                slab,
                use_pinned,
                device_ordinal,
                ckpt_ready_ev,
                d2h_stream,
            )
        }
    }

    /// Bit-exact Tier-L2 async prefix snapshot with optional DFlash2 sliding-window context KV
    /// ring capture (`Wave 3A`): captures recurrence, `d_idx_tail_state`, K8V4 planes,
    /// `d_idx_k_cache`, AND `5 x 2` DFlash2 context KV rings (when `src_draft_ctx` has valid rows)
    /// in ONE `cuMemcpyBatchAsync_v2` call on `d2h_stream`.
    ///
    /// When `use_pinned == true`, pinned/slab allocation errors on recurrence/KV pages fail fast
    /// (`Err`) instead of silently degrading to pageable host memory; optional `PinnedDraftCtx`
    /// slab pressure cleanly skips only the draft-ctx attachment so KV+recurrence still snapshots.
    ///
    /// # Safety
    /// All source device pointers, `geom`/`idx_geom`/`src_draft_ctx`, `ckpt_ready_ev`, and
    /// `d2h_stream` must remain valid on the active CUDA context until the returned
    /// [`PendingSnapshot`] retires.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_async_host_snapshot_with_idx_and_draft(
        tokens: Vec<u32>,
        from_slot: usize,
        geom: &KvPoolGeom,
        idx_geom: Option<&IdxPoolGeom>,
        src_phys_pages: Vec<u32>,
        src_rec_ptrs: (u64, u64, u64),
        rec_elems: (usize, usize, usize),
        src_draft_ctx: Option<&DraftCtxTransferDesc>,
        reuse_pages: &[Option<Arc<PinnedKvPage>>],
        slab: Option<&Arc<PinnedSlabAllocator>>,
        use_pinned: bool,
        device_ordinal: i32,
        ckpt_ready_ev: Option<sys::CUevent>,
        d2h_stream: sys::CUstream,
    ) -> Result<PendingSnapshot> {
        let rows_total = tokens.len();
        let n_pages = rows_total.div_ceil(KV_PAGE_TOKENS);
        ensure!(
            src_phys_pages.len() >= n_pages,
            "launch_async_host_snapshot_with_idx_and_draft: need {n_pages} phys pages, got {}",
            src_phys_pages.len()
        );
        let (_, entry_key) = hash_prefix_chain(&tokens);
        let want_idx_kcache = idx_geom.is_some_and(|ig| ig.idx_kcache_base != 0);
        let want_idx_tail = idx_geom.is_some_and(|ig| ig.idx_tail_base != 0);

        ensure!(
            use_pinned,
            "launch_async_host_snapshot_with_idx_and_draft: pageable fallback removed; requires pinned host memory"
        );
        let mut rec_raw = if want_idx_tail {
            unsafe {
                PinnedRecurrence::alloc_pinned_with_idx_tail(
                    rec_elems.0,
                    rec_elems.1,
                    rec_elems.2,
                    slab,
                )?
            }
        } else {
            unsafe { PinnedRecurrence::alloc_pinned(rec_elems.0, rec_elems.1, rec_elems.2)? }
        };

        let mut staged_draft_ctx: Option<Arc<PinnedDraftCtx>> = None;
        let mut draft_spans: Vec<CopySpan> = Vec::new();
        if let Some(desc) = src_draft_ctx
            && desc.has_valid_rows()
            && desc.ctx_len == rows_total
        {
            let alloc_res = unsafe {
                PinnedDraftCtx::alloc_pinned(
                    desc.win,
                    desc.ctx_len,
                    desc.ctx_valid_from,
                    desc.rows_captured,
                    desc.num_layers(),
                    slab,
                )
            };
            match alloc_res {
                Ok(dctx) => {
                    let spans = dctx.copy_spans(desc, false)?;
                    let dctx_arc = Arc::new(dctx);
                    rec_raw.set_draft_ctx(Some(Arc::clone(&dctx_arc)));
                    staged_draft_ctx = Some(dctx_arc);
                    draft_spans = spans;
                }
                Err(e) => {
                    eprintln!(
                        "[prefix-cache] tier-L2 draft_ctx snapshot skipped at pos={rows_total}: {e} \
                         (KV+recurrence snapshot unaffected)"
                    );
                }
            }
        }
        let rec = Arc::new(rec_raw);

        let mut staged_pages: Vec<Arc<PinnedKvPage>> = Vec::with_capacity(n_pages);
        let mut copy_spans: Vec<CopySpan> = Vec::with_capacity(
            (4 * geom.kv_windows + IDX_QSA_LAYERS) * n_pages
                + 3
                + IDX_QSA_LAYERS
                + draft_spans.len(),
        );
        let rec_spans = rec.copy_spans_with_idx_tail(
            src_rec_ptrs.0,
            src_rec_ptrs.1,
            src_rec_ptrs.2,
            idx_geom,
            from_slot,
            false,
        )?;
        copy_spans.extend_from_slice(&rec_spans);
        if !draft_spans.is_empty() {
            copy_spans.extend_from_slice(&draft_spans);
        }

        for (lp, &pp) in src_phys_pages.iter().enumerate().take(n_pages) {
            let rows = (rows_total - lp * KV_PAGE_TOKENS).min(KV_PAGE_TOKENS);
            if rows == KV_PAGE_TOKENS
                && let Some(Some(existing)) = reuse_pages.get(lp)
            {
                let idx_ok = !want_idx_kcache || existing.has_idx_kcache();
                if idx_ok
                    && existing.kv_windows() == geom.kv_windows
                    && existing.valid_rows() == KV_PAGE_TOKENS
                {
                    staged_pages.push(Arc::clone(existing));
                    continue;
                }
            }
            let page = if want_idx_kcache {
                Arc::new(unsafe {
                    PinnedKvPage::alloc_pinned_with_idx(geom.kv_windows, rows, slab)?
                })
            } else {
                Arc::new(unsafe { PinnedKvPage::alloc_pinned(geom.kv_windows, rows)? })
            };
            let host_va_base = page.as_ptr_u64();
            for plane in 0..4 {
                let bpp = geom.plane_bpp[plane];
                if bpp == 0 {
                    continue;
                }
                let bytes = rows * bpp;
                for w in 0..geom.kv_windows {
                    let dev_va = geom.dev_page_va(plane, w, pp);
                    let host_va = host_va_base + geom.host_plane_window_offset(plane, w, rows) as u64;
                    copy_spans.push(CopySpan {
                        dst: host_va,
                        src: dev_va,
                        bytes,
                    });
                }
            }
            if let Some(ig) = idx_geom
                && ig.idx_kcache_base != 0
                && page.has_idx_kcache()
            {
                let blocks = rows / IDX_BLOCK_TOKENS;
                if blocks > 0 {
                    let bytes = blocks * IDX_BLOCK_BYTES;
                    let host_idx_base = page.idx_ptr_u64();
                    for qi in 0..IDX_QSA_LAYERS {
                        let dev_va = ig.dev_idx_page_va(qi, pp);
                        let host_va =
                            host_idx_base + IdxPoolGeom::host_idx_layer_offset(qi, rows) as u64;
                        copy_spans.push(CopySpan {
                            dst: host_va,
                            src: dev_va,
                            bytes,
                        });
                    }
                }
            }
            staged_pages.push(page);
        }

        unsafe {
            if let Some(ready_ev) = ckpt_ready_ev {
                stream_wait_event(d2h_stream, ready_ev)?;
            }
            submit_batch_memcpy_async(&copy_spans, false, device_ordinal, d2h_stream)?;
            let d2h_done_ev = create_no_timing_event()?;
            if let Err(e) = record_event_on_stream(d2h_done_ev, d2h_stream) {
                let _ = sys::cuEventDestroy_v2(d2h_done_ev);
                return Err(e);
            }
            Ok(PendingSnapshot {
                pinned_vram_pages: src_phys_pages[..n_pages].to_vec(),
                d2h_done_ev,
                entry_key,
                tokens,
                from_slot,
                kv_windows: geom.kv_windows,
                staged_pages,
                staged_rec: Some(rec),
                staged_draft_ctx,
            })
        }
    }

    /// Match returned by [`RadixPrefixCache::longest_prefix_match`].
    #[derive(Clone)]
    pub enum PrefixCacheHit {
        /// Tier-L1 VRAM CoW hit (`~0.087 ms`, `0 B` PCIe).
        VramCow {
            entry_key: u64,
            matched_tokens: usize,
            vram_slot: usize,
            vram_pages: Vec<u32>,
            from_slot: usize,
        },
        /// Tier-L2 `Arc`-shared pinned host hit (`3.1..51 ms` overlapped on `h2d_stream`,
        /// `0 B` CPU `.clone()`, `0 ms` sibling ITL stall).
        HostPinned {
            entry_key: u64,
            matched_tokens: usize,
            pages: Vec<Arc<PinnedKvPage>>,
            recurrence: Arc<PinnedRecurrence>,
            from_slot: usize,
            kv_windows: usize,
        },
    }

    impl PrefixCacheHit {
        #[inline]
        pub fn matched_tokens(&self) -> usize {
            match self {
                Self::VramCow { matched_tokens, .. } | Self::HostPinned { matched_tokens, .. } => {
                    *matched_tokens
                }
            }
        }

        #[inline]
        pub fn is_vram_cow(&self) -> bool {
            matches!(self, Self::VramCow { .. })
        }
    }

    struct RadixPageNode {
        vram_pp: Option<u32>,
        host_page: Option<Arc<PinnedKvPage>>,
        host_refcount: usize,
        parent_hash: u64,
        child_count: usize,
        hit_count: u64,
        prev_used_seq: u64,
        last_used_seq: u64,
    }

    struct RadixCheckpoint {
        key: u64,
        anchor_hash: u64,
        tokens: Vec<u32>,
        full_page_hashes: Vec<u64>,
        vram_slot: Option<usize>,
        vram_pages: Vec<u32>,
        host_rec: Option<Arc<PinnedRecurrence>>,
        tail_host_page: Option<Arc<PinnedKvPage>>,
        kv_windows: usize,
        from_slot: usize,
        hit_count: u64,
        prev_used_seq: u64,
        last_used_seq: u64,
    }

    /// Tier-L1 VRAM CoW Radix Node + Tier-L2 Pinned Slab Manager (`MULTISESS_BATCH_ABI_CONTRACT.md` §3.3,
    /// upgraded with `L5-A2`/`L5-A3`):
    ///
    /// Strictly bounded by PLE-aware `HostMemGuard` (`28.80 GB` unpinned Host-RAM PLE + pinned L2 slab +
    /// `>= 6.00 GB` `MIN_HOST_FREE_BYTES`, `< 60 GiB` Host RAM) via `10 Hz` [`CachedHostMemMonitor`]:
    /// - Compressed `512`-token page-hash radix trie (`O(L / 512)` lookup with exact token equality).
    /// - `O(1)` reverse physical-page invalidation (`phys_to_page_hashes` / `phys_to_checkpoints` /
    ///   `phys_to_clean_hash`).
    /// - LRU-K (LRU-2) + prefix fanout eviction shielding shared multi-agent system prompts/tool roots.
    /// - Lock-free immutable `Arc<RadixReadView>` snapshots for API prefetch hints (`L5-B3`).
    pub struct RadixPrefixCache {
        pages: HashMap<u64, RadixPageNode>,
        checkpoints: HashMap<u64, RadixCheckpoint>,
        /// Compressed page-hash trie index: `anchor_hash` (`last_full_page_hash`, or `0` for `< 512` tok)
        /// -> checkpoint keys anchored at that page (`O(L / 512)` lookup).
        trie_anchors: HashMap<u64, Vec<u64>>,
        max_ckpt_full_pages: usize,
        /// `vram_slot_owners[slot] = Some(checkpoint_key)` for `0..vram_ckpt_slots`.
        vram_slot_owners: Vec<Option<u64>>,
        /// Clean unreferenced VRAM pages indexed by `(page_hash -> pp)` with LRU eviction order.
        clean_vram_pages: HashMap<u64, u32>,
        clean_vram_lru: VecDeque<(u64, u32)>,
        /// `O(1)` reverse indices for physical VRAM page invalidation (`L5-A3`).
        phys_to_clean_hash: HashMap<u32, u64>,
        phys_to_page_hashes: HashMap<u32, Vec<u64>>,
        phys_to_checkpoints: HashMap<u32, Vec<u64>>,
        used_host_bytes: usize,
        host_budget_bytes: usize,
        access_seq: u64,
        mem_guard: Option<aks_core::capacity::HostMemGuard>,
        /// Unpinned Host-RAM PLE bytes deducted from `MemAvailable` in `HostMemGuard::check_with_ple` (`L5-A2`).
        unpinned_ple_bytes: u64,
        /// Optional deterministic test memory monitor (`None` uses process-wide `10 Hz` `CachedHostMemMonitor::global()`).
        mem_monitor: Option<Arc<CachedHostMemMonitor>>,
        /// Optional lazy pooled `PinnedSlabAllocator` drained automatically under host RAM pressure (`L5-A2`).
        slab: Option<Arc<PinnedSlabAllocator>>,
    }

    impl RadixPrefixCache {
        /// Create a `RadixPrefixCache` with explicit Tier-L2 host byte budget and Tier-L1
        /// VRAM recurrence slot count (`0..=8`). Fails fast if `/proc/meminfo` cannot be read.
        pub fn new(pinned_budget_bytes: usize, vram_ckpt_slots: usize) -> Self {
            let snap = CachedHostMemMonitor::global()
                .force_refresh()
                .expect("RadixPrefixCache::new: failed reading /proc/meminfo for HostMemGuard");
            let mem_guard = Some(aks_core::capacity::HostMemGuard::with_ple_limits(&snap));
            Self::new_with_guard(pinned_budget_bytes, vram_ckpt_slots, mem_guard)
        }

        /// Create a `RadixPrefixCache` honoring `AKS_PREFIX_PINNED_MB` / `AKS_PINNED_SLAB_MB` /
        /// `AKS_VRAM_CKPT_SLOTS` and live PLE-aware `HostMemGuard` headroom.
        pub fn from_env() -> Self {
            Self::new(pinned_slab_budget_bytes(), vram_ckpt_slot_budget())
        }

        /// Create a `RadixPrefixCache` sized against the live `unpinned_ple_bytes` footprint
        /// (e.g. `cm.unpinned_ple_bytes()`), preventing false `28.80 GB` PLE deduction when PLE is
        /// already pinned while honoring `AKS_PREFIX_PINNED_MB` / `AKS_PINNED_SLAB_MB`.
        pub fn from_env_with_unpinned_ple(unpinned_ple_bytes: u64) -> Self {
            let mut cache = Self::new(
                pinned_slab_budget_bytes_with_ple(unpinned_ple_bytes),
                vram_ckpt_slot_budget(),
            );
            cache.set_unpinned_ple_bytes(unpinned_ple_bytes);
            cache
        }

        /// Deterministic constructor for unit tests (explicit `HostMemGuard`, no `/proc` read).
        pub fn new_with_guard(
            pinned_budget_bytes: usize,
            vram_ckpt_slots: usize,
            mem_guard: Option<aks_core::capacity::HostMemGuard>,
        ) -> Self {
            let slots = vram_ckpt_slots.min(MAX_VRAM_CKPT_SLOTS);
            let unpinned_ple_bytes = if mem_guard.is_some() {
                PLE_HOST_TABLE_EXACT_BYTES
            } else {
                0
            };
            Self {
                pages: HashMap::new(),
                checkpoints: HashMap::new(),
                trie_anchors: HashMap::new(),
                max_ckpt_full_pages: 0,
                vram_slot_owners: vec![None; slots],
                clean_vram_pages: HashMap::new(),
                clean_vram_lru: VecDeque::new(),
                phys_to_clean_hash: HashMap::new(),
                phys_to_page_hashes: HashMap::new(),
                phys_to_checkpoints: HashMap::new(),
                used_host_bytes: 0,
                host_budget_bytes: pinned_budget_bytes,
                access_seq: 0,
                mem_guard,
                unpinned_ple_bytes,
                mem_monitor: None,
                slab: None,
            }
        }

        /// Configure live unpinned Host-RAM PLE bytes (`ple_table_bytes - ple_pin.pinned_bytes()`)
        /// deducted from `MemAvailable` on every `HostMemGuard::check_with_ple` check (`L5-A2`).
        pub fn set_unpinned_ple_bytes(&mut self, bytes: u64) {
            self.unpinned_ple_bytes = bytes;
        }

        #[inline]
        pub fn unpinned_ple_bytes(&self) -> u64 {
            self.unpinned_ple_bytes
        }

        /// Override the `/proc/meminfo` monitor (for deterministic HostMemGuard / PLE tests).
        pub fn set_mem_monitor(&mut self, monitor: Option<Arc<CachedHostMemMonitor>>) {
            self.mem_monitor = monitor;
        }

        /// Attach a lazy pooled [`PinnedSlabAllocator`] (automatically drained if host RAM tightens).
        pub fn set_slab_allocator(&mut self, slab: Option<Arc<PinnedSlabAllocator>>) {
            self.slab = slab;
        }

        pub fn slab_allocator(&self) -> Option<&Arc<PinnedSlabAllocator>> {
            self.slab.as_ref()
        }

        #[inline]
        fn next_seq(&mut self) -> u64 {
            self.access_seq = self.access_seq.saturating_add(1);
            self.access_seq
        }

        #[inline]
        pub fn vram_slot_count(&self) -> usize {
            self.vram_slot_owners.len()
        }

        #[inline]
        pub fn used_host_bytes(&self) -> usize {
            self.used_host_bytes
        }

        #[inline]
        pub fn host_budget_bytes(&self) -> usize {
            self.host_budget_bytes
        }

        #[inline]
        pub fn checkpoint_count(&self) -> usize {
            self.checkpoints.len()
        }

        #[inline]
        pub fn unique_host_pages(&self) -> usize {
            self.pages.values().filter(|n| n.host_page.is_some()).count()
        }

        #[inline]
        pub fn clean_vram_page_count(&self) -> usize {
            self.clean_vram_pages.len()
        }

        #[inline]
        fn register_trie_anchor(&mut self, anchor_hash: u64, key: u64, full_pages: usize) {
            let bucket = self.trie_anchors.entry(anchor_hash).or_default();
            if !bucket.contains(&key) {
                bucket.push(key);
            }
            if full_pages > self.max_ckpt_full_pages {
                self.max_ckpt_full_pages = full_pages;
            }
        }

        fn remove_trie_anchor(&mut self, anchor_hash: u64, key: u64) {
            let mut empty = false;
            if let Some(bucket) = self.trie_anchors.get_mut(&anchor_hash) {
                bucket.retain(|&k| k != key);
                empty = bucket.is_empty();
            }
            if empty {
                self.trie_anchors.remove(&anchor_hash);
            }
        }

        fn ensure_page_node(&mut self, h: u64, parent_hash: u64, seq: u64) {
            if self.pages.contains_key(&h) {
                return;
            }
            self.pages.insert(
                h,
                RadixPageNode {
                    vram_pp: None,
                    host_page: None,
                    host_refcount: 0,
                    parent_hash,
                    child_count: 0,
                    hit_count: 1,
                    prev_used_seq: seq,
                    last_used_seq: seq,
                },
            );
            if parent_hash != 0
                && let Some(pnode) = self.pages.get_mut(&parent_hash)
            {
                pnode.child_count = pnode.child_count.saturating_add(1);
            }
        }

        fn remove_page_node(&mut self, h: u64) {
            if let Some(node) = self.pages.remove(&h)
                && node.parent_hash != 0
                && let Some(pnode) = self.pages.get_mut(&node.parent_hash)
            {
                pnode.child_count = pnode.child_count.saturating_sub(1);
            }
        }

        #[inline]
        fn link_phys_page_hash(&mut self, pp: u32, h: u64) {
            let v = self.phys_to_page_hashes.entry(pp).or_default();
            if !v.contains(&h) {
                v.push(h);
            }
        }

        fn unlink_phys_page_hash(&mut self, pp: u32, h: u64) {
            let mut empty = false;
            if let Some(v) = self.phys_to_page_hashes.get_mut(&pp) {
                v.retain(|&x| x != h);
                empty = v.is_empty();
            }
            if empty {
                self.phys_to_page_hashes.remove(&pp);
            }
        }

        #[inline]
        fn link_phys_checkpoint(&mut self, pp: u32, key: u64) {
            let v = self.phys_to_checkpoints.entry(pp).or_default();
            if !v.contains(&key) {
                v.push(key);
            }
        }

        fn unlink_phys_checkpoint(&mut self, pp: u32, key: u64) {
            let mut empty = false;
            if let Some(v) = self.phys_to_checkpoints.get_mut(&pp) {
                v.retain(|&k| k != key);
                empty = v.is_empty();
            }
            if empty {
                self.phys_to_checkpoints.remove(&pp);
            }
        }

        /// Look up already-cached `Arc<PinnedKvPage>` entries for every full `512`-token page
        /// of `tokens`, allowing `launch_async_host_snapshot_with_idx` to skip re-copying shared prefix
        /// pages over PCIe!
        pub fn existing_host_pages_for(&self, tokens: &[u32]) -> Vec<Option<Arc<PinnedKvPage>>> {
            let (page_hashes, _) = hash_prefix_chain(tokens);
            page_hashes
                .into_iter()
                .map(|h| self.pages.get(&h).and_then(|n| n.host_page.as_ref().map(Arc::clone)))
                .collect()
        }

        /// Find the longest aligned reusable prefix strictly shorter than `prompt.len()` via
        /// compressed `512`-token page-hash trie lookup (`O(L / 512)` probes, `L5-A3`).
        /// Checks exact token equality (zero hash-collision false hits) and prefers Tier-L1
        /// `VramCow` (`0.087 ms`) over Tier-L2 `HostPinned` whenever `vram_len >= host_len`.
        pub fn longest_prefix_match(
            &mut self,
            prompt: &[u32],
            chunk_align: usize,
        ) -> Option<PrefixCacheHit> {
            if prompt.is_empty() || self.checkpoints.is_empty() {
                return None;
            }
            let align = chunk_align.max(1);
            let (prompt_hashes, _) = hash_prefix_chain(prompt);
            let max_lp = prompt_hashes.len().min(self.max_ckpt_full_pages);
            let mut best_vram: Option<(u64, usize)> = None;
            let mut best_host: Option<(u64, usize)> = None;

            for lp in (0..=max_lp).rev() {
                let anchor = if lp == 0 { 0u64 } else { prompt_hashes[lp - 1] };
                if let Some(bucket) = self.trie_anchors.get(&anchor) {
                    for &key in bucket {
                        let Some(ck) = self.checkpoints.get(&key) else {
                            continue;
                        };
                        let n = ck.tokens.len();
                        if n == 0 || n >= prompt.len() || n % align != 0 {
                            continue;
                        }
                        if prompt[..n] != ck.tokens[..] {
                            continue;
                        }
                        let expected_pages = n.div_ceil(KV_PAGE_TOKENS);
                        if ck.vram_slot.is_some()
                            && ck.vram_pages.len() >= expected_pages
                            && best_vram.is_none_or(|(_, bn)| n > bn)
                        {
                            best_vram = Some((key, n));
                        }
                        if ck.host_rec.is_some() {
                            let full_ok = ck
                                .full_page_hashes
                                .iter()
                                .all(|h| self.pages.get(h).is_some_and(|p| p.host_page.is_some()));
                            let tail_ok = (n % KV_PAGE_TOKENS == 0) || ck.tail_host_page.is_some();
                            if full_ok && tail_ok && best_host.is_none_or(|(_, bn)| n > bn) {
                                best_host = Some((key, n));
                            }
                        }
                    }
                }
                // Any match at depth `lp` has length `>= lp * 512`, strictly greater than any
                // checkpoint at depth `< lp` (`<= lp * 512 - 1`), so we can stop immediately!
                if best_vram.is_some() || best_host.is_some() {
                    break;
                }
            }

            let pick_vram = match (best_vram, best_host) {
                (Some((_, vl)), Some((_, hl))) => vl >= hl,
                (Some(_), None) => true,
                _ => false,
            };

            let seq = self.next_seq();
            if pick_vram {
                let (key, n) = best_vram?;
                let ck = self.checkpoints.get_mut(&key)?;
                ck.prev_used_seq = ck.last_used_seq;
                ck.last_used_seq = seq;
                ck.hit_count = ck.hit_count.saturating_add(1);
                let hashes = ck.full_page_hashes.clone();
                let hit = PrefixCacheHit::VramCow {
                    entry_key: key,
                    matched_tokens: n,
                    vram_slot: ck.vram_slot?,
                    vram_pages: ck.vram_pages.clone(),
                    from_slot: ck.from_slot,
                };
                for h in hashes {
                    if let Some(node) = self.pages.get_mut(&h) {
                        node.prev_used_seq = node.last_used_seq;
                        node.last_used_seq = seq;
                        node.hit_count = node.hit_count.saturating_add(1);
                    }
                }
                Some(hit)
            } else {
                let (key, n) = best_host?;
                let (hashes, rec, tail, kv_windows, from_slot) = {
                    let ck = self.checkpoints.get_mut(&key)?;
                    ck.prev_used_seq = ck.last_used_seq;
                    ck.last_used_seq = seq;
                    ck.hit_count = ck.hit_count.saturating_add(1);
                    (
                        ck.full_page_hashes.clone(),
                        Arc::clone(ck.host_rec.as_ref()?),
                        ck.tail_host_page.as_ref().map(Arc::clone),
                        ck.kv_windows,
                        ck.from_slot,
                    )
                };
                let mut pages = Vec::with_capacity(hashes.len() + usize::from(tail.is_some()));
                for h in hashes {
                    let node = self.pages.get_mut(&h)?;
                    node.prev_used_seq = node.last_used_seq;
                    node.last_used_seq = seq;
                    node.hit_count = node.hit_count.saturating_add(1);
                    pages.push(Arc::clone(node.host_page.as_ref()?));
                }
                if let Some(t) = tail {
                    pages.push(t);
                }
                Some(PrefixCacheHit::HostPinned {
                    entry_key: key,
                    matched_tokens: n,
                    pages,
                    recurrence: rec,
                    from_slot,
                    kv_windows,
                })
            }
        }

        /// Find the longest exact reusable prefix (`align = 1`, matching both `512`-token page
        /// boundaries and exact ReAct `n_prompt - 1` checkpoints with saved `d_idx_tail_state`, `L5-A2`).
        pub fn longest_prefix_match_exact(&mut self, prompt: &[u32]) -> Option<PrefixCacheHit> {
            self.longest_prefix_match(prompt, 1)
        }

        /// LRU-K (LRU-2) + prefix-fanout eviction rank (`L5-A3`). Smaller tuple is evicted FIRST:
        /// - Tier 0: cold 1-shot unshared checkpoints (`hit_count <= 1 && fanout <= 1`) evicted by
        ///   oldest `last_used_seq` (preserving exact LRU order on single-use entries).
        /// - Tier 1: multi-hit or shared-prefix checkpoints protected by
        ///   `score = fanout * hit_count * depth_bonus * 1024 / (now_seq - prev_used_seq)`.
        fn checkpoint_evict_rank(&self, ck: &RadixCheckpoint) -> (u8, u64, u64) {
            let fanout: usize = ck
                .full_page_hashes
                .last()
                .and_then(|h| self.pages.get(h))
                .map_or(1, |n| n.host_refcount.max(1).saturating_add(n.child_count));
            if ck.hit_count <= 1 && fanout <= 1 {
                return (0, 0, ck.last_used_seq);
            }
            let age_k = self.access_seq.saturating_sub(ck.prev_used_seq).max(1);
            let depth_bonus = (ck.full_page_hashes.len() as u64).clamp(1, 8);
            let score = (fanout as u64)
                .saturating_mul(ck.hit_count.max(1))
                .saturating_mul(depth_bonus)
                .saturating_mul(1024)
                / age_k;
            (1, score, ck.last_used_seq)
        }

        /// Evict the lowest-priority Tier-L1 VRAM recurrence slot (keeping any Tier-L2 host copy
        /// intact) and return `(vram_slot, evicted_vram_pages)` (`L5-C1` elastic pool helper).
        pub fn evict_lru_vram_slot(&mut self) -> Option<(usize, Vec<u32>)> {
            let (victim_slot, victim_key) = self
                .vram_slot_owners
                .iter()
                .enumerate()
                .filter_map(|(s, opt_k)| {
                    let k = (*opt_k)?;
                    let rank = self
                        .checkpoints
                        .get(&k)
                        .map_or((0u8, 0u64, 0u64), |c| self.checkpoint_evict_rank(c));
                    Some((s, k, rank))
                })
                .min_by_key(|&(_, _, rank)| rank)
                .map(|(s, k, _)| (s, k))?;
            self.vram_slot_owners[victim_slot] = None;
            let mut old_pages = Vec::new();
            let mut remove_victim = false;
            let mut victim_anchor = 0u64;
            if let Some(vck) = self.checkpoints.get_mut(&victim_key) {
                vck.vram_slot = None;
                old_pages = std::mem::take(&mut vck.vram_pages);
                remove_victim = vck.host_rec.is_none();
                victim_anchor = vck.anchor_hash;
            }
            for &pp in &old_pages {
                self.unlink_phys_checkpoint(pp, victim_key);
            }
            if remove_victim {
                self.checkpoints.remove(&victim_key);
                self.remove_trie_anchor(victim_anchor, victim_key);
            }
            Some((victim_slot, old_pages))
        }

        /// Assign a pooled Tier-L1 VRAM recurrence slot (`0..vram_ckpt_slots`) for `tokens` +
        /// `vram_pages`, LRU-K/fanout-evicting an existing VRAM slot if the pool is full.
        ///
        /// Returns `Some((assigned_slot, evicted_vram_pages))` so `native_engine.rs` can copy
        /// `sess[si].{gdn,hist,ple}` into `vram_ckpts[assigned_slot]` and release any evicted
        /// CoW page refcounts cleanly. Returns `None` if `vram_ckpt_slots == 0` or `tokens` is empty.
        pub fn insert_vram_checkpoint(
            &mut self,
            tokens: Vec<u32>,
            vram_pages: Vec<u32>,
            kv_windows: usize,
            from_slot: usize,
        ) -> Option<(usize, Option<Vec<u32>>)> {
            if self.vram_slot_owners.is_empty() || tokens.is_empty() {
                return None;
            }
            let n_pages = tokens.len().div_ceil(KV_PAGE_TOKENS);
            if vram_pages.len() < n_pages {
                return None;
            }
            let (full_page_hashes, key) = hash_prefix_chain(&tokens);
            let anchor_hash = full_page_hashes.last().copied().unwrap_or(0);
            let full_pages_len = full_page_hashes.len();
            let seq = self.next_seq();

            // Check if this exact prefix already owns a VRAM slot.
            if let Some(existing_slot) = self.checkpoints.get(&key).and_then(|c| {
                if c.tokens == tokens {
                    c.vram_slot
                } else {
                    None
                }
            }) {
                let old_pages = {
                    let existing = self.checkpoints.get_mut(&key)?;
                    existing.prev_used_seq = existing.last_used_seq;
                    existing.last_used_seq = seq;
                    existing.hit_count = existing.hit_count.saturating_add(1);
                    existing.from_slot = from_slot;
                    existing.kv_windows = kv_windows;
                    std::mem::replace(&mut existing.vram_pages, vram_pages.clone())
                };
                for &old_pp in &old_pages {
                    self.unlink_phys_checkpoint(old_pp, key);
                }
                for &new_pp in &vram_pages {
                    self.link_phys_checkpoint(new_pp, key);
                }
                for (lp, (&h, &pp)) in full_page_hashes.iter().zip(vram_pages.iter()).enumerate() {
                    let parent = if lp == 0 { 0u64 } else { full_page_hashes[lp - 1] };
                    self.ensure_page_node(h, parent, seq);
                    let prev_pp = self.pages.get(&h).and_then(|n| n.vram_pp);
                    if let Some(old_pp) = prev_pp
                        && old_pp != pp
                    {
                        self.unlink_phys_page_hash(old_pp, h);
                    }
                    if let Some(node) = self.pages.get_mut(&h) {
                        node.vram_pp = Some(pp);
                        node.prev_used_seq = node.last_used_seq;
                        node.last_used_seq = seq;
                    }
                    self.link_phys_page_hash(pp, h);
                }
                return Some((existing_slot, Some(old_pages)));
            }

            // Pick a free VRAM slot or evict the lowest-priority VRAM slot owner.
            let mut evicted_pages: Option<Vec<u32>> = None;
            let assigned_slot = if let Some(free_slot) =
                self.vram_slot_owners.iter().position(|o| o.is_none())
            {
                free_slot
            } else {
                let (victim_slot, old_p) = self.evict_lru_vram_slot()?;
                if !old_p.is_empty() {
                    evicted_pages = Some(old_p);
                }
                victim_slot
            };

            self.vram_slot_owners[assigned_slot] = Some(key);
            for (lp, (&h, &pp)) in full_page_hashes.iter().zip(vram_pages.iter()).enumerate() {
                let parent = if lp == 0 { 0u64 } else { full_page_hashes[lp - 1] };
                self.ensure_page_node(h, parent, seq);
                let prev_pp = self.pages.get(&h).and_then(|n| n.vram_pp);
                if let Some(old_pp) = prev_pp
                    && old_pp != pp
                {
                    self.unlink_phys_page_hash(old_pp, h);
                }
                if let Some(node) = self.pages.get_mut(&h) {
                    node.vram_pp = Some(pp);
                    node.prev_used_seq = node.last_used_seq;
                    node.last_used_seq = seq;
                }
                self.link_phys_page_hash(pp, h);
            }
            for &pp in &vram_pages {
                self.link_phys_checkpoint(pp, key);
            }

            let entry = self.checkpoints.entry(key).or_insert_with(|| RadixCheckpoint {
                key,
                anchor_hash,
                tokens: tokens.clone(),
                full_page_hashes: full_page_hashes.clone(),
                vram_slot: None,
                vram_pages: Vec::new(),
                host_rec: None,
                tail_host_page: None,
                kv_windows,
                from_slot,
                hit_count: 1,
                prev_used_seq: seq,
                last_used_seq: seq,
            });
            entry.anchor_hash = anchor_hash;
            entry.tokens = tokens;
            entry.full_page_hashes = full_page_hashes;
            entry.vram_slot = Some(assigned_slot);
            entry.vram_pages = vram_pages;
            entry.kv_windows = kv_windows;
            entry.from_slot = from_slot;
            entry.prev_used_seq = entry.last_used_seq;
            entry.last_used_seq = seq;
            self.register_trie_anchor(anchor_hash, key, full_pages_len);

            Some((assigned_slot, evicted_pages))
        }

        /// Insert a Tier-L2 host checkpoint with full `512`-tok page deduplication across branches
        /// and strict PLE-aware `HostMemGuard` + `host_budget_bytes` LRU-K/fanout eviction.
        pub fn insert_host_checkpoint(
            &mut self,
            tokens: Vec<u32>,
            pages: Vec<Arc<PinnedKvPage>>,
            recurrence: Arc<PinnedRecurrence>,
            kv_windows: usize,
            from_slot: usize,
        ) -> bool {
            if self.host_budget_bytes == 0 || tokens.is_empty() {
                return false;
            }
            let full_count = tokens.len() / KV_PAGE_TOKENS;
            let has_tail = !tokens.len().is_multiple_of(KV_PAGE_TOKENS);
            let expected_pages = full_count + usize::from(has_tail);
            if pages.len() < expected_pages {
                return false;
            }
            let (full_page_hashes, key) = hash_prefix_chain(&tokens);
            let anchor_hash = full_page_hashes.last().copied().unwrap_or(0);
            let full_pages_len = full_page_hashes.len();

            // Release any prior host payload for the same exact key before sizing delta.
            if self.checkpoints.contains_key(&key) {
                self.evict_host_payload_for_key(key);
            }

            let tail_page = if has_tail {
                Some(Arc::clone(&pages[full_count]))
            } else {
                None
            };

            let max_entry_bytes = recurrence.byte_len().saturating_add(
                pages[..expected_pages]
                    .iter()
                    .fold(0usize, |acc, p| acc.saturating_add(p.len())),
            );
            if max_entry_bytes > self.host_budget_bytes {
                return false;
            }

            if !self.evict_host_until_fits_for(
                &full_page_hashes,
                &pages,
                tail_page.as_ref(),
                recurrence.byte_len(),
            ) {
                return false;
            }

            let seq = self.next_seq();
            for (lp, &h) in full_page_hashes.iter().enumerate() {
                let parent = if lp == 0 { 0u64 } else { full_page_hashes[lp - 1] };
                self.ensure_page_node(h, parent, seq);
                if let Some(node) = self.pages.get_mut(&h) {
                    if node.host_page.is_none() {
                        self.used_host_bytes = self.used_host_bytes.saturating_add(pages[lp].len());
                        node.host_page = Some(Arc::clone(&pages[lp]));
                    }
                    node.host_refcount = node.host_refcount.saturating_add(1);
                    node.prev_used_seq = node.last_used_seq;
                    node.last_used_seq = seq;
                }
            }
            if let Some(ref tp) = tail_page {
                self.used_host_bytes = self.used_host_bytes.saturating_add(tp.len());
            }
            self.used_host_bytes = self.used_host_bytes.saturating_add(recurrence.byte_len());

            let ck = self.checkpoints.entry(key).or_insert_with(|| RadixCheckpoint {
                key,
                anchor_hash,
                tokens: tokens.clone(),
                full_page_hashes: full_page_hashes.clone(),
                vram_slot: None,
                vram_pages: Vec::new(),
                host_rec: None,
                tail_host_page: None,
                kv_windows,
                from_slot,
                hit_count: 1,
                prev_used_seq: seq,
                last_used_seq: seq,
            });
            ck.anchor_hash = anchor_hash;
            ck.tokens = tokens;
            ck.full_page_hashes = full_page_hashes;
            ck.host_rec = Some(recurrence);
            ck.tail_host_page = tail_page;
            ck.kv_windows = kv_windows;
            ck.from_slot = from_slot;
            ck.prev_used_seq = ck.last_used_seq;
            ck.last_used_seq = seq;
            self.register_trie_anchor(anchor_hash, key, full_pages_len);
            true
        }

        /// Consume a retired [`PendingSnapshot`] (after `poll_complete() == Ok(true)`) and
        /// insert its staged pages + recurrence (with attached optional `PinnedDraftCtx`) into Tier-L2.
        pub fn finish_pending_snapshot(&mut self, mut snap: PendingSnapshot) -> bool {
            let Some(rec) = snap.staged_rec.take() else {
                return false;
            };
            let _ = snap.staged_draft_ctx.take();
            let tokens = std::mem::take(&mut snap.tokens);
            let pages = std::mem::take(&mut snap.staged_pages);
            self.insert_host_checkpoint(tokens, pages, rec, snap.kv_windows, snap.from_slot)
        }

        /// Ensure `slab` has enough free budget for `needed_bytes` by evicting the oldest
        /// Tier-L2 host checkpoints (without touching Tier-L1 VRAM) and draining the slab
        /// freelist if cross-size pooled blocks remain. Returns `true` if `needed_bytes` fits.
        pub fn ensure_slab_headroom(&mut self, needed_bytes: usize) -> bool {
            let Some(slab) = self.slab.as_ref().map(Arc::clone) else {
                return true;
            };
            if needed_bytes == 0 {
                return true;
            }
            if needed_bytes > slab.max_bytes() {
                return false;
            }
            while slab
                .allocated_bytes()
                .saturating_sub(slab.pooled_free_bytes())
                .saturating_add(needed_bytes)
                > slab.max_bytes()
            {
                let Some(vkey) = self.lru_host_checkpoint_key() else {
                    break;
                };
                if self.evict_host_payload_for_key(vkey) == 0 {
                    break;
                }
            }
            if slab.allocated_bytes().saturating_add(needed_bytes) > slab.max_bytes()
                && slab.pooled_free_bytes() > 0
            {
                let _ = slab.drain_freelist();
            }
            slab.allocated_bytes()
                .saturating_sub(slab.pooled_free_bytes())
                .saturating_add(needed_bytes)
                <= slab.max_bytes()
        }

        fn evict_host_payload_for_key(&mut self, key: u64) -> usize {
            let mut freed = 0usize;
            let (hashes, remove_ck, anchor_hash) = {
                let Some(ck) = self.checkpoints.get_mut(&key) else {
                    return 0;
                };
                // VRAM-only checkpoints hold no host refcounts; do not touch `pages` refcounts.
                let Some(rec) = ck.host_rec.take() else {
                    return 0;
                };
                let b = rec.byte_len();
                self.used_host_bytes = self.used_host_bytes.saturating_sub(b);
                freed = freed.saturating_add(b);
                if let Some(tp) = ck.tail_host_page.take() {
                    let tb = tp.len();
                    self.used_host_bytes = self.used_host_bytes.saturating_sub(tb);
                    freed = freed.saturating_add(tb);
                }
                (
                    ck.full_page_hashes.clone(),
                    ck.vram_slot.is_none(),
                    ck.anchor_hash,
                )
            };
            for h in hashes {
                let mut drop_node = false;
                if let Some(node) = self.pages.get_mut(&h) {
                    node.host_refcount = node.host_refcount.saturating_sub(1);
                    if node.host_refcount == 0 {
                        if let Some(pg) = node.host_page.take() {
                            let b = pg.len();
                            self.used_host_bytes = self.used_host_bytes.saturating_sub(b);
                            freed = freed.saturating_add(b);
                        }
                        drop_node = node.vram_pp.is_none();
                    }
                }
                if drop_node {
                    self.remove_page_node(h);
                }
            }
            if remove_ck {
                self.checkpoints.remove(&key);
                self.remove_trie_anchor(anchor_hash, key);
            }
            freed
        }

        fn lru_host_checkpoint_key(&self) -> Option<u64> {
            self.checkpoints
                .values()
                .filter(|ck| ck.host_rec.is_some())
                .min_by_key(|ck| self.checkpoint_evict_rank(ck))
                .map(|ck| ck.key)
        }

        fn uncached_host_bytes(
            &self,
            full_page_hashes: &[u64],
            pages: &[Arc<PinnedKvPage>],
            tail_page: Option<&Arc<PinnedKvPage>>,
            rec_bytes: usize,
        ) -> usize {
            let mut need = rec_bytes;
            for (lp, &h) in full_page_hashes.iter().enumerate() {
                if !self.pages.get(&h).is_some_and(|n| n.host_page.is_some()) {
                    need = need.saturating_add(pages[lp].len());
                }
            }
            if let Some(tp) = tail_page {
                need = need.saturating_add(tp.len());
            }
            need
        }

        fn evict_host_until_fits_for(
            &mut self,
            full_page_hashes: &[u64],
            pages: &[Arc<PinnedKvPage>],
            tail_page: Option<&Arc<PinnedKvPage>>,
            rec_bytes: usize,
        ) -> bool {
            let mut freed = 0usize;
            if let Some(guard) = self.mem_guard {
                let snap_opt = match self.mem_monitor.as_ref() {
                    Some(mon) => mon.snapshot(),
                    None => CachedHostMemMonitor::global().snapshot(),
                };
                if let Some(snap) = snap_opt {
                    let floor = aks_core::capacity::MIN_HOST_FREE_BYTES;
                    let unpinned_ple = self.unpinned_ple_bytes;
                    let mut incoming =
                        self.uncached_host_bytes(full_page_hashes, pages, tail_page, rec_bytes);
                    if guard
                        .check_with_ple(&snap, incoming as u64, unpinned_ple, floor)
                        .is_err()
                    {
                        if let Some(ref slab) = self.slab {
                            freed = freed.saturating_add(slab.drain_freelist());
                        }
                        if guard
                            .check_with_ple(
                                &snap,
                                incoming.saturating_sub(freed) as u64,
                                unpinned_ple,
                                floor,
                            )
                            .is_err()
                        {
                            while let Some(vkey) = self.lru_host_checkpoint_key() {
                                let pooled_before =
                                    self.slab.as_ref().map_or(0, |s| s.pooled_free_bytes());
                                let ev_bytes = self.evict_host_payload_for_key(vkey);
                                let pooled_after =
                                    self.slab.as_ref().map_or(0, |s| s.pooled_free_bytes());
                                let recycled_to_slab = pooled_after.saturating_sub(pooled_before);
                                let direct_os_freed = ev_bytes.saturating_sub(recycled_to_slab);
                                let slab_os_freed =
                                    self.slab.as_ref().map_or(0, |s| s.drain_freelist());
                                freed = freed
                                    .saturating_add(direct_os_freed)
                                    .saturating_add(slab_os_freed);
                                incoming = self.uncached_host_bytes(
                                    full_page_hashes,
                                    pages,
                                    tail_page,
                                    rec_bytes,
                                );
                                if guard
                                    .check_with_ple(
                                        &snap,
                                        incoming.saturating_sub(freed) as u64,
                                        unpinned_ple,
                                        floor,
                                    )
                                    .is_ok()
                                {
                                    break;
                                }
                            }
                            if guard
                                .check_with_ple(
                                    &snap,
                                    incoming.saturating_sub(freed) as u64,
                                    unpinned_ple,
                                    floor,
                                )
                                .is_err()
                            {
                                return false;
                            }
                        }
                    }
                }
            }

            loop {
                let incoming =
                    self.uncached_host_bytes(full_page_hashes, pages, tail_page, rec_bytes);
                if self.used_host_bytes.saturating_add(incoming) <= self.host_budget_bytes {
                    return true;
                }
                let Some(vkey) = self.lru_host_checkpoint_key() else {
                    return false;
                };
                self.evict_host_payload_for_key(vkey);
            }
        }

        /// Register completed session KV pages into the unreferenced clean-LRU VRAM map
        /// so subsequent agents sharing those `512`-token blocks can re-attach via CoW.
        pub fn register_clean_vram_pages(&mut self, tokens: &[u32], phys_pages: &[u32]) {
            let (hashes, _) = hash_prefix_chain(tokens);
            let count = hashes.len().min(phys_pages.len());
            let seq = self.next_seq();
            for lp in 0..count {
                let h = hashes[lp];
                let pp = phys_pages[lp];
                let parent = if lp == 0 { 0u64 } else { hashes[lp - 1] };

                // Keep `clean_vram_pages <-> phys_to_clean_hash` strictly bijective in O(1).
                if let Some(old_pp) = self.clean_vram_pages.insert(h, pp)
                    && old_pp != pp
                    && self.phys_to_clean_hash.get(&old_pp).copied() == Some(h)
                {
                    self.phys_to_clean_hash.remove(&old_pp);
                }
                if let Some(old_h) = self.phys_to_clean_hash.insert(pp, h)
                    && old_h != h
                    && self.clean_vram_pages.get(&old_h).copied() == Some(pp)
                {
                    self.clean_vram_pages.remove(&old_h);
                }
                self.clean_vram_lru.push_back((h, pp));

                self.ensure_page_node(h, parent, seq);
                let prev_pp = self.pages.get(&h).and_then(|n| n.vram_pp);
                if let Some(old_pp) = prev_pp
                    && old_pp != pp
                {
                    self.unlink_phys_page_hash(old_pp, h);
                }
                if let Some(node) = self.pages.get_mut(&h) {
                    node.vram_pp = Some(pp);
                    node.prev_used_seq = node.last_used_seq;
                    node.last_used_seq = seq;
                }
                self.link_phys_page_hash(pp, h);
            }
        }

        /// Return the longest contiguous prefix of clean resident VRAM physical pages matching `prompt`,
        /// updating LRU-K hit counts so shared system-prompt roots resist eviction (`L5-A3`).
        pub fn lookup_clean_vram_prefix(&mut self, prompt: &[u32]) -> Vec<u32> {
            let (hashes, _) = hash_prefix_chain(prompt);
            let seq = self.next_seq();
            let mut matched = Vec::new();
            for h in hashes {
                if let Some(&pp) = self.clean_vram_pages.get(&h) {
                    matched.push(pp);
                    if let Some(node) = self.pages.get_mut(&h) {
                        node.prev_used_seq = node.last_used_seq;
                        node.last_used_seq = seq;
                        node.hit_count = node.hit_count.saturating_add(1);
                    }
                } else {
                    break;
                }
            }
            matched
        }

        /// Pop the least-recently-used unreferenced clean VRAM page for recycling when
        /// `KvPageAllocator::free_list` needs a physical page (strict FIFO/LRU order).
        pub fn pop_evictable_clean_vram_page(&mut self) -> Option<u32> {
            while let Some((h, pp)) = self.clean_vram_lru.pop_front() {
                if self.clean_vram_pages.get(&h).copied() == Some(pp) {
                    self.clean_vram_pages.remove(&h);
                    if self.phys_to_clean_hash.get(&pp).copied() == Some(h) {
                        self.phys_to_clean_hash.remove(&pp);
                    }
                    self.invalidate_vram_page(pp);
                    return Some(pp);
                }
            }
            None
        }

        /// Pop the lowest-priority clean VRAM page using leaf-first LRU-K + prefix fanout scoring
        /// (`L5-A3`): evicts unshared leaf pages (`child_count == 0`, low hit count) BEFORE shared
        /// multi-agent root/prefix pages so parent CoW chains stay intact!
        pub fn pop_evictable_clean_vram_page_lruk(&mut self) -> Option<u32> {
            let victim = self
                .clean_vram_pages
                .iter()
                .map(|(&h, &pp)| {
                    let rank = match self.pages.get(&h) {
                        Some(node) => {
                            let has_children = u8::from(node.child_count > 0);
                            let age_k = self.access_seq.saturating_sub(node.prev_used_seq).max(1);
                            let score = (node.child_count as u64 + 1)
                                .saturating_mul(node.hit_count.max(1))
                                .saturating_mul(1024)
                                / age_k;
                            (has_children, score, node.last_used_seq)
                        }
                        None => (0u8, 0u64, 0u64),
                    };
                    (h, pp, rank)
                })
                .min_by_key(|&(_, _, rank)| rank)
                .map(|(h, pp, _)| (h, pp))?;
            let (h, pp) = victim;
            self.clean_vram_pages.remove(&h);
            if self.phys_to_clean_hash.get(&pp).copied() == Some(h) {
                self.phys_to_clean_hash.remove(&pp);
            }
            self.invalidate_vram_page(pp);
            Some(pp)
        }

        /// Invalidate physical VRAM page `pp` in `O(1)` amortized time across Tier-L1 radix nodes,
        /// clean VRAM pages, and checkpoints (`L5-A3`), preserving Tier-L2 host copies cleanly!
        /// Must be called whenever `KvPageAllocator` overwrites/recycles `pp`.
        pub fn invalidate_vram_page(&mut self, pp: u32) {
            if let Some(ch) = self.phys_to_clean_hash.remove(&pp)
                && self.clean_vram_pages.get(&ch).copied() == Some(pp)
            {
                self.clean_vram_pages.remove(&ch);
            }
            if let Some(hashes) = self.phys_to_page_hashes.remove(&pp) {
                for h in hashes {
                    let mut drop_node = false;
                    if let Some(node) = self.pages.get_mut(&h)
                        && node.vram_pp == Some(pp)
                    {
                        node.vram_pp = None;
                        if node.host_page.is_none() {
                            drop_node = true;
                        }
                    }
                    if drop_node {
                        self.remove_page_node(h);
                    }
                }
            }
            if let Some(ck_keys) = self.phys_to_checkpoints.remove(&pp) {
                for key in ck_keys {
                    let mut demoted_slot: Option<usize> = None;
                    let mut other_pages: Vec<u32> = Vec::new();
                    let mut remove_ck = false;
                    let mut anchor_hash = 0u64;
                    if let Some(ck) = self.checkpoints.get_mut(&key)
                        && ck.vram_pages.contains(&pp)
                    {
                        demoted_slot = ck.vram_slot.take();
                        other_pages = std::mem::take(&mut ck.vram_pages);
                        remove_ck = ck.host_rec.is_none();
                        anchor_hash = ck.anchor_hash;
                    }
                    for other_pp in other_pages {
                        if other_pp != pp {
                            self.unlink_phys_checkpoint(other_pp, key);
                        }
                    }
                    if let Some(slot) = demoted_slot
                        && let Some(owner) = self.vram_slot_owners.get_mut(slot)
                        && *owner == Some(key)
                    {
                        *owner = None;
                    }
                    if remove_ck {
                        self.checkpoints.remove(&key);
                        self.remove_trie_anchor(anchor_hash, key);
                    }
                }
            }
        }
    }

}

/// Bounded-RAM, multi-threaded BF16 -> MXFP8 (`F8_E4M3` + `UE8M0/32`) streaming converter
/// for DFlash 2 drafter weights (`fc` + 5x`[q, o, gate, up, down]`) at boot.
///
/// Convention (matches Blackwell `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X`):
/// - `ue8m0_to_f32(s) = f32::from_bits((s as u32) << 23)` (`2^(s - 127)`).
/// - For each 32-element row block: `amax = max(|x_0..31|)`,
///   `s = if amax == 0.0 { 127 } else { (((amax * (1.0/448.0)).to_bits() + 0x007F_FFFF) >> 23).clamp(1, 254) as u8 }`,
///   `inv_scale = f32::from_bits(((254 - s) as u32) << 23)`,
///   RNE `F8_E4M3` clamped to `±448.0` (`0x7E`/`0xFE`, never NaN `0x7F`/`0xFF`).
pub mod online_mxfp8 {
    use std::fs::File;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;
    use std::sync::Arc;

    use anyhow::{Context, Result, ensure};
    use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};

    use crate::dflash2_loader::SafeTensorsHeader;

    /// Elements per MXFP8 `UE8M0` scale block.
    pub const MXFP8_GROUP_SIZE: usize = 32;
    /// Maximum host staging chunk bytes (keeps total host staging strictly `<= 64 MB`).
    pub const MXFP8_STAGE_CHUNK_BYTES: usize = 32 * 1024 * 1024;
    /// Fixed length of the device DFlash2 MXFP8 pointer table at Window 94 slot `6073`.
    pub const DRAFT_MXFP8_TBL_LEN: usize = 60;

    const _: () = assert!(MXFP8_GROUP_SIZE == 32 && DRAFT_MXFP8_TBL_LEN == 60);

    /// Decode a `UE8M0` scale byte (`2^(s - 127)`).
    #[inline]
    pub fn ue8m0_to_f32(s: u8) -> f32 {
        f32::from_bits((s as u32) << 23)
    }

    /// Compute the exact `UE8M0` scale byte for an `F8_E4M3` 32-element block given `amax`.
    #[inline]
    pub fn ue8m0_for_e4m3_amax(amax: f32) -> u8 {
        if amax == 0.0 || !amax.is_finite() {
            127u8
        } else {
            let scaled = amax * (1.0f32 / 448.0f32);
            let exp = scaled.to_bits().wrapping_add(0x007F_FFFF) >> 23;
            exp.clamp(1, 254) as u8
        }
    }

    /// Compute the exact inverse `UE8M0` scale factor `2^(127 - s)`.
    #[inline]
    pub fn ue8m0_inv_scale(s: u8) -> f32 {
        f32::from_bits((254u32.saturating_sub(s as u32)) << 23)
    }

    /// Exact round-to-nearest-even `f32 -> F8_E4M3` (`E4M3FN`, no Inf, never emits NaN `0x7F`/`0xFF`;
    /// clamps magnitude to `448.0` -> `0x7E`/`0xFE`).
    #[inline]
    pub fn f32_to_e4m3_rne(v: f32) -> u8 {
        if !v.is_finite() {
            return 0u8;
        }
        let bits = v.to_bits();
        let sign = ((bits >> 24) & 0x80) as u8;
        let abs_v = f32::from_bits(bits & 0x7FFF_FFFF);
        if abs_v >= 448.0 {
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

    /// Decode a finite `F8_E4M3` byte (`E4M3FN`) back to `f32`.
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
        f32::from_bits(((u16::from_le_bytes([lo, hi])) as u32) << 16)
    }

    /// Quantize one BF16 row (`cols` elements, `cols % 32 == 0`) into `out_w[cols]` (`F8_E4M3`)
    /// and `out_s[cols / 32]` (`UE8M0`).
    #[inline]
    fn quantize_bf16_single_row(bf16_row: &[u8], cols: usize, out_w: &mut [u8], out_s: &mut [u8]) {
        let groups = cols / MXFP8_GROUP_SIZE;
        let mut vals = [0.0f32; MXFP8_GROUP_SIZE];
        for (g, scale_slot) in out_s.iter_mut().enumerate().take(groups) {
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
            *scale_slot = sb;
            for i in 0..MXFP8_GROUP_SIZE {
                out_w[w_off + i] = f32_to_e4m3_rne(vals[i] * inv_s);
            }
        }
    }

    /// Multi-threaded BF16 -> MXFP8 (`F8_E4M3` + `UE8M0/32`) conversion into caller-owned
    /// staging slices (`std::thread::scope`, zero heap allocation).
    pub fn quantize_bf16_rows_into(
        bf16_raw: &[u8],
        rows: usize,
        cols: usize,
        out_w: &mut [u8],
        out_s: &mut [u8],
    ) -> Result<()> {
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
            return Ok(());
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
            for r in 0..rows {
                quantize_bf16_single_row(
                    &bf16_raw[r * row_bf16_b..(r + 1) * row_bf16_b],
                    cols,
                    &mut out_w[r * cols..(r + 1) * cols],
                    &mut out_s[r * groups..(r + 1) * groups],
                );
            }
            return Ok(());
        }
        let rows_per_t = rows.div_ceil(n_threads);
        std::thread::scope(|scope| {
            let mut rem_b = bf16_raw;
            let mut rem_w = out_w;
            let mut rem_s = out_s;
            while !rem_w.is_empty() {
                let take_rows = (rem_w.len() / cols).min(rows_per_t);
                let (b_chunk, b_rest) = rem_b.split_at(take_rows * row_bf16_b);
                let (w_chunk, w_rest) = rem_w.split_at_mut(take_rows * cols);
                let (s_chunk, s_rest) = rem_s.split_at_mut(take_rows * groups);
                rem_b = b_rest;
                rem_w = w_rest;
                rem_s = s_rest;
                scope.spawn(move || {
                    for r in 0..take_rows {
                        quantize_bf16_single_row(
                            &b_chunk[r * row_bf16_b..(r + 1) * row_bf16_b],
                            cols,
                            &mut w_chunk[r * cols..(r + 1) * cols],
                            &mut s_chunk[r * groups..(r + 1) * groups],
                        );
                    }
                });
            }
        });
        Ok(())
    }

    /// Multi-threaded BF16 -> MXFP8 (`F8_E4M3` + `UE8M0/32`) sidecar converter returning
    /// `(w_e4m3, s_ue8m0)`.
    pub fn bf16_to_mxfp8_sidecar(
        bf16_raw: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        ensure!(
            cols > 0 && cols.is_multiple_of(MXFP8_GROUP_SIZE),
            "MXFP8 cols={cols} must be a non-zero multiple of {MXFP8_GROUP_SIZE}"
        );
        let groups = cols / MXFP8_GROUP_SIZE;
        let mut out_w = vec![0u8; rows.checked_mul(cols).context("w len overflow")?];
        let mut out_s = vec![0u8; rows.checked_mul(groups).context("s len overflow")?];
        quantize_bf16_rows_into(bf16_raw, rows, cols, &mut out_w, &mut out_s)?;
        Ok((out_w, out_s))
    }

    /// Stream one BF16 tensor directly from a safetensors `File` via bounded `pread` row chunks
    /// (`<= 48 MiB` total host staging RAM) directly into GPU MXFP8 `(F8_E4M3, UE8M0/32)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upload_safetensors_bf16_as_mxfp8(
        stream: &Arc<CudaStream>,
        file: &File,
        header: &SafeTensorsHeader,
        data_offset: u64,
        name: &str,
        rows: usize,
        cols: usize,
        bf16_stage: &mut Vec<u8>,
        w_stage: &mut Vec<u8>,
        s_stage: &mut Vec<u8>,
    ) -> Result<(CudaSlice<u8>, CudaSlice<u8>)> {
        ensure!(
            cols > 0 && cols.is_multiple_of(MXFP8_GROUP_SIZE),
            "{name}: cols={cols} not divisible by {MXFP8_GROUP_SIZE}"
        );
        let entry = header
            .tensors
            .get(name)
            .with_context(|| format!("missing safetensors tensor {name}"))?;
        ensure!(
            entry.dtype == "BF16",
            "{name}: expected BF16 dtype, got {}",
            entry.dtype
        );
        let expected_shape = [rows, cols];
        ensure!(
            entry.shape.as_slice() == expected_shape,
            "{name}: expected shape {:?}, got {:?}",
            expected_shape,
            entry.shape
        );
        let groups = cols / MXFP8_GROUP_SIZE;
        let row_bf16_b = cols * 2;
        let expected_bf16_bytes = rows * row_bf16_b;
        ensure!(
            entry.byte_size() == expected_bf16_bytes,
            "{name}: byte_size {} != expected {expected_bf16_bytes}",
            entry.byte_size()
        );
        let tensor_file_off = data_offset
            .checked_add(entry.data_offsets[0])
            .with_context(|| format!("{name}: file offset overflow"))?;

        let dev_w = crate::graph_cache::alloc_zeros::<u8>(stream, rows * cols)
            .with_context(|| format!("alloc MXFP8 w for {name}"))?;
        let dev_s = crate::graph_cache::alloc_zeros::<u8>(stream, rows * groups)
            .with_context(|| format!("alloc MXFP8 s for {name}"))?;
        let w_base = dev_w.device_ptr(stream).0;
        let s_base = dev_s.device_ptr(stream).0;

        // Bound `bf16_stage + w_stage + s_stage <= 48 MiB < 64 MB`.
        let per_row_total = row_bf16_b + cols + groups;
        let chunk_rows = (48 * 1024 * 1024 / per_row_total).max(1).min(rows);
        let mut r0 = 0usize;
        while r0 < rows {
            let take = (rows - r0).min(chunk_rows);
            let b_len = take * row_bf16_b;
            let w_len = take * cols;
            let s_len = take * groups;
            bf16_stage.resize(b_len, 0);
            w_stage.resize(w_len, 0);
            s_stage.resize(s_len, 0);
            let off = tensor_file_off + (r0 * row_bf16_b) as u64;
            #[cfg(unix)]
            file.read_exact_at(&mut bf16_stage[..b_len], off)
                .with_context(|| format!("pread {name} rows {r0}..{}", r0 + take))?;
            #[cfg(not(unix))]
            {
                use std::io::{Read, Seek, SeekFrom};
                let mut f = file.try_clone()?;
                f.seek(SeekFrom::Start(off))?;
                f.read_exact(&mut bf16_stage[..b_len])?;
            }
            quantize_bf16_rows_into(
                &bf16_stage[..b_len],
                take,
                cols,
                &mut w_stage[..w_len],
                &mut s_stage[..s_len],
            )?;
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    w_base + (r0 * cols) as u64,
                    &w_stage[..w_len],
                    stream.cu_stream(),
                )
                .with_context(|| format!("H2D MXFP8 w {name} rows {r0}..{}", r0 + take))?;
                cudarc::driver::result::memcpy_htod_async(
                    s_base + (r0 * groups) as u64,
                    &s_stage[..s_len],
                    stream.cu_stream(),
                )
                .with_context(|| format!("H2D MXFP8 s {name} rows {r0}..{}", r0 + take))?;
            }
            stream
                .synchronize()
                .with_context(|| format!("sync MXFP8 safetensors H2D {name}"))?;
            r0 += take;
        }
        Ok((dev_w, dev_s))
    }

    /// Build the 480-byte `u64[60]` DFlash 2 MXFP8 pointer table (`W94_DRAFT_MXFP8_TBL`, slot 6073)
    /// directly from already-loaded [`super::DFlash2GpuWeights`] GPU allocations and the native
    /// MXFP8 target/sliced `lm_head` pointer pair (`0` extra weight VRAM, `0` duplicate copies,
    /// `0` extra file reads).
    pub fn build_dflash2_mxfp8_table_from_weights(
        stream: &Arc<CudaStream>,
        weights: &super::DFlash2GpuWeights,
        sliced_head_pair: (u64, u64),
    ) -> Result<CudaSlice<u64>> {
        ensure!(
            weights.layers.len() == 5,
            "DFlash2 MXFP8 table expects 5 layers, got {}",
            weights.layers.len()
        );
        ensure!(
            sliced_head_pair.0 != 0 && sliced_head_pair.1 != 0,
            "DFlash2 MXFP8 table requires non-null native MXFP8 lm_head (w={:#x}, s={:#x})",
            sliced_head_pair.0,
            sliced_head_pair.1
        );

        let p8 = |s: &CudaSlice<u8>| s.device_ptr(stream).0;
        let mut tbl = [0u64; DRAFT_MXFP8_TBL_LEN];
        tbl[0] = p8(&weights.fc);
        tbl[1] = p8(&weights.fc_scale);
        tbl[2] = sliced_head_pair.0;
        tbl[3] = sliced_head_pair.1;

        for (l, lw) in weights.layers.iter().enumerate() {
            let base = 4 + l * 10;
            tbl[base] = p8(&lw.q_proj);
            tbl[base + 1] = p8(&lw.q_proj_scale);
            tbl[base + 2] = p8(&lw.o_proj);
            tbl[base + 3] = p8(&lw.o_proj_scale);
            tbl[base + 4] = p8(&lw.gate_proj);
            tbl[base + 5] = p8(&lw.gate_proj_scale);
            tbl[base + 6] = p8(&lw.up_proj);
            tbl[base + 7] = p8(&lw.up_proj_scale);
            tbl[base + 8] = p8(&lw.down_proj);
            tbl[base + 9] = p8(&lw.down_proj_scale);
        }

        tbl[54] = weights.candidate_hidden_proj.as_ref().map_or(0, p8);
        tbl[55] = weights.candidate_hidden_proj_scale.as_ref().map_or(0, p8);
        tbl[56] = weights.predecessor_codebook.as_ref().map_or(0, p8);
        tbl[57] = weights.predecessor_codebook_scale.as_ref().map_or(0, p8);
        tbl[58] = weights.successor_codebook.as_ref().map_or(0, p8);
        tbl[59] = weights.successor_codebook_scale.as_ref().map_or(0, p8);

        let mut d_tbl = crate::graph_cache::alloc_zeros::<u64>(stream, DRAFT_MXFP8_TBL_LEN)
            .context("alloc W94_DRAFT_MXFP8_TBL u64[60]")?;
        stream
            .memcpy_htod(&tbl[..], &mut d_tbl)
            .context("upload W94_DRAFT_MXFP8_TBL u64[60]")?;
        stream
            .synchronize()
            .context("sync W94_DRAFT_MXFP8_TBL upload")?;
        Ok(d_tbl)
    }
}
