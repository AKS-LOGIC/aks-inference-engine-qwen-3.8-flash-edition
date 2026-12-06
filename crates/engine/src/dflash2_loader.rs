//! DFlash 2 Checkpoint Config & SafeTensors Reader (`dflash2_loader.rs`)
//!
//! Host-side configuration parser, SafeTensors header validator, and `pread`
//! BF16 tensor streamer for `incoai/Qwen3.8-Flash-Next-DFlash2`
//! (5 layers, hidden 2560, GQA 32Q/8KV, 2-tap dynamic conv).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io::Read;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

use serde::Deserialize;

// =============================================================================
// 1. Error and Result Types
// =============================================================================

#[derive(Debug)]
pub struct DFlash2Error(pub String);

impl fmt::Display for DFlash2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DFlash2 error: {}", self.0)
    }
}

impl std::error::Error for DFlash2Error {}

impl From<std::io::Error> for DFlash2Error {
    fn from(e: std::io::Error) -> Self {
        DFlash2Error(format!("I/O error: {}", e))
    }
}

impl From<String> for DFlash2Error {
    fn from(s: String) -> Self {
        DFlash2Error(s)
    }
}

impl From<&str> for DFlash2Error {
    fn from(s: &str) -> Self {
        DFlash2Error(s.to_string())
    }
}

pub type Result<T> = std::result::Result<T, DFlash2Error>;

// =============================================================================
// 2. DFlash 2 Architecture Configuration (Strict serde_json)
// =============================================================================

/// Maximum accepted SafeTensors JSON header size (16 MiB; Qwen3.8-DFlash2 is 8,800 B).
pub const MAX_SAFETENSORS_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Canonical upstream BF16 checkpoint directory on this host.
pub const DEFAULT_BF16_CHECKPOINT_DIR: &str = "model-weights/AKS-inference-engine/Qwen3.8-Flash-Next-DFlash2";

#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub mask_token_id: u32,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub target_layer_ids: Vec<usize>,
    pub num_target_layers: usize,
}

impl Default for DFlash2Config {
    fn default() -> Self {
        Self::default_qwen38_dflash2()
    }
}

#[derive(Deserialize)]
struct RawRopeParameters {
    rope_theta: f64,
}

#[derive(Deserialize)]
struct RawDFlashSubConfig {
    block_size: usize,
    conv_kernel_size: usize,
    conv_group_size: usize,
    mask_token_id: u32,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
}

#[derive(Deserialize)]
struct RawDFlash2ConfigJson {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    rope_parameters: RawRopeParameters,
    sliding_window: usize,
    num_target_layers: usize,
    dtype: String,
    dflash_config: RawDFlashSubConfig,
}

impl DFlash2Config {
    /// Canonical configuration for `incoai/Qwen3.8-Flash-Next-DFlash2`.
    pub fn default_qwen38_dflash2() -> Self {
        Self {
            hidden_size: 2560,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 7680,
            vocab_size: 248320,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            sliding_window: 2048,
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 16,
            mask_token_id: 248077,
            selector_rank: 256,
            selector_top_k: 16,
            target_layer_ids: vec![5, 15, 25, 35, 45],
            num_target_layers: 48,
        }
    }

    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_json_slice(&bytes)
    }

    pub fn from_json_str(s: &str) -> Result<Self> {
        Self::from_json_slice(s.as_bytes())
    }

    /// Strictly deserialize `config.json` with zero silent field defaults.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self> {
        let raw: RawDFlash2ConfigJson = serde_json::from_slice(bytes).map_err(|e| {
            DFlash2Error(format!(
                "invalid or incomplete DFlash2 config.json (strict parse, no defaults): {e}"
            ))
        })?;

        if raw.dtype != "bfloat16" {
            return Err(DFlash2Error(format!(
                "Constraint #1 violation: DFlash2 config.json dtype is {:?}, expected \"bfloat16\"",
                raw.dtype
            )));
        }
        if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
            return Err(DFlash2Error(format!(
                "invalid rms_norm_eps {}: must be finite and > 0",
                raw.rms_norm_eps
            )));
        }
        if !raw.rope_parameters.rope_theta.is_finite() || raw.rope_parameters.rope_theta <= 0.0 {
            return Err(DFlash2Error(format!(
                "invalid rope_parameters.rope_theta {}: must be finite and > 0",
                raw.rope_parameters.rope_theta
            )));
        }

        let cfg = Self {
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            intermediate_size: raw.intermediate_size,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps as f32,
            rope_theta: raw.rope_parameters.rope_theta as f32,
            sliding_window: raw.sliding_window,
            block_size: raw.dflash_config.block_size,
            conv_kernel_size: raw.dflash_config.conv_kernel_size,
            conv_group_size: raw.dflash_config.conv_group_size,
            mask_token_id: raw.dflash_config.mask_token_id,
            selector_rank: raw.dflash_config.selector_rank,
            selector_top_k: raw.dflash_config.selector_top_k,
            target_layer_ids: raw.dflash_config.target_layer_ids,
            num_target_layers: raw.num_target_layers,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    #[inline]
    pub fn num_taps(&self) -> usize {
        self.target_layer_ids.len()
    }

    #[inline]
    pub fn feature_dim(&self) -> usize {
        self.num_taps() * self.hidden_size
    }

    #[inline]
    pub fn num_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    #[inline]
    pub fn conv_proj_rows(&self) -> usize {
        2 * self.conv_kernel_size * self.num_groups()
    }

    /// Validates structural invariants required for native-BF16 fused execution.
    pub fn validate(&self) -> Result<()> {
        if self.hidden_size == 0
            || self.conv_group_size == 0
            || !self.hidden_size.is_multiple_of(self.conv_group_size)
        {
            return Err(DFlash2Error(format!(
                "invalid conv grouping: hidden_size {} not divisible by conv_group_size {}",
                self.hidden_size, self.conv_group_size
            )));
        }
        if self.num_hidden_layers == 0 || self.target_layer_ids.is_empty() {
            return Err(DFlash2Error(
                "num_hidden_layers and target_layer_ids must be non-empty".into(),
            ));
        }
        if self.block_size < 2 {
            return Err(DFlash2Error(format!(
                "block_size {} must be >= 2",
                self.block_size
            )));
        }
        if self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return Err(DFlash2Error(format!(
                "num_attention_heads {} not divisible by num_key_value_heads {}",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        for &tid in &self.target_layer_ids {
            if tid >= self.num_target_layers {
                return Err(DFlash2Error(format!(
                    "target_layer_id {tid} >= num_target_layers {}",
                    self.num_target_layers
                )));
            }
        }
        Ok(())
    }
}

// =============================================================================
// 3. SafeTensors Metadata & Pread Streamer
// =============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}

impl TensorEntry {
    #[inline]
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    #[inline]
    pub fn byte_size(&self) -> usize {
        (self.data_offsets[1] - self.data_offsets[0]) as usize
    }
}

#[derive(Debug, Clone)]
pub struct SafeTensorsHeader {
    pub header_size: u64,
    pub tensors: HashMap<String, TensorEntry>,
}

impl SafeTensorsHeader {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(DFlash2Error("file too short for safetensors header".into()));
        }
        let header_size_u64 = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        if header_size_u64 == 0 || header_size_u64 > MAX_SAFETENSORS_HEADER_BYTES as u64 {
            return Err(DFlash2Error(format!(
                "safetensors header_size {} out of range (1..={})",
                header_size_u64, MAX_SAFETENSORS_HEADER_BYTES
            )));
        }
        let header_size = header_size_u64 as usize;
        let total_header = 8usize
            .checked_add(header_size)
            .ok_or_else(|| DFlash2Error("safetensors header size overflow".into()))?;
        if bytes.len() < total_header {
            return Err(DFlash2Error("truncated safetensors header".into()));
        }
        let header_slice = &bytes[8..total_header];
        let root: serde_json::Value = serde_json::from_slice(header_slice)
            .map_err(|e| DFlash2Error(format!("invalid safetensors JSON header: {e}")))?;
        let obj = root
            .as_object()
            .ok_or_else(|| DFlash2Error("safetensors header is not a JSON object".into()))?;

        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, val) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = val
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| DFlash2Error(format!("tensor {} missing dtype", name)))?
                .to_string();

            let shape_arr = val
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| DFlash2Error(format!("tensor {} missing shape", name)))?;
            let mut shape = Vec::with_capacity(shape_arr.len());
            for (dim_idx, s) in shape_arr.iter().enumerate() {
                let d_u64 = s.as_u64().ok_or_else(|| {
                    DFlash2Error(format!(
                        "tensor {} shape[{}] is not a non-negative integer",
                        name, dim_idx
                    ))
                })?;
                let d = usize::try_from(d_u64).map_err(|_| {
                    DFlash2Error(format!("tensor {} shape[{}] overflows usize", name, dim_idx))
                })?;
                shape.push(d);
            }

            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| DFlash2Error(format!("tensor {} missing data_offsets", name)))?;

            if offsets.len() != 2 {
                return Err(DFlash2Error(format!(
                    "tensor {} data_offsets must have length 2",
                    name
                )));
            }
            let start = offsets[0].as_u64().ok_or_else(|| {
                DFlash2Error(format!(
                    "tensor {} data_offsets[0] is not a number: refusing to read a \
                     silent zero-length bank",
                    name
                ))
            })?;
            let end = offsets[1].as_u64().ok_or_else(|| {
                DFlash2Error(format!(
                    "tensor {} data_offsets[1] is not a number: refusing to read a \
                     silent zero-length bank",
                    name
                ))
            })?;
            if end < start {
                return Err(DFlash2Error(format!(
                    "tensor {} data_offsets inverted: start {} > end {}",
                    name, start, end
                )));
            }
            if end - start == 0 && !shape.iter().all(|&d| d == 0) {
                return Err(DFlash2Error(format!(
                    "tensor {} has shape {:?} but a zero-length byte range [{}, {}]: \
                     no producer, refusing the silent zero",
                    name, shape, start, end
                )));
            }

            tensors.insert(
                name.clone(),
                TensorEntry {
                    name: name.clone(),
                    dtype,
                    shape,
                    data_offsets: [start, end],
                },
            );
        }

        Ok(Self {
            header_size: header_size_u64,
            tensors,
        })
    }

    /// Reads ONLY the 8-byte prefix + JSON header from `path` (`8,808 B` on DFlash2)
    /// without mapping or reading multi-GB tensor payloads. Returns `(header, data_offset, file_len)`.
    pub fn read_from_file(path: impl AsRef<Path>) -> Result<(Self, u64, u64)> {
        let mut file = File::open(path.as_ref())?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(DFlash2Error(format!(
                "safetensors file {} too short ({file_len} bytes)",
                path.as_ref().display()
            )));
        }
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)?;
        let header_size = u64::from_le_bytes(len_bytes);
        if header_size == 0 || header_size > MAX_SAFETENSORS_HEADER_BYTES as u64 {
            return Err(DFlash2Error(format!(
                "safetensors header_size {} out of range (1..={})",
                header_size, MAX_SAFETENSORS_HEADER_BYTES
            )));
        }
        let data_offset = 8u64
            .checked_add(header_size)
            .ok_or_else(|| DFlash2Error("safetensors data_offset overflow".into()))?;
        if data_offset > file_len {
            return Err(DFlash2Error(format!(
                "safetensors header ({data_offset}) exceeds file size ({file_len})"
            )));
        }
        let mut header_bytes = vec![0u8; data_offset as usize];
        header_bytes[..8].copy_from_slice(&len_bytes);
        file.read_exact(&mut header_bytes[8..])?;
        let header = Self::parse(&header_bytes)?;
        header.validate_file_bounds(file_len)?;
        Ok((header, data_offset, file_len))
    }

    /// Ensures every tensor's `[data_offsets[0], data_offsets[1])` fits within `file_len`.
    pub fn validate_file_bounds(&self, file_len: u64) -> Result<()> {
        let data_offset = 8u64
            .checked_add(self.header_size)
            .ok_or_else(|| DFlash2Error("safetensors data_offset overflow".into()))?;
        if data_offset > file_len {
            return Err(DFlash2Error(format!(
                "safetensors header ({data_offset}) exceeds file size ({file_len})"
            )));
        }
        for entry in self.tensors.values() {
            if entry.data_offsets[1] < entry.data_offsets[0] {
                return Err(DFlash2Error(format!(
                    "tensor {} data_offsets inverted: [{}, {}]",
                    entry.name, entry.data_offsets[0], entry.data_offsets[1]
                )));
            }
            let end = data_offset
                .checked_add(entry.data_offsets[1])
                .ok_or_else(|| {
                    DFlash2Error(format!("tensor {} data_offsets[1] overflow", entry.name))
                })?;
            if end > file_len {
                return Err(DFlash2Error(format!(
                    "tensor {} end byte {} exceeds file length {}",
                    entry.name, end, file_len
                )));
            }
        }
        Ok(())
    }

    /// Verifies all 81 expected tensors against the native-BF16 DFlash2 specification:
    /// exact count, exact shape, `dtype == "BF16"`, and exact `byte_size == elems * 2`.
    pub fn validate_dflash2(&self, config: &DFlash2Config) -> Result<()> {
        config.validate()?;
        let expected = expected_dflash2_tensors(config);
        if self.tensors.len() != expected.len() {
            return Err(DFlash2Error(format!(
                "tensor count mismatch: found {} in safetensors, expected {}",
                self.tensors.len(),
                expected.len()
            )));
        }

        for (name, expected_shape) in &expected {
            let entry = self
                .tensors
                .get(name)
                .ok_or_else(|| DFlash2Error(format!("missing required tensor: {}", name)))?;

            if &entry.shape != expected_shape {
                return Err(DFlash2Error(format!(
                    "tensor {} shape mismatch: got {:?}, expected {:?}",
                    name, entry.shape, expected_shape
                )));
            }

            if entry.dtype != "BF16" {
                return Err(DFlash2Error(format!(
                    "tensor {} dtype mismatch: got {}, expected BF16 (Constraint #1)",
                    name, entry.dtype
                )));
            }

            if entry.data_offsets[1] < entry.data_offsets[0] {
                return Err(DFlash2Error(format!(
                    "tensor {} data_offsets inverted: [{}, {}]",
                    name, entry.data_offsets[0], entry.data_offsets[1]
                )));
            }

            let expected_bytes = expected_shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .and_then(|elems| elems.checked_mul(2))
                .ok_or_else(|| DFlash2Error(format!("tensor {} byte count overflow", name)))?;
            if entry.byte_size() != expected_bytes {
                return Err(DFlash2Error(format!(
                    "tensor {} byte_size mismatch: got {} B, expected {} B (BF16)",
                    name,
                    entry.byte_size(),
                    expected_bytes
                )));
            }
        }

        Ok(())
    }
}

/// Computes the complete list of 81 expected tensors and their shapes.
pub fn expected_dflash2_tensors(cfg: &DFlash2Config) -> HashMap<String, Vec<usize>> {
    let mut m = HashMap::with_capacity(81);
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim; // 32 * 128 = 4096
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim; // 8 * 128 = 1024
    let conv_p = cfg.conv_proj_rows(); // 640
    let taps_dim = cfg.feature_dim(); // 12800

    // Tap projection
    m.insert("fc.weight".into(), vec![h, taps_dim]);
    m.insert("hidden_norm.weight".into(), vec![h]);

    // 5 Transformer layers
    for i in 0..cfg.num_hidden_layers {
        let p = format!("layers.{}.", i);
        // Norms
        m.insert(format!("{}input_layernorm.weight", p), vec![h]);
        m.insert(format!("{}post_attention_layernorm.weight", p), vec![h]);
        m.insert(format!("{}self_attn.q_norm.weight", p), vec![cfg.head_dim]);
        m.insert(format!("{}self_attn.k_norm.weight", p), vec![cfg.head_dim]);

        // Attention
        m.insert(format!("{}self_attn.q_proj.weight", p), vec![q_dim, h]);
        m.insert(format!("{}self_attn.k_proj.weight", p), vec![kv_dim, h]);
        m.insert(format!("{}self_attn.v_proj.weight", p), vec![kv_dim, h]);
        m.insert(format!("{}self_attn.o_proj.weight", p), vec![h, q_dim]);

        // Dynamic conv
        m.insert(
            format!("{}attention_conv.base_kernel", p),
            vec![cfg.conv_kernel_size, cfg.conv_kernel_size, h],
        );
        m.insert(
            format!("{}attention_conv.kernel_projection.weight", p),
            vec![conv_p, h],
        );
        m.insert(
            format!("{}mlp_conv.base_kernel", p),
            vec![cfg.conv_kernel_size, cfg.conv_kernel_size, h],
        );
        m.insert(
            format!("{}mlp_conv.kernel_projection.weight", p),
            vec![conv_p, h],
        );

        // MLP
        m.insert(format!("{}mlp.gate_proj.weight", p), vec![inter, h]);
        m.insert(format!("{}mlp.up_proj.weight", p), vec![inter, h]);
        m.insert(format!("{}mlp.down_proj.weight", p), vec![h, inter]);
    }

    // Final norm
    m.insert("norm.weight".into(), vec![h]);

    // Candidate selector
    m.insert(
        "candidate_selector.hidden_projection.weight".into(),
        vec![cfg.selector_rank, h],
    );
    m.insert(
        "candidate_selector.predecessor_codebook".into(),
        vec![cfg.vocab_size, cfg.selector_rank],
    );
    m.insert(
        "candidate_selector.successor_codebook".into(),
        vec![cfg.vocab_size, cfg.selector_rank],
    );

    m
}

/// Reads a validated BF16 tensor's raw bytes from `file` using `pread` (`read_exact_at`
/// on Unix) into a single caller-owned reusable `scratch` buffer, avoiding both `mmap`
/// page-cache pressure and `Vec<f32>` expansion (Constraint #15).
pub fn read_bf16_tensor_into<'a>(
    file: &File,
    header: &SafeTensorsHeader,
    data_offset: u64,
    name: &str,
    expected_shape: &[usize],
    scratch: &'a mut Vec<u8>,
) -> Result<&'a [u8]> {
    let entry = header
        .tensors
        .get(name)
        .ok_or_else(|| DFlash2Error(format!("missing tensor {}", name)))?;
    if entry.dtype != "BF16" {
        return Err(DFlash2Error(format!(
            "tensor {} dtype mismatch: expected BF16, got {}",
            name, entry.dtype
        )));
    }
    if entry.shape.as_slice() != expected_shape {
        return Err(DFlash2Error(format!(
            "tensor {} shape mismatch: expected {:?}, got {:?}",
            name, expected_shape, entry.shape
        )));
    }
    if entry.data_offsets[1] < entry.data_offsets[0] {
        return Err(DFlash2Error(format!(
            "tensor {} data_offsets inverted: [{}, {}]",
            name, entry.data_offsets[0], entry.data_offsets[1]
        )));
    }
    let expected_bytes = expected_shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .and_then(|e| e.checked_mul(2))
        .ok_or_else(|| DFlash2Error(format!("tensor {} byte length overflow", name)))?;
    if entry.byte_size() != expected_bytes {
        return Err(DFlash2Error(format!(
            "tensor {} byte_size {} != expected {}",
            name,
            entry.byte_size(),
            expected_bytes
        )));
    }
    let file_off = data_offset
        .checked_add(entry.data_offsets[0])
        .ok_or_else(|| DFlash2Error(format!("tensor {} file offset overflow", name)))?;

    scratch.resize(expected_bytes, 0);
    #[cfg(unix)]
    file.read_exact_at(scratch, file_off)?;
    #[cfg(not(unix))]
    {
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(file_off))?;
        f.read_exact(scratch)?;
    }
    Ok(&scratch[..expected_bytes])
}
