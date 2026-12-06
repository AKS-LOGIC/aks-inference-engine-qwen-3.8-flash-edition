//! Host-side draft-vocabulary subset mapping and `lm_head` / `lm_head_s` slicing for M3.
//!
//! Full `lm_head` + `lm_head_s` spans `248,320` rows (~655.6 MB in FP8 E4M3 + UE8M0/32,
//! ~77% of a serial MTP draft step's weight traffic). TensorFold's Flash-Next recipe
//! slices the draft head down to the hot-token subset (`79,591` sorted global IDs,
//! ~210.1 MB = 67.95% head reduction) while keeping `embed_tokens` and target verify/
//! correction full-vocabulary (`248,320`).
//!
//! # Layout invariants
//! - `local_to_global` is strictly ascending and unique (`id < full_vocab`), so
//!   ascending tie-breaks on equal logits (`local_a < local_b`) preserve the exact
//!   global tie-break order (`global_a < global_b`).
//! - `global_to_local` provides an `O(1)` dense inverse map (`UNMAPPED_LOCAL_TOKEN =
//!   u32::MAX` for omitted tokens), preventing `last_token` repetition penalties from
//!   ever aliasing an unrelated local token.
//! - Physical buffers may be tile-aligned to [`HEAD_CTA_TILE`] (`8` warps/CTA in
//!   `head_sample_fp8`), with tail rows zeroed; [`DraftVocab::to_global`] rejects any
//!   padded index `>= len()` so padding can never be decoded as a token ID.

use std::fmt;
use std::path::Path;

/// Full Qwen3.8-Flash-Next vocabulary size (`aks_core::FLASH_NEXT.vocab`).
pub const FULL_VOCAB_SIZE: u32 = 248_320;

/// Rows per virtual CTA in the fused draft-head leg: word `90+7` = 5767 is
/// `head_vocab.div_ceil(8)` (`rustgpu/src/kernels/fused_st_dq_lm_head.rs:68`),
/// `nb` = 31040 full / 13288 sliced (`fused_st_dq_lm_head.rs:32`). `8` is the
/// only tile the fused program serves; the `s_head_sample_tel` symbol named
/// here before is legacy and is not in the installed PTX
/// (`crates/engine/src/native_engine.rs:4040`, `_LEGACY_PTX_SYMBOLS`).
pub const HEAD_CTA_TILE: u32 = 8;

/// UE8M0 scale block size along hidden dimension in `lm_head_s` (`HIDDEN / 32`).
pub const FP8_SCALE_GROUP: usize = 32;

/// Mandatory EOS tokens from `native_engine::plain_is_eos`.
pub const MANDATORY_EOS_TOKENS: [u32; 2] = [248_044, 248_046];

/// Sentinel returned by [`DraftVocab::to_local_or_sentinel`] when a global token is
/// outside the draft subset (guarantees `v != last_token` in `head_sample_fp8`).
pub const UNMAPPED_LOCAL_TOKEN: u32 = u32::MAX;

const _: () = assert!(FULL_VOCAB_SIZE == 248_320 && HEAD_CTA_TILE == 8 && FP8_SCALE_GROUP == 32);

/// Errors returned while constructing, slicing, or mapping a [`DraftVocab`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DraftVocabError {
    EmptyVocab,
    InvalidFullVocab(u32),
    TokenOutOfRange { token: u32, full_vocab: u32 },
    NotStrictlyAscending { index: usize, prev: u32, cur: u32 },
    MissingMandatoryToken { token: u32 },
    InvalidBinaryLength { bytes: usize },
    InvalidTileSize(u32),
    InvalidHeadGeometry { hidden: usize, scale_group: usize },
    WeightBufferTooSmall { got: usize, need: usize },
    ScaleBufferTooSmall { got: usize, need: usize },
    UnmappedLocalToken { local_id: u32, logical_vocab: usize },
    IoError(String),
}

impl fmt::Display for DraftVocabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyVocab => write!(f, "draft vocabulary cannot be empty"),
            Self::InvalidFullVocab(v) => write!(f, "invalid full_vocab={v}"),
            Self::TokenOutOfRange { token, full_vocab } => {
                write!(f, "token id {token} >= full_vocab {full_vocab}")
            }
            Self::NotStrictlyAscending { index, prev, cur } => {
                write!(f, "draft vocab not strictly ascending at [{index}]: {prev} >= {cur}")
            }
            Self::MissingMandatoryToken { token } => {
                write!(f, "mandatory token {token} absent from draft vocabulary")
            }
            Self::InvalidBinaryLength { bytes } => {
                write!(f, "binary draft vocab length {bytes} is not a positive multiple of 4")
            }
            Self::InvalidTileSize(t) => write!(f, "invalid CTA tile size {t}"),
            Self::InvalidHeadGeometry { hidden, scale_group } => {
                write!(f, "invalid head geometry hidden={hidden}, scale_group={scale_group}")
            }
            Self::WeightBufferTooSmall { got, need } => {
                write!(f, "lm_head weight buffer too small: got {got} B, need {need} B")
            }
            Self::ScaleBufferTooSmall { got, need } => {
                write!(f, "lm_head_s scale buffer too small: got {got} B, need {need} B")
            }
            Self::UnmappedLocalToken { local_id, logical_vocab } => {
                write!(f, "local token {local_id} >= logical_vocab {logical_vocab} (padding or corrupt)")
            }
            Self::IoError(msg) => write!(f, "draft vocab I/O error: {msg}"),
        }
    }
}

impl std::error::Error for DraftVocabError {}

/// Bijective local<->global mapping over a subset of the full vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftVocab {
    full_vocab: u32,
    local_to_global: Vec<u32>,
    global_to_local: Vec<u32>,
    mandatory_ids: Vec<u32>,
}

impl DraftVocab {
    /// Construct from already strictly-ascending unique token IDs (`< full_vocab`),
    /// verifying that all `mandatory_ids` are present.
    pub fn from_sorted_ids(
        ids: Vec<u32>,
        full_vocab: u32,
        mandatory_ids: &[u32],
    ) -> Result<Self, DraftVocabError> {
        if full_vocab == 0 {
            return Err(DraftVocabError::InvalidFullVocab(full_vocab));
        }
        if ids.is_empty() {
            return Err(DraftVocabError::EmptyVocab);
        }
        let mut global_to_local = vec![UNMAPPED_LOCAL_TOKEN; full_vocab as usize];
        for (local, &global) in ids.iter().enumerate() {
            if global >= full_vocab {
                return Err(DraftVocabError::TokenOutOfRange {
                    token: global,
                    full_vocab,
                });
            }
            if local > 0 && ids[local - 1] >= global {
                return Err(DraftVocabError::NotStrictlyAscending {
                    index: local,
                    prev: ids[local - 1],
                    cur: global,
                });
            }
            global_to_local[global as usize] = local as u32;
        }
        for &m in mandatory_ids {
            if m >= full_vocab {
                return Err(DraftVocabError::TokenOutOfRange {
                    token: m,
                    full_vocab,
                });
            }
            if global_to_local[m as usize] == UNMAPPED_LOCAL_TOKEN {
                return Err(DraftVocabError::MissingMandatoryToken { token: m });
            }
        }
        Ok(Self {
            full_vocab,
            local_to_global: ids,
            global_to_local,
            mandatory_ids: mandatory_ids.to_vec(),
        })
    }

    /// Construct from arbitrary-order IDs (such as `draft_vocab.bin`), sorting and
    /// deduplicating into canonical ascending order and ensuring `mandatory_ids` are
    /// present.
    pub fn from_unsorted_ids(
        ids: &[u32],
        full_vocab: u32,
        mandatory_ids: &[u32],
    ) -> Result<Self, DraftVocabError> {
        if full_vocab == 0 {
            return Err(DraftVocabError::InvalidFullVocab(full_vocab));
        }
        if ids.is_empty() {
            return Err(DraftVocabError::EmptyVocab);
        }
        let mut sorted = Vec::with_capacity(ids.len());
        for &tok in ids {
            if tok >= full_vocab {
                return Err(DraftVocabError::TokenOutOfRange {
                    token: tok,
                    full_vocab,
                });
            }
            sorted.push(tok);
        }
        sorted.sort_unstable();
        sorted.dedup();
        Self::from_sorted_ids(sorted, full_vocab, mandatory_ids)
    }

    /// Parse a little-endian `u32` binary file (compatible with `draft_vocab.bin`).
    pub fn from_le_bytes(
        bytes: &[u8],
        full_vocab: u32,
        mandatory_ids: &[u32],
    ) -> Result<Self, DraftVocabError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            return Err(DraftVocabError::InvalidBinaryLength { bytes: bytes.len() });
        }
        let mut ids = Vec::with_capacity(bytes.len() / 4);
        for &chunk in bytes.as_chunks::<4>().0 {
            ids.push(u32::from_le_bytes(chunk));
        }
        Self::from_unsorted_ids(&ids, full_vocab, mandatory_ids)
    }

    /// Load a binary little-endian `u32` draft vocabulary (`draft_vocab.bin`).
    pub fn load_from_path(
        path: &Path,
        full_vocab: u32,
        mandatory_ids: &[u32],
    ) -> Result<Self, DraftVocabError> {
        let bytes = std::fs::read(path)
            .map_err(|e| DraftVocabError::IoError(format!("{}: {e}", path.display())))?;
        Self::from_le_bytes(&bytes, full_vocab, mandatory_ids)
    }

    /// Logical number of rows in the sliced draft head.
    pub fn len(&self) -> usize {
        self.local_to_global.len()
    }

    pub fn is_empty(&self) -> bool {
        self.local_to_global.is_empty()
    }

    pub fn full_vocab(&self) -> u32 {
        self.full_vocab
    }

    /// Ordered slice mapping `local_id -> global_id` (uploadable directly to device).
    pub fn local_to_global(&self) -> &[u32] {
        &self.local_to_global
    }

    pub fn mandatory_ids(&self) -> &[u32] {
        &self.mandatory_ids
    }

    /// Map a local draft-head row index back to its global token ID.
    /// Returns `None` for any padded/out-of-bounds index `>= self.len()`.
    #[inline]
    pub fn to_global(&self, local_id: u32) -> Option<u32> {
        self.local_to_global.get(local_id as usize).copied()
    }

    /// Checked variant of [`Self::to_global`] returning an error on padded/corrupt IDs.
    pub fn try_to_global(&self, local_id: u32) -> Result<u32, DraftVocabError> {
        self.to_global(local_id)
            .ok_or(DraftVocabError::UnmappedLocalToken {
                local_id,
                logical_vocab: self.len(),
            })
    }

    /// Map a global token ID to its local draft-head index, or `None` if absent.
    #[inline]
    pub fn to_local(&self, global_id: u32) -> Option<u32> {
        let local = *self.global_to_local.get(global_id as usize)?;
        if local == UNMAPPED_LOCAL_TOKEN {
            None
        } else {
            Some(local)
        }
    }

    /// Map a global token ID to its local index or [`UNMAPPED_LOCAL_TOKEN`] (`u32::MAX`)
    /// so `last_token` penalty comparisons in `head_sample_fp8` stay no-ops for
    /// out-of-vocab tokens.
    #[inline]
    pub fn to_local_or_sentinel(&self, global_id: u32) -> u32 {
        self.to_local(global_id).unwrap_or(UNMAPPED_LOCAL_TOKEN)
    }

    #[inline]
    pub fn contains(&self, global_id: u32) -> bool {
        self.to_local(global_id).is_some()
    }

    /// Align `len()` up to a CTA row tile (`HEAD_CTA_TILE = 8`) for safe device buffers.
    pub fn physical_count(&self, tile: u32) -> Result<usize, DraftVocabError> {
        if tile == 0 {
            return Err(DraftVocabError::InvalidTileSize(tile));
        }
        let t = tile as usize;
        Ok(self.len().div_ceil(t) * t)
    }

    /// Compute full vs sliced FP8 head footprint (`lm_head` + `lm_head_s`) and DRAM savings.
    pub fn fp8_geometry(
        &self,
        hidden: usize,
        scale_group: usize,
        cta_tile: u32,
    ) -> Result<HeadSliceGeometry, DraftVocabError> {
        if hidden == 0 || scale_group == 0 || !hidden.is_multiple_of(scale_group) {
            return Err(DraftVocabError::InvalidHeadGeometry {
                hidden,
                scale_group,
            });
        }
        let physical_rows = self.physical_count(cta_tile)?;
        let weight_row_bytes = hidden;
        let scale_row_bytes = hidden / scale_group;
        let full_bytes =
            (self.full_vocab as usize) * (weight_row_bytes + scale_row_bytes);
        let logical_bytes = self.len() * (weight_row_bytes + scale_row_bytes);
        let physical_bytes = physical_rows * (weight_row_bytes + scale_row_bytes);
        Ok(HeadSliceGeometry {
            full_vocab: self.full_vocab as usize,
            logical_vocab: self.len(),
            physical_rows,
            hidden,
            scale_group,
            weight_row_bytes,
            scale_row_bytes,
            full_bytes,
            logical_bytes,
            physical_bytes,
        })
    }

    /// Slice host-resident FP8 `lm_head` (`[full_vocab, hidden]`) and `lm_head_s`
    /// (`[full_vocab, hidden / scale_group]`) into contiguous draft-head buffers
    /// matching `aksie_loader.rs` + `head_sample_fp8` layout.
    pub fn slice_fp8_head(
        &self,
        full_weights: &[u8],
        full_scales: &[u8],
        hidden: usize,
        scale_group: usize,
        cta_tile: u32,
    ) -> Result<SlicedFp8Head, DraftVocabError> {
        let geom = self.fp8_geometry(hidden, scale_group, cta_tile)?;
        let need_w = geom.full_vocab * geom.weight_row_bytes;
        if full_weights.len() < need_w {
            return Err(DraftVocabError::WeightBufferTooSmall {
                got: full_weights.len(),
                need: need_w,
            });
        }
        let need_s = geom.full_vocab * geom.scale_row_bytes;
        if full_scales.len() < need_s {
            return Err(DraftVocabError::ScaleBufferTooSmall {
                got: full_scales.len(),
                need: need_s,
            });
        }

        let mut weights = vec![0u8; geom.physical_rows * geom.weight_row_bytes];
        let mut scales = vec![0u8; geom.physical_rows * geom.scale_row_bytes];

        for (local, &global) in self.local_to_global.iter().enumerate() {
            let g = global as usize;
            let src_w = &full_weights[g * geom.weight_row_bytes..(g + 1) * geom.weight_row_bytes];
            let dst_w = &mut weights[local * geom.weight_row_bytes..(local + 1) * geom.weight_row_bytes];
            dst_w.copy_from_slice(src_w);

            let src_s = &full_scales[g * geom.scale_row_bytes..(g + 1) * geom.scale_row_bytes];
            let dst_s = &mut scales[local * geom.scale_row_bytes..(local + 1) * geom.scale_row_bytes];
            dst_s.copy_from_slice(src_s);
        }

        Ok(SlicedFp8Head {
            geometry: geom,
            weights,
            scales,
            local_to_global: self.local_to_global.clone(),
        })
    }
}

/// Geometry and DRAM savings metrics for a sliced FP8 head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadSliceGeometry {
    pub full_vocab: usize,
    pub logical_vocab: usize,
    pub physical_rows: usize,
    pub hidden: usize,
    pub scale_group: usize,
    pub weight_row_bytes: usize,
    pub scale_row_bytes: usize,
    pub full_bytes: usize,
    pub logical_bytes: usize,
    pub physical_bytes: usize,
}

impl HeadSliceGeometry {
    /// Fraction of full `lm_head` + `lm_head_s` DRAM saved (`1.0 - physical / full`).
    pub fn dram_reduction_fraction(&self) -> f64 {
        if self.full_bytes == 0 {
            0.0
        } else {
            1.0 - (self.physical_bytes as f64 / self.full_bytes as f64)
        }
    }
}

/// Host-extracted MXFP8 `lm_head` + `lm_head_s` buffers ready to upload for DFlash2 drafting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicedFp8Head {
    pub geometry: HeadSliceGeometry,
    pub weights: Vec<u8>,
    pub scales: Vec<u8>,
    pub local_to_global: Vec<u32>,
}
