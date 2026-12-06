//! PLE table addressing (C4): row index -> bytes, per-format row widths, and the per-token
//! traffic the scheduler must price.
//!
//! Row indices come from [`crate::ple::ngram_rows`]; this layer turns them into byte ranges in
//! the table tensor and prices the read. The table lives in shard 2 and is 320,001,446 rows
//! (the file's own `head_offsets[15] + head_vocab_sizes[15]`, asserted in `ple`'s tests).
//!
//! Ported from Strata's `ngram.hpp` / `ple.hpp` (MIT), modified: the format list is a Rust
//! enum and the sizes are checked against the geometry rather than as constants.

use crate::ple::{
    PLE_HEAD_DIM, PLE_N_HEADS, PLE_SHARD_COUNT, PLE_SHARD_ROWS, PLE_SHARD_ROWS_RECIP, PleConsts,
    divmod_u64_recip, ngram_rows,
};
use anyhow::Result;

/// Exact `(shard, local_row)` decomposition for global PLE `row` using 64-bit `umulhi`
/// reciprocal division (`0`-ULP exact vs `(row / 2_500_012, row % 2_500_012)`).
#[inline(always)]
pub const fn shard_and_local_row(row: u64) -> (usize, usize) {
    let (shard, local) = divmod_u64_recip(row, PLE_SHARD_ROWS, PLE_SHARD_ROWS_RECIP);
    (shard as usize, local as usize)
}

const _: () = {
    let (s0, l0) = shard_and_local_row(0);
    assert!(s0 == 0 && l0 == 0);
    let (s1, l1) = shard_and_local_row(PLE_SHARD_ROWS - 1);
    assert!(s1 == 0 && l1 == (PLE_SHARD_ROWS as usize) - 1);
    let (s2, l2) = shard_and_local_row(PLE_SHARD_ROWS);
    assert!(s2 == 1 && l2 == 0);
    let (slast, llast) = shard_and_local_row(320_001_445);
    assert!(slast == PLE_SHARD_COUNT - 1 && llast == 2_499_921 && llast < PLE_SHARD_ROWS as usize);
};

/// Row widths for the table formats that exist in the wild (Strata lists them one row each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleFormat {
    /// 4-bit, 5 blocks of 32 at 18 B.
    Iq4Nl,
    /// NVFP4: 80 B of E2M1 codes + 10 E4M3 block scales. AKS's native width.
    Nvfp4,
    /// F8_E4M3, one byte per value.
    Fp8E4m3,
    /// BF16, two bytes per value.
    Bf16,
}

impl PleFormat {
    pub fn row_bytes(self) -> usize {
        match self {
            PleFormat::Iq4Nl | PleFormat::Nvfp4 => (PLE_HEAD_DIM / 2) + (PLE_HEAD_DIM / 16),
            PleFormat::Fp8E4m3 => PLE_HEAD_DIM,
            PleFormat::Bf16 => PLE_HEAD_DIM * 2,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            PleFormat::Iq4Nl => "IQ4_NL",
            PleFormat::Nvfp4 => "NVFP4",
            PleFormat::Fp8E4m3 => "F8_E4M3",
            PleFormat::Bf16 => "BF16",
        }
    }
}

/// A table of `rows` at a fixed row width.
#[derive(Debug, Clone, Copy)]
pub struct PleTable {
    pub rows: u64,
    pub format: PleFormat,
}

impl PleTable {
    pub fn new(rows: u64, format: PleFormat) -> Self {
        PleTable { rows, format }
    }
    pub fn row_bytes(self) -> usize {
        self.format.row_bytes()
    }
    /// `(start, end)` — a byte range, so the caller derives `len = end - start` and checks it
    /// against `row_bytes` (the recorded range/length discipline).
    pub fn byte_range(self, row: u32) -> Result<(u64, u64)> {
        anyhow::ensure!(
            (row as u64) < self.rows,
            "row {row} is outside the table ({} rows)",
            self.rows
        );
        let start = row as u64 * self.row_bytes() as u64;
        let end = start + self.row_bytes() as u64;
        debug_assert_eq!((end - start) as usize, self.row_bytes());
        Ok((start, end))
    }
    pub fn bytes(self) -> u64 {
        self.rows * self.row_bytes() as u64
    }
    /// Bytes read per token: every head's row, once, on the PLE layer.
    pub fn bytes_per_token(self) -> usize {
        PLE_N_HEADS * self.row_bytes()
    }
    /// The 16 rows for one token, with their byte ranges, all in-bounds by construction.
    pub fn lookup(self, token: i32, prev: &[i32], c: &PleConsts) -> Result<Vec<(u32, u64, u64)>> {
        let mut rows = [0u32; PLE_N_HEADS];
        ngram_rows(std::slice::from_ref(&token), prev, c, &mut rows);
        rows.iter().map(|&r| self.byte_range(r).map(|(s, e)| (r, s, e))).collect()
    }
}
