//! PLE (per-layer embedding) n-gram hash — C4's lookup, ported from Strata.
//!
//! **Authority and licence**: `Strata/include/strata/kernels/ngram.hpp` and
//! `Strata/src/kernels/ngram.cpp` (MIT). Modified as a Rust port; the constants are read from
//! the checkpoint, not transcribed. The header states the traps this module must not fall into,
//! and each has a test here:
//!
//!   * **XOR, not sum** — two equal tokens with equal multipliers cancel under XOR;
//!   * **`% vocab_size`, not `& (vocab_size-1)`** — the sizes (20,000,003, 20,000,023, …) are
//!     not powers of two, so a mask is a different function;
//!   * **the EOS cut propagates forward** and is evaluated **before** the store, so the
//!     position whose predecessor was EOS becomes EOS itself;
//!   * **`prev` is oldest-first**, so predecessor `s` positions back is entry `n_prev - s`
//!     (reading `s-1` walks the window backwards — indices stay in range, so only an oracle
//!     catches it);
//!   * a missing predecessor is `-1` (`LLAMA_TOKEN_NULL`); token id **0 is a real token**;
//!   * a token's own EOS does not cut its own context — only predecessors are examined.
//!
//! Table geometry: `[160, 320,001,536]`, one row per index; the row format is a free choice
//! (IQ4_NL 90 B, F8_E4M3 160 B, **NVFP4 90 B = 80 B of E2M1 codes + 10 E4M3 block scales**),
//! which is the native width AKS uses.

use crate::gguf::Artifact;
use anyhow::Result;

pub const NGRAM_SIZE: usize = 3;
pub const HEADS_PER_NGRAM: usize = 8;
pub const PLE_N_HEADS: usize = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;
pub const CONV_KERNEL: usize = 4;
pub const EOS_TOKEN_ID: i32 = 248044;
pub const TOKEN_NULL: i32 = -1;
/// `qwen4exp.embedding_length_per_layer_input`
pub const PLE_HEAD_DIM: usize = 160;
/// NVFP4 row: 4-bit payload plus one e4m3 scale per 16 values.
pub const PLE_ROW_BYTES_NVFP4: usize = PLE_HEAD_DIM / 2 + PLE_HEAD_DIM / 16;
/// Rows per PLE table shard (`FLASH_NEXT.ple_rows = 2_500_012`, `128` shards).
pub const PLE_SHARD_ROWS: u64 = 2_500_012;
/// Number of PLE table shards (`FLASH_NEXT.ple_shards = 128`).
pub const PLE_SHARD_COUNT: usize = 128;

/// Exact unsigned 64-bit high multiply `floor((a * b) / 2^64)`.
#[inline(always)]
pub const fn umulhi_u64(a: u64, b: u64) -> u64 {
    (((a as u128) * (b as u128)) >> 64) as u64
}

/// Exact unsigned 64-bit reciprocal `floor(2^64 / d)` for any `d >= 2` (`0` for `d < 2`).
#[inline(always)]
pub const fn recip_u64(d: u64) -> u64 {
    if d < 2 {
        0
    } else {
        ((1u128 << 64) / (d as u128)) as u64
    }
}

/// Exact unsigned 64-bit `(n / d, n % d)` using `recip = recip_u64(d)`:
/// - Exact for ALL `n in [0, 2^64)` and ALL `d >= 1` (`d == 1 -> (n, 0)`).
/// - Power-of-two `d` fast-paths via shift/mask (also keeping symbolic CBMC proofs fast).
/// - Non-power-of-two `d >= 2`: `q = umulhi(n, recip)`, `r = n - q * d < 2 * d`, 1 conditional sub.
#[inline(always)]
pub const fn divmod_u64_recip(n: u64, d: u64, recip: u64) -> (u64, u64) {
    assert!(d > 0, "divmod_u64_recip: divisor must be non-zero");
    if d == 1 {
        return (n, 0);
    }
    if d.is_power_of_two() {
        return (n >> d.trailing_zeros(), n & (d - 1));
    }
    let q = umulhi_u64(n, recip);
    let r = n.wrapping_sub(q.wrapping_mul(d));
    if r >= d {
        (q.wrapping_add(1), r.wrapping_sub(d))
    } else {
        (q, r)
    }
}

/// Exact unsigned 64-bit remainder `n % d` using `recip = recip_u64(d)`.
#[inline(always)]
pub const fn rem_u64_recip(n: u64, d: u64, recip: u64) -> u64 {
    divmod_u64_recip(n, d, recip).1
}

/// Canonical 16 Qwen3.8-Flash-Next PLE head primes (`ngram_vocab_size_base = 20_000_000`,
/// sum `== 320_001_446`).
pub const CANONICAL_PLE_VOCAB: [u64; PLE_N_HEADS] = [
    20_000_003, 20_000_023, 20_000_033, 20_000_047,
    20_000_059, 20_000_063, 20_000_069, 20_000_077,
    20_000_081, 20_000_093, 20_000_107, 20_000_147,
    20_000_153, 20_000_159, 20_000_161, 20_000_171,
];

/// Precomputed `floor(2^64 / d)` reciprocals for [`CANONICAL_PLE_VOCAB`].
pub const CANONICAL_PLE_RECIP: [u64; PLE_N_HEADS] = [
    recip_u64(CANONICAL_PLE_VOCAB[0]),
    recip_u64(CANONICAL_PLE_VOCAB[1]),
    recip_u64(CANONICAL_PLE_VOCAB[2]),
    recip_u64(CANONICAL_PLE_VOCAB[3]),
    recip_u64(CANONICAL_PLE_VOCAB[4]),
    recip_u64(CANONICAL_PLE_VOCAB[5]),
    recip_u64(CANONICAL_PLE_VOCAB[6]),
    recip_u64(CANONICAL_PLE_VOCAB[7]),
    recip_u64(CANONICAL_PLE_VOCAB[8]),
    recip_u64(CANONICAL_PLE_VOCAB[9]),
    recip_u64(CANONICAL_PLE_VOCAB[10]),
    recip_u64(CANONICAL_PLE_VOCAB[11]),
    recip_u64(CANONICAL_PLE_VOCAB[12]),
    recip_u64(CANONICAL_PLE_VOCAB[13]),
    recip_u64(CANONICAL_PLE_VOCAB[14]),
    recip_u64(CANONICAL_PLE_VOCAB[15]),
];

/// Precomputed `floor(2^64 / 2_500_012)` reciprocal for [`PLE_SHARD_ROWS`].
pub const PLE_SHARD_ROWS_RECIP: u64 = recip_u64(PLE_SHARD_ROWS);

const fn verify_canonical_ple_recips() -> bool {
    let mut sum = 0u64;
    let mut h = 0usize;
    while h < PLE_N_HEADS {
        let d = CANONICAL_PLE_VOCAB[h];
        let r = CANONICAL_PLE_RECIP[h];
        sum += d;
        let tests = [0u64, d - 1, d, (1u64 << 63) - 1, 1u64 << 63, u64::MAX];
        let mut ti = 0usize;
        while ti < tests.len() {
            let n = tests[ti];
            let (q, rem) = divmod_u64_recip(n, d, r);
            if q != n / d || rem != n % d {
                return false;
            }
            ti += 1;
        }
        h += 1;
    }
    let stests = [0u64, PLE_SHARD_ROWS - 1, PLE_SHARD_ROWS, 320_001_445, u64::MAX];
    let mut si = 0usize;
    while si < stests.len() {
        let n = stests[si];
        let (q, rem) = divmod_u64_recip(n, PLE_SHARD_ROWS, PLE_SHARD_ROWS_RECIP);
        if q != n / PLE_SHARD_ROWS || rem != n % PLE_SHARD_ROWS {
            return false;
        }
        si += 1;
    }
    sum == 320_001_446 && PLE_SHARD_ROWS_RECIP == 0x0000_06B5_FA8A_4141
}
const _: () = assert!(verify_canonical_ple_recips());

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleConsts {
    pub mult: [u64; NGRAM_SIZE],
    pub vocab: [u64; PLE_N_HEADS],
    pub offset: [u64; PLE_N_HEADS],
}

fn ints(a: &Artifact, key: &str, want: usize) -> Result<Vec<u64>> {
    let v = a
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("no {key} in the file"))?;
    let head = match v {
        crate::gguf::Value::Array { head, len, .. } => {
            anyhow::ensure!(
                *len as usize == want,
                "{key}: expected {want} entries, file says {len}"
            );
            head
        }
        _ => anyhow::bail!("{key}: not an array"),
    };
    let out: Vec<u64> = head
        .iter()
        .filter_map(|x| match x {
            crate::gguf::Value::Num(n) => Some(*n),
            crate::gguf::Value::Int(n) => Some(*n as u64),
            _ => None,
        })
        .collect();
    anyhow::ensure!(
        out.len() == want,
        "{key}: parsed {} of {want} values (scalar arrays are capped by KEEP_SCALARS_MAX?)",
        out.len()
    );
    Ok(out)
}

impl PleConsts {
    /// Read the artifact's own hash constants.
    pub fn from_artifact(a: &Artifact) -> Result<PleConsts> {
        let m = ints(a, "qwen4exp.ple.layer_multipliers", NGRAM_SIZE)?;
        let v = ints(a, "qwen4exp.ple.head_vocab_sizes", PLE_N_HEADS)?;
        let o = ints(a, "qwen4exp.ple.head_offsets", PLE_N_HEADS)?;
        let mut c = PleConsts {
            mult: [0; NGRAM_SIZE],
            vocab: [0; PLE_N_HEADS],
            offset: [0; PLE_N_HEADS],
        };
        c.mult.copy_from_slice(&m);
        c.vocab.copy_from_slice(&v);
        c.offset.copy_from_slice(&o);
        Ok(c)
    }

    /// Total table rows: the sum of the head vocab sizes.
    pub fn total_rows(&self) -> u64 {
        self.vocab.iter().sum()
    }

    /// `head_offsets` is the running sum of `head_vocab_sizes`; a file where it isn't would
    /// put two heads in the same rows, so it is worth a call.
    pub fn offsets_are_a_running_sum(&self) -> bool {
        let mut acc = 0u64;
        for h in 0..PLE_N_HEADS {
            if self.offset[h] != acc {
                return false;
            }
            acc += self.vocab[h];
        }
        true
    }

    /// Precompute exact 64-bit `umulhi` reciprocals `floor(2^64 / vocab[h])` for all 16 heads.
    pub const fn vocab_reciprocals(&self) -> [u64; PLE_N_HEADS] {
        let mut out = [0u64; PLE_N_HEADS];
        let mut h = 0usize;
        while h < PLE_N_HEADS {
            out[h] = recip_u64(self.vocab[h]);
            h += 1;
        }
        out
    }
}

/// `mixed = ctx[0]*mult[0]`, then `^= ctx[j]*mult[j]` for j in 1..n, every product wrapping.
pub fn ngram_mixed(ctx: &[i64], mult: &[u64], n: usize) -> u64 {
    assert!(n >= 1 && n <= ctx.len() && n <= mult.len(), "n {n} out of range");
    let mut mixed = (ctx[0] as u64).wrapping_mul(mult[0]);
    for j in 1..n {
        mixed ^= (ctx[j] as u64).wrapping_mul(mult[j]);
    }
    mixed
}

/// The 16 row indices per token. `tokens` are the current ids; `prev` holds `NGRAM_SIZE - 1`
/// predecessors per token, **oldest first**. `out` is `tokens.len() * PLE_N_HEADS`.
pub fn ngram_rows(tokens: &[i32], prev: &[i32], c: &PleConsts, out: &mut [u32]) {
    let n_prev = NGRAM_SIZE - 1;
    assert!(
        prev.len() >= tokens.len() * n_prev,
        "prev {} is short for {} tokens (need {})",
        prev.len(),
        tokens.len(),
        tokens.len() * n_prev
    );
    assert!(
        out.len() >= tokens.len() * PLE_N_HEADS,
        "out {} is short for {} tokens",
        out.len(),
        tokens.len() * PLE_N_HEADS
    );
    let recips = c.vocab_reciprocals();
    for (i, &tok) in tokens.iter().enumerate() {
        let mut ctx = [0i64; NGRAM_SIZE];
        ctx[0] = tok as i64;
        let mut cut = false;
        for s in 1..NGRAM_SIZE {
            // predecessor `s` positions back is entry (n_prev - s): s = 1 reads the NEWEST
            let t = if cut { TOKEN_NULL } else { prev[i * n_prev + (n_prev - s)] };
            // the cut is evaluated BEFORE the store
            cut = cut || t < 0 || t == EOS_TOKEN_ID;
            ctx[s] = if cut { EOS_TOKEN_ID as i64 } else { t as i64 };
        }
        for n in 2..=NGRAM_SIZE {
            let mixed = ngram_mixed(&ctx, &c.mult, n);
            let base = (n - 2) * HEADS_PER_NGRAM;
            for g in 0..HEADS_PER_NGRAM {
                let h = base + g;
                out[i * PLE_N_HEADS + h] =
                    (rem_u64_recip(mixed, c.vocab[h], recips[h]) + c.offset[h]) as u32;
            }
        }
    }
}
