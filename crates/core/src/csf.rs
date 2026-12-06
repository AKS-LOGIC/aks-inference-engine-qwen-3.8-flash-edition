//! CSF (compressed scale factor) NVFP4 block-scale codec.
//!
//! Layout authority: vLLM's published `csf_scales.py` layout (Apache-2.0,
//! vllm-project/vllm#60646), verified against the real shard headers of
//! `$HOME/model-weights/AKS-inference-engine/DevelopingDad-NVFP4-Abliterated`:
//! a scale plane `[rows, cols]` ships as
//!
//! * `<name>.nvfp4_csf_fixed` — U8 `[rows / 16, 16 * (1 + cols / 2)]`: per
//!   16-row slab, 16 row-base bytes, then each row's 4-bit scale-code deltas,
//!   two per byte, low nibble first. `scale = base + code`.
//! * `<name>.nvfp4_csf_exceptions` — U32 words: low 24 bits are the flat
//!   `row * cols + col` position, high 8 bits replace the byte there.

use anyhow::{Result, bail, ensure};

/// Rows per CSF slab; every slab stores 16 base bytes ahead of its codes.
pub const CSF_SLAB_ROWS: usize = 16;
/// Largest legal row base: a base above 240 cannot reach 255 with a 0..=15 code.
pub const CSF_MAX_BASE: u8 = 240;

/// Shape `[rows, cols]` of the E4M3 scale matrix a CSF fixed stream encodes.
pub fn csf_scale_shape(fixed_rows: usize, fixed_cols: usize) -> Result<(usize, usize)> {
    ensure!(
        fixed_cols.is_multiple_of(CSF_SLAB_ROWS) && fixed_cols >= CSF_SLAB_ROWS,
        "CSF fixed stream width {fixed_cols} is not 16 * (1 + cols / 2)"
    );
    let cols = (fixed_cols / CSF_SLAB_ROWS - 1) * 2;
    ensure!(cols > 0, "CSF fixed stream encodes zero columns");
    Ok((fixed_rows * CSF_SLAB_ROWS, cols))
}

/// Rebuild a `[rows, cols]` E4M3 block-scale matrix (raw bytes) from its CSF
/// fixed stream `[fixed_rows, fixed_cols]` and little-endian U32 exceptions.
pub fn decode_csf_scales(
    fixed: &[u8],
    fixed_rows: usize,
    fixed_cols: usize,
    exceptions: &[u8],
) -> Result<Vec<u8>> {
    let (rows, cols) = csf_scale_shape(fixed_rows, fixed_cols)?;
    ensure!(
        fixed.len() == fixed_rows * fixed_cols,
        "CSF fixed stream is {} bytes, shape [{fixed_rows}, {fixed_cols}] needs {}",
        fixed.len(),
        fixed_rows * fixed_cols
    );
    ensure!(
        exceptions.len().is_multiple_of(4),
        "CSF exception stream is {} bytes, not whole U32 words",
        exceptions.len()
    );
    let half = cols / 2;
    let mut out = vec![0u8; rows * cols];
    for (slab, src) in fixed.chunks_exact(fixed_cols).enumerate() {
        let (bases, codes) = src.split_at(CSF_SLAB_ROWS);
        for (i, &base) in bases.iter().enumerate() {
            if base > CSF_MAX_BASE {
                bail!("CSF row base {base} exceeds {CSF_MAX_BASE}");
            }
            let row = slab * CSF_SLAB_ROWS + i;
            let packed = &codes[i * half..(i + 1) * half];
            let dst = &mut out[row * cols..(row + 1) * cols];
            for (pair, &byte) in dst.as_chunks_mut::<2>().0.iter_mut().zip(packed) {
                pair[0] = base + (byte & 0x0F);
                pair[1] = base + (byte >> 4);
            }
        }
    }
    for word in exceptions.as_chunks::<4>().0 {
        let w = u32::from_le_bytes(*word);
        let pos = (w & 0x00FF_FFFF) as usize;
        ensure!(
            pos < out.len(),
            "CSF exception position {pos} is outside the {rows}x{cols} scale matrix"
        );
        out[pos] = (w >> 24) as u8;
    }
    Ok(out)
}

/// Inverse of [`decode_csf_scales`].
/// Row base = min of the row, capped at [`CSF_MAX_BASE`]; deltas 0..=15 ride in
/// the code stream, everything else becomes an exception word.
pub fn encode_csf(plain: &[u8], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        rows.is_multiple_of(CSF_SLAB_ROWS),
        "CSF encode wants rows multiple of {CSF_SLAB_ROWS}, got {rows}"
    );
    ensure!(cols.is_multiple_of(2), "CSF encode wants even cols, got {cols}");
    ensure!(
        plain.len() == rows * cols,
        "CSF encode: plane {} bytes, shape [{rows}, {cols}] needs {}",
        plain.len(),
        rows * cols
    );
    let half = cols / 2;
    let fixed_cols = CSF_SLAB_ROWS * (1 + half);
    let mut fixed = vec![0u8; (rows / CSF_SLAB_ROWS) * fixed_cols];
    let mut exceptions: Vec<u8> = Vec::new();
    for slab in 0..rows / CSF_SLAB_ROWS {
        let fslab = &mut fixed[slab * fixed_cols..(slab + 1) * fixed_cols];
        let (bases, codes) = fslab.split_at_mut(CSF_SLAB_ROWS);
        for i in 0..CSF_SLAB_ROWS {
            let row = slab * CSF_SLAB_ROWS + i;
            let src = &plain[row * cols..(row + 1) * cols];
            let base = src.iter().copied().min().unwrap().min(CSF_MAX_BASE);
            bases[i] = base;
            for (j, pair) in codes[i * half..(i + 1) * half].iter_mut().enumerate() {
                let lo = src[2 * j];
                let hi = src[2 * j + 1];
                let mut byte = 0u8;
                for (v, shift) in [(lo, 0u32), (hi, 4u32)] {
                    let d = v as i16 - base as i16;
                    if (0..=15).contains(&d) {
                        byte |= (d as u8) << shift;
                    } else {
                        let col = 2 * j + (shift as usize) / 4;
                        exceptions.extend_from_slice(
                            &(((v as u32) << 24) | ((row * cols + col) as u32)).to_le_bytes(),
                        );
                    }
                }
                *pair = byte;
            }
        }
    }
    Ok((fixed, exceptions))
}

/// Repack a row-major `[N, K/16]` E4M3 scale plane into the K1 consumer layout:
/// row-major `[N, K/64]` u32 words, each word = that row's four 16-group scales,
/// group 0 in the low byte (little-endian).
pub fn sf_plane_to_k1_words(plain: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    ensure!(k.is_multiple_of(64), "K1 words want K multiple of 64, got {k}");
    let groups = k / 16;
    ensure!(
        plain.len() == n * groups,
        "sf plane {} bytes, [{n}, {groups}] needs {}",
        plain.len(),
        n * groups
    );
    let words = n * k / 64;
    let mut out = vec![0u8; words * 4];
    for row in 0..n {
        for w in 0..groups / 4 {
            let src = &plain[row * groups + w * 4..row * groups + w * 4 + 4];
            out[(row * (groups / 4) + w) * 4..][..4].copy_from_slice(src);
        }
    }
    Ok(out)
}

/// Pre-tile an N x K E2M1 code plane (row-major `[N][K/2]`) into K1's B layout:
/// `[n_block][k_chunk][64 rows][32 B]` with `n_block = N/64`, `k_chunk = K/64`.
pub fn tile_codes_b(codes: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    ensure!(n.is_multiple_of(64), "tile B wants N multiple of 64, got {n}");
    ensure!(k.is_multiple_of(64), "tile B wants K multiple of 64, got {k}");
    let (nb, kc) = (n / 64, k / 64);
    ensure!(
        codes.len() == n * k / 2,
        "B codes {} B, want {}",
        codes.len(),
        n * k / 2
    );
    let mut out = vec![0u8; n * k / 2];
    for b in 0..nb {
        for ck in 0..kc {
            for row in 0..64usize {
                let src = (b * 64 + row) * (k / 2) + ck * 32;
                let dst = (b * kc + ck) * 2048 + row * 32;
                out[dst..dst + 32].copy_from_slice(&codes[src..src + 32]);
            }
        }
    }
    Ok(out)
}

/// K1's B-scale layout: row-major `[N][K/64]` u32 words (4 E4M3 group scales
/// each) -> `[n_block][k_chunk][64 rows][4 B]`.
pub fn tile_scales_b(plain: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    let words = sf_plane_to_k1_words(plain, n, k)?;
    let (nb, kc) = (n / 64, k / 64);
    ensure!(words.len() == nb * kc * 64 * 4, "words len");
    let mut out = vec![0u8; nb * kc * 64 * 4];
    for b in 0..nb {
        for ck in 0..kc {
            for row in 0..64usize {
                let src = (b * 64 + row) * kc + ck;
                out[(b * kc + ck) * 256 + row * 4..][..4].copy_from_slice(&words[src * 4..src * 4 + 4]);
            }
        }
    }
    Ok(out)
}

/// K1's A layout: `[M][K/2]` codes (M a multiple of 16) -> `[k_chunk][16 rows][32 B]`
/// per 16-row m-tile: tile t, chunk j, row r: `dst[(t*kc + j)*512 + r*32 ..]`.
pub fn tile_codes_a(codes: &[u8], m: usize, k: usize) -> Result<Vec<u8>> {
    ensure!(m.is_multiple_of(16), "tile A wants M multiple of 16");
    ensure!(k.is_multiple_of(64), "tile A wants K multiple of 64");
    let (mt, kc) = (m / 16, k / 64);
    ensure!(codes.len() == m * k / 2, "A codes {} B, want {}", codes.len(), m * k / 2);
    let mut out = vec![0u8; m * k / 2];
    for t in 0..mt {
        for r in 0..16usize {
            for ck in 0..kc {
                let src = (t * 16 + r) * (k / 2) + ck * 32;
                let dst = (t * kc + ck) * 512 + r * 32;
                out[dst..dst + 32].copy_from_slice(&codes[src..src + 32]);
            }
        }
    }
    Ok(out)
}

/// K1's A-scale layout: row-major `[M][K/64]` u32 words -> `[k_chunk][16 rows][4 B]`.
pub fn tile_scales_a(plain: &[u8], m: usize, k: usize) -> Result<Vec<u8>> {
    let words = sf_plane_to_k1_words(plain, m, k)?;
    let (mt, kc) = (m / 16, k / 64);
    let mut out = vec![0u8; m * k / 16];
    for t in 0..mt {
        for r in 0..16usize {
            for ck in 0..kc {
                let src = ((t * 16 + r) * kc + ck) * 4;
                let dst = (t * kc + ck) * 64 + r * 4;
                out[dst..dst + 4].copy_from_slice(&words[src..src + 4]);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale_layout;

    /// Pure-Rust Miri UB / bounds / strict-provenance harness covering CSF scale codec,
    /// K1 tile packers, and IEEE-754 E4M3/UE4M3/UE8M0/NVFP4 scale codecs.
    #[test]
    fn miri_csf_and_codecs_ub() {
        // 1. CSF round-trip across zeros, max, and ramp planes + refusal guards.
        for (rows, cols) in [(16usize, 2usize), (16, 8)] {
            let planes: [Vec<u8>; 3] = [
                vec![0u8; rows * cols],
                vec![255u8; rows * cols],
                (0..rows * cols).map(|i| ((i * 37) % 256) as u8).collect(),
            ];
            let (fr, fc) = (rows / CSF_SLAB_ROWS, CSF_SLAB_ROWS * (1 + cols / 2));
            assert_eq!(csf_scale_shape(fr, fc).unwrap(), (rows, cols));
            for plane in &planes {
                let (fixed, exc) = encode_csf(plane, rows, cols).expect("encode_csf");
                let back = decode_csf_scales(&fixed, fr, fc, &exc).expect("decode_csf");
                assert_eq!(&back, plane);
            }
        }
        let bad_exc = [0x20u8, 0x00, 0x00, 0x7f];
        assert!(decode_csf_scales(&[128u8; 32], 1, 32, &bad_exc).is_err());
        assert!(decode_csf_scales(&[241u8; 48], 1, 48, &[]).is_err());

        // 2. K1 word repack + A/B tile packers (smallest legal aligned dims).
        let plain_b: Vec<u8> = (0..64 * 4).map(|i| (i % 251) as u8).collect();
        let codes_b: Vec<u8> = (0..64 * 32).map(|i| (i % 253) as u8).collect();
        assert_eq!(sf_plane_to_k1_words(&plain_b, 64, 64).unwrap().len(), 64 * 4);
        assert_eq!(tile_codes_b(&codes_b, 64, 64).unwrap().len(), 64 * 32);
        assert_eq!(tile_scales_b(&plain_b, 64, 64).unwrap().len(), 64 * 4);
        let plain_a: Vec<u8> = (0..16 * 4).map(|i| i as u8).collect();
        let codes_a: Vec<u8> = (0..16 * 32).map(|i| (i % 256) as u8).collect();
        assert_eq!(tile_codes_a(&codes_a, 16, 64).unwrap().len(), 16 * 32);
        assert_eq!(tile_scales_a(&plain_a, 16, 64).unwrap().len(), 16 * 4);

        // 3. Bit-exact scale_layout codecs (E4M3, UE4M3, UE8M0, NVFP4 g16, SfAtom).
        assert_eq!(scale_layout::e4m3_to_f32(0x38), 1.0);
        assert!(scale_layout::e4m3_to_f32(0x7F).is_nan());
        assert_eq!(scale_layout::ue4m3_to_f32(scale_layout::f32_to_ue4m3(1.5)), 1.5);
        assert_eq!(scale_layout::ue8m0_to_f32(scale_layout::UE8M0_UNIT), 1.0);
        assert!(scale_layout::ue8m0_to_f32(scale_layout::UE8M0_NAN).is_nan());
        let src: [f32; 16] = core::array::from_fn(|i| (i as f32 - 7.5) * 0.5);
        let mut packed = [0u8; 8];
        let mut sc = 0u8;
        scale_layout::nvfp4_encode_group(&src, &mut packed, &mut sc);
        let mut dec = [0.0f32; 16];
        scale_layout::nvfp4_decode_group(&packed, sc, &mut dec);
        assert!(dec.iter().all(|v| v.is_finite()));
        assert_eq!(scale_layout::SfAtom::new(32, 4).index(0, 0), 0);
    }
}
