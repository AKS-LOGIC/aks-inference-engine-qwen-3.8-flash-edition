//! aks-kernels — embedded SM120a serving binaries (`rustgpu_sm120a.ptx` + `k1.cubin`)
//! and content-addressed `.cubin` fastboot loader for AKS.
#![cfg_attr(
    kani,
    allow(macro_use_extern_crate, semicolon_in_expressions_from_non_local_macros)
)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// RTX PRO 6000 Blackwell, `cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)`.
pub const SM_COUNT: u32 = 188;

/// PTX for the pure-Rust serving kernels, compiled from
/// `aks-inference/rustgpu` by cuda-oxide for `sm_120a`.
/// Regenerate with `tools/build-rustgpu.sh`.
pub fn rustgpu_ptx() -> &'static str {
    include_str!("../ptx/rustgpu_sm120a.ptx")
}

/// ELF magic header required on all precompiled SM120a `.cubin` objects.
pub const CUBIN_ELF_MAGIC: [u8; 4] = *b"\x7fELF";

/// Minimum byte length of a valid 64-bit ELF `.cubin` object header.
pub const MIN_CUBIN_ELF_BYTES: usize = 64;

/// Returns `true` iff `bytes` begins with a valid ELF magic header and is at least
/// `MIN_CUBIN_ELF_BYTES` long.
#[inline]
pub fn is_valid_cubin_elf(bytes: &[u8]) -> bool {
    bytes.len() >= MIN_CUBIN_ELF_BYTES && bytes.starts_with(&CUBIN_ELF_MAGIC)
}

/// Pure parser for `AKS_CUBIN_FASTBOOT` (default ON unless `"0"` or `"false"`).
#[inline]
pub fn cubin_fastboot_enabled_from_value(val: Option<&str>) -> bool {
    match val {
        Some(v) => {
            let t = v.trim();
            t != "0" && !t.eq_ignore_ascii_case("false")
        }
        None => true,
    }
}

/// Whether precompiled `.cubin` fast-boot loading is enabled (`AKS_CUBIN_FASTBOOT`, default `"1"`).
#[inline]
pub fn cubin_fastboot_enabled() -> bool {
    cubin_fastboot_enabled_from_value(std::env::var("AKS_CUBIN_FASTBOOT").ok().as_deref())
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([
            block[4 * i],
            block[4 * i + 1],
            block[4 * i + 2],
            block[4 * i + 3],
        ]);
    }
    for i in 16..64 {
        let x = w[i - 15];
        let y = w[i - 2];
        let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
        let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

/// FIPS 180-4 SHA-256 digest formatted as 64 lowercase hexadecimal characters.
pub fn sha256_hex(mut data: &[u8]) -> String {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let total_bits = (data.len() as u64).wrapping_mul(8);
    while data.len() >= 64 {
        let (block, rest) = data.split_at(64);
        sha256_compress(&mut state, block);
        data = rest;
    }
    let mut tail = [0u8; 128];
    let rem = data.len();
    tail[..rem].copy_from_slice(data);
    tail[rem] = 0x80;
    let padded_len = if rem < 56 { 64 } else { 128 };
    tail[padded_len - 8..padded_len].copy_from_slice(&total_bits.to_be_bytes());
    sha256_compress(&mut state, &tail[..64]);
    if padded_len == 128 {
        sha256_compress(&mut state, &tail[64..128]);
    }
    let mut out = String::with_capacity(64);
    for word in state {
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Process-cached lowercase SHA-256 hex digest of the embedded [`rustgpu_ptx`] payload.
pub fn rustgpu_ptx_sha256_hex() -> &'static str {
    static HEX: OnceLock<String> = OnceLock::new();
    HEX.get_or_init(|| sha256_hex(rustgpu_ptx().as_bytes())).as_str()
}

fn installer_tsv_last_sha256(tsv_path: &Path) -> Option<String> {
    let txt = fs::read_to_string(tsv_path).ok()?;
    let last = txt.lines().rev().find(|l| !l.trim().is_empty())?;
    let hex = last
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("sha256="))?;
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

fn validate_build_cubin(
    repo_root: &Path,
    cubin_path: &Path,
    embedded_ptx: &[u8],
    embedded_sha256_hex: &str,
) -> Option<(PathBuf, Vec<u8>)> {
    let cubin_meta = fs::metadata(cubin_path).ok()?;
    if cubin_meta.len() < MIN_CUBIN_ELF_BYTES as u64 {
        return None;
    }
    let cubin_mtime = cubin_meta.modified().ok()?;

    let target_ptx = repo_root
        .join("crates")
        .join("kernels")
        .join("ptx")
        .join("rustgpu_sm120a.ptx");
    let target_meta = fs::metadata(&target_ptx).ok()?;
    if target_meta.len() as usize != embedded_ptx.len() {
        return None;
    }
    let target_mtime = target_meta.modified().ok()?;

    // If `rustgpu/aks_rustgpu.ptx` exists, it MUST match `embedded_ptx` and predate `cubin_mtime`.
    let src_ptx = repo_root.join("rustgpu").join("aks_rustgpu.ptx");
    let mut src_ptx_matches_and_older = false;
    if let Ok(src_meta) = fs::metadata(&src_ptx) {
        if src_meta.len() as usize != embedded_ptx.len() {
            return None;
        }
        let src_mtime = src_meta.modified().ok()?;
        if cubin_mtime < src_mtime {
            return None;
        }
        let src_bytes = fs::read(&src_ptx).ok()?;
        if src_bytes.as_slice() != embedded_ptx {
            return None;
        }
        src_ptx_matches_and_older = true;
    }

    // If `.cache/ptx-installer.tsv` exists, its latest install record must match `embedded_sha256_hex`.
    let tsv_path = repo_root.join(".cache").join("ptx-installer.tsv");
    let installer_matches = if tsv_path.is_file() {
        if installer_tsv_last_sha256(&tsv_path).as_deref() != Some(embedded_sha256_hex) {
            return None;
        }
        true
    } else {
        false
    };

    let direct_fresh = cubin_mtime >= target_mtime;
    let log_fresh = if src_ptx_matches_and_older {
        let log_path = repo_root
            .join(".cache")
            .join("ptxas")
            .join("build-rustgpu.ptxas.log");
        fs::metadata(&log_path)
            .ok()
            .and_then(|m| m.modified().ok())
            .is_some_and(|lm| lm >= target_mtime)
    } else {
        false
    };
    if !direct_fresh && !(src_ptx_matches_and_older && (log_fresh || installer_matches)) {
        return None;
    }

    let target_bytes = fs::read(&target_ptx).ok()?;
    if target_bytes.as_slice() != embedded_ptx {
        return None;
    }

    let cubin_bytes = fs::read(cubin_path).ok()?;
    if !is_valid_cubin_elf(&cubin_bytes) {
        return None;
    }
    Some((cubin_path.to_path_buf(), cubin_bytes))
}

/// Resolve a fresh, ELF-validated precompiled `.cubin` under `repo_root/.cache/ptxas/`
/// matching `embedded_ptx` (`embedded_sha256_hex`), checking content-addressed `<sha256>.cubin`
/// first and `build-rustgpu.cubin` second.
pub fn resolve_rustgpu_cubin_in_root(
    repo_root: &Path,
    embedded_ptx: &[u8],
    embedded_sha256_hex: &str,
) -> Option<(PathBuf, Vec<u8>)> {
    let cache_dir = repo_root.join(".cache").join("ptxas");
    if !cache_dir.is_dir() {
        return None;
    }
    let sha_cubin = cache_dir.join(format!("{embedded_sha256_hex}.cubin"));
    if let Ok(bytes) = fs::read(&sha_cubin)
        && is_valid_cubin_elf(&bytes)
    {
        return Some((sha_cubin, bytes));
    }
    let build_cubin = cache_dir.join("build-rustgpu.cubin");
    validate_build_cubin(repo_root, &build_cubin, embedded_ptx, embedded_sha256_hex)
}

/// Attempt to load the precompiled SM120a `.cubin` for [`rustgpu_ptx`] (turning ~6 min driver
/// PTX JIT into ~1 s cold boot) when `AKS_CUBIN_FASTBOOT` is enabled (default `"1"`).
pub fn load_rustgpu_cubin_fastboot() -> Option<(PathBuf, Vec<u8>)> {
    if !cubin_fastboot_enabled() {
        return None;
    }
    let explicit_env = std::env::var("AKS_PTXAS_CUBIN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let cwd = std::env::current_dir().ok();
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf);

    let has_any_cache = explicit_env.is_some()
        || cwd
            .as_deref()
            .is_some_and(|d| d.join(".cache").join("ptxas").is_dir())
        || manifest_root
            .as_deref()
            .is_some_and(|d| d.join(".cache").join("ptxas").is_dir());
    if !has_any_cache {
        return None;
    }

    let embedded_ptx = rustgpu_ptx().as_bytes();
    let embedded_sha = rustgpu_ptx_sha256_hex();

    if let Some(explicit) = explicit_env {
        let cubin_path = PathBuf::from(explicit);
        if cubin_path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|stem| stem.eq_ignore_ascii_case(embedded_sha))
        {
            if let Ok(bytes) = fs::read(&cubin_path)
                && is_valid_cubin_elf(&bytes)
            {
                return Some((cubin_path, bytes));
            }
            return None;
        }
        let cubin_repo = cubin_path
            .parent()
            .and_then(Path::parent)
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        for root in [cubin_repo.as_deref(), cwd.as_deref(), manifest_root.as_deref()]
            .into_iter()
            .flatten()
        {
            if let Some(hit) =
                validate_build_cubin(root, &cubin_path, embedded_ptx, embedded_sha)
            {
                return Some(hit);
            }
        }
        return None;
    }

    if let Some(ref dir) = cwd
        && let Some(hit) = resolve_rustgpu_cubin_in_root(dir, embedded_ptx, embedded_sha)
    {
        return Some(hit);
    }
    if let Some(ref root) = manifest_root
        && cwd.as_deref() != Some(root.as_path())
        && let Some(hit) = resolve_rustgpu_cubin_in_root(root, embedded_ptx, embedded_sha)
    {
        return Some(hit);
    }
    None
}

/// The K1 cubin compiled by `build.rs` (`nvcc`, `sm_120a`). Empty when `nvcc` was
/// absent at build time; `k1_status().0` is false then.
pub fn k1_cubin() -> &'static [u8] {
    include_bytes!(concat!(env!("OUT_DIR"), "/k1.cubin"))
}

pub fn k1_ptxas_report() -> &'static str {
    include_str!(concat!(env!("OUT_DIR"), "/k1_ptxas.txt"))
}

/// Parsed `ptxas` + `cuobjdump` evidence: `(built, regs, spill_stores, stack, smem,
/// qmma_count, omma_count)`. Source of truth: the build script's `k1_meta.txt`.
pub fn k1_status() -> (bool, u32, u32, u32, u32, usize, usize) {
    let meta = include_str!(concat!(env!("OUT_DIR"), "/k1_meta.txt"));
    let get = |key: &str| -> u64 {
        meta.split_whitespace()
            .find_map(|t| t.strip_prefix(&format!("{key}=")))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    };
    (
        get("built") == 1,
        get("regs") as u32,
        get("spills") as u32,
        get("stack") as u32,
        get("smem") as u32,
        get("sass_qmma") as usize,
        get("sass_omma") as usize,
    )
}

pub const K1_SMEM_BUDGET: u32 = 101_376;
pub const K1_REG_BUDGET_3CTA: u32 = 85;

const _: () = assert!(SM_COUNT == 188);
const _: () = assert!(MIN_CUBIN_ELF_BYTES == 64);
const _: () = assert!(K1_SMEM_BUDGET == 101_376);
const _: () = assert!(K1_REG_BUDGET_3CTA == 85);
