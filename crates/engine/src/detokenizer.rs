//! Incremental streaming detokeniser - FANOUT-STACK-109 row A14 + Phase 4 P4-11 hardening.
//! Bpe::decode (crates/core/src/bpe.rs:497) is batch-only and ends in
//! String::from_utf8_lossy (crates/core/src/bpe.rs:514), so a per-token stream splits
//! multi-byte codepoints and leaks text past the qwen3 endoftext/im_start/im_end markers.
//! Bytes leave the buffer only once they form a complete codepoint that can no longer be
//! the start of a stop sequence or control token.

use aks_core::bpe::Bpe;
use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, OnceLock};

/// Control/added special token flag bit in `DetokTable::special_flags`.
pub const DETOK_FLAG_SPECIAL: u8 = 1 << 0;
/// EOS / turn-ending control marker (`<|im_end|>`, `<|endoftext|>`, `<|endofprompt|>`).
pub const DETOK_FLAG_EOS: u8 = 1 << 1;
/// Reasoning tag (`<think>`, `</think>`).
pub const DETOK_FLAG_THINK: u8 = 1 << 2;
/// Tool-call tag (`<tool_call>`, `</tool_call>`).
pub const DETOK_FLAG_TOOL: u8 = 1 << 3;
/// Public role-flag mask returned by `DetokTable::special_flag`.
const DETOK_PUBLIC_FLAG_MASK: u8 = 0x0F;
/// Internal fast-path bit: pre-decoded token bytes are valid complete UTF-8.
const DETOK_INTERNAL_VALID_UTF8: u8 = 1 << 4;
/// Internal fast-path bit: pre-decoded token bytes contain no `'<'` (`0x3C`) byte.
const DETOK_INTERNAL_NO_LT: u8 = 1 << 5;

/// Compile-time inverse of GPT-2's `byte_to_unicode()` map (all 256 mapped codepoints lie in `0..324`).
/// Replaces per-request `HashMap<char, u8>` construction & hashing with a single L1 table read.
const fn build_inv_byte_lut() -> [u16; 324] {
    let mut lut = [u16::MAX; 324];
    let mut is_direct = [false; 256];
    let mut b = 33usize;
    while b <= 126 {
        lut[b] = b as u16;
        is_direct[b] = true;
        b += 1;
    }
    b = 161;
    while b <= 172 {
        lut[b] = b as u16;
        is_direct[b] = true;
        b += 1;
    }
    b = 174;
    while b <= 255 {
        lut[b] = b as u16;
        is_direct[b] = true;
        b += 1;
    }
    let mut n = 0usize;
    b = 0;
    while b < 256 {
        if !is_direct[b] {
            lut[256 + n] = b as u16;
            n += 1;
        }
        b += 1;
    }
    lut
}

const INV_BYTE_LUT: [u16; 324] = build_inv_byte_lut();

#[inline(always)]
fn inv_gpt2_byte(c: char) -> Option<u8> {
    let cp = c as u32;
    if cp < INV_BYTE_LUT.len() as u32 {
        let v = INV_BYTE_LUT[cp as usize];
        if v != u16::MAX {
            return Some(v as u8);
        }
    }
    None
}

#[inline]
fn decode_piece_bytes_into(raw: &str, dst: &mut Vec<u8>) {
    for c in raw.chars() {
        match inv_gpt2_byte(c) {
            Some(b) => dst.push(b),
            None => {
                let mut t = [0u8; 4];
                let e = c.encode_utf8(&mut t);
                dst.extend_from_slice(e.as_bytes());
            }
        }
    }
}

/// Boot-time flat pre-decoded detokenizer table (`~2.86 MB` contiguous byte slab for Qwen3.8).
/// Eliminates per-token GPT-2 Unicode->byte decoding, per-request `HashMap` construction,
/// and pointer-chasing across `Vec<String>`.
#[derive(Debug, Clone)]
pub struct DetokTable {
    bytes: Vec<u8>,
    offsets: Vec<u32>,
    special_flags: Vec<u8>,
}

impl DetokTable {
    /// Build a flat pre-decoded byte table from a GPT-2 byte-level vocabulary and special token list.
    pub fn from_vocab(vocab: &[String], specials: &[String]) -> Self {
        let special_set: HashSet<&str> = specials.iter().map(|s| s.as_str()).collect();
        let approx_bytes: usize = vocab.iter().map(|s| s.len()).sum();
        let mut bytes = Vec::with_capacity(approx_bytes);
        let mut offsets = Vec::with_capacity(vocab.len() + 1);
        let mut special_flags = Vec::with_capacity(vocab.len());
        offsets.push(0);
        for raw in vocab {
            let start = bytes.len();
            decode_piece_bytes_into(raw, &mut bytes);
            let end = bytes.len();
            offsets.push(end as u32);
            let mut fl = 0u8;
            if special_set.contains(raw.as_str()) {
                fl |= DETOK_FLAG_SPECIAL;
            }
            match raw.as_str() {
                "<|im_end|>" | "<|endoftext|>" | "<|endofprompt|>" => {
                    fl |= DETOK_FLAG_SPECIAL | DETOK_FLAG_EOS;
                }
                "<think>" | "</think>" => {
                    fl |= DETOK_FLAG_THINK;
                }
                "<tool_call>" | "</tool_call>" => {
                    fl |= DETOK_FLAG_TOOL;
                }
                _ => {}
            }
            let piece_bytes = &bytes[start..end];
            if std::str::from_utf8(piece_bytes).is_ok() {
                fl |= DETOK_INTERNAL_VALID_UTF8;
                if !piece_bytes.contains(&b'<') {
                    fl |= DETOK_INTERNAL_NO_LT;
                }
            }
            special_flags.push(fl);
        }
        Self {
            bytes,
            offsets,
            special_flags,
        }
    }

    /// Build directly from an initialized `Bpe` tokenizer (once at server boot).
    pub fn from_bpe(bpe: &Bpe) -> Self {
        Self::from_vocab(&bpe.vocab, bpe.specials())
    }

    /// Contiguous pre-decoded raw bytes for token `id` (`O(1)`, zero allocations).
    #[inline(always)]
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        let idx = id as usize;
        if idx + 1 >= self.offsets.len() {
            return None;
        }
        let s = self.offsets[idx] as usize;
        let e = self.offsets[idx + 1] as usize;
        Some(&self.bytes[s..e])
    }

    /// Pre-validated UTF-8 piece and `no_lt` flag (`true` iff piece contains no `'<'` byte).
    #[inline(always)]
    fn utf8_meta(&self, id: u32) -> Option<(&str, bool)> {
        let idx = id as usize;
        let fl = *self.special_flags.get(idx)?;
        if (fl & DETOK_INTERNAL_VALID_UTF8) == 0 {
            return None;
        }
        let s = *self.offsets.get(idx)? as usize;
        let e = *self.offsets.get(idx + 1)? as usize;
        let slice = self.bytes.get(s..e)?;
        // SAFETY: `DETOK_INTERNAL_VALID_UTF8` is only set in `from_vocab` after
        // `std::str::from_utf8(&bytes[s..e]).is_ok()`, and `bytes`/`offsets` are immutable.
        let text = unsafe { std::str::from_utf8_unchecked(slice) };
        Some((text, (fl & DETOK_INTERNAL_NO_LT) != 0))
    }

    /// Special/role classification flags for token `id` (`0` if out of range).
    #[inline(always)]
    pub fn special_flag(&self, id: u32) -> u8 {
        self.special_flags
            .get(id as usize)
            .copied()
            .unwrap_or(0)
            & DETOK_PUBLIC_FLAG_MASK
    }

    /// Number of token entries in the table.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.special_flags.len()
    }

    /// True if the table has zero token entries.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.special_flags.is_empty()
    }
}

/// Non-destructive single-syscall TCP liveness probe (`recv(..., MSG_PEEK | MSG_DONTWAIT)`).
///
/// Unlike `set_nonblocking(true)` + `read()`, this uses 1 syscall instead of 3 and NEVER consumes
/// a byte from the kernel receive buffer, making HTTP/1.1 persistent keep-alive pipelining safe
/// during SSE streaming.
///
/// Returns `Some(true)` on peer FIN/RST/hard error, `Some(false)` when the peer is alive
/// (including when a pipelined next request is already buffered), or `None` if indeterminate.
#[cfg(unix)]
pub fn socket_peer_gone_peek(raw_fd: i32) -> Option<bool> {
    if raw_fd < 0 {
        return None;
    }
    let mut probe: u8 = 0;
    let n = unsafe {
        libc::recv(
            raw_fd,
            (&mut probe as *mut u8).cast::<libc::c_void>(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if n == 0 {
        return Some(true);
    }
    if n > 0 {
        return Some(false);
    }
    let err = std::io::Error::last_os_error();
    match err.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted => Some(false),
        _ => Some(true),
    }
}

/// Enable Linux `TCP_QUICKACK` on an active client socket (`L6-H2`) to suppress
/// 40 ms delayed-ACK stalls on small SSE/chunked frames. Returns `true` when
/// `setsockopt` succeeds, `false` for invalid fds or non-Linux Unix targets.
#[cfg(unix)]
pub fn socket_set_quickack(raw_fd: i32) -> bool {
    if raw_fd < 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let on: libc::c_int = 1;
        let rc = unsafe {
            libc::setsockopt(
                raw_fd,
                libc::IPPROTO_TCP,
                libc::TCP_QUICKACK,
                (&on as *const libc::c_int).cast::<libc::c_void>(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        rc == 0
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Errors returned by `StreamDetokenizer::push` / `push_all` instead of panicking
/// the serving thread (`p4_11` O3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetokError {
    UnknownTokenId(u32),
}

impl fmt::Display for DetokError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DetokError::UnknownTokenId(id) => write!(
                f,
                "detokenizer: sampled token id {id} has no piece in the vocab table"
            ),
        }
    }
}

impl std::error::Error for DetokError {}

/// Raw byte-level vocab piece per id (the bpe.model `added_tokens`/`tokens.names` table
/// read at crates/core/src/bpe.rs:296).
pub trait Pieces {
    fn piece(&self, id: u32) -> Option<&str>;
    /// Optional pre-decoded raw byte fast path (`DetokTable`): skips per-char GPT-2
    /// inverse lookup completely when returning `Some(bytes)`.
    #[inline]
    fn decoded_bytes(&self, _id: u32) -> Option<&[u8]> {
        None
    }
    /// Optional pre-validated UTF-8 fast path (`DetokTable`): returns `Some((text, no_lt))`
    /// when `id` is already validated complete UTF-8 at boot, allowing direct emission without
    /// staging through `self.buf`.
    #[inline]
    fn decoded_utf8_meta(&self, _id: u32) -> Option<(&str, bool)> {
        None
    }
}
impl Pieces for [String] {
    fn piece(&self, id: u32) -> Option<&str> {
        self.get(id as usize).map(|s| s.as_str())
    }
}
impl Pieces for Vec<String> {
    fn piece(&self, id: u32) -> Option<&str> {
        self.get(id as usize).map(|s| s.as_str())
    }
}
impl Pieces for Bpe {
    fn piece(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(|s| s.as_str())
    }
}
impl Pieces for DetokTable {
    fn piece(&self, id: u32) -> Option<&str> {
        self.bytes(id).and_then(|b| std::str::from_utf8(b).ok())
    }
    #[inline(always)]
    fn decoded_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes(id)
    }
    #[inline(always)]
    fn decoded_utf8_meta(&self, id: u32) -> Option<(&str, bool)> {
        self.utf8_meta(id)
    }
}
impl Pieces for Arc<DetokTable> {
    fn piece(&self, id: u32) -> Option<&str> {
        (**self).piece(id)
    }
    #[inline(always)]
    fn decoded_bytes(&self, id: u32) -> Option<&[u8]> {
        (**self).bytes(id)
    }
    #[inline(always)]
    fn decoded_utf8_meta(&self, id: u32) -> Option<(&str, bool)> {
        (**self).utf8_meta(id)
    }
}
impl<P: Pieces + ?Sized> Pieces for &P {
    fn piece(&self, id: u32) -> Option<&str> {
        (*self).piece(id)
    }
    #[inline(always)]
    fn decoded_bytes(&self, id: u32) -> Option<&[u8]> {
        (*self).decoded_bytes(id)
    }
    #[inline(always)]
    fn decoded_utf8_meta(&self, id: u32) -> Option<(&str, bool)> {
        (*self).decoded_utf8_meta(id)
    }
}

/// Trailing bytes of `b` that are still an INCOMPLETE UTF-8 sequence (0 when clean).
/// Scans backward so an earlier broken byte cannot mask a trailing incomplete sequence.
pub fn utf8_tail_hold(b: &[u8]) -> usize {
    let len = b.len();
    if len == 0 {
        return 0;
    }
    let start = len.saturating_sub(3);
    for i in (start..len).rev() {
        let byte = b[i];
        if byte < 0x80 {
            return 0;
        }
        if byte & 0xC0 == 0x80 {
            continue;
        }
        let need = if byte & 0xE0 == 0xC0 {
            2
        } else if byte & 0xF0 == 0xE0 {
            3
        } else if byte & 0xF8 == 0xF0 {
            4
        } else {
            return 0;
        };
        let have = len - i;
        return if have < need { have } else { 0 };
    }
    0
}

/// Longest suffix of `b` that is a PROPER prefix of a marker: held, because the next
/// token can still complete a stop sequence or special token out of it.
pub fn marker_holdback(b: &[u8], markers: &[String]) -> usize {
    let mut best = 0usize;
    for m in markers {
        let mb = m.as_bytes();
        let max = mb.len().saturating_sub(1).min(b.len());
        for k in (best + 1)..=max {
            if b[b.len() - k..] == mb[..k] {
                best = k;
                break;
            }
        }
    }
    best
}

const DEFAULT_SPECIAL_TOKENS: [&str; 4] = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|endofprompt|>",
];

static DEFAULT_COMPILED_DETOK_CONFIG: OnceLock<Arc<CompiledDetokConfig>> = OnceLock::new();

/// Precompiled, immutable detokenizer stop/special lookup tables (`L6-T3`).
///
/// Sharing an `Arc<CompiledDetokConfig>` across requests eliminates per-request
/// `Vec<String>` cloning, sorting, and `3 x 256`-byte first-byte table building.
#[derive(Debug, Clone)]
pub struct CompiledDetokConfig {
    pub cfg: DetokConfig,
    markers: Vec<String>,
    stop_first_byte: [bool; 256],
    special_first_byte: [bool; 256],
    marker_first_byte: [bool; 256],
    no_markers: bool,
    only_lt_marker_first: bool,
    sp_c: Option<char>,
}

impl CompiledDetokConfig {
    /// Compile a `DetokConfig` into reusable lookup tables.
    pub fn compile(cfg: DetokConfig) -> Self {
        let mut markers: Vec<String> = cfg.stop_sequences.clone();
        markers.extend(cfg.special_tokens.iter().cloned());
        markers.sort_by_key(|a| std::cmp::Reverse(a.len()));
        markers.dedup();
        let mut stop_first_byte = [false; 256];
        for m in &cfg.stop_sequences {
            if let Some(&b0) = m.as_bytes().first() {
                stop_first_byte[b0 as usize] = true;
            }
        }
        let mut special_first_byte = [false; 256];
        for m in &cfg.special_tokens {
            if let Some(&b0) = m.as_bytes().first() {
                special_first_byte[b0 as usize] = true;
            }
        }
        let mut marker_first_byte = [false; 256];
        let mut marker_first_count = 0usize;
        for m in &markers {
            if let Some(&b0) = m.as_bytes().first()
                && !marker_first_byte[b0 as usize]
            {
                marker_first_byte[b0 as usize] = true;
                marker_first_count += 1;
            }
        }
        let no_markers = marker_first_count == 0;
        let only_lt_marker_first = marker_first_count == 1 && marker_first_byte[b'<' as usize];
        let sp_c = if cfg.space_marker.is_empty() {
            None
        } else {
            cfg.space_marker.chars().next()
        };
        Self {
            cfg,
            markers,
            stop_first_byte,
            special_first_byte,
            marker_first_byte,
            no_markers,
            only_lt_marker_first,
            sp_c,
        }
    }

    /// Process-wide zero-allocation `Arc<CompiledDetokConfig>` for `DetokConfig::default()`.
    pub fn default_shared() -> Arc<Self> {
        Arc::clone(
            DEFAULT_COMPILED_DETOK_CONFIG
                .get_or_init(|| Arc::new(Self::compile(DetokConfig::default()))),
        )
    }

    /// Compile `cfg` or return the shared default singleton when `cfg` equals `DetokConfig::default()`.
    pub fn from_config(cfg: DetokConfig) -> Arc<Self> {
        if cfg.stop_sequences.is_empty()
            && cfg.space_marker.is_empty()
            && cfg.special_tokens.len() == DEFAULT_SPECIAL_TOKENS.len()
            && cfg
                .special_tokens
                .iter()
                .zip(DEFAULT_SPECIAL_TOKENS.iter())
                .all(|(a, b)| a == b)
        {
            Self::default_shared()
        } else {
            Arc::new(Self::compile(cfg))
        }
    }
}

/// One instance per generation. Bytes are held until they are safe to show.
#[derive(Debug, Clone)]
pub struct StreamDetokenizer<P: Pieces> {
    pieces: P,
    compiled: Arc<CompiledDetokConfig>,
    buf: Vec<u8>,
    out: String,
    retain_output: bool,
    sp_pending: bool,
    last: Option<char>,
    pub stop_hit: Option<String>,
    done: bool,
}

impl StreamDetokenizer<Arc<DetokTable>> {
    /// Construct a zero-alloc streaming detokenizer using the process-wide default `CompiledDetokConfig` (`L6-T3`).
    pub fn with_fast_table_default(table: Arc<DetokTable>) -> Self {
        Self::with_compiled(table, CompiledDetokConfig::default_shared())
    }
}

impl<P: Pieces> StreamDetokenizer<P> {
    pub fn new(pieces: P, cfg: DetokConfig) -> Self {
        Self::with_compiled(pieces, CompiledDetokConfig::from_config(cfg))
    }

    /// Construct from a shared `Arc<CompiledDetokConfig>` with zero config/table allocations (`L6-T3`).
    pub fn with_compiled(pieces: P, compiled: Arc<CompiledDetokConfig>) -> Self {
        Self {
            pieces,
            compiled,
            buf: Vec::with_capacity(64),
            out: String::new(),
            retain_output: true,
            sp_pending: false,
            last: None,
            stop_hit: None,
            done: false,
        }
    }

    /// Control whether `self.out` accumulates every emitted byte (`true` by default for
    /// `take()` compatibility; set `false` on SSE streams so `131K`-token generations do
    /// not duplicate the entire response in RAM).
    pub fn set_retain_output(&mut self, retain: bool) {
        self.retain_output = retain;
        if !retain {
            self.out.clear();
            self.out.shrink_to_fit();
        }
    }

    /// Zero-allocation streaming push: appends only newly safe UTF-8 text directly into `dst`.
    /// Returns `Ok(true)` if one or more bytes were appended to `dst`.
    #[inline]
    pub fn push_into(&mut self, id: u32, dst: &mut String) -> Result<bool, DetokError> {
        if self.stop_hit.is_some() || self.done {
            return Ok(false);
        }
        // Zero-copy fast path: when no buffered tail/prefix exists and space-folding is off,
        // emit pre-validated marker-free UTF-8 pieces directly into `dst` without touching `self.buf`.
        if self.buf.is_empty()
            && self.compiled.sp_c.is_none()
            && let Some((text, no_lt)) = self.pieces.decoded_utf8_meta(id)
        {
            let marker_free = self.compiled.no_markers
                || (self.compiled.only_lt_marker_first && no_lt)
                || !text
                    .as_bytes()
                    .iter()
                    .any(|&b| self.compiled.marker_first_byte[b as usize]);
            if marker_free {
                if text.is_empty() {
                    return Ok(false);
                }
                dst.push_str(text);
                if self.retain_output {
                    self.out.push_str(text);
                }
                return Ok(true);
            }
        }
        if let Some(raw_bytes) = self.pieces.decoded_bytes(id) {
            self.buf.extend_from_slice(raw_bytes);
        } else {
            let raw = self.pieces.piece(id).ok_or(DetokError::UnknownTokenId(id))?;
            decode_piece_bytes_into(raw, &mut self.buf);
        }
        // Check user stop sequences BEFORE stripping control tokens so an explicit
        // user stop matching a control token still sets `stop_hit`, whereas unrequested
        // control tokens are stripped silently without triggering `stop_hit` (`p4_11` §3.2.3).
        Ok(self.emit_into(false, dst))
    }

    /// Zero-allocation multi-token batch push directly into `dst` (fast path for 1–8 accepted
    /// tokens in a speculative round). Avoids intermediate `String`/`Vec<u8>` allocations and
    /// `self.buf` staging whenever tokens are complete marker-free UTF-8 with no buffered tail.
    /// Returns `Ok(true)` if one or more bytes were appended to `dst`.
    pub fn push_slice_into(&mut self, ids: &[u32], dst: &mut String) -> Result<bool, DetokError> {
        if ids.is_empty() || self.stop_hit.is_some() || self.done {
            return Ok(false);
        }
        let before_len = dst.len();
        let no_space_fold = self.compiled.sp_c.is_none();
        let no_markers = self.compiled.no_markers;
        let only_lt = self.compiled.only_lt_marker_first;

        for chunk in ids.chunks(16) {
            if self.stop_hit.is_some() || self.done {
                break;
            }
            if self.buf.is_empty() && no_space_fold {
                let fast_n = {
                    let mut fast_pieces: [&str; 16] = [""; 16];
                    let mut fast_n = 0usize;
                    let mut fast_bytes = 0usize;
                    let mfb = &self.compiled.marker_first_byte;
                    for &id in chunk {
                        if let Some((text, no_lt)) = self.pieces.decoded_utf8_meta(id) {
                            let safe = no_markers
                                || (only_lt && no_lt)
                                || !text.as_bytes().iter().any(|&b| mfb[b as usize]);
                            if safe {
                                fast_pieces[fast_n] = text;
                                fast_n += 1;
                                fast_bytes += text.len();
                                continue;
                            }
                        }
                        break;
                    }
                    if fast_bytes > 0 {
                        dst.reserve(fast_bytes);
                        if self.retain_output {
                            self.out.reserve(fast_bytes);
                        }
                        for &piece in &fast_pieces[..fast_n] {
                            if !piece.is_empty() {
                                dst.push_str(piece);
                                if self.retain_output {
                                    self.out.push_str(piece);
                                }
                            }
                        }
                    }
                    fast_n
                };
                for &id in &chunk[fast_n..] {
                    self.push_into(id, dst)?;
                    if self.stop_hit.is_some() {
                        break;
                    }
                }
            } else {
                for &id in chunk {
                    self.push_into(id, dst)?;
                    if self.stop_hit.is_some() {
                        break;
                    }
                }
            }
        }
        Ok(dst.len() > before_len)
    }

    /// Feed a slice of token ids (e.g. a 1–8 token speculative round); returns newly safe text.
    pub fn push_slice(&mut self, ids: &[u32]) -> Result<String, DetokError> {
        let mut s = String::new();
        self.push_slice_into(ids, &mut s)?;
        Ok(s)
    }

    /// Feed one token id; returns only the text that became safe to emit (often empty).
    pub fn push(&mut self, id: u32) -> Result<String, DetokError> {
        let mut rel = String::new();
        self.push_into(id, &mut rel)?;
        Ok(rel)
    }

    pub fn push_all(&mut self, ids: &[u32]) -> Result<String, DetokError> {
        let mut s = String::new();
        self.push_slice_into(ids, &mut s)?;
        Ok(s)
    }

    /// Zero-allocation end-of-stream flush into `dst`. Idempotent.
    pub fn finish_into(&mut self, dst: &mut String) -> bool {
        if self.done {
            if !self.out.is_empty() {
                dst.push_str(&self.out);
                self.out.clear();
                return true;
            }
            return false;
        }
        self.done = true;
        let mut wrote = self.emit_into(true, dst);
        if self.last == Some('\n') && self.sp_pending {
            dst.push('\n');
            if self.retain_output {
                self.out.push('\n');
            }
            wrote = true;
        }
        wrote
    }

    /// End of stream: release the held tail. A genuinely cut codepoint becomes U+FFFD
    /// here, once; never mid-stream. Idempotent.
    pub fn finish(&mut self) -> String {
        let mut r = String::new();
        self.finish_into(&mut r);
        r
    }

    pub fn take(&mut self) -> String {
        std::mem::take(&mut self.out)
    }

    pub fn stopped(&self) -> bool {
        self.stop_hit.is_some()
    }

    /// Strip every fully assembled control token from the buffer.
    fn strip_specials(&mut self) {
        if self.compiled.cfg.special_tokens.is_empty()
            || !self
                .buf
                .iter()
                .any(|&b| self.compiled.special_first_byte[b as usize])
        {
            return;
        }
        for m in &self.compiled.cfg.special_tokens {
            let mb = m.as_bytes();
            if mb.is_empty() || self.buf.len() < mb.len() {
                continue;
            }
            let mut w = 0usize;
            let mut r = 0usize;
            while r < self.buf.len() {
                if self.buf[r] == mb[0]
                    && self.buf.len() - r >= mb.len()
                    && self.buf[r..r + mb.len()] == *mb
                {
                    r += mb.len();
                } else {
                    self.buf[w] = self.buf[r];
                    w += 1;
                    r += 1;
                }
            }
            self.buf.truncate(w);
        }
    }

    /// Release the safe prefix of the buffer directly into `dst`; a user stop-sequence hit
    /// truncates and stops.
    fn emit_into(&mut self, final_: bool, dst: &mut String) -> bool {
        let has_marker_byte = !self.compiled.no_markers
            && self
                .buf
                .iter()
                .any(|&b| self.compiled.marker_first_byte[b as usize]);

        if has_marker_byte {
            if !final_
                && self.stop_hit.is_none()
                && !self.compiled.cfg.stop_sequences.is_empty()
                && self
                    .buf
                    .iter()
                    .any(|&b| self.compiled.stop_first_byte[b as usize])
            {
                let mut earliest: Option<(usize, usize, &str)> = None;
                for m in &self.compiled.cfg.stop_sequences {
                    let mb = m.as_bytes();
                    if mb.is_empty() {
                        continue;
                    }
                    if let Some(p) = self.buf.windows(mb.len()).position(|w| w == mb) {
                        let better = match earliest {
                            None => true,
                            Some((best_p, best_len, _)) => {
                                p < best_p || (p == best_p && mb.len() > best_len)
                            }
                        };
                        if better {
                            earliest = Some((p, mb.len(), m.as_str()));
                        }
                    }
                }
                if let Some((p, _, hit)) = earliest {
                    let hit_owned = hit.to_string();
                    self.buf.truncate(p);
                    self.stop_hit = Some(hit_owned);
                }
            }

            self.strip_specials();
        }

        let mut allowed = self.buf.len();
        if !final_ && allowed > 0 {
            if has_marker_byte
                && self.buf[..allowed]
                    .iter()
                    .any(|&b| self.compiled.marker_first_byte[b as usize])
            {
                allowed -= marker_holdback(&self.buf[..allowed], &self.compiled.markers);
            }
            if allowed > 0 {
                allowed -= utf8_tail_hold(&self.buf[..allowed]);
            }
        }
        if allowed == 0 {
            return false;
        }

        let before_len = dst.len();
        let push_filtered = |s: &str,
                             dst: &mut String,
                             out: &mut String,
                             retain_output: bool,
                             sp_c: Option<char>,
                             sp_pending: &mut bool,
                             last: &mut Option<char>| {
            if sp_c.is_none() {
                if !s.is_empty() {
                    dst.push_str(s);
                    if retain_output {
                        out.push_str(s);
                    }
                    *sp_pending = false;
                    *last = s.chars().next_back();
                }
                return;
            }
            let start = dst.len();
            for c in s.chars() {
                if sp_c == Some(c) {
                    *sp_pending = true;
                    continue;
                }
                if c == ' ' && *sp_pending {
                    if matches!(*last, Some('\n')) || *last == Some(' ') {
                        *sp_pending = false;
                        continue;
                    }
                    dst.push(' ');
                    *last = Some(' ');
                    *sp_pending = false;
                    continue;
                }
                *sp_pending = false;
                dst.push(c);
                *last = Some(c);
            }
            if retain_output && dst.len() > start {
                out.push_str(&dst[start..]);
            }
        };

        let slice = &self.buf[..allowed];
        match std::str::from_utf8(slice) {
            Ok(s) => push_filtered(
                s,
                dst,
                &mut self.out,
                self.retain_output,
                self.compiled.sp_c,
                &mut self.sp_pending,
                &mut self.last,
            ),
            Err(_) => {
                let lossy = String::from_utf8_lossy(slice);
                push_filtered(
                    &lossy,
                    dst,
                    &mut self.out,
                    self.retain_output,
                    self.compiled.sp_c,
                    &mut self.sp_pending,
                    &mut self.last,
                );
            }
        }

        if allowed == self.buf.len() {
            self.buf.clear();
        } else {
            self.buf.drain(..allowed);
        }
        dst.len() > before_len
    }
}

/// (crates/core/src/chat.rs:240-249, all special=true) and byte-level spacing.
#[derive(Debug, Clone)]
pub struct DetokConfig {
    /// Markers that END the turn: a match is never released, nor is anything after it.
    pub stop_sequences: Vec<String>,
    /// Control tokens stripped from the visible text wherever they assemble.
    pub special_tokens: Vec<String>,
    /// Byte-level space marker (bpe.rs:245). Empty disables folding (matches `Bpe::decode`).
    pub space_marker: String,
}

impl Default for DetokConfig {
    fn default() -> Self {
        let s = [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|endofprompt|>",
        ]
        .iter()
        .map(|t| t.to_string())
        .collect();
        Self {
            stop_sequences: Vec::new(),
            special_tokens: s,
            space_marker: String::new(),
        }
    }
}
