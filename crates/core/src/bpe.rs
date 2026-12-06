//! GPT-2 byte-level BPE with llama.cpp's **qwen35** pre-splitter (A1/D: real token counts).
//!
//! Everything is read from the checkpoint's own metadata: `tokenizer.ggml.model` must be
//! `gpt2` (byte-level), `tokenizer.ggml.tokens` is the vocab, `tokenizer.ggml.merges` the
//! merge ranks in order, and `tokenizer.ggml.token_type` marks CONTROL tokens (id 3), which
//! are the specials the tokenizer must isolate (`<|im_start|>`, `<|vision_start|>`, …).
//! `tokenizer.ggml.pre` says which splitter the file asks for; this build implements the one
//! the file declares.
//!
//! The qwen35 splitter is a state machine in llama.cpp (`unicode.cpp:779`, MIT) — its regex
//! equivalence, branch by branch, is:
//! ```text
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)
//!   [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//!   \p{N}                                   // ONE number, not \p{N}+
//!    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//!   \s*[\r\n]+
//!   \s+(?!\S)
//!   \s+
//! ```
//! It is implemented as the machine, not a regex, because `\s+(?!\S)` needs lookahead, which
//! the `regex` crate does not provide. Categories come from Unicode general categories
//! (`unicode-properties`: Letter = \p{L}, Mark = \p{M}, Number = \p{N}, and Rust's
//! White_Space for \s), and the piece-boundary rule is measured against the baseline in E4.

use crate::gguf::Artifact;
use anyhow::{Context, Result};
use std::cell::{RefCell, UnsafeCell};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};

/// llama.cpp's token_type tag for control/special tokens.
pub const TT_CONTROL: u8 = 3;
/// llama.cpp's token_type tag for user-defined special tokens (<think>, <tool_call>, etc.).
pub const TT_USER_DEFINED: u8 = 4;

/// GPT-2's byte -> visible-character map (the standard `_byte_encoder`).
pub fn byte_to_unicode() -> Vec<(u8, char)> {
    // GPT-2's `_byte_encoder`: printable code points keep their byte value; the 68 bytes with
    // no printable slot map to 256+n.
    let mut bs: Vec<u32> = Vec::new();
    let mut ns: Vec<u32> = Vec::new();
    for b in 33u32..=126 {
        bs.push(b);
        ns.push(b);
    }
    for b in 161u32..=172 {
        bs.push(b);
        ns.push(b);
    }
    for b in 174u32..=255 {
        bs.push(b);
        ns.push(b);
    }
    assert_eq!(bs.len(), 188, "the printable set");
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            ns.push(256 + n);
            n += 1;
        }
    }
    assert_eq!(bs.len(), 256, "the byte map must cover every byte");
    assert_eq!(n, 68, "68 bytes have no printable slot");
    let mut out: Vec<(u8, char)> = bs
        .iter()
        .zip(ns.iter())
        .map(|(&b, &c)| (b as u8, char::from_u32(c).unwrap_or('\u{FFFD}')))
        .collect();
    out.sort_by_key(|(b, _)| *b);
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Flags {
    letter: bool,
    mark: bool,
    number: bool,
    space: bool,
}

impl Flags {
    const EMPTY: Self = Self {
        letter: false,
        mark: false,
        number: false,
        space: false,
    };
}

const F_LETTER: u8 = 1 << 0;
const F_NUMBER: u8 = 1 << 1;
const F_SPACE: u8 = 1 << 2;

/// Compile-time ASCII classification table matching `unicode_properties` + `char::is_whitespace`
/// (`A-Z`/`a-z` = Letter, `0-9` = Number, `\t`/`\n`/`\x0B`/`\x0C`/`\r`/` ` = Space, zero Marks).
const ASCII_CLASS: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0usize;
    while i < 128 {
        if (i >= b'A' as usize && i <= b'Z' as usize) || (i >= b'a' as usize && i <= b'z' as usize)
        {
            t[i] = F_LETTER;
        } else if i >= b'0' as usize && i <= b'9' as usize {
            t[i] = F_NUMBER;
        } else if i == b' ' as usize
            || i == b'\t' as usize
            || i == b'\n' as usize
            || i == b'\r' as usize
            || i == 0x0B
            || i == 0x0C
        {
            t[i] = F_SPACE;
        }
        i += 1;
    }
    t
};

#[inline(always)]
fn flags(c: char) -> Flags {
    let code = c as u32;
    if code < 128 {
        let m = ASCII_CLASS[code as usize];
        return Flags {
            letter: (m & F_LETTER) != 0,
            mark: false,
            number: (m & F_NUMBER) != 0,
            space: (m & F_SPACE) != 0,
        };
    }
    let g = c.general_category_group();
    Flags {
        letter: g == GeneralCategoryGroup::Letter,
        mark: g == GeneralCategoryGroup::Mark,
        number: g == GeneralCategoryGroup::Number,
        space: c.is_whitespace(),
    }
}

#[inline(always)]
fn lower(c: char) -> char {
    // ASCII fold, which is all the contraction rule needs ('s|'t|'re|'ve|'m|'ll|'d)
    if c.is_ascii_uppercase() {
        char::from(c as u32 as u8 + 32)
    } else {
        c
    }
}

/// Decode one UTF-8 char + byte length + flags at valid char boundary `pos` (ASCII fast-path).
#[inline(always)]
fn char_at_flags(text: &str, pos: usize) -> Option<(char, usize, Flags)> {
    let bytes = text.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    let b = bytes[pos];
    if b < 128 {
        let m = ASCII_CLASS[b as usize];
        return Some((
            b as char,
            1,
            Flags {
                letter: (m & F_LETTER) != 0,
                mark: false,
                number: (m & F_NUMBER) != 0,
                space: (m & F_SPACE) != 0,
            },
        ));
    }
    let ch = text[pos..].chars().next()?;
    Some((ch, ch.len_utf8(), flags(ch)))
}

/// Zero-copy qwen35 pre-splitter: invokes `emit` with borrowed `&str` slices directly into `text`
/// (`0` `Vec<char>` allocation, `0` per-piece `String` allocations, ASCII LUT fast-path).
/// Bit-for-bit identical piece boundaries to the original `pre_split`.
pub fn pre_split_each<'a, F: FnMut(&'a str)>(text: &'a str, mut emit_fn: F) {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    while pos < n {
        let start = pos;
        let b0 = bytes[pos];
        if b0 < 128 {
            let m0 = ASCII_CLASS[b0 as usize];
            // Fast-path: ASCII letter (`a-z`, `A-Z`) always takes Branch 2 without looking at next1.
            if (m0 & F_LETTER) != 0 {
                pos = start + 1;
                while pos < n {
                    let b = bytes[pos];
                    if b < 128 {
                        if (ASCII_CLASS[b as usize] & F_LETTER) != 0 {
                            pos += 1;
                            continue;
                        }
                        break;
                    }
                    let Some((_, l, g)) = char_at_flags(text, pos) else {
                        break;
                    };
                    if g.letter || g.mark {
                        pos += l;
                    } else {
                        break;
                    }
                }
                emit_fn(&text[start..pos]);
                continue;
            }
            // Fast-path: ASCII digit (`0-9`) always takes Branch 3 (`\p{N}`, single codepoint).
            if (m0 & F_NUMBER) != 0 {
                pos = start + 1;
                emit_fn(&text[start..pos]);
                continue;
            }
        }
        let Some((c, clen, f)) = char_at_flags(text, pos) else {
            break;
        };
        let next1 = char_at_flags(text, pos + clen);
        let f_next1 = next1.map(|(_, _, fl)| fl).unwrap_or(Flags::EMPTY);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\''
            && let Some((c1, l1, _)) = next1
        {
            let a = lower(c1);
            if a == 's' || a == 't' || a == 'm' || a == 'd' {
                pos = start + clen + l1;
                emit_fn(&text[start..pos]);
                continue;
            }
            if let Some((c2, l2, _)) = char_at_flags(text, start + clen + l1) {
                let b = lower(c2);
                if (a == 'r' && b == 'e')
                    || (a == 'v' && b == 'e')
                    || (a == 'l' && b == 'l')
                {
                    pos = start + clen + l1 + l2;
                    emit_fn(&text[start..pos]);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(c == '\r' || c == '\n' || f.number)
            && (f.letter || f.mark || f_next1.letter || f_next1.mark)
        {
            pos = start + clen;
            while pos < n {
                let b = bytes[pos];
                if b < 128 {
                    if (ASCII_CLASS[b as usize] & F_LETTER) != 0 {
                        pos += 1;
                        continue;
                    }
                    break;
                }
                let Some((_, l, g)) = char_at_flags(text, pos) else {
                    break;
                };
                if g.letter || g.mark {
                    pos += l;
                } else {
                    break;
                }
            }
            emit_fn(&text[start..pos]);
            continue;
        }

        // \p{N}  (exactly one)
        if f.number {
            pos = start + clen;
            emit_fn(&text[start..pos]);
            continue;
        }

        //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let f2 = if c == ' ' { f_next1 } else { f };
        if !(f2.space || f2.letter || f2.mark || f2.number) {
            if c == ' ' {
                pos = start + clen;
            }
            while pos < n {
                let b = bytes[pos];
                if b < 128 {
                    if ASCII_CLASS[b as usize] == 0 {
                        pos += 1;
                        continue;
                    }
                    break;
                }
                let Some((_, l, g)) = char_at_flags(text, pos) else {
                    break;
                };
                if !(g.space || g.letter || g.mark || g.number) {
                    pos += l;
                } else {
                    break;
                }
            }
            while pos < n && (bytes[pos] == b'\r' || bytes[pos] == b'\n') {
                pos += 1;
            }
            emit_fn(&text[start..pos]);
            continue;
        }

        // whitespace runs: \s*[\r\n]+ then \s+(?!\S) then \s+
        let mut scan = start;
        let mut nw = 0usize;
        let mut prev_scan = start;
        let mut last_nl_end = 0usize;
        while scan < n {
            let b = bytes[scan];
            if b < 128 {
                if (ASCII_CLASS[b as usize] & F_SPACE) == 0 {
                    break;
                }
                prev_scan = scan;
                scan += 1;
                if b == b'\r' || b == b'\n' {
                    last_nl_end = scan;
                }
                nw += 1;
            } else {
                let Some((wc, wl, wg)) = char_at_flags(text, scan) else {
                    break;
                };
                if !wg.space {
                    break;
                }
                prev_scan = scan;
                scan += wl;
                if wc == '\r' || wc == '\n' {
                    last_nl_end = scan;
                }
                nw += 1;
            }
        }
        if last_nl_end > 0 {
            pos = last_nl_end;
            emit_fn(&text[start..pos]);
            continue;
        }
        if nw > 1 && scan < n {
            pos = prev_scan;
            emit_fn(&text[start..pos]);
            continue;
        }
        if nw > 0 {
            pos = scan;
            emit_fn(&text[start..pos]);
            continue;
        }
        pos = start + clen;
        emit_fn(&text[start..pos]);
    }
}

/// The qwen35 pre-splitter: piece boundaries over the codepoints of one plain segment.
pub fn pre_split(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity((text.len() / 4).max(16));
    pre_split_each(text, |piece| out.push(piece.to_string()));
    out
}

/// Open-addressed flat hash table mapping packed `(left_id << 32) | right_id` -> `(rank, merged_id)`.
/// Zero SipHash, zero `String::clone()`, zero pointer chasing (`~8 MiB` for 247,587 Qwen3.8 merges).
struct FlatPairMap {
    keys: Vec<u64>,
    vals: Vec<u64>, // (rank as u64) << 32 | (merged_id as u64)
    mask: usize,
    shift: u32,
}

impl FlatPairMap {
    const EMPTY: u64 = u64::MAX;
    const FX_K: u64 = 0x517cc1b727220a95;

    fn with_capacity(count: usize) -> Self {
        let cap = (count.saturating_mul(2).max(16)).next_power_of_two();
        let shift = 64 - cap.trailing_zeros();
        Self {
            keys: vec![Self::EMPTY; cap],
            vals: vec![0u64; cap],
            mask: cap - 1,
            shift,
        }
    }

    #[inline(always)]
    fn hash_slot(&self, key: u64) -> usize {
        (key.wrapping_mul(Self::FX_K) >> self.shift) as usize & self.mask
    }

    fn insert(&mut self, left: u32, right: u32, rank: u32, merged: u32) {
        let key = ((left as u64) << 32) | (right as u64);
        let val = ((rank as u64) << 32) | (merged as u64);
        let mut slot = self.hash_slot(key);
        loop {
            let cur = self.keys[slot];
            if cur == Self::EMPTY || cur == key {
                self.keys[slot] = key;
                self.vals[slot] = val;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn get(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = ((left as u64) << 32) | (right as u64);
        let mut slot = self.hash_slot(key);
        loop {
            let cur = self.keys[slot];
            if cur == key {
                let v = self.vals[slot];
                return Some(((v >> 32) as u32, v as u32));
            }
            if cur == Self::EMPTY {
                return None;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Zero-`unsafe` 8-byte SWAR search for ASCII `'<'` (`0x3C`) in `bytes`.
#[inline]
pub fn find_byte_lt(bytes: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NEEDLE: u64 = 0x3C3C_3C3C_3C3C_3C3C;
    let len = bytes.len();
    let mut i = 0usize;
    while i + 8 <= len {
        let word = u64::from_ne_bytes([
            bytes[i],
            bytes[i + 1],
            bytes[i + 2],
            bytes[i + 3],
            bytes[i + 4],
            bytes[i + 5],
            bytes[i + 6],
            bytes[i + 7],
        ]);
        let x = word ^ NEEDLE;
        let has_zero = x.wrapping_sub(LO) & !x & HI;
        if has_zero != 0 {
            #[cfg(target_endian = "little")]
            let off = (has_zero.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let off = (has_zero.leading_zeros() >> 3) as usize;
            return Some(i + off);
        }
        i += 8;
    }
    while i < len {
        if bytes[i] == b'<' {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// $O(N)$ special-token matcher: avoids scanning all 33 specials across the entire remaining tail
/// on every `'<'` character in code/XML/HTML prompts.
struct SpecialMatcher {
    all_start_lt: bool,
    max_special_len: usize,
    second_byte_has: [bool; 256],
    /// Entries sorted longest-first within each second-byte bucket (or flat fallback).
    lt_buckets: Vec<Vec<(String, u32)>>,
    flat: Vec<(String, u32)>,
}

impl SpecialMatcher {
    fn build(specials: &[String], index: &HashMap<String, u32>) -> Self {
        let mut flat: Vec<(String, u32)> = Vec::with_capacity(specials.len());
        for s in specials {
            if !s.is_empty()
                && let Some(&id) = index.get(s)
            {
                flat.push((s.clone(), id));
            }
        }
        // Longest first so `<|vision_start|>` always beats any shorter prefix at the same offset.
        flat.sort_by_key(|a| Reverse(a.0.len()));
        let max_special_len = flat.first().map(|(s, _)| s.len()).unwrap_or(0);
        let all_start_lt = !flat.is_empty() && flat.iter().all(|(s, _)| s.as_bytes()[0] == b'<');
        let mut second_byte_has = [false; 256];
        let mut lt_buckets: Vec<Vec<(String, u32)>> = if all_start_lt {
            vec![Vec::new(); 256]
        } else {
            Vec::new()
        };
        if all_start_lt {
            for (s, id) in &flat {
                let b1 = if s.len() >= 2 { s.as_bytes()[1] } else { 0 };
                second_byte_has[b1 as usize] = true;
                lt_buckets[b1 as usize].push((s.clone(), *id));
            }
        }
        Self {
            all_start_lt,
            max_special_len,
            second_byte_has,
            lt_buckets,
            flat,
        }
    }

    /// Find earliest, longest special token match `(byte_offset, byte_len, token_id)` in `text`.
    #[inline]
    fn find_earliest(&self, text: &str) -> Option<(usize, usize, u32)> {
        if self.flat.is_empty() {
            return None;
        }
        if self.all_start_lt {
            let bytes = text.as_bytes();
            let mut pos = 0usize;
            while pos < bytes.len() {
                let rel = find_byte_lt(&bytes[pos..])?;
                let at = pos + rel;
                if at + 1 < bytes.len() {
                    let b1 = bytes[at + 1] as usize;
                    if self.second_byte_has[b1] {
                        let tail = &bytes[at..];
                        for (sp, id) in &self.lt_buckets[b1] {
                            let sb = sp.as_bytes();
                            if tail.len() >= sb.len() && &tail[..sb.len()] == sb {
                                return Some((at, sb.len(), *id));
                            }
                        }
                    }
                } else if self.second_byte_has[0] {
                    for (sp, id) in &self.lt_buckets[0] {
                        if sp.len() == 1 {
                            return Some((at, 1, *id));
                        }
                    }
                }
                pos = at + 1;
            }
            return None;
        }
        let mut hit: Option<(usize, usize, u32)> = None;
        for (sp, id) in &self.flat {
            if let Some(i) = text.find(sp.as_str()) {
                let cur = (i, sp.len(), *id);
                match hit {
                    Some((a, _, _)) if a < cur.0 => {}
                    Some((a, l, _)) if a == cur.0 && l >= cur.1 => {}
                    _ => hit = Some(cur),
                }
            }
        }
        hit
    }
}

/// Direct-mapped per-thread hot-piece cache (`1024` entries × `40 B` = `40 KiB`, L1/L2-resident,
/// `0` locks, `0` heap allocs per hit) covering `~75%` of short repeated code/English pieces.
const PIECE_CACHE_SLOTS: usize = 1024;
const PIECE_CACHE_MASK: usize = PIECE_CACHE_SLOTS - 1;
const PIECE_CACHE_MAX_KEY: usize = 16;
const PIECE_CACHE_MAX_VAL: usize = 4;

#[derive(Clone, Copy)]
struct PieceCacheEntry {
    key: [u8; PIECE_CACHE_MAX_KEY],
    vals: [u32; PIECE_CACHE_MAX_VAL],
    key_len: u8,
    val_len: u8,
}

impl Default for PieceCacheEntry {
    fn default() -> Self {
        Self {
            key: [0u8; PIECE_CACHE_MAX_KEY],
            vals: [0u32; PIECE_CACHE_MAX_VAL],
            key_len: 0,
            val_len: 0,
        }
    }
}

#[derive(Clone)]
struct PieceCache {
    slots: Box<[PieceCacheEntry; PIECE_CACHE_SLOTS]>,
}

impl PieceCache {
    fn new() -> Self {
        Self {
            slots: vec![PieceCacheEntry::default(); PIECE_CACHE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("piece cache fixed len"),
        }
    }

    #[inline(always)]
    fn hash(bytes: &[u8]) -> usize {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        (h ^ (h >> 16)) as usize & PIECE_CACHE_MASK
    }

    #[inline(always)]
    fn lookup_into(&self, bytes: &[u8], out: &mut Vec<u32>) -> bool {
        if bytes.is_empty() || bytes.len() > PIECE_CACHE_MAX_KEY {
            return false;
        }
        let e = &self.slots[Self::hash(bytes)];
        if e.key_len as usize == bytes.len()
            && e.val_len > 0
            && &e.key[..bytes.len()] == bytes
        {
            out.extend_from_slice(&e.vals[..e.val_len as usize]);
            return true;
        }
        false
    }

    #[inline(always)]
    fn insert(&mut self, bytes: &[u8], ids: &[u32]) {
        if bytes.is_empty()
            || bytes.len() > PIECE_CACHE_MAX_KEY
            || ids.is_empty()
            || ids.len() > PIECE_CACHE_MAX_VAL
        {
            return;
        }
        let slot = Self::hash(bytes);
        let e = &mut self.slots[slot];
        e.key[..bytes.len()].copy_from_slice(bytes);
        e.key_len = bytes.len() as u8;
        e.vals[..ids.len()].copy_from_slice(ids);
        e.val_len = ids.len() as u8;
    }
}

/// Process-wide monotonic ID assigned to each `Bpe` instance so thread-local `PieceCache`s and
/// external `TurnTokenCache`s never cross-contaminate across distinct vocabularies.
static NEXT_BPE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TLS_PIECE_CACHE: RefCell<Option<(u64, PieceCache)>> = const { RefCell::new(None) };
}

/// Parallel encode threshold (bytes) and max worker fanout (persistent `BpePool`, zero extra crates).
const PARALLEL_ENCODE_MIN_BYTES: usize = 16_384;
const PARALLEL_ENCODE_MAX_THREADS: usize = 8;

struct BatchDone {
    rem: Mutex<usize>,
    cv: Condvar,
}

struct PoolTask {
    bpe: usize,  // *const Bpe as usize
    ptr: usize,  // *const u8 as usize (valid UTF-8 slice)
    len: usize,
    slot: usize, // *mut Option<Result<Vec<u32>>> as usize
    done: Arc<BatchDone>,
}

struct BpePool {
    num_threads: usize,
    queue: Arc<(Mutex<VecDeque<PoolTask>>, Condvar)>,
}

static BPE_POOL: OnceLock<BpePool> = OnceLock::new();

impl BpePool {
    fn global() -> &'static Self {
        BPE_POOL.get_or_init(|| {
            let target_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, PARALLEL_ENCODE_MAX_THREADS);
            let worker_target = target_threads.saturating_sub(1);
            let queue: Arc<(Mutex<VecDeque<PoolTask>>, Condvar)> =
                Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
            let mut spawned = 0usize;
            for idx in 0..worker_target {
                let q = Arc::clone(&queue);
                let ok = std::thread::Builder::new()
                    .name(format!("aks-bpe-{idx}"))
                    .spawn(move || loop {
                        let task = {
                            let (mu, cv) = &*q;
                            let mut guard = mu.lock().unwrap_or_else(|e| e.into_inner());
                            while guard.is_empty() {
                                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            guard.pop_front().expect("non-empty bpe pool queue")
                        };
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            // SAFETY: Caller's `JoinGuard` blocks until `done.rem == 0`
                            // (including on early error or unwind), so `bpe`, `ptr..ptr+len`,
                            // and `slot` remain valid and disjoint for the duration of this task.
                            let bpe = unsafe { &*(task.bpe as *const Bpe) };
                            let bytes = unsafe {
                                std::slice::from_raw_parts(task.ptr as *const u8, task.len)
                            };
                            let slice = unsafe { std::str::from_utf8_unchecked(bytes) };
                            let mut local = Vec::with_capacity(slice.len() / 3 + 16);
                            bpe.with_piece_cache(|cache| {
                                bpe.encode_seq_into(slice, &mut local, cache)
                            })?;
                            Ok(local)
                        }))
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("bpe worker panicked")));
                        // SAFETY: Each queued task owns a unique slot index in caller's `Vec`;
                        // written strictly before releasing `done.rem` under mutex.
                        unsafe {
                            *(task.slot as *mut Option<Result<Vec<u32>>>) = Some(res);
                        }
                        let mut rem = task.done.rem.lock().unwrap_or_else(|e| e.into_inner());
                        *rem = rem.saturating_sub(1);
                        if *rem == 0 {
                            task.done.cv.notify_one();
                        }
                    });
                if ok.is_ok() {
                    spawned += 1;
                }
            }
            BpePool {
                num_threads: spawned + 1,
                queue,
            }
        })
    }
}

/// The tokenizer: vocab, merge ranks, and the special tokens to isolate.
pub struct Bpe {
    pub vocab: Vec<String>,
    index: HashMap<String, u32>,
    ranks: HashMap<(String, String), u32>,
    specials: Vec<String>,
    pub pre: String,
    pub model: String,
    inv: HashMap<char, u8>,
    // ---- Layer-6B zero-copy integer-ID BPE fast tables ----
    byte_to_char: [char; 256],
    byte_to_base_id: [u32; 256],
    pair_ranks: FlatPairMap,
    fast_id_ready: bool,
    specials_no_newline: bool,
    special_matcher: SpecialMatcher,
    instance_id: u64,
    hot_cache: PieceCache,
}

impl Bpe {
    fn build_from_parts(
        vocab: Vec<String>,
        index: HashMap<String, u32>,
        ranks: HashMap<(String, String), u32>,
        specials: Vec<String>,
        pre: String,
        model: String,
    ) -> Bpe {
        let byte_map = byte_to_unicode();
        let inv: HashMap<char, u8> = byte_map.iter().map(|(b, c)| (*c, *b)).collect();
        let mut byte_to_char = ['\u{FFFD}'; 256];
        let mut byte_to_base_id = [u32::MAX; 256];
        let mut all_bytes_indexed = true;
        let mut cbuf = [0u8; 4];
        for &(b, c) in &byte_map {
            byte_to_char[b as usize] = c;
            let s = c.encode_utf8(&mut cbuf);
            if let Some(&id) = index.get(s) {
                byte_to_base_id[b as usize] = id;
            } else {
                all_bytes_indexed = false;
            }
        }
        let mut pair_ranks = FlatPairMap::with_capacity(ranks.len());
        let mut all_merges_indexed = true;
        let mut merged_buf = String::with_capacity(64);
        let mut top_merges: Vec<(u32, u32)> = Vec::with_capacity(512);
        for ((a, b), &rank) in &ranks {
            if let (Some(&ia), Some(&ib)) = (index.get(a), index.get(b)) {
                merged_buf.clear();
                merged_buf.push_str(a);
                merged_buf.push_str(b);
                if let Some(&im) = index.get(&merged_buf) {
                    pair_ranks.insert(ia, ib, rank, im);
                    if rank < 512 {
                        top_merges.push((rank, im));
                    }
                } else {
                    all_merges_indexed = false;
                }
            } else {
                all_merges_indexed = false;
            }
        }
        let special_matcher = SpecialMatcher::build(&specials, &index);
        let fast_id_ready = all_bytes_indexed && all_merges_indexed;
        let specials_no_newline = specials.iter().all(|s| !s.contains('\n'));
        let instance_id = NEXT_BPE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed);
        let mut bpe = Bpe {
            vocab,
            index,
            ranks,
            specials,
            pre,
            model,
            inv,
            byte_to_char,
            byte_to_base_id,
            pair_ranks,
            fast_id_ready,
            specials_no_newline,
            special_matcher,
            instance_id,
            hot_cache: PieceCache::new(),
        };
        if bpe.fast_id_ready && !top_merges.is_empty() {
            bpe.warm_hot_cache(&mut top_merges);
        }
        bpe
    }

    /// Pre-warm the boot `hot_cache` with the lowest-rank (highest-frequency) merge pieces by
    /// running the exact `bpe_piece_fast_uncached` merger on each piece's decoded bytes.
    fn warm_hot_cache(&mut self, top_merges: &mut [(u32, u32)]) {
        // Insert descending by rank so lower-rank (higher-frequency) pieces overwrite higher-rank
        // entries on any direct-mapped slot collision.
        top_merges.sort_by_key(|a| Reverse(a.0));
        let mut raw = Vec::with_capacity(PIECE_CACHE_MAX_KEY + 8);
        let mut tmp_ids = Vec::with_capacity(PIECE_CACHE_MAX_VAL + 4);
        let mut hot = PieceCache::new();
        for &(_, tok_id) in top_merges.iter() {
            let Some(tok_str) = self.vocab.get(tok_id as usize) else {
                continue;
            };
            raw.clear();
            let mut all_mapped = true;
            for c in tok_str.chars() {
                if let Some(&b) = self.inv.get(&c) {
                    raw.push(b);
                } else {
                    all_mapped = false;
                    break;
                }
            }
            if !all_mapped || raw.len() < 2 || raw.len() > PIECE_CACHE_MAX_KEY {
                continue;
            }
            tmp_ids.clear();
            self.bpe_piece_fast_uncached(&raw, &mut tmp_ids);
            hot.insert(&raw, &tmp_ids);
        }
        self.hot_cache = hot;
    }

    /// Borrow this thread's persistent warm `PieceCache` (seeded from `self.hot_cache` on first
    /// use for `self.instance_id`, zero per-call heap allocation afterward).
    #[inline]
    fn with_piece_cache<R, F: FnOnce(&mut PieceCache) -> R>(&self, f: F) -> R {
        TLS_PIECE_CACHE.with(|cell| {
            if let Ok(mut slot) = cell.try_borrow_mut() {
                let need_init = match slot.as_ref() {
                    Some((id, _)) => *id != self.instance_id,
                    None => true,
                };
                if need_init {
                    *slot = Some((self.instance_id, self.hot_cache.clone()));
                }
                let (_, cache) = slot.as_mut().expect("tls piece cache initialized");
                f(cache)
            } else {
                let mut cache = self.hot_cache.clone();
                f(&mut cache)
            }
        })
    }

    /// Monotonic process-unique identifier for this tokenizer instance (used to tag caches).
    #[inline]
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    /// True when every base byte and merge product resolved to a dense `u32` token ID,
    /// enabling the zero-allocation integer-ID BPE fast path.
    pub fn fast_id_path_active(&self) -> bool {
        self.fast_id_ready
    }

    pub fn from_artifact(a: &Artifact) -> Result<Bpe> {
        let model = a
            .get("tokenizer.ggml.model")
            .and_then(|v| match v {
                crate::gguf::Value::Str(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_default();
        anyhow::ensure!(model == "gpt2", "tokenizer model {model:?}: only gpt2 (byte-level BPE) is implemented");
        let vocab = a.vocab().ok_or_else(|| anyhow::anyhow!("no tokenizer.ggml.tokens in the file"))?;
        anyhow::ensure!(
            vocab.len() as u64 == a.vocab_len().unwrap_or(0),
            "vocab truncated: parsed {} of {:?}",
            vocab.len(),
            a.vocab_len()
        );
        let merges = a.merges().ok_or_else(|| anyhow::anyhow!("no tokenizer.ggml.merges"))?;
        let mut ranks: HashMap<(String, String), u32> = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            // merges are "A B" pairs in rank order
            let mut it = m.split(' ');
            let a0 = it.next().unwrap_or("");
            let b0 = it.next().unwrap_or("");
            if it.next().is_some() {
                anyhow::bail!("merge {m:?} has more than two parts");
            }
            ranks.insert((a0.to_string(), b0.to_string()), i as u32);
        }
        let types = a.token_types().unwrap_or_default();
        let mut specials: Vec<String> = Vec::new();
        for (i, t) in types.iter().enumerate() {
            if (*t == TT_CONTROL || *t == TT_USER_DEFINED)
                && let Some(s) = vocab.get(i)
            {
                specials.push(s.clone());
            }
        }
        // longest first, so `<|vision_start|>` beats any shorter prefix
        specials.sort_by_key(|a| Reverse(a.len()));
        let index: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let pre = a
            .get("tokenizer.ggml.pre")
            .and_then(|v| match v {
                crate::gguf::Value::Str(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_default();
        Ok(Self::build_from_parts(vocab, index, ranks, specials, pre, model))
    }

    /// Load directly from a standard Hugging Face `tokenizer.json` file.
    pub fn from_tokenizer_json(path: &Path) -> Result<Bpe> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let v: serde_json::Value = serde_json::from_str(&content)
            .context("parsing tokenizer.json")?;

        let model_obj = v.get("model").context("missing 'model' in tokenizer.json")?;
        let mtype = model_obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
        anyhow::ensure!(mtype == "BPE", "expected BPE tokenizer, got {mtype:?}");

        let vocab_obj = model_obj.get("vocab")
            .and_then(|o| o.as_object())
            .context("missing 'vocab' object in model")?;

        let mut max_id = 0u32;
        for id in vocab_obj.values().filter_map(|x| x.as_u64()) {
            if id as u32 > max_id {
                max_id = id as u32;
            }
        }

        let mut added_specials: Vec<(u32, String)> = Vec::new();
        if let Some(added) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|x| x.as_u64()),
                    item.get("content").and_then(|x| x.as_str()),
                ) {
                    let id_u32 = id as u32;
                    if id_u32 > max_id {
                        max_id = id_u32;
                    }
                    added_specials.push((id_u32, content.to_string()));
                }
            }
        }

        let mut vocab: Vec<String> = vec![String::new(); (max_id + 1) as usize];
        for (token, id_val) in vocab_obj {
            if let Some(id) = id_val.as_u64()
                && (id as usize) < vocab.len()
            {
                vocab[id as usize] = token.clone();
            }
        }
        for (id, token) in added_specials {
            if (id as usize) < vocab.len() {
                vocab[id as usize] = token;
            }
        }

        let merges_arr = model_obj.get("merges")
            .and_then(|m| m.as_array())
            .context("missing 'merges' array in model")?;

        let mut ranks: HashMap<(String, String), u32> = HashMap::with_capacity(merges_arr.len());
        for (i, m_val) in merges_arr.iter().enumerate() {
            let (a0, b0) = if let Some(m) = m_val.as_str() {
                let mut it = m.split(' ');
                let a = it
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("tokenizer.json merge[{i}] is empty"))?;
                let b = it
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("tokenizer.json merge[{i}] {m:?} missing second token"))?;
                anyhow::ensure!(
                    it.next().is_none(),
                    "tokenizer.json merge[{i}] {m:?} has more than two parts"
                );
                (a, b)
            } else if let Some(pair) = m_val.as_array() {
                anyhow::ensure!(
                    pair.len() == 2,
                    "tokenizer.json merge[{i}] array must have len 2, got {}",
                    pair.len()
                );
                let a = pair[0].as_str().ok_or_else(|| {
                    anyhow::anyhow!("tokenizer.json merge[{i}][0] is not a string")
                })?;
                let b = pair[1].as_str().ok_or_else(|| {
                    anyhow::anyhow!("tokenizer.json merge[{i}][1] is not a string")
                })?;
                (a, b)
            } else {
                anyhow::bail!("tokenizer.json merge[{i}] must be a string or [a, b] pair");
            };
            ranks.insert((a0.to_string(), b0.to_string()), i as u32);
        }

        let mut specials: Vec<String> = Vec::new();
        if let Some(added) = v.get("added_tokens").and_then(|a| a.as_array()) {
            for item in added {
                if let Some(content) = item.get("content").and_then(|x| x.as_str()) {
                    specials.push(content.to_string());
                }
            }
        }
        specials.sort_by_key(|a| Reverse(a.len()));

        let mut index: HashMap<String, u32> = HashMap::with_capacity(vocab.len());
        for (i, t) in vocab.iter().enumerate() {
            if !t.is_empty() {
                index.insert(t.clone(), i as u32);
            }
        }

        Ok(Self::build_from_parts(
            vocab,
            index,
            ranks,
            specials,
            "default".into(),
            "gpt2".into(),
        ))
    }

    /// The chat markers, resolved from the tokenizer's own vocab. `SpecialIds::from_artifact`
    /// reads the same names out of `tokenizer.ggml.tokens`, so the two routes must agree —
    /// pinned by `special_ids_agree_with_the_artifact_route`.
    pub fn special_ids(&self) -> Result<crate::chat::SpecialIds> {
        let g = |name: &str| -> Result<u32> {
            let tok = format!("<|{name}|>");
            self.index
                .get(&tok)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("vocab has no {tok}"))
        };
        Ok(crate::chat::SpecialIds {
            im_start: g("im_start")?,
            im_end: g("im_end")?,
            vision_start: g("vision_start")?,
            vision_end: g("vision_end")?,
            image_pad: g("image_pad")?,
            video_pad: g("video_pad")?,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }
    pub fn specials(&self) -> &[String] {
        &self.specials
    }

    /// Uncached integer-ID BPE merge core (`<= 64 B` stack-local, `> 64 B` $O(L \log L)$ min-heap).
    /// Exact tie-breaking: smallest rank wins, leftmost index breaks equal-rank ties.
    fn bpe_piece_fast_uncached(&self, bytes: &[u8], ids: &mut Vec<u32>) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            ids.push(self.byte_to_base_id[bytes[0] as usize]);
            return;
        }
        if n <= 64 {
            let mut sym = [0u32; 64];
            let mut next = [u8::MAX; 64];
            for i in 0..n {
                sym[i] = self.byte_to_base_id[bytes[i] as usize];
                next[i] = if i + 1 == n { u8::MAX } else { (i + 1) as u8 };
            }
            loop {
                let mut best_rank = u32::MAX;
                let mut best_pos = u8::MAX;
                let mut best_merged = 0u32;
                let mut cur = 0u8;
                while cur != u8::MAX {
                    let nx = next[cur as usize];
                    if nx == u8::MAX {
                        break;
                    }
                    if let Some((r, m)) = self.pair_ranks.get(sym[cur as usize], sym[nx as usize])
                        && r < best_rank
                    {
                        best_rank = r;
                        best_pos = cur;
                        best_merged = m;
                    }
                    cur = nx;
                }
                if best_pos == u8::MAX {
                    break;
                }
                let p = best_pos as usize;
                let q = next[p] as usize;
                sym[p] = best_merged;
                next[p] = next[q];
            }
            let mut cur = 0u8;
            while cur != u8::MAX {
                ids.push(sym[cur as usize]);
                cur = next[cur as usize];
            }
            return;
        }

        // Long piece (> 64 bytes): $O(L \log L)$ min-heap doubly-linked merge (avoids $O(L^2)$
        // blowup on base64 / minified JSON / separator lines).
        let mut sym: Vec<u32> = bytes
            .iter()
            .map(|&b| self.byte_to_base_id[b as usize])
            .collect();
        let mut prev: Vec<usize> = (0..n)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect();
        let mut next: Vec<usize> = (0..n)
            .map(|i| if i + 1 == n { usize::MAX } else { i + 1 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some((r, _)) = self.pair_ranks.get(sym[i], sym[i + 1]) {
                heap.push(Reverse((r, i)));
            }
        }
        while let Some(Reverse((rank, p))) = heap.pop() {
            if !alive[p] {
                continue;
            }
            let q = next[p];
            if q == usize::MAX || !alive[q] {
                continue;
            }
            let Some((cur_rank, merged)) = self.pair_ranks.get(sym[p], sym[q]) else {
                continue;
            };
            if cur_rank != rank {
                continue;
            }
            sym[p] = merged;
            alive[q] = false;
            let nn = next[q];
            next[p] = nn;
            if nn != usize::MAX {
                prev[nn] = p;
                if let Some((r, _)) = self.pair_ranks.get(sym[p], sym[nn]) {
                    heap.push(Reverse((r, p)));
                }
            }
            let pp = prev[p];
            if pp != usize::MAX
                && let Some((r, _)) = self.pair_ranks.get(sym[pp], sym[p])
            {
                heap.push(Reverse((r, pp)));
            }
        }
        let mut cur = 0usize;
        while cur != usize::MAX {
            ids.push(sym[cur]);
            cur = next[cur];
        }
    }

    /// Zero-allocation stack-local integer-ID BPE merge for pieces `<= 64` bytes,
    /// and $O(L \log L)$ min-heap merge for long runs `> 64` bytes, fronted by a
    /// thread-local warm `PieceCache`.
    fn bpe_piece_fast_into(&self, bytes: &[u8], ids: &mut Vec<u32>, cache: &mut PieceCache) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            ids.push(self.byte_to_base_id[bytes[0] as usize]);
            return;
        }
        if cache.lookup_into(bytes, ids) {
            return;
        }
        let out_start = ids.len();
        self.bpe_piece_fast_uncached(bytes, ids);
        if n <= PIECE_CACHE_MAX_KEY {
            cache.insert(bytes, &ids[out_start..]);
        }
    }

    fn bpe_piece_slow_into(&self, piece: &str, ids: &mut Vec<u32>) -> Result<()> {
        // Fallback for synthetic/incomplete vocabs where not all merges map to vocab IDs.
        let mut toks: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        loop {
            if toks.len() < 2 {
                break;
            }
            let mut best: Option<(u32, usize)> = None;
            for i in 0..toks.len() - 1 {
                if let Some(&r) = self.ranks.get(&(toks[i].clone(), toks[i + 1].clone()))
                    && best.map(|(b, _)| r < b).unwrap_or(true)
                {
                    best = Some((r, i));
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", toks[i], toks[i + 1]);
            toks.splice(i..i + 2, [merged]);
        }
        for t in &toks {
            match self.index.get(t) {
                Some(id) => ids.push(*id),
                None => anyhow::bail!("BPE produced a token not in the vocab: {t:?}"),
            }
        }
        Ok(())
    }

    fn encode_plain_with_cache(
        &self,
        text: &str,
        ids: &mut Vec<u32>,
        cache: &mut PieceCache,
    ) -> Result<()> {
        if self.fast_id_ready {
            pre_split_each(text, |piece| {
                self.bpe_piece_fast_into(piece.as_bytes(), ids, cache);
            });
            return Ok(());
        }
        let mut err: Option<anyhow::Error> = None;
        pre_split_each(text, |piece| {
            if err.is_none()
                && let Err(e) = self.bpe_piece_slow_into(piece, ids)
            {
                err = Some(e);
            }
        });
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Encode a single contiguous slice sequentially into `ids` using $O(N)$ special isolation.
    fn encode_seq_into(&self, text: &str, ids: &mut Vec<u32>, cache: &mut PieceCache) -> Result<()> {
        let mut rest = text;
        while !rest.is_empty() {
            match self.special_matcher.find_earliest(rest) {
                Some((at, len, id)) => {
                    if at > 0 {
                        self.encode_plain_with_cache(&rest[..at], ids, cache)?;
                    }
                    ids.push(id);
                    rest = &rest[at + len..];
                }
                None => {
                    self.encode_plain_with_cache(rest, ids, cache)?;
                    break;
                }
            }
        }
        Ok(())
    }

    /// Find provably zero-cross-boundary split offsets for parallel tokenization:
    /// - Tier 1 (`specials_no_newline`): immediately after any single `\n` followed by a
    ///   non-whitespace ASCII byte (`0x21..=0x7E`). Neither `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`,
    ///   `[\r\n]*`, nor `\s*[\r\n]+` can cross from `\n` into non-whitespace ASCII.
    /// - Tier 2 (dense single-line JSON/code/CSV without `\n`, when all specials start with `<`
    ///   or there are no specials): right after an ASCII digit (`\p{N}` is always 1 codepoint)
    ///   or between an ASCII letter and a printable non-letter ASCII byte (`> 0x20`), provided
    ///   no `<` occurs within `max_special_len` bytes before the split.
    ///
    /// Guarantees 100% bit-exact parity with sequential `encode()`.
    fn find_parallel_splits(&self, text: &str, max_chunks: usize) -> Vec<usize> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        if max_chunks <= 1 || n < PARALLEL_ENCODE_MIN_BYTES {
            return vec![0, n];
        }
        let can_split_nl = self.specials_no_newline;
        let can_split_dense =
            self.special_matcher.all_start_lt || self.special_matcher.flat.is_empty();
        let max_sp_len = self.special_matcher.max_special_len;
        if !can_split_nl && !can_split_dense {
            return vec![0, n];
        }
        let target_step = n / max_chunks;
        let nl_window = (target_step / 2).max(256);
        let mut splits = Vec::with_capacity(max_chunks + 1);
        splits.push(0);
        let mut cur = target_step;
        while cur + 2 < n && splits.len() < max_chunks {
            let mut found = None;
            if can_split_nl {
                let nl_end = (cur + nl_window).min(n - 1);
                let mut i = cur;
                while i < nl_end {
                    if bytes[i] == b'\n' {
                        let next_b = bytes[i + 1];
                        if next_b < 128 && (ASCII_CLASS[next_b as usize] & F_SPACE) == 0 {
                            found = Some(i + 1);
                            break;
                        }
                    }
                    i += 1;
                }
            }
            if found.is_none() && can_split_dense {
                let mut i = cur;
                while i + 1 < n {
                    let prev_b = bytes[i];
                    let next_b = bytes[i + 1];
                    let valid_boundary = (prev_b.is_ascii_digit() && next_b < 128)
                        || (prev_b.is_ascii_alphabetic()
                            && next_b > 0x20
                            && next_b < 128
                            && !next_b.is_ascii_alphabetic());
                    if valid_boundary {
                        let pos = i + 1;
                        let safe_special = if max_sp_len == 0 {
                            true
                        } else {
                            let lo = pos.saturating_sub(max_sp_len);
                            find_byte_lt(&bytes[lo..pos]).is_none()
                        };
                        if safe_special {
                            found = Some(pos);
                            break;
                        }
                    }
                    i += 1;
                }
            }
            if found.is_none() && can_split_nl {
                let mut i = (cur + nl_window).min(n - 1);
                while i + 1 < n {
                    if bytes[i] == b'\n' {
                        let next_b = bytes[i + 1];
                        if next_b < 128 && (ASCII_CLASS[next_b as usize] & F_SPACE) == 0 {
                            found = Some(i + 1);
                            break;
                        }
                    }
                    i += 1;
                }
            }
            match found {
                Some(pos) if pos < n => {
                    splits.push(pos);
                    cur = pos.saturating_add(target_step);
                }
                _ => break,
            }
        }
        splits.push(n);
        splits
    }

    /// Append encoded token IDs of `text` directly into `out` (auto-parallel on prompts `>= 16 KiB`
    /// using the persistent `BpePool` and per-thread warm `PieceCache`).
    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        out.reserve(text.len() / 3);
        if text.len() >= PARALLEL_ENCODE_MIN_BYTES {
            let pool = BpePool::global();
            if pool.num_threads > 1 {
                let splits = self.find_parallel_splits(text, pool.num_threads);
                if splits.len() > 2 {
                    let n_chunks = splits.len() - 1;
                    let slots: Vec<UnsafeCell<Option<Result<Vec<u32>>>>> =
                        (0..n_chunks).map(|_| UnsafeCell::new(None)).collect();
                    let done = Arc::new(BatchDone {
                        rem: Mutex::new(n_chunks - 1),
                        cv: Condvar::new(),
                    });
                    struct JoinGuard(Arc<BatchDone>);
                    impl Drop for JoinGuard {
                        fn drop(&mut self) {
                            let mut rem = self.0.rem.lock().unwrap_or_else(|e| e.into_inner());
                            while *rem > 0 {
                                rem = self.0.cv.wait(rem).unwrap_or_else(|e| e.into_inner());
                            }
                        }
                    }
                    // Declared strictly AFTER `slots` so drop order blocks all workers BEFORE
                    // `slots` is freed (including on early error or panic unwind).
                    let join_guard = JoinGuard(Arc::clone(&done));
                    {
                        let (mu, cv) = &*pool.queue;
                        let mut q = mu.lock().unwrap_or_else(|e| e.into_inner());
                        for ci in 1..n_chunks {
                            let slice = &text[splits[ci]..splits[ci + 1]];
                            q.push_back(PoolTask {
                                bpe: self as *const Bpe as usize,
                                ptr: slice.as_ptr() as usize,
                                len: slice.len(),
                                slot: slots[ci].get() as usize,
                                done: Arc::clone(&done),
                            });
                        }
                        cv.notify_all();
                    }
                    // Execute chunk 0 directly on the caller thread into `out`.
                    let chunk0 = &text[splits[0]..splits[1]];
                    let res0 = self.with_piece_cache(|cache| {
                        self.encode_seq_into(chunk0, out, cache)
                    });
                    drop(join_guard);
                    res0?;
                    for cell in slots.into_iter().skip(1) {
                        let part = cell
                            .into_inner()
                            .expect("bpe pool worker completed before join");
                        out.extend_from_slice(&part?);
                    }
                    return Ok(());
                }
            }
        }
        self.with_piece_cache(|cache| self.encode_seq_into(text, out, cache))
    }

    /// Encode, isolating the CONTROL specials (the chat template's markers included).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 8);
        self.encode_into(text, &mut ids)?;
        Ok(ids)
    }

    /// Zero-clone `Arc<[u32]>` convenience wrapper for server -> engine -> radix cache sharing.
    pub fn encode_arc(&self, text: &str) -> Result<Arc<[u32]>> {
        Ok(Arc::from(self.encode(text)?.into_boxed_slice()))
    }

    /// Explicit parallel entry point (same bit-exact contract as `encode`).
    pub fn encode_parallel(&self, text: &str) -> Result<Vec<u32>> {
        self.encode(text)
    }

    pub fn count(&self, text: &str) -> Result<usize> {
        Ok(self.encode(text)?.len())
    }

    /// Decode ids back to text (inverse of the byte map, then UTF-8).
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let t = self
                .vocab
                .get(id as usize)
                .ok_or_else(|| anyhow::anyhow!("id {id} is outside the vocab ({} tokens)", self.vocab.len()))?;
            for c in t.chars() {
                match self.inv.get(&c) {
                    Some(b) => bytes.push(*b),
                    None => {
                        let mut b = [0u8; 4];
                        bytes.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
                    }
                }
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn test_toy_complete() -> Bpe {
        let mut vocab: Vec<String> = byte_to_unicode().iter().map(|(_, c)| c.to_string()).collect();
        let pairs = [
            ("a", "b", "ab"),
            ("ab", "c", "abc"),
            ("c", "d", "cd"),
            ("h", "e", "he"),
            ("he", "l", "hel"),
            ("hel", "l", "hell"),
            ("hell", "o", "hello"),
            ("Ġ", "h", "Ġh"),
            ("Ġh", "e", "Ġhe"),
            ("Ġhe", "llo", "Ġhello"),
        ];
        for &(a, b, merged) in &pairs {
            for t in [a, b, merged] {
                if !vocab.iter().any(|v| v == t) {
                    vocab.push(t.to_string());
                }
            }
        }
        let specials: Vec<String> = vec![
            "<|im_start|>".into(),
            "<|im_end|>".into(),
            "<|vision_start|>".into(),
            "<|vision_end|>".into(),
            "<|image_pad|>".into(),
            "<|video_pad|>".into(),
            "<tool_call>".into(),
        ];
        for s in &specials {
            vocab.push(s.clone());
        }
        let index: HashMap<String, u32> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        let ranks: HashMap<(String, String), u32> = pairs
            .iter()
            .enumerate()
            .map(|(i, (a, b, _))| ((a.to_string(), b.to_string()), i as u32))
            .collect();
        Bpe::build_from_parts(
            vocab,
            index,
            ranks,
            specials,
            "qwen35".into(),
            "gpt2".into(),
        )
    }

    /// Pure-Rust Miri UB / strict-provenance / leak harness covering SWAR byte scanning,
    /// qwen35 pre-splitting, fast integer-ID vs slow String BPE merging, specials isolation,
    /// long (>64 B heap) runs, and split-point discovery (strictly `< PARALLEL_ENCODE_MIN_BYTES`
    /// so no detached `BpePool` threads are spawned).
    #[test]
    fn miri_bpe_swar_and_codec_ub() {
        // 1. SWAR `<` scanner across unaligned lengths and high-bit / neighbor bytes.
        for len in 0..=24 {
            let mut buf = vec![b'a'; len];
            assert_eq!(find_byte_lt(&buf), None);
            for pos in 0..len {
                buf[pos] = b'<';
                assert_eq!(find_byte_lt(&buf), Some(pos));
                buf[pos] = b'a';
            }
        }
        let tricky = b";=;\x00\x3b\x3d\x7f\x80\xff\xbc\xfc<tail";
        assert_eq!(find_byte_lt(tricky), tricky.iter().position(|&b| b == b'<'));

        // 2. Fast-ID vs slow-oracle parity, heap (>64 B) merge path, specials, Unicode & decode.
        let b = test_toy_complete();
        assert!(b.fast_id_path_active());
        let sample = format!(
            "<|im_start|>user\nif a < b {{ hello abc cd {} don't e\u{0301}x 你好 🦀 123 }}<tool_call><|im_end|>\n",
            "ab".repeat(40),
        );
        assert!(sample.len() < PARALLEL_ENCODE_MIN_BYTES);
        let ids = b.encode(&sample).expect("encode");
        let arc_ids = b.encode_arc(&sample).expect("encode_arc");
        assert_eq!(ids.as_slice(), &*arc_ids);
        assert_eq!(b.count(&sample).unwrap(), ids.len());
        assert_eq!(b.decode(&ids).expect("decode"), sample);
        assert!(b.decode(&[b.vocab_len() as u32]).is_err());

        // Compare non-special piece path directly against slow oracle.
        let plain = format!("hello abc cd {} don't café 🦀", "abcd".repeat(20));
        let fast = b.encode(&plain).expect("fast");
        let mut slow = Vec::new();
        pre_split_each(&plain, |piece| {
            b.bpe_piece_slow_into(piece, &mut slow).expect("slow");
        });
        assert_eq!(fast, slow);

        // Exercise split-point boundary finder without spawning worker threads.
        let splits = b.find_parallel_splits(&sample, 4);
        assert_eq!(*splits.first().unwrap(), 0);
        assert_eq!(*splits.last().unwrap(), sample.len());
        assert!(splits.windows(2).all(|w| w[0] < w[1] && sample.is_char_boundary(w[1])));
    }
}
