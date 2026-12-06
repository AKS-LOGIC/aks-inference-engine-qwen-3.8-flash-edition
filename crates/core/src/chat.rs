//! Chat-template rendering for the multimodal path (GV: "chat-template image-token wiring").
//!
//! Every rule here is transcribed from the model's own `tokenizer.chat_template` (8,952
//! bytes, 170 lines, read out of the local shard by `aks-bench --bin chat-tail`), with the
//! template's line numbers cited in comments so a reviewer can diff the two. The special
//! token ids are resolved from `tokenizer.ggml.tokens` in the same file — not assumed:
//! `<|image_pad|>` = 248056, which independently equals `qwen4exp.ple.image_token_id`, and
//! `<|im_end|>` = 248046 = `tokenizer.ggml.eos_token_id`.
//!
//! **Ported** (template lines 64-77, 102-114, 120-157): the `# Tools` system prelude with
//! its call-format instructions, the `tool` response role (folded into one `user` turn as
//! `tool_response` blocks), and the assistant `tool_calls` branch — which
//! `prompt.rs:293-326` pre-translates into that same XML before `render` is ever called,
//! so the `ensure!` in the assistant arm below guards hand-built `Message`s (the bench
//! bins, `main.rs`), not API traffic.
//!
//! **Refused rather than approximated:** a request that declares tools but hands this
//! module none it can read (`tools: true, tools_json: None`), and an assistant
//! `Message` whose `tool_calls` flag is set without a pre-translation. A silently
//! partial prompt is worse than a loud gap.

use crate::gguf::Artifact;
use crate::prompt::{Message, Part};
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// `<|im_start|>system\n` + the xhigh instructions, verbatim from template lines 51-53.
pub const REASONING_XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
/// The low-effort string, verbatim from template line 57.
pub const REASONING_LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpecialIds {
    pub im_start: u32,
    pub im_end: u32,
    pub vision_start: u32,
    pub vision_end: u32,
    pub image_pad: u32,
    pub video_pad: u32,
}

impl SpecialIds {
    /// Resolve the markers from the file's vocab. Every id is looked up, so a renamed
    /// tokenizer fails loudly.
    pub fn from_artifact(a: &Artifact) -> Result<SpecialIds> {
        let get = |name: &str| -> Result<u32> {
            let tok = format!("<|{name}|>");
            a.vocab_index(&tok)
                .ok_or_else(|| anyhow::anyhow!("{} not found in tokenizer.ggml.tokens", tok))
        };
        Ok(SpecialIds {
            im_start: get("im_start")?,
            im_end: get("im_end")?,
            vision_start: get("vision_start")?,
            vision_end: get("vision_end")?,
            image_pad: get("image_pad")?,
            video_pad: get("video_pad")?,
        })
    }
    /// Stop ids the file declares: `tokenizer.ggml.eos_token_id` (= im_end) plus the PLE's
    /// own `qwen4exp.ple.eos_token_id` when it differs — the file lists two.
    pub fn stop_ids(&self, a: &Artifact) -> Vec<u32> {
        let mut v = vec![self.im_end];
        for k in ["qwen4exp.ple.eos_token_id", "tokenizer.ggml.eos_token_id"] {
            if let Some(n) = a.get(k).and_then(|x| match x {
                crate::gguf::Value::Num(n) => Some(*n as u32),
                _ => None,
            }) && !v.contains(&n)
            {
                v.push(n);
            }
        }
        v
    }
}

#[derive(Debug, Clone)]
pub struct RenderOpts {
    pub add_generation_prompt: bool,
    pub add_vision_id: bool,
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
    /// `None` means the caller did not set it; the template defaults to xhigh when thinking
    /// is on (lines 47-58).
    pub reasoning_effort: Option<String>,
    /// True when the request carries a `tools` array: `tools: true` with
    /// `tools_json: None` is the refused "declared but unreadable" case (see the module
    /// doc). A caller that must NOT put tools in front of the model — the API's
    /// `tool_choice: "none"` law — passes `tools: false, tools_json: None` and gets the
    /// plain prompt, which is the whole of what that law can mean at template level.
    pub tools: bool,
    /// Explicit tool schemas to render into the Qwen # Tools block.
    pub tools_json: Option<Vec<serde_json::Value>>,
    /// P9-b: the request's `parallel_tool_calls` law. `true` (OpenAI's own default) keeps
    /// the prelude as the checkpoint wrote it; `false` adds the one-call instruction to the
    /// `<IMPORTANT>` list, so the model is TOLD the limit as well as gated by it
    /// (`server.rs::StreamCollector::tool_call_rejection` is the enforcement half).
    pub parallel_tool_calls: bool,
}

impl Default for RenderOpts {
    fn default() -> Self {
        RenderOpts {
            add_generation_prompt: true,
            add_vision_id: false,
            enable_thinking: true,
            preserve_thinking: true,
            reasoning_effort: None,
            tools: false,
            tools_json: None,
            parallel_tool_calls: true,
        }
    }
}

impl RenderOpts {
    /// Effective thinking switch: `enable_thinking` unless `reasoning_effort` explicitly
    /// disables thinking via `"none"` or `"off"`.
    #[inline]
    pub fn effective_enable_thinking(&self) -> bool {
        self.enable_thinking && !matches!(self.reasoning_effort.as_deref(), Some("none" | "off"))
    }

    /// The `reasoning_instructions` string the template builds (lines 47-58), extended
    /// to honor flexible per-request harness `reasoning_effort` levels dynamically.
    pub fn reasoning_instructions(&self) -> Result<&'static str> {
        if !self.effective_enable_thinking() {
            return Ok("");
        }
        match self.reasoning_effort.as_deref().unwrap_or("xhigh") {
            "xhigh" | "high" | "max" => Ok(REASONING_XHIGH),
            "low" | "minimal" => Ok(REASONING_LOW),
            "medium" => Ok(""),
            "none" | "off" => Ok(""),
            other => anyhow::bail!(
                "Unexpected reasoning effort {other}. Supported types are xhigh (default), high, max, medium, low, minimal, none, and off."
            ),
        }
    }
}

const VISION_IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VISION_VIDEO: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// `render_content` (template lines 4-36). `count_vision` gates the Picture/Video numbering;
/// the main loop calls it with true, the system prelude with false (lines 66, 102).
pub fn render_content(m: &Message, count_vision: bool, is_system: bool, add_vision_id: bool, image_n: &mut usize, video_n: &mut usize) -> Result<String> {
    let mut out = String::new();
    for p in &m.parts {
        match p {
            Part::Text(s) => out.push_str(s),
            Part::Image { media, .. } => {
                if is_system {
                    anyhow::bail!("System message cannot contain images.");
                }
                if media.as_str() == "video/mp4" || media.as_str() == "video/webm" {
                    // V3: the video markers exist in the template; the frame path is not built
                    anyhow::bail!("video input is not implemented (V3); the template marker is {VISION_VIDEO}");
                }
                if count_vision {
                    *image_n += 1;
                }
                if add_vision_id {
                    out.push_str(&format!("Picture {}: ", *image_n));
                }
                out.push_str(VISION_IMAGE);
            }
            Part::Video => {
                if is_system {
                    anyhow::bail!("System message cannot contain videos.");
                }
                if count_vision {
                    *video_n += 1;
                }
                if add_vision_id {
                    out.push_str(&format!("Video {}: ", *video_n));
                }
                out.push_str(VISION_VIDEO);
            }
        }
    }
    Ok(out)
}

/// Render the conversation exactly as the template does for the supported subset.
/// Delegates to [`render_turn_segments`] (which is byte-for-byte identical when concatenated)
/// so there is one authoritative template implementation.
pub fn render(messages: &[Message], o: &RenderOpts) -> Result<String> {
    Ok(render_turn_segments(messages, o)?.concat())
}

/// Render the conversation into `<|im_start|>...<|im_end|>\n` special-token-delimited turn
/// segments (folding consecutive `tool` turns into one `user` segment, plus optional system
/// prelude and generation prompt). Concatenating the returned segments is byte-for-byte
/// identical to `render(messages, o)`.
///
/// Theorem (`L6-T1` BPE boundary invariance): every non-final segment begins with `<|im_start|>`
/// and ends with `<|im_end|>\n`, and the next segment begins with `<|im_start|>`. Because
/// `expand_ids` isolates `<|im_start|>` and `<|im_end|>` before calling `bpe.encode_into`, the
/// trailing `\n` is always encoded standalone and no pre-split piece or BPE merge can ever cross
/// a segment boundary — guaranteeing 0-diff token-for-token equality with `expand_ids(&render(..))`.
pub fn render_turn_segments(messages: &[Message], o: &RenderOpts) -> Result<Vec<String>> {
    if messages.is_empty() {
        anyhow::bail!("No messages provided.");
    }
    if o.tools && o.tools_json.is_none() {
        anyhow::bail!(
            "the template's tool-call branch (lines 64-96, 120-157) is not ported in AKS; \
             refusing to render a tools request rather than emit a partial prompt"
        );
    }
    let ri = o.reasoning_instructions()?;
    let is_system_first = matches!(messages[0].role.as_str(), "system" | "developer");
    let has_tools = o.tools_json.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    anyhow::ensure!(
        messages[1..]
            .iter()
            .all(|m| !matches!(m.role.as_str(), "system" | "developer")),
        "System message must be at the beginning."
    );

    let mut segments: Vec<String> = Vec::with_capacity(messages.len() + 2);

    if has_tools {
        let tools = o.tools_json.as_ref().unwrap();
        let mut tools_block = String::from("# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for tool in tools {
            tools_block.push('\n');
            tools_block.push_str(&tool.to_string());
        }
        tools_block.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls");
        if !o.parallel_tool_calls {
            tools_block.push_str("\n- Make AT MOST ONE function call in this response; do not emit a second <tool_call> block");
        }
        tools_block.push_str("\n</IMPORTANT>");

        let mut sys_text = String::new();
        if !ri.is_empty() {
            sys_text.push_str(ri);
            sys_text.push_str("\n\n");
        }
        sys_text.push_str(&tools_block);

        if is_system_first {
            let (mut im, mut vd) = (0usize, 0usize);
            let content = render_content(&messages[0], false, true, o.add_vision_id, &mut im, &mut vd)?
                .trim()
                .to_string();
            if !content.is_empty() {
                sys_text.push_str("\n\n");
                sys_text.push_str(&content);
            }
        }
        segments.push(format!("<|im_start|>system\n{sys_text}<|im_end|>\n"));
    } else if is_system_first {
        let (mut im, mut vd) = (0usize, 0usize);
        let content = render_content(&messages[0], false, true, o.add_vision_id, &mut im, &mut vd)?
            .trim()
            .to_string();
        if !content.is_empty() {
            let pre = if ri.is_empty() { String::new() } else { format!("{ri}\n\n") };
            segments.push(format!("<|im_start|>system\n{pre}{content}<|im_end|>\n"));
        } else if !ri.is_empty() {
            segments.push(format!("<|im_start|>system\n{ri}<|im_end|>\n"));
        }
    } else if !ri.is_empty() {
        segments.push(format!("<|im_start|>system\n{ri}<|im_end|>\n"));
    }

    let mut image_n = 0usize;
    let mut video_n = 0usize;
    let last_query_idx = if o.preserve_thinking {
        0
    } else {
        last_query_index(messages)?
    };
    let mut i = 0usize;
    while i < messages.len() {
        let m = &messages[i];
        match m.role.as_str() {
            "system" | "developer" => {
                anyhow::ensure!(i == 0, "System message must be at the beginning.");
                i += 1;
            }
            "user" => {
                let c = render_content(m, true, false, o.add_vision_id, &mut image_n, &mut video_n)?
                    .trim()
                    .to_string();
                segments.push(format!("<|im_start|>user\n{c}<|im_end|>\n"));
                i += 1;
            }
            "assistant" => {
                anyhow::ensure!(!m.tool_calls, "the template's tool_calls branch is not ported");
                let c = render_content(m, true, false, o.add_vision_id, &mut image_n, &mut video_n)?
                    .trim()
                    .to_string();
                let rc = m.reasoning_content.as_deref().unwrap_or("").trim();
                if (o.preserve_thinking || (i > 0 && i > last_query_idx))
                    && (o.effective_enable_thinking() || !rc.is_empty())
                {
                    segments.push(format!(
                        "<|im_start|>assistant\n<think>\n{rc}\n</think>\n\n{c}<|im_end|>\n"
                    ));
                } else {
                    segments.push(format!("<|im_start|>assistant\n{c}<|im_end|>\n"));
                }
                i += 1;
            }
            "tool" => {
                if i == 0 {
                    anyhow::bail!("the template's tool_response branch cannot begin a conversation");
                }
                let mut seg = String::from("<|im_start|>user");
                while i < messages.len() && messages[i].role == "tool" {
                    let c = render_content(
                        &messages[i],
                        true,
                        false,
                        o.add_vision_id,
                        &mut image_n,
                        &mut video_n,
                    )?
                    .trim()
                    .to_string();
                    seg.push_str("\n<tool_response>\n");
                    seg.push_str(&c);
                    seg.push_str("\n</tool_response>");
                    i += 1;
                }
                seg.push_str("<|im_end|>\n");
                segments.push(seg);
            }
            other => anyhow::bail!("Unexpected message role: {other}."),
        }
    }

    if o.add_generation_prompt {
        if !o.effective_enable_thinking() {
            segments.push("<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string());
        } else {
            segments.push("<|im_start|>assistant\n<think>\n".to_string());
        }
    }
    Ok(segments)
}

/// The template tracks `last_query_index` (lines 88-100): assistant turns after the last
/// genuine user query keep their thinking; earlier ones do not, unless preserve_thinking.
fn last_query_index(messages: &[Message]) -> Result<usize> {
    let mut last_query_idx = messages.len().saturating_sub(1);
    for (idx, m) in messages.iter().enumerate().rev() {
        if m.role == "user" {
            let mut im = 0usize;
            let mut vd = 0usize;
            let rendered = render_content(m, false, false, false, &mut im, &mut vd)?;
            let trimmed = rendered.trim();
            let is_tool_resp =
                trimmed.starts_with("<tool_response>") && trimmed.ends_with("</tool_response>");
            if !is_tool_resp {
                last_query_idx = idx;
                break;
            }
        }
    }
    Ok(last_query_idx)
}

/// Turn the rendered string into token ids: the markers become their vocab ids, and each
/// `<|image_pad|>` expands to `tokens_per_image[k]` copies of the pad id, in order.
/// Expand a rendered prompt into an id stream. With a tokenizer, the literal runs become real
/// ids; without one, each run is recorded as a single `u32::MAX` gap for the caller to fill.
/// The shape of the stream — marker ids and pad runs — is identical either way.
pub fn expand_ids(
    text: &str,
    sp: &SpecialIds,
    tokens_per_image: &[usize],
    tok: Option<&crate::bpe::Bpe>,
) -> Result<Vec<u32>> {
    let img_pad_total: usize = tokens_per_image.iter().copied().sum();
    let est = if tok.is_some() {
        (text.len() / 3).saturating_add(img_pad_total).saturating_add(16)
    } else {
        img_pad_total.saturating_add(32)
    };
    let mut ids = Vec::with_capacity(est);
    let mut imgs = 0usize;
    let mut rest = text;

    const KNOWN_MARKERS: [&str; 6] = [
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ];

    while let Some(i) = rest.find("<|") {
        let after = &rest[i..];
        let mut matched_marker = None;
        for &m in &KNOWN_MARKERS {
            if after.starts_with(m) {
                matched_marker = Some(m);
                break;
            }
        }

        if let Some(marker) = matched_marker {
            let lit = &rest[..i];
            if !lit.is_empty() {
                match tok {
                    Some(b) => b.encode_into(lit, &mut ids)?,
                    None => ids.push(u32::MAX),
                }
            }
            match marker {
                "<|im_start|>" => ids.push(sp.im_start),
                "<|im_end|>" => ids.push(sp.im_end),
                "<|vision_start|>" => ids.push(sp.vision_start),
                "<|vision_end|>" => ids.push(sp.vision_end),
                "<|video_pad|>" => ids.push(sp.video_pad),
                "<|image_pad|>" => {
                    if let Some(&n) = tokens_per_image.get(imgs) {
                        ids.resize(ids.len() + n, sp.image_pad);
                        imgs += 1;
                    } else if let Some(b) = tok {
                        b.encode_into("<|image_pad|>", &mut ids)?;
                    } else {
                        anyhow::bail!("image {imgs} has no token count (images rendered: {})", tokens_per_image.len());
                    }
                }
                _ => unreachable!(),
            }
            rest = &after[marker.len()..];
        } else {
            // Not a known control marker; encode up to and including "<|" as normal text
            let chunk_end = i + 2;
            let lit = &rest[..chunk_end];
            match tok {
                Some(b) => b.encode_into(lit, &mut ids)?,
                None => ids.push(u32::MAX),
            }
            rest = &rest[chunk_end..];
        }
    }

    if !rest.is_empty() {
        match tok {
            Some(b) => b.encode_into(rest, &mut ids)?,
            None => ids.push(u32::MAX),
        }
    }
    Ok(ids)
}

/// Zero-clone `Arc<[u32]>` wrapper around `expand_ids` for direct server -> radix-cache handoff.
pub fn expand_ids_arc(
    text: &str,
    sp: &SpecialIds,
    tokens_per_image: &[usize],
    tok: Option<&crate::bpe::Bpe>,
) -> Result<Arc<[u32]>> {
    Ok(Arc::from(expand_ids(text, sp, tokens_per_image, tok)?.into_boxed_slice()))
}

/// Render chat messages and expand directly into a shared `Arc<[u32]>` token buffer.
pub fn render_and_expand_arc(
    messages: &[Message],
    opts: &RenderOpts,
    sp: &SpecialIds,
    tokens_per_image: &[usize],
    tok: Option<&crate::bpe::Bpe>,
) -> Result<(String, Arc<[u32]>)> {
    let rendered = render(messages, opts)?;
    let ids = expand_ids_arc(&rendered, sp, tokens_per_image, tok)?;
    Ok((rendered, ids))
}

/// Default `TurnTokenCache` capacity (`4,096` distinct turn segments, `64 MiB` byte cap).
pub const TURN_CACHE_DEFAULT_MAX_ENTRIES: usize = 4_096;
pub const TURN_CACHE_DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn hash_turn_key(bpe_id: u64, sp: &SpecialIds, seg_counts: &[usize], segment: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&bpe_id.to_le_bytes());
    mix(&sp.im_start.to_le_bytes());
    mix(&sp.im_end.to_le_bytes());
    mix(&sp.vision_start.to_le_bytes());
    mix(&sp.vision_end.to_le_bytes());
    mix(&sp.image_pad.to_le_bytes());
    mix(&sp.video_pad.to_le_bytes());
    mix(&(seg_counts.len() as u64).to_le_bytes());
    for &c in seg_counts {
        mix(&(c as u64).to_le_bytes());
    }
    mix(&(segment.len() as u64).to_le_bytes());
    mix(segment.as_bytes());
    h
}

struct TurnCacheEntry {
    bpe_id: u64,
    sp: SpecialIds,
    seg_image_counts: Vec<usize>,
    segment: String,
    ids: Arc<[u32]>,
    approx_bytes: usize,
}

struct TurnTokenCacheInner {
    buckets: HashMap<u64, Vec<u64>>,
    entries: HashMap<u64, TurnCacheEntry>,
    order: VecDeque<(u64, u64)>, // (entry_id, hash)
    next_id: u64,
    total_bytes: usize,
}

/// Thread-safe, bounded, collision-free per-turn BPE token cache (`L6-T1`).
///
/// Maps special-token-delimited rendered turn segments (`<|im_start|>...<|im_end|>\n` plus
/// generation prompt) along with `(bpe_instance_id, SpecialIds, seg_image_counts)` to their
/// pre-expanded `Arc<[u32]>` token IDs. Verifies exact byte-for-byte equality on every lookup,
/// guaranteeing `0`-diff bit-identical output against full `expand_ids(&render(..))`.
pub struct TurnTokenCache {
    inner: Mutex<TurnTokenCacheInner>,
    max_entries: usize,
    max_bytes: usize,
    hits: AtomicU64,
    misses: AtomicU64,
    reused_tokens: AtomicU64,
}

impl Default for TurnTokenCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TurnTokenCache {
    /// Construct a cache with default limits (`4,096` entries, `64 MiB`).
    pub fn new() -> Self {
        Self::with_limits(TURN_CACHE_DEFAULT_MAX_ENTRIES, TURN_CACHE_DEFAULT_MAX_BYTES)
    }

    /// Construct a cache with custom `(max_entries, max_bytes)` eviction ceilings.
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            inner: Mutex::new(TurnTokenCacheInner {
                buckets: HashMap::new(),
                entries: HashMap::new(),
                order: VecDeque::new(),
                next_id: 1,
                total_bytes: 0,
            }),
            max_entries,
            max_bytes,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            reused_tokens: AtomicU64::new(0),
        }
    }

    fn get(
        &self,
        bpe_id: u64,
        sp: &SpecialIds,
        seg_counts: &[usize],
        segment: &str,
    ) -> Option<Arc<[u32]>> {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return None;
        }
        let h = hash_turn_key(bpe_id, sp, seg_counts, segment);
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let bucket = guard.buckets.get(&h)?;
        for &eid in bucket {
            if let Some(e) = guard.entries.get(&eid)
                && e.bpe_id == bpe_id
                && e.sp == *sp
                && e.seg_image_counts.as_slice() == seg_counts
                && e.segment == segment
            {
                return Some(Arc::clone(&e.ids));
            }
        }
        None
    }

    fn insert(
        &self,
        bpe_id: u64,
        sp: SpecialIds,
        seg_counts: &[usize],
        segment: &str,
        ids: Arc<[u32]>,
    ) {
        if self.max_entries == 0 || self.max_bytes == 0 {
            return;
        }
        let approx_bytes = segment
            .len()
            .saturating_add(ids.len().saturating_mul(4))
            .saturating_add(seg_counts.len().saturating_mul(std::mem::size_of::<usize>()))
            .saturating_add(128);
        if approx_bytes > self.max_bytes {
            return;
        }
        let h = hash_turn_key(bpe_id, &sp, seg_counts, segment);
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bucket) = guard.buckets.get(&h) {
            for &eid in bucket {
                if let Some(e) = guard.entries.get(&eid)
                    && e.bpe_id == bpe_id
                    && e.sp == sp
                    && e.seg_image_counts.as_slice() == seg_counts
                    && e.segment == segment
                {
                    return;
                }
            }
        }
        while (guard.entries.len() >= self.max_entries
            || guard.total_bytes.saturating_add(approx_bytes) > self.max_bytes)
            && !guard.order.is_empty()
        {
            if let Some((old_id, old_h)) = guard.order.pop_front() {
                if let Some(old_entry) = guard.entries.remove(&old_id) {
                    guard.total_bytes = guard.total_bytes.saturating_sub(old_entry.approx_bytes);
                }
                let remove_bucket = if let Some(b) = guard.buckets.get_mut(&old_h) {
                    b.retain(|&id| id != old_id);
                    b.is_empty()
                } else {
                    false
                };
                if remove_bucket {
                    guard.buckets.remove(&old_h);
                }
            }
        }
        let eid = guard.next_id;
        guard.next_id = guard.next_id.wrapping_add(1);
        guard.total_bytes = guard.total_bytes.saturating_add(approx_bytes);
        guard.entries.insert(
            eid,
            TurnCacheEntry {
                bpe_id,
                sp,
                seg_image_counts: seg_counts.to_vec(),
                segment: segment.to_string(),
                ids,
                approx_bytes,
            },
        );
        guard.buckets.entry(h).or_default().push(eid);
        guard.order.push_back((eid, h));
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn misses(&self) -> u64 {
        self.misses.load(Ordering::Relaxed)
    }

    pub fn reused_tokens(&self) -> u64 {
        self.reused_tokens.load(Ordering::Relaxed)
    }

    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.buckets.clear();
        guard.entries.clear();
        guard.order.clear();
        guard.total_bytes = 0;
    }
}

/// Expand special-token-delimited turn segments into a shared `Arc<[u32]>` using `TurnTokenCache`.
/// Guaranteed 0-diff bit-exact with `expand_ids(&segments.concat(), sp, tokens_per_image, Some(bpe))`.
pub fn expand_segments_cached_arc(
    segments: &[String],
    sp: &SpecialIds,
    tokens_per_image: &[usize],
    bpe: &crate::bpe::Bpe,
    cache: &TurnTokenCache,
) -> Result<Arc<[u32]>> {
    let bpe_id = bpe.instance_id();
    let mut img_cursor = 0usize;
    let mut spans: Vec<Arc<[u32]>> = Vec::with_capacity(segments.len());
    let mut total_tokens = 0usize;

    for seg in segments {
        let pad_hits = seg.matches("<|image_pad|>").count();
        let avail = tokens_per_image.len().saturating_sub(img_cursor);
        let take = pad_hits.min(avail);
        let seg_counts = &tokens_per_image[img_cursor..img_cursor + take];
        img_cursor += take;

        let ids = if let Some(cached) = cache.get(bpe_id, sp, seg_counts, seg) {
            cache.hits.fetch_add(1, Ordering::Relaxed);
            cache
                .reused_tokens
                .fetch_add(cached.len() as u64, Ordering::Relaxed);
            cached
        } else {
            cache.misses.fetch_add(1, Ordering::Relaxed);
            let encoded = expand_ids_arc(seg, sp, seg_counts, Some(bpe))?;
            cache.insert(bpe_id, *sp, seg_counts, seg, Arc::clone(&encoded));
            encoded
        };
        total_tokens = total_tokens.saturating_add(ids.len());
        spans.push(ids);
    }

    if spans.len() == 1 {
        return Ok(spans.into_iter().next().expect("single span"));
    }
    let mut flat = Vec::with_capacity(total_tokens);
    for span in &spans {
        flat.extend_from_slice(span);
    }
    Ok(Arc::from(flat.into_boxed_slice()))
}

/// Render chat messages and incrementally tokenize per turn via `TurnTokenCache`, returning
/// `(rendered_string, Arc<[u32]>)` with 100% 0-diff parity against `render_and_expand_arc`.
pub fn render_incremental_arc(
    messages: &[Message],
    opts: &RenderOpts,
    sp: &SpecialIds,
    tokens_per_image: &[usize],
    bpe: &crate::bpe::Bpe,
    cache: &TurnTokenCache,
) -> Result<(String, Arc<[u32]>)> {
    let segments = render_turn_segments(messages, opts)?;
    let ids = expand_segments_cached_arc(&segments, sp, tokens_per_image, bpe, cache)?;
    let total_bytes: usize = segments.iter().map(|s| s.len()).sum();
    let mut rendered = String::with_capacity(total_bytes);
    for seg in &segments {
        rendered.push_str(seg);
    }
    Ok((rendered, ids))
}

/// Render and incrementally tokenize directly into `Arc<[u32]>` without allocating the joined
/// rendered string (for server hot paths that only need token IDs).
pub fn render_incremental_ids_only_arc(
    messages: &[Message],
    opts: &RenderOpts,
    sp: &SpecialIds,
    tokens_per_image: &[usize],
    bpe: &crate::bpe::Bpe,
    cache: &TurnTokenCache,
) -> Result<Arc<[u32]>> {
    let segments = render_turn_segments(messages, opts)?;
    expand_segments_cached_arc(&segments, sp, tokens_per_image, bpe, cache)
}

/// The index ranges the visual tokens occupy in the id sequence.
pub fn image_spans(ids: &[u32], sp: &SpecialIds) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, &id) in ids.iter().enumerate() {
        if id == sp.image_pad && start.is_none() {
            start = Some(i);
        } else if id != sp.image_pad
            && let Some(s) = start.take()
        {
            out.push((s, i));
        }
    }
    if let Some(s) = start {
        out.push((s, ids.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::Media;

    /// Pure-Rust Miri UB / leak harness covering Qwen chat rendering, tool/thinking folding,
    /// image-pad expansion, and `TurnTokenCache` bounded LRU eviction.
    #[test]
    fn miri_chat_render_and_cache_ub() {
        let msg = |role: &str, parts: Vec<Part>| Message {
            role: role.into(),
            parts,
            reasoning_content: None,
            tool_calls: false,
        };
        let img = || Part::Image { media: Media::Jpeg, bytes: vec![0xff, 0xd8, 0xff] };
        let txt = |s: &str| Part::Text(s.to_string());

        let bpe = crate::bpe::tests::test_toy_complete();
        let sp = bpe.special_ids().expect("special_ids");
        let cache = TurnTokenCache::new();

        let tool = serde_json::json!({
            "type": "function",
            "function": { "name": "bash", "parameters": { "type": "object" } }
        });
        let opts_tools = RenderOpts {
            tools: true,
            tools_json: Some(vec![tool]),
            parallel_tool_calls: false,
            ..Default::default()
        };

        let convo = vec![
            msg("developer", vec![txt("Be concise. hello abc cd")]),
            msg("user", vec![txt("look"), img(), txt("and literal <|image_pad|>")]),
            Message {
                role: "assistant".into(),
                parts: vec![txt("<tool_call>\n<function=bash>\n</function>\n</tool_call>")],
                reasoning_content: Some("step 1".into()),
                tool_calls: false,
            },
            msg("tool", vec![txt("out_a")]),
            msg("tool", vec![txt("out_b")]),
        ];

        let (full_str, full_ids) =
            render_and_expand_arc(&convo, &opts_tools, &sp, &[4], Some(&bpe)).expect("oracle");
        let (inc_str, inc_ids) =
            render_incremental_arc(&convo, &opts_tools, &sp, &[4], &bpe, &cache)
                .expect("incremental");
        let ids_only = render_incremental_ids_only_arc(&convo, &opts_tools, &sp, &[4], &bpe, &cache)
            .expect("ids_only");
        assert_eq!(inc_str, full_str);
        assert_eq!(&*inc_ids, &*full_ids);
        assert_eq!(&*ids_only, &*full_ids);
        // One expanded 4-token image span from `img()` plus one literal 1-token `<|image_pad|>`.
        let spans = image_spans(&full_ids, &sp);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0].1 - spans[0].0, 4);
        assert_eq!(spans[1].1 - spans[1].0, 1);
        assert!(cache.hits() > 0 && cache.reused_tokens() > 0);

        // Bounded eviction + error paths.
        let tiny = TurnTokenCache::with_limits(2, 256);
        let (_, tiny_ids) =
            render_incremental_arc(&convo, &opts_tools, &sp, &[4], &bpe, &tiny).expect("tiny");
        assert_eq!(&*tiny_ids, &*full_ids);
        assert!(tiny.len() <= 2 && tiny.bytes() <= 256);
        assert!(render(&[], &RenderOpts::default()).is_err());
        assert!(render(&[msg("system", vec![img()]), msg("user", vec![txt("hi")])], &RenderOpts::default()).is_err());
        assert!(expand_ids(&full_str, &sp, &[], None).is_err());
    }
}
