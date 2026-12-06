//! Incremental stream parser for model output: separates reasoning (<think>...</think>),
//! plain content, and tool calls (<tool_call>...</tool_call>).

use aks_core::bpe::find_byte_lt;
use serde_json::Value;
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide monotonic sequence so concurrent requests (`>= 5` sessions) and
/// multi-turn ReAct steps never collide on `call_id` (`PRS-6` / `R-02`).
static GLOBAL_CALL_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_call_id(counter: &mut usize) -> String {
    let seq = GLOBAL_CALL_SEQ.fetch_add(1, Ordering::Relaxed);
    let id = format!("call_{:06x}_{:04x}_{}", seq, *counter, std::process::id());
    *counter += 1;
    id
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamItem {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

/// Borrowed counterpart of [`StreamItem`] for zero-allocation hot-path streaming via
/// [`StreamParser::feed_with`].
#[derive(Debug, PartialEq, Eq)]
pub enum StreamItemRef<'a> {
    Reasoning(&'a str),
    Content(&'a str),
    ToolCall(ParsedToolCall),
}

/// Fast ASCII byte-level leading `\r`/`\n` trim (zero UTF-8 char decoding; safe because
/// `0x0A`/`0x0D` are `< 0x80` and never appear inside multibyte UTF-8 sequences).
#[inline(always)]
fn trim_start_crlf(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i] == b'\r' || bytes[i] == b'\n') {
        i += 1;
    }
    &s[i..]
}

/// Fast ASCII byte-level trailing `\r`/`\n` trim (zero UTF-8 char decoding).
#[inline(always)]
fn trim_end_crlf(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\r' || bytes[end - 1] == b'\n') {
        end -= 1;
    }
    &s[..end]
}

pub struct StreamParser {
    pub is_thinking: bool,
    buffer: String,
    /// Trailing `\r`/`\n` buffered in `is_thinking == true` so a subsequent
    /// `</think>` drops them chunk-invariantly (`S1`), while further reasoning
    /// flushes them first.
    pending_think_ws: String,
    /// When `true` in content mode (right after `</think>` or `</tool_call>`),
    /// leading `\r`/`\n` are stripped chunk-invariantly until real content or a
    /// `<tool_call>` begins (`S1`/`S2`).
    strip_leading_ws: bool,
    /// `L6-G2` `O(1)` scan cursor inside an open `<tool_call>` body so growing
    /// multi-KB tool calls scan only newly appended bytes (`O(N)` instead of `O(N^2)`).
    open_tool_scan_pos: usize,
    declared_tools: Vec<String>,
    call_id_counter: usize,
    /// X03: the declared-schema table this parser validates completed calls
    /// against. Default-empty, so `StreamParser::new` behaves as before unless
    /// `StreamParser::with_schemas` is constructed.
    schemas: DeclaredSchemas,
}

impl StreamParser {
    /// Clear any partial-tag residue and switch to content mode (used before
    /// Pass 1 continuation so no partial `</think>` suffix leaks as content).
    pub fn reset_to_content(&mut self) {
        self.is_thinking = false;
        self.buffer.clear();
        self.pending_think_ws.clear();
        self.strip_leading_ws = true;
        self.open_tool_scan_pos = 0;
    }

    /// Feed an incremental text delta, returning zero or more classified items.
    pub fn feed(&mut self, chunk: &str) -> Vec<StreamItem> {
        if self.buffer.is_empty() && find_byte_lt(chunk.as_bytes()).is_none() {
            if !self.is_thinking {
                let text = if self.strip_leading_ws {
                    trim_start_crlf(chunk)
                } else {
                    chunk
                };
                if text.len() != chunk.len() {
                    self.open_tool_scan_pos = 0;
                }
                if text.is_empty() {
                    return Vec::new();
                }
                if !self.strip_leading_ws
                    || !text.as_bytes().iter().all(|&b| b == b' ' || b == b'\t')
                {
                    self.strip_leading_ws = false;
                    self.open_tool_scan_pos = 0;
                    return vec![StreamItem::Content(text.to_string())];
                }
            } else {
                if chunk.is_empty() {
                    return Vec::new();
                }
                let mut items = Vec::new();
                self.push_reasoning_segment(&mut items, chunk);
                return items;
            }
        }
        self.buffer.push_str(chunk);
        let mut items = Vec::new();
        self.process(&mut items, false);
        items
    }

    /// Zero-allocation fast-path equivalent of [`Self::feed`]: when `self.buffer` is empty
    /// and the incoming UTF-8 delta contains no `'<'` trigger byte (SWAR [`find_byte_lt`]),
    /// emits directly to `on_item` in O(1) without allocating a `Vec<StreamItem>` or copying
    /// into `self.buffer`. Falls back to the full incremental state machine otherwise,
    /// preserving 100% exact chunk-invariance and determinism.
    #[inline]
    pub fn feed_with<F>(&mut self, chunk: &str, mut on_item: F)
    where
        F: FnMut(StreamItemRef<'_>),
    {
        if self.buffer.is_empty() && find_byte_lt(chunk.as_bytes()).is_none() {
            if !self.is_thinking {
                let text = if self.strip_leading_ws {
                    trim_start_crlf(chunk)
                } else {
                    chunk
                };
                if text.len() != chunk.len() {
                    self.open_tool_scan_pos = 0;
                }
                if text.is_empty() {
                    return;
                }
                if !self.strip_leading_ws
                    || !text.as_bytes().iter().all(|&b| b == b' ' || b == b'\t')
                {
                    self.strip_leading_ws = false;
                    self.open_tool_scan_pos = 0;
                    on_item(StreamItemRef::Content(text));
                    return;
                }
            } else {
                if chunk.is_empty() {
                    return;
                }
                let trimmed = trim_end_crlf(chunk);
                let trailing = &chunk[trimmed.len()..];
                if !trimmed.is_empty() {
                    if self.pending_think_ws.is_empty() {
                        on_item(StreamItemRef::Reasoning(trimmed));
                    } else {
                        self.pending_think_ws.push_str(trimmed);
                        on_item(StreamItemRef::Reasoning(&self.pending_think_ws));
                        self.pending_think_ws.clear();
                    }
                }
                if !trailing.is_empty() {
                    self.pending_think_ws.push_str(trailing);
                }
                return;
            }
        }
        self.buffer.push_str(chunk);
        let mut items = Vec::new();
        self.process(&mut items, false);
        for item in items {
            match item {
                StreamItem::Reasoning(s) => on_item(StreamItemRef::Reasoning(&s)),
                StreamItem::Content(s) => on_item(StreamItemRef::Content(&s)),
                StreamItem::ToolCall(tc) => on_item(StreamItemRef::ToolCall(tc)),
            }
        }
    }

    /// Flush any remaining buffered tokens when the stream completes.
    pub fn flush(&mut self) -> Vec<StreamItem> {
        let mut items = Vec::new();
        self.process(&mut items, true);
        self.open_tool_scan_pos = 0;
        if self.is_thinking {
            let mut rem = std::mem::take(&mut self.pending_think_ws);
            rem.push_str(&std::mem::take(&mut self.buffer));
            if !rem.is_empty() {
                items.push(StreamItem::Reasoning(rem));
            }
        } else if !self.buffer.is_empty() {
            if let Some(pos) = self.buffer.find("<tool_call>") {
                if pos > 0 {
                    items.push(StreamItem::Content(self.buffer[..pos].to_string()));
                }
                let after_open = pos + "<tool_call>".len();
                let raw_tail = &self.buffer[after_open..];
                let mut body = raw_tail.strip_suffix("</tool_call>").unwrap_or(raw_tail).trim();
                // Strip any partial `</tool_call` suffix truncated at EOF.
                if let Some(lt) = body.rfind("</") {
                    let tail = &body[lt..];
                    if tail.len() >= 2 && "</tool_call>".starts_with(tail) {
                        body = body[..lt].trim();
                    }
                }
                if !body.is_empty() {
                    let call = parse_tool_call_with_schemas(
                        body,
                        &self.declared_tools,
                        &mut self.call_id_counter,
                        Some(&self.schemas),
                    );
                    items.push(StreamItem::ToolCall(call));
                }
                self.buffer.clear();
            } else {
                items.push(StreamItem::Content(std::mem::take(&mut self.buffer)));
            }
        }
        items
    }

    fn push_reasoning_segment(&mut self, items: &mut Vec<StreamItem>, seg: &str) {
        if seg.is_empty() {
            return;
        }
        let trimmed = trim_end_crlf(seg);
        let trailing = &seg[trimmed.len()..];
        if !trimmed.is_empty() {
            let mut out = std::mem::take(&mut self.pending_think_ws);
            out.push_str(trimmed);
            items.push(StreamItem::Reasoning(out));
        }
        if !trailing.is_empty() {
            self.pending_think_ws.push_str(trailing);
        }
    }

    fn process(&mut self, items: &mut Vec<StreamItem>, final_flush: bool) {
        loop {
            if self.is_thinking {
                // Fast-path: all control tags start with `<`. When absent, no tag or partial
                // tag suffix can exist, skipping both `.find()` and `longest_suffix_prefix`.
                let Some(lt_pos) = find_byte_lt(self.buffer.as_bytes()) else {
                    if !final_flush && !self.buffer.is_empty() {
                        let safe_text = std::mem::take(&mut self.buffer);
                        self.push_reasoning_segment(items, &safe_text);
                    }
                    break;
                };
                let lt_tail = &self.buffer[lt_pos..];
                let close_pos = lt_tail.find("</think>").map(|rel| lt_pos + rel);
                let open_pos = lt_tail.find("<think>").map(|rel| lt_pos + rel);
                match (open_pos, close_pos) {
                    // S2(a): strip stray <think> inside reasoning without resetting span.
                    (Some(op), cp) if cp.is_none_or(|c| op < c) => {
                        let seg = self.buffer[..op].to_string();
                        self.buffer.drain(..op + "<think>".len());
                        self.push_reasoning_segment(items, &seg);
                        continue;
                    }
                    (_, Some(cp)) => {
                        let seg = self.buffer[..cp].to_string();
                        self.buffer.drain(..cp + "</think>".len());
                        let trimmed = trim_end_crlf(&seg);
                        if !trimmed.is_empty() {
                            let mut out = std::mem::take(&mut self.pending_think_ws);
                            out.push_str(trimmed);
                            items.push(StreamItem::Reasoning(out));
                        } else {
                            // S1: discard trailing newlines directly preceding </think>.
                            self.pending_think_ws.clear();
                        }
                        self.is_thinking = false;
                        self.strip_leading_ws = true;
                        self.open_tool_scan_pos = 0;
                        continue;
                    }
                    _ => {}
                }

                if !final_flush {
                    let hold_len = std::cmp::max(
                        longest_suffix_prefix(&self.buffer, "</think>"),
                        longest_suffix_prefix(&self.buffer, "<think>"),
                    );
                    let safe_len = self.buffer.len() - hold_len;
                    if safe_len > 0 {
                        let safe_text = self.buffer[..safe_len].to_string();
                        self.buffer.drain(..safe_len);
                        self.push_reasoning_segment(items, &safe_text);
                    }
                    break;
                } else {
                    break;
                }
            } else {
                if self.strip_leading_ws {
                    let trimmed_len = trim_start_crlf(&self.buffer).len();
                    let drop_len = self.buffer.len() - trimmed_len;
                    if drop_len > 0 {
                        self.buffer.drain(..drop_len);
                        self.open_tool_scan_pos = 0;
                    }
                    let ws_len = self
                        .buffer
                        .as_bytes()
                        .iter()
                        .take_while(|b| matches!(**b, b' ' | b'\t' | b'\r' | b'\n'))
                        .count();
                    if ws_len < self.buffer.len() {
                        let after_ws = &self.buffer[ws_len..];
                        if let Some(tag_len) = ["</parameter>", "</function>", "</tool_call>"]
                            .iter()
                            .find(|t| after_ws.starts_with(*t))
                            .map(|t| t.len())
                        {
                            self.buffer.drain(..ws_len + tag_len);
                            self.open_tool_scan_pos = 0;
                            continue;
                        }
                        if !final_flush
                            && ["</parameter>", "</function>", "</tool_call>"]
                                .iter()
                                .any(|t| after_ws.len() < t.len() && t.starts_with(after_ws))
                        {
                            break;
                        }
                    } else if !final_flush && !self.buffer.is_empty() {
                        break;
                    }
                }

                #[derive(Clone, Copy)]
                enum TagKind {
                    ToolCallOpen,
                    ToolCallClose,
                    FuncClose,
                    ParamClose,
                    ThinkOpen,
                    ThinkClose,
                }

                // Fast-path 1: when an open `<tool_call>` already sits at byte 0, skip
                // scanning the entire growing tool body for `<think>` / `</think>`.
                let earliest: Option<(usize, TagKind, usize)> = if self
                    .buffer
                    .starts_with("<tool_call>")
                {
                    Some((0, TagKind::ToolCallOpen, "<tool_call>".len()))
                } else if let Some(lt_pos) = find_byte_lt(self.buffer.as_bytes()) {
                    let lt_tail = &self.buffer[lt_pos..];
                    let mut best: Option<(usize, TagKind, usize)> = None;
                    for (pat, kind) in [
                        ("<tool_call>", TagKind::ToolCallOpen),
                        ("</tool_call>", TagKind::ToolCallClose),
                        ("<think>", TagKind::ThinkOpen),
                        ("</think>", TagKind::ThinkClose),
                    ] {
                        if let Some(rel) = lt_tail.find(pat) {
                            let pos = lt_pos + rel;
                            if best.is_none_or(|(bpos, _, _)| pos < bpos) {
                                best = Some((pos, kind, pat.len()));
                            }
                        }
                    }
                    if self.strip_leading_ws {
                        for (pat, kind) in [
                            ("</function>", TagKind::FuncClose),
                            ("</parameter>", TagKind::ParamClose),
                        ] {
                            if let Some(rel) = lt_tail.find(pat) {
                                let pos = lt_pos + rel;
                                if best.is_none_or(|(bpos, _, _)| pos < bpos) {
                                    best = Some((pos, kind, pat.len()));
                                }
                            }
                        }
                    }
                    best
                } else {
                    // Fast-path 2: zero `<` bytes -> no tag and zero suffix holdback.
                    if !final_flush && !self.buffer.is_empty() {
                        let safe_text = std::mem::take(&mut self.buffer);
                        self.strip_leading_ws = false;
                        self.open_tool_scan_pos = 0;
                        items.push(StreamItem::Content(safe_text));
                    }
                    break;
                };

                if let Some((pos, kind, pat_len)) = earliest {
                    if pos > 0 {
                        let text = self.buffer[..pos].to_string();
                        self.buffer.drain(..pos);
                        self.strip_leading_ws = false;
                        self.open_tool_scan_pos = 0;
                        items.push(StreamItem::Content(text));
                    }

                    match kind {
                        // S2(b): strip stray <think> / </think> in content mode; never
                        // re-open reasoning_content after content/tools have started.
                        TagKind::ThinkOpen | TagKind::ThinkClose => {
                            self.buffer.drain(..pat_len);
                            self.open_tool_scan_pos = 0;
                            continue;
                        }
                        // Strip stray closing tool tags in content mode so continuation or
                        // post-tool text never leaks raw XML closing tags.
                        TagKind::ToolCallClose | TagKind::FuncClose | TagKind::ParamClose => {
                            self.buffer.drain(..pat_len);
                            self.strip_leading_ws = true;
                            self.open_tool_scan_pos = 0;
                            continue;
                        }
                        TagKind::ToolCallOpen => {
                            self.strip_leading_ws = false;
                            let after_open = "<tool_call>".len();
                            let mut scan_start = self
                                .open_tool_scan_pos
                                .max(after_open)
                                .min(self.buffer.len());
                            while scan_start > after_open
                                && !self.buffer.is_char_boundary(scan_start)
                            {
                                scan_start -= 1;
                            }
                            let tail = &self.buffer[scan_start..];
                            let (end_pos, inner_open) = match find_byte_lt(tail.as_bytes()) {
                                None => (None, None),
                                Some(lt_rel) => {
                                    let lt_tail = &tail[lt_rel..];
                                    let base = scan_start + lt_rel;
                                    (
                                        lt_tail.find("</tool_call>").map(|rel| base + rel),
                                        lt_tail.find("<tool_call>").map(|rel| base + rel),
                                    )
                                }
                            };

                            // Unclosed <tool_call> followed by another <tool_call>: still parse
                            // the first body permissively before resyncing at the inner tag.
                            if let Some(inner) = inner_open
                                && end_pos.is_none_or(|ep| inner < ep)
                            {
                                let body = self.buffer[after_open..inner].trim();
                                if !body.is_empty() {
                                    let call = parse_tool_call_with_schemas(
                                        body,
                                        &self.declared_tools,
                                        &mut self.call_id_counter,
                                        Some(&self.schemas),
                                    );
                                    items.push(StreamItem::ToolCall(call));
                                }
                                self.buffer.drain(..inner);
                                self.open_tool_scan_pos = 0;
                                continue;
                            }

                            if let Some(end_pos) = end_pos {
                                let body = self.buffer[after_open..end_pos].trim();
                                if !body.is_empty() {
                                    let call = parse_tool_call_with_schemas(
                                        body,
                                        &self.declared_tools,
                                        &mut self.call_id_counter,
                                        Some(&self.schemas),
                                    );
                                    items.push(StreamItem::ToolCall(call));
                                }
                                let after_close = end_pos + "</tool_call>".len();
                                self.buffer.drain(..after_close);
                                self.strip_leading_ws = true;
                                self.open_tool_scan_pos = 0;
                                continue;
                            } else {
                                // Tool call not closed yet: advance cursor leaving an 11-byte
                                // overlap so a split `</tool_call>` or `<tool_call>` is caught.
                                self.open_tool_scan_pos = self
                                    .buffer
                                    .len()
                                    .saturating_sub("</tool_call>".len() - 1)
                                    .max(after_open);
                                break;
                            }
                        }
                    }
                }

                if !final_flush {
                    let mut hold_len = ["<tool_call>", "</tool_call>", "<think>", "</think>"]
                        .iter()
                        .map(|pat| longest_suffix_prefix(&self.buffer, pat))
                        .max()
                        .unwrap_or(0);
                    if self.strip_leading_ws {
                        hold_len = hold_len
                            .max(longest_suffix_prefix(&self.buffer, "</function>"))
                            .max(longest_suffix_prefix(&self.buffer, "</parameter>"));
                    }
                    let safe_len = self.buffer.len() - hold_len;
                    if safe_len > 0 {
                        let safe_text = self.buffer[..safe_len].to_string();
                        self.buffer.drain(..safe_len);
                        self.strip_leading_ws = false;
                        self.open_tool_scan_pos = 0;
                        items.push(StreamItem::Content(safe_text));
                    }
                    break;
                } else {
                    break;
                }
            }
        }
    }
}

/// Returns the length of the longest non-empty suffix of `s` that is a proper prefix of `target`.
#[inline]
fn longest_suffix_prefix(s: &str, target: &str) -> usize {
    let sb = s.as_bytes();
    let tb = target.as_bytes();
    let max_check = sb.len().min(tb.len().saturating_sub(1));
    if max_check == 0 {
        return 0;
    }
    let first = tb[0];
    if !tb[1..].contains(&first) {
        let tail = &sb[sb.len() - max_check..];
        if let Some(pos) = tail.iter().rposition(|&b| b == first) {
            let len = max_check - pos;
            if tail[pos..] == tb[..len] {
                return len;
            }
        }
        return 0;
    }
    for len in (1..=max_check).rev() {
        if sb.ends_with(&tb[..len]) {
            return len;
        }
    }
    0
}

fn trim_xml_param_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    let s = s
        .strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s);
    if s.trim().is_empty() {
        s.trim()
    } else {
        s
    }
}

fn schema_expects_string(
    schemas: Option<&DeclaredSchemas>,
    tool_name: &str,
    param: &str,
) -> bool {
    let Some(schema) = schemas.and_then(|s| s.schema_for_lenient(tool_name)) else {
        return false;
    };
    let Some(prop) = schema
        .get("properties")
        .and_then(|p| p.as_object())
        .and_then(|props| props.get(param))
    else {
        return false;
    };
    prop.get("type").and_then(|t| t.as_str()) == Some("string")
}

/// Repair common truncation and escaping glitches inside JSON tool-call payloads:
/// escapes literal `\n`/`\r`/`\t` inside strings, drops trailing commas before `}`/`]`,
/// closes unclosed string literals, and balances open `{`/`[` frames.
fn repair_json_loose(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut esc = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if esc {
                out.push(b as char);
                esc = false;
                i += 1;
                continue;
            }
            match b {
                b'\\' => {
                    out.push('\\');
                    esc = true;
                    i += 1;
                }
                b'"' => {
                    out.push('"');
                    in_string = false;
                    i += 1;
                }
                b'\n' => {
                    out.push_str("\\n");
                    i += 1;
                }
                b'\r' => {
                    out.push_str("\\r");
                    i += 1;
                }
                b'\t' => {
                    out.push_str("\\t");
                    i += 1;
                }
                c if c < 0x20 => {
                    out.push_str(&format!("\\u{c:04x}"));
                    i += 1;
                }
                _ => {
                    let ch = raw[i..].chars().next().expect("valid utf8 boundary");
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        } else {
            match b {
                b'"' => {
                    out.push('"');
                    in_string = true;
                    i += 1;
                }
                b'{' => {
                    out.push('{');
                    stack.push(b'}');
                    i += 1;
                }
                b'[' => {
                    out.push('[');
                    stack.push(b']');
                    i += 1;
                }
                b'}' | b']' => {
                    let trimmed_len = out.trim_end().len();
                    if out[..trimmed_len].ends_with(',') {
                        out.truncate(trimmed_len - 1);
                    }
                    if stack.last().copied() == Some(b) {
                        stack.pop();
                    }
                    out.push(b as char);
                    i += 1;
                }
                _ => {
                    let ch = raw[i..].chars().next().expect("valid utf8 boundary");
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
    }
    if in_string {
        if esc {
            out.push('\\');
        }
        out.push('"');
    }
    let trimmed_len = out.trim_end().len();
    if out[..trimmed_len].ends_with(',') {
        out.truncate(trimmed_len - 1);
    } else if out[..trimmed_len].ends_with(':') {
        out.push_str("null");
    }
    while let Some(close) = stack.pop() {
        out.push(close as char);
    }
    out
}

fn parse_json_object_lenient(s: &str) -> Option<Value> {
    let t = s.trim();
    if t.is_empty() {
        return Some(Value::Object(serde_json::Map::new()));
    }
    if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(t) {
        return Some(v);
    }
    if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(&repair_json_loose(t)) {
        return Some(v);
    }
    if !t.starts_with('{') {
        for cand in [format!("{{\"{t}}}"), format!("{{{t}}}")] {
            if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(&cand) {
                return Some(v);
            }
            if let Ok(v @ Value::Object(_)) =
                serde_json::from_str::<Value>(&repair_json_loose(&cand))
            {
                return Some(v);
            }
        }
    }
    None
}

fn resolve_tool_name_from_keys<'a, I>(
    keys: I,
    declared_tools: &[String],
    schemas: Option<&DeclaredSchemas>,
) -> Option<String>
where
    I: Clone + IntoIterator<Item = &'a str>,
{
    if let Some(sch) = schemas {
        let mut matched: Option<String> = None;
        let mut multi = false;
        for (tool, schema) in &sch.entries {
            let Some(props) = schema.get("properties").and_then(|p| p.as_object()) else {
                continue;
            };
            let mut count = 0usize;
            let mut all_in = true;
            for k in keys.clone() {
                count += 1;
                if !props.contains_key(k) {
                    all_in = false;
                    break;
                }
            }
            if count > 0 && all_in {
                if matched.is_some() {
                    multi = true;
                    break;
                }
                matched = Some(tool.clone());
            }
        }
        if matched.is_some() && !multi {
            return matched;
        }
    }
    if declared_tools.len() == 1 {
        return Some(declared_tools[0].clone());
    }
    None
}

fn find_json_string_field(raw: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let idx = raw.find(&needle)?;
    let mut after = raw[idx + needle.len()..].trim_start();
    after = after.strip_prefix(':')?.trim_start();
    let bytes = after.strip_prefix('"')?.as_bytes();
    let mut val = String::new();
    let mut i = 0usize;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if esc {
            match b {
                b'n' => val.push('\n'),
                b'r' => val.push('\r'),
                b't' => val.push('\t'),
                b'"' => val.push('"'),
                b'\\' => val.push('\\'),
                b'/' => val.push('/'),
                _ => val.push(b as char),
            }
            esc = false;
            i += 1;
        } else if b == b'\\' {
            esc = true;
            i += 1;
        } else if b == b'"' {
            return (!val.is_empty()).then_some(val);
        } else {
            let ch = std::str::from_utf8(&bytes[i..])
                .ok()
                .and_then(|s| s.chars().next())?;
            val.push(ch);
            i += ch.len_utf8();
        }
    }
    (!val.is_empty()).then_some(val)
}

fn extract_malformed_json_tool_call(
    raw: &str,
    declared_tools: &[String],
    schemas: Option<&DeclaredSchemas>,
) -> Option<(String, String)> {
    let mut name = find_json_string_field(raw, "name")
        .or_else(|| find_json_string_field(raw, "function"))
        .or_else(|| find_json_string_field(raw, "tool"));

    let mut args_slice = raw;
    for container_key in ["\"arguments\"", "\"parameters\"", "\"input\"", "\"args\""] {
        if let Some(pos) = raw.find(container_key) {
            let tail = raw[pos + container_key.len()..].trim_start();
            if let Some(colon_tail) = tail.strip_prefix(':') {
                let inner = colon_tail.trim_start();
                if inner.starts_with('{') {
                    args_slice = inner;
                    break;
                } else if let Some(quoted) = inner.strip_prefix('"') {
                    // Malformed JSON stringified arguments; try recovering `{...}` inside.
                    let unescaped = quoted.trim_end().trim_end_matches('}').trim_end();
                    let unescaped = unescaped.strip_suffix('"').unwrap_or(unescaped);
                    let unesc = unescaped
                        .replace("\\\"", "\"")
                        .replace("\\n", "\n")
                        .replace("\\t", "\t")
                        .replace("\\\\", "\\");
                    if let Some(Value::Object(obj)) = parse_json_object_lenient(&unesc) {
                        let resolved_name = name.or_else(|| {
                            resolve_tool_name_from_keys(
                                obj.keys().map(String::as_str),
                                declared_tools,
                                schemas,
                            )
                        })?;
                        return Some((resolved_name, Value::Object(obj).to_string()));
                    }
                }
            }
        }
    }

    // Recover single string parameter whose value had unescaped double quotes (`{"command":"..."}`).
    let after_brace = args_slice.trim_start().strip_prefix('{')?.trim_start();
    if let Some(rest_key) = after_brace.strip_prefix('"')
        && let Some(key_end) = rest_key.find('"')
    {
        let key = &rest_key[..key_end];
        let after_key = rest_key[key_end + 1..].trim_start();
        if let Some(colon_tail) = after_key.strip_prefix(':') {
            let val_part = colon_tail.trim_start();
            if let Some(mut val_raw) = val_part.strip_prefix('"') {
                val_raw = val_raw.trim_end();
                while val_raw.ends_with('}') {
                    val_raw = val_raw[..val_raw.len() - 1].trim_end();
                }
                if let Some(stripped) = val_raw.strip_suffix('"') {
                    val_raw = stripped;
                }
                let val_clean = val_raw
                    .replace("\\\"", "\"")
                    .replace("\\n", "\n")
                    .replace("\\r", "\r")
                    .replace("\\t", "\t")
                    .replace("\\\\", "\\");
                if name.is_none() {
                    name = resolve_tool_name_from_keys(
                        std::iter::once(key),
                        declared_tools,
                        schemas,
                    );
                }
                if let Some(n) = name {
                    let mut map = serde_json::Map::new();
                    map.insert(key.to_string(), Value::String(val_clean));
                    return Some((n, Value::Object(map).to_string()));
                }
            }
        }
    }

    name.map(|n| (n, "{}".to_string()))
}

/// Permissively repair raw or partially valid tool arguments into a JSON object string.
pub fn repair_arguments_to_json_object(
    name: &str,
    raw_args: &str,
    schemas: &DeclaredSchemas,
) -> String {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return "{}".to_string();
    }
    if let Some(Value::Object(obj)) = parse_json_object_lenient(trimmed) {
        return Value::Object(obj).to_string();
    }
    if let Some((_n, recovered_args)) =
        extract_malformed_json_tool_call(trimmed, &[name.to_string()], Some(schemas))
        && let Ok(Value::Object(_)) = serde_json::from_str::<Value>(&recovered_args)
    {
        return recovered_args;
    }
    let key = schemas
        .schema_for_lenient(name)
        .and_then(|s| {
            let req = s
                .get("required")
                .and_then(|r| r.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
                .map(str::to_string);
            req.or_else(|| {
                s.get("properties")
                    .and_then(|p| p.as_object())
                    .filter(|props| props.len() == 1)
                    .and_then(|props| props.keys().next().cloned())
            })
        })
        .unwrap_or_else(|| "raw".to_string());
    let mut map = serde_json::Map::new();
    map.insert(key, Value::String(trimmed.to_string()));
    Value::Object(map).to_string()
}

/// Permissive XML parameter tag opener lookup supporting:
/// `<parameter=KEY>`, `<parameter="KEY">`, `<parameter name="KEY">`, `<parameter name=KEY>`.
fn find_next_xml_param_tag(s: &str) -> Option<(usize, String, usize)> {
    let mut best: Option<(usize, &str)> = None;
    for pat in ["<parameter=", "<parameter "] {
        if let Some(pos) = s.find(pat)
            && best.is_none_or(|(bpos, _)| pos < bpos)
        {
            best = Some((pos, pat));
        }
    }
    let (pos, pat) = best?;
    let after = &s[pos + pat.len()..];
    let gt = after.find('>')?;
    let mut raw_key = after[..gt].trim();
    if pat == "<parameter " {
        if let Some(after_eq) = raw_key
            .strip_prefix("name")
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix('='))
        {
            raw_key = after_eq.trim();
        } else {
            return None;
        }
    }
    let key = raw_key
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string();
    let val_start = pos + pat.len() + gt + 1;
    Some((pos, key, val_start))
}

fn clean_xml_param_tail(s: &str) -> &str {
    let mut cur = trim_xml_param_newlines(s);
    loop {
        let trimmed = cur.trim_end();
        let next = trimmed
            .strip_suffix("</tool_call>")
            .or_else(|| trimmed.strip_suffix("</function>"))
            .or_else(|| trimmed.strip_suffix("</parameter>"));
        match next {
            Some(prefix) => cur = trim_xml_param_newlines(prefix),
            None => break,
        }
    }
    cur
}

/// Parser for tool call bodies (XML or JSON) with resilient recovery for unclosed tags
/// and lightly malformed JSON.
pub fn parse_tool_call_with_schemas(
    body: &str,
    declared_tools: &[String],
    counter: &mut usize,
    schemas: Option<&DeclaredSchemas>,
) -> ParsedToolCall {
    let mut raw = body.trim();
    let call_id = next_call_id(counter);

    // PRS-5: strip optional markdown ```json / ``` fence inside <tool_call>.
    if let Some(after_fence) = raw.strip_prefix("```")
        && let Some(nl) = after_fence.find('\n')
    {
        let lang = after_fence[..nl].trim();
        if lang.is_empty() || lang.eq_ignore_ascii_case("json") {
            let inner = after_fence[nl + 1..].trim();
            raw = inner.strip_suffix("```").map(str::trim).unwrap_or(inner);
        }
    }

    // R-04: JSON array bodies stay in JSON recovery rather than falling through to XML.
    if raw.starts_with('[') {
        return ParsedToolCall {
            id: call_id,
            name: String::new(),
            arguments: raw.to_string(),
        };
    }

    // 1. JSON format: {"name": "...", "arguments": {...}} (plus resilient repair).
    if raw.starts_with('{') {
        if let Some(Value::Object(map)) = parse_json_object_lenient(raw) {
            let mut name = map
                .get("name")
                .or_else(|| map.get("tool"))
                .or_else(|| map.get("tool_name"))
                .and_then(|v| v.as_str())
                .or_else(|| {
                    map.get("function").and_then(|v| {
                        v.as_str()
                            .or_else(|| v.get("name").and_then(|n| n.as_str()))
                    })
                })
                .unwrap_or("")
                .trim()
                .to_string();
            let args = map
                .get("arguments")
                .or_else(|| map.get("parameters"))
                .or_else(|| map.get("input"))
                .or_else(|| map.get("args"))
                .or_else(|| {
                    map.get("function")
                        .and_then(|f| f.get("arguments").or_else(|| f.get("parameters")))
                });
            let arguments_str = match args {
                Some(Value::String(s)) => {
                    let t = s.trim();
                    if t.is_empty() {
                        "{}".to_string()
                    } else if let Some(Value::Object(obj)) = parse_json_object_lenient(t) {
                        Value::Object(obj).to_string()
                    } else {
                        s.clone()
                    }
                }
                Some(Value::Null) => "{}".to_string(),
                Some(v) => v.to_string(),
                None => {
                    let mut remaining = serde_json::Map::new();
                    for (k, v) in &map {
                        if !matches!(
                            k.as_str(),
                            "name" | "function" | "tool" | "tool_name" | "type" | "id"
                        ) {
                            remaining.insert(k.clone(), v.clone());
                        }
                    }
                    if name.is_empty() && !remaining.is_empty() {
                        if let Some(resolved) = resolve_tool_name_from_keys(
                            remaining.keys().map(String::as_str),
                            declared_tools,
                            schemas,
                        ) {
                            name = resolved;
                        }
                        Value::Object(remaining).to_string()
                    } else if remaining.is_empty() {
                        "{}".to_string()
                    } else {
                        Value::Object(remaining).to_string()
                    }
                }
            };
            return ParsedToolCall {
                id: call_id,
                name,
                arguments: arguments_str,
            };
        }
        if let Some((name, arguments)) =
            extract_malformed_json_tool_call(raw, declared_tools, schemas)
        {
            return ParsedToolCall {
                id: call_id,
                name,
                arguments,
            };
        }
        return ParsedToolCall {
            id: call_id,
            name: String::new(),
            arguments: raw.to_string(),
        };
    }

    // 2. Permissive Qwen XML format:
    //    <function=NAME> <parameter=KEY> VALUE </parameter> </function>
    //    Also tolerates `<function name="NAME">`, `<parameter name="KEY">`, omitted `</parameter>`,
    //    and EOF truncation when `<function=...>` is present.
    let mut name = None;
    let mut func_end = 0usize;
    for pat in ["<function=", "<function "] {
        if let Some(pos) = raw.find(pat) {
            let rest = &raw[pos + pat.len()..];
            if let Some(gt) = rest.find('>') {
                let mut n = rest[..gt].trim();
                if pat == "<function "
                    && let Some(after_eq) = n
                        .strip_prefix("name")
                        .map(str::trim_start)
                        .and_then(|r| r.strip_prefix('='))
                {
                    n = after_eq.trim();
                }
                let n = n.trim_matches('"').trim_matches('\'').trim();
                if !n.is_empty() {
                    name = Some(n.to_string());
                    func_end = pos + pat.len() + gt + 1;
                    break;
                }
            }
        }
    }

    let mut raw_params: Vec<(String, String)> = Vec::new();
    let mut search = if func_end > 0 { &raw[func_end..] } else { raw };
    while let Some((_pos, param_name, val_start)) = find_next_xml_param_tag(search) {
        let val_rest = &search[val_start..];
        if let Some(end) = val_rest.find("</parameter>") {
            let param_val = clean_xml_param_tail(&val_rest[..end]).to_string();
            if !param_name.is_empty() {
                raw_params.push((param_name, param_val));
            }
            search = &val_rest[end + "</parameter>".len()..];
            continue;
        }
        // Tolerate missing `</parameter>` before next `<parameter=...>`, `</function>`,
        // `</tool_call>`, or EOF.
        let next_param_rel = find_next_xml_param_tag(val_rest).map(|(p, _, _)| p);
        let next_close_rel = ["</function>", "</tool_call>"]
            .iter()
            .filter_map(|tag| val_rest.find(tag))
            .min();
        match (next_param_rel, next_close_rel) {
            (Some(np), Some(nc)) if np < nc => {
                let param_val = clean_xml_param_tail(&val_rest[..np]).to_string();
                if !param_name.is_empty() {
                    raw_params.push((param_name, param_val));
                }
                search = &val_rest[np..];
                continue;
            }
            (Some(np), None) => {
                let param_val = clean_xml_param_tail(&val_rest[..np]).to_string();
                if !param_name.is_empty() {
                    raw_params.push((param_name, param_val));
                }
                search = &val_rest[np..];
                continue;
            }
            (_, Some(nc)) => {
                let param_val = clean_xml_param_tail(&val_rest[..nc]).to_string();
                if !param_name.is_empty() {
                    raw_params.push((param_name, param_val));
                }
                break;
            }
            (None, None) => {
                let param_val = clean_xml_param_tail(val_rest).to_string();
                if !param_name.is_empty() {
                    raw_params.push((param_name, param_val));
                }
                break;
            }
        }
    }

    let final_name = match name {
        Some(n) => n,
        None if !raw_params.is_empty() => resolve_tool_name_from_keys(
            raw_params.iter().map(|(k, _)| k.as_str()),
            declared_tools,
            schemas,
        )
        .unwrap_or_default(),
        None => String::new(),
    };

    let mut args_map = serde_json::Map::new();
    for (param_name, param_val) in raw_params {
        let parsed_val = if schema_expects_string(schemas, &final_name, &param_name) {
            // PRS-3: keep declared string parameters as JSON strings (e.g. "12345", "true").
            Value::String(param_val)
        } else if let Ok(j) = serde_json::from_str::<Value>(&param_val) {
            j
        } else {
            Value::String(param_val)
        };
        args_map.insert(param_name, parsed_val);
    }

    let arguments = Value::Object(args_map).to_string();

    ParsedToolCall {
        id: call_id,
        name: final_name,
        arguments,
    }
}

// ---------------------------------------------------------------------------
// X03 (PLAN-SATURATION-11, PH7): the declared-schema model and the arguments
// validator. Strictly additive: `parse_tool_call` keeps its three-argument
// signature and `StreamParser::new` its two-argument one, so `server.rs:2985`
// (the only production construction site) and the four test sites
// (`:6700/:6717/:6732/:9048`) compile untouched. NO field is added to
// `ParsedToolCall` or `StreamItem`, because both are matched by name OUTSIDE
// this row's granted window (`server.rs:2285`, `:2381`, `:2396`, `:2474`,
// `:2476`, `:2511`, `:2552`). WAVE14 F5 holds: validation CLASSIFIES - it never
// rewrites the model's arguments bytes, never invents a name, never fills a
// field the model left out.
//
// Why this is not yet reached by a production path, priced as the row's
// RESIDUAL (all four hunks are outside the granted 4256-4477 window):
// `server.rs:5230-5243` must keep `parameters` instead of discarding it
// (`:5234-5237` retains only `p.is_object()`), the parsed-request struct at
// `:4074-4084` must carry the table, `:2985` must switch to
// `StreamParser::with_schemas`, and `:2432-2438` must return the engine's reason
// instead of `None`.
// ---------------------------------------------------------------------------

/// The `name -> parameters` table read off a request's `tools` array.
#[derive(Debug, Clone, Default)]
pub struct DeclaredSchemas {
    entries: Vec<(String, Value)>,
    unreadable: Vec<String>,
}

impl DeclaredSchemas {
    /// The schema declared for `name`, or `None` when the tool declared none.
    /// `None` means ADMIT, not refuse: `server.rs:5234-5237` makes an absent
    /// `parameters` legal today, and refusing it would invent a 400 class this
    /// row was never asked to add.
    pub fn schema_for(&self, name: &str) -> Option<&Value> {
        self.entries
            .iter()
            .find(|(declared, _)| declared == name)
            .map(|(_, schema)| schema)
    }

    /// Lenient lookup: exact match first, then ASCII case-insensitive, then `-`/`_` normalized.
    pub fn schema_for_lenient(&self, name: &str) -> Option<&Value> {
        if let Some(s) = self.schema_for(name) {
            return Some(s);
        }
        if let Some((_, s)) = self
            .entries
            .iter()
            .find(|(declared, _)| declared.eq_ignore_ascii_case(name))
        {
            return Some(s);
        }
        let norm = |s: &str| -> String {
            s.chars()
                .map(|c| {
                    if c == '-' {
                        '_'
                    } else {
                        c.to_ascii_lowercase()
                    }
                })
                .collect()
        };
        let target = norm(name);
        self.entries
            .iter()
            .find(|(declared, _)| norm(declared) == target)
            .map(|(_, schema)| schema)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Declarations that could not be read, named so the wiring hunk logs them
    /// instead of dropping them silently.
    pub fn unreadable(&self) -> &[String] {
        &self.unreadable
    }
}

fn json_kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Build the schema table from a request's `tools` value. Both the nested
/// `{"function":{"name","parameters"}}` spelling and the flat
/// `{"name","parameters"}` one a hand-built body sends are read, and the
/// Anthropic `input_schema` alias is accepted for `parameters`.
pub fn declared_schemas(tools_json: &Value) -> DeclaredSchemas {
    let mut out = DeclaredSchemas::default();
    let items = match tools_json {
        Value::Array(items) => items,
        Value::Null => return out,
        other => {
            out.unreadable
                .push(format!("`tools` is {}, not an array", json_kind_of(other)));
            return out;
        }
    };
    for item in items {
        let named = item
            .get("name")
            .or_else(|| item.get("function").and_then(|f| f.get("name")))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        let Some(name) = named else {
            out.unreadable
                .push("tool entry carries no non-empty string `name`".to_string());
            continue;
        };
        let params = item
            .get("parameters")
            .or_else(|| item.get("input_schema"))
            .or_else(|| {
                item.get("function")
                    .and_then(|f| f.get("parameters").or_else(|| f.get("input_schema")))
            });
        match params {
            None => out.unreadable.push(format!(
                "{name}: no `parameters` key, so calls are admitted"
            )),
            Some(Value::Null) => out.unreadable.push(format!(
                "{name}: `parameters` is null, so calls are admitted"
            )),
            Some(schema) if schema.is_object() => out.entries.push((name, schema.clone())),
            Some(schema) => out.unreadable.push(format!(
                "{name}: `parameters` is {}, not an object, so calls are admitted",
                json_kind_of(schema)
            )),
        }
    }
    out
}

/// Classify one completed call's `arguments` bytes against the schema the
/// request declared for `name`.
///
/// The only reason this returns is the new literal
/// `"arguments-not-in-schema"`: the arguments parsed, are a JSON object, and
/// that object violates the declared schema. Every other outcome is `None`,
/// deliberately - unparsable bytes belong to `arguments-not-parseable`
/// (`server.rs:2437`) and a non-object document to `arguments-not-a-json-object`
/// (`:2427`), so recycling either name here would be the mislabel this row
/// exists to remove.
pub fn validate_arguments(
    name: &str,
    arguments_bytes: &str,
    schema: &Value,
) -> Option<&'static str> {
    if name.is_empty() {
        // No name, nothing declared to check against: `name-missing` (`:2433`)
        // is the wire gate's call, not this one's.
        return None;
    }
    if !schema.is_object() {
        return None;
    }
    let Ok(args) = serde_json::from_str::<Value>(arguments_bytes) else {
        return None;
    };
    if !args.is_object() {
        return None;
    }
    if schema_allows(&args, schema, 0) {
        None
    } else {
        Some("arguments-not-in-schema")
    }
}

const X03_MAX_SCHEMA_DEPTH: u32 = 8;

/// The JSON-Schema subset this law evaluates: `type`, `required`, `properties`,
/// `items`, `enum` and the `additionalProperties` unknown-property policy. Any
/// other clause is not a constraint this server can check, so it does not
/// refuse - an unevaluated clause admitting follows the same rule as an absent
/// schema, which is why no call is refused on a spelling the validator has
/// never seen.
fn schema_allows(value: &Value, schema: &Value, depth: u32) -> bool {
    let Value::Object(rules) = schema else {
        return true;
    };
    if let Some(spec) = rules.get("type")
        && !type_allows(spec, value) {
            return false;
        }
    if let Some(Value::Array(members)) = rules.get("enum")
        && !members.iter().any(|member| member == value) {
            return false;
        }
    if let Value::Object(fields) = value {
        if let Some(Value::Array(required)) = rules.get("required") {
            for key in required {
                if let Some(key) = key.as_str()
                    && !fields.contains_key(key) {
                        return false;
                    }
            }
        }
        let properties = rules.get("properties").and_then(|p| p.as_object());
        if let Some(Value::Bool(allow_extra)) = rules.get("additionalProperties")
            && !*allow_extra {
                match properties {
                    Some(declared) => {
                        for key in fields.keys() {
                            if !declared.contains_key(key) {
                                return false;
                            }
                        }
                    }
                    None => {
                        if !fields.is_empty() {
                            return false;
                        }
                    }
                }
            }
        if depth < X03_MAX_SCHEMA_DEPTH
            && let Some(declared) = properties {
                for (key, sub) in declared {
                    if let Some(field) = fields.get(key)
                        && !schema_allows(field, sub, depth + 1) {
                            return false;
                        }
                }
            }
    }
    if let Value::Array(elems) = value
        && let Some(items) = rules.get("items")
            && depth < X03_MAX_SCHEMA_DEPTH {
                for element in elems {
                    if !schema_allows(element, items, depth + 1) {
                        return false;
                    }
                }
            }
    true
}

fn type_allows(spec: &Value, value: &Value) -> bool {
    match spec {
        Value::String(name) => single_type_allows(name, value),
        Value::Array(any_of) => any_of
            .iter()
            .filter_map(|t| t.as_str())
            .any(|name| single_type_allows(name, value)),
        _ => true,
    }
}

fn single_type_allows(name: &str, value: &Value) -> bool {
    match name {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_f64() || value.is_i64() || value.is_u64(),
        "integer" => value.is_i64() || value.is_u64(),
        // An unknown `type` spelling is not a licence to reject.
        _ => true,
    }
}

impl StreamParser {
    /// The schema-aware constructor. `server.rs:2985` switches to this when the
    /// RESIDUAL hunk lands; until then every shipped parser is built by
    /// `StreamParser::new`, carries an empty table and therefore admits
    /// everything - which is why landing this file changes no wire behaviour
    /// yet, and why the row reports RESIDUAL rather than DONE.
    pub fn with_schemas(
        enable_thinking: bool,
        declared_tools: Vec<String>,
        schemas: DeclaredSchemas,
    ) -> Self {
        StreamParser {
            is_thinking: enable_thinking,
            buffer: String::new(),
            pending_think_ws: String::new(),
            strip_leading_ws: false,
            open_tool_scan_pos: 0,
            declared_tools,
            call_id_counter: 1,
            schemas,
        }
    }
}

/// Layer-6B On-GPU Constrained Decoding Grammar Engine (`JSON Object`, `JSON Schema`,
/// and `ReAct Tool Call` FSM + `DFlash-2` speculative verify chain masks).
///
/// Produces a dense `[u32; GRAMMAR_MASK_WORDS]` (`31,040 B` = `30.31 KiB`) bitmask matching
/// `fused_st_sample.rs` (`bit v & 31` of `word v >> 5`: `1 = allowed`, `0 = masked -INF`).
/// Hosted inside `tool_parser.rs` so `crates/engine/src/lib.rs` `mod_list_law` (`41/41`) is
/// preserved with zero new files.
pub mod grammar {
    use super::DeclaredSchemas;
    use crate::detokenizer::{DetokTable, DETOK_FLAG_EOS, DETOK_FLAG_SPECIAL};
    use serde_json::Value;
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    /// Padded Qwen3.8 vocabulary size matching GPU `fused_st_sample.rs`.
    pub const GRAMMAR_VOCAB_SIZE: usize = 248_320;
    /// Number of `u32` words in one vocab bitmask (`248_320 / 32 = 7_760`).
    pub const GRAMMAR_MASK_WORDS: usize = 7_760;

    const _: () = assert!(GRAMMAR_MASK_WORDS * 32 == GRAMMAR_VOCAB_SIZE);

    const MAX_PDA_DEPTH: usize = 32;

    fn zero_mask() -> Box<[u32; GRAMMAR_MASK_WORDS]> {
        vec![0u32; GRAMMAR_MASK_WORDS]
            .into_boxed_slice()
            .try_into().expect("fixed grammar mask len")
    }

    #[inline(always)]
    fn set_bit(mask: &mut [u32; GRAMMAR_MASK_WORDS], id: usize) {
        if id < GRAMMAR_VOCAB_SIZE {
            mask[id >> 5] |= 1u32 << (id & 31);
        }
    }

    #[inline(always)]
    fn clear_bit(mask: &mut [u32; GRAMMAR_MASK_WORDS], id: usize) {
        if id < GRAMMAR_VOCAB_SIZE {
            mask[id >> 5] &= !(1u32 << (id & 31));
        }
    }

    #[inline(always)]
    pub fn is_bit_set(mask: &[u32; GRAMMAR_MASK_WORDS], id: usize) -> bool {
        if id >= GRAMMAR_VOCAB_SIZE {
            return false;
        }
        ((mask[id >> 5] >> (id & 31)) & 1) != 0
    }

    #[inline(always)]
    fn is_json_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    #[inline(always)]
    fn is_xml_ident_byte(b: u8) -> bool {
        b >= 0x20 && !is_json_ws(b) && b != b'<' && b != b'>'
    }

    #[inline]
    fn bytes_contains_subslice(hay: &[u8], needle: &[u8]) -> bool {
        hay.len() >= needle.len() && hay.windows(needle.len()).any(|w| w == needle)
    }

    fn is_plausible_json_num_start(trimmed: &[u8]) -> bool {
        let mut pda = JsonPda {
            state: PdaState::ExpectValue,
            stack: [Container::Object; MAX_PDA_DEPTH],
            depth: 1,
            allow_float_in_num: true,
        };
        for (idx, &b) in trimmed.iter().enumerate() {
            if idx > 0 && !matches!(pda.state, PdaState::InNumber(_)) {
                return true;
            }
            if !pda.step_byte(b) {
                if idx > 0
                    && b == b']'
                    && matches!(
                        pda.state,
                        PdaState::InNumber(
                            NumPhase::Zero | NumPhase::Int | NumPhase::Frac | NumPhase::ExpDigits
                        )
                    )
                {
                    return true;
                }
                return false;
            }
        }
        true
    }

    /// Classify a `string_exit_candidate` from `InString { is_key: true, esc: 0 }`:
    /// `0` = dead, `1` = context-independent base exit, `3` = complex (starts value past `:`).
    fn classify_string_exit_key(raw: &[u8]) -> u8 {
        let mut pda = JsonPda {
            state: PdaState::InString {
                is_key: true,
                esc: 0,
            },
            stack: [Container::Object; MAX_PDA_DEPTH],
            depth: 1,
            allow_float_in_num: true,
        };
        for &b in raw {
            let prev_state = pda.state;
            if !pda.step_byte(b) {
                return 0;
            }
            if matches!(prev_state, PdaState::ExpectValue) && !is_json_ws(b) {
                return 3;
            }
        }
        1
    }

    /// True if `raw` is valid from root `InString { is_key: false, esc: 0 }` (`after_value == Done`).
    fn classify_string_exit_done(raw: &[u8]) -> bool {
        let mut pda = JsonPda {
            state: PdaState::InString {
                is_key: false,
                esc: 0,
            },
            stack: [Container::Object; MAX_PDA_DEPTH],
            depth: 0,
            allow_float_in_num: true,
        };
        for &b in raw {
            if !pda.step_byte(b) {
                return false;
            }
        }
        true
    }

    /// Classify a `string_exit_candidate` from `InString { is_key: false, esc: 0 }` inside an Object:
    /// `0` = dead, `1` = always valid (`obj_always`), `2` = valid iff `!missing_req` (`obj_close`),
    /// `3` = complex (closes multiple containers or opens next key string).
    fn classify_string_exit_obj(raw: &[u8]) -> u8 {
        let mut pda = JsonPda {
            state: PdaState::InString {
                is_key: false,
                esc: 0,
            },
            stack: [Container::Object; MAX_PDA_DEPTH],
            depth: 1,
            allow_float_in_num: true,
        };
        let mut saw_close_brace = false;
        let mut entered_next_key = false;
        for &b in raw {
            let prev_depth = pda.depth;
            let prev_state = pda.state;
            if !pda.step_byte(b) {
                if saw_close_brace {
                    return 3;
                }
                return 0;
            }
            if pda.depth < prev_depth {
                saw_close_brace = true;
            } else if saw_close_brace && !is_json_ws(b) {
                return 3;
            }
            if matches!(prev_state, PdaState::ObjKey) && b == b'"' {
                entered_next_key = true;
            }
            if entered_next_key || pda.depth > 1 {
                return 3;
            }
        }
        if saw_close_brace {
            2
        } else {
            1
        }
    }

    /// Classify a `string_exit_candidate` from `InString { is_key: false, esc: 0 }` inside an Array:
    /// `0` = dead, `1` = always valid (`arr_base`), `3` = complex (closes `>= 2` containers or starts next value).
    fn classify_string_exit_arr(raw: &[u8]) -> u8 {
        let mut pda = JsonPda {
            state: PdaState::InString {
                is_key: false,
                esc: 0,
            },
            stack: [Container::Array; MAX_PDA_DEPTH],
            depth: 1,
            allow_float_in_num: true,
        };
        let mut saw_close_bracket = false;
        for &b in raw {
            let prev_depth = pda.depth;
            let prev_state = pda.state;
            if !pda.step_byte(b) {
                if saw_close_bracket {
                    return 3;
                }
                return 0;
            }
            if pda.depth < prev_depth {
                saw_close_bracket = true;
            } else if saw_close_bracket && !is_json_ws(b) {
                return 3;
            }
            if matches!(prev_state, PdaState::ExpectValue) && !is_json_ws(b) {
                return 3;
            }
        }
        1
    }

    /// Boot-time vocabulary index classifying all `<= 248,320` tokens into context-independent
    /// bitmasks, trimmed-whitespace structural buckets (`ws_prefix_buckets`, killing the
    /// `start_byte_buckets[b' ']` scan), literal/number micro-buckets, precomputed string-exit
    /// masks, and XML tool-call masks for `< 5–15 us` per-step CPU mask materialization (`L6-G1`).
    pub struct VocabGrammarIndex {
        table: Arc<DetokTable>,
        vocab_len: usize,
        all_valid: Box<[u32; GRAMMAR_MASK_WORDS]>,
        eos_mask: Box<[u32; GRAMMAR_MASK_WORDS]>,
        ws_only: Box<[u32; GRAMMAR_MASK_WORDS]>,
        think_open: Box<[u32; GRAMMAR_MASK_WORDS]>,
        tool_open: Box<[u32; GRAMMAR_MASK_WORDS]>,
        tool_close: Box<[u32; GRAMMAR_MASK_WORDS]>,
        ci_string_interior: Box<[u32; GRAMMAR_MASK_WORDS]>,
        /// Precomputed `ws* + '"' + safe_str_chars*` bitmask for fast `ExpectValue` string start.
        ws_quote_string_open_mask: Box<[u32; GRAMMAR_MASK_WORDS]>,
        ws_quote_complex: Vec<u32>,
        /// Precomputed context-independent string-exit masks (replaces 15K-token loop in `InString`).
        str_key_exit_base: Box<[u32; GRAMMAR_MASK_WORDS]>,
        str_key_exit_complex: Vec<u32>,
        str_val_exit_done: Box<[u32; GRAMMAR_MASK_WORDS]>,
        str_val_exit_obj_always: Box<[u32; GRAMMAR_MASK_WORDS]>,
        str_val_exit_obj_close: Box<[u32; GRAMMAR_MASK_WORDS]>,
        str_val_exit_obj_complex: Vec<u32>,
        str_val_exit_arr_base: Box<[u32; GRAMMAR_MASK_WORDS]>,
        str_val_exit_arr_complex: Vec<u32>,
        /// Precomputed XML tool-call acceleration masks (`L6-G1`).
        xml_no_param_close: Box<[u32; GRAMMAR_MASK_WORDS]>,
        xml_has_param_close: Vec<u32>,
        xml_tag_ident: Box<[u32; GRAMMAR_MASK_WORDS]>,
        xml_ident_gt_candidates: Vec<u32>,
        /// Raw first-byte buckets (used when leading whitespace is NOT skipped, e.g., `InNumber`/keys/enums).
        start_byte_buckets: Box<[Vec<u32>; 256]>,
        /// Trimmed-leading-JSON-whitespace first non-ws byte buckets: kills `start_byte_buckets[b' ']` scan!
        ws_prefix_buckets: Box<[Vec<u32>; 256]>,
        /// Tiny pre-filtered literal buckets `[True, False, Null]` for `ExpectValue` and `InLit`.
        lit_start_buckets: [Vec<u32>; 3],
        lit_cont_buckets: [[Vec<u32>; 5]; 3],
        /// Pre-filtered plausible JSON number start tokens (`ws* + ('-' | '0'..='9')`).
        num_start_candidates: Vec<u32>,
        eos_ids: HashSet<u32>,
        think_open_ids: HashSet<u32>,
        think_close_ids: HashSet<u32>,
        tool_open_ids: HashSet<u32>,
        tool_close_ids: HashSet<u32>,
    }

    impl VocabGrammarIndex {
        /// Build once at server boot from the shared `DetokTable` (parallelized across CPU cores
        /// for full `248K` vocabularies).
        pub fn from_detok_table(table: Arc<DetokTable>) -> Self {
            let vocab_len = table.len().min(GRAMMAR_VOCAB_SIZE);
            let mut all_valid = zero_mask();
            let mut eos_mask = zero_mask();
            let mut ws_only = zero_mask();
            let mut think_open = zero_mask();
            let mut tool_open = zero_mask();
            let mut tool_close = zero_mask();
            let mut ci_string_interior = zero_mask();
            let mut ws_quote_string_open_mask = zero_mask();
            let mut ws_quote_complex = Vec::new();
            let mut str_key_exit_base = zero_mask();
            let mut str_key_exit_complex = Vec::new();
            let mut str_val_exit_done = zero_mask();
            let mut str_val_exit_obj_always = zero_mask();
            let mut str_val_exit_obj_close = zero_mask();
            let mut str_val_exit_obj_complex = Vec::new();
            let mut str_val_exit_arr_base = zero_mask();
            let mut str_val_exit_arr_complex = Vec::new();
            let mut xml_no_param_close = zero_mask();
            let mut xml_has_param_close = Vec::new();
            let mut xml_tag_ident = zero_mask();
            let mut xml_ident_gt_candidates = Vec::new();
            let mut string_exit_candidates = Vec::new();
            let mut start_byte_buckets: Box<[Vec<u32>; 256]> =
                Box::new(std::array::from_fn(|_| Vec::new()));
            let mut ws_prefix_buckets: Box<[Vec<u32>; 256]> =
                Box::new(std::array::from_fn(|_| Vec::new()));
            let mut lit_start_buckets: [Vec<u32>; 3] = std::array::from_fn(|_| Vec::new());
            let mut lit_cont_buckets: [[Vec<u32>; 5]; 3] =
                std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
            let mut num_start_candidates = Vec::new();
            let mut eos_ids = HashSet::new();
            let mut think_open_ids = HashSet::new();
            let mut think_close_ids = HashSet::new();
            let mut tool_open_ids = HashSet::new();
            let mut tool_close_ids = HashSet::new();

            // Classify token flags in parallel chunks for large vocabs (>= 16K).
            // Per-token tag bits:
            //   bit 0: non-special regular token (goes into buckets)
            //   bit 1: ws_only
            //   bit 2: ci_string_interior
            //   bit 3: string_exit_candidate
            //   bit 4: eos
            //   bit 5: think_open
            //   bit 6: think_close
            //   bit 7: tool_open
            //   second u8 bit 0: tool_close
            let classify_range = |tbl: &DetokTable, start: usize, end: usize| -> Vec<(u8, u8)> {
                let mut out = Vec::with_capacity(end - start);
                for id in start..end {
                    let fl = tbl.special_flag(id as u32);
                    let raw = tbl.bytes(id as u32).unwrap_or(&[]);
                    let mut tag0 = 0u8;
                    let mut tag1 = 0u8;
                    if (fl & DETOK_FLAG_EOS) != 0 {
                        tag0 |= 1 << 4;
                    }
                    match raw {
                        b"<think>" => tag0 |= 1 << 5,
                        b"</think>" => tag0 |= 1 << 6,
                        b"<tool_call>" => tag0 |= 1 << 7,
                        b"</tool_call>" => tag1 |= 1 << 0,
                        _ => {}
                    }
                    let is_special = (fl & DETOK_FLAG_SPECIAL) != 0
                        || (fl & DETOK_FLAG_EOS) != 0
                        || (tag0 & ((1 << 5) | (1 << 6) | (1 << 7))) != 0
                        || (tag1 & 1) != 0;
                    if !is_special && !raw.is_empty() {
                        tag0 |= 1 << 0;
                        if raw.iter().all(|&b| is_json_ws(b)) {
                            tag0 |= 1 << 1;
                        }
                        let mut has_ctrl = false;
                        let mut has_quote_or_bs = false;
                        for &b in raw {
                            if b < 0x20 {
                                has_ctrl = true;
                                break;
                            }
                            if b == b'"' || b == b'\\' {
                                has_quote_or_bs = true;
                            }
                        }
                        if !has_ctrl && !has_quote_or_bs {
                            tag0 |= 1 << 2;
                        } else if has_quote_or_bs
                            || raw.iter().any(|&b| b == b'"' || b == b'\\')
                        {
                            tag0 |= 1 << 3;
                        }
                    }
                    out.push((tag0, tag1));
                }
                out
            };

            let tags: Vec<(u8, u8)> = if vocab_len >= 16_384 {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .clamp(1, 8);
                let chunk = vocab_len.div_ceil(n_threads);
                let mut merged = Vec::with_capacity(vocab_len);
                std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    let tbl_ref = &*table;
                    for t in 0..n_threads {
                        let lo = t * chunk;
                        if lo >= vocab_len {
                            break;
                        }
                        let hi = (lo + chunk).min(vocab_len);
                        handles.push(s.spawn(move || classify_range(tbl_ref, lo, hi)));
                    }
                    for h in handles {
                        if let Ok(part) = h.join() {
                            merged.extend(part);
                        }
                    }
                });
                merged
            } else {
                classify_range(&table, 0, vocab_len)
            };

            const LIT_TARGETS: [&[u8]; 3] = [b"true", b"false", b"null"];

            for (id, &(tag0, tag1)) in tags.iter().enumerate() {
                set_bit(&mut all_valid, id);
                if (tag0 & (1 << 4)) != 0 {
                    set_bit(&mut eos_mask, id);
                    eos_ids.insert(id as u32);
                }
                if (tag0 & (1 << 5)) != 0 {
                    set_bit(&mut think_open, id);
                    think_open_ids.insert(id as u32);
                }
                if (tag0 & (1 << 6)) != 0 {
                    think_close_ids.insert(id as u32);
                }
                if (tag0 & (1 << 7)) != 0 {
                    set_bit(&mut tool_open, id);
                    tool_open_ids.insert(id as u32);
                }
                if (tag1 & 1) != 0 {
                    set_bit(&mut tool_close, id);
                    tool_close_ids.insert(id as u32);
                }
                if (tag0 & (1 << 0)) != 0 {
                    let id_u32 = id as u32;
                    if let Some(raw) = table.bytes(id_u32) {
                        if let Some(&b0) = raw.first() {
                            start_byte_buckets[b0 as usize].push(id_u32);
                        }
                        // Trimmed-whitespace first non-ws byte indexing (kills `b' '` scan!).
                        if let Some(k) = raw.iter().position(|&b| !is_json_ws(b)) {
                            let b_first = raw[k];
                            let trimmed = &raw[k..];
                            ws_prefix_buckets[b_first as usize].push(id_u32);
                            match b_first {
                                b't' if b"true".starts_with(trimmed)
                                    || trimmed.starts_with(b"true") =>
                                {
                                    lit_start_buckets[0].push(id_u32);
                                }
                                b'f' if b"false".starts_with(trimmed)
                                    || trimmed.starts_with(b"false") =>
                                {
                                    lit_start_buckets[1].push(id_u32);
                                }
                                b'n' if b"null".starts_with(trimmed)
                                    || trimmed.starts_with(b"null") =>
                                {
                                    lit_start_buckets[2].push(id_u32);
                                }
                                b'-' | b'0'..=b'9' => {
                                    if is_plausible_json_num_start(trimmed) {
                                        num_start_candidates.push(id_u32);
                                    }
                                }
                                b'"' => {
                                    let after_q = &trimmed[1..];
                                    if after_q
                                        .iter()
                                        .all(|&b| b >= 0x20 && b != b'"' && b != b'\\')
                                    {
                                        set_bit(&mut ws_quote_string_open_mask, id);
                                    } else if after_q.iter().any(|&b| b == b'"' || b == b'\\') {
                                        ws_quote_complex.push(id_u32);
                                    }
                                }
                                _ => {}
                            }
                        }
                        // Continuation micro-buckets for `InLit { kind, pos }`.
                        for (ki, target) in LIT_TARGETS.iter().enumerate() {
                            for pos in 1..target.len() {
                                let rem = &target[pos..];
                                if rem.starts_with(raw) || raw.starts_with(rem) {
                                    lit_cont_buckets[ki][pos].push(id_u32);
                                }
                            }
                        }
                        // XML tool-call masks.
                        if bytes_contains_subslice(raw, b"</parameter>") {
                            xml_has_param_close.push(id_u32);
                        } else {
                            set_bit(&mut xml_no_param_close, id);
                        }
                        if raw.iter().all(|&b| is_xml_ident_byte(b)) {
                            set_bit(&mut xml_tag_ident, id);
                        } else if let Some(gt_pos) = raw.iter().position(|&b| b == b'>')
                            && raw[..gt_pos].iter().all(|&b| is_xml_ident_byte(b)) {
                                xml_ident_gt_candidates.push(id_u32);
                            }
                    }
                    if (tag0 & (1 << 1)) != 0 {
                        set_bit(&mut ws_only, id);
                    }
                    if (tag0 & (1 << 2)) != 0 {
                        set_bit(&mut ci_string_interior, id);
                    }
                    if (tag0 & (1 << 3)) != 0 {
                        string_exit_candidates.push(id_u32);
                    }
                }
            }

            // Precompute exact context-independent string-exit bitmasks once at boot.
            for &tok_id in &string_exit_candidates {
                let raw = table.bytes(tok_id).unwrap_or(&[]);
                match classify_string_exit_key(raw) {
                    1 => set_bit(&mut str_key_exit_base, tok_id as usize),
                    3 => str_key_exit_complex.push(tok_id),
                    _ => {}
                }
                if classify_string_exit_done(raw) {
                    set_bit(&mut str_val_exit_done, tok_id as usize);
                }
                match classify_string_exit_obj(raw) {
                    1 => set_bit(&mut str_val_exit_obj_always, tok_id as usize),
                    2 => set_bit(&mut str_val_exit_obj_close, tok_id as usize),
                    3 => str_val_exit_obj_complex.push(tok_id),
                    _ => {}
                }
                match classify_string_exit_arr(raw) {
                    1 => set_bit(&mut str_val_exit_arr_base, tok_id as usize),
                    3 => str_val_exit_arr_complex.push(tok_id),
                    _ => {}
                }
            }

            Self {
                table,
                vocab_len,
                all_valid,
                eos_mask,
                ws_only,
                think_open,
                tool_open,
                tool_close,
                ci_string_interior,
                ws_quote_string_open_mask,
                ws_quote_complex,
                str_key_exit_base,
                str_key_exit_complex,
                str_val_exit_done,
                str_val_exit_obj_always,
                str_val_exit_obj_close,
                str_val_exit_obj_complex,
                str_val_exit_arr_base,
                str_val_exit_arr_complex,
                xml_no_param_close,
                xml_has_param_close,
                xml_tag_ident,
                xml_ident_gt_candidates,
                start_byte_buckets,
                ws_prefix_buckets,
                lit_start_buckets,
                lit_cont_buckets,
                num_start_candidates,
                eos_ids,
                think_open_ids,
                think_close_ids,
                tool_open_ids,
                tool_close_ids,
            }
        }

        #[inline]
        pub fn vocab_len(&self) -> usize {
            self.vocab_len
        }

        #[inline]
        pub fn table(&self) -> &Arc<DetokTable> {
            &self.table
        }
    }

    /// Constrained decoding specification parsed from `response_format` or `tools`.
    #[derive(Debug, Clone)]
    pub enum GrammarSpec {
        /// `response_format: { "type": "json_object" }`
        JsonObject { allow_think: bool },
        /// `response_format: { "type": "json_schema", "json_schema": { ... } }`
        JsonSchema {
            name: String,
            schema: Value,
            strict: bool,
            allow_think: bool,
        },
        /// ReAct tool-call decoding (`<think>` free -> `<tool_call>` constrained JSON/XML -> `</tool_call>`).
        ReactToolCall {
            declared_tools: Vec<String>,
            schemas: DeclaredSchemas,
            allow_think: bool,
        },
        /// Forced tool call (`tool_choice: "required"` or named function `{"type":"function","function":{"name":...}}`).
        /// Allows optional `<think>...</think>` when `allow_think == true`, then forces `<tool_call>`
        /// (JSON or Qwen XML) for a declared tool (or `forced_tool`), blocking EOS until at least one
        /// valid tool call closes.
        ForcedToolCall {
            declared_tools: Vec<String>,
            schemas: DeclaredSchemas,
            forced_tool: Option<String>,
            allow_think: bool,
        },
    }

    /// Build a collision-free canonical key string for `GrammarCache` deduplication (`L6-G2`).
    pub fn canonical_grammar_key(spec: &GrammarSpec) -> String {
        match spec {
            GrammarSpec::JsonObject { allow_think } => {
                format!("json_object|think={allow_think}")
            }
            GrammarSpec::JsonSchema {
                name,
                schema,
                strict,
                allow_think,
            } => {
                let s = serde_json::to_string(schema)
                    .expect("serde_json::Value serialization is infallible");
                format!("json_schema|name={name}|strict={strict}|think={allow_think}|schema={s}")
            }
            GrammarSpec::ReactToolCall {
                declared_tools,
                schemas,
                allow_think,
            } => {
                let mut out = format!(
                    "react|think={allow_think}|tools={}",
                    declared_tools.join(",")
                );
                for (k, v) in &schemas.entries {
                    out.push('|');
                    out.push_str(k);
                    out.push('=');
                    let s = serde_json::to_string(v)
                        .expect("serde_json::Value serialization is infallible");
                    out.push_str(&s);
                }
                out
            }
            GrammarSpec::ForcedToolCall {
                declared_tools,
                schemas,
                forced_tool,
                allow_think,
            } => {
                let mut out = format!(
                    "forced|think={allow_think}|forced={}|tools={}",
                    forced_tool.as_deref().unwrap_or("*"),
                    declared_tools.join(",")
                );
                for (k, v) in &schemas.entries {
                    out.push('|');
                    out.push_str(k);
                    out.push('=');
                    let s = serde_json::to_string(v)
                        .expect("serde_json::Value serialization is infallible");
                    out.push_str(&s);
                }
                out
            }
        }
    }

    fn build_react_root_schema(declared_tools: &[String], schemas: &DeclaredSchemas) -> Value {
        let mut root = serde_json::Map::new();
        root.insert("type".into(), Value::String("object".into()));
        root.insert(
            "required".into(),
            Value::Array(vec![
                Value::String("name".into()),
                Value::String("arguments".into()),
            ]),
        );
        let mut props = serde_json::Map::new();
        let mut name_schema = serde_json::Map::new();
        name_schema.insert("type".into(), Value::String("string".into()));
        if !declared_tools.is_empty() {
            name_schema.insert(
                "enum".into(),
                Value::Array(
                    declared_tools
                        .iter()
                        .map(|t| Value::String(t.clone()))
                        .collect(),
                ),
            );
        }
        props.insert("name".into(), Value::Object(name_schema));
        // For single-tool calls bind directly; for multi-tool calls `GrammarFsm` dynamically
        // dispatches `schemas.schema_for(chosen_tool)` as soon as `"name"` is parsed.
        let args_schema = if declared_tools.len() == 1 {
            schemas
                .schema_for(&declared_tools[0])
                .cloned()
                .unwrap_or_else(|| serde_json::json!({ "type": "object" }))
        } else {
            serde_json::json!({ "type": "object" })
        };
        props.insert("arguments".into(), args_schema);
        root.insert("properties".into(), Value::Object(props));
        root.insert("additionalProperties".into(), Value::Bool(false));
        Value::Object(root)
    }

    /// Pre-compiled reusable grammar artifact (`L6-G2`): eliminates repeated root-schema
    /// construction and `Value` traversal across requests sharing identical schemas/tools.
    #[derive(Debug, Clone)]
    pub struct CompiledGrammar {
        spec: GrammarSpec,
        canonical_key: String,
        root_schema: Option<Value>,
        strict: bool,
        root_is_object: bool,
        effective_tools: Vec<String>,
    }

    impl CompiledGrammar {
        pub fn compile(spec: GrammarSpec) -> Arc<Self> {
            let canonical_key = canonical_grammar_key(&spec);
            let (root_schema, strict, root_is_object, effective_tools) = match &spec {
                GrammarSpec::JsonObject { .. } => (None, false, true, Vec::new()),
                GrammarSpec::JsonSchema { schema, strict, .. } => {
                    let root_is_object = schema_allowed_types(schema)
                        .map(|b| b == (1 << 0))
                        .unwrap_or_else(|| schema.get("properties").is_some());
                    (Some(schema.clone()), *strict, root_is_object, Vec::new())
                }
                GrammarSpec::ReactToolCall {
                    declared_tools,
                    schemas,
                    ..
                } => (
                    Some(build_react_root_schema(declared_tools, schemas)),
                    false,
                    true,
                    declared_tools.clone(),
                ),
                GrammarSpec::ForcedToolCall {
                    declared_tools,
                    schemas,
                    forced_tool,
                    ..
                } => {
                    let eff = match forced_tool {
                        Some(name) => vec![name.clone()],
                        None => declared_tools.clone(),
                    };
                    (
                        Some(build_react_root_schema(&eff, schemas)),
                        false,
                        true,
                        eff,
                    )
                }
            };
            Arc::new(Self {
                spec,
                canonical_key,
                root_schema,
                strict,
                root_is_object,
                effective_tools,
            })
        }

        pub fn spec(&self) -> &GrammarSpec {
            &self.spec
        }

        pub fn canonical_key(&self) -> &str {
            &self.canonical_key
        }
    }

    /// Default `GrammarCache` capacity (`256` distinct compiled schemas/tool sets).
    pub const GRAMMAR_CACHE_DEFAULT_CAP: usize = 256;

    struct GrammarCacheInner {
        map: HashMap<String, Arc<CompiledGrammar>>,
        order: VecDeque<String>,
    }

    /// Thread-safe bounded `Arc<CompiledGrammar>` memoization cache (`L6-G2`).
    pub struct GrammarCache {
        inner: Mutex<GrammarCacheInner>,
        max_entries: usize,
        hits: AtomicU64,
        misses: AtomicU64,
    }

    impl Default for GrammarCache {
        fn default() -> Self {
            Self::new()
        }
    }

    impl GrammarCache {
        pub fn new() -> Self {
            Self::with_capacity(GRAMMAR_CACHE_DEFAULT_CAP)
        }

        pub fn with_capacity(max_entries: usize) -> Self {
            Self {
                inner: Mutex::new(GrammarCacheInner {
                    map: HashMap::new(),
                    order: VecDeque::new(),
                }),
                max_entries,
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
            }
        }

        pub fn get_or_compile(&self, spec: GrammarSpec) -> Arc<CompiledGrammar> {
            if self.max_entries == 0 {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return CompiledGrammar::compile(spec);
            }
            let key = canonical_grammar_key(&spec);
            {
                let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(hit) = guard.map.get(&key) {
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    return Arc::clone(hit);
                }
            }
            self.misses.fetch_add(1, Ordering::Relaxed);
            let compiled = CompiledGrammar::compile(spec);
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = guard.map.get(&key) {
                return Arc::clone(hit);
            }
            while guard.map.len() >= self.max_entries {
                if let Some(old) = guard.order.pop_front() {
                    guard.map.remove(&old);
                } else {
                    break;
                }
            }
            guard.order.push_back(key.clone());
            guard.map.insert(key, Arc::clone(&compiled));
            compiled
        }

        pub fn hits(&self) -> u64 {
            self.hits.load(Ordering::Relaxed)
        }

        pub fn misses(&self) -> u64 {
            self.misses.load(Ordering::Relaxed)
        }

        pub fn len(&self) -> usize {
            self.inner
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .map
                .len()
        }

        pub fn is_empty(&self) -> bool {
            self.len() == 0
        }

        pub fn clear(&self) {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.map.clear();
            guard.order.clear();
        }
    }

    impl GrammarSpec {
        /// Validate a JSON Schema object before admitting a `json_schema` request.
        pub fn validate_schema(schema: &Value) -> Result<(), String> {
            let Some(obj) = schema.as_object() else {
                return Err("json_schema.schema must be a JSON object".into());
            };
            if let Some(ty) = obj.get("type") {
                let valid_ty = |s: &str| {
                    matches!(
                        s,
                        "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
                    )
                };
                match ty {
                    Value::String(s) if valid_ty(s) => {}
                    Value::Array(arr)
                        if !arr.is_empty()
                            && arr.iter().all(|v| v.as_str().is_some_and(valid_ty)) => {}
                    _ => return Err("json_schema.schema has an unsupported `type` value".into()),
                }
            }
            if let Some(req) = obj.get("required") {
                let Some(arr) = req.as_array() else {
                    return Err("json_schema.schema `required` must be an array of strings".into());
                };
                if !arr.iter().all(|v| v.is_string()) {
                    return Err("json_schema.schema `required` entries must be strings".into());
                }
            }
            if let Some(props) = obj.get("properties")
                && !props.is_object() {
                    return Err("json_schema.schema `properties` must be a JSON object".into());
                }
            Ok(())
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Container {
        Object,
        Array,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum NumPhase {
        AfterMinus,
        Zero,
        Int,
        Dot,
        Frac,
        Exp,
        ExpSign,
        ExpDigits,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum LitKind {
        True,
        False,
        Null,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum PdaState {
        ExpectRootObject,
        ExpectValue,
        ObjKeyOrEnd,
        ObjKey,
        ObjColon,
        ObjCommaOrEnd,
        ArrValOrEnd,
        ArrCommaOrEnd,
        InString { is_key: bool, esc: u8 },
        InNumber(NumPhase),
        InLit { kind: LitKind, pos: u8 },
        Done,
    }

    /// Allocation-free `Copy` byte-level RFC 8259 JSON pushdown automaton (`~48 B`).
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct JsonPda {
        state: PdaState,
        stack: [Container; MAX_PDA_DEPTH],
        depth: usize,
        allow_float_in_num: bool,
    }

    impl JsonPda {
        fn new_root_object() -> Self {
            Self {
                state: PdaState::ExpectRootObject,
                stack: [Container::Object; MAX_PDA_DEPTH],
                depth: 0,
                allow_float_in_num: true,
            }
        }

        fn new_root_value() -> Self {
            Self {
                state: PdaState::ExpectValue,
                stack: [Container::Object; MAX_PDA_DEPTH],
                depth: 0,
                allow_float_in_num: true,
            }
        }

        #[inline(always)]
        fn after_value(&self) -> PdaState {
            if self.depth == 0 {
                PdaState::Done
            } else {
                match self.stack[self.depth - 1] {
                    Container::Object => PdaState::ObjCommaOrEnd,
                    Container::Array => PdaState::ArrCommaOrEnd,
                }
            }
        }

        #[inline(always)]
        fn can_finish_eos(&self) -> bool {
            match self.state {
                PdaState::Done => true,
                PdaState::InNumber(
                    NumPhase::Zero | NumPhase::Int | NumPhase::Frac | NumPhase::ExpDigits,
                ) if self.depth == 0 => true,
                _ => false,
            }
        }

        #[inline]
        fn step_byte(&mut self, b: u8) -> bool {
            match self.state {
                PdaState::ExpectRootObject => {
                    if is_json_ws(b) {
                        true
                    } else if b == b'{' && self.depth < MAX_PDA_DEPTH {
                        self.stack[self.depth] = Container::Object;
                        self.depth += 1;
                        self.state = PdaState::ObjKeyOrEnd;
                        true
                    } else {
                        false
                    }
                }
                PdaState::ExpectValue => self.step_value_start(b),
                PdaState::ObjKeyOrEnd => {
                    if is_json_ws(b) {
                        true
                    } else if b == b'}' && self.depth > 0 {
                        self.depth -= 1;
                        self.state = self.after_value();
                        true
                    } else if b == b'"' {
                        self.state = PdaState::InString {
                            is_key: true,
                            esc: 0,
                        };
                        true
                    } else {
                        false
                    }
                }
                PdaState::ObjKey => {
                    if is_json_ws(b) {
                        true
                    } else if b == b'"' {
                        self.state = PdaState::InString {
                            is_key: true,
                            esc: 0,
                        };
                        true
                    } else {
                        false
                    }
                }
                PdaState::ObjColon => {
                    if is_json_ws(b) {
                        true
                    } else if b == b':' {
                        self.state = PdaState::ExpectValue;
                        true
                    } else {
                        false
                    }
                }
                PdaState::ObjCommaOrEnd => {
                    if is_json_ws(b) {
                        true
                    } else if b == b',' {
                        self.state = PdaState::ObjKey;
                        true
                    } else if b == b'}' && self.depth > 0 {
                        self.depth -= 1;
                        self.state = self.after_value();
                        true
                    } else {
                        false
                    }
                }
                PdaState::ArrValOrEnd => {
                    if is_json_ws(b) {
                        true
                    } else if b == b']' && self.depth > 0 {
                        self.depth -= 1;
                        self.state = self.after_value();
                        true
                    } else {
                        self.step_value_start(b)
                    }
                }
                PdaState::ArrCommaOrEnd => {
                    if is_json_ws(b) {
                        true
                    } else if b == b',' {
                        self.state = PdaState::ExpectValue;
                        true
                    } else if b == b']' && self.depth > 0 {
                        self.depth -= 1;
                        self.state = self.after_value();
                        true
                    } else {
                        false
                    }
                }
                PdaState::InString { is_key, esc } => {
                    if esc == 0 {
                        if b == b'"' {
                            self.state = if is_key {
                                PdaState::ObjColon
                            } else {
                                self.after_value()
                            };
                            true
                        } else if b == b'\\' {
                            self.state = PdaState::InString { is_key, esc: 1 };
                            true
                        } else {
                            b >= 0x20
                        }
                    } else if esc == 1 {
                        if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                            self.state = PdaState::InString { is_key, esc: 0 };
                            true
                        } else if b == b'u' {
                            self.state = PdaState::InString { is_key, esc: 5 };
                            true
                        } else {
                            false
                        }
                    } else if b.is_ascii_hexdigit() {
                        self.state = PdaState::InString {
                            is_key,
                            esc: if esc == 2 { 0 } else { esc - 1 },
                        };
                        true
                    } else {
                        false
                    }
                }
                PdaState::InNumber(phase) => match phase {
                    NumPhase::AfterMinus => {
                        if b == b'0' {
                            self.state = PdaState::InNumber(NumPhase::Zero);
                            true
                        } else if b.is_ascii_digit() {
                            self.state = PdaState::InNumber(NumPhase::Int);
                            true
                        } else {
                            false
                        }
                    }
                    NumPhase::Zero => {
                        if b == b'.' && self.allow_float_in_num {
                            self.state = PdaState::InNumber(NumPhase::Dot);
                            true
                        } else if (b == b'e' || b == b'E') && self.allow_float_in_num {
                            self.state = PdaState::InNumber(NumPhase::Exp);
                            true
                        } else {
                            self.state = self.after_value();
                            self.step_byte(b)
                        }
                    }
                    NumPhase::Int => {
                        if b.is_ascii_digit() {
                            true
                        } else if b == b'.' && self.allow_float_in_num {
                            self.state = PdaState::InNumber(NumPhase::Dot);
                            true
                        } else if (b == b'e' || b == b'E') && self.allow_float_in_num {
                            self.state = PdaState::InNumber(NumPhase::Exp);
                            true
                        } else {
                            self.state = self.after_value();
                            self.step_byte(b)
                        }
                    }
                    NumPhase::Dot => {
                        if b.is_ascii_digit() {
                            self.state = PdaState::InNumber(NumPhase::Frac);
                            true
                        } else {
                            false
                        }
                    }
                    NumPhase::Frac => {
                        if b.is_ascii_digit() {
                            true
                        } else if b == b'e' || b == b'E' {
                            self.state = PdaState::InNumber(NumPhase::Exp);
                            true
                        } else {
                            self.state = self.after_value();
                            self.step_byte(b)
                        }
                    }
                    NumPhase::Exp => {
                        if b == b'+' || b == b'-' {
                            self.state = PdaState::InNumber(NumPhase::ExpSign);
                            true
                        } else if b.is_ascii_digit() {
                            self.state = PdaState::InNumber(NumPhase::ExpDigits);
                            true
                        } else {
                            false
                        }
                    }
                    NumPhase::ExpSign => {
                        if b.is_ascii_digit() {
                            self.state = PdaState::InNumber(NumPhase::ExpDigits);
                            true
                        } else {
                            false
                        }
                    }
                    NumPhase::ExpDigits => {
                        if b.is_ascii_digit() {
                            true
                        } else {
                            self.state = self.after_value();
                            self.step_byte(b)
                        }
                    }
                },
                PdaState::InLit { kind, pos } => {
                    let target: &[u8] = match kind {
                        LitKind::True => b"true",
                        LitKind::False => b"false",
                        LitKind::Null => b"null",
                    };
                    let idx = pos as usize;
                    if idx < target.len() && b == target[idx] {
                        if idx + 1 == target.len() {
                            self.state = self.after_value();
                        } else {
                            self.state = PdaState::InLit { kind, pos: pos + 1 };
                        }
                        true
                    } else {
                        false
                    }
                }
                PdaState::Done => is_json_ws(b),
            }
        }

        #[inline]
        fn step_value_start(&mut self, b: u8) -> bool {
            if is_json_ws(b) {
                true
            } else if b == b'{' && self.depth < MAX_PDA_DEPTH {
                self.stack[self.depth] = Container::Object;
                self.depth += 1;
                self.state = PdaState::ObjKeyOrEnd;
                true
            } else if b == b'[' && self.depth < MAX_PDA_DEPTH {
                self.stack[self.depth] = Container::Array;
                self.depth += 1;
                self.state = PdaState::ArrValOrEnd;
                true
            } else if b == b'"' {
                self.state = PdaState::InString {
                    is_key: false,
                    esc: 0,
                };
                true
            } else if b == b'-' {
                self.state = PdaState::InNumber(NumPhase::AfterMinus);
                true
            } else if b == b'0' {
                self.state = PdaState::InNumber(NumPhase::Zero);
                true
            } else if b.is_ascii_digit() {
                self.state = PdaState::InNumber(NumPhase::Int);
                true
            } else if b == b't' {
                self.state = PdaState::InLit {
                    kind: LitKind::True,
                    pos: 1,
                };
                true
            } else if b == b'f' {
                self.state = PdaState::InLit {
                    kind: LitKind::False,
                    pos: 1,
                };
                true
            } else if b == b'n' {
                self.state = PdaState::InLit {
                    kind: LitKind::Null,
                    pos: 1,
                };
                true
            } else {
                false
            }
        }
    }

    #[derive(Debug, Clone)]
    struct ObjectFrame {
        schema: Option<Arc<Value>>,
        required: Vec<String>,
        allowed_keys: Option<Vec<String>>,
        seen_keys: HashSet<String>,
        pending_key: Option<String>,
    }

    impl ObjectFrame {
        fn from_schema(schema: Option<Value>, strict: bool) -> Self {
            Self::from_schema_arc(schema.map(Arc::new), strict)
        }

        fn from_schema_arc(schema: Option<Arc<Value>>, strict: bool) -> Self {
            let mut required = Vec::new();
            let mut allowed_keys = None;
            if let Some(s) = &schema
                && let Value::Object(map) = s.as_ref() {
                    if let Some(Value::Array(req)) = map.get("required") {
                        for k in req {
                            if let Some(ks) = k.as_str() {
                                required.push(ks.to_string());
                            }
                        }
                    }
                    let closed = strict
                        || matches!(map.get("additionalProperties"), Some(Value::Bool(false)));
                    if closed
                        && let Some(Value::Object(props)) = map.get("properties") {
                            allowed_keys = Some(props.keys().cloned().collect());
                        }
                }
            Self {
                schema,
                required,
                allowed_keys,
                seen_keys: HashSet::new(),
                pending_key: None,
            }
        }

        fn all_required_seen(&self) -> bool {
            self.required.iter().all(|k| self.seen_keys.contains(k))
        }

        fn property_schema(&self, key: &str) -> Option<Value> {
            self.schema
                .as_ref()
                .and_then(|s| s.get("properties"))
                .and_then(|p| p.get(key))
                .cloned()
        }

        fn remaining_allowed_keys(&self) -> Option<Vec<&str>> {
            let keys = self.allowed_keys.as_ref()?;
            Some(
                keys.iter()
                    .filter(|k| !self.seen_keys.contains(k.as_str()))
                    .map(|k| k.as_str())
                    .collect(),
            )
        }
    }

    #[derive(Debug, Clone)]
    enum SchemaFrame {
        Object(ObjectFrame),
        Array { item_schema: Option<Value> },
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum XmlParamMode {
        /// String or untyped parameter: arbitrary bytes until `</parameter>`.
        FreeText,
        /// Strictly non-string JSON parameter (integer, number, boolean, null, array, object).
        TypedJson {
            pda: JsonPda,
            allowed_types: u8,
            enum_lits: Option<Vec<Vec<u8>>>,
            val_buf: Vec<u8>,
            started_value: bool,
        },
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum XmlState {
        ExpectFuncTag { pos: usize },
        InFuncName,
        AfterFuncOrParam,
        InOpenOrCloseTag { tag_buf: Vec<u8> },
        InParamName,
        InParamValue {
            close_match: usize,
            mode: XmlParamMode,
        },
        ExpectToolClose { pos: usize },
        Done,
    }

    /// Constrained byte-level FSM for Qwen3.8 native XML tool calls (`L6-G1`):
    /// `<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>`.
    /// Enforces declared function names, dynamic per-tool schema lookup across multi-tool
    /// declarations, required parameters, closed `additionalProperties: false` key sets,
    /// and non-string parameter JSON type/enum syntax.
    #[derive(Debug, Clone)]
    struct XmlToolFsm {
        state: XmlState,
        func_name_buf: Vec<u8>,
        chosen_tool: Option<String>,
        param_frame: Option<ObjectFrame>,
        param_name_buf: Vec<u8>,
    }

    const XML_FUNC_OPEN: &[u8] = b"<function=";
    const XML_PARAM_OPEN: &[u8] = b"<parameter=";
    const XML_PARAM_CLOSE: &[u8] = b"</parameter>";
    const XML_FUNC_CLOSE: &[u8] = b"</function>";
    const XML_TOOL_CLOSE: &[u8] = b"</tool_call>";
    const XML_TOOL_OPEN: &[u8] = b"<tool_call>";

    impl XmlToolFsm {
        fn new() -> Self {
            Self {
                state: XmlState::ExpectFuncTag { pos: 0 },
                func_name_buf: Vec::new(),
                chosen_tool: None,
                param_frame: None,
                param_name_buf: Vec::new(),
            }
        }

        fn can_close_func(&self) -> bool {
            self.param_frame
                .as_ref()
                .is_none_or(|f| f.all_required_seen())
        }

        fn can_open_param(&self) -> bool {
            if !self.can_close_func() {
                return true;
            }
            self.param_frame
                .as_ref()
                .and_then(|f| f.remaining_allowed_keys())
                .is_none_or(|keys| !keys.is_empty())
        }

        fn step_byte(
            &mut self,
            b: u8,
            declared_tools: &[String],
            schemas: Option<&DeclaredSchemas>,
        ) -> bool {
            let can_close = self.can_close_func();
            let can_open = self.can_open_param();
            let mut next_state: Option<XmlState> = None;
            let ok = match &mut self.state {
                XmlState::ExpectFuncTag { pos } => {
                    if *pos == 0 && is_json_ws(b) {
                        true
                    } else if b == XML_FUNC_OPEN[*pos] {
                        *pos += 1;
                        if *pos == XML_FUNC_OPEN.len() {
                            self.func_name_buf.clear();
                            next_state = Some(XmlState::InFuncName);
                        }
                        true
                    } else {
                        false
                    }
                }
                XmlState::InFuncName => {
                    if b == b'>' {
                        if self.func_name_buf.is_empty()
                            || (!declared_tools.is_empty()
                                && !declared_tools
                                    .iter()
                                    .any(|t| t.as_bytes() == self.func_name_buf.as_slice()))
                        {
                            false
                        } else {
                            let name = String::from_utf8_lossy(&self.func_name_buf).into_owned();
                            let schema = schemas.and_then(|s| s.schema_for(&name)).cloned();
                            self.param_frame = Some(ObjectFrame::from_schema(schema, false));
                            self.chosen_tool = Some(name);
                            next_state = Some(XmlState::AfterFuncOrParam);
                            true
                        }
                    } else if is_xml_ident_byte(b) {
                        self.func_name_buf.push(b);
                        !(!declared_tools.is_empty() && !declared_tools
                                .iter()
                                .any(|t| t.as_bytes().starts_with(self.func_name_buf.as_slice())))
                    } else {
                        false
                    }
                }
                XmlState::AfterFuncOrParam => {
                    if is_json_ws(b) {
                        true
                    } else if b == b'<' {
                        next_state = Some(XmlState::InOpenOrCloseTag { tag_buf: vec![b'<'] });
                        true
                    } else {
                        false
                    }
                }
                XmlState::InOpenOrCloseTag { tag_buf } => {
                    tag_buf.push(b);
                    if can_open && tag_buf.as_slice() == XML_PARAM_OPEN {
                        self.param_name_buf.clear();
                        next_state = Some(XmlState::InParamName);
                        true
                    } else if can_close && tag_buf.as_slice() == XML_FUNC_CLOSE {
                        next_state = Some(XmlState::ExpectToolClose { pos: 0 });
                        true
                    } else { (can_open && XML_PARAM_OPEN.starts_with(tag_buf.as_slice())) || (can_close && XML_FUNC_CLOSE.starts_with(tag_buf.as_slice())) }
                }
                XmlState::InParamName => {
                    if b == b'>' {
                        if self.param_name_buf.is_empty() {
                            false
                        } else {
                            let key_allowed = self
                                .param_frame
                                .as_ref()
                                .and_then(|f| f.remaining_allowed_keys())
                                .is_none_or(|allowed| {
                                    allowed
                                        .iter()
                                        .any(|k| k.as_bytes() == self.param_name_buf.as_slice())
                                });
                            if !key_allowed {
                                false
                            } else {
                                let key =
                                    String::from_utf8_lossy(&self.param_name_buf).into_owned();
                                let prop_schema = self.param_frame.as_mut().and_then(|f| {
                                    f.seen_keys.insert(key.clone());
                                    f.property_schema(&key)
                                });
                                let mode = match prop_schema.as_ref().and_then(schema_allowed_types)
                                {
                                    Some(tbits) if (tbits & (1 << 2)) == 0 => {
                                        let mut pda = JsonPda::new_root_value();
                                        if (tbits & (1 << 4)) != 0 && (tbits & (1 << 3)) == 0 {
                                            pda.allow_float_in_num = false;
                                        }
                                        let enum_lits = prop_schema
                                            .as_ref()
                                            .and_then(schema_enum_literals)
                                            .map(|v| v.into_iter().map(String::into_bytes).collect());
                                        XmlParamMode::TypedJson {
                                            pda,
                                            allowed_types: tbits,
                                            enum_lits,
                                            val_buf: Vec::new(),
                                            started_value: false,
                                        }
                                    }
                                    _ => XmlParamMode::FreeText,
                                };
                                next_state = Some(XmlState::InParamValue {
                                    close_match: 0,
                                    mode,
                                });
                                true
                            }
                        }
                    } else if is_xml_ident_byte(b) {
                        self.param_name_buf.push(b);
                        self.param_frame
                            .as_ref()
                            .and_then(|f| f.remaining_allowed_keys())
                            .is_none_or(|allowed| {
                                allowed
                                    .iter()
                                    .any(|k| k.as_bytes().starts_with(self.param_name_buf.as_slice()))
                            })
                    } else {
                        false
                    }
                }
                XmlState::InParamValue { close_match, mode } => match mode {
                    XmlParamMode::FreeText => {
                        if b == XML_PARAM_CLOSE[*close_match] {
                            *close_match += 1;
                            if *close_match == XML_PARAM_CLOSE.len() {
                                next_state = Some(XmlState::AfterFuncOrParam);
                            }
                        } else if b == b'<' {
                            *close_match = 1;
                        } else {
                            *close_match = 0;
                        }
                        true
                    }
                    XmlParamMode::TypedJson {
                        pda,
                        allowed_types,
                        enum_lits,
                        val_buf,
                        started_value,
                    } => {
                        if *close_match > 0 {
                            if b == XML_PARAM_CLOSE[*close_match] {
                                *close_match += 1;
                                if *close_match == XML_PARAM_CLOSE.len() {
                                    next_state = Some(XmlState::AfterFuncOrParam);
                                }
                                true
                            } else {
                                false
                            }
                        } else if b == b'<' && pda.can_finish_eos() {
                            let enum_ok = enum_lits.as_ref().is_none_or(|lits| {
                                lits.iter().any(|l| l.as_slice() == val_buf.as_slice())
                            });
                            if enum_ok {
                                *close_match = 1;
                                true
                            } else {
                                false
                            }
                        } else {
                            if !*started_value && !is_json_ws(b) {
                                let tbits = *allowed_types;
                                let type_ok = match b {
                                    b'{' => (tbits & (1 << 0)) != 0,
                                    b'[' => (tbits & (1 << 1)) != 0,
                                    b'"' => (tbits & (1 << 2)) != 0,
                                    b'-' | b'0'..=b'9' => (tbits & ((1 << 3) | (1 << 4))) != 0,
                                    b't' | b'f' => (tbits & (1 << 5)) != 0,
                                    b'n' => (tbits & (1 << 6)) != 0,
                                    _ => false,
                                };
                                if !type_ok {
                                    return false;
                                }
                                *started_value = true;
                            }
                            let prev_state = pda.state;
                            if !pda.step_byte(b) {
                                return false;
                            }
                            if let Some(lits) = enum_lits.as_ref()
                                && !(val_buf.is_empty() && is_json_ws(b)) {
                                    let closed_val = matches!(pda.state, PdaState::Done)
                                        && !matches!(prev_state, PdaState::Done);
                                    if closed_val {
                                        if matches!(
                                            prev_state,
                                            PdaState::InString { .. } | PdaState::InLit { .. }
                                        ) {
                                            val_buf.push(b);
                                        }
                                        if !lits.iter().any(|l| l.as_slice() == val_buf.as_slice())
                                        {
                                            return false;
                                        }
                                    } else if !matches!(pda.state, PdaState::Done) {
                                        val_buf.push(b);
                                        if !lits.iter().any(|l| l.starts_with(val_buf.as_slice())) {
                                            return false;
                                        }
                                    }
                                }
                            true
                        }
                    }
                },
                XmlState::ExpectToolClose { pos } => {
                    if *pos == 0 && is_json_ws(b) {
                        true
                    } else if b == XML_TOOL_CLOSE[*pos] {
                        *pos += 1;
                        if *pos == XML_TOOL_CLOSE.len() {
                            next_state = Some(XmlState::Done);
                        }
                        true
                    } else {
                        false
                    }
                }
                XmlState::Done => is_json_ws(b),
            };
            if let Some(ns) = next_state {
                self.state = ns;
            }
            ok
        }

        fn advance_bytes(
            &mut self,
            raw: &[u8],
            declared_tools: &[String],
            schemas: Option<&DeclaredSchemas>,
        ) -> bool {
            for &b in raw {
                if !self.step_byte(b, declared_tools, schemas) {
                    return false;
                }
            }
            true
        }

        fn token_allowed(
            &self,
            raw: &[u8],
            declared_tools: &[String],
            schemas: Option<&DeclaredSchemas>,
        ) -> bool {
            if raw.is_empty() {
                return false;
            }
            let mut sim = self.clone();
            sim.advance_bytes(raw, declared_tools, schemas)
        }

        fn fill_bitmask(
            &self,
            idx: &VocabGrammarIndex,
            declared_tools: &[String],
            schemas: Option<&DeclaredSchemas>,
            dst: &mut [u32; GRAMMAR_MASK_WORDS],
        ) {
            let scan_list = |ids: &[u32], dst: &mut [u32; GRAMMAR_MASK_WORDS]| {
                for &tok_id in ids {
                    let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                    if self.token_allowed(raw, declared_tools, schemas) {
                        set_bit(dst, tok_id as usize);
                    }
                }
            };
            let scan_ws = |bytes: &[u8], dst: &mut [u32; GRAMMAR_MASK_WORDS]| {
                for &b in bytes {
                    scan_list(&idx.ws_prefix_buckets[b as usize], dst);
                }
            };
            let scan_start = |bytes: &[u8], dst: &mut [u32; GRAMMAR_MASK_WORDS]| {
                for &b in bytes {
                    scan_list(&idx.start_byte_buckets[b as usize], dst);
                }
            };

            match &self.state {
                XmlState::ExpectFuncTag { pos } => {
                    if *pos == 0 {
                        dst.copy_from_slice(&*idx.ws_only);
                        scan_ws(b"<", dst);
                    } else {
                        scan_start(&[XML_FUNC_OPEN[*pos]], dst);
                    }
                }
                XmlState::InFuncName => {
                    if !declared_tools.is_empty() {
                        let mut seen = [false; 256];
                        let mut bvec = Vec::new();
                        let prefix = self.func_name_buf.as_slice();
                        for tool in declared_tools {
                            let tb = tool.as_bytes();
                            if tb == prefix && !seen[b'>' as usize] {
                                seen[b'>' as usize] = true;
                                bvec.push(b'>');
                            } else if let Some(rest) = tb.strip_prefix(prefix)
                                && let Some(&nb) = rest.first()
                                    && !seen[nb as usize] {
                                        seen[nb as usize] = true;
                                        bvec.push(nb);
                                    }
                        }
                        scan_start(&bvec, dst);
                    } else {
                        dst.copy_from_slice(&*idx.xml_tag_ident);
                        scan_list(&idx.xml_ident_gt_candidates, dst);
                    }
                }
                XmlState::AfterFuncOrParam => {
                    dst.copy_from_slice(&*idx.ws_only);
                    scan_ws(b"<", dst);
                }
                XmlState::InOpenOrCloseTag { tag_buf } => {
                    let mut bvec = Vec::with_capacity(2);
                    let len = tag_buf.len();
                    if self.can_open_param()
                        && XML_PARAM_OPEN.starts_with(tag_buf.as_slice())
                        && len < XML_PARAM_OPEN.len()
                    {
                        bvec.push(XML_PARAM_OPEN[len]);
                    }
                    if self.can_close_func()
                        && XML_FUNC_CLOSE.starts_with(tag_buf.as_slice())
                        && len < XML_FUNC_CLOSE.len()
                    {
                        let nb = XML_FUNC_CLOSE[len];
                        if !bvec.contains(&nb) {
                            bvec.push(nb);
                        }
                    }
                    scan_start(&bvec, dst);
                }
                XmlState::InParamName => {
                    if let Some(allowed) = self
                        .param_frame
                        .as_ref()
                        .and_then(|f| f.remaining_allowed_keys())
                    {
                        let mut seen = [false; 256];
                        let mut bvec = Vec::new();
                        let prefix = self.param_name_buf.as_slice();
                        for k in allowed {
                            let kb = k.as_bytes();
                            if kb == prefix && !seen[b'>' as usize] {
                                seen[b'>' as usize] = true;
                                bvec.push(b'>');
                            } else if let Some(rest) = kb.strip_prefix(prefix)
                                && let Some(&nb) = rest.first()
                                    && !seen[nb as usize] {
                                        seen[nb as usize] = true;
                                        bvec.push(nb);
                                    }
                        }
                        scan_start(&bvec, dst);
                    } else {
                        dst.copy_from_slice(&*idx.xml_tag_ident);
                        scan_list(&idx.xml_ident_gt_candidates, dst);
                    }
                }
                XmlState::InParamValue { close_match, mode } => match mode {
                    XmlParamMode::FreeText => {
                        dst.copy_from_slice(&*idx.xml_no_param_close);
                        if *close_match > 0 {
                            let next_b = XML_PARAM_CLOSE[*close_match] as usize;
                            for &tok_id in &idx.start_byte_buckets[next_b] {
                                let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                                if !self.token_allowed(raw, declared_tools, schemas) {
                                    clear_bit(dst, tok_id as usize);
                                }
                            }
                        }
                        scan_list(&idx.xml_has_param_close, dst);
                    }
                    XmlParamMode::TypedJson {
                        pda,
                        allowed_types,
                        enum_lits,
                        val_buf,
                        ..
                    } => {
                        if *close_match > 0 {
                            scan_start(&[XML_PARAM_CLOSE[*close_match]], dst);
                        } else {
                            let enum_complete = enum_lits.as_ref().is_none_or(|lits| {
                                lits.iter().any(|l| l.as_slice() == val_buf.as_slice())
                            });
                            if pda.can_finish_eos() {
                                if enum_complete {
                                    dst.copy_from_slice(&*idx.ws_only);
                                }
                                scan_ws(b"<", dst);
                            }
                            match pda.state {
                                PdaState::Done => {
                                    if enum_complete {
                                        for i in 0..GRAMMAR_MASK_WORDS {
                                            dst[i] |= idx.ws_only[i];
                                        }
                                    }
                                    scan_ws(b"<", dst);
                                }
                                PdaState::ExpectRootObject => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    scan_ws(b"{", dst);
                                }
                                PdaState::ObjKeyOrEnd => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    scan_ws(b"\"}", dst);
                                }
                                PdaState::ObjKey => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    scan_ws(b"\"", dst);
                                }
                                PdaState::ObjColon => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    scan_ws(b":", dst);
                                }
                                PdaState::ObjCommaOrEnd => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    scan_ws(b",}", dst);
                                }
                                PdaState::ArrCommaOrEnd => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    scan_ws(b",]", dst);
                                }
                                PdaState::ExpectValue | PdaState::ArrValOrEnd => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] |= idx.ws_only[i];
                                    }
                                    if matches!(pda.state, PdaState::ArrValOrEnd) {
                                        scan_ws(b"]", dst);
                                    }
                                    let tbits = if pda.depth == 0 { *allowed_types } else { 0x7F };
                                    if let Some(lits) = enum_lits.as_ref().filter(|_| pda.depth == 0)
                                    {
                                        let mut seen = [false; 256];
                                        let mut bvec = Vec::new();
                                        for lit in lits {
                                            if let Some(&b0) = lit.first()
                                                && !seen[b0 as usize] {
                                                    seen[b0 as usize] = true;
                                                    bvec.push(b0);
                                                }
                                        }
                                        scan_ws(&bvec, dst);
                                    } else {
                                        if (tbits & (1 << 0)) != 0 {
                                            scan_ws(b"{", dst);
                                        }
                                        if (tbits & (1 << 1)) != 0 {
                                            scan_ws(b"[", dst);
                                        }
                                        if (tbits & (1 << 2)) != 0 {
                                            for i in 0..GRAMMAR_MASK_WORDS {
                                                dst[i] |= idx.ws_quote_string_open_mask[i];
                                            }
                                            scan_list(&idx.ws_quote_complex, dst);
                                        }
                                        if (tbits & ((1 << 3) | (1 << 4))) != 0 {
                                            scan_list(&idx.num_start_candidates, dst);
                                        }
                                        if (tbits & (1 << 5)) != 0 {
                                            scan_list(&idx.lit_start_buckets[0], dst);
                                            scan_list(&idx.lit_start_buckets[1], dst);
                                        }
                                        if (tbits & (1 << 6)) != 0 {
                                            scan_list(&idx.lit_start_buckets[2], dst);
                                        }
                                    }
                                }
                                PdaState::InString { is_key, esc } => {
                                    if esc == 0 {
                                        for i in 0..GRAMMAR_MASK_WORDS {
                                            dst[i] |= idx.ci_string_interior[i];
                                        }
                                        if is_key {
                                            for i in 0..GRAMMAR_MASK_WORDS {
                                                dst[i] |= idx.str_key_exit_base[i];
                                            }
                                            scan_list(&idx.str_key_exit_complex, dst);
                                        } else {
                                            match pda.after_value() {
                                                PdaState::Done => {
                                                    for i in 0..GRAMMAR_MASK_WORDS {
                                                        dst[i] |= idx.str_val_exit_done[i];
                                                    }
                                                }
                                                PdaState::ObjCommaOrEnd => {
                                                    for i in 0..GRAMMAR_MASK_WORDS {
                                                        dst[i] |= idx.str_val_exit_obj_always[i]
                                                            | idx.str_val_exit_obj_close[i];
                                                    }
                                                    scan_list(&idx.str_val_exit_obj_complex, dst);
                                                }
                                                PdaState::ArrCommaOrEnd => {
                                                    for i in 0..GRAMMAR_MASK_WORDS {
                                                        dst[i] |= idx.str_val_exit_arr_base[i];
                                                    }
                                                    scan_list(&idx.str_val_exit_arr_complex, dst);
                                                }
                                                _ => {}
                                            }
                                        }
                                    } else if esc == 1 {
                                        scan_start(b"\"\\/bfnrtu", dst);
                                    } else {
                                        scan_start(b"0123456789abcdefABCDEF", dst);
                                    }
                                }
                                PdaState::InNumber(phase) => {
                                    scan_start(b"0123456789", dst);
                                    let mut can_close = false;
                                    match phase {
                                        NumPhase::AfterMinus | NumPhase::Dot | NumPhase::ExpSign => {}
                                        NumPhase::Exp => scan_start(b"+-", dst),
                                        NumPhase::Zero | NumPhase::Int => {
                                            scan_start(b".eE", dst);
                                            can_close = true;
                                        }
                                        NumPhase::Frac => {
                                            scan_start(b"eE", dst);
                                            can_close = true;
                                        }
                                        NumPhase::ExpDigits => {
                                            can_close = true;
                                        }
                                    }
                                    if can_close && enum_complete {
                                        for i in 0..GRAMMAR_MASK_WORDS {
                                            dst[i] |= idx.ws_only[i];
                                        }
                                        match pda.after_value() {
                                            PdaState::ObjCommaOrEnd => scan_ws(b",}", dst),
                                            PdaState::ArrCommaOrEnd => scan_ws(b",]", dst),
                                            _ => {}
                                        }
                                    }
                                }
                                PdaState::InLit { kind, pos } => {
                                    let ki = match kind {
                                        LitKind::True => 0,
                                        LitKind::False => 1,
                                        LitKind::Null => 2,
                                    };
                                    if (pos as usize) < 5 {
                                        scan_list(&idx.lit_cont_buckets[ki][pos as usize], dst);
                                    }
                                }
                            }
                        }
                    }
                },
                XmlState::ExpectToolClose { pos } => {
                    if *pos == 0 {
                        for i in 0..GRAMMAR_MASK_WORDS {
                            dst[i] = idx.ws_only[i] | idx.tool_close[i];
                        }
                        scan_ws(b"<", dst);
                    } else {
                        scan_start(&[XML_TOOL_CLOSE[*pos]], dst);
                    }
                }
                XmlState::Done => {
                    dst.copy_from_slice(&*idx.ws_only);
                }
            }
        }
    }

    #[derive(Debug, Clone, Copy)]
    enum FsmPhase {
        PreThinkOrJson,
        InThink,
        ReactText,
        ReactForceToolOpen { pos: usize },
        ReactInToolCall { started: bool, xml_mode: bool },
        ReactPostJson,
        InJson,
        Finished,
    }

    /// Lightweight per-request constrained-decoding state machine (`~320 B` + active schema stack).
    #[derive(Debug, Clone)]
    pub struct GrammarFsm {
        spec: GrammarSpec,
        phase: FsmPhase,
        pda: JsonPda,
        root_schema: Option<Value>,
        strict: bool,
        effective_tools: Vec<String>,
        frames: Vec<SchemaFrame>,
        /// Raw UTF-8 bytes of the active JSON key (lossless multi-byte UTF-8, never `b as char`).
        active_key_buf: Vec<u8>,
        active_prop_key: Option<String>,
        active_val_schema: Option<Value>,
        /// Raw UTF-8 bytes of the active JSON value (lossless multi-byte UTF-8 enum matching).
        active_val_buf: Vec<u8>,
        /// Dynamically selected tool name inside multi-tool JSON `<tool_call>` (`L6-G1`).
        react_selected_tool: Option<String>,
        /// Active Qwen XML tool-call FSM when `ReactInToolCall { xml_mode: true }` (`L6-G1`).
        xml_fsm: Option<XmlToolFsm>,
        tag_tail: String,
    }

    fn schema_allowed_types(schema: &Value) -> Option<u8> {
        // bitmask: 0=object, 1=array, 2=string, 3=number, 4=integer, 5=boolean, 6=null
        // Returns `None` ONLY when the schema omits `"type"` (any JSON value allowed).
        // When `"type"` IS present but unknown/invalid, returns `Some(0)` (zero allowed types,
        // failing closed instead of silently widening to unconstrained `0x7F`).
        let ty = schema.get("type")?;
        let mut bits = 0u8;
        let mut add = |s: &str| match s {
            "object" => bits |= 1 << 0,
            "array" => bits |= 1 << 1,
            "string" => bits |= 1 << 2,
            "number" => bits |= 1 << 3,
            "integer" => bits |= 1 << 4,
            "boolean" => bits |= 1 << 5,
            "null" => bits |= 1 << 6,
            _ => {}
        };
        match ty {
            Value::String(s) => add(s),
            Value::Array(arr) => {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        add(s);
                    }
                }
            }
            _ => return Some(0),
        }
        Some(bits)
    }

    fn schema_enum_literals(schema: &Value) -> Option<Vec<String>> {
        let arr = schema.get("enum")?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            if let Ok(s) = serde_json::to_string(v) {
                out.push(s);
            }
        }
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    #[inline(always)]
    fn unescape_json_byte(b: u8) -> u8 {
        match b {
            b'"' => b'"',
            b'\\' => b'\\',
            b'/' => b'/',
            b'b' => 0x08,
            b'f' => 0x0C,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            other => other,
        }
    }

    impl GrammarFsm {
        /// Construct directly from a cached `CompiledGrammar` (`L6-G2`).
        pub fn from_compiled(compiled: &CompiledGrammar) -> Self {
            let spec = compiled.spec.clone();
            let (phase, pda, active_val_schema) = match &spec {
                GrammarSpec::JsonObject { allow_think } => (
                    if *allow_think {
                        FsmPhase::PreThinkOrJson
                    } else {
                        FsmPhase::InJson
                    },
                    JsonPda::new_root_object(),
                    None,
                ),
                GrammarSpec::JsonSchema { allow_think, .. } => {
                    let pda = if compiled.root_is_object {
                        JsonPda::new_root_object()
                    } else {
                        JsonPda::new_root_value()
                    };
                    let phase = if *allow_think {
                        FsmPhase::PreThinkOrJson
                    } else {
                        FsmPhase::InJson
                    };
                    let avs = if compiled.root_is_object {
                        None
                    } else {
                        compiled.root_schema.clone()
                    };
                    (phase, pda, avs)
                }
                GrammarSpec::ReactToolCall { allow_think, .. } => (
                    if *allow_think {
                        FsmPhase::InThink
                    } else {
                        FsmPhase::ReactText
                    },
                    JsonPda::new_root_object(),
                    None,
                ),
                GrammarSpec::ForcedToolCall { allow_think, .. } => (
                    if *allow_think {
                        FsmPhase::InThink
                    } else {
                        FsmPhase::ReactForceToolOpen { pos: 0 }
                    },
                    JsonPda::new_root_object(),
                    None,
                ),
            };
            Self {
                spec,
                phase,
                pda,
                root_schema: compiled.root_schema.clone(),
                strict: compiled.strict,
                effective_tools: compiled.effective_tools.clone(),
                frames: Vec::new(),
                active_key_buf: Vec::new(),
                active_prop_key: None,
                active_val_schema,
                active_val_buf: Vec::new(),
                react_selected_tool: None,
                xml_fsm: None,
                tag_tail: String::new(),
            }
        }

        fn react_schemas(&self) -> Option<&DeclaredSchemas> {
            match &self.spec {
                GrammarSpec::ReactToolCall { schemas, .. }
                | GrammarSpec::ForcedToolCall { schemas, .. } => Some(schemas),
                _ => None,
            }
        }

        /// Returns `false` when the current phase is unconstrained (e.g., inside `<think>...</think>`,
        /// free ReAct prose, or unconstrained XML `<parameter=...>` free-text bodies), allowing the
        /// GPU to run the `0`-ULP unmasked single-launch path while still tracking `</parameter>`.
        #[inline]
        pub fn is_constrained(&self) -> bool {
            match self.phase {
                FsmPhase::InThink | FsmPhase::ReactText => false,
                FsmPhase::ReactInToolCall { xml_mode: true, .. } => {
                    !self.xml_fsm.as_ref().is_some_and(|x| {
                        matches!(
                            x.state,
                            XmlState::InParamValue {
                                mode: XmlParamMode::FreeText,
                                ..
                            }
                        )
                    })
                }
                _ => true,
            }
        }

        /// Returns `true` when the grammar FSM is currently inside an open `<tool_call>` block
        /// (including unconstrained `XmlParamMode::FreeText` parameter bodies).
        #[inline]
        pub fn in_tool_call(&self) -> bool {
            matches!(self.phase, FsmPhase::ReactInToolCall { .. })
        }

        /// Reset a ReAct tool-call grammar back to unconstrained prose (`ReactText`) on rare
        /// mid-block multi-spec boundary desyncs, preserving future `<tool_call>` detection.
        #[inline]
        pub fn reset_to_unconstrained(&mut self) {
            self.phase = FsmPhase::ReactText;
            self.xml_fsm = None;
        }

        fn current_object_frame(&self) -> Option<&ObjectFrame> {
            match self.frames.last() {
                Some(SchemaFrame::Object(f)) => Some(f),
                _ => None,
            }
        }

        fn current_expected_value_schema(&self) -> Option<&Value> {
            if let Some(ref s) = self.active_val_schema {
                return Some(s);
            }
            match self.frames.last() {
                Some(SchemaFrame::Array { item_schema, .. }) => item_schema.as_ref(),
                _ => None,
            }
        }

        /// Check if a candidate token's bytes are legal from the current JSON + schema state.
        fn json_token_allowed(&self, raw: &[u8]) -> bool {
            if raw.is_empty() {
                return false;
            }
            let mut pda = self.pda;
            let val_schema = self.current_expected_value_schema();
            if let Some(vs) = val_schema
                && let Some(tbits) = schema_allowed_types(vs) {
                    // Integer-only forbids `.` / `e` / `E` inside numbers.
                    if (tbits & (1 << 4)) != 0 && (tbits & (1 << 3)) == 0 {
                        pda.allow_float_in_num = false;
                    }
                }

            // Schema-restricted object key prefix / closing-brace enforcement.
            let obj_frame = self.current_object_frame();
            let restricted_keys = obj_frame.and_then(|f| f.remaining_allowed_keys());
            let missing_required = obj_frame.is_some_and(|f| !f.all_required_seen());
            let start_depth = pda.depth;
            let start_state = pda.state;

            // Enum enforcement for the active value (lossless raw UTF-8 bytes!).
            let enum_lits = val_schema.and_then(schema_enum_literals);
            let mut val_prefix: Option<Vec<u8>> = if enum_lits.is_some()
                && matches!(
                    start_state,
                    PdaState::ExpectValue
                        | PdaState::ArrValOrEnd
                        | PdaState::InString { is_key: false, .. }
                        | PdaState::InNumber(_)
                        | PdaState::InLit { .. }
                ) {
                Some(self.active_val_buf.clone())
            } else {
                None
            };

            let mut key_buf: Option<Vec<u8>> = if restricted_keys.is_some()
                && matches!(
                    start_state,
                    PdaState::ObjKeyOrEnd | PdaState::ObjKey | PdaState::InString { is_key: true, .. }
                ) {
                Some(self.active_key_buf.clone())
            } else {
                None
            };
            let mut in_tracked_key = matches!(start_state, PdaState::InString { is_key: true, .. });

            // Type check at value start (first non-whitespace byte).
            let allowed_val_types =
                if matches!(start_state, PdaState::ExpectValue | PdaState::ArrValOrEnd) {
                    val_schema.and_then(schema_allowed_types)
                } else {
                    None
                };
            let mut checked_val_start = allowed_val_types.is_none();

            for &b in raw {
                let prev_state = pda.state;
                let prev_depth = pda.depth;

                // Enforce required keys before allowing `}` to close the active object frame.
                if missing_required
                    && prev_depth == start_depth
                    && matches!(
                        prev_state,
                        PdaState::ObjKeyOrEnd | PdaState::ObjCommaOrEnd | PdaState::InNumber(_)
                    )
                    && b == b'}'
                {
                    return false;
                }

                // Enforce value `type` on first non-whitespace byte of the expected value.
                if !checked_val_start && !is_json_ws(b) {
                    if let Some(tbits) = allowed_val_types {
                        let ok = match b {
                            b'{' => (tbits & (1 << 0)) != 0,
                            b'[' => (tbits & (1 << 1)) != 0,
                            b'"' => (tbits & (1 << 2)) != 0,
                            b'-' | b'0'..=b'9' => (tbits & ((1 << 3) | (1 << 4))) != 0,
                            b't' | b'f' => (tbits & (1 << 5)) != 0,
                            b'n' => (tbits & (1 << 6)) != 0,
                            b']' if matches!(prev_state, PdaState::ArrValOrEnd) => true,
                            _ => false,
                        };
                        if !ok {
                            return false;
                        }
                    }
                    checked_val_start = true;
                }

                if !pda.step_byte(b) {
                    return false;
                }

                // Track restricted object key raw UTF-8 byte prefix match.
                if let (Some(allowed), Some(kb)) = (&restricted_keys, &mut key_buf) {
                    if !in_tracked_key
                        && matches!(prev_state, PdaState::ObjKeyOrEnd | PdaState::ObjKey)
                        && b == b'"'
                        && prev_depth == start_depth
                    {
                        kb.clear();
                        in_tracked_key = true;
                    } else if in_tracked_key && prev_depth == start_depth {
                        if matches!(pda.state, PdaState::ObjColon) {
                            if !allowed.iter().any(|k| k.as_bytes() == kb.as_slice()) {
                                return false;
                            }
                            in_tracked_key = false;
                        } else if let PdaState::InString { esc, .. } = prev_state {
                            if esc == 0 && b == b'\\' {
                                // Escape introducer; wait for next byte.
                            } else if esc == 1 {
                                if b != b'u' {
                                    kb.push(unescape_json_byte(b));
                                    if !allowed.iter().any(|k| k.as_bytes().starts_with(kb.as_slice()))
                                    {
                                        return false;
                                    }
                                }
                            } else if esc == 0 {
                                kb.push(b);
                                if !allowed.iter().any(|k| k.as_bytes().starts_with(kb.as_slice())) {
                                    return false;
                                }
                            }
                        }
                    }
                }

                // Track enum value literal raw UTF-8 byte prefix match.
                if let (Some(lits), Some(vp)) = (&enum_lits, &mut val_prefix) {
                    if vp.is_empty() && is_json_ws(b) {
                        continue;
                    }
                    let closed_value = matches!(
                        pda.state,
                        PdaState::ObjCommaOrEnd | PdaState::ArrCommaOrEnd | PdaState::Done
                    ) && !matches!(
                        prev_state,
                        PdaState::ObjCommaOrEnd | PdaState::ArrCommaOrEnd | PdaState::Done
                    );
                    if closed_value {
                        if matches!(
                            prev_state,
                            PdaState::InString { .. } | PdaState::InLit { .. }
                        ) {
                            vp.push(b);
                        }
                        if !lits.iter().any(|lit| lit.as_bytes() == vp.as_slice()) {
                            return false;
                        }
                        val_prefix = None;
                    } else {
                        vp.push(b);
                        if !lits.iter().any(|lit| lit.as_bytes().starts_with(vp.as_slice())) {
                            return false;
                        }
                    }
                }
            }
            true
        }

        fn force_tool_open_token_allowed(&self, pos: usize, raw: &[u8]) -> bool {
            if raw.is_empty() {
                return false;
            }
            let mut p = pos;
            for (bi, &b) in raw.iter().enumerate() {
                if p == 0 && is_json_ws(b) {
                    continue;
                }
                if b == XML_TOOL_OPEN[p] {
                    p += 1;
                    if p == XML_TOOL_OPEN.len() {
                        let rem = &raw[bi + 1..];
                        if rem.is_empty() {
                            return true;
                        }
                        let mut sim = self.clone();
                        sim.reset_tool_call_state();
                        return sim.advance_react_tool_bytes(rem);
                    }
                } else {
                    return false;
                }
            }
            true
        }

        fn reset_tool_call_state(&mut self) {
            self.pda = JsonPda::new_root_object();
            self.frames.clear();
            self.active_key_buf.clear();
            self.active_prop_key = None;
            self.active_val_schema = None;
            self.active_val_buf.clear();
            self.react_selected_tool = None;
            self.xml_fsm = None;
            self.phase = FsmPhase::ReactInToolCall {
                started: false,
                xml_mode: false,
            };
        }

        fn advance_react_tool_bytes(&mut self, raw: &[u8]) -> bool {
            let FsmPhase::ReactInToolCall { started, xml_mode } = self.phase else {
                return false;
            };
            if xml_mode {
                let mut xml = self
                    .xml_fsm
                    .take()
                    .expect("GrammarFsm invariant violated: xml_mode=true without xml_fsm");
                let ok = xml.advance_bytes(raw, &self.effective_tools, self.react_schemas());
                let done = matches!(xml.state, XmlState::Done);
                if done {
                    self.phase = FsmPhase::ReactText;
                    self.xml_fsm = None;
                } else {
                    self.xml_fsm = Some(xml);
                }
                return ok;
            }
            if !started {
                if let Some(&first_non_ws) = raw.iter().find(|&&b| !is_json_ws(b)) {
                    if first_non_ws == b'<' {
                        let mut xml = XmlToolFsm::new();
                        let ok =
                            xml.advance_bytes(raw, &self.effective_tools, self.react_schemas());
                        if matches!(xml.state, XmlState::Done) {
                            self.phase = FsmPhase::ReactText;
                            self.xml_fsm = None;
                        } else {
                            self.phase = FsmPhase::ReactInToolCall {
                                started: true,
                                xml_mode: true,
                            };
                            self.xml_fsm = Some(xml);
                        }
                        return ok;
                    }
                    self.phase = FsmPhase::ReactInToolCall {
                        started: true,
                        xml_mode: false,
                    };
                } else {
                    return true;
                }
            }
            let ok = self.advance_json_bytes(raw);
            if ok && self.pda.can_finish_eos() {
                self.phase = FsmPhase::ReactPostJson;
            }
            ok
        }

        /// Populate `dst` (`31,040 B`) with the exact allowed token bitmask for the next decode step.
        ///
        /// Returns `false` if unconstrained (caller sets GPU grammar mask pointer to `0` for `0`-ULP
        /// fast path). When returning `true`, guarantees `popcnt(dst) >= 1` (deadlock-free).
        pub fn fill_bitmask(
            &self,
            idx: &VocabGrammarIndex,
            dst: &mut [u32; GRAMMAR_MASK_WORDS],
        ) -> bool {
            if !self.is_constrained() {
                return false;
            }
            dst.fill(0);

            match self.phase {
                FsmPhase::InThink | FsmPhase::ReactText => return false,
                FsmPhase::Finished => {
                    for i in 0..GRAMMAR_MASK_WORDS {
                        dst[i] = idx.ws_only[i] | idx.eos_mask[i];
                    }
                }
                FsmPhase::ReactPostJson => {
                    for i in 0..GRAMMAR_MASK_WORDS {
                        dst[i] = idx.ws_only[i] | idx.tool_close[i] | idx.eos_mask[i];
                    }
                }
                FsmPhase::ReactForceToolOpen { pos } => {
                    if pos == 0 {
                        for i in 0..GRAMMAR_MASK_WORDS {
                            dst[i] = idx.ws_only[i] | idx.tool_open[i];
                        }
                        for &tok_id in &idx.ws_prefix_buckets[b'<' as usize] {
                            let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                            if self.force_tool_open_token_allowed(0, raw) {
                                set_bit(dst, tok_id as usize);
                            }
                        }
                    } else {
                        let nb = XML_TOOL_OPEN[pos] as usize;
                        for &tok_id in &idx.start_byte_buckets[nb] {
                            let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                            if self.force_tool_open_token_allowed(pos, raw) {
                                set_bit(dst, tok_id as usize);
                            }
                        }
                    }
                }
                FsmPhase::ReactInToolCall {
                    started: false,
                    xml_mode: false,
                } => {
                    // Zero `b' '` bucket scan: copy `ws_only`, test only `ws_prefix_buckets[b'{']`
                    // (JSON tool call) and `ws_prefix_buckets[b'<']` (constrained Qwen XML `<function=...>`).
                    dst.copy_from_slice(&*idx.ws_only);
                    for &tok_id in &idx.ws_prefix_buckets[b'{' as usize] {
                        let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                        if self.json_token_allowed(raw) {
                            set_bit(dst, tok_id as usize);
                        }
                    }
                    let xml_probe = XmlToolFsm::new();
                    let schemas = self.react_schemas();
                    for &tok_id in &idx.ws_prefix_buckets[b'<' as usize] {
                        let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                        if xml_probe.token_allowed(raw, &self.effective_tools, schemas) {
                            set_bit(dst, tok_id as usize);
                        }
                    }
                }
                FsmPhase::ReactInToolCall { xml_mode: true, .. } => {
                    let xml = self
                        .xml_fsm
                        .as_ref()
                        .expect("GrammarFsm invariant violated: xml_mode=true without xml_fsm");
                    xml.fill_bitmask(idx, &self.effective_tools, self.react_schemas(), dst);
                }
                FsmPhase::PreThinkOrJson
                | FsmPhase::InJson
                | FsmPhase::ReactInToolCall {
                    started: true,
                    xml_mode: false,
                } => {
                    let allow_think_here = matches!(self.phase, FsmPhase::PreThinkOrJson);
                    self.fill_json_bitmask(idx, dst);
                    if allow_think_here {
                        for i in 0..GRAMMAR_MASK_WORDS {
                            dst[i] |= idx.think_open[i];
                        }
                    }
                    if matches!(self.phase, FsmPhase::ReactInToolCall { .. })
                        && self.pda.can_finish_eos()
                    {
                        for i in 0..GRAMMAR_MASK_WORDS {
                            dst[i] |= idx.tool_close[i];
                        }
                    }
                }
            }

            // Fail-fast on empty constrained bitmask: NEVER fall back to unconstrained `idx.all_valid`.
            // Returning `false` while `self.is_constrained()` lets the caller fail loudly instead of
            // silently disabling grammar enforcement.
            dst.iter().any(|&w| w != 0)
        }

        fn fill_json_bitmask(
            &self,
            idx: &VocabGrammarIndex,
            dst: &mut [u32; GRAMMAR_MASK_WORDS],
        ) {
            let scan_list = |ids: &[u32], dst: &mut [u32; GRAMMAR_MASK_WORDS]| {
                for &tok_id in ids {
                    let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
                    if self.json_token_allowed(raw) {
                        set_bit(dst, tok_id as usize);
                    }
                }
            };
            let scan_ws_buckets = |bytes: &[u8], dst: &mut [u32; GRAMMAR_MASK_WORDS]| {
                for &b in bytes {
                    scan_list(&idx.ws_prefix_buckets[b as usize], dst);
                }
            };
            let scan_start_buckets = |bytes: &[u8], dst: &mut [u32; GRAMMAR_MASK_WORDS]| {
                for &b in bytes {
                    scan_list(&idx.start_byte_buckets[b as usize], dst);
                }
            };

            match self.pda.state {
                PdaState::Done => {
                    for i in 0..GRAMMAR_MASK_WORDS {
                        dst[i] = idx.ws_only[i] | idx.eos_mask[i];
                    }
                }
                PdaState::ExpectRootObject => {
                    dst.copy_from_slice(&*idx.ws_only);
                    scan_ws_buckets(b"{", dst);
                }
                PdaState::ObjKeyOrEnd => {
                    dst.copy_from_slice(&*idx.ws_only);
                    let missing_req = self
                        .current_object_frame()
                        .is_some_and(|f| !f.all_required_seen());
                    if missing_req {
                        scan_ws_buckets(b"\"", dst);
                    } else {
                        scan_ws_buckets(b"\"}", dst);
                    }
                }
                PdaState::ObjKey => {
                    dst.copy_from_slice(&*idx.ws_only);
                    scan_ws_buckets(b"\"", dst);
                }
                PdaState::ObjColon => {
                    dst.copy_from_slice(&*idx.ws_only);
                    scan_ws_buckets(b":", dst);
                }
                PdaState::ObjCommaOrEnd => {
                    dst.copy_from_slice(&*idx.ws_only);
                    let missing_req = self
                        .current_object_frame()
                        .is_some_and(|f| !f.all_required_seen());
                    if missing_req {
                        scan_ws_buckets(b",", dst);
                    } else {
                        scan_ws_buckets(b",}", dst);
                    }
                }
                PdaState::ArrCommaOrEnd => {
                    dst.copy_from_slice(&*idx.ws_only);
                    scan_ws_buckets(b",]", dst);
                }
                PdaState::ExpectValue | PdaState::ArrValOrEnd => {
                    dst.copy_from_slice(&*idx.ws_only);
                    if matches!(self.pda.state, PdaState::ArrValOrEnd) {
                        scan_ws_buckets(b"]", dst);
                    }
                    let val_schema = self.current_expected_value_schema();
                    if let Some(lits) = val_schema.and_then(schema_enum_literals) {
                        let mut seen = [false; 256];
                        let mut bvec = Vec::new();
                        for lit in lits {
                            if let Some(&b0) = lit.as_bytes().first()
                                && !seen[b0 as usize] {
                                    seen[b0 as usize] = true;
                                    bvec.push(b0);
                                }
                        }
                        scan_ws_buckets(&bvec, dst);
                    } else {
                        let tbits = val_schema.and_then(schema_allowed_types).unwrap_or(0x7F);
                        if (tbits & (1 << 0)) != 0 {
                            scan_ws_buckets(b"{", dst);
                        }
                        if (tbits & (1 << 1)) != 0 {
                            scan_ws_buckets(b"[", dst);
                        }
                        if (tbits & (1 << 2)) != 0 {
                            for i in 0..GRAMMAR_MASK_WORDS {
                                dst[i] |= idx.ws_quote_string_open_mask[i];
                            }
                            scan_list(&idx.ws_quote_complex, dst);
                        }
                        if (tbits & ((1 << 3) | (1 << 4))) != 0 {
                            scan_list(&idx.num_start_candidates, dst);
                        }
                        if (tbits & (1 << 5)) != 0 {
                            scan_list(&idx.lit_start_buckets[0], dst);
                            scan_list(&idx.lit_start_buckets[1], dst);
                        }
                        if (tbits & (1 << 6)) != 0 {
                            scan_list(&idx.lit_start_buckets[2], dst);
                        }
                    }
                }
                PdaState::InString { is_key, esc } => {
                    let restricted_key = is_key
                        && self
                            .current_object_frame()
                            .and_then(|f| f.allowed_keys.as_ref())
                            .is_some();
                    let has_enum = !is_key
                        && self
                            .current_expected_value_schema()
                            .and_then(schema_enum_literals)
                            .is_some();
                    if esc == 0 && !restricted_key && !has_enum {
                        // Sub-3 us precomputed SIMD bitmask OR + tiny complex-exit check!
                        if is_key {
                            for i in 0..GRAMMAR_MASK_WORDS {
                                dst[i] = idx.ci_string_interior[i] | idx.str_key_exit_base[i];
                            }
                            scan_list(&idx.str_key_exit_complex, dst);
                        } else {
                            match self.pda.after_value() {
                                PdaState::Done => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] =
                                            idx.ci_string_interior[i] | idx.str_val_exit_done[i];
                                    }
                                }
                                PdaState::ObjCommaOrEnd => {
                                    let missing_req = self
                                        .current_object_frame()
                                        .is_some_and(|f| !f.all_required_seen());
                                    if missing_req {
                                        for i in 0..GRAMMAR_MASK_WORDS {
                                            dst[i] = idx.ci_string_interior[i]
                                                | idx.str_val_exit_obj_always[i];
                                        }
                                    } else {
                                        for i in 0..GRAMMAR_MASK_WORDS {
                                            dst[i] = idx.ci_string_interior[i]
                                                | idx.str_val_exit_obj_always[i]
                                                | idx.str_val_exit_obj_close[i];
                                        }
                                    }
                                    scan_list(&idx.str_val_exit_obj_complex, dst);
                                }
                                PdaState::ArrCommaOrEnd => {
                                    for i in 0..GRAMMAR_MASK_WORDS {
                                        dst[i] = idx.ci_string_interior[i]
                                            | idx.str_val_exit_arr_base[i];
                                    }
                                    scan_list(&idx.str_val_exit_arr_complex, dst);
                                }
                                _ => {
                                    dst.copy_from_slice(&*idx.ci_string_interior);
                                }
                            }
                        }
                    } else if esc == 1 {
                        scan_start_buckets(b"\"\\/bfnrtu", dst);
                    } else if esc >= 2 {
                        scan_start_buckets(b"0123456789abcdefABCDEF", dst);
                    } else if restricted_key {
                        // Raw UTF-8 byte prefix lookup (handles split multi-byte UTF-8 keys!).
                        let mut seen_b = [false; 256];
                        let mut bvec = Vec::new();
                        if let Some(allowed) = self
                            .current_object_frame()
                            .and_then(|f| f.remaining_allowed_keys())
                        {
                            let prefix = self.active_key_buf.as_slice();
                            for k in allowed {
                                let kb = k.as_bytes();
                                if kb == prefix && !seen_b[b'"' as usize] {
                                    seen_b[b'"' as usize] = true;
                                    bvec.push(b'"');
                                } else if let Some(rest) = kb.strip_prefix(prefix)
                                    && let Some(&nb) = rest.first()
                                        && !seen_b[nb as usize] {
                                            seen_b[nb as usize] = true;
                                            bvec.push(nb);
                                        }
                            }
                        }
                        scan_start_buckets(&bvec, dst);
                    } else {
                        // Enum value: raw UTF-8 byte prefix lookup!
                        let mut seen_b = [false; 256];
                        let mut bvec = Vec::new();
                        if let Some(lits) = self
                            .current_expected_value_schema()
                            .and_then(schema_enum_literals)
                        {
                            let prefix = self.active_val_buf.as_slice();
                            for lit in lits {
                                if let Some(rest) = lit.as_bytes().strip_prefix(prefix)
                                    && let Some(&nb) = rest.first()
                                        && !seen_b[nb as usize] {
                                            seen_b[nb as usize] = true;
                                            bvec.push(nb);
                                        }
                            }
                        }
                        scan_start_buckets(&bvec, dst);
                    }
                }
                PdaState::InNumber(phase) => {
                    scan_start_buckets(b"0123456789", dst);
                    let mut can_close = false;
                    match phase {
                        NumPhase::AfterMinus | NumPhase::Dot | NumPhase::ExpSign => {}
                        NumPhase::Exp => scan_start_buckets(b"+-", dst),
                        NumPhase::Zero | NumPhase::Int => {
                            scan_start_buckets(b".eE", dst);
                            can_close = true;
                        }
                        NumPhase::Frac => {
                            scan_start_buckets(b"eE", dst);
                            can_close = true;
                        }
                        NumPhase::ExpDigits => {
                            can_close = true;
                        }
                    }
                    if can_close {
                        let enum_ok = self
                            .current_expected_value_schema()
                            .and_then(schema_enum_literals)
                            .is_none_or(|lits| {
                                lits.iter()
                                    .any(|l| l.as_bytes() == self.active_val_buf.as_slice())
                            });
                        if enum_ok {
                            for i in 0..GRAMMAR_MASK_WORDS {
                                dst[i] |= idx.ws_only[i];
                            }
                            match self.pda.after_value() {
                                PdaState::ObjCommaOrEnd => {
                                    let missing_req = self
                                        .current_object_frame()
                                        .is_some_and(|f| !f.all_required_seen());
                                    if missing_req {
                                        scan_ws_buckets(b",", dst);
                                    } else {
                                        scan_ws_buckets(b",}", dst);
                                    }
                                }
                                PdaState::ArrCommaOrEnd => {
                                    scan_ws_buckets(b",]", dst);
                                }
                                _ => {}
                            }
                            if self.pda.can_finish_eos() {
                                for i in 0..GRAMMAR_MASK_WORDS {
                                    dst[i] |= idx.eos_mask[i];
                                }
                            }
                        }
                    }
                }
                PdaState::InLit { kind, pos } => {
                    let ki = match kind {
                        LitKind::True => 0,
                        LitKind::False => 1,
                        LitKind::Null => 2,
                    };
                    if (pos as usize) < 5 {
                        scan_list(&idx.lit_cont_buckets[ki][pos as usize], dst);
                    }
                }
            }
        }

        fn push_tag_tail(&mut self, raw: &[u8]) {
            if let Ok(s) = std::str::from_utf8(raw) {
                self.tag_tail.push_str(s);
                if self.tag_tail.len() > 48 {
                    let mut cut = self.tag_tail.len() - 32;
                    while cut < self.tag_tail.len() && !self.tag_tail.is_char_boundary(cut) {
                        cut += 1;
                    }
                    self.tag_tail.drain(..cut);
                }
            }
        }

        fn advance_json_bytes(&mut self, raw: &[u8]) -> bool {
            for &b in raw {
                let prev_state = self.pda.state;
                let prev_depth = self.pda.depth;
                if let Some(vs) = self.current_expected_value_schema() {
                    if let Some(tbits) = schema_allowed_types(vs) {
                        self.pda.allow_float_in_num =
                            !((tbits & (1 << 4)) != 0 && (tbits & (1 << 3)) == 0);
                    } else {
                        self.pda.allow_float_in_num = true;
                    }
                } else {
                    self.pda.allow_float_in_num = true;
                }

                if !self.pda.step_byte(b) {
                    return false;
                }

                // Track container frame push/pop to keep schema stack aligned with PDA stack.
                if self.pda.depth > prev_depth {
                    let entered = self.pda.stack[self.pda.depth - 1];
                    let next_schema = if prev_depth == 0 {
                        self.root_schema.clone()
                    } else {
                        self.active_val_schema.take().or_else(|| match self.frames.last() {
                            Some(SchemaFrame::Array { item_schema, .. }) => item_schema.clone(),
                            _ => None,
                        })
                    };
                    match entered {
                        Container::Object => {
                            self.frames.push(SchemaFrame::Object(ObjectFrame::from_schema(
                                next_schema,
                                self.strict,
                            )));
                        }
                        Container::Array => {
                            let item_schema = next_schema
                                .as_ref()
                                .and_then(|s| s.get("items"))
                                .cloned();
                            self.frames.push(SchemaFrame::Array { item_schema });
                        }
                    }
                    self.active_val_buf.clear();
                    self.active_prop_key = None;
                } else if self.pda.depth < prev_depth {
                    self.frames.pop();
                    self.active_val_schema = None;
                    self.active_val_buf.clear();
                    self.active_prop_key = None;
                }

                // Track lossless UTF-8 key capture & property schema dispatch (including dynamic
                // multi-tool `arguments` schema resolution once `"name"` is captured!).
                if matches!(prev_state, PdaState::ObjKeyOrEnd | PdaState::ObjKey) && b == b'"' {
                    self.active_key_buf.clear();
                } else if let PdaState::InString { is_key: true, esc } = prev_state {
                    if matches!(self.pda.state, PdaState::ObjColon) {
                        let key_bytes = std::mem::take(&mut self.active_key_buf);
                        let key = String::from_utf8(key_bytes)
                            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                        if let Some(SchemaFrame::Object(f)) = self.frames.last_mut() {
                            f.seen_keys.insert(key.clone());
                            f.pending_key = Some(key);
                        }
                    } else if esc == 0 && b == b'\\' {
                        // Escape introducer; wait for next byte.
                    } else if esc == 1 {
                        if b != b'u' {
                            self.active_key_buf.push(unescape_json_byte(b));
                        }
                    } else if esc == 0 {
                        self.active_key_buf.push(b);
                    }
                } else if matches!(prev_state, PdaState::ObjColon) && b == b':' {
                    let pending_key = match self.frames.last_mut() {
                        Some(SchemaFrame::Object(f)) => f.pending_key.take(),
                        _ => None,
                    };
                    let mut prop_schema = match (&pending_key, self.frames.last()) {
                        (Some(k), Some(SchemaFrame::Object(f))) => f.property_schema(k),
                        _ => None,
                    };
                    // Multi-tool JSON dispatch (`L6-G1`): bind `"arguments"` to the chosen tool's
                    // exact parameter schema once `"name"` has been emitted!
                    if self.frames.len() == 1 && pending_key.as_deref() == Some("arguments")
                        && let Some(ref chosen) = self.react_selected_tool
                            && let Some(tool_schema) =
                                self.react_schemas().and_then(|s| s.schema_for(chosen))
                            {
                                prop_schema = Some(tool_schema.clone());
                            }
                    self.active_prop_key = pending_key;
                    self.active_val_schema = prop_schema;
                    self.active_val_buf.clear();
                } else if self.pda.depth == prev_depth
                    && matches!(
                        prev_state,
                        PdaState::ExpectValue
                            | PdaState::ArrValOrEnd
                            | PdaState::InString { is_key: false, .. }
                            | PdaState::InNumber(_)
                            | PdaState::InLit { .. }
                    )
                {
                    let closed_value = matches!(
                        self.pda.state,
                        PdaState::ObjCommaOrEnd | PdaState::ArrCommaOrEnd | PdaState::Done
                    );
                    if !(self.active_val_buf.is_empty() && is_json_ws(b))
                        && (!closed_value
                            || matches!(
                                prev_state,
                                PdaState::InString { .. } | PdaState::InLit { .. }
                            ))
                    {
                        self.active_val_buf.push(b);
                    }
                    if closed_value {
                        if self.frames.len() == 1 && self.active_prop_key.as_deref() == Some("name")
                            && let Ok(Value::String(tool_name)) =
                                serde_json::from_slice::<Value>(&self.active_val_buf)
                            {
                                self.react_selected_tool = Some(tool_name);
                            }
                        self.active_val_buf.clear();
                        self.active_val_schema = None;
                        self.active_prop_key = None;
                    }
                }
            }
            true
        }

        /// Advance the FSM by one accepted/sampled token ID (`O(token_bytes)`).
        pub fn advance_token(&mut self, idx: &VocabGrammarIndex, tok_id: u32) -> bool {
            let raw = idx.table.bytes(tok_id).unwrap_or(&[]);
            self.push_tag_tail(raw);

            if idx.eos_ids.contains(&tok_id) {
                self.phase = FsmPhase::Finished;
                return true;
            }

            match self.phase {
                FsmPhase::PreThinkOrJson => {
                    if idx.think_open_ids.contains(&tok_id) || self.tag_tail.ends_with("<think>") {
                        self.phase = FsmPhase::InThink;
                        return true;
                    }
                    self.phase = FsmPhase::InJson;
                    self.advance_json_bytes(raw)
                }
                FsmPhase::InThink => {
                    if idx.think_close_ids.contains(&tok_id) || self.tag_tail.ends_with("</think>")
                    {
                        self.phase = match self.spec {
                            GrammarSpec::ReactToolCall { .. } => FsmPhase::ReactText,
                            GrammarSpec::ForcedToolCall { .. } => {
                                FsmPhase::ReactForceToolOpen { pos: 0 }
                            }
                            _ => FsmPhase::InJson,
                        };
                    }
                    true
                }
                FsmPhase::ReactText => {
                    if idx.tool_open_ids.contains(&tok_id) || self.tag_tail.ends_with("<tool_call>")
                    {
                        self.reset_tool_call_state();
                    }
                    true
                }
                FsmPhase::ReactForceToolOpen { mut pos } => {
                    if pos == 0 && idx.tool_open_ids.contains(&tok_id) {
                        self.reset_tool_call_state();
                        return true;
                    }
                    for (bi, &b) in raw.iter().enumerate() {
                        if pos == 0 && is_json_ws(b) {
                            continue;
                        }
                        if b == XML_TOOL_OPEN[pos] {
                            pos += 1;
                            if pos == XML_TOOL_OPEN.len() {
                                self.reset_tool_call_state();
                                let rem = &raw[bi + 1..];
                                return if rem.is_empty() {
                                    true
                                } else {
                                    self.advance_react_tool_bytes(rem)
                                };
                            }
                        } else {
                            return false;
                        }
                    }
                    self.phase = FsmPhase::ReactForceToolOpen { pos };
                    true
                }
                FsmPhase::ReactInToolCall { xml_mode, .. } => {
                    if xml_mode {
                        if idx.tool_close_ids.contains(&tok_id) {
                            let ok = self.xml_fsm.as_ref().is_some_and(|x| {
                                matches!(x.state, XmlState::ExpectToolClose { pos: 0 })
                            });
                            if ok {
                                self.phase = FsmPhase::ReactText;
                                self.xml_fsm = None;
                            }
                            return ok;
                        }
                        return self.advance_react_tool_bytes(raw);
                    }
                    if idx.tool_close_ids.contains(&tok_id)
                        || self.tag_tail.ends_with("</tool_call>")
                    {
                        self.phase = FsmPhase::ReactText;
                        return true;
                    }
                    self.advance_react_tool_bytes(raw)
                }
                FsmPhase::ReactPostJson => {
                    if idx.tool_close_ids.contains(&tok_id)
                        || self.tag_tail.ends_with("</tool_call>")
                    {
                        self.phase = FsmPhase::ReactText;
                        return true;
                    }
                    raw.iter().all(|&b| is_json_ws(b))
                }
                FsmPhase::InJson => self.advance_json_bytes(raw),
                FsmPhase::Finished => raw.iter().all(|&b| is_json_ws(b)),
            }
        }

        /// Speculatively compute sequential grammar bitmasks for `DFlash-2` draft verification
        /// (`VERIFY_W` positions: mask `0` validates draft `0`, ..., mask `K` validates the bonus
        /// token after `draft_toks[K-1]`). Does not mutate `self`.
        ///
        /// Stops cleanly at the first illegal draft token `i` (returning `i + 1` so position `i`
        /// still rejects and resamples from `masks_out[i]`, without advancing into corrupted state).
        pub fn advance_speculative_chain(
            &self,
            idx: &VocabGrammarIndex,
            draft_toks: &[u32],
            masks_out: &mut [[u32; GRAMMAR_MASK_WORDS]],
        ) -> usize {
            let n_pos = masks_out.len().min(draft_toks.len() + 1);
            let mut sim = self.clone();
            for i in 0..n_pos {
                let was_constrained = sim.is_constrained();
                let filled_mask = sim.fill_bitmask(idx, &mut masks_out[i]);
                if !filled_mask {
                    if was_constrained {
                        // Constrained grammar yielded an empty valid mask: refuse unconstrained
                        // fallback and stop speculative verification here.
                        return i;
                    }
                    masks_out[i].copy_from_slice(&*idx.all_valid);
                }
                if i < draft_toks.len() {
                    let dt = draft_toks[i];
                    if filled_mask && !is_bit_set(&masks_out[i], dt as usize) {
                        return i + 1;
                    }
                    if !sim.advance_token(idx, dt) {
                        return i + 1;
                    }
                }
            }
            n_pos
        }
    }
}
