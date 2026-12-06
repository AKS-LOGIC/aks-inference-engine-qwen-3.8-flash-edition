//! The multimodal request contract (GV: OpenAI content-parts, Anthropic image blocks).
//!
//! This is the layer that decides *what the engine must do* for an image request: parse the
//! parts, decode the payload, account for the visual tokens, and reject what cannot fit the
//! enforced window — all before any GPU work. The token arithmetic comes from the measured
//! sidecar geometry (patch 16, merge 2, 2304 positions for a 768px grid -> 576 tokens per
//! full-resolution image), not from a convention.

use anyhow::Result;
use serde_json::Value;

/// A 768x768 image contributes this many visual tokens: (768/16)^2 / 2^2 = 576.
pub fn visual_tokens(width: u32, height: u32, patch: u32, merge: u32) -> u64 {
    if patch == 0 || merge == 0 {
        return 0;
    }
    let pw = (width as u64 / patch as u64).max(1);
    let ph = (height as u64 / patch as u64).max(1);
    (pw * ph) / (merge as u64 * merge as u64)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Media {
    Jpeg,
    Png,
    WebP,
    Gif,
    Other(&'static str),
}

impl Media {
    /// Magic-byte sniffing, never the declared label: a client that says `image/png` and
    /// sends JPEG must not steer the decoder.
    pub fn sniff(b: &[u8]) -> Media {
        if b.starts_with(&[0xff, 0xd8, 0xff]) {
            Media::Jpeg
        } else if b.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]) {
            Media::Png
        } else if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
            Media::WebP
        } else if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
            Media::Gif
        } else {
            Media::Other("unknown")
        }
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Media::Jpeg => "image/jpeg",
            Media::Png => "image/png",
            Media::WebP => "image/webp",
            Media::Gif => "image/gif",
            Media::Other(s) => s,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Text(String),
    Image {
        media: Media,
        /// Encoded bytes (post base64). Pixels are decoded by the vision path.
        bytes: Vec<u8>,
    },
    /// Reserved for V3: the chat template already has `<|video_pad|>` markers.
    Video,
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub parts: Vec<Part>,
    /// Assistant chain-of-thought, rendered by the template's `<think>` block.
    pub reasoning_content: Option<String>,
    /// True when the message carries `tool_calls` (the template branch AKS refuses).
    pub tool_calls: bool,
}

impl Message {
    pub fn images(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter().filter(|p| matches!(p, Part::Image { .. }))
    }
    pub fn text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match p {
                Part::Text(s) => Some(s.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("")
    }
}

/// Anthropic carries the system prompt at the **top level**, not inside `messages`. Folding
/// it into a leading system message is what keeps the two API shapes equivalent: dropping it
/// (the earlier behaviour) ran the model with no instructions while reporting success. A
/// measured live diff: the same request priced 195 tokens over OpenAI and 187 over Anthropic,
/// exactly the 8-token system block.
///
/// Accepts a bare string or an array of `{type:"text",text:...}` blocks; empty/absent system
/// contributes nothing.
pub fn anthropic_messages(v: &serde_json::Value) -> Vec<serde_json::Value> {
    let mut out: Vec<serde_json::Value> = Vec::new();
    if let Some(sys) = v.get("system") {
        let text = match sys {
            serde_json::Value::String(t) => Some(t.clone()),
            serde_json::Value::Array(items) => {
                let joined = items
                    .iter()
                    .filter_map(|i| i.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("\n");
                Some(joined)
            }
            _ => None,
        };
        if let Some(t) = text
            && !t.is_empty()
        {
            out.push(serde_json::json!({ "role": "system", "content": t }));
        }
    }
    if let Some(serde_json::Value::Array(m)) = v.get("messages") {
        out.extend(m.iter().cloned());
    }
    out
}

/// Geometry the token accounting needs, read from the sidecar: patch 16, merge 2, and the
/// position-table ceiling (2304 patches for a 768px image).
#[derive(Debug, Clone, Copy)]
pub struct Caps {
    pub patch: u32,
    pub merge: u32,
    pub max_patches: usize,
}

impl Caps {
    /// The measured Qwen3.8-Flash-Next vision geometry.
    pub fn flash_next() -> Caps {
        Caps { patch: 16, merge: 2, max_patches: 2304 }
    }
    fn preproc(&self) -> crate::preprocess::Preproc {
        let f = (self.patch * self.merge) as usize;
        crate::preprocess::Preproc {
            patch: self.patch as usize,
            merge: self.merge as usize,
            factor: f,
            max_patches: self.max_patches,
            min_pixels: f * f,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }
}

/// Visual tokens an encoded image will occupy, from its header dimensions. Falls back to
/// the full-resolution cost (576) when the format has no readable header, so an unreadable
/// image is charged the worst case rather than zero.
pub fn image_tokens(bytes: &[u8], c: &Caps) -> u64 {
    match crate::preprocess::Preproc::dims(bytes) {
        Ok((w, h, _)) => c.preproc().plan(w, h).2,
        Err(_) => visual_tokens(768, 768, c.patch, c.merge),
    }
}

/// A parsed request: messages, per-image token cost, and the totals the scheduler needs.
#[derive(Debug, Clone)]
pub struct Prompt {
    pub messages: Vec<Message>,
    pub patch: u32,
    pub merge: u32,
    /// Tokens each image contributes, in order (parallel to `image_count()`).
    pub per_image_tokens: Vec<u64>,
    /// `(w, h)` of each image as read from its header, 0,0 when unreadable.
    pub per_image_dims: Vec<(u32, u32)>,
    /// Text tokens counted by the tokenizer upstream; this layer accounts for images and
    /// reports the visible text length, so `text_tokens` is a lower bound when unset.
    pub text_tokens: u64,
}

impl Prompt {
    /// Parse an OpenAI-shaped request body (`{"messages": [...], ...}`).
    pub fn from_openai_json(body: &str, patch: u32, merge: u32) -> Result<Prompt> {
        let v: serde_json::Value = serde_json::from_str(body)?;
        let msgs = v
            .get("messages")
            .and_then(|m| m.as_array())
            .ok_or_else(|| anyhow::anyhow!("request has no messages array"))?;
        Self::from_openai(msgs, patch, merge)
    }

    /// Parse an Anthropic-shaped request body (`{"messages": [...], "system": "..."}`).
    pub fn from_anthropic_json(body: &str, patch: u32, merge: u32) -> Result<Prompt> {
        let v: serde_json::Value = serde_json::from_str(body)?;
        let msgs = anthropic_messages(&v);
        anyhow::ensure!(!msgs.is_empty(), "request has no messages")
            ;
        Self::from_anthropic(&msgs, patch, merge)
    }
    pub fn image_count(&self) -> usize {
        self.per_image_tokens.len()
    }
    pub fn image_tokens(&self) -> u64 {
        self.per_image_tokens.iter().sum()
    }
    pub fn total_tokens(&self) -> u64 {
        self.text_tokens + self.image_tokens()
    }
    /// The token span each image occupies when spliced into the sequence: the engine writes
    /// `image_token_id` (measured: qwen4exp.ple.image_token_id = 248056) `n` times.
    pub fn image_spans(&self) -> Vec<(usize, usize)> {
        let mut at = self.text_tokens as usize;
        let mut out = Vec::with_capacity(self.per_image_tokens.len());
        for &n in &self.per_image_tokens {
            out.push((at, at + n as usize));
            at += n as usize;
        }
        out
    }
    pub fn fits(&self, context_tokens: u64, max_output: u64) -> bool {
        self.total_tokens().saturating_add(max_output) <= context_tokens
    }

    /// OpenAI `/v1/chat/completions`: `content` is a string, or an array of
    /// `{type:"text"|"image_url", image_url:{url:"data:image/jpeg;base64,..."}}`.
    pub fn from_openai(messages: &[Value], patch: u32, merge: u32) -> Result<Prompt> {
        let mut out: Vec<Message> = Vec::new();
        let mut per_image = Vec::new();
        let mut dims_list: Vec<(u32, u32)> = Vec::new();
        let mut text_tokens = 0u64;

        for m in messages {
            let raw_role = m
                .get("role")
                .and_then(|r| r.as_str())
                .unwrap_or("user");

            let role = match raw_role {
                "developer" => "developer",
                "system" => "system",
                "tool" => "tool",
                "assistant" => "assistant",
                _ => "user",
            };

            let mut parts = Vec::new();
            let content = m.get("content");
            match content {
                Some(Value::String(s)) => {
                    text_tokens += s.split_whitespace().count() as u64;
                    parts.push(Part::Text(s.clone()));
                }
                Some(Value::Array(items)) => {
                    let is_openai_parts = items.is_empty()
                        || items.iter().all(|it| {
                            matches!(
                                it.get("type").and_then(|t| t.as_str()),
                                Some("text" | "image_url")
                            )
                        });
                    if raw_role == "tool" && !is_openai_parts {
                        let s = Value::Array(items.clone()).to_string();
                        text_tokens += s.split_whitespace().count() as u64;
                        parts.push(Part::Text(s));
                    } else {
                        for it in items {
                            match it.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                                "text" => {
                                    let s = it
                                        .get("text")
                                        .and_then(|t| t.as_str())
                                        .unwrap_or("")
                                        .to_string();
                                    text_tokens += s.split_whitespace().count() as u64;
                                    parts.push(Part::Text(s));
                                }
                                "image_url" => {
                                    let url = it
                                        .get("image_url")
                                        .and_then(|u| u.get("url"))
                                        .and_then(|u| u.as_str())
                                        .ok_or_else(|| {
                                            anyhow::anyhow!("image_url part without url")
                                        })?;
                                    let bytes = decode_data_uri(url)?;
                                    parts.push(record_image_bytes(
                                        bytes,
                                        patch,
                                        merge,
                                        &mut per_image,
                                        &mut dims_list,
                                    ));
                                }
                                other => anyhow::bail!("unsupported content part type {other:?}"),
                            }
                        }
                    }
                }
                Some(v @ (Value::Object(_) | Value::Number(_) | Value::Bool(_)))
                    if raw_role == "tool" =>
                {
                    let s = v.to_string();
                    text_tokens += s.split_whitespace().count() as u64;
                    parts.push(Part::Text(s));
                }
                _ => {}
            }

            // Append assistant tool calls formatted into Qwen XML.
            if let Some(tool_calls) = m.get("tool_calls").and_then(|t| t.as_array()) {
                let mut tc_xml = String::new();
                for tc in tool_calls {
                    let func = tc.get("function").filter(|f| f.is_object()).unwrap_or(tc);
                    let name = func
                        .get("name")
                        .and_then(|n| n.as_str())
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            anyhow::anyhow!("assistant tool_call entry missing non-empty function.name")
                        })?;
                    format_qwen_tool_call(name, func.get("arguments"), &mut tc_xml);
                }
                append_tool_calls_xml(&mut parts, tc_xml, &mut text_tokens);
            }

            // An assistant turn with no parts is legal (tool-call-only). A user/developer turn
            // with empty content is what the harness sends for checkpoint/continuation turns;
            // keep it as an empty text part so the transcript stays in order.
            if parts.is_empty() {
                parts.push(Part::Text(String::new()));
            }

            // Consolidate all system/developer instructions into the system block at out[0].
            if role == "system" || role == "developer" {
                if out.is_empty() {
                    out.push(Message {
                        role: "system".to_string(),
                        parts,
                        reasoning_content: None,
                        tool_calls: false,
                    });
                } else if out[0].role == "system" {
                    if let Some(Part::Text(s)) = out[0].parts.first_mut() {
                        s.push_str("\n\n");
                        for p in parts {
                            if let Part::Text(pt) = p {
                                s.push_str(&pt);
                            }
                        }
                    }
                } else {
                    out.insert(0, Message {
                        role: "system".to_string(),
                        parts,
                        reasoning_content: None,
                        tool_calls: false,
                    });
                }
                continue;
            }

            let reasoning_content = m
                .get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|r| r.as_str())
                .map(|s| s.to_string());

            out.push(Message {
                role: role.to_string(),
                parts,
                reasoning_content,
                tool_calls: false,
            });
        }
        Ok(Prompt {
            messages: out,
            patch,
            merge,
            per_image_tokens: per_image,
            per_image_dims: dims_list,
            text_tokens,
        })
    }

    /// Anthropic `/v1/messages`: `content` is a string or an array of blocks
    /// (`text`, `image`, `thinking`, `tool_use`, `tool_result`).
    pub fn from_anthropic(messages: &[Value], patch: u32, merge: u32) -> Result<Prompt> {
        let mut out = Vec::new();
        let mut per_image = Vec::new();
        let mut dims_list: Vec<(u32, u32)> = Vec::new();
        let mut text_tokens = 0u64;
        for m in messages {
            let role = m
                .get("role")
                .and_then(|r| r.as_str())
                .unwrap_or("user")
                .to_string();
            let content = m.get("content").unwrap_or(&Value::Null);
            let mut parts = Vec::new();
            let mut tc_xml = String::new();
            let mut reasoning_content: Option<String> = None;
            let mut emitted_tool_result = false;
            match content {
                Value::Null => {}
                Value::String(s) => {
                    text_tokens += s.split_whitespace().count() as u64;
                    parts.push(Part::Text(s.clone()));
                }
                Value::Array(items) => {
                    for it in items {
                        match it.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                            "text" => {
                                let s = it
                                    .get("text")
                                    .and_then(|t| t.as_str())
                                    .ok_or_else(|| anyhow::anyhow!("text block without text"))?
                                    .to_string();
                                text_tokens += s.split_whitespace().count() as u64;
                                parts.push(Part::Text(s));
                            }
                            "image" => {
                                parts.push(parse_anthropic_image(
                                    it,
                                    patch,
                                    merge,
                                    &mut per_image,
                                    &mut dims_list,
                                )?);
                            }
                            "thinking" => {
                                anyhow::ensure!(
                                    role == "assistant",
                                    "thinking block is only valid in assistant messages"
                                );
                                let s = it
                                    .get("thinking")
                                    .or_else(|| it.get("text"))
                                    .and_then(|t| t.as_str())
                                    .ok_or_else(|| anyhow::anyhow!("thinking block without thinking text"))?;
                                text_tokens += s.split_whitespace().count() as u64;
                                match &mut reasoning_content {
                                    None => reasoning_content = Some(s.to_string()),
                                    Some(prev) => {
                                        if !prev.is_empty() && !s.is_empty() {
                                            prev.push('\n');
                                        }
                                        prev.push_str(s);
                                    }
                                }
                            }
                            "tool_use" => {
                                anyhow::ensure!(
                                    role == "assistant",
                                    "tool_use block is only valid in assistant messages"
                                );
                                let name = it
                                    .get("name")
                                    .and_then(|n| n.as_str())
                                    .filter(|s| !s.is_empty())
                                    .ok_or_else(|| {
                                        anyhow::anyhow!("tool_use block missing non-empty name")
                                    })?;
                                format_qwen_tool_call(name, it.get("input"), &mut tc_xml);
                            }
                            "tool_result" => {
                                anyhow::ensure!(
                                    role == "user",
                                    "tool_result block is only valid in user messages"
                                );
                                if !parts.is_empty() {
                                    out.push(Message {
                                        role: role.clone(),
                                        parts: std::mem::take(&mut parts),
                                        reasoning_content: None,
                                        tool_calls: false,
                                    });
                                }
                                let tr_parts = parse_anthropic_tool_result(
                                    it.get("content"),
                                    patch,
                                    merge,
                                    &mut per_image,
                                    &mut dims_list,
                                    &mut text_tokens,
                                )?;
                                out.push(Message {
                                    role: "tool".to_string(),
                                    parts: tr_parts,
                                    reasoning_content: None,
                                    tool_calls: false,
                                });
                                emitted_tool_result = true;
                            }
                            other => anyhow::bail!("unsupported content block type {other:?}"),
                        }
                    }
                }
                _ => anyhow::bail!("content must be a string or an array of blocks"),
            }
            append_tool_calls_xml(&mut parts, tc_xml, &mut text_tokens);
            if parts.is_empty() && emitted_tool_result {
                continue;
            }
            if parts.is_empty() {
                parts.push(Part::Text(String::new()));
            }
            out.push(Message {
                role,
                parts,
                reasoning_content,
                tool_calls: false,
            });
        }
        Ok(Prompt {
            messages: out,
            patch,
            merge,
            per_image_tokens: per_image,
            per_image_dims: dims_list,
            text_tokens,
        })
    }
}

fn record_image_bytes(
    bytes: Vec<u8>,
    patch: u32,
    merge: u32,
    per_image: &mut Vec<u64>,
    dims_list: &mut Vec<(u32, u32)>,
) -> Part {
    let media = Media::sniff(&bytes);
    let caps = Caps { patch, merge, max_patches: 2304 };
    let dims = crate::preprocess::Preproc::dims(&bytes)
        .map(|(w, h, _)| (w, h))
        .unwrap_or((0, 0));
    per_image.push(image_tokens(&bytes, &caps));
    dims_list.push(dims);
    Part::Image { media, bytes }
}

fn parse_anthropic_image(
    it: &Value,
    patch: u32,
    merge: u32,
    per_image: &mut Vec<u64>,
    dims_list: &mut Vec<(u32, u32)>,
) -> Result<Part> {
    let src = it
        .get("source")
        .ok_or_else(|| anyhow::anyhow!("image block without source"))?;
    let kind = src.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let data = src
        .get("data")
        .and_then(|d| d.as_str())
        .ok_or_else(|| anyhow::anyhow!("image source without data"))?;
    let bytes = match kind {
        "base64" => b64(data)?,
        "text" => anyhow::bail!("image source type text is not an image"),
        other => anyhow::bail!("unsupported image source type {other:?}"),
    };
    Ok(record_image_bytes(bytes, patch, merge, per_image, dims_list))
}

fn parse_anthropic_tool_result(
    content: Option<&Value>,
    patch: u32,
    merge: u32,
    per_image: &mut Vec<u64>,
    dims_list: &mut Vec<(u32, u32)>,
    text_tokens: &mut u64,
) -> Result<Vec<Part>> {
    let mut tr_parts = Vec::new();
    match content {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            *text_tokens += s.split_whitespace().count() as u64;
            tr_parts.push(Part::Text(s.clone()));
        }
        Some(Value::Array(items)) => {
            let is_block_array = items.is_empty()
                || items.iter().all(|b| {
                    matches!(
                        b.get("type").and_then(|t| t.as_str()),
                        Some("text" | "image")
                    )
                });
            if !is_block_array {
                let s = Value::Array(items.clone()).to_string();
                *text_tokens += s.split_whitespace().count() as u64;
                tr_parts.push(Part::Text(s));
            } else {
                for b in items {
                    match b.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                        "text" => {
                            let s = b
                                .get("text")
                                .and_then(|t| t.as_str())
                                .ok_or_else(|| anyhow::anyhow!("tool_result text block without text"))?
                                .to_string();
                            *text_tokens += s.split_whitespace().count() as u64;
                            tr_parts.push(Part::Text(s));
                        }
                        "image" => {
                            tr_parts.push(parse_anthropic_image(
                                b,
                                patch,
                                merge,
                                per_image,
                                dims_list,
                            )?);
                        }
                        other => anyhow::bail!("unsupported tool_result content block type {other:?}"),
                    }
                }
            }
        }
        Some(v) => {
            let s = v.to_string();
            *text_tokens += s.split_whitespace().count() as u64;
            tr_parts.push(Part::Text(s));
        }
    }
    if tr_parts.is_empty() {
        tr_parts.push(Part::Text(String::new()));
    }
    Ok(tr_parts)
}

fn format_qwen_tool_call(name: &str, args_val: Option<&Value>, tc_xml: &mut String) {
    tc_xml.push_str(&format!("<tool_call>\n<function={name}>\n"));
    let parsed: Option<Value> = match args_val {
        Some(Value::String(s)) => serde_json::from_str(s).ok(),
        Some(Value::Object(_)) => args_val.cloned(),
        _ => None,
    };
    if let Some(Value::Object(map)) = parsed {
        for (k, v) in map {
            let v_str = match v {
                Value::String(st) => st,
                _ => v.to_string(),
            };
            tc_xml.push_str(&format!("<parameter={k}>\n{v_str}\n</parameter>\n"));
        }
    } else if let Some(Value::String(raw_str)) = args_val
        && !raw_str.trim().is_empty()
    {
        tc_xml.push_str(&format!("<parameter=arguments>\n{raw_str}\n</parameter>\n"));
    }
    tc_xml.push_str("</function>\n</tool_call>\n");
}

fn append_tool_calls_xml(parts: &mut Vec<Part>, mut tc_xml: String, text_tokens: &mut u64) {
    if tc_xml.is_empty() {
        return;
    }
    let has_prior_content = parts.iter().any(|p| match p {
        Part::Text(s) => !s.trim().is_empty(),
        Part::Image { .. } | Part::Video => true,
    });
    if has_prior_content {
        if let Some(Part::Text(last)) = parts.last_mut() {
            let trimmed_len = last.trim_end().len();
            last.truncate(trimmed_len);
        }
        tc_xml = format!("\n\n{tc_xml}");
    }
    *text_tokens += tc_xml.split_whitespace().count() as u64;
    parts.push(Part::Text(tc_xml));
}

/// Base64 payload of a `data:<media>;base64,<...>` URI (also accepts a bare base64 string).
pub fn decode_data_uri(uri: &str) -> Result<Vec<u8>> {
    let rest = match uri.strip_prefix("data:") {
        Some(r) => match r.find(',') {
            Some(i) => &r[i + 1..],
            None => anyhow::bail!("data URI without a comma"),
        },
        None => uri, // a bare base64 payload is accepted
    };
    b64(rest)
}

pub fn b64(s: &str) -> Result<Vec<u8>> {
    use base64::Engine as _;
    let v = base64::engine::general_purpose::STANDARD
        .decode(s.trim())
        .map_err(|e| anyhow::anyhow!("base64: {e}"))?;
    anyhow::ensure!(!v.is_empty(), "empty base64 payload");
    Ok(v)
}

/// Encode, for fixtures and for the vision path's round-trips.
pub fn b64_encode(b: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Pure-Rust Miri UB / leak harness covering OpenAI & Anthropic JSON parsers,
    /// base64 data-URI decoding, media magic sniffing, tool call/result normalization,
    /// and refusal of malformed payloads.
    #[test]
    fn miri_prompt_json_b64_ub() {
        let jpg_raw = [0xffu8, 0xd8, 0xff, 0xdb, 0x00, 0x02, 0x00, 0x7f, 0xff, 0xd9];
        let j = b64_encode(&jpg_raw);
        assert_eq!(b64(&j).unwrap(), jpg_raw);
        assert_eq!(Media::sniff(&jpg_raw), Media::Jpeg);
        assert_eq!(Media::sniff(b"\x89PNG\r\n\x1a\nxx"), Media::Png);
        assert_eq!(visual_tokens(768, 768, 16, 2), 576);

        let oa = Prompt::from_openai(
            &[
                json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "compare"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{j}")}}
                    ]
                }),
                json!({
                    "role": "assistant",
                    "content": "Checking.",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "ping", "arguments": "{\"n\":1}"}
                    }]
                }),
                json!({"role": "tool", "content": {"ok": true}}),
            ],
            16,
            2,
        )
        .expect("openai parse");
        assert_eq!(oa.image_count(), 1);
        assert_eq!(oa.image_tokens(), 576);
        assert!(oa.fits(262_144, 1024));
        assert!(!oa.fits(600, 1024));

        let ant = json!({
            "system": [{"type": "text", "text": "Be concise."}],
            "messages": [
                {"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": &j}},
                    {"type": "text", "text": "hi"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "plan"},
                    {"type": "tool_use", "id": "t1", "name": "ping", "input": {"n": 1}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "ok"}]}
                ]}
            ]
        });
        let pa = Prompt::from_anthropic_json(&ant.to_string(), 16, 2).expect("anthropic parse");
        assert_eq!(pa.messages.len(), 4);
        assert_eq!(pa.messages[2].reasoning_content.as_deref(), Some("plan"));

        assert!(decode_data_uri("data:image/jpeg;base64").is_err());
        assert!(Prompt::from_openai(&[json!({"role":"user","content":[{"type":"audio"}]})], 16, 2).is_err());
    }
}
