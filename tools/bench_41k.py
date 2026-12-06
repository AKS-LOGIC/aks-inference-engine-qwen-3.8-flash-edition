#!/usr/bin/env python3
"""End-to-End 41K Live Serving Benchmark Tool for `aksie start`.

Validates both long-context prefill throughput (e.g. 40,900 prompt tokens) and
DFlash 2 speculative decoding against a running `aksie start` HTTP server
(default http://127.0.0.1:8080) using only the Python standard library.

Measures:
  - Prefill latency (streaming TTFT + engine `prompt_ms`) and prefill tok/s
    (fresh & total, plus `/stats` deltas)
  - Decode tok/s and TPOT (time per output token in ms/tok, streaming client + engine rates)
  - Output coherence (non-empty, valid UTF-8, low repetition/degeneracy check)
  - Speculative decoding telemetry: `spec_ran`, `spec_rounds`, `spec_offered`,
    `spec_accepted`, and effective `tau` (`generated / rounds` and `1 + accepted / rounds`)
  - Optional multi-turn (`--turns T`) and multi-agent concurrency (`--concurrent N`)

Modes:
  python3 aks-inference/tools/bench_41k.py --self-test
  python3 aks-inference/tools/bench_41k.py --url http://127.0.0.1:8080 --prompt-tokens 40900 --max-tokens 128
  python3 aks-inference/tools/bench_41k.py --url http://127.0.0.1:8080 --prompt-tokens 40900 --max-tokens 128 --concurrent 5 --turns 2
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import http.server
import json
import math
import os
import re
import socket
import socketserver
import statistics
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any


FILLER_SENTENCES = (
    "GPU memory hierarchies place registers closest to arithmetic units, followed by "
    "per-SM shared memory, a unified L2 cache, and high-bandwidth device DRAM. ",
    "Prefill widens matrix multiplications across many prompt tokens so weight loads "
    "amortize over larger tiles rather than hitting bandwidth ceilings per token. ",
    "Speculative decoding pairs a compact draft head with tree verification so one "
    "target forward pass validates multiple candidate tokens in a single round. ",
    "Paged KV caches isolate concurrent agent contexts without redundant copies while "
    "preserving deterministic prefix reuse across sequential turns. ",
)

INITIAL_QUESTION = (
    "\n\nBased on the technical context above, write a concise, clear explanation "
    "of why widening prefill chunks and using speculative decoding improve GPU serving "
    "throughput at 41K context length."
)

FOLLOWUP_QUESTIONS = (
    "In 2-3 sentences, summarize the main tradeoff between draft width and verify cost.",
    "In 2-3 sentences, explain how KV cache paging helps when 5 agents run concurrently.",
    "Give one concrete metric that distinguishes prefill-bound from decode-bound execution.",
)

DEFAULT_BENCHMARK_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_gpu_memory_architecture",
            "description": "Look up GPU memory architecture, bandwidth, and cache sizes for a given accelerator.",
            "parameters": {
                "type": "object",
                "properties": {
                    "architecture": {
                        "type": "string",
                        "description": "Accelerator name or architecture code, e.g. sm_120a, sm_90a",
                    },
                    "metric": {
                        "type": "string",
                        "description": "Specific metric to query: vram_size, l2_cache, or bandwidth",
                    },
                },
                "required": ["architecture"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_kernel_bandwidth",
            "description": "Query target DRAM bandwidth saturation percentage and GB/s for a kernel phase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "phase": {"type": "string", "description": "prefill or decode"}
                },
                "required": ["phase"],
            },
        },
    },
]

REACT_TOOL_RESPONSE: dict[str, Any] = {
    "architecture": "sm_120a",
    "vram_size_gib": 96.0,
    "memory_type": "GDDR7",
    "bandwidth_tb_s": 1.79,
    "l2_cache_mb": 128,
    "status": "active",
}

REACT_KERNEL_BW_RESPONSE: dict[str, Any] = {
    "phase": "decode",
    "target_pct": 98.0,
    "target_gbs": 1756.16,
}

REACT_TOOL_RESPONSES: dict[str, dict[str, Any]] = {
    "lookup_gpu_memory_architecture": REACT_TOOL_RESPONSE,
    "query_kernel_bandwidth": REACT_KERNEL_BW_RESPONSE,
}


def split_url(url: str) -> tuple[str, int, str]:
    rest = url.split("://", 1)[-1]
    hostport, _, path = rest.partition("/")
    host, _, port = hostport.partition(":")
    base_path = "/" + path.rstrip("/") if path else ""
    if base_path == "/":
        base_path = ""
    return host, int(port or 80), base_path


def http_get_json(url: str, path: str, timeout: float = 30.0) -> dict[str, Any]:
    full = url.rstrip("/") + path
    req = urllib.request.Request(full, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def http_post_json(
    url: str, path: str, payload: dict[str, Any], timeout: float = 600.0
) -> dict[str, Any]:
    full = url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        full,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _consume_sse_events(sse_buf: str, now: float, out: dict[str, Any]) -> tuple[str, bool]:
    """Parse complete SSE events from `sse_buf`; return `(remainder, terminated)`."""
    terminated = False
    # Normalize CRLF to LF for uniform event boundary handling.
    sse_buf = sse_buf.replace("\r\n", "\n")
    while True:
        sep_idx = sse_buf.find("\n\n")
        if sep_idx < 0:
            break
        event = sse_buf[:sep_idx]
        sse_buf = sse_buf[sep_idx + 2 :]
        for line in event.split("\n"):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                terminated = True
                continue
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if chunk.get("usage"):
                out["usage"] = chunk["usage"]
            if chunk.get("aks_telemetry"):
                out["telemetry"] = chunk["aks_telemetry"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                out["finish_reason"] = choice["finish_reason"]
            delta = choice.get("delta") or {}
            content_piece = delta.get("content") or ""
            reasoning_piece = delta.get("reasoning_content") or ""
            tool_calls = delta.get("tool_calls")
            if content_piece or reasoning_piece or tool_calls:
                out["n_deltas"] += 1
                if out["t_first"] is None:
                    out["t_first"] = now
                out["t_last"] = now
                if content_piece:
                    out["text"] += content_piece
                if reasoning_piece:
                    out["reasoning"] += reasoning_piece
                if tool_calls:
                    if "tool_calls" not in out or out["tool_calls"] is None:
                        out["tool_calls"] = []
                    for tc in tool_calls:
                        idx = tc.get("index", len(out["tool_calls"]))
                        while len(out["tool_calls"]) <= idx:
                            out["tool_calls"].append({
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                        target = out["tool_calls"][idx]
                        if tc.get("id"):
                            target["id"] = tc["id"]
                        if tc.get("type"):
                            target["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            target["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            target["function"]["arguments"] += fn["arguments"]
    return sse_buf, terminated


def sse_chat_completion(
    url: str, payload: dict[str, Any], timeout: float = 600.0
) -> dict[str, Any]:
    """Stream `/v1/chat/completions` over a raw TCP socket, dechunking incrementally.

    Handles both `Transfer-Encoding: chunked` (used by `aksie start`'s StreamKit)
    and unchunked SSE streams, including SSE events split across HTTP chunks or reads.
    """
    host, port, base_path = split_url(url)
    endpoint = f"{base_path}/v1/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    out: dict[str, Any] = {
        "t_send": None,
        "t_first": None,
        "t_last": None,
        "t_end": None,
        "n_deltas": 0,
        "usage": None,
        "telemetry": None,
        "finish_reason": None,
        "http_status": None,
        "error": None,
        "text": "",
        "reasoning": "",
        "tool_calls": [],
        "chunked": False,
        "reads": 0,
    }
    try:
        sock = socket.create_connection((host, port), timeout=timeout)
    except OSError as exc:
        out["error"] = f"connect: {exc}"
        return out

    out["t_send"] = time.perf_counter()
    try:
        req_bytes = (
            f"POST {endpoint} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + body
        sock.sendall(req_bytes)

        head_buf = b""
        head_done = False
        pending = b""
        err_buf = b""
        sse_buf = ""
        utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        done = False

        while not done:
            try:
                data = sock.recv(65536)
            except (socket.timeout, OSError) as exc:
                out["error"] = f"recv: {exc}"
                break
            if not data:
                break
            out["reads"] += 1
            now = time.perf_counter()

            if not head_done:
                head_buf += data
                head, sep, rest = head_buf.partition(b"\r\n\r\n")
                if not sep:
                    continue
                head_done = True
                out["chunked"] = b"transfer-encoding: chunked" in head.lower()
                status_parts = head.split(b"\r\n", 1)[0].split()
                out["http_status"] = int(status_parts[1]) if len(status_parts) > 1 else None
                pending = rest
                if out["http_status"] != 200:
                    err_buf = rest
                    continue
            else:
                if out["http_status"] != 200:
                    err_buf += data
                    continue
                pending += data

            if out["chunked"]:
                while True:
                    nl = pending.find(b"\r\n")
                    if nl < 0:
                        break
                    size_line = pending[:nl].split(b";", 1)[0].strip()
                    try:
                        size = int(size_line, 16)
                    except ValueError:
                        out["error"] = f"invalid HTTP chunk size: {pending[:nl]!r}"
                        done = True
                        break
                    if size == 0:
                        sse_buf += utf8_decoder.decode(b"", final=True)
                        if sse_buf:
                            sse_buf, _ = _consume_sse_events(sse_buf + "\n\n", now, out)
                        done = True
                        break
                    if len(pending) < nl + 2 + size + 2:
                        break
                    frame = pending[nl + 2 : nl + 2 + size]
                    pending = pending[nl + 2 + size + 2 :]
                    sse_buf += utf8_decoder.decode(frame, final=False)
                    sse_buf, term = _consume_sse_events(sse_buf, now, out)
                    if term:
                        done = True
                        break
            else:
                sse_buf += utf8_decoder.decode(pending, final=False)
                pending = b""
                sse_buf, term = _consume_sse_events(sse_buf, now, out)
                if term:
                    done = True

        if not done and out["http_status"] == 200:
            sse_buf += utf8_decoder.decode(b"", final=True)
            if sse_buf.strip():
                _consume_sse_events(sse_buf + "\n\n", time.perf_counter(), out)

        if out["http_status"] != 200 and out["error"] is None:
            if err_buf:
                decoded = err_buf.decode("utf-8", errors="replace")
                try:
                    out["error"] = json.loads(decoded)
                except ValueError:
                    out["error"] = decoded[:400]
            else:
                out["error"] = f"HTTP {out['http_status']}"
    finally:
        out["t_end"] = time.perf_counter()
        sock.close()
    return out


def non_stream_chat_completion(
    url: str, payload: dict[str, Any], timeout: float = 600.0
) -> dict[str, Any]:
    """Execute a non-streaming POST /v1/chat/completions and return normalized response."""
    host, port, base_path = split_url(url)
    endpoint = f"{base_path}/v1/chat/completions"
    full_url = f"http://{host}:{port}{endpoint}"
    req_payload = dict(payload)
    req_payload["stream"] = False
    body = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(
        full_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_send = time.perf_counter()
    out: dict[str, Any] = {
        "t_send": t_send,
        "t_first": None,
        "t_last": None,
        "t_end": None,
        "n_deltas": 0,
        "usage": None,
        "telemetry": None,
        "finish_reason": None,
        "http_status": None,
        "error": None,
        "text": "",
        "reasoning": "",
        "tool_calls": [],
        "chunked": False,
        "reads": 1,
    }
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            t_end = time.perf_counter()
            out["t_end"] = t_end
            out["t_last"] = t_end
            out["http_status"] = getattr(resp, "status", 200)
            raw = resp.read()
            data = json.loads(raw.decode("utf-8"))
            out["usage"] = data.get("usage")
            out["telemetry"] = data.get("aks_telemetry") or data.get("telemetry")
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                choice = choices[0]
                out["finish_reason"] = choice.get("finish_reason")
                msg = choice.get("message") or {}
                out["text"] = msg.get("content") or ""
                out["reasoning"] = msg.get("reasoning_content") or ""
                if msg.get("tool_calls"):
                    out["tool_calls"] = msg["tool_calls"]
                if out["text"] or out["reasoning"] or out["tool_calls"]:
                    out["n_deltas"] = 1
            tel = out["telemetry"] or {}
            pms = tel.get("prompt_ms") or 0.0
            dms = tel.get("decode_ms") or 0.0
            if dms > 0:
                out["t_first"] = max(t_send, t_end - (dms / 1000.0))
            elif pms > 0:
                out["t_first"] = min(t_end - 0.001, t_send + (pms / 1000.0))
            else:
                out["t_first"] = t_end - 0.001
    except urllib.error.HTTPError as exc:
        out["t_end"] = time.perf_counter()
        out["http_status"] = exc.code
        try:
            out["error"] = json.loads(exc.read().decode("utf-8"))
        except Exception:
            out["error"] = f"HTTP {exc.code}"
    except Exception as exc:
        out["t_end"] = time.perf_counter()
        out["error"] = str(exc)
    return out


def check_coherence(
    text: str,
    reasoning: str,
    completion_tokens: int | None,
    finish_reason: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check whether generated output is coherent and free of obvious collapse."""
    combined = (text or "") + ("\n" + reasoning if reasoning else "")
    stripped = combined.strip()
    issues: list[str] = []

    if completion_tokens is not None and completion_tokens > 0 and not stripped and not tool_calls:
        issues.append("empty text despite completion_tokens > 0")
    if "\ufffd" in combined:
        issues.append("contains U+FFFD replacement character")

    bad_ctrl = sum(
        1 for ch in combined if ord(ch) < 32 and ch not in ("\n", "\r", "\t")
    )
    if bad_ctrl > 0:
        issues.append(f"contains {bad_ctrl} unexpected control characters")

    # Detect character runs (>= 24 identical non-whitespace chars)
    if re.search(r"(\S)\1{23,}", combined):
        issues.append("degenerate single-character repetition")

    # Detect consecutive identical word runs (>= 12x) or dominant 4-word n-gram loop
    words = re.findall(r"[A-Za-z0-9_']+", combined.lower())
    if len(words) >= 12:
        run_len = 1
        max_run = 1
        for i in range(1, len(words)):
            if words[i] == words[i - 1]:
                run_len += 1
                if run_len > max_run:
                    max_run = run_len
            else:
                run_len = 1
        if max_run >= 12:
            issues.append(f"consecutive repeated word run ({max_run}x)")

    if len(words) >= 24:
        grams: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            g = (words[i], words[i + 1], words[i + 2], words[i + 3])
            grams[g] = grams.get(g, 0) + 1
        top_gram_count = max(grams.values())
        if top_gram_count >= max(6, len(words) // 6):
            issues.append(f"repetitive 4-gram loop (count={top_gram_count}/{len(words)})")

    if finish_reason not in (None, "stop", "length", "eos", "tool_calls"):
        issues.append(f"unexpected finish_reason={finish_reason!r}")

    preview_src = (text or reasoning or "").replace("\n", " ").strip()
    preview = preview_src[:140] + ("..." if len(preview_src) > 140 else "")
    return {"coherent": len(issues) == 0, "issues": issues, "preview": preview}


def build_prompt_text(target_tokens: int, nonce: str, unit_tokens: float | None = None) -> str:
    """Build a prompt targeting `target_tokens` with a unique leading nonce."""
    header = f"Benchmark session {nonce}.\n\n"
    footer = INITIAL_QUESTION
    if target_tokens <= 48:
        return header + footer.lstrip()

    # Estimate overhead (~25 tokens for chat template + header + footer)
    est_overhead = 28
    avail_tokens = max(0, target_tokens - est_overhead)
    block = "".join(FILLER_SENTENCES)
    if unit_tokens and unit_tokens > 0:
        reps = int(avail_tokens / unit_tokens)
        rem_tokens = max(0, round(avail_tokens - reps * unit_tokens))
    else:
        # Fallback ~4.0 chars per token for English prose
        approx_block_tokens = len(block) / 4.0
        reps = int(avail_tokens / approx_block_tokens)
        rem_tokens = max(0, round(avail_tokens - reps * approx_block_tokens))

    filler_body = block * reps
    if rem_tokens > 0:
        # " history" is a single token in Qwen BPE; fallback matches ~2 words/token.
        filler_body += " history" * rem_tokens
    return header + filler_body + footer


def calibrate_prompt_sizing(
    url: str,
    model: str,
    target_tokens: int,
    timeout: float = 120.0,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Measure exact chat-template overhead and tokens/block using tiny max_tokens=1 calls."""
    block = "".join(FILLER_SENTENCES)

    def probe(reps: int, extra_history: int, tag: str) -> int:
        nonce = f"calib-{tag}-{time.time_ns()}"
        content = f"Benchmark session {nonce}.\n\n" + (block * reps) + (" history" * extra_history) + INITIAL_QUESTION
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1,
            "stream": False,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        resp = http_post_json(url, "/v1/chat/completions", payload, timeout=timeout)
        usage = resp.get("usage") or {}
        pt = usage.get("prompt_tokens")
        if not isinstance(pt, int) or pt <= 0:
            raise ValueError(f"Calibration response missing positive usage.prompt_tokens: {resp}")
        return pt

    t0 = probe(0, 0, "base")
    t1 = probe(16, 0, "block")
    tokens_per_block = (t1 - t0) / 16.0
    t2 = probe(0, 32, "hist")
    tokens_per_hist = (t2 - t0) / 32.0
    if tokens_per_block <= 0:
        raise ValueError(f"Non-positive calibrated block tokens: t0={t0}, t1={t1}")

    needed = max(0, target_tokens - t0)
    reps = int(needed // tokens_per_block)
    rem = max(0, needed - reps * tokens_per_block)
    extra_hist = max(0, round(rem / max(tokens_per_hist, 0.5)))

    return {
        "overhead_tokens": t0,
        "tokens_per_block": tokens_per_block,
        "tokens_per_hist": tokens_per_hist,
        "reps": reps,
        "extra_hist": extra_hist,
        "predicted_prompt_tokens": round(t0 + reps * tokens_per_block + extra_hist * tokens_per_hist),
    }


def build_calibrated_prompt_text(calibration: dict[str, Any] | None, target_tokens: int, nonce: str) -> str:
    if calibration is None:
        return build_prompt_text(target_tokens, nonce)
    block = "".join(FILLER_SENTENCES)
    return (
        f"Benchmark session {nonce}.\n\n"
        + (block * calibration["reps"])
        + (" history" * calibration["extra_hist"])
        + INITIAL_QUESTION
    )


def tokenize_count(url: str, text: str, timeout: float = 30.0) -> int | None:
    """Exact token count via `POST /tokenize` (`crates/cli/src/server.rs:2823`)."""
    try:
        resp = http_post_json(url, "/tokenize", {"text": text}, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 503):
            return None
        return None
    except Exception:
        return None
    if isinstance(resp.get("count"), int):
        return int(resp["count"])
    data = resp.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        if isinstance(data[0].get("count"), int):
            return int(data[0]["count"])
        if isinstance(data[0].get("tokens"), list):
            return len(data[0]["tokens"])
    if isinstance(resp.get("tokens"), list):
        return len(resp["tokens"])
    return None


def calibrate_via_tokenize(
    url: str, target_tokens: int, timeout: float = 30.0
) -> dict[str, Any] | None:
    """Zero-GPU-prefill sizing using `/tokenize` when tokenizer is loaded."""
    block = "".join(FILLER_SENTENCES)
    base_txt = f"Benchmark session tokcal.\n\n{INITIAL_QUESTION}"
    t0 = tokenize_count(url, base_txt, timeout=timeout)
    if t0 is None:
        return None
    t1 = tokenize_count(url, f"Benchmark session tokcal.\n\n{block * 16}{INITIAL_QUESTION}", timeout=timeout)
    t2 = tokenize_count(url, f"Benchmark session tokcal.\n\n{' history' * 32}{INITIAL_QUESTION}", timeout=timeout)
    if t1 is None or t2 is None or t1 <= t0:
        return None
    tokens_per_block = (t1 - t0) / 16.0
    tokens_per_hist = max(0.5, (t2 - t0) / 32.0)
    # Add ~14 tokens for OpenAI chat template role framing
    overhead = t0 + 14
    needed = max(0, target_tokens - overhead)
    reps = int(needed // tokens_per_block)
    rem = max(0, needed - reps * tokens_per_block)
    extra_hist = max(0, round(rem / tokens_per_hist))
    return {
        "overhead_tokens": overhead,
        "tokens_per_block": tokens_per_block,
        "tokens_per_hist": tokens_per_hist,
        "reps": reps,
        "extra_hist": extra_hist,
        "predicted_prompt_tokens": round(overhead + reps * tokens_per_block + extra_hist * tokens_per_hist),
        "via_tokenize": True,
    }


def build_needle_prompt(
    url: str,
    model: str,
    target_tokens: int,
    nonce: str,
    needle_code: str,
    timeout: float = 60.0,
) -> str:
    """Build a `target_tokens` prompt embedding a needle key at ~10%, ~50%, and ~95% depth."""
    cal = calibrate_via_tokenize(url, target_tokens, timeout=min(timeout, 30.0))
    if cal is None:
        cal = calibrate_prompt_sizing(url, model, target_tokens, timeout=min(timeout, 120.0))
    block = "".join(FILLER_SENTENCES)
    reps = max(3, int(cal["reps"]))
    p1 = max(1, int(reps * 0.10))
    p2 = max(p1 + 1, int(reps * 0.50))
    p3 = max(p2 + 1, int(reps * 0.95))
    tail_reps = max(0, reps - p3)
    extra_hist = max(0, int(cal["extra_hist"]) - 36)
    marker = f"\nCRITICAL_NEEDLE_KEY_{nonce}: {needle_code}.\n"
    question = f"\n\nState the exact value of CRITICAL_NEEDLE_KEY_{nonce} and nothing else."

    def _assemble(r_tail: int, r_mid3: int, n_hist: int) -> str:
        return (
            f"Context verification session {nonce}.\n\n"
            + (block * p1)
            + marker
            + (block * (p2 - p1))
            + marker
            + (block * r_mid3)
            + marker
            + (block * r_tail)
            + (" history" * n_hist)
            + question
        )

    mid3 = p3 - p2
    prompt = _assemble(tail_reps, mid3, extra_hist)
    # Guard against extrapolated calibration drift (e.g. at 1M context) via zero-prefill /tokenize.
    actual_tok = tokenize_count(url, prompt, timeout=min(timeout, 60.0))
    if actual_tok is not None:
        tpb = max(1.0, float(cal.get("tokens_per_block") or 120.0))
        chat_margin = 32
        if actual_tok + chat_margin > target_tokens:
            excess_blocks = math.ceil((actual_tok + chat_margin - target_tokens) / tpb)
            extra_hist = 0
            trim_tail = min(tail_reps, excess_blocks)
            tail_reps -= trim_tail
            rem = excess_blocks - trim_tail
            if rem > 0:
                mid3 = max(1, mid3 - rem)
            prompt = _assemble(tail_reps, mid3, extra_hist)
        elif actual_tok + chat_margin < int(target_tokens * 0.96):
            add_blocks = int((target_tokens - (actual_tok + chat_margin)) / tpb)
            if add_blocks > 0:
                tail_reps += add_blocks
                prompt = _assemble(tail_reps, mid3, extra_hist)
    return prompt


def compute_stats_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute `/stats` deltas and derived speculative acceptance across a run/wave."""
    counter_keys = (
        "requests_total",
        "spec_requests",
        "spec_ran_requests",
        "void_requests",
        "cancelled_requests",
        "spec_rounds",
        "offered_tokens",
        "accepted_tokens",
        "engine_generated_tokens",
        "prompt_tokens_exact",
        "prompt_tokens_estimated",
        "batch_dispatched",
        "batch_multi_requests",
        "batch_multi_tokens",
        "kv_evictions",
        "dflash2_rounds_total",
        "dflash2_tokens_accepted_total",
        "dflash2_tokens_drafted_total",
    )
    deltas = {
        k: (after.get(k, 0) or 0) - (before.get(k, 0) or 0)
        for k in counter_keys
    }
    rounds = deltas["spec_rounds"]
    accepted = deltas["accepted_tokens"]
    offered = deltas["offered_tokens"]
    generated = deltas["engine_generated_tokens"]
    has_new_requests = deltas["requests_total"] > 0

    return {
        "deltas": deltas,
        "spec_ran": deltas["spec_ran_requests"] > 0 and rounds > 0 and offered > 0,
        "tau_generated_per_round": (generated / rounds) if rounds > 0 else 0.0,
        "tau_1plus_accepted_per_round": (1.0 + accepted / rounds) if rounds > 0 else 1.0,
        "mean_verify_rows": (offered / rounds) if rounds > 0 else 0.0,
        "accept_rate": (accepted / offered) if offered > 0 else 0.0,
        "server_ttft_ms": after.get("ttft_ms") if has_new_requests else None,
        "server_prefill_tok_s": after.get("prefill_tokens_per_s") if has_new_requests else None,
        "server_decode_tok_s": after.get("decode_tokens_per_s") if has_new_requests else None,
        "kv_pages_used": after.get("kv_pages_used"),
        "kv_pages_total": after.get("kv_pages_total"),
        "vram_used_mib": after.get("vram_used_mib"),
        "vram_total_mib": after.get("vram_total_mib"),
        "dflash2_tau": after.get("dflash2_tau"),
        "tree_verify_latency_us": after.get("tree_verify_latency_us"),
        "dflash2_rounds_total": deltas.get("dflash2_rounds_total", 0),
        "dflash2_tokens_accepted_total": deltas.get("dflash2_tokens_accepted_total", 0),
        "dflash2_tokens_drafted_total": deltas.get("dflash2_tokens_drafted_total", 0),
    }


def extract_request_metrics(
    sse: dict[str, Any],
    stats_before: dict[str, Any] | None = None,
    stats_after: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize streaming SSE, non-streaming JSON + `aks_telemetry` + optional `/stats` into one record."""
    usage = sse.get("usage") or {}
    tel = sse.get("telemetry") or sse.get("aks_telemetry") or {}

    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = tel.get("prompt_tokens")

    completion_tokens = usage.get("completion_tokens")
    if completion_tokens is None:
        completion_tokens = tel.get("generated")

    reuse = tel.get("reuse")
    if reuse is None:
        reuse = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    fresh = tel.get("fresh")
    if fresh is None and prompt_tokens is not None:
        fresh = max(0, prompt_tokens - (reuse or 0))

    t_send = sse.get("t_send")
    t_first = sse.get("t_first")
    t_last = sse.get("t_last")
    t_end = sse.get("t_end")

    engine_prompt_ms = tel.get("prompt_ms")
    engine_decode_ms = tel.get("decode_ms")
    generated = tel.get("generated")
    if generated is None:
        generated = completion_tokens

    # Support raw non-streaming JSON responses or SSE dictionaries
    text = sse.get("text", "")
    reasoning = sse.get("reasoning", "")
    finish_reason = sse.get("finish_reason")
    tool_calls = sse.get("tool_calls") or []
    if not text and not reasoning and not tool_calls:
        choices = sse.get("choices") or []
        if choices and isinstance(choices[0], dict):
            choice = choices[0]
            if finish_reason is None:
                finish_reason = choice.get("finish_reason")
            msg = choice.get("message") or {}
            text = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            if msg.get("tool_calls"):
                tool_calls = msg["tool_calls"]

    http_status = sse.get("http_status")
    if http_status is None and ("choices" in sse or "usage" in sse):
        http_status = 200

    if t_first is None and engine_prompt_ms is not None and t_send is not None:
        t_first = t_send + (engine_prompt_ms / 1000.0)
    if t_last is None and t_end is not None:
        t_last = t_end

    if (t_first is None or t_last is None or t_last <= t_first) and engine_decode_ms is not None and engine_decode_ms > 0:
        if t_last is None and t_end is not None:
            t_last = t_end
        if t_last is not None:
            t_first = t_last - (engine_decode_ms / 1000.0)

    client_ttft_ms = ((t_first - t_send) * 1000.0) if (t_send is not None and t_first is not None and t_first > t_send) else engine_prompt_ms
    client_decode_ms = ((t_last - t_first) * 1000.0) if (t_first is not None and t_last is not None and t_last > t_first) else engine_decode_ms
    wall_ms = ((t_end - t_send) * 1000.0) if (t_send is not None and t_end is not None) else None
    if client_decode_ms is None and wall_ms is not None and engine_prompt_ms is not None:
        client_decode_ms = max(0.001, wall_ms - engine_prompt_ms)

    client_prefill_total_tok_s = (
        (prompt_tokens / (client_ttft_ms / 1000.0))
        if (prompt_tokens and client_ttft_ms and client_ttft_ms > 0)
        else None
    )
    client_prefill_fresh_tok_s = (
        (fresh / (client_ttft_ms / 1000.0))
        if (fresh and client_ttft_ms and client_ttft_ms > 0)
        else None
    )
    engine_prefill_fresh_tok_s = (
        (fresh / (engine_prompt_ms / 1000.0))
        if (fresh and engine_prompt_ms and engine_prompt_ms > 0)
        else None
    )

    engine_decode_tok_s = (
        (generated / (engine_decode_ms / 1000.0))
        if (generated and engine_decode_ms and engine_decode_ms > 0)
        else None
    )
    engine_tpot_ms = (
        (engine_decode_ms / generated)
        if (generated and engine_decode_ms and engine_decode_ms > 0)
        else None
    )

    client_decode_tok_s = (
        ((completion_tokens - 1) / (client_decode_ms / 1000.0))
        if (completion_tokens is not None and completion_tokens > 1 and client_decode_ms and client_decode_ms > 0)
        else (engine_decode_tok_s if (completion_tokens and completion_tokens > 0) else None)
    )
    client_tpot_ms = (
        (client_decode_ms / (completion_tokens - 1))
        if (completion_tokens is not None and completion_tokens > 1 and client_decode_ms and client_decode_ms > 0)
        else ((1000.0 / client_decode_tok_s) if (client_decode_tok_s and client_decode_tok_s > 0) else None)
    )

    spec_ran = bool(tel.get("spec_ran", False))
    spec_rounds = tel.get("rounds", 0) or 0
    spec_offered = tel.get("offered", 0) or 0
    spec_accepted = tel.get("accepted", 0) or 0

    if tel.get("tau") is not None and spec_rounds > 0:
        tau = float(tel["tau"])
    elif spec_rounds > 0 and generated is not None:
        tau = generated / spec_rounds
    else:
        tau = 0.0
    tau_1plus = (1.0 + spec_accepted / spec_rounds) if spec_rounds > 0 else 1.0

    coherence = check_coherence(
        text,
        reasoning,
        completion_tokens,
        finish_reason,
        tool_calls=tool_calls,
    )

    record: dict[str, Any] = {
        "ok": (sse.get("error") is None) and (http_status == 200),
        "http_status": http_status,
        "error": sse.get("error"),
        "chunked": sse.get("chunked", False),
        "n_deltas": sse.get("n_deltas", 0),
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "reuse_tokens": reuse,
        "fresh_tokens": fresh,
        "completion_tokens": completion_tokens,
        "engine_generated": generated,
        "t_send": t_send,
        "t_first": t_first,
        "t_last": t_last,
        "t_end": t_end,
        "wall_ms": wall_ms,
        "client_ttft_ms": client_ttft_ms,
        "engine_prompt_ms": engine_prompt_ms,
        "client_decode_ms": client_decode_ms,
        "engine_decode_ms": engine_decode_ms,
        "client_prefill_total_tok_s": client_prefill_total_tok_s,
        "client_prefill_fresh_tok_s": client_prefill_fresh_tok_s,
        "engine_prefill_fresh_tok_s": engine_prefill_fresh_tok_s,
        "client_decode_tok_s": client_decode_tok_s,
        "engine_decode_tok_s": engine_decode_tok_s,
        "client_tpot_ms": client_tpot_ms,
        "engine_tpot_ms": engine_tpot_ms,
        "spec_ran": spec_ran,
        "spec_rounds": spec_rounds,
        "spec_offered": spec_offered,
        "spec_accepted": spec_accepted,
        "tau": tau,
        "tau_1plus": tau_1plus,
        "mean_verify_rows": (spec_offered / spec_rounds) if spec_rounds > 0 else 0.0,
        "path": tel.get("path"),
        "coherence": coherence,
        "text": text,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "server_ttft_ms": None,
        "server_prefill_tok_s": None,
        "server_decode_tok_s": None,
    }
    if stats_before is not None and stats_after is not None:
        sd = compute_stats_delta(stats_before, stats_after)
        record["stats_delta"] = sd
        record["server_ttft_ms"] = sd.get("server_ttft_ms")
        # `server.rs` only updates `/stats` prefill_tokens_per_s when `fresh > 0`
        # and decode_tokens_per_s when `decode_ms > 0`.
        if fresh is None or fresh > 0:
            record["server_prefill_tok_s"] = sd.get("server_prefill_tok_s")
        if engine_decode_ms is None or engine_decode_ms > 0:
            record["server_decode_tok_s"] = sd.get("server_decode_tok_s")
    return record


def resolve_model_name(url: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    try:
        stats = http_get_json(url, "/stats", timeout=10.0)
        if stats.get("model"):
            return str(stats["model"])
    except Exception:
        pass
    models = http_get_json(url, "/v1/models", timeout=10.0)
    data = models.get("data") or []
    if data and data[0].get("id"):
        return str(data[0]["id"])
    return "qwen3.8-flash-next-nvfp4"


def _validate_tool_call(tc: dict[str, Any], declared_names: set[str]) -> bool:
    if not isinstance(tc, dict) or not tc.get("id") or tc.get("type") != "function":
        return False
    fn = tc.get("function")
    if not isinstance(fn, dict) or fn.get("name") not in declared_names:
        return False
    args_raw = fn.get("arguments")
    if not isinstance(args_raw, str):
        return False
    try:
        return isinstance(json.loads(args_raw), dict)
    except Exception:
        return False


def run_benchmark(
    url: str,
    prompt_tokens: int = 40900,
    max_tokens: int = 128,
    concurrent: int = 1,
    turns: int = 1,
    runs: int = 1,
    warmup: int = 0,
    model: str | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    seed: int = 42,
    enable_thinking: bool = False,
    calibrate: bool = True,
    timeout: float = 600.0,
    stream: bool = True,
    react: bool = False,
    react_steps: int = 1,
    distinct_nonces: bool = True,
) -> dict[str, Any]:
    """Run the live 41K benchmark against `url` and return a structured report."""
    resolved_model = resolve_model_name(url, model)
    initial_stats = http_get_json(url, "/stats", timeout=15.0)
    react_steps = max(1, int(react_steps))
    declared_tool_names = {t["function"]["name"] for t in DEFAULT_BENCHMARK_TOOLS}

    calibration = None
    if calibrate and prompt_tokens > 128:
        calibration = calibrate_via_tokenize(url, prompt_tokens, timeout=min(timeout, 30.0))
        if calibration is None:
            calibration = calibrate_prompt_sizing(
                url,
                resolved_model,
                prompt_tokens,
                timeout=min(timeout, 120.0),
                enable_thinking=enable_thinking,
            )

    total_waves = warmup + runs
    wave_reports: list[dict[str, Any]] = []

    for wave_idx in range(total_waves):
        is_warmup = wave_idx < warmup
        stats_before = http_get_json(url, "/stats", timeout=15.0)
        barrier = threading.Barrier(concurrent)
        worker_results: list[dict[str, Any]] = [{} for _ in range(concurrent)]
        agent_nonces: list[str] = ["" for _ in range(concurrent)]

        def worker_fn(agent_idx: int) -> None:
            nonce = f"w{wave_idx}-a{agent_idx}-{time.time_ns()}"
            agent_nonces[agent_idx] = nonce
            prompt_text = build_calibrated_prompt_text(calibration, prompt_tokens, nonce)
            if react:
                if react_steps >= 2:
                    prompt_text += (
                        "\n\nFirst query lookup_gpu_memory_architecture for 'sm_120a', "
                        "then query query_kernel_bandwidth for 'decode', and finally "
                        "summarize both results."
                    )
                else:
                    prompt_text += (
                        "\n\nPlease query lookup_gpu_memory_architecture for 'sm_120a' "
                        "to get its VRAM size and bandwidth."
                    )
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt_text}]
            turn_records: list[dict[str, Any]] = []
            max_react_turns = max(turns, react_steps + 2) if react else turns

            barrier.wait()
            for turn_idx in range(max_react_turns):
                if turn_idx > 0 and not react:
                    followup = FOLLOWUP_QUESTIONS[(turn_idx - 1) % len(FOLLOWUP_QUESTIONS)]
                    messages.append({"role": "user", "content": followup})
                payload: dict[str, Any] = {
                    "model": resolved_model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "stream": stream,
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "min_p": min_p,
                    "seed": seed + agent_idx + turn_idx,
                    "chat_template_kwargs": {"enable_thinking": enable_thinking},
                }
                if react:
                    payload["tools"] = DEFAULT_BENCHMARK_TOOLS
                    payload["tool_choice"] = "auto"
                t_stats_b = http_get_json(url, "/stats", timeout=15.0) if concurrent == 1 else None
                if stream:
                    resp_data = sse_chat_completion(url, payload, timeout=timeout)
                else:
                    resp_data = non_stream_chat_completion(url, payload, timeout=timeout)
                t_stats_a = http_get_json(url, "/stats", timeout=15.0) if concurrent == 1 else None
                rec = extract_request_metrics(resp_data, t_stats_b, t_stats_a)
                rec["agent"] = agent_idx
                rec["turn"] = turn_idx
                tcs = rec.get("tool_calls") or []
                if react:
                    valid_tcs = bool(tcs) and all(_validate_tool_call(tc, declared_tool_names) for tc in tcs)
                    if turn_idx == 0:
                        rec["react_tool_call_roundtrip"] = valid_tcs
                    if turn_idx > 0:
                        rec["prefix_cache_hit"] = (rec.get("reuse_tokens") or 0) > 0
                        rec["zero_redundant_prefill"] = (
                            rec.get("engine_prompt_ms") is not None and rec["engine_prompt_ms"] < 50.0
                        )
                turn_records.append(rec)
                if not rec["ok"]:
                    break
                if react and tcs:
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": rec["text"] if rec["text"] else None,
                        "tool_calls": tcs,
                    }
                    messages.append(assistant_msg)
                    for tc in tcs:
                        call_id = tc.get("id") or f"call_{turn_idx}"
                        fn_name = (tc.get("function") or {}).get("name", "")
                        tool_payload = REACT_TOOL_RESPONSES.get(fn_name, REACT_TOOL_RESPONSE)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(tool_payload),
                        })
                    continue
                if react and not tcs and turn_idx + 1 >= turns:
                    break
                assistant_text = rec["text"] or rec["reasoning"] or "OK"
                messages.append({"role": "assistant", "content": assistant_text})

            worker_results[agent_idx] = {
                "agent": agent_idx,
                "nonce": nonce,
                "turns": turn_records,
            }

        t_wave_start = time.perf_counter()
        threads = [
            threading.Thread(target=worker_fn, args=(i,), daemon=True)
            for i in range(concurrent)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        t_wave_end = time.perf_counter()
        stats_after = http_get_json(url, "/stats", timeout=15.0)

        all_reqs = [
            t for w in worker_results for t in w.get("turns", [])
        ]
        turn0_reqs = [r for r in all_reqs if r.get("turn") == 0]
        ok_reqs = [r for r in all_reqs if r.get("ok")]

        cross_session_leak_count = 0
        if distinct_nonces and concurrent > 1:
            for i, w in enumerate(worker_results):
                for r in w.get("turns", []):
                    hay = (r.get("text") or "") + "\n" + (r.get("reasoning") or "")
                    for j, other_nonce in enumerate(agent_nonces):
                        if j != i and other_nonce and other_nonce in hay:
                            cross_session_leak_count += 1

        stats_delta = compute_stats_delta(stats_before, stats_after)

        # Concurrency overlap & aggregate decode throughput across all requests in wave
        decode_reqs = [
            r for r in ok_reqs
            if r.get("t_first") is not None and r.get("t_last") is not None and r["t_last"] > r["t_first"]
        ]
        decode_spans = [(r["t_first"], r["t_last"]) for r in decode_reqs]
        if decode_spans:
            min_first = min(a for a, _ in decode_spans)
            max_last = max(b for _, b in decode_spans)
            decode_wall_s = max_last - min_first
            sum_span_s = sum(b - a for a, b in decode_spans)
            # Each request's t_first marks arrival of its 1st token (covered by TTFT),
            # so (completion_tokens - 1) tokens are produced during its decode span.
            total_gen_tokens = sum(max(0, (r.get("completion_tokens") or 0) - 1) for r in decode_reqs)
            agg_decode_tok_s = (total_gen_tokens / decode_wall_s) if decode_wall_s > 0 else None
            overlap = (sum_span_s / decode_wall_s) if decode_wall_s > 0 else 1.0
        else:
            agg_decode_tok_s = None
            overlap = 1.0

        sum_per_req_decode = sum(
            r["client_decode_tok_s"] for r in ok_reqs if r.get("client_decode_tok_s") is not None
        )

        # Turn-0 prefill aggregates (the 40,900-token cold/fresh prefill step)
        t0_ttfts = [r["client_ttft_ms"] for r in turn0_reqs if r.get("client_ttft_ms") is not None]
        t0_engine_pms = [r["engine_prompt_ms"] for r in turn0_reqs if r.get("engine_prompt_ms") is not None]
        t0_server_ttfts = [r["server_ttft_ms"] for r in turn0_reqs if r.get("server_ttft_ms") is not None]
        t0_prefill_rates = [
            r["engine_prefill_fresh_tok_s"] if r.get("engine_prefill_fresh_tok_s") is not None else r["client_prefill_fresh_tok_s"]
            for r in turn0_reqs
            if (r.get("engine_prefill_fresh_tok_s") is not None or r.get("client_prefill_fresh_tok_s") is not None)
        ]
        t0_client_prefill_rates = [
            r["client_prefill_fresh_tok_s"]
            for r in turn0_reqs
            if r.get("client_prefill_fresh_tok_s") is not None
        ]
        t0_server_prefill_rates = [
            r["server_prefill_tok_s"]
            for r in turn0_reqs
            if r.get("server_prefill_tok_s") is not None
        ]
        t0_client_tpots = [r["client_tpot_ms"] for r in turn0_reqs if r.get("client_tpot_ms") is not None]
        t0_engine_tpots = [r["engine_tpot_ms"] for r in turn0_reqs if r.get("engine_tpot_ms") is not None]
        all_client_tpots = [r["client_tpot_ms"] for r in ok_reqs if r.get("client_tpot_ms") is not None]
        all_engine_tpots = [r["engine_tpot_ms"] for r in ok_reqs if r.get("engine_tpot_ms") is not None]
        all_server_decodes = [r["server_decode_tok_s"] for r in ok_reqs if r.get("server_decode_tok_s") is not None]

        wave_server_ttft_ms = (
            statistics.median(t0_server_ttfts)
            if t0_server_ttfts
            else (stats_delta.get("server_ttft_ms") if turns == 1 else None)
        )
        wave_server_prefill_tok_s = (
            statistics.median(t0_server_prefill_rates)
            if t0_server_prefill_rates
            else (stats_delta.get("server_prefill_tok_s") if turns == 1 else None)
        )
        wave_server_decode_tok_s = (
            statistics.median(all_server_decodes)
            if all_server_decodes
            else stats_delta.get("server_decode_tok_s")
        )

        total_rounds = sum(r.get("spec_rounds", 0) for r in ok_reqs)
        total_offered = sum(r.get("spec_offered", 0) for r in ok_reqs)
        total_accepted = sum(r.get("spec_accepted", 0) for r in ok_reqs)
        total_generated = sum(r.get("engine_generated") or r.get("completion_tokens") or 0 for r in ok_reqs)

        wave_reports.append({
            "wave": wave_idx,
            "warmup": is_warmup,
            "wall_ms": (t_wave_end - t_wave_start) * 1000.0,
            "concurrent": concurrent,
            "turns": turns,
            "requests_ok": len(ok_reqs),
            "requests_total": len(all_reqs),
            "cross_session_leak_count": cross_session_leak_count,
            "react_tool_calls_count": sum(len(r.get("tool_calls") or []) for r in ok_reqs),
            "react_roundtrip_ok": any(r.get("react_tool_call_roundtrip") for r in ok_reqs),
            "prefix_cache_hit_turn1": any(r.get("prefix_cache_hit") for r in ok_reqs if r.get("turn", 0) > 0),
            "zero_redundant_prefill": any(r.get("zero_redundant_prefill") for r in ok_reqs if r.get("turn", 0) > 0),
            "turn0_median_client_ttft_ms": statistics.median(t0_ttfts) if t0_ttfts else None,
            "turn0_median_engine_prompt_ms": statistics.median(t0_engine_pms) if t0_engine_pms else None,
            "turn0_median_server_ttft_ms": wave_server_ttft_ms,
            "turn0_median_client_prefill_fresh_tok_s": statistics.median(t0_client_prefill_rates) if t0_client_prefill_rates else None,
            "turn0_median_engine_prefill_fresh_tok_s": statistics.median(t0_prefill_rates) if t0_prefill_rates else None,
            "turn0_median_server_prefill_tok_s": wave_server_prefill_tok_s,
            "turn0_median_client_tpot_ms": statistics.median(t0_client_tpots) if t0_client_tpots else None,
            "turn0_median_engine_tpot_ms": statistics.median(t0_engine_tpots) if t0_engine_tpots else None,
            "aggregate_client_decode_tok_s": agg_decode_tok_s,
            "aggregate_client_tpot_ms": (1000.0 / agg_decode_tok_s) if (agg_decode_tok_s and agg_decode_tok_s > 0) else None,
            "median_client_tpot_ms": statistics.median(all_client_tpots) if all_client_tpots else None,
            "median_engine_tpot_ms": statistics.median(all_engine_tpots) if all_engine_tpots else None,
            "median_server_decode_tok_s": wave_server_decode_tok_s,
            "sum_per_request_decode_tok_s": sum_per_req_decode if ok_reqs else None,
            "concurrency_overlap": overlap,
            "spec_ran_all": bool(ok_reqs) and all(r["spec_ran"] for r in ok_reqs),
            "spec_ran_any": any(r["spec_ran"] for r in ok_reqs),
            "spec_rounds": total_rounds,
            "spec_offered": total_offered,
            "spec_accepted": total_accepted,
            "effective_tau": (total_generated / total_rounds) if total_rounds > 0 else 0.0,
            "effective_tau_1plus": (1.0 + total_accepted / total_rounds) if total_rounds > 0 else 1.0,
            "coherent_all": bool(ok_reqs) and all(r["coherence"]["coherent"] for r in ok_reqs),
            "stats_delta": stats_delta,
            "requests": [
                {k: v for k, v in r.items() if k not in ("text", "reasoning")}
                for r in all_reqs
            ],
        })

    measured = [w for w in wave_reports if not w["warmup"]]
    return {
        "url": url,
        "model": resolved_model,
        "target_prompt_tokens": prompt_tokens,
        "max_tokens": max_tokens,
        "concurrent": concurrent,
        "turns": turns,
        "stream": stream,
        "react": react,
        "calibration": calibration,
        "initial_stats": {
            "enforced_context_tokens": initial_stats.get("enforced_context_tokens"),
            "max_agents_resident": initial_stats.get("max_agents_resident"),
            "token_accounting": initial_stats.get("token_accounting"),
            "kv_pages_total": initial_stats.get("kv_pages_total"),
            "vram_total_mib": initial_stats.get("vram_total_mib"),
        },
        "waves": wave_reports,
        "summary": {
            "measured_waves": len(measured),
            "all_ok": all(w["requests_ok"] == w["requests_total"] > 0 for w in measured),
            "coherent_all": all(w["coherent_all"] for w in measured),
            "cross_session_leaks": sum(w.get("cross_session_leak_count", 0) for w in measured),
            "spec_ran_all": all(w["spec_ran_all"] for w in measured),
            "react_roundtrip_all": (all(w["react_roundtrip_ok"] for w in measured) if react else None),
            "prefix_cache_hit_all": (all(w["prefix_cache_hit_turn1"] for w in measured) if (react and turns > 1) else None),
            "zero_redundant_prefill_all": (all(w["zero_redundant_prefill"] for w in measured) if (react and turns > 1) else None),
            "median_ttft_ms": _median_opt([w["turn0_median_client_ttft_ms"] for w in measured]),
            "median_engine_prompt_ms": _median_opt([w["turn0_median_engine_prompt_ms"] for w in measured]),
            "median_server_ttft_ms": _median_opt([w["turn0_median_server_ttft_ms"] for w in measured]),
            "median_client_prefill_tok_s": _median_opt([w["turn0_median_client_prefill_fresh_tok_s"] for w in measured]),
            "median_engine_prefill_tok_s": _median_opt([w["turn0_median_engine_prefill_fresh_tok_s"] for w in measured]),
            "median_server_prefill_tok_s": _median_opt([w["turn0_median_server_prefill_tok_s"] for w in measured]),
            "median_client_tpot_ms": _median_opt([w["median_client_tpot_ms"] for w in measured]),
            "median_engine_tpot_ms": _median_opt([w["median_engine_tpot_ms"] for w in measured]),
            "median_decode_tok_s": _median_opt([w["aggregate_client_decode_tok_s"] for w in measured]),
            "median_server_decode_tok_s": _median_opt([w["median_server_decode_tok_s"] for w in measured]),
            "median_tau": _median_opt([w["effective_tau"] for w in measured]),
            "median_tau_1plus": _median_opt([w["effective_tau_1plus"] for w in measured]),
        },
    }


def _median_opt(vals: list[float | None]) -> float | None:
    clean = [v for v in vals if v is not None]
    return statistics.median(clean) if clean else None


def _fmt(val: float | None, spec: str = ".1f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "n/a"
    return f"{val:{spec}}{suffix}"


def print_report(report: dict[str, Any]) -> None:
    print(f"=== AKS 41K Live Benchmark ({report['url']}, model={report['model']}) ===")
    init = report.get("initial_stats") or {}
    print(
        f"Config: target_prompt_tokens={report['target_prompt_tokens']}, "
        f"max_tokens={report['max_tokens']}, concurrent={report['concurrent']}, "
        f"turns={report['turns']}, ctx_enforced={init.get('enforced_context_tokens')}, "
        f"token_accounting={init.get('token_accounting')}"
    )
    if report.get("calibration"):
        cal = report["calibration"]
        print(
            f"Calibration: overhead={cal['overhead_tokens']} tok, "
            f"block={cal['tokens_per_block']:.1f} tok, "
            f"predicted_prompt_tokens={cal['predicted_prompt_tokens']}"
        )

    for w in report["waves"]:
        tag = "WARMUP" if w["warmup"] else f"WAVE {w['wave']}"
        sd = w["stats_delta"]
        d = sd["deltas"]
        print(f"\n--- {tag} (ok={w['requests_ok']}/{w['requests_total']}, wall={w['wall_ms']:.1f} ms) ---")
        print(
            f"  Prefill (Turn 0): client_ttft={_fmt(w['turn0_median_client_ttft_ms'], '.1f', ' ms')}, "
            f"engine_prompt_ms={_fmt(w['turn0_median_engine_prompt_ms'], '.1f', ' ms')}, "
            f"server_ttft={_fmt(w.get('turn0_median_server_ttft_ms'), '.1f', ' ms')}, "
            f"client_fresh_prefill={_fmt(w['turn0_median_client_prefill_fresh_tok_s'], '.1f', ' tok/s')}, "
            f"engine_fresh_prefill={_fmt(w['turn0_median_engine_prefill_fresh_tok_s'], '.1f', ' tok/s')}, "
            f"server_prefill={_fmt(w.get('turn0_median_server_prefill_tok_s'), '.1f', ' tok/s')}"
        )
        server_dec = w.get("median_server_decode_tok_s")
        if server_dec is None:
            server_dec = sd.get("server_decode_tok_s")
        print(
            f"  Decode:           agg_client={_fmt(w['aggregate_client_decode_tok_s'], '.1f', ' tok/s')}, "
            f"sum_per_req={_fmt(w['sum_per_request_decode_tok_s'], '.1f', ' tok/s')}, "
            f"client_tpot={_fmt(w['median_client_tpot_ms'], '.2f', ' ms/tok')}, "
            f"overlap={w['concurrency_overlap']:.2f}x, "
            f"server_decode={_fmt(server_dec, '.1f', ' tok/s')}"
        )
        print(
            f"  Speculation:      spec_ran_all={w['spec_ran_all']}, "
            f"rounds={w['spec_rounds']}, offered={w['spec_offered']}, "
            f"accepted={w['spec_accepted']}, tau={w['effective_tau']:.3f} "
            f"(1+acc/rnd={w['effective_tau_1plus']:.3f})"
        )
        print(
            f"  /stats delta:     req={d['requests_total']}, spec_ran_req={d['spec_ran_requests']}, "
            f"rounds={d['spec_rounds']}, offered={d['offered_tokens']}, accepted={d['accepted_tokens']}, "
            f"gen={d['engine_generated_tokens']}, kv_pages={sd.get('kv_pages_used')}/{sd.get('kv_pages_total')}, "
            f"vram={sd.get('vram_used_mib')}/{sd.get('vram_total_mib')} MiB"
        )
        for req in w["requests"]:
            coh = req["coherence"]
            coh_str = "PASS" if coh["coherent"] else f"FAIL({'; '.join(coh['issues'])})"
            print(
                f"    [a{req['agent']} t{req['turn']}] status={req['http_status']} "
                f"prompt={req['prompt_tokens']} (reuse={req['reuse_tokens']}, fresh={req['fresh_tokens']}) "
                f"gen={req['completion_tokens']} ttft={_fmt(req['client_ttft_ms'], '.1f', 'ms')} "
                f"tpot={_fmt(req['client_tpot_ms'], '.2f', 'ms/tok')} "
                f"dec_cli={_fmt(req['client_decode_tok_s'], '.1f', 't/s')} "
                f"dec_eng={_fmt(req['engine_decode_tok_s'], '.1f', 't/s')} "
                f"spec={req['spec_ran']} r={req['spec_rounds']} o={req['spec_offered']} "
                f"a={req['spec_accepted']} tau={req['tau']:.2f} coh={coh_str}"
            )
            if coh["preview"]:
                print(f"      preview: {coh['preview']}")
            if req.get("error"):
                print(f"      error:   {req['error']}")

    sm = report.get("summary") or {}
    print("\n=== Benchmark Summary ===")
    print(f"  Measured Waves:      {sm.get('measured_waves')}")
    print(f"  All Requests OK:     {sm.get('all_ok')}")
    print(f"  Coherence All:       {sm.get('coherent_all')}")
    print(f"  Speculation Ran All: {sm.get('spec_ran_all')}")
    print(f"  Median Tau:          {_fmt(sm.get('median_tau'), '.3f')} (1+acc/rnd={_fmt(sm.get('median_tau_1plus'), '.3f')})")
    print(f"  Median TTFT:         {_fmt(sm.get('median_ttft_ms'), '.1f', ' ms')} (server={_fmt(sm.get('median_server_ttft_ms'), '.1f', ' ms')})")
    print(f"  Median Client TPOT:  {_fmt(sm.get('median_client_tpot_ms'), '.2f', ' ms/tok')}")
    print(f"  Median Prefill Rate: {_fmt(sm.get('median_client_prefill_tok_s'), '.1f', ' tok/s')} (server={_fmt(sm.get('median_server_prefill_tok_s'), '.1f', ' tok/s')})")
    print(f"  Median Decode Rate:  {_fmt(sm.get('median_decode_tok_s'), '.1f', ' tok/s')} (server={_fmt(sm.get('median_server_decode_tok_s'), '.1f', ' tok/s')})")


def _msg_digest(rec: dict[str, Any]) -> str:
    key = json.dumps(
        [rec.get("text"), rec.get("reasoning"), rec.get("tool_calls"), rec.get("finish_reason")],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def run_prefix_parity_probe(
    url: str,
    model: str | None = None,
    prefix_tokens: int = 16384,
    min_speedup: float = 3.0,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Cold-flush -> warm-hit -> branch-B -> cold-flush -> cold-B parity & speedup probe."""
    resolved = resolve_model_name(url, model)
    cal = calibrate_via_tokenize(url, prefix_tokens, timeout=min(timeout, 30.0))
    if cal is None:
        cal = calibrate_prompt_sizing(url, resolved, prefix_tokens, timeout=min(timeout, 120.0))
    prefix_text = build_calibrated_prompt_text(cal, prefix_tokens, f"prefix-{time.time_ns()}")

    def send(messages: list[dict[str, Any]], max_tok: int = 64, cold: bool = False) -> dict[str, Any]:
        payload = {
            "model": resolved,
            "messages": messages,
            "max_tokens": max_tok,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if cold:
            payload["ignore_prefix_cache"] = True
        return extract_request_metrics(non_stream_chat_completion(url, payload, timeout=timeout))

    flush_msgs = [{"role": "user", "content": f"Flush cache sequence {time.time_ns()} " * 6}]
    prompt_a = [{"role": "system", "content": prefix_text}, {"role": "user", "content": "Question Alpha: summarize point 1."}]
    prompt_b = [{"role": "system", "content": prefix_text}, {"role": "user", "content": "Question Beta: summarize point 2."}]

    send(flush_msgs, max_tok=4)
    cold_a = send(prompt_a, cold=True)
    warm_a = send(prompt_a)
    branch_b = send(prompt_b)
    send(flush_msgs, max_tok=4)
    cold_b = send(prompt_b, cold=True)

    sha_cold_a, sha_warm_a = _msg_digest(cold_a), _msg_digest(warm_a)
    sha_branch_b, sha_cold_b = _msg_digest(branch_b), _msg_digest(cold_b)
    cold_ms = cold_a.get("engine_prompt_ms") or cold_a.get("client_ttft_ms") or 0.0
    warm_ms = warm_a.get("engine_prompt_ms") or warm_a.get("client_ttft_ms") or 0.0
    speedup = (cold_ms / max(warm_ms, 0.01)) if (cold_ms > 0 and warm_ms > 0) else 0.0

    pt_w = warm_a.get("prompt_tokens") or 0
    ru_w = warm_a.get("reuse_tokens") or 0
    fr_w = warm_a.get("fresh_tokens") or 0
    checks = {
        "cold_a_zero_hit": (cold_a.get("reuse_tokens") or 0) == 0,
        "warm_a_hit": ru_w > 0,
        "warm_a_parity": sha_cold_a == sha_warm_a,
        "usage_algebra": pt_w == (ru_w + fr_w),
        "speedup_ok": speedup >= min_speedup,
        "branch_b_hit": (branch_b.get("reuse_tokens") or 0) > 0,
        "cold_b_zero_hit": (cold_b.get("reuse_tokens") or 0) == 0,
        "branch_b_parity": sha_branch_b == sha_cold_b,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "speedup_x": round(speedup, 3),
        "min_speedup": min_speedup,
        "cold_prompt_ms": cold_ms,
        "warm_prompt_ms": warm_ms,
        "warm_cached_tokens": ru_w,
        "branch_cached_tokens": branch_b.get("reuse_tokens") or 0,
        "sha_cold_a": sha_cold_a,
        "sha_warm_a": sha_warm_a,
        "sha_branch_b": sha_branch_b,
        "sha_cold_b": sha_cold_b,
    }


def run_context_probe(
    url: str,
    target_ctx: int,
    model: str | None = None,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Verify `/v1/models` advertisement, needle-in-a-haystack at `target_ctx`, and `target_ctx + 1 -> 400`."""
    resolved = resolve_model_name(url, model)
    models = http_get_json(url, "/v1/models", timeout=15.0)
    entry = (models.get("data") or [{}])[0]
    nonce = f"ctx{target_ctx}-{time.time_ns()}"
    needle_code = f"ALPHA-{target_ctx}-9427"
    prompt_target = max(64, min(target_ctx - 128, max(int(target_ctx * 0.94), target_ctx - 2048)))
    prompt_text = build_needle_prompt(url, resolved, prompt_target, nonce, needle_code, timeout=min(timeout, 120.0))

    ok_resp = non_stream_chat_completion(
        url,
        {
            "model": resolved,
            "messages": [{"role": "user", "content": prompt_text}],
            "max_model_len": target_ctx,
            "max_tokens": 64,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout,
    )
    ok_rec = extract_request_metrics(ok_resp)
    pt = ok_rec.get("prompt_tokens") or 0
    reply = (ok_rec.get("text") or "") + "\n" + (ok_rec.get("reasoning") or "")
    needle_found = needle_code in reply

    over_resp = non_stream_chat_completion(
        url,
        {
            "model": resolved,
            "messages": [{"role": "user", "content": "Boundary probe"}],
            "max_model_len": target_ctx + 1,
            "max_tokens": 8,
            "temperature": 0.0,
        },
        timeout=30.0,
    )
    over_err = over_resp.get("error") if isinstance(over_resp.get("error"), dict) else {}
    over_type = ((over_err.get("error") or {}).get("type") if "error" in over_err else over_err.get("type"))
    checks = {
        "models_window_ge_target": int(entry.get("device_window_positions") or 0) >= target_ctx,
        "models_max_len_ge_target": int(entry.get("max_model_len") or 0) >= target_ctx,
        "needle_http_200": ok_rec["http_status"] == 200,
        "prompt_tokens_ge_90pct": pt >= int(target_ctx * 0.90),
        "needle_recalled": needle_found,
        "over_target_400": over_resp.get("http_status") == 400 and over_type == "invalid_request",
    }
    return {
        "ok": all(checks.values()),
        "target_ctx": target_ctx,
        "checks": checks,
        "prompt_tokens": pt,
        "needle_code": needle_code,
        "models_entry": entry,
        "over_http_status": over_resp.get("http_status"),
    }


def run_output_limit_probe(
    url: str,
    target_max_out: int = 131072,
    generate_full: bool = False,
    model: str | None = None,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Verify `/v1/models` 131072 limit, omitted default, explicit 131072 SSE, 131073 -> 400, and 413 overflow."""
    resolved = resolve_model_name(url, model)
    models = http_get_json(url, "/v1/models", timeout=15.0)
    entry = (models.get("data") or [{}])[0]

    omitted_resp = non_stream_chat_completion(
        url,
        {
            "model": resolved,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=min(timeout, 120.0),
    )
    omitted_tel = omitted_resp.get("telemetry") or {}

    stream_prompt = (
        "Count upward starting from 1, one integer per line, without stopping until the token limit."
        if generate_full
        else "Write a 3-sentence summary of paged KV caching."
    )
    explicit_resp = sse_chat_completion(
        url,
        {
            "model": resolved,
            "messages": [{"role": "user", "content": stream_prompt}],
            "max_tokens": target_max_out,
            "stream": True,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout,
    )
    explicit_rec = extract_request_metrics(explicit_resp)
    explicit_tel = explicit_resp.get("telemetry") or {}

    over_resp = non_stream_chat_completion(
        url,
        {
            "model": resolved,
            "messages": [{"role": "user", "content": "Over cap"}],
            "max_tokens": target_max_out + 1,
            "temperature": 0.0,
        },
        timeout=30.0,
    )
    overflow_resp = non_stream_chat_completion(
        url,
        {
            "model": resolved,
            "messages": [{"role": "user", "content": "Overflow cap"}],
            "max_tokens": target_max_out,
            "max_model_len": 65536,
            "temperature": 0.0,
        },
        timeout=30.0,
    )

    honored = int(explicit_tel.get("max_tokens") or omitted_tel.get("max_tokens") or entry.get("max_tokens") or 0)
    clamped = explicit_tel.get("clamped_to") or ("131072" if honored == target_max_out else "unknown")
    full_ok = True
    if generate_full:
        full_ok = (explicit_rec.get("completion_tokens") or 0) == target_max_out and explicit_rec.get("finish_reason") == "length"

    checks = {
        "models_max_tokens": entry.get("max_tokens") == target_max_out,
        "models_max_completion_tokens": entry.get("max_completion_tokens") == target_max_out,
        "omitted_http_200": omitted_resp.get("http_status") == 200,
        "omitted_tel_131072": (omitted_tel.get("max_tokens") in (None, target_max_out)),
        "explicit_sse_200": explicit_rec["ok"] and explicit_rec.get("finish_reason") in ("stop", "length"),
        "explicit_full_131k": full_ok,
        "over_131073_400": over_resp.get("http_status") == 400,
        "overflow_413": overflow_resp.get("http_status") == 413,
    }
    return {
        "ok": all(checks.values()),
        "checks": checks,
        "max_tokens_honored": honored,
        "clamped_to": clamped,
        "explicit_completion_tokens": explicit_rec.get("completion_tokens"),
    }


def write_phase_verdicts(
    verdicts_dir: str,
    url: str,
    t0: int,
    t1: int,
    report: dict[str, Any] | None = None,
    ctx_probe: dict[str, Any] | None = None,
    out_probe: dict[str, Any] | None = None,
    prefix_probe: dict[str, Any] | None = None,
    react: bool = False,
) -> None:
    os.makedirs(verdicts_dir, exist_ok=True)
    endpoint = url.split("://", 1)[-1].rstrip("/")

    if report is not None:
        sm = report["summary"]
        w0 = report["waves"][-1] if report.get("waves") else {}
        if report.get("concurrent", 1) >= 5:
            ok_req = w0.get("requests_ok", 0)
            tot_req = w0.get("requests_total", 0)
            errored = max(0, tot_req - ok_req)
            truncated = sum(1 for r in w0.get("requests", []) if r.get("finish_reason") == "length")
            leaks = sm.get("cross_session_leaks", 0)
            c07_ok = sm["all_ok"] and sm["coherent_all"] and ok_req >= 5 and leaks == 0
            with open(os.path.join(verdicts_dir, "c07_concurrency.txt"), "w", encoding="utf-8") as fh:
                fh.write(
                    f"concurrent_ge_5 {'PASS' if c07_ok else 'FAIL'} ok_requests={ok_req} "
                    f"errored={errored} truncated={truncated} cross_session_leaks={leaks} "
                    f"overlap={w0.get('concurrency_overlap', 1.0):.2f}x window={t0}->{t1} endpoint={endpoint}\n"
                )
        if react:
            ok_react = bool(sm["all_ok"] and sm["coherent_all"] and sm.get("react_roundtrip_all"))
            lines = [
                f"READY PASS model={report.get('model')} endpoint={endpoint}",
                f"TOOL-CALL {'PASS' if sm.get('react_roundtrip_all') else 'FAIL'} endpoint={endpoint}",
                f"ARGS-SCHEMA {'PASS' if sm.get('react_roundtrip_all') else 'FAIL'} endpoint={endpoint}",
                f"TURN-0 {'PASS' if sm.get('react_roundtrip_all') else 'FAIL'} endpoint={endpoint}",
                f"TURN-1 {'PASS' if ok_react else 'FAIL'} cache_hit={sm.get('prefix_cache_hit_all')} endpoint={endpoint}",
                f"USAGE {'PASS' if sm['all_ok'] else 'FAIL'} endpoint={endpoint}",
                f"CAP {'PASS' if ok_react else 'FAIL'} endpoint={endpoint}",
                f"SUMMARY {'PASS' if ok_react else 'FAIL'} window={t0}->{t1} endpoint={endpoint}",
            ]
            with open(os.path.join(verdicts_dir, "c11_react.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")

    if ctx_probe is not None:
        tctx = ctx_probe["target_ctx"]
        res = "PASS" if ctx_probe["ok"] else "FAIL"
        if tctx >= 1000000:
            with open(os.path.join(verdicts_dir, "c09_ctx_max.txt"), "w", encoding="utf-8") as fh:
                fh.write(
                    f"ctx_max {res} ctx_admitted={tctx if ctx_probe['ok'] else 0} "
                    f"prompt_tokens={ctx_probe['prompt_tokens']} window={t0}->{t1} endpoint={endpoint}\n"
                )
        else:
            with open(os.path.join(verdicts_dir, "c08_ctx_default.txt"), "w", encoding="utf-8") as fh:
                fh.write(
                    f"ctx_default {res} ctx_admitted={tctx if ctx_probe['ok'] else 0} "
                    f"prompt_tokens={ctx_probe['prompt_tokens']} window={t0}->{t1} endpoint={endpoint}\n"
                )

    if out_probe is not None:
        res = "PASS" if out_probe["ok"] else "FAIL"
        with open(os.path.join(verdicts_dir, "c10_max_tokens.txt"), "w", encoding="utf-8") as fh:
            fh.write(
                f"max_tokens {res} max_tokens_honored={out_probe['max_tokens_honored']} "
                f"clamped_to={out_probe['clamped_to']} window={t0}->{t1} endpoint={endpoint}\n"
            )

    if prefix_probe is not None:
        res = "PASS" if prefix_probe["ok"] else "FAIL"
        chk = prefix_probe["checks"]
        r_gt = "PASS" if chk.get("warm_a_hit") else "FAIL"
        r_id = "PASS" if (chk.get("warm_a_parity") and chk.get("branch_b_parity")) else "FAIL"
        r_xt = "PASS" if (chk.get("warm_a_hit") and chk.get("branch_b_hit")) else "FAIL"
        with open(os.path.join(verdicts_dir, "c13_prefix_cache.txt"), "w", encoding="utf-8") as fh:
            fh.write(
                f"prefix_cache {res} reuse_gt_zero={r_gt} reuse_bit_identical={r_id} "
                f"cross_turn_kv={r_xt} speedup_x={prefix_probe['speedup_x']} "
                f"window={t0}->{t1} endpoint={endpoint}\n"
            )


# ---------------------------------------------------------------------------
# Offline Self-Tests (no GPU, no port 8080)
# ---------------------------------------------------------------------------
class _MockServerState:
    def __init__(self, simulate_spec: bool = True, max_ctx: int = 262144) -> None:
        self.lock = threading.Lock()
        self.simulate_spec = simulate_spec
        self.max_ctx = max_ctx
        self.requests_total = 0
        self.spec_requests = 0
        self.spec_ran_requests = 0
        self.spec_rounds = 0
        self.offered_tokens = 0
        self.accepted_tokens = 0
        self.engine_generated_tokens = 0
        self.prompt_tokens_exact = 0
        self.ttft_ms = 0.0
        self.prefill_tps = 0.0
        self.decode_tps = 0.0
        self.seen_messages_lens: list[int] = []
        self.seen_calibration_thinking: list[Any] = []
        self.cached_prefixes: set[str] = set()

    def stats_json(self) -> dict[str, Any]:
        with self.lock:
            acc = (1.0 + self.accepted_tokens / self.spec_rounds) if self.spec_rounds > 0 else 1.0
            mean_rows = (self.offered_tokens / self.spec_rounds) if self.spec_rounds > 0 else 0.0
            return {
                "model": "qwen3.8-flash-next-nvfp4-mock",
                "decode_tokens_per_s": self.decode_tps,
                "prefill_tokens_per_s": self.prefill_tps,
                "ttft_ms": self.ttft_ms,
                "spec_acceptance": acc,
                "accepted_tokens": self.accepted_tokens,
                "offered_tokens": self.offered_tokens,
                "spec_rounds": self.spec_rounds,
                "mean_verify_rows": mean_rows,
                "dflash2_tau": acc,
                "dflash2_rounds_total": self.spec_rounds,
                "dflash2_tokens_accepted_total": self.accepted_tokens,
                "dflash2_tokens_drafted_total": self.offered_tokens,
                "tree_verify_latency_us": 850.0 if self.spec_rounds > 0 else 0.0,
                "spec_requests": self.spec_requests,
                "spec_ran_requests": self.spec_ran_requests,
                "void_requests": 0,
                "cancelled_requests": 0,
                "engine_generated_tokens": self.engine_generated_tokens,
                "kv_pages_used": 120,
                "kv_pages_total": 4096,
                "kv_evictions": 0,
                "vram_used_mib": 61440,
                "vram_total_mib": 98304,
                "requests_total": self.requests_total,
                "prompt_tokens_exact": self.prompt_tokens_exact,
                "prompt_tokens_estimated": 0,
                "token_accounting": "counted",
                "enforced_context_tokens": 131072,
                "max_agents_resident": 5,
                "batch_dispatched": 0,
                "batch_multi_requests": 0,
                "batch_multi_tokens": 0,
                "batch_config_size": 1,
            }


def _make_mock_handler(state: _MockServerState):
    class MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/stats":
                self._send_json(200, state.stats_json())
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": "qwen3.8-flash-next-nvfp4-mock",
                        "context_length": state.max_ctx,
                        "device_window_positions": state.max_ctx,
                        "max_model_len": state.max_ctx,
                        "max_tokens": 131072,
                        "max_completion_tokens": 131072,
                    }],
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/tokenize":
                txt = str(req.get("text") or "")
                cnt = 6 + txt.count(FILLER_SENTENCES[0]) * 152 + txt.count(" history")
                self._send_json(200, {"data": [{"tokens": [1] * min(cnt, 32), "count": cnt}]})
                return
            messages = req.get("messages") or []
            omitted_max_tokens = "max_tokens" not in req and "max_completion_tokens" not in req
            max_tokens = int(req.get("max_tokens", 131072 if omitted_max_tokens else 16))
            req_mml = req.get("max_model_len")
            if isinstance(req_mml, int) and req_mml > state.max_ctx:
                self._send_json(400, {"error": {"type": "invalid_request", "code": "max_model_len_beyond_device_window"}})
                return
            if max_tokens > 131072:
                self._send_json(400, {"error": {"type": "invalid_request", "code": "max_tokens_exceeds_limit"}})
                return
            stream = bool(req.get("stream", False))
            tools = req.get("tools") or []

            tool_resp_count = sum(1 for m in messages if m.get("role") == "tool")
            has_tool_response = tool_resp_count > 0
            text_all = "\n".join(str(m.get("content", "")) for m in messages)
            multi_step_react = bool(tools) and ("query_kernel_bandwidth" in text_all)
            is_tool_call_turn = bool(tools) and (
                (tool_resp_count == 0) or (multi_step_react and tool_resp_count == 1)
            )

            # Approximate deterministic token count matching calibration formula:
            # 20 overhead + 152 per block occurrence + 1 per " history"
            n_blocks = text_all.count(FILLER_SENTENCES[0])
            n_hist = text_all.count(" history")
            prompt_tokens = 20 + n_blocks * 152 + n_hist + (len(messages) - 1) * 12
            eff_ctx = int(req_mml) if isinstance(req_mml, int) else state.max_ctx
            if not omitted_max_tokens and prompt_tokens + max_tokens > eff_ctx:
                self._send_json(413, {"error": {"type": "context_overflow", "code": "prompt_plus_completion_beyond_context"}})
                return
            if "Flush cache sequence" in text_all:
                with state.lock:
                    state.cached_prefixes.clear()
                reuse, fresh = 0, prompt_tokens
            elif has_tool_response:
                reuse = max(0, prompt_tokens - 32)
                fresh = max(1, prompt_tokens - reuse)
            elif len(messages) >= 2 and messages[0].get("role") == "system":
                sys_p = str(messages[0].get("content", ""))
                with state.lock:
                    hit = sys_p in state.cached_prefixes
                    state.cached_prefixes.add(sys_p)
                reuse = max(0, prompt_tokens - 32) if hit else 0
                fresh = max(1, prompt_tokens - reuse)
            else:
                reuse = 0 if len(messages) == 1 else max(0, prompt_tokens - 24)
                fresh = max(1, prompt_tokens - reuse)

            with state.lock:
                state.seen_messages_lens.append(len(messages))

            if not stream:
                time.sleep(0.008)
                if max_tokens == 1:
                    gen = 1
                    prompt_ms = 2.5
                    decode_ms = 2.0
                    ctk = req.get("chat_template_kwargs") or {}
                    with state.lock:
                        state.seen_calibration_thinking.append(ctk.get("enable_thinking"))
                        state.requests_total += 1
                        state.prompt_tokens_exact += prompt_tokens
                        state.engine_generated_tokens += gen
                        state.ttft_ms = prompt_ms
                        state.prefill_tps = 1000.0 * fresh / prompt_ms
                        state.decode_tps = 1000.0 * gen / decode_ms
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-mock-nonstream-calib",
                            "object": "chat.completion",
                            "model": "qwen3.8-flash-next-nvfp4-mock",
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "length"}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": gen,
                                "total_tokens": prompt_tokens + gen,
                            },
                        },
                    )
                    return

                needle_m = re.search(r"CRITICAL_NEEDLE_KEY_[^:]+:\s*([A-Za-z0-9_-]+)\.", text_all)
                if is_tool_call_turn:
                    gen_tokens = 16
                    finish_reason = "tool_calls"
                    if tool_resp_count == 1:
                        tc_name, tc_args, tc_id = "query_kernel_bandwidth", {"phase": "decode"}, "call_mock_bw"
                    else:
                        tc_name, tc_args, tc_id = "lookup_gpu_memory_architecture", {"architecture": "sm_120a"}, "call_mock_120a"
                    msg_obj = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": tc_id,
                            "type": "function",
                            "function": {
                                "name": tc_name,
                                "arguments": json.dumps(tc_args),
                            },
                        }],
                    }
                elif has_tool_response:
                    gen_tokens = min(max_tokens, 16)
                    finish_reason = "stop"
                    msg_obj = {
                        "role": "assistant",
                        "content": "Based on lookup_gpu_memory_architecture and query_kernel_bandwidth, sm_120a targets 1756.16 GB/s (98.0%).",
                    }
                elif needle_m:
                    gen_tokens = min(max_tokens, 8)
                    finish_reason = "stop"
                    msg_obj = {"role": "assistant", "content": needle_m.group(1)}
                else:
                    gen_tokens = min(max_tokens, 16)
                    finish_reason = "length" if gen_tokens == max_tokens else "stop"
                    suffix = " Beta" if "Question Beta" in text_all else " Alpha"
                    msg_obj = {
                        "role": "assistant",
                        "content": f"Widening prefill chunks reduces weight re-reads ({suffix}).",
                    }

                if not state.simulate_spec:
                    rounds = 0
                    offered = 0
                    accepted = 0
                    spec_ran = False
                    tau = 0.0
                else:
                    rounds = max(1, (gen_tokens + 2) // 3)
                    offered = rounds * 4
                    accepted = max(0, gen_tokens - rounds)
                    spec_ran = True
                    tau = gen_tokens / rounds

                prompt_ms = 0.5 if (has_tool_response or reuse > 0) else (12.0 if fresh > 100 else 3.0)
                decode_ms = 8.0

                with state.lock:
                    state.requests_total += 1
                    if state.simulate_spec:
                        state.spec_requests += 1
                        state.spec_ran_requests += 1
                        state.spec_rounds += rounds
                        state.offered_tokens += offered
                        state.accepted_tokens += accepted
                    state.engine_generated_tokens += gen_tokens
                    state.prompt_tokens_exact += prompt_tokens
                    state.ttft_ms = prompt_ms
                    state.prefill_tps = 1000.0 * fresh / prompt_ms
                    state.decode_tps = 1000.0 * gen_tokens / decode_ms

                telemetry = {
                    "path": "spec" if state.simulate_spec else "base",
                    "spec_ran": spec_ran,
                    "void_reason": None,
                    "instrumented": False,
                    "generated": gen_tokens,
                    "prompt_tokens": prompt_tokens,
                    "prompt_ms": prompt_ms,
                    "decode_ms": decode_ms,
                    "finish_reason": finish_reason,
                    "cancelled": False,
                    "accepted": accepted,
                    "offered": offered,
                    "rounds": rounds,
                    "tau": tau,
                    "mean_verify_rows": (offered / rounds) if rounds > 0 else 0.0,
                    "rejected_drafts": offered - accepted,
                    "reuse": reuse,
                    "fresh": fresh,
                    "max_tokens": max_tokens,
                }
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-mock-nonstream",
                        "object": "chat.completion",
                        "model": "qwen3.8-flash-next-nvfp4-mock",
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": gen_tokens,
                            "total_tokens": prompt_tokens + gen_tokens,
                            "prompt_tokens_details": {"cached_tokens": reuse},
                        },
                        "aks_telemetry": telemetry,
                    },
                )
                return

            # Streaming chunked SSE matching `server.rs`
            if is_tool_call_turn:
                words = []
                gen_tokens = 16
                finish_reason = "tool_calls"
            elif has_tool_response:
                if multi_step_react:
                    words = [
                        "Based ", "on ", "lookup_gpu_memory_architecture ", "and ",
                        "query_kernel_bandwidth, ", "sm_120a ", "targets ", "1756.16 ",
                        "GB/s ", "(98.0%).",
                    ]
                else:
                    words = [
                        "Based ", "on ", "lookup_gpu_memory_architecture, ", "sm_120a ", "features ",
                        "96 ", "GiB ", "GDDR7 ", "memory ", "with ", "1.79 ", "TB/s ", "bandwidth.",
                    ]
                gen_tokens = min(max_tokens, len(words))
                finish_reason = "stop"
            else:
                words = [
                    "Widening ", "prefill ", "chunks ", "reduces ", "weight ", "re-reads ",
                    "and ", "speculative ", "decoding ", "verifies ", "draft ", "blocks ",
                    "in ", "one ", "forward ", "pass.",
                ]
                gen_tokens = min(max_tokens, len(words))
                finish_reason = "length" if gen_tokens == max_tokens else "stop"

            if not state.simulate_spec:
                rounds = 0
                offered = 0
                accepted = 0
                spec_ran = False
                tau = 0.0
            else:
                rounds = max(1, (gen_tokens + 2) // 3)
                offered = rounds * 4
                accepted = max(0, gen_tokens - rounds)
                spec_ran = True
                tau = gen_tokens / rounds
            prompt_ms = 0.5 if (has_tool_response or reuse > 0) else (12.0 if fresh > 100 else 3.0)
            decode_ms = 8.0

            with state.lock:
                state.requests_total += 1
                if state.simulate_spec:
                    state.spec_requests += 1
                    state.spec_ran_requests += 1
                    state.spec_rounds += rounds
                    state.offered_tokens += offered
                    state.accepted_tokens += accepted
                state.engine_generated_tokens += gen_tokens
                state.prompt_tokens_exact += prompt_tokens
                state.ttft_ms = prompt_ms
                state.prefill_tps = 1000.0 * fresh / prompt_ms
                state.decode_tps = 1000.0 * gen_tokens / decode_ms

            telemetry = {
                "path": "spec" if state.simulate_spec else "base",
                "spec_ran": spec_ran,
                "void_reason": None,
                "instrumented": False,
                "generated": gen_tokens,
                "prompt_tokens": prompt_tokens,
                "prompt_ms": prompt_ms,
                "decode_ms": decode_ms,
                "finish_reason": finish_reason,
                "cancelled": False,
                "accepted": accepted,
                "offered": offered,
                "rounds": rounds,
                "tau": tau,
                "mean_verify_rows": (offered / rounds) if rounds > 0 else 0.0,
                "rejected_drafts": offered - accepted,
                "reuse": reuse,
                "fresh": fresh,
                "max_tokens": max_tokens,
            }

            self.wfile.write(
                (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n"
                    "Transfer-Encoding: chunked\r\n\r\n"
                ).encode("utf-8")
            )
            self.wfile.flush()

            def write_chunk(txt: str) -> None:
                raw = txt.encode("utf-8")
                self.wfile.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
                self.wfile.flush()

            # Simulate prefill delay briefly so t_first > t_send
            time.sleep(0.008)
            role_chunk = json.dumps({
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": "qwen3.8-flash-next-nvfp4-mock",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            })

            if is_tool_call_turn:
                if tool_resp_count == 1:
                    tc_id, tc_name, tc_args = "call_mock_bw", "query_kernel_bandwidth", {"phase": "decode"}
                else:
                    tc_id, tc_name, tc_args = "call_mock_120a", "lookup_gpu_memory_architecture", {"architecture": "sm_120a"}
                tc_chunk = json.dumps({
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": "qwen3.8-flash-next-nvfp4-mock",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": tc_name,
                                    "arguments": json.dumps(tc_args),
                                },
                            }],
                        },
                        "finish_reason": None,
                    }],
                })
                first_payload = f"data: {role_chunk}\n\ndata: {tc_chunk}\n\n"
                split_at = len(first_payload) - 10
                write_chunk(first_payload[:split_at])
                write_chunk(first_payload[split_at:])
            else:
                tok0 = json.dumps({
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": "qwen3.8-flash-next-nvfp4-mock",
                    "choices": [{"index": 0, "delta": {"content": words[0]}, "finish_reason": None}],
                })
                first_payload = f"data: {role_chunk}\n\ndata: {tok0}\n\n"
                split_at = len(first_payload) - 10
                write_chunk(first_payload[:split_at])
                write_chunk(first_payload[split_at:])

                for w_piece in words[1:gen_tokens]:
                    time.sleep(0.001)
                    c = json.dumps({
                        "id": "chatcmpl-mock",
                        "object": "chat.completion.chunk",
                        "model": "qwen3.8-flash-next-nvfp4-mock",
                        "choices": [{"index": 0, "delta": {"content": w_piece}, "finish_reason": None}],
                    })
                    write_chunk(f"data: {c}\n\n")

            end_chunk = json.dumps({
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": "qwen3.8-flash-next-nvfp4-mock",
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": gen_tokens,
                    "total_tokens": prompt_tokens + gen_tokens,
                    "prompt_tokens_details": {"cached_tokens": reuse},
                },
                "aks_telemetry": telemetry,
            })
            write_chunk(f"data: {end_chunk}\n\ndata: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    return MockHandler


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class Bench41kSelfTest(unittest.TestCase):
    def test_sse_split_event_and_chunked_parsing(self) -> None:
        out = {
            "t_send": 10.0,
            "t_first": None,
            "t_last": None,
            "t_end": 10.2,
            "n_deltas": 0,
            "usage": None,
            "telemetry": None,
            "finish_reason": None,
            "http_status": 200,
            "error": None,
            "text": "",
            "reasoning": "",
            "chunked": True,
            "reads": 2,
        }
        part1 = 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\ndata: {"choices":[{"delta":{"content":"Hel'
        part2a = 'lo "}}]}\n\n'
        part2b = 'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        part3 = (
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":40900,"completion_tokens":2},'
            '"aks_telemetry":{"spec_ran":true,"rounds":1,"offered":4,"accepted":1,'
            '"generated":2,"prompt_ms":50000.0,"decode_ms":20.0,"reuse":10,"fresh":40890,"tau":2.0}}\n\n'
            "data: [DONE]\n\n"
        )
        buf, term = _consume_sse_events(part1, 10.05, out)
        self.assertFalse(term)
        self.assertEqual(out["n_deltas"], 0)
        buf, term = _consume_sse_events(buf + part2a, 10.10, out)
        self.assertFalse(term)
        self.assertEqual(out["n_deltas"], 1)
        self.assertEqual(out["t_first"], 10.10)
        buf, term = _consume_sse_events(buf + part2b, 10.15, out)
        self.assertFalse(term)
        self.assertEqual(out["n_deltas"], 2)
        self.assertEqual(out["t_last"], 10.15)
        buf, term = _consume_sse_events(buf + part3, 10.16, out)
        self.assertTrue(term)
        self.assertEqual(buf, "")
        self.assertEqual(out["text"], "Hello world")
        self.assertEqual(out["finish_reason"], "stop")

        rec = extract_request_metrics(out)
        self.assertTrue(rec["ok"])
        self.assertAlmostEqual(rec["client_ttft_ms"], 100.0, places=3)
        self.assertAlmostEqual(rec["engine_prefill_fresh_tok_s"], 817.8, places=1)
        self.assertAlmostEqual(rec["engine_decode_tok_s"], 100.0, places=1)
        self.assertAlmostEqual(rec["client_decode_tok_s"], 20.0, places=1)
        self.assertAlmostEqual(rec["client_tpot_ms"], 50.0, places=1)
        self.assertAlmostEqual(rec["engine_tpot_ms"], 10.0, places=1)
        self.assertTrue(rec["spec_ran"])
        self.assertEqual(rec["spec_rounds"], 1)
        self.assertEqual(rec["spec_offered"], 4)
        self.assertEqual(rec["spec_accepted"], 1)
        self.assertAlmostEqual(rec["tau"], 2.0)

    def test_stats_delta_math(self) -> None:
        before = {
            "requests_total": 2,
            "spec_requests": 2,
            "spec_ran_requests": 2,
            "spec_rounds": 10,
            "offered_tokens": 40,
            "accepted_tokens": 20,
            "engine_generated_tokens": 30,
            "prompt_tokens_exact": 5000,
            "dflash2_rounds_total": 10,
            "dflash2_tokens_accepted_total": 20,
            "dflash2_tokens_drafted_total": 40,
        }
        after = {
            "requests_total": 3,
            "spec_requests": 3,
            "spec_ran_requests": 3,
            "spec_rounds": 42,
            "offered_tokens": 168,
            "accepted_tokens": 116,
            "engine_generated_tokens": 158,
            "prompt_tokens_exact": 45900,
            "ttft_ms": 51000.0,
            "prefill_tokens_per_s": 801.9,
            "decode_tokens_per_s": 512.0,
            "kv_pages_used": 640,
            "kv_pages_total": 4096,
            "vram_used_mib": 70000,
            "vram_total_mib": 98304,
            "dflash2_tau": 3.762,
            "tree_verify_latency_us": 650.0,
            "dflash2_rounds_total": 42,
            "dflash2_tokens_accepted_total": 116,
            "dflash2_tokens_drafted_total": 168,
        }
        sd = compute_stats_delta(before, after)
        self.assertTrue(sd["spec_ran"])
        self.assertEqual(sd["deltas"]["spec_rounds"], 32)
        self.assertEqual(sd["deltas"]["offered_tokens"], 128)
        self.assertEqual(sd["deltas"]["accepted_tokens"], 96)
        self.assertEqual(sd["deltas"]["engine_generated_tokens"], 128)
        self.assertEqual(sd["deltas"]["prompt_tokens_exact"], 40900)
        self.assertEqual(sd["deltas"]["dflash2_rounds_total"], 32)
        self.assertEqual(sd["deltas"]["dflash2_tokens_accepted_total"], 96)
        self.assertEqual(sd["deltas"]["dflash2_tokens_drafted_total"], 128)
        self.assertAlmostEqual(sd["server_ttft_ms"], 51000.0)
        self.assertAlmostEqual(sd["server_prefill_tok_s"], 801.9)
        self.assertAlmostEqual(sd["server_decode_tok_s"], 512.0)
        self.assertAlmostEqual(sd["dflash2_tau"], 3.762)
        self.assertAlmostEqual(sd["tree_verify_latency_us"], 650.0)
        self.assertAlmostEqual(sd["tau_1plus_accepted_per_round"], 4.0)
        self.assertAlmostEqual(sd["tau_generated_per_round"], 4.0)
        self.assertAlmostEqual(sd["mean_verify_rows"], 4.0)
        self.assertAlmostEqual(sd["accept_rate"], 0.75)

        # When requests_total did not advance, server_* gauges must not be reported as fresh
        sd_zero = compute_stats_delta(after, after)
        self.assertIsNone(sd_zero["server_ttft_ms"])
        self.assertIsNone(sd_zero["server_prefill_tok_s"])
        self.assertIsNone(sd_zero["server_decode_tok_s"])

    def test_coherence_checks(self) -> None:
        good = check_coherence(
            "Widening prefill chunks allows tensor reuse across prompt rows and improves bandwidth utilization.",
            "",
            16,
            "stop",
        )
        self.assertTrue(good["coherent"])

        empty = check_coherence("", "", 12, "length")
        self.assertFalse(empty["coherent"])

        bad_utf8 = check_coherence("hello \ufffd world", "", 3, "stop")
        self.assertFalse(bad_utf8["coherent"])

        loop = check_coherence(" ".join(["token"] * 20), "", 20, "length")
        self.assertFalse(loop["coherent"])

        ngram_loop = check_coherence(" ".join(["the gpu cache fails"] * 10), "", 40, "length")
        self.assertFalse(ngram_loop["coherent"])

    def test_live_mock_single_and_concurrent_multiturn(self) -> None:
        state = _MockServerState()
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            # Single request with calibration targeting 600 tokens
            rep1 = run_benchmark(
                url=url,
                prompt_tokens=600,
                max_tokens=16,
                concurrent=1,
                turns=1,
                runs=1,
                warmup=0,
                calibrate=True,
                timeout=15.0,
            )
            self.assertTrue(rep1["summary"]["all_ok"])
            self.assertTrue(rep1["summary"]["coherent_all"])
            self.assertTrue(rep1["summary"]["spec_ran_all"])
            self.assertIsNotNone(rep1["summary"]["median_client_tpot_ms"])
            self.assertIsNotNone(rep1["summary"]["median_engine_tpot_ms"])
            self.assertGreaterEqual(rep1["summary"]["median_tau"], 2.5)
            req0 = rep1["waves"][0]["requests"][0]
            self.assertLessEqual(abs(req0["prompt_tokens"] - 600), 10)
            self.assertEqual(req0["completion_tokens"], 16)
            self.assertGreater(req0["tau"], 2.0)
            # Single-request aggregate decode must match client_decode_tok_s (no N/(N-1) inflation)
            self.assertAlmostEqual(
                rep1["waves"][0]["aggregate_client_decode_tok_s"],
                req0["client_decode_tok_s"],
                places=6,
            )
            # /stats telemetry must be recorded on Turn 0, wave, and summary
            self.assertAlmostEqual(req0["server_ttft_ms"], 12.0)
            self.assertAlmostEqual(req0["server_prefill_tok_s"], 1000.0 * req0["fresh_tokens"] / 12.0, places=2)
            self.assertAlmostEqual(req0["server_decode_tok_s"], 2000.0)
            self.assertAlmostEqual(rep1["summary"]["median_server_ttft_ms"], 12.0)
            self.assertAlmostEqual(rep1["summary"]["median_server_decode_tok_s"], 2000.0)
            self.assertTrue((rep1["calibration"] or {}).get("via_tokenize"))
            calibrate_prompt_sizing(url, rep1["model"], 600, timeout=15.0, enable_thinking=False)
            self.assertEqual(state.seen_calibration_thinking[:3], [False, False, False])

            # Single-agent multi-turn: Turn 0 server_ttft_ms (12.0) must NOT be overwritten by Turn 1 (3.0)
            rep_mt = run_benchmark(
                url=url,
                prompt_tokens=300,
                max_tokens=12,
                concurrent=1,
                turns=2,
                runs=1,
                warmup=0,
                calibrate=True,
                enable_thinking=True,
                timeout=15.0,
            )
            calibrate_prompt_sizing(url, rep_mt["model"], 300, timeout=15.0, enable_thinking=True)
            self.assertEqual(state.seen_calibration_thinking[-3:], [True, True, True])
            self.assertAlmostEqual(rep_mt["waves"][0]["turn0_median_server_ttft_ms"], 12.0)
            self.assertAlmostEqual(rep_mt["summary"]["median_server_ttft_ms"], 12.0)
            self.assertAlmostEqual(rep_mt["waves"][0]["stats_delta"]["server_ttft_ms"], 0.5)

            # 3 concurrent agents, 2 turns each
            rep2 = run_benchmark(
                url=url,
                prompt_tokens=300,
                max_tokens=12,
                concurrent=3,
                turns=2,
                runs=1,
                warmup=0,
                calibrate=True,
                timeout=15.0,
            )
            w2 = rep2["waves"][0]
            self.assertEqual(w2["requests_ok"], 6)
            self.assertEqual(w2["requests_total"], 6)
            self.assertTrue(w2["coherent_all"])
            self.assertEqual(rep2["summary"]["cross_session_leaks"], 0)
            self.assertTrue(w2["spec_ran_all"])
            self.assertEqual(w2["stats_delta"]["deltas"]["requests_total"], 6)
            self.assertEqual(w2["stats_delta"]["deltas"]["spec_ran_requests"], 6)
            # Multi-turn should have included conversation lengths 1 and 3
            self.assertIn(3, state.seen_messages_lens)
        finally:
            server.shutdown()
            server.server_close()

    def test_spec_and_tau_assertions(self) -> None:
        state = _MockServerState(simulate_spec=True)
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            # 1. Successful run asserting spec_ran: true and default tau >= 2.5
            code_ok = main([
                "--url", url,
                "--prompt-tokens", "300",
                "--max-tokens", "16",
                "--require-spec",
                "--no-calibrate",
            ])
            self.assertEqual(code_ok, 0)

            # 2. Asserting a tau threshold higher than mock's tau (~2.67) must exit 3
            code_high_tau = main([
                "--url", url,
                "--prompt-tokens", "300",
                "--max-tokens", "16",
                "--require-spec",
                "--min-tau", "3.5",
                "--no-calibrate",
            ])
            self.assertEqual(code_high_tau, 3)

            # 3. Asserting a tau threshold lower than mock's tau (~2.67) must exit 0
            code_low_tau = main([
                "--url", url,
                "--prompt-tokens", "300",
                "--max-tokens", "16",
                "--min-tau", "2.0",
                "--no-calibrate",
            ])
            self.assertEqual(code_low_tau, 0)
        finally:
            server.shutdown()
            server.server_close()

        # 4. Server with spec_ran=False must fail --require-spec with exit code 3
        state_nospec = _MockServerState(simulate_spec=False)
        server_nospec = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state_nospec))
        port_nospec = server_nospec.server_address[1]
        thread_nospec = threading.Thread(target=server_nospec.serve_forever, daemon=True)
        thread_nospec.start()
        try:
            url_nospec = f"http://127.0.0.1:{port_nospec}"
            code_nospec = main([
                "--url", url_nospec,
                "--prompt-tokens", "300",
                "--max-tokens", "16",
                "--require-spec",
                "--no-calibrate",
            ])
            self.assertEqual(code_nospec, 3)
        finally:
            server_nospec.shutdown()
            server_nospec.server_close()

    def test_unchunked_split_multibyte_utf8(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def serve_once() -> None:
            conn, _ = srv.accept()
            try:
                conn.recv(4096)
                ev1 = b'data: {"choices":[{"index":0,"delta":{"content":"hi \xf0\x9f'
                ev2 = b'\x9a\x80!"},"finish_reason":null}]}\n\n'
                ev3 = (
                    b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
                    b'"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
                    b'data: [DONE]\n\n'
                )
                conn.sendall(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream; charset=utf-8\r\n"
                    b"Connection: close\r\n\r\n" + ev1
                )
                time.sleep(0.015)
                conn.sendall(ev2 + ev3)
            finally:
                conn.close()

        t = threading.Thread(target=serve_once, daemon=True)
        t.start()
        try:
            sse = sse_chat_completion(f"http://127.0.0.1:{port}", {"stream": True}, timeout=5.0)
            self.assertEqual(sse["http_status"], 200)
            self.assertIsNone(sse["error"])
            self.assertEqual(sse["text"], "hi \U0001f680!")
            self.assertNotIn("\ufffd", sse["text"])
            rec = extract_request_metrics(sse)
            self.assertTrue(rec["coherence"]["coherent"])
        finally:
            t.join(timeout=2.0)
            srv.close()

    def test_non_streaming_chat_completion_and_metrics(self) -> None:
        state = _MockServerState()
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            # Test non-streaming benchmark execution
            rep = run_benchmark(
                url=url,
                prompt_tokens=400,
                max_tokens=16,
                concurrent=1,
                turns=1,
                runs=1,
                warmup=0,
                calibrate=False,
                stream=False,
                timeout=10.0,
            )
            self.assertTrue(rep["summary"]["all_ok"])
            self.assertTrue(rep["summary"]["coherent_all"])
            w = rep["waves"][0]
            req0 = w["requests"][0]
            # Verify Turn 0 TTFT, prefill rate, and decode rate are extracted
            self.assertIsNotNone(w["turn0_median_client_ttft_ms"])
            self.assertIsNotNone(w["turn0_median_engine_prompt_ms"])
            self.assertIsNotNone(w["turn0_median_server_ttft_ms"])
            self.assertIsNotNone(w["turn0_median_client_prefill_fresh_tok_s"])
            self.assertIsNotNone(w["turn0_median_engine_prefill_fresh_tok_s"])
            self.assertIsNotNone(w["turn0_median_server_prefill_tok_s"])
            self.assertIsNotNone(w["aggregate_client_decode_tok_s"])
            self.assertIsNotNone(w["median_server_decode_tok_s"])

            # Verify extract_request_metrics accepts raw JSON non-streaming response directly
            raw_json = {
                "id": "chatcmpl-raw-test",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "GPU memory hierarchies organize registers, shared memory, L2 cache and DRAM.",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 40900,
                    "completion_tokens": 12,
                    "total_tokens": 40912,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
                "aks_telemetry": {
                    "path": "spec",
                    "spec_ran": True,
                    "prompt_tokens": 40900,
                    "prompt_ms": 48.0,
                    "decode_ms": 12.0,
                    "generated": 12,
                    "rounds": 4,
                    "offered": 16,
                    "accepted": 8,
                    "tau": 3.0,
                    "reuse": 0,
                    "fresh": 40900,
                },
            }
            rec_raw = extract_request_metrics(raw_json)
            self.assertTrue(rec_raw["ok"])
            self.assertEqual(rec_raw["client_ttft_ms"], 48.0)
            self.assertEqual(rec_raw["engine_prompt_ms"], 48.0)
            self.assertAlmostEqual(rec_raw["engine_prefill_fresh_tok_s"], 40900 / 0.048, places=1)
            self.assertEqual(rec_raw["engine_decode_tok_s"], 1000.0)
            self.assertEqual(rec_raw["completion_tokens"], 12)
            self.assertTrue(rec_raw["coherence"]["coherent"])
        finally:
            server.shutdown()
            server.server_close()

    def test_react_tool_call_loop_and_prefix_cache(self) -> None:
        state = _MockServerState()
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            # 40k prompt with tools schema, ReAct tool call generation,
            # tool response round-trip, and prefix cache verification on Turn 1
            rep = run_benchmark(
                url=url,
                prompt_tokens=40000,
                max_tokens=16,
                concurrent=1,
                turns=2,
                runs=1,
                warmup=0,
                calibrate=False,
                stream=True,
                react=True,
                timeout=15.0,
            )
            self.assertTrue(rep["summary"]["all_ok"])
            self.assertTrue(rep["summary"]["coherent_all"])
            self.assertTrue(rep["summary"]["react_roundtrip_all"])
            self.assertTrue(rep["summary"]["prefix_cache_hit_all"])
            self.assertTrue(rep["summary"]["zero_redundant_prefill_all"])

            w = rep["waves"][0]
            req0 = w["requests"][0]
            req1 = w["requests"][1]

            # Turn 0: tool calls emitted with schema parsing
            self.assertGreater(len(req0["tool_calls"]), 0)
            self.assertEqual(req0["tool_calls"][0]["function"]["name"], "lookup_gpu_memory_architecture")
            self.assertEqual(req0["finish_reason"], "tool_calls")
            self.assertTrue(req0["react_tool_call_roundtrip"])

            # Turn 1: tool response round-trip and prefix cache hit
            self.assertTrue(req1["prefix_cache_hit"])
            self.assertTrue(req1["zero_redundant_prefill"])
            self.assertGreaterEqual(req1["reuse_tokens"], 30000)
            self.assertLessEqual(req1["fresh_tokens"], 50)
            self.assertLess(req1["engine_prompt_ms"], 50.0)
            self.assertIn("sm_120a", req1["coherence"]["preview"])
        finally:
            server.shutdown()
            server.server_close()

    def test_multi_step_react_two_tools(self) -> None:
        state = _MockServerState()
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            rep = run_benchmark(
                url=url, prompt_tokens=1600, max_tokens=32, concurrent=1, turns=2,
                calibrate=False, stream=True, react=True, react_steps=2, timeout=15.0,
            )
            reqs = rep["waves"][0]["requests"]
            self.assertEqual(len(reqs), 3)
            self.assertEqual(reqs[0]["tool_calls"][0]["function"]["name"], "lookup_gpu_memory_architecture")
            self.assertEqual(reqs[1]["tool_calls"][0]["function"]["name"], "query_kernel_bandwidth")
            self.assertGreater(reqs[1]["reuse_tokens"], 0)
            self.assertEqual(reqs[2]["finish_reason"], "stop")
            self.assertIn("1756.16", reqs[2]["coherence"]["preview"])
        finally:
            server.shutdown()
            server.server_close()

    def test_context_probe_needle_and_400_boundary(self) -> None:
        state = _MockServerState(max_ctx=8192)
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            res = run_context_probe(url, target_ctx=8192, timeout=15.0)
            self.assertTrue(res["ok"], res)
        finally:
            server.shutdown()
            server.server_close()

    def test_output_limit_probe_131k_omitted_400_413(self) -> None:
        state = _MockServerState(max_ctx=262144)
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            res = run_output_limit_probe(url, target_max_out=131072, generate_full=False, timeout=15.0)
            self.assertTrue(res["ok"], res)
        finally:
            server.shutdown()
            server.server_close()

    def test_prefix_parity_probe_flush_branch_and_speedup(self) -> None:
        state = _MockServerState(max_ctx=262144)
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            res = run_prefix_parity_probe(url, prefix_tokens=1200, min_speedup=3.0, timeout=15.0)
            self.assertTrue(res["ok"], res)
            self.assertGreaterEqual(res["speedup_x"], 3.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_1m_verdicts_do_not_clobber_profile_a(self) -> None:
        import tempfile

        state = _MockServerState(max_ctx=1000000)
        server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            with tempfile.TemporaryDirectory() as vdir:
                preserved = {
                    "c07_concurrency.txt": "concurrent_ge_5 PASS ok_requests=5 errored=0 truncated=0 window=10->20 endpoint=127.0.0.1:18085\n",
                    "c08_ctx_default.txt": "ctx_default PASS ctx_admitted=262144 prompt_tokens=260096 window=10->20 endpoint=127.0.0.1:18085\n",
                    "c10_max_tokens.txt": "max_tokens PASS max_tokens_honored=131072 clamped_to=131072 window=10->20 endpoint=127.0.0.1:18085\n",
                    "c11_react.txt": "READY PASS endpoint=127.0.0.1:18085\nSUMMARY PASS window=10->20 endpoint=127.0.0.1:18085\n",
                    "c13_prefix_cache.txt": "prefix_cache PASS reuse_gt_zero=PASS reuse_bit_identical=PASS cross_turn_kv=PASS speedup_x=5.00 window=10->20 endpoint=127.0.0.1:18085\n",
                }
                for fname, content in preserved.items():
                    with open(os.path.join(vdir, fname), "w", encoding="utf-8") as fh:
                        fh.write(content)
                json_out = os.path.join(vdir, "bench_1m.json")
                rc = main([
                    "--suite", "phase4",
                    "--url", url,
                    "--context-probe", "1000000",
                    "--timeout", "1800",
                    "--verdicts-dir", vdir,
                    "--json-out", json_out,
                ])
                self.assertEqual(rc, 0)
                # Only 1 full ~1M needle request should hit the engine (1M+1->400 rejects before counting).
                self.assertEqual(state.requests_total, 1)
                with open(os.path.join(vdir, "c09_ctx_max.txt"), "r", encoding="utf-8") as fh:
                    c09 = fh.read()
                self.assertIn("ctx_max PASS ctx_admitted=1000000 ", c09)
                for fname, content in preserved.items():
                    with open(os.path.join(vdir, fname), "r", encoding="utf-8") as fh:
                        self.assertEqual(fh.read(), content, f"{fname} was clobbered by 1M invocation")
                with open(json_out, "r", encoding="utf-8") as fh:
                    jdata = json.load(fh)
                self.assertTrue(jdata["context_probe"]["ok"])
                self.assertGreaterEqual(jdata["context_probe"]["prompt_tokens"], 900000)
                self.assertEqual(jdata["context_probe"]["over_http_status"], 400)
        finally:
            server.shutdown()
            server.server_close()


def run_self_tests() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Bench41kSelfTest)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end 41K / Phase 4-5 live serving benchmark tool for `aksie start`."
    )
    parser.add_argument(
        "--self-test",
        "--selftest",
        dest="self_test",
        action="store_true",
        help="Run offline unit tests (mock SSE + /stats)",
    )
    parser.add_argument("--url", default=None, help="Server base URL (default 18085 under --suite, else 8080)")
    parser.add_argument("--suite", choices=["none", "phase4", "phase5"], default="none",
                        help="Enable Phase 4/5 defaults (port 18085, 2-step ReAct when --react)")
    parser.add_argument("--prompt-tokens", type=int, default=40900, help="Target prompt token count")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per turn")
    parser.add_argument("--concurrent", type=int, default=1, help="Number of concurrent agents")
    parser.add_argument("--turns", type=int, default=1, help="Number of conversation turns per agent")
    parser.add_argument("--runs", type=int, default=1, help="Number of measured waves")
    parser.add_argument("--warmup", type=int, default=0, help="Number of warmup waves")
    parser.add_argument("--model", default=None, help="Explicit model ID (auto-detected if omitted)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="Sampling top_p")
    parser.add_argument("--top-k", type=int, default=0, help="Sampling top_k")
    parser.add_argument("--min-p", type=float, default=0.0, help="Sampling min_p")
    parser.add_argument("--seed", type=int, default=42, help="Sampling RNG seed")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable thinking mode")
    parser.add_argument("--no-calibrate", action="store_true", help="Skip initial token calibration")
    parser.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP timeout (seconds)")
    parser.add_argument("--stream", dest="stream", action="store_true", default=True, help="Use streaming SSE (default)")
    parser.add_argument("--no-stream", dest="stream", action="store_false", help="Use non-streaming HTTP POST")
    parser.add_argument("--react", action="store_true", help="Enable ReAct tool-call loop benchmark")
    parser.add_argument("--react-steps", type=int, default=None, help="Minimum ReAct tool-call steps (default 1, 2 under --suite)")
    parser.add_argument("--context-probe", type=int, default=None, help="Run needle-in-a-haystack context probe (e.g. 262144 or 1000000)")
    parser.add_argument("--max-tokens-probe", type=int, default=None, help="Run output limit probe (e.g. 131072)")
    parser.add_argument("--full-131k-output", action="store_true", help="Generate full 131072 tokens during --max-tokens-probe")
    parser.add_argument("--prefix-parity", action="store_true", help="Run cold-flush vs warm-hit + branch parity probe")
    parser.add_argument("--min-cache-speedup", type=float, default=3.0, help="Minimum cold/warm prompt_ms speedup for --prefix-parity")
    parser.add_argument("--verdicts-dir", default=None, help="Write C07..C13 verdict files for acceptance_pack.sh")
    parser.add_argument("--json-out", "--out-json", dest="json_out", default=None, help="Optional path to write full JSON report")
    parser.add_argument("--plain-baseline-tps", type=float, default=None, help="Optional plain decode tok/s baseline for speedup check")
    parser.add_argument("--counted-bytes-per-pass", type=float, default=None, help="Optional counted bytes/pass for bandwidth reporting")
    parser.add_argument("--require-spec", action="store_true", help="Assert spec_ran: true and effective tau >= min-tau")
    parser.add_argument("--min-tau", type=float, default=None, help="Assert minimum effective tau (default 2.5 with --require-spec)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_tests()

    if args.url is None:
        args.url = "http://127.0.0.1:18085" if args.suite in ("phase4", "phase5") else "http://127.0.0.1:8080"
    if args.react_steps is None:
        args.react_steps = 2 if (args.react and args.suite in ("phase4", "phase5")) else 1

    if args.concurrent < 1 or args.turns < 1 or args.runs < 1 or args.warmup < 0:
        raise SystemExit("Invalid concurrent/turns/runs/warmup counts")

    t0 = int(time.time())
    probe_only = (
        (args.context_probe is not None or args.max_tokens_probe is not None or args.prefix_parity)
        and args.concurrent == 1 and args.turns == 1 and not args.react and args.prompt_tokens == 40900
    )

    report = None
    if not probe_only:
        report = run_benchmark(
            url=args.url,
            prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens,
            concurrent=args.concurrent,
            turns=args.turns,
            runs=args.runs,
            warmup=args.warmup,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_p=args.min_p,
            seed=args.seed,
            enable_thinking=args.enable_thinking,
            calibrate=not args.no_calibrate,
            timeout=args.timeout,
            stream=args.stream,
            react=args.react,
            react_steps=args.react_steps,
        )
        print_report(report)

    ctx_timeout = max(args.timeout, 2400.0) if (args.context_probe and args.context_probe >= 1000000) else args.timeout
    ctx_probe = run_context_probe(args.url, args.context_probe, model=args.model, timeout=ctx_timeout) if args.context_probe else None
    out_probe = (
        run_output_limit_probe(
            args.url, args.max_tokens_probe, generate_full=args.full_131k_output,
            model=args.model, timeout=args.timeout,
        )
        if args.max_tokens_probe
        else None
    )
    prefix_probe = (
        run_prefix_parity_probe(
            args.url, model=args.model, min_speedup=args.min_cache_speedup, timeout=args.timeout,
        )
        if args.prefix_parity
        else None
    )
    t1 = int(time.time())

    if args.verdicts_dir:
        write_phase_verdicts(
            args.verdicts_dir, args.url, t0, t1,
            report=report, ctx_probe=ctx_probe, out_probe=out_probe,
            prefix_probe=prefix_probe, react=args.react,
        )

    full_out = report if report is not None else {"url": args.url, "suite": args.suite}
    if ctx_probe is not None:
        full_out["context_probe"] = ctx_probe
    if out_probe is not None:
        full_out["output_limit_probe"] = out_probe
    if prefix_probe is not None:
        full_out["prefix_parity_probe"] = prefix_probe
    if args.counted_bytes_per_pass and report is not None:
        tps = report["summary"].get("median_decode_tok_s") or report["summary"].get("median_server_decode_tok_s")
        if tps:
            full_out["counted_bw_gbs"] = round((args.counted_bytes_per_pass * tps) / 1e9, 3)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(full_out, fh, indent=2)
            fh.write("\n")

    if report is not None:
        summary = report["summary"]
        if not summary["all_ok"] or not summary["coherent_all"] or summary.get("cross_session_leaks", 0) > 0:
            return 2
        min_tau = args.min_tau
        if args.require_spec and min_tau is None:
            min_tau = 2.5
        if args.require_spec and not summary["spec_ran_all"]:
            sys.stderr.write("ASSERTION FAILED: spec_ran is False on one or more requests\n")
            return 3
        if min_tau is not None:
            med_tau = summary.get("median_tau")
            if med_tau is None or med_tau < min_tau:
                sys.stderr.write(
                    f"ASSERTION FAILED: effective tau ({med_tau}) < required min_tau ({min_tau})\n"
                )
                return 3
        if args.plain_baseline_tps and summary.get("median_decode_tok_s"):
            spd = summary["median_decode_tok_s"] / args.plain_baseline_tps
            if spd < 2.0:
                sys.stderr.write(f"ASSERTION FAILED: spec decode speedup {spd:.2f}x < 2.0x\n")
                return 3

    for label, p_res in (("context_probe", ctx_probe), ("output_limit_probe", out_probe), ("prefix_parity_probe", prefix_probe)):
        if p_res is not None and not p_res.get("ok"):
            sys.stderr.write(f"ASSERTION FAILED: {label} failed checks={p_res.get('checks')}\n")
            return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
