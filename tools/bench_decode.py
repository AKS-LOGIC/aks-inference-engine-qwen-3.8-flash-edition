#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
import urllib.request


PROMPT = "Write a 600-word technical essay about GPU memory hierarchies."
EOS = {248044, 248046}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_json(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def gpu_state():
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm,clocks.mem",
        "--format=csv",
    ], check=True, capture_output=True, text=True)
    return result.stdout


def process_identity(pid):
    proc = Path(f"/proc/{pid}")
    stat = (proc / "stat").read_text()
    start_ticks = stat[stat.rfind(")") + 2:].split()[19]
    return {"pid": pid, "start_ticks": start_ticks, "executable": os.readlink(proc / "exe"),
            "exe_sha256": digest(proc / "exe"), "cmdline": (proc / "cmdline").read_bytes().decode().split("\0")[:-1]}


def _output_signature(response):
    choices = response.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return None
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return None
    return (msg.get("content"), msg.get("reasoning_content"), msg.get("tool_calls"))


def _repeatability_key(record):
    if record.get("token_ids"):
        return ("ids", tuple(record["token_ids"]))
    return ("output", record.get("completion_tokens"), record.get("engine_tokens"),
            record.get("output_signature"))


def validate_run(response, stats, log_text, budget, mode="plain"):
    ids = [int(value) for value in re.findall(r"\[server\] callback received tok_id: (\d+)", log_text)]
    starts = re.findall(r"\[server\] calling eng.generate", log_text)
    finishes = re.findall(r"\[server\] eng.generate returned: Ok\((\d+)\), generated_ids count: (\d+)", log_text)
    usage = response["usage"]["completion_tokens"]
    if type(usage) is not int:
        raise ValueError("Response usage completion_tokens must be an int")

    records = re.findall(r"\[server\] generation stats: ([^\n]*)", log_text)
    aks_telemetry = response.get("aks_telemetry")
    if log_text.strip() or aks_telemetry is None:
        if len(starts) != 1 or len(finishes) != 1:
            raise ValueError("Expected exactly one completed engine generation in request log")
        engine_count, collected_count = map(int, finishes[0])
    else:
        engine_count = None
        collected_count = usage

    if aks_telemetry is not None:
        if not isinstance(aks_telemetry, dict):
            raise ValueError("Response aks_telemetry must be a JSON object")
        generation = aks_telemetry
        if len(records) > 1:
            raise ValueError("Expected at most one request-specific generation stats JSON record")
    else:
        if len(records) != 1:
            raise ValueError("Expected exactly one request-specific generation stats JSON record")
        generation = json.loads(records[0])
        if not isinstance(generation, dict):
            raise ValueError("Generation stats must be a JSON object")

    if engine_count is None:
        engine_count = generation.get("generated")
        if type(engine_count) is not int:
            raise ValueError("Generation stats generated count must be an int")

    if ids or aks_telemetry is None:
        visible_ids = [token for token in ids if token not in EOS]
        if usage != len(visible_ids) or usage != collected_count:
            raise ValueError("Response usage, callback IDs and server collector disagree")
        if engine_count != len(ids):
            raise ValueError("Engine count disagrees with callback count")
        eos_positions = [i for i, token in enumerate(ids) if token in EOS]
        if eos_positions and eos_positions != [len(ids) - 1]:
            raise ValueError("Generation continued after EOS")
    else:
        if usage != collected_count:
            raise ValueError("Response usage and server collector disagree")
        if not 0 <= engine_count - usage <= 1:
            raise ValueError("Engine count and visible completion count disagree beyond terminal EOS")
        eos_positions = [engine_count - 1] if engine_count == usage + 1 else []

    if engine_count > budget:
        raise ValueError(f"Generation exceeded budget: {engine_count} > {budget}")
    if type(generation.get("generated")) is not int or generation["generated"] != engine_count:
        raise ValueError("Generation stats generated count disagrees with engine count")
    if generation.get("cancelled") is not False:
        raise ValueError("Generation cancelled or cancellation evidence invalid")
    if generation.get("void_reason") is not None or generation.get("path") == "void":
        raise ValueError("Engine reported void generation")
    if mode in ("plain", "spec") and generation.get("instrumented") is True:
        raise ValueError(f"Instrumented {mode} generation reported by engine")
    accepted, offered = generation.get("accepted"), generation.get("offered")
    if (type(accepted) is not int or type(offered) is not int
            or not 0 <= accepted <= min(offered, engine_count)):
        raise ValueError("Invalid speculative accepted/offered counters")
    if mode == "plain" and (accepted or offered or generation.get("spec_ran") is True):
        raise ValueError("Plain decoding reported speculative counters")
    if mode == "spec" and engine_count > 0:
        if offered == 0 or ("spec_ran" in generation and generation["spec_ran"] is not True):
            raise ValueError("Speculative benchmark did not offer any draft tokens")
    decode_ms = generation["decode_ms"]
    if type(decode_ms) not in (int, float) or not math.isfinite(decode_ms) or decode_ms <= 0:
        raise ValueError("Invalid request-specific decode_ms")
    finish = generation["finish_reason"]
    if finish not in ("stop", "eos", "length"):
        raise ValueError("Uncertain engine finish reason")
    if engine_count < budget and not eos_positions and finish not in ("stop", "eos"):
        raise ValueError("Uncertain finish: short output without EOS requires engine stop (native length-on-EOS blocker)")
    if usage == 0 and not eos_positions and finish not in ("stop", "eos"):
        raise ValueError("Uncertain zero-token termination")
    computed_rate = usage * 1000 / decode_ms
    engine_rate = engine_count * 1000 / decode_ms
    rate = stats["decode_tokens_per_s"]
    if (type(rate) not in (int, float) or not math.isfinite(rate)
            or not math.isfinite(computed_rate) or (usage > 0 and computed_rate <= 0)
            or not math.isclose(rate, computed_rate, rel_tol=1e-9, abs_tol=0)):
        raise ValueError("Invalid actual decode rate: stats disagree with request-specific timing")
    return {"token_ids": ids, "output_signature": _output_signature(response),
            "completion_tokens": usage, "engine_tokens": engine_count,
            "decode_tokens_per_s": computed_rate,
            "engine_decode_tokens_per_s": engine_rate, "decode_ms": decode_ms,
            "throughput_sample": usage > 0, "generation_stats": generation,
            "termination": "throughput" if usage else "no-throughput engine stop/eos",
            "finish_reason_reported": response["choices"][0]["finish_reason"]}


def flag_value(cmdline, flag):
    values = []
    for index, arg in enumerate(cmdline):
        if arg == flag:
            if index + 1 >= len(cmdline):
                raise ValueError(f"Missing value for {flag}")
            values.append(cmdline[index + 1])
        elif arg.startswith(flag + "="):
            values.append(arg.split("=", 1)[1])
    if len(values) != 1:
        raise ValueError(f"Require exactly one explicit {flag} argument")
    return values[0]


def validate_protocol(runs, warmups, extension):
    if (runs, warmups) != ((7, 0) if extension else (3, 1)):
        raise ValueError("Require registered runs/warmups 3/1, or explicit --extension with 7/0")


def env_flag_on(env, name):
    if name not in env:
        return None
    val = env[name].strip().lower()
    return bool(val) and val not in ("0", "false")


def validate_mode(mode, env, cmdline, stats=None):
    has_ctx = any(arg == "--context" or arg.startswith("--context=") for arg in cmdline)
    has_agents = any(arg == "--agents" or arg.startswith("--agents=") for arg in cmdline)
    is_aksie_start = "start" in cmdline
    if stats is not None and "enforced_context_tokens" in stats:
        enforced = stats["enforced_context_tokens"]
        if type(enforced) is not int or enforced < 32768:
            raise ValueError("Require server enforced_context_tokens >= 32768")
        if has_ctx and int(flag_value(cmdline, "--context")) != enforced:
            raise ValueError("Server --context disagrees with /stats enforced_context_tokens")
        if has_agents and flag_value(cmdline, "--agents") != "1":
            raise ValueError("Require --agents 1")
        if mode != "profile" and stats.get("instrumented_requests", 0) != 0:
            raise ValueError("Server /stats already reports instrumented_requests")
        if "AKS_GRAPH" in env:
            if env["AKS_GRAPH"].strip() != "1":
                raise ValueError("Require AKS_GRAPH=1")
        elif not is_aksie_start:
            raise ValueError("Require AKS_GRAPH=1")
    else:
        if flag_value(cmdline, "--context") != "32768" or flag_value(cmdline, "--agents") != "1":
            raise ValueError("Require actual --context 32768 --agents 1")
        if env.get("AKS_GRAPH") != "1":
            raise ValueError("Require AKS_GRAPH=1")
    spec_flag = env_flag_on(env, "AKS_SPEC")
    if mode == "plain" and spec_flag is True:
        raise ValueError("Plain mode requires AKS_SPEC disabled or absent")
    if mode == "spec":
        if spec_flag is False:
            raise ValueError("Spec mode requires AKS_SPEC=1, not 0/false")
        if spec_flag is None and (stats is None or not is_aksie_start):
            raise ValueError("Spec mode requires AKS_SPEC=1")
    instrumentation = [key for key in env if
                       (key.startswith("AKS_") and any(word in key for word in
                        ("TRACE", "DUMP", "DEBUG", "TIME", "TIMING", "PROF", "PROBE", "CHECK", "MARGIN", "RANK", "HIST")))
                       or key in ("CUDA_LAUNCH_BLOCKING", "CUDA_INJECTION64_PATH", "LD_PRELOAD", "AKS_MTP_TEST")]
    if mode != "profile" and instrumentation:
        raise ValueError(f"Instrumented {mode} mode: {instrumentation}")
    return instrumentation


def validate_stats_mode(mode, before, after, engine_tokens):
    if mode != "profile" and after.get("instrumented_requests", 0) != before.get("instrumented_requests", 0):
        raise ValueError(f"Non-profile {mode} mode incremented /stats instrumented_requests")
    if after.get("void_requests", 0) != before.get("void_requests", 0):
        raise ValueError("Engine reported void_requests in /stats")
    if mode == "plain" and after.get("spec_ran_requests", 0) != before.get("spec_ran_requests", 0):
        raise ValueError("Plain mode incremented /stats spec_ran_requests")
    if (mode == "spec" and engine_tokens > 0 and "spec_ran_requests" in after
            and after["spec_ran_requests"] != before.get("spec_ran_requests", 0) + 1):
        raise ValueError("Spec mode did not increment /stats spec_ran_requests")
    if after.get("batch_multi_requests", 0) != before.get("batch_multi_requests", 0):
        raise ValueError("Single-agent decode benchmark incremented /stats batch_multi_requests")


def stat_identity(path):
    st = path.stat()
    return {"device": st.st_dev, "inode": st.st_ino, "size": st.st_size,
            "mtime_ns": st.st_mtime_ns, "ctime_ns": st.st_ctime_ns}


def verify_provenance(pid, port, log, proc_root=Path("/proc")):
    proc = proc_root / str(pid)
    sockets = set()
    for fd in (proc / "fd").iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target.startswith("socket:["):
            sockets.add(target[8:-1])
    listeners = set()
    for line in (proc_root / "net/tcp").read_text().splitlines()[1:]:
        fields = line.split()
        address, port_hex = fields[1].split(":")
        if fields[3] == "0A" and int(port_hex, 16) == port and address in ("00000000", "0100007F"):
            listeners.add(fields[9])
    if not listeners or not listeners.issubset(sockets):
        raise ValueError("PID does not own the requested port listening inode(s)")
    log_id = stat_identity(log)
    matched = []
    for fd in ("1", "2"):
        try:
            fd_id = stat_identity(proc / "fd" / fd)
        except FileNotFoundError:
            continue
        if (fd_id["device"], fd_id["inode"]) == (log_id["device"], log_id["inode"]):
            matched.append(fd)
    if not matched:
        raise ValueError("Supplied log does not match PID stdout/stderr inode")
    return {"listening_inodes": sorted(listeners), "log_fds": matched,
            "log_identity": {key: log_id[key] for key in ("device", "inode")}}


def container_identity(pid, cmdline):
    argument = flag_value(cmdline, "--container")
    path = Path(argument)
    proc = Path(f"/proc/{pid}")
    actual = proc / "root" / str(path).lstrip("/") if path.is_absolute() else proc / "cwd" / path
    return {"argument": argument, "path": str(actual.resolve()), "stat": stat_identity(actual)}


def load_reference(directory, manifest, request):
    reference = json.loads((directory / "manifest.json").read_text())
    if (reference["mode"] != "plain" or reference["extension"]
            or reference["runs"] != 3 or reference["warmups"] != 1
            or reference["instrumentation"]):
        raise ValueError("Reference must be a registered uninstrumented plain 3/1 run")
    if manifest["mode"] == "profile" or manifest["extension"]:
        raise ValueError("Initial reference comparison excludes profiles and extension runs")
    if reference["process"]["exe_sha256"] != manifest["process"]["exe_sha256"]:
        raise ValueError("Reference executable differs; collect a fresh matched plain baseline")
    if reference["container"] != manifest["container"]:
        raise ValueError("Reference container identity differs")
    if json.loads((directory / "request.json").read_text()) != request:
        raise ValueError("Reference request differs")
    records = []
    for index in range(1, 4):
        path = directory / f"run-{index:02}.json"
        record = json.loads(path.read_text())
        if record.get("validation_error") or record["warmup"] is not False:
            raise ValueError("Reference contains an invalid or warmup record")
        checked = validate_run(record["response"], record["stats_after"],
                               (directory / f"run-{index:02}.log").read_text(), request["max_tokens"], "plain")
        if not checked["throughput_sample"]:
            raise ValueError("Reference has no throughput sample")
        records.append(checked)
    if any(_repeatability_key(record) != _repeatability_key(records[0]) for record in records):
        raise ValueError("Reference token IDs or outputs are not repeatable")
    return records


def compare_reference(records, reference):
    if len(records) != 3 or len(reference) != 3:
        raise ValueError("Initial comparison requires three measured runs per configuration")
    ref_key = _repeatability_key(reference[0])
    for record in records:
        if (record["generation_stats"]["finish_reason"] != reference[0]["generation_stats"]["finish_reason"]
                or (record.get("token_ids") and reference[0].get("token_ids")
                    and record["token_ids"] != reference[0]["token_ids"])
                or ((not record.get("token_ids") or not reference[0].get("token_ids"))
                    and _repeatability_key(record) != ref_key)):
            return {"verdict": "REJECT", "reason": "Exact token or termination mismatch"}
    baseline = [record["decode_tokens_per_s"] for record in reference]
    candidate = [record["decode_tokens_per_s"] for record in records]
    if any(not math.isfinite(rate) or rate <= 0 for rate in baseline + candidate):
        raise ValueError("Comparison requires positive finite throughput samples")
    ratio = statistics.median(candidate) / statistics.median(baseline)
    verdict = "REJECT" if ratio <= 1 else "ADVANCE" if ratio >= 1.05 and min(candidate) > max(baseline) else "EXTEND"
    return {"verdict": verdict, "median_ratio": ratio,
            "baseline_rates": baseline, "candidate_rates": candidate,
            "scope": "Registered three-run descriptive gate; not proof of general correctness or 900+ tok/s"}


def main():
    parser = argparse.ArgumentParser(description="Sequential, request-only exact decode benchmark; never starts or stops a server")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--mode", choices=("plain", "spec", "profile"), default="plain")
    parser.add_argument("--extension", action="store_true")
    parser.add_argument("--reference", type=Path, help="Matched plain baseline directory for the initial three-run gate")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    try:
        validate_protocol(args.runs, args.warmups, args.extension)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=False, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    base = f"http://127.0.0.1:{args.port}"
    identity = process_identity(args.pid)
    env = dict(item.split("=", 1) for item in Path(f"/proc/{args.pid}/environ").read_bytes().decode().split("\0") if "=" in item)
    initial = get_json(base + "/stats")
    instrumentation = validate_mode(args.mode, env, identity["cmdline"], stats=initial)
    provenance = verify_provenance(args.pid, args.port, args.log)
    has_container_flag = any(arg == "--container" or arg.startswith("--container=") for arg in identity["cmdline"])
    if has_container_flag or "start" not in identity["cmdline"]:
        container = container_identity(args.pid, identity["cmdline"])
    else:
        container = {"argument": None, "path": None, "stat": None}
    sources = ["crates/engine/src/native_engine.rs", "rustgpu/src/main.rs", "crates/kernels/ptx/rustgpu_sm120a.ptx", "crates/cli/src/server.rs"]
    manifest = {"started_unix": time.time(), "process": identity,
                "mode": args.mode, "extension": args.extension, "instrumentation": instrumentation,
                "provenance": provenance, "container": container,
                "source_hashes_provenance": "current-source-not-binary-proof",
                "environment": {key: value for key, value in env.items() if key.startswith(("AKS_", "CUDA_"))},
                "source_hashes": {name: digest(root / name) for name in sources}, "gpu_before": gpu_state(),
                "warmups": args.warmups, "runs": args.runs,
                "rate_source": "server stats visible completion count / engine decode_ms; excludes HTTP and prefill",
                "finish_reason_caveat": "Server may map length to stop; inspect counts and EOS IDs, not this field alone"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    body = {"model": initial["model"], "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 700, "stream": False, "temperature": 0, "top_p": 1,
            "top_k": 0, "min_p": 0, "repetition_penalty": 1, "seed": 42}
    (args.output / "request.json").write_text(json.dumps(body, indent=2) + "\n")
    reference = load_reference(args.reference, manifest, body) if args.reference else None
    if reference is not None:
        manifest["reference"] = {"path": str(args.reference.resolve()),
                                 "manifest_sha256": digest(args.reference / "manifest.json")}
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    for index in range(args.warmups + args.runs):
        before = get_json(base + "/stats")
        if index == 0 and before.get("requests_total") != 0:
            raise RuntimeError(f"Server is not cold before first run: requests_total={before.get('requests_total')}")
        if before["engine_queue"] != 0:
            raise RuntimeError("Server engine queue is not idle")
        if verify_provenance(args.pid, args.port, args.log) != provenance:
            raise RuntimeError("Server listener/log provenance changed")
        log_stat = args.log.stat()
        offset = log_stat.st_size
        started = time.perf_counter()
        response = get_json(base + "/v1/chat/completions", body)
        wall_ms = 1000 * (time.perf_counter() - started)
        after = get_json(base + "/stats")
        if args.log.stat().st_ino != log_stat.st_ino or args.log.stat().st_size < offset:
            raise RuntimeError("Server log rotated or truncated during request")
        with args.log.open("rb") as log:
            log.seek(offset)
            log_text = log.read().decode(errors="replace")
        record = {"index": index, "warmup": index < args.warmups, "wall_ms": wall_ms,
                  "response": response, "stats_before": before, "stats_after": after}
        (args.output / f"run-{index:02}.log").write_text(log_text)
        try:
            if after["requests_total"] != before["requests_total"] + 1:
                raise ValueError("Concurrent model request detected")
            if after["engine_queue"] != 0:
                raise ValueError("Server engine queue is not idle after request")
            if verify_provenance(args.pid, args.port, args.log) != provenance:
                raise ValueError("Server listener/log provenance changed")
            if container.get("argument", True) is not None and container_identity(args.pid, identity["cmdline"]) != container:
                raise ValueError("Container identity changed")
            validated = validate_run(response, after, log_text, body["max_tokens"], args.mode)
            validate_stats_mode(args.mode, before, after, validated["engine_tokens"])
            record.update(validated)
            if process_identity(args.pid) != identity:
                raise ValueError("Server process/executable changed during benchmark")
        except (ValueError, KeyError) as error:
            record["validation_error"] = str(error)
            (args.output / f"run-{index:02}.json").write_text(json.dumps(record, indent=2) + "\n")
            raise
        (args.output / f"run-{index:02}.json").write_text(json.dumps(record, indent=2) + "\n")
        records.append(record)
        print(json.dumps({key: record[key] for key in ("index", "warmup", "completion_tokens", "decode_tokens_per_s", "wall_ms")}), flush=True)
    measured = [record for record in records if not record["warmup"]]
    rates = [record["decode_tokens_per_s"] for record in measured if record["throughput_sample"]]
    engine_rates = [record["engine_decode_tokens_per_s"] for record in measured if record["throughput_sample"]]
    cold = records[0] if args.warmups > 0 and records else None
    summary = {"runs": len(measured), "throughput_samples": len(rates), "mode": args.mode,
               "scope": "Self-consistency only; no baseline comparison; no optimization verdict",
               "cold_decode_tokens_per_s": cold["decode_tokens_per_s"] if cold and cold["throughput_sample"] else None,
               "cold_engine_decode_tokens_per_s": cold["engine_decode_tokens_per_s"] if cold and cold["throughput_sample"] else None,
               "median_decode_tokens_per_s": statistics.median(rates) if rates else None,
               "median_engine_decode_tokens_per_s": statistics.median(engine_rates) if engine_rates else None,
               "min_decode_tokens_per_s": min(rates) if rates else None,
               "max_decode_tokens_per_s": max(rates) if rates else None,
               "identical_measured_token_ids": all(_repeatability_key(record) == _repeatability_key(measured[0]) for record in measured),
               "gpu_after": gpu_state()}
    if reference is not None:
        summary["comparison"] = compare_reference(measured, reference)
        summary["scope"] = summary["comparison"].get("scope", "Matched exact-output comparison failed")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if not summary["identical_measured_token_ids"]:
        raise RuntimeError("Greedy token IDs changed between measured runs")
    if reference is not None and summary["comparison"]["verdict"] == "REJECT":
        raise RuntimeError("Candidate rejected by registered matched-baseline gate")


if __name__ == "__main__":
    main()
