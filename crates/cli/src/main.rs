//! `aksie` — single-path Blackwell sm_120a serving CLI.
//!
//! Enforces the Wave-8 single optimized path (fused megakernel + DFlash2 + K8V4 +
//! PLE-HMM + Wide-W 2048 + zero GPU throttling) or fails fast at startup.

#![recursion_limit = "256"]

mod server;
mod stats;

use aks_core::FLASH_NEXT;
use aks_engine::Config;
use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};
use stats::Stats;

/// Canonical optimal `.aksie` container (native MXFP8 lm_head + HC + trunk, 0 dead mtp.*).
/// Override with `AKS_OPTIMAL_CONTAINER` (or pass `--container`).
fn optimal_container_path() -> PathBuf {
    std::env::var_os("AKS_OPTIMAL_CONTAINER")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| PathBuf::from(h).join("model-weights/DevelopingDad-opt-v1.aksie"))
        })
        .unwrap_or_else(|| PathBuf::from("model-weights/DevelopingDad-opt-v1.aksie"))
}
/// Mandatory Wide-W Blackwell Tensor Core prefill chunk width.
const REQUIRED_WIDE_W_CHUNK: usize = 2048;
/// Mandatory MoE split-K pair baked into the fused megakernel blob (`A_SPK=8`, `A_SPLIT_K=10`).
const REQUIRED_MOE_KS_G: i32 = 8;
const REQUIRED_MOE_KS_D: i32 = 10;
/// Verified Blackwell RTX PRO 6000 zero-throttle gates (600 W power limit, 14001 MHz GDDR7,
/// zero unapproved clock throttle bits in `0xFE` = AppClocks 0x02 | SwPowerCap 0x04 |
/// HwSlowdown 0x08 | SyncBoost 0x10 | SwThermal 0x20 | HwThermal 0x40 | HwPowerBrake 0x80;
/// allows `Reliability 0x400` and pre-CUDA `GpuIdle 0x01`).
const REQUIRED_GPU_POWER_LIMIT_W: f64 = 600.0;
const MIN_GPU_MEM_CLOCK_MHZ: u32 = 14_001;
const UNAPPROVED_THROTTLE_MASK: u64 = 0xFE;

/// Retired / suboptimal env flags forbidden on the single optimized path.
const RETIRED_ENV_FLAGS: [&str; 8] = [
    "AKS_MTP",
    "AKS_PDL_PREFETCH",
    "AKS_PDL_CTAS",
    "AKS_MOE_UNION",
    "AKS_DSPINE_WEIGHTS",
    "AKS_DSPINE_CAPTURE",
    "AKS_GRAPH",
    "AKS_NO_ATTN_FUSE",
];

/// Mandatory-ON env flags (if explicitly set, any falsey spelling is refused).
const MANDATORY_ON_ENV_FLAGS: [&str; 6] = [
    "AKS_FUSED",
    "AKS_MEGA",
    "AKS_QSA_KV",
    "AKS_SPEC",
    "AKS_DFLASH2",
    "AKS_PLE_HMM",
];

const _: () = assert!(REQUIRED_WIDE_W_CHUNK == aks_engine::fused_profile::PRE_W_MAX as usize);
const _: () = assert!(REQUIRED_MOE_KS_G == 8 && REQUIRED_MOE_KS_D == 10);
const _: () = assert!(MIN_GPU_MEM_CLOCK_MHZ == 14_001);
const _: () = assert!(UNAPPROVED_THROTTLE_MASK == 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x80);
const _: () = assert!(
    aks_engine::fused_profile::CTAS == 376
        && aks_engine::fused_profile::FUSED_INC == 47
        && aks_engine::fused_profile::BLOB_BYTES == 49_152
);

#[derive(Parser)]
#[command(
    name = "aksie",
    version,
    about = "AKS Inference Engine — single-path fused NVFP4/MXFP8 Qwen3.8-Flash-Next on Blackwell"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the capacity/speed projection and gate status for the serving profile (no GPU, no load).
    Plan {
        /// Must be `serving` (single K8V4 + PLE-HMM optimized profile).
        #[arg(long, default_value = "serving")]
        profile: String,
        /// Override the conversation pool.
        #[arg(long)]
        agents: Option<u64>,
        /// Override the context per agent.
        #[arg(
            long,
            visible_alias = "max-context",
            help = "Served context window in tokens (default 262144, max 1000000)"
        )]
        context: Option<u64>,
        /// VRAM efficiency to assume (measured gates: 0.795 realized, 0.98 microbench).
        #[arg(long)]
        eff: Option<f64>,
        #[arg(long)]
        json: bool,
        /// Request JSON (OpenAI shape) to price exactly.
        #[arg(long, value_name = "FILE")]
        prompt_file: Option<String>,
        /// Checkpoint GGUF supplying the tokenizer.
        #[arg(long, value_name = "GGUF")]
        model_file: Option<String>,
        /// Measure the upload census from this `.aksie` container (host-only mmap + metadata).
        #[arg(long, value_name = "AKSIE")]
        census: Option<String>,
    },
    /// Start the single-path fused + DFlash2 server + optional terminal panel.
    Start {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "qwen3.8-flash-next-native-r1")]
        model: String,
        /// Must be `serving` (single K8V4 + PLE-HMM + DFlash2 + Wide-W 2048 path).
        #[arg(long, default_value = "serving")]
        profile: String,
        #[arg(long)]
        agents: Option<u64>,
        #[arg(
            long,
            visible_alias = "max-context",
            help = "Served context window in tokens (default 262144, max 1000000)"
        )]
        context: Option<u64>,
        /// No panel repaint; just serve.
        #[arg(long)]
        headless: bool,
        /// Tokenizer JSON or checkpoint GGUF supplying the tokenizer.
        #[arg(long, value_name = "FILE")]
        model_file: Option<String>,
        /// Optimal `.aksie` container to serve (default: `$HOME/model-weights/DevelopingDad-opt-v1.aksie`, or `AKS_OPTIMAL_CONTAINER`).
        #[arg(long, value_name = "AKSIE")]
        container: Option<String>,
        /// Enable GPU vision encoder for multimodal prompts.
        #[arg(long)]
        vision: bool,
        /// Path to mmproj GGUF file.
        #[arg(long, value_name = "GGUF")]
        mmproj: Option<String>,
    },
    /// Fetch /stats from a running engine and print the panel.
    Status {
        #[arg(long, default_value = "127.0.0.1:8080")]
        url: String,
        /// Output raw JSON instead of the rendered ANSI panel.
        #[arg(long)]
        json: bool,
    },
    /// Stop the engine recorded in the pidfile.
    Stop,
    /// Forward arguments to aks-bench.
    Bench {
        #[arg(trailing_var_arg = true)]
        args: Vec<String>,
    },
    /// Pack a raw safetensors model into a unified `.aksie` container.
    Pack {
        /// Source directory containing model.safetensors.index.json and shards.
        #[arg(long)]
        src: PathBuf,
        /// Destination `.aksie` container file.
        #[arg(long)]
        out: PathBuf,
    },
}

fn config_for(
    profile: &str,
    agents: Option<u64>,
    context: Option<u64>,
    eff: Option<f64>,
) -> Result<Config> {
    ensure!(
        profile == "serving",
        "profile {profile:?} REFUSED: only the single optimized `serving` profile (fused + DFlash2 + K8V4 + PLE-HMM + Wide-W 2048) exists"
    );
    let mut c = Config::serving();
    if let Some(n) = agents {
        ensure!(
            (1..=aks_core::capacity::AGENTS_MAX).contains(&n),
            "agents={n} outside allowed 1..={}",
            aks_core::capacity::AGENTS_MAX
        );
        c.conversations = n;
    }
    if let Some(n) = context {
        c.context_tokens = aks_core::yarn::Yarn::default()
            .validate_context(n)
            .map_err(|e| {
                anyhow::anyhow!(
                    "{e}; refusing to advertise a context window outside 1..={}",
                    aks_core::yarn::MAX_CONTEXT_LEN
                )
            })?;
    }
    if let Some(e) = eff {
        c.vram_efficiency = e;
    }
    Ok(c)
}

fn is_truthy_str(s: &str) -> bool {
    !matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "off" | "no"
    )
}

fn env_flag_on(name: &str) -> bool {
    std::env::var(name).map(|v| is_truthy_str(&v)).unwrap_or(false)
}

#[derive(Debug)]
struct GpuTelemetrySummary {
    name: String,
    enforced_power_w: f64,
    max_power_w: f64,
    pstate: String,
    gr_mhz: u32,
    mem_mhz: u32,
    reasons_mask: u64,
}

fn parse_watts(s: &str) -> Result<f64> {
    s.trim()
        .trim_end_matches('W')
        .trim()
        .parse::<f64>()
        .with_context(|| format!("invalid GPU power reading {s:?}"))
}

fn parse_mhz(s: &str) -> Result<u32> {
    let f = s
        .trim()
        .trim_end_matches("MHz")
        .trim()
        .parse::<f64>()
        .with_context(|| format!("invalid GPU clock reading {s:?}"))?;
    Ok(f.round() as u32)
}

fn parse_hex_u64(s: &str) -> Result<u64> {
    let t = s.trim();
    let hex = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")).unwrap_or(t);
    u64::from_str_radix(hex, 16).with_context(|| format!("invalid hex throttle bitmask {s:?}"))
}

/// Pure GPU zero-throttle telemetry validator matching the verified Blackwell RTX PRO 6000 contract:
/// - `power.limit` & `enforced.power.limit` >= 600 W and at hardware max (`>= max - 0.5 W`)
/// - `pstate` in `{P0, P1}`
/// - `clocks.mem >= 14001 MHz` (factory GDDR7 full bandwidth)
/// - `(clocks_event_reasons.active & 0xFE) == 0` and all 7 throttle flag columns != `"active"`
///   (allows `Reliability 0x400` and pre-CUDA `GpuIdle 0x01`).
fn validate_gpu_telemetry_csv(csv_line: &str) -> Result<GpuTelemetrySummary> {
    let cols: Vec<&str> = csv_line.split(',').map(|c| c.trim()).collect();
    ensure!(
        cols.len() == 17,
        "nvidia-smi telemetry returned {} columns (expected 17): {csv_line:?}",
        cols.len()
    );
    let name = cols[0].to_string();
    let power_limit_w = parse_watts(cols[1])?;
    let max_power_w = parse_watts(cols[2])?;
    let enforced_power_w = parse_watts(cols[3])?;
    let pstate = cols[4].to_ascii_uppercase();
    let mem_mhz = parse_mhz(cols[5])?;
    let gr_mhz = parse_mhz(cols[7])?;
    let reasons_mask = parse_hex_u64(cols[9])?;

    ensure!(
        power_limit_w >= REQUIRED_GPU_POWER_LIMIT_W && enforced_power_w >= REQUIRED_GPU_POWER_LIMIT_W,
        "GPU ZERO-THROTTLE REFUSAL: power limit throttled below {:.0} W (power.limit={:.2} W, enforced={:.2} W, max={:.2} W)",
        REQUIRED_GPU_POWER_LIMIT_W,
        power_limit_w,
        enforced_power_w,
        max_power_w
    );
    ensure!(
        enforced_power_w >= max_power_w - 0.5,
        "GPU ZERO-THROTTLE REFUSAL: enforced power limit ({:.2} W) is below hardware max ({:.2} W)",
        enforced_power_w,
        max_power_w
    );
    ensure!(
        pstate == "P0" || pstate == "P1",
        "GPU ZERO-THROTTLE REFUSAL: pstate={pstate} outside approved full-performance states {{P0, P1}}"
    );
    ensure!(
        mem_mhz >= MIN_GPU_MEM_CLOCK_MHZ,
        "GPU ZERO-THROTTLE REFUSAL: memory clock downclocked ({mem_mhz} MHz < {MIN_GPU_MEM_CLOCK_MHZ} MHz GDDR7 factory full speed)"
    );
    ensure!(
        (reasons_mask & UNAPPROVED_THROTTLE_MASK) == 0,
        "GPU ZERO-THROTTLE REFUSAL: unapproved clock throttle bitmask active (reasons=0x{reasons_mask:x}, masked=0x{:x})",
        reasons_mask & UNAPPROVED_THROTTLE_MASK
    );
    const THROTTLE_NAMES: [&str; 7] = [
        "sw_power_cap",
        "hw_slowdown",
        "hw_thermal_slowdown",
        "hw_power_brake_slowdown",
        "sw_thermal_slowdown",
        "sync_boost",
        "applications_clocks_setting",
    ];
    for (flag, &col) in THROTTLE_NAMES.iter().zip(cols[10..17].iter()) {
        ensure!(
            !col.eq_ignore_ascii_case("active"),
            "GPU ZERO-THROTTLE REFUSAL: unapproved throttle flag `{flag}` is Active"
        );
    }
    Ok(GpuTelemetrySummary {
        name,
        enforced_power_w,
        max_power_w,
        pstate,
        gr_mhz,
        mem_mhz,
        reasons_mask,
    })
}

/// Fail fast at startup if `CUDA_DISABLE_PERF_BOOST` is set or if GPU telemetry shows
/// any unapproved power throttling or memory downclocking.
fn enforce_zero_throttle_boot() -> Result<GpuTelemetrySummary> {
    if let Some(val) = std::env::var_os("CUDA_DISABLE_PERF_BOOST") {
        bail!(
            "GPU ZERO-THROTTLE REFUSAL: CUDA_DISABLE_PERF_BOOST is set ({val:?}). \
             Zero power throttling or performance-boost disabling is approved; \
             launch via `env -u CUDA_DISABLE_PERF_BOOST`."
        );
    }
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,power.limit,power.max_limit,enforced.power.limit,pstate,clocks.mem,clocks.max.mem,clocks.gr,clocks.max.gr,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sync_boost,clocks_event_reasons.applications_clocks_setting",
            "--format=csv,noheader",
        ])
        .output()
        .context("failed to execute nvidia-smi for mandatory GPU zero-throttle gate")?;
    ensure!(
        out.status.success(),
        "nvidia-smi zero-throttle query exited {}: {}",
        out.status,
        String::from_utf8_lossy(&out.stderr).trim()
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let first_line = stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .context("nvidia-smi returned no GPU telemetry rows")?;
    validate_gpu_telemetry_csv(first_line)
}

/// Fail fast if any retired/fallback/suboptimal env variable conflicts with the single
/// optimized fused + DFlash2 + K8V4 + PLE-HMM + Wide-W 2048 path.
fn validate_single_path_env() -> Result<PathBuf> {
    for flag in RETIRED_ENV_FLAGS {
        if let Some(val) = std::env::var_os(flag) {
            bail!(
                "SINGLE-PATH REFUSAL: retired fallback env `{flag}` is set ({val:?}); \
                 unset `{flag}` — only the single optimized fused + DFlash2 + K8V4 + PLE-HMM + Wide-W 2048 path exists"
            );
        }
    }
    if env_flag_on("AKS_PLE_VRAM") {
        bail!(
            "SINGLE-PATH REFUSAL: AKS_PLE_VRAM is enabled; Vram PLE residency is deleted — \
             PLE-HMM in host RAM is mandatory"
        );
    }
    for flag in MANDATORY_ON_ENV_FLAGS {
        if let Ok(val) = std::env::var(flag) {
            ensure!(
                is_truthy_str(&val),
                "SINGLE-PATH REFUSAL: `{flag}={val:?}` disables a mandatory component of the single optimized path"
            );
        }
    }
    if let Ok(kv) = std::env::var("AKS_KV") {
        ensure!(
            kv.trim() == "k8v4",
            "SINGLE-PATH REFUSAL: AKS_KV={kv:?} refused (only `k8v4` exists; `f32` KV fallback is deleted)"
        );
    }
    if let Ok(chunk_s) = std::env::var("AKS_CHUNK") {
        let chunk: usize = chunk_s
            .trim()
            .parse()
            .with_context(|| format!("AKS_CHUNK must be integer {REQUIRED_WIDE_W_CHUNK}, got {chunk_s:?}"))?;
        ensure!(
            chunk == REQUIRED_WIDE_W_CHUNK,
            "SINGLE-PATH REFUSAL: AKS_CHUNK={chunk} refused (Wide-W {REQUIRED_WIDE_W_CHUNK} is mandatory; narrow-chunk fallback is deleted)"
        );
    }
    for (name, want) in [("AKS_KS_G", REQUIRED_MOE_KS_G), ("AKS_KS_D", REQUIRED_MOE_KS_D)] {
        if let Ok(raw) = std::env::var(name) {
            let v: i32 = raw
                .trim()
                .parse()
                .with_context(|| format!("{name} must be integer {want}, got {raw:?}"))?;
            ensure!(
                v == want,
                "SINGLE-PATH REFUSAL: {name}={v} refused (baked megakernel split-K requires {want})"
            );
        }
    }
    let n_sessions = aks_engine::engine_driver::configured_batch_size();
    ensure!(
        n_sessions <= aks_core::capacity::AGENTS_MAX as usize,
        "SINGLE-PATH REFUSAL: AKS_BATCH_SIZE={n_sessions} exceeds AGENTS_MAX ({})",
        aks_core::capacity::AGENTS_MAX
    );
    let drafter_path = aks_engine::dflash2_runtime::resolve_weights_path();
    ensure!(
        drafter_path.is_file(),
        "SINGLE-PATH REFUSAL: mandatory DFlash2 drafter weights not found at {} (no plain/non-spec fallback exists)",
        drafter_path.display()
    );
    Ok(drafter_path)
}

/// Pin canonical single-path env vars while single-threaded before spawning worker threads.
fn apply_single_path_env_defaults(c: &Config) {
    let pairs: [(&str, String); 15] = [
        ("AKS_FUSED", "1".to_string()),
        ("AKS_MEGA", "1".to_string()),
        ("AKS_MEGA_HEAD", "1".to_string()),
        ("AKS_QSA_KV", "1".to_string()),
        ("AKS_KV", "k8v4".to_string()),
        ("AKS_PLE_HMM", "1".to_string()),
        ("AKS_PLE_WARM", "sync".to_string()),
        ("AKS_PLE_RAW_PREFILL", "1".to_string()),
        ("AKS_CUBIN_FASTBOOT", "1".to_string()),
        ("AKS_SPEC", "1".to_string()),
        ("AKS_DFLASH2", "1".to_string()),
        ("AKS_CHUNK", REQUIRED_WIDE_W_CHUNK.to_string()),
        ("AKS_KS_G", REQUIRED_MOE_KS_G.to_string()),
        ("AKS_KS_D", REQUIRED_MOE_KS_D.to_string()),
        ("AKS_AGENTS", c.conversations.to_string()),
    ];
    for (key, val) in pairs {
        if std::env::var_os(key).is_none() {
            // SAFETY: invoked in `Cmd::Start` before any worker threads are spawned.
            unsafe {
                std::env::set_var(key, &val);
            }
        }
    }
}

/// Verify the `.aksie` container exists and satisfies the locked Wave-8 optimal schema:
/// native MXFP8 `lm_head`, native MXFP8 all 97 HC blocks (`>= 194` tensors), MXFP8 dense
/// trunk, and zero retired `mtp.*` tensors.
fn validate_optimal_container(path: &Path) -> Result<()> {
    ensure!(
        path.is_file(),
        "SINGLE-PATH REFUSAL: optimal weight container not found at {} (no legacy/HF fallback exists)",
        path.display()
    );
    let reader = aks_core::container::AksieReader::open(path)
        .with_context(|| format!("failed to read .aksie container header at {}", path.display()))?;
    let tensors = &reader.metadata.tensors;

    let lm = tensors
        .get("lm_head.weight")
        .context("container missing `lm_head.weight`")?;
    ensure!(
        lm.dtype == "F8_E4M3",
        "SINGLE-PATH REFUSAL: container {} has suboptimal lm_head.weight dtype={} (require F8_E4M3)",
        path.display(),
        lm.dtype
    );
    let lm_s = tensors
        .get("lm_head.weight_scale")
        .context("container missing `lm_head.weight_scale`")?;
    ensure!(
        lm_s.dtype == "U8",
        "SINGLE-PATH REFUSAL: container {} has invalid lm_head.weight_scale dtype={} (require U8)",
        path.display(),
        lm_s.dtype
    );

    let mut hc_count = 0usize;
    for (name, desc) in tensors {
        if name.starts_with("mtp.") {
            bail!(
                "SINGLE-PATH REFUSAL: container {} carries retired dead `mtp.*` tensor ({name}); repack with DevelopingDad-opt-v1 schema",
                path.display()
            );
        }
        if name.ends_with(".input_mix_weight_down.weight")
            || name.ends_with(".input_mix_weight_up.weight")
        {
            ensure!(
                desc.dtype == "F8_E4M3",
                "SINGLE-PATH REFUSAL: container {} has suboptimal HC weight {name} dtype={} (require F8_E4M3)",
                path.display(),
                desc.dtype
            );
            let scale_key = format!("{name}_scale");
            let sc = tensors.get(&scale_key).with_context(|| {
                format!("container {} missing HC scale tensor {scale_key}", path.display())
            })?;
            ensure!(
                sc.dtype == "U8",
                "SINGLE-PATH REFUSAL: container {} has invalid HC scale {scale_key} dtype={} (require U8)",
                path.display(),
                sc.dtype
            );
            hc_count += 1;
        }
        if name.ends_with(".linear_attn.in_proj_qkv.weight")
            || name.ends_with(".self_attn.q_proj.weight")
            || name.ends_with(".mlp.shared_expert.gate_proj.weight")
        {
            ensure!(
                desc.dtype == "F8_E4M3",
                "SINGLE-PATH REFUSAL: container {} has suboptimal trunk projection {name} dtype={} (require F8_E4M3)",
                path.display(),
                desc.dtype
            );
        }
    }
    ensure!(
        hc_count >= 194,
        "SINGLE-PATH REFUSAL: container {} has only {hc_count} HC input_mix_weight_{{down,up}} tensors (expected >= 194)",
        path.display()
    );
    Ok(())
}

/// Enforce the configured profile before boot; this is not the live allocation ledger.
fn admitted_start_plan(c: &Config) -> Result<aks_engine::Report> {
    let r = c.plan(&FLASH_NEXT);
    ensure!(
        r.fits && r.admitted == c.conversations,
        "configured profile admission REFUSED: requested {} agents, admitted {}, ceiling {}; \
         profile headroom {:.9} GB, reserve {:.9} GB",
        c.conversations,
        r.admitted,
        r.max_conversations,
        r.headroom_gib * 1.073_741_824,
        r.reserve_gb,
    );
    Ok(r)
}

fn gates_table(c: &Config) -> Vec<(String, String, bool)> {
    let r = c.plan(&FLASH_NEXT);
    let headroom_gb = r.headroom_gib * 1.073_741_824;
    vec![
        (
            "G2 GB/token".into(),
            format!("{:.3} (planner floor)", r.gb_per_token),
            r.gb_per_token <= 3.60,
        ),
        (
            "G3 decode no-spec".into(),
            format!(
                "{:.0} tok/s @ {:.0}% eff (planner floor)",
                r.tok_s_nospec,
                c.vram_efficiency * 100.0
            ),
            r.tok_s_nospec >= 480.0,
        ),
        (
            "G-CAP ceiling".into(),
            format!("{} agents · capacity::ceiling", r.max_conversations),
            r.max_conversations >= 1,
        ),
        (
            "G-CAP admitted".into(),
            format!(
                "{}/{} requested · {:.2} GB headroom, reserve {:.2} GB",
                r.admitted, c.conversations, headroom_gb, r.reserve_gb
            ),
            r.admitted == c.conversations && r.fits,
        ),
        (
            "G-PLE table in VRAM".into(),
            format!(
                "{} B (table {:.2} GB, {:?} HMM)",
                r.ple_vram_bytes,
                aks_core::PLE_TABLE_BYTES as f64 / 1e9,
                aks_core::capacity::PlePlacement::HostRam
            ),
            r.ple_vram_bytes == 0,
        ),
        (
            "G-CAP host ledger".into(),
            format!(
                "{:.2} GB of {:.0} GB · {:.2} GB free (min {:.0})",
                r.host_ram_gb,
                aks_core::capacity::HOST_RAM_BYTES as f64 / 1e9,
                aks_core::capacity::HOST_RAM_BYTES as f64 / 1e9 - r.host_ram_gb,
                aks_core::capacity::MIN_HOST_FREE_BYTES as f64 / 1e9,
            ),
            aks_core::capacity::HOST_RAM_BYTES as f64 / 1e9 - r.host_ram_gb
                >= aks_core::capacity::MIN_HOST_FREE_BYTES as f64 / 1e9,
        ),
        (
            "G5 agents resident".into(),
            format!(
                "{} @ {} ctx, {} KV ({} B/pos), DFlash2 + Wide-W {}",
                r.max_conversations,
                c.context_tokens,
                aks_core::capacity::KvLayout::K8V4.label(),
                r.kv_bytes_per_position,
                REQUIRED_WIDE_W_CHUNK
            ),
            r.max_conversations >= 1,
        ),
        (
            "G5 residency fits".into(),
            format!("{:.2}/{:.2} GiB, headroom {:.2}", r.used_gib, r.card_gib, r.headroom_gib),
            r.fits,
        ),
        (
            "Context window".into(),
            format!(
                "{} tokens (default {}, max {})",
                c.context_tokens,
                aks_core::yarn::DEFAULT_CONTEXT_LEN,
                aks_core::yarn::MAX_CONTEXT_LEN,
            ),
            c.context_tokens <= aks_core::yarn::Yarn::default().max_context(),
        ),
    ]
}

fn serving_block(c: &Config, r: &aks_engine::Report, fp: &aks_engine::Footprint) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "  serving: KV {} ({} B/pos) · DFlash2 · PLE {:?} (HMM) · Wide-W {} · {} agents x {} ctx\n",
        aks_core::capacity::KvLayout::K8V4.label(),
        r.kv_bytes_per_position,
        aks_core::capacity::PlePlacement::HostRam,
        REQUIRED_WIDE_W_CHUNK,
        c.conversations,
        c.context_tokens,
    ));
    s.push_str(&format!(
        "  capacity: ceiling {} · admitted {} · {:.2} GB used of {:.2} GB · headroom {:.2} GB · reserve {:.2} GB · host {:.2} GB\n",
        r.max_conversations,
        r.admitted,
        r.used_gib * 1.073_741_824,
        r.card_gib * 1.073_741_824,
        r.headroom_gib * 1.073_741_824,
        r.reserve_gb,
        r.host_ram_gb,
    ));
    s.push_str(&fp.render());
    s
}

fn refresh_host_ram_stats(st: &Stats) {
    if let Ok(mem) = aks_core::capacity::HostMemSnapshot::read_proc() {
        let gib = 2f64.powi(30);
        let unpinned_ple = aks_engine::engine_driver::ple_telemetry()
            .map(|p| p.ple_warm_shortfall_bytes)
            .unwrap_or(aks_core::PLE_TABLE_BYTES);
        st.set_ram_available_gib(mem.mem_available_bytes as f64 / gib);
        st.set_ram_eviction_safe_gib(mem.eviction_safe_available_bytes(unpinned_ple) as f64 / gib);
        st.set_swap_used_gib(mem.swap_used_bytes() as f64 / gib);
    }
}

fn seed_stats(st: &Stats, c: &Config, model: &str) {
    let r = c.plan(&FLASH_NEXT);
    st.set_model(model);
    st.set_enforced_context(c.context_tokens);
    st.set_device_window_positions(c.context_tokens);
    st.set_max_agents(r.max_conversations);
    st.set_gb_per_token(r.gb_per_token);
    st.set_vram_total_mib((r.card_gib * 1024.0) as u64);
    st.set_vram_used_mib((r.used_gib * 1024.0) as u64);
    st.set_ram_total_gib(aks_core::capacity::HOST_RAM_BYTES as f64 / 2f64.powi(30));
    st.set_ram_used_gib(r.host_ram_gb);
    refresh_host_ram_stats(st);
    let pages = (c.context_tokens as usize * c.conversations as usize).div_ceil(aks_engine::KV_PAGE_TOKENS);
    st.set_kv_pages_total(pages as u64);
    st.set_batch_stats(
        0,
        0,
        0,
        c.conversations
            .max(aks_engine::engine_driver::configured_batch_size() as u64),
    );
}

fn state_dir() -> Result<PathBuf> {
    let d = dirs_home().join(".local/state/aksie");
    std::fs::create_dir_all(&d).with_context(|| format!("creating state dir {}", d.display()))?;
    Ok(d)
}

fn dirs_home() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Plan {
            profile,
            agents,
            context,
            eff,
            json,
            prompt_file,
            model_file,
            census,
        } => {
            let c = config_for(&profile, agents, context, eff)?;
            let measured = match census.as_deref() {
                Some(p) => Some(
                    aks_core::capacity::Census::from_container(Path::new(p), &FLASH_NEXT)
                        .with_context(|| format!("measure the upload census from {p}"))?,
                ),
                None => None,
            };
            let (r, fp) = match measured.as_ref() {
                Some(m) => (
                    c.plan_with_census(&FLASH_NEXT, m),
                    c.footprint_with_census(&FLASH_NEXT, m),
                ),
                None => (c.plan(&FLASH_NEXT), c.footprint(&FLASH_NEXT)),
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
                return Ok(());
            }
            println!(
                "profile {}: KV {} pool, PLE {:?} (HMM), DFlash2, Wide-W {}, {} agents x {}",
                profile,
                aks_core::capacity::KvLayout::K8V4.label(),
                aks_core::capacity::PlePlacement::HostRam,
                REQUIRED_WIDE_W_CHUNK,
                c.conversations,
                c.context_tokens
            );
            if let Some(m) = measured.as_ref() {
                println!(
                    "  census measured from {}: experts {:.3} + dense LM {:.3} + lm_head {:.3} + PLE projs {:.3} = {:.3} GB non-PLE; table {:.3} GB {:?}",
                    census.as_deref().unwrap_or("?"),
                    m.experts as f64 / 1e9,
                    m.dense_lm as f64 / 1e9,
                    m.lm_head as f64 / 1e9,
                    m.ple_projs as f64 / 1e9,
                    m.non_ple_bytes() as f64 / 1e9,
                    m.ple_table as f64 / 1e9,
                    aks_core::capacity::PlePlacement::HostRam,
                );
            }
            for (gate, note, pass) in gates_table(&c) {
                let mark = if pass { "\x1b[32m+\x1b[0m" } else { "\x1b[33mo\x1b[0m" };
                println!("  [{mark}] {:20} {}", gate, note);
            }
            print!("{}", serving_block(&c, &r, &fp));
            if let (Some(pf), Some(mf)) = (prompt_file.as_deref(), model_file.as_deref()) {
                let body = std::fs::read_to_string(pf)?;
                let t0 = std::time::Instant::now();
                let b = if mf.ends_with(".json") {
                    aks_core::bpe::Bpe::from_tokenizer_json(Path::new(mf))?
                } else {
                    let a = aks_core::gguf::probe_path(Path::new(mf), 64 << 20)?;
                    aks_core::bpe::Bpe::from_artifact(&a)?
                };
                let load_ms = t0.elapsed().as_secs_f64() * 1e3;
                let pr = aks_core::prompt::Prompt::from_openai_json(&body, 16, 2)?;
                let rendered = aks_core::chat::render(
                    &pr.messages,
                    &aks_core::chat::RenderOpts::default(),
                )?;
                let n = b.count(&rendered)?;
                let expand: usize = pr.per_image_tokens.iter().map(|t| *t as usize - 1).sum();
                println!(
                    "  prompt {pf} · tokenizer {} tokens (pre={}, loaded {:.0} ms)",
                    b.vocab_len(),
                    b.pre,
                    load_ms
                );
                println!(
                    "    rendered {} tokens + visual expansion {} = sequence {}",
                    n,
                    expand,
                    n + expand
                );
                println!(
                    "    text {} · per-image {:?} · dims {:?} · context {} · fits {}",
                    n + expand - pr.image_tokens() as usize,
                    pr.per_image_tokens,
                    pr.per_image_dims,
                    c.context_tokens,
                    (n + expand) as u64 <= c.context_tokens
                );
            } else if prompt_file.is_some() {
                println!("  --prompt-file needs --model-file for an exact count");
            }
            Ok(())
        }
        Cmd::Start {
            host,
            port,
            model,
            profile,
            agents,
            context,
            headless,
            model_file,
            container,
            vision,
            mmproj,
        } => {
            // 1. Fail fast on CUDA_DISABLE_PERF_BOOST or any unapproved GPU throttling.
            let gpu = enforce_zero_throttle_boot()?;
            println!(
                "  gpu gate: PASS · {} · power {:.0}/{:.0} W · {} · SM {} MHz · MEM {} MHz · reasons=0x{:x}",
                gpu.name,
                gpu.enforced_power_w,
                gpu.max_power_w,
                gpu.pstate,
                gpu.gr_mhz,
                gpu.mem_mhz,
                gpu.reasons_mask
            );

            // 2. Enforce single serving profile, admission budget, env invariants, and optimal container.
            let c = config_for(&profile, agents, context, None)?;
            let r = admitted_start_plan(&c)?;
            let drafter_path = validate_single_path_env()?;
            apply_single_path_env_defaults(&c);

            let target_model = container
                .as_deref()
                .map(PathBuf::from)
                .unwrap_or_else(optimal_container_path);
            validate_optimal_container(&target_model)?;

            println!("  engine: single-path fused + DFlash2 + K8V4 + PLE-HMM + Wide-W {REQUIRED_WIDE_W_CHUNK}");
            println!("{}", aks_engine::fused_profile::banner());
            println!("  drafter weights: {}", drafter_path.display());

            let st = Stats::new();
            seed_stats(&st, &c, &model);
            let addr = format!("{host}:{port}");

            let tok = {
                let t0 = std::time::Instant::now();
                let default_hf = std::env::var_os("HOME")
                    .map(|h| {
                        PathBuf::from(h).join(
                            "model-weights/AKS-inference-engine/DevelopingDad-NVFP4-Abliterated/tokenizer.json",
                        )
                    })
                    .unwrap_or_else(|| {
                        PathBuf::from(
                            "model-weights/AKS-inference-engine/DevelopingDad-NVFP4-Abliterated/tokenizer.json",
                        )
                    });
                let tok_path = model_file
                    .as_deref()
                    .map(PathBuf::from)
                    .unwrap_or(default_hf);
                ensure!(
                    tok_path.is_file(),
                    "SINGLE-PATH REFUSAL: checkpoint tokenizer not found at {}",
                    tok_path.display()
                );
                let b = if tok_path.to_string_lossy().ends_with(".json") {
                    aks_core::bpe::Bpe::from_tokenizer_json(&tok_path)
                        .with_context(|| format!("failed to load tokenizer JSON {}", tok_path.display()))?
                } else {
                    let a = aks_core::gguf::probe_path(&tok_path, 64 << 20)
                        .with_context(|| format!("failed to probe GGUF tokenizer {}", tok_path.display()))?;
                    aks_core::bpe::Bpe::from_artifact(&a)
                        .with_context(|| format!("failed to build BPE tokenizer from {}", tok_path.display()))?
                };
                println!(
                    "  tokenizer: {} tokens ({}) · loaded in {:.0} ms",
                    b.vocab_len(),
                    tok_path.display(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Some(std::sync::Arc::new(b))
            };
            st.set_tokenizer_exact(true);

            let vision_driver = if vision || mmproj.is_some() {
                let mm_path = mmproj
                    .as_deref()
                    .context("vision requires explicit --mmproj <GGUF>")?;
                let exe_path = std::env::var_os("AKS_VISION_BIN").map(PathBuf::from).unwrap_or_else(|| {
                    std::env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join("aks-infra/aks-inference/bin/aks-vision"))
                        .unwrap_or_else(|| PathBuf::from("bin/aks-vision"))
                });
                let mod_path = model_file
                    .as_deref()
                    .context("vision requires explicit --model-file <GGUF>")?;
                let vd = aks_engine::vision_driver::VisionDriver::start(
                    &exe_path,
                    Path::new(mm_path),
                    Path::new(mod_path),
                    1024,
                )
                .with_context(|| format!("vision: failed to start GPU vision driver (mmproj={mm_path})"))?;
                println!("  vision: GPU driver started (mmproj: {mm_path}, dim: {})", vd.dim());
                Some(std::sync::Arc::new(vd))
            } else {
                None
            };

            println!(
                "  engine: starting fused Blackwell sm_120a generator ({})...",
                target_model.display()
            );
            let eng = aks_engine::engine_driver::EngineDriver::start_native(
                &target_model,
                c.context_tokens as usize,
            )
            .with_context(|| {
                "SINGLE-PATH REFUSAL: fused native generator failed to boot (zero fallback path exists)"
            })?;
            println!(
                "  engine: fused Blackwell sm_120a generator online (ctx: {})",
                eng.max_context
            );
            st.set_enforced_context(eng.max_context as u64);
            st.set_device_window_positions(eng.max_context as u64);
            if let Some(b) = aks_engine::native_engine::published_admit_budget() {
                st.set_max_agents(b.admitted);
            }
            refresh_host_ram_stats(&st);
            st.set_batch_stats(
                eng.batch_count() as u64,
                eng.batched_requests() as u64,
                eng.batched_tokens(),
                c.conversations.max(eng.batch_config_size() as u64),
            );
            let engine_driver = Some(std::sync::Arc::new(eng));

            let (bound, _h) = server::spawn(&addr, st.clone(), tok, vision_driver, engine_driver)?;
            let dir = state_dir()?;
            std::fs::write(dir.join("aksie.pid"), format!("{}\n", std::process::id()))?;
            if !headless {
                print!("\x1b[2J\x1b[H");
            }
            let fp = c.footprint(&FLASH_NEXT);
            println!(
                "aksie serving {host}:{bound} · model {} · ctx {} · KV {} · PLE {:?} (HMM) · Wide-W {} · agents {} · ceiling {} · admitted {}",
                model,
                c.context_tokens,
                aks_core::capacity::KvLayout::K8V4.label(),
                aks_core::capacity::PlePlacement::HostRam,
                REQUIRED_WIDE_W_CHUNK,
                c.conversations,
                r.max_conversations,
                r.admitted,
            );
            print!("{}", serving_block(&c, &r, &fp));
            println!(
                "\x1b[32m  Resident Blackwell fused+DFlash2 generator online on port {bound} ({} context enforced)\x1b[0m",
                c.context_tokens
            );
            loop {
                if !headless {
                    print!("\x1b[H\x1b[2J{}", st.panel());
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                }
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
        }
        Cmd::Status { url, json } => {
            let (status, _, body) = server::http_get(&url, "/stats")?;
            if status != 200 {
                bail!("{url}/stats -> HTTP {status}");
            }
            let v: serde_json::Value = serde_json::from_str(&body)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&v)?);
            } else {
                print!("{}", Stats::render_panel(&v));
            }
            Ok(())
        }
        Cmd::Stop => {
            let dir = state_dir()?;
            let pf = dir.join("aksie.pid");
            if !pf.exists() {
                println!("no pidfile at {} — nothing started by aksie", pf.display());
                return Ok(());
            }
            let pid = std::fs::read_to_string(&pf)?.trim().to_string();
            let status = std::process::Command::new("kill").arg(&pid).status();
            std::fs::remove_file(&pf).ok();
            match status {
                Ok(s) if s.success() => println!("stopped aksie (pid {pid})"),
                _ => println!("kill {pid} reported non-zero"),
            }
            Ok(())
        }
        Cmd::Bench { args } => {
            let status = std::process::Command::new(
                std::env::current_exe()?
                    .parent()
                    .unwrap()
                    .join("aks-bench"),
            )
            .args(args)
            .status()
            .context("run aks-bench")?;
            if !status.success() {
                std::process::exit(status.code().unwrap_or(1));
            }
            Ok(())
        }
        Cmd::Pack { src, out } => {
            aks_engine::pack::pack_model(&src, &out)?;
            Ok(())
        }
    }
}
