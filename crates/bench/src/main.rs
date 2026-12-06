//! aks-bench — single-path serving budget and `.aksie` container contract inspector.

use aks_core::FLASH_NEXT;
use aks_core::container::AksieReader;
use aks_engine::{Config, TRUNK_GB};
use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const EXPECTED_HC_WEIGHTS: usize = 194; // 97 HyperConnection pairs (down + up)
const EXPECTED_TRUNK_WEIGHTS: usize = 300; // 48*3 shared_expert + 12*4 QSA + 36*3 GDN

#[derive(Parser)]
#[command(
    name = "aks-bench",
    about = "AKS single-path serving budget and .aksie container inspector"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print canonical single-path serving geometry and VRAM/RAM budget
    Budget,
    /// Inspect an `.aksie` container header and verify the Wave-8 single-path MXFP8 contract
    Inspect {
        /// Path to the `.aksie` container file
        path: PathBuf,
        /// Exit non-zero if the container violates the Wave-8 single-path contract
        #[arg(long)]
        strict: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Budget => {
            cmd_budget();
            Ok(())
        }
        Cmd::Inspect { path, strict } => cmd_inspect(&path, strict),
    }
}

fn cmd_budget() {
    let g = FLASH_NEXT;
    let c = Config::serving();
    let r = c.plan(&g);
    let fit_status = if r.fits { "FITS" } else { "DOES NOT FIT" };

    println!(
        "geometry: hidden={} vocab={} layers={} (gdn={} qsa={}) experts={}/{} native_ctx={}",
        g.hidden,
        g.vocab,
        g.layers,
        g.gdn_layers,
        g.qsa_layers,
        g.experts_per_tok,
        g.experts,
        g.max_native_context,
    );
    println!(
        "serving (single-path K8V4 + PLE HostRam/HMM + Wide-W 2048 + DFlash2):\n  \
         used {:.2}/{:.2} GiB | headroom {:.2} GiB (reserve {:.2} GB) | host RAM {:.2} GB | {fit_status}\n  \
         ceiling {} agents (admitted {}) | KV {} B/pos | PLE VRAM {} B\n  \
         trunk {TRUNK_GB:.5} GB/tok | planner floor {:.3} GB/tok | {:.0} tok/s no-spec",
        r.used_gib,
        r.card_gib,
        r.headroom_gib,
        r.reserve_gb,
        r.host_ram_gb,
        r.max_conversations,
        r.admitted,
        r.kv_bytes_per_position,
        r.ple_vram_bytes,
        r.gb_per_token,
        r.tok_s_nospec,
    );
}

fn is_dense_trunk_weight(name: &str) -> bool {
    name.starts_with("model.language_model.layers.")
        && (name.ends_with(".mlp.shared_expert.gate_proj.weight")
            || name.ends_with(".mlp.shared_expert.up_proj.weight")
            || name.ends_with(".mlp.shared_expert.down_proj.weight")
            || name.ends_with(".self_attn.q_proj.weight")
            || name.ends_with(".self_attn.k_proj.weight")
            || name.ends_with(".self_attn.v_proj.weight")
            || name.ends_with(".self_attn.o_proj.weight")
            || name.ends_with(".linear_attn.in_proj_qkv.weight")
            || name.ends_with(".linear_attn.in_proj_z.weight")
            || name.ends_with(".linear_attn.out_proj.weight"))
}

fn is_hc_mix_weight(name: &str) -> bool {
    name.starts_with("model.language_model.")
        && (name.ends_with(".input_mix_weight_down.weight")
            || name.ends_with(".input_mix_weight_up.weight"))
}

fn cmd_inspect(path: &Path, strict: bool) -> Result<()> {
    let reader = AksieReader::open(path)?;
    let meta = &reader.metadata;

    let head_dtype = meta
        .tensors
        .get("lm_head.weight")
        .map_or("<missing>", |t| t.dtype.as_str());
    let head_has_scale = meta.tensors.contains_key("lm_head.weight_scale");
    let head_fp8 = head_dtype == "F8_E4M3" && head_has_scale;

    let mut hc_total = 0usize;
    let mut hc_fp8_count = 0usize;
    let mut trunk_total = 0usize;
    let mut trunk_fp8_count = 0usize;
    let mut mtp_count = 0usize;
    let mut by_dtype: BTreeMap<&str, (usize, u64)> = BTreeMap::new();

    for (name, desc) in &meta.tensors {
        let entry = by_dtype.entry(desc.dtype.as_str()).or_default();
        entry.0 += 1;
        entry.1 += desc.size;

        if name.starts_with("mtp.") {
            mtp_count += 1;
            continue;
        }
        if is_hc_mix_weight(name) {
            hc_total += 1;
            let scale_name = format!("{name}_scale");
            if desc.dtype == "F8_E4M3" && meta.tensors.contains_key(&scale_name) {
                hc_fp8_count += 1;
            }
        } else if is_dense_trunk_weight(name) {
            trunk_total += 1;
            let scale_name = format!("{name}_scale");
            if desc.dtype == "F8_E4M3" && meta.tensors.contains_key(&scale_name) {
                trunk_fp8_count += 1;
            }
        }
    }

    let hc_fp8 = hc_total >= EXPECTED_HC_WEIGHTS && hc_fp8_count == hc_total;
    let trunk_mxfp8 = trunk_total >= EXPECTED_TRUNK_WEIGHTS && trunk_fp8_count == trunk_total;
    let contract_status = if head_fp8 && hc_fp8 && trunk_mxfp8 && mtp_count == 0 {
        "PASS"
    } else {
        "FAIL"
    };

    println!("container: {}", path.display());
    println!(
        "metadata : model={} arch={} layers={} experts={}/{} hidden={} vocab={} tensors={}",
        meta.model_name,
        meta.arch,
        meta.num_layers,
        meta.num_experts_per_tok,
        meta.num_experts,
        meta.hidden_size,
        meta.vocab_size,
        meta.tensors.len(),
    );
    println!(
        "contract : head_fp8={head_fp8} (lm_head={head_dtype} scale={head_has_scale}) | \
         hc_fp8={hc_fp8} ({hc_fp8_count}/{hc_total}) | \
         trunk_mxfp8={trunk_mxfp8} ({trunk_fp8_count}/{trunk_total}) | \
         mtp_tensors={mtp_count} -> {contract_status}",
    );
    for (dtype, (count, bytes)) in by_dtype {
        println!(
            "  {dtype:<14} {count:>7} tensors  {:>8.3} GB",
            bytes as f64 / 1e9,
        );
    }

    if strict {
        ensure!(
            head_fp8,
            "lm_head.weight must be native MXFP8 (F8_E4M3 + lm_head.weight_scale), got dtype={head_dtype} scale={head_has_scale}"
        );
        ensure!(
            hc_fp8,
            "all {EXPECTED_HC_WEIGHTS} HyperConnection input_mix_weight_{{down,up}} weights must be native MXFP8 with scales, got {hc_fp8_count}/{hc_total}"
        );
        ensure!(
            trunk_mxfp8,
            "all {EXPECTED_TRUNK_WEIGHTS} dense trunk projections must be native MXFP8 with scales, got {trunk_fp8_count}/{trunk_total}"
        );
        ensure!(
            mtp_count == 0,
            "container still carries {mtp_count} retired mtp.* tensors"
        );
    }
    Ok(())
}
