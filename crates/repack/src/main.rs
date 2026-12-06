//! `aks-repack` — streaming `.aksie -> .aksie` repacker and strict Wave-8 schema validator.
//!
//! Single optimized path ONLY:
//! - `opt-aksie`: streams `DevelopingDad-plan11-pristine.aksie` -> `DevelopingDad-opt-v1.aksie`
//!   with bounded (`<= 256 MiB`) host RSS, repacking `lm_head.weight` and all 97 HC
//!   `input_mix_weight_{down,up}` tensors from `BF16` to native `MXFP8` (`F8_E4M3` + `U8`
//!   `UE8M0/32`), enforcing native `MXFP8` dense trunk (`trunk_nvfp4 = false`), passing
//!   routed MoE experts (`NVFP4_TILED`/`E4M3_TILED`), PLE n-gram shards, embeddings, norms,
//!   and vision weights through bit-identical, and dropping dead `mtp.*` tensors.
//! - `verify-aksie`: header-only strict Wave-8 container schema gate.

use aks_repack::{
    DEFAULT_OUT_AKSIE, DEFAULT_SRC_AKSIE, repack_aksie_opt_v1, verify_opt_v1_container,
};
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "aks-repack",
    version,
    about = "AKS Wave-8 streaming .aksie repacker and single-path schema verifier"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Stream-repack an .aksie container into the locked Wave-8 optimal schema
    /// (native MXFP8 lm_head + 97 HC mixers + MXFP8 dense trunk, zero mtp.*).
    OptAksie {
        /// Source .aksie container (never modified in-place).
        #[arg(long, default_value = DEFAULT_SRC_AKSIE)]
        src: PathBuf,
        /// Destination .aksie container (written atomically via temp file + verified).
        #[arg(long, default_value = DEFAULT_OUT_AKSIE)]
        out: PathBuf,
        /// Optional metadata `model_name` override (defaults to preserving source `model_name`).
        #[arg(long)]
        model_name: Option<String>,
    },
    /// Verify an .aksie container header against the strict Wave-8 single-path schema.
    VerifyAksie {
        /// Path to the .aksie container to validate.
        #[arg(default_value = DEFAULT_OUT_AKSIE)]
        path: PathBuf,
        /// Emit machine-readable JSON output.
        #[arg(long)]
        json: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::OptAksie {
            src,
            out,
            model_name,
        } => {
            println!(
                "Streaming repack: {} -> {}",
                src.display(),
                out.display()
            );
            let s = repack_aksie_opt_v1(&src, &out, model_name.as_deref())?;
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            println!(
                "SUCCESS: {} ({:.2} GiB, {} tensors) -> {} ({:.2} GiB, {} tensors) in {:.1}s ({:.2} GB/s)",
                src.display(),
                gib(s.src_file_bytes),
                s.src_tensors,
                out.display(),
                gib(s.out_file_bytes),
                s.out_tensors,
                s.elapsed_secs,
                (s.src_file_bytes as f64 / 1e9) / s.elapsed_secs.max(1e-6),
            );
            if let Some(m) = s.head_metrics {
                println!(
                    "  lm_head MXFP8 : quantized={} cos={:.6} rms_rel={:.4} snr={:.2} dB",
                    s.quantized_head,
                    m.cosine(),
                    m.rms_rel(),
                    m.snr_db()
                );
            } else {
                println!("  lm_head MXFP8 : already native F8_E4M3 (pass-through verified)");
            }
            if s.quantized_hc > 0 {
                println!(
                    "  HC MXFP8      : quantized={} tensors (97 mixers) worst_cos={:.6} ({}) worst_rms_rel={:.4}",
                    s.quantized_hc, s.hc_worst_cosine, s.hc_worst_name, s.hc_worst_rms_rel
                );
            } else {
                println!(
                    "  HC MXFP8      : {} mixers already native F8_E4M3 (pass-through verified)",
                    s.audit.hc_mixers_fp8
                );
            }
            println!(
                "  trunk MXFP8   : {} weights verified (trunk_nvfp4=false)",
                s.audit.trunk_mxfp8_weights
            );
            println!(
                "  pass-through  : {} tensors (routed_experts={}, ple_shards={})",
                s.passthrough_tensors, s.audit.routed_expert_tiled, s.audit.ple_ngram_shards
            );
            println!(
                "  dropped mtp.* : {} tensors ({:.3} GB reclaimed)",
                s.dropped_mtp_tensors,
                s.dropped_mtp_bytes as f64 / 1e9
            );
            Ok(())
        }
        Cmd::VerifyAksie { path, json } => {
            let a = verify_opt_v1_container(&path)?;
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "path": path,
                        "model_name": a.model_name,
                        "arch": a.arch,
                        "file_bytes": a.file_bytes,
                        "tensor_count": a.tensor_count,
                        "head_fp8": a.head_fp8,
                        "hc_fp8": true,
                        "hc_mixers_fp8": a.hc_mixers_fp8,
                        "trunk_nvfp4": false,
                        "trunk_mxfp8_weights": a.trunk_mxfp8_weights,
                        "routed_expert_tiled": a.routed_expert_tiled,
                        "ple_ngram_shards": a.ple_ngram_shards,
                        "mtp_tensors": a.mtp_tensors,
                    })
                );
            } else {
                println!(
                    "OK: {} (arch={}, model={}, {:.2} GiB, {} tensors)",
                    path.display(),
                    a.arch,
                    a.model_name,
                    a.file_bytes as f64 / (1u64 << 30) as f64,
                    a.tensor_count,
                );
                println!(
                    "  head_fp8={} hc_fp8=true ({} mixers) trunk_nvfp4=false ({} MXFP8 weights) experts={} ple_shards={} mtp={}",
                    a.head_fp8,
                    a.hc_mixers_fp8,
                    a.trunk_mxfp8_weights,
                    a.routed_expert_tiled,
                    a.ple_ngram_shards,
                    a.mtp_tensors
                );
            }
            Ok(())
        }
    }
}
