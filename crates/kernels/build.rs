// Build the real K1 cubin from k1_gather.cu with nvcc (sm_120a), and record the
// ptxas/SASS evidence next to it. The crate's k1_status() reads this file — no
// hardcoded self-reports.

use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

const NVCC: &str = "/opt/cuda/bin/nvcc";
const CUOBJDUMP: &str = "/opt/cuda/bin/cuobjdump";

/// Number immediately preceding `label` in the ptxas report ("Used 32 registers,"
/// / "0 bytes spill stores" / "5760 bytes smem"). Panics if absent: a changed
/// report format must break the build loudly, not silently report 0.
fn num_before(report: &str, label: &str) -> u32 {
    let idx = report
        .find(label)
        .unwrap_or_else(|| panic!("ptxas report has no {label:?}:\n{report}"));
    let head = report[..idx].trim_end();
    let digits: String = head
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits
        .parse()
        .unwrap_or_else(|_| panic!("no number before {label:?} in:\n{report}"))
}

fn main() {
    println!("cargo:rerun-if-changed=src/k1_gather.cu");
    println!("cargo:rerun-if-changed=src/mma_sm120.cuh");
    println!("cargo:rerun-if-changed=src/native_primitives.cuh");
    println!("cargo:rerun-if-changed=build.rs");
    let out = env::var("OUT_DIR").expect("OUT_DIR");
    let meta_path = format!("{out}/k1_meta.txt");
    let cubin = format!("{out}/k1.cubin");

    if !Path::new(NVCC).exists() {
        // The crate includes these unconditionally; keep the includes resolvable.
        fs::write(&cubin, []).expect("write empty cubin");
        fs::write(format!("{out}/k1_ptxas.txt"), "nvcc missing at build time\n").expect("write");
        fs::write(
            &meta_path,
            "built=0 reason=nvcc-missing regs=0 spills=0 stack=0 smem=0 sass_qmma=0 sass_omma=0\n",
        )
        .expect("write meta");
        println!("cargo:warning=nvcc missing at {NVCC}: K1 cubin not built");
        return;
    }

    let cc = Command::new(NVCC)
        .args([
            "-cubin",
            "-arch=compute_120a",
            "-code=sm_120a",
            "-Xptxas", "-v",
            "-I",
            "src",
            "-o",
            &cubin,
            "src/k1_gather.cu",
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run nvcc");

    let stderr = String::from_utf8_lossy(&cc.stderr).to_string();
    let stdout = String::from_utf8_lossy(&cc.stdout).to_string();
    if !cc.status.success() {
        eprintln!("nvcc failed:\n{stdout}\n{stderr}");
        panic!("nvcc compile of k1_gather.cu failed");
    }
    fs::write(format!("{out}/k1_ptxas.txt"), format!("{stdout}\n{stderr}")).expect("write report");

    let regs = num_before(&stderr, " registers");
    let spills = num_before(&stderr, " bytes spill stores");
    let stack = num_before(&stderr, " bytes stack frame");
    let smem = num_before(&stderr, " bytes gmem");

    let sass = Command::new(CUOBJDUMP)
        .args(["-sass", &cubin])
        .output()
        .expect("run cuobjdump");
    if !sass.status.success() {
        eprintln!("cuobjdump failed:\n{}", String::from_utf8_lossy(&sass.stderr));
        panic!("cuobjdump on k1.cubin failed");
    }
    let sass_text = String::from_utf8_lossy(&sass.stdout).to_string();
    let qmma = sass_text.matches("QMMA").count();
    let omma = sass_text.matches("OMMA").count();
    fs::write(format!("{out}/k1.sass"), &sass_text).expect("write sass");

    fs::write(
        &meta_path,
        format!("built=1 regs={regs} spills={spills} stack={stack} smem={smem} sass_qmma={qmma} sass_omma={omma}\n"),
    )
    .expect("write meta");
}