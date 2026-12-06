//! Canonical registry of Lean 4 verified GPU proof modules (`oxide-proofs-preview`).
//!
//! Each proof binary in `rustgpu/src/bin/prove_<track>.rs` includes its own module via
//! `#[path = "../verified/<track>.rs"] mod <track>;` so individual tracks compile and
//! discharge Lean 4 proofs in isolation (~2s) without colliding on `aks_rustgpu.ptx`.

pub mod smoke;
pub mod hc_trunk;
pub mod moe_tma_ring;
pub mod qsa_sparse;
pub mod dflash2_draft;
pub mod gdn_stage;
pub mod qsa_prep_out;
pub mod moe_router_sh;
pub mod ple_stage;
pub mod sample_leaf;
pub mod fused_core;
