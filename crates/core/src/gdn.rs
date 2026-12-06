//! Gated DeltaNet (GDN) — the recurrent half of Qwen3.8-Flash-Next (C3), as an f32 reference
//! so the numerics are pinned before the CUDA kernel exists.
//!
//! THE AUTHORITY is the engine being replaced: `AKS-inference-engine/Strata/include/strata/kernels/
//! fused_gdn.hpp` (MIT) states the contract verbatim:
//!
//! ```text
//!   S <- g*S + k (beta (v - g*S^T k))^T     g = exp(gate[head]), per value head;
//!                                            q/k shared by h_v / h_k heads
//!   o  = (S^T q) / sqrt(128)
//!   y  = rmsnorm(o) * gamma * sigmoid(z)
//!   gate = softplus(alpha + dt) * ssm_a,   beta = sigmoid(beta)
//!   conv: 4-tap causal conv + SiLU, then L2-normalise each of the first qk_heads
//!         128-channel heads (q then k):  h = x / sqrt(sum(x^2) + eps)
//! ```
//!
//! Two facts this corrects in my first attempt, both from that source: the state is applied
//! as **S^T** (the kernel's `kv` is `Σ_row S[row][col]·k[row]`, stored `[row][head][col]`),
//! and the **output gate is sigmoid for Flash-Next** — `fused_gdn_step_norm_silu` exists for
//! Qwen3.6 (qwen35moe). A reference written with S and with SiLU passes every self-consistency
//! test and fails bit-parity (G6), which is why the citation is here.
//!
//! Measured geometry (`qwen4exp.ssm.*`): `state_size = 128`, `group_count = 16`,
//! `time_step_rank = 48`, `inner_size = 6144`, `conv_kernel = 4`, 36 GDN layers — the
//! 54 MiB/conversation BF16 state term (`Geometry::gdn_state_bytes`).

use crate::Geometry;

pub const STATE_SIDE: usize = 128;
pub const CONV_KERNEL: usize = 4;

/// The output gate. Flash-Next uses Sigmoid; Qwen3.6 (qwen35moe) uses SiLU. The engine
/// instantiates the same kernel twice, so the reference does too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    Sigmoid,
    Silu,
}

impl Gate {
    pub fn apply(self, z: f32) -> f32 {
        match self {
            Gate::Sigmoid => 1.0 / (1.0 + (-z).exp()),
            Gate::Silu => z / (1.0 + (-z).exp()),
        }
    }
}

/// `log1p(exp(x))`, stable at both ends.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0f32 + x.exp()).ln()
    }
}

/// One head's state, `S[row][col]` row-major. The engine stores `[row][head][col]`; this
/// reference keeps one matrix per head, and the CUDA port documents its own layout.
#[derive(Debug, Clone, PartialEq)]
pub struct HeadState {
    pub dim: usize,
    pub s: Vec<f32>,
}

impl HeadState {
    pub fn zeros(dim: usize) -> Self {
        HeadState { dim, s: vec![0.0; dim * dim] }
    }
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.s[r * self.dim + c]
    }
    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f32) {
        let d = self.dim;
        self.s[r * d + c] = v;
    }
    /// `y[col] = Σ_row S[row][col] · x[row]` — **S transpose times x**, the form the kernel
    /// uses for both `kv` and the readout.
    pub fn matvec_t(&self, x: &[f32]) -> Vec<f32> {
        let d = self.dim;
        assert_eq!(x.len(), d, "matvec_t input");
        let mut y = vec![0.0f32; d];
        for r in 0..d {
            let xr = x[r];
            if xr == 0.0 {
                continue;
            }
            let row = &self.s[r * d..(r + 1) * d];
            for (acc, &v) in y.iter_mut().zip(row.iter()) {
                *acc += xr * v;
            }
        }
        y
    }
    /// `S <- g*S + outer(k, delta)`.
    pub fn update(&mut self, g: f32, k: &[f32], delta: &[f32]) {
        let d = self.dim;
        for (r, &kr) in k.iter().enumerate().take(d) {
            for (c, &dc) in delta.iter().enumerate().take(d) {
                let v = self.get(r, c) * g + kr * dc;
                self.set(r, c, v);
            }
        }
    }
    pub fn nbytes(&self) -> usize {
        self.s.len() * 4
    }
}

/// 4-tap causal conv + SiLU per channel, with the ring of the previous 3 inputs.
/// Tap order is a contract with the CUDA port: `w[c*K + j]` weights `hist[j]` for j < K-1
/// (j = 0 the OLDEST stored input) and `w[c*K + K-1]` weights the current sample.
#[derive(Debug, Clone)]
pub struct ShortConv {
    pub dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub hist: Vec<f32>,
    pub filled: usize,
}

impl ShortConv {
    pub fn new(dim: usize, w: Vec<f32>, b: Vec<f32>) -> Self {
        assert_eq!(w.len(), dim * CONV_KERNEL, "conv weight shape");
        assert_eq!(b.len(), dim, "conv bias shape");
        ShortConv { dim, w, b, hist: vec![0.0; dim * (CONV_KERNEL - 1)], filled: 0 }
    }
    pub fn step(&mut self, x: &[f32]) -> Vec<f32> {
        let d = self.dim;
        let k = CONV_KERNEL;
        assert_eq!(x.len(), d, "conv input width");
        let mut out = vec![0.0f32; d];
        for c in 0..d {
            let mut acc = self.b[c];
            for j in 0..(k - 1) {
                acc += self.hist[j * d + c] * self.w[c * k + j];
            }
            acc += x[c] * self.w[c * k + (k - 1)];
            out[c] = acc / (1.0 + (-acc).exp()); // SiLU, as the kernel does
        }
        for row in 0..(k - 2) {
            self.hist.copy_within((row + 1) * d..(row + 2) * d, row * d);
        }
        let last = (k - 2) * d;
        self.hist[last..last + d].copy_from_slice(x);
        self.filled += 1;
        out
    }
}

/// `h = x / sqrt(Σx² + eps)` per 128-channel head — applied to q and k only (the `l2_norm`
/// the conv launch fuses; it is L2, not RMS-with-weight).
pub fn l2_normalize_heads(x: &[f32], heads: usize, eps: f32) -> Vec<f32> {
    let d = STATE_SIDE;
    assert_eq!(x.len(), heads * d, "l2 head width");
    let mut out = vec![0.0f32; x.len()];
    for h in 0..heads {
        let src = &x[h * d..(h + 1) * d];
        let sum: f32 = src.iter().map(|v| v * v).sum();
        let scale = 1.0 / (sum + eps).sqrt();
        for (o, &v) in out[h * d..(h + 1) * d].iter_mut().zip(src.iter()) {
            *o = v * scale;
        }
    }
    out
}

/// Per value head: the scalars the layer reads (alpha/beta projections and `ssm_a`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HeadScalars {
    /// `ssm_a[row]` — negative in a trained model.
    pub ssm_a: f32,
    /// the alpha projection's value for this head
    pub alpha: f32,
    /// the raw beta projection (sigmoid applied here)
    pub b: f32,
}

impl HeadScalars {
    /// `gate = softplus(alpha + dt) * ssm_a`, `g = exp(gate)`.
    pub fn decay(&self, dt: f32) -> f32 {
        (softplus(self.alpha + dt) * self.ssm_a).exp()
    }
    pub fn beta(&self) -> f32 {
        1.0 / (1.0 + (-self.b).exp())
    }
}

/// One GDN layer's state and convolutions for a single conversation.
#[derive(Debug, Clone)]
pub struct Gdn {
    pub h_v: usize,
    pub h_k: usize,
    pub dim: usize,
    pub eps: f32,
    pub gate: Gate,
    pub states: Vec<HeadState>,
    pub conv: ShortConv,
    pub scalars: Vec<HeadScalars>,
    pub gamma: Vec<f32>,
}

impl Gdn {
    /// `h_v` value heads sharing `h_k` q/k heads; `qkv` is the fused projection
    /// `(2*h_k + h_v) * 128` wide in q, k, v order.
    pub fn new(
        h_v: usize,
        h_k: usize,
        scalars: Vec<HeadScalars>,
        gamma: Vec<f32>,
        gate: Gate,
        eps: f32,
    ) -> Self {
        assert_eq!(scalars.len(), h_v, "one alpha/beta/ssm_a row per value head");
        assert!(h_v.is_multiple_of(h_k), "h_v must be a multiple of h_k (GQA sharing)");
        assert_eq!(gamma.len(), STATE_SIDE, "gamma is the per-dim norm weight");
        let channels = (2 * h_k + h_v) * STATE_SIDE;
        Gdn {
            h_v,
            h_k,
            dim: STATE_SIDE,
            eps,
            gate,
            states: (0..h_v).map(|_| HeadState::zeros(STATE_SIDE)).collect(),
            conv: ShortConv::new(
                channels,
                vec![0.25; channels * CONV_KERNEL],
                vec![0.0; channels],
            ),
            scalars,
            gamma,
        }
    }

    pub fn state_bytes(&self) -> usize {
        self.states.iter().map(|s| s.nbytes()).sum()
    }

    /// One token. `dt` is per value head, `z` is the output-gate input (`h_v * 128`).
    pub fn step(&mut self, qkv: &[f32], dt: &[f32], z: &[f32]) -> Vec<f32> {
        let (hv, hk, d) = (self.h_v, self.h_k, self.dim);
        let channels = (2 * hk + hv) * d;
        assert_eq!(qkv.len(), channels, "qkv width");
        assert_eq!(dt.len(), hv, "dt width");
        assert_eq!(z.len(), hv * d, "z width");
        let c = self.conv.step(qkv);
        // q then k heads get the L2 norm; v heads do not
        let qk = l2_normalize_heads(&c[..2 * hk * d], 2 * hk, self.eps);
        let mut out = vec![0.0f32; hv * d];
        for head in 0..hv {
            let qh = head % hk; // the sharing the kernel documents
            let q = &qk[qh * d..(qh + 1) * d];
            let k = &qk[(hk + qh) * d..(hk + qh + 1) * d];
            let v = &c[(2 * hk + head) * d..(2 * hk + head + 1) * d];
            let st = &mut self.states[head];
            let g = self.scalars[head].decay(dt[head]);
            let beta = self.scalars[head].beta();
            let gsk = st.matvec_t(k); // S^T k
            let delta: Vec<f32> = v
                .iter()
                .zip(gsk.iter())
                .map(|(x, y)| (x - g * y) * beta)
                .collect();
            st.update(g, k, &delta);
            // o = S^T q / sqrt(128)
            let mut o = st.matvec_t(q);
            let scale = 1.0 / (d as f32).sqrt();
            for v2 in o.iter_mut() {
                *v2 *= scale;
            }
            // y = rmsnorm(o) * gamma * gate(z)
            let ss: f32 = o.iter().map(|x| x * x).sum();
            let rs = 1.0 / (ss / d as f32 + self.eps).sqrt();
            let zh = &z[head * d..(head + 1) * d];
            for i in 0..d {
                out[head * d + i] = o[i] * rs * self.gamma[i] * self.gate.apply(zh[i]);
            }
        }
        out
    }

    /// Run a prefix in one pass. `step` is the incremental path; the two must agree bit for
    /// bit, which is G6's replay property.
    pub fn run(&mut self, toks: &[(Vec<f32>, Vec<f32>, Vec<f32>)]) -> Vec<f32> {
        let mut last = Vec::new();
        for (qkv, dt, z) in toks {
            last = self.step(qkv, dt, z);
        }
        last
    }
}

/// The BF16 state bytes the geometry implies (checked against `Geometry::gdn_state_bytes`).
pub fn state_bytes_for(g: &Geometry, h_v: usize, dim: usize) -> u64 {
    g.gdn_layers * h_v as u64 * (dim as u64 * dim as u64) * 2
}
