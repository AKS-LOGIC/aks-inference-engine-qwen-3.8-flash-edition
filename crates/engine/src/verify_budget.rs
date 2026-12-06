//! Online acceptance model and fused verify-cost accounting for speculative decoding.
//!
//! Tracks draft proposals with their pre-argmax raw softmax mass and acceptance
//! outcomes, fitting a logistic regression model:
//! `logit(p_accept) = slope * logit(confidence) + intercepts[position]`.
//!
//! Enforces V4 R1 type safety: `CycleObservation.confidence` is a newtype with
//! private fields (`DraftConfidences` / `HeadConfidence`), constructible only
//! from an actual raw-logit slice, and prices verified rows on the fused
//! one-launch megakernel model (`VerifyCostModel::FusedRowLaunch`).

use std::collections::VecDeque;
use std::fmt;

/// Number of draft proposal positions (positions 0..14 for a 15-token draft, k_max = 15).
pub const K_POSITIONS: usize = 15;

/// Maximum verify block rows (anchor + 15 proposals = 16 rows).
pub const K_BLOCK_ROWS: usize = 16;

/// Circular label buffer size.
pub const K_LABELS: usize = 4096;

/// Refit the acceptance model every this many `observe()` calls.
pub const K_REFIT_CYCLES: u64 = 64;

/// Prior precision on the slope parameter (regularisation strength).
pub const K_SLOPE_PRECISION: f64 = 50.0;

/// Prior precision on each intercept parameter.
pub const K_INTERCEPT_PRECISION: f64 = 4.0;

/// Number of Newton iterations for the fit.
pub const K_ITERATIONS: usize = 16;

/// Total parameters: 1 slope + `K_POSITIONS` intercepts.
pub const K_PARAMETERS: usize = 1 + K_POSITIONS;

/// Prior (seed) acceptance model for Qwen3.8-Flash-Next across 16-row DFlash 2 blocks.
pub const PRIOR: Acceptance = Acceptance {
    slope: 0.7,
    intercepts: [
        0.0, -0.35, -0.8, -0.75, -0.75, -0.85, -0.45, -0.85, -0.90, -0.95, -1.00, -1.05, -1.10,
        -1.15, -1.20,
    ],
};

/// Fitted acceptance model: `logit(p) = slope * logit(confidence) + intercepts[position]`.
#[derive(Clone, Debug)]
pub struct Acceptance {
    pub slope: f32,
    pub intercepts: [f32; K_POSITIONS],
}

impl Default for Acceptance {
    fn default() -> Self {
        PRIOR.clone()
    }
}

impl PartialEq for Acceptance {
    fn eq(&self, other: &Self) -> bool {
        (self.slope - other.slope).abs() < 1e-9
            && self
                .intercepts
                .iter()
                .zip(other.intercepts.iter())
                .all(|(a, b)| (a - b).abs() < 1e-9)
    }
}

/// Errors encountered while validating head confidence telemetry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeadTelemetryError {
    /// Too many draft rows supplied (> [`K_POSITIONS`]).
    TooManyPositions { got: usize, max: usize },
    /// Raw logit vector is empty, too small (< 2 logits), or index out of bounds.
    InvalidLogitSlice { len: usize, chosen_idx: usize },
    /// Raw logit slice contains NaN or infinite values.
    NonFiniteLogit,
}

impl fmt::Display for HeadTelemetryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyPositions { got, max } => {
                write!(f, "too many draft positions: got {got}, max {max}")
            }
            Self::InvalidLogitSlice { len, chosen_idx } => {
                write!(f, "invalid raw logit slice: len={len}, chosen_idx={chosen_idx}")
            }
            Self::NonFiniteLogit => write!(f, "raw logit slice contains non-finite value"),
        }
    }
}

impl std::error::Error for HeadTelemetryError {}

/// Pre-argmax confidence newtype with private fields, constructible only from
/// a genuine raw-logit vector (`from_raw_logits` / `from_raw_logits_topk`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadConfidence {
    mass: f32,
    logit_variance: f32,
    vacuous: bool,
    valid: bool,
}

impl HeadConfidence {
    /// Compute pre-argmax softmax mass and logit variance directly from a raw logit vector.
    pub fn from_raw_logits(logits: &[f32], chosen_idx: usize) -> Result<Self, HeadTelemetryError> {
        if logits.len() < 2 || chosen_idx >= logits.len() {
            return Err(HeadTelemetryError::InvalidLogitSlice {
                len: logits.len(),
                chosen_idx,
            });
        }
        let (lse, vp, top1) = raw_logit_stats(logits)?;
        let chosen_mass = ((logits[chosen_idx] as f64) - lse).exp() as f32;
        let vacuous = vp <= 0.0 || top1 >= 1.0 || chosen_mass >= 1.0;
        Ok(Self {
            mass: chosen_mass.clamp(0.0, 1.0),
            logit_variance: vp,
            vacuous,
            valid: true,
        })
    }

    /// Compute pre-argmax top-K combined softmax mass and logit variance from a
    /// raw logit vector (e.g. a K-way candidate distribution).
    pub fn from_raw_logits_topk(
        logits: &[f32],
        top_k: usize,
    ) -> Result<Self, HeadTelemetryError> {
        if logits.len() < 2 || top_k == 0 {
            return Err(HeadTelemetryError::InvalidLogitSlice {
                len: logits.len(),
                chosen_idx: 0,
            });
        }
        let (lse, vp, top1) = raw_logit_stats(logits)?;
        let mut sorted: Vec<f64> = logits.iter().map(|&z| z as f64).collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let k = top_k.min(sorted.len());
        let topk_mass: f64 = sorted[..k].iter().map(|&z| (z - lse).exp()).sum();
        let mass = (topk_mass as f32).clamp(0.0, 1.0);
        let vacuous = vp <= 0.0 || top1 >= 1.0 || mass >= 1.0;
        Ok(Self {
            mass,
            logit_variance: vp,
            vacuous,
            valid: true,
        })
    }

    /// Pre-argmax raw softmax mass `c_i` in `[0.0, 1.0]`.
    pub fn mass(self) -> f32 {
        self.mass
    }

    /// Softmax-weighted logit variance `Var_p[z]` from the head row.
    pub fn logit_variance(self) -> f32 {
        self.logit_variance
    }

    /// True if the head row was flagged vacuous (`Var_p[z] <= 0` or point mass `>= 1.0`) or invalid.
    pub fn is_vacuous(self) -> bool {
        self.vacuous
    }

    /// True if the underlying telemetry record was valid and finite.
    pub fn is_valid_finite(self) -> bool {
        self.valid && self.mass.is_finite()
    }
}

/// Compute `(lse, Var_p[z], top1_mass)` over a non-empty finite raw logit slice.
fn raw_logit_stats(logits: &[f32]) -> Result<(f64, f32, f32), HeadTelemetryError> {
    let mut zmax = f64::NEG_INFINITY;
    for &z in logits {
        if !z.is_finite() {
            return Err(HeadTelemetryError::NonFiniteLogit);
        }
        zmax = zmax.max(z as f64);
    }
    let mut sum_exp = 0.0_f64;
    let mut sum_z_exp = 0.0_f64;
    let mut sum_z2_exp = 0.0_f64;
    for &z in logits {
        let zf = z as f64;
        let w = (zf - zmax).exp();
        sum_exp += w;
        sum_z_exp += zf * w;
        sum_z2_exp += zf * zf * w;
    }
    if !(sum_exp > 0.0 && sum_exp.is_finite()) {
        return Err(HeadTelemetryError::NonFiniteLogit);
    }
    let lse = zmax + sum_exp.ln();
    let mp = sum_z_exp / sum_exp;
    let vp = (sum_z2_exp / sum_exp - mp * mp).max(0.0) as f32;
    let top1 = (zmax - lse).exp() as f32;
    Ok((lse, vp, top1))
}

/// Ordered sequence of up to [`K_POSITIONS`] draft confidences with private slots.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftConfidences {
    slots: [Option<HeadConfidence>; K_POSITIONS],
    len: usize,
}

impl DraftConfidences {
    /// Empty sequence (e.g. a 1-row anchor-only verify round).
    pub fn empty() -> Self {
        Self {
            slots: [None; K_POSITIONS],
            len: 0,
        }
    }

    /// Build from raw logit vectors (one per draft step) and their chosen column indices.
    pub fn from_raw_logits_rows(
        rows: &[&[f32]],
        chosen_cols: &[usize],
    ) -> Result<Self, HeadTelemetryError> {
        if rows.len() > K_POSITIONS {
            return Err(HeadTelemetryError::TooManyPositions {
                got: rows.len(),
                max: K_POSITIONS,
            });
        }
        if rows.len() != chosen_cols.len() {
            return Err(HeadTelemetryError::InvalidLogitSlice {
                len: rows.len(),
                chosen_idx: chosen_cols.len(),
            });
        }
        let mut builder = Self::builder();
        for (&logits, &col) in rows.iter().zip(chosen_cols) {
            builder.push(HeadConfidence::from_raw_logits(logits, col)?)?;
        }
        Ok(builder.build())
    }

    /// Start an incremental builder.
    pub fn builder() -> DraftConfidencesBuilder {
        DraftConfidencesBuilder {
            inner: Self::empty(),
        }
    }

    /// Number of populated draft positions (`0..=K_POSITIONS`).
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, pos: usize) -> Option<HeadConfidence> {
        if pos < self.len {
            self.slots[pos]
        } else {
            None
        }
    }

    /// Read-only array of confidence masses (zero-padded past `len`) for logging.
    pub fn masses(&self) -> [f32; K_POSITIONS] {
        let mut out = [0.0_f32; K_POSITIONS];
        for i in 0..self.len {
            if let Some(c) = self.slots[i] {
                out[i] = c.mass();
            }
        }
        out
    }

    /// Whether any position in `0..count` is missing or vacuous.
    pub fn has_vacuous_prefix(&self, count: usize) -> bool {
        let n = count.min(K_POSITIONS);
        for slot in self.slots.iter().take(n) {
            match slot {
                Some(c) if !c.is_vacuous() && c.is_valid_finite() => {}
                _ => return true,
            }
        }
        false
    }
}

/// Incremental builder for [`DraftConfidences`].
#[derive(Clone, Debug)]
pub struct DraftConfidencesBuilder {
    inner: DraftConfidences,
}

impl DraftConfidencesBuilder {
    pub fn push(&mut self, conf: HeadConfidence) -> Result<(), HeadTelemetryError> {
        if self.inner.len >= K_POSITIONS {
            return Err(HeadTelemetryError::TooManyPositions {
                got: self.inner.len + 1,
                max: K_POSITIONS,
            });
        }
        self.inner.slots[self.inner.len] = Some(conf);
        self.inner.len += 1;
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.inner.len
    }

    pub fn is_empty(&self) -> bool {
        self.inner.len == 0
    }

    pub fn build(self) -> DraftConfidences {
        self.inner
    }
}

/// One training label: a proposal at `position` whose confidence had logit
/// `feature`, that the target accepted or rejected.
#[derive(Clone, Copy, Debug)]
pub struct Label {
    pub position: u32,
    pub feature: f32,
    pub accepted: bool,
}

/// A completed cycle's observation for the acceptance model.
#[derive(Clone, Debug)]
pub struct CycleObservation {
    /// Pre-argmax confidence newtypes for each draft proposal position (`0..verify_rows - 1`).
    pub confidence: DraftConfidences,
    /// Total verify block rows executed (1 anchor + `verify_rows - 1` draft proposals).
    pub verify_rows: u32,
    /// How many draft proposals were accepted before the first rejection (`0..=verify_rows - 1`).
    pub accepted: u32,
    /// Whether this cycle's proposals are valid labels.
    pub labels_valid: bool,
}

// ---------------------------------------------------------------------------
// Fused Program Pricing Anchors (read by tools/m06_cost_ledger_leg.sh &
// tools/api_contract_leg.sh)
// ---------------------------------------------------------------------------

/// Base decode boundary count, derived from `crate::fused_profile::n_bound_decode`.
pub const FUSED_N_BOUND: u32 =
    crate::fused_profile::n_bound_decode(crate::fused_profile::LAYERS);

const _: () = assert!(FUSED_N_BOUND == 195, "K07: FUSED_N_BOUND must equal n_bound_decode(48)");
const _: () = assert!(
    FUSED_N_BOUND == crate::fused_profile::n_bound_decode(48),
    "K07: the host read must track crate::fused_profile::n_bound_decode(48)"
);

/// Barrier cost per boundary: **1.1838 us** [M, window V1-2026-11-13].
pub const FUSED_BOUNDARY_US: f64 = 1.1838;

/// Pure-barrier time of one fused launch in milliseconds.
pub const FUSED_BARRIER_MS_PER_LAUNCH: f64 = FUSED_N_BOUND as f64 * FUSED_BOUNDARY_US / 1e3;

/// Composed launch boundary count, derived from `crate::fused_profile::n_bound_composed`.
pub const FUSED_N_BOUND_COMPOSED: u32 = crate::fused_profile::n_bound_composed(
    crate::fused_profile::LAYERS,
    crate::fused_profile::DRAFT_LAYERS,
);

const _: () = assert!(
    FUSED_N_BOUND_COMPOSED
        == FUSED_N_BOUND + crate::fused_profile::n_bound_draft(crate::fused_profile::DRAFT_LAYERS)
        && FUSED_N_BOUND_COMPOSED
            == crate::fused_profile::n_bound_composed(
                crate::fused_profile::LAYERS,
                crate::fused_profile::DRAFT_LAYERS
            )
        && FUSED_N_BOUND_COMPOSED == 197,
    "the priced composed count is the base host read plus the draft leg"
);

/// Pure-barrier time of one composed launch in milliseconds.
pub const FUSED_BARRIER_MS_PER_COMPOSED_LAUNCH: f64 =
    FUSED_N_BOUND_COMPOSED as f64 * FUSED_BOUNDARY_US / 1e3;

/// Compulsory DRAM bytes of one single-row decode pass (weights only, GB).
pub const FUSED_WEIGHT_GB_PER_LAUNCH: f64 = 4.395;

/// Card specification DRAM peak bandwidth (GB/s).
pub const FUSED_DRAM_GBPS: f64 = 1792.0;

/// Weight-pass time of one fused launch at peak bandwidth (ms).
pub const FUSED_WEIGHT_MS_PER_LAUNCH: f64 = FUSED_WEIGHT_GB_PER_LAUNCH / FUSED_DRAM_GBPS * 1e3;

/// Floor cost of one fused launch (barrier + weights, ms).
pub const FUSED_LAUNCH_MS: f64 = FUSED_BARRIER_MS_PER_LAUNCH + FUSED_WEIGHT_MS_PER_LAUNCH;

/// Floor cost of one composed draft+decode launch on one row (ms).
pub const FUSED_COMPOSE_LAUNCH_MS: f64 =
    FUSED_BARRIER_MS_PER_COMPOSED_LAUNCH + FUSED_WEIGHT_MS_PER_LAUNCH;

/// Verify cost model: `FusedRowLaunch` is the only arm (`EagerLadder` was deleted in W11 B94).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyCostModel {
    #[default]
    FusedRowLaunch,
}

/// Online acceptance model tracker used by `native_engine.rs`.
pub struct AcceptanceTracker {
    labels: VecDeque<Label>,
    next_label: usize,
    cycles: u64,
    acceptance: Acceptance,
    vacuous_cycles: u64,
    cost_model: VerifyCostModel,
}

impl Default for AcceptanceTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl AcceptanceTracker {
    pub fn new() -> Self {
        Self {
            labels: VecDeque::with_capacity(K_LABELS),
            next_label: 0,
            cycles: 0,
            acceptance: Acceptance::default(),
            vacuous_cycles: 0,
            cost_model: VerifyCostModel::default(),
        }
    }

    /// Current acceptance model.
    pub fn acceptance(&self) -> &Acceptance {
        &self.acceptance
    }

    /// Total cycles observed.
    pub fn cycles(&self) -> u64 {
        self.cycles
    }

    /// Total cycles refused because of vacuous/constant/invalid confidence telemetry.
    pub fn vacuous_cycles(&self) -> u64 {
        self.vacuous_cycles
    }

    /// All labels, oldest first.
    pub fn labels(&self) -> Vec<Label> {
        if self.labels.len() < K_LABELS {
            return self.labels.iter().copied().collect();
        }
        let mut out = Vec::with_capacity(K_LABELS);
        for i in 0..K_LABELS {
            out.push(self.labels[(self.next_label + i) % K_LABELS]);
        }
        out
    }

    /// Observe a completed cycle: extract labels and refit every `K_REFIT_CYCLES`.
    pub fn observe(&mut self, obs: &CycleObservation, _milliseconds: f64) {
        let rows = obs.verify_rows;
        if rows == 0 || rows as usize > K_BLOCK_ROWS {
            return;
        }

        self.cycles += 1;

        let verified_proposals = rows.saturating_sub(1) as usize;
        let accepted_clamped = (obs.accepted as usize).min(verified_proposals);

        if obs.labels_valid {
            let last = accepted_clamped
                .saturating_add(1)
                .min(verified_proposals)
                .min(K_POSITIONS);
            if last > 0 {
                if obs.confidence.has_vacuous_prefix(last) {
                    self.vacuous_cycles += 1;
                } else {
                    for pos in 0..last {
                        let Some(conf_entry) = obs.confidence.get(pos) else {
                            continue;
                        };
                        let conf = conf_entry.mass();
                        if !conf_entry.is_valid_finite() || !(0.0..=1.0).contains(&conf) {
                            continue;
                        }
                        let is_acc = pos < accepted_clamped;
                        let label = Label {
                            position: pos as u32,
                            feature: logit(conf),
                            accepted: is_acc,
                        };
                        if self.labels.len() < K_LABELS {
                            self.labels.push_back(label);
                        } else {
                            self.labels[self.next_label] = label;
                            self.next_label = (self.next_label + 1) % K_LABELS;
                        }
                    }
                }
            }
        }

        if self.cycles.is_multiple_of(K_REFIT_CYCLES) && !self.labels.is_empty() {
            let labels = self.labels();
            self.acceptance = Self::fit(&labels, &self.acceptance);
        }
    }

    /// Cost of verifying `rows` rows under [`VerifyCostModel::FusedRowLaunch`].
    pub fn cost(&self, rows: usize) -> f32 {
        if rows == 0 {
            return 0.0;
        }
        match self.cost_model {
            VerifyCostModel::FusedRowLaunch => (rows as f64 * FUSED_LAUNCH_MS) as f32,
        }
    }

    /// Active verify cost model.
    pub fn verify_cost_model(&self) -> VerifyCostModel {
        self.cost_model
    }

    /// Install the verify cost model (`FusedRowLaunch` is the sole arm).
    pub fn set_verify_cost_model(&mut self, model: VerifyCostModel) {
        self.cost_model = model;
    }

    /// Fit the acceptance model using damped Newton's method with a Gaussian prior.
    pub fn fit(labels: &[Label], start: &Acceptance) -> Acceptance {
        let mut theta = [0.0_f64; K_PARAMETERS];
        theta[0] = start.slope as f64;
        for i in 0..K_POSITIONS {
            theta[1 + i] = start.intercepts[i] as f64;
        }

        let mut prior = [0.0_f64; K_PARAMETERS];
        prior[0] = PRIOR.slope as f64;
        for i in 0..K_POSITIONS {
            prior[1 + i] = PRIOR.intercepts[i] as f64;
        }

        let mut current_obj = objective(labels, &theta, &prior);

        for _iter in 0..K_ITERATIONS {
            let mut gradient = [0.0_f64; K_PARAMETERS];
            let mut hessian = [[0.0_f64; K_PARAMETERS]; K_PARAMETERS];

            for label in labels {
                let b = 1 + label.position as usize;
                if b >= K_PARAMETERS {
                    continue;
                }
                let z = theta[0] * label.feature as f64 + theta[b];
                let p = 1.0 / (1.0 + (-z).exp());
                let residual = p - if label.accepted { 1.0 } else { 0.0 };
                let weight = p * (1.0 - p);

                gradient[0] += residual * label.feature as f64;
                gradient[b] += residual;
                hessian[0][0] += weight * (label.feature as f64) * (label.feature as f64);
                hessian[0][b] += weight * label.feature as f64;
                hessian[b][0] += weight * label.feature as f64;
                hessian[b][b] += weight;
            }

            for i in 0..K_PARAMETERS {
                let prec = prior_precision(i);
                gradient[i] += prec * (theta[i] - prior[i]);
                hessian[i][i] += prec;
            }

            let step = solve_linear(&hessian, &gradient);

            let mut moved = false;
            let mut scale = 1.0_f64;
            for _halving in 0..30 {
                let mut next = [0.0_f64; K_PARAMETERS];
                for i in 0..K_PARAMETERS {
                    next[i] = theta[i] - scale * step[i];
                }
                let value = objective(labels, &next, &prior);
                if value <= current_obj {
                    let mut largest = 0.0_f64;
                    for i in 0..K_PARAMETERS {
                        largest = largest.max((next[i] - theta[i]).abs());
                    }
                    theta = next;
                    current_obj = value;
                    moved = true;
                    if largest < 1e-9 {
                        return to_acceptance(&theta);
                    }
                    break;
                }
                scale *= 0.5;
            }
            if !moved {
                break;
            }
        }

        to_acceptance(&theta)
    }
}

/// Predicted acceptance probability for a given confidence and position.
pub fn predict_acceptance(model: &Acceptance, confidence: f32, position: usize) -> f32 {
    if position >= K_POSITIONS {
        panic!(
            "AKS_FUSED=1: no acceptance operand for draft position {position} \
             (K_POSITIONS = {K_POSITIONS}): the fused program produces no row and \
             no intercept past {kmax}, so the ask is refused, never half-filled",
            kmax = K_POSITIONS - 1
        );
    }
    let conf = confidence.clamp(1e-6, 1.0 - 1e-6);
    let z = model.slope * logit(conf) + model.intercepts[position];
    1.0 / (1.0 + (-z).exp())
}

/// Typed convenience wrapper around [`predict_acceptance`] taking [`HeadConfidence`].
pub fn predict_acceptance_conf(
    model: &Acceptance,
    confidence: HeadConfidence,
    position: usize,
) -> f32 {
    predict_acceptance(model, confidence.mass(), position)
}

/// Logit transform: `log(p / (1-p))`, clamped to avoid infinities.
pub fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

fn prior_precision(param: usize) -> f64 {
    if param == 0 {
        K_SLOPE_PRECISION
    } else {
        K_INTERCEPT_PRECISION
    }
}

fn objective(labels: &[Label], theta: &[f64; K_PARAMETERS], prior: &[f64; K_PARAMETERS]) -> f64 {
    let mut value = 0.0;
    for label in labels {
        let b = 1 + label.position as usize;
        if b >= K_PARAMETERS {
            continue;
        }
        let z = theta[0] * label.feature as f64 + theta[b];
        let margin = if label.accepted { z } else { -z };
        value += if margin > 0.0 {
            (1.0 + (-margin).exp()).ln()
        } else {
            -margin + (1.0 + margin.exp()).ln()
        };
    }
    for i in 0..K_PARAMETERS {
        value += 0.5 * prior_precision(i) * (theta[i] - prior[i]) * (theta[i] - prior[i]);
    }
    value
}

fn to_acceptance(theta: &[f64; K_PARAMETERS]) -> Acceptance {
    let mut intercepts = [0.0_f32; K_POSITIONS];
    for i in 0..K_POSITIONS {
        intercepts[i] = theta[1 + i] as f32;
    }
    Acceptance {
        slope: theta[0] as f32,
        intercepts,
    }
}

fn solve_linear(
    h: &[[f64; K_PARAMETERS]; K_PARAMETERS],
    g: &[f64; K_PARAMETERS],
) -> [f64; K_PARAMETERS] {
    let mut a = *h;
    let mut b = *g;

    for col in 0..K_PARAMETERS {
        let mut pivot = col;
        for row in col + 1..K_PARAMETERS {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        a.swap(col, pivot);
        b.swap(col, pivot);

        let diag = a[col][col];
        if diag.abs() < 1e-30 {
            continue;
        }

        for row in col + 1..K_PARAMETERS {
            let factor = a[row][col] / diag;
            for k in col..K_PARAMETERS {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0_f64; K_PARAMETERS];
    for row in (0..K_PARAMETERS).rev() {
        let mut sum = b[row];
        for k in row + 1..K_PARAMETERS {
            sum -= a[row][k] * x[k];
        }
        let diag = a[row][row];
        x[row] = if diag.abs() > 1e-30 { sum / diag } else { 0.0 };
    }
    x
}
