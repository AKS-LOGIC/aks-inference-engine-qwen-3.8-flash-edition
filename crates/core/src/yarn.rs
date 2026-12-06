//! Context and output-token policy for the served window.
//!
//! The checkpoint trains at 262,144 positions (`TRAINING_LEN` / `DEFAULT_CONTEXT_LEN`),
//! while Phase 4 serving extends the enforceable window up to `MAX_CONTEXT_LEN`
//! (`1,000,000` logical tokens, backed by `f64` Cody-Waite RoPE phase reduction in QSA
//! kernels and `KV_PAGE_TOKENS`-aligned physical KV strides) with a hard per-request
//! completion limit of `MAX_OUTPUT_TOKENS` (`131,072` tokens).

/// The checkpoint's native training `context_length`.
pub const TRAINING_LEN: u64 = 262_144;
/// Default served context window (Constraint #8).
pub const DEFAULT_CONTEXT_LEN: u64 = TRAINING_LEN;
/// Hard maximum served context window (Constraint #9).
pub const MAX_CONTEXT_LEN: u64 = 1_000_000;
/// Default completion token budget when omitted by a request (Constraint #8).
pub const DEFAULT_OUTPUT_TOKENS: u64 = 131_072;
/// Hard maximum completion token budget per request (Constraint #8).
pub const MAX_OUTPUT_TOKENS: u64 = 131_072;

/// Context policy: native training length (default) and hard maximum served window.
#[derive(Debug, Clone, Copy)]
pub struct Yarn {
    pub training_len: u64,
    pub max_len: u64,
}

impl Default for Yarn {
    fn default() -> Self {
        Yarn {
            training_len: TRAINING_LEN,
            max_len: MAX_CONTEXT_LEN,
        }
    }
}

impl Yarn {
    /// Default served context length (`262,144`).
    pub fn default_context(&self) -> u64 {
        self.training_len
    }

    /// The largest logical context a request or server boot may ask for (`1,000,000`).
    pub fn max_context(&self) -> u64 {
        self.max_len
    }

    /// Validate a requested served context length against `1..=self.max_len`.
    pub fn validate_context(&self, ctx: u64) -> anyhow::Result<u64> {
        anyhow::ensure!(
            ctx > 0 && ctx <= self.max_len,
            "context_tokens {ctx} out of allowed range 1..={}",
            self.max_len
        );
        Ok(ctx)
    }

    /// Validate a requested output token limit against `0..=MAX_OUTPUT_TOKENS`.
    pub fn validate_output_tokens(max_tokens: u64) -> anyhow::Result<u64> {
        anyhow::ensure!(
            max_tokens <= MAX_OUTPUT_TOKENS,
            "max_tokens {max_tokens} exceeds hard output limit {MAX_OUTPUT_TOKENS}"
        );
        Ok(max_tokens)
    }
}
