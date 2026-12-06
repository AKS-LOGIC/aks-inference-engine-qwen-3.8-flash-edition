//! aks-core — geometry, artifact reading, and the sizing model for the AKS Inference Engine.
//!
//! Design position (CHARTER.md): this engine is NOT a Strata port. Prefill ambition comes
//! from ninfer (Apache-2.0), decode/TPS ambition from MegaCapybara (MIT); Strata (MIT) is a
//! parts bin and a bit-exact numerics reference. Every number here is derived from the model
//! config plus the two engines' published measurements, and `aks-bench` reproduces them.
#![cfg_attr(
    kani,
    allow(macro_use_extern_crate, semicolon_in_expressions_from_non_local_macros)
)]

use anyhow::{Context, Result, bail};

/// Verified Qwen3.8-Flash-Next (`qwen4exp`) geometry.
/// Sources: Qwen/Qwen3.8-Flash-Next config.json (text_config); ninfer
/// src/models/qwen4_exp/config.cpp:42-137; tools/convert/official_recipes.py:200-228.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub hidden: u64,
    pub vocab: u64,
    pub layers: u64,
    pub gdn_layers: u64,
    pub qsa_layers: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub experts: u64,
    pub experts_per_tok: u64,
    pub moe_intermediate: u64,
    pub shared_intermediate: u64,
    pub hc_count: u64,
    pub hc_lowrank: u64,
    pub indexer_heads: u64,
    pub indexer_head_dim: u64,
    pub indexer_kv_heads: u64,
    pub indexer_compress: u64,
    pub indexer_blocks: u64,
    pub rotary_dim: u64,
    /// `qwen4exp.rope.freq_base` — measured 1e7 (not the 1e6 default).
    pub rope_freq_base: f64,
    pub ple_shards: u64,
    pub ple_rows: u64,
    pub ple_cols: u64,
    pub max_native_context: u64,
    pub max_supported_context: u64,
}

pub const FLASH_NEXT: Geometry = Geometry {
    hidden: 2560,
    vocab: 248_320,
    layers: 48,
    gdn_layers: 36,
    qsa_layers: 12,
    q_heads: 24,
    kv_heads: 2,
    head_dim: 256,
    experts: 512,
    experts_per_tok: 10,
    moe_intermediate: 640,
    shared_intermediate: 640,
    hc_count: 4,
    hc_lowrank: 320,
    indexer_heads: 4,
    indexer_head_dim: 128,
    indexer_kv_heads: 1,
    indexer_compress: 4,
    indexer_blocks: 512,
    rotary_dim: 64,
    rope_freq_base: 1e7,
    ple_shards: 128,
    ple_rows: 2_500_012,
    ple_cols: 160,
    max_native_context: yarn::DEFAULT_CONTEXT_LEN,
    max_supported_context: yarn::MAX_CONTEXT_LEN,
};

impl Geometry {
    pub fn expert_params(&self) -> u64 {
        3 * self.hidden * self.moe_intermediate
    }
    pub fn expert_count(&self) -> u64 {
        self.experts * self.layers
    }
    pub fn expert_bytes(&self, bits: f64) -> u64 {
        (self.expert_params() as f64 * bits / 8.0) as u64
    }
    pub fn expert_reads_per_token(&self) -> u64 {
        self.experts_per_tok * self.layers
    }
    pub fn routed_expert_params_total(&self) -> u64 {
        self.expert_params() * self.expert_count()
    }
    pub fn ple_params(&self) -> u64 {
        self.ple_shards * self.ple_rows * self.ple_cols
    }
    /// Attention K/V bytes per token in the single optimal `K8V4` layout (scale planes
    /// included): `12` QSA layers x `804 B` = **`9,648` B/position**.
    /// Only QSA layers grow; the 36 GDN layers keep fixed-size recurrent state.
    pub const fn kv_bytes_per_token(&self) -> u64 {
        capacity::KvLayout::K8V4.bytes_per_position(self)
    }
    /// GDN recurrent state per conversation: BF16 (`u16`) `[128,128]` per value head.
    pub const fn gdn_state_bytes(&self) -> u64 {
        self.gdn_layers * 48 * 128 * 128 * 2
    }
    /// Compressed index key cache, **FP8** per element: `12` QSA layers x `1` shared K head x
    /// `128` dims, pooled every `4` tokens = **`384` B/token**.
    pub const fn index_key_bytes_per_token(&self) -> u64 {
        self.qsa_layers * self.indexer_kv_heads * self.indexer_head_dim / self.indexer_compress
    }
    /// Sparse attention token budget: `512` blocks x `4`, plus the `0..3` tokens of the
    /// unfinished block (`2,051` positions).
    pub const fn sparse_positions_max(&self) -> u64 {
        self.indexer_blocks * self.indexer_compress + (self.indexer_compress - 1)
    }
}

/// Roofline model for bandwidth-bound decode sizing on RTX PRO 6000 Blackwell.
pub mod roofline {
    use super::Geometry;

    /// RTX PRO 6000 Blackwell = RTX 5090: 512-bit GDDR7 @ 28 Gbps (`1792 GB/s`).
    pub const PEAK_GBPS: f64 = 1792.0;
    /// PCIe 5.0 x16 (`64 GB/s`).
    pub const PCIE_GBPS: f64 = 64.0;
    /// Reference fitted non-expert trunk traffic per token, GB.
    pub const TRUNK_GB: f64 = 1.888;

    /// Total weight traffic per token with an explicit trunk cost.
    pub fn gb_per_token_with(g: &Geometry, bits: f64, trunk_gb: f64) -> f64 {
        g.expert_reads_per_token() as f64 * g.expert_bytes(bits) as f64 / 1e9 + trunk_gb
    }

    /// Decode rate for an explicit trunk cost, no spill (fully resident).
    pub fn tok_s_with(g: &Geometry, bits: f64, eff: f64, trunk_gb: f64) -> f64 {
        PEAK_GBPS * eff / gb_per_token_with(g, bits, trunk_gb)
    }

    pub fn gb_per_token(g: &Geometry, bits: f64) -> f64 {
        TRUNK_GB + (g.expert_reads_per_token() as f64 * g.expert_bytes(bits) as f64) / 1e9
    }

    /// tokens/s, no-spec. `residents = None` means fully VRAM-resident.
    pub fn tok_s(g: &Geometry, bits: f64, eff: f64, residents: Option<u64>) -> f64 {
        let exp_gb = g.expert_reads_per_token() as f64 * g.expert_bytes(bits) as f64 / 1e9;
        let mut t_s = TRUNK_GB / (eff * PEAK_GBPS);
        match residents {
            None => t_s += exp_gb / (eff * PEAK_GBPS),
            Some(r) => {
                let frac = r as f64 / g.expert_count() as f64;
                t_s += exp_gb * frac / (eff * PEAK_GBPS);
                t_s += (g.expert_reads_per_token() as f64 * (1.0 - frac) * g.expert_bytes(bits) as f64)
                    / (PCIE_GBPS * 1e9);
            }
        }
        1.0 / t_s
    }

    pub fn eff_required(g: &Geometry, bits: f64, target_tok_s: f64) -> f64 {
        gb_per_token(g, bits) * target_tok_s / PEAK_GBPS
    }
}

/// The **shipped** PLE n-gram table: `128` shards x `2,500,012` rows x (`80 B` codes + `10 B`
/// E4M3 scales) = `28,800,138,524 B`, measured off the served container's tensor table.
/// Lives strictly in **host RAM / HMM** (`0 B` in VRAM).
pub const PLE_TABLE_BYTES: u64 = 28_800_138_524;

const _: () = assert!(FLASH_NEXT.gdn_layers + FLASH_NEXT.qsa_layers == FLASH_NEXT.layers);
const _: () = assert!(FLASH_NEXT.kv_bytes_per_token() == 9_648);
const _: () = assert!(FLASH_NEXT.index_key_bytes_per_token() == 384);
const _: () = assert!(FLASH_NEXT.sparse_positions_max() == 2_051);
const _: () = assert!(FLASH_NEXT.gdn_state_bytes() == 56_623_104);
const _: () = assert!(FLASH_NEXT.max_native_context == yarn::DEFAULT_CONTEXT_LEN);
const _: () = assert!(FLASH_NEXT.max_supported_context == yarn::MAX_CONTEXT_LEN);
const _: () = assert!(PLE_TABLE_BYTES == 28_800_138_524);

// ---------------------------------------------------------------------------
// GGUF reader with dialect detection.
//
// GSQ-RCO packs store the KV **value type as a 4-byte field**; the spec says 1 byte.
// A spec-conformant reader desyncs after the first key (observed on the Swift-1.5
// abliterated IQ3_S pack: `split.no` reads 0 on shard 2 where the correct value is 1).
// We detect the dialect from the first string/array key and apply it consistently.
// ---------------------------------------------------------------------------

pub mod gguf {
    use super::*;

    /// Two layouts appear in the wild, both self-consistent; a spec-conformant reader
    /// silently desyncs on the second one after the very first key.
    ///
    /// * `Standard` — GGUF v2/v3: 1-byte KV type field, ARRAY = 12.
    /// * `GsqRco`   — the ISTA-DASLab / SC117 / ukisai GSQ-RCO packs: **4-byte KV type
    ///   field** and **ARRAY = 9** (spec 9 is UINT64). Verified on the local shards:
    ///   75 and 67 KV pairs, 373 / 851 / 1223 / 1 tensor infos, all exact.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Dialect {
        Standard,
        GsqRco,
    }

    impl Dialect {
        /// The type id meaning ARRAY in this dialect.
        pub fn array_id(self) -> u32 {
            match self {
                Dialect::Standard => mt::ARRAY,
                Dialect::GsqRco => mt::ARRAY_GSQRCO,
            }
        }
    }

    /// How many STRING array elements the parser keeps (vocab-sized, not heuristic).
    pub const KEEP_STRINGS_MAX: usize = 400_000;
    /// Same for scalar arrays (token_type, compress_ratios, head_offsets ...).
    pub const KEEP_SCALARS_MAX: usize = 400_000;

    /// GGUF metadata value types. Scalar ids agree across dialects; only ARRAY moves.
    pub mod mt {
        pub const UINT8: u32 = 0;
        pub const INT8: u32 = 1;
        pub const UINT16: u32 = 2;
        pub const INT16: u32 = 3;
        pub const UINT32: u32 = 4;
        pub const INT32: u32 = 5;
        pub const FLOAT32: u32 = 6;
        pub const BOOL: u32 = 7;
        pub const STRING: u32 = 8;
        pub const UINT64: u32 = 9;
        pub const ARRAY_GSQRCO: u32 = 9;
        pub const INT64: u32 = 10;
        pub const FLOAT64: u32 = 11;
        pub const ARRAY: u32 = 12;
        pub const MAX: u32 = 12;
    }

    /// ggml **tensor** types as enumerated by this box's llama.cpp (max id 43).
    /// Past 30 a naive table is wrong: 30 is BF16, 39/40 are block-scaled FP4, 42 is Q2_0.
    pub mod tt {
        pub const F32: u32 = 0;
        pub const F16: u32 = 1;
        pub const Q4_0: u32 = 3;
        pub const Q4_1: u32 = 6;
        pub const Q4_3: u32 = 8;
        pub const Q5_0: u32 = 9;
        pub const Q2_K: u32 = 10;
        pub const Q4_K: u32 = 12;
        pub const Q5_K: u32 = 13;
        pub const Q6_K: u32 = 14;
        pub const IQ2_XXS: u32 = 16;
        pub const IQ2_XS: u32 = 17;
        pub const IQ3_XXS: u32 = 18;
        pub const IQ1_S: u32 = 19;
        pub const IQ4_NL: u32 = 20;
        pub const IQ3_S: u32 = 21;
        pub const IQ2_S: u32 = 22;
        pub const IQ4_XS: u32 = 23;
        pub const IQ1_M: u32 = 29;
        pub const BF16: u32 = 30;
        pub const TQ1_0: u32 = 34;
        pub const TQ2_0: u32 = 35;
        pub const MXFP4: u32 = 39;
        pub const NVFP4: u32 = 40;
        pub const Q1_0: u32 = 41;
        pub const Q2_0: u32 = 42;
    }

    /// Bytes per metadata scalar (strings/arrays are variable and handled separately).
    pub fn metadata_ty_size(t: u32) -> usize {
        match t {
            mt::UINT8 | mt::INT8 | mt::BOOL => 1,
            mt::UINT16 | mt::INT16 => 2,
            mt::UINT32 | mt::INT32 | mt::FLOAT32 => 4,
            mt::UINT64 | mt::INT64 | mt::FLOAT64 => 8,
            _ => 0,
        }
    }

    /// Bits per weight for ggml **tensor** types, per this box's llama.cpp enum (max 43).
    /// `0.0` means an unmapped id; callers must surface it, never read it as "free".
    /// The ids a naive table gets wrong: 30 is BF16, 20 is IQ4_NL, 14 is Q6_K,
    /// 21 is IQ3_S, 39/40 are MXFP4/NVFP4, 34/35 the trellis formats, 42 is Q2_0.
    pub fn ggml_bpb(t: u32) -> f64 {
        match t {
            tt::F32 => 32.0,
            tt::F16 => 16.0,
            2 => 16.0,
            tt::Q4_0 | tt::Q4_1 | tt::Q4_3 | 7 | tt::IQ4_NL | 36 | 37 | 38 | tt::NVFP4 => 4.5,
            tt::Q5_0 => 5.0625,
            tt::Q2_K => 2.625,
            11 => 3.0625,
            tt::Q4_K => 4.5,
            tt::Q5_K => 5.625,
            tt::Q6_K => 6.5625,
            15 => 8.0,
            tt::IQ2_XXS => 2.0625,
            tt::IQ2_XS => 2.3125,
            tt::IQ3_XXS => 3.0625,
            tt::IQ1_S => 1.5625,
            tt::IQ3_S => 3.4375,
            tt::IQ2_S => 2.5,
            tt::IQ4_XS => 4.25,
            24 => 8.0,
            25 => 16.0,
            26 => 32.0,
            27 => 64.0,
            28 => 64.0,
            tt::IQ1_M => 1.75,
            tt::BF16 => 16.0,
            31..=33 => 4.5,
            tt::TQ1_0 => 1.0625,
            tt::TQ2_0 => 2.0625,
            tt::MXFP4 => 4.25,
            tt::Q1_0 => 1.0625,
            tt::Q2_0 => 2.125,
            _ => 0.0,
        }
    }

    pub fn ggml_type_name(t: u32) -> &'static str {
        match t {
            tt::F32 => "F32",
            tt::F16 => "F16",
            2 => "BF16(legacy)",
            tt::Q4_0 => "Q4_0",
            tt::Q4_1 => "Q4_1",
            tt::Q4_3 => "Q4_3",
            tt::Q5_0 => "Q5_0",
            tt::Q2_K => "Q2_K",
            11 => "Q3_K",
            tt::Q4_K => "Q4_K",
            tt::Q5_K => "Q5_K",
            tt::Q6_K => "Q6_K",
            15 => "Q8_K",
            tt::IQ2_XXS => "IQ2_XXS",
            tt::IQ2_XS => "IQ2_XS",
            tt::IQ3_XXS => "IQ3_XXS",
            tt::IQ1_S => "IQ1_S",
            tt::IQ4_NL => "IQ4_NL",
            tt::IQ3_S => "IQ3_S",
            tt::IQ2_S => "IQ2_S",
            tt::IQ4_XS => "IQ4_XS",
            tt::IQ1_M => "IQ1_M",
            tt::BF16 => "BF16",
            tt::TQ1_0 => "TQ1_0",
            tt::TQ2_0 => "TQ2_0",
            tt::MXFP4 => "MXFP4",
            tt::NVFP4 => "NVFP4",
            tt::Q1_0 => "Q1_0",
            tt::Q2_0 => "Q2_0",
            _ => "UNKNOWN",
        }
    }

    #[derive(Debug, Clone)]
    pub enum Value {
        Num(u64),
        Int(i64),
        Float(f64),
        Bool(bool),
        Str(String),
        Array { of: u32, len: u64, head: Vec<Value> },
    }

    #[derive(Debug, Clone)]
    pub struct TensorInfo {
        pub name: String,
        pub dims: Vec<u64>,
        pub ty: u32,
        pub offset: u64,
        /// Absolute byte offset of this tensor's data in the file. Filled in by the loader
        /// from `Artifact::data_start` + `offset`, so callers can read tensor bytes directly.
        pub data_offset: u64,
    }

    impl TensorInfo {
        pub fn elements(&self) -> u64 {
            self.dims.iter().product()
        }
        pub fn bytes(&self) -> u64 {
            let e = self.elements();
            (e as f64 * ggml_bpb(self.ty) / 8.0) as u64
        }
    }

    #[derive(Debug)]
    pub struct Artifact {
        pub version: u32,
        pub n_tensors: u64,
        pub n_kv: u64,
        pub dialect: Dialect,
        /// False when every key in the shard was a scalar: the layout could not be
        /// observed, so `dialect` is only the assumed default.
        pub dialect_decided: bool,
        pub fields: Vec<(String, Value)>,
        pub tensors: Vec<TensorInfo>,
        /// Start of the data section: the byte after the tensor-info table, rounded up to
        /// `general.alignment` (32 by default). V2 needs this to read mmproj weights.
        pub data_start: u64,
    }

    impl Artifact {
        /// Index of `token` in `tokenizer.ggml.tokens`, i.e. the id the engine must emit.
        /// Read from the file, never assumed: the test cross-checks `<|image_pad|>` against
        /// `qwen4exp.ple.image_token_id`, two independent sources in the same shard.
        pub fn vocab_index(&self, token: &str) -> Option<u32> {
            let arr = self.get("tokenizer.ggml.tokens")?;
            match arr {
                Value::Array { head, len, .. } => {
                    for (i, v) in head.iter().enumerate() {
                        if let Value::Str(t) = v
                            && t == token
                        {
                            return Some(i as u32);
                        }
                    }
                    if (head.len() as u64) < *len {
                        // the table was truncated by the keep limit: the id is unknown, not 0
                        None
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }

        /// `tokenizer.ggml.token_type` as u8 values (llama.cpp: NORMAL=1, CONTROL=3, USER=2,
    /// UNUSED=4, BYTE=5). CONTROL tokens are the specials the tokenizer must isolate.
    pub fn token_types(&self) -> Option<Vec<u8>> {
        self.get("tokenizer.ggml.token_type").map(|v| match v {
            Value::Array { head, .. } => head
                .iter()
                .filter_map(|x| match x {
                    // the measured file tags this array as INT16 (`of: 5`), so values arrive
                    // as Value::Int, not Value::Num — accepting only Num silently produced an
                    // empty type table and therefore NO special tokens at all.
                    Value::Num(n) => Some(*n as u8),
                    Value::Int(n) => Some(*n as u8),
                    Value::Bool(b) => Some(if *b { 1 } else { 0 }),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        })
    }

    /// The full vocab table, if it was kept.
    pub fn vocab(&self) -> Option<Vec<String>> {
        self.get("tokenizer.ggml.tokens").map(|v| match v {
            Value::Array { head, .. } => head
                .iter()
                .filter_map(|x| match x {
                    Value::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        })
    }

    /// `tokenizer.ggml.merges`, in rank order.
    pub fn merges(&self) -> Option<Vec<String>> {
        self.get("tokenizer.ggml.merges").map(|v| match v {
            Value::Array { head, .. } => head
                .iter()
                .filter_map(|x| match x {
                    Value::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        })
    }

    /// Vocab size as declared by the file.
        pub fn vocab_len(&self) -> Option<u64> {
            self.get("tokenizer.ggml.tokens")
                .and_then(|v| match v {
                    Value::Array { len, .. } => Some(*len),
                    _ => None,
                })
        }
        pub fn architecture(&self) -> Option<&str> {
            self.get("general.architecture").and_then(|v| match v {
                Value::Str(s) => Some(s.as_str()),
                _ => None,
            })
        }
        pub fn get(&self, key: &str) -> Option<&Value> {
            self.fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }
        pub fn as_u64(&self, key: &str) -> Result<u64> {
            match self.get(key) {
                Some(Value::Num(v)) => Ok(*v),
                Some(Value::Int(v)) => Ok(*v as u64),
                other => bail!("key {key} is not an unsigned integer: {other:?}"),
            }
        }
    }

    struct Cur<'a> {
        b: &'a [u8],
        o: usize,
    }
    impl<'a> Cur<'a> {
        fn take(&mut self, n: usize) -> Result<&'a [u8]> {
            if self.o + n > self.b.len() {
                bail!("short read: want {n} at {}", self.o);
            }
            let s = &self.b[self.o..self.o + n];
            self.o += n;
            Ok(s)
        }
        fn u8(&mut self) -> Result<u8> {
            Ok(self.take(1)?[0])
        }
        fn u16(&mut self) -> Result<u16> {
            let b = self.take(2)?;
            Ok(u16::from_le_bytes([b[0], b[1]]))
        }
        fn u32(&mut self) -> Result<u32> {
            let b = self.take(4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        fn u64(&mut self) -> Result<u64> {
            let b = self.take(8)?;
            Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        }
        fn f32(&mut self) -> Result<f32> {
            let b = self.take(4)?;
            Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        fn f64(&mut self) -> Result<f64> {
            let b = self.take(8)?;
            Ok(f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        }
        fn string(&mut self) -> Result<String> {
            let n = self.u64()? as usize;
            if n > 4_000_000 {
                bail!("implausible string length {n} at {}", self.o);
            }
            let b = self.take(n)?;
            Ok(String::from_utf8_lossy(b).into_owned())
        }
    }

    fn read_value(b: &[u8], off: usize, ty: u32, depth: u32, arr_id: u32) -> Result<(usize, Value)> {
        if depth > 3 {
            bail!("array nesting too deep");
        }
        let mut c = Cur { b, o: off };
        let v = match ty {
            mt::UINT8 => Value::Num(c.u8()? as u64),
            mt::INT8 => Value::Int(c.u8()? as i8 as i64),
            mt::UINT16 => Value::Num(c.u16()? as u64),
            mt::INT16 => Value::Int(c.u16()? as i16 as i64),
            mt::UINT32 => Value::Num(c.u32()? as u64),
            mt::INT32 => Value::Int(c.u32()? as i32 as i64),
            mt::FLOAT32 => Value::Float(c.f32()? as f64),
            mt::BOOL => Value::Bool(c.u8()? == 1),
            mt::STRING => Value::Str(c.string()?),
            // DIALECT TRAP: GsqRco tags ARRAY as 9, which is UINT64 in the standard
            // table. Arms are ordered, so UINT64 must be disabled whenever the active
            // dialect claims 9 for arrays, or the array header is consumed as an
            // integer and the parse desyncs from the next key on (observed: a 30 GB
            // "string length" at offset 1091 on the real shards).
            mt::UINT64 if mt::UINT64 != arr_id => Value::Num(c.u64()?),
            mt::INT64 => Value::Int(c.u64()? as i64),
            mt::FLOAT64 => Value::Float(c.f64()?),
            t if t == arr_id => {
                let of = c.u32()?;
                let len = c.u64()?;
                let mut head = Vec::new();
                if of == mt::STRING {
                    // String arrays (the BPE vocab, merges, added_tokens, chat templates) are
                    // kept IN FULL up to KEEP_STRINGS_MAX: resolving a token id needs the
                    // whole table, and 248,320 short strings is ~6 MB. Scalar arrays keep the
                    // 4-element preview (their counts live in `len`).
                    let keep = (len as usize).min(KEEP_STRINGS_MAX) as u64;
                    for i in 0..keep {
                        let (no, v) = read_value(b, c.o, of, depth + 1, arr_id)?;
                        c.o = no;
                        head.push(v);
                        let _ = i;
                    }
                    // skip the remaining elements by parsing (keeps the cursor exact)
                    for _ in keep..len {
                        let (no, _) = read_value(b, c.o, of, depth + 1, arr_id)?;
                        c.o = no;
                    }
                } else {
                    let step = metadata_ty_size(of);
                    if step == 0 {
                        bail!("array of non-scalar type {of}");
                    }
                    let total = len as usize * step;
                    if c.o + total > b.len() {
                        bail!("array of {len} x {step} B overruns the slice at {}", c.o);
                    }
                    // Scalar arrays are kept in full up to KEEP_SCALARS_MAX: `tokenizer.ggml.
                    // token_type` (248,320 int32 = 1 MB) marks the CONTROL tokens the
                    // tokenizer must not split, and a preview cannot serve that.
                    let keep = (len as usize).min(KEEP_SCALARS_MAX);
                    let peek = keep * step;
                    for _ in 0..keep {
                        let (no, v) = read_value(b, c.o, of, depth + 1, arr_id)?;
                        c.o = no;
                        head.push(v);
                    }
                    // Skip only what was NOT parsed. Advancing by `total` after parsing
                    // 4 elements over-reads by 4 elements: on `recurrent_layers`
                    // (48 bools) that is +4 B, on `head_offsets` (16 x 8 B) +32 B, and
                    // the metadata parse desyncs a few keys later (seen at 1554).
                    c.o += total - peek;
                }
                Value::Array { of, len, head }
            }
            t => bail!("unknown metadata type {t}"),
        };
        Ok((c.o, v))
    }

    /// Structural plausibility of a value of `ty` starting at `off`.
fn plausible(b: &[u8], off: usize, ty: u32, arr_id: u32) -> bool {
        if ty > mt::MAX {
            return false;
        }
        match ty {
            mt::STRING => {
                if off + 8 > b.len() {
                    return false;
                }
                let n = u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) as usize;
                n <= 4_000_000 && off + 8 + n <= b.len()
            }
            t if t == arr_id => {
                if off + 12 > b.len() {
                    return false;
                }
                let of = u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
                let len = u64::from_le_bytes(b[off + 4..off + 12].try_into().unwrap());
                if of == mt::STRING {
                    len <= 4_000_000
                } else {
                    let step = metadata_ty_size(of);
                    of <= mt::MAX && step > 0 && len < 200_000_000 && off + 12 + len as usize * step <= b.len()
                }
            }
            t => off + metadata_ty_size(t) <= b.len(),
        }
    }

    /// Parse header + KV metadata + as much of the tensor-info table as `slice` covers.
    pub fn parse_prefix(slice: &[u8]) -> Result<Artifact> {
        parse_prefix_as(slice, None)
    }

    /// As `parse_prefix`, with the dialect pinned. Continuation shards carry only scalar
    /// metadata, where the 1-byte and 4-byte type fields are indistinguishable, so the
    /// layout has to be inherited from the shard that observed it.
    pub fn parse_prefix_as(slice: &[u8], forced: Option<Dialect>) -> Result<Artifact> {
        if slice.len() < 24 || &slice[0..4] != b"GGUF" {
            bail!("not a GGUF file (magic)");
        }
        let version = u32::from_le_bytes(slice[4..8].try_into().unwrap());
        let (n_tensors, n_kv, hdr_end) = if version >= 2 {
            (
                u64::from_le_bytes(slice[8..16].try_into().unwrap()),
                u64::from_le_bytes(slice[16..24].try_into().unwrap()),
                24,
            )
        } else {
            (
                u32::from_le_bytes(slice[8..12].try_into().unwrap()) as u64,
                u32::from_le_bytes(slice[12..16].try_into().unwrap()) as u64,
                16,
            )
        };

        let mut c = Cur { b: slice, o: hdr_end };
        let mut fields = Vec::new();
        let mut dialect: Option<Dialect> = forced;
        let mut wide_hits = 0usize;
        let mut narrow_hits = 0usize;

        for _ in 0..n_kv {
            let key = c.string()?;
            let at = c.o;
            let t8 = *slice.get(at).unwrap_or(&255) as u32;
            let t32 = if at + 4 <= slice.len() {
                u32::from_le_bytes(slice[at..at + 4].try_into().unwrap())
            } else {
                999
            };
            // Scalar ids are identical across dialects, so a scalar key cannot tell them
            // apart: string (8) and array (12 standard / 9 gsq-rco) can.
            let unambiguous = matches!(t8, mt::STRING | mt::ARRAY) || matches!(t32, mt::STRING | mt::ARRAY_GSQRCO);
            let (ty, val_off, chosen) = match dialect {
                Some(Dialect::GsqRco) => (t32, at + 4, Dialect::GsqRco),
                Some(Dialect::Standard) => (t8, at + 1, Dialect::Standard),
                None => {
                    let ok_std = plausible(slice, at + 1, t8, mt::ARRAY);
                    let ok_gsq = plausible(slice, at + 4, t32, mt::ARRAY_GSQRCO);
                    if ok_gsq && !ok_std {
                        (t32, at + 4, Dialect::GsqRco)
                    } else if ok_std && !ok_gsq {
                        (t8, at + 1, Dialect::Standard)
                    } else if ok_gsq {
                        (t32, at + 4, Dialect::GsqRco)
                    } else if ok_std {
                        (t8, at + 1, Dialect::Standard)
                    } else {
                        bail!("key {key}: no plausible type at {at} (u8={t8}, u32={t32})");
                    }
                }
            };
            let (next, v) = read_value(slice, val_off, ty, 0, chosen.array_id())?;
            c.o = next;
            match chosen {
                Dialect::GsqRco => wide_hits += 1,
                Dialect::Standard => narrow_hits += 1,
            }
            if unambiguous && dialect.is_none() {
                dialect = Some(chosen);
            }
            fields.push((key, v));
        }

        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = match c.string() {
                Ok(n) => n,
                Err(_) => break,
            };
            let nd = match c.u32() {
                Ok(n) => n,
                Err(_) => break,
            };
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                match c.u64() {
                    Ok(v) => dims.push(v),
                    Err(_) => {
                        dims.clear();
                        break;
                    }
                }
            }
            if dims.len() != nd as usize {
                break;
            }
            let ty = match c.u32() {
                Ok(t) => t,
                Err(_) => break,
            };
            let offset = match c.u64() {
                Ok(o) => o,
                Err(_) => break,
            };
            tensors.push(TensorInfo { name, dims, ty, offset, data_offset: 0 });
        }
        // Data section start: the byte after the tensor-info table, rounded up to
        // `general.alignment` (GGUF default 32). Every tensor's absolute file offset is
        // data_start + its header offset; the vision loader needs this to read weights.
        let alignment = fields
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| match v {
                Value::Num(n) => Some(*n),
                _ => None,
            })
            .unwrap_or(32)
            .max(1);
        let data_start = (c.o as u64).div_ceil(alignment) * alignment;
        for t in tensors.iter_mut() {
            t.data_offset = data_start + t.offset;
        }

        let _ = (wide_hits, narrow_hits);
        Ok(Artifact {
            version,
            n_tensors,
            n_kv,
            dialect: dialect.unwrap_or(Dialect::Standard),
            dialect_decided: dialect.is_some(),
            fields,
            tensors,
            data_start,
        })
    }

    /// Read just the header + metadata prefix of a file (bounded I/O, no model download).
    pub fn probe_path(path: &std::path::Path, prefix: usize) -> Result<Artifact> {
        probe_path_as(path, prefix, None)
    }

    /// Parse a multi-shard set, propagating the dialect decided by the first shard able
    /// to decide it (GGUF v3 `split.no` / `split.count` mark the continuation shards).
    pub fn probe_shard_set(paths: &[std::path::PathBuf], prefix: usize) -> Result<Vec<Artifact>> {
        let mut out: Vec<Artifact> = Vec::new();
        let mut known: Option<Dialect> = None;
        for p in paths {
            let a = probe_path_as(p, prefix, known)?;
            if a.dialect_decided {
                known = Some(a.dialect);
            }
            out.push(a);
        }
        if let Some(d) = known {
            for (i, p) in paths.iter().enumerate() {
                if !out[i].dialect_decided {
                    out[i] = probe_path_as(p, prefix, Some(d))?;
                }
            }
        }
        Ok(out)
    }

    pub fn probe_path_as(path: &std::path::Path, prefix: usize, forced: Option<Dialect>) -> Result<Artifact> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        f.seek(SeekFrom::Start(0))?;
        let mut buf = vec![0u8; prefix];
        let n = f.read(&mut buf)?;
        buf.truncate(n);
        parse_prefix_as(&buf, forced)
    }
}

pub mod mmproj;
pub mod capacity;
pub mod qsa;
pub mod qsa_runtime;
pub mod ple;
pub mod ple_table;
pub mod sve;
pub mod yarn;
pub mod vit;
pub mod prompt;
pub mod chat;
pub mod bpe;
pub mod preprocess;
pub mod gdn;
pub mod dsa_proto;
pub mod safetensors;
pub mod scale_layout;
pub mod csf;
pub mod container;

#[cfg(kani)]
mod kani_proofs;
