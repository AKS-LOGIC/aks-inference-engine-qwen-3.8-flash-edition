//! safetensors + Hugging Face quant-config parsing for the AKS native (NVFP4/MXFP4) path.
//!
//! A1 of the approved plan. The native checkpoints we target are safetensors, so the
//! container reader is: an 8-byte little-endian header length, that many bytes of JSON
//! describing every tensor (`dtype`, `shape`, `data_offsets`), then the payload. Model
//! shards are enumerated by `model.safetensors.index.json`; the quantization recipe by
//! `hf_quant_config.json` (NVIDIA Model Optimizer writes `quant_algo: NVFP4`,
//! `group_size: 16`, a per-module `quantized_layers` map and an `exclude_modules` list —
//! the latter is how the vendor keeps attention, embeddings, head, router, PLE and HC at
//! higher precision while the routed experts go to FP4).
//!
//! Nothing here touches the GPU. The classification and per-token arithmetic is the same
//! measurement used to price every candidate checkpoint in `reference/AKS-QUANT-DECISION.md`.

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Refuse absurd header lengths rather than allocating them (real ones are 0.7-10 MB).
pub const HEADER_MAX: u64 = 64 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F64,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    Bool,
    /// 8-bit FP, 4-bit exponent, 3-bit mantissa. 1 byte per element.
    F8E4M3,
    F8E5M2,
    /// 4-bit FP, packed two per byte.
    F4E2M1,
    Other(&'static str),
}

impl Dtype {
    pub fn from_name(s: &str) -> Self {
        match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "F64" => Dtype::F64,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "U16" => Dtype::U16,
            "I16" => Dtype::I16,
            "U32" => Dtype::U32,
            "I32" => Dtype::I32,
            "U64" => Dtype::U64,
            "I64" => Dtype::I64,
            "BOOL" => Dtype::Bool,
            "F8_E4M3" => Dtype::F8E4M3,
            "F8_E5M2" => Dtype::F8E5M2,
            "F4_E2M1" => Dtype::F4E2M1,
            // Packed FP4 ships as bytes; AutoRound INT4 packs four per int32.
            _ => Dtype::Other(""),
        }
    }

    /// Storage bits per *declared element*. For packed formats the element count is the
    /// packed count, so callers must classify by file bytes, never by params (measured:
    /// AutoRound INT4 reports 16.04B "params" for 120.8B weights).
    pub fn bits(&self) -> u32 {
        match self {
            Dtype::F32 | Dtype::I32 | Dtype::U32 => 32,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 64,
            Dtype::F16 | Dtype::BF16 | Dtype::I16 | Dtype::U16 => 16,
            Dtype::U8 | Dtype::I8 | Dtype::Bool | Dtype::F8E4M3 | Dtype::F8E5M2 => 8,
            Dtype::F4E2M1 => 4,
            Dtype::Other(_) => 8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub dtype_name: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

impl Tensor {
    pub fn bytes(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }
    pub fn elems(&self) -> u64 {
        self.shape.iter().product::<u64>()
    }
}

#[derive(Debug, Clone, Default)]
pub struct Header {
    pub header_len: usize,
    pub tensors: Vec<Tensor>,
    pub metadata: serde_json::Value,
}

impl Header {
    pub fn total_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.bytes()).sum()
    }
    pub fn class_totals(&self) -> ClassBytes {
        let mut c = ClassBytes::default();
        for t in &self.tensors {
            c.add(classify(&t.name), t.bytes());
        }
        c
    }
    /// dtype -> bytes, the table that reveals a mixed-precision recipe (e.g. FP8 attention
    /// with NVFP4 experts, AutoRound INT4 in int32, a quantized n-gram table).
    pub fn dtype_bytes(&self) -> BTreeMap<String, u64> {
        let mut m = BTreeMap::new();
        for t in &self.tensors {
            *m.entry(t.dtype_name.clone()).or_insert(0) += t.bytes();
        }
        m
    }
}

/// Parse the JSON header from a buffer that starts at byte 0 of a `.safetensors` file.
pub fn parse_header(bytes: &[u8]) -> Result<Header> {
    if bytes.len() < 8 {
        bail!("short safetensors buffer ({} B)", bytes.len());
    }
    let n = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    if n > HEADER_MAX {
        bail!("implausible safetensors header length {n}");
    }
    let need = 8usize + n as usize;
    if bytes.len() < need {
        bail!(
            "header needs {need} B, buffer holds {}",
            bytes.len()
        );
    }
    let raw = &bytes[8..need];
    let value: serde_json::Value =
        serde_json::from_slice(raw).context("safetensors header is not valid JSON")?;
    let obj = value
        .as_object()
        .context("safetensors header is not a JSON object")?;
    let mut tensors = Vec::with_capacity(obj.len());
    let mut metadata = serde_json::Value::Null;
    for (name, v) in obj {
        if name == "__metadata__" {
            metadata = v.clone();
            continue;
        }
        let dtype_name = v
            .get("dtype")
            .and_then(|d| d.as_str())
            .with_context(|| format!("tensor {name} has missing or non-string dtype"))?
            .to_string();
        let shape_arr = v
            .get("shape")
            .and_then(|s| s.as_array())
            .with_context(|| format!("tensor {name} has missing or non-array shape"))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for (dim_i, x) in shape_arr.iter().enumerate() {
            let dim = x
                .as_u64()
                .with_context(|| format!("tensor {name}: shape[{dim_i}] is not a non-negative integer"))?;
            shape.push(dim);
        }
        let offs = v
            .get("data_offsets")
            .and_then(|s| s.as_array())
            .with_context(|| format!("tensor {name} has no data_offsets"))?;
        if offs.len() != 2 {
            bail!("tensor {name}: data_offsets len {}", offs.len());
        }
        let start = offs[0]
            .as_u64()
            .with_context(|| format!("tensor {name}: data_offsets[0] is not a u64"))?;
        let end = offs[1]
            .as_u64()
            .with_context(|| format!("tensor {name}: data_offsets[1] is not a u64"))?;
        ensure!(
            start <= end,
            "tensor {name}: inverted data_offsets [{start}, {end}]"
        );
        tensors.push(Tensor {
            name: name.clone(),
            dtype: Dtype::from_name(&dtype_name),
            dtype_name,
            shape,
            start,
            end,
        });
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Header {
        header_len: need,
        tensors,
        metadata,
    })
}

#[derive(Debug, Deserialize)]
pub struct Index {
    #[serde(default)]
    pub metadata: serde_json::Value,
    pub weight_map: BTreeMap<String, String>,
}

impl Index {
    pub fn total_size(&self) -> u64 {
        self.metadata
            .get("total_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    }
    pub fn shards(&self) -> Vec<String> {
        let mut v: Vec<String> = self.weight_map.values().cloned().collect();
        v.sort();
        v.dedup();
        v
    }
}

pub fn load_index_json(bytes: &[u8]) -> Result<Index> {
    serde_json::from_slice(bytes).context("model.safetensors.index.json")
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct LayerQuant {
    #[serde(default)]
    pub quant_algo: String,
    #[serde(default)]
    pub group_size: u32,
    #[serde(default)]
    pub weight_scale_encoding: Option<String>,
}

/// `hf_quant_config.json`, flattened across the two shapes Model Optimizer writes
/// (top-level keys, or everything under a `quantization` object).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct QuantConfig {
    #[serde(default)]
    pub quant_method: String,
    #[serde(default)]
    pub quant_algo: String,
    #[serde(default)]
    pub group_size: u32,
    #[serde(default)]
    pub weight_scale_encoding: Option<String>,
    #[serde(default)]
    pub kv_cache_quant_algo: Option<String>,
    #[serde(default)]
    pub exclude_modules: Vec<String>,
    #[serde(default)]
    pub ignore: Vec<String>,
    #[serde(default)]
    pub quantized_layers: BTreeMap<String, LayerQuant>,
}

impl QuantConfig {
    /// Effective bits per weight for the quantized payload: 4 + scale_bits/group_size.
    pub fn bpw(&self) -> f64 {
        let g = self.group_size.max(1) as f64;
        let scale_bits = match self.quant_algo.as_str() {
            // UE4M3 scale per group (NVFP4): 8 bits stored; csf compresses it (~4.16 measured).
            "NVFP4" => 8.0,
            "MXFP4" => 8.0,
            _ => 8.0,
        };
        4.0 + scale_bits / g
    }
}

pub fn load_hf_quant_config(bytes: &[u8]) -> Result<QuantConfig> {
    let v: serde_json::Value = serde_json::from_slice(bytes).context("hf_quant_config.json")?;
    if let Some(q) = v.get("quantization") {
        let mut cfg: QuantConfig = serde_json::from_value(q.clone()).context("quantization block")?;
        if let Some(p) = v.get("producer").and_then(|p| p.get("name")) {
            cfg.quant_method = p.as_str().unwrap_or("").to_string();
        }
        return Ok(cfg);
    }
    serde_json::from_value(v).context("hf_quant_config top level")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Class {
    RoutedExperts,
    Ple,
    Vision,
    Mtp,
    #[default]
    Hot,
}

/// Name-based classification, the same rules used to price NVIDIA, tjengbudi, XQ and the
/// local IQ3_S files. Order matters: MTP experts belong to the drafter, and `shared_expert`
/// is dense (read by every token), not a routed slot.
pub fn classify(name: &str) -> Class {
    let x = name.to_lowercase();
    if x.contains("visual") || x.contains("vision") || x.contains("mmproj") {
        return Class::Vision;
    }
    if x.contains("ngram") || x.contains("per_layer") || x.contains(".ple") || x.contains("ple_")
    {
        return Class::Ple;
    }
    if x.contains("mtp") || x.contains("draft") {
        return Class::Mtp;
    }
    if (x.contains("experts") || x.contains("_exps") || x.contains(".exps."))
        && !x.contains("shared")
    {
        return Class::RoutedExperts;
    }
    Class::Hot
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ClassBytes {
    pub routed_experts: u64,
    pub ple: u64,
    pub vision: u64,
    pub mtp: u64,
    pub hot: u64,
    pub tensors: usize,
}

impl ClassBytes {
    pub fn add(&mut self, c: Class, bytes: u64) {
        self.tensors += 1;
        match c {
            Class::RoutedExperts => self.routed_experts += bytes,
            Class::Ple => self.ple += bytes,
            Class::Vision => self.vision += bytes,
            Class::Mtp => self.mtp += bytes,
            Class::Hot => self.hot += bytes,
        }
    }

    /// Decode traffic per token, in GB.
    ///
    /// * routed experts: `top_k / n_experts` of the file (10 of 512 per layer),
    /// * hot trunk: read in full every token,
    /// * n-gram table: `rows_per_token` rows of `total_rows` (128 shards x 1 row),
    /// * vision: not on the decode path (per image).
    pub fn per_token_gb(&self, top_k: u32, n_experts: u32, rows_per_token: u64, total_rows: u64) -> f64 {
        let f_exp = top_k as f64 / n_experts.max(1) as f64;
        let f_ple = if total_rows > 0 {
            rows_per_token as f64 / total_rows as f64
        } else {
            0.0
        };
        (self.routed_experts as f64 * f_exp + self.hot as f64 + self.ple as f64 * f_ple) / 1e9
    }
}

/// Read the leading `prefix` bytes of a file and parse its safetensors header.
pub fn probe_path(path: &Path, prefix: usize) -> Result<Header> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = vec![0u8; prefix];
    let n = f.read(&mut buf)?;
    buf.truncate(n);
    parse_header(&buf).with_context(|| format!("parse header {}", path.display()))
}

/// Pread one tensor's bytes from its shard. The range is `(start, end)`, len
/// derived from the pair and asserted against the shape's declared width, per
/// the (start,end)-as-(at,len) trap recorded for this workspace.
pub fn read_tensor_bytes(path: &Path, header: &Header, t: &Tensor) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    ensure!(t.end >= t.start, "{}: end {} < start {}", t.name, t.end, t.start);
    let len = (t.end - t.start) as usize;
    let elems: usize = t.shape.iter().map(|&d| d as usize).product();
    let width_bits = elems
        .checked_mul(t.dtype.bits() as usize)
        .with_context(|| format!("{}: width overflow", t.name))?;
    let bytes_from_shape = width_bits.div_ceil(8);
    ensure!(
        len == bytes_from_shape,
        "{}: range says {len} B, shape {elems} elems x {} bits says {bytes_from_shape}",
        t.name,
        t.dtype.bits()
    );
    let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    f.seek(SeekFrom::Start(header.header_len as u64 + t.start))
        .with_context(|| format!("{}: seek", t.name))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .with_context(|| format!("{}: read {len} B at {}", t.name, path.display()))?;
    Ok(buf)
}

/// Pread one tensor's bytes using an already opened file handle to avoid repeated open syscalls.
pub fn read_tensor_bytes_from_file(f: &mut std::fs::File, header: &Header, t: &Tensor) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    ensure!(t.end >= t.start, "{}: end {} < start {}", t.name, t.end, t.start);
    let len = (t.end - t.start) as usize;
    f.seek(SeekFrom::Start(header.header_len as u64 + t.start))
        .with_context(|| format!("{}: seek", t.name))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .with_context(|| format!("{}: read {len} B", t.name))?;
    Ok(buf)
}

/// A borrowed view of a tensor ready to be written to a `.safetensors` file.
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [u64],
    pub data: &'a [u8],
}

/// Write tensors to a `.safetensors` file according to the official specification:
/// 8-byte LE header length, UTF-8 JSON header metadata, then raw tensor byte buffers.
pub fn write_safetensors(
    path: &Path,
    tensors: &[TensorView],
    metadata: Option<&serde_json::Value>,
) -> Result<()> {
    use std::fs::File;
    use std::io::{BufWriter, Write};

    let mut map = serde_json::Map::new();
    if let Some(m) = metadata {
        map.insert("__metadata__".to_string(), m.clone());
    }

    let mut cur_offset = 0u64;
    for t in tensors {
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_string(), serde_json::Value::String(t.dtype.to_string()));
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(t.shape.iter().map(|&s| serde_json::Value::from(s)).collect()),
        );
        let end_offset = cur_offset + t.data.len() as u64;
        entry.insert("data_offsets".to_string(), serde_json::json!([cur_offset, end_offset]));
        cur_offset = end_offset;
        map.insert(t.name.to_string(), serde_json::Value::Object(entry));
    }

    let json_bytes = serde_json::to_vec(&serde_json::Value::Object(map))?;
    let header_len = json_bytes.len() as u64;

    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(&json_bytes)?;

    for t in tensors {
        file.write_all(t.data)?;
    }
    file.flush()?;
    Ok(())
}
