//! Safetensors shard reader used by the offline `.aksie` packer (`pack.rs`).
//!
//! Serving loads pre-tiled NVFP4 routed experts straight from `.aksie` via `aksie_loader.rs`.

use aks_core::safetensors::{self, Header, Tensor};
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub struct ShardSet {
    pub root: PathBuf,
    pub index: safetensors::Index,
    headers: BTreeMap<String, Header>,
    files: BTreeMap<String, std::fs::File>,
}

impl ShardSet {
    pub fn open(root: &Path) -> Result<Self> {
        let idx_bytes = std::fs::read(root.join("model.safetensors.index.json"))
            .context("read model.safetensors.index.json")?;
        let index = safetensors::load_index_json(&idx_bytes)?;
        Ok(Self {
            root: root.to_path_buf(),
            index,
            headers: BTreeMap::new(),
            files: BTreeMap::new(),
        })
    }

    fn shard_header(&mut self, shard: &str) -> Result<&Header> {
        if !self.headers.contains_key(shard) {
            let h = safetensors::probe_path(&self.root.join(shard), 16 << 20)
                .with_context(|| format!("header {shard}"))?;
            self.headers.insert(shard.to_string(), h);
        }
        Ok(&self.headers[shard])
    }

    fn get_file(&mut self, shard: &str) -> Result<&mut std::fs::File> {
        if !self.files.contains_key(shard) {
            let f = std::fs::File::open(self.root.join(shard))
                .with_context(|| format!("open shard {shard}"))?;
            self.files.insert(shard.to_string(), f);
        }
        Ok(self.files.get_mut(shard).unwrap())
    }

    pub fn tensor(&mut self, name: &str) -> Result<Tensor> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("{name} not in index"))?
            .clone();
        let h = self.shard_header(&shard)?;
        h.tensors
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("{name} in {shard}"))
            .cloned()
    }

    pub fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("{name} not in index"))?
            .clone();
        let t = self.tensor(name)?;
        let h = self.shard_header(&shard)?.clone();
        let f = self.get_file(&shard)?;
        safetensors::read_tensor_bytes_from_file(f, &h, &t)
            .with_context(|| format!("read {name}"))
    }
}
