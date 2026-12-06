//! SVE1 (Strata Vision Embeddings) binary format parser and writer.
//!
//! Magic: 0x31455653 ('SVE1')
//! Header: [int32 magic, int32 n, int32 nx, int32 ny, int32 n_embd]
//! Followed by: n * n_embd IEEE 754 float32 values.

use anyhow::{ensure, Result};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

pub const SVE_MAGIC: i32 = 0x31455653; // 'SVE1'

#[derive(Debug, Clone, PartialEq)]
pub struct SveRecord {
    pub n: usize,
    pub nx: usize,
    pub ny: usize,
    pub n_embd: usize,
    pub embeddings: Vec<f32>,
}

impl SveRecord {
    pub fn new(n: usize, nx: usize, ny: usize, n_embd: usize, embeddings: Vec<f32>) -> Result<Self> {
        ensure!(nx * ny == n, "grid dimension mismatch: {nx} * {ny} != {n}");
        ensure!(
            embeddings.len() == n * n_embd,
            "embeddings buffer length mismatch: expected {}, got {}",
            n * n_embd,
            embeddings.len()
        );
        Ok(SveRecord {
            n,
            nx,
            ny,
            n_embd,
            embeddings,
        })
    }

    /// Read all SVE records from a binary file.
    pub fn read_file(path: &Path) -> Result<Vec<SveRecord>> {
        let mut file = File::open(path)?;
        let mut records = Vec::new();
        let mut hdr_buf = [0u8; 20];

        while let Ok(()) = file.read_exact(&mut hdr_buf) {
            let magic = i32::from_le_bytes(hdr_buf[0..4].try_into().unwrap());
            ensure!(
                magic == SVE_MAGIC,
                "invalid SVE magic: expected {:#x}, got {:#x}",
                SVE_MAGIC,
                magic
            );
            let n = i32::from_le_bytes(hdr_buf[4..8].try_into().unwrap());
            let nx = i32::from_le_bytes(hdr_buf[8..12].try_into().unwrap());
            let ny = i32::from_le_bytes(hdr_buf[12..16].try_into().unwrap());
            let n_embd = i32::from_le_bytes(hdr_buf[16..20].try_into().unwrap());

            ensure!(n > 0 && nx > 0 && ny > 0 && n_embd > 0, "non-positive header dimensions");
            ensure!((nx as usize) * (ny as usize) == (n as usize), "grid {}x{} != {}", nx, ny, n);

            let total_floats = (n as usize) * (n_embd as usize);
            let mut byte_buf = vec![0u8; total_floats * 4];
            file.read_exact(&mut byte_buf)?;

            let mut embeddings = Vec::with_capacity(total_floats);
            for chunk in byte_buf.as_chunks::<4>().0 {
                embeddings.push(f32::from_le_bytes(*chunk));
            }

            records.push(SveRecord {
                n: n as usize,
                nx: nx as usize,
                ny: ny as usize,
                n_embd: n_embd as usize,
                embeddings,
            });
        }

        ensure!(!records.is_empty(), "empty SVE file: {}", path.display());
        Ok(records)
    }

    /// Write SVE records to a binary file.
    pub fn write_file(path: &Path, records: &[SveRecord]) -> Result<()> {
        let mut file = File::create(path)?;
        for rec in records {
            ensure!(rec.nx * rec.ny == rec.n, "grid dimension mismatch");
            ensure!(
                rec.embeddings.len() == rec.n * rec.n_embd,
                "embeddings buffer size mismatch"
            );
            file.write_all(&SVE_MAGIC.to_le_bytes())?;
            file.write_all(&(rec.n as i32).to_le_bytes())?;
            file.write_all(&(rec.nx as i32).to_le_bytes())?;
            file.write_all(&(rec.ny as i32).to_le_bytes())?;
            file.write_all(&(rec.n_embd as i32).to_le_bytes())?;

            for &val in &rec.embeddings {
                file.write_all(&val.to_le_bytes())?;
            }
        }
        file.flush()?;
        Ok(())
    }
}
