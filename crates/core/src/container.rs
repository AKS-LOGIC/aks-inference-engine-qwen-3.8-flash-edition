//! `.aksie` container format: single-file, 128-byte aligned, zero-copy mmap
//! container optimized for Blackwell (sm_120) fast prefill and decode.
//!
//! File Extension: `.aksie`
//! Magic: `b"AKSIE\x01\x00\x00"` (8 bytes)
//! Header Layout:
//!   [0..8]:   Magic b"AKSIE\x01\x00\x00"
//!   [8..16]:  meta_offset: u64 (little-endian)
//!   [16..24]: meta_len:    u64 (little-endian)
//!   [24..128]: alignment padding
//! Payloads start at 128 (128-byte aligned).
//! Metadata is written at the end of the file at `meta_offset`.

use anyhow::{ensure, Context, Result};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::ops::Range;
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;

pub const AKSIE_MAGIC: &[u8; 8] = b"AKSIE\x01\x00\x00";
pub const ALIGNMENT: usize = 128;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AksieMetadata {
    pub model_name: String,
    pub arch: String,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub tensors: BTreeMap<String, TensorDescriptor>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDescriptor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub size: u64,
}

/// A page-rounded registration interval relative to the mapping base.
/// Contains no pointers and does not own or register the mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MappingPageRange {
    pub offset: usize,
    pub len: usize,
}

fn page_covered_end(end: usize, page_size: usize) -> Result<usize> {
    let remainder = end & (page_size - 1);
    if remainder == 0 {
        Ok(end)
    } else {
        end.checked_add(page_size - remainder)
            .context("page-covered extent overflow")
    }
}

pub struct AksieReader {
    mmap: Mmap,
    /// Open read-only descriptor retained alongside `mmap` so
    /// `posix_fadvise(POSIX_FADV_DONTNEED)` can evict clean file page-cache
    /// pages after H2D upload (`MADV_DONTNEED` on `MAP_SHARED` only unmaps
    /// process PTEs). `None` only in anonymous-mmap unit test fixtures.
    #[cfg(unix)]
    fd: Option<OwnedFd>,
    pub metadata: AksieMetadata,
}

impl AksieReader {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        // Sequential-access advice: without it the kernel faults this mapping in
        // one 4 KiB page at a time and a full-container scan measures ~4.6 GB/s
        // on this NVMe while `dd` and pread reach 22 GB/s. MEASURED on the 68 GB
        // container: plain mmap scan 4.64 GB/s, MADV_SEQUENTIAL 22.69 GB/s,
        // pread 8 MiB 22.20 GB/s. Also set the fd-level hint for readers that
        // use pread on the same descriptor.
        unsafe {
            libc::madvise(mmap.as_ptr() as *mut libc::c_void, mmap.len(), libc::MADV_SEQUENTIAL);
            #[cfg(unix)]
            libc::posix_fadvise(
                f.as_raw_fd(),
                0,
                0,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }
        ensure!(
            mmap.len() >= 24,
            "file too small for .aksie header: {} B",
            mmap.len()
        );
        ensure!(
            &mmap[..8] == AKSIE_MAGIC,
            "invalid .aksie magic bytes: {:?}",
            &mmap[..8]
        );

        let meta_offset = u64::from_le_bytes(mmap[8..16].try_into().unwrap());
        let meta_len = u64::from_le_bytes(mmap[16..24].try_into().unwrap());
        let meta_end = meta_offset.checked_add(meta_len).context("metadata range overflow")?;
        let meta_offset = usize::try_from(meta_offset).context("metadata offset exceeds usize")?;
        let meta_end = usize::try_from(meta_end).context("metadata end exceeds usize")?;
        ensure!(
            meta_end <= mmap.len(),
            "truncated .aksie metadata: needs {} B, got {} B",
            meta_end,
            mmap.len()
        );

        let metadata: AksieMetadata = serde_json::from_slice(&mmap[meta_offset..meta_end])
            .context("parse .aksie metadata JSON")?;

        Ok(Self {
            mmap,
            #[cfg(unix)]
            fd: Some(OwnedFd::from(f)),
            metadata,
        })
    }

    /// Returns `true` when this reader holds a backing file descriptor for
    /// `posix_fadvise` page-cache eviction (always `true` for [`Self::open`]).
    pub fn has_fd(&self) -> bool {
        #[cfg(unix)]
        {
            self.fd.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Borrow the raw backing file descriptor for read-only `MAP_PRIVATE` PLE pinning.
    #[cfg(unix)]
    pub fn raw_fd(&self) -> Option<std::os::unix::io::RawFd> {
        self.fd.as_ref().map(|f| f.as_raw_fd())
    }

    /// Drop process PTEs (`MADV_DONTNEED`) and Linux file page-cache pages
    /// (`POSIX_FADV_DONTNEED`) for a contiguous byte range of the `.aksie`
    /// container.
    ///
    /// Aligns `[byte_off, byte_off + byte_len)` outward to 4 KiB page
    /// boundaries (clamped to `self.mmap.len()`), and never calls
    /// `posix_fadvise` with `len == 0` (which means "through EOF" in POSIX).
    /// Best-effort: kernel advice errors are ignored so eviction hints never
    /// fail a load.
    pub fn drop_file_range(&self, byte_off: u64, byte_len: u64) -> Result<()> {
        if byte_len == 0 {
            return Ok(());
        }
        const PAGE: u64 = 4096;
        let mapping_len = self.mmap.len() as u64;
        let start = (byte_off & !(PAGE - 1)).min(mapping_len);
        let raw_end = byte_off.saturating_add(byte_len).min(mapping_len);
        if raw_end <= start {
            return Ok(());
        }
        let end = raw_end.div_ceil(PAGE).saturating_mul(PAGE).min(mapping_len);
        if end <= start {
            return Ok(());
        }
        let aligned_len = end - start;
        // SAFETY: `start..end` is clamped within `0..self.mmap.len()` inside
        // this process's read-only shared mapping, and `aligned_len > 0`.
        unsafe {
            let _ = libc::madvise(
                self.mmap.as_ptr().add(start as usize) as *mut libc::c_void,
                aligned_len as usize,
                libc::MADV_DONTNEED,
            );
            #[cfg(unix)]
            if let Some(fd) = self.fd.as_ref()
                && let (Ok(off), Ok(len)) = (
                    libc::off_t::try_from(start),
                    libc::off_t::try_from(aligned_len),
                )
                && len > 0
            {
                let _ = libc::posix_fadvise(
                    fd.as_raw_fd(),
                    off,
                    len,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        Ok(())
    }

    /// Drop the page cache for one tensor's byte range (page-aligned, read-only
    /// shared mapping + `POSIX_FADV_DONTNEED` on the backing `OwnedFd`). Used
    /// after a tensor has been copied to VRAM so host page cache is left for
    /// the PLE shards, which the GPU/CPU still reads.
    pub fn drop_tensor_pages(&self, name: &str) -> Result<()> {
        let desc = self
            .metadata
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found in .aksie container"))?;
        self.drop_file_range(desc.offset, desc.size)
    }

    /// Merge and drop process PTEs and kernel page cache across many tensors in
    /// `O(merged_spans)` syscalls. Unknown or empty tensors are skipped
    /// best-effort.
    pub fn drop_tensors_pages(&self, names: &[&str]) -> Result<()> {
        if names.is_empty() {
            return Ok(());
        }
        const PAGE: usize = 4096;
        let mut ranges = Vec::with_capacity(names.len());
        for &name in names {
            let Ok(bytes) = self.tensor_range(name) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            let start = bytes.start & !(PAGE - 1);
            let Ok(end) = page_covered_end(bytes.end, PAGE) else {
                continue;
            };
            let end = end.min(self.mmap.len());
            if end > start {
                ranges.push(MappingPageRange {
                    offset: start,
                    len: end - start,
                });
            }
        }
        if ranges.is_empty() {
            return Ok(());
        }
        ranges.sort_unstable_by_key(|range| range.offset);
        let mut merged = 0usize;
        for index in 0..ranges.len() {
            let next = ranges[index];
            if merged > 0 {
                let previous = &mut ranges[merged - 1];
                let previous_end = previous.offset + previous.len;
                if next.offset <= previous_end {
                    previous.len = previous_end.max(next.offset + next.len) - previous.offset;
                    continue;
                }
            }
            ranges[merged] = next;
            merged += 1;
        }
        ranges.truncate(merged);
        for range in &ranges {
            self.drop_file_range(range.offset as u64, range.len as u64)?;
        }
        Ok(())
    }

    /// Checked byte offsets into the actual mapping. Empty tensors are valid
    /// only when their offset is at or before the mapping end.
    pub fn tensor_range(&self, name: &str) -> Result<Range<usize>> {
        let desc = self
            .metadata
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found in .aksie container"))?;
        let end = desc.offset.checked_add(desc.size)
            .with_context(|| format!("tensor {name} range overflow"))?;
        let start = usize::try_from(desc.offset).context("tensor offset exceeds usize")?;
        let end = usize::try_from(end).context("tensor end exceeds usize")?;
        ensure!(
            end <= self.mmap.len(),
            "tensor {name} range {}..{} out of file bounds {}",
            start,
            end,
            self.mmap.len()
        );
        Ok(start..end)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        Ok(&self.mmap[self.tensor_range(name)?])
    }

    /// The caller must retain this reader until all device access has completed.
    pub fn mapping_base(&self) -> *const u8 {
        self.mmap.as_ptr()
    }

    pub fn mapping_len(&self) -> usize {
        self.mmap.len()
    }

    /// Page-covered offsets can exceed readable bytes in the final partial page.
    pub fn plan_tensor_page_ranges(
        &self,
        names: &[&str],
        page_size: usize,
    ) -> Result<Vec<MappingPageRange>> {
        ensure!(page_size.is_power_of_two(), "page size must be a nonzero power of two");
        let mapping_end = page_covered_end(self.mmap.len(), page_size)?;
        let mut ranges = Vec::with_capacity(names.len());
        for name in names {
            let bytes = self.tensor_range(name)?;
            if bytes.is_empty() {
                continue;
            }
            let start = bytes.start & !(page_size - 1);
            let end = page_covered_end(bytes.end, page_size)?;
            ensure!(end <= mapping_end, "page range exceeds page-covered mapping");
            ranges.push(MappingPageRange { offset: start, len: end - start });
        }
        ranges.sort_unstable_by_key(|range| range.offset);
        let mut merged = 0;
        for index in 0..ranges.len() {
            let next = ranges[index];
            if merged > 0 {
                let previous = &mut ranges[merged - 1];
                let previous_end = previous.offset + previous.len;
                if next.offset <= previous_end {
                    previous.len = previous_end.max(next.offset + next.len) - previous.offset;
                    continue;
                }
            }
            ranges[merged] = next;
            merged += 1;
        }
        ranges.truncate(merged);
        Ok(ranges)
    }
}

pub struct AksieWriter {
    file: File,
    tensors: BTreeMap<String, TensorDescriptor>,
    metadata: AksieMetadata,
    current_offset: u64,
}

impl AksieWriter {
    pub fn create(path: &Path, metadata: AksieMetadata) -> Result<Self> {
        let mut file = File::create(path).with_context(|| format!("create {}", path.display()))?;
        // Pre-allocate 128 bytes for header and alignment
        file.write_all(&[0u8; ALIGNMENT])?;
        Ok(Self {
            file,
            tensors: BTreeMap::new(),
            metadata,
            current_offset: ALIGNMENT as u64,
        })
    }

    pub fn write_tensor(
        &mut self,
        name: &str,
        dtype: &str,
        shape: &[usize],
        bytes: &[u8],
    ) -> Result<()> {
        let pad = (ALIGNMENT - (self.current_offset as usize % ALIGNMENT)) % ALIGNMENT;
        if pad > 0 {
            let zeros = [0u8; ALIGNMENT];
            self.file.write_all(&zeros[..pad])?;
            self.current_offset += pad as u64;
        }

        let offset = self.current_offset;
        self.file.write_all(bytes)?;
        let size = bytes.len() as u64;
        self.current_offset += size;

        self.tensors.insert(
            name.to_string(),
            TensorDescriptor {
                dtype: dtype.to_string(),
                shape: shape.to_vec(),
                offset,
                size,
            },
        );
        Ok(())
    }

    pub fn finish(mut self) -> Result<()> {
        // Pad to 128-byte alignment before writing metadata
        let pad = (ALIGNMENT - (self.current_offset as usize % ALIGNMENT)) % ALIGNMENT;
        if pad > 0 {
            let zeros = [0u8; ALIGNMENT];
            self.file.write_all(&zeros[..pad])?;
            self.current_offset += pad as u64;
        }

        let meta_offset = self.current_offset;
        self.metadata.tensors = self.tensors;
        let meta_json = serde_json::to_vec(&self.metadata)?;
        let meta_len = meta_json.len() as u64;

        // Write metadata at the end of the file
        self.file.write_all(&meta_json)?;
        self.file.flush()?;

        // Write 24-byte header at offset 0
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(AKSIE_MAGIC)?;
        self.file.write_all(&meta_offset.to_le_bytes())?;
        self.file.write_all(&meta_len.to_le_bytes())?;
        self.file.flush()?;
        Ok(())
    }
}
