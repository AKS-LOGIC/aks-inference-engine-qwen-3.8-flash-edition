//! Image preprocessing for the vision path (V2): bytes -> normalized RGB at the model's grid.
//!
//! Everything here is pinned to measured facts from the sidecar:
//! * `clip.vision.patch_size = 16`, `spatial_merge_size = 2` -> the grid factor is 16*2 = 32,
//!   so width and height must be multiples of 32 (each 2x2 patch block becomes one token).
//! * `v.position_embd.weight [1152, 2304]` -> at most 2,304 patches, i.e. 589,824 pixels
//!   (768x768). That is a hard ceiling, not a preference: past it there are no positions.
//! * `clip.vision.image_mean = image_std = [0.5, 0.5, 0.5]` -> pixels map to [-1, 1].
//!
//! Codecs come from crates already in the offline cache (`jpeg-decoder` 0.3.2, `png` 0.17),
//! so no download is needed. Media type is sniffed from bytes, never trusted from the label.

use crate::mmproj::VisionGeom;
use crate::prompt::Media;
use anyhow::Result;

#[derive(Debug, Clone, PartialEq)]
pub struct Rgb8 {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>, // row-major, 3 bytes per pixel
}

#[derive(Debug, Clone, Copy)]
pub struct Preproc {
    pub patch: usize,
    pub merge: usize,
    /// Grid quantum: `patch * merge` pixels per merged token row/column.
    pub factor: usize,
    /// Hard patch ceiling from the position-embedding table.
    pub max_patches: usize,
    pub min_pixels: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Preproc {
    pub fn from_geom(g: &VisionGeom, max_patches: usize) -> Preproc {
        let patch = g.patch.max(1) as usize;
        let merge = g.merge.max(1) as usize;
        Preproc {
            patch,
            merge,
            factor: patch * merge,
            max_patches: max_patches.max(1),
            // one merged block is the smallest legal image
            min_pixels: patch * merge * patch * merge,
            mean: [0.5; 3],
            std: [0.5; 3],
        }
    }
    pub fn max_pixels(&self) -> usize {
        self.max_patches * self.patch * self.patch
    }
    /// The grid a resized image yields, in patches.
    pub fn grid(&self, w: usize, h: usize) -> (usize, usize) {
        (w / self.patch, h / self.patch)
    }

    /// Qwen-style "smart resize": round to the grid factor, then pull the area inside
    /// [min_pixels, max_pixels] while preserving aspect.
    pub fn smart_resize(&self, w: usize, h: usize) -> (usize, usize) {
        let f = self.factor;
        let r = |v: usize| ((v as f64 / f as f64).round() as usize).max(1) * f;
        let mut nw = r(w);
        let mut nh = r(h);
        let area = nw * nh;
        let max_px = self.max_pixels();
        if area > max_px {
            let beta = (area as f64 / max_px as f64).sqrt();
            nw = ((w as f64 / beta).floor() as usize).max(f);
            nh = ((h as f64 / beta).floor() as usize).max(f);
            nw -= nw % f;
            nh -= nh % f;
            nw = nw.max(f);
            nh = nh.max(f);
        } else if area < self.min_pixels {
            let beta = (self.min_pixels as f64 / area.max(1) as f64).sqrt();
            nw = ((w as f64 * beta).ceil() as usize).max(f);
            nh = ((h as f64 * beta).ceil() as usize).max(f);
            nw += (f - nw % f) % f;
            nh += (f - nh % f) % f;
            nw = nw.max(f);
            nh = nh.max(f);
        }
        (nw, nh)
    }

    /// Decode bytes into RGB8 (JPEG baseline/progressive, PNG, grayscale expanded).
    pub fn decode(bytes: &[u8]) -> Result<Rgb8> {
        match Media::sniff(bytes) {
            Media::Jpeg => {
                // jpeg-decoder 0.3 resolves the colour space itself (see
                // `determine_color_transform`) and reports it in `pixel_format`; there is no
                // output-colour setter any more, so the format is matched, not assumed.
                let mut d = jpeg_decoder::Decoder::new(bytes);
                let raw = d.decode().map_err(|e| anyhow::anyhow!("jpeg decode: {e}"))?;
                let info = d.info().ok_or_else(|| anyhow::anyhow!("jpeg: no frame info"))?;
                let (w, h) = (info.width as usize, info.height as usize);
                use jpeg_decoder::PixelFormat::*;
                let data = match info.pixel_format {
                    RGB24 if raw.len() == w * h * 3 => raw,
                    L8 => {
                        anyhow::ensure!(raw.len() == w * h, "jpeg gray: {} bytes for {w}x{h}", raw.len());
                        let mut o = Vec::with_capacity(w * h * 3);
                        for &v in raw.iter() {
                            o.extend_from_slice(&[v, v, v]);
                        }
                        o
                    }
                    L16 => {
                        anyhow::ensure!(raw.len() == w * h * 2, "jpeg 16-bit gray size");
                        let mut o = Vec::with_capacity(w * h * 3);
                        for px in raw.as_chunks::<2>().0 {
                            // big-endian samples; the high byte is the 8-bit value
                            let v = px[0];
                            o.extend_from_slice(&[v, v, v]);
                        }
                        o
                    }
                    CMYK32 => anyhow::bail!(
                        "JPEG CMYK ({w}x{h}): the tower takes RGB; convert at the client"
                    ),
                    other => anyhow::bail!(
                        "jpeg pixel_format {other:?} with {} bytes for {w}x{h}",
                        raw.len()
                    ),
                };
                debug_assert_eq!(data.len(), w * h * 3);
                Ok(Rgb8 { w, h, data })
            }
            Media::Png => {
                // png 0.17.16 has no Expander (that is 0.18): decode natively and map every
                // colour type to RGB8 here, so a palette, gray, or 16-bit PNG cannot slip
                // through as silently wrong pixels.
                let dec = png::Decoder::new(std::io::Cursor::new(bytes));
                let mut reader = dec
                    .read_info()
                    .map_err(|e| anyhow::anyhow!("png header: {e}"))?;
                let mut buf = vec![0u8; reader.output_buffer_size()];
                let out = reader
                    .next_frame(&mut buf)
                    .map_err(|e| anyhow::anyhow!("png data: {e}"))?;
                let (w, h) = (out.width as usize, out.height as usize);
                use png::{BitDepth, ColorType};
                let bytes_per_sample = match out.bit_depth {
                    BitDepth::Eight => 1,
                    BitDepth::Sixteen => 2,
                    other => anyhow::bail!(
                        "png bit depth {other:?} (sub-byte) is not supported by the vision path"
                    ),
                };
                let samples = out.color_type.samples();
                let need = w * h * samples * bytes_per_sample;
                anyhow::ensure!(buf.len() >= need, "png buffer {} < {need}", buf.len());
                let mut data = Vec::with_capacity(w * h * 3);
                match out.color_type {
                    ColorType::Rgb => {
                        for i in 0..w * h {
                            let k = i * 3 * bytes_per_sample;
                            data.extend_from_slice(&[buf[k], buf[k + bytes_per_sample], buf[k + 2 * bytes_per_sample]]);
                        }
                    }
                    ColorType::Rgba => {
                        for i in 0..w * h {
                            let k = i * 4 * bytes_per_sample;
                            data.extend_from_slice(&[buf[k], buf[k + bytes_per_sample], buf[k + 2 * bytes_per_sample]]);
                        }
                    }
                    ColorType::Grayscale => {
                        for i in 0..w * h {
                            let v = buf[i * bytes_per_sample];
                            data.extend_from_slice(&[v, v, v]);
                        }
                    }
                    ColorType::GrayscaleAlpha => {
                        for i in 0..w * h {
                            let v = buf[i * 2 * bytes_per_sample];
                            data.extend_from_slice(&[v, v, v]);
                        }
                    }
                    ColorType::Indexed => {
                        anyhow::ensure!(bytes_per_sample == 1, "16-bit indexed PNG is not valid");
                        let pal = reader
                            .info()
                            .palette
                            .clone()
                            .ok_or_else(|| anyhow::anyhow!("indexed PNG without a palette"))?;
                        for &idx in buf.iter().take(w * h) {
                            let o = (idx as usize) * 3;
                            anyhow::ensure!(pal.len() >= o + 3, "palette index {idx} out of range");
                            data.extend_from_slice(&pal[o..o + 3]);
                        }
                    }
                }
                debug_assert_eq!(data.len(), w * h * 3);
                Ok(Rgb8 { w, h, data })
            }
            other => anyhow::bail!(
                "image codec for {} is not built in (JPEG and PNG are)",
                other.as_str()
            ),
        }
    }

    /// Bilinear resize. Same-size input is an exact copy (the identity case the tests pin).
    pub fn resize(&self, src: &Rgb8, nw: usize, nh: usize) -> Rgb8 {
        if (src.w, src.h) == (nw, nh) {
            return src.clone();
        }
        let mut out = vec![0u8; nw * nh * 3];
        // map the destination pixel centre back to source coordinates
        let sx = |x: usize| (x as f64 + 0.5) * src.w as f64 / nw as f64 - 0.5;
        let sy = |y: usize| (y as f64 + 0.5) * src.h as f64 / nh as f64 - 0.5;
        for y in 0..nh {
            let fy = sy(y);
            let y0 = fy.floor() as isize;
            let wy = (fy - y0 as f64) as f32;
            for x in 0..nw {
                let fx = sx(x);
                let x0 = fx.floor() as isize;
                let wx = (fx - x0 as f64) as f32;
                for c in 0..3 {
                    let g = |dx: isize, dy: isize| -> f32 {
                        let xx = (x0 + dx).clamp(0, src.w as isize - 1) as usize;
                        let yy = (y0 + dy).clamp(0, src.h as isize - 1) as usize;
                        src.data[(yy * src.w + xx) * 3 + c] as f32
                    };
                    let a = g(0, 0) * (1.0 - wx) + g(1, 0) * wx;
                    let b = g(0, 1) * (1.0 - wx) + g(1, 1) * wx;
                    let v = (a * (1.0 - wy) + b * wy).round().clamp(0.0, 255.0);
                    out[(y * nw + x) * 3 + c] = v as u8;
                }
            }
        }
        Rgb8 {
            w: nw,
            h: nh,
            data: out,
        }
    }

    /// `(v/255 - mean)/std`, in the patchified order the tower expects (row-major RGB).
    pub fn normalize(&self, img: &Rgb8) -> Vec<f32> {
        let n = img.w * img.h;
        let mut out = vec![0.0f32; n * 3];
        for i in 0..n {
            for c in 0..3 {
                out[i * 3 + c] = (img.data[i * 3 + c] as f32 / 255.0 - self.mean[c]) / self.std[c];
            }
        }
        out
    }

    /// Dimensions from the encoded header alone — no pixel decode. Used to price an image's
    /// visual tokens (and reject absurd sizes) before any work is spent on it. Validated
    /// against `decode` in `dims_agrees_with_the_full_decoder`, so the two cannot drift.
    pub fn dims(bytes: &[u8]) -> Result<(u32, u32, Media)> {
        let media = Media::sniff(bytes);
        match media {
            Media::Jpeg => {
                anyhow::ensure!(bytes.len() > 4, "jpeg: truncated");
                let mut i = 2usize;
                while i + 9 < bytes.len() {
                    if bytes[i] != 0xff {
                        i += 1;
                        continue;
                    }
                    let m = bytes[i + 1];
                    // SOF0..SOF15, skipping the local-process/DC markers
                    if (0xC0..=0xCF).contains(&m) && !matches!(m, 0xC4 | 0xC8 | 0xCC) {
                        let h = u16::from_be_bytes([bytes[i + 5], bytes[i + 6]]) as u32;
                        let w = u16::from_be_bytes([bytes[i + 7], bytes[i + 8]]) as u32;
                        anyhow::ensure!(w > 0 && h > 0, "jpeg: zero-sized frame");
                        return Ok((w, h, media));
                    }
                    let seg = u16::from_be_bytes([bytes[i + 2], bytes[i + 3]]) as usize;
                    i += 2 + seg.max(1);
                }
                anyhow::bail!("jpeg: no start-of-frame marker found")
            }
            Media::Png => {
                anyhow::ensure!(
                    bytes.len() >= 24 && bytes[12..16] == *b"IHDR",
                    "png: IHDR not at the expected offset"
                );
                let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
                let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
                anyhow::ensure!(w > 0 && h > 0, "png: zero-sized frame");
                Ok((w, h, media))
            }
            Media::Gif => {
                anyhow::ensure!(bytes.len() >= 10, "gif: truncated logical screen descriptor");
                let w = u16::from_le_bytes([bytes[6], bytes[7]]) as u32;
                let h = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
                Ok((w, h, media))
            }
            other => anyhow::bail!(
                "dimensions of {} are not readable from a header (JPEG, PNG, GIF are)",
                other.as_str()
            ),
        }
    }

    /// The grid an encoded image of these dimensions will occupy after `smart_resize`, and
    /// the visual tokens that implies (one per 2x2 patch block).
    pub fn plan(&self, w: u32, h: u32) -> (u32, u32, u64) {
        let (nw, nh) = self.smart_resize(w as usize, h as usize);
        (nw as u32, nh as u32, crate::prompt::visual_tokens(nw as u32, nh as u32, self.patch as u32, self.merge as u32))
    }

    /// Bytes -> the normalized, grid-aligned image the tower consumes.
    pub fn prepare(&self, bytes: &[u8]) -> Result<(Rgb8, Vec<f32>)> {
        let src = Self::decode(bytes)?;
        let (nw, nh) = self.smart_resize(src.w, src.h);
        anyhow::ensure!(
            nw % self.patch == 0 && nh % self.patch == 0,
            "resize produced a non-grid size {nw}x{nh}"
        );
        anyhow::ensure!(
            (nw / self.patch) * (nh / self.patch) <= self.max_patches,
            "{nw}x{nh} exceeds the {}/{} patch ceiling",
            self.max_patches,
            self.patch
        );
        let small = self.resize(&src, nw, nh);
        let px = self.normalize(&small);
        Ok((small, px))
    }
}
