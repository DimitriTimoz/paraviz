//! Pure-Rust animated GIF89a encoder (with Netscape 2.0 loop extension and LZW compression)
//! for exporting ParaViz turntable and time-series animations (ParaView Discourse GIF wishlist).

use crate::error::{IoError, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const TRANSPARENT_IDX: u8 = 255;

/// Writes an animated GIF89a file from a sequence of tightly-packed `Rgba8` frames.
///
/// `delay_cs` is the per-frame delay in centiseconds (`1/100` s, e.g., `5` = 20 FPS).
pub fn write_animated_gif(
    path: impl AsRef<Path>,
    frames_rgba: &[Vec<u8>],
    width: u32,
    height: u32,
    delay_cs: u16,
) -> Result<()> {
    if frames_rgba.is_empty() {
        return Err(IoError::InvalidData(
            "Cannot encode empty GIF frame list".into(),
        ));
    }
    let (_, _, bytes) = frame_layout(width, height)?;
    if let Some(frame) = frames_rgba.iter().find(|frame| frame.len() != bytes) {
        return Err(frame_length_error(frame.len(), bytes));
    }
    let file = BufWriter::new(File::create(path)?);
    let mut encoder = GifEncoder::new(file, width, height, delay_cs, frames_rgba.len() > 1)?;
    for frame in frames_rgba {
        encoder.write_frame(frame)?;
    }
    encoder.finish()?;
    Ok(())
}

/// Encodes a sequence of `Rgba8` frames into animated GIF89a bytes.
pub fn encode_animated_gif_bytes(
    frames_rgba: &[Vec<u8>],
    width: u32,
    height: u32,
    delay_cs: u16,
) -> Result<Vec<u8>> {
    if frames_rgba.is_empty() {
        return Err(IoError::InvalidData("Cannot encode empty GIF frame list".into()));
    }
    let mut encoder = GifEncoder::new(Vec::new(), width, height, delay_cs, frames_rgba.len() > 1)?;
    for frame in frames_rgba {
        encoder.write_frame(frame)?;
    }
    encoder.finish()
}

/// Writes GIF89a frames incrementally, buffering only one quantized and compressed frame.
pub struct GifEncoder<W> {
    writer: W,
    width: u16,
    height: u16,
    delay_cs: u16,
    frame_bytes: usize,
    frame: Vec<u8>,
}

impl<W: Write> GifEncoder<W> {
    /// Writes a header and, if requested, an infinite loop extension.
    pub fn new(
        mut writer: W,
        width: u32,
        height: u32,
        delay_cs: u16,
        looping: bool,
    ) -> Result<Self> {
        let (w, h, frame_bytes) = frame_layout(width, height)?;
        writer.write_all(b"GIF89a")?;
        writer.write_all(&w.to_le_bytes())?;
        writer.write_all(&h.to_le_bytes())?;
        writer.write_all(&[0xF7, TRANSPARENT_IDX, 0])?;
        for rgb in &build_global_palette() {
            writer.write_all(rgb)?;
        }
        if looping {
            writer.write_all(b"\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0")?;
        }
        Ok(Self {
            writer,
            width: w,
            height: h,
            delay_cs,
            frame_bytes,
            frame: Vec::new(),
        })
    }

    /// Appends a tightly packed RGBA frame.
    pub fn write_frame(&mut self, rgba: &[u8]) -> Result<()> {
        if rgba.len() != self.frame_bytes {
            return Err(frame_length_error(rgba.len(), self.frame_bytes));
        }
        let indices = quantize_frame(rgba);
        // Clear the previous image before drawing the next one, including when
        // a fully opaque frame precedes a transparent frame.
        let out = &mut self.frame;
        out.clear();
        out.extend_from_slice(&[0x21, 0xF9, 4, (2 << 2) | 1]);
        out.extend_from_slice(&self.delay_cs.to_le_bytes());
        out.extend_from_slice(&[TRANSPARENT_IDX, 0, 0x2C, 0, 0, 0, 0]);
        out.extend_from_slice(&self.width.to_le_bytes());
        out.extend_from_slice(&self.height.to_le_bytes());
        out.push(0);
        write_lzw_image_data(out, 8, &indices);
        self.writer.write_all(out)?;
        Ok(())
    }

    /// Writes the trailer and flushes the underlying writer.
    pub fn finish(mut self) -> Result<W> {
        self.writer.write_all(&[0x3B])?;
        self.writer.flush()?;
        Ok(self.writer)
    }
}

fn frame_layout(width: u32, height: u32) -> Result<(u16, u16, usize)> {
    let w = u16::try_from(width)
        .ok()
        .filter(|&w| w > 0)
        .ok_or_else(|| IoError::InvalidData("GIF width must be between 1 and 65535".into()))?;
    let h = u16::try_from(height)
        .ok()
        .filter(|&h| h > 0)
        .ok_or_else(|| IoError::InvalidData("GIF height must be between 1 and 65535".into()))?;
    let frame_bytes = usize::from(w)
        .checked_mul(usize::from(h))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| IoError::InvalidData("GIF frame size overflow".into()))?;
    Ok((w, h, frame_bytes))
}

fn frame_length_error(actual: usize, expected: usize) -> IoError {
    IoError::InvalidData(format!("GIF frame byte length {actual} != expected {expected}"))
}

/// 256-entry palette:
/// - 0..216: 6x6x6 RGB cube
/// - 216..255: 39 grayscale ramp entries (leaving 255 for optional transparency)
fn build_global_palette() -> [[u8; 3]; 256] {
    let mut pal = [[0u8; 3]; 256];
    let levels = [0u8, 51, 102, 153, 204, 255];
    let mut idx = 0usize;
    for &r in &levels {
        for &g in &levels {
            for &b in &levels {
                pal[idx] = [r, g, b];
                idx += 1;
            }
        }
    }
    for i in 0..39 {
        let v = ((i * 255) / 38) as u8;
        pal[216 + i] = [v, v, v];
    }
    pal[255] = [0, 0, 0];
    pal
}

#[inline]
fn quantize_frame(rgba: &[u8]) -> Vec<u8> {
    let mut indices = Vec::with_capacity(rgba.len() / 4);
    for px in rgba.as_chunks::<4>().0 {
        if px[3] < 128 {
            indices.push(TRANSPARENT_IDX);
            continue;
        }
        let r = px[0];
        let g = px[1];
        let b = px[2];
        // Use grayscale ramp when near-achromatic for smooth shading
        let max_c = r.max(g).max(b);
        let min_c = r.min(g).min(b);
        if max_c - min_c <= 8 {
            let luma = ((r as u16 * 77 + g as u16 * 150 + b as u16 * 29) >> 8) as usize;
            let g_idx = (luma * 38 + 127) / 255;
            indices.push((216 + g_idx.min(38)) as u8);
        } else {
            let ri = ((r as u16 * 5 + 127) / 255) as u8;
            let gi = ((g as u16 * 5 + 127) / 255) as u8;
            let bi = ((b as u16 * 5 + 127) / 255) as u8;
            indices.push(ri * 36 + gi * 6 + bi);
        }
    }
    indices
}

fn write_lzw_image_data(out: &mut Vec<u8>, min_code_size: u8, pixels: &[u8]) {
    out.push(min_code_size);
    let clear_code: u16 = 1 << min_code_size;
    let eoi_code: u16 = clear_code + 1;

    let mut sub_blocks = Vec::new();
    let mut bit_buf: u32 = 0;
    let mut bit_count: u8 = 0;

    let emit_bits = |code: u16,
                     code_size: u8,
                     bit_buf: &mut u32,
                     bit_count: &mut u8,
                     buf: &mut Vec<u8>| {
        *bit_buf |= (code as u32) << *bit_count;
        *bit_count += code_size;
        while *bit_count >= 8 {
            buf.push((*bit_buf & 0xFF) as u8);
            *bit_buf >>= 8;
            *bit_count -= 8;
        }
    };

    let mut code_size = min_code_size + 1;
    let mut next_code = eoi_code + 1;
    let mut dict: HashMap<u32, u16> = HashMap::with_capacity(4096);

    emit_bits(clear_code, code_size, &mut bit_buf, &mut bit_count, &mut sub_blocks);

    if let Some((&first, rest)) = pixels.split_first() {
        let mut prefix = first as u16;
        for &p in rest {
            let key = ((prefix as u32) << 8) | (p as u32);
            if let Some(&found) = dict.get(&key) {
                prefix = found;
            } else {
                emit_bits(prefix, code_size, &mut bit_buf, &mut bit_count, &mut sub_blocks);
                if next_code < 4096 {
                    dict.insert(key, next_code);
                    if next_code == (1u16 << code_size) && code_size < 12 {
                        code_size += 1;
                    }
                    next_code += 1;
                } else {
                    emit_bits(clear_code, code_size, &mut bit_buf, &mut bit_count, &mut sub_blocks);
                    dict.clear();
                    code_size = min_code_size + 1;
                    next_code = eoi_code + 1;
                }
                prefix = p as u16;
            }
        }
        emit_bits(prefix, code_size, &mut bit_buf, &mut bit_count, &mut sub_blocks);
    }

    emit_bits(eoi_code, code_size, &mut bit_buf, &mut bit_count, &mut sub_blocks);
    if bit_count > 0 {
        sub_blocks.push((bit_buf & 0xFF) as u8);
    }

    for chunk in sub_blocks.chunks(255) {
        out.push(chunk.len() as u8);
        out.extend_from_slice(chunk);
    }
    out.push(0); // Block terminator
}
