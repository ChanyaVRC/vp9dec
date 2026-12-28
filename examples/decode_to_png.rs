//! Decodes an `.ivf` in `tests/vectors/`, converts YUV -> RGB using BT.601, and writes the
//! result as a PNG to `target/dump/` (for visual inspection).
//!
//! In keeping with the policy of using zero dependency crates (no dependencies added to
//! `Cargo.toml`), the PNG encoder is also implemented from scratch. zlib's compression
//! algorithm (deflate's LZ77 + Huffman) isn't implemented; only "stored" (uncompressed)
//! blocks are used. PNG decoders can still read this correctly (it's a fully spec-compliant
//! zlib stream — only the compression ratio suffers, not correctness or losslessness).
//!
//! Usage:
//! ```sh
//! # No arguments: outputs frame 1 (the key frame) of both vectors to target/dump/<stem>.png.
//! cargo run --example decode_to_png
//!
//! # With arguments: outputs the first displayed frame at or after the given IVF frame number
//! # (0-indexed, in decode order) for the given vector to target/dump/<stem>_frame<N>.png
//! # (for visually inspecting an inter-frame with motion compensation).
//! cargo run --example decode_to_png -- vp90-2-12-droppable_1 50
//! ```

use std::fs;
use std::path::{Path, PathBuf};

use vp9dec::ivf::IvfReader;
use vp9dec::{Decoder, Frame, PlaneData};

fn main() {
    let vectors_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("vectors");
    let out_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("dump");
    fs::create_dir_all(&out_dir).expect("failed to create target/dump");

    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(stem) = args.first() {
        let target_index: usize = args
            .get(1)
            .map(|s| {
                s.parse()
                    .expect("frame number must be a non-negative integer")
            })
            .unwrap_or(0);
        let path = vectors_dir.join(format!("{stem}.ivf"));
        if !path.exists() {
            eprintln!("[error] Test vector not found: {}", path.display());
            std::process::exit(1);
        }
        dump_frame_at(&path, &out_dir, target_index);
        return;
    }

    let vectors = ["vp90-2-12-droppable_1.ivf", "vp90-2-09-subpixel-00.ivf"];

    let mut any_done = false;
    for name in vectors {
        let path = vectors_dir.join(name);
        if !path.exists() {
            eprintln!(
                "[skip] Test vector not found: {} (please download it beforehand following the instructions in README.md)",
                path.display()
            );
            continue;
        }
        any_done = true;
        decode_first_frame(&path, &out_dir);
    }

    if !any_done {
        eprintln!("[warn] No vectors could be decoded.");
        std::process::exit(1);
    }
}

fn decode_first_frame(path: &Path, out_dir: &Path) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut reader = IvfReader::new(&bytes)
        .unwrap_or_else(|e| panic!("failed to parse IVF {}: {e:?}", path.display()));
    let first_frame = reader
        .next()
        .unwrap_or_else(|| panic!("{} contains no frames", path.display()))
        .unwrap_or_else(|e| panic!("failed to read first frame of {}: {e:?}", path.display()));

    let mut decoder = Decoder::new();
    let frame = decoder
        .decode_frame(first_frame.data)
        .unwrap_or_else(|e| panic!("decode_frame failed for {}: {e:?}", path.display()))
        .into_iter()
        .find_map(|df| df.frame)
        .unwrap_or_else(|| {
            panic!(
                "{}: first chunk produced no displayed frame (expected a shown key frame)",
                path.display()
            )
        });

    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let out_path: PathBuf = out_dir.join(format!("{stem}.png"));
    write_png(&frame, &out_path);

    eprintln!("[ok] {} -> {}", path.display(), out_path.display());
}

/// Outputs one frame: the first frame at or after `target_index` (IVF frame number,
/// 0-indexed, in decode order) that gets displayed (either `show_frame == 1` or shown via
/// `show_existing_frame`). Since `Decoder::decode_frame` requires cross-frame state, all
/// frames from 0 onward must be decoded in order (`target_index` alone can't be decoded in
/// isolation).
fn dump_frame_at(path: &Path, out_dir: &Path, target_index: usize) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let reader = IvfReader::new(&bytes)
        .unwrap_or_else(|e| panic!("failed to parse IVF {}: {e:?}", path.display()));

    let mut decoder = Decoder::new();
    let mut result: Option<(usize, Frame)> = None;
    for (i, frame) in reader.enumerate() {
        let frame = frame.unwrap_or_else(|e| {
            panic!("failed to read IVF frame {i} of {}: {e:?}", path.display())
        });
        let outcome = decoder.decode_frame(frame.data).unwrap_or_else(|e| {
            panic!(
                "IVF frame {i} of {} failed to decode: {e:?}",
                path.display()
            )
        });
        if i >= target_index
            && let Some(decoded) = outcome.into_iter().find_map(|df| df.frame)
        {
            result = Some((i, decoded));
            break;
        }
    }

    let (actual_index, frame) = result.unwrap_or_else(|| {
        panic!(
            "{}: no displayable frame found at or after frame {target_index}",
            path.display()
        )
    });
    if actual_index != target_index {
        eprintln!(
            "[note] {}: frame {target_index} is hidden (show_frame==0), so outputting \
             the next displayed frame, {actual_index}, instead.",
            path.display()
        );
    }

    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let out_path: PathBuf = out_dir.join(format!("{stem}_frame{actual_index}.png"));
    write_png(&frame, &out_path);

    eprintln!(
        "[ok] {} (frame {actual_index}) -> {}",
        path.display(),
        out_path.display()
    );
}

fn write_png(frame: &Frame, out_path: &Path) {
    let rgb = yuv_to_rgb_bt601(frame);
    let png_bytes = encode_png(frame.width, frame.height, &rgb);
    fs::write(out_path, &png_bytes)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}

/// Converts YUV (4:2:0, 4:2:2, 4:4:0, or 4:4:4; 8/10/12-bit) to 8-bit RGB using BT.601
/// (limited range, `Y' = 1.164*(Y-16)` family). Subsampled chroma is upsampled using nearest
/// neighbor (`x >> subsampling_x, y >> subsampling_y`), and 10/12-bit samples are shifted down
/// to 8-bit for PNG output.
fn yuv_to_rgb_bt601(frame: &Frame) -> Vec<u8> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let sub_x = frame.subsampling_x as usize;
    let sub_y = frame.subsampling_y as usize;
    let uv_w = (w + sub_x) >> sub_x;
    let shift = frame.bit_depth.saturating_sub(8);
    let sample_u8 = |plane: &PlaneData, idx: usize| -> f32 {
        match plane {
            PlaneData::U8(v) => v[idx] as f32,
            PlaneData::U16(v) => (v[idx] >> shift) as f32,
        }
    };

    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let cy = y >> sub_y;
        for x in 0..w {
            let y_val = sample_u8(&frame.y, y * w + x);
            let cx = x >> sub_x;
            let uv_idx = cy * uv_w + cx;
            let u_val = sample_u8(&frame.u, uv_idx);
            let v_val = sample_u8(&frame.v, uv_idx);

            let yy = 1.164 * (y_val - 16.0);
            let cb = u_val - 128.0;
            let cr = v_val - 128.0;

            let r = yy + 1.596 * cr;
            let g = yy - 0.392 * cb - 0.813 * cr;
            let b = yy + 2.017 * cb;

            let idx = (y * w + x) * 3;
            rgb[idx] = clamp_u8(r);
            rgb[idx + 1] = clamp_u8(g);
            rgb[idx + 2] = clamp_u8(b);
        }
    }
    rgb
}

fn clamp_u8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

// ---------------------------------------------------------------------------
// Hand-rolled PNG encoder (IHDR/IDAT/IEND only, uncompressed stored blocks).
// ---------------------------------------------------------------------------

const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Standard CRC-32 (IEEE 802.3, polynomial 0xEDB88320). Appended to the end of each PNG chunk.
fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Adler-32 checksum, as required by zlib (RFC 1950).
fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(chunk_type);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

/// Deflate-encodes `data` using only RFC 1951 "stored" (uncompressed) blocks.
/// Since stored blocks always start on a byte boundary (guaranteed by the caller), the
/// 3-bit block header (BFINAL + BTYPE=00) can simply be written as a whole byte.
fn deflate_stored(data: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65535;
    let mut out = Vec::with_capacity(data.len() + data.len() / MAX_BLOCK * 5 + 5);
    if data.is_empty() {
        out.push(1); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
        return out;
    }
    let mut offset = 0;
    while offset < data.len() {
        let len = (data.len() - offset).min(MAX_BLOCK);
        let is_final = offset + len == data.len();
        out.push(if is_final { 1 } else { 0 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + len]);
        offset += len;
    }
    out
}

/// zlib stream (RFC 1950): 2-byte header + deflate payload + Adler-32.
fn zlib_compress_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + 16);
    out.push(0x78); // CMF: CM=8 (deflate), CINFO=7 (32K window)
    out.push(0x01); // FLG: FCHECK chosen so that (CMF*256+FLG) % 31 == 0, FDICT=0
    out.extend_from_slice(&deflate_stored(data));
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Generates an 8-bit RGB (truecolor, color type 2) PNG file.
/// `rgb` is `width*height*3` bytes of row-major data.
fn encode_png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    assert_eq!(
        rgb.len(),
        w * h * 3,
        "rgb data size doesn't match width*height*3"
    );

    // Prepend filter type 0 (None) to each scanline.
    let mut raw = Vec::with_capacity(h * (1 + w * 3));
    for row in 0..h {
        raw.push(0u8);
        raw.extend_from_slice(&rgb[row * w * 3..(row + 1) * w * 3]);
    }

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: truecolor (RGB)
    ihdr.push(0); // compression method
    ihdr.push(0); // filter method
    ihdr.push(0); // interlace method

    let idat = zlib_compress_stored(&raw);

    let mut out = Vec::with_capacity(PNG_SIGNATURE.len() + ihdr.len() + idat.len() + 64);
    out.extend_from_slice(&PNG_SIGNATURE);
    write_chunk(&mut out, b"IHDR", &ihdr);
    write_chunk(&mut out, b"IDAT", &idat);
    write_chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_known_vector() {
        // It's well known that the CRC-32 (IEEE) of "123456789" is 0xCBF43926.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn adler32_matches_known_vector() {
        // The Adler-32 of "Wikipedia" is 0x11E60398.
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn deflate_stored_roundtrips_via_manual_inflate() {
        let data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
        let compressed = deflate_stored(&data);
        let inflated = naive_inflate_stored(&compressed);
        assert_eq!(inflated, data);
    }

    #[test]
    fn encode_png_produces_valid_signature_and_chunks() {
        let rgb = vec![255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0];
        let png = encode_png(2, 2, &rgb);
        assert_eq!(&png[0..8], &PNG_SIGNATURE);
        // Ends with an IEND chunk.
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    #[test]
    fn yuv_to_rgb_handles_444_subsampling_without_cropping_chroma() {
        // 2x2 4:4:4 frame: neutral gray everywhere except bottom-right pixel (1,1) has high Cr.
        let frame = Frame {
            width: 2,
            height: 2,
            bit_depth: 8,
            subsampling_x: 0,
            subsampling_y: 0,
            y: PlaneData::U8(vec![128; 4]),
            u: PlaneData::U8(vec![128; 4]),
            v: PlaneData::U8(vec![128, 128, 128, 220]),
        };
        let rgb = yuv_to_rgb_bt601(&frame);
        // Pixels (0,0), (1,0), (0,1) have V=128 (neutral gray: R == G == B).
        for px in 0..3 {
            assert_eq!(rgb[px * 3], rgb[px * 3 + 1]);
            assert_eq!(rgb[px * 3 + 1], rgb[px * 3 + 2]);
        }
        // Pixel (1,1) has V=220, so R must be distinctly higher than G and B.
        assert!(rgb[9] > rgb[10] + 100);
    }

    #[test]
    fn yuv_to_rgb_handles_10bit_and_12bit_u16_planes() {
        for (bit_depth, sub_x, sub_y) in [(10u8, 1u32, 1u32), (12u8, 0u32, 0u32)] {
            let shift = bit_depth - 8;
            let uv_w = (2 + sub_x as usize) >> sub_x;
            let uv_h = (2 + sub_y as usize) >> sub_y;
            let frame_hbd = Frame {
                width: 2,
                height: 2,
                bit_depth,
                subsampling_x: sub_x,
                subsampling_y: sub_y,
                y: PlaneData::U16(vec![128u16 << shift; 4]),
                u: PlaneData::U16(vec![96u16 << shift; uv_w * uv_h]),
                v: PlaneData::U16(vec![180u16 << shift; uv_w * uv_h]),
            };
            let frame_8bit = Frame {
                width: 2,
                height: 2,
                bit_depth: 8,
                subsampling_x: sub_x,
                subsampling_y: sub_y,
                y: PlaneData::U8(vec![128; 4]),
                u: PlaneData::U8(vec![96; uv_w * uv_h]),
                v: PlaneData::U8(vec![180; uv_w * uv_h]),
            };
            assert_eq!(yuv_to_rgb_bt601(&frame_hbd), yuv_to_rgb_bt601(&frame_8bit));
        }
    }

    /// Test-only: reads back a deflate stream consisting solely of stored blocks
    /// (doesn't include the zlib header/adler32; for `deflate_stored`'s output only).
    fn naive_inflate_stored(data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut pos = 0;
        loop {
            let header = data[pos];
            let is_final = header & 1 == 1;
            pos += 1;
            let len = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
            pos += 4; // LEN + NLEN
            out.extend_from_slice(&data[pos..pos + len]);
            pos += len;
            if is_final {
                break;
            }
        }
        out
    }
}
