//! VP9 "superframe" splitting (spec "VP9 Bitstream - superframe and uncompressed header" §3).
//!
//! A single container chunk (one IVF frame, one WebM block, etc.) may pack more than one
//! VP9 frame -- commonly one or more hidden frames (`show_frame == 0`, e.g. an altref, or a
//! sequence of intra-only frames priming several DPB slots) followed by one visible frame.
//! This is signaled by a trailing "superframe index": if the chunk's last byte has its top 3
//! bits set to `0b110`, the next 2 bits give `frame_size_length_minus_one` and the low 3 bits
//! give `num_frames_minus_one`; the index (of size `2 + (frame_size_length_minus_one + 1) *
//! (num_frames_minus_one + 1)` bytes, repeating the marker byte at both ends) then lists each
//! frame's byte size (least-significant byte first), and the chunk's payload up to the index
//! is exactly the concatenation of that many consecutive VP9 frames, in decode order.
//!
//! A container reader (e.g. [`crate::ivf::IvfReader`]) hands back one chunk at a time;
//! [`crate::Decoder::decode_frame`] takes such a chunk directly and runs it through
//! [`split_superframe`] internally, decoding each contained VP9 frame in turn.

use crate::DecodeError;

/// Splits one container chunk into the VP9 frame(s) it contains, in decode order.
///
/// If `data` doesn't end with matching superframe markers, returns `data` itself as the sole
/// element (the common case: one chunk == one VP9 frame).
///
/// # Errors
///
/// Returns [`DecodeError::TruncatedFrame`] if a matching superframe index's declared frame
/// sizes overflow, exceed the payload, or leave trailing unindexed payload bytes.
pub fn split_superframe(data: &[u8]) -> Result<Vec<&[u8]>, DecodeError> {
    let Some(&marker) = data.last() else {
        return Ok(vec![data]);
    };
    if marker & 0xe0 != 0xc0 {
        return Ok(vec![data]);
    }
    let bytes_per_framesize = (((marker >> 3) & 0x3) + 1) as usize;
    let num_frames = ((marker & 0x7) + 1) as usize;
    let index_size = 2 + bytes_per_framesize * num_frames;
    if data.len() < index_size {
        return Ok(vec![data]);
    }
    let index = &data[data.len() - index_size..];
    // The marker byte is duplicated at the start of the index; a mismatch means this isn't
    // actually a superframe index (spec: "go to the first byte of the superframe index, and
    // check that it matches the last byte of the superframe index").
    if index[0] != marker {
        return Ok(vec![data]);
    }

    let mut sizes = [0usize; 8];
    let mut pos = 1;
    for slot in &mut sizes[..num_frames] {
        let mut size = 0usize;
        for (b, &byte) in index[pos..pos + bytes_per_framesize].iter().enumerate() {
            size |= (byte as usize) << (8 * b);
        }
        *slot = size;
        pos += bytes_per_framesize;
    }

    let payload = &data[..data.len() - index_size];
    let mut frames = Vec::with_capacity(num_frames);
    let mut offset = 0usize;
    for &size in &sizes[..num_frames] {
        let end = offset
            .checked_add(size)
            .ok_or(DecodeError::TruncatedFrame)?;
        frames.push(
            payload
                .get(offset..end)
                .ok_or(DecodeError::TruncatedFrame)?,
        );
        offset = end;
    }
    if offset != payload.len() {
        return Err(DecodeError::TruncatedFrame);
    }
    Ok(frames)
}

#[cfg(test)]
#[path = "../tests/unit/superframe.rs"]
mod tests;
