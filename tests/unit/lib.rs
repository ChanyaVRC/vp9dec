//! Unit tests for the crate root (split out per the out-of-line test convention).

use super::*;

#[test]
fn frame_context_reset_keyframe_always_resets_all() {
    // frame_type == KEY_FRAME overrides reset_frame_context entirely.
    for reset_frame_context in 0..=3 {
        assert_eq!(
            frame_context_reset(FrameType::KeyFrame, false, reset_frame_context, 2),
            FrameContextReset::All
        );
    }
}

#[test]
fn frame_context_reset_error_resilient_always_resets_all() {
    // error_resilient_mode overrides reset_frame_context entirely.
    for reset_frame_context in 0..=3 {
        assert_eq!(
            frame_context_reset(FrameType::NonKeyFrame, true, reset_frame_context, 2),
            FrameContextReset::All
        );
    }
}

#[test]
fn frame_context_reset_intra_only_reset_frame_context_3_resets_all() {
    assert_eq!(
        frame_context_reset(FrameType::NonKeyFrame, false, 3, 2),
        FrameContextReset::All
    );
}

#[test]
fn frame_context_reset_intra_only_reset_frame_context_2_resets_only_that_slot() {
    assert_eq!(
        frame_context_reset(FrameType::NonKeyFrame, false, 2, 0),
        FrameContextReset::Slot(0)
    );
    assert_eq!(
        frame_context_reset(FrameType::NonKeyFrame, false, 2, 3),
        FrameContextReset::Slot(3)
    );
}

#[test]
fn frame_context_reset_intra_only_reset_frame_context_0_or_1_resets_nothing() {
    assert_eq!(
        frame_context_reset(FrameType::NonKeyFrame, false, 0, 1),
        FrameContextReset::None
    );
    assert_eq!(
        frame_context_reset(FrameType::NonKeyFrame, false, 1, 1),
        FrameContextReset::None
    );
}

/// `PrevSegmentIds` reset lifecycle (`prepare_prev_segment_ids`):
/// zeroed by `setup_past_independence()` (spec §7.2), by the first-frame /
/// size-change condition of `compute_image_size()` (spec §7.2.6), and by any
/// mismatch with `prev_segment_ids_dims`; retained for a same-size non-intra
/// non-error-resilient frame without mutating `Decoder` before commit.
#[test]
fn prev_segment_ids_reset_lifecycle() {
    // 16x16 -> MiCols = MiRows = 2 (4 entries).
    let dims = (16u32, 16u32);
    let image_size = header::compute_image_size(dims.0, dims.1);
    let mi_dims = (image_size.mi_cols, image_size.mi_rows);
    let seeded = || {
        let mut d = Decoder::new();
        d.prev_frame_dims = Some(dims);
        d.prev_segment_ids = Arc::new(vec![5u8; 4]);
        d.prev_segment_ids_dims = Some(mi_dims);
        d
    };

    // Same size, matching map dims, no setup_past_independence: the map is retained.
    let d = seeded();
    let (map, cleared) = d.prepare_prev_segment_ids(dims, &image_size, false);
    assert!(!cleared);
    assert_eq!(*map, vec![5u8; 4]);

    // setup_past_independence (FrameIsIntra || error_resilient_mode): zeroed even
    // though the size is unchanged; decoder's stored map stays untouched until commit.
    let d = seeded();
    let (map, cleared) = d.prepare_prev_segment_ids(dims, &image_size, true);
    assert!(cleared);
    assert_eq!(*map, vec![0u8; 4]);
    assert_eq!(*d.prev_segment_ids, vec![5u8; 4]);

    // Size change (compute_image_size step 1): zeroed (and resized) even without
    // setup_past_independence.
    let d = seeded();
    let new_dims = (24u32, 16u32); // MiCols = 3, MiRows = 2 -> 6 entries.
    let new_image_size = header::compute_image_size(new_dims.0, new_dims.1);
    let (map, cleared) = d.prepare_prev_segment_ids(new_dims, &new_image_size, false);
    assert!(cleared);
    assert_eq!(*map, vec![0u8; 6]);
    assert_eq!(*d.prev_segment_ids, vec![5u8; 4]);

    // Explicit prev_segment_ids_dims mismatch forces a fresh zeroed map even if
    // prev_frame_dims happens to match.
    let mut d = seeded();
    d.prev_segment_ids_dims = Some((1, 1));
    let (map, cleared) = d.prepare_prev_segment_ids(dims, &image_size, false);
    assert!(cleared);
    assert_eq!(*map, vec![0u8; 4]);

    // First invocation (prev_frame_dims == None): zeroed.
    let mut d = Decoder::new();
    d.prev_segment_ids = Arc::new(vec![5u8; 4]);
    let (map, cleared) = d.prepare_prev_segment_ids(dims, &image_size, false);
    assert!(cleared);
    assert_eq!(*map, vec![0u8; 4]);
}

/// A `FrameContext` distinguishable from `FrameContext::default()`, standing in for a
/// context that has been backward-adapted (spec §8.4) away from its default values.
fn adapted_context() -> FrameContext {
    FrameContext {
        mv_hp_prob: [1, 2],
        ..FrameContext::default()
    }
}

/// End-to-end check of `frame_context_reset`'s output against `FrameContextStore`:
/// seeds all 4 slots with a non-default context, applies each reset outcome, and
/// checks which slots came back to defaults vs. which retained the adapted value.
#[test]
fn frame_context_store_reset_application() {
    let seeded = || {
        let mut store = FrameContextStore::new();
        for i in 0..4 {
            store.save(i, adapted_context());
        }
        store
    };

    // None: every slot keeps the adapted context.
    let store = seeded();
    for i in 0..4 {
        assert_eq!(store.load(i), adapted_context());
    }

    // Slot(2): only slot 2 resets to defaults; the rest keep the adapted context.
    let mut store = seeded();
    if let FrameContextReset::Slot(idx) = frame_context_reset(FrameType::NonKeyFrame, false, 2, 2) {
        store.save(idx, FrameContext::default());
    } else {
        unreachable!();
    }
    for i in 0..4 {
        if i == 2 {
            assert_eq!(store.load(i), FrameContext::default());
        } else {
            assert_eq!(store.load(i), adapted_context());
        }
    }

    // All: every slot resets to defaults (e.g. keyframe).
    let mut store = seeded();
    assert_eq!(
        frame_context_reset(FrameType::KeyFrame, false, 0, 0),
        FrameContextReset::All
    );
    store.reset_all();
    for i in 0..4 {
        assert_eq!(store.load(i), FrameContext::default());
    }
}

/// The per-constituent observation surface ([`DecodedFrame::info`]) reflects the
/// uncompressed header of the frame just decoded.
/// Decodes the first (key) frame of an existing conformance vector rather than
/// building a synthetic header, so this also exercises the real parse path.
#[test]
fn decoded_frame_info_reflects_a_decoded_keyframe() {
    let ivf_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("vectors")
        .join("vp90-2-12-droppable_1.ivf");
    let ivf_bytes = match std::fs::read(&ivf_path) {
        Ok(b) => b,
        Err(_) => {
            eprintln!(
                "[skip] test vector not found, skipping: {}",
                ivf_path.display()
            );
            return;
        }
    };

    let mut reader = ivf::IvfReader::new(&ivf_bytes).expect("failed to parse IVF header");
    let first_frame = reader
        .next()
        .expect("IVF file contains no frames")
        .expect("failed to read first IVF frame");

    let mut decoder = Decoder::new();
    let decoded = decoder
        .decode_frame(first_frame.data)
        .expect("decode_frame failed on first frame");
    assert_eq!(
        decoded.len(),
        1,
        "the first chunk of an IVF stream is a single frame, not a superframe"
    );
    let info = decoded[0]
        .info
        .expect("a newly decoded (non-show_existing) frame always carries info");
    assert!(
        decoded[0].frame.is_some(),
        "key frames have show_frame == 1, so the frame is displayed"
    );
    // The first frame of any IVF stream is a key frame (spec §7.2 conformance requirement).
    assert!(info.frame_is_intra, "key frames have FrameIsIntra == true");
    assert!(
        !info.intra_only,
        "intra_only is only read for non-key frames"
    );
    assert_eq!(
        info.reset_frame_context, 0,
        "reset_frame_context is only read for non-key, non-error-resilient frames"
    );
}

/// Regression test for the Wave 4a `prev_mi_grid`/`prev_segment_ids` sharing change: if a
/// frame's tile decode errors partway through, `decode_one_frame` returns early (via `?`)
/// *before* `prev_frame_dims`/`prev_show_frame`/`prev_mi_grid` are updated, so they're left
/// describing the last *successful* frame. A subsequent frame must still decode cleanly
/// off of that carried-over state instead of panicking (e.g. at the `prev_mi_grid must be
/// Some` expect in `TileDecoder::get_block_mv`, which a naive `Option::take()`-based
/// implementation could hit if the take isn't undone on the error path).
#[test]
fn decode_recovers_after_a_mid_frame_tile_error() {
    use crate::bool_coder::BoolCoderError;

    let ivf_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("vectors")
        .join("vp90-2-12-droppable_1.ivf");
    let ivf_bytes = match std::fs::read(&ivf_path) {
        Ok(b) => b,
        Err(_) => {
            eprintln!(
                "[skip] test vector not found, skipping: {}",
                ivf_path.display()
            );
            return;
        }
    };

    let reader = ivf::IvfReader::new(&ivf_bytes).expect("failed to parse IVF header");
    let frames: Vec<Vec<u8>> = reader
        .take(3)
        .map(|f| f.expect("failed to read IVF frame").data.to_vec())
        .collect();
    assert_eq!(
        frames.len(),
        3,
        "test vector must have at least 3 frames for this test"
    );

    let mut decoder = Decoder::new();
    decoder
        .decode_frame(&frames[0])
        .expect("first (key) frame must decode cleanly");

    // Truncate the second frame to 29 bytes: long enough for the uncompressed +
    // compressed headers to parse, but too short for decode_tiles, which fails with
    // Tile(BoolCoder(EmptyBuffer)) (verified empirically against this vector's frame 1).
    let truncated = &frames[1][..29];
    let err = decoder
        .decode_frame(truncated)
        .expect_err("truncated tile data must be rejected, not silently accepted");
    assert_eq!(
        err,
        DecodeError::Tile(TileError::BoolCoder(BoolCoderError::EmptyBuffer))
    );

    // The regression check itself: a further valid frame must decode without panicking,
    // even though the previous frame errored out mid-decode.
    decoder
        .decode_frame(&frames[2])
        .expect("decode must recover after a mid-frame error on the previous frame");
}

#[test]
fn error_types_implement_display_and_std_error_source() {
    use std::error::Error;

    use crate::bool_coder::BoolCoderError;
    use crate::ivf::IvfError;

    let header_err = DecodeError::from(HeaderError::InvalidFrameMarker);
    assert!(!header_err.to_string().is_empty());
    assert!(header_err.source().is_some());

    let ch_err = DecodeError::from(CompressedHeaderError::from(BoolCoderError::EmptyBuffer));
    assert!(!ch_err.to_string().is_empty());
    let ch_src = ch_err.source().expect("CompressedHeader source");
    assert!(ch_src.source().is_some());

    let tile_err = DecodeError::from(TileError::from(BoolCoderError::InvalidMarker));
    assert!(!tile_err.to_string().is_empty());
    let tile_src = tile_err.source().expect("Tile source");
    assert!(tile_src.source().is_some());

    assert!(DecodeError::TruncatedFrame.source().is_none());
    assert!(!DecodeError::MissingReferenceFrame.to_string().is_empty());
    assert!(!IvfError::BadSignature.to_string().is_empty());
}

#[test]
fn profile3_truncated_show_existing_frame_is_rejected() {
    let make_ref = |val: u8| {
        Arc::new(RefFrameData {
            width: 8,
            height: 8,
            subsampling_x: 1,
            subsampling_y: 1,
            bit_depth: 8,
            y: framebuffer::RefPlane::from_u8_cropped(8, 8, vec![val; 64]),
            u: framebuffer::RefPlane::from_u8_cropped(4, 4, vec![128; 16]),
            v: framebuffer::RefPlane::from_u8_cropped(4, 4, vec![128; 16]),
        })
    };

    let mut decoder = Decoder::new();
    decoder
        .dpb
        .update_and_recycle(1 << 2, &make_ref(22), |_| {});
    decoder
        .dpb
        .update_and_recycle(1 << 3, &make_ref(33), |_| {});

    // 0xBD = 0b10_1_1_0_1_01: frame_marker=2, profile=3, reserved_zero=0, show_existing=1,
    // top 2 bits of frame_to_show_map_idx = 0b01. The 9th bit lives in byte 1, so 1 byte is
    // truncated and must not silently zero-fill slot 2.
    assert_eq!(
        decoder.decode_frame(&[0xBD]),
        Err(DecodeError::TruncatedFrame)
    );

    // Providing the 2nd byte completes the 9-bit header: bit 7 == 0 -> slot 2, bit 7 == 1 -> slot 3.
    let shown2 = decoder
        .decode_frame(&[0xBD, 0x00])
        .expect("complete 2-byte profile-3 show_existing_frame for slot 2");
    assert_eq!(shown2[0].frame.as_ref().unwrap().y.as_u8(), &[22u8; 64]);

    let shown3 = decoder
        .decode_frame(&[0xBD, 0x80])
        .expect("complete 2-byte profile-3 show_existing_frame for slot 3");
    assert_eq!(shown3[0].frame.as_ref().unwrap().y.as_u8(), &[33u8; 64]);

    // Profile 0 show_existing_frame is 8 bits (1 byte) and remains valid: 0b10_0_0_1_010 = 0x8A -> slot 2.
    let shown_p0 = decoder
        .decode_frame(&[0x8A])
        .expect("complete 1-byte profile-0 show_existing_frame for slot 2");
    assert_eq!(shown_p0[0].frame.as_ref().unwrap().y.as_u8(), &[22u8; 64]);
}

#[test]
fn take_matching_planes_does_not_corrupt_luma_when_chroma_mismatches() {
    let mut decoder = Decoder::new();
    // Pool a 1280x720 4:2:0 working buffer set (SB-padded: Y=1280x768, UV=640x384).
    decoder.plane_pool.push([
        framebuffer::Plane::new(1280, 768),
        framebuffer::Plane::new(640, 384),
        framebuffer::Plane::new(640, 384),
    ]);

    // Request a 640x720 4:4:4 working set (Y=640x768 fits Y's capacity, UV=640x768 exceeds UV's).
    assert!(decoder.take_matching_planes(640, 768, 640, 768).is_none());

    // The pooled 4:2:0 entry must remain intact (luma not mutated to 640x768).
    assert_eq!(decoder.plane_pool.len(), 1);
    assert_eq!(
        plane_set_geom(&decoder.plane_pool[0]),
        ((1280, 1280 * 768), (640, 640 * 384))
    );

    // A subsequent exact-match 1280x720 4:2:0 request must still hit the pooled set.
    let reused = decoder
        .take_matching_planes(1280, 768, 640, 384)
        .expect("untouched 4:2:0 plane set should still match");
    assert_eq!(
        plane_set_geom(&reused),
        ((1280, 1280 * 768), (640, 640 * 384))
    );
}
