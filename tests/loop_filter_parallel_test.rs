//! The intra-plane wavefront loop filter must be byte-identical to the sequential loop filter.
//!
//! HD clips (frame size >= `LF_PARALLEL_MIN_MI`) take the wavefront path
//! (`loop_filter::wavefront_filter_planes`: several worker threads per plane, each superblock row
//! lagging the one above by two superblocks). This test decodes each clip with the wavefront
//! engaged and again with a safe sequential override, and requires a bounded prefix of displayed
//! frames to match exactly. The parallel decode is repeated several times to give any
//! timing-dependent race a chance to surface without retaining gigabytes of frame data. Skips
//! cleanly if the vectors haven't been downloaded.

mod common;

use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard};

use common::encoder::{
    SegSpec, assemble_frame, build_keyframe_compressed_header, build_keyframe_header, encode_tree,
    header_size,
};
use vp9dec::Decoder;
use vp9dec::ivf::IvfReader;
use vp9dec::loop_filter::{
    FORCE_PARALLEL_LOOP_FILTER, FORCE_SEQUENTIAL_LOOP_FILTER, WAVEFRONT_INVOCATIONS,
};
use vp9dec::prob_tables::{
    DC_PRED, DEFAULT_SKIP_PROB, H_PRED, INTRA_MODE_TREE, KF_PARTITION_PROBS, KF_UV_MODE_PROBS,
    KF_Y_MODE_PROBS, PARTITION_NONE, PARTITION_TREE, V_PRED,
};
use vp9dec::test_support::BoolEncoder;

const DISPLAYED_FRAMES_PER_VECTOR: usize = 8;

/// Serializes tests that mutate the process-global loop-filter override atomics.
static OVERRIDE_LOCK: Mutex<()> = Mutex::new(());

/// Clips large enough to engage the loop-filter wavefront, kept small in file size so decoding
/// each one several times stays fast. 1080p and 720p both clear `LF_PARALLEL_MIN_MI`.
const HD_VECTORS: [&str; 2] = [
    "vp90-2-02-size-lf-1920x1080.ivf",
    "vp90-2-22-svc_1280x720_1.ivf",
];

fn decode_displayed_frames(ivf_bytes: &[u8]) -> Vec<Vec<u8>> {
    let reader = IvfReader::new(ivf_bytes).expect("failed to parse IVF header");
    let mut decoder = Decoder::new();
    let mut out = Vec::new();
    for frame in reader {
        let frame = frame.expect("failed to read IVF frame");
        let decoded = decoder.decode_frame(frame.data).expect("decode failed");
        for d in decoded {
            if let Some(f) = d.frame {
                out.push(common::i420_bytes(&f));
                if out.len() == DISPLAYED_FRAMES_PER_VECTOR {
                    return out;
                }
            }
        }
    }
    out
}

/// Restores both process-global test overrides even if a decode or assertion panics.
struct LoopFilterOverride {
    _guard: MutexGuard<'static, ()>,
}

impl LoopFilterOverride {
    fn sequential() -> Self {
        let guard = OVERRIDE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        FORCE_PARALLEL_LOOP_FILTER.store(false, Ordering::Relaxed);
        FORCE_SEQUENTIAL_LOOP_FILTER.store(true, Ordering::Relaxed);
        Self { _guard: guard }
    }

    fn parallel() -> Self {
        let guard = OVERRIDE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        FORCE_SEQUENTIAL_LOOP_FILTER.store(false, Ordering::Relaxed);
        FORCE_PARALLEL_LOOP_FILTER.store(true, Ordering::Relaxed);
        Self { _guard: guard }
    }
}

impl Drop for LoopFilterOverride {
    fn drop(&mut self) {
        FORCE_SEQUENTIAL_LOOP_FILTER.store(false, Ordering::Relaxed);
        FORCE_PARALLEL_LOOP_FILTER.store(false, Ordering::Relaxed);
    }
}

/// Builds a self-contained 512x512 (8x8 superblocks, 4096 MI == `LF_PARALLEL_MIN_MI`) keyframe
/// with alternating `V_PRED`/`H_PRED` 64x64 skip blocks so adjacent superblock edges have
/// non-zero sample differences that the loop filter actively modifies when `lf_level > 0`.
fn build_synthetic_wavefront_frame(lf_level: u8) -> Vec<u8> {
    const SB_GRID: usize = 8;
    const DIM: u32 = (SB_GRID * 64) as u32;

    let compressed = build_keyframe_compressed_header();
    let header = build_keyframe_header(
        DIM,
        DIM,
        lf_level,
        false,
        &SegSpec::disabled(),
        header_size(&compressed),
    );

    let mut enc = BoolEncoder::new();
    let mode_at = |r: usize, c: usize| {
        if (r + c).is_multiple_of(2) {
            V_PRED
        } else {
            H_PRED
        }
    };
    for sb_row in 0..SB_GRID {
        for sb_col in 0..SB_GRID {
            encode_tree(&mut enc, &PARTITION_TREE, PARTITION_NONE, |node| {
                KF_PARTITION_PROBS[12][node]
            });
            let skip_ctx = usize::from(sb_row > 0) + usize::from(sb_col > 0);
            enc.write_bool(true, DEFAULT_SKIP_PROB[skip_ctx]);

            let mode = mode_at(sb_row, sb_col);
            let above_mode = if sb_row == 0 {
                DC_PRED
            } else {
                mode_at(sb_row - 1, sb_col)
            };
            let left_mode = if sb_col == 0 {
                DC_PRED
            } else {
                mode_at(sb_row, sb_col - 1)
            };
            encode_tree(&mut enc, &INTRA_MODE_TREE, mode, |node| {
                KF_Y_MODE_PROBS[above_mode as usize][left_mode as usize][node]
            });
            encode_tree(&mut enc, &INTRA_MODE_TREE, mode, |node| {
                KF_UV_MODE_PROBS[mode as usize][node]
            });
        }
    }
    let tile = enc.finish();
    assemble_frame(header, compressed, tile)
}

fn decode_single_frame_i420(frame_bytes: &[u8]) -> Vec<u8> {
    let mut decoder = Decoder::new();
    let decoded = decoder
        .decode_frame(frame_bytes)
        .expect("synthetic wavefront frame should decode");
    assert_eq!(decoded.len(), 1);
    let frame = decoded[0]
        .frame
        .as_ref()
        .expect("key frame should be shown");
    common::i420_bytes(frame)
}

/// Runs unconditionally (including CI without the external conformance corpus) so the `unsafe`
/// intra-plane wavefront loop filter is exercised on every `cargo test` run.
#[test]
fn synthetic_wavefront_loop_filter_matches_sequential_byte_for_byte() {
    const PARALLEL_ITERS: usize = 5;
    let unfiltered_frame = build_synthetic_wavefront_frame(0);
    let filtered_frame = build_synthetic_wavefront_frame(30);

    let unfiltered = decode_single_frame_i420(&unfiltered_frame);
    let sequential = {
        let _override = LoopFilterOverride::sequential();
        decode_single_frame_i420(&filtered_frame)
    };
    assert_ne!(
        unfiltered, sequential,
        "synthetic frame with loop_filter_level=30 must actually be modified by loop filtering"
    );

    for iter in 0..PARALLEL_ITERS {
        let _override = LoopFilterOverride::parallel();
        let before = WAVEFRONT_INVOCATIONS.load(Ordering::Relaxed);
        let parallel = decode_single_frame_i420(&filtered_frame);
        let after = WAVEFRONT_INVOCATIONS.load(Ordering::Relaxed);
        assert!(
            after > before,
            "synthetic parallel iteration {iter} did not execute wavefront_filter_planes"
        );
        assert_eq!(
            parallel, sequential,
            "synthetic frame differs between wavefront and sequential loop filter (iter {iter})"
        );
    }
}

#[test]
fn wavefront_loop_filter_matches_sequential_byte_for_byte() {
    // Repeat the parallel decode so a timing-dependent race has several chances to diverge from
    // the deterministic sequential reference.
    const PARALLEL_ITERS: usize = 5;
    let mut tested_vectors = 0;

    for name in HD_VECTORS {
        let Some(bytes) = common::read_vector(name) else {
            continue;
        };
        tested_vectors += 1;

        // Reference: the safe sequential loop filter.
        let sequential = {
            let _override = LoopFilterOverride::sequential();
            decode_displayed_frames(&bytes)
        };

        assert!(
            !sequential.is_empty(),
            "{name}: no displayed frames decoded (bad vector?)"
        );

        for iter in 0..PARALLEL_ITERS {
            let (invocations_before, parallel, invocations_after) = {
                let _override = LoopFilterOverride::parallel();
                let before = WAVEFRONT_INVOCATIONS.load(Ordering::Relaxed);
                let parallel = decode_displayed_frames(&bytes);
                let after = WAVEFRONT_INVOCATIONS.load(Ordering::Relaxed);
                (before, parallel, after)
            };
            assert!(
                invocations_after > invocations_before,
                "{name}: parallel iteration {iter} did not execute the wavefront"
            );
            assert_eq!(
                parallel.len(),
                sequential.len(),
                "{name}: displayed frame count differs (iter {iter})"
            );
            for (i, (p, s)) in parallel.iter().zip(sequential.iter()).enumerate() {
                assert_eq!(
                    p, s,
                    "{name}: frame {i} differs, wavefront vs sequential (iter {iter})"
                );
            }
        }
        eprintln!(
            "{name}: {} displayed frames byte-identical, wavefront vs sequential ({PARALLEL_ITERS} parallel iters)",
            sequential.len()
        );
    }

    if tested_vectors == 0 {
        eprintln!("[skip] loop-filter parallel vectors not found");
    }
}
