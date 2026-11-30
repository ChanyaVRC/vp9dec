# Implementation notes

Non-obvious design decisions, bit-exactness hazards, and known limits of the decoder as it is
today. The architecture and module map are in [README.md](../README.md); change-navigation and the
acceptance gate are the `vp9dec-architecture` and `verify-vp9dec` skills. This file describes the
current state only and stays concise.

## Design

- **Output model.** `Decoder::decode_frame(chunk)` returns one `DecodedFrame` per constituent VP9
  frame of the chunk. A hidden frame (`show_frame == 0`) has `frame: None`; a `show_existing_frame`
  chunk has `info: None`. When one chunk marks several constituents as shown (spatial SVC), only
  the **last** shown one keeps its `frame`, matching the libvpx / ffmpeg oracle; the others keep
  their `info`.
- **Sample storage.** `PlaneData` is `U8` for 8-bit and `U16` for 10/12-bit. 8-bit DPB references
  are stored as packed `u8` and widened on the fly during motion compensation; 10/12-bit
  references keep cropped `u16` planes.
- **Cross-frame ownership.** DPB slots, `prev_mi_grid`, `prev_segment_ids` and the
  compressed-header probability context are shared via `Arc` or borrowed rather than deep-cloned
  per frame. Frame buffers, `MiGrid`, above-contexts, tile scratch and syntax counters are pooled
  and reused (at most one buffer set per active resolution, capped at 3).
- **Error atomicity.** A frame that fails to decode does not commit its persistent state (DPB,
  frame contexts, color config, `PrevSegmentIds`). In a superframe, constituents that already
  succeeded keep their state updates.
- **Resource limits.** `DecoderLimits` (`max_luma_samples`, `max_width`, `max_height`) is checked
  before any per-frame allocation; the default luma cap is `1 << 27` samples.
- **SIMD.** AVX2 (x86_64, runtime-detected and cached, `VP9DEC_NO_SIMD=1` forces scalar) covers,
  at all of 8/10/12-bit: inter prediction (unscaled, and the general edge-clamping kernel used
  for reference-scaled blocks and for unscaled blocks whose filter window crosses a reference
  edge); both loop-filter directions; all inverse transforms (DCT_DCT, ADST-containing types at
  4/8/16, lossless 4x4 WHT) fused with reconstruction; and `DC_PRED` (all four availability
  variants), `V_PRED`, `H_PRED`, `TM_PRED`. SIMD output must equal the scalar path byte for byte.
- **Tile-parallel decode** (`decode_tiles_parallel`, `src/tile/parallel.rs`). A frame with more than
  one tile column and exactly one tile row decodes each tile column on a pooled worker
  `TileDecoder` on the persistent std-only `thread_pool`. Workers bind non-owning views into
  disjoint column strips of the parent frame's planes and `MiGrid`, so no strips are copied back.
  The per-worker adaptation counts are summed afterwards. Frames with several tile rows, or a
  single tile column, decode sequentially, as does any frame if worker threads cannot be spawned.
- **Loop-filter parallelism.** The deblocking filter runs once per frame, after tile decode, with
  all three planes in one `thread::scope` wavefront (`loop_filter::wavefront_filter_planes`):
  superblock rows are distributed round-robin over `min(available_parallelism, sb_rows)` workers,
  each row lagging the one above (see the landmine). Small frames (`LF_PARALLEL_MIN_MI`) filter
  sequentially through safe `Plane` access. Both paths share the filter arithmetic through the
  `PlaneAccess` trait.
- **Segmentation.** Segment-id decode (including temporal prediction) and all four `SEG_LVL_*`
  features are implemented.
- **Test layout.** Unit-test bodies live under `tests/unit/` and are included from their owning
  module with `#[cfg(test)] #[path = "..."] mod tests;`, so they keep private access without
  widening the API. Shared unit fixtures are in `tests/unit/support.rs`; integration tests are the
  top-level `tests/*.rs` files, most gated by `required-features = ["test-support"]`.
- **Conformance hashing.** 10/12-bit MD5s are computed over 16-bit little-endian output (libvpx
  convention); `tests/common`'s `i420_bytes` emits `U16` planes that way.

## Landmines (bit-exactness and safety hazards)

- **Trust the empirical sweep over spec or static reasoning.** The sub-8x8 chroma MV block index
  in `tile/residual.rs` is `(y * num4x4w + x)` and is bit-exact. A plausible spec-grounded
  "correction" to it (aimed at 4:2:2) regresses the official 4:2:2 vector. When a hypothesis and
  the sweep disagree, the sweep wins.
- **Tile-column independence.** Tile-parallel decode is correct only because every current-frame
  access a tile makes stays within its own columns: the left neighbour is gated at the tile
  boundary (`avail_l = col > mi_col_start`), intra above-right reads are bounded by the prediction
  block (`not_on_right`), MV candidates by `is_inside`, and nothing reads the not-yet-decoded
  column to the right. The one deliberate exception: edge superblocks of the **last** tile column
  write past `MiCols*8` into the superblock-rounded padding, so that column's strip extends to the
  full padded width (`spawn_column_worker`). Padding is never copied back, so it stays zero exactly
  as in sequential decode. After touching availability or prediction near tile edges, re-run the
  `vp90-2-08-tile_1x{2,4,8}` sweep vectors and `tests/tile_parallel_test.rs`.
- **Loop-filter wavefront (`unsafe`; the 2-superblock lag is load-bearing).** Workers write
  disjoint pixels of one plane buffer through a shared raw `PlaneView`, so nothing checks
  disjointness; correctness rests on the ordering. Superblock (r,c) may be filtered only once row
  r-1 has finished column **c+2**, not c+1: (r,c)'s top-edge pass and (r-1,c+1)'s left-edge pass
  both write a shared 8x8 corner. The gate is a per-row `AtomicU32` progress counter (`Release`
  on publish, `Acquire` on wait, which also publishes the written pixels). A wrong lag or ordering
  produces an **intermittent** race. After any change here, run
  `tests/loop_filter_parallel_test.rs` and the full sweep in both SIMD configurations several
  times; one green run is not enough.
- **Per-depth SIMD kernel split.** The four AVX2 families are all-depth, each by a different
  mechanism: inter prediction takes a `max_val = (1<<bit_depth)-1` clip bound; the loop filter
  scales its 8-bit constants by `<< (bit_depth-8)`; the DCT_DCT transform swaps its butterfly
  multiply width; the ADST-containing transforms swap the whole lane width. Any new SIMD kernel
  with hardcoded 8-bit constants or i32-tight arithmetic must gate on `bit_depth == 8` until it is
  made depth-aware.
- **DCT_DCT transform lanes are i32 at every depth; only the multiplies are depth-gated.** Spec
  §8.7.1.1 bounds every stored intermediate to `8 + BitDepth` signed bits, so i32 lanes suffice,
  but `t*cos64` products fit i32 only at 8-bit. `tile/residual.rs` routes 8-bit to the
  `mullo`-product kernel (`inverse_transform_dct_dct_reconstruct_avx2`) and 10/12-bit to
  `_hbd_avx2`, whose `b_op_simd_hbd` uses 32x32→64 widening multiplies and rounds in i64. Never
  route 10/12-bit to the 8-bit kernel.
- **ADST kernels split by lane width.** Spec §8.7.1.1 bounds the ADST's unrounded `S` array to
  `24 + BitDepth` (up to 36) bits, beyond i32 lane storage at 10/12-bit. The i32-lane kernels
  (`inverse_transform_adst_reconstruct_avx2`, `iadst*_simd`, `sb_op_simd`, `sh_op_simd`) must be
  dispatched only at `bit_depth == 8`; 10/12-bit uses the i64-lane networks
  (`inverse_transform_adst_reconstruct_hbd_avx2`, `iadst*_i64`, `idct_i64`), which reproduce the
  scalar i64 arithmetic op for op and narrow to i32 only after the final `round2`.
- **SIMD and scalar can legitimately differ on non-conformant streams.** Coefficients beyond
  §8.7.1.1's bounds may wrap in SIMD i32 lanes where scalar i64 arithmetic does not. Only
  conformant streams are comparable, so `tests/simd_scalar_differential_test.rs` deliberately emits
  conformant blocks only; a differential fuzzer over malformed input would misreport this as a
  SIMD bug.
- **Inter-prediction scratch guards.** The edge-clamping dispatch's checks on `intermediate_height`
  and the horizontal `span` (both `<= MAX_INTERMEDIATE_HEIGHT` in `predict.rs`) protect the unsafe
  kernel's fixed scratch. They are redundant given the per-block ratio rejection below; keep them.
  The scalar fallback has the same limit and panics on its slice bounds past it, so upstream
  rejection, not a scalar fallback, is what makes out-of-range scaling safe.
- **Loop-filter gating and scaling.** The whole per-frame loop filter is gated on the frame-level
  `loop_filter_level` (spec §8.1) *before* per-block ref/mode deltas apply; running it on a frame
  that signaled "no filtering" is wrong. Filter constants are 8-bit and scale by
  `<< (bit_depth - 8)`, so any loop-filter change must be verified at 10/12-bit as well.
- **Malformed-input rejection in `decode_block`.** Before the residual/predict path (which indexes
  fixed tables and unwraps reference views), `decode_block` rejects a `BLOCK_INVALID` chroma block
  size, an inter block referencing an empty DPB slot, and an inter block referencing a frame more
  than 2x the current width or height (`TileError::RefFrameSizeOutOfRange`, spec §8.5.2.3's bound,
  which sizes the motion-compensation scratch). The size check must stay **per block**, not at
  reference-resolution time: a conformant stream may list an out-of-range slot in `ref_frame_idx`
  without predicting from it (`vp90-2-22-svc_1280x720_3` does). Conformant streams never trip
  these checks, so they are not dead code. Covered by `tests/robustness_test.rs` and
  `tests/synthetic_scaled_ref_test.rs`.
- **Heuristic rejection thresholds.** To pass the official `invalid-*` gate the decoder also
  rejects an absurd frame size (`HeaderError::FrameSizeTooLarge`), an inter reference whose bit
  depth or subsampling differs from the frame (`RefFrameFormatMismatch`), and a tile whose
  arithmetic decoder ends far from its buffer end (`TileError::CorruptTile`, thresholds
  `TILE_OVER_READ_LIMIT_BITS` / `TILE_UNDER_READ_LIMIT_BITS` in `tile.rs`). The tile thresholds
  sit well above the slack any conformant vector leaves and well below the smallest corruption in
  the invalid corpus, but they are empirical margins, not spec constants. Do not loosen them
  without re-running the full sweep and `tests/invalid_vector_test.rs`.
- **Memory-compaction invariants.** `MiInfo` is bit-packed to 24 bytes (representative `mv`, packed
  flags, and `extra`, which holds either four intra `sub_modes` or a sparse index into
  `MiGrid::sub_mvs`). **Sub-8x8 MV indices in `extra` are valid only during tile decoding within
  the owning worker**: tile-parallel workers write to their own `sub_mvs` and clear it on detach,
  leaving `extra` dangling in the parent grid afterwards; `clear_sub_mvs` clears it before
  `prev_mi_grid` is archived, and that grid only reads the representative `mv` and `ref_frame`.
  Column workers use non-owning `BorrowedStrip(*mut u16)` / `BorrowedStrip(*mut MiInfo)` views;
  **never** build a full-plane `&[T]` or `&mut [T]` over a `BorrowedStrip` (its inter-row gaps
  overlap sibling workers' columns). Use per-row `[0..width]` slices or raw base pointers.
- **SIMD `unsafe` is scoped to pointer access.** Under Edition 2024 (`unsafe_op_in_unsafe_fn`) every
  load/store/`ptr.add` sits in its own `unsafe { }` with a `// SAFETY:` note. Kernels that only
  touch register values or bounds-checked slices are *safe* `#[target_feature(enable = "avx2")] fn`s
  (callable without `unsafe` from other `avx2` functions); keep new helpers that way, and only mark
  a function `unsafe fn` when it takes a raw pointer whose validity the caller must vouch for.
  Helpers that use SSE2 intrinsics but not AVX2 need `#[target_feature(enable = "sse2")]` too --
  baseline SSE2 does not make the call safe.
- **`cargo fmt` is safe tree-wide.** The tree is normalized, so a plain `cargo fmt` touches only
  your change.

## Known limits

- **Scalar paths.** The six directional intra modes (`D45`..`D207`) have no SIMD kernel, and
  non-x86_64 targets (including aarch64) use the scalar path; there is no NEON implementation.
  The scalar paths are correct and bit-exact.
- **No official vector for `SEG_LVL_ALT_L`, `SEG_LVL_REF_FRAME`, `SEG_LVL_SKIP`.** They are
  verified by synthetic streams (`tests/synthetic_seg_test.rs`) cross-decoded byte-identically by
  ffmpeg's `libvpx-vp9` and native `vp9` decoders, not by the official sweep.
- **19 corpus clips have no upstream `.md5`** (7 `vp90-2-bbb_*`, 12 `vp90-2-tos_*` / `vp90-2-sintel_*`),
  so the sweep cannot MD5-check them and they are not part of the 315. They are cross-checked
  against ffmpeg's `libvpx-vp9` instead: the 12 tos/sintel clips in full, and the 7 bbb clips as a
  spot-check of the first 1000 frames each (`tests/bbb_cross_check.rs`).
- **Tile parallelism needs one tile row.** Frames with several tile rows decode sequentially because
  above-context state crosses tile-row boundaries.
