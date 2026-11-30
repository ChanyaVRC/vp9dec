# vp9dec

A clean-room, zero-dependency VP9 video decoder written in Rust. It decodes all four VP9
profiles (0–3: 8/10/12-bit, 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4) and its output is bit-exact against the
official libvpx conformance vectors, with and without AVX2 acceleration.

[crates.io](https://crates.io/crates/vp9dec) · [GitHub](https://github.com/ChanyaVRC/vp9dec) · [API docs (rustdoc)](https://chanyavrc.github.io/vp9dec/)

- **Clean-room.** Decode logic comes only from the [VP9 Bitstream & Decoding Process
  Specification v0.7](https://storage.googleapis.com/downloads.webmproject.org/docs/vp9/vp9-bitstream-specification-v0.7-20170222-draft.pdf);
  no other decoder's source is consulted.
- **No dependencies.** The crate (`src/`) uses the Rust standard library only. Test tooling uses a
  single self-referential dev-dependency that enables the `test-support` feature.
- **Modern Rust.** Edition 2024; requires Rust 1.100 or newer (`rust-version = "1.100"`).
- **Bit-exact.** All 315 MD5-checkable official test vectors decode to exactly the bytes libvpx
  produces.

## Quick start

```toml
[dependencies]
vp9dec = "0.2"
```

Decode an IVF file frame by frame:

```rust
use vp9dec::ivf::IvfReader;
use vp9dec::{Decoder, PlaneData};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read("input.ivf")?;
    let mut decoder = Decoder::new();

    for chunk in IvfReader::new(&bytes)? {
        // One call per container chunk, in decode order.
        for decoded in decoder.decode_frame(chunk?.data)? {
            // Hidden frames (e.g. altref) have no picture to show.
            if let Some(frame) = decoded.frame {
                println!("{}x{} @ {}-bit", frame.width, frame.height, frame.bit_depth);
                match &frame.y {
                    PlaneData::U8(luma) => { /* 8-bit samples, row-major */ let _ = luma; }
                    PlaneData::U16(luma) => { /* 10/12-bit samples */ let _ = luma; }
                }
            }
        }
    }
    Ok(())
}
```

For untrusted input, bound memory before any allocation happens with
`Decoder::with_limits(DecoderLimits { max_luma_samples, max_width, max_height })`.

## Public API

| Item | Purpose |
| --- | --- |
| `Decoder` | Stateful decoder for one VP9 stream (reference frames, probability contexts and other cross-frame state live inside it). `Decoder::new()` / `Decoder::with_limits(DecoderLimits)`, then `decode_frame(&mut self, chunk: &[u8]) -> Result<Vec<DecodedFrame>, DecodeError>`. |
| `DecoderLimits` | Pre-allocation limits: `max_luma_samples` (default `1 << 27`), `max_width`, `max_height`. |
| `DecodedFrame` | One constituent VP9 frame of a chunk: `info: Option<FrameDecodeInfo>` (`None` only for `show_existing_frame`) and `frame: Option<Frame>` (`None` for hidden frames). |
| `Frame` | A picture cropped to display size: `width`, `height`, `bit_depth`, `subsampling_x/y`, and `y` / `u` / `v` planes. |
| `PlaneData` | `U8(Vec<u8>)` for 8-bit streams, `U16(Vec<u16>)` for 10/12-bit streams; row-major. |
| `FrameDecodeInfo` | Read-only per-frame statistics (`intra_only`, `frame_is_intra`, `reset_frame_context`, `segmentation_enabled`, `seg_features_active`). |
| `DecodeError` | `Header`, `CompressedHeader`, `Tile`, `TruncatedFrame`, `MissingReferenceFrame`. Implements `Display` and `std::error::Error`. |
| `ivf` | `IvfReader` / `IvfHeader` / `IvfFrame` / `IvfError` to read an IVF container, and `write_ivf` to write one. |

A chunk may be a *superframe* holding several VP9 frames (for example a hidden altref frame plus a
visible frame). `decode_frame` splits it and returns one `DecodedFrame` per constituent frame, in
order. When several constituents are marked shown (spatial SVC), only the last keeps its `frame`,
matching libvpx. If a chunk fails, a failing frame does not commit its persistent state.

## Capabilities

- **Profiles 0–3**, 8/10/12-bit, all four chroma subsamplings.
- Key, intra-only and inter frames; compound prediction; reference scaling (SVC and mid-stream
  resize); multiple tiles; frame-parallel-mode streams; `show_existing_frame`; superframes.
- Full segmentation (segment-id decode with temporal prediction and all four `SEG_LVL_*` features).
- **AVX2 on x86_64**, runtime-detected: inter prediction, loop filter, all inverse transforms,
  and the `DC` / `V` / `H` / `TM` intra modes, at every bit depth. Other targets and the six
  directional intra modes (`D45`..`D207`) use the bit-exact scalar path. Set `VP9DEC_NO_SIMD=1` to
  force scalar everywhere.
- **Multi-threaded** with std threads only: frames with several tile columns (and one tile row)
  decode one tile column per worker, and the loop filter runs as a wavefront across superblock
  rows. If threads cannot be spawned the decoder falls back to sequential decode.
- **Robust against malformed input:** every official `invalid-*` vector is rejected at the same
  packet libvpx rejects it, and decoding arbitrary corrupted data returns an error instead of
  panicking.

## Architecture

The decode pipeline, in data-flow order. Internal modules are `pub(crate)`; a subset is exposed
as `#[doc(hidden)] pub` only under the `test-support` feature for the integration tests. Each
module's doc comment cites the spec sections it implements.

| Module | Role |
| --- | --- |
| `lib.rs` | Public API: `Decoder`, `Frame`, errors; per-frame orchestration and cross-frame state. |
| `ivf` | IVF container reader / writer (public). |
| `superframe` | Splits a chunk into its constituent VP9 frames. |
| `bit_reader`, `bool_coder` | Plain bit reader for the uncompressed header; the arithmetic (bool) decoder for the compressed header and tile data. |
| `header`, `compressed_header` | Uncompressed / compressed header parsing; the four probability-context slots and cross-frame persistent state. |
| `tile`, `tile/{mode_info, ref_ctx, mv_pred, residual, parallel}` | Tile decode: partitions, mode info, neighbour contexts, MV prediction, and residual (token decode, dequantization, per-plane prediction and reconstruction). `parallel` decodes tile columns on the worker pool. |
| `predict`, `transform`, `quant`, `scan`, `subpel` | Intra prediction and inter motion compensation; inverse DCT / ADST / WHT; dequantization; scan orders; sub-pixel filters. |
| `loop_filter` | Deblocking filter, applied once per frame after tile decode, wavefront-parallel over superblock rows. |
| `simd`, `simd/{inter, intra, loop_filter, transform}` | x86_64 AVX2 kernels with runtime detection (`VP9DEC_NO_SIMD=1` disables). |
| `dpb`, `framebuffer`, `counts` | The 8-slot reference-frame buffer (8-bit references stored packed as `u8`), frame/plane buffers and pooling, and syntax counters for probability adaptation. |
| `thread_pool` | Persistent std-only worker pool shared by tile decode and the loop filter. |
| `common`, `mv_ref_tables`, `prob_tables` | Shared constants and default probability tables; no decode logic. |
| `bench_timing` | Optional per-stage timing used by `examples/bench.rs` (feature `bench-timing`). |
| `test_support` | Encoder-side mirrors of the bit / bool coders for building synthetic test streams (feature `test-support`). |

## Testing and examples

```sh
cargo test                       # unit + integration tests; corpus-dependent tests skip if absent
cargo test --features test-support
cargo clippy --all-targets
cargo fmt --check
```

**Conformance vectors** are not committed. Fetch the official corpus (about 3.5 GB, idempotent)
and run the full sweep in release mode:

```sh
bash scripts/fetch-vectors.sh      # or: pwsh scripts/fetch-vectors.ps1
RUST_MIN_STACK=16777216 cargo test --release --test sweep_test official_vector_sweep -- --nocapture   # 315/315
VP9DEC_NO_SIMD=1 RUST_MIN_STACK=16777216 cargo test --release --test sweep_test official_vector_sweep -- --nocapture
```

Vectors are read from `tests/vectors/`; set `VP9DEC_VECTORS_DIR` to use a corpus stored elsewhere.
Each displayed frame is compared with the vector's `.ivf.md5` (10/12-bit output is hashed as
16-bit little-endian, the libvpx convention).

Beyond the official sweep, the test suite includes:

- `invalid_vector_test`: the 21 official `invalid-*` vectors must fail at the packet libvpx fails.
- `robustness_test`, `structured_fuzz_test`: no panics on corrupted input (set
  `VP9DEC_FUZZ_LONG_ITERS=10000` for a longer campaign).
- `simd_scalar_differential_test`: 27 generated scenarios decoded with and without SIMD in separate
  processes must match exactly.
- `synthetic_*` tests: hand-built streams for features without an official vector (segmentation
  `ALT_L` / `REF_FRAME` / `SKIP`, scaled references, high-bit-depth multi-tile, superframes),
  cross-decoded against ffmpeg's `libvpx-vp9` and native `vp9` decoders when ffmpeg is available
  (`VP9DEC_FFMPEG=/path/to/ffmpeg` or on `PATH`; skipped otherwise).
- `bbb_cross_check`: spot-checks the 7 `bbb` clips (which ship no upstream MD5) against ffmpeg.

**Examples**

```sh
cargo run --example decode_to_png -- vp90-2-12-droppable_1 50   # dump a frame to target/dump/*.png
cargo run --release --example bench                               # decode speed in MP/s
cargo run --release --features bench-timing --example bench -- --stages   # per-stage breakdown
cargo run --example webm_to_ivf -- in.webm out.ivf                # remux WebM to IVF (no re-encode)
```

CI (`.github/workflows/ci.yml`) runs fmt, clippy, and debug and `--release` builds and tests on
Linux, Windows and native Arm64, with SIMD auto-detected and forced off.

## Documentation

- [docs/implementation-notes.md](docs/implementation-notes.md): current design decisions,
  bit-exactness landmines and `unsafe` invariants, and known limits.
- [API reference (rustdoc)](https://chanyavrc.github.io/vp9dec/) or `cargo doc --open`.

## License

MIT
