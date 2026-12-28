//! AVX2 SIMD mirror of `predict::block_inter_predict`'s scalar two-pass 8-tap subpel
//! convolution (spec §8.5.2.4): specialized kernels for the common UNSCALED case
//! (`x_step == y_step == 16`, i.e. reference frame same size as the current frame) plus a
//! general edge-clamping kernel ([`block_inter_predict_scaled_u16_avx2`]). The direct-to-plane
//! `*_u16_avx2` entries write `u16` samples straight into the destination plane (with optional
//! compound averaging via `VPAVGW` / `PAVGW`, matching `round2(a + b, 1)`), dispatch full-pel
//! copy and 1D horizontal/vertical fast paths when `fx == 0` or `fy == 0`, use `_mm256_madd_epi16`
//! for 2 taps per instruction across all bit depths (8/10/12-bit), and use uninitialized stack
//! scratch so small blocks never pay a 34 KB zero-fill. `predict.rs` owns the dispatch and the
//! scalar fallback; this module owns only the vector kernels.

use crate::framebuffer::RefSlice;
use crate::predict::RefSample;
use crate::prob_tables::BILINEAR;
use crate::subpel::{MAX_BLOCK_DIM, MAX_INTERMEDIATE_HEIGHT, SUBPEL_FILTERS};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Loads 4 `u8` (zero-extended to `u16`) or 4 `u16` samples into the low 64 bits of an `__m128i`.
///
/// # Safety
/// Caller must confirm `avx2_enabled()` and `p` valid for 4 `S` reads.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4_u16<S: RefSample>(p: *const S) -> __m128i {
    // SAFETY: the caller guarantees `p` is valid for 4 `S` reads (4 bytes for `u8`, 8 for `u16`).
    if S::IS_U8 {
        _mm_cvtepu8_epi16(_mm_cvtsi32_si128(unsafe {
            (p as *const i32).read_unaligned()
        }))
    } else {
        unsafe { _mm_loadl_epi64(p as *const __m128i) }
    }
}

/// Loads 8 `u8` (zero-extended to `u16`) or 8 `u16` samples into an `__m128i`.
///
/// # Safety
/// Caller must confirm `avx2_enabled()` and `p` valid for 8 `S` reads.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load8_u16<S: RefSample>(p: *const S) -> __m128i {
    // SAFETY: the caller guarantees `p` is valid for 8 `S` reads (8 bytes for `u8`, 16 for `u16`).
    if S::IS_U8 {
        _mm_cvtepu8_epi16(unsafe { _mm_loadl_epi64(p as *const __m128i) })
    } else {
        unsafe { _mm_loadu_si128(p as *const __m128i) }
    }
}

/// Loads 16 `u8` (zero-extended to `u16`) or 16 `u16` samples into an `__m256i`.
///
/// # Safety
/// Caller must confirm `avx2_enabled()` and `p` valid for 16 `S` reads.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load16_u16<S: RefSample>(p: *const S) -> __m256i {
    // SAFETY: the caller guarantees `p` is valid for 16 `S` reads (16 bytes for `u8`, 32 for `u16`).
    if S::IS_U8 {
        _mm256_cvtepu8_epi16(unsafe { _mm_loadu_si128(p as *const __m128i) })
    } else {
        unsafe { _mm256_loadu_si256(p as *const __m256i) }
    }
}

/// Packs two `i32` subpel filter coefficients (each in `-24..=128`) as repeated `(a, b)` `i16`
/// pairs in a 256-bit register for `_mm256_madd_epi16`.
#[inline]
#[target_feature(enable = "avx2")]
fn pair_coeff_256(a: i32, b: i32) -> __m256i {
    let lo = a as i16;
    let hi = b as i16;
    _mm256_setr_epi16(
        lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi,
    )
}

/// 128-bit counterpart of [`pair_coeff_256`] for `_mm_madd_epi16`.
#[inline]
#[target_feature(enable = "avx2")]
fn pair_coeff_128(a: i32, b: i32) -> __m128i {
    let lo = a as i16;
    let hi = b as i16;
    _mm_setr_epi16(lo, hi, lo, hi, lo, hi, lo, hi)
}

/// Rounds (`(x + 64) >> 7`) and clips two 8-lane `i32` accumulators (`acc_lo` holding lanes
/// `0..4, 8..12` and `acc_hi` holding lanes `4..8, 12..16`) and packs them into 16 contiguous
/// `u16` lanes in exact order `0..16` (in-lane `VPACKUSDW` needs no cross-lane permute).
#[inline]
#[target_feature(enable = "avx2")]
fn round_clip_pack_16(
    acc_lo: __m256i,
    acc_hi: __m256i,
    round_add: __m256i,
    zero: __m256i,
    max_clip: __m256i,
) -> __m256i {
    let r_lo = _mm256_srai_epi32(_mm256_add_epi32(acc_lo, round_add), 7);
    let r_hi = _mm256_srai_epi32(_mm256_add_epi32(acc_hi, round_add), 7);
    let c_lo = _mm256_min_epi32(_mm256_max_epi32(r_lo, zero), max_clip);
    let c_hi = _mm256_min_epi32(_mm256_max_epi32(r_hi, zero), max_clip);
    _mm256_packus_epi32(c_lo, c_hi)
}

/// Rounds (`(x + 64) >> 7`), clips, and packs two 4-lane `i32` accumulators into 8 contiguous
/// `u16` lanes.
#[inline]
#[target_feature(enable = "avx2")]
fn round_clip_pack_8(
    acc_lo: __m128i,
    acc_hi: __m128i,
    round_add: __m128i,
    zero: __m128i,
    max_clip: __m128i,
) -> __m128i {
    let r_lo = _mm_srai_epi32(_mm_add_epi32(acc_lo, round_add), 7);
    let r_hi = _mm_srai_epi32(_mm_add_epi32(acc_hi, round_add), 7);
    let c_lo = _mm_min_epi32(_mm_max_epi32(r_lo, zero), max_clip);
    let c_hi = _mm_min_epi32(_mm_max_epi32(r_hi, zero), max_clip);
    _mm_packus_epi32(c_lo, c_hi)
}

/// Stores 16 `u16` values into `dst`, or averages them with existing `dst` via `VPAVGW`
/// (`(dst + v + 1) >> 1 == round2(dst + v, 1)`) when `compound` is true.
///
/// # Safety
/// Caller must confirm `avx2_enabled()` and `dst` valid for 16 `u16` writes (and initialized
/// reads when `compound`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_or_avg_16(dst: *mut u16, v: __m256i, compound: bool) {
    // SAFETY: the caller guarantees `dst` is valid for 16 `u16` writes (and initialized reads
    // when `compound`); the accesses are unaligned.
    unsafe {
        let out = if compound {
            _mm256_avg_epu16(_mm256_loadu_si256(dst as *const __m256i), v)
        } else {
            v
        };
        _mm256_storeu_si256(dst as *mut __m256i, out);
    }
}

/// 8-sample counterpart of [`store_or_avg_16`].
///
/// # Safety
/// Caller must confirm `avx2_enabled()` and `dst` valid for 8 `u16` writes (and initialized
/// reads when `compound`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_or_avg_8(dst: *mut u16, v: __m128i, compound: bool) {
    // SAFETY: the caller guarantees `dst` is valid for 8 `u16` writes (and initialized reads
    // when `compound`); the accesses are unaligned.
    unsafe {
        let out = if compound {
            _mm_avg_epu16(_mm_loadu_si128(dst as *const __m128i), v)
        } else {
            v
        };
        _mm_storeu_si128(dst as *mut __m128i, out);
    }
}

/// 4-sample counterpart of [`store_or_avg_16`].
///
/// # Safety
/// Caller must confirm `avx2_enabled()` and `dst` valid for 4 `u16` writes (and initialized
/// reads when `compound`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_or_avg_4(dst: *mut u16, v: __m128i, compound: bool) {
    // SAFETY: the caller guarantees `dst` is valid for 4 `u16` writes (and initialized reads
    // when `compound`); the accesses are unaligned.
    unsafe {
        let out = if compound {
            _mm_avg_epu16(_mm_loadl_epi64(dst as *const __m128i), v)
        } else {
            v
        };
        _mm_storel_epi64(dst as *mut __m128i, out);
    }
}

/// Accumulates 4 adjacent tap pairs `(s0,s1)..(s6,s7)` against pre-packed `i16` pair coefficients
/// into low/high `i32` accumulators (`8` pixels, 128-bit SSE/AVX2).
#[inline]
#[target_feature(enable = "avx2")]
fn madd_8tap_128(s: [__m128i; 8], c: [__m128i; 4]) -> (__m128i, __m128i) {
    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(s[0], s[1]), c[0]);
    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(s[0], s[1]), c[0]);
    for i in 1..4 {
        lo = _mm_add_epi32(
            lo,
            _mm_madd_epi16(_mm_unpacklo_epi16(s[2 * i], s[2 * i + 1]), c[i]),
        );
        hi = _mm_add_epi32(
            hi,
            _mm_madd_epi16(_mm_unpackhi_epi16(s[2 * i], s[2 * i + 1]), c[i]),
        );
    }
    (lo, hi)
}

/// 256-bit counterpart of [`madd_8tap_128`] (`16` pixels per call).
#[inline]
#[target_feature(enable = "avx2")]
fn madd_8tap_256(s: [__m256i; 8], c: [__m256i; 4]) -> (__m256i, __m256i) {
    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(s[0], s[1]), c[0]);
    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(s[0], s[1]), c[0]);
    for i in 1..4 {
        lo = _mm256_add_epi32(
            lo,
            _mm256_madd_epi16(_mm256_unpacklo_epi16(s[2 * i], s[2 * i + 1]), c[i]),
        );
        hi = _mm256_add_epi32(
            hi,
            _mm256_madd_epi16(_mm256_unpackhi_epi16(s[2 * i], s[2 * i + 1]), c[i]),
        );
    }
    (lo, hi)
}

/// Unified 1D subpel filter (`tap_step == 1` for horizontal, `src_stride` for vertical), writing
/// `rows` rows of `w` (`4 | 8 | 16 | 32 | 64`) `u16` samples into `dst` (stride `dst_stride`),
/// with optional compound averaging. Keeping `tap_step` as a runtime register halves monomorphized
/// `.text` size without hurting throughput.
///
/// # Safety
/// Caller must confirm `avx2_enabled()`, `matches!(w, 4 | 8 | 16 | 32 | 64)`, `src` valid for all
/// tap reads across `rows` rows at `src_stride`/`tap_step`, and `dst` valid for `rows` rows of
/// `w` `u16` writes at `dst_stride` (initialized when `compound`).
#[inline(never)]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::too_many_arguments,
    reason = "non-inlined AVX2 hot-path kernel ABI; scalar parameters map directly to safety contract"
)]
unsafe fn convolve_1d_u16_avx2<S: RefSample>(
    src: *const S,
    src_stride: usize,
    tap_step: usize,
    dst: *mut u16,
    dst_stride: usize,
    w: usize,
    rows: usize,
    coeffs: &[i32; 8],
    is_bilinear: bool,
    max_val: i32,
    compound: bool,
) {
    debug_assert!(matches!(w, 4 | 8 | 16 | 32 | 64));
    if w <= 8 {
        let round_add = _mm_set1_epi32(64);
        let zero = _mm_setzero_si128();
        let max_clip = _mm_set1_epi32(max_val);
        let c = [
            pair_coeff_128(coeffs[0], coeffs[1]),
            pair_coeff_128(coeffs[2], coeffs[3]),
            pair_coeff_128(coeffs[4], coeffs[5]),
            pair_coeff_128(coeffs[6], coeffs[7]),
        ];
        let c34 = pair_coeff_128(coeffs[3], coeffs[4]);
        // SAFETY (closure): every call passes a tap pointer inside the source span, valid for
        // `w` (4 or 8) `S` reads, per the function contract.
        let load = |p: *const S| unsafe { if w == 4 { load4_u16(p) } else { load8_u16(p) } };

        for r in 0..rows {
            // SAFETY: row `r` of `src`/`dst` lies inside the buffers (function contract).
            let (sp, dp) = unsafe { (src.add(r * src_stride), dst.add(r * dst_stride)) };
            let (acc_lo, acc_hi) = if is_bilinear {
                // SAFETY: taps 3 and 4 are inside the source span (function contract).
                let (p3, p4) = unsafe { (sp.add(3 * tap_step), sp.add(4 * tap_step)) };
                let s3 = load(p3);
                let s4 = load(p4);
                (
                    _mm_madd_epi16(_mm_unpacklo_epi16(s3, s4), c34),
                    if w == 8 {
                        _mm_madd_epi16(_mm_unpackhi_epi16(s3, s4), c34)
                    } else {
                        zero
                    },
                )
            } else {
                // SAFETY: all 8 taps are inside the source span (function contract).
                let s: [__m128i; 8] =
                    std::array::from_fn(|t| load(unsafe { sp.add(t * tap_step) }));
                madd_8tap_128(s, c)
            };
            let packed = round_clip_pack_8(acc_lo, acc_hi, round_add, zero, max_clip);
            // SAFETY: `dp` is valid for `w` `u16` writes (function contract).
            unsafe {
                if w == 4 {
                    store_or_avg_4(dp, packed, compound);
                } else {
                    store_or_avg_8(dp, packed, compound);
                }
            }
        }
        return;
    }

    // w is 16, 32, or 64 (multiple of 16): process 16 pixels per iteration with 256-bit AVX2.
    debug_assert_eq!(w % 16, 0);
    let round_add = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let max_clip = _mm256_set1_epi32(max_val);
    if is_bilinear {
        let c34 = pair_coeff_256(coeffs[3], coeffs[4]);
        for r in 0..rows {
            // SAFETY: taps 3/4 and the destination row lie inside the buffers (function contract).
            let (p3, p4, row_dst) = unsafe {
                (
                    src.add(r * src_stride + 3 * tap_step),
                    src.add(r * src_stride + 4 * tap_step),
                    dst.add(r * dst_stride),
                )
            };
            for col in (0..w).step_by(16) {
                // SAFETY: `col + 16 <= w`, so the 16-sample loads/stores stay inside the row.
                let (s3, s4) = unsafe { (load16_u16(p3.add(col)), load16_u16(p4.add(col))) };
                let acc_lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(s3, s4), c34);
                let acc_hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(s3, s4), c34);
                let packed = round_clip_pack_16(acc_lo, acc_hi, round_add, zero, max_clip);
                // SAFETY: as above.
                unsafe { store_or_avg_16(row_dst.add(col), packed, compound) };
            }
        }
    } else {
        let c = [
            pair_coeff_256(coeffs[0], coeffs[1]),
            pair_coeff_256(coeffs[2], coeffs[3]),
            pair_coeff_256(coeffs[4], coeffs[5]),
            pair_coeff_256(coeffs[6], coeffs[7]),
        ];
        for r in 0..rows {
            // SAFETY: the 8 tap rows and the destination row lie inside the buffers (function
            // contract).
            let (pt, row_dst): ([*const S; 8], *mut u16) = unsafe {
                let row_src = src.add(r * src_stride);
                (
                    std::array::from_fn(|t| row_src.add(t * tap_step)),
                    dst.add(r * dst_stride),
                )
            };
            for col in (0..w).step_by(16) {
                // SAFETY: `col + 16 <= w`, so the 16-sample loads/stores stay inside the row.
                let s: [__m256i; 8] =
                    std::array::from_fn(|t| unsafe { load16_u16(pt[t].add(col)) });
                let (acc_lo, acc_hi) = madd_8tap_256(s, c);
                let packed = round_clip_pack_16(acc_lo, acc_hi, round_add, zero, max_clip);
                // SAFETY: as above.
                unsafe { store_or_avg_16(row_dst.add(col), packed, compound) };
            }
        }
    }
}

/// Full-pel copy (or compound average via `VPAVGW`/`PAVGW`) for `fx == 0 && fy == 0`.
///
/// # Safety
/// Caller must confirm `avx2_enabled()`, `matches!(w, 4 | 8 | 16 | 32 | 64)`, `src` valid for `h`
/// rows of `w` `S` reads at `src_stride`, and `dst` valid for `h` rows of `w` `u16` writes at
/// `dst_stride` (initialized when `compound`).
#[inline(never)]
#[target_feature(enable = "avx2")]
unsafe fn copy_u16_avx2<S: RefSample>(
    src: *const S,
    src_stride: usize,
    dst: *mut u16,
    dst_stride: usize,
    w: usize,
    h: usize,
    compound: bool,
) {
    debug_assert!(matches!(w, 4 | 8 | 16 | 32 | 64));
    if w <= 8 {
        for r in 0..h {
            // SAFETY: row `r` of `src`/`dst` holds `w` (4 or 8) samples (function contract).
            unsafe {
                let sp = src.add(r * src_stride);
                let dp = dst.add(r * dst_stride);
                if w == 4 {
                    store_or_avg_4(dp, load4_u16(sp), compound);
                } else {
                    store_or_avg_8(dp, load8_u16(sp), compound);
                }
            }
        }
    } else {
        debug_assert_eq!(w % 16, 0);
        for r in 0..h {
            // SAFETY: row `r` of `src`/`dst` holds `w` samples and `c + 16 <= w` (function
            // contract).
            unsafe {
                let sp = src.add(r * src_stride);
                let dp = dst.add(r * dst_stride);
                for c in (0..w).step_by(16) {
                    store_or_avg_16(dp.add(c), load16_u16(sp.add(c)), compound);
                }
            }
        }
    }
}

/// Direct-to-plane unscaled AVX2 inter prediction (`x_step == y_step == 16`,
/// `w` in `{4, 8, 16, 32, 64}`). Writes `u16` output straight into `dst_base` at `(dst_x, dst_y)`
/// (or averages with existing `dst_base` via `VPAVGW`/`PAVGW` when `compound == true`).
///
/// # Safety
/// Caller must confirm `avx2_enabled()`, `matches!(w, 4 | 8 | 16 | 32 | 64)`,
/// `h <= MAX_BLOCK_DIM`, that `dst_base` holds rows `dst_y..dst_y + h` x cols `dst_x..dst_x + w`
/// (stride `dst_width`), and that `ref_data` (stride `ref_width`) covers every source pixel read
/// by the active `(fx, fy)` branch.
#[target_feature(enable = "avx2")]
#[expect(
    clippy::too_many_arguments,
    reason = "AVX2 hot-path inter prediction entry ABI; scalar bounds map directly to safety contract"
)]
pub(crate) unsafe fn block_inter_predict_u16_avx2<S: RefSample>(
    ref_data: &[S],
    ref_width: usize,
    dst_base: *mut u16,
    dst_width: usize,
    dst_x: usize,
    dst_y: usize,
    x0: i64,
    y0: i64,
    fx: usize,
    fy: usize,
    w: usize,
    h: usize,
    interp_filter: u8,
    max_val: i32,
    compound: bool,
) {
    debug_assert!(dst_x + w <= dst_width);
    debug_assert!(matches!(w, 4 | 8 | 16 | 32 | 64));
    debug_assert!(w <= MAX_BLOCK_DIM && h <= MAX_BLOCK_DIM);
    // SAFETY: the destination block lies inside the plane (function contract).
    let dst = unsafe { dst_base.add(dst_y * dst_width + dst_x) };
    let is_bilinear = interp_filter == BILINEAR;
    let filters = &SUBPEL_FILTERS[interp_filter as usize];

    // SAFETY (all arms): `ref_data` covers every source pixel read by the active `(fx, fy)`
    // branch (function contract), so the offset source pointers and the convolution/copy
    // reads stay in bounds; `dst` is valid for the `w x h` block; the two-pass arm's `tmp_ptr`
    // scratch holds `(h + 7) * w` samples (`h, w <= MAX_BLOCK_DIM`) and is fully written by
    // pass 1 before pass 2 reads it.
    match (fx == 0, fy == 0) {
        (true, true) => unsafe {
            let src = ref_data
                .as_ptr()
                .add((y0 as usize) * ref_width + (x0 as usize));
            copy_u16_avx2::<S>(src, ref_width, dst, dst_width, w, h, compound);
        },
        (false, true) => unsafe {
            let src = ref_data
                .as_ptr()
                .add((y0 as usize) * ref_width + ((x0 - 3) as usize));
            convolve_1d_u16_avx2::<S>(
                src,
                ref_width,
                1,
                dst,
                dst_width,
                w,
                h,
                &filters[fx],
                is_bilinear,
                max_val,
                compound,
            );
        },
        (true, false) => unsafe {
            let src = ref_data
                .as_ptr()
                .add(((y0 - 3) as usize) * ref_width + (x0 as usize));
            convolve_1d_u16_avx2::<S>(
                src,
                ref_width,
                ref_width,
                dst,
                dst_width,
                w,
                h,
                &filters[fy],
                is_bilinear,
                max_val,
                compound,
            );
        },
        (false, false) => unsafe {
            let mut intermediate =
                [MaybeUninit::<u16>::uninit(); (MAX_BLOCK_DIM + 7) * MAX_BLOCK_DIM];
            let tmp_ptr = intermediate.as_mut_ptr() as *mut u16;
            let src = ref_data
                .as_ptr()
                .add(((y0 - 3) as usize) * ref_width + ((x0 - 3) as usize));
            convolve_1d_u16_avx2::<S>(
                src,
                ref_width,
                1,
                tmp_ptr,
                w,
                w,
                h + 7,
                &filters[fx],
                is_bilinear,
                max_val,
                false,
            );
            convolve_1d_u16_avx2::<u16>(
                tmp_ptr,
                w,
                w,
                dst,
                dst_width,
                w,
                h,
                &filters[fy],
                is_bilinear,
                max_val,
                compound,
            );
        },
    }
}

/// Direct-to-plane edge-clamping AVX2 inter prediction for unscaled border blocks
/// (`x_step == y_step == 16`) AND scaled references (`x_step`/`y_step` != 16, SVC / resize).
///
/// # Safety
/// The caller must have confirmed `avx2_enabled()`, and must guarantee:
/// `matches!(w, 4 | 8 | 16 | 32 | 64)`; `h <= MAX_BLOCK_DIM`;
/// `ref_stride >= ref_width`; `ref_data.len() >= ref_stride * ref_height`;
/// `intermediate_height <= MAX_INTERMEDIATE_HEIGHT`; horizontal source span
/// `<= MAX_INTERMEDIATE_HEIGHT`; and `dst_base` holds rows `dst_y..dst_y + h` x cols
/// `dst_x..dst_x + w` (stride `dst_width`).
#[inline(never)]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::too_many_arguments,
    reason = "non-inlined AVX2 scaled inter prediction ABI; scalar bounds map directly to safety contract"
)]
pub(crate) unsafe fn block_inter_predict_scaled_u16_avx2(
    ref_data: RefSlice<'_>,
    ref_width: usize,
    ref_stride: usize,
    ref_height: usize,
    dst_base: *mut u16,
    dst_width: usize,
    dst_x: usize,
    dst_y: usize,
    x: i64,
    y: i64,
    x_step: i64,
    y_step: i64,
    w: usize,
    h: usize,
    intermediate_height: usize,
    interp_filter: u8,
    max_val: i32,
    compound: bool,
) {
    debug_assert!(matches!(w, 4 | 8 | 16 | 32 | 64));
    debug_assert!(w <= MAX_BLOCK_DIM && h <= MAX_BLOCK_DIM);
    debug_assert!(intermediate_height <= MAX_INTERMEDIATE_HEIGHT);
    debug_assert!(ref_stride >= ref_width);
    debug_assert!(ref_data.len() >= ref_stride * ref_height);
    debug_assert!(x_step >= 0 && y_step >= 0);

    // SAFETY: the destination block lies inside the plane (function contract).
    let dst = unsafe { dst_base.add(dst_y * dst_width + dst_x) };
    let last_x = ref_width as i64 - 1;
    let last_y = ref_height as i64 - 1;
    let filters = &SUBPEL_FILTERS[interp_filter as usize];

    if x_step == 16 && y_step == 16 {
        let (x0, y0) = (x >> 4, y >> 4);
        let (fx, fy) = ((x & 15) as usize, (y & 15) as usize);
        let is_bilinear = interp_filter == BILINEAR;

        // SAFETY (closure): every call passes `out` valid for `len` `u16` writes (the stack
        // scratch below is sized for `w + 7 <= MAX_BLOCK_DIM + 8` samples per row).
        let fill_clamped_row = |ref_y: usize, col_start: i64, len: usize, out: *mut u16| {
            let row_off = ref_y * ref_stride;
            if col_start >= 0
                && col_start + (len as i64) - 1 <= last_x
                && let RefSlice::U16(s) = ref_data
            {
                // SAFETY: `ref_y <= last_y` and the span `col_start..col_start + len` was
                // just checked to lie in `0..=last_x`, inside `ref_data` (`ref_stride *
                // ref_height` elements); `out` is valid for `len` writes (see above) and
                // cannot overlap the borrowed reference frame.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        s.as_ptr().add(row_off + col_start as usize),
                        out,
                        len,
                    );
                }
                return;
            }
            for i in 0..len {
                let sx = (col_start + i as i64).clamp(0, last_x) as usize;
                // SAFETY: `i < len`, `out` is valid for `len` writes (see above).
                unsafe { *out.add(i) = ref_data.get_i32(row_off + sx) as u16 };
            }
        };

        let mut line = [MaybeUninit::<u16>::uninit(); MAX_BLOCK_DIM + 8];
        let line_ptr = line.as_mut_ptr() as *mut u16;

        if fy == 0 {
            for r in 0..h {
                let ref_y = (y0 + r as i64).clamp(0, last_y) as usize;
                // SAFETY: row `r < h` of the destination block is inside the plane.
                let row_dst = unsafe { dst.add(r * dst_width) };
                if fx == 0 {
                    fill_clamped_row(ref_y, x0, w, line_ptr);
                    // SAFETY: `line_ptr` holds the `w` samples just written; `row_dst` is valid
                    // for `w` writes (and initialized reads when `compound`).
                    unsafe {
                        copy_u16_avx2::<u16>(line_ptr, w, row_dst, dst_width, w, 1, compound);
                    }
                } else {
                    fill_clamped_row(ref_y, x0 - 3, w + 7, line_ptr);
                    // SAFETY: `line_ptr` holds the `w + 7` samples just written (all 8 taps);
                    // `row_dst` is valid for `w` writes (initialized reads when `compound`).
                    unsafe {
                        convolve_1d_u16_avx2::<u16>(
                            line_ptr,
                            w + 7,
                            1,
                            row_dst,
                            dst_width,
                            w,
                            1,
                            &filters[fx],
                            is_bilinear,
                            max_val,
                            compound,
                        );
                    }
                }
            }
        } else {
            let mut tmp = [MaybeUninit::<u16>::uninit(); (MAX_BLOCK_DIM + 7) * MAX_BLOCK_DIM];
            let tmp_ptr = tmp.as_mut_ptr() as *mut u16;
            for r in 0..(h + 7) {
                let ref_y = (y0 - 3 + r as i64).clamp(0, last_y) as usize;
                // SAFETY: `r < h + 7`, so row `r` of the `(h + 7) x w` scratch is in bounds.
                let tmp_row = unsafe { tmp_ptr.add(r * w) };
                if fx == 0 {
                    fill_clamped_row(ref_y, x0, w, tmp_row);
                } else {
                    fill_clamped_row(ref_y, x0 - 3, w + 7, line_ptr);
                    // SAFETY: `line_ptr` holds the `w + 7` samples just written; `tmp_row` is
                    // valid for `w` writes.
                    unsafe {
                        convolve_1d_u16_avx2::<u16>(
                            line_ptr,
                            w + 7,
                            1,
                            tmp_row,
                            w,
                            w,
                            1,
                            &filters[fx],
                            is_bilinear,
                            max_val,
                            false,
                        );
                    }
                }
            }
            // SAFETY: pass 1 fully wrote the `(h + 7) x w` scratch; `dst` is valid for the
            // `w x h` block (initialized reads when `compound`).
            unsafe {
                convolve_1d_u16_avx2::<u16>(
                    tmp_ptr,
                    w,
                    w,
                    dst,
                    dst_width,
                    w,
                    h,
                    &filters[fy],
                    is_bilinear,
                    max_val,
                    compound,
                );
            }
        }
        return;
    }

    let mut pred = [MaybeUninit::<i32>::uninit(); MAX_BLOCK_DIM * MAX_BLOCK_DIM];
    let pred_ptr = pred.as_mut_ptr().cast::<i32>();
    // SAFETY: the caller upholds this function's contract, which mirrors the callee's;
    // `pred_ptr` is valid for the `w * h` `i32` writes.
    unsafe {
        block_inter_predict_scaled_strided_avx2(
            ref_data,
            ref_width,
            ref_stride,
            ref_height,
            x,
            y,
            x_step,
            y_step,
            w,
            h,
            intermediate_height,
            interp_filter,
            max_val,
            pred_ptr,
        );
    }
    for r in 0..h {
        // SAFETY: the callee fully wrote the `w * h` `i32` scratch, so row `r` is initialized
        // and in bounds; `dp` is valid for `w` `u16` writes (initialized reads when `compound`).
        unsafe {
            let sp = pred_ptr.add(r * w);
            let dp = dst.add(r * dst_width);
            if w == 4 {
                let v =
                    _mm_packus_epi32(_mm_loadu_si128(sp as *const __m128i), _mm_setzero_si128());
                store_or_avg_4(dp, v, compound);
            } else {
                for c in (0..w).step_by(8) {
                    let lo = _mm_loadu_si128(sp.add(c) as *const __m128i);
                    let hi = _mm_loadu_si128(sp.add(c + 4) as *const __m128i);
                    store_or_avg_8(dp.add(c), _mm_packus_epi32(lo, hi), compound);
                }
            }
        }
    }
}

/// Test-only arguments shared by [`block_inter_predict_avx2`] and [`block_inter_predict_avx2_w4`].
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) struct UnscaledInterTestArgs {
    pub(crate) src_row0: i64,
    pub(crate) src_col0: i64,
    pub(crate) fx: usize,
    pub(crate) fy: usize,
    pub(crate) w: usize,
    pub(crate) h: usize,
    pub(crate) intermediate_height: usize,
    pub(crate) interp_filter: u8,
    pub(crate) max_val: i32,
}

/// AVX2 mirror of `predict::block_inter_predict`'s scalar two-pass 8-tap FIR (legacy `i32`
/// output buffer entry point kept for `tests/unit/simd.rs`; decode paths call
/// [`block_inter_predict_u16_avx2`]).
///
/// # Safety
/// Same contract as before: caller confirms `avx2_enabled()`, `matches!(args.w, 4 | 8 | 16 | 32 | 64)`,
/// `args.h <= MAX_BLOCK_DIM`, and that rows `args.src_row0..args.src_row0 + args.intermediate_height`
/// and cols `args.src_col0..args.src_col0 + args.w + 7` lie in `ref_data` (stride `ref_width`).
#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn block_inter_predict_avx2(
    ref_data: &[u16],
    ref_width: usize,
    args: UnscaledInterTestArgs,
    pred: &mut [i32],
) {
    let UnscaledInterTestArgs {
        src_row0,
        src_col0,
        fx,
        fy,
        w,
        h,
        intermediate_height,
        interp_filter,
        max_val,
    } = args;
    debug_assert!(matches!(w, 4 | 8 | 16 | 32 | 64));
    debug_assert!(w <= MAX_BLOCK_DIM && h <= MAX_BLOCK_DIM);
    debug_assert!(intermediate_height <= MAX_INTERMEDIATE_HEIGHT);
    debug_assert_eq!(pred.len(), w * h);
    debug_assert!(src_row0 >= 0 && src_col0 >= 0);

    let mut out_u16 = [MaybeUninit::<u16>::uninit(); MAX_BLOCK_DIM * MAX_BLOCK_DIM];
    let out_ptr = out_u16.as_mut_ptr().cast::<u16>();
    // SAFETY: the caller guarantees the source span lies inside `ref_data` (function
    // contract); `out_ptr` is a `w x h` scratch (`w, h <= MAX_BLOCK_DIM`) written in full.
    unsafe {
        block_inter_predict_u16_avx2::<u16>(
            ref_data,
            ref_width,
            out_ptr,
            w,
            0,
            0,
            src_col0 + 3,
            src_row0 + 3,
            fx,
            fy,
            w,
            h,
            interp_filter,
            max_val,
            false,
        );
    }
    for (i, dst) in pred.iter_mut().enumerate() {
        // SAFETY: `pred.len() == w * h` (asserted), all written above.
        *dst = unsafe { *out_ptr.add(i) } as i32;
    }
}

/// Width-4 companion to [`block_inter_predict_avx2`] (kept for `tests/unit/simd.rs`).
///
/// # Safety
/// Same contract as [`block_inter_predict_avx2`] with `w == 4`.
#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn block_inter_predict_avx2_w4(
    ref_data: &[u16],
    ref_width: usize,
    args: UnscaledInterTestArgs,
    pred: &mut [i32],
) {
    // SAFETY: same contract as this function's (with `w == 4`).
    unsafe {
        block_inter_predict_avx2(
            ref_data,
            ref_width,
            UnscaledInterTestArgs { w: 4, ..args },
            pred,
        );
    }
}

/// General edge-clamping AVX2 mirror of `predict::block_inter_predict_scalar`'s two-pass
/// 8-tap subpel FIR (spec §8.5.2.3-8.5.2.4). Used for scaled references (`x_step`/`y_step`
/// differ from 16 -- SVC / resize) and directly tested by `tests/unit/simd.rs`.
///
/// # Safety
/// The caller must have confirmed `avx2_enabled()`, and must guarantee:
/// `ref_data.len() >= ref_dims.0 * ref_dims.1`; `intermediate_height <= MAX_INTERMEDIATE_HEIGHT`;
/// horizontal source span `<= MAX_INTERMEDIATE_HEIGHT`; and `pred.len() == region.w * region.h`.
#[cfg(test)]
#[target_feature(enable = "avx2")]
pub unsafe fn block_inter_predict_scaled_avx2(
    ref_data: &[u16],
    ref_dims: (usize, usize),
    region: crate::predict::SubpelRegion,
    intermediate_height: usize,
    interp_filter: u8,
    max_val: i32,
    pred: &mut [i32],
) {
    let (ref_width, ref_height) = ref_dims;
    debug_assert_eq!(pred.len(), region.w * region.h);
    // SAFETY: same contract as this function's; `pred` has `region.w * region.h` elements.
    unsafe {
        block_inter_predict_scaled_strided_avx2(
            RefSlice::U16(ref_data),
            ref_width,
            ref_width,
            ref_height,
            region.x,
            region.y,
            region.x_step,
            region.y_step,
            region.w,
            region.h,
            intermediate_height,
            interp_filter,
            max_val,
            pred.as_mut_ptr(),
        );
    }
}

/// Stride-aware general edge-clamping AVX2 inter-prediction core (`ref_stride >= ref_width`),
/// writing all `w * h` output samples to `pred_ptr` (allowing uninitialized stack scratch).
///
/// # Safety
/// Caller must confirm `avx2_enabled()`, `matches!(w, 4 | 8 | 16 | 32 | 64)`,
/// `h <= MAX_BLOCK_DIM`, `ref_stride >= ref_width`,
/// `ref_data.len() >= ref_stride * ref_height`, `intermediate_height <= MAX_INTERMEDIATE_HEIGHT`,
/// horizontal source span `<= MAX_INTERMEDIATE_HEIGHT`, and `pred_ptr` valid for writes of
/// `w * h` contiguous `i32` elements.
#[inline(never)]
#[target_feature(enable = "avx2")]
#[expect(
    clippy::too_many_arguments,
    reason = "non-inlined AVX2 strided inter prediction core ABI; scalar bounds map directly to safety contract"
)]
unsafe fn block_inter_predict_scaled_strided_avx2(
    ref_data: RefSlice<'_>,
    ref_width: usize,
    ref_stride: usize,
    ref_height: usize,
    x: i64,
    y: i64,
    x_step: i64,
    y_step: i64,
    w: usize,
    h: usize,
    intermediate_height: usize,
    interp_filter: u8,
    max_val: i32,
    pred_ptr: *mut i32,
) {
    debug_assert!(matches!(w, 4 | 8 | 16 | 32 | 64));
    debug_assert!(w <= MAX_BLOCK_DIM && h <= MAX_BLOCK_DIM);
    debug_assert!(intermediate_height <= MAX_INTERMEDIATE_HEIGHT);
    debug_assert!(ref_stride >= ref_width);
    debug_assert!(ref_data.len() >= ref_stride * ref_height);
    debug_assert!(x_step >= 0 && y_step >= 0);

    let filters = &SUBPEL_FILTERS[interp_filter as usize];
    let last_x = ref_width as i64 - 1;
    let last_y = ref_height as i64 - 1;

    let wp = if w == 4 { 8 } else { w };
    let groups = wp / 8;

    let col_min = (x >> 4) - 3;
    let span = ((((x & 15) + x_step * (w as i64 - 1)) >> 4) + 8) as usize;
    debug_assert!(span <= MAX_INTERMEDIATE_HEIGHT);
    let mut gidx = [[0i32; 8]; MAX_BLOCK_DIM / 8];
    let mut hcoef = [[[0i32; 8]; 8]; MAX_BLOCK_DIM / 8];
    for c in 0..wp {
        let p = x + x_step * (c.min(w - 1) as i64);
        gidx[c / 8][c % 8] = ((p >> 4) - 3 - col_min) as i32;
        for (t, &coeff) in filters[(p & 15) as usize].iter().enumerate() {
            hcoef[c / 8][t][c % 8] = coeff;
        }
    }

    let mut src_col = [0usize; MAX_INTERMEDIATE_HEIGHT];
    for (i, sc) in src_col[..span].iter_mut().enumerate() {
        *sc = (col_min + i as i64).clamp(0, last_x) as usize;
    }

    let round_add = _mm256_set1_epi32(64);
    let zero = _mm256_setzero_si256();
    let max_clip = _mm256_set1_epi32(max_val);

    let mut intermediate = [MaybeUninit::<i32>::uninit(); MAX_INTERMEDIATE_HEIGHT * MAX_BLOCK_DIM];
    let inter_ptr = intermediate.as_mut_ptr() as *mut i32;
    let mut scratch = [MaybeUninit::<i32>::uninit(); MAX_INTERMEDIATE_HEIGHT];
    let scratch_ptr = scratch.as_mut_ptr() as *mut i32;

    for r in 0..intermediate_height {
        let ref_y = ((y >> 4) + r as i64 - 3).clamp(0, last_y) as usize;
        let row_off = ref_y * ref_stride;
        for (i, &sc) in src_col[..span].iter().enumerate() {
            // SAFETY: `i < span <= MAX_INTERMEDIATE_HEIGHT`, the capacity of `scratch`.
            unsafe { *scratch_ptr.add(i) = ref_data.get_i32(row_off + sc) };
        }
        for (g, (idx_lanes, taps)) in gidx[..groups]
            .iter()
            .zip(hcoef[..groups].iter())
            .enumerate()
        {
            // SAFETY: `idx_lanes` is a `[i32; 8]`, exactly one 256-bit load.
            let idx = unsafe { _mm256_loadu_si256(idx_lanes.as_ptr() as *const __m256i) };
            let mut acc = zero;
            for (t, tap_lanes) in taps.iter().enumerate() {
                // SAFETY: each lane index is `(p >> 4) - 3 - col_min`, so `idx + t < span` --
                // inside the `span` samples written into `scratch` for this row (scale 4 =
                // `i32` elements); `tap_lanes` is a `[i32; 8]`, exactly one 256-bit load.
                let (vals, coeff) = unsafe {
                    (
                        _mm256_i32gather_epi32::<4>(scratch_ptr.add(t), idx),
                        _mm256_loadu_si256(tap_lanes.as_ptr() as *const __m256i),
                    )
                };
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(vals, coeff));
            }
            acc = _mm256_srai_epi32(_mm256_add_epi32(acc, round_add), 7);
            acc = _mm256_min_epi32(_mm256_max_epi32(acc, zero), max_clip);
            // SAFETY: `r < intermediate_height`, `g < groups`, so the 8-lane store lies inside
            // the `intermediate_height * wp` scratch.
            unsafe { _mm256_storeu_si256(inter_ptr.add(r * wp + g * 8) as *mut __m256i, acc) };
        }
    }

    for r in 0..h {
        let p = (y & 15) + y_step * (r as i64);
        let vcoeffs = &filters[(p & 15) as usize];
        let base_row = (p >> 4) as usize;
        for g in 0..groups {
            let mut acc = zero;
            for (t, &tap) in vcoeffs.iter().enumerate() {
                // SAFETY: `base_row + t < intermediate_height` (the first pass produced every row
                // the vertical taps reach), so the 8-lane load is inside the initialized scratch.
                let vals = unsafe {
                    let ptr = inter_ptr.add((base_row + t) * wp + g * 8);
                    _mm256_loadu_si256(ptr as *const __m256i)
                };
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(vals, _mm256_set1_epi32(tap)));
            }
            acc = _mm256_srai_epi32(_mm256_add_epi32(acc, round_add), 7);
            acc = _mm256_min_epi32(_mm256_max_epi32(acc, zero), max_clip);
            // SAFETY: `pred_ptr` is valid for `w * h` `i32` writes (function contract); row `r`,
            // group `g` is within that (`w == 4` writes 4 lanes, otherwise 8 per group).
            unsafe {
                if w == 4 {
                    _mm_storeu_si128(
                        pred_ptr.add(r * 4) as *mut __m128i,
                        _mm256_castsi256_si128(acc),
                    );
                } else {
                    _mm256_storeu_si256(pred_ptr.add(r * w + g * 8) as *mut __m256i, acc);
                }
            }
        }
    }
}
