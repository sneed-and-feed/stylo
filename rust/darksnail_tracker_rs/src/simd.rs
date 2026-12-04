//! Isolated Quad-SIMD leaf kernels (`AVX2+FMA`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`, and scalar fallback).
//!
//! Every entry point exposed by this module accepts safe Rust types (scalars or bounds-validated
//! slices) so that [`crate::safe_core`] (`#![forbid(unsafe_code)]`) can invoke hardware-accelerated
//! leaf loops without containing a single `unsafe` block.

use crate::safe_core::{abs_f32, fmul_ieee};

// ============================================================================
// Hardware Square-Root Leaves
// ============================================================================

/// IEEE-754 `#![no_std]` square root in `f32` (SSE2 / NEON / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn fast_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically enabled.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` target feature is statically enabled on AArch64.
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::safe_core::fast_sqrt_scalar_f32(x)
    }
}

/// IEEE-754 `#![no_std]` square root in `f64` (SSE2 / NEON / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically enabled.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` target feature is statically enabled on AArch64.
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::safe_core::fast_sqrt_scalar_f64(x)
    }
}

// ============================================================================
// Frame Peak Absolute Value SIMD Leaf
// ============================================================================

/// Returns the maximum absolute intensity across `frame` (0.0 for empty slice).
#[inline]
pub(crate) fn frame_peak_abs_f32(frame: &[f32]) -> f32 {
    let total_pixels = frame.len();
    let frame_ptr = frame.as_ptr();
    let mut peak = 0.0f32;
    let mut pi = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `avx2` is statically enabled; `pi + 8 <= total_pixels == frame.len()`.
    unsafe {
        use core::arch::x86_64::*;
        let mut v_max = _mm256_setzero_ps();
        let sign_mask = _mm256_set1_ps(-0.0f32);
        while pi + 8 <= total_pixels {
            let v = _mm256_loadu_ps(frame_ptr.add(pi));
            let abs_v = _mm256_andnot_ps(sign_mask, v);
            v_max = _mm256_max_ps(v_max, abs_v);
            pi += 8;
        }
        let mut arr_max = [0.0f32; 8];
        _mm256_storeu_ps(arr_max.as_mut_ptr(), v_max);
        for &m in &arr_max {
            if m > peak {
                peak = m;
            }
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    // SAFETY: `sse2` is statically enabled; `pi + 4 <= total_pixels == frame.len()`.
    unsafe {
        use core::arch::x86_64::*;
        let mut v_max = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0f32);
        while pi + 4 <= total_pixels {
            let v = _mm_loadu_ps(frame_ptr.add(pi));
            let abs_v = _mm_andnot_ps(sign_mask, v);
            v_max = _mm_max_ps(v_max, abs_v);
            pi += 4;
        }
        let mut arr_max = [0.0f32; 4];
        _mm_storeu_ps(arr_max.as_mut_ptr(), v_max);
        for &m in &arr_max {
            if m > peak {
                peak = m;
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `pi + 4 <= total_pixels == frame.len()`.
    unsafe {
        use core::arch::aarch64::*;
        let mut v_max = vdupq_n_f32(0.0);
        while pi + 4 <= total_pixels {
            let v = vld1q_f32(frame_ptr.add(pi));
            let abs_v = vabsq_f32(v);
            v_max = vmaxq_f32(v_max, abs_v);
            pi += 4;
        }
        let mut arr_max = [0.0f32; 4];
        vst1q_f32(arr_max.as_mut_ptr(), v_max);
        for &m in &arr_max {
            if m > peak {
                peak = m;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `pi + 4 <= total_pixels == frame.len()`.
    unsafe {
        use core::arch::wasm32::*;
        let mut v_max = f32x4_splat(0.0);
        while pi + 4 <= total_pixels {
            let v = v128_load(frame_ptr.add(pi) as *const v128);
            let abs_v = f32x4_abs(v);
            v_max = f32x4_pmax(v_max, abs_v);
            pi += 4;
        }
        let arr_max = [
            f32x4_extract_lane::<0>(v_max),
            f32x4_extract_lane::<1>(v_max),
            f32x4_extract_lane::<2>(v_max),
            f32x4_extract_lane::<3>(v_max),
        ];
        for m in arr_max {
            if m > peak {
                peak = m;
            }
        }
    }

    let _ = frame_ptr;
    while pi < total_pixels {
        let v = abs_f32(frame[pi]);
        if v > peak {
            peak = v;
        }
        pi += 1;
    }
    peak
}

// ============================================================================
// Frame Difference Sum & Absolute Difference Sum SIMD Leaf
// ============================================================================

/// Returns `(sum(curr - prev), sum(|curr - prev|))` over `min(curr.len(), prev.len())`.
#[inline]
pub(crate) fn sum_diff_and_abs_diff_f32(frame_curr: &[f32], frame_prev: &[f32]) -> (f32, f32) {
    let total_pixels = frame_curr.len().min(frame_prev.len());
    let curr_ptr = frame_curr.as_ptr();
    let prev_ptr = frame_prev.as_ptr();
    let mut sum_diff = 0.0f32;
    let mut sum_abs_diff = 0.0f32;
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `avx2` is statically enabled; `i + 8 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let mut v_sum = _mm256_setzero_ps();
        let mut v_abs_sum = _mm256_setzero_ps();
        let sign_mask = _mm256_set1_ps(-0.0f32);
        while i + 8 <= total_pixels {
            let cur = _mm256_loadu_ps(curr_ptr.add(i));
            let prv = _mm256_loadu_ps(prev_ptr.add(i));
            let d = _mm256_sub_ps(cur, prv);
            v_sum = _mm256_add_ps(v_sum, d);
            let abs_d = _mm256_andnot_ps(sign_mask, d);
            v_abs_sum = _mm256_add_ps(v_abs_sum, abs_d);
            i += 8;
        }
        let mut arr_sum = [0.0f32; 8];
        let mut arr_abs = [0.0f32; 8];
        _mm256_storeu_ps(arr_sum.as_mut_ptr(), v_sum);
        _mm256_storeu_ps(arr_abs.as_mut_ptr(), v_abs_sum);
        sum_diff += arr_sum.iter().sum::<f32>();
        sum_abs_diff += arr_abs.iter().sum::<f32>();
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    // SAFETY: `sse2` is statically enabled; `i + 4 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let mut v_sum = _mm_setzero_ps();
        let mut v_abs_sum = _mm_setzero_ps();
        let sign_mask = _mm_set1_ps(-0.0f32);
        while i + 4 <= total_pixels {
            let cur = _mm_loadu_ps(curr_ptr.add(i));
            let prv = _mm_loadu_ps(prev_ptr.add(i));
            let d = _mm_sub_ps(cur, prv);
            v_sum = _mm_add_ps(v_sum, d);
            let abs_d = _mm_andnot_ps(sign_mask, d);
            v_abs_sum = _mm_add_ps(v_abs_sum, abs_d);
            i += 4;
        }
        let mut arr_sum = [0.0f32; 4];
        let mut arr_abs = [0.0f32; 4];
        _mm_storeu_ps(arr_sum.as_mut_ptr(), v_sum);
        _mm_storeu_ps(arr_abs.as_mut_ptr(), v_abs_sum);
        sum_diff += arr_sum.iter().sum::<f32>();
        sum_abs_diff += arr_abs.iter().sum::<f32>();
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `i + 4 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::aarch64::*;
        let mut v_sum = vdupq_n_f32(0.0);
        let mut v_abs_sum = vdupq_n_f32(0.0);
        while i + 4 <= total_pixels {
            let cur = vld1q_f32(curr_ptr.add(i));
            let prv = vld1q_f32(prev_ptr.add(i));
            let d = vsubq_f32(cur, prv);
            v_sum = vaddq_f32(v_sum, d);
            v_abs_sum = vaddq_f32(v_abs_sum, vabsq_f32(d));
            i += 4;
        }
        let mut arr_sum = [0.0f32; 4];
        let mut arr_abs = [0.0f32; 4];
        vst1q_f32(arr_sum.as_mut_ptr(), v_sum);
        vst1q_f32(arr_abs.as_mut_ptr(), v_abs_sum);
        sum_diff += arr_sum.iter().sum::<f32>();
        sum_abs_diff += arr_abs.iter().sum::<f32>();
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `i + 4 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::wasm32::*;
        let mut v_sum = f32x4_splat(0.0);
        let mut v_abs_sum = f32x4_splat(0.0);
        while i + 4 <= total_pixels {
            let cur = v128_load(curr_ptr.add(i) as *const v128);
            let prv = v128_load(prev_ptr.add(i) as *const v128);
            let d = f32x4_sub(cur, prv);
            v_sum = f32x4_add(v_sum, d);
            v_abs_sum = f32x4_add(v_abs_sum, f32x4_abs(d));
            i += 4;
        }
        sum_diff += f32x4_extract_lane::<0>(v_sum)
            + f32x4_extract_lane::<1>(v_sum)
            + f32x4_extract_lane::<2>(v_sum)
            + f32x4_extract_lane::<3>(v_sum);
        sum_abs_diff += f32x4_extract_lane::<0>(v_abs_sum)
            + f32x4_extract_lane::<1>(v_abs_sum)
            + f32x4_extract_lane::<2>(v_abs_sum)
            + f32x4_extract_lane::<3>(v_abs_sum);
    }

    let _ = (curr_ptr, prev_ptr);
    while i < total_pixels {
        let d = frame_curr[i] - frame_prev[i];
        sum_diff += d;
        sum_abs_diff += abs_f32(d);
        i += 1;
    }
    (sum_diff, sum_abs_diff)
}

// ============================================================================
// Beltrami 3x3 Exterior-Curl & 3-Point Discrete Morse Washout SIMD Leaf
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn beltrami_curl_scalar_pixel_safe(
    frame: &[f32],
    r0: usize,
    r1: usize,
    r2: usize,
    x: usize,
    grad_scale: f32,
    sat_thresh: f32,
    curv_thresh: f32,
    salience_out: &mut Option<&mut [f32]>,
    washout_mask_out: &mut Option<&mut [u8]>,
) {
    let p00 = frame[r0 + x - 1];
    let p01 = frame[r0 + x];
    let p02 = frame[r0 + x + 1];

    let p10 = frame[r1 + x - 1];
    let p11 = frame[r1 + x];
    let p12 = frame[r1 + x + 1];

    let p20 = frame[r2 + x - 1];
    let p21 = frame[r2 + x];
    let p22 = frame[r2 + x + 1];

    let gx = fmul_ieee(
        grad_scale,
        (p02 + fmul_ieee(2.0, p12) + p22) - (p00 + fmul_ieee(2.0, p10) + p20),
    );
    let gy = fmul_ieee(
        grad_scale,
        (p20 + fmul_ieee(2.0, p21) + p22) - (p00 + fmul_ieee(2.0, p01) + p02),
    );
    let mut sal = fast_sqrt(fmul_ieee(gx, gx) + fmul_ieee(gy, gy));

    let curv_x = abs_f32(p10 + p12 - fmul_ieee(2.0, p11));
    let is_washout = p11 > sat_thresh && curv_x < curv_thresh;

    if is_washout {
        sal = 0.0;
        if let Some(ref mut wash) = washout_mask_out {
            wash[r1 + x] = 1;
        }
    }
    if let Some(ref mut sal_buf) = salience_out {
        sal_buf[r1 + x] = sal;
    }
}

/// Pure scalar reference Beltrami 3x3 exterior-curl + 3-point discrete Morse washout pass.
#[inline]
pub fn beltrami_curl_scalar(
    frame: &[f32],
    h_usize: usize,
    w_usize: usize,
    mut salience_out: Option<&mut [f32]>,
    mut washout_mask_out: Option<&mut [u8]>,
    scale_factor: f32,
) {
    if h_usize <= 2 || w_usize <= 2 {
        return;
    }
    let Some(total) = h_usize.checked_mul(w_usize) else {
        return;
    };
    if frame.len() < total {
        return;
    }
    if let Some(ref sal) = salience_out {
        if sal.len() < total {
            return;
        }
    }
    if let Some(ref wash) = washout_mask_out {
        if wash.len() < total {
            return;
        }
    }

    let grad_scale = 0.125f32 / scale_factor;
    let sat_thresh = 0.85f32 * scale_factor;
    let curv_thresh = 0.04f32 * scale_factor;

    for y in 1..(h_usize - 1) {
        let r0 = (y - 1) * w_usize;
        let r1 = y * w_usize;
        let r2 = (y + 1) * w_usize;

        for x in 1..(w_usize - 1) {
            beltrami_curl_scalar_pixel_safe(
                frame,
                r0,
                r1,
                r2,
                x,
                grad_scale,
                sat_thresh,
                curv_thresh,
                &mut salience_out,
                &mut washout_mask_out,
            );
        }
    }
}

/// Safe slice-bounded Quad-SIMD dispatcher for the 3x3 Beltrami exterior-curl + 3-point Morse washout pass.
#[inline]
pub(crate) fn beltrami_curl_dispatch(
    frame: &[f32],
    h_usize: usize,
    w_usize: usize,
    mut salience_out: Option<&mut [f32]>,
    mut washout_mask_out: Option<&mut [u8]>,
    scale_factor: f32,
) {
    if h_usize <= 2 || w_usize <= 2 {
        return;
    }
    let Some(total) = h_usize.checked_mul(w_usize) else {
        return;
    };
    if frame.len() < total {
        return;
    }
    if let Some(ref sal) = salience_out {
        if sal.len() < total {
            return;
        }
    }
    if let Some(ref wash) = washout_mask_out {
        if wash.len() < total {
            return;
        }
    }

    let grad_scale = 0.125f32 / scale_factor;
    let sat_t = 0.85f32 * scale_factor;
    let curv_t = 0.04f32 * scale_factor;

    let frame_ptr = frame.as_ptr();

    for y in 1..(h_usize - 1) {
        let r0 = (y - 1) * w_usize;
        let r1 = y * w_usize;
        let r2 = (y + 1) * w_usize;
        let mut x = 1usize;

        // Re-borrow raw output pointers per row so scalar tail `&mut` access at the end of row `y`
        // never invalidates Stacked/Tree Borrows provenance used on row `y + 1`.
        let sal_ptr = salience_out
            .as_deref_mut()
            .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());
        let wash_ptr = washout_mask_out
            .as_deref_mut()
            .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
        // SAFETY: `avx2`+`fma` statically enabled; `x + 8 < w_usize` ensures indices `r{0,1,2} + x - 1`
        // through `r{0,1,2} + x + 8` are strictly `< total <= frame.len()`, and `r1 + x + 7 < total`.
        unsafe {
            use core::arch::x86_64::*;
            let scale = _mm256_set1_ps(grad_scale);
            let two = _mm256_set1_ps(2.0f32);
            let sign_mask = _mm256_set1_ps(-0.0f32);
            let sat_thresh = _mm256_set1_ps(sat_t);
            let curv_thresh = _mm256_set1_ps(curv_t);

            while x + 8 < w_usize {
                let p0_m = _mm256_loadu_ps(frame_ptr.add(r0 + x - 1));
                let p0_c = _mm256_loadu_ps(frame_ptr.add(r0 + x));
                let p0_p = _mm256_loadu_ps(frame_ptr.add(r0 + x + 1));

                let p1_m = _mm256_loadu_ps(frame_ptr.add(r1 + x - 1));
                let p1_c = _mm256_loadu_ps(frame_ptr.add(r1 + x));
                let p1_p = _mm256_loadu_ps(frame_ptr.add(r1 + x + 1));

                let p2_m = _mm256_loadu_ps(frame_ptr.add(r2 + x - 1));
                let p2_c = _mm256_loadu_ps(frame_ptr.add(r2 + x));
                let p2_p = _mm256_loadu_ps(frame_ptr.add(r2 + x + 1));

                let right = _mm256_add_ps(p0_p, _mm256_fmadd_ps(two, p1_p, p2_p));
                let left = _mm256_add_ps(p0_m, _mm256_fmadd_ps(two, p1_m, p2_m));
                let gx = _mm256_mul_ps(scale, _mm256_sub_ps(right, left));

                let bottom = _mm256_add_ps(p2_m, _mm256_fmadd_ps(two, p2_c, p2_p));
                let top = _mm256_add_ps(p0_m, _mm256_fmadd_ps(two, p0_c, p0_p));
                let gy = _mm256_mul_ps(scale, _mm256_sub_ps(bottom, top));

                let gx2_gy2 = _mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy));
                let mut sal = _mm256_sqrt_ps(gx2_gy2);

                let is_high = _mm256_cmp_ps(p1_c, sat_thresh, _CMP_GT_OQ);
                let curv_x = _mm256_sub_ps(_mm256_add_ps(p1_m, p1_p), _mm256_mul_ps(two, p1_c));
                let curv_abs = _mm256_andnot_ps(sign_mask, curv_x);
                let is_flat = _mm256_cmp_ps(curv_abs, curv_thresh, _CMP_LT_OQ);
                let washout = _mm256_and_ps(is_high, is_flat);

                sal = _mm256_andnot_ps(washout, sal);

                if !sal_ptr.is_null() {
                    _mm256_storeu_ps(sal_ptr.add(r1 + x), sal);
                }
                if !wash_ptr.is_null() {
                    let mask_i32 = _mm256_movemask_ps(washout);
                    for b in 0..8 {
                        if (mask_i32 & (1 << b)) != 0 {
                            *wash_ptr.add(r1 + x + b) = 1;
                        }
                    }
                }
                x += 8;
            }
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            not(all(target_feature = "avx2", target_feature = "fma"))
        ))]
        // SAFETY: `sse2` statically enabled; `x + 4 < w_usize` ensures all loads/stores are in-bounds.
        unsafe {
            use core::arch::x86_64::*;
            let scale = _mm_set1_ps(grad_scale);
            let two = _mm_set1_ps(2.0f32);
            let sign_mask = _mm_set1_ps(-0.0f32);
            let sat_thresh = _mm_set1_ps(sat_t);
            let curv_thresh = _mm_set1_ps(curv_t);

            while x + 4 < w_usize {
                let p0_m = _mm_loadu_ps(frame_ptr.add(r0 + x - 1));
                let p0_c = _mm_loadu_ps(frame_ptr.add(r0 + x));
                let p0_p = _mm_loadu_ps(frame_ptr.add(r0 + x + 1));

                let p1_m = _mm_loadu_ps(frame_ptr.add(r1 + x - 1));
                let p1_c = _mm_loadu_ps(frame_ptr.add(r1 + x));
                let p1_p = _mm_loadu_ps(frame_ptr.add(r1 + x + 1));

                let p2_m = _mm_loadu_ps(frame_ptr.add(r2 + x - 1));
                let p2_c = _mm_loadu_ps(frame_ptr.add(r2 + x));
                let p2_p = _mm_loadu_ps(frame_ptr.add(r2 + x + 1));

                let right = _mm_add_ps(_mm_add_ps(p0_p, _mm_mul_ps(two, p1_p)), p2_p);
                let left = _mm_add_ps(_mm_add_ps(p0_m, _mm_mul_ps(two, p1_m)), p2_m);
                let gx = _mm_mul_ps(scale, _mm_sub_ps(right, left));

                let bottom = _mm_add_ps(_mm_add_ps(p2_m, _mm_mul_ps(two, p2_c)), p2_p);
                let top = _mm_add_ps(_mm_add_ps(p0_m, _mm_mul_ps(two, p0_c)), p0_p);
                let gy = _mm_mul_ps(scale, _mm_sub_ps(bottom, top));

                let gx2_gy2 = _mm_add_ps(_mm_mul_ps(gx, gx), _mm_mul_ps(gy, gy));
                let mut sal = _mm_sqrt_ps(gx2_gy2);

                let is_high = _mm_cmpgt_ps(p1_c, sat_thresh);
                let curv_x = _mm_sub_ps(_mm_add_ps(p1_m, p1_p), _mm_mul_ps(two, p1_c));
                let curv_abs = _mm_andnot_ps(sign_mask, curv_x);
                let is_flat = _mm_cmplt_ps(curv_abs, curv_thresh);
                let washout = _mm_and_ps(is_high, is_flat);

                sal = _mm_andnot_ps(washout, sal);

                if !sal_ptr.is_null() {
                    _mm_storeu_ps(sal_ptr.add(r1 + x), sal);
                }
                if !wash_ptr.is_null() {
                    let mask_i32 = _mm_movemask_ps(washout);
                    for b in 0..4 {
                        if (mask_i32 & (1 << b)) != 0 {
                            *wash_ptr.add(r1 + x + b) = 1;
                        }
                    }
                }
                x += 4;
            }
        }

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: `neon` statically enabled; `x + 4 < w_usize` ensures all loads/stores are in-bounds.
        unsafe {
            use core::arch::aarch64::*;
            let scale = vdupq_n_f32(grad_scale);
            let two = vdupq_n_f32(2.0f32);
            let zero = vdupq_n_f32(0.0f32);
            let sat_thresh = vdupq_n_f32(sat_t);
            let curv_thresh = vdupq_n_f32(curv_t);

            while x + 4 < w_usize {
                let p0_m = vld1q_f32(frame_ptr.add(r0 + x - 1));
                let p0_c = vld1q_f32(frame_ptr.add(r0 + x));
                let p0_p = vld1q_f32(frame_ptr.add(r0 + x + 1));

                let p1_m = vld1q_f32(frame_ptr.add(r1 + x - 1));
                let p1_c = vld1q_f32(frame_ptr.add(r1 + x));
                let p1_p = vld1q_f32(frame_ptr.add(r1 + x + 1));

                let p2_m = vld1q_f32(frame_ptr.add(r2 + x - 1));
                let p2_c = vld1q_f32(frame_ptr.add(r2 + x));
                let p2_p = vld1q_f32(frame_ptr.add(r2 + x + 1));

                let right = vaddq_f32(p0_p, vfmaq_f32(p2_p, two, p1_p));
                let left = vaddq_f32(p0_m, vfmaq_f32(p2_m, two, p1_m));
                let gx = vmulq_f32(scale, vsubq_f32(right, left));

                let bottom = vaddq_f32(p2_m, vfmaq_f32(p2_p, two, p2_c));
                let top = vaddq_f32(p0_m, vfmaq_f32(p0_p, two, p0_c));
                let gy = vmulq_f32(scale, vsubq_f32(bottom, top));

                let gx2_gy2 = vfmaq_f32(vmulq_f32(gy, gy), gx, gx);
                let sal_raw = vsqrtq_f32(gx2_gy2);

                let is_high = vcgtq_f32(p1_c, sat_thresh);
                let curv_x = vsubq_f32(vaddq_f32(p1_m, p1_p), vmulq_f32(two, p1_c));
                let is_flat = vcltq_f32(vabsq_f32(curv_x), curv_thresh);
                let washout = vandq_u32(is_high, is_flat);
                let sal = vbslq_f32(washout, zero, sal_raw);

                if !sal_ptr.is_null() {
                    vst1q_f32(sal_ptr.add(r1 + x), sal);
                }
                if !wash_ptr.is_null() {
                    let mut w_lanes = [0u32; 4];
                    vst1q_u32(w_lanes.as_mut_ptr(), washout);
                    for (b, &lane) in w_lanes.iter().enumerate() {
                        if lane != 0 {
                            *wash_ptr.add(r1 + x + b) = 1;
                        }
                    }
                }
                x += 4;
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: `simd128` statically enabled; `x + 4 < w_usize` ensures all loads/stores are in-bounds.
        unsafe {
            use core::arch::wasm32::*;
            let scale = f32x4_splat(grad_scale);
            let two = f32x4_splat(2.0f32);
            let sat_thresh = f32x4_splat(sat_t);
            let curv_thresh = f32x4_splat(curv_t);

            while x + 4 < w_usize {
                let p0_m = v128_load(frame_ptr.add(r0 + x - 1) as *const v128);
                let p0_c = v128_load(frame_ptr.add(r0 + x) as *const v128);
                let p0_p = v128_load(frame_ptr.add(r0 + x + 1) as *const v128);

                let p1_m = v128_load(frame_ptr.add(r1 + x - 1) as *const v128);
                let p1_c = v128_load(frame_ptr.add(r1 + x) as *const v128);
                let p1_p = v128_load(frame_ptr.add(r1 + x + 1) as *const v128);

                let p2_m = v128_load(frame_ptr.add(r2 + x - 1) as *const v128);
                let p2_c = v128_load(frame_ptr.add(r2 + x) as *const v128);
                let p2_p = v128_load(frame_ptr.add(r2 + x + 1) as *const v128);

                let right = f32x4_add(f32x4_add(p0_p, f32x4_mul(two, p1_p)), p2_p);
                let left = f32x4_add(f32x4_add(p0_m, f32x4_mul(two, p1_m)), p2_m);
                let gx = f32x4_mul(scale, f32x4_sub(right, left));

                let bottom = f32x4_add(f32x4_add(p2_m, f32x4_mul(two, p2_c)), p2_p);
                let top = f32x4_add(f32x4_add(p0_m, f32x4_mul(two, p0_c)), p0_p);
                let gy = f32x4_mul(scale, f32x4_sub(bottom, top));

                let gx2_gy2 = f32x4_add(f32x4_mul(gx, gx), f32x4_mul(gy, gy));
                let sal_raw = f32x4_sqrt(gx2_gy2);

                let is_high = f32x4_gt(p1_c, sat_thresh);
                let curv_x = f32x4_sub(f32x4_add(p1_m, p1_p), f32x4_mul(two, p1_c));
                let is_flat = f32x4_lt(f32x4_abs(curv_x), curv_thresh);
                let washout = v128_and(is_high, is_flat);
                let sal = v128_andnot(sal_raw, washout);

                if !sal_ptr.is_null() {
                    v128_store(sal_ptr.add(r1 + x) as *mut v128, sal);
                }
                if !wash_ptr.is_null() {
                    let mask_bits = i32x4_bitmask(washout);
                    for b in 0..4 {
                        if (mask_bits & (1 << b)) != 0 {
                            *wash_ptr.add(r1 + x + b) = 1;
                        }
                    }
                }
                x += 4;
            }
        }

        let _ = (frame_ptr, sal_ptr, wash_ptr);
        while x < w_usize - 1 {
            beltrami_curl_scalar_pixel_safe(
                frame,
                r0,
                r1,
                r2,
                x,
                grad_scale,
                sat_t,
                curv_t,
                &mut salience_out,
                &mut washout_mask_out,
            );
            x += 1;
        }
    }
}

// ============================================================================
// Temporal Active Pixel SIMD Scanner Leaf
// ============================================================================

/// Scans `frame_curr` vs `frame_prev` in SIMD lanes and invokes `on_active(idx)` for every
/// pixel `idx` where `|frame_curr[idx] - frame_prev[idx]| > thresh`.
#[inline]
pub(crate) fn scan_temporal_active_pixels<F>(
    frame_curr: &[f32],
    frame_prev: &[f32],
    thresh: f32,
    mut on_active: F,
) where
    F: FnMut(usize),
{
    let total_pixels = frame_curr.len().min(frame_prev.len());
    let curr_ptr = frame_curr.as_ptr();
    let prev_ptr = frame_prev.as_ptr();
    let mut i = 0usize;

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    // SAFETY: `avx2` is statically enabled; `i + 8 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let v_thresh = _mm256_set1_ps(thresh);
        let sign_mask = _mm256_set1_ps(-0.0f32);
        while i + 8 <= total_pixels {
            let cur = _mm256_loadu_ps(curr_ptr.add(i));
            let prv = _mm256_loadu_ps(prev_ptr.add(i));
            let d = _mm256_sub_ps(cur, prv);
            let abs_d = _mm256_andnot_ps(sign_mask, d);
            let active = _mm256_cmp_ps(abs_d, v_thresh, _CMP_GT_OQ);
            let mask = _mm256_movemask_ps(active);
            if mask != 0 {
                for bit in 0..8 {
                    if (mask & (1 << bit)) != 0 {
                        on_active(i + bit);
                    }
                }
            }
            i += 8;
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    // SAFETY: `sse2` is statically enabled; `i + 4 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::x86_64::*;
        let v_thresh = _mm_set1_ps(thresh);
        let sign_mask = _mm_set1_ps(-0.0f32);
        while i + 4 <= total_pixels {
            let cur = _mm_loadu_ps(curr_ptr.add(i));
            let prv = _mm_loadu_ps(prev_ptr.add(i));
            let d = _mm_sub_ps(cur, prv);
            let abs_d = _mm_andnot_ps(sign_mask, d);
            let active = _mm_cmpgt_ps(abs_d, v_thresh);
            let mask = _mm_movemask_ps(active);
            if mask != 0 {
                for bit in 0..4 {
                    if (mask & (1 << bit)) != 0 {
                        on_active(i + bit);
                    }
                }
            }
            i += 4;
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `i + 4 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::aarch64::*;
        let v_thresh = vdupq_n_f32(thresh);
        while i + 4 <= total_pixels {
            let cur = vld1q_f32(curr_ptr.add(i));
            let prv = vld1q_f32(prev_ptr.add(i));
            let abs_d = vabsq_f32(vsubq_f32(cur, prv));
            let active = vcgtq_f32(abs_d, v_thresh);
            if vmaxvq_u32(active) != 0 {
                let mut lanes = [0u32; 4];
                vst1q_u32(lanes.as_mut_ptr(), active);
                for (bit, &lane) in lanes.iter().enumerate() {
                    if lane != 0 {
                        on_active(i + bit);
                    }
                }
            }
            i += 4;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `i + 4 <= total_pixels <= min(curr.len(), prev.len())`.
    unsafe {
        use core::arch::wasm32::*;
        let v_thresh = f32x4_splat(thresh);
        while i + 4 <= total_pixels {
            let cur = v128_load(curr_ptr.add(i) as *const v128);
            let prv = v128_load(prev_ptr.add(i) as *const v128);
            let abs_d = f32x4_abs(f32x4_sub(cur, prv));
            let mask = i32x4_bitmask(f32x4_gt(abs_d, v_thresh));
            if mask != 0 {
                for bit in 0..4 {
                    if (mask & (1 << bit)) != 0 {
                        on_active(i + bit);
                    }
                }
            }
            i += 4;
        }
    }

    let _ = (curr_ptr, prev_ptr);
    while i < total_pixels {
        if abs_f32(frame_curr[i] - frame_prev[i]) > thresh {
            on_active(i);
        }
        i += 1;
    }
}
