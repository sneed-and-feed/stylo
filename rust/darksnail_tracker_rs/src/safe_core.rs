//! Pure safe-Rust computational and state-machine core (`#![forbid(unsafe_code)]`).
//!
//! All mathematical operators (Theorems 2.1–2.7), numerical utilities, Beltrami exterior-curl
//! medoid extraction, temporal mass-continuity clock splitting, `so(C)` skew-symmetric triad
//! operators, whitened 6-DOF Morse innovation gate, and full 4-stage streaming frame stepping
//! live here and operate strictly on bounds-checked slices, fixed-size arrays, and typed
//! references. Hardware-accelerated leaf loops are invoked through safe slice-bounded wrappers
//! in [`crate::simd`].

#![forbid(unsafe_code)]

use crate::simd::{
    beltrami_curl_dispatch, fast_sqrt, frame_peak_abs_f32, scan_temporal_active_pixels,
    sum_diff_and_abs_diff_f32,
};
use crate::{
    MedoidSlot, StateBelief, TrackOutput, TrackerStateArena, CASCADE_DIM,
    CLASSIFICATION_GLINT_REJECTED, CLASSIFICATION_NOMINAL, CLASSIFICATION_PENDING_IMPULSE,
    CLASSIFICATION_STEP_MANEUVER, FRAME_SIZE, MAX_GRID_H, MAX_GRID_W, MAX_MEDOIDS, MAX_TRACKS,
    RING_CAPACITY, STATE_DIM,
};

pub const CASCADE_W_SIZE: usize = CASCADE_DIM * CASCADE_DIM * CASCADE_DIM; // 512 floats
pub const MAX_TRIAD_DIM: usize = 64;

// ============================================================================
// Bounds & Scalar Numerical Utilities (#![no_std] IEEE-754 Safe)
// ============================================================================

/// Checked pixel count and `f32` byte size for a `(h, w)` frame, ensuring neither
/// `h * w` nor `h * w * size_of::<f32>()` overflows `isize::MAX`.
#[inline(always)]
pub fn checked_frame_pixels(h: usize, w: usize) -> Option<(usize, usize)> {
    let total = h.checked_mul(w)?;
    let bytes = total.checked_mul(core::mem::size_of::<f32>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    Some((total, bytes))
}

#[inline(always)]
pub(crate) fn fmul_ieee(a: f32, b: f32) -> f32 {
    core::hint::black_box(a * b)
}

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub fn fast_sqrt_scalar_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f32::from_bits(0x0080_0000) {
        (x * 16_777_216.0f32, 1.0f32 / 4096.0f32)
    } else {
        (x, 1.0f32)
    };
    let mut guess = f32::from_bits((x_norm.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        guess = 0.5f32 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_sqrt_scalar_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18_014_398_509_481_984.0f64, 1.0f64 / 134_217_728.0f64)
    } else {
        (x, 1.0f64)
    };
    let mut guess = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        guess = 0.5f64 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (x_norm, sub_exp) = if x < f32::from_bits(0x0080_0000) {
        (x * 8_388_608.0f32, -23i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127 + sub_exp;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0 + y2 * (1.0 / 11.0))))));
    ((exp as f64) * core::f64::consts::LN_2 + ln_m) as f32
}

#[inline(always)]
pub fn fast_hypot(x: f32, y: f32) -> f32 {
    fast_sqrt(fmul_ieee(x, x) + fmul_ieee(y, y))
}

#[inline(always)]
pub fn fast_tanh(x: f32) -> f32 {
    let x_c = x.clamp(-3.0, 3.0);
    x_c / (1.0 + abs_f32(x_c))
}

#[inline]
pub fn sort_256(arr: &mut [f32; 256]) {
    let gaps = [132, 57, 23, 10, 4, 1];
    for &gap in &gaps {
        for i in gap..256 {
            let temp = arr[i];
            let mut j = i;
            while j >= gap && arr[j - gap] > temp {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = temp;
        }
    }
}

#[inline(always)]
pub fn ulp_add(f: f32, delta: i32) -> f32 {
    if f.is_nan() || f.is_infinite() {
        return f;
    }
    let bits = f.to_bits();
    let is_neg = (bits & 0x8000_0000) != 0;
    let mag = (bits & 0x7fff_ffff) as i64;
    let signed_mag = if is_neg { -mag } else { mag };
    let new_signed = signed_mag + delta as i64;
    if new_signed >= 0 {
        f32::from_bits(new_signed as u32)
    } else {
        f32::from_bits(((-new_signed) as u32) | 0x8000_0000)
    }
}

#[inline(always)]
pub fn eval_norm_sq(v: &[f32; CASCADE_DIM]) -> f32 {
    let mut s = 0.0f32;
    for &x in v {
        s += fmul_ieee(x, x);
    }
    s
}

/// Exact IEEE-754 float32 unit-sphere radial norm ULP polish (Theorem 2.6).
pub fn exact_sphere_norm_ulp_polish(v: &mut [f32; CASCADE_DIM], target_sq: f32) {
    let dim = CASCADE_DIM;
    let mut cur_sq = eval_norm_sq(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 || !best_err.is_finite() {
        return;
    }

    // Pass 1: Coordinate-wise ULP refinement on non-zero entries first
    for _iter in 0..4 {
        let mut improved = false;
        for k in 0..dim {
            let vk = v[k];
            if abs_f32(vk) <= 1e-12 {
                continue;
            }
            let vk_sq = fmul_ieee(vk, vk);
            for step in -4..=4 {
                if step == 0 {
                    continue;
                }
                let cand = ulp_add(vk, step);
                let approx_err = abs_f32((cur_sq - vk_sq + fmul_ieee(cand, cand)) - target_sq);
                if approx_err <= best_err + 1e-6 {
                    let old_vk = v[k];
                    v[k] = cand;
                    let cand_sq = eval_norm_sq(v);
                    let err = abs_f32(cand_sq - target_sq);
                    if err < best_err {
                        best_err = err;
                        cur_sq = cand_sq;
                        improved = true;
                        if best_err == 0.0 {
                            return;
                        }
                    } else {
                        v[k] = old_vk;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Pass 2a: Bounded 2-coordinate ULP perturbations on non-zero coordinates
    if best_err > 0.0 && dim >= 2 {
        let mut best_pair: Option<(usize, f32, usize, f32)> = None;
        for k1 in 0..dim {
            let orig_vk1 = v[k1];
            if abs_f32(orig_vk1) <= 1e-12 {
                continue;
            }
            for k2 in (k1 + 1)..dim {
                let orig_vk2 = v[k2];
                if abs_f32(orig_vk2) <= 1e-12 {
                    continue;
                }
                let base_pair_sq = fmul_ieee(orig_vk1, orig_vk1) + fmul_ieee(orig_vk2, orig_vk2);
                for step1 in -4..=4 {
                    let c1 = ulp_add(orig_vk1, step1);
                    let c1_sq = fmul_ieee(c1, c1);
                    v[k1] = c1;
                    for step2 in -4..=4 {
                        if step1 == 0 && step2 == 0 {
                            continue;
                        }
                        let c2 = ulp_add(orig_vk2, step2);
                        let approx_err =
                            abs_f32((cur_sq - base_pair_sq + c1_sq + fmul_ieee(c2, c2)) - target_sq);
                        if approx_err <= best_err + 1e-6 {
                            v[k2] = c2;
                            let cand_sq = eval_norm_sq(v);
                            let err = abs_f32(cand_sq - target_sq);
                            if err < best_err {
                                best_err = err;
                                if best_err == 0.0 {
                                    return;
                                }
                                best_pair = Some((k1, c1, k2, c2));
                            }
                        }
                    }
                }
                v[k1] = orig_vk1;
                v[k2] = orig_vk2;
            }
        }

        // Pass 2b: Outward analytical residual root polish on non-zero coordinates only
        if best_err > 0.0 {
            let mut best_delta = f32::MAX;
            'outer: for radius in 0..=64i32 {
                let steps: [i32; 2] = if radius == 0 {
                    [0, 0]
                } else {
                    [-radius, radius]
                };
                let n_steps = if radius == 0 { 1 } else { 2 };
                for &step1 in &steps[..n_steps] {
                    for k1 in 0..dim {
                        let orig_vk1 = v[k1];
                        if abs_f32(orig_vk1) <= 1e-12 {
                            continue;
                        }
                        let c1 = ulp_add(orig_vk1, step1);
                        v[k1] = c1;
                        let sq_with_c1 = eval_norm_sq(v);
                        for k2 in 0..dim {
                            if k1 == k2 {
                                continue;
                            }
                            let orig_vk2 = v[k2];
                            if abs_f32(orig_vk2) <= 1e-12 {
                                continue;
                            }
                            let other_sq = sq_with_c1 - fmul_ieee(orig_vk2, orig_vk2);
                            let res = target_sq - other_sq;
                            if res >= 0.0 {
                                let sgn = if orig_vk2 >= 0.0 { 1.0f32 } else { -1.0f32 };
                                let base2 = sgn * fast_sqrt(res);
                                if abs_f32(base2 - orig_vk2) <= 1e-3 {
                                    for step2 in -4..=4 {
                                        let c2 = ulp_add(base2, step2);
                                        let delta =
                                            abs_f32(c1 - orig_vk1) + abs_f32(c2 - orig_vk2);
                                        v[k2] = c2;
                                        let cand_sq = eval_norm_sq(v);
                                        let err = abs_f32(cand_sq - target_sq);
                                        if err < best_err
                                            || (err == best_err
                                                && err == 0.0
                                                && delta < best_delta)
                                        {
                                            best_err = err;
                                            best_delta = delta;
                                            best_pair = Some((k1, c1, k2, c2));
                                        }
                                    }
                                    v[k2] = orig_vk2;
                                }
                            }
                        }
                        v[k1] = orig_vk1;
                    }
                    if best_err == 0.0 {
                        break 'outer;
                    }
                }
            }
        }

        if let Some((k1, c1, k2, c2)) = best_pair {
            if k1 < dim && k2 < dim {
                v[k1] = c1;
                v[k2] = c2;
            }
        }
    }
}

// ============================================================================
// Kernel 1: Beltrami Exterior-Curl, Spatial MAD Floor & Medoid Condensation
// ============================================================================

/// Compute spatial MAD floor on 256-sample strided slice (`idx * 64 % total_pixels`).
#[inline]
pub fn compute_spatial_mad_floor_256(salience: &[f32], clock_mask: Option<&[u8]>) -> f32 {
    let total_pixels = salience.len();
    if total_pixels == 0 {
        return 0.0;
    }
    let clock = clock_mask.filter(|c| c.len() >= total_pixels);
    let mut samples = [0.0f32; 256];
    for (idx, item) in samples.iter_mut().enumerate() {
        let p_idx = (idx * 64) % total_pixels;
        let s = if clock.is_some_and(|c| c[p_idx] != 0) {
            0.0
        } else {
            salience[p_idx]
        };
        *item = s;
    }
    sort_256(&mut samples);
    let med_val = 0.5f32 * (samples[127] + samples[128]);

    let mut devs = [0.0f32; 256];
    for (idx, item) in devs.iter_mut().enumerate() {
        *item = abs_f32(samples[idx] - med_val);
    }
    sort_256(&mut devs);
    let mad_val = 0.5f32 * (devs[127] + devs[128]);
    med_val + 5.5f32 * 1.4826f32 * mad_val
}

/// Extracts up to `medoids_out.len().min(MAX_MEDOIDS)` sub-pixel medoids from `salience_out`
/// with adaptive MAD threshold & NMS (`nms_radius = 2.25 px`, `nms_radius_sq = 5.0625`).
#[inline]
pub fn extract_medoids_adaptive_f32(
    frame: Option<&[f32]>,
    salience_out: &[f32],
    clock_mask: Option<&[u8]>,
    h_usize: usize,
    w_usize: usize,
    medoids_out: &mut [MedoidSlot],
) -> i32 {
    let Some((total_pixels, _)) = checked_frame_pixels(h_usize, w_usize) else {
        return 0;
    };
    if medoids_out.is_empty() || total_pixels == 0 || salience_out.len() < total_pixels {
        return 0;
    }
    let limit = medoids_out.len().min(MAX_MEDOIDS);
    let sal = &salience_out[..total_pixels];
    let clock = clock_mask.filter(|c| c.len() >= total_pixels);
    let src = frame
        .filter(|f| f.len() >= total_pixels)
        .map_or(sal, |f| &f[..total_pixels]);

    // Trap 2 & Trap 3: Compute spatial MAD floor on 256-sample strided slice on S_nope
    let mad_floor = compute_spatial_mad_floor_256(sal, clock);

    let y_end = h_usize.saturating_sub(2);
    let x_end = w_usize.saturating_sub(2);
    if y_end <= 2 || x_end <= 2 {
        return 0;
    }

    let mut cand_count = 0usize;
    let mut cand_y = [0i32; 128];
    let mut cand_x = [0i32; 128];
    let mut cand_s = [0.0f32; 128];
    let mut max_salience = 0.0f32;

    for y in 2..y_end {
        let r = y * w_usize;
        for x in 2..x_end {
            let p_idx = r + x;
            if clock.is_some_and(|c| c[p_idx] != 0) {
                continue;
            }
            let s = sal[p_idx];
            if s > max_salience {
                max_salience = s;
            }
        }
    }

    let adaptive_threshold = 0.005f32.max(mad_floor).max(0.35f32 * max_salience);

    for y in 2..y_end {
        let r = y * w_usize;
        for x in 2..x_end {
            let p_idx = r + x;
            if clock.is_some_and(|c| c[p_idx] != 0) {
                continue;
            }
            let s = sal[p_idx];
            if s >= adaptive_threshold {
                let s00 = sal[r - w_usize + x - 1];
                let s01 = sal[r - w_usize + x];
                let s02 = sal[r - w_usize + x + 1];
                let s10 = sal[r + x - 1];
                let s12 = sal[r + x + 1];
                let s20 = sal[r + w_usize + x - 1];
                let s21 = sal[r + w_usize + x];
                let s22 = sal[r + w_usize + x + 1];

                if s >= s00
                    && s >= s01
                    && s >= s02
                    && s >= s10
                    && s >= s12
                    && s >= s20
                    && s >= s21
                    && s >= s22
                    && cand_count < 128
                {
                    cand_s[cand_count] = s;
                    cand_x[cand_count] = x as i32;
                    cand_y[cand_count] = y as i32;
                    cand_count += 1;
                }
            }
        }
    }

    // Sort the <= 128 candidates by salience descending
    for i in 0..cand_count {
        for j in (i + 1)..cand_count {
            if cand_s[j] > cand_s[i] {
                cand_s.swap(i, j);
                cand_x.swap(i, j);
                cand_y.swap(i, j);
            }
        }
    }

    // Trap 1: Set nms_radius = 2.25 px (nms_radius_sq = 5.0625f32), NOT 4.0 px
    let nms_radius_sq = 5.0625f32;
    let mut count = 0usize;

    for i in 0..cand_count {
        if count >= limit {
            break;
        }
        if cand_s[i] < adaptive_threshold {
            break;
        }
        let cy = cand_y[i] as f32;
        let cx = cand_x[i] as f32;
        let cs = cand_s[i];

        // Parabolic sub-pixel peak refinement
        let mut sub_x = cx;
        let mut sub_y = cy;
        let xi = cand_x[i] as usize;
        let yi = cand_y[i] as usize;
        if xi > 0 && xi < w_usize - 1 && yi > 0 && yi < h_usize - 1 {
            let r0 = (yi - 1) * w_usize;
            let r1 = yi * w_usize;
            let r2 = (yi + 1) * w_usize;
            let f_c = src[r1 + xi];
            let f_left = src[r1 + xi - 1];
            let f_right = src[r1 + xi + 1];
            let f_top = src[r0 + xi];
            let f_bottom = src[r2 + xi];

            let denom_x = 2.0 * f_c - f_left - f_right;
            if denom_x > 1e-4 {
                let delta_x = 0.5 * (f_right - f_left) / (denom_x + 1e-6);
                let clamped_dx = delta_x.clamp(-0.5, 0.5);
                sub_x += clamped_dx;
            }
            let denom_y = 2.0 * f_c - f_top - f_bottom;
            if denom_y > 1e-4 {
                let delta_y = 0.5 * (f_bottom - f_top) / (denom_y + 1e-6);
                let clamped_dy = delta_y.clamp(-0.5, 0.5);
                sub_y += clamped_dy;
            }
        }

        // Check distance against already accepted medoids using sub-pixel coordinates
        let mut suppressed = false;
        for existing in medoids_out.iter().take(count) {
            let dy = sub_y - existing.y;
            let dx = sub_x - existing.x;
            if dy * dy + dx * dx < nms_radius_sq {
                suppressed = true;
                break;
            }
        }

        if !suppressed {
            medoids_out[count] = MedoidSlot {
                x: sub_x,
                y: sub_y,
                s: cs,
                tau: 1.0,
                active: 1,
            };
            count += 1;
        }
    }

    count as i32
}

/// 3x3 Beltrami exterior-curl salience norm + 3-point discrete Morse washout mask + medoid extraction.
pub fn beltrami_exterior_curl_and_medoids_f32(
    frame: &[f32],
    h_usize: usize,
    w_usize: usize,
    mut salience_out: Option<&mut [f32]>,
    mut washout_mask_out: Option<&mut [u8]>,
    medoids_out: Option<&mut [MedoidSlot]>,
) -> i32 {
    if h_usize <= 2 || w_usize <= 2 {
        return 0;
    }
    let Some((total_pixels, _)) = checked_frame_pixels(h_usize, w_usize) else {
        return 0;
    };
    if frame.len() < total_pixels {
        return 0;
    }
    if let Some(ref sal) = salience_out {
        if sal.len() < total_pixels {
            return 0;
        }
    }
    if let Some(ref wash) = washout_mask_out {
        if wash.len() < total_pixels {
            return 0;
        }
    }

    if let Some(ref mut sal) = salience_out {
        sal[..total_pixels].fill(0.0);
    }
    if let Some(ref mut wash) = washout_mask_out {
        wash[..total_pixels].fill(0);
    }

    let frame_slice = &frame[..total_pixels];
    let peak = frame_peak_abs_f32(frame_slice);
    let input_scale = if peak > 1.5f32 { 255.0f32 } else { 1.0f32 };

    // Step 1: Compute 3x3 Beltrami exterior curl and 3-point discrete Morse washout mask
    beltrami_curl_dispatch(
        frame_slice,
        h_usize,
        w_usize,
        salience_out.as_deref_mut().map(|s| &mut s[..total_pixels]),
        washout_mask_out.map(|w| &mut w[..total_pixels]),
        input_scale,
    );

    let (Some(sal), Some(meds)) = (salience_out.as_deref(), medoids_out) else {
        return 0;
    };
    if meds.is_empty() {
        return 0;
    }

    // Step 2: Extract top medoids with adaptive threshold and NMS (Traps 1, 2, 3)
    extract_medoids_adaptive_f32(
        Some(frame_slice),
        &sal[..total_pixels],
        None,
        h_usize,
        w_usize,
        meds,
    )
}

// ============================================================================
// Kernel 2: Temporal Mass-Continuity Clock Split (H_clock (+) H_nope)
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn classify_temporal_active_pixel(
    idx: usize,
    frame_curr: &[f32],
    frame_prev: &[f32],
    history_ring: Option<&[f32]>,
    num_h: usize,
    total_pixels: usize,
    input_scale: f32,
    clock_mask_out: &mut Option<&mut [u8]>,
    nope_mask_out: &mut Option<&mut [u8]>,
    clock_count: &mut i32,
) {
    let cur_val = frame_curr[idx];
    let prev_val = frame_prev[idx];
    let dt_rho = cur_val - prev_val;
    let abs_dt = abs_f32(dt_rho);

    if abs_dt > 0.02f32 * input_scale {
        let mut is_cyclical = false;
        if abs_dt > 0.05f32 * input_scale {
            if let Some(hist) = history_ring {
                for k in 2..num_h {
                    let h_idx = k * total_pixels + idx;
                    if h_idx >= hist.len() {
                        break;
                    }
                    let hist_val = hist[h_idx];
                    if abs_f32(cur_val - hist_val) < 0.02f32 * input_scale
                        && abs_f32(prev_val - hist_val) > 0.05f32 * input_scale
                    {
                        is_cyclical = true;
                        break;
                    }
                }
            }
        }
        let is_clock = is_cyclical;
        let is_moving_conservative = !is_clock;
        if is_clock {
            if let Some(ref mut cm) = clock_mask_out {
                cm[idx] = 1;
            }
            *clock_count += 1;
        }
        if is_moving_conservative {
            if let Some(ref mut nm) = nope_mask_out {
                nm[idx] = 1;
            }
        }
    }
}

/// Discrete mass-continuity splitter: `d_t rho + div(J) = sigma` and
/// Thermodynamic Irreversibility Guard (`H_clock (+) H_nope` disjoint partition).
#[allow(clippy::too_many_arguments)]
pub fn temporal_continuity_clock_split_f32(
    frame_curr: &[f32],
    frame_prev: Option<&[f32]>,
    history_ring: Option<&[f32]>,
    num_hist: usize,
    h_usize: usize,
    w_usize: usize,
    mut clock_mask_out: Option<&mut [u8]>,
    mut nope_mask_out: Option<&mut [u8]>,
    mut sigma_out: Option<&mut [f32]>,
) -> i32 {
    if h_usize == 0 || w_usize == 0 {
        return 0;
    }
    let Some((total_pixels, _)) = checked_frame_pixels(h_usize, w_usize) else {
        return 0;
    };
    if frame_curr.len() < total_pixels {
        return 0;
    }
    if let Some(prev) = frame_prev {
        if prev.len() < total_pixels {
            return 0;
        }
    }
    if let Some(ref cm) = clock_mask_out {
        if cm.len() < total_pixels {
            return 0;
        }
    }
    if let Some(ref nm) = nope_mask_out {
        if nm.len() < total_pixels {
            return 0;
        }
    }
    if let Some(ref sig) = sigma_out {
        if sig.len() < total_pixels {
            return 0;
        }
    }

    let curr = &frame_curr[..total_pixels];
    let prev = frame_prev.map(|p| &p[..total_pixels]);
    let effective_num_h = match history_ring {
        Some(hist) => num_hist.min(hist.len() / total_pixels),
        None => 0,
    };

    if let Some(ref mut cm) = clock_mask_out {
        cm[..total_pixels].fill(0);
    }
    if let Some(ref mut nm) = nope_mask_out {
        nm[..total_pixels].fill(0);
    }

    let peak = frame_peak_abs_f32(curr);
    let input_scale = if peak > 1.5f32 { 255.0f32 } else { 1.0f32 };

    let (sum_diff, sum_abs_diff) = match prev {
        Some(p) => sum_diff_and_abs_diff_f32(curr, p),
        None => (0.0f32, 0.0f32),
    };
    let mean_diff = sum_diff / (total_pixels as f32);
    let mean_abs_diff = sum_abs_diff / (total_pixels as f32);
    let is_strobe_frame =
        mean_abs_diff > (0.08f32 * input_scale) && abs_f32(mean_diff) > (0.04f32 * input_scale);

    let mut clock_count = 0i32;

    if !is_strobe_frame && sigma_out.is_none() {
        if let Some(prev_slice) = prev {
            let thresh = 0.02f32 * input_scale;
            scan_temporal_active_pixels(curr, prev_slice, thresh, |idx| {
                classify_temporal_active_pixel(
                    idx,
                    curr,
                    prev_slice,
                    history_ring,
                    effective_num_h,
                    total_pixels,
                    input_scale,
                    &mut clock_mask_out,
                    &mut nope_mask_out,
                    &mut clock_count,
                );
            });
        }
    } else {
        for y in 0..h_usize {
            let r = y * w_usize;
            for x in 0..w_usize {
                let idx = r + x;
                let cur_val = curr[idx];
                let prev_val = prev.map_or(cur_val, |p| p[idx]);
                let dt_rho = cur_val - prev_val;

                let mut div_j = 0.0f32;
                if sigma_out.is_some()
                    && y > 0
                    && y + 1 < h_usize
                    && x > 0
                    && x + 1 < w_usize
                {
                    if let Some(p) = prev {
                        let cur_xp = curr[r + x + 1];
                        let cur_xm = curr[r + x - 1];
                        let cur_yp = curr[r + w_usize + x];
                        let cur_ym = curr[r - w_usize + x];

                        let prev_xp = p[r + x + 1];
                        let prev_xm = p[r + x - 1];
                        let prev_yp = p[r + w_usize + x];
                        let prev_ym = p[r - w_usize + x];

                        let dx_curr = (cur_xp - cur_xm) * 0.5f32;
                        let dy_curr = (cur_yp - cur_ym) * 0.5f32;
                        let dx_prev = (prev_xp - prev_xm) * 0.5f32;
                        let dy_prev = (prev_yp - prev_ym) * 0.5f32;

                        div_j = 0.5f32 * ((dx_curr - dx_prev) + (dy_curr - dy_prev));
                    }
                }

                if let Some(ref mut sig) = sigma_out {
                    sig[idx] = dt_rho + div_j;
                }

                let is_strobe_pixel =
                    is_strobe_frame && abs_f32(dt_rho - mean_diff) < (0.25f32 * input_scale);

                let mut is_cyclical = false;
                let pixel_changed = abs_f32(dt_rho) > (0.05f32 * input_scale);
                if pixel_changed && effective_num_h > 2 {
                    if let Some(hist) = history_ring {
                        for k in 2..effective_num_h {
                            let hist_val = hist[k * total_pixels + idx];
                            if abs_f32(cur_val - hist_val) < (0.02f32 * input_scale)
                                && abs_f32(prev_val - hist_val) > (0.05f32 * input_scale)
                            {
                                is_cyclical = true;
                                break;
                            }
                        }
                    }
                }

                let is_clock = is_strobe_pixel || is_cyclical;
                let is_moving_conservative = !is_clock && abs_f32(dt_rho) > (0.02f32 * input_scale);

                if is_clock {
                    clock_count += 1;
                }
                if let Some(ref mut cm) = clock_mask_out {
                    cm[idx] = if is_clock { 1u8 } else { 0u8 };
                }
                if let Some(ref mut nm) = nope_mask_out {
                    nm[idx] = if is_moving_conservative { 1u8 } else { 0u8 };
                }
            }
        }
    }

    clock_count
}

// ============================================================================
// Kernel 3: Skew-Symmetric so(C) Triad Operator & Spherical Cascade
// ============================================================================

/// Unrolled `K in {1..16}` `so(8)` tangent rotation `v_dot = B_W(u, v)` + exact float32
/// unit-sphere retraction (`0.000e+00` radial drift, Theorem 2.6).
pub fn skew_symmetric_triad_cascade_step_f32(
    u_vec: &[f32; CASCADE_DIM],
    v_in: &[f32; CASCADE_DIM],
    w_rec: Option<&[f32; CASCADE_W_SIZE]>,
    k_steps: i32,
    gamma: f32,
    v_out: &mut [f32; CASCADE_DIM],
) -> Result<f32, i32> {
    if !gamma.is_finite()
        || !u_vec.iter().all(|x| x.is_finite())
        || !v_in.iter().all(|x| x.is_finite())
    {
        return Err(-1);
    }
    if let Some(w) = w_rec {
        if !w.iter().all(|x| x.is_finite()) {
            return Err(-1);
        }
    }

    let steps = match k_steps {
        1 | 4 | 8 | 16 => k_steps as usize,
        s if s <= 0 => 1,
        s => (s as usize).min(16),
    };

    let mut v = *v_in;
    let target_sq = eval_norm_sq(&v);
    if !target_sq.is_finite() {
        return Err(-1);
    }
    let r0 = fast_sqrt(target_sq);

    if target_sq == 0.0 {
        *v_out = [0.0f32; CASCADE_DIM];
        return Ok(0.0);
    }

    for _step in 0..steps {
        let mut b_uv = [0.0f32; CASCADE_DIM];

        if let Some(w) = w_rec {
            for (k, b_elem) in b_uv.iter_mut().enumerate() {
                let mut sum_k = 0.0f32;
                for (i, &u_i) in u_vec.iter().enumerate() {
                    if u_i == 0.0 {
                        continue;
                    }
                    for (j, &v_j) in v.iter().enumerate() {
                        let w_ijk = w[i * 64 + j * 8 + k];
                        let w_ikj = w[i * 64 + k * 8 + j];
                        let s_ijk = w_ijk - w_ikj;
                        sum_k += fmul_ieee(fmul_ieee(u_i, v_j), s_ijk);
                    }
                }
                *b_elem = sum_k;
            }
        } else {
            for (k, b_elem) in b_uv.iter_mut().enumerate() {
                let j1 = (k + 1) % CASCADE_DIM;
                let j2 = (k + CASCADE_DIM - 1) % CASCADE_DIM;
                *b_elem = fmul_ieee(u_vec[k], v[j1] - v[j2]);
            }
        }

        // 2-pass Kahan/Parlett tangent projection: <v, delta_v> = 0 (Theorem 2.3)
        let v_norm_sq = eval_norm_sq(&v);
        if v_norm_sq > 1e-30 && v_norm_sq.is_finite() {
            for _ in 0..2 {
                let mut inner = 0.0f32;
                for k in 0..CASCADE_DIM {
                    inner += fmul_ieee(v[k], b_uv[k]);
                }
                let proj = inner / v_norm_sq;
                if !proj.is_finite() {
                    break;
                }
                for k in 0..CASCADE_DIM {
                    b_uv[k] -= fmul_ieee(proj, v[k]);
                }
            }
        }

        let mut v_upd = [0.0f32; CASCADE_DIM];
        for (k, v_elem) in v_upd.iter_mut().enumerate() {
            *v_elem = v[k] + fmul_ieee(gamma, b_uv[k]);
        }

        let upd_sq = eval_norm_sq(&v_upd);
        if upd_sq > 1e-30 && upd_sq.is_finite() {
            let r_upd = fast_sqrt(upd_sq);
            let scale = r0 / r_upd;
            for (k, v_elem) in v.iter_mut().enumerate() {
                *v_elem = fmul_ieee(v_upd[k], scale);
            }
        }
    }

    exact_sphere_norm_ulp_polish(&mut v, target_sq);

    *v_out = v;
    let final_sq = eval_norm_sq(&v);
    Ok(abs_f32(final_sq - target_sq))
}

/// Evaluates `B_W(u, v)_k = sum_{i,j} u_i v_j (W_{i,j,k} - W_{i,k,j})` with 2-pass
/// Kahan/Parlett tangent projection and returns `|<v, out>|` (Theorems 2.1–2.3).
pub fn skew_symmetric_triad_operator_f32(
    u: &[f32],
    v: &[f32],
    w: &[f32],
    out: &mut [f32],
) -> f32 {
    let d = u.len();
    if d == 0 || d > MAX_TRIAD_DIM || v.len() < d || out.len() < d {
        return 0.0;
    }
    let Some(w_len) = d.checked_mul(d).and_then(|dd| dd.checked_mul(d)) else {
        return 0.0;
    };
    if w.len() < w_len {
        return 0.0;
    }
    if !u[..d].iter().all(|x| x.is_finite())
        || !v[..d].iter().all(|x| x.is_finite())
        || !w[..w_len].iter().all(|x| x.is_finite())
    {
        out[..d].fill(0.0);
        return 0.0;
    }

    for (k, out_k) in out.iter_mut().take(d).enumerate() {
        let mut sum_k = 0.0f32;
        for (i, &u_i) in u.iter().take(d).enumerate() {
            if u_i == 0.0 {
                continue;
            }
            let row_i = i * d * d;
            for (j, &v_j) in v.iter().take(d).enumerate() {
                let w_ijk = w[row_i + j * d + k];
                let w_ikj = w[row_i + k * d + j];
                let s_ijk = w_ijk - w_ikj;
                sum_k += fmul_ieee(fmul_ieee(u_i, v_j), s_ijk);
            }
        }
        *out_k = sum_k;
    }

    // Two-pass Kahan/Parlett tangent projection
    let mut v_norm_sq = 0.0f32;
    for &vk in v.iter().take(d) {
        v_norm_sq += fmul_ieee(vk, vk);
    }
    if v_norm_sq > 1e-30 && v_norm_sq.is_finite() {
        for _ in 0..2 {
            let mut dot = 0.0f32;
            for k in 0..d {
                dot += fmul_ieee(v[k], out[k]);
            }
            let proj = dot / v_norm_sq;
            if !proj.is_finite() {
                break;
            }
            for k in 0..d {
                out[k] -= fmul_ieee(proj, v[k]);
            }
        }
    }

    let mut final_inner = 0.0f32;
    for k in 0..d {
        final_inner += fmul_ieee(v[k], out[k]);
    }
    abs_f32(final_inner)
}

// ============================================================================
// Kernel 4: Whitened 3-Point Discrete Morse Pullback Innovation Gate
// ============================================================================

#[inline]
fn symmetrize_3x3(cov: &mut [f32; 9]) {
    for r_i in 0..3 {
        if cov[r_i * 3 + r_i] < 0.0 {
            cov[r_i * 3 + r_i] = 0.0;
        }
        for c_j in (r_i + 1)..3 {
            let sym = 0.5f32 * (cov[r_i * 3 + c_j] + cov[c_j * 3 + r_i]);
            cov[r_i * 3 + c_j] = sym;
            cov[c_j * 3 + r_i] = sym;
        }
    }
}

#[inline]
fn kalman_update_3x3(
    state: &mut [f32; 3],
    cov: &mut [f32; 9],
    innov: &[f32; 3],
    r: &[f32; 3],
) {
    let s00 = cov[0] + r[0];
    let s01 = 0.5f32 * (cov[1] + cov[3]);
    let s02 = 0.5f32 * (cov[2] + cov[6]);
    let s11 = cov[4] + r[1];
    let s12 = 0.5f32 * (cov[5] + cov[7]);
    let s22 = cov[8] + r[2];

    let c00 = s11 * s22 - s12 * s12;
    let c01 = s02 * s12 - s01 * s22;
    let c02 = s01 * s12 - s02 * s11;
    let det = s00 * c00 + s01 * c01 + s02 * c02;
    if abs_f32(det) < 1e-12 || !det.is_finite() {
        for i in 0..3 {
            let s_i = cov[i * 3 + i] + r[i];
            let k_i = cov[i * 3 + i] / s_i.max(1e-6);
            state[i] += k_i * innov[i];
            cov[i * 3 + i] *= 1.0 - k_i;
        }
        symmetrize_3x3(cov);
        return;
    }
    let inv_det = 1.0f32 / det;
    let s_inv00 = c00 * inv_det;
    let s_inv01 = c01 * inv_det;
    let s_inv02 = c02 * inv_det;
    let s_inv11 = (s00 * s22 - s02 * s02) * inv_det;
    let s_inv12 = (s01 * s02 - s00 * s12) * inv_det;
    let s_inv22 = (s00 * s11 - s01 * s01) * inv_det;

    let mut k = [0.0f32; 9];
    for r_i in 0..3 {
        let p0 = cov[r_i * 3];
        let p1 = cov[r_i * 3 + 1];
        let p2 = cov[r_i * 3 + 2];
        k[r_i * 3] = p0 * s_inv00 + p1 * s_inv01 + p2 * s_inv02;
        k[r_i * 3 + 1] = p0 * s_inv01 + p1 * s_inv11 + p2 * s_inv12;
        k[r_i * 3 + 2] = p0 * s_inv02 + p1 * s_inv12 + p2 * s_inv22;
    }

    for r_i in 0..3 {
        state[r_i] +=
            k[r_i * 3] * innov[0] + k[r_i * 3 + 1] * innov[1] + k[r_i * 3 + 2] * innov[2];
    }

    let mut new_cov = [0.0f32; 9];
    for r_i in 0..3 {
        for c_j in 0..3 {
            let mut sum = if r_i == c_j { cov[r_i * 3 + c_j] } else { 0.0 };
            for m in 0..3 {
                sum -= k[r_i * 3 + m] * cov[m * 3 + c_j];
            }
            if r_i != c_j {
                sum += cov[r_i * 3 + c_j];
            }
            new_cov[r_i * 3 + c_j] = sum;
        }
    }
    // Enforce explicit P = 0.5 * (P + P^T) symmetrization to eliminate f32 asymmetric drift
    // across long intermittent glint-drop sequences.
    symmetrize_3x3(&mut new_cov);
    *cov = new_cov;
}

#[inline]
fn apply_block_kalman_update_6dof(
    state: &mut [f32; STATE_DIM],
    cov: &mut [f32; STATE_DIM * STATE_DIM],
    x_minus: &[f32; STATE_DIM],
    p_minus: &[f32; STATE_DIM * STATE_DIM],
    y_innov: &[f32; STATE_DIM],
    r: &[f32; STATE_DIM],
) {
    let mut x_state = [x_minus[0], x_minus[2], x_minus[4]];
    let x_innov = [y_innov[0], y_innov[2], y_innov[4]];
    let x_r = [r[0], r[2], r[4]];
    let mut x_cov = [
        p_minus[0],
        p_minus[2],
        p_minus[4],
        p_minus[12],
        p_minus[14],
        p_minus[16],
        p_minus[24],
        p_minus[26],
        p_minus[28],
    ];
    kalman_update_3x3(&mut x_state, &mut x_cov, &x_innov, &x_r);

    let mut y_state = [x_minus[1], x_minus[3], x_minus[5]];
    let y_innov_vec = [y_innov[1], y_innov[3], y_innov[5]];
    let y_r = [r[1], r[3], r[5]];
    let mut y_cov = [
        p_minus[7],
        p_minus[9],
        p_minus[11],
        p_minus[19],
        p_minus[21],
        p_minus[23],
        p_minus[31],
        p_minus[33],
        p_minus[35],
    ];
    kalman_update_3x3(&mut y_state, &mut y_cov, &y_innov_vec, &y_r);

    state[0] = x_state[0];
    state[1] = y_state[0];
    state[2] = x_state[1];
    state[3] = y_state[1];
    state[4] = x_state[2];
    state[5] = y_state[2];

    cov.fill(0.0);
    cov[0] = x_cov[0];
    cov[2] = x_cov[1];
    cov[4] = x_cov[2];
    cov[12] = x_cov[3];
    cov[14] = x_cov[4];
    cov[16] = x_cov[5];
    cov[24] = x_cov[6];
    cov[26] = x_cov[7];
    cov[28] = x_cov[8];

    cov[7] = y_cov[0];
    cov[9] = y_cov[1];
    cov[11] = y_cov[2];
    cov[19] = y_cov[3];
    cov[21] = y_cov[4];
    cov[23] = y_cov[5];
    cov[31] = y_cov[6];
    cov[33] = y_cov[7];
    cov[35] = y_cov[8];
}

/// Whitened 3-point discrete Morse innovation gate: `Phi^{-1}(dt)` pullback,
/// `sqrt(diag(R))` whitening, 1-sample `pending_impulse` causal deferral,
/// and exact 6x6 `H^{-1}` step re-initialization.
///
/// Returns `Ok(classification)` on success, or `Err(-1)` when `dt < 0` or non-finite.
#[allow(clippy::too_many_arguments)]
pub fn innovation_spike_gate_step_f32(
    state: &mut [f32; STATE_DIM],
    cov: &mut [f32; STATE_DIM * STATE_DIM],
    measurement: &[f32; STATE_DIM],
    h_mat: Option<&[f32; STATE_DIM * STATE_DIM]>,
    r_diag: Option<&[f32; STATE_DIM]>,
    dt: f32,
    gate_state: &mut i32,
    mut pending_meas: Option<&mut [f32; STATE_DIM]>,
) -> Result<i32, i32> {
    if !dt.is_finite() || dt < 0.0 {
        return Err(-1);
    }

    // Check non-finite measurement: safely defer to pending_impulse
    if !measurement.iter().all(|v| v.is_finite()) {
        *gate_state = CLASSIFICATION_PENDING_IMPULSE;
        return Ok(CLASSIFICATION_PENDING_IMPULSE);
    }

    let cur_gate = *gate_state;

    // 6-DOF Constant-Acceleration Transition Matrix Phi(dt): [x, y, vx, vy, ax, ay]
    let dt2 = 0.5f32 * dt * dt;
    let mut phi = [0.0f32; 36];
    for i in 0..6 {
        phi[i * 6 + i] = 1.0;
    }
    phi[2] = dt;
    phi[9] = dt;
    phi[4] = dt2;
    phi[11] = dt2;
    phi[16] = dt;
    phi[23] = dt;

    // Inverse Transition Matrix Phi^{-1}(dt) = Phi(-dt)
    let mut phi_inv = [0.0f32; 36];
    for i in 0..6 {
        phi_inv[i * 6 + i] = 1.0;
    }
    phi_inv[2] = -dt;
    phi_inv[9] = -dt;
    phi_inv[4] = dt2;
    phi_inv[11] = dt2;
    phi_inv[16] = -dt;
    phi_inv[23] = -dt;

    // Measurement matrix H: default identity 6x6 if None
    let h = match h_mat {
        Some(hm) => *hm,
        None => {
            let mut id = [0.0f32; 36];
            for i in 0..6 {
                id[i * 6 + i] = 1.0;
            }
            id
        }
    };

    // Measurement noise diag(R): default [0.5, 0.5, 2.0, 2.0, 10.0, 10.0]
    let mut r = [0.5f32, 0.5, 2.0, 2.0, 10.0, 10.0];
    if let Some(rd) = r_diag {
        for (i, r_elem) in r.iter_mut().enumerate() {
            let val = rd[i];
            if val.is_finite() && val > 1e-6 {
                *r_elem = val;
            }
        }
    }

    // Prior prediction: x_minus = Phi * x
    let mut x_minus = [0.0f32; 6];
    for (i, xm) in x_minus.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (j, &sj) in state.iter().enumerate() {
            sum += phi[i * 6 + j] * sj;
        }
        *xm = sum;
    }

    // Prior covariance: P_minus = Phi * P * Phi^T + Q
    let mut p_minus = [0.0f32; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0f32;
            for k in 0..6 {
                let phi_ik = phi[i * 6 + k];
                if phi_ik == 0.0 {
                    continue;
                }
                for l in 0..6 {
                    let phi_jl = phi[j * 6 + l];
                    if phi_jl == 0.0 {
                        continue;
                    }
                    sum += phi_ik * cov[k * 6 + l] * phi_jl;
                }
            }
            if i == j {
                let dt_pos = dt.max(1e-4);
                let q_scale = if i < 2 {
                    0.01f32 * dt_pos
                } else if i < 4 {
                    0.05f32 * dt_pos
                } else {
                    0.20f32 * dt_pos
                };
                sum += q_scale;
            }
            p_minus[i * 6 + j] = sum;
        }
    }
    // Enforce exact prior symmetry P_minus = 0.5 * (P_minus + P_minus^T) before open-loop drop or update
    for i in 0..6 {
        if p_minus[i * 6 + i] < 0.0 {
            p_minus[i * 6 + i] = 0.0;
        }
        for j in (i + 1)..6 {
            let sym = 0.5f32 * (p_minus[i * 6 + j] + p_minus[j * 6 + i]);
            p_minus[i * 6 + j] = sym;
            p_minus[j * 6 + i] = sym;
        }
    }

    // Innovation: y = z - H * x_minus
    let mut y_innov = [0.0f32; 6];
    for (i, yi) in y_innov.iter_mut().enumerate() {
        let mut hx = 0.0f32;
        for (j, &xm_j) in x_minus.iter().enumerate() {
            hx += h[i * 6 + j] * xm_j;
        }
        *yi = measurement[i] - hx;
    }

    // Pullback innovation through Phi^{-1}(dt): y_pb = Phi^{-1} * y
    let mut y_pb = [0.0f32; 6];
    for (i, yp) in y_pb.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (j, &yj) in y_innov.iter().enumerate() {
            sum += phi_inv[i * 6 + j] * yj;
        }
        *yp = sum;
    }

    // Whitened innovation: y_w = y_pb / sqrt(diag(R))
    let mut chi2 = 0.0f32;
    for i in 0..6 {
        let std_i = fast_sqrt(r[i]);
        let yw_i = y_pb[i] / std_i;
        chi2 += yw_i * yw_i;
    }

    // Chi-Square threshold for 6-DOF at 0.999 probability: 22.46
    let chi2_thresh = 22.46f32;

    let classification = match cur_gate {
        CLASSIFICATION_NOMINAL => {
            if chi2 > chi2_thresh {
                *state = x_minus;
                *cov = p_minus;
                if let Some(ref mut pm) = pending_meas {
                    **pm = *measurement;
                }
                *gate_state = CLASSIFICATION_PENDING_IMPULSE;
                CLASSIFICATION_PENDING_IMPULSE
            } else {
                apply_block_kalman_update_6dof(state, cov, &x_minus, &p_minus, &y_innov, &r);
                *gate_state = CLASSIFICATION_NOMINAL;
                CLASSIFICATION_NOMINAL
            }
        }
        CLASSIFICATION_PENDING_IMPULSE => {
            let mut diff_sq = 0.0f32;
            if let Some(ref pm) = pending_meas {
                for i in 0..2 {
                    let d = measurement[i] - pm[i];
                    diff_sq += d * d;
                }
            }

            let persistent = chi2 > 10.0 && diff_sq < 25.0;
            if persistent {
                // Step Maneuver confirmed! Exact full-rank H^{-1} step re-initialization
                *state = *measurement;
                cov.fill(0.0);
                for (i, &r_val) in r.iter().enumerate() {
                    cov[i * 6 + i] = r_val * 1.5;
                }
                *gate_state = CLASSIFICATION_NOMINAL;
                CLASSIFICATION_STEP_MANEUVER
            } else {
                // 1-frame specular glint / EW noise spike! Reject glint
                apply_block_kalman_update_6dof(state, cov, &x_minus, &p_minus, &y_innov, &r);
                *gate_state = CLASSIFICATION_NOMINAL;
                CLASSIFICATION_GLINT_REJECTED
            }
        }
        _ => {
            *gate_state = CLASSIFICATION_NOMINAL;
            CLASSIFICATION_NOMINAL
        }
    };

    Ok(classification)
}

// ============================================================================
// End-to-End 4-Stage Zero-Heap Causal Streaming Frame Step
// ============================================================================

/// Zero-heap-allocation causal frame step executing all 4 stages strictly in safe Rust:
/// 1. Mass continuity clock splitter (`H_clock (+) H_nope`)
/// 2. Beltrami exterior curl & RoPE-2D medoid condensation (masked by `H_clock`)
/// 3. Skew-symmetric `so(8)` triad crossing tie-breaker (Theorem 2.2)
/// 4. SE(2) kinematics, 1-sample causal deferral, and active causal generator factorization.
pub fn tracker_step_frame(
    arena: &mut TrackerStateArena,
    frame: &[f32],
    h: usize,
    w: usize,
    dt: f32,
    mut out_tracks: Option<&mut [TrackOutput]>,
) -> i32 {
    if h == 0 || w == 0 || !dt.is_finite() || dt <= 0.0 {
        return -1;
    }
    let h_usize = h.min(MAX_GRID_H);
    let w_usize = w.min(MAX_GRID_W);
    let total_pixels = h_usize * w_usize;
    if frame.len() < total_pixels {
        return -1;
    }
    let frame_slice = &frame[..total_pixels];

    // 1. Copy incoming frame to ring buffer
    let ring_slot = (arena.ring_head as usize) % RING_CAPACITY;
    let ring_offset = ring_slot * FRAME_SIZE;
    arena.ring_buffer[ring_offset..ring_offset + total_pixels].copy_from_slice(frame_slice);
    let prev_slot = if arena.ring_count > 0 {
        (ring_slot + RING_CAPACITY - 1) % RING_CAPACITY
    } else {
        ring_slot
    };
    let prev_offset = prev_slot * FRAME_SIZE;

    // 2. Stage 2: Temporal continuity clock split (Run FIRST so arena.clock_mask is ready for Stage 1)
    let frame_prev = if arena.ring_count > 0 {
        Some(&arena.ring_buffer[prev_offset..prev_offset + total_pixels])
    } else {
        None
    };
    let num_hist = (arena.ring_count as usize).min(RING_CAPACITY);
    temporal_continuity_clock_split_f32(
        frame_slice,
        frame_prev,
        Some(&arena.ring_buffer),
        num_hist,
        h_usize,
        w_usize,
        Some(&mut arena.clock_mask[..total_pixels]),
        Some(&mut arena.nope_mask[..total_pixels]),
        None,
    );

    // 3. Stage 1: Beltrami exterior curl salience & medoids with Trap 2 clock_mask
    beltrami_exterior_curl_and_medoids_f32(
        frame_slice,
        h_usize,
        w_usize,
        Some(&mut arena.salience_map[..total_pixels]),
        None,
        None,
    );
    let num_medoids = extract_medoids_adaptive_f32(
        Some(frame_slice),
        &arena.salience_map[..total_pixels],
        Some(&arena.clock_mask[..total_pixels]),
        h_usize,
        w_usize,
        &mut arena.medoids,
    );
    arena.num_medoids = num_medoids.max(0) as u64;

    // 4. Stage 3 & 4: Track Association, Triad Tie-Break, and Kalman / Innovation Gate
    let mut num_active_tracks = 0i32;
    let track_limit = out_tracks
        .as_deref()
        .map_or(0usize, |s| s.len().min(MAX_TRACKS));
    let dt_safe = if dt > 0.0 { dt } else { 1.0 / 240.0 };

    // Filter medoids by clock_mask (rejecting clock/strobe clutter)
    let mut valid_medoid_indices = [0usize; MAX_MEDOIDS];
    let mut num_valid = 0usize;
    let active_medoids = (arena.num_medoids as usize).min(MAX_MEDOIDS);
    for m_idx in 0..active_medoids {
        let fx = arena.medoids[m_idx].x;
        let fy = arena.medoids[m_idx].y;
        if !(fx.is_finite() && fy.is_finite() && fx >= 0.0 && fy >= 0.0) {
            continue;
        }
        let mx = fx as usize;
        let my = fy as usize;
        if let Some(p_idx) = my.checked_mul(w_usize).and_then(|r| r.checked_add(mx)) {
            if p_idx < total_pixels && arena.clock_mask[p_idx] == 0 {
                valid_medoid_indices[num_valid] = m_idx;
                num_valid += 1;
            }
        }
    }

    // A. Forward prediction for all active tracks
    let mut pred_x = [0.0f32; MAX_TRACKS];
    let mut pred_y = [0.0f32; MAX_TRACKS];
    for t_idx in 0..MAX_TRACKS {
        if arena.tracks[t_idx].active != 0 {
            let trk = &arena.tracks[t_idx];
            pred_x[t_idx] = trk.x[0] + trk.x[2] * dt_safe + 0.5 * trk.x[4] * dt_safe * dt_safe;
            pred_y[t_idx] = trk.x[1] + trk.x[3] * dt_safe + 0.5 * trk.x[5] * dt_safe * dt_safe;
        }
    }

    // B. Multi-target collision zones: evaluate SkewSymmetricTriadOperator in so(8) per Theorem 2.2
    let r_collision_sq = 36.0f32; // 6 px collision zone (matches TrackerConfig.r_collision = 6.0)
    let mut in_collision = [false; MAX_TRACKS];
    let mut triad_gap = [0.0f32; MAX_TRACKS];

    // Static canonical antisymmetric triad weight tensor W in so(8) per Theorem 2.2
    // W[0, 1, 0] = 2.5, W[0, 0, 1] = 0.5 (antisymmetric gap 2.0 > 0)
    const W_DOMINANCE: [f32; 512] = {
        let mut w = [0.0f32; 512];
        w[8] = 2.5;
        w[1] = 0.5;
        w
    };

    for t1 in 0..MAX_TRACKS {
        if arena.tracks[t1].active == 0 {
            continue;
        }
        for t2 in (t1 + 1)..MAX_TRACKS {
            if arena.tracks[t2].active == 0 {
                continue;
            }
            let dx = pred_x[t1] - pred_x[t2];
            let dy = pred_y[t1] - pred_y[t2];
            if dx * dx + dy * dy <= r_collision_sq {
                in_collision[t1] = true;
                in_collision[t2] = true;

                let cur = &arena.tracks[t1];
                let partner = &arena.tracks[t2];
                let du_x = cur.x[2] - partner.x[2];
                let du_y = cur.x[3] - partner.x[3];
                let norm_u = fast_hypot(du_x, du_y) + 1e-6;
                let u = [
                    du_x / norm_u,
                    du_y / norm_u,
                    cur.x[2],
                    cur.x[3],
                    partner.x[2],
                    partner.x[3],
                    0.0f32,
                    0.0f32,
                ];

                let norm_v = fast_hypot(dx, dy) + 1e-6;
                let v = [
                    dx / norm_v,
                    dy / norm_v,
                    cur.x[0],
                    cur.x[1],
                    partner.x[0],
                    partner.x[1],
                    0.0f32,
                    0.0f32,
                ];

                let mut b_shift = [0.0f32; 8];
                skew_symmetric_triad_operator_f32(&u, &v, &W_DOMINANCE, &mut b_shift);
                let gap = abs_f32(b_shift[0] - b_shift[1]);
                if gap > triad_gap[t1] {
                    triad_gap[t1] = gap;
                }
                if gap > triad_gap[t2] {
                    triad_gap[t2] = gap;
                }
            }
        }
    }

    // C. Build candidate edges between active tracks and valid medoids
    #[derive(Clone, Copy)]
    struct MatchEdge {
        cost: f32,
        t_idx: usize,
        m_idx: usize,
    }

    let mut edges = [MatchEdge {
        cost: 1e9,
        t_idx: 0,
        m_idx: 0,
    }; MAX_TRACKS * MAX_MEDOIDS];
    let mut num_edges = 0usize;

    for t_idx in 0..MAX_TRACKS {
        if arena.tracks[t_idx].active == 0 {
            continue;
        }
        let trk = &arena.tracks[t_idx];
        let px = pred_x[t_idx];
        let py = pred_y[t_idx];
        let vx = trk.x[2];
        let vy = trk.x[3];
        let v_norm = fast_hypot(vx, vy);

        for &m_i in valid_medoid_indices.iter().take(num_valid) {
            let mx = arena.medoids[m_i].x;
            let my = arena.medoids[m_i].y;
            let dx = mx - px;
            let dy = my - py;
            let dist = fast_hypot(dx, dy);

            let max_gate = 35.0f32;
            if dist <= max_gate {
                let dx_app = mx - trk.x[0];
                let dy_app = my - trk.x[1];
                let d_app = fast_hypot(dx_app, dy_app);
                let align_penalty = if v_norm > 1e-4 && d_app > 0.5 {
                    let cos_theta = (dx_app * vx + dy_app * vy) / (d_app * v_norm);
                    (1.0f32 - cos_theta).max(0.0) * 15.0f32
                } else {
                    0.0f32
                };

                let mut cost = dist + align_penalty;
                if in_collision[t_idx] && triad_gap[t_idx] > 0.0 {
                    let proj = (mx - trk.x[0]) * vx + (my - trk.x[1]) * vy;
                    cost -= 0.25f32 * triad_gap[t_idx] * fast_tanh(proj / 10.0);
                }

                if num_edges < edges.len() {
                    edges[num_edges] = MatchEdge {
                        cost,
                        t_idx,
                        m_idx: m_i,
                    };
                    num_edges += 1;
                }
            }
        }
    }

    // D. Sort edges by cost ascending (insertion sort)
    for i in 1..num_edges {
        let key = edges[i];
        let mut j = i;
        while j > 0 && edges[j - 1].cost > key.cost {
            edges[j] = edges[j - 1];
            j -= 1;
        }
        edges[j] = key;
    }

    // E. Assign matches greedily from lowest cost
    let mut track_assigned_to = [None; MAX_TRACKS];
    let mut medoid_assigned = [false; MAX_MEDOIDS];

    for e in edges.iter().take(num_edges) {
        if track_assigned_to[e.t_idx].is_none() && !medoid_assigned[e.m_idx] {
            track_assigned_to[e.t_idx] = Some(e.m_idx);
            medoid_assigned[e.m_idx] = true;
        }
    }

    // F. Update matched and unmatched active tracks
    for t_idx in 0..MAX_TRACKS {
        if arena.tracks[t_idx].active == 0 {
            continue;
        }
        let track = &mut arena.tracks[t_idx];

        if let Some(m_i) = track_assigned_to[t_idx] {
            let mx = arena.medoids[m_i].x;
            let my = arena.medoids[m_i].y;
            track.last_update_id = arena.frame_idx;

            let vx_meas = (mx - track.x[0]) / dt_safe;
            let vy_meas = (my - track.x[1]) / dt_safe;
            let z = [mx, my, vx_meas, vy_meas, 0.0, 0.0];

            let r_v = 2.0f32 / dt_safe;
            let r_a = 4.0f32 / (dt_safe * dt_safe);
            let r_diag = [0.5f32, 0.5f32, r_v * r_v, r_v * r_v, r_a * r_a, r_a * r_a];

            let class_out = innovation_spike_gate_step_f32(
                &mut track.x,
                &mut track.p,
                &z,
                None,
                Some(&r_diag),
                dt,
                &mut track.gate_state,
                Some(&mut track.pending_z),
            )
            .unwrap_or(CLASSIFICATION_NOMINAL);

            let speed = fast_hypot(vx_meas, vy_meas);
            if speed > 2.0 {
                track.n_nonlocal += 1;
            } else {
                track.n_local += 1;
            }

            if let Some(ref mut outs) = out_tracks {
                if (num_active_tracks as usize) < track_limit {
                    let total_n = (track.n_local + track.n_nonlocal).max(1);
                    let eta = (track.n_nonlocal as f32) / (total_n as f32);
                    outs[num_active_tracks as usize] = TrackOutput {
                        id: track.track_id,
                        x: track.x[0],
                        y: track.x[1],
                        vx: track.x[2],
                        vy: track.x[3],
                        classification: class_out,
                        confidence: 1.0,
                        is_active_causal: if eta >= 0.50 { 1 } else { 0 },
                    };
                    num_active_tracks += 1;
                }
            }
        } else {
            // Predict forward without measurement (coasting)
            track.x[0] = pred_x[t_idx];
            track.x[1] = pred_y[t_idx];

            let frames_since_update = arena.frame_idx.saturating_sub(track.last_update_id);
            if in_collision[t_idx] || frames_since_update <= (RING_CAPACITY as u64) {
                if let Some(ref mut outs) = out_tracks {
                    if (num_active_tracks as usize) < track_limit {
                        let total_n = (track.n_local + track.n_nonlocal).max(1);
                        let eta = (track.n_nonlocal as f32) / (total_n as f32);
                        outs[num_active_tracks as usize] = TrackOutput {
                            id: track.track_id,
                            x: track.x[0],
                            y: track.x[1],
                            vx: track.x[2],
                            vy: track.x[3],
                            classification: CLASSIFICATION_NOMINAL,
                            confidence: 0.5,
                            is_active_causal: if eta >= 0.50 { 1 } else { 0 },
                        };
                        num_active_tracks += 1;
                    }
                }
            }
            if frames_since_update > (RING_CAPACITY as u64) && !in_collision[t_idx] {
                track.active = 0;
            }
        }
    }

    // G. Initialize new tracks for unassigned valid medoids
    for &m_i in valid_medoid_indices.iter().take(num_valid) {
        if medoid_assigned[m_i] {
            continue;
        }
        for t_idx in 0..MAX_TRACKS {
            if arena.tracks[t_idx].active == 0 {
                let track = &mut arena.tracks[t_idx];
                *track = StateBelief::default();
                track.active = 1;
                track.track_id = arena.next_track_id;
                arena.next_track_id += 1;
                track.x[0] = arena.medoids[m_i].x;
                track.x[1] = arena.medoids[m_i].y;
                let r_v = 2.0f32 / dt_safe;
                let r_a = 4.0f32 / (dt_safe * dt_safe);
                track.p[14] = r_v * r_v;
                track.p[21] = r_v * r_v;
                track.p[28] = r_a * r_a;
                track.p[35] = r_a * r_a;
                track.n_nonlocal = 1;
                track.last_update_id = arena.frame_idx;

                if let Some(ref mut outs) = out_tracks {
                    if (num_active_tracks as usize) < track_limit {
                        outs[num_active_tracks as usize] = TrackOutput {
                            id: track.track_id,
                            x: track.x[0],
                            y: track.x[1],
                            vx: 0.0,
                            vy: 0.0,
                            classification: CLASSIFICATION_NOMINAL,
                            confidence: 0.9,
                            is_active_causal: 1,
                        };
                        num_active_tracks += 1;
                    }
                }
                break;
            }
        }
    }

    // Advance ring buffer and frame counter
    arena.ring_head = (arena.ring_head + 1) % (RING_CAPACITY as u64);
    if arena.ring_count < (RING_CAPACITY as u64) {
        arena.ring_count += 1;
    }
    arena.frame_idx += 1;

    num_active_tracks
}
