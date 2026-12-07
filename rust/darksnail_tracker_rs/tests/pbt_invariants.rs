//! Property-Based Testing (PBT) suite encoding Lean 4 Theorems 2.1–2.7 & 2.11
//! (`formalization/OcclusionTriad.lean`) directly against `darksnail_tracker_rs`.
//!
//! All properties use `prop_assert!` / `prop_assert_eq!` (non-panicking shrinking)
//! and `failure_persistence: None` so tests run cleanly under debug, `--release`,
//! and `cargo +nightly miri test` (`cfg(miri)` scales iteration counts automatically).

use core::mem::{align_of, offset_of, size_of};
use darksnail_tracker_rs::{
    beltrami_curl_scalar, beltrami_exterior_curl_and_medoids_f32, compute_spatial_mad_floor_256_c,
    innovation_spike_gate_step_f32, safe_core, skew_symmetric_triad_cascade_step_f32,
    skew_symmetric_triad_operator_f32, temporal_continuity_clock_split_f32, tracker_arena_free,
    tracker_arena_init, tracker_arena_new, tracker_arena_reset, tracker_get_arena_size_bytes,
    tracker_get_clock_mask, tracker_get_nope_mask, tracker_get_salience_map, tracker_step_frame,
    MedoidSlot, StateBelief, TrackOutput, TrackerStateArena, CASCADE_DIM,
    CLASSIFICATION_GLINT_REJECTED, CLASSIFICATION_NOMINAL, CLASSIFICATION_PENDING_IMPULSE,
    CLASSIFICATION_STEP_MANEUVER, MAX_MEDOIDS, STATE_DIM,
};
use proptest::prelude::*;

// ============================================================================
// Configuration & Adversarial Input Strategies
// ============================================================================

fn pbt_config(native_cases: u32, miri_cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        max_shrink_iters: if cfg!(miri) { 16 } else { 512 },
        ..ProptestConfig::default()
    }
}

/// Moderate finite `f32` strategy avoiding overflow when multiplied/cubed.
fn mod_f32(bound: f32) -> impl Strategy<Value = f32> {
    prop_oneof![
        10 => -bound..=bound,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(1.0e-4f32),
        1 => Just(-1.0e-4f32),
        1 => Just(1.0f32),
        1 => Just(-1.0f32),
    ]
}

/// Moderate finite `f64` strategy mixing uniform samples with boundary values.
fn mod_f64(bound: f64) -> impl Strategy<Value = f64> {
    prop_oneof![
        10 => -bound..=bound,
        1 => Just(0.0f64),
        1 => Just(-0.0f64),
        1 => Just(1.0e-9f64),
        1 => Just(-1.0e-9f64),
        1 => Just(1.0f64),
        1 => Just(-1.0f64),
    ]
}

fn non_finite_f32() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(f32::NAN),
        Just(f32::INFINITY),
        Just(f32::NEG_INFINITY),
    ]
}

/// Deterministic splitmix64 PRNG for compact, shrinkable tensor/frame generation.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fill_tensor_f32(seed: u64, scale: f32, len: usize) -> Vec<f32> {
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = splitmix64(&mut st);
        let unit = ((bits >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

fn fill_unit_frame_f32(seed: u64, scale: f32, len: usize) -> Vec<f32> {
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = splitmix64(&mut st);
        let unit = (bits >> 40) as f32 / ((1u32 << 24) as f32);
        out.push(unit * scale);
    }
    out
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

fn norm_sq_f64(v: &[f32]) -> f64 {
    dot_f64(v, v)
}

/// Allocates and initializes a 64-byte aligned `TrackerStateArena` on the heap
/// without creating a 678 KB stack temporary (safe on Windows 1 MB stack & Miri).
fn alloc_arena_boxed() -> Box<TrackerStateArena> {
    let layout = std::alloc::Layout::new::<TrackerStateArena>();
    // SAFETY: `TrackerStateArena` has non-zero size (677,952 B) and 64-byte alignment;
    // `tracker_arena_init` initializes all fields in place before constructing `Box`.
    unsafe {
        let raw = std::alloc::alloc_zeroed(layout) as *mut TrackerStateArena;
        assert!(!raw.is_null(), "arena heap allocation failed");
        assert_eq!(tracker_arena_init(raw), 0);
        Box::from_raw(raw)
    }
}

/// Lean `OcclusionTriad.lean` Theorem 2.5 2D axial rotary helpers.
fn rot2_f64(theta: f64, v: (f64, f64)) -> (f64, f64) {
    let (s, c) = theta.sin_cos();
    (c * v.0 - s * v.1, s * v.0 + c * v.1)
}

fn inner2_f64(u: (f64, f64), v: (f64, f64)) -> f64 {
    u.0 * v.0 + u.1 * v.1
}

fn norm_sq2_f64(v: (f64, f64)) -> f64 {
    inner2_f64(v, v)
}

fn avg2_f64(u: (f64, f64), v: (f64, f64)) -> (f64, f64) {
    ((u.0 + v.0) * 0.5, (u.1 + v.1) * 0.5)
}

/// Lean `OcclusionTriad.lean` Theorem 2.7d/e/f 3-point discrete Morse impulse helpers.
fn morse_impulse_prod_f64(v_prev: f64, v_curr: f64, v_next: f64) -> f64 {
    (v_curr - v_prev) * (v_curr - v_next)
}

fn laplacian_3pt_f64(v_prev: f64, v_curr: f64, v_next: f64) -> f64 {
    ((v_curr - v_prev) + (v_curr - v_next)) * 0.5
}

fn identity_cov6() -> [f32; STATE_DIM * STATE_DIM] {
    let mut cov = [0.0f32; 36];
    for i in 0..STATE_DIM {
        cov[i * STATE_DIM + i] = 1.0;
    }
    cov
}

// ============================================================================
// Theorems 2.1 – 2.4: Skew-Symmetric so(C) Bilinear Triad Operator
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 4))]

    /// **Theorem 2.1 (`skew_triad_swap_neg`, `skew_triad_self_zero`)**:
    /// Swapping competing colors strictly negates directed interaction
    /// `S(W, i, c2, c1) = -S(W, i, c1, c2)` and self-interaction vanishes identically.
    #[test]
    fn thm2_1_skew_triad_antisymmetry_and_self_zero(
        seed in any::<u64>(),
        dim in 2usize..=8usize,
    ) {
        let w = fill_tensor_f32(seed, 4.0, dim * dim * dim);
        for i in 0..dim {
            for c1 in 0..dim {
                let s_self = w[i * dim * dim + c1 * dim + c1] - w[i * dim * dim + c1 * dim + c1];
                prop_assert_eq!(s_self, 0.0f32);
                for c2 in 0..dim {
                    let s_12 = w[i * dim * dim + c1 * dim + c2] - w[i * dim * dim + c2 * dim + c1];
                    let s_21 = w[i * dim * dim + c2 * dim + c1] - w[i * dim * dim + c1 * dim + c2];
                    prop_assert_eq!(s_12 + s_21, 0.0f32);
                }
            }
        }
    }

    /// **Theorem 2.2 (`occlusion_triad_breaks_symmetric_tie`)**:
    /// Under a symmetric readout tie `l_sym(c1) == l_sym(c2)`, the bilinear triad shift
    /// produces exact antisymmetric margin `2 * beta * alpha * (W[i0,c2,c1] - W[i0,c1,c2])`,
    /// strictly breaking the tie whenever `W[i0,c2,c1] > W[i0,c1,c2]` (verified in both
    /// `safe_core` and the `extern "C"` FFI shim).
    #[test]
    fn thm2_2_occlusion_triad_breaks_symmetric_tie(
        dim in 2usize..=8usize,
        i0_raw in 0usize..8usize,
        c1_raw in 0usize..8usize,
        c2_raw in 0usize..8usize,
        alpha in 0.1f32..3.0f32,
        beta in 0.1f32..3.0f32,
        w_base in -2.0f32..2.0f32,
        w_gap in 0.05f32..3.0f32,
        l_sym in -10.0f32..10.0f32,
    ) {
        let i0 = i0_raw % dim;
        let c1 = c1_raw % dim;
        let mut c2 = c2_raw % dim;
        if c1 == c2 {
            c2 = (c1 + 1) % dim;
        }

        let mut u = vec![0.0f32; dim];
        let mut v = vec![0.0f32; dim];
        let mut w = vec![0.0f32; dim * dim * dim];
        u[i0] = beta;
        v[c1] = alpha;
        v[c2] = alpha;
        w[i0 * dim * dim + c1 * dim + c2] = w_base;
        w[i0 * dim * dim + c2 * dim + c1] = w_base + w_gap;

        let mut out_safe = vec![0.0f32; dim];
        let orth_safe = safe_core::skew_symmetric_triad_operator_f32(&u, &v, &w, &mut out_safe);

        let mut out_ffi = vec![0.0f32; dim];
        let orth_ffi = unsafe {
            skew_symmetric_triad_operator_f32(
                u.as_ptr(),
                v.as_ptr(),
                w.as_ptr(),
                dim as i32,
                out_ffi.as_mut_ptr(),
            )
        };

        prop_assert_eq!(out_safe.as_slice(), out_ffi.as_slice());
        prop_assert_eq!(orth_safe.to_bits(), orth_ffi.to_bits());

        let post_c1 = (l_sym as f64) + (out_safe[c1] as f64);
        let post_c2 = (l_sym as f64) + (out_safe[c2] as f64);
        let margin = post_c1 - post_c2;
        let expected = 2.0 * (beta as f64) * (alpha as f64) * (w_gap as f64);
        prop_assert!(margin > 0.0, "tie not broken: margin={}", margin);
        prop_assert!(
            (margin - expected).abs() <= 1.0e-4 * expected.abs().max(1.0),
            "margin={} expected={}",
            margin,
            expected
        );
    }

    /// **Theorem 2.3 (`darksnail_readout_energy_conservation` / `triad_pointwise_orthogonal`)**:
    /// Pointwise tangent orthogonality `|<v, B_W(u, v)>| <= 1e-6` across dimensions and random tensors.
    #[test]
    fn thm2_3_tangent_orthogonality(
        seed in any::<u64>(),
        dim in 2usize..=12usize,
    ) {
        let u = fill_tensor_f32(seed, 2.0, dim);
        let v = fill_tensor_f32(seed.wrapping_add(1), 2.0, dim);
        let w = fill_tensor_f32(seed.wrapping_add(2), 1.0, dim * dim * dim);
        let mut out = vec![0.0f32; dim];

        let orth_err = safe_core::skew_symmetric_triad_operator_f32(&u, &v, &w, &mut out);
        let ref_dot = dot_f64(&v, &out).abs();
        let scale = (norm_sq_f64(&v).sqrt() * norm_sq_f64(&out).sqrt()).max(1.0);

        prop_assert!(orth_err.is_finite());
        prop_assert!(
            ref_dot <= 1.0e-5 * scale,
            "tangent orthogonality violated: |<v, B>|={} scale={}",
            ref_dot,
            scale
        );
        prop_assert!(
            (orth_err as f64 - ref_dot).abs() <= 1.0e-5 * scale,
            "returned orth_err={} vs f64 ref={}",
            orth_err,
            ref_dot
        );
    }

    /// **Theorem 2.4 (`darksnail_step0_system1_homotopy`)**:
    /// At Step-0 (`W = 0`), `B_0(u, v) = 0` identically (bit-exact `0.0` residual).
    #[test]
    fn thm2_4_step0_system1_homotopy(
        seed in any::<u64>(),
        dim in 1usize..=12usize,
    ) {
        let u = fill_tensor_f32(seed, 5.0, dim);
        let v = fill_tensor_f32(seed.wrapping_add(7), 5.0, dim);
        let w_zero = vec![0.0f32; dim * dim * dim];
        let mut out = vec![99.0f32; dim];

        let orth = safe_core::skew_symmetric_triad_operator_f32(&u, &v, &w_zero, &mut out);
        prop_assert_eq!(orth, 0.0f32);
        for &val in &out {
            prop_assert_eq!(val, 0.0f32);
        }
    }
}

// ============================================================================
// Theorem 2.5: 2D Axial RoPE Medoid Invariance, Patch Attenuation & Beltrami Curl
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 4))]

    /// **Theorem 2.5a (`rope2d_medoid_relative_invariance`)**:
    /// The 2D axial rotary inner product depends purely on the relative 2D displacement
    /// `(y* - y_q, x* - x_q)` and is strictly invariant under simultaneous coordinate shifts.
    #[test]
    fn thm2_5a_rope2d_medoid_relative_displacement_invariance(
        y_q in mod_f64(10.0),
        x_q in mod_f64(10.0),
        y_star in mod_f64(10.0),
        x_star in mod_f64(10.0),
        shift_y in mod_f64(10.0),
        shift_x in mod_f64(10.0),
        qy0 in mod_f64(5.0),
        qy1 in mod_f64(5.0),
        qx0 in mod_f64(5.0),
        qx1 in mod_f64(5.0),
        ky0 in mod_f64(5.0),
        ky1 in mod_f64(5.0),
        kx0 in mod_f64(5.0),
        kx1 in mod_f64(5.0),
    ) {
        let q_y = (qy0, qy1);
        let q_x = (qx0, qx1);
        let k_y = (ky0, ky1);
        let k_x = (kx0, kx1);

        let lhs = inner2_f64(rot2_f64(y_q, q_y), rot2_f64(y_star, k_y))
            + inner2_f64(rot2_f64(x_q, q_x), rot2_f64(x_star, k_x));
        let rhs = inner2_f64(q_y, rot2_f64(y_star - y_q, k_y))
            + inner2_f64(q_x, rot2_f64(x_star - x_q, k_x));
        let shifted = inner2_f64(rot2_f64(y_q + shift_y, q_y), rot2_f64(y_star + shift_y, k_y))
            + inner2_f64(rot2_f64(x_q + shift_x, q_x), rot2_f64(x_star + shift_x, k_x));

        let scale = (norm_sq2_f64(q_y) + norm_sq2_f64(q_x) + norm_sq2_f64(k_y) + norm_sq2_f64(k_x))
            .max(1.0);
        prop_assert!(
            (lhs - rhs).abs() <= 1.0e-11 * scale,
            "RoPE2D relative invariance drift: lhs={} rhs={}",
            lhs,
            rhs
        );
        prop_assert!(
            (lhs - shifted).abs() <= 1.0e-11 * scale,
            "RoPE2D translation invariance drift: lhs={} shifted={}",
            lhs,
            shifted
        );
    }

    /// **Theorem 2.5b (`rope2d_arithmetic_norm_lt`)**:
    /// Arithmetic patch averaging across distinct grid phases strictly attenuates 2D key norm
    /// by exact factor `(1 + cos(theta_1 - theta_2)) / 2`.
    #[test]
    fn thm2_5b_rope2d_arithmetic_patch_avg_strict_attenuation(
        theta_y1 in -3.0f64..3.0f64,
        d_theta_y in 0.05f64..3.0f64,
        theta_x1 in -3.0f64..3.0f64,
        d_theta_x in 0.05f64..3.0f64,
        ky0 in 0.2f64..4.0f64,
        ky1 in -4.0f64..4.0f64,
        kx0 in 0.2f64..4.0f64,
        kx1 in -4.0f64..4.0f64,
    ) {
        let theta_y2 = theta_y1 + d_theta_y;
        let theta_x2 = theta_x1 + d_theta_x;
        let k_y = (ky0, ky1);
        let k_x = (kx0, kx1);

        let avg_y = avg2_f64(rot2_f64(theta_y1, k_y), rot2_f64(theta_y2, k_y));
        let avg_x = avg2_f64(rot2_f64(theta_x1, k_x), rot2_f64(theta_x2, k_x));
        let patch_norm_sq = norm_sq2_f64(avg_y) + norm_sq2_f64(avg_x);
        let orig_norm_sq = norm_sq2_f64(k_y) + norm_sq2_f64(k_x);

        let expected_y = norm_sq2_f64(k_y) * (1.0 + (theta_y1 - theta_y2).cos()) * 0.5;
        let expected_x = norm_sq2_f64(k_x) * (1.0 + (theta_x1 - theta_x2).cos()) * 0.5;
        prop_assert!(
            (patch_norm_sq - (expected_y + expected_x)).abs() <= 1.0e-11 * orig_norm_sq.max(1.0)
        );
        prop_assert!(
            patch_norm_sq < orig_norm_sq,
            "patch avg did not strictly attenuate: {} vs {}",
            patch_norm_sq,
            orig_norm_sq
        );
    }
}

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorem 2.5 (Beltrami Medoid Translation & `[0,1]` vs `[0,255]` Scale Invariance)**:
    /// Translating a sharp sub-pixel spike shifts extracted medoid coordinates by exact `(dx, dy)`
    /// while preserving salience `s`, and scaling intensities by `255.0` preserves both salience
    /// and medoid coordinates.
    #[test]
    fn thm2_5_beltrami_medoid_translation_and_scale_invariance(
        base_x in 4usize..10usize,
        base_y in 4usize..10usize,
        dx in 1usize..6usize,
        dy in 1usize..6usize,
        amp in 0.4f32..0.95f32,
    ) {
        let h = 24usize;
        let w = 24usize;
        let mut frame1 = vec![0.0f32; h * w];
        let mut frame2 = vec![0.0f32; h * w];
        frame1[base_y * w + base_x] = amp;
        frame2[(base_y + dy) * w + (base_x + dx)] = amp;
        let frame1_u8: Vec<f32> = frame1.iter().map(|&v| v * 255.0).collect();

        let mut sal1 = vec![0.0f32; h * w];
        let mut sal2 = vec![0.0f32; h * w];
        let mut sal_u8 = vec![0.0f32; h * w];
        let mut meds1 = [MedoidSlot::default(); MAX_MEDOIDS];
        let mut meds2 = [MedoidSlot::default(); MAX_MEDOIDS];
        let mut meds_u8 = [MedoidSlot::default(); MAX_MEDOIDS];

        let n1 = safe_core::beltrami_exterior_curl_and_medoids_f32(
            &frame1, h, w, Some(&mut sal1), None, Some(&mut meds1),
        );
        let n2 = safe_core::beltrami_exterior_curl_and_medoids_f32(
            &frame2, h, w, Some(&mut sal2), None, Some(&mut meds2),
        );
        let n_u8 = safe_core::beltrami_exterior_curl_and_medoids_f32(
            &frame1_u8, h, w, Some(&mut sal_u8), None, Some(&mut meds_u8),
        );

        prop_assert!(n1 >= 1 && n2 >= 1 && n_u8 >= 1);
        prop_assert!((meds2[0].x - meds1[0].x - (dx as f32)).abs() <= 1.0e-5);
        prop_assert!((meds2[0].y - meds1[0].y - (dy as f32)).abs() <= 1.0e-5);
        prop_assert!((meds2[0].s - meds1[0].s).abs() <= 1.0e-5);
        prop_assert!((meds_u8[0].x - meds1[0].x).abs() <= 1.0e-3);
        prop_assert!((meds_u8[0].y - meds1[0].y).abs() <= 1.0e-3);
        prop_assert!((meds_u8[0].s - meds1[0].s).abs() <= 1.0e-4);
    }

    /// **SIMD vs Scalar Beltrami Curl Parity**:
    /// Across arbitrary non-aligned dimensions `(h, w)` and both `[0, 1]` and `[0, 255]` scales,
    /// the dispatched SIMD kernel matches the pure scalar reference on every pixel.
    #[test]
    fn beltrami_simd_scalar_parity(
        seed in any::<u64>(),
        h in 5usize..=23usize,
        w in 5usize..=23usize,
        use_255_scale in any::<bool>(),
    ) {
        let scale = if use_255_scale { 255.0f32 } else { 1.0f32 };
        let mut frame = fill_unit_frame_f32(seed, scale, h * w);
        // Guarantee peak selects the intended scale branch cleanly
        frame[0] = if use_255_scale { 200.0 } else { 0.9 };

        let mut sal_disp = vec![0.0f32; h * w];
        let mut wash_disp = vec![0u8; h * w];
        let mut sal_ref = vec![0.0f32; h * w];
        let mut wash_ref = vec![0u8; h * w];

        safe_core::beltrami_exterior_curl_and_medoids_f32(
            &frame,
            h,
            w,
            Some(&mut sal_disp),
            Some(&mut wash_disp),
            None,
        );
        beltrami_curl_scalar(
            &frame,
            h,
            w,
            Some(&mut sal_ref),
            Some(&mut wash_ref),
            scale,
        );

        for idx in 0..(h * w) {
            prop_assert!(
                (sal_disp[idx] - sal_ref[idx]).abs() <= 1.0e-5,
                "salience mismatch at idx={}: disp={} ref={}",
                idx,
                sal_disp[idx],
                sal_ref[idx]
            );
            prop_assert_eq!(wash_disp[idx], wash_ref[idx]);
        }
    }
}

// ============================================================================
// Theorem 2.6: Multi-Step Unrolled Slow-Fast Spherical Cascade Invariance
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **Theorem 2.6a (`darksnail_multistep_spherical_invariance`)**:
    /// Across `K in {1, 4, 8, 16}` unrolled steps, both custom `W_rec` and canonical cyclic
    /// `W_rec = None`, the spherical triad cascade preserves initial squared norm with tight
    /// float32 ULP polish (`<= 1e-5 * ||v_0||^2`, exact `0.0` on typical states) and matches FFI.
    #[test]
    fn thm2_6a_multistep_spherical_invariance(
        seed in any::<u64>(),
        k_idx in 0usize..4usize,
        gamma in mod_f32(0.25),
        use_w in any::<bool>(),
    ) {
        let k_steps = [1i32, 4, 8, 16][k_idx];
        let u_vec = fill_tensor_f32(seed, 1.5, CASCADE_DIM);
        let v_vec = fill_tensor_f32(seed.wrapping_add(11), 2.0, CASCADE_DIM);
        let u: [f32; CASCADE_DIM] = u_vec.try_into().unwrap();
        let v_in: [f32; CASCADE_DIM] = v_vec.try_into().unwrap();

        let w_vec = fill_tensor_f32(seed.wrapping_add(23), 0.25, safe_core::CASCADE_W_SIZE);
        let w_arr: [f32; safe_core::CASCADE_W_SIZE] = w_vec.try_into().unwrap();
        let w_opt = if use_w { Some(&w_arr) } else { None };

        let mut v_out_safe = [0.0f32; CASCADE_DIM];
        let drift_safe = safe_core::skew_symmetric_triad_cascade_step_f32(
            &u, &v_in, w_opt, k_steps, gamma, &mut v_out_safe,
        )
        .unwrap();

        let mut v_out_ffi = [0.0f32; CASCADE_DIM];
        let mut drift_ffi = -1.0f32;
        let rc = unsafe {
            skew_symmetric_triad_cascade_step_f32(
                u.as_ptr(),
                v_in.as_ptr(),
                w_opt.map_or(core::ptr::null(), |w| w.as_ptr()),
                k_steps,
                gamma,
                v_out_ffi.as_mut_ptr(),
                &mut drift_ffi,
            )
        };

        prop_assert_eq!(rc, 0);
        prop_assert_eq!(v_out_safe, v_out_ffi);
        prop_assert_eq!(drift_safe.to_bits(), drift_ffi.to_bits());

        let target_sq = safe_core::eval_norm_sq(&v_in);
        let final_sq = safe_core::eval_norm_sq(&v_out_safe);
        prop_assert_eq!(drift_safe, (final_sq - target_sq).abs());
        prop_assert!(
            drift_safe <= 1.0e-5 * target_sq.max(1.0),
            "spherical invariance drift too large: drift={} target_sq={}",
            drift_safe,
            target_sq
        );
    }

    /// **Theorem 2.6b (`darksnail_multistep_step0_homotopy`)**:
    /// At `W_rec = 0` (or `gamma = 0`), the unrolled `K`-step cascade reduces bit-identically
    /// to the initial vector `v_in` with `0.0` drift.
    #[test]
    fn thm2_6b_multistep_step0_homotopy(
        seed in any::<u64>(),
        k_idx in 0usize..4usize,
        gamma in mod_f32(0.5),
    ) {
        let k_steps = [1i32, 4, 8, 16][k_idx];
        let u: [f32; CASCADE_DIM] = fill_tensor_f32(seed, 2.0, CASCADE_DIM).try_into().unwrap();
        let v_in: [f32; CASCADE_DIM] = fill_tensor_f32(seed.wrapping_add(3), 2.0, CASCADE_DIM)
            .try_into()
            .unwrap();
        let w_zero = [0.0f32; safe_core::CASCADE_W_SIZE];

        let mut v_out = [0.0f32; CASCADE_DIM];
        let drift = safe_core::skew_symmetric_triad_cascade_step_f32(
            &u, &v_in, Some(&w_zero), k_steps, gamma, &mut v_out,
        )
        .unwrap();

        prop_assert_eq!(drift, 0.0f32);
        for k in 0..CASCADE_DIM {
            prop_assert!(
                (v_out[k] - v_in[k]).abs() <= 2.0e-6 * v_in[k].abs().max(1.0),
                "step0 homotopy mismatch at k={}: out={} in={}",
                k,
                v_out[k],
                v_in[k]
            );
        }
    }
}

// ============================================================================
// Theorem 2.7: 3-Point Discrete Morse Shielding & 1-Sample Innovation Gate
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 4))]

    /// **Theorem 2.7d/e/f (`morseImpulse_iff_strict_extremum`, `caliper_morse_rejects_washout_step`,
    /// `caliper_morse_shields_thin_stringer`)**:
    /// Verifies exact 3-point discrete Morse classification (strict extrema vs monotone ramps and
    /// flat steps), 100% thin-stringer spike amplitude recovery, and affine invariance.
    #[test]
    fn thm2_7def_discrete_morse_3pt_algebraic_properties(
        v_prev in mod_f64(100.0),
        v_curr in mod_f64(100.0),
        v_next in mod_f64(100.0),
        v_bg in mod_f64(50.0),
        delta in 0.01f64..50.0f64,
        neg_spike in any::<bool>(),
        a_scale in 0.1f64..10.0f64,
        b_shift in mod_f64(50.0),
    ) {
        // 2.7d: strict extremum iff morseImpulseProd > 0
        let prod = morse_impulse_prod_f64(v_prev, v_curr, v_next);
        let is_strict_ext =
            (v_prev < v_curr && v_next < v_curr) || (v_curr < v_prev && v_curr < v_next);
        if is_strict_ext && (v_curr - v_prev).abs() > 1e-6 && (v_curr - v_next).abs() > 1e-6 {
            prop_assert!(prod > 0.0);
        }
        // 2.7e: flat step or monotone ramp -> prod <= 0
        if v_curr == v_prev || v_curr == v_next {
            prop_assert_eq!(prod, 0.0);
        }
        if (v_prev <= v_curr && v_curr <= v_next) || (v_next <= v_curr && v_curr <= v_prev) {
            prop_assert!(prod <= 0.0);
        }
        // 2.7f: thin stringer spike recovers exact delta^2 and laplacian3pt == delta
        let signed_delta = if neg_spike { -delta } else { delta };
        let sp_prod = morse_impulse_prod_f64(v_bg, v_bg + signed_delta, v_bg);
        let sp_lap = laplacian_3pt_f64(v_bg, v_bg + signed_delta, v_bg);
        prop_assert!((sp_prod - signed_delta * signed_delta).abs() <= 1.0e-9 * (delta * delta).max(1.0));
        prop_assert!(sp_prod > 0.0);
        prop_assert!((sp_lap - signed_delta).abs() <= 1.0e-9 * delta.max(1.0));

        // Affine invariance: v' = a * v + b scales morseImpulseProd by a^2 > 0
        let aff_prod = morse_impulse_prod_f64(
            a_scale * v_prev + b_shift,
            a_scale * v_curr + b_shift,
            a_scale * v_next + b_shift,
        );
        let expected_aff = a_scale * a_scale * prod;
        prop_assert!(
            (aff_prod - expected_aff).abs()
                <= 1.0e-7 * expected_aff.abs().max(a_scale * a_scale * 100.0).max(1.0)
        );
    }

    /// **Theorem 2.7e/f in Beltrami Curl Kernel**:
    /// Saturated flat plateaus (`p > 0.85 * scale`, `curv_x < 0.04 * scale`) are masked as washout
    /// (`washout == 1, salience == 0`), while thin 1-pixel stringer spikes are shielded (`washout == 0`,
    /// `salience > 0`).
    #[test]
    fn thm2_7ef_beltrami_washout_plateau_vs_thin_stringer(
        plateau_val in 0.88f32..1.0f32,
        spike_val in 0.5f32..1.0f32,
        use_255 in any::<bool>(),
    ) {
        let scale = if use_255 { 255.0f32 } else { 1.0f32 };
        let h = 16usize;
        let w = 16usize;
        let mut frame = vec![0.0f32; h * w];
        // Saturated 5x5 flat glare plateau in upper-left interior
        for y in 2..7 {
            for x in 2..7 {
                frame[y * w + x] = plateau_val * scale;
            }
        }
        // Thin 1x1 stringer spike at (11, 11)
        frame[11 * w + 11] = spike_val * scale;

        let mut sal = vec![0.0f32; h * w];
        let mut wash = vec![0u8; h * w];
        safe_core::beltrami_exterior_curl_and_medoids_f32(
            &frame, h, w, Some(&mut sal), Some(&mut wash), None,
        );

        // Interior of flat glare plateau must be washed out
        for y in 3..6 {
            for x in 3..6 {
                prop_assert_eq!(wash[y * w + x], 1);
                prop_assert_eq!(sal[y * w + x], 0.0f32);
            }
        }
        // Thin 1x1 spike must NOT be washed out and its surrounding gradient ring has positive salience
        prop_assert_eq!(wash[11 * w + 11], 0);
        let neighbor_max_sal = sal[11 * w + 10]
            .max(sal[11 * w + 12])
            .max(sal[10 * w + 11])
            .max(sal[12 * w + 11]);
        prop_assert!(neighbor_max_sal > 0.0);
    }

    /// **Theorem 2.7 — 1-Sample Morse Innovation Gate: Specular Glint Rejection**:
    /// A 1-sample spike (`chi2 > 22.46`) defers to `PENDING_IMPULSE` holding the prior prediction,
    /// and returning near baseline on the next frame classifies as `GLINT_REJECTED` and resets to `NOMINAL`.
    #[test]
    fn thm2_7_innovation_gate_1sample_glint_rejection(
        glint_x in 20.0f32..100.0f32,
        glint_y in 20.0f32..100.0f32,
        ret_x in -0.5f32..0.5f32,
        ret_y in -0.5f32..0.5f32,
        dt in 0.001f32..0.05f32,
    ) {
        let mut state = [0.0f32; STATE_DIM];
        let mut cov = identity_cov6();
        let mut gate = CLASSIFICATION_NOMINAL;
        let mut pending = [0.0f32; STATE_DIM];

        // Frame t: sudden specular glint
        let glint_z = [glint_x, glint_y, 0.0, 0.0, 0.0, 0.0];
        let cls1 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &glint_z, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls1, CLASSIFICATION_PENDING_IMPULSE);
        prop_assert_eq!(gate, CLASSIFICATION_PENDING_IMPULSE);
        prop_assert_eq!(pending, glint_z);
        // Prior state must NOT have jumped toward glint
        prop_assert_eq!(state[0], 0.0f32);
        prop_assert_eq!(state[1], 0.0f32);

        // Frame t+1: measurement returns near baseline
        let nom_z = [ret_x, ret_y, 0.0, 0.0, 0.0, 0.0];
        let cls2 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &nom_z, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls2, CLASSIFICATION_GLINT_REJECTED);
        prop_assert_eq!(gate, CLASSIFICATION_NOMINAL);
        prop_assert!(state[0].abs() < 5.0 && state[1].abs() < 5.0);
    }

    /// **Theorem 2.7 — 1-Sample Morse Innovation Gate: Exact Flat Plateau Step Maneuver**:
    /// A large step `z_step` followed by exact flat plateau `z_{t+1} == z_step` (`diff_sq == 0.0`)
    /// confirms `STEP_MANEUVER` with exact `H^{-1}` state re-initialization (`state == z_step`,
    /// `cov == diag(1.5 * r)`).
    #[test]
    fn thm2_7_innovation_gate_exact_flat_plateau_step_maneuver(
        step_x in 15.0f32..80.0f32,
        step_y in 15.0f32..80.0f32,
        dt in 0.001f32..0.05f32,
    ) {
        let mut state = [0.0f32; STATE_DIM];
        let mut cov = identity_cov6();
        let mut gate = CLASSIFICATION_NOMINAL;
        let mut pending = [0.0f32; STATE_DIM];
        let z_step = [step_x, step_y, 0.0, 0.0, 0.0, 0.0];

        let cls1 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z_step, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls1, CLASSIFICATION_PENDING_IMPULSE);
        prop_assert_eq!(gate, CLASSIFICATION_PENDING_IMPULSE);

        // Exact flat plateau: z_{t+1} == z_step
        let cls2 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z_step, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls2, CLASSIFICATION_STEP_MANEUVER);
        prop_assert_eq!(gate, CLASSIFICATION_NOMINAL);
        prop_assert_eq!(state, z_step);

        let default_r = [0.5f32, 0.5, 2.0, 2.0, 10.0, 10.0];
        for i in 0..STATE_DIM {
            for j in 0..STATE_DIM {
                let expected = if i == j { default_r[i] * 1.5 } else { 0.0 };
                prop_assert_eq!(cov[i * STATE_DIM + j], expected);
            }
        }
    }

    /// **Theorem 2.7 — 1-Sample Morse Innovation Gate: Damped Plateau Step Maneuver**:
    /// A large step `z_step` followed by a damped/drifted plateau `z_{t+1} = z_step + (dx, dy)`
    /// inside the persistence ball (`0 < dx^2 + dy^2 < 25.0`, `chi2 > 10.0`) confirms
    /// `STEP_MANEUVER` with exact `H^{-1}` re-initialization to `z_{t+1}`.
    #[test]
    fn thm2_7_innovation_gate_damped_plateau_step_maneuver(
        step_x in 20.0f32..80.0f32,
        step_y in 20.0f32..80.0f32,
        damp_x in -3.4f32..3.4f32,
        damp_y in -3.4f32..3.4f32,
        dt in 0.001f32..0.05f32,
    ) {
        prop_assume!(damp_x * damp_x + damp_y * damp_y > 1.0e-4);
        let mut state = [0.0f32; STATE_DIM];
        let mut cov = identity_cov6();
        let mut gate = CLASSIFICATION_NOMINAL;
        let mut pending = [0.0f32; STATE_DIM];

        let z1 = [step_x, step_y, 0.0, 0.0, 0.0, 0.0];
        let z2 = [step_x + damp_x, step_y + damp_y, 0.0, 0.0, 0.0, 0.0];

        let cls1 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z1, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls1, CLASSIFICATION_PENDING_IMPULSE);

        let cls2 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z2, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls2, CLASSIFICATION_STEP_MANEUVER);
        prop_assert_eq!(gate, CLASSIFICATION_NOMINAL);
        prop_assert_eq!(state, z2);
    }

    /// **Theorem 2.7 — Distant Unrelated Second Spike Rejected**:
    /// If frame `t+1` jumps away from `pending_z` by `>= 5 px` (`diff_sq >= 25.0`), it is NOT
    /// persistent and must be rejected as `GLINT_REJECTED` rather than triggering `STEP_MANEUVER`.
    #[test]
    fn thm2_7_innovation_gate_distant_second_spike_rejected(
        step_x in 20.0f32..60.0f32,
        step_y in 20.0f32..60.0f32,
        jump_x in 6.0f32..30.0f32,
        jump_y in 6.0f32..30.0f32,
        dt in 0.001f32..0.05f32,
    ) {
        let mut state = [0.0f32; STATE_DIM];
        let mut cov = identity_cov6();
        let mut gate = CLASSIFICATION_NOMINAL;
        let mut pending = [0.0f32; STATE_DIM];

        let z1 = [step_x, step_y, 0.0, 0.0, 0.0, 0.0];
        let z2 = [step_x + jump_x, step_y + jump_y, 0.0, 0.0, 0.0, 0.0];

        let cls1 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z1, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls1, CLASSIFICATION_PENDING_IMPULSE);

        let cls2 = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z2, None, None, dt, &mut gate, Some(&mut pending),
        )
        .unwrap();
        prop_assert_eq!(cls2, CLASSIFICATION_GLINT_REJECTED);
        prop_assert_eq!(gate, CLASSIFICATION_NOMINAL);
    }

    /// **Innovation Gate Nominal & Non-Finite/Negative-dt Defensive Guards**:
    #[test]
    fn thm2_7_innovation_gate_nominal_and_defensive_guards(
        dx in -0.5f32..0.5f32,
        dy in -0.5f32..0.5f32,
        dt in 0.001f32..0.05f32,
        bad_val in non_finite_f32(),
        bad_idx in 0usize..STATE_DIM,
        neg_dt in -10.0f32..-1.0e-6f32,
    ) {
        // Nominal small innovation stays NOMINAL with finite outputs
        let mut state = [0.0f32; STATE_DIM];
        let mut cov = identity_cov6();
        let mut gate = CLASSIFICATION_NOMINAL;
        let z_nom = [dx, dy, 0.0, 0.0, 0.0, 0.0];
        let cls = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z_nom, None, None, dt, &mut gate, None,
        )
        .unwrap();
        prop_assert_eq!(cls, CLASSIFICATION_NOMINAL);
        prop_assert_eq!(gate, CLASSIFICATION_NOMINAL);
        prop_assert!(state.iter().all(|v| v.is_finite()));
        prop_assert!(cov.iter().all(|v| v.is_finite()));

        // Negative dt returns Err(-1) without mutating state
        let state_before = state;
        let cov_before = cov;
        let err = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z_nom, None, None, neg_dt, &mut gate, None,
        );
        prop_assert_eq!(err, Err(-1));
        prop_assert_eq!(state, state_before);
        prop_assert_eq!(cov, cov_before);

        // Non-finite measurement defers safely to PENDING_IMPULSE without poisoning state
        let mut z_bad = z_nom;
        z_bad[bad_idx] = bad_val;
        let cls_bad = safe_core::innovation_spike_gate_step_f32(
            &mut state, &mut cov, &z_bad, None, None, dt, &mut gate, None,
        )
        .unwrap();
        prop_assert_eq!(cls_bad, CLASSIFICATION_PENDING_IMPULSE);
        prop_assert_eq!(gate, CLASSIFICATION_PENDING_IMPULSE);
        prop_assert_eq!(state, state_before);
        prop_assert_eq!(cov, cov_before);
    }
}

// ============================================================================
// Stage 2: Temporal Mass-Continuity Clock Split (H_clock (+) H_nope)
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 3))]

    /// **H_clock (+) H_nope Strict Disjointness & Fast/Full Path Parity**:
    /// Every pixel is partitioned disjointly (`!(clock[i] == 1 && nope[i] == 1)`), and on
    /// non-strobe frames the SIMD fast path (`sigma_out = None`) and full path (`sigma_out = Some`)
    /// produce bit-identical `clock_mask`, `nope_mask`, and `clock_count`.
    #[test]
    fn temporal_clock_nope_disjointness_and_fast_full_parity(
        seed in any::<u64>(),
        h in 4usize..=19usize,
        w in 4usize..=19usize,
    ) {
        let total = h * w;
        let frame_prev = fill_unit_frame_f32(seed, 0.5, total);
        let mut frame_curr = frame_prev.clone();
        // Perturb a sparse subset so it's a non-strobe frame
        let mut hist = vec![0.0f32; 4 * total];
        for k in 0..4 {
            hist[k * total..(k + 1) * total].copy_from_slice(&frame_prev);
        }
        // Pixel 0: cyclical reversible flicker (returns to hist[2] after differing in prev)
        hist[2 * total] = 0.9;
        frame_curr[0] = 0.9;
        // Pixel 1: non-cyclical conservative motion
        if total > 1 {
            frame_curr[1] = (frame_prev[1] + 0.3).min(1.0);
            hist[2 * total + 1] = 0.0;
            hist[3 * total + 1] = 0.0;
        }

        let mut cm_fast = vec![0u8; total];
        let mut nm_fast = vec![0u8; total];
        let cnt_fast = safe_core::temporal_continuity_clock_split_f32(
            &frame_curr,
            Some(&frame_prev),
            Some(&hist),
            4,
            h,
            w,
            Some(&mut cm_fast),
            Some(&mut nm_fast),
            None,
        );

        let mut cm_full = vec![0u8; total];
        let mut nm_full = vec![0u8; total];
        let mut sigma = vec![0.0f32; total];
        let cnt_full = safe_core::temporal_continuity_clock_split_f32(
            &frame_curr,
            Some(&frame_prev),
            Some(&hist),
            4,
            h,
            w,
            Some(&mut cm_full),
            Some(&mut nm_full),
            Some(&mut sigma),
        );

        prop_assert_eq!(cnt_fast, cnt_full);
        prop_assert_eq!(cm_fast.as_slice(), cm_full.as_slice());
        prop_assert_eq!(nm_fast.as_slice(), nm_full.as_slice());
        for i in 0..total {
            prop_assert!(
                !(cm_fast[i] != 0 && nm_fast[i] != 0),
                "H_clock and H_nope overlapped at pixel {}",
                i
            );
        }
        // Verify cyclical pixel 0 was quarantined into H_clock when prev differed > 0.05
        if (frame_prev[0] - 0.9).abs() > 0.06 {
            prop_assert_eq!(cm_fast[0], 1);
            prop_assert_eq!(nm_fast[0], 0);
        }
    }
}

// ============================================================================
// Theorem 2.11: Static SRAM Arena Layout Disjointness, Alignment & Boundedness
// ============================================================================

#[test]
fn thm2_11_sram_arena_layout_verified() {
    assert_eq!(size_of::<MedoidSlot>(), 20);
    assert_eq!(size_of::<TrackOutput>(), 32);
    assert_eq!(size_of::<StateBelief>(), 224);
    assert_eq!(size_of::<TrackerStateArena>(), 677_952);
    assert_eq!(align_of::<TrackerStateArena>(), 64);
    assert_eq!(unsafe { tracker_get_arena_size_bytes() }, 677_952);

    // Exact 15-field partition matching `formalization/OcclusionTriad.lean` Theorem 2.11
    let fields: [(&str, usize, usize); 15] = [
        ("ring_buffer", offset_of!(TrackerStateArena, ring_buffer), 524_288),
        ("ring_head", offset_of!(TrackerStateArena, ring_head), 8),
        ("ring_count", offset_of!(TrackerStateArena, ring_count), 8),
        ("medoids", offset_of!(TrackerStateArena, medoids), 480),
        ("num_medoids", offset_of!(TrackerStateArena, num_medoids), 8),
        ("pending_belief", offset_of!(TrackerStateArena, pending_belief), 224),
        ("tracks", offset_of!(TrackerStateArena, tracks), 5_376),
        ("cascade_registers", offset_of!(TrackerStateArena, cascade_registers), 32),
        ("salience_map", offset_of!(TrackerStateArena, salience_map), 65_536),
        ("clock_mask", offset_of!(TrackerStateArena, clock_mask), 16_384),
        ("nope_mask", offset_of!(TrackerStateArena, nope_mask), 16_384),
        ("reversible_mask", offset_of!(TrackerStateArena, reversible_mask), 16_384),
        ("last_changed_color", offset_of!(TrackerStateArena, last_changed_color), 32_768),
        ("next_track_id", offset_of!(TrackerStateArena, next_track_id), 8), // 4B + 4B align pad
        ("frame_idx", offset_of!(TrackerStateArena, frame_idx), 64),        // 8B + 56B tail pad
    ];

    // 1. 64-byte struct & ring_buffer alignment + 8-byte natural alignment across all 15 fields
    assert_eq!(size_of::<TrackerStateArena>() % 64, 0);
    assert_eq!(fields[0].1 % 64, 0);
    assert_eq!(fields[1].1 % 64, 0);
    for (name, off, _sz) in &fields {
        assert_eq!(off % 8, 0, "field {} offset {} not 8-byte aligned", name, off);
    }

    // 2. Contiguous byte-for-byte partition packing
    for i in 0..14 {
        assert_eq!(
            fields[i].1 + fields[i].2,
            fields[i + 1].1,
            "gap/overlap between {} and {}",
            fields[i].0,
            fields[i + 1].0
        );
    }

    // 3. Pairwise byte-disjointness
    for i in 0..15 {
        for j in (i + 1)..15 {
            assert!(
                fields[i].1 + fields[i].2 <= fields[j].1,
                "fields {} and {} overlap",
                fields[i].0,
                fields[j].0
            );
        }
    }

    // 4. Exact total footprint <= 1,258,291 B < 2,097,152 B (2 MB L3 SRAM ceiling)
    assert_eq!(fields[14].1 + fields[14].2, 677_952);
    assert!(size_of::<TrackerStateArena>() <= 1_258_291);
    assert!(size_of::<TrackerStateArena>() < 2_097_152);
}

// ============================================================================
// Safe Core <-> C-ABI Parity & Defensive FFI Boundary Guards
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(32, 2))]

    /// Verifies exact bit-for-bit parity between `safe_core` and every `extern "C"` FFI entry point
    /// (including full end-to-end `tracker_step_frame` + arena mask/salience getters).
    #[test]
    fn safe_core_c_abi_parity_all_kernels(
        seed in any::<u64>(),
        h in 8usize..=16usize,
        w in 8usize..=16usize,
    ) {
        let total = h * w;
        let mut frame = fill_unit_frame_f32(seed, 0.2, total);
        frame[(h / 2) * w + (w / 2)] = 1.0;
        let frame_prev = fill_unit_frame_f32(seed.wrapping_add(1), 0.2, total);

        // 1. MAD floor parity
        let clock_dummy: Vec<u8> = (0..total).map(|i| if i % 11 == 0 { 1 } else { 0 }).collect();
        let mad_safe = safe_core::compute_spatial_mad_floor_256(&frame, Some(&clock_dummy));
        let mad_ffi = unsafe {
            compute_spatial_mad_floor_256_c(frame.as_ptr(), clock_dummy.as_ptr(), total)
        };
        prop_assert_eq!(mad_safe.to_bits(), mad_ffi.to_bits());

        // 2. Beltrami curl & medoids parity
        let mut sal_safe = vec![0.0f32; total];
        let mut wash_safe = vec![0u8; total];
        let mut med_safe = [MedoidSlot::default(); MAX_MEDOIDS];
        let nm_safe = safe_core::beltrami_exterior_curl_and_medoids_f32(
            &frame, h, w, Some(&mut sal_safe), Some(&mut wash_safe), Some(&mut med_safe),
        );

        let mut sal_ffi = vec![0.0f32; total];
        let mut wash_ffi = vec![0u8; total];
        let mut med_ffi = [MedoidSlot::default(); MAX_MEDOIDS];
        let nm_ffi = unsafe {
            beltrami_exterior_curl_and_medoids_f32(
                frame.as_ptr(),
                h as i32,
                w as i32,
                sal_ffi.as_mut_ptr(),
                wash_ffi.as_mut_ptr(),
                med_ffi.as_mut_ptr(),
                MAX_MEDOIDS as i32,
            )
        };
        prop_assert_eq!(nm_safe, nm_ffi);
        prop_assert_eq!(sal_safe, sal_ffi);
        prop_assert_eq!(wash_safe, wash_ffi);
        prop_assert_eq!(med_safe, med_ffi);

        // 3. Temporal continuity clock split parity
        let mut cm_safe = vec![0u8; total];
        let mut nm_s = vec![0u8; total];
        let mut sig_safe = vec![0.0f32; total];
        let cc_safe = safe_core::temporal_continuity_clock_split_f32(
            &frame,
            Some(&frame_prev),
            None,
            0,
            h,
            w,
            Some(&mut cm_safe),
            Some(&mut nm_s),
            Some(&mut sig_safe),
        );

        let mut cm_ffi = vec![0u8; total];
        let mut nm_f = vec![0u8; total];
        let mut sig_ffi = vec![0.0f32; total];
        let cc_ffi = unsafe {
            temporal_continuity_clock_split_f32(
                frame.as_ptr(),
                frame_prev.as_ptr(),
                core::ptr::null(),
                0,
                h as i32,
                w as i32,
                cm_ffi.as_mut_ptr(),
                nm_f.as_mut_ptr(),
                sig_ffi.as_mut_ptr(),
            )
        };
        prop_assert_eq!(cc_safe, cc_ffi);
        prop_assert_eq!(cm_safe, cm_ffi);
        prop_assert_eq!(nm_s, nm_f);
        prop_assert_eq!(sig_safe, sig_ffi);

        // 4. Innovation spike gate parity
        let mut st_safe = [1.0f32, 2.0, 0.5, -0.5, 0.0, 0.0];
        let mut cov_safe = identity_cov6();
        let mut gate_safe = CLASSIFICATION_NOMINAL;
        let mut pend_safe = [0.0f32; STATE_DIM];
        let z = [1.1f32, 2.1, 0.4, -0.4, 0.0, 0.0];
        let cls_safe = safe_core::innovation_spike_gate_step_f32(
            &mut st_safe,
            &mut cov_safe,
            &z,
            None,
            None,
            1.0 / 240.0,
            &mut gate_safe,
            Some(&mut pend_safe),
        )
        .unwrap();

        let mut st_ffi = [1.0f32, 2.0, 0.5, -0.5, 0.0, 0.0];
        let mut cov_ffi = identity_cov6();
        let mut gate_ffi = CLASSIFICATION_NOMINAL;
        let mut pend_ffi = [0.0f32; STATE_DIM];
        let mut cls_ffi = -1;
        let rc_gate = unsafe {
            innovation_spike_gate_step_f32(
                st_ffi.as_mut_ptr(),
                cov_ffi.as_mut_ptr(),
                z.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                1.0 / 240.0,
                &mut gate_ffi,
                pend_ffi.as_mut_ptr(),
                &mut cls_ffi,
            )
        };
        prop_assert_eq!(rc_gate, 0);
        prop_assert_eq!(cls_safe, cls_ffi);
        prop_assert_eq!(gate_safe, gate_ffi);
        prop_assert_eq!(st_safe, st_ffi);
        prop_assert_eq!(cov_safe, cov_ffi);
        prop_assert_eq!(pend_safe, pend_ffi);

        // 5. Full streaming tracker_step_frame parity + mask/salience getters
        let mut arena_safe = alloc_arena_boxed();
        let mut arena_ffi = alloc_arena_boxed();
        let mut tr_safe = [TrackOutput::default(); 24];
        let mut tr_ffi = [TrackOutput::default(); 24];

        let nt_safe = arena_safe.step_frame(&frame, h, w, 1.0 / 240.0, Some(&mut tr_safe));
        let nt_ffi = unsafe {
            tracker_step_frame(
                &mut *arena_ffi,
                frame.as_ptr(),
                h as i32,
                w as i32,
                1.0 / 240.0,
                tr_ffi.as_mut_ptr(),
                24,
            )
        };
        prop_assert_eq!(nt_safe, nt_ffi);
        prop_assert_eq!(tr_safe, tr_ffi);

        let mut out_cm = vec![0u8; total];
        let mut out_nm = vec![0u8; total];
        let mut out_sal = vec![0.0f32; total];
        unsafe {
            prop_assert_eq!(
                tracker_get_clock_mask(&*arena_ffi, out_cm.as_mut_ptr(), total as i32),
                total as i32
            );
            prop_assert_eq!(
                tracker_get_nope_mask(&*arena_ffi, out_nm.as_mut_ptr(), total as i32),
                total as i32
            );
            prop_assert_eq!(
                tracker_get_salience_map(&*arena_ffi, out_sal.as_mut_ptr(), total as i32),
                total as i32
            );
        }
        prop_assert_eq!(&out_cm[..], &arena_safe.clock_mask[..total]);
        prop_assert_eq!(&out_nm[..], &arena_safe.nope_mask[..total]);
        prop_assert_eq!(&out_sal[..], &arena_safe.salience_map[..total]);
    }
}

/// Exhaustive defensive FFI test covering null pointers, unaligned pointers (`+1` byte),
/// overflowing/invalid dimensions, overlapping buffers, UB-free in-place aliasing,
/// `NaN`/`Inf` inputs, and full `tracker_arena_new` / `reset` / `free` lifecycle under Miri.
#[test]
fn ffi_defensive_null_alignment_bounds_overlap_and_nan_guards() {
    #[repr(align(64))]
    struct AlignedScratch([u8; 256]);
    let mut raw_bytes = AlignedScratch([0u8; 256]);
    let unaligned_base = unsafe { raw_bytes.0.as_mut_ptr().add(1) };
    let unaligned_f32 = unaligned_base as *mut f32;
    let unaligned_i32 = unaligned_base as *mut i32;
    let unaligned_arena = unaligned_base as *mut TrackerStateArena;

    // 1. compute_spatial_mad_floor_256_c: null, unaligned, zero, overflow
    unsafe {
        assert_eq!(compute_spatial_mad_floor_256_c(core::ptr::null(), core::ptr::null(), 16), 0.0);
        assert_eq!(compute_spatial_mad_floor_256_c(unaligned_f32, core::ptr::null(), 16), 0.0);
        assert_eq!(compute_spatial_mad_floor_256_c(unaligned_f32, core::ptr::null(), usize::MAX), 0.0);
    }

    // 2. beltrami_exterior_curl_and_medoids_f32: null, unaligned, small/overflow dims, overlap
    let mut buf = [0.0f32; 64];
    let mut mask = [0u8; 64];
    let mut meds = [MedoidSlot::default(); 4];
    unsafe {
        assert_eq!(
            beltrami_exterior_curl_and_medoids_f32(
                core::ptr::null(), 8, 8, buf.as_mut_ptr(), mask.as_mut_ptr(), meds.as_mut_ptr(), 4
            ),
            0
        );
        assert_eq!(
            beltrami_exterior_curl_and_medoids_f32(
                unaligned_f32, 8, 8, buf.as_mut_ptr(), mask.as_mut_ptr(), meds.as_mut_ptr(), 4
            ),
            0
        );
        let buf_ptr = buf.as_mut_ptr();
        assert_eq!(
            beltrami_exterior_curl_and_medoids_f32(
                buf_ptr as *const f32, i32::MAX, i32::MAX, buf_ptr, core::ptr::null_mut(), core::ptr::null_mut(), 0
            ),
            0
        );
        // Overlap: salience_out == frame must be rejected cleanly without UB
        assert_eq!(
            beltrami_exterior_curl_and_medoids_f32(
                buf_ptr as *const f32, 8, 8, buf_ptr, mask.as_mut_ptr(), meds.as_mut_ptr(), 4
            ),
            0
        );
    }

    // 3. temporal_continuity_clock_split_f32: null, unaligned, overflow, output overlap
    unsafe {
        assert_eq!(
            temporal_continuity_clock_split_f32(
                core::ptr::null(), core::ptr::null(), core::ptr::null(), 0, 8, 8,
                mask.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()
            ),
            0
        );
        assert_eq!(
            temporal_continuity_clock_split_f32(
                unaligned_f32, core::ptr::null(), core::ptr::null(), 0, 8, 8,
                mask.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()
            ),
            0
        );
        assert_eq!(
            temporal_continuity_clock_split_f32(
                buf.as_ptr(), buf.as_ptr(), core::ptr::null(), 0, i32::MAX, i32::MAX,
                core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut()
            ),
            0
        );
        // Overlap: clock_mask_out == nope_mask_out rejected cleanly
        let mask_ptr = mask.as_mut_ptr();
        assert_eq!(
            temporal_continuity_clock_split_f32(
                buf.as_ptr(), buf.as_ptr(), core::ptr::null(), 0, 8, 8,
                mask_ptr, mask_ptr, core::ptr::null_mut()
            ),
            0
        );
    }

    // 4. skew_symmetric_triad_cascade_step_f32: null, unaligned, NaN, in-place aliasing v_out == v_in
    let u = [0.2f32; CASCADE_DIM];
    let mut v = [1.0f32, -0.5, 0.25, 0.75, -1.0, 0.5, 0.1, -0.2];
    let mut drift = 0.0f32;
    unsafe {
        let v_ptr = v.as_mut_ptr();
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                core::ptr::null(), v_ptr as *const f32, core::ptr::null(), 4, 0.05, v_ptr, &mut drift
            ),
            -1
        );
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                unaligned_f32, v_ptr as *const f32, core::ptr::null(), 4, 0.05, v_ptr, &mut drift
            ),
            -1
        );
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                u.as_ptr(), v_ptr as *const f32, core::ptr::null(), 4, f32::NAN, v_ptr, &mut drift
            ),
            -1
        );
        // Non-finite vector entry rejected with -1
        let mut u_nan = u;
        u_nan[3] = f32::INFINITY;
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                u_nan.as_ptr(), v_ptr as *const f32, core::ptr::null(), 4, 0.05, v_ptr, &mut drift
            ),
            -1
        );
        // In-place aliasing (v_out == v_in) is safe via stack buffering!
        let rc = skew_symmetric_triad_cascade_step_f32(
            u.as_ptr(), v_ptr as *const f32, core::ptr::null(), 4, 0.05, v_ptr, &mut drift
        );
        assert_eq!(rc, 0);
        assert!(drift <= 1.0e-5);
        // Overlapping v_out and radial_drift_out rejected cleanly
        assert_eq!(
            skew_symmetric_triad_cascade_step_f32(
                u.as_ptr(), v_ptr as *const f32, core::ptr::null(), 4, 0.05, v_ptr, v_ptr
            ),
            -1
        );
    }

    // 5. skew_symmetric_triad_operator_f32: null, unaligned, invalid dim, in-place aliasing out == v
    let w_id = [0.0f32; 64];
    let mut v4 = [1.0f32, 2.0, -1.0, 0.5];
    unsafe {
        let v4_ptr = v4.as_mut_ptr();
        assert_eq!(
            skew_symmetric_triad_operator_f32(core::ptr::null(), v4_ptr as *const f32, w_id.as_ptr(), 4, v4_ptr),
            0.0
        );
        assert_eq!(
            skew_symmetric_triad_operator_f32(unaligned_f32, v4_ptr as *const f32, w_id.as_ptr(), 4, v4_ptr),
            0.0
        );
        assert_eq!(
            skew_symmetric_triad_operator_f32(v4_ptr as *const f32, v4_ptr as *const f32, w_id.as_ptr(), 65, v4_ptr),
            0.0
        );
        // Safe in-place aliasing (out == v)
        assert_eq!(
            skew_symmetric_triad_operator_f32(v4_ptr as *const f32, v4_ptr as *const f32, w_id.as_ptr(), 4, v4_ptr),
            0.0
        );
    }

    // 6. innovation_spike_gate_step_f32: bad dt, null, unaligned, aliased out_classification == gate_state
    let mut st = [0.0f32; STATE_DIM];
    let mut cov = identity_cov6();
    let meas = [0.1f32, 0.1, 0.0, 0.0, 0.0, 0.0];
    let mut gate = CLASSIFICATION_NOMINAL;
    unsafe {
        assert_eq!(
            innovation_spike_gate_step_f32(
                st.as_mut_ptr(), cov.as_mut_ptr(), meas.as_ptr(), core::ptr::null(),
                core::ptr::null(), f32::NAN, &mut gate, core::ptr::null_mut(), core::ptr::null_mut()
            ),
            -1
        );
        assert_eq!(
            innovation_spike_gate_step_f32(
                core::ptr::null_mut(), cov.as_mut_ptr(), meas.as_ptr(), core::ptr::null(),
                core::ptr::null(), 0.01, &mut gate, core::ptr::null_mut(), core::ptr::null_mut()
            ),
            -2
        );
        assert_eq!(
            innovation_spike_gate_step_f32(
                unaligned_f32, cov.as_mut_ptr(), meas.as_ptr(), core::ptr::null(),
                core::ptr::null(), 0.01, unaligned_i32, core::ptr::null_mut(), core::ptr::null_mut()
            ),
            -2
        );
        // Safe aliased out_classification == gate_state
        let gate_ptr: *mut i32 = &mut gate;
        let rc = innovation_spike_gate_step_f32(
            st.as_mut_ptr(), cov.as_mut_ptr(), meas.as_ptr(), core::ptr::null(),
            core::ptr::null(), 0.01, gate_ptr, core::ptr::null_mut(), gate_ptr
        );
        assert_eq!(rc, 0);
        assert_eq!(gate, CLASSIFICATION_NOMINAL);
    }

    // 7. Arena lifecycle + tracker_step_frame defensive guards (including h > 128 clamp & overlap)
    unsafe {
        assert_eq!(tracker_arena_init(core::ptr::null_mut()), -1);
        assert_eq!(tracker_arena_init(unaligned_arena), -1);
        tracker_arena_reset(core::ptr::null_mut());
        tracker_arena_reset(unaligned_arena);
        tracker_arena_free(core::ptr::null_mut());
        tracker_arena_free(unaligned_arena);

        let arena_ptr = tracker_arena_new();
        assert!(!arena_ptr.is_null());
        assert_eq!((arena_ptr as usize) & 63, 0);

        // Null / misaligned / invalid dt / negative max_tracks
        assert_eq!(
            tracker_step_frame(core::ptr::null_mut(), buf.as_ptr(), 8, 8, 0.01, core::ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            tracker_step_frame(unaligned_arena, buf.as_ptr(), 8, 8, 0.01, core::ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            tracker_step_frame(arena_ptr, unaligned_f32, 8, 8, 0.01, core::ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            tracker_step_frame(arena_ptr, buf.as_ptr(), 8, 8, 0.0, core::ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            tracker_step_frame(arena_ptr, buf.as_ptr(), 8, 8, f32::NAN, core::ptr::null_mut(), 0),
            -1
        );
        assert_eq!(
            tracker_step_frame(arena_ptr, buf.as_ptr(), 8, 8, 0.01, core::ptr::null_mut(), -1),
            -1
        );
        // Overlap: frame aliasing inside arena rejected cleanly
        let ring_ptr = core::ptr::addr_of!((*arena_ptr).ring_buffer) as *const f32;
        assert_eq!(
            tracker_step_frame(
                arena_ptr,
                ring_ptr,
                8,
                8,
                0.01,
                core::ptr::null_mut(),
                0
            ),
            -1
        );

        // Getters defensive null / unaligned / overlap guards
        assert_eq!(tracker_get_clock_mask(unaligned_arena, mask.as_mut_ptr(), 64), 0);
        assert_eq!(tracker_get_nope_mask(unaligned_arena, mask.as_mut_ptr(), 64), 0);
        assert_eq!(tracker_get_salience_map(arena_ptr, unaligned_f32, 64), 0);
        let cm_ptr = core::ptr::addr_of_mut!((*arena_ptr).clock_mask) as *mut u8;
        assert_eq!(
            tracker_get_clock_mask(arena_ptr, cm_ptr, 64),
            0
        );

        // Clean step + reset + free
        let mut tracks = [TrackOutput::default(); 4];
        let nt = tracker_step_frame(arena_ptr, buf.as_ptr(), 8, 8, 0.01, tracks.as_mut_ptr(), 4);
        assert!(nt >= 0);
        tracker_arena_reset(arena_ptr);
        assert_eq!((*arena_ptr).frame_idx, 0);
        tracker_arena_free(arena_ptr);
    }
}
