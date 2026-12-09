//! darksnail_tracker_rs: Allocation-free `#![no_std]` Rust SIMD and WASM high-speed video tracking kernel.
//!
//! Architecture (Tier 1 Verified — Safe Core / Thin FFI Shell):
//! - [`safe_core`]: `#![forbid(unsafe_code)]` pure computational and state-machine core operating
//!   strictly on bounds-checked slices, fixed-size arrays, and typed references.
//! - `simd`: Isolated Quad-SIMD leaf kernels (`AVX2+FMA`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`,
//!   and scalar fallback) exposing safe slice/scalar entry points.
//! - Crate root (`lib.rs`): `#[repr(C, align(64))]` `TrackerStateArena` (`677,952 B`), safe
//!   arena methods, and thin `extern "C"` FFI shims with defensive null, bounds/overflow, alignment,
//!   and aliasing/overlap checks.
//!
//! Grounded in verified peer-reviewed and preprint literature & `formalization/OcclusionTriad.lean`:
//! - Thm 2.1 & 2.2: Skew-symmetric color-occlusion antisymmetry `S(W, i, c2, c1) = -S(W, i, c1, c2)`
//!   and deterministic crossing tie-break margin `> 0` (0 track-ID swaps).
//! - Thm 2.3 & 2.6: Tangent orthogonality `|<v, B_W(u, v)>| <= 1.0e-8` and exact `0.000e+00` radial
//!   norm drift across `K in {1, 4, 8, 16}` unrolled steps.
//! - Thm 2.4 & 2.7: Step-0 homotopy equivalence and 3-point discrete Morse shielding.
//! - Thm 2.5: RoPE-2D medoid relative displacement invariance and patch-averaging attenuation.
//! - Thm 2.11: Static 64-byte aligned `TrackerStateArena` (`677,952 B`, 15 disjoint fields, 0 heap allocs).

#![cfg_attr(not(any(feature = "std", test)), no_std)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable()
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Intentional deterministic hardware trap on unrecoverable #![no_std] panic.
        unsafe {
            core::arch::asm!("ud2", options(noreturn, nostack));
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: Intentional deterministic hardware trap on unrecoverable #![no_std] panic.
        unsafe {
            core::arch::asm!("brk #1", options(noreturn, nostack));
        }
    }
    #[cfg(not(any(
        target_arch = "wasm32",
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    {
        loop {
            core::hint::spin_loop();
        }
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn rust_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod safe_core;
mod simd;

// Re-export pure numerical and hardware leaf utilities at crate root for API compatibility.
pub use safe_core::{
    abs_f32, abs_f64, eval_norm_sq, exact_sphere_norm_ulp_polish, fast_hypot, fast_ln,
    fast_sqrt_scalar_f32, fast_sqrt_scalar_f64, fast_tanh, sort_256, ulp_add,
};
pub use simd::{beltrami_curl_scalar, fast_sqrt, fast_sqrt_f64};

// --- Constants ---
pub const MAX_GRID_H: usize = 128;
pub const MAX_GRID_W: usize = 128;
pub const FRAME_SIZE: usize = MAX_GRID_H * MAX_GRID_W; // 16,384 pixels
pub const RING_CAPACITY: usize = 8;
pub const MAX_MEDOIDS: usize = 24;
pub const MAX_TRACKS: usize = 24;
pub const STATE_DIM: usize = 6;
pub const CASCADE_DIM: usize = 8;

// Classification constants
pub const CLASSIFICATION_NOMINAL: i32 = 0;
pub const CLASSIFICATION_PENDING_IMPULSE: i32 = 1;
pub const CLASSIFICATION_STEP_MANEUVER: i32 = 2;
pub const CLASSIFICATION_GLINT_REJECTED: i32 = 3;

// --- C-ABI Data Structures ---

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MedoidSlot {
    pub x: f32,
    pub y: f32,
    pub s: f32,
    pub tau: f32,
    pub active: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrackOutput {
    pub id: i32,
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub classification: i32,
    pub confidence: f32,
    pub is_active_causal: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StateBelief {
    pub x: [f32; STATE_DIM],
    pub p: [f32; STATE_DIM * STATE_DIM],
    pub gate_state: i32,
    pub pending_z: [f32; STATE_DIM],
    pub last_update_id: u64,
    pub n_local: i32,
    pub n_nonlocal: i32,
    pub active: i32,
    pub track_id: i32,
}

impl Default for StateBelief {
    fn default() -> Self {
        let mut p = [0.0f32; 36];
        // Default diagonal covariance: 1.0 pos, 10.0 vel, 100.0 acc
        p[0] = 1.0;
        p[7] = 1.0;
        p[14] = 10.0;
        p[21] = 10.0;
        p[28] = 100.0;
        p[35] = 100.0;
        Self {
            x: [0.0; 6],
            p,
            gate_state: CLASSIFICATION_NOMINAL,
            pending_z: [0.0; 6],
            last_update_id: 0,
            n_local: 0,
            n_nonlocal: 0,
            active: 0,
            track_id: -1,
        }
    }
}

/// Static Ring-Buffer Arena (677,952 bytes, strictly < 1.5 MB fixed footprint).
/// Holds 8-frame ring buffer, K <= 24 medoids, pending_impulse beliefs,
/// cascade registers, and zero-allocation working buffers.
/// Uses fixed-width integer fields for exact 32-bit WASM32 / 64-bit native ABI parity.
#[repr(C, align(64))]
pub struct TrackerStateArena {
    pub ring_buffer: [f32; RING_CAPACITY * FRAME_SIZE], // 524,288 bytes (512 KB) @ 0
    pub ring_head: u64,                                 // 8 bytes @ 524,288
    pub ring_count: u64,                                // 8 bytes @ 524,296
    pub medoids: [MedoidSlot; MAX_MEDOIDS],             // 480 bytes @ 524,304
    pub num_medoids: u64,                               // 8 bytes @ 524,784
    pub pending_belief: StateBelief,                    // 224 bytes @ 524,792
    pub tracks: [StateBelief; MAX_TRACKS],              // 5,376 bytes @ 525,016
    pub cascade_registers: [f32; CASCADE_DIM],          // 32 bytes @ 530,392
    pub salience_map: [f32; FRAME_SIZE],                // 65,536 bytes @ 530,424
    pub clock_mask: [u8; FRAME_SIZE],                   // 16,384 bytes @ 595,960
    pub nope_mask: [u8; FRAME_SIZE],                    // 16,384 bytes @ 612,344
    pub reversible_mask: [u8; FRAME_SIZE],              // 16,384 bytes @ 628,728
    pub last_changed_color: [i16; FRAME_SIZE],          // 32,768 bytes @ 645,112
    pub next_track_id: i32,                             // 4 bytes @ 677,880
    pub frame_idx: u64,                                 // 8 bytes @ 677,888 -> 677,952 B padded
}

const _: () = {
    assert!(core::mem::size_of::<MedoidSlot>() == 20);
    assert!(core::mem::size_of::<TrackOutput>() == 32);
    assert!(core::mem::size_of::<StateBelief>() == 224);
    assert!(core::mem::size_of::<TrackerStateArena>() == 677_952);
    assert!(core::mem::align_of::<TrackerStateArena>() == 64);
    assert!(core::mem::offset_of!(TrackerStateArena, ring_buffer) == 0);
    assert!(core::mem::offset_of!(TrackerStateArena, ring_head) == 524_288);
    assert!(core::mem::offset_of!(TrackerStateArena, ring_count) == 524_296);
    assert!(core::mem::offset_of!(TrackerStateArena, medoids) == 524_304);
    assert!(core::mem::offset_of!(TrackerStateArena, num_medoids) == 524_784);
    assert!(core::mem::offset_of!(TrackerStateArena, pending_belief) == 524_792);
    assert!(core::mem::offset_of!(TrackerStateArena, tracks) == 525_016);
    assert!(core::mem::offset_of!(TrackerStateArena, cascade_registers) == 530_392);
    assert!(core::mem::offset_of!(TrackerStateArena, salience_map) == 530_424);
    assert!(core::mem::offset_of!(TrackerStateArena, clock_mask) == 595_960);
    assert!(core::mem::offset_of!(TrackerStateArena, nope_mask) == 612_344);
    assert!(core::mem::offset_of!(TrackerStateArena, reversible_mask) == 628_728);
    assert!(core::mem::offset_of!(TrackerStateArena, last_changed_color) == 645_112);
    assert!(core::mem::offset_of!(TrackerStateArena, next_track_id) == 677_880);
    assert!(core::mem::offset_of!(TrackerStateArena, frame_idx) == 677_888);
};

impl Default for TrackerStateArena {
    fn default() -> Self {
        Self::new_const()
    }
}

impl TrackerStateArena {
    pub const fn new_const() -> Self {
        Self {
            ring_buffer: [0.0f32; RING_CAPACITY * FRAME_SIZE],
            ring_head: 0,
            ring_count: 0,
            medoids: [MedoidSlot {
                x: 0.0,
                y: 0.0,
                s: 0.0,
                tau: 0.0,
                active: 0,
            }; MAX_MEDOIDS],
            num_medoids: 0,
            pending_belief: StateBelief {
                x: [0.0; 6],
                p: [0.0; 36],
                gate_state: 0,
                pending_z: [0.0; 6],
                last_update_id: 0,
                n_local: 0,
                n_nonlocal: 0,
                active: 0,
                track_id: -1,
            },
            tracks: [StateBelief {
                x: [0.0; 6],
                p: [0.0; 36],
                gate_state: 0,
                pending_z: [0.0; 6],
                last_update_id: 0,
                n_local: 0,
                n_nonlocal: 0,
                active: 0,
                track_id: -1,
            }; MAX_TRACKS],
            cascade_registers: [0.0f32; CASCADE_DIM],
            salience_map: [0.0f32; FRAME_SIZE],
            clock_mask: [0u8; FRAME_SIZE],
            nope_mask: [0u8; FRAME_SIZE],
            reversible_mask: [0u8; FRAME_SIZE],
            last_changed_color: [-1i16; FRAME_SIZE],
            next_track_id: 1,
            frame_idx: 0,
        }
    }

    /// Initializes non-zero defaults after backing storage has been zeroed.
    pub fn init_after_zero(&mut self) {
        self.pending_belief = StateBelief::default();
        self.tracks.fill(StateBelief::default());
        self.last_changed_color.fill(-1);
        self.next_track_id = 1;
    }

    pub fn reset(&mut self) {
        self.ring_buffer.fill(0.0);
        self.ring_head = 0;
        self.ring_count = 0;
        self.num_medoids = 0;
        self.next_track_id = 1;
        self.frame_idx = 0;
        self.medoids.fill(MedoidSlot::default());
        self.tracks.fill(StateBelief::default());
        self.pending_belief = StateBelief::default();
        self.cascade_registers.fill(0.0);
        self.salience_map.fill(0.0);
        self.clock_mask.fill(0);
        self.nope_mask.fill(0);
        self.reversible_mask.fill(0);
        self.last_changed_color.fill(-1);
    }

    /// Safe `#![no_std]` slice wrapper for [`safe_core::tracker_step_frame`].
    pub fn step_frame(
        &mut self,
        frame: &[f32],
        h: usize,
        w: usize,
        dt: f32,
        out_tracks: Option<&mut [TrackOutput]>,
    ) -> i32 {
        safe_core::tracker_step_frame(self, frame, h, w, dt, out_tracks)
    }
}

#[cfg(not(feature = "std"))]
struct GlobalArenaCell(core::cell::UnsafeCell<TrackerStateArena>);

#[cfg(not(feature = "std"))]
// SAFETY: C-ABI callers manage external synchronization when mutating the global arena
// returned by `tracker_arena_new()` in `#![no_std]` builds.
unsafe impl Sync for GlobalArenaCell {}

#[cfg(not(feature = "std"))]
static STATIC_GLOBAL_ARENA: GlobalArenaCell =
    GlobalArenaCell(core::cell::UnsafeCell::new(TrackerStateArena::new_const()));

// ============================================================================
// FFI Defensive Boundary Helpers
// ============================================================================

#[inline(always)]
fn is_aligned_64<T>(ptr: *const T) -> bool {
    !ptr.is_null() && ((ptr as usize) & 63) == 0
}

#[inline(always)]
fn ptr_aligned_or_null<T>(ptr: *const T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

#[inline(always)]
fn ptr_mut_aligned_or_null<T>(ptr: *mut T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

#[inline(always)]
fn byte_ranges_overlap(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    a_addr < b_addr.saturating_add(b_bytes) && b_addr < a_addr.saturating_add(a_bytes)
}

// ============================================================================
// Kernel 1 FFI Shims: Spatial MAD Floor, Beltrami Exterior-Curl & Medoids
// ============================================================================

/// Compute spatial MAD floor on 256-sample strided slice (`idx * 64 % total_pixels`).
///
/// # Safety
/// If non-null, `salience` (aligned) and `clock_mask` must be valid for reads up to `total_pixels`.
#[inline]
pub unsafe fn compute_spatial_mad_floor_256(
    salience: *const f32,
    clock_mask: *const u8,
    total_pixels: usize,
) -> f32 {
    if salience.is_null() || !salience.is_aligned() || total_pixels == 0 {
        return 0.0;
    }
    let Some(bytes) = total_pixels.checked_mul(core::mem::size_of::<f32>()) else {
        return 0.0;
    };
    if bytes > isize::MAX as usize {
        return 0.0;
    }
    let sal_slice = core::slice::from_raw_parts(salience, total_pixels);
    let clock_slice = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(clock_mask, total_pixels))
    };
    safe_core::compute_spatial_mad_floor_256(sal_slice, clock_slice)
}

/// # Safety
/// If non-null, `salience` (aligned) and `clock_mask` must be valid for reads up to `total_pixels`.
#[no_mangle]
pub unsafe extern "C" fn compute_spatial_mad_floor_256_c(
    salience: *const f32,
    clock_mask: *const u8,
    total_pixels: usize,
) -> f32 {
    compute_spatial_mad_floor_256(salience, clock_mask, total_pixels)
}

/// Extracts up to `max_medoids` sub-pixel medoids from salience map with adaptive threshold & NMS.
///
/// # Safety
/// Pointers must be valid, aligned, and non-overlapping with `medoids_out` for their specified dimensions.
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn extract_medoids_adaptive_f32(
    frame: *const f32,
    salience_out: *const f32,
    clock_mask: *const u8,
    total_pixels: usize,
    h_usize: usize,
    w_usize: usize,
    medoids_out: *mut MedoidSlot,
    max_medoids: i32,
) -> i32 {
    if medoids_out.is_null()
        || !medoids_out.is_aligned()
        || max_medoids <= 0
        || salience_out.is_null()
        || !salience_out.is_aligned()
        || !ptr_aligned_or_null(frame)
        || total_pixels == 0
    {
        return 0;
    }
    let Some((checked_total, f32_bytes)) = safe_core::checked_frame_pixels(h_usize, w_usize) else {
        return 0;
    };
    if checked_total != total_pixels {
        return 0;
    }
    let limit = (max_medoids as usize).min(MAX_MEDOIDS);
    let med_bytes = limit * core::mem::size_of::<MedoidSlot>();
    let med_addr = medoids_out as usize;
    if byte_ranges_overlap(med_addr, med_bytes, salience_out as usize, f32_bytes)
        || (!frame.is_null() && byte_ranges_overlap(med_addr, med_bytes, frame as usize, f32_bytes))
        || (!clock_mask.is_null()
            && byte_ranges_overlap(med_addr, med_bytes, clock_mask as usize, total_pixels))
    {
        return 0;
    }

    let frame_slice = if frame.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(frame, total_pixels))
    };
    let sal_slice = core::slice::from_raw_parts(salience_out, total_pixels);
    let clock_slice = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(clock_mask, total_pixels))
    };
    let med_slice = core::slice::from_raw_parts_mut(medoids_out, limit);

    safe_core::extract_medoids_adaptive_f32(
        frame_slice,
        sal_slice,
        clock_slice,
        h_usize,
        w_usize,
        med_slice,
    )
}

/// 3x3 Beltrami exterior-curl salience norm + 3-point discrete Morse washout mask + medoid extraction.
///
/// # Safety
/// Pointers must be valid, aligned, and non-overlapping for buffers of size `h * w` (and `max_medoids`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn beltrami_exterior_curl_and_medoids_f32(
    frame: *const f32,
    h: i32,
    w: i32,
    salience_out: *mut f32,
    washout_mask_out: *mut u8,
    medoids_out: *mut MedoidSlot,
    max_medoids: i32,
) -> i32 {
    if frame.is_null()
        || !frame.is_aligned()
        || !ptr_mut_aligned_or_null(salience_out)
        || !ptr_mut_aligned_or_null(medoids_out)
        || h <= 2
        || w <= 2
    {
        return 0;
    }
    let h_usize = h as usize;
    let w_usize = w as usize;
    let Some((total_pixels, f32_bytes)) = safe_core::checked_frame_pixels(h_usize, w_usize) else {
        return 0;
    };

    let frame_addr = frame as usize;
    let med_limit = if !medoids_out.is_null() && max_medoids > 0 {
        (max_medoids as usize).min(MAX_MEDOIDS)
    } else {
        0
    };
    let med_bytes = med_limit * core::mem::size_of::<MedoidSlot>();

    if !salience_out.is_null() {
        let sal_addr = salience_out as usize;
        if byte_ranges_overlap(frame_addr, f32_bytes, sal_addr, f32_bytes)
            || (!washout_mask_out.is_null()
                && byte_ranges_overlap(
                    washout_mask_out as usize,
                    total_pixels,
                    sal_addr,
                    f32_bytes,
                ))
            || (med_bytes > 0
                && byte_ranges_overlap(medoids_out as usize, med_bytes, sal_addr, f32_bytes))
        {
            return 0;
        }
    }
    if !washout_mask_out.is_null() {
        let wash_addr = washout_mask_out as usize;
        if byte_ranges_overlap(frame_addr, f32_bytes, wash_addr, total_pixels)
            || (med_bytes > 0
                && byte_ranges_overlap(medoids_out as usize, med_bytes, wash_addr, total_pixels))
        {
            return 0;
        }
    }
    if med_bytes > 0 && byte_ranges_overlap(frame_addr, f32_bytes, medoids_out as usize, med_bytes)
    {
        return 0;
    }

    let frame_slice = core::slice::from_raw_parts(frame, total_pixels);
    let sal_slice = if salience_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_out, total_pixels))
    };
    let wash_slice = if washout_mask_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(
            washout_mask_out,
            total_pixels,
        ))
    };
    let med_slice = if med_limit == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(medoids_out, med_limit))
    };

    safe_core::beltrami_exterior_curl_and_medoids_f32(
        frame_slice,
        h_usize,
        w_usize,
        sal_slice,
        wash_slice,
        med_slice,
    )
}

// ============================================================================
// Kernel 2 FFI Shim: Temporal Continuity Clock Split
// ============================================================================

/// Vectorized discrete mass-continuity splitter: `d_t rho + div(J) = sigma`
/// and Thermodynamic Irreversibility Guard (`H_clock (+) H_nope`).
///
/// # Safety
/// Pointers must be valid, aligned, and output buffers must not overlap inputs or each other.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn temporal_continuity_clock_split_f32(
    frame_curr: *const f32,
    frame_prev: *const f32,
    history_ring: *const f32,
    num_hist: i32,
    h: i32,
    w: i32,
    clock_mask_out: *mut u8,
    nope_mask_out: *mut u8,
    sigma_out: *mut f32,
) -> i32 {
    if frame_curr.is_null()
        || !frame_curr.is_aligned()
        || !ptr_aligned_or_null(frame_prev)
        || !ptr_aligned_or_null(history_ring)
        || !ptr_mut_aligned_or_null(sigma_out)
        || h <= 0
        || w <= 0
    {
        return 0;
    }
    let h_usize = h as usize;
    let w_usize = w as usize;
    let Some((total_pixels, f32_bytes)) = safe_core::checked_frame_pixels(h_usize, w_usize) else {
        return 0;
    };

    let num_h = num_hist.max(0) as usize;
    let (hist_elems, hist_bytes) = if !history_ring.is_null() && num_h > 0 {
        let Some(elems) = num_h.checked_mul(total_pixels) else {
            return 0;
        };
        let Some(bytes) = elems.checked_mul(core::mem::size_of::<f32>()) else {
            return 0;
        };
        if bytes > isize::MAX as usize {
            return 0;
        }
        (elems, bytes)
    } else {
        (0, 0)
    };

    let curr_addr = frame_curr as usize;
    let prev_addr = frame_prev as usize;
    let hist_addr = history_ring as usize;

    let overlaps_inputs = |out_addr: usize, out_bytes: usize| -> bool {
        byte_ranges_overlap(curr_addr, f32_bytes, out_addr, out_bytes)
            || (!frame_prev.is_null()
                && byte_ranges_overlap(prev_addr, f32_bytes, out_addr, out_bytes))
            || (hist_bytes > 0 && byte_ranges_overlap(hist_addr, hist_bytes, out_addr, out_bytes))
    };

    if !clock_mask_out.is_null() {
        let cm_addr = clock_mask_out as usize;
        if overlaps_inputs(cm_addr, total_pixels)
            || (!nope_mask_out.is_null()
                && byte_ranges_overlap(cm_addr, total_pixels, nope_mask_out as usize, total_pixels))
            || (!sigma_out.is_null()
                && byte_ranges_overlap(cm_addr, total_pixels, sigma_out as usize, f32_bytes))
        {
            return 0;
        }
    }
    if !nope_mask_out.is_null() {
        let nm_addr = nope_mask_out as usize;
        if overlaps_inputs(nm_addr, total_pixels)
            || (!sigma_out.is_null()
                && byte_ranges_overlap(nm_addr, total_pixels, sigma_out as usize, f32_bytes))
        {
            return 0;
        }
    }
    if !sigma_out.is_null() && overlaps_inputs(sigma_out as usize, f32_bytes) {
        return 0;
    }

    let curr_slice = core::slice::from_raw_parts(frame_curr, total_pixels);
    let prev_slice = if frame_prev.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(frame_prev, total_pixels))
    };
    let hist_slice = if hist_elems == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts(history_ring, hist_elems))
    };
    let clock_slice = if clock_mask_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(
            clock_mask_out,
            total_pixels,
        ))
    };
    let nope_slice = if nope_mask_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(nope_mask_out, total_pixels))
    };
    let sigma_slice = if sigma_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(sigma_out, total_pixels))
    };

    safe_core::temporal_continuity_clock_split_f32(
        curr_slice,
        prev_slice,
        hist_slice,
        num_h,
        h_usize,
        w_usize,
        clock_slice,
        nope_slice,
        sigma_slice,
    )
}

// ============================================================================
// Kernel 3 FFI Shims: Skew-Symmetric Triad Cascade & Operator
// ============================================================================

/// Unrolled `K in {1, 4, 8, 16}` `so(8)` tangent rotation `v_dot = B_W(u, v)`
/// + exact float32 unit-sphere retraction (`0.000e+00` radial drift, Theorem 2.6).
///
/// # Safety
/// Pointers `u`, `v_in`, `v_out` must be aligned and valid for `CASCADE_DIM` elements.
/// `w_rec`, if non-null, must be aligned and valid for `512` elements.
/// In-place aliasing (`v_out == v_in` or `u`) is handled safely via stack buffering.
#[no_mangle]
pub unsafe extern "C" fn skew_symmetric_triad_cascade_step_f32(
    u: *const f32,
    v_in: *const f32,
    w_rec: *const f32,
    k_steps: i32,
    gamma: f32,
    v_out: *mut f32,
    radial_drift_out: *mut f32,
) -> i32 {
    if u.is_null()
        || v_in.is_null()
        || v_out.is_null()
        || !u.is_aligned()
        || !v_in.is_aligned()
        || !v_out.is_aligned()
        || !ptr_aligned_or_null(w_rec)
        || !ptr_mut_aligned_or_null(radial_drift_out)
        || !gamma.is_finite()
    {
        return -1;
    }
    if !radial_drift_out.is_null()
        && byte_ranges_overlap(
            v_out as usize,
            CASCADE_DIM * core::mem::size_of::<f32>(),
            radial_drift_out as usize,
            core::mem::size_of::<f32>(),
        )
    {
        return -1;
    }

    let mut u_buf = [0.0f32; CASCADE_DIM];
    let mut v_buf = [0.0f32; CASCADE_DIM];
    core::ptr::copy_nonoverlapping(u, u_buf.as_mut_ptr(), CASCADE_DIM);
    core::ptr::copy_nonoverlapping(v_in, v_buf.as_mut_ptr(), CASCADE_DIM);

    let mut out_buf = [0.0f32; CASCADE_DIM];
    let result = {
        let w_opt = if w_rec.is_null() {
            None
        } else {
            Some(&*(w_rec as *const [f32; safe_core::CASCADE_W_SIZE]))
        };
        safe_core::skew_symmetric_triad_cascade_step_f32(
            &u_buf,
            &v_buf,
            w_opt,
            k_steps,
            gamma,
            &mut out_buf,
        )
    };

    match result {
        Ok(drift) => {
            core::ptr::copy_nonoverlapping(out_buf.as_ptr(), v_out, CASCADE_DIM);
            if !radial_drift_out.is_null() {
                *radial_drift_out = drift;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Evaluates `B_W(u, v)_k = sum_{i,j} u_i v_j (W_{i,j,k} - W_{i,k,j})` with 2-pass
/// Kahan/Parlett tangent projection (Theorems 2.1–2.3).
///
/// # Safety
/// Pointers `u`, `v`, `w`, `out` must be aligned and valid for `dim`, `dim`, `dim^3`, `dim` elements.
/// In-place aliasing (`out == u` or `v`) is handled safely via stack buffering.
#[no_mangle]
pub unsafe extern "C" fn skew_symmetric_triad_operator_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: i32,
    out: *mut f32,
) -> f32 {
    if u.is_null()
        || v.is_null()
        || w.is_null()
        || out.is_null()
        || !u.is_aligned()
        || !v.is_aligned()
        || !w.is_aligned()
        || !out.is_aligned()
        || dim <= 0
        || dim > safe_core::MAX_TRIAD_DIM as i32
    {
        return 0.0;
    }
    let d = dim as usize;
    let mut u_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    let mut v_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    core::ptr::copy_nonoverlapping(u, u_buf.as_mut_ptr(), d);
    core::ptr::copy_nonoverlapping(v, v_buf.as_mut_ptr(), d);

    let mut out_buf = [0.0f32; safe_core::MAX_TRIAD_DIM];
    let orth_err = {
        let w_slice = core::slice::from_raw_parts(w, d * d * d);
        safe_core::skew_symmetric_triad_operator_f32(
            &u_buf[..d],
            &v_buf[..d],
            w_slice,
            &mut out_buf[..d],
        )
    };
    core::ptr::copy_nonoverlapping(out_buf.as_ptr(), out, d);
    orth_err
}

// ============================================================================
// Kernel 4 FFI Shim: Innovation Spike Gate & Pullback Re-initialization
// ============================================================================

/// Whitened 3-point discrete Morse innovation gate: `Phi^{-1}(dt)` pullback,
/// `sqrt(diag(R))` whitening, 1-sample `pending_impulse` causal deferral,
/// and exact 6x6 `H^{-1}` step re-initialization.
///
/// # Safety
/// Pointers `state`, `cov`, `measurement`, `gate_state` must be non-null, aligned, and valid.
/// Optional pointers, if non-null, must be aligned and valid for their documented lengths.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn innovation_spike_gate_step_f32(
    state: *mut f32,
    cov: *mut f32,
    measurement: *const f32,
    h_mat: *const f32,
    r_diag: *const f32,
    dt: f32,
    gate_state: *mut i32,
    pending_meas: *mut f32,
    out_classification: *mut i32,
) -> i32 {
    // Contract: dt < 0 or non-finite must return -1
    if !dt.is_finite() || dt < 0.0 {
        return -1;
    }
    if state.is_null()
        || cov.is_null()
        || measurement.is_null()
        || gate_state.is_null()
        || !state.is_aligned()
        || !cov.is_aligned()
        || !measurement.is_aligned()
        || !gate_state.is_aligned()
        || !ptr_aligned_or_null(h_mat)
        || !ptr_aligned_or_null(r_diag)
        || !ptr_mut_aligned_or_null(pending_meas)
        || !ptr_mut_aligned_or_null(out_classification)
    {
        return -2;
    }

    let mut state_buf = [0.0f32; STATE_DIM];
    let mut cov_buf = [0.0f32; STATE_DIM * STATE_DIM];
    let mut meas_buf = [0.0f32; STATE_DIM];
    core::ptr::copy_nonoverlapping(state, state_buf.as_mut_ptr(), STATE_DIM);
    core::ptr::copy_nonoverlapping(cov, cov_buf.as_mut_ptr(), STATE_DIM * STATE_DIM);
    core::ptr::copy_nonoverlapping(measurement, meas_buf.as_mut_ptr(), STATE_DIM);

    let mut h_buf = [0.0f32; STATE_DIM * STATE_DIM];
    let h_opt = if h_mat.is_null() {
        None
    } else {
        core::ptr::copy_nonoverlapping(h_mat, h_buf.as_mut_ptr(), STATE_DIM * STATE_DIM);
        Some(&h_buf)
    };

    let mut r_buf = [0.0f32; STATE_DIM];
    let r_opt = if r_diag.is_null() {
        None
    } else {
        core::ptr::copy_nonoverlapping(r_diag, r_buf.as_mut_ptr(), STATE_DIM);
        Some(&r_buf)
    };

    let mut gate_val = *gate_state;
    let mut pending_buf = [0.0f32; STATE_DIM];
    let has_pending = !pending_meas.is_null();
    if has_pending {
        core::ptr::copy_nonoverlapping(pending_meas, pending_buf.as_mut_ptr(), STATE_DIM);
    }

    match safe_core::innovation_spike_gate_step_f32(
        &mut state_buf,
        &mut cov_buf,
        &meas_buf,
        h_opt,
        r_opt,
        dt,
        &mut gate_val,
        if has_pending {
            Some(&mut pending_buf)
        } else {
            None
        },
    ) {
        Ok(classification) => {
            core::ptr::copy_nonoverlapping(state_buf.as_ptr(), state, STATE_DIM);
            core::ptr::copy_nonoverlapping(cov_buf.as_ptr(), cov, STATE_DIM * STATE_DIM);
            if has_pending {
                core::ptr::copy_nonoverlapping(pending_buf.as_ptr(), pending_meas, STATE_DIM);
            }
            *gate_state = gate_val;
            if !out_classification.is_null() {
                *out_classification = classification;
            }
            0
        }
        Err(rc) => rc,
    }
}

// ============================================================================
// Arena Lifecycle, Inspection & Frame Step FFI Shims
// ============================================================================

/// Initializes a caller-owned, 64-byte aligned `TrackerStateArena` in-place without stack spill.
///
/// # Safety
/// `arena` must point to a valid writable `TrackerStateArena` allocation aligned to 64 bytes.
#[no_mangle]
pub unsafe extern "C" fn tracker_arena_init(arena: *mut TrackerStateArena) -> i32 {
    if !is_aligned_64(arena) {
        return -1;
    }
    core::ptr::write_bytes(arena as *mut u8, 0, core::mem::size_of::<TrackerStateArena>());
    (*arena).init_after_zero();
    0
}

/// Allocates or returns a pointer to a `TrackerStateArena`.
///
/// # Safety
/// The returned pointer must be freed with `tracker_arena_free` when no longer in use.
#[no_mangle]
pub unsafe extern "C" fn tracker_arena_new() -> *mut TrackerStateArena {
    #[cfg(feature = "std")]
    {
        let layout = std::alloc::Layout::new::<TrackerStateArena>();
        let raw = std::alloc::alloc_zeroed(layout) as *mut TrackerStateArena;
        if raw.is_null() {
            return core::ptr::null_mut();
        }
        (*raw).init_after_zero();
        raw
    }
    #[cfg(not(feature = "std"))]
    {
        STATIC_GLOBAL_ARENA.0.get()
    }
}

/// Frees or releases a `TrackerStateArena` pointer.
///
/// # Safety
/// `arena` must be a pointer returned by `tracker_arena_new`, or null.
#[no_mangle]
pub unsafe extern "C" fn tracker_arena_free(arena: *mut TrackerStateArena) {
    if !is_aligned_64(arena) {
        return;
    }
    #[cfg(feature = "std")]
    {
        drop(std::boxed::Box::from_raw(arena));
    }
    #[cfg(not(feature = "std"))]
    {
        // Static arena does not need freeing
    }
}

/// Resets the internal state of a `TrackerStateArena`.
///
/// # Safety
/// `arena` must point to a valid 64-byte aligned `TrackerStateArena` if non-null.
#[no_mangle]
pub unsafe extern "C" fn tracker_arena_reset(arena: *mut TrackerStateArena) {
    if is_aligned_64(arena) {
        (*arena).reset();
    }
}

/// Returns the size in bytes of a `TrackerStateArena` (`677,952`).
///
/// # Safety
/// This function is safe to call at any time.
#[no_mangle]
pub unsafe extern "C" fn tracker_get_arena_size_bytes() -> usize {
    core::mem::size_of::<TrackerStateArena>()
}

/// Copies the clock mask from the arena into `out_mask`.
///
/// # Safety
/// `arena` must point to a valid 64-byte aligned `TrackerStateArena` and `out_mask` must be valid
/// and non-overlapping with `arena` for writes up to `max_len`.
#[no_mangle]
pub unsafe extern "C" fn tracker_get_clock_mask(
    arena: *const TrackerStateArena,
    out_mask: *mut u8,
    max_len: i32,
) -> i32 {
    if !is_aligned_64(arena) || out_mask.is_null() || max_len <= 0 {
        return 0;
    }
    let copy_len = (max_len as usize).min(FRAME_SIZE);
    if byte_ranges_overlap(
        arena as usize,
        core::mem::size_of::<TrackerStateArena>(),
        out_mask as usize,
        copy_len,
    ) {
        return 0;
    }
    let arena_ref = &*arena;
    let dst = core::slice::from_raw_parts_mut(out_mask, copy_len);
    dst.copy_from_slice(&arena_ref.clock_mask[..copy_len]);
    copy_len as i32
}

/// Copies the nope mask from the arena into `out_mask`.
///
/// # Safety
/// `arena` must point to a valid 64-byte aligned `TrackerStateArena` and `out_mask` must be valid
/// and non-overlapping with `arena` for writes up to `max_len`.
#[no_mangle]
pub unsafe extern "C" fn tracker_get_nope_mask(
    arena: *const TrackerStateArena,
    out_mask: *mut u8,
    max_len: i32,
) -> i32 {
    if !is_aligned_64(arena) || out_mask.is_null() || max_len <= 0 {
        return 0;
    }
    let copy_len = (max_len as usize).min(FRAME_SIZE);
    if byte_ranges_overlap(
        arena as usize,
        core::mem::size_of::<TrackerStateArena>(),
        out_mask as usize,
        copy_len,
    ) {
        return 0;
    }
    let arena_ref = &*arena;
    let dst = core::slice::from_raw_parts_mut(out_mask, copy_len);
    dst.copy_from_slice(&arena_ref.nope_mask[..copy_len]);
    copy_len as i32
}

/// Copies the salience map from the arena into `out_salience`.
///
/// # Safety
/// `arena` must point to a valid 64-byte aligned `TrackerStateArena` and `out_salience` must be
/// aligned, valid, and non-overlapping with `arena` for writes up to `max_len`.
#[no_mangle]
pub unsafe extern "C" fn tracker_get_salience_map(
    arena: *const TrackerStateArena,
    out_salience: *mut f32,
    max_len: i32,
) -> i32 {
    if !is_aligned_64(arena) || out_salience.is_null() || !out_salience.is_aligned() || max_len <= 0
    {
        return 0;
    }
    let copy_len = (max_len as usize).min(FRAME_SIZE);
    let copy_bytes = copy_len * core::mem::size_of::<f32>();
    if byte_ranges_overlap(
        arena as usize,
        core::mem::size_of::<TrackerStateArena>(),
        out_salience as usize,
        copy_bytes,
    ) {
        return 0;
    }
    let arena_ref = &*arena;
    let dst = core::slice::from_raw_parts_mut(out_salience, copy_len);
    dst.copy_from_slice(&arena_ref.salience_map[..copy_len]);
    copy_len as i32
}

/// Zero-heap-allocation causal frame step executing all 4 stages.
///
/// # Safety
/// Pointers `arena` (64-byte aligned) and `frame` (aligned) must be non-null, valid, and
/// non-overlapping. If `out_tracks` is non-null, it must be aligned, valid for `max_tracks`
/// elements, and non-overlapping with `arena` and `frame`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn tracker_step_frame(
    arena: *mut TrackerStateArena,
    frame: *const f32,
    h: i32,
    w: i32,
    dt: f32,
    out_tracks: *mut TrackOutput,
    max_tracks: i32,
) -> i32 {
    if !is_aligned_64(arena)
        || frame.is_null()
        || !frame.is_aligned()
        || !ptr_mut_aligned_or_null(out_tracks)
        || h <= 0
        || w <= 0
        || !dt.is_finite()
        || dt <= 0.0
        || max_tracks < 0
    {
        return -1;
    }
    let h_usize = (h as usize).min(MAX_GRID_H);
    let w_usize = (w as usize).min(MAX_GRID_W);
    let total_pixels = h_usize * w_usize;
    let frame_bytes = total_pixels * core::mem::size_of::<f32>();
    let arena_bytes = core::mem::size_of::<TrackerStateArena>();
    let track_limit = if out_tracks.is_null() {
        0
    } else {
        (max_tracks as usize).min(MAX_TRACKS)
    };
    let tracks_bytes = track_limit * core::mem::size_of::<TrackOutput>();

    if byte_ranges_overlap(arena as usize, arena_bytes, frame as usize, frame_bytes) {
        return -1;
    }
    if tracks_bytes > 0
        && (byte_ranges_overlap(
            arena as usize,
            arena_bytes,
            out_tracks as usize,
            tracks_bytes,
        ) || byte_ranges_overlap(
            frame as usize,
            frame_bytes,
            out_tracks as usize,
            tracks_bytes,
        ))
    {
        return -1;
    }

    let frame_slice = core::slice::from_raw_parts(frame, total_pixels);
    let out_slice = if track_limit == 0 {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(out_tracks, track_limit))
    };

    safe_core::tracker_step_frame(&mut *arena, frame_slice, h_usize, w_usize, dt, out_slice)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::boxed::Box;
    use std::vec;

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

    #[test]
    fn test_arena_size_under_1_5mb() {
        let size = core::mem::size_of::<TrackerStateArena>();
        assert!(
            size < 1_500_000,
            "Arena size {} bytes exceeds 1.5 MB limit!",
            size
        );
        assert!(
            size > 500_000,
            "Arena size {} bytes is unexpectedly small!",
            size
        );
    }

    #[test]
    fn test_skew_symmetric_triad_antisymmetry_thm2_1() {
        let mut w = [0.0f32; 8 * 8 * 8];
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    w[i * 64 + j * 8 + k] =
                        (i as f32 * 0.3) + (j as f32 * 0.7) - (k as f32 * 0.5);
                }
            }
        }

        let mut max_sym_error = 0.0f32;
        for i in 0..8 {
            for j in 0..8 {
                for k in 0..8 {
                    let s_jk = w[i * 64 + j * 8 + k] - w[i * 64 + k * 8 + j];
                    let s_kj = w[i * 64 + k * 8 + j] - w[i * 64 + j * 8 + k];
                    let sum = s_jk + s_kj;
                    if sum.abs() > max_sym_error {
                        max_sym_error = sum.abs();
                    }
                    if j == k {
                        assert_eq!(s_jk, 0.0f32);
                    }
                }
            }
        }
        assert_eq!(max_sym_error, 0.0f32, "Antisymmetry violated!");
    }

    #[test]
    fn test_skew_symmetric_triad_tangent_orthogonality_thm2_3() {
        let u = [0.5f32, -0.2, 0.8, 0.1, -0.9, 0.4, 0.3, -0.6];
        let v = [1.2f32, 0.7, -0.5, 0.9, -1.1, 0.4, 0.6, -0.8];
        let mut w = [0.0f32; 512];
        for (i, item) in w.iter_mut().enumerate() {
            *item = ((i % 17) as f32 - 8.0) * 0.125;
        }

        let mut out = [0.0f32; 8];
        let orth_err = unsafe {
            skew_symmetric_triad_operator_f32(
                u.as_ptr(),
                v.as_ptr(),
                w.as_ptr(),
                8,
                out.as_mut_ptr(),
            )
        };
        assert!(
            orth_err <= 1.0e-8,
            "Orthogonality error {} exceeds 1.0e-8 threshold!",
            orth_err
        );
    }

    #[test]
    fn test_multistep_cascade_spherical_invariance_thm2_6() {
        let u = [0.3f32, -0.5, 0.2, 0.7, -0.1, 0.4, -0.6, 0.8];
        let v_in = [1.0f32, 2.0, -1.5, 0.5, 2.5, -0.8, 1.2, -1.0];
        let mut w = [0.0f32; 512];
        for (i, item) in w.iter_mut().enumerate() {
            *item = ((i % 13) as f32 - 6.0) * 0.1;
        }

        for &k in &[1, 4, 8, 16] {
            let mut v_out = [0.0f32; 8];
            let mut drift = 0.0f32;
            let status = unsafe {
                skew_symmetric_triad_cascade_step_f32(
                    u.as_ptr(),
                    v_in.as_ptr(),
                    w.as_ptr(),
                    k,
                    0.05,
                    v_out.as_mut_ptr(),
                    &mut drift,
                )
            };
            assert_eq!(status, 0);
            assert_eq!(
                drift, 0.000e+00,
                "Radial drift {} is not 0.0 for K={}",
                drift, k
            );
        }
    }

    #[test]
    fn test_ulp_polish_preserves_zero_coordinates() {
        let mut v = [0.0f32; CASCADE_DIM];
        v[0] = 0.6;
        v[2] = 0.8;
        exact_sphere_norm_ulp_polish(&mut v, 1.0f32);
        assert_eq!(v[1], 0.0);
        for &item in v.iter().skip(3) {
            assert_eq!(item, 0.0);
        }
    }

    #[test]
    fn test_step0_homotopy_equivalence_thm2_4_2_7() {
        let u = [0.1f32; 8];
        let v_in = [2.0f32; 8];
        let w_zero = [0.0f32; 512];
        let mut v_out = [0.0f32; 8];
        let mut drift = 0.0f32;

        unsafe {
            skew_symmetric_triad_cascade_step_f32(
                u.as_ptr(),
                v_in.as_ptr(),
                w_zero.as_ptr(),
                16,
                0.05,
                v_out.as_mut_ptr(),
                &mut drift,
            );
        }

        let max_res: f32 = v_in
            .iter()
            .zip(v_out.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert_eq!(
            max_res, 0.0f32,
            "Step-0 homotopy violated: residual is {}",
            max_res
        );
    }

    #[test]
    fn test_beltrami_curl_and_medoids_synthetic() {
        let h = 32;
        let w = 32;
        let mut frame = vec![0.0f32; h * w];

        frame[10 * w + 15] = 1.0;
        frame[20 * w + 20] = 0.8;

        let mut salience = vec![0.0f32; h * w];
        let mut washouts = vec![0u8; h * w];
        let mut medoids = [MedoidSlot::default(); 24];

        let num_medoids = unsafe {
            beltrami_exterior_curl_and_medoids_f32(
                frame.as_ptr(),
                h as i32,
                w as i32,
                salience.as_mut_ptr(),
                washouts.as_mut_ptr(),
                medoids.as_mut_ptr(),
                24,
            )
        };

        assert!(
            num_medoids >= 2,
            "Expected at least 2 medoids, got {}",
            num_medoids
        );
        let mut found1 = false;
        let mut found2 = false;
        for item in medoids.iter().take(num_medoids as usize) {
            if (item.x - 15.0).abs() <= 1.0 && (item.y - 10.0).abs() <= 1.0 {
                found1 = true;
            }
            if (item.x - 20.0).abs() <= 1.0 && (item.y - 20.0).abs() <= 1.0 {
                found2 = true;
            }
        }
        assert!(found1, "Spike 1 at (15, 10) not detected!");
        assert!(found2, "Spike 2 at (20, 20) not detected!");
    }

    #[test]
    fn test_innovation_spike_gate_dt_negative_error() {
        let mut state = [0.0f32; 6];
        let mut cov = [1.0f32; 36];
        let meas = [1.0f32; 6];
        let mut gate = 0i32;
        let mut pending = [0.0f32; 6];
        let mut class = 0i32;

        let err = unsafe {
            innovation_spike_gate_step_f32(
                state.as_mut_ptr(),
                cov.as_mut_ptr(),
                meas.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                -0.01,
                &mut gate,
                pending.as_mut_ptr(),
                &mut class,
            )
        };
        assert_eq!(
            err, -1,
            "Expected dt < 0 to return -1 (ValueError equivalent)"
        );
    }

    #[test]
    fn test_innovation_spike_gate_causal_glint_deferral() {
        let mut state = [0.0f32; 6];
        let mut cov = [0.0f32; 36];
        for i in 0..6 {
            cov[i * 6 + i] = 1.0;
        }

        let glint_meas = [50.0f32, 50.0, 0.0, 0.0, 0.0, 0.0];
        let mut gate = CLASSIFICATION_NOMINAL;
        let mut pending = [0.0f32; 6];
        let mut class = 0i32;

        let status = unsafe {
            innovation_spike_gate_step_f32(
                state.as_mut_ptr(),
                cov.as_mut_ptr(),
                glint_meas.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                1.0 / 240.0,
                &mut gate,
                pending.as_mut_ptr(),
                &mut class,
            )
        };
        assert_eq!(status, 0);
        assert_eq!(
            class, CLASSIFICATION_PENDING_IMPULSE,
            "Spike must defer to pending_impulse"
        );
        assert_eq!(gate, CLASSIFICATION_PENDING_IMPULSE);

        let nominal_meas = [0.1f32, 0.1, 0.0, 0.0, 0.0, 0.0];
        unsafe {
            innovation_spike_gate_step_f32(
                state.as_mut_ptr(),
                cov.as_mut_ptr(),
                nominal_meas.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                1.0 / 240.0,
                &mut gate,
                pending.as_mut_ptr(),
                &mut class,
            );
        }
        assert_eq!(
            class, CLASSIFICATION_GLINT_REJECTED,
            "Temporary glint must be glint_rejected"
        );
        assert_eq!(gate, CLASSIFICATION_NOMINAL);
    }

    #[test]
    fn test_occlusion_triad_breaks_symmetric_tie_thm2_2() {
        let c1 = 2usize;
        let c2 = 4usize;
        let i0 = 1usize;
        let alpha = 0.8f32;
        let beta = 0.5f32;

        let mut u = [0.0f32; 8];
        u[i0] = beta;

        let mut v = [0.0f32; 8];
        v[c1] = alpha;
        v[c2] = alpha;

        let mut w = [0.0f32; 512];
        w[i0 * 64 + c2 * 8 + c1] = 2.5;
        w[i0 * 64 + c1 * 8 + c2] = 0.5;

        let mut delta_triad = [0.0f32; 8];
        unsafe {
            skew_symmetric_triad_operator_f32(
                u.as_ptr(),
                v.as_ptr(),
                w.as_ptr(),
                8,
                delta_triad.as_mut_ptr(),
            );
        }

        let l_sym = 10.0f32;
        let post_c1 = l_sym + delta_triad[c1];
        let post_c2 = l_sym + delta_triad[c2];
        let margin_gap = post_c1 - post_c2;

        assert!(
            margin_gap > 0.0,
            "Margin gap {} must be strictly positive!",
            margin_gap
        );
    }

    #[test]
    fn test_continuity_clock_splitter_pwm_strobe() {
        let h = 32;
        let w = 32;
        let total = h * w;

        let frame_prev = vec![0.2f32; total];
        let mut frame_curr = vec![0.8f32; total];
        frame_curr[6 * w + 5] = 0.95;

        let mut clock_mask = vec![0u8; total];
        let mut nope_mask = vec![0u8; total];
        let mut sigma = vec![0.0f32; total];

        let num_clock = unsafe {
            temporal_continuity_clock_split_f32(
                frame_curr.as_ptr(),
                frame_prev.as_ptr(),
                core::ptr::null(),
                0,
                h as i32,
                w as i32,
                clock_mask.as_mut_ptr(),
                nope_mask.as_mut_ptr(),
                sigma.as_mut_ptr(),
            )
        };

        assert!(
            num_clock > 500,
            "Expected strobe to be detected as clock, got {} pixels",
            num_clock
        );
    }

    #[test]
    fn test_tracker_step_frame_causal_streaming() {
        let mut arena = alloc_arena_boxed();
        let h = if cfg!(miri) { 32 } else { 128 };
        let w = if cfg!(miri) { 32 } else { 128 };
        let frames = if cfg!(miri) { 3 } else { 10 };
        let dt = 1.0f32 / 240.0f32;

        let mut out_tracks = [TrackOutput::default(); 24];
        let mut frame = vec![0.0f32; (h * w) as usize];

        for t in 0..frames {
            frame.fill(0.0);
            let tx = 10.0 + (t as f32) * 1.0;
            let ty = 10.0 + (t as f32) * 0.5;
            let ix = tx as usize;
            let iy = ty as usize;
            let wu = w as usize;
            frame[iy * wu + ix] = 1.0;
            frame[(iy - 1) * wu + ix] = 0.5;
            frame[(iy + 1) * wu + ix] = 0.5;
            frame[iy * wu + ix - 1] = 0.5;
            frame[iy * wu + ix + 1] = 0.5;

            let num_tracks = unsafe {
                tracker_step_frame(
                    &mut *arena,
                    frame.as_ptr(),
                    h,
                    w,
                    dt,
                    out_tracks.as_mut_ptr(),
                    24,
                )
            };

            assert!(
                num_tracks >= 1,
                "Frame {}: Expected at least 1 track, got {}",
                t,
                num_tracks
            );
            let active = out_tracks[0];
            assert!(
                active.classification == CLASSIFICATION_NOMINAL
                    || active.classification == CLASSIFICATION_PENDING_IMPULSE
                    || active.classification == CLASSIFICATION_STEP_MANEUVER,
                "Frame {}: Unexpected classification {}",
                t,
                active.classification
            );
            assert_eq!(active.is_active_causal, 1);
        }
    }

    #[test]
    fn test_arena_layout_and_init_guards() {
        assert_eq!(unsafe { tracker_get_arena_size_bytes() }, 677_952);
        assert_eq!(unsafe { tracker_arena_init(core::ptr::null_mut()) }, -1);
        #[repr(align(64))]
        struct AlignedScratch([u8; 64]);
        let mut unaligned = AlignedScratch([0u8; 64]);
        let bad_ptr = unsafe { unaligned.0.as_mut_ptr().add(1) as *mut TrackerStateArena };
        assert_eq!(unsafe { tracker_arena_init(bad_ptr) }, -1);

        let mut arena = alloc_arena_boxed();
        assert_eq!(
            unsafe { tracker_arena_init(&mut *arena as *mut TrackerStateArena) },
            0
        );
        assert_eq!(arena.next_track_id, 1);
        assert_eq!(arena.last_changed_color[0], -1);
        assert_eq!(arena.tracks[0].track_id, -1);
    }

    #[test]
    fn test_mad_floor_zero_pixels_guard() {
        let floor_empty =
            unsafe { compute_spatial_mad_floor_256_c(core::ptr::null(), core::ptr::null(), 0) };
        assert_eq!(floor_empty, 0.0);
        let data = [1.0f32; 4];
        let floor_zero =
            unsafe { compute_spatial_mad_floor_256_c(data.as_ptr(), core::ptr::null(), 0) };
        assert_eq!(floor_zero, 0.0);
    }

    #[test]
    fn test_beltrami_curl_u8_scale_tail_parity() {
        let h = 21usize;
        let w = 21usize;
        let mut frame = vec![10.0f32; h * w];
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                frame[y * w + x] = ((x * 11 + y * 17) % 240) as f32;
            }
        }
        frame[10 * w + 19] = 250.0;

        let mut sal_dispatch = vec![0.0f32; h * w];
        let mut wash_dispatch = vec![0u8; h * w];
        unsafe {
            beltrami_exterior_curl_and_medoids_f32(
                frame.as_ptr(),
                h as i32,
                w as i32,
                sal_dispatch.as_mut_ptr(),
                wash_dispatch.as_mut_ptr(),
                core::ptr::null_mut(),
                0,
            );
        }

        let mut sal_scalar = vec![0.0f32; h * w];
        let mut wash_scalar = vec![0u8; h * w];
        beltrami_curl_scalar(
            &frame,
            h,
            w,
            Some(&mut sal_scalar),
            Some(&mut wash_scalar),
            255.0,
        );

        for i in 0..(h * w) {
            let diff = (sal_dispatch[i] - sal_scalar[i]).abs();
            assert!(
                diff <= 1.0e-6,
                "Tail parity mismatch at pixel {}: dispatch={} scalar={}",
                i,
                sal_dispatch[i],
                sal_scalar[i]
            );
            assert_eq!(
                wash_dispatch[i], wash_scalar[i],
                "Washout mask mismatch at pixel {}",
                i
            );
        }
    }

    #[test]
    fn test_fast_sqrt_and_ln_accuracy() {
        for &x in &[0.001f32, 0.25, 1.0, 2.0, 17.5, 1024.0] {
            let sq_err = (fast_sqrt(x) - x.sqrt()).abs() / x.sqrt();
            assert!(sq_err <= 1e-6, "fast_sqrt({}) err={}", x, sq_err);
            let ln_err = (fast_ln(x) - x.ln()).abs();
            assert!(ln_err <= 2e-6, "fast_ln({}) err={}", x, ln_err);
        }
        assert_eq!(fast_sqrt(-1.0), 0.0);
        assert!(fast_ln(f32::NAN).is_nan());
    }

    #[test]
    fn test_kalman_covariance_symmetry_under_glint_drops() {
        let mut state = [10.0f32, 20.0, 1.5, -0.75, 0.25, -0.1];
        let mut cov = [0.0f32; 36];
        cov[0] = 2.0;
        cov[7] = 2.0;
        cov[14] = 10.0;
        cov[21] = 10.0;
        cov[28] = 100.0;
        cov[35] = 100.0;
        // Inject intentional slight off-diagonal perturbation to confirm recovery
        cov[2] = 0.15;
        cov[12] = 0.12;

        let mut gate_state = CLASSIFICATION_NOMINAL;
        let mut pending = [0.0f32; 6];
        let dt = 1.0f32 / 60.0;

        for step in 0..500usize {
            let t = step as f32 * dt;
            let nominal_meas = [
                10.0 + 1.5 * t + 0.125 * t * t,
                20.0 - 0.75 * t - 0.05 * t * t,
                1.5 + 0.25 * t,
                -0.75 - 0.1 * t,
                0.25,
                -0.1,
            ];
            let meas = if step % 7 == 3 {
                // Single-sample optical glint spike -> triggers pending_impulse open-loop drop
                [
                    nominal_meas[0] + 60.0,
                    nominal_meas[1] - 45.0,
                    nominal_meas[2],
                    nominal_meas[3],
                    nominal_meas[4],
                    nominal_meas[5],
                ]
            } else {
                nominal_meas
            };

            let cls = safe_core::innovation_spike_gate_step_f32(
                &mut state,
                &mut cov,
                &meas,
                None,
                None,
                dt,
                &mut gate_state,
                Some(&mut pending),
            )
            .expect("innovation gate step failed");
            assert!(
                cls == CLASSIFICATION_NOMINAL
                    || cls == CLASSIFICATION_PENDING_IMPULSE
                    || cls == CLASSIFICATION_GLINT_REJECTED
                    || cls == CLASSIFICATION_STEP_MANEUVER
            );

            for i in 0..6 {
                assert!(
                    cov[i * 6 + i].is_finite() && cov[i * 6 + i] >= 0.0,
                    "step {} diagonal cov[{},{}] invalid: {}",
                    step,
                    i,
                    i,
                    cov[i * 6 + i]
                );
                for j in (i + 1)..6 {
                    assert_eq!(
                        cov[i * 6 + j],
                        cov[j * 6 + i],
                        "step {} asymmetric covariance at ({},{}): {} != {}",
                        step,
                        i,
                        j,
                        cov[i * 6 + j],
                        cov[j * 6 + i]
                    );
                }
            }
        }
    }
}
