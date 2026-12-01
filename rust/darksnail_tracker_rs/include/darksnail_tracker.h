/**
 * @file darksnail_tracker.h
 * @brief ANSI C99 / C11 / C++17 C-ABI Header for sneed-and-feed/stylo (darksnail_tracker_rs).
 *
 * Exposes the allocation-free, 64-byte aligned #![no_std] TrackerStateArena
 * (677,952 bytes, ABI-identical on 32-bit WASM32 and 64-bit targets) and all 15
 * exported C-ABI tracking, Beltrami exterior-curl, continuity clock-splitting,
 * skew-symmetric so(8) triad cascade, and whitened discrete Morse gate kernels.
 *
 * License: CC0-1.0 (Public Domain)
 */

#ifndef DARKSNAIL_TRACKER_H
#define DARKSNAIL_TRACKER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 64-byte cache-line alignment macros for C11, C++11, MSVC, GCC, and Clang */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define DARKSNAIL_ALIGN64 alignas(64)
  #define DARKSNAIL_STRUCT_ALIGN64 alignas(64)
  #define DARKSNAIL_MEMBER_ALIGN64
#elif defined(_MSC_VER)
  #define DARKSNAIL_ALIGN64 __declspec(align(64))
  #define DARKSNAIL_STRUCT_ALIGN64 __declspec(align(64))
  #define DARKSNAIL_MEMBER_ALIGN64
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define DARKSNAIL_ALIGN64 _Alignas(64)
  #if defined(__GNUC__) || defined(__clang__)
    #define DARKSNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
    #define DARKSNAIL_MEMBER_ALIGN64
  #else
    #define DARKSNAIL_STRUCT_ALIGN64
    #define DARKSNAIL_MEMBER_ALIGN64 _Alignas(64)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define DARKSNAIL_ALIGN64 __attribute__((aligned(64)))
  #define DARKSNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
  #define DARKSNAIL_MEMBER_ALIGN64
#else
  #define DARKSNAIL_ALIGN64
  #define DARKSNAIL_STRUCT_ALIGN64
  #define DARKSNAIL_MEMBER_ALIGN64
#endif

/* Compile-time static assertion helper for C11, C++11, and C99 fallback */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define DARKSNAIL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define DARKSNAIL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
  #define DARKSNAIL_STATIC_ASSERT_JOIN2(a, b) a##b
  #define DARKSNAIL_STATIC_ASSERT_JOIN(a, b) DARKSNAIL_STATIC_ASSERT_JOIN2(a, b)
  #define DARKSNAIL_STATIC_ASSERT(cond, msg) \
      typedef char DARKSNAIL_STATIC_ASSERT_JOIN(darksnail_static_assert_line_, __LINE__)[(cond) ? 1 : -1]
#endif

/* Geometry & Capacity Constants */
#define DARKSNAIL_MAX_GRID_H 128
#define DARKSNAIL_MAX_GRID_W 128
#define DARKSNAIL_FRAME_SIZE (DARKSNAIL_MAX_GRID_H * DARKSNAIL_MAX_GRID_W)
#define DARKSNAIL_RING_CAPACITY 8
#define DARKSNAIL_MAX_MEDOIDS 24
#define DARKSNAIL_MAX_TRACKS 24
#define DARKSNAIL_STATE_DIM 6
#define DARKSNAIL_CASCADE_DIM 8
#define DARKSNAIL_ARENA_SIZE_BYTES 677952

/* Discrete Morse Innovation Gate Classification Codes */
#define DARKSNAIL_CLASSIFICATION_NOMINAL 0
#define DARKSNAIL_CLASSIFICATION_PENDING_IMPULSE 1
#define DARKSNAIL_CLASSIFICATION_STEP_MANEUVER 2
#define DARKSNAIL_CLASSIFICATION_GLINT_REJECTED 3

/** Sub-pixel RoPE-2D medoid detection slot (20 bytes). */
typedef struct MedoidSlot {
    float x;
    float y;
    float s;
    float tau;
    int32_t active;
} MedoidSlot;

/** Per-frame C-ABI track kinematic output record (32 bytes). */
typedef struct TrackOutput {
    int32_t id;
    float x;
    float y;
    float vx;
    float vy;
    int32_t classification;
    float confidence;
    int32_t is_active_causal;
} TrackOutput;

/** 6-DOF constant-acceleration EKF belief & causal deferral gate state (224 bytes). */
typedef struct StateBelief {
    float x[DARKSNAIL_STATE_DIM];
    float p[DARKSNAIL_STATE_DIM * DARKSNAIL_STATE_DIM];
    int32_t gate_state;
    float pending_z[DARKSNAIL_STATE_DIM];
    uint32_t _pad_before_last_update;
    uint64_t last_update_id;
    int32_t n_local;
    int32_t n_nonlocal;
    int32_t active;
    int32_t track_id;
} StateBelief;

/**
 * Static 64-byte aligned Ring-Buffer Arena (677,952 bytes, strictly < 1.5 MB SRAM ceiling).
 * Holds the 8-frame circular history buffer, K <= 24 RoPE-2D medoids, 24 6-DOF track beliefs,
 * so(8) cascade scratch registers, salience map, clutter bitmasks, and frame counters.
 * Uses fixed-width integer types for exact 32-bit WASM32 / 64-bit native ABI parity.
 */
typedef struct DARKSNAIL_STRUCT_ALIGN64 TrackerStateArena {
    DARKSNAIL_MEMBER_ALIGN64 float ring_buffer[DARKSNAIL_RING_CAPACITY * DARKSNAIL_FRAME_SIZE]; /* 524,288 B @ 0 */
    uint64_t ring_head;                                         /* 8 B @ 524,288 */
    uint64_t ring_count;                                        /* 8 B @ 524,296 */
    MedoidSlot medoids[DARKSNAIL_MAX_MEDOIDS];                  /* 480 B @ 524,304 */
    uint64_t num_medoids;                                       /* 8 B @ 524,784 */
    StateBelief pending_belief;                                 /* 224 B @ 524,792 */
    StateBelief tracks[DARKSNAIL_MAX_TRACKS];                   /* 5,376 B @ 525,016 */
    float cascade_registers[DARKSNAIL_CASCADE_DIM];             /* 32 B @ 530,392 */
    float salience_map[DARKSNAIL_FRAME_SIZE];                   /* 65,536 B @ 530,424 */
    uint8_t clock_mask[DARKSNAIL_FRAME_SIZE];                   /* 16,384 B @ 595,960 */
    uint8_t nope_mask[DARKSNAIL_FRAME_SIZE];                    /* 16,384 B @ 612,344 */
    uint8_t reversible_mask[DARKSNAIL_FRAME_SIZE];              /* 16,384 B @ 628,728 */
    int16_t last_changed_color[DARKSNAIL_FRAME_SIZE];           /* 32,768 B @ 645,112 */
    int32_t next_track_id;                                      /* 4 B @ 677,880 */
    uint32_t _pad_before_frame_idx;                             /* 4 B @ 677,884 */
    uint64_t frame_idx;                                         /* 8 B @ 677,888 */
    uint8_t _tail_pad[56];                                      /* 56 B @ 677,896 -> 677,952 B */
} TrackerStateArena;

DARKSNAIL_STATIC_ASSERT(sizeof(MedoidSlot) == 20, "MedoidSlot size must be 20 bytes");
DARKSNAIL_STATIC_ASSERT(sizeof(TrackOutput) == 32, "TrackOutput size must be 32 bytes");
DARKSNAIL_STATIC_ASSERT(sizeof(StateBelief) == 224, "StateBelief size must be 224 bytes");
DARKSNAIL_STATIC_ASSERT(sizeof(TrackerStateArena) == 677952, "TrackerStateArena size must be 677952 bytes");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, ring_buffer) == 0, "ring_buffer offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, ring_head) == 524288, "ring_head offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, salience_map) == 530424, "salience_map offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, clock_mask) == 595960, "clock_mask offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, nope_mask) == 612344, "nope_mask offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, reversible_mask) == 628728, "reversible_mask offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, last_changed_color) == 645112, "last_changed_color offset mismatch");
DARKSNAIL_STATIC_ASSERT(offsetof(TrackerStateArena, frame_idx) == 677888, "frame_idx offset mismatch");

/* ========================================================================= */
/* Kernel 1: Beltrami Exterior-Curl Salience, Washout & Medoid Condensation  */
/* ========================================================================= */

/**
 * @brief Computes the deterministic 256-sample strided spatial MAD floor
 *        (median + 5.5 * 1.4826 * MAD) over S_nope (excluding H_clock pixels).
 * @param salience Pointer to @p total_pixels salience floats (may be NULL -> 0.0f).
 * @param clock_mask Optional clutter bitmask of @p total_pixels bytes (may be NULL).
 * @param total_pixels Number of pixels in @p salience (> 0).
 * @return Spatial MAD threshold floor (0.0f if @p salience is NULL or @p total_pixels == 0).
 */
float compute_spatial_mad_floor_256_c(
    const float *salience,
    const uint8_t *clock_mask,
    size_t total_pixels
);

/**
 * @brief Evaluates 3x3 Beltrami exterior-curl salience, 3-point discrete Morse washout
 *        suppression, and adaptive NMS sub-pixel medoid condensation (Theorem 2.5).
 * @param frame Input row-major float32 frame of @p h * @p w pixels (normalized [0,1] or [0,255]).
 * @param h Frame height (must be > 2).
 * @param w Frame width (must be > 2).
 * @param salience_out Optional output salience buffer of @p h * @p w floats (may be NULL).
 * @param washout_mask_out Optional output glare washout bitmask of @p h * @p w bytes (may be NULL).
 * @param medoids_out Optional output MedoidSlot array of capacity @p max_medoids (may be NULL).
 * @param max_medoids Maximum medoids to extract (clamped to DARKSNAIL_MAX_MEDOIDS).
 * @return Number of extracted medoids (>= 0).
 */
int32_t beltrami_exterior_curl_and_medoids_f32(
    const float *frame,
    int32_t h,
    int32_t w,
    float *salience_out,
    uint8_t *washout_mask_out,
    MedoidSlot *medoids_out,
    int32_t max_medoids
);

/* ========================================================================= */
/* Kernel 2: Temporal Mass-Continuity Clock Split (H_clock (+) H_nope)       */
/* ========================================================================= */

/**
 * @brief Decomposes focal-plane changes into reversible strobe/foliage clutter (H_clock)
 *        and mass-conservative translating targets (H_nope) via discrete continuity.
 * @param frame_curr Current row-major float32 frame of @p h * @p w pixels.
 * @param frame_prev Optional previous frame of @p h * @p w pixels (may be NULL).
 * @param history_ring Optional circular history ring of @p num_hist frames (may be NULL).
 * @param num_hist Number of valid historical frames in @p history_ring.
 * @param h Frame height (> 0).
 * @param w Frame width (> 0).
 * @param clock_mask_out Optional output H_clock bitmask of @p h * @p w bytes (may be NULL).
 * @param nope_mask_out Optional output H_nope bitmask of @p h * @p w bytes (may be NULL).
 * @param sigma_out Optional output source/sink divergence map of @p h * @p w floats (may be NULL).
 * @return Number of pixels quarantined into H_clock (>= 0).
 */
int32_t temporal_continuity_clock_split_f32(
    const float *frame_curr,
    const float *frame_prev,
    const float *history_ring,
    int32_t num_hist,
    int32_t h,
    int32_t w,
    uint8_t *clock_mask_out,
    uint8_t *nope_mask_out,
    float *sigma_out
);

/* ========================================================================= */
/* Kernel 3: Skew-Symmetric so(C) Triad Operator & Spherical Cascade         */
/* ========================================================================= */

/**
 * @brief Executes K in {1..16} unrolled so(8) tangent rotations with exact float32
 *        unit-sphere ULP retraction (0.000e+00 radial drift, Theorem 2.6).
 * @param u Mode weight vector of length 8.
 * @param v_in Initial state vector of length 8.
 * @param w_rec Optional 8x8x8 interaction tensor (512 floats; pass NULL for canonical cyclic so(8)).
 * @param k_steps Number of unrolled substeps (clamped to [1, 16]).
 * @param gamma Finite step gain.
 * @param v_out Output state vector of length 8.
 * @param radial_drift_out Optional scalar receiving | ||v_out||^2 - ||v_in||^2 | (may be NULL).
 * @return 0 on success, -1 on null pointers or non-finite inputs.
 */
int32_t skew_symmetric_triad_cascade_step_f32(
    const float *u,
    const float *v_in,
    const float *w_rec,
    int32_t k_steps,
    float gamma,
    float *v_out,
    float *radial_drift_out
);

/**
 * @brief Evaluates the skew-symmetric bilinear triad operator B_W(u, v) in so(dim)
 *        with 2-pass Kahan/Parlett tangent projection (Theorems 2.1-2.3).
 * @param u Mode weight vector of length @p dim.
 * @param v State vector of length @p dim.
 * @param w 3-mode tensor of length @p dim^3.
 * @param dim Vector dimension in [1, 64].
 * @param out Output tangent vector of length @p dim.
 * @return Post-projection tangent orthogonality residual |<v, out>| (<= 1.0e-8 in f32).
 */
float skew_symmetric_triad_operator_f32(
    const float *u,
    const float *v,
    const float *w,
    int32_t dim,
    float *out
);

/* ========================================================================= */
/* Kernel 4: Whitened 3-Point Discrete Morse Pullback Innovation Gate        */
/* ========================================================================= */

/**
 * @brief Steps the 6-DOF constant-acceleration EKF with Phi^{-1}(dt) pullback whitening,
 *        1-sample pending_impulse causal glint deferral, and H^{-1} step re-initialization.
 * @param state In/out 6-element state vector [x, y, vx, vy, ax, ay].
 * @param cov In/out 36-element row-major 6x6 covariance matrix.
 * @param measurement 6-element measurement vector (non-finite values safely defer to pending_impulse).
 * @param h_mat Optional 36-element 6x6 observation matrix H (NULL defaults to identity).
 * @param r_diag Optional 6-element measurement variance diagonal diag(R) (NULL uses default).
 * @param dt Non-negative finite time step in seconds (dt < 0 or non-finite returns -1).
 * @param gate_state In/out gate status (DARKSNAIL_CLASSIFICATION_*).
 * @param pending_meas Optional 6-element buffer storing deferred measurement (may be NULL).
 * @param out_classification Optional output receiving this step's classification code (may be NULL).
 * @return 0 on success, -1 on invalid/negative @p dt, -2 on null required pointers.
 */
int32_t innovation_spike_gate_step_f32(
    float *state,
    float *cov,
    const float *measurement,
    const float *h_mat,
    const float *r_diag,
    float dt,
    int32_t *gate_state,
    float *pending_meas,
    int32_t *out_classification
);

/* ========================================================================= */
/* Arena Lifecycle, Inspection & End-to-End Streaming Step API               */
/* ========================================================================= */

/**
 * @brief Initializes a caller-owned 64-byte aligned TrackerStateArena in-place (zero heap, zero stack spill).
 * @param arena Pointer to a 64-byte aligned TrackerStateArena allocation.
 * @return 0 on success, -1 if @p arena is NULL or not 64-byte aligned.
 */
int32_t tracker_arena_init(TrackerStateArena *arena);

/**
 * @brief Returns a pointer to a TrackerStateArena (static global arena in #![no_std] default builds).
 * @note For concurrent multi-instance bare-metal or FFI usage, allocate a 64-byte aligned
 *       TrackerStateArena in caller memory and call tracker_arena_init().
 */
TrackerStateArena *tracker_arena_new(void);

/**
 * @brief Releases a TrackerStateArena returned by tracker_arena_new() (no-op in #![no_std] builds).
 * @param arena Pointer previously returned by tracker_arena_new(), or NULL.
 */
void tracker_arena_free(TrackerStateArena *arena);

/**
 * @brief Resets all ring buffers, medoid slots, 6-DOF tracks, masks, and counters on a 64-byte aligned arena.
 * @param arena Pointer to a 64-byte aligned TrackerStateArena (no-op if NULL or misaligned).
 */
void tracker_arena_reset(TrackerStateArena *arena);

/**
 * @brief Returns sizeof(TrackerStateArena) in bytes (677,952).
 */
size_t tracker_get_arena_size_bytes(void);

/**
 * @brief Copies the Stage-2 H_clock clutter bitmask from @p arena into @p out_mask.
 * @param arena Pointer to a 64-byte aligned TrackerStateArena.
 * @param out_mask Output byte buffer of length at least @p max_len.
 * @param max_len Maximum bytes to copy (clamped to DARKSNAIL_FRAME_SIZE).
 * @return Number of bytes copied (0 on NULL, misaligned @p arena, or @p max_len <= 0).
 */
int32_t tracker_get_clock_mask(
    const TrackerStateArena *arena,
    uint8_t *out_mask,
    int32_t max_len
);

/**
 * @brief Copies the Stage-2 H_nope conservative motion bitmask from @p arena into @p out_mask.
 * @param arena Pointer to a 64-byte aligned TrackerStateArena.
 * @param out_mask Output byte buffer of length at least @p max_len.
 * @param max_len Maximum bytes to copy (clamped to DARKSNAIL_FRAME_SIZE).
 * @return Number of bytes copied (0 on NULL, misaligned @p arena, or @p max_len <= 0).
 */
int32_t tracker_get_nope_mask(
    const TrackerStateArena *arena,
    uint8_t *out_mask,
    int32_t max_len
);

/**
 * @brief Copies the Stage-1 Beltrami exterior-curl salience map from @p arena into @p out_salience.
 * @param arena Pointer to a 64-byte aligned TrackerStateArena.
 * @param out_salience Output float buffer of length at least @p max_len.
 * @param max_len Maximum floats to copy (clamped to DARKSNAIL_FRAME_SIZE).
 * @return Number of floats copied (0 on NULL, misaligned @p arena, or @p max_len <= 0).
 */
int32_t tracker_get_salience_map(
    const TrackerStateArena *arena,
    float *out_salience,
    int32_t max_len
);

/**
 * @brief Executes the full 4-stage zero-heap causal frame step in-place inside @p arena.
 * @param arena Pointer to a 64-byte aligned TrackerStateArena.
 * @param frame Input row-major float32 frame of @p h * @p w pixels (clamped to 128x128).
 * @param h Frame height (> 0).
 * @param w Frame width (> 0).
 * @param dt Strictly positive finite frame interval in seconds.
 * @param out_tracks Optional output TrackOutput array of capacity @p max_tracks (may be NULL).
 * @param max_tracks Capacity of @p out_tracks (clamped to DARKSNAIL_MAX_TRACKS).
 * @return Number of active tracks written (>= 0), or -1 on invalid/misaligned/non-finite arguments.
 */
int32_t tracker_step_frame(
    TrackerStateArena *arena,
    const float *frame,
    int32_t h,
    int32_t w,
    float dt,
    TrackOutput *out_tracks,
    int32_t max_tracks
);

#ifdef __cplusplus
}
#endif

#endif /* DARKSNAIL_TRACKER_H */
