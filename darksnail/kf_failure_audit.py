"""
stylo.kf_failure_audit: Dual-3x3 Constant-Acceleration EKF Intermittent Glint-Drop Audit.

Clean-room CC0-1.0 bridge & failure-set evaluation harness connecting `stylo`'s
decoupled dual-3x3 constant-acceleration EKF (`darksnail_tracker_rs::safe_core::kalman_update_3x3`
and `innovation_spike_gate_step_f32`) with intermittent-observation Kalman filter
analysis (Epstein et al. 2008 finite-tolerance burst-drop staircase `k_max(M)` and
optional `kfclass` super-level failure-set topology classification).

Mathematical Structure:
1. `stylo` runs two decoupled 3x3 constant-acceleration blocks `[p, v, a]` along X and Y
   with unit-eigenvalue Jordan transition matrix:
       Phi(dt) = [[1, dt, 0.5*dt^2], [0, 1, dt], [0, 0, 1]]
   Because spec(Phi(dt)) = {1, 1, 1}, the asymptotic Sinopoli critical arrival rate is
   lambda_c = 1 - 1 / rho(Phi)^2 = 0. Yet finite bursts of consecutive glint/occlusion drops
   cause polynomial covariance blowup:
       (h^k(P_bar))_{0,0} = (Phi^k P_bar Phi^{k,T})_{0,0} + sum_{j=0}^{k-1} (Phi^j Q Phi^{j,T})_{0,0}
                          ~ (q_a / 20) * k^5 * dt^5  (for Q = diag(q_p*dt, q_v*dt, q_a*dt))
   making Epstein's finite-tolerance staircase k_max(M) strictly more informative than
   asymptotic stability alone.
2. Live native C-ABI verification exercises `darksnail_tracker_rs`'s
   `innovation_spike_gate_step_f32` under intermittent glint drops and verifies exact
   covariance symmetry max(|P - P^T|) == 0.0 and PSD preservation.
3. Optional `kfclass` hook calls `kfclass.core.analyse` / `kfclass.core.classify` when
   `KF-Classification-Application` is available on `sys.path` (or via `kfclass_path`),
   with a clean-room CC0-1.0 super-level-set classifier fallback when absent.

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import ctypes
import importlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Exact defaults from rust/darksnail_tracker_rs/src/safe_core.rs (L1236, L1275-1283)
DEFAULT_Q_RATES_3X3: Tuple[float, float, float] = (0.01, 0.05, 0.20)
DEFAULT_R_DIAG_3X3: Tuple[float, float, float] = (0.5, 2.0, 10.0)


@dataclass(frozen=True)
class StyloEKFBlockSpec:
    """3x3 single-axis constant-acceleration EKF specification matching `safe_core.rs`."""

    dt: float = 1.0 / 240.0
    q_rates: Tuple[float, float, float] = DEFAULT_Q_RATES_3X3
    r_diag: Tuple[float, float, float] = DEFAULT_R_DIAG_3X3

    def __post_init__(self) -> None:
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"dt must be finite and positive, got {self.dt}")
        if any((not math.isfinite(q)) or q < 0.0 for q in self.q_rates):
            raise ValueError(f"q_rates must be finite and non-negative, got {self.q_rates}")
        if any((not math.isfinite(r)) or r <= 0.0 for r in self.r_diag):
            raise ValueError(f"r_diag must be finite and positive, got {self.r_diag}")


def build_phi_3x3(dt: float) -> np.ndarray:
    """Constant-acceleration unit-Jordan 3x3 transition matrix Phi(dt)."""
    if not math.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and non-negative, got {dt}")
    return np.array(
        [
            [1.0, dt, 0.5 * dt * dt],
            [0.0, 1.0, dt],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def build_q_3x3(
    dt: float,
    q_rates: Tuple[float, float, float] = DEFAULT_Q_RATES_3X3,
) -> np.ndarray:
    """Process noise covariance Q(dt) matching `safe_core.rs:1275-1283`."""
    dt_pos = max(float(dt), 1e-4)
    return np.diag([q_rates[0] * dt_pos, q_rates[1] * dt_pos, q_rates[2] * dt_pos]).astype(
        np.float64
    )


def build_r_3x3(r_diag: Tuple[float, float, float] = DEFAULT_R_DIAG_3X3) -> np.ndarray:
    """Measurement noise covariance R matching `safe_core.rs:1236`."""
    return np.diag(np.asarray(r_diag, dtype=np.float64))


def symmetrize_matrix(P: np.ndarray) -> np.ndarray:
    """Return 0.5 * (P + P^T)."""
    return 0.5 * (P + P.T)


def open_loop_drop_map_3x3(
    P: np.ndarray,
    Phi: np.ndarray,
    Q: np.ndarray,
    *,
    symmetrize: bool = True,
) -> np.ndarray:
    """Epstein/Sinopoli dropped-observation map h(P) = Phi P Phi^T + Q."""
    P_next = Phi @ P @ Phi.T + Q
    return symmetrize_matrix(P_next) if symmetrize else P_next


def closed_loop_update_3x3(
    P_minus: np.ndarray,
    R: np.ndarray,
    *,
    symmetrize: bool = True,
    joseph: bool = False,
) -> np.ndarray:
    """
    Full-state measurement update g(P^-) for H = I_3 matching `kalman_update_3x3`.
    """
    S = symmetrize_matrix(P_minus) + R
    K = np.linalg.solve(S, P_minus.T).T
    I3 = np.eye(3, dtype=np.float64)
    if joseph:
        ImK = I3 - K
        P_post = ImK @ P_minus @ ImK.T + K @ R @ K.T
    else:
        P_post = (I3 - K) @ P_minus
    return symmetrize_matrix(P_post) if symmetrize else P_post


def riccati_steady_state_3x3(
    spec: Optional[StyloEKFBlockSpec] = None,
    *,
    max_iter: int = 10000,
    tol: float = 1e-13,
) -> Dict[str, Any]:
    """
    Solve the 3x3 DARE fixed point P_bar = g(h(P_bar)) for one decoupled stylo axis.

    Uses the quadratically convergent Structure-Preserving Doubling Algorithm (SDA)
    for the prior DARE P^- = Phi P^- Phi^T - Phi P^- (P^- + R)^{-1} P^- Phi^T + Q,
    verified against a direct Riccati residual check (falling back to fixed-point
    iteration if needed).
    """
    cfg = spec or StyloEKFBlockSpec()
    Phi = build_phi_3x3(cfg.dt)
    Q = build_q_3x3(cfg.dt, cfg.q_rates)
    R = build_r_3x3(cfg.r_diag)

    # Structure-preserving doubling algorithm (Anderson / Chu-Fan-Lin-Wang)
    # Filtering prior DARE maps to control DARE with F = Phi^T, G = R^{-1}, H = Q.
    I3 = np.eye(3, dtype=np.float64)
    A_k = Phi.T.copy()
    G_k = np.diag(1.0 / np.asarray(cfg.r_diag, dtype=np.float64))
    H_k = Q.copy()
    converged = False
    iters = 0

    for it in range(1, 64):
        M = I3 + G_k @ H_k
        try:
            W_A = np.linalg.solve(M, A_k)
            W_G = np.linalg.solve(M, G_k)
        except np.linalg.LinAlgError:
            break
        H_next = symmetrize_matrix(H_k + A_k.T @ H_k @ W_A)
        G_next = symmetrize_matrix(G_k + A_k @ W_G @ A_k.T)
        A_next = A_k @ W_A
        diff = float(np.max(np.abs(H_next - H_k)))
        A_k, G_k, H_k = A_next, G_next, H_next
        iters = it
        if diff <= tol * max(1.0, float(np.max(np.abs(H_k)))):
            converged = True
            break

    P_minus = symmetrize_matrix(H_k)
    P = closed_loop_update_3x3(P_minus, R, symmetrize=True, joseph=True)

    # Verify exact fixed-point residual and polish/fallback if needed
    P_check = closed_loop_update_3x3(
        open_loop_drop_map_3x3(P, Phi, Q, symmetrize=True),
        R,
        symmetrize=True,
        joseph=True,
    )
    if (not converged) or (not np.all(np.isfinite(P))) or float(np.max(np.abs(P_check - P))) > max(tol * 10.0, 1e-11):
        P = np.diag([1.0, 10.0, 100.0]).astype(np.float64)
        converged = False
        for it in range(1, max_iter + 1):
            P_minus = open_loop_drop_map_3x3(P, Phi, Q, symmetrize=True)
            P_next = closed_loop_update_3x3(P_minus, R, symmetrize=True, joseph=True)
            diff = float(np.max(np.abs(P_next - P)))
            P = P_next
            iters = it
            if diff <= tol:
                converged = True
                break

    P_minus = open_loop_drop_map_3x3(P, Phi, Q, symmetrize=True)
    S = symmetrize_matrix(P_minus) + R
    K_bar = np.linalg.solve(S, P_minus.T).T
    return {
        "P_bar": P,
        "P_minus_bar": P_minus,
        "K_bar": K_bar,
        "pos_var_bar": float(P[0, 0]),
        "trace_bar": float(np.trace(P)),
        "max_eig_bar": float(np.max(np.linalg.eigvalsh(P))),
        "converged": converged,
        "iterations": iters,
    }


def _covariance_metric(P: np.ndarray, metric: str) -> float:
    if metric == "pos_var":
        return float(P[0, 0])
    if metric == "trace":
        return float(np.trace(P))
    if metric == "max_eig":
        return float(np.max(np.linalg.eigvalsh(symmetrize_matrix(P))))
    raise ValueError(f"Unknown metric '{metric}'; expected 'pos_var', 'trace', or 'max_eig'")


def epstein_burst_drop_staircase(
    tolerances: Sequence[float],
    spec: Optional[StyloEKFBlockSpec] = None,
    *,
    metric: str = "pos_var",
    max_drops: int = 5000,
    burst_violation_prob: float = 1e-3,
    P0: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute Epstein et al. (2008) finite-tolerance burst-drop staircase k_max(M).

    Starting from steady-state P_bar (or caller-provided P0), iterates open-loop
    glint/occlusion drop steps P_k = h^k(P_bar) and records for each tolerance M:
    - k_max(M): largest consecutive drop count k such that metric(h^k(P_bar)) <= M
                (-1 if metric(P_bar) > M already at k = 0)
    - k_min(M): smallest consecutive drop count strictly exceeding M (= k_max + 1)
    - gamma_req(M): Bernoulli arrival rate needed to keep Pr(consecutive drops >= k_min)
                    <= burst_violation_prob, i.e. 1 - eps^(1 / k_min) when k_min >= 1.
    """
    if not (0.0 < burst_violation_prob < 1.0):
        raise ValueError("burst_violation_prob must lie strictly in (0, 1)")
    cfg = spec or StyloEKFBlockSpec()
    Phi = build_phi_3x3(cfg.dt)
    Q = build_q_3x3(cfg.dt, cfg.q_rates)

    if P0 is None:
        ss = riccati_steady_state_3x3(cfg)
        P_start = ss["P_bar"]
    else:
        P_start = symmetrize_matrix(np.asarray(P0, dtype=np.float64))

    tol_list = [float(m) for m in tolerances]
    if any(not math.isfinite(m) or m <= 0.0 for m in tol_list):
        raise ValueError("All tolerances M must be finite and positive")

    max_M = max(tol_list) if tol_list else 0.0
    P_cur = P_start.copy()
    values: List[float] = [_covariance_metric(P_cur, metric)]
    for _ in range(1, max_drops + 1):
        P_cur = open_loop_drop_map_3x3(P_cur, Phi, Q, symmetrize=True)
        val = _covariance_metric(P_cur, metric)
        values.append(val)
        if max_M > 0.0 and val > max_M and len(values) > 32:
            break

    staircase: List[Dict[str, Any]] = []
    for M in tol_list:
        if values[0] > M:
            k_max = -1
            k_min: Optional[int] = 0
            gamma_req: Optional[float] = 1.0
        else:
            k_min = None
            for k, v in enumerate(values):
                if v > M:
                    k_min = k
                    break
            if k_min is None:
                k_max = len(values) - 1
                gamma_req = None
            else:
                k_max = k_min - 1
                gamma_req = 1.0 - (burst_violation_prob ** (1.0 / float(k_min)))

        staircase.append(
            {
                "M": M,
                "k_max": k_max,
                "k_min": k_min,
                "metric_at_k_max": values[k_max] if k_max >= 0 else None,
                "metric_at_k_min": values[k_min] if k_min is not None else None,
                "gamma_required": gamma_req,
            }
        )

    return {
        "dt": cfg.dt,
        "metric": metric,
        "baseline_metric": values[0],
        "asymptotic_sinopoli_lambda_c": 0.0,
        "unit_jordan_spectral_radius": 1.0,
        "critical_values_prefix": values[: min(len(values), 32)],
        "staircase": staircase,
    }


def closed_form_open_loop_pos_var(
    k: int,
    P0: np.ndarray,
    spec: Optional[StyloEKFBlockSpec] = None,
) -> float:
    """
    Exact closed-form Faulhaber evaluation of (h^k(P0))_{0,0} for unit-Jordan Phi(dt)
    and diagonal Q = diag(q_p*dt_pos, q_v*dt_pos, q_a*dt_pos):

        (h^k(P0))_{0,0} = (Phi(k*dt) P0 Phi(k*dt)^T)_{0,0}
                          + q_p * dt_pos * k
                          + q_v * dt_pos * dt^2 * sum_{j=0}^{k-1} j^2
                          + (q_a / 4) * dt_pos * dt^4 * sum_{j=0}^{k-1} j^4

    where the leading term is exactly (q_a / 20) * dt_pos * dt^4 * k^5 = O(k^5 dt^5).
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    cfg = spec or StyloEKFBlockSpec()
    dt = cfg.dt
    dt_pos = max(dt, 1e-4)
    q_p, q_v, q_a = cfg.q_rates

    Phi_k = build_phi_3x3(k * dt)
    init_term = float((Phi_k @ P0 @ Phi_k.T)[0, 0])
    if k == 0:
        return init_term

    # Exact Faulhaber sums for sum_{j=0}^{k-1} j^2 and sum_{j=0}^{k-1} j^4
    m = k - 1
    sum_j2 = m * (m + 1) * (2 * m + 1) / 6.0
    sum_j4 = m * (m + 1) * (2 * m + 1) * (3 * m * m + 3 * m - 1) / 30.0

    q_term = (
        q_p * dt_pos * float(k)
        + q_v * dt_pos * (dt**2) * sum_j2
        + 0.25 * q_a * dt_pos * (dt**4) * sum_j4
    )
    return float(init_term + q_term)


def audit_unit_jordan_k5_growth(
    k_values: Sequence[int] = (10, 20, 50, 100, 250, 500, 1000),
    spec: Optional[StyloEKFBlockSpec] = None,
) -> Dict[str, Any]:
    """
    Audit the O(k^5 dt^5) unit-Jordan open-loop position variance growth law for `stylo`.

    Compares iterated h^k(P_bar)_{0,0}, exact Faulhaber closed form, and the leading
    asymptotic coefficient (q_a / 20) * dt_pos * dt^4 * k^5.
    """
    cfg = spec or StyloEKFBlockSpec()
    ks = sorted({int(k) for k in k_values if int(k) >= 1})
    if not ks:
        raise ValueError("k_values must contain at least one positive integer")

    Phi = build_phi_3x3(cfg.dt)
    Q = build_q_3x3(cfg.dt, cfg.q_rates)
    ss = riccati_steady_state_3x3(cfg)
    P_bar = ss["P_bar"]

    dt_pos = max(cfg.dt, 1e-4)
    leading_coeff = (cfg.q_rates[2] / 20.0) * dt_pos * (cfg.dt**4)

    P_cur = P_bar.copy()
    iterated: Dict[int, float] = {}
    max_k = ks[-1]
    k_set = set(ks)
    for step in range(1, max_k + 1):
        P_cur = open_loop_drop_map_3x3(P_cur, Phi, Q, symmetrize=True)
        if step in k_set:
            iterated[step] = float(P_cur[0, 0])

    rows: List[Dict[str, float]] = []
    max_rel_closed_form_err = 0.0
    for k in ks:
        val_iter = iterated[k]
        val_cf = closed_form_open_loop_pos_var(k, P_bar, cfg)
        rel_err = abs(val_iter - val_cf) / max(abs(val_cf), 1e-30)
        max_rel_closed_form_err = max(max_rel_closed_form_err, rel_err)
        asymptotic = leading_coeff * (float(k) ** 5)
        rows.append(
            {
                "k": float(k),
                "iterated_pos_var": val_iter,
                "closed_form_pos_var": val_cf,
                "rel_closed_form_err": rel_err,
                "leading_k5_term": asymptotic,
                "ratio_to_leading_k5": val_iter / asymptotic if asymptotic > 0.0 else float("nan"),
            }
        )

    # Estimate empirical log-log power exponent from the largest two k values
    empirical_exponent: Optional[float] = None
    if len(ks) >= 2:
        k1, k2 = ks[-2], ks[-1]
        v1, v2 = iterated[k1], iterated[k2]
        if v1 > 0.0 and v2 > 0.0:
            empirical_exponent = math.log(v2 / v1) / math.log(float(k2) / float(k1))

    return {
        "dt": cfg.dt,
        "P_bar_pos_var": float(P_bar[0, 0]),
        "leading_k5_dt5_coeff": leading_coeff,
        "theoretical_exponent": 5.0,
        "empirical_tail_exponent": empirical_exponent,
        "max_rel_closed_form_err": max_rel_closed_form_err,
        "samples": rows,
    }


def audit_native_stylo_glint_drops(
    n_steps: int = 300,
    glint_period: int = 7,
    dt: float = 1.0 / 60.0,
    r_diag_6dof: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Run `stylo`'s compiled Rust `innovation_spike_gate_step_f32` (when available)
    under periodic single-sample optical glints and verify:
    1. Exact covariance symmetry max(|P - P^T|) == 0.0 at every step.
    2. Positive semi-definiteness (all eigenvalues >= -1e-6).
    3. Glint deferral (CLASSIFICATION_PENDING_IMPULSE=1 -> CLASSIFICATION_GLINT_REJECTED=3).
    """
    try:
        from . import _tracker_native
    except ImportError:
        from darksnail import _tracker_native  # type: ignore[no-redef]

    if not _tracker_native.is_available() or _tracker_native._NATIVE_LIB is None:
        return {
            "native_available": False,
            "steps": 0,
            "max_asymmetry": None,
            "min_eigenvalue": None,
            "classifications": {},
        }

    lib = _tracker_native._NATIVE_LIB
    state = np.array([10.0, 20.0, 1.5, -0.75, 0.25, -0.10], dtype=np.float32)
    cov = np.diag([2.0, 2.0, 10.0, 10.0, 100.0, 100.0]).astype(np.float32)
    # Seed tiny deliberate asymmetry to verify immediate symmetrization recovery
    cov[0, 2] = np.float32(0.15)
    cov[2, 0] = np.float32(0.12)
    cov = np.ascontiguousarray(cov.reshape(36), dtype=np.float32)

    r_arr = (
        np.ascontiguousarray(np.asarray(r_diag_6dof, dtype=np.float32))
        if r_diag_6dof is not None
        else None
    )
    r_ptr = ctypes.c_void_p(r_arr.ctypes.data) if r_arr is not None else ctypes.c_void_p(0)
    pending = np.zeros(6, dtype=np.float32)
    pending_ptr = ctypes.c_void_p(pending.ctypes.data)
    gate_state = ctypes.c_int32(0)
    out_cls = ctypes.c_int32(0)

    max_asym = 0.0
    min_eig = float("inf")
    cls_counts: Dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}

    for step in range(n_steps):
        t = step * dt
        nom = np.array(
            [
                10.0 + 1.5 * t + 0.125 * t * t,
                20.0 - 0.75 * t - 0.05 * t * t,
                1.5 + 0.25 * t,
                -0.75 - 0.10 * t,
                0.25,
                -0.10,
            ],
            dtype=np.float32,
        )
        if glint_period > 0 and (step % glint_period == glint_period // 2):
            meas = nom.copy()
            meas[0] += np.float32(60.0)
            meas[1] -= np.float32(45.0)
        else:
            meas = nom

        rc = lib.innovation_spike_gate_step_f32(
            state,
            cov,
            meas,
            ctypes.c_void_p(0),
            r_ptr,
            ctypes.c_float(dt),
            ctypes.byref(gate_state),
            pending_ptr,
            ctypes.byref(out_cls),
        )
        if rc != 0:
            raise RuntimeError(f"innovation_spike_gate_step_f32 returned error rc={rc} at step={step}")

        cls_code = int(out_cls.value)
        cls_counts[cls_code] = cls_counts.get(cls_code, 0) + 1

        P_mat = cov.reshape(6, 6).astype(np.float64)
        asym = float(np.max(np.abs(P_mat - P_mat.T)))
        max_asym = max(max_asym, asym)
        eigs = np.linalg.eigvalsh(0.5 * (P_mat + P_mat.T))
        min_eig = min(min_eig, float(np.min(eigs)))

    return {
        "native_available": True,
        "steps": n_steps,
        "max_asymmetry": max_asym,
        "min_eigenvalue": min_eig,
        "final_pos_var_x": float(cov[0]),
        "final_pos_var_y": float(cov[7]),
        "classifications": {
            "nominal": cls_counts.get(0, 0),
            "pending_impulse": cls_counts.get(1, 0),
            "step_maneuver": cls_counts.get(2, 0),
            "glint_rejected": cls_counts.get(3, 0),
        },
    }


def _try_import_kfclass(kfclass_path: Optional[str] = None) -> Any:
    """Optionally import `kfclass.core` from installed environment or explicit path."""
    if kfclass_path:
        p = str(Path(kfclass_path).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        return importlib.import_module("kfclass.core")
    except ImportError:
        return None


def _builtin_classify_superlevel(
    f_eval: Callable[[np.ndarray], np.ndarray],
    R2: float,
    log10_lo: float = -4.0,
    log10_hi: float = 2.0,
    n_samples: int = 241,
) -> Dict[str, Any]:
    """
    Clean-room CC0-1.0 fallback super-level failure-set classifier for
    F(R2) = {theta > 0 : f(theta) > R2} on [10^log10_lo, 10^log10_hi].
    """
    xs = np.linspace(log10_lo, log10_hi, n_samples, dtype=np.float64)
    thetas = 10.0**xs
    vals = np.asarray(f_eval(thetas), dtype=np.float64)
    above = vals > R2

    if bool(np.all(above)):
        cls_name = "All"
        components = [(float(thetas[0]), float(thetas[-1]))]
    elif not bool(np.any(above)):
        cls_name = "Empty"
        components = []
    else:
        components = []
        in_seg = False
        seg_start = 0
        for i, flag in enumerate(above):
            if flag and not in_seg:
                in_seg = True
                seg_start = i
            elif not flag and in_seg:
                in_seg = False
                components.append((float(thetas[seg_start]), float(thetas[i - 1])))
        if in_seg:
            components.append((float(thetas[seg_start]), float(thetas[-1])))

        left_ray = bool(above[0])
        right_ray = bool(above[-1])
        n_interior = len(components) - int(left_ray) - int(right_ray)
        if left_ray and not right_ray and n_interior == 0:
            cls_name = "lower ray"
        elif right_ray and not left_ray and n_interior == 0:
            cls_name = "upper ray"
        elif left_ray and right_ray and n_interior == 0:
            cls_name = "two rays"
        elif not left_ray and not right_ray and n_interior == 1:
            cls_name = "window"
        elif not left_ray and not right_ray and n_interior > 1:
            cls_name = f"multi-window ({n_interior})"
        else:
            cls_name = f"mixed ({int(left_ray)}, {int(right_ray)}, {n_interior})"

    return {
        "backend": "builtin_cc0",
        "class_name": cls_name,
        "components_theta": components,
        "min_value": float(np.min(vals)),
        "max_value": float(np.max(vals)),
        "L_lo": float(vals[0]),
        "L_hi": float(vals[-1]),
    }


def classify_stylo_parameter_sweep(
    R2: float,
    *,
    sweep_param: str = "r_scale",
    base_spec: Optional[StyloEKFBlockSpec] = None,
    log10_lo: float = -3.0,
    log10_hi: float = 2.0,
    kfclass_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Classify the failure set F(R2) = {theta : P_bar_pos(theta) > R2} for `stylo`'s
    3x3 constant-acceleration EKF along a 1D parameter sweep (`r_scale`, `dt`, or `q_scale`).

    Uses `kfclass.core.analyse` / `kfclass.core.classify` automatically when
    `KF-Classification-Application` is importable, otherwise runs the clean-room CC0-1.0
    fallback classifier.
    """
    cfg = base_spec or StyloEKFBlockSpec()
    if sweep_param not in ("r_scale", "dt", "q_scale"):
        raise ValueError(f"Unsupported sweep_param '{sweep_param}'")

    def _eval_scalar(theta: float) -> float:
        th = float(theta)
        if sweep_param == "r_scale":
            sp = StyloEKFBlockSpec(
                dt=cfg.dt,
                q_rates=cfg.q_rates,
                r_diag=(cfg.r_diag[0] * th, cfg.r_diag[1] * th, cfg.r_diag[2] * th),
            )
        elif sweep_param == "dt":
            sp = StyloEKFBlockSpec(dt=th, q_rates=cfg.q_rates, r_diag=cfg.r_diag)
        else:
            sp = StyloEKFBlockSpec(
                dt=cfg.dt,
                q_rates=(cfg.q_rates[0] * th, cfg.q_rates[1] * th, cfg.q_rates[2] * th),
                r_diag=cfg.r_diag,
            )
        return riccati_steady_state_3x3(sp, max_iter=2000, tol=1e-11)["pos_var_bar"]

    def f_vec(theta_arr: Any) -> Any:
        arr = np.asarray(theta_arr, dtype=np.float64)
        if arr.ndim == 0:
            return _eval_scalar(float(arr))
        return np.array([_eval_scalar(float(t)) for t in arr], dtype=np.float64)

    def df_vec(theta_arr: Any) -> Any:
        arr = np.asarray(theta_arr, dtype=np.float64)
        scalar = arr.ndim == 0
        pts = np.atleast_1d(arr)
        out = np.empty_like(pts, dtype=np.float64)
        eps = 1e-4
        for idx, t in enumerate(pts):
            h = max(abs(float(t)) * eps, 1e-12)
            t_lo = max(float(t) - h, 1e-15)
            t_hi = float(t) + h
            out[idx] = (_eval_scalar(t_hi) - _eval_scalar(t_lo)) / (t_hi - t_lo)
        return float(out[0]) if scalar else out

    kf_core = _try_import_kfclass(kfclass_path)
    if kf_core is not None:
        analysis = kf_core.analyse(
            f_vec,
            df_vec,
            grid_lo=log10_lo,
            grid_hi=log10_hi,
            ppd=12,
            lim_lo=log10_lo,
            lim_hi=log10_hi,
        )
        classified = kf_core.classify(analysis, float(R2))
        cls_name = kf_core.name(classified["class"])
        comps_theta = [(10.0**a, 10.0**b) for a, b in classified["components"]]
        return {
            "backend": "kfclass",
            "sweep_param": sweep_param,
            "R2": float(R2),
            "class_name": cls_name,
            "components_theta": comps_theta,
            "L_minus": float(analysis["L_minus"]),
            "L_plus": float(analysis["L_plus"]),
            "turning_points": len(analysis["turns"]),
        }

    fb = _builtin_classify_superlevel(f_vec, float(R2), log10_lo=log10_lo, log10_hi=log10_hi)
    fb["sweep_param"] = sweep_param
    fb["R2"] = float(R2)
    return fb


def run_full_stylo_kf_audit(
    dt: float = 1.0 / 240.0,
    tolerances: Sequence[float] = (0.006, 0.008, 0.02, 0.1, 1.0),
    kfclass_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run complete intermittent-drop, O(k^5 dt^5), native symmetry, and sweep audit."""
    spec = StyloEKFBlockSpec(dt=dt)
    steady = riccati_steady_state_3x3(spec)
    staircase = epstein_burst_drop_staircase(tolerances, spec=spec, metric="pos_var")
    jordan = audit_unit_jordan_k5_growth(spec=spec)
    native = audit_native_stylo_glint_drops(n_steps=250, glint_period=7, dt=1.0 / 60.0)
    sweep = classify_stylo_parameter_sweep(
        R2=steady["pos_var_bar"] * 2.0,
        sweep_param="r_scale",
        base_spec=spec,
        log10_lo=-2.0,
        log10_hi=2.0,
        kfclass_path=kfclass_path,
    )
    return {
        "spec": {"dt": spec.dt, "q_rates": spec.q_rates, "r_diag": spec.r_diag},
        "steady_state": {
            "pos_var_bar": steady["pos_var_bar"],
            "trace_bar": steady["trace_bar"],
            "max_eig_bar": steady["max_eig_bar"],
            "converged": steady["converged"],
            "iterations": steady["iterations"],
        },
        "epstein_staircase": staircase,
        "unit_jordan_k5_audit": jordan,
        "native_symmetry_audit": native,
        "parameter_sweep_classification": sweep,
    }


__all__ = [
    "DEFAULT_Q_RATES_3X3",
    "DEFAULT_R_DIAG_3X3",
    "StyloEKFBlockSpec",
    "build_phi_3x3",
    "build_q_3x3",
    "build_r_3x3",
    "symmetrize_matrix",
    "open_loop_drop_map_3x3",
    "closed_loop_update_3x3",
    "riccati_steady_state_3x3",
    "epstein_burst_drop_staircase",
    "closed_form_open_loop_pos_var",
    "audit_unit_jordan_k5_growth",
    "audit_native_stylo_glint_drops",
    "classify_stylo_parameter_sweep",
    "run_full_stylo_kf_audit",
]


if __name__ == "__main__":
    report = run_full_stylo_kf_audit()
    print(json.dumps(report, indent=2))
