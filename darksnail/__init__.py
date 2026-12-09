"""
stylo: High-Speed Optical/IR Seeker, Autonomous 6-DOF GNC & Lie-Algebraic Triad Primitives.

Zero-weight, NumPy-only core modules (no PyTorch/safetensors required):
- `tracker`: `DarkSnailHighSpeedTracker`, `TrackerConfig`, `InnovationSpikeGateConfig`, `verify_formal_theorems`
- `gnc_6dof`: `SpacecraftPlant6DOF`, `SpacecraftPlantConfig`, `SyntheticOpticalCamera`,
  `SyntheticCameraConfig`, `DiscreteMorseInnovationGate`, `ZeroWeightGNCGuidance`,
  `GNCGuidanceConfig`, `run_6dof_terminal_intercept`, and quaternion kinematics primitives
- `kf_failure_audit`: Dual-3x3 constant-acceleration EKF intermittent glint-drop failure audit
  (Epstein finite-tolerance staircase `k_max(M)`, `O(k^5 dt^5)` unit-Jordan growth, optional `kfclass` hook)

Optional `[llm]` PyTorch modules (loaded lazily on attribute access):
- `shell`: `BeltramiCallosalShell`, `PullbackCanvasResult`, `compute_grid_prompt_zeno_flux`, `extract_beltrami_lh_latents`
- `readout`: `SkewSymmetricTriadOperator`, `verify_pointwise_orthogonality`,
  `DarkSnailCanvasReadout`, `SlowFastTriadCascade`, `RoPE2DMedoidPooler`,
  `ContinuousSpectralFieldReadout`, `get_continuous_spectral_and_ray_basis`
- `arc3`: `TemporalClockContentSplitter`, `compute_marginal_wasserstein1_distance`
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.2.2"

from . import gnc_6dof, kf_failure_audit
from .gnc_6dof import (
    CLASSIFICATION_GLINT_REJECTED,
    CLASSIFICATION_NOMINAL,
    CLASSIFICATION_PENDING_IMPULSE,
    CLASSIFICATION_STEP_MANEUVER,
    DiscreteMorseInnovationGate,
    GNCGuidanceConfig,
    SpacecraftPlant6DOF,
    SpacecraftPlantConfig,
    SyntheticCameraConfig,
    SyntheticOpticalCamera,
    ZeroWeightGNCGuidance,
    quaternion_conjugate,
    quaternion_from_two_vectors,
    quaternion_multiply,
    quaternion_norm,
    quaternion_normalize,
    quaternion_to_rot_matrix,
    run_6dof_terminal_intercept,
)
from .tracker import (
    DarkSnailHighSpeedTracker,
    InnovationSpikeGateConfig,
    TrackerConfig,
    verify_formal_theorems,
)

_OPTIONAL_LLM_EXPORTS = {
    # arc3
    "TemporalClockContentSplitter": (".arc3", "TemporalClockContentSplitter"),
    "compute_marginal_wasserstein1_distance": (".arc3", "compute_marginal_wasserstein1_distance"),
    # readout
    "ContinuousSpectralFieldReadout": (".readout", "ContinuousSpectralFieldReadout"),
    "DarkSnailCanvasReadout": (".readout", "DarkSnailCanvasReadout"),
    "RoPE2DMedoidPooler": (".readout", "RoPE2DMedoidPooler"),
    "SkewSymmetricTriadOperator": (".readout", "SkewSymmetricTriadOperator"),
    "SlowFastTriadCascade": (".readout", "SlowFastTriadCascade"),
    "get_continuous_spectral_and_ray_basis": (".readout", "get_continuous_spectral_and_ray_basis"),
    "verify_pointwise_orthogonality": (".readout", "verify_pointwise_orthogonality"),
    # shell
    "BeltramiCallosalShell": (".shell", "BeltramiCallosalShell"),
    "PullbackCanvasResult": (".shell", "PullbackCanvasResult"),
    "compute_grid_prompt_zeno_flux": (".shell", "compute_grid_prompt_zeno_flux"),
    "extract_beltrami_lh_latents": (".shell", "extract_beltrami_lh_latents"),
    "extract_beltrami_pullback_canvas": (".shell", "extract_beltrami_pullback_canvas"),
    "extract_grid_beltrami_shape_descriptors": (".shell", "extract_grid_beltrami_shape_descriptors"),
    "infer_arc_output_shape_beltrami": (".shell", "infer_arc_output_shape_beltrami"),
}


def __getattr__(name: str) -> Any:
    if name in _OPTIONAL_LLM_EXPORTS:
        mod_name, attr_name = _OPTIONAL_LLM_EXPORTS[name]
        try:
            mod = importlib.import_module(mod_name, __name__)
        except ImportError as exc:
            raise ImportError(
                f"'{name}' requires optional PyTorch dependencies. Install with `pip install stylo[llm]`."
            ) from exc
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


__all__ = [
    "__version__",
    # Core zero-weight tracker
    "DarkSnailHighSpeedTracker",
    "TrackerConfig",
    "InnovationSpikeGateConfig",
    "verify_formal_theorems",
    # 6-DOF GNC module and symbols
    "gnc_6dof",
    "CLASSIFICATION_NOMINAL",
    "CLASSIFICATION_PENDING_IMPULSE",
    "CLASSIFICATION_STEP_MANEUVER",
    "CLASSIFICATION_GLINT_REJECTED",
    "SpacecraftPlant6DOF",
    "SpacecraftPlantConfig",
    "SyntheticOpticalCamera",
    "SyntheticCameraConfig",
    "DiscreteMorseInnovationGate",
    "ZeroWeightGNCGuidance",
    "GNCGuidanceConfig",
    "quaternion_norm",
    "quaternion_normalize",
    "quaternion_multiply",
    "quaternion_conjugate",
    "quaternion_to_rot_matrix",
    "quaternion_from_two_vectors",
    "run_6dof_terminal_intercept",
    # KF intermittent-drop failure audit bridge
    "kf_failure_audit",
    # Optional [llm] lazy exports
    "BeltramiCallosalShell",
    "PullbackCanvasResult",
    "compute_grid_prompt_zeno_flux",
    "extract_beltrami_lh_latents",
    "extract_beltrami_pullback_canvas",
    "extract_grid_beltrami_shape_descriptors",
    "infer_arc_output_shape_beltrami",
    "SkewSymmetricTriadOperator",
    "verify_pointwise_orthogonality",
    "DarkSnailCanvasReadout",
    "SlowFastTriadCascade",
    "RoPE2DMedoidPooler",
    "ContinuousSpectralFieldReadout",
    "get_continuous_spectral_and_ray_basis",
    "TemporalClockContentSplitter",
    "compute_marginal_wasserstein1_distance",
]
