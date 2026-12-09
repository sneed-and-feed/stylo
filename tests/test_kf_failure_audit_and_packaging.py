"""Tests for stylo packaging hygiene (no darksnail collision, numpy-only tracker, gnc_6dof export)
and Bridge 1 (`kf_failure_audit`: Epstein staircase, O(k^5 dt^5) unit-Jordan growth, native symmetry).

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import math
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

from darksnail import (
    DarkSnailHighSpeedTracker,
    SpacecraftPlant6DOF,
    gnc_6dof,
    kf_failure_audit,
)
from darksnail.kf_failure_audit import (
    StyloEKFBlockSpec,
    audit_native_stylo_glint_drops,
    audit_unit_jordan_k5_growth,
    classify_stylo_parameter_sweep,
    closed_form_open_loop_pos_var,
    epstein_burst_drop_staircase,
    riccati_steady_state_3x3,
    run_full_stylo_kf_audit,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStyloPackagingAndExports:
    """Verify pyproject.toml namespace fix, optional [llm] extras, and gnc_6dof exports."""

    def test_pyproject_no_darksnail_collision_and_llm_extra(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = data["project"]
        assert project["name"] == "stylo"

        deps = [d.lower() for d in project["dependencies"]]
        assert any(d.startswith("numpy") for d in deps)
        assert not any(d.startswith("torch") for d in deps), "torch must live in optional [llm] extra"
        assert not any(d.startswith("safetensors") for d in deps), "safetensors must live in optional [llm] extra"

        llm_extra = [d.lower() for d in project["optional-dependencies"]["llm"]]
        assert any(d.startswith("torch") for d in llm_extra)
        assert any(d.startswith("safetensors") for d in llm_extra)

        setuptools_cfg = data["tool"]["setuptools"]
        assert setuptools_cfg.get("packages") == ["stylo"]
        assert setuptools_cfg.get("package-dir") == {"stylo": "darksnail"}
        assert "packages.find" not in setuptools_cfg

    def test_gnc_6dof_exported_at_package_root(self):
        assert hasattr(gnc_6dof, "SpacecraftPlant6DOF")
        assert SpacecraftPlant6DOF is gnc_6dof.SpacecraftPlant6DOF
        assert hasattr(kf_failure_audit, "epstein_burst_drop_staircase")

    def test_numpy_only_import_and_tracker_execution_without_torch(self):
        """Run a fresh subprocess with torch & safetensors blocked to prove numpy-only execution."""
        script = (
            "import sys, numpy as np\n"
            "for mod in ('torch', 'safetensors', 'scipy', 'scipy.optimize'):\n"
            "    sys.modules[mod] = None\n"
            "import darksnail\n"
            "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n"
            "assert hasattr(darksnail, 'gnc_6dof')\n"
            "assert hasattr(darksnail, 'SpacecraftPlant6DOF')\n"
            "tr = darksnail.DarkSnailHighSpeedTracker(backend='numpy')\n"
            "frame = np.zeros((32, 32), dtype=np.float32)\n"
            "frame[16, 16] = 1.0\n"
            "out = tr.update(frame, dt=1.0/60.0)\n"
            "assert isinstance(out, dict)\n"
            "res = tr.verify_formal_theorems()\n"
            "assert res['all_passed'] is True\n"
            "plant = darksnail.SpacecraftPlant6DOF()\n"
            "assert abs(darksnail.quaternion_norm(plant.q) - 1.0) < 1e-12\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"numpy-only subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


class TestKFFailureAuditBridge:
    """Verify Epstein burst-drop staircase, O(k^5 dt^5) growth, native symmetry, and sweep hook."""

    def test_steady_state_240hz_and_epstein_staircase_monotonic(self):
        spec = StyloEKFBlockSpec(dt=1.0 / 240.0)
        ss = riccati_steady_state_3x3(spec)
        assert ss["converged"] is True
        # Matches verified 240 Hz stylo steady-state P_bar_pos ~ 0.005801
        assert 0.0050 < ss["pos_var_bar"] < 0.0065
        assert np.allclose(ss["P_bar"], ss["P_bar"].T, atol=1e-15)

        tolerances = [0.005, 0.006, 0.0075, 0.01, 0.05, 0.5]
        res = epstein_burst_drop_staircase(tolerances, spec=spec, metric="pos_var")
        assert res["asymptotic_sinopoli_lambda_c"] == 0.0
        assert res["unit_jordan_spectral_radius"] == 1.0

        rows = res["staircase"]
        assert rows[0]["k_max"] == -1  # M=0.005 < P_bar_pos ~ 0.0058
        k_maxes = [r["k_max"] for r in rows]
        assert k_maxes == sorted(k_maxes), f"k_max(M) staircase must be non-decreasing: {k_maxes}"
        assert rows[-1]["k_max"] > rows[1]["k_max"]
        for row in rows[1:]:
            assert row["k_min"] == row["k_max"] + 1
            assert row["metric_at_k_max"] <= row["M"] < row["metric_at_k_min"]
            assert 0.0 < row["gamma_required"] < 1.0

    def test_unit_jordan_k5_dt5_growth_and_exact_closed_form(self):
        spec = StyloEKFBlockSpec(dt=1.0 / 240.0)
        audit = audit_unit_jordan_k5_growth(
            k_values=(10, 20, 50, 100, 500, 2000, 5000, 10000),
            spec=spec,
        )
        assert audit["max_rel_closed_form_err"] < 1e-12
        # Tail log-log slope converges to 5.0 as O(k^5 dt^5) dominates O(k^4 dt^4)
        assert 4.85 < audit["empirical_tail_exponent"] < 5.05
        # Verify 20-drop pos variance matches empirical reference (~0.007544 at 240 Hz)
        sample_20 = [s for s in audit["samples"] if int(s["k"]) == 20][0]
        assert math.isclose(sample_20["iterated_pos_var"], 0.007544, rel_tol=2e-2)
        assert math.isclose(
            closed_form_open_loop_pos_var(0, riccati_steady_state_3x3(spec)["P_bar"], spec),
            audit["P_bar_pos_var"],
            rel_tol=1e-14,
        )

    def test_native_stylo_covariance_symmetry_under_glint_drops(self):
        res = audit_native_stylo_glint_drops(n_steps=200, glint_period=7, dt=1.0 / 60.0)
        if not res["native_available"]:
            pytest.skip("Native darksnail_tracker_rs library not compiled yet")
        assert res["max_asymmetry"] == 0.0
        assert res["min_eigenvalue"] >= -1e-6
        assert res["classifications"]["pending_impulse"] > 0
        assert res["classifications"]["glint_rejected"] > 0

    def test_parameter_sweep_classification_builtin_and_optional_kfclass(self):
        spec = StyloEKFBlockSpec(dt=1.0 / 240.0)
        steady_pos = riccati_steady_state_3x3(spec)["pos_var_bar"]
        out = classify_stylo_parameter_sweep(
            R2=steady_pos * 2.0,
            sweep_param="r_scale",
            base_spec=spec,
            log10_lo=-2.0,
            log10_hi=2.0,
        )
        assert out["class_name"] == "upper ray"
        assert len(out["components_theta"]) == 1

        # Also test full audit end-to-end
        full = run_full_stylo_kf_audit(dt=1.0 / 240.0)
        assert full["steady_state"]["converged"] is True
        assert full["parameter_sweep_classification"]["class_name"] == "upper ray"

        # If KF-Classification-Application scratch clone is present, exercise live kfclass hook!
        kf_scratch = Path(
            r"C:\Users\x\.gemini\antigravity\brain\20c1b14f-b093-44f2-b651-39d9b9900780"
            r"\scratch\redwing_repos\KF-Classification-Application"
        )
        if (kf_scratch / "kfclass" / "core.py").exists():
            kf_out = classify_stylo_parameter_sweep(
                R2=steady_pos * 2.0,
                sweep_param="r_scale",
                base_spec=spec,
                log10_lo=-2.0,
                log10_hi=2.0,
                kfclass_path=str(kf_scratch),
            )
            assert kf_out["backend"] == "kfclass"
            assert kf_out["class_name"] == "upper ray"
