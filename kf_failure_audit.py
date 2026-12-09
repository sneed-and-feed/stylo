"""
Root entry point & re-export shim for `stylo.kf_failure_audit` (CC0-1.0).

Allows running `python kf_failure_audit.py` directly from the `stylo` repository root
or importing `kf_failure_audit` alongside `stylo.kf_failure_audit` / `darksnail.kf_failure_audit`.
"""

from __future__ import annotations

import json

try:
    from stylo.kf_failure_audit import *  # noqa: F401, F403
    from stylo.kf_failure_audit import __all__, run_full_stylo_kf_audit
except ImportError:
    from darksnail.kf_failure_audit import *  # noqa: F401, F403
    from darksnail.kf_failure_audit import __all__, run_full_stylo_kf_audit


if __name__ == "__main__":
    print(json.dumps(run_full_stylo_kf_audit(), indent=2))
