"""Public API for the license-free Python implementation of NCS-SECMO.

The package exposes shared data types, NCS/TCOA constraint construction, and
the SECMO main loop. Detailed components for the ensemble surrogate, dynamic
epsilon handling, EHVI, and two-stage infill remain available from their
annotated submodules.
"""

from .network_control import build_controllability_constraints
from .secmo import run_secmo
from .types import Population, ProblemData, RunResult, SECMOConfig

__all__ = [
    "Population",
    "ProblemData",
    "RunResult",
    "SECMOConfig",
    "build_controllability_constraints",
    "run_secmo",
]
