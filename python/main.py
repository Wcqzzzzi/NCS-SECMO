"""Orchestrate one patient-specific NCS-SECMO run.

This module is the callable Python counterpart of MATLAB ``Main.m``. It keeps
data loading, network-control preprocessing, optimization, and optional MAT
output behind one public function while leaving the scientific algorithms in
the ``ncs_secmo`` package.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import savemat

from ncs_secmo.data_io import load_brca_problem
from ncs_secmo.secmo import run_secmo
from ncs_secmo.types import ProblemData, RunResult, SECMOConfig


def _save_mat_result(
    output_path: str | Path,
    result: RunResult,
    problem: ProblemData,
) -> None:
    """Save the available ``Main.m`` outputs with MATLAB-compatible fields.

    ``A1`` uses the original MATLAB field names ``D``, ``F``, ``cV``, ``C``,
    and ``MSE``. Python node indices are converted back to one-based values at
    this file boundary for ``BB`` and ``CC``; in-memory indices remain
    zero-based everywhere else.
    """
    path = Path(output_path).expanduser()
    if path.suffix.lower() != ".mat":
        raise ValueError("output_path must end with .mat")

    population = result.population
    if (
        population.objectives is None
        or population.violations is None
        or population.uncertainty is None
    ):
        raise ValueError("The final population is incomplete and cannot be saved")

    decisions = np.asarray(population.decisions)
    objectives = np.asarray(population.objectives)
    violations = np.asarray(population.violations)
    uncertainty = np.asarray(population.uncertainty)
    if not (
        decisions.shape[0]
        == objectives.shape[0]
        == violations.shape[0]
        == uncertainty.shape[0]
    ):
        raise ValueError("Final population arrays must contain the same row count")

    path.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        path,
        {
            "A1": {
                "D": decisions,
                "F": objectives,
                "cV": violations,
                "C": violations,
                "MSE": uncertainty,
            },
            "FE": np.asarray([[result.evaluations]], dtype=int),
            "Cons": np.asarray(problem.cons),
            "CC": (
                np.asarray(problem.target_nodes, dtype=int).reshape(-1, 1) + 1
            ),
            "BB": (
                np.flatnonzero(np.asarray(problem.label).reshape(-1) != 0)
                .reshape(-1, 1)
                + 1
            ),
        },
        do_compression=True,
    )


def main(
    data_root: str | Path,
    sample_id: int = 1,
    *,
    config: SECMOConfig | None = None,
    output_path: str | Path | None = None,
) -> RunResult:
    """Run the complete Python counterpart of MATLAB ``Main.m``.

    Parameters
    ----------
    data_root
        Extracted ``python/data`` directory containing the BRCA networks,
        labels, reliable GIN interactions, and expression matrices.
    sample_id
        One-based patient number used in the original MATLAB filenames.
    config
        NCS-SECMO parameters. ``None`` selects the defaults translated from
        ``NCS_SECMO_EA.m``.
    output_path
        Optional ``.mat`` result path. No output file is created when omitted.

    Returns
    -------
    RunResult
        Final population, expensive-evaluation count, epsilon history, and
        infill history.

    Notes
    -----
    ``config.random_seed`` is shared by network preprocessing and the
    evolutionary optimizer so that both stochastic stages are reproducible.
    """
    effective_config = SECMOConfig() if config is None else config
    problem = load_brca_problem(
        data_root,
        sample_id,
        random_seed=effective_config.random_seed,
    )
    result = run_secmo(problem, effective_config)
    if output_path is not None:
        _save_mat_result(output_path, result, problem)
    return result
