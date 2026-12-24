"""Dynamic epsilon-constraint handling used by NCS-SECMO.

This module translates ``Calcv.m`` and ``ReduceBoundary.m`` together with the
epsilon-feasibility tests in ``EnvironmentalSelectionDLE.m`` and
``EnvironmentalSelec5realE.m``. Decisions have shape ``(N, D)`` and the
linearized target-control matrix ``Cons`` has shape ``(T, D)``.
"""

from __future__ import annotations

import numpy as np


def constraint_violation(decisions: np.ndarray, cons: np.ndarray) -> np.ndarray:
    """Count target-control rows not covered by each candidate.

    Parameters
    ----------
    decisions
        Candidate selections ``(N, D)``; values above 0.5 are binarized to 1.
    cons
        Controllability coverage matrix ``(T, D)`` from ``Main.m``.

    Returns
    -------
    ndarray
        Violation counts ``(N, 1)``. For candidate ``x_i``, the value is
        ``sum_j I((Cons @ x_i)[j] < 1)``, exactly as in ``Calcv.m``.
    """
    binary = (np.asarray(decisions, dtype=float) > 0.5).astype(int)
    values = np.asarray(cons, dtype=float) @ binary.T
    return np.sum(values < 1, axis=0, dtype=int).reshape(-1, 1)


def reduce_epsilon_boundary(
    initial_epsilon: np.ndarray,
    iteration: int,
    max_iteration: int,
    exponent: float = 5.0,
) -> np.ndarray:
    """Reduce the admissible violation boundary over the evaluation budget.

    Parameters
    ----------
    initial_epsilon
        Initial per-constraint boundary derived from the first population.
    iteration, max_iteration
        Current and terminal epsilon-reduction iterations.
    exponent
        Shape exponent ``cp``; the MATLAB default is 5.

    Returns
    -------
    ndarray
        Non-negative epsilon boundary with the same shape as the input.

    Notes
    -----
    This is a direct numerical translation of ``ReduceBoundary.m`` including
    its ``1e-8`` offset and near-zero safeguards.
    """
    initial = np.asarray(initial_epsilon, dtype=float)
    z = 1e-8
    near_zero = 1e-15
    scale = max_iteration / np.power(np.log((initial + z) / z), 1.0 / exponent)
    scale = np.where(scale == 0, near_zero, scale)
    value = initial * np.exp(-np.power(iteration / scale, exponent))
    value = np.where(np.abs(value - z) < near_zero, z, value)
    return np.maximum(value - z, 0)


def epsilon_feasible(violations: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    """Return the MATLAB epsilon-feasibility mask for every candidate.

    Parameters
    ----------
    violations
        Constraint values ``(N, C)``.
    epsilon
        Current admissible boundary, broadcastable across candidates.

    Returns
    -------
    ndarray
        Boolean mask ``(N,)`` that is true when all positive violations are
        no larger than ``epsilon``.
    """
    violation = np.maximum(0, np.asarray(violations, dtype=float))
    return np.all(violation <= np.asarray(epsilon, dtype=float), axis=1)


def normalized_violation(
    violations: np.ndarray, initial_epsilon: np.ndarray
) -> np.ndarray:
    """Normalize positive violations for environmental selection.

    Parameters
    ----------
    violations
        Candidate constraint values ``(N, C)``.
    initial_epsilon
        Per-constraint scaling values ``(C,)``.

    Returns
    -------
    ndarray
        Mean normalized violation for each candidate, shaped ``(N,)``.
    """
    violation = np.maximum(0, np.asarray(violations, dtype=float))
    denominator = np.asarray(initial_epsilon, dtype=float)
    denominator = np.where(denominator == 0, 1.0, denominator)
    return np.mean(violation / denominator, axis=1)
