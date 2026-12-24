"""Expected Hypervolume Improvement (EHVI) component of NCS-SECMO.

Sources: ``CalEHVI.m`` and ``ENVIROCalEHVI.m``. The importance-sampling
calculation and convergence/diversity candidate filtering are preserved. For
``M=3`` objectives, sampled points have shape ``(S, M)`` and candidate
predictions/uncertainties have shape ``(N, M)``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm


def expected_hypervolume_improvement(
    real_pareto_front: np.ndarray,
    predicted_objectives: np.ndarray,
    prediction_mse: np.ndarray,
    samples: np.ndarray,
    sample_dominance: np.ndarray,
) -> np.ndarray:
    """Estimate EHVI with the importance samples used by ``CalEHVI.m``.

    Parameters
    ----------
    real_pareto_front
        Expensively evaluated nondominated objective vectors ``(P, M)``.
    predicted_objectives, prediction_mse
        Surrogate means and uncertainty measures for ``N`` candidates, each
        shaped ``(N, M)``.
    samples
        Importance samples ``(S, M)`` in the objective region.
    sample_dominance
        Boolean matrix ``(S, S)`` identifying samples dominated by each sample.

    Returns
    -------
    ndarray
        Expected improvement score ``(N,)``; larger values are preferred.

    Notes
    -----
    Objectives and uncertainty are normalized jointly against the real and
    predicted ranges. For each candidate, the MATLAB formulation sums the
    nondominated sample-improvement counts weighted by products of normal
    probability densities.
    """
    real = np.asarray(real_pareto_front, dtype=float).copy()
    predicted = np.asarray(predicted_objectives, dtype=float).copy()
    mse = np.asarray(prediction_mse, dtype=float)
    samples = np.asarray(samples, dtype=float)
    dominance = np.asarray(sample_dominance)
    combined = np.vstack((real, predicted))
    minimum = np.min(combined, axis=0)
    maximum = np.max(combined, axis=0)
    scale = maximum - minimum
    scale[scale == 0] = 1.0
    predicted = (predicted - minimum) / scale
    real = (real - minimum) / scale
    sigma = np.sqrt(np.maximum(mse / (scale**2), 0))

    dominated = np.zeros((real.shape[0], samples.shape[0]), dtype=bool)
    for index, point in enumerate(real):
        dominated[index] = np.all(point - samples <= 0, axis=1)
    nondominated_mask = np.sum(dominated, axis=0) == 0
    nondominated_samples = samples[nondominated_mask]
    nondominated_dominance = dominance[np.ix_(nondominated_mask, nondominated_mask)]
    improvement = np.sum(nondominated_dominance, axis=1)

    expected = np.ones(predicted.shape[0])
    for index in range(predicted.shape[0]):
        if nondominated_samples.size == 0 or np.any(sigma[index] == 0):
            expected[index] = 0
            continue
        probability = np.ones(nondominated_samples.shape[0])
        for objective in range(predicted.shape[1]):
            probability *= norm.pdf(
                nondominated_samples[:, objective],
                loc=predicted[index, objective],
                scale=sigma[index, objective],
            )
        expected[index] = np.sum(improvement * probability)
    return expected


def select_by_ehvi(
    decisions: np.ndarray,
    predicted_objectives: np.ndarray,
    prediction_mse: np.ndarray,
    real_pareto_front: np.ndarray,
    samples: np.ndarray,
    sample_dominance: np.ndarray,
    random_probability: float = 0.3,
    selection_count: int = 3,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Select late-stage candidates using ``ENVIROCalEHVI.m``.

    Parameters
    ----------
    decisions
        Candidate decisions ``(N, D)`` used for stable duplicate removal.
    predicted_objectives, prediction_mse
        Surrogate outputs ``(N, M)``.
    real_pareto_front
        Expensive nondominated front ``(P, M)``.
    samples, sample_dominance
        Importance samples ``(S, M)`` and their dominance matrix ``(S, S)``.
    random_probability
        Upper fraction controlling the EHVI-ranked candidate pool.
    selection_count
        Maximum number of unique candidates returned.
    rng
        Generator for the randomized candidate-pool size.

    Returns
    -------
    ndarray
        Zero-based indices of selected candidates, shaped at most
        ``(selection_count,)``.

    Notes
    -----
    EHVI supplies convergence ranking; distance from the real Pareto front
    then supplies diversity ranking before MATLAB-style stable uniqueness.
    """
    rng = np.random.default_rng() if rng is None else rng
    expected = expected_hypervolume_improvement(
        real_pareto_front,
        predicted_objectives,
        prediction_mse,
        samples,
        sample_dominance,
    )
    order = np.argsort(-expected, kind="stable")
    candidate_count = max(
        int(np.round(expected.size * rng.uniform(0, random_probability))),
        int(selection_count),
    )
    candidate_count = min(candidate_count, expected.size)
    candidates = order[:candidate_count]
    distance = cdist(
        np.asarray(predicted_objectives)[candidates],
        np.asarray(real_pareto_front),
    )
    minimum_distance = np.min(distance, axis=1)
    local = np.argsort(-minimum_distance, kind="stable")[
        : min(selection_count, minimum_distance.size)
    ]
    selected = candidates[local]

    # MATLAB applies unique(PnewDec,'rows'). Keep the matching original index.
    seen = set()
    unique = []
    for index in selected:
        key = tuple(np.asarray(decisions)[index].tolist())
        if key not in seen:
            seen.add(key)
            unique.append(int(index))
    return np.asarray(unique, dtype=int)
