"""Two-stage Infill Sampling component of NCS-SECMO.

The implementation translates ``EnvironmentalSelec5realE.m``. Before 80% of
the expensive-evaluation budget, the early stage prioritizes epsilon-feasible
convergence. The late stage invokes EHVI to balance convergence and diversity,
matching Algorithm 3 in the manuscript.
"""

from __future__ import annotations

import numpy as np

from .ehvi import select_by_ehvi
from .epsilon_constraint import epsilon_feasible, normalized_violation
from .evolution import (
    matlab_inverse_rank_indices,
    non_dominated_sort,
    stable_unique_population,
)
from .types import Population


def select_early_stage(
    population: Population,
    initial_epsilon: np.ndarray,
    epsilon: np.ndarray,
    selection_count: int,
) -> Population:
    """Apply the convergence-oriented early infill stage.

    Parameters
    ----------
    population
        Surrogate-evaluated candidates with ``(N, D)`` decisions.
    initial_epsilon, epsilon
        Initial and current dynamic constraint boundaries.
    selection_count
        Maximum number of candidates to evaluate expensively.

    Returns
    -------
    Population
        At most ``selection_count`` candidates selected by the ``flag == 0``
        branch of ``EnvironmentalSelec5realE.m``.

    Notes
    -----
    If too few candidates are epsilon-feasible, normalized violation is used.
    Otherwise the first constrained nondominated front is retained and filled
    by the smallest normalized violation.
    """
    target = min(int(selection_count), population.decisions.shape[0])
    feasible = epsilon_feasible(population.violations, epsilon)
    cv = normalized_violation(population.violations, initial_epsilon)
    if np.sum(feasible) < target:
        return population.subset(matlab_inverse_rank_indices(cv, target))

    feasible_population = population.subset(feasible)
    feasible_cv = normalized_violation(
        feasible_population.violations, initial_epsilon
    )
    fronts, _ = non_dominated_sort(
        feasible_population.objectives,
        n_sort=feasible_population.decisions.shape[0],
        constraints=feasible_cv[:, None],
    )
    first_count = int(np.sum(fronts == 1))
    if first_count >= target:
        return feasible_population.subset(
            matlab_inverse_rank_indices(feasible_cv, target)
        )

    first = feasible_population.subset(fronts == 1)
    remaining = feasible_population.subset(fronts != 1)
    remaining_cv = normalized_violation(remaining.violations, initial_epsilon)
    fill = remaining.subset(
        matlab_inverse_rank_indices(remaining_cv, target - first_count)
    )
    return Population.concatenate(first, fill)


def select_late_stage(
    population: Population,
    initial_epsilon: np.ndarray,
    epsilon: np.ndarray,
    real_pareto_front: np.ndarray,
    samples: np.ndarray,
    sample_dominance: np.ndarray,
    random_probability: float,
    selection_count: int,
    rng: np.random.Generator,
) -> Population:
    """Apply the EHVI-guided late infill stage.

    Parameters
    ----------
    population
        Surrogate-evaluated candidates with objectives and uncertainty.
    initial_epsilon, epsilon
        Initial and current dynamic constraint boundaries.
    real_pareto_front
        Expensively evaluated nondominated objectives ``(P, M)``.
    samples, sample_dominance
        Importance samples and their dominance relation used by EHVI.
    random_probability, selection_count
        Candidate-pool randomization and expensive-evaluation batch size.
    rng
        Generator shared with the main SECMO run.

    Returns
    -------
    Population
        Candidates from the ``flag == 1`` branch of
        ``EnvironmentalSelec5realE.m``.
    """
    target = min(int(selection_count), population.decisions.shape[0])
    feasible = epsilon_feasible(population.violations, epsilon)
    if np.sum(feasible) < target:
        cv = normalized_violation(population.violations, initial_epsilon)
        return population.subset(matlab_inverse_rank_indices(cv, target))

    feasible_population = population.subset(feasible)
    selected = select_by_ehvi(
        feasible_population.decisions,
        feasible_population.objectives,
        feasible_population.uncertainty,
        real_pareto_front,
        samples,
        sample_dominance,
        random_probability=random_probability,
        selection_count=target,
        rng=rng,
    )
    return feasible_population.subset(selected)


def select_infill_candidates(
    population: Population,
    initial_epsilon: np.ndarray,
    epsilon: np.ndarray,
    real_pareto_front: np.ndarray,
    samples: np.ndarray,
    sample_dominance: np.ndarray,
    stage: str,
    random_probability: float = 0.3,
    selection_count: int = 3,
    rng: np.random.Generator | None = None,
) -> Population:
    """Dispatch Algorithm 3 after stable duplicate removal.

    Parameters
    ----------
    population
        Surrogate-evaluated candidate population.
    initial_epsilon, epsilon
        Dynamic constraint-boundary state.
    real_pareto_front, samples, sample_dominance
        EHVI inputs used by the late stage.
    stage
        Either ``"early"`` or ``"late"``; the main loop switches at 80% of
        the expensive-evaluation budget.
    random_probability, selection_count, rng
        Late-stage pool randomization, batch size, and random generator.

    Returns
    -------
    Population
        Unique candidates chosen for expensive objective evaluation.
    """
    rng = np.random.default_rng() if rng is None else rng
    population = stable_unique_population(population)
    if stage == "early":
        return select_early_stage(
            population, initial_epsilon, epsilon, selection_count
        )
    if stage == "late":
        return select_late_stage(
            population,
            initial_epsilon,
            epsilon,
            real_pareto_front,
            samples,
            sample_dominance,
            random_probability,
            selection_count,
            rng,
        )
    raise ValueError("stage must be 'early' or 'late'")
