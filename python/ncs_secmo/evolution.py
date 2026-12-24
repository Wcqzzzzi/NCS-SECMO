"""Evolutionary search and environmental-selection support for NCS-SECMO.

Sources: ``UniformPoint.m``, ``NDSort.m``, ``TournamentSelection.m``,
``OperatorGA11.m`` and ``EnvironmentalSelectionDLE.m``. Populations use
``(N, D)`` binary decisions and ``(N, M)`` minimized objectives; reference
directions use ``(R, M)``.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np

from .types import Population


def _compositions(total: int, parts: int):
    """Yield all integer compositions used by PlatEMO's NBI reference points."""
    if parts == 1:
        yield (total,)
        return
    for cuts in combinations(range(total + parts - 1), parts - 1):
        positions = (-1,) + cuts + (total + parts - 1,)
        yield tuple(positions[i + 1] - positions[i] - 1 for i in range(parts))


def uniform_points(
    number: int,
    objectives: int,
    method: str = "NBI",
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, int]:
    """Generate the NBI or Latin points used by ``UniformPoint.m``.

    Parameters
    ----------
    number
        Requested number of points.
    objectives
        Objective-space dimension ``M``.
    method
        ``"NBI"`` for reference directions or ``"Latin"`` for importance
        samples.
    rng
        Generator used only by Latin sampling.

    Returns
    -------
    tuple[ndarray, int]
        Generated points ``(R, M)`` and their actual count ``R``. The NBI
        combinatorial lattice may return fewer points than requested.
    """
    rng = np.random.default_rng() if rng is None else rng
    method = method.upper()
    if method == "LATIN":
        ranks = np.argsort(
            np.argsort(rng.random((number, objectives)), axis=0), axis=0
        ) + 1
        points = (rng.random((number, objectives)) + ranks - 1) / number
        return points, points.shape[0]
    if method != "NBI":
        raise ValueError(f"Unsupported UniformPoint method used by SECMO: {method}")

    h1 = 1
    while comb(h1 + objectives - 1, objectives - 1) <= number:
        h1 += 1
    h1 -= 1
    points = np.asarray(list(_compositions(h1, objectives)), dtype=float) / h1
    if h1 < objectives:
        h2 = 0
        while (
            comb(h1 + objectives - 1, objectives - 1)
            + comb(h2 + objectives, objectives - 1)
            <= number
        ):
            h2 += 1
        if h2 > 0:
            second = np.asarray(list(_compositions(h2, objectives)), dtype=float) / h2
            points = np.vstack((points, second / 2 + 1 / (2 * objectives)))
    points = np.maximum(points, 1e-6)
    return points, points.shape[0]


def _dominates(left: np.ndarray, right: np.ndarray) -> bool:
    return bool(np.all(left <= right) and np.any(left < right))


def non_dominated_sort(
    objectives: np.ndarray,
    n_sort: int | float = np.inf,
    constraints: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Assign constrained nondomination fronts as in ``NDSort.m``.

    Parameters
    ----------
    objectives
        Minimized objective values ``(N, M)``.
    n_sort
        Number of candidates that must receive finite front numbers.
    constraints
        Optional constraint values ``(N, C)``; positive entries are
        violations, matching ``NDSort1.m``.

    Returns
    -------
    tuple[ndarray, int]
        Front numbers ``(N,)`` and the largest assigned front. Unassigned
        candidates retain ``inf`` when partial sorting is requested.

    Notes
    -----
    Infeasible candidates are shifted behind the component-wise worst
    objective by their summed positive violation before Pareto comparison.
    """
    values = np.asarray(objectives, dtype=float).copy()
    count = values.shape[0]
    if constraints is not None:
        con = np.asarray(constraints, dtype=float)
        if con.ndim == 1:
            con = con[:, None]
        infeasible = np.any(con > 0, axis=1)
        if np.any(infeasible):
            worst = np.max(values, axis=0)
            violation = np.sum(np.maximum(0, con[infeasible]), axis=1)
            values[infeasible] = worst + violation[:, None]

    target = count if np.isinf(n_sort) else min(int(n_sort), count)
    dominated_by = np.zeros(count, dtype=int)
    dominates = [[] for _ in range(count)]
    for i in range(count):
        for j in range(i + 1, count):
            if _dominates(values[i], values[j]):
                dominates[i].append(j)
                dominated_by[j] += 1
            elif _dominates(values[j], values[i]):
                dominates[j].append(i)
                dominated_by[i] += 1

    front_numbers = np.full(count, np.inf)
    current = np.flatnonzero(dominated_by == 0).tolist()
    assigned = 0
    front = 0
    while current and assigned < target:
        front += 1
        following = []
        for index in current:
            front_numbers[index] = front
            assigned += 1
            for other in dominates[index]:
                dominated_by[other] -= 1
                if dominated_by[other] == 0:
                    following.append(other)
        current = following
    return front_numbers, front


def tournament_selection(
    tournament_size: int,
    selection_count: int,
    *fitness: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Select parent indices with MATLAB lexicographic tournaments.

    Parameters
    ----------
    tournament_size, selection_count
        Competitors per tournament and number of selected parents.
    *fitness
        One or more length-``N`` fitness vectors; earlier vectors have higher
        lexicographic priority.
    rng
        Generator used to sample tournament participants.

    Returns
    -------
    ndarray
        Zero-based parent indices ``(selection_count,)``.
    """
    rng = np.random.default_rng() if rng is None else rng
    fit = np.column_stack([np.asarray(item).reshape(-1) for item in fitness])
    unique, inverse = np.unique(fit, axis=0, return_inverse=True)
    keys = tuple(unique[:, column] for column in range(unique.shape[1] - 1, -1, -1))
    order = np.lexsort(keys)
    ranks = np.empty(order.size, dtype=int)
    ranks[order] = np.arange(order.size)
    parents = rng.integers(
        0, fit.shape[0], size=(int(tournament_size), int(selection_count))
    )
    best = np.argmin(ranks[inverse[parents]], axis=0)
    return parents[best, np.arange(int(selection_count))]


def binary_genetic_operator(
    parents: np.ndarray,
    crossover_probability: float = 0.9,
    mutation_probability: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply uniform crossover and bit-flip mutation to binary parents.

    Parameters
    ----------
    parents
        Parent decisions ``(N, D)`` arranged as two equally sized mating sets.
    crossover_probability
        Probability that a parent pair exchanges sampled bits.
    mutation_probability
        Per-bit mutation probability; ``None`` selects ``1/D``.
    rng
        Generator shared with the SECMO main loop.

    Returns
    -------
    ndarray
        Binary offspring matrix with ``2*floor(N/2)`` rows and ``D`` columns.

    Notes
    -----
    MATLAB passes ``{0.9,30,1/D,20}``; only crossover and bit-flip mutation
    parameters affect binary encoding.
    """
    rng = np.random.default_rng() if rng is None else rng
    parent = np.asarray(parents, dtype=int)
    half = parent.shape[0] // 2
    first = parent[:half]
    second = parent[half : 2 * half]
    number, dimensions = first.shape
    mutation_probability = (
        1 / dimensions if mutation_probability is None else mutation_probability
    )
    exchange = rng.random((number, dimensions)) < 0.5
    exchange[rng.random(number) > crossover_probability] = False
    child1 = first.copy()
    child2 = second.copy()
    child1[exchange] = second[exchange]
    child2[exchange] = first[exchange]
    offspring = np.vstack((child1, child2))
    mutation = rng.random(offspring.shape) < mutation_probability
    offspring[mutation] = 1 - offspring[mutation]
    return offspring


def _stable_unique_indices(values: np.ndarray) -> np.ndarray:
    seen = set()
    selected = []
    for index, row in enumerate(np.asarray(values)):
        key = tuple(row.tolist())
        if key not in seen:
            seen.add(key)
            selected.append(index)
    return np.asarray(selected, dtype=int)


def matlab_inverse_rank_indices(values: np.ndarray, count: int) -> np.ndarray:
    """Preserve two consecutive MATLAB ``sort`` calls used by infill selection.

    Parameters
    ----------
    values
        One scalar ranking value per candidate.
    count
        Maximum number of indices returned.

    Returns
    -------
    ndarray
        Zero-based inverse-rank indices selected exactly as the translated
        MATLAB statements, rather than a conventional ``argsort`` prefix.
    """
    order = np.argsort(np.asarray(values).reshape(-1), kind="stable")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    return inverse[: min(int(count), inverse.size)]


def _last_reference_selection(
    accepted: np.ndarray,
    last_front: np.ndarray,
    count: int,
    reference_points: np.ndarray,
    ideal_point: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply the reference-direction niching used for the final front.

    ``accepted`` and ``last_front`` contain objective rows already selected
    and tied on the last admissible nondomination front. The implementation
    normalizes objectives with MATLAB extreme points/intercepts, associates
    candidates to their nearest NBI direction, and fills the remaining
    ``count`` slots by least-occupied niches. This translates ``LastSelection``
    nested in ``EnvironmentalSelectionDLE.m``.
    """
    combined = np.vstack((accepted, last_front))
    number, objectives = combined.shape
    accepted_count = accepted.shape[0]
    weights = np.full((objectives, objectives), 1e-6) + np.eye(objectives)
    extreme = np.asarray(
        [np.argmin(np.max(combined / weights[i], axis=1)) for i in range(objectives)]
    )
    try:
        hyperplane = np.linalg.solve(combined[extreme], np.ones(objectives))
        intercept = 1 / hyperplane
    except np.linalg.LinAlgError:
        intercept = np.max(combined, axis=0)
    if np.any(~np.isfinite(intercept)):
        intercept = np.max(combined, axis=0)
    denominator = intercept - ideal_point
    denominator[np.abs(denominator) < np.finfo(float).eps] = 1.0
    normalized = (combined - ideal_point) / denominator
    pop_norm = np.linalg.norm(normalized, axis=1, keepdims=True)
    ref_norm = np.linalg.norm(reference_points, axis=1, keepdims=True).T
    cosine = normalized @ reference_points.T / np.maximum(
        pop_norm * ref_norm, np.finfo(float).eps
    )
    cosine = np.clip(cosine, -1, 1)
    distance = pop_norm * np.sqrt(np.maximum(0, 1 - cosine**2))
    nearest = np.argmin(distance, axis=1)
    nearest_distance = distance[np.arange(number), nearest]
    occupancy = np.bincount(
        nearest[:accepted_count], minlength=reference_points.shape[0]
    )
    choose = np.zeros(last_front.shape[0], dtype=bool)
    available = np.ones(reference_points.shape[0], dtype=bool)
    while np.sum(choose) < count and np.any(available):
        candidates = np.flatnonzero(available)
        least = candidates[occupancy[candidates] == np.min(occupancy[candidates])]
        reference = int(rng.choice(least))
        possible = np.flatnonzero(
            (~choose) & (nearest[accepted_count:] == reference)
        )
        if possible.size:
            if occupancy[reference] == 0:
                picked = possible[
                    np.argmin(nearest_distance[accepted_count + possible])
                ]
            else:
                picked = int(rng.choice(possible))
            choose[picked] = True
            occupancy[reference] += 1
        else:
            available[reference] = False
    if np.sum(choose) < count:
        remaining = np.flatnonzero(~choose)[: count - int(np.sum(choose))]
        choose[remaining] = True
    return choose


def environmental_selection(
    population: Population,
    target_size: int,
    reference_points: np.ndarray,
    ideal_point: np.ndarray,
    initial_epsilon: np.ndarray,
    epsilon: np.ndarray,
    rng: np.random.Generator | None = None,
) -> Population:
    """Reduce a candidate archive using ``EnvironmentalSelectionDLE.m``.

    Parameters
    ----------
    population
        Candidate archive with aligned ``(N, D)`` decisions, ``(N, M)``
        objectives, violations, and uncertainty.
    target_size
        Maximum number of survivors.
    reference_points
        NBI reference directions ``(R, M)``.
    ideal_point
        Current objective-wise ideal point ``(M,)``.
    initial_epsilon, epsilon
        Scaling and current boundary for dynamic constraint handling.
    rng
        Generator used for reference-direction tie breaking.

    Returns
    -------
    Population
        Stable-unique survivors, with all fields subset by the same indices.

    Notes
    -----
    When epsilon-feasible candidates exceed the target size, constrained
    nondomination and NSGA-III-style reference niching are applied. Otherwise
    survivors are determined by the original normalized-violation ranking.
    """
    from .epsilon_constraint import epsilon_feasible, normalized_violation

    rng = np.random.default_rng() if rng is None else rng
    population = population.subset(_stable_unique_indices(population.decisions))
    size = min(int(target_size), population.decisions.shape[0])
    feasible = epsilon_feasible(population.violations, epsilon)
    if np.sum(feasible) > size:
        population = population.subset(feasible)
        cv = normalized_violation(population.violations, initial_epsilon)
        fronts, last_number = non_dominated_sort(
            np.column_stack((population.objectives, cv)), n_sort=size
        )
        selected = fronts < last_number
        last = np.flatnonzero(fronts == last_number)
        choose = _last_reference_selection(
            population.objectives[selected],
            population.objectives[last],
            size - int(np.sum(selected)),
            np.asarray(reference_points, dtype=float),
            np.asarray(ideal_point, dtype=float),
            rng,
        )
        selected[last[choose]] = True
        return population.subset(selected)
    cv = normalized_violation(population.violations, initial_epsilon)
    return population.subset(matlab_inverse_rank_indices(cv, size))


def stable_unique_population(population: Population) -> Population:
    """Remove duplicate decisions like MATLAB ``unique(...,'rows','stable')``.

    Parameters
    ----------
    population
        Candidate population that may contain repeated decision rows.

    Returns
    -------
    Population
        Population containing only the first occurrence of each decision.

    Notes
    -----
    The first occurrence of each decision row is retained, and the identical
    indices are applied to objectives, violations, and uncertainty.
    """
    return population.subset(_stable_unique_indices(population.decisions))
