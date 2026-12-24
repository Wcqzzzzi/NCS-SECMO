"""SECMO Main Framework translated from ``NCS_SECMO_EA.m``.

Execution follows Algorithm 2: initialization and expensive evaluation,
ensemble-surrogate construction, dynamic epsilon handling, surrogate-guided
evolution, two-stage infill, expensive reevaluation, and environmental
selection. Candidate decisions have shape ``(N, D)`` and the three minimized
objectives have shape ``(N, 3)``.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from .ensemble_surrogate import EnsembleSurrogate, normalize_decisions
from .epsilon_constraint import constraint_violation, reduce_epsilon_boundary
from .evolution import (
    binary_genetic_operator,
    environmental_selection,
    non_dominated_sort,
    tournament_selection,
    uniform_points,
)
from .objectives import evaluate_objectives
from .two_stage_infill import select_infill_candidates
from .types import Population, ProblemData, RunResult, SECMOConfig


def _importance_samples(
    count: int,
    objectives: int,
    lower: float,
    upper: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the Latin importance samples used by late-stage EHVI.

    Returns samples ``(S, M)`` and the Boolean sample-dominance matrix
    ``(S, S)`` called ``S_S`` in ``NCS_SECMO_EA.m``.
    """
    samples, _ = uniform_points(count, objectives, "Latin", rng)
    samples = samples * (upper - lower) + lower
    dominance = np.zeros((count, count), dtype=bool)
    for index in range(count):
        dominance[index] = np.all(samples[index] - samples <= 0, axis=1)
    return samples, dominance


def run_secmo(
    problem: ProblemData,
    config: SECMOConfig | None = None,
) -> RunResult:
    """Execute Algorithm 2 using the MATLAB equations and defaults.

    Parameters
    ----------
    problem
        Patient-specific labels, controllability matrix ``(T, D)``, adjacency
        ``(D, D)``, target indices, and expression states.
    config
        Evaluation budgets and surrogate/infill parameters. ``None`` uses the
        values translated from ``NCS_SECMO_EA.m``.

    Returns
    -------
    RunResult
        Final population, expensive function-evaluation count ``FE``, and the
        epsilon/infill history recorded after each archive update.

    Notes
    -----
    The same random generator drives initialization, surrogate splitting,
    genetic operators, and infill selection. The main loop switches from the
    convergence-oriented early stage to EHVI when normalized progress reaches
    ``config.stage_boundary`` (0.8 in MATLAB).
    """
    config = SECMOConfig() if config is None else config
    rng = np.random.default_rng(config.random_seed)
    dimensions = np.asarray(problem.cons).shape[1]
    objective_count = 3
    lower = np.zeros(dimensions)
    upper = np.ones(dimensions)
    reference_points, population_size = uniform_points(
        config.population_size, objective_count, rng=rng
    )

    # MATLAB lines 23-36: initialize and perform expensive evaluation.
    decisions = rng.integers(0, 2, size=(population_size, dimensions))
    for column in range(dimensions):
        if np.sum(decisions[:, column]) == 0:
            decisions[rng.integers(0, population_size), column] = 1
    objectives = evaluate_objectives(decisions, problem)
    violations = constraint_violation(decisions, problem.cons)
    population = Population(
        decisions=decisions,
        objectives=objectives,
        violations=violations,
        uncertainty=np.zeros((population_size, objective_count)),
    )
    evaluations = population.decisions.shape[0]
    initial_epsilon = np.max(np.maximum(0, violations), axis=0).astype(float)
    initial_epsilon[initial_epsilon == 0] = 1
    epsilon_history: list[np.ndarray] = []
    infill_history: list[int] = []

    samples, sample_dominance = _importance_samples(
        config.sample_count,
        objective_count,
        config.sample_lower,
        config.sample_upper,
        rng,
    )
    surrogate = EnsembleSurrogate(
        objective_count,
        pool_size=config.model_pool_size,
        rng=rng,
    )
    start_time = perf_counter()

    while evaluations < config.max_evaluations:
        population.uncertainty = np.zeros(
            (population.decisions.shape[0], objective_count)
        )
        start_eval = evaluations - population.decisions.shape[0] + 1
        end_eval = config.max_evaluations - population.decisions.shape[0] + 1
        epsilon = reduce_epsilon_boundary(
            initial_epsilon,
            int(np.ceil(start_eval / 3)),
            max(int(np.ceil(end_eval / 3)) - 1, 1),
            config.constraint_exponent,
        )

        # MATLAB lines 54-60: split samples and update the ensemble surrogate.
        surrogate.fit(population, lower, upper)
        normalized = normalize_decisions(population.decisions, lower, upper)
        predicted_objectives, predicted_mse = surrogate.predict(normalized)
        real_front_numbers, _ = non_dominated_sort(
            population.objectives, n_sort=1
        )
        real_pareto_front = population.objectives[real_front_numbers == 1]
        working = population
        ideal_point = np.min(predicted_objectives, axis=0)

        # MATLAB lines 64-90: surrogate-guided binary evolutionary search.
        for _ in range(config.surrogate_iterations):
            fitness = np.sum(
                np.maximum(0, working.violations - epsilon), axis=1
            )
            mating = tournament_selection(
                2, population_size, fitness, rng=rng
            )
            offspring = binary_genetic_operator(
                working.decisions[mating],
                crossover_probability=0.9,
                mutation_probability=1 / dimensions,
                rng=rng,
            )
            candidate_decisions = np.vstack((working.decisions, offspring))
            candidate_normalized = normalize_decisions(
                candidate_decisions, lower, upper
            )
            predicted_objectives, predicted_mse = surrogate.predict(
                candidate_normalized
            )
            predicted_violations = constraint_violation(
                candidate_decisions, problem.cons
            )
            feasible = np.all(
                np.maximum(0, predicted_violations) <= epsilon, axis=1
            )
            ideal_point = np.min(
                predicted_objectives[feasible]
                if np.any(feasible)
                else predicted_objectives,
                axis=0,
            )
            candidate = Population(
                decisions=candidate_decisions,
                objectives=predicted_objectives,
                violations=predicted_violations,
                uncertainty=predicted_mse,
            )
            working = environmental_selection(
                candidate,
                population_size,
                reference_points,
                ideal_point,
                initial_epsilon,
                epsilon,
                rng,
            )
            normalized = normalize_decisions(working.decisions, lower, upper)
            working.objectives, working.uncertainty = surrogate.predict(normalized)
            working.violations = constraint_violation(
                working.decisions, problem.cons
            )

        # MATLAB lines 92-96: 80% boundary between the two infill stages.
        progress = (evaluations - population_size) / max(
            config.max_evaluations - population_size, 1
        )
        stage = "late" if progress >= config.stage_boundary else "early"
        infill = select_infill_candidates(
            working,
            initial_epsilon,
            epsilon,
            real_pareto_front,
            samples,
            sample_dominance,
            stage,
            random_probability=config.random_probability,
            selection_count=config.infill_size,
            rng=rng,
        )
        if infill.decisions.shape[0] == 0:
            break

        # MATLAB lines 97-106: expensive reevaluation and archive update.
        infill.objectives = evaluate_objectives(infill.decisions, problem)
        infill.violations = constraint_violation(infill.decisions, problem.cons)
        evaluations += infill.decisions.shape[0]
        population = environmental_selection(
            Population.concatenate(population, infill),
            population_size,
            reference_points,
            ideal_point,
            initial_epsilon,
            epsilon,
            rng,
        )
        epsilon_history.append(np.asarray(epsilon).copy())
        infill_history.append(infill.decisions.shape[0])
        if perf_counter() - start_time >= config.time_limit_seconds:
            break

    return RunResult(
        population=population,
        evaluations=evaluations,
        epsilon_history=epsilon_history,
        infill_history=infill_history,
    )
