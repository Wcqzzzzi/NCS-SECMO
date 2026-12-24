"""Typed containers shared by the Python translation of NCS-SECMO.

MATLAB structs such as ``A1``, ``POP``, and ``problem`` are represented by
dataclasses without changing their scientific meaning. The common shape
symbols are ``N`` candidates, ``D`` network nodes/decision variables, ``M=3``
objectives, and ``T`` target-control constraints. Node indices are zero-based
inside Python and converted to one-based values only when writing MAT files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


@dataclass
class Population:
    """Population arrays corresponding to MATLAB ``A1``/``POP`` structs.

    Attributes
    ----------
    decisions
        Binary decision matrix ``(N, D)``, equivalent to MATLAB ``D``.
    objectives
        Objective matrix ``(N, 3)``, equivalent to MATLAB ``F``.
    violations
        Constraint-violation matrix, normally ``(N, 1)``, corresponding to
        MATLAB ``cV``/``C``.
    uncertainty
        Surrogate mean-squared-error estimates ``(N, 3)`` (MATLAB ``MSE``).
    """

    decisions: np.ndarray
    objectives: Optional[np.ndarray] = None
    violations: Optional[np.ndarray] = None
    uncertainty: Optional[np.ndarray] = None

    def subset(self, index) -> "Population":
        """Return aligned population fields selected by one row index/mask.

        Parameters
        ----------
        index
            NumPy-compatible integer, slice, index array, or Boolean mask.

        Returns
        -------
        Population
            A new container with the same rows selected from every available
            field.
        """
        return Population(
            decisions=self.decisions[index],
            objectives=None if self.objectives is None else self.objectives[index],
            violations=None if self.violations is None else self.violations[index],
            uncertainty=None if self.uncertainty is None else self.uncertainty[index],
        )

    @classmethod
    def concatenate(cls, *populations: "Population") -> "Population":
        """Vertically concatenate populations like MATLAB ``[A1; POP1]``.

        Parameters
        ----------
        *populations
            Population containers with matching column dimensions.

        Returns
        -------
        Population
            One container formed by stacking each field row-wise.

        Notes
        -----
        Every supplied population must contain aligned objective, violation,
        and uncertainty arrays. The result preserves input population order.
        """
        return cls(
            decisions=np.vstack([item.decisions for item in populations]),
            objectives=np.vstack([item.objectives for item in populations]),
            violations=np.vstack([item.violations for item in populations]),
            uncertainty=np.vstack([item.uncertainty for item in populations]),
        )


@dataclass(frozen=True)
class ProblemData:
    """Inputs required by ``Calobj.m`` and ``NCS_SECMO_EA.m``.

    Attributes
    ----------
    label
        Prior-known drug-target indicator vector ``(D,)``.
    cons
        Linearized controllable-subspace matrix ``(T, D)`` produced by the
        NCS/TCOA preprocessing step.
    gene_names
        Gene identifiers in the shared decision/network order of length ``D``.
    adjacency
        Patient-specific network adjacency matrix ``(D, D)``.
    target_nodes
        Zero-based target node indices ``(T,)`` used to construct output
        matrix ``C`` in ``Calobj.m``.
    healthy_state, disease_state
        Desired and initial expression states ``y_f`` and ``x0``, each
        shaped ``(D,)``.
    """

    label: np.ndarray
    cons: np.ndarray
    gene_names: Sequence[str]
    adjacency: np.ndarray
    target_nodes: np.ndarray
    healthy_state: np.ndarray
    disease_state: np.ndarray


@dataclass(frozen=True)
class SECMOConfig:
    """Parameters from ``NCS_SECMO_EA.m`` with the MATLAB defaults.

    The fields control population/evaluation budgets, surrogate evolution,
    importance sampling, dynamic epsilon reduction, model-pool maintenance,
    two-stage infill selection, wall-clock termination, and reproducibility.
    ``stage_boundary=0.8`` preserves the original early/late infill split.
    """

    population_size: int = 36
    max_evaluations: int = 150
    surrogate_iterations: int = 20
    sample_count: int = 10_000
    constraint_exponent: float = 5.0
    sample_lower: float = 0.5
    sample_upper: float = 1.2
    model_pool_size: int = 5
    random_probability: float = 0.3
    infill_size: int = 3
    stage_boundary: float = 0.8
    time_limit_seconds: float = 4 * 3600
    random_seed: Optional[int] = None


@dataclass
class RunResult:
    """Outputs collected from the translated SECMO main loop.

    Attributes
    ----------
    population
        Final environmental-selection archive.
    evaluations
        Number of expensive objective evaluations (MATLAB ``FE``).
    epsilon_history
        Dynamic epsilon boundary recorded after each infill update.
    infill_history
        Number of candidates expensively evaluated at each update.
    """

    population: Population
    evaluations: int
    epsilon_history: list[np.ndarray] = field(default_factory=list)
    infill_history: list[int] = field(default_factory=list)
