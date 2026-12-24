"""Ensemble Surrogate Model component of the NCS-SECMO framework.

Sources include ``Create_RBFN.m``, ``predict_RBFN.m``, ``ModelIntegrateN.m``,
``ModelEstimateN.m``, ``MultiModelEstimateN.m``, ``ModelSelect.m``,
``ModelPoolCensus.m``, ``HeteEnsemblePredict.m`` and
``MeasureUncertainty.m``. Each of the three objectives has its own Gaussian
RBF models. Current models are combined with a bounded historical model pool,
and rank displacement supplies the uncertainty used by late-stage EHVI.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans

from .types import Population


@dataclass
class RBFModel:
    """Gaussian RBF network corresponding to the MATLAB ``Network`` struct.

    Attributes
    ----------
    centers
        RBF centers ``(K, D)`` obtained by k-means.
    sigma
        Shared Gaussian width for all ``K`` hidden units.
    weights
        Hidden-layer and bias weights ``(K + 1,)`` for one objective.
    """

    centers: np.ndarray
    sigma: float
    weights: np.ndarray


def normalize_decisions(
    decisions: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> np.ndarray:
    """Scale decision vectors to the unit box as in ``ArrrayNormalization.m``.

    Parameters
    ----------
    decisions
        Decision matrix ``(N, D)``.
    lower, upper
        Per-variable bounds ``(D,)``.

    Returns
    -------
    ndarray
        Normalized decision matrix ``(N, D)``.
    """
    return (np.asarray(decisions, dtype=float) - lower) / (upper - lower)


def split_train_test(
    population: Population, rng: np.random.Generator
) -> tuple[Population, Population]:
    """Randomly split a population as specified by ``DataDivisionN.m``.

    Parameters
    ----------
    population
        Evaluated archive containing ``N`` candidates.
    rng
        Generator used to reproduce the stochastic 80/20 split.

    Returns
    -------
    tuple[Population, Population]
        Training and test subsets; the training size is ``ceil(0.8*N)``.
    """
    count = population.decisions.shape[0]
    train_count = int(np.ceil(0.8 * count))
    train_index = rng.choice(count, size=train_count, replace=False)
    mask = np.zeros(count, dtype=bool)
    mask[train_index] = True
    return population.subset(mask), population.subset(~mask)


def gaussian_kernel(
    decisions: np.ndarray, centers: np.ndarray, sigma: float
) -> np.ndarray:
    """Evaluate the Gaussian hidden layer translated from ``Gaussian.m``.

    Parameters
    ----------
    decisions
        Input samples ``(N, D)``.
    centers
        RBF centers ``(K, D)``.
    sigma
        Positive shared kernel width.

    Returns
    -------
    ndarray
        Kernel matrix ``(N, K)`` with entries
        ``exp(-||x-c||^2 / (2*sigma^2))``.
    """
    distance = cdist(
        np.asarray(decisions, dtype=float), np.asarray(centers, dtype=float)
    )
    sigma = max(float(sigma), np.finfo(float).eps)
    return np.exp(-(distance**2) / (2 * sigma**2))


def _design_matrix(decisions: np.ndarray, model: RBFModel) -> np.ndarray:
    hidden = gaussian_kernel(decisions, model.centers, model.sigma)
    return np.column_stack((hidden, np.ones(hidden.shape[0])))


def fit_rbf_model(
    decisions: np.ndarray,
    objective: np.ndarray,
    center_count: int,
    random_state: int,
) -> RBFModel:
    """Fit one objective-specific RBF model from ``Create_RBFN.m``.

    Parameters
    ----------
    decisions
        Normalized training decisions ``(N, D)``.
    objective
        Expensive objective values ``(N,)``.
    center_count
        Number ``K`` of k-means/RBF centers.
    random_state
        Seed forwarded to k-means.

    Returns
    -------
    RBFModel
        Fitted centers, Gaussian width, and least-squares weights.

    Notes
    -----
    MATLAB evaluates ``inv(H' H) H' y``. The Moore-Penrose inverse is used
    for the same least-squares solution because ``H' H`` is singular whenever
    every training sample is selected as an RBF center.
    """
    data = np.asarray(decisions, dtype=float)
    centers = KMeans(
        n_clusters=int(center_count), n_init=10, random_state=random_state
    ).fit(data).cluster_centers_
    distances = pdist(centers)
    sigma = 2 * float(np.max(distances)) if distances.size else 1.0
    sigma = max(sigma, np.finfo(float).eps)
    shell = RBFModel(centers=centers, sigma=sigma, weights=np.empty(0))
    design = _design_matrix(data, shell)
    weights = (
        np.linalg.pinv(design.T @ design)
        @ design.T
        @ np.asarray(objective, dtype=float)
    )
    return RBFModel(centers=centers, sigma=sigma, weights=weights)


def predict_rbf(decisions: np.ndarray, model: RBFModel) -> np.ndarray:
    """Predict one objective using ``predict_RBFN.m``.

    Parameters
    ----------
    decisions
        Normalized candidates ``(N, D)``.
    model
        Fitted objective-specific RBF network.

    Returns
    -------
    ndarray
        Predicted objective values ``(N,)``.
    """
    return _design_matrix(np.asarray(decisions, dtype=float), model) @ model.weights


def rank_uncertainty(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Measure uncertainty by the rank displacement in ``MeasureUncertainty.m``.

    Parameters
    ----------
    first, second
        Two predictions of the same ``N`` candidates.

    Returns
    -------
    ndarray
        Non-negative rank-displacement score ``(N,)``. This is the MATLAB
        uncertainty measure, not a probabilistic variance estimate.
    """
    first = np.asarray(first, dtype=float).reshape(-1)
    second = np.asarray(second, dtype=float).reshape(-1)
    combined = np.concatenate((first, second))
    order = np.argsort(combined, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(order.size)
    difference = ranks[: first.size] - ranks[first.size :]
    return np.abs(difference - np.sign(difference))


def _rank_change(
    test: Population,
    models: list[list[RBFModel]],
) -> np.ndarray:
    """Implement ``ModelEstimateN.m``/``MultiModelEstimateN.m`` ranking error."""
    objective_count = test.objectives.shape[1]
    change = np.zeros(objective_count)
    if test.decisions.shape[0] == 0:
        return change
    for objective in range(objective_count):
        prediction = np.column_stack(
            [predict_rbf(test.decisions, model) for model in models[objective]]
        ).mean(axis=1)
        predicted_order = np.argsort(prediction, kind="stable")
        true_order = np.argsort(test.objectives[:, objective], kind="stable")
        change[objective] = np.abs(predicted_order - true_order).sum()
    return change


class EnsembleSurrogate:
    """Historical RBF ensemble implemented by ``ModelIntegrateN.m``.

    One model group is maintained for each objective. At every expensive
    update, current and historical models are ranked on the held-out subset,
    the best ensemble size is selected independently per objective, and the
    current models enter a first-in/first-out pool of size ``pool_size``.

    Parameters
    ----------
    objective_count
        Number of modeled objectives; NCS-SECMO uses three.
    pool_size
        Maximum number of generations retained in the historical model pool.
    rng
        Generator shared by data splitting and k-means seed generation.
    """

    def __init__(
        self,
        objective_count: int,
        pool_size: int = 5,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.objective_count = int(objective_count)
        self.pool_size = int(pool_size)
        self.rng = np.random.default_rng() if rng is None else rng
        self.model_pool: list[list[RBFModel] | None] = [None] * self.pool_size
        self.models: list[list[RBFModel]] | None = None

    def fit(
        self,
        population: Population,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> "EnsembleSurrogate":
        """Update the ensemble from an expensive-evaluation archive.

        Parameters
        ----------
        population
            Evaluated candidates with decisions ``(N, D)`` and objectives
            ``(N, M)``.
        lower, upper
            Decision bounds ``(D,)`` used for normalization.

        Returns
        -------
        EnsembleSurrogate
            This fitted instance, allowing chained use.
        """
        train, test = split_train_test(population, self.rng)
        train.decisions = normalize_decisions(train.decisions, lower, upper)
        test.decisions = normalize_decisions(test.decisions, lower, upper)
        center_count = train.decisions.shape[0]
        current = [
            fit_rbf_model(
                train.decisions,
                train.objectives[:, objective],
                center_count,
                int(self.rng.integers(0, 2**31 - 1)),
            )
            for objective in range(self.objective_count)
        ]

        history = [entry for entry in self.model_pool if entry is not None]
        if not history:
            self.models = [[model] for model in current]
        else:
            single_change = np.vstack(
                [_rank_change(test, [[model] for model in entry]) for entry in history]
            )
            alternatives: list[list[list[RBFModel]]] = []
            multi_change = np.zeros((len(history), self.objective_count))
            for count in range(1, len(history) + 1):
                selected = [
                    np.argsort(single_change[:, objective], kind="stable")[:count]
                    for objective in range(self.objective_count)
                ]
                grouped = [
                    [history[index][objective] for index in selected[objective]]
                    for objective in range(self.objective_count)
                ]
                alternatives.append(grouped)
                candidate = [
                    [current[objective], *grouped[objective]]
                    for objective in range(self.objective_count)
                ]
                multi_change[count - 1] = _rank_change(test, candidate)
            self.models = []
            for objective in range(self.objective_count):
                best = int(np.argmin(multi_change[:, objective]))
                self.models.append(
                    [*alternatives[best][objective], current[objective]]
                )

        if self.model_pool[-1] is None:
            position = next(
                index for index, entry in enumerate(self.model_pool) if entry is None
            )
            self.model_pool[position] = current
        else:
            self.model_pool.pop(0)
            self.model_pool.append(current)
        return self

    def predict(self, decisions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict ensemble means and rank-based uncertainty.

        Parameters
        ----------
        decisions
            Normalized candidates ``(N, D)``.

        Returns
        -------
        tuple[ndarray, ndarray]
            Objective means and uncertainty estimates, both shaped ``(N, M)``,
            following ``HeteEnsemblePredict.m``.
        """
        if self.models is None:
            raise RuntimeError("The ensemble surrogate must be fitted before prediction")
        values = np.asarray(decisions, dtype=float)
        prediction = np.zeros((values.shape[0], self.objective_count))
        uncertainty = np.zeros_like(prediction)
        for objective, models in enumerate(self.models):
            individual = np.column_stack(
                [predict_rbf(values, model) for model in models]
            )
            prediction[:, objective] = individual.mean(axis=1)
            uncertainty[:, objective] = rank_uncertainty(
                individual[:, -1], prediction[:, objective]
            )
        return prediction, uncertainty
