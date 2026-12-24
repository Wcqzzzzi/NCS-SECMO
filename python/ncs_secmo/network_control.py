"""NCS/TCOA network-control preprocessing for NCS-SECMO.

This module translates ``Greedy_OBP_MCMC.m``, ``Markov_chain_driver.m``,
``New_Markov_chain_driver.m``, ``check_Greedy.m``, ``check_re_Greedy.m``,
``check_Markov_sampling.m``, ``check_subspace.m``, ``check_IIP2.m``,
``find_driver.m`` and the required behavior of MatlabBGL ``matching.m``.
NetworkX replaces ``matching_mex`` and SciPy MILP replaces ``intlinprog``.
Edges have shape ``(E, 2)`` or ``(E, 3)`` and all Python node indices are
zero-based.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def _edges(values: np.ndarray) -> np.ndarray:
    edge_array = np.asarray(values, dtype=int)
    if edge_array.ndim != 2 or edge_array.shape[1] < 2:
        raise ValueError("edges must be an (E,2) or (E,3) array")
    return edge_array[:, :2]


def maximum_layer_matching(edges: np.ndarray, node_count: int) -> np.ndarray:
    """Replace MatlabBGL ``matching_mex`` with NetworkX maximum matching.

    Parameters
    ----------
    edges
        Directed node pairs ``(E, 2)`` or weighted rows ``(E, 3)``.
    node_count
        Number ``D`` of nodes in each bipartite partition.

    Returns
    -------
    ndarray
        Maximum matching pairs ``(K, 2)`` in original node coordinates.

    Notes
    -----
    The linking/dynamic graph is bipartite: left nodes use ``0..D-1`` and
    right nodes use ``D..2D-1``. Returned pairs use original zero-based node
    indices in both columns.
    """
    values = _edges(edges)
    if values.size == 0:
        return np.empty((0, 2), dtype=int)
    graph = nx.Graph()
    left_nodes = list(range(node_count))
    graph.add_nodes_from(left_nodes, bipartite=0)
    graph.add_nodes_from(range(node_count, 2 * node_count), bipartite=1)
    graph.add_edges_from(
        (int(left), int(right) + node_count) for left, right in values
    )
    matched = nx.algorithms.bipartite.maximum_matching(
        graph, top_nodes=left_nodes
    )
    pairs = [
        (left, matched[left] - node_count)
        for left in left_nodes
        if left in matched and matched[left] >= node_count
    ]
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def greedy_matchings(
    edges: np.ndarray, target_nodes: np.ndarray, candidate_count: int = 1
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build the layer-wise maximum matchings from ``check_Greedy.m``.

    Parameters
    ----------
    edges
        Network edges ``(E, 2)`` or ``(E, 3)``.
    target_nodes
        Zero-based target indices ``(T,)`` forming the first right layer.
    candidate_count
        Retained for MATLAB call compatibility; the translated greedy path
        uses one candidate sequence.

    Returns
    -------
    tuple[list[ndarray], list[ndarray]]
        Matching pairs and the corresponding right-node set for every layer.
    """
    _ = candidate_count
    values = _edges(edges)
    node_count = int(np.max(values)) + 1
    right_targets = np.asarray(target_nodes, dtype=int).reshape(-1)
    matchings: list[np.ndarray] = []
    right_sets: list[np.ndarray] = []
    union = np.empty((0, 2), dtype=int)
    repeated = 1
    while True:
        relevant = values[np.isin(values[:, 1], right_targets)]
        if relevant.size == 0:
            break
        layer = maximum_layer_matching(relevant, node_count)
        if layer.size == 0:
            break
        right_sets.append(right_targets.copy())
        matchings.append(layer)
        old_unique = np.unique(union, axis=0).shape[0] if union.size else 0
        union = np.vstack((union, layer)) if union.size else layer.copy()
        new_unique = np.unique(union, axis=0).shape[0]
        previous_count = right_targets.size
        right_targets = layer[:, 0]
        if old_unique == new_unique and previous_count == right_targets.size:
            repeated += 1
        else:
            repeated = 0
        if repeated >= 50:
            break
    return matchings, right_sets


def find_driver_nodes(
    matchings: list[np.ndarray], right_sets: list[np.ndarray]
) -> np.ndarray:
    """Find unmatched right-side nodes as in ``find_driver.m``.

    Parameters
    ----------
    matchings, right_sets
        Layer-wise matching pairs and their corresponding right-node sets.

    Returns
    -------
    ndarray
        Sorted unique zero-based driver nodes across all layers, shaped
        ``(K,)``.
    """
    drivers = []
    for right_nodes, layer in zip(right_sets, matchings):
        drivers.extend(np.setdiff1d(right_nodes, layer[:, 1]).tolist())
    return np.unique(np.asarray(drivers, dtype=int)) if drivers else np.empty(0, int)


def controllable_subspace(
    matchings: list[np.ndarray], node_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """Construct the binary controllable-subspace matrix.

    Parameters
    ----------
    matchings
        Layer-wise matching pairs returned by :func:`greedy_matchings`.
    node_count
        Network dimension ``D``.

    Returns
    -------
    tuple[ndarray, ndarray]
        Binary reachability/subspace matrix ``(D, D)`` and the right nodes in
        the first matching layer. The path tracing follows ``check_subspace.m``.
    """
    if not matchings:
        return np.zeros((node_count, node_count), dtype=int), np.empty(0, int)
    first = np.asarray(matchings[0], dtype=int)
    check_b = np.zeros((node_count, node_count), dtype=int)

    for left, right in first:
        path = [int(left)]
        search = int(left)
        for layer in matchings[1:]:
            layer = np.asarray(layer, dtype=int)
            found = np.flatnonzero(layer[:, 1] == search)
            if found.size == 0:
                break
            search = int(layer[found[0], 0])
            path.append(search)
        check_b[int(right), int(right)] = 1
        check_b[int(right), path] = 1

    left_nodes = first[:, 0]
    right_nodes = first[:, 1]
    for left, right in first:
        search = int(right)
        for _ in range(first.shape[0] + 1):
            check_b[int(left), search] = 1
            found = np.flatnonzero(left_nodes == search)
            if found.size == 0:
                break
            search = int(right_nodes[found[0]])
    return check_b, first[:, 1].copy()


def solve_driver_cover(
    constrained_nodes: np.ndarray,
    subspace_matrix: np.ndarray,
    target_nodes: np.ndarray,
) -> tuple[np.ndarray, float, int]:
    """Solve the minimum driver-cover problem from ``check_IIP2.m``.

    Parameters
    ----------
    constrained_nodes
        Zero-based nodes carrying prior drug-target labels.
    subspace_matrix
        Binary controllable-subspace matrix ``(D, D)``.
    target_nodes
        Zero-based output/target nodes ``(T,)`` that must be covered.

    Returns
    -------
    tuple[ndarray, float, int]
        Selected driver nodes, driver-to-target fraction, and MATLAB weight
        ``omega = labelled_drivers - 2*drivers``.

    Notes
    -----
    SciPy ``milp`` replaces MATLAB ``intlinprog``. Binary driver variables
    enforce target coverage, while auxiliary variables identify selected
    drivers that also belong to ``constrained_nodes``.
    """
    constrained = np.asarray(constrained_nodes, dtype=int).reshape(-1)
    targets = np.asarray(target_nodes, dtype=int).reshape(-1)
    matrix = np.asarray(subspace_matrix, dtype=float).copy()
    matrix[targets, targets] = 1
    node_count = matrix.shape[0]
    extra_count = constrained.size
    objective = np.concatenate((np.full(node_count, 2.0), -np.ones(extra_count)))

    coverage = sparse.hstack(
        (-sparse.csr_matrix(matrix), sparse.csr_matrix((node_count, extra_count))),
        format="csr",
    )
    coverage_upper = np.zeros(node_count)
    coverage_upper[targets] = -1
    equality = sparse.lil_matrix((extra_count, node_count + extra_count))
    for index, node in enumerate(constrained):
        equality[index, int(node)] = 1
        equality[index, node_count + index] = -1
    constraints = [
        LinearConstraint(coverage, -np.inf, coverage_upper),
        LinearConstraint(
            equality.tocsr(), np.zeros(extra_count), np.zeros(extra_count)
        ),
    ]
    result = milp(
        c=objective,
        integrality=np.ones(objective.size),
        bounds=Bounds(np.zeros(objective.size), np.ones(objective.size)),
        constraints=constraints,
        options={"disp": False},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Driver-node MILP failed: {result.message}")
    drivers = np.flatnonzero(result.x[:node_count] >= 0.5)
    fraction = drivers.size / targets.size if targets.size else 0.0
    weight = int(np.isin(drivers, constrained).sum() - 2 * drivers.size)
    return drivers, fraction, weight


def markov_chain_driver(
    edges: np.ndarray,
    constrained_nodes: np.ndarray,
    target_nodes: np.ndarray,
    candidate_count: int = 1,
):
    """Construct the initial matching, subspace, and driver state.

    Parameters
    ----------
    edges, constrained_nodes, target_nodes
        Zero-based network, labelled nodes, and control targets.
    candidate_count
        MATLAB-compatible greedy candidate count.

    Returns
    -------
    tuple
        Controllable subspace, unique drivers, ``omega``, matching layers,
        four MATLAB ``kexi`` ratios, and the first-layer lower bound, matching
        ``Markov_chain_driver.m`` output order.
    """
    values = _edges(edges)
    node_count = int(np.max(values)) + 1
    matchings, right_sets = greedy_matchings(
        values, target_nodes, candidate_count
    )
    if not matchings:
        raise ValueError("No target-control matching can be constructed")
    lower_bound = np.setdiff1d(right_sets[0], matchings[0][:, 1]).size
    structural_drivers = find_driver_nodes(matchings, right_sets)
    subspace, _ = controllable_subspace(matchings, node_count)
    targets = np.asarray(target_nodes, dtype=int).reshape(-1)
    subspace[targets, targets] = 1
    drivers, fraction, _ = solve_driver_cover(
        constrained_nodes, subspace, targets
    )
    kexi1 = structural_drivers.size / targets.size
    kexi2 = (
        np.isin(structural_drivers, constrained_nodes).sum()
        / structural_drivers.size
        if structural_drivers.size
        else 0.0
    )
    kexi3 = fraction
    kexi4 = (
        np.isin(drivers, constrained_nodes).sum() / drivers.size
        if drivers.size
        else 0.0
    )
    omega = int(np.isin(drivers, constrained_nodes).sum() - 2 * drivers.size)
    return (
        subspace,
        np.unique(drivers),
        omega,
        matchings,
        kexi1,
        kexi2,
        kexi3,
        kexi4,
        lower_bound,
    )


def _alternative_matching(
    current: np.ndarray,
    candidate_edges: np.ndarray,
    node_count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, bool]:
    """Translate the edge replacement in ``check_Markov_sampling.m``."""
    current_set = {tuple(row) for row in np.asarray(current, dtype=int)}
    for selected in rng.permutation(current.shape[0]):
        edge = current[selected]
        reduced = candidate_edges[
            ~np.all(candidate_edges[:, :2] == edge, axis=1)
        ]
        alternative = maximum_layer_matching(reduced, node_count)
        if alternative.shape[0] == current.shape[0] and {
            tuple(row) for row in alternative
        } != current_set:
            return alternative, True
    return np.asarray(current, dtype=int).copy(), False


def _replace_matching_layer(
    edges: np.ndarray,
    matchings: list[np.ndarray],
    layer_index: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], bool]:
    """Translate ``check_re_Greedy.m`` and rebuild downstream layers."""
    values = _edges(edges)
    node_count = int(np.max(values)) + 1
    current = np.asarray(matchings[layer_index], dtype=int)
    relevant = values[np.isin(values[:, 1], current[:, 1])]
    alternative, success = _alternative_matching(
        current, relevant, node_count, rng
    )
    if not success:
        return [], False
    rebuilt = [np.asarray(layer, dtype=int).copy() for layer in matchings[:layer_index]]
    rebuilt.append(alternative)
    right_targets = alternative[:, 0]
    while True:
        relevant = values[np.isin(values[:, 1], right_targets)]
        if relevant.size == 0:
            break
        layer = maximum_layer_matching(relevant, node_count)
        if layer.size == 0:
            break
        rebuilt.append(layer)
        following = layer[:, 0]
        if np.array_equal(np.sort(following), np.sort(right_targets)):
            break
        right_targets = following
    return rebuilt, True


def new_markov_chain_driver(
    edges: np.ndarray,
    constrained_nodes: np.ndarray,
    target_nodes: np.ndarray,
    matchings: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, int, list[np.ndarray]]:
    """Propose one alternative MCMC matching state.

    Parameters
    ----------
    edges, constrained_nodes, target_nodes
        Zero-based network-control inputs.
    matchings
        Current layer-wise matching state.
    rng
        Generator used to choose a layer and replacement matching.

    Returns
    -------
    tuple[ndarray, int, list[ndarray]]
        Proposed drivers, proposed ``omega``, and rebuilt matching layers from
        ``New_Markov_chain_driver.m``.
    """
    values = _edges(edges)
    node_count = int(np.max(values)) + 1
    updated = [np.asarray(layer, dtype=int).copy() for layer in matchings]
    if len(matchings) > 1:
        for layer_index in rng.permutation(np.arange(1, len(matchings))):
            candidate, success = _replace_matching_layer(
                values, matchings, int(layer_index), rng
            )
            if success:
                updated = candidate
                break
    subspace, _ = controllable_subspace(updated, node_count)
    drivers, _, _ = solve_driver_cover(
        constrained_nodes, subspace, target_nodes
    )
    omega = int(np.isin(drivers, constrained_nodes).sum() - 2 * drivers.size)
    return np.unique(drivers), omega, updated


def greedy_obp_mcmc(
    edges: np.ndarray,
    constrained_nodes: np.ndarray,
    target_nodes: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample controllable subspaces with the original OBP Markov chain.

    Parameters
    ----------
    edges, constrained_nodes, target_nodes
        Zero-based network-control inputs.
    rng
        Generator controlling matching proposals and acceptance.

    Returns
    -------
    tuple[list[ndarray], list[ndarray]]
        Proposed controllable-subspace matrices and accepted driver history.

    Notes
    -----
    The acceptance probability is ``min(1, exp(10*(omega_new-omega_old)))``.
    The 1000-step cap and the original no-change stopping threshold are kept
    from ``Greedy_OBP_MCMC.m``.
    """
    rng = np.random.default_rng() if rng is None else rng
    values = _edges(edges)
    node_count = int(np.max(values)) + 1
    (
        initial_subspace,
        current_drivers,
        current_omega,
        current_matchings,
        *_unused,
    ) = markov_chain_driver(values, constrained_nodes, target_nodes, 1)
    subspaces = [initial_subspace]
    driver_history = [current_drivers]
    omega_history = [current_omega]
    no_change = 1
    for _ in range(2, 1001):
        proposed_drivers, proposed_omega, proposed_matchings = (
            new_markov_chain_driver(
                values,
                constrained_nodes,
                target_nodes,
                current_matchings,
                rng,
            )
        )
        proposed_subspace, _ = controllable_subspace(
            proposed_matchings, node_count
        )
        targets = np.asarray(target_nodes, dtype=int).reshape(-1)
        proposed_subspace[targets, targets] = 1
        subspaces.append(proposed_subspace)
        exponent = np.clip(10 * (proposed_omega - current_omega), -700, 700)
        probability = min(1.0, float(np.exp(exponent)))
        if rng.random() <= probability:
            current_drivers = proposed_drivers
            current_omega = proposed_omega
            current_matchings = proposed_matchings
        driver_history.append(current_drivers.copy())
        omega_history.append(current_omega)
        if len(omega_history) > 2 and max(omega_history[:-1]) == max(omega_history):
            no_change += 1
        if no_change > 5:
            break
    return subspaces, driver_history


def build_controllability_constraints(
    edges: np.ndarray,
    constrained_nodes: np.ndarray,
    target_nodes: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Build the linearized constraint matrix used by SECMO.

    Parameters
    ----------
    edges
        Patient-specific reliable interactions ``(E, 2)`` or ``(E, 3)``.
    constrained_nodes
        Zero-based nonzero-label nodes ``(B,)``.
    target_nodes
        Zero-based differential-expression targets ``(T,)``.
    rng
        Generator for the OBP MCMC proposals.

    Returns
    -------
    tuple[ndarray, list[ndarray], list[ndarray]]
        ``Cons`` with shape ``(T, D)``, all proposed subspaces, and accepted
        driver history.

    Notes
    -----
    ``Main.m`` uses the first sampled subspace and selects its target rows:
    ``Cons = All_Check_B{1}(CC, :)``. This function applies the same operation
    with zero-based ``target_nodes``.
    """
    subspaces, drivers = greedy_obp_mcmc(
        edges, constrained_nodes, target_nodes, rng=rng
    )
    targets = np.asarray(target_nodes, dtype=int).reshape(-1)
    cons = subspaces[0][targets, :]
    return cons, subspaces, drivers
