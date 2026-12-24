"""Evaluate the three EONOC objectives translated from ``Calobj.m``.

For a binary driver selection ``x`` over ``D`` network nodes, the minimized
objectives are ``sum(x)/D``, finite-horizon control energy, and
``1 - x @ label / D``. The control-energy calculation preserves the MATLAB
time interval ``[0, 1]`` and its 100-point trapezoidal integration.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eig, expm

from .types import ProblemData


def evaluate_objectives(
    decisions: np.ndarray,
    problem: ProblemData,
) -> np.ndarray:
    """Evaluate driver count, control energy, and target coverage.

    Parameters
    ----------
    decisions
        Candidate driver selections ``(N, D)``. Values above 0.5 are treated
        as selected, matching ``Calobj.m``.
    problem
        Aligned network, labels, target nodes, and expression states.

    Returns
    -------
    ndarray
        Objective matrix ``(N, 3)`` in the same column order as MATLAB ``F``.

    Notes
    -----
    The second objective is ``J = 0.5 * integral ||u*(t)||^2 dt``. The
    controllability Gramian is integrated at 100 equally spaced points over
    ``[0, 1]``. ``problem.target_nodes`` is zero-based when constructing the
    diagonal output matrix ``C``.
    """
    binary = (np.asarray(decisions, dtype=float) > 0.5).astype(int)
    label = np.asarray(problem.label, dtype=float).reshape(-1)
    adjacency = np.asarray(problem.adjacency, dtype=float)
    targets = np.asarray(problem.target_nodes, dtype=int).reshape(-1)
    healthy = np.asarray(problem.healthy_state, dtype=float).reshape(-1)
    disease = np.asarray(problem.disease_state, dtype=float).reshape(-1)
    node_count = adjacency.shape[0]
    if binary.shape[1] != node_count:
        raise ValueError("Decision dimension must equal the adjacency size")
    if label.size != node_count or healthy.size != node_count or disease.size != node_count:
        raise ValueError("label, healthy_state and disease_state must match the network")

    result = np.zeros((binary.shape[0], 3), dtype=float)
    result[:, 0] = np.sum(binary, axis=1) / label.size
    result[:, 2] = 1 - binary @ label / label.size

    output_matrix = np.zeros((node_count, node_count))
    output_matrix[targets, targets] = 1
    initial_time = 0.0
    final_time = 1.0
    sample_count = 100
    times = np.linspace(initial_time, final_time, sample_count)
    step = (final_time - initial_time) / (sample_count - 1)
    eigenvalues, eigenvectors = eig(adjacency)
    initial_transition = expm(adjacency * (final_time - initial_time))
    desired_output = healthy - output_matrix @ initial_transition @ disease

    for row, decision in enumerate(binary):
        input_matrix = np.diag(decision)
        gramian = np.zeros((node_count, node_count), dtype=complex)
        for index, time_value in enumerate(times):
            exp_diagonal = np.diag(
                np.exp(eigenvalues * (final_time - time_value))
            )
            contribution = (
                eigenvectors
                @ exp_diagonal
                @ eigenvectors.conj().T
                @ input_matrix
                @ input_matrix.T
                @ eigenvectors
                @ exp_diagonal
                @ eigenvectors.conj().T
            )
            gramian += contribution * (
                step / 2 if index in (0, sample_count - 1) else step
            )

        inverse = np.linalg.pinv(output_matrix @ gramian @ output_matrix.T)
        control = np.zeros((node_count, sample_count), dtype=complex)
        for index, time_value in enumerate(times):
            transition = expm(adjacency.T * (final_time - time_value))
            control[:, index] = (
                input_matrix.T
                @ transition
                @ output_matrix.T
                @ inverse
                @ desired_output
            )
        energy = 0.5 * np.trapezoid(
            np.sum(np.abs(control) ** 2, axis=0), times
        )
        result[row, 1] = float(np.real_if_close(energy))
    return result
