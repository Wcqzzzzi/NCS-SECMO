"""Run a quick Python demonstration and redraw the workflow in Fig. 2.

The script exercises the translated NCS-SECMO pipeline on a deterministic,
reduced subnetwork derived from BRCA sample 1. The reduction keeps every
disease target and adds the highest-degree genes until 36 nodes are present,
so the expensive control-energy objective finishes quickly while all Fig. 2
stages, including late-stage EHVI, are executed.

Run from the ``python`` directory with::

    python -m examples.reproduce_fig2
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from ncs_secmo.data_io import load_brca_problem
from ncs_secmo.secmo import run_secmo
from ncs_secmo.types import ProblemData, RunResult, SECMOConfig


PYTHON_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PYTHON_ROOT / "data"
FIGURE_PATH = Path(__file__).with_name("fig2_workflow.png")
SAMPLE_ID = 1
QUICK_NODE_COUNT = 36
RANDOM_SEED = 7


@dataclass(frozen=True)
class QuickRunSummary:
    """Values from the quick run displayed below the reproduced workflow."""

    dimensions: int
    targets: int
    evaluations: int
    updates: int
    early_updates: int
    late_updates: int


def _reduced_brca_problem(
    problem: ProblemData,
    node_count: int = QUICK_NODE_COUNT,
) -> ProblemData:
    """Create a small real-data problem while retaining every target node."""
    adjacency = np.asarray(problem.adjacency)
    targets = np.asarray(problem.target_nodes, dtype=int).reshape(-1)
    target_set = set(targets.tolist())
    if len(target_set) > node_count:
        raise ValueError(
            f"The requested {node_count}-node demo cannot retain "
            f"all {len(target_set)} target nodes"
        )

    degree = np.count_nonzero(adjacency, axis=0) + np.count_nonzero(
        adjacency, axis=1
    )
    ranked = np.argsort(-degree, kind="stable")
    extras = [index for index in ranked if int(index) not in target_set]
    selected = np.sort(
        np.asarray(
            list(target_set) + extras[: node_count - len(target_set)],
            dtype=int,
        )
    )
    old_to_new = {old: new for new, old in enumerate(selected.tolist())}
    reduced_targets = np.asarray(
        [old_to_new[int(index)] for index in targets], dtype=int
    )
    reduced_cons = np.asarray(problem.cons)[:, selected]
    if np.any(np.sum(np.abs(reduced_cons), axis=1) == 0):
        raise ValueError("The reduced problem lost a target-control constraint")

    return ProblemData(
        label=np.asarray(problem.label)[selected],
        cons=reduced_cons,
        gene_names=[problem.gene_names[index] for index in selected],
        adjacency=adjacency[np.ix_(selected, selected)],
        target_nodes=reduced_targets,
        healthy_state=np.asarray(problem.healthy_state)[selected],
        disease_state=np.asarray(problem.disease_state)[selected],
    )


def _quick_config() -> SECMOConfig:
    """Return the small deterministic budget used by this Fig. 2 demo."""
    return SECMOConfig(
        population_size=8,
        max_evaluations=16,
        surrogate_iterations=2,
        sample_count=200,
        infill_size=2,
        stage_boundary=0.8,
        time_limit_seconds=120,
        random_seed=RANDOM_SEED,
    )


def _summarize_run(
    problem: ProblemData,
    result: RunResult,
    config: SECMOConfig,
) -> QuickRunSummary:
    """Recover the early/late stage sequence from the evaluated batch sizes."""
    initial_evaluations = result.evaluations - sum(result.infill_history)
    evaluations_before_update = initial_evaluations
    early_updates = 0
    late_updates = 0
    budget_span = max(config.max_evaluations - initial_evaluations, 1)
    for batch_size in result.infill_history:
        progress = (
            evaluations_before_update - initial_evaluations
        ) / budget_span
        if progress >= config.stage_boundary:
            late_updates += 1
        else:
            early_updates += 1
        evaluations_before_update += batch_size

    return QuickRunSummary(
        dimensions=problem.cons.shape[1],
        targets=problem.cons.shape[0],
        evaluations=result.evaluations,
        updates=len(result.infill_history),
        early_updates=early_updates,
        late_updates=late_updates,
    )


def _add_box(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#000000",
    fontsize: float = 9.0,
    linewidth: float = 1.4,
) -> tuple[float, float, float, float]:
    """Add a rounded workflow box and return its geometry."""
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.035,rounding_size=0.10",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        zorder=2,
    )
    axis.add_patch(patch)
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#000000",
        linespacing=1.2,
        zorder=3,
    )
    return x, y, width, height


def _add_arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#000000",
    connectionstyle: str = "arc3,rad=0",
    linewidth: float = 1.5,
    label: str | None = None,
    label_offset: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Add a directional connector between two workflow stages."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=linewidth,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
        zorder=1,
    )
    axis.add_patch(arrow)
    if label:
        axis.text(
            (start[0] + end[0]) / 2 + label_offset[0],
            (start[1] + end[1]) / 2 + label_offset[1],
            label,
            ha="center",
            va="center",
            fontsize=8.3,
            color=color,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            zorder=4,
        )


def _draw_workflow(summary: QuickRunSummary, output_path: Path) -> None:
    """Draw the NCS-SECMO architecture represented by manuscript Fig. 2."""
    figure, axis = plt.subplots(figsize=(18, 10), constrained_layout=True)
    figure.patch.set_facecolor("white")
    axis.set_xlim(0, 18)
    axis.set_ylim(0, 10)
    axis.axis("off")

    axis.text(
        9,
        9.72,
        "Workflow of NCS-SECMO",
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold",
        color="#000000",
    )

    ncs_border = Rectangle(
        (0.45, 6.55),
        17.1,
        2.75,
        fill=False,
        edgecolor="#000000",
        linewidth=1.5,
        linestyle=(0, (6, 4)),
        zorder=0,
    )
    axis.add_patch(ncs_border)
    axis.text(
        0.72,
        9.05,
        "Nonlinear Constraint Simplification (NCS)",
        ha="left",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#000000",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )

    pgin = _add_box(
        axis, 0.85, 8.20, 3.0, 0.52,
        "Patient-specific gene interaction network (PGIN)",
        facecolor="white", fontsize=8.2
    )
    biomarkers = _add_box(
        axis, 0.85, 7.50, 3.0, 0.52, "Disease biomarkers",
        facecolor="white", fontsize=8.4
    )
    drug_targets = _add_box(
        axis, 0.85, 6.80, 3.0, 0.52, "Well-estimated drug targets",
        facecolor="white", fontsize=8.4
    )
    eonoc = _add_box(
        axis, 5.10, 7.28, 3.10, 1.1,
        "EONOC\n3 objectives + nonlinear\ncontrollability constraint",
        facecolor="white", edgecolor="#000000", fontsize=8.6
    )
    tcoa = _add_box(
        axis, 9.30, 7.35, 2.25, 0.95, "TCOA\ntarget control\nsubspace",
        facecolor="white", edgecolor="#000000", fontsize=8.6
    )
    linear = _add_box(
        axis, 12.65, 7.35, 2.60, 0.95, "Linearized constraints\nCons x >= 1",
        facecolor="white", edgecolor="#000000", fontsize=8.6
    )

    merge = (4.70, 7.83)
    for box in (pgin, biomarkers, drug_targets):
        _add_arrow(
            axis,
            (box[0] + box[2], box[1] + box[3] / 2),
            merge,
            connectionstyle="arc3,rad=0.10",
        )
    _add_arrow(axis, merge, (eonoc[0], eonoc[1] + eonoc[3] / 2))
    _add_arrow(
        axis,
        (eonoc[0] + eonoc[2], eonoc[1] + eonoc[3] / 2),
        (tcoa[0], tcoa[1] + tcoa[3] / 2),
    )
    _add_arrow(
        axis,
        (tcoa[0] + tcoa[2], tcoa[1] + tcoa[3] / 2),
        (linear[0], linear[1] + linear[3] / 2),
    )

    secmo_border = Rectangle(
        (0.45, 0.65),
        17.1,
        5.45,
        facecolor="white",
        edgecolor="#000000",
        linewidth=1.5,
        linestyle=(0, (3, 3)),
        zorder=0,
    )
    axis.add_patch(secmo_border)
    axis.text(
        0.72,
        5.85,
        "Surrogate-assisted Evolutionary Constrained Multi-objective Optimization (SECMO)",
        ha="left",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#000000",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )

    initialize = _add_box(
        axis, 0.9, 4.65, 2.25, 0.8, "Population\ninitialization",
        facecolor="white"
    )
    initial_eval = _add_box(
        axis, 3.65, 4.65, 2.4, 0.8, "Expensive objective +\nconstraint evaluation",
        facecolor="white", edgecolor="#000000", fontsize=8.5
    )
    database = _add_box(
        axis, 6.65, 4.65, 1.9, 0.8, "Sample\ndatabase",
        facecolor="white", edgecolor="#000000"
    )
    split = _add_box(
        axis, 9.05, 4.65, 1.9, 0.8, "Training /\ntest sets",
        facecolor="white", edgecolor="#000000"
    )
    surrogate = _add_box(
        axis, 11.45, 4.65, 2.05, 0.8, "Ensemble\nsurrogate model",
        facecolor="white"
    )
    prediction = _add_box(
        axis, 14.05, 4.65, 2.15, 0.8, "Surrogate\nprediction",
        facecolor="white"
    )

    epsilon = _add_box(
        axis, 6.45, 4.10, 2.20, 0.38, "Dynamic epsilon-constraint handling",
        facecolor="white", edgecolor="#000000", fontsize=7.8
    )
    genetic = _add_box(
        axis, 14.05, 3.05, 2.15, 0.8, "GA evolutionary\noperators",
        facecolor="white", edgecolor="#000000"
    )
    environmental = _add_box(
        axis, 11.2, 3.05, 2.2, 0.8, "Environmental\nselection",
        facecolor="white", edgecolor="#000000"
    )
    tsiss = _add_box(
        axis, 7.55, 2.85, 2.8, 1.1,
        "Two-stage infill sampling\nEarly: convergence\nLate: EHVI uncertainty",
        facecolor="white", edgecolor="#000000", fontsize=8.5
    )
    true_eval = _add_box(
        axis, 4.05, 3.05, 2.55, 0.8, "Expensive LS-ECMCOP\nevaluation",
        facecolor="white", edgecolor="#000000", fontsize=8.5
    )
    termination = _add_box(
        axis, 4.3, 1.55, 2.05, 0.72, "Termination?",
        facecolor="white", edgecolor="#000000"
    )
    output = _add_box(
        axis, 0.95, 1.45, 2.35, 0.92, "Multiple Pareto\ndriver-gene sets",
        facecolor="white", edgecolor="#000000"
    )

    constraint_x = linear[0] + linear[2] / 2
    initialize_y = initialize[1] + initialize[3] / 2
    axis.plot(
        [constraint_x, constraint_x, 0.65, 0.65],
        [linear[1], 6.32, 6.32, initialize_y],
        color="#000000",
        linewidth=1.4,
        zorder=1,
    )
    _add_arrow(
        axis,
        (0.65, initialize_y),
        (initialize[0], initialize_y),
        color="#000000",
    )
    axis.text(
        8.2,
        6.32,
        "linear constraints",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#000000",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        zorder=4,
    )
    _add_arrow(axis, (3.15, 5.05), (3.65, 5.05))
    _add_arrow(axis, (6.05, 5.05), (6.65, 5.05))
    _add_arrow(axis, (8.55, 5.05), (9.05, 5.05))
    _add_arrow(axis, (10.95, 5.05), (11.45, 5.05))
    _add_arrow(axis, (13.5, 5.05), (14.05, 5.05))
    _add_arrow(axis, (15.13, 4.65), (15.13, 3.85))
    _add_arrow(axis, (14.05, 3.45), (13.4, 3.45))
    _add_arrow(axis, (11.2, 3.45), (10.35, 3.45))
    _add_arrow(axis, (7.55, 3.45), (6.6, 3.45))
    _add_arrow(axis, (5.32, 3.05), (5.32, 2.27))
    _add_arrow(
        axis,
        (4.3, 1.91),
        (3.3, 1.91),
        color="#000000",
        label="yes",
        label_offset=(0.0, 0.16),
    )
    axis.plot(
        [termination[0] + termination[2], 16.75, 16.75, 7.60],
        [termination[1] + termination[3] / 2, 1.91, 5.62, 5.62],
        color="#000000",
        linewidth=1.4,
        zorder=1,
    )
    _add_arrow(axis, (7.60, 5.62), (7.60, 5.45), color="#000000")
    axis.text(
        12.1,
        5.62,
        "no: update database",
        ha="center",
        va="center",
        fontsize=8.3,
        color="#000000",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        zorder=4,
    )
    epsilon_center_y = epsilon[1] + epsilon[3] / 2
    _add_arrow(
        axis,
        (7.60, 4.65),
        (7.60, epsilon[1] + epsilon[3]),
        color="#000000",
    )
    axis.plot(
        [epsilon[0] + epsilon[2], 12.30],
        [epsilon_center_y, epsilon_center_y],
        color="#000000",
        linewidth=1.4,
        zorder=1,
    )
    _add_arrow(
        axis,
        (12.30, epsilon_center_y),
        (12.30, 3.85),
        color="#000000",
    )
    axis.text(
        10.45,
        epsilon_center_y,
        "epsilon-feasibility",
        ha="center",
        va="center",
        fontsize=8.2,
        color="#000000",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
        zorder=4,
    )

    run_text = (
        f"Quick Python run | BRCA sample {SAMPLE_ID} | reduced D={summary.dimensions} "
        f"| targets={summary.targets} | FE={summary.evaluations} | "
        f"updates={summary.updates} ({summary.early_updates} early, "
        f"{summary.late_updates} late/EHVI) | seed={RANDOM_SEED}"
    )
    axis.text(
        9,
        0.3,
        run_text,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#000000",
        fontweight="bold",
    )
    figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    """Run the quick Fig. 2 pipeline and save its workflow diagram."""
    full_problem = load_brca_problem(
        DATA_ROOT,
        SAMPLE_ID,
        random_seed=RANDOM_SEED,
    )
    problem = _reduced_brca_problem(full_problem)
    config = _quick_config()
    result = run_secmo(problem, config)
    summary = _summarize_run(problem, result, config)

    if result.population.objectives is None or not np.all(
        np.isfinite(result.population.objectives)
    ):
        raise RuntimeError("The quick run produced non-finite objectives")
    if summary.late_updates == 0:
        raise RuntimeError("The quick run did not reach late-stage EHVI")
    if len(result.epsilon_history) != summary.updates:
        raise RuntimeError("Epsilon and infill histories are not aligned")

    _draw_workflow(summary, FIGURE_PATH)
    print("Fig. 2 quick Python reproduction completed.")
    print(
        f"D={summary.dimensions}, targets={summary.targets}, "
        f"FE={summary.evaluations}, updates={summary.updates}, "
        f"early={summary.early_updates}, late/EHVI={summary.late_updates}"
    )
    print(f"Figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
