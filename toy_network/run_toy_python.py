"""Run the Python NCS-SECMO core on the nine-node toy network.

The script reads ``results/toy_network.mat``, converts MATLAB one-based node
indices at the input boundary, and runs the same reduced configuration used by
the documented PowerShell smoke test.  Each invocation writes a timestamped
UTF-8 log and a MATLAB-compatible result file beside the existing toy outputs.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timedelta
import logging
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.io import loadmat, savemat


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
PYTHON_SOURCE = REPOSITORY_ROOT / "python"
if str(PYTHON_SOURCE) not in sys.path:
    sys.path.insert(0, str(PYTHON_SOURCE))

from ncs_secmo.secmo import run_secmo
from ncs_secmo.types import ProblemData, RunResult, SECMOConfig


OBJECTIVE_COLUMNS = (
    "driver_node_ratio",
    "control_energy",
    "prior_target_loss",
)


def _output_paths(results_dir: Path) -> tuple[str, Path, Path]:
    """Return unused timestamped log and MAT paths without overwriting a run."""
    now = datetime.now()
    for offset in range(60):
        timestamp = (now + timedelta(seconds=offset)).strftime("%Y%m%d_%H%M%S")
        stem = f"python_toy_{timestamp}"
        log_path = results_dir / f"{stem}.log"
        mat_path = results_dir / f"{stem}.mat"
        if not log_path.exists() and not mat_path.exists():
            return timestamp, log_path, mat_path
    raise FileExistsError("Could not allocate an unused timestamped output name")


def _configure_logger(log_path: Path) -> logging.Logger:
    """Create matching console and UTF-8 file log handlers."""
    logger = logging.getLogger(f"ncs_secmo.toy.{log_path.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    """Flush and close handlers so the completed log can be read immediately."""
    for handler in tuple(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def _load_problem(input_path: Path) -> ProblemData:
    """Load the MATLAB toy struct and construct zero-based Python inputs."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Toy network data not found: {input_path}")

    contents = loadmat(input_path, squeeze_me=True, struct_as_record=False)
    if "toy" not in contents:
        raise KeyError(f"MAT file does not contain the required 'toy' struct: {input_path}")
    toy = contents["toy"]

    adjacency = np.asarray(toy.A, dtype=float)
    target_nodes = np.asarray(toy.CC, dtype=int).reshape(-1) - 1
    healthy_state = np.zeros(adjacency.shape[0], dtype=float)
    healthy_state[target_nodes] = np.asarray(toy.yf, dtype=float).reshape(-1)

    return ProblemData(
        label=np.asarray(toy.label, dtype=float).reshape(-1),
        cons=np.asarray(toy.Cons, dtype=float),
        gene_names=tuple(map(str, np.asarray(toy.genes).reshape(-1))),
        adjacency=adjacency,
        target_nodes=target_nodes,
        healthy_state=healthy_state,
        disease_state=np.asarray(toy.x0, dtype=float).reshape(-1),
    )


def _save_result(
    output_path: Path,
    result: RunResult,
    problem: ProblemData,
    config: SECMOConfig,
    runtime_seconds: float,
    timestamp: str,
    input_path: Path,
) -> None:
    """Save the final population and run metadata in MATLAB-compatible form."""
    population = result.population
    if (
        population.objectives is None
        or population.violations is None
        or population.uncertainty is None
    ):
        raise ValueError("The final population is incomplete and cannot be saved")

    decisions = np.asarray(population.decisions)
    objectives = np.asarray(population.objectives)
    violations = np.asarray(population.violations)
    uncertainty = np.asarray(population.uncertainty)
    epsilon_history = (
        np.vstack(result.epsilon_history)
        if result.epsilon_history
        else np.empty((0, problem.cons.shape[0]), dtype=float)
    )

    savemat(
        output_path,
        {
            "A1": {
                "D": decisions,
                "F": objectives,
                "cV": violations,
                "C": violations,
                "MSE": uncertainty,
            },
            "FE": np.asarray([[result.evaluations]], dtype=int),
            "Cons": np.asarray(problem.cons),
            "CC": np.asarray(problem.target_nodes, dtype=int).reshape(-1, 1) + 1,
            "BB": (
                np.flatnonzero(np.asarray(problem.label).reshape(-1) != 0)
                .reshape(-1, 1)
                + 1
            ),
            "objective_columns": np.asarray(OBJECTIVE_COLUMNS, dtype=object).reshape(1, -1),
            "config": asdict(config),
            "runtime_seconds": np.asarray([[runtime_seconds]], dtype=float),
            "epsilon_history": epsilon_history,
            "infill_history": np.asarray(result.infill_history, dtype=int).reshape(-1, 1),
            "run_timestamp": timestamp,
            "input_mat": str(input_path),
        },
        do_compression=True,
    )


def main() -> int:
    """Run the fixed quick toy experiment and persist its log and result."""
    results_dir = SCRIPT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp, log_path, mat_path = _output_paths(results_dir)
    logger = _configure_logger(log_path)

    input_path = results_dir / "toy_network.mat"
    config = SECMOConfig(
        population_size=8,
        max_evaluations=16,
        surrogate_iterations=2,
        sample_count=200,
        infill_size=2,
        time_limit_seconds=120,
        random_seed=7,
    )

    try:
        logger.info("Python toy experiment started")
        logger.info("Repository root: %s", REPOSITORY_ROOT)
        logger.info("Input MAT file: %s", input_path)
        logger.info("Log file: %s", log_path)
        logger.info("Configuration: %s", asdict(config))

        problem = _load_problem(input_path)
        logger.info(
            "Problem dimensions: nodes=%d, constraints=%d, targets=%d",
            problem.adjacency.shape[0],
            problem.cons.shape[0],
            problem.target_nodes.size,
        )

        started = perf_counter()
        result = run_secmo(problem, config)
        runtime_seconds = perf_counter() - started

        decisions = np.asarray(result.population.decisions)
        objectives = np.asarray(result.population.objectives, dtype=float)
        violations = np.asarray(result.population.violations, dtype=float)
        if not np.isfinite(objectives).all() or not np.isfinite(violations).all():
            raise ValueError("The final objectives or constraint violations are not finite")

        feasible_count = int(np.count_nonzero(violations.reshape(-1) <= 1e-12))
        _save_result(
            mat_path,
            result,
            problem,
            config,
            runtime_seconds,
            timestamp,
            input_path,
        )

        logger.info("Python toy experiment completed")
        logger.info("Runtime seconds: %.6f", runtime_seconds)
        logger.info("Evaluations: %d", result.evaluations)
        logger.info("Final population shape: %s", decisions.shape)
        logger.info("Feasible solutions: %d", feasible_count)
        logger.info("Objective columns: %s", OBJECTIVE_COLUMNS)
        logger.info("Final decisions:\n%s", np.array2string(decisions, max_line_width=200))
        logger.info("Final objectives:\n%s", np.array2string(objectives, precision=10, max_line_width=200))
        logger.info("Constraint violations:\n%s", np.array2string(violations, precision=10, max_line_width=200))
        logger.info("Result MAT file: %s", mat_path)
        return 0
    except Exception:
        logger.exception("Python toy experiment failed")
        return 1
    finally:
        _close_logger(logger)


if __name__ == "__main__":
    raise SystemExit(main())
