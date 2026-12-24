"""Translate extracted BRCA data into the arrays used by NCS-SECMO.

The implementation follows the loading and gene-mapping section of
``Main.m`` and the expression lookup in ``Calobj.m``. It reads conventional
MAT files with SciPy and MATLAB v7.3/HDF5 files with h5py, aligns every array
to the patient-specific gene order, and constructs ``Cons`` through the
network-control module. Archives are deliberately not opened here.

MATLAB file numbers remain one-based. Node positions stored in
:class:`~ncs_secmo.types.ProblemData` are zero-based Python indices.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.io import loadmat

from .network_control import build_controllability_constraints
from .types import ProblemData


_FIRST_BRCA_SAMPLE = 1
_LAST_BRCA_SAMPLE = 112


def _restore_matlab_axes(values: np.ndarray) -> np.ndarray:
    """Reverse HDF5 axes to recover the array orientation seen by MATLAB."""
    if values.ndim < 2:
        return values
    return np.transpose(values, tuple(range(values.ndim - 1, -1, -1)))


def _matlab_class(dataset: Any) -> str:
    value = dataset.attrs.get("MATLAB_class", b"")
    if isinstance(value, bytes):
        return value.decode("ascii")
    return str(value)


def _decode_hdf5_dataset(handle: Any, dataset: Any) -> Any:
    """Decode the numeric, logical, character and cell arrays used here."""
    matlab_class = _matlab_class(dataset)
    values = _restore_matlab_axes(np.asarray(dataset[()]))

    if matlab_class == "char":
        return "".join(chr(int(code)) for code in values.reshape(-1) if code)

    if matlab_class == "cell":
        decoded = np.empty(values.shape, dtype=object)
        for index, reference in np.ndenumerate(values):
            decoded[index] = (
                _decode_hdf5_dataset(handle, handle[reference])
                if reference
                else ""
            )
        return decoded

    if matlab_class == "logical":
        return values.astype(bool)
    return values


def _load_hdf5_variables(path: Path, names: Sequence[str]) -> dict[str, Any]:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Reading MATLAB v7.3 files requires h5py; install it with "
            "'python -m pip install h5py'."
        ) from exc

    with h5py.File(path, "r") as handle:
        missing = [name for name in names if name not in handle]
        if missing:
            raise KeyError(f"{path} is missing MATLAB variables: {missing}")
        return {
            name: _decode_hdf5_dataset(handle, handle[name]) for name in names
        }


def _load_mat_variables(path: Path, names: Sequence[str]) -> dict[str, Any]:
    """Load selected variables from conventional or MATLAB v7.3 MAT files."""
    try:
        loaded = loadmat(path, variable_names=list(names), simplify_cells=True)
    except NotImplementedError:
        return _load_hdf5_variables(path, names)

    missing = [name for name in names if name not in loaded]
    if missing:
        raise KeyError(f"{path} is missing MATLAB variables: {missing}")
    return {name: loaded[name] for name in names}


def _as_string(value: Any, source: str) -> str:
    if isinstance(value, str):
        return value.rstrip("\x00")
    if isinstance(value, bytes):
        return value.decode("utf-8").rstrip("\x00")

    array = np.asarray(value)
    if array.dtype.kind in "US":
        return "".join(str(item) for item in array.reshape(-1)).rstrip("\x00")
    if array.size == 1:
        return str(array.item()).rstrip("\x00")
    raise ValueError(f"{source} contains a value that is not a gene name")


def _as_string_vector(values: Any, source: str) -> list[str]:
    result = [
        _as_string(value, source)
        for value in np.asarray(values, dtype=object).reshape(-1)
    ]
    if not result or any(not value for value in result):
        raise ValueError(f"{source} contains empty gene names")
    return result


def _require_files(paths: Sequence[Path]) -> None:
    missing = [path for path in paths if not path.is_file()]
    if not missing:
        return
    details = "\n".join(f"- {path}" for path in missing)
    raise FileNotFoundError(
        "Required extracted BRCA files are missing:\n"
        f"{details}\n"
        "Extract the BRCA archives into the configured data_root first."
    )


def _require_finite(name: str, values: np.ndarray) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite values")


def _load_expression_state(
    path: Path,
    sample_id: int,
    gene_names: Sequence[str],
) -> tuple[np.ndarray, str]:
    """Read one patient column and align it to the subnetwork gene order."""
    try:
        table = pd.read_csv(
            path,
            sep="\t",
            index_col=0,
            usecols=[0, sample_id],
        )
    except ValueError as exc:
        raise ValueError(
            f"{path} does not contain expression column {sample_id}"
        ) from exc

    if table.shape[1] != 1:
        raise ValueError(f"{path} must provide exactly one selected patient column")
    table.index = table.index.map(str)
    if table.index.has_duplicates:
        duplicates = set(
            table.index[table.index.duplicated(keep=False)].unique().tolist()
        )
        ambiguous = [gene for gene in gene_names if gene in duplicates]
        if ambiguous:
            raise ValueError(
                f"{path} contains duplicate subnetwork genes: {ambiguous[:5]}"
            )

    values = pd.to_numeric(table.iloc[:, 0], errors="raise")
    missing = [gene for gene in gene_names if gene not in values.index]
    if missing:
        raise ValueError(
            f"{path} is missing {len(missing)} subnetwork genes; "
            f"first missing genes: {missing[:5]}"
        )

    state = values.loc[list(gene_names)].to_numpy(dtype=float)
    if state.size == 0:
        raise ValueError(f"{path} produced an empty expression state")
    _require_finite(str(path), state)
    return state, str(table.columns[0])


def load_brca_problem(
    data_root: str | Path,
    sample_id: int = 1,
    *,
    random_seed: int | None = None,
) -> ProblemData:
    """Load one BRCA patient and reproduce the preprocessing in ``Main.m``.

    Parameters
    ----------
    data_root
        Directory with ``BRCA/``, ``BRCA_node_net/``, and ``label/``
        subdirectories plus the two BRCA expression tables.
    sample_id
        One-based patient number selecting the MAT filenames and expression
        column. Valid BRCA identifiers are 1 through 112.
    random_seed
        Seed passed to the MCMC network-control preprocessing. ``None`` keeps
        the stochastic behavior of the MATLAB workflow.

    Returns
    -------
    ProblemData
        Aligned labels ``(D,)``, adjacency ``(D, D)``, controllability
        constraints ``(T, D)``, target indices ``(T,)``, and expression states
        ``(D,)`` required by ``NCS_SECMO_EA.m`` and ``Calobj.m``.

    Notes
    -----
    Target and constrained nodes are reconstructed from gene names rather
    than by subtracting one from stored MATLAB indices. Consequently, all
    indices in the returned object are already zero-based.
    """
    if isinstance(sample_id, bool) or not isinstance(sample_id, (int, np.integer)):
        raise TypeError("sample_id must be an integer")
    sample_id = int(sample_id)
    if not _FIRST_BRCA_SAMPLE <= sample_id <= _LAST_BRCA_SAMPLE:
        raise ValueError(
            f"sample_id must be between {_FIRST_BRCA_SAMPLE} and "
            f"{_LAST_BRCA_SAMPLE}"
        )

    root = Path(data_root).expanduser()
    sample_path = root / "BRCA" / f"sample_result_{sample_id}.mat"
    de_path = (
        root
        / "BRCA_node_net"
        / f"DE_BRCA_sample_result_{sample_id}.mat"
    )
    label_path = root / "label" / f"BRCA{sample_id}.mat"
    gin_path = root / "BRCA" / "GIN_network_information.mat"
    healthy_path = root / "BRCA_normal_yf.txt"
    disease_path = root / "BRCA_tumor_x0.txt"
    _require_files(
        [
            sample_path,
            de_path,
            label_path,
            gin_path,
            healthy_path,
            disease_path,
        ]
    )

    sample = _load_mat_variables(
        sample_path, ("subnetwork_adjacency", "subnetwork_genes")
    )
    de_sample = _load_mat_variables(de_path, ("label", "subnetwork_genes"))
    label_data = _load_mat_variables(label_path, ("m",))
    gin_data = _load_mat_variables(gin_path, ("reliable_interactions",))

    adjacency = np.asarray(sample["subnetwork_adjacency"], dtype=float)
    gene_names = _as_string_vector(
        sample["subnetwork_genes"], f"{sample_path}:subnetwork_genes"
    )
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("subnetwork_adjacency must be a square matrix")
    if len(gene_names) != adjacency.shape[0]:
        raise ValueError("subnetwork_genes must match subnetwork_adjacency")
    if len(set(gene_names)) != len(gene_names):
        raise ValueError("subnetwork_genes must contain unique gene names")
    _require_finite("subnetwork_adjacency", adjacency)

    de_labels = np.asarray(de_sample["label"], dtype=float).reshape(-1)
    de_genes = _as_string_vector(
        de_sample["subnetwork_genes"], f"{de_path}:subnetwork_genes"
    )
    if de_labels.size != len(de_genes):
        raise ValueError("DE label and subnetwork_genes lengths do not match")
    _require_finite("DE label", de_labels)

    gene_to_node = {gene: index for index, gene in enumerate(gene_names)}
    selected_genes = [
        de_genes[index] for index in np.flatnonzero(de_labels != 0)
    ]
    target_nodes = np.asarray(
        [gene_to_node[gene] for gene in selected_genes if gene in gene_to_node],
        dtype=int,
    )
    if target_nodes.size == 0:
        raise ValueError("No DE target genes occur in the sample network")
    if np.unique(target_nodes).size != target_nodes.size:
        raise ValueError("Mapped target nodes must be unique")

    label = np.asarray(label_data["m"], dtype=float).reshape(-1)
    if label.size != adjacency.shape[0]:
        raise ValueError("BRCA label length must match subnetwork_adjacency")
    _require_finite("BRCA label", label)
    constrained_nodes = np.flatnonzero(label != 0)

    interactions = np.asarray(
        gin_data["reliable_interactions"], dtype=object
    )
    if interactions.ndim != 2 or interactions.shape[1] != 2:
        raise ValueError("reliable_interactions must be an (E, 2) gene array")
    mapped_edges: list[tuple[int, int]] = []
    for row, interaction in enumerate(interactions):
        left = _as_string(interaction[0], f"reliable_interactions row {row}")
        right = _as_string(interaction[1], f"reliable_interactions row {row}")
        if left in gene_to_node and right in gene_to_node:
            mapped_edges.append((gene_to_node[left], gene_to_node[right]))
    if not mapped_edges:
        raise ValueError("No reliable interactions occur in the sample network")

    edge_pairs = np.asarray(mapped_edges, dtype=int)
    edges = np.column_stack(
        (edge_pairs, np.ones(edge_pairs.shape[0], dtype=int))
    )
    control_node_count = int(np.max(edge_pairs)) + 1
    if np.any(target_nodes >= control_node_count):
        raise ValueError("A target node is outside the reliable interaction network")

    rng = np.random.default_rng(random_seed)
    cons, _subspaces, _drivers = build_controllability_constraints(
        edges,
        constrained_nodes,
        target_nodes,
        rng=rng,
    )
    cons = np.asarray(cons, dtype=float)
    if cons.ndim != 2 or cons.shape[0] != target_nodes.size:
        raise ValueError("Constructed Cons has an unexpected shape")
    _require_finite("Cons", cons)

    node_count = cons.shape[1]
    if node_count > adjacency.shape[0]:
        raise ValueError("Cons is wider than subnetwork_adjacency")
    adjacency = adjacency[:node_count, :node_count]
    label = label[:node_count]
    gene_names = gene_names[:node_count]
    if np.any(target_nodes >= node_count):
        raise ValueError("A target node was removed by the Main.m dimension trim")

    healthy_state, healthy_patient = _load_expression_state(
        healthy_path, sample_id, gene_names
    )
    disease_state, disease_patient = _load_expression_state(
        disease_path, sample_id, gene_names
    )
    if healthy_patient != disease_patient:
        raise ValueError(
            "Healthy and disease expression columns refer to different patients: "
            f"{healthy_patient!r} != {disease_patient!r}"
        )

    if not (
        label.size
        == len(gene_names)
        == healthy_state.size
        == disease_state.size
        == adjacency.shape[0]
    ):
        raise ValueError("Loaded BRCA arrays do not share one network dimension")

    return ProblemData(
        label=label,
        cons=cons,
        gene_names=tuple(gene_names),
        adjacency=adjacency,
        target_nodes=target_nodes,
        healthy_state=healthy_state,
        disease_state=disease_state,
    )
