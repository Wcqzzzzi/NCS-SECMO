# NCS-SECMO Python implementation

This Python port exposes the network-control preprocessing and the core optimizer
used to describe Figs. 1 and 2. It is a reproducibility companion to the paper's
archived MATLAB benchmark. Third-party optimization baselines are distributed under
their own terms. The synthetic example runs without a MATLAB license or patient data.

Use Python 3.10.11. From the repository root:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r python/requirements.txt
    .venv\Scripts\python.exe toy_network/run_toy_python.py

The nine-node fixture uses artificial labels, states, and edges. The runner writes
a timestamped log and MAT file under toy_network/results. The reference smoke run
used seed 7 and a budget of 16 objective evaluations.

| Component | Python entry |
| --- | --- |
| Network and subspace construction | python/ncs_secmo/network_control.py |
| Exact objectives | python/ncs_secmo/objectives.py |
| Ensemble radial basis function surrogate | python/ncs_secmo/ensemble_surrogate.py |
| Epsilon constraints | python/ncs_secmo/epsilon_constraint.py |
| Expected hypervolume improvement | python/ncs_secmo/ehvi.py |
| Early and late infill | python/ncs_secmo/two_stage_infill.py |
| Search and archive workflow | python/ncs_secmo/secmo.py |

The reduced BRCA workflow in python/examples/reproduce_fig2.py is an optional
demo that reads the original BRCA inputs using python/ncs_secmo/data_io.py.
The required patient-network inputs and expression data must be obtained through
the approved data sources and placed under python/data. Those files are separate
from this source-and-synthetic-example package.
