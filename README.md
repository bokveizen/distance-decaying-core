# Distance-Decaying Core Decomposition

This anonymous artifact contains the implementation and experiment workflows for distance-decaying core decomposition. It includes the exact Naive and BiFiPeel algorithms, the preliminary uncapped 1% sampling approximation, downstream evaluation pipelines, compact paper-result CSVs, and compressed experiment inputs.

## Requirements

- GNU/Linux on x86-64
- `g++` with C++17 and OpenMP support
- GNU Make
- Python 3.11
- Git LFS

Install the Python dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

After cloning, fetch the LFS-managed Pokec archive:

```bash
git lfs pull
```

## Quick Start

Build all C++ tools:

```bash
make all
```

Run the deterministic exact-algorithm smoke test:

```bash
make smoke
```

The smoke test runs Naive and BiFiPeel on `tests/data/toy_graph.txt` with `f(d)=1/d` and verifies that their coreness outputs are identical.

Check the two approximate variants and the uncapped sample-count rule with:

```bash
make smoke-approx
```

## Data And Precomputed Inputs

The repository stores data in compressed archives to avoid committing hundreds of individual graph and metric files. Extract them from the repository root:

```bash
make extract-data
make extract-precomputed
```

The targets create the paths expected by all experiment scripts:

- `data/*.txt`: 23 standard real-world graphs.
- `data/subgraphs_pokec/`: the full Pokec graph and snowball subgraphs.
- `metric/`: shared `(k,h)`, `(k,f)`, trussness, and cliqueness scores.
- `Q1_Q2_running_time/precomputed_coreness_results/`: exact reference coreness outputs.
- `Q3_E1_influence/IC_simu/` and `SIR_simu/`: precomputed diffusion simulations.

See [data/README.md](data/README.md) and `ARTIFACTS.sha256` for archive contents and checksums.

## Repository Layout

- `src/`: canonical C++ implementations.
- `scripts/`: shared metric-generation utilities.
- `Q1_Q2_running_time/`: runtime, ablation, filter-mechanism, and approximation evaluation.
- `Q3_E1_influence/`: influence indicators and the RR-greedy candidate-restriction pipeline.
- `Q3_E2_dense_subgraph/`: synthetic AUROC and real-graph Charikar-peeling pipelines.
- `Q3_E3_landmark/`: shortest-path landmark evaluation.
- `Q3_DDF_sensitivity/`: local DDF-parameter sensitivity analysis.
- `Q4_scalability/`: LastFM/Pokec scalability workflows and compact final results.
- `Q5_hyperparam/`: BiFiPeel hyperparameter sensitivity runner.
- `ours_approx/`: exact-versus-sampling approximation benchmark harness.

Each experiment directory contains its own commands and expected outputs. [PAPER_RESULTS.md](PAPER_RESULTS.md) maps manuscript evaluations to the retained sources, and [RESULTS.md](RESULTS.md) inventories the curated files.

## Core Command-Line Interface

The exact executables accept:

```text
main_ours -i GRAPH -o OUTPUT [-d poly|exp] [-p PARAM] [-kg H] [-kl H] [-t RATE]
main_naive -i GRAPH -o OUTPUT [-d poly|exp] [-p PARAM]
```

Run either binary with `--help` for the full option list. Graphs are undirected edge lists with one integer node pair per line. Output files contain `<node_id> <coreness>` pairs.

## Reproducibility Notes

- Full benchmark runs are computationally expensive; several exact large-graph runs require days.
- Sampling-Approx always uses `ceil(0.01 * active_nodes)` sampled targets; this release contains no fixed sample-count cap.
- Generated graphs, logs, binaries, and repeated raw outputs are intentionally excluded.
- The retained CSV files are sufficient to inspect and re-aggregate the reported results without carrying the full multi-gigabyte working directory.
- The third-party KHCore implementation is documented in [THIRD_PARTY.md](THIRD_PARTY.md).
- The repository is mixed-license: project code is MIT, while the derived KHCore files remain GPL-2.0. See [LICENSE_SCOPE.md](LICENSE_SCOPE.md).

Validate the compact results and sampling configuration with:

```bash
make validate-paper-artifact
```
