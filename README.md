# Distance-Decaying Core Decomposition

**KDD 2027** · Fanchen Bu, Atsushi Miyauchi, Yeongho Kim, Jaewan Chun, Kijung Shin and Francesco Bonchi

[Proceedings draft (12 pages)](paper/camera-ready.pdf) · [Full paper with extended appendix](paper/full-paper.pdf) · [Results and known differences](PAPER_RESULTS.md) · [Citation](CITATION.cff)

BiFiPeel computes exact distance-decaying cores. This repository also includes naive peeling, sampling, bounded-hop truncation, and experiments on influence, dense subgraphs and shortest-path landmarks.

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
make validate
make validate-archives
```

The validation targets check the toy graph, saved results, paper checksums and archives. To try all three methods on a small graph, run the following commands from the repository root.

```bash
build/Q1_Q2_running_time/main_ours -i tests/data/toy_graph.txt -o /tmp/exact.txt -d poly -p 1
ours_approx/build/main_ours_approx -i tests/data/toy_graph.txt -o /tmp/sample.txt --approx-sample-rate 0.40 --approx-seed 1
build/truncated tests/data/toy_graph.txt /tmp/truncated.txt poly 10 2
```

Run the deterministic exact-algorithm smoke test:

```bash
make smoke
```

The smoke test runs Naive and BiFiPeel on `tests/data/toy_graph.txt` with `f(d)=1/d` and verifies that their coreness outputs are identical.

Run the sampling and bounded-hop tests separately with the commands below.

```bash
make smoke-approx smoke-truncation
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
- `Q4_truncation/`: bounded-hop approximation and experiments.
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
- Sampling-Approx initializes or rebuilds its sample with `ceil(0.01 * active_nodes)` sampled targets. Between rebuilds it maintains samples as nodes leave.
- Generated graphs, logs, binaries, and repeated raw outputs are intentionally excluded.
- See [the results index](PAPER_RESULTS.md) for coverage of Tables 12 and 44 and [Figure 4](Q5_hyperparam/README.md) for the recovered summaries and new benchmarks.
- The third-party KHCore implementation is documented in [THIRD_PARTY.md](THIRD_PARTY.md).
- The repository is mixed-license: project code is MIT, while the derived KHCore files remain GPL-2.0. See [LICENSE_SCOPE.md](LICENSE_SCOPE.md).

Validate the compact results and sampling configuration with:

```bash
make validate-paper-artifact
```
