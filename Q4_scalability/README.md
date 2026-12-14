# Scalability analysis

## Overview

This folder contains the source code for evaluating how the running time of our algorithm scales with the size of the graph.

- Corresponding evaluation: Q4
- Source code files:
  - `../src/main_naive.cpp`: the naive peeling algorithm
  - `../src/main_ours.cpp`: BiFiPeel
  - `../src/Q4_scalability/bfs_traversal.cpp`: BFS traversal
  - `../src/Q4_scalability/bfs_subgraph.cpp`: subgraph generation based on BFS traversal sequence
  - `generate_bfs.sh`: script for generating BFS traversal sequences
  - `generate_subgraph.sh`: script for generating subgraphs based on BFS traversal sequences
  - `generate_lastfm.sh`: script for generating subgraphs for the LastFM dataset
  - `run_lastfm_naive.sh`: script for running the naive peeling algorithm on the generated subgraphs
  - `run_lastfm_ours.sh`: script for running BiFiPeel on the generated subgraphs
  - `../build/Q4_scalability/`: compiled executables

## How to run

Run the LastFM commands and the plotting script from `Q4_scalability/` after extracting the inputs as described in the [root README](../README.md).

The retained `results/` directory contains the compact final Pokec runtime and
mechanism CSVs. Extract `pokec_data.tar.gz` from the repository root with
`make extract-data` to recover the full graph and published snowball samples.
The approximate runs use `f(d)=1/d`, rate `r=0.01`, and the uncapped sample
count `ceil(r * active_nodes)`.
The implementation stores one length-`|V|` distance vector per sampled target,
so this state requires `O(r|V|^2)` memory and can exhaust memory even though
only a fraction of targets is sampled.

### 1. Generate LastFM subgraphs using snowball sampling

```bash
bash generate_lastfm.sh 42
```

### 2. Run the computational code

```bash
bash run_lastfm_ours.sh 42
bash run_lastfm_naive.sh 42
```

### 3. Read the results

Check the log files in the `log` folder. The paper-facing Pokec records are in
`results/pokec_scalability.csv`; detailed approximate timing and counters are
in `results/sampling_breakdown.csv`.

To rerun Sampling-Approx on a published subgraph from the **repository root**, run

```bash
make approx
./ours_approx/build/main_ours_approx \
  -i data/subgraphs_pokec/pokec_snowball_seed42_640000.txt \
  -o ours_approx/build/pokec_640000_poly1_rate001.txt \
  -d poly -p 1 --approx-sample-rate 0.01 --approx-seed 1 \
  -kg 2 -kl 2 -t 0.01 --runtime-breakdown
```

From `Q4_scalability/`, regenerate the Pokec scalability figure with

```bash
python plot_figure3_pokec_scalability.py
```

The plot script reads `results/pokec_scalability.csv`; no timing values are
embedded in the plotting code.
