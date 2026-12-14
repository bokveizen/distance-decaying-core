# High-coreness nodes as dense-subgraph detectors

## Overview

This folder contains the source code for evaluating different core models for detecting planted dense subgraphs.

- Corresponding evaluation: Q3-E2
- Source code files:
  - `../src/KHCore.cpp` and `../src/KHCore.h`: computational algorithm for distance-generalized core decomposition
    - The baseline is adapted from [the official repository](https://github.com/BITDataScience/khcore).
    - **Reference:** Dai et al. "Scaling up distance-generalized core decomposition." CIKM'21
  - `../src/main_ours.cpp`: BiFiPeel for distance-decaying core decomposition
  - `gen_graph.py`: generating random graphs with planted dense subgraphs
  - `read_res.py`: result analysis
  - `run_khcore.sh`: the script for running the distance-generalized core decomposition
  - `run_ours.sh`: the script for running BiFiPeel
  - `../build/Q3_E2_dense_subgraph/`: compiled executables

## How to run

Run commands in this README from `Q3_E2_dense_subgraph/`. Build all required
C++ tools once from the repository root with `make dense`.

### 1. Generate graphs with planted dense subgraphs

```bash
python gen_graph.py
```

### 2. Compute the metrics

```bash
bash run_ours.sh
bash run_khcore.sh
```

### 3. Read the results

```bash
python read_res.py
```

### 4. Run the pipeline-level dense-subgraph evaluation

This evaluates each metric as a pruning or thresholding signal inside an actual
dense-subgraph extraction pipeline.

Generate the original planted graphs and their metrics:

```bash
python gen_graph.py
python generate_pipeline_metrics.py --graph-types er small_world
```

Optionally generate the larger stress graphs and their metrics:

```bash
python gen_pipeline_graphs.py
python generate_pipeline_metrics.py --graph-types er_stress
```

By default, pipeline metric generation includes KHCore metrics,
distance-decaying core metrics, and trussness. Add `cliqueness` explicitly with
`--metrics` after installing `networkit`.

Quick smoke test:

```bash
python pipeline_dense.py \
  --graph-types er \
  --configs 200_15_0.2_0.01_0.01 \
  --graph-indices 0 \
  --candidate-factors 3 \
  --metrics degree khcore_1 poly_1 \
  --smoke
```

Full pruning run:

```bash
python pipeline_dense.py \
  --graph-types er small_world er_stress \
  --candidate-factors 2 3 5 \
  --pipelines prune
```

Appendix thresholding run:

```bash
python pipeline_dense.py \
  --graph-types er small_world er_stress \
  --candidate-factors 3 \
  --pipelines threshold
```

Metric-ordered peeling run:

```bash
python pipeline_dense.py \
  --graph-types er small_world er_stress \
  --pipelines peel
```

This uses each metric as a full-graph greedy peeling order: low-score nodes are
removed first, high-score nodes remain longer, and the densest remaining set is
reported.

Run both true-pipeline protocols together:

```bash
python pipeline_dense.py \
  --graph-types er small_world er_stress \
  --candidate-factors 2 3 5 \
  --pipelines prune peel
```

Outputs are written to `pipeline_dense_results/detail.csv` and
`pipeline_dense_results/summary_by_family.csv`.

### 5. Run the large synthetic semi-supervised AUROC evaluation

```bash
python gen_pipeline_graphs.py --output-root generated_graphs_scaled2000 \
  --n-total 2000 \
  --planted-sizes 100 200 300 400 \
  --p-within 0.03 \
  --p-backgrounds 0.001 0.003 0.005 \
  --n-generate 20 \
  --seed 4242
python generate_pipeline_metrics.py --graph-root generated_graphs_scaled2000 --metric-root metric_scaled2000 \
  --graph-types er_stress \
  --graph-indices 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 \
  --metrics khcore_1 khcore_2 khcore_3 khcore_4 khcore_5 khcore_6 \
    poly_1 poly_5 poly_10 exp_2 exp_5 exp_10 trussness cliqueness \
  --jobs 8 \
  --khcore-threads 4 \
  --omp-threads 4 \
  --force
python semi_supervised_synthetic_eval.py --graph-root generated_graphs_scaled2000 --metric-root metric_scaled2000
```

New CSVs go to `../reruns/synthetic/`. The semi-supervised evaluator infers `n_total` from each generated config name,
uses graph IDs `0`--`9` for parameter selection, and reports held-out AUROC on
graph IDs `10`--`19`.

### 6. Run the held-out real-graph evaluation

The final real-graph experiment computes metrics on 70% training edges,
selects `(k,h)` and `(k,f)` configurations using 10% validation edges, and
reports density on 20% held-out test edges:

```bash
python heldout_tiebreak_ss_eval.py \
  --seeds 0 1 2 3 4 \
  --candidate-fractions 0.05 0.10 0.20 \
  --train-fraction 0.70 \
  --validation-fraction 0.10 \
  --test-fraction 0.20
```

New CSVs go to `../reruns/heldout/`. The retained outputs are under `heldout_tiebreak_ss_results/`.
