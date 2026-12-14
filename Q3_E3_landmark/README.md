# High-coreness nodes as shortest-path landmarks

## Overview

This folder contains the source code for evaluating different core models for selecting shortest-path landmarks.

- Corresponding evaluation: Q3-E3
- Source code files:
  - `../src/KHCore.cpp` and `../src/KHCore.h`: computational algorithm for distance-generalized core decomposition
    - The baseline is adapted from [the official repository](https://github.com/BITDataScience/khcore).
    - **Reference:** Dai et al. "Scaling up distance-generalized core decomposition." CIKM'21
  - `../src/main_ours.cpp`: BiFiPeel for distance-decaying core decomposition
  - `../src/Q3_E3_landmark/compute_errors.cpp`: estimation error computation
  - `generate_landmarks.py`: landmark generation
  - `read_res.py`: result analysis
  - `../scripts/get_metric.py`: shared metric generator for real-dataset experiments
  - `run_khcore.sh`: batch wrapper for `khcore_*`, `trussness`, and `cliqueness`
  - `run_ours.sh`: batch wrapper for `poly_*` and `exp_*`
  - `run_landmark.sh`: the script for estimation error computation using the generated landmarks
  - `../build/Q3_E3_landmark/`: compiled executables

## Metric output format

All shared metric files should live under:

```bash
../metric/<dataset>/<metric_name>.txt
```

Precomputed shared metric files are stored at the repository root as
`metric.tar.gz`. From the repository root, extract them with:

```bash
make extract-precomputed
```

Each metric file uses the unified plain-text format:

```text
<node_id> <metric_value>
```

One node per line. The current shared metric set is:

- `khcore_1` to `khcore_6`
- `poly_1`, `poly_5`, `poly_10`
- `exp_2`, `exp_5`, `exp_10`
- `trussness`
- `cliqueness`

`cliqueness` is computed through the Python `networkit` package.

## How to run

Run the following commands from `Q3_E3_landmark/` after extracting the inputs as described in the [root README](../README.md).

### 1. Compute the metrics

```bash
bash run_ours.sh
bash run_khcore.sh
```

For one dataset only, run the shared generator directly:

```bash
python ../scripts/get_metric.py \
  --input ../data/web-polblogs.txt \
  --dataset web-polblogs
```

### 2. Generate landmarks

```bash
python generate_landmarks.py
```

### 3. Compute the relative errors

```bash
bash run_landmark.sh
```

### 4. Read the results

```bash
python read_res.py
```

### 5. Run the semi-supervised held-out evaluation

With precomputed scores, skip steps 1–4. The evaluation selects the metric configuration on sampled training
pairs and evaluates it on disjoint held-out pairs:

```bash
python semi_supervised_landmark_eval.py \
  --train-pairs 5000 \
  --eval-pairs 50000 \
  --pair-seeds 0 1 2 3 4 \
  --budgets 5 10 20 50 100 \
  --tie-seeds 0 1 2 3 4 5 6 7 8 9
```

New CSVs go to `../reruns/landmarks/`. The saved results are under `semi_supervised_landmark_results/`.

For each graph we draw 50,000 evaluation pairs and remove the union of
all tuning pairs across five landmark budgets and five pair seeds. Reversed
endpoints count as the same pair. Every method uses the same remaining
27,090–49,981 pairs on that graph. The oracle columns are diagnostics.
Use the SS columns for Tables 7 and 17.
