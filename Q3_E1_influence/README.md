# High-coreness nodes as high-influence indicators

## Overview

This folder contains the source code for evaluating different core models for identifying influential nodes.

- Corresponding evaluation: Q3-E1
- Source code files:
  - `../src/KHCore.cpp` and `../src/KHCore.h`: computational algorithm for distance-generalized core decomposition
    - The source code is cloned from [the official repository](https://github.com/BITDataScience/khcore).
    - **Reference:** Dai et al. "Scaling up distance-generalized core decomposition." CIKM'21
  - `../src/main_ours.cpp`: the proposed algorithm for distance-decaying core decomposition
  - `../src/Q3_E1_influence/influence_{IC/SIR}_each_node.cpp`: simulation of IC/SIR model
  - `read_res.py`: result analysis
  - `semi_supervised_eval.py`: semi-supervised metric-family selection and evaluation
  - `../scripts/get_metric.py`: shared metric generator for real-dataset experiments
  - `run_khcore.sh`: batch wrapper for `khcore_*`, `trussness`, and `cliqueness`
  - `run_ours.sh`: batch wrapper for `poly_*` and `exp_*`
  - `run_simu.sh`: the script for running the simulation
  - `../build/Q3_E1_influence/`: compiled executables

## Metric output format

All downstream metric files should live under:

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

### 1. Run the simulation

```bash
bash run_simu.sh
```

### 2. Compute the metrics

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

### 3. Read the results

```bash
python read_res.py
```

### 4. Run the semi-supervised evaluation

```bash
python semi_supervised_eval.py --output-dir semi_supervised_results_q3e1_revision
```

This script assumes:

- simulation outputs are under either `IC_simu/<dataset>_<p>.txt` and
  `SIR_simu/<dataset>_<p>.txt`, or the nested layout
  `IC_simu/<dataset>/<p>.txt` and `SIR_simu/<dataset>/<p>.txt`
- metric files are under `../metric/<dataset>/`

Precomputed simulation outputs are stored in
`precomputed_influence_simulation_results.tar.gz`. Extract them from this
directory before running the semi-supervised evaluation:

```bash
make -C .. extract-precomputed
```

By default, `semi_supervised_eval.py` uses a 5% labeled-node training split,
five random seeds, Spearman correlation, and both selection scopes:

- `dataset`: choose one best `fcore` and one best `khcore` metric per dataset,
  averaged over all diffusion parameters.
- `setting`: choose the best `fcore` and `khcore` metrics separately for each
  dataset-parameter pair.

`trussness` and `cliqueness` are reported as fixed baselines rather than tuned
against each other.

Useful options:

```bash
python semi_supervised_eval.py \
  --train-ratios 0.05 \
  --seeds 0 1 2 3 4 \
  --selection-scopes dataset setting
```

### 5. Run the pipeline-level influence maximization evaluation

This evaluates each metric as a candidate generator for seed-set selection.
For IC, the script uses reverse-reachable-set greedy selection and independent
RR sets for final spread evaluation.
The script also reports a `full_graph` baseline, where the same seed-selection
algorithm is allowed to choose from all nodes instead of a metric-filtered
candidate pool.

First ensure the shared metric files exist at `../metric/`:

```bash
make -C .. extract-precomputed
```

Quick auto-tuned smoke test:

```bash
python pipeline_im_autotune.py \
  --datasets web-polblogs \
  --ic-probs 0.05 \
  --seed-budget 3 \
  --candidate-ratios 0.20 \
  --smoke
```

The final paper experiment uses ten IC probabilities, budgets 3/5/10/20,
candidate ratios 0.20/0.25/0.30, five independent base seeds, and independent
RR sets for selection, tuning, and evaluation. Reproduce its run grid with:

```bash
root=pipeline_im_results/reproduced_final_grid
for k in 3 5 10 20; do
  for ratio in 0.20 0.25 0.30; do
    ratio_tag=${ratio/./}
    tag="k${k}_ratio${ratio_tag}"
    python pipeline_im_autotune.py \
      --seed-budget "$k" --candidate-ratios "$ratio" \
      --base-seeds 0 1 2 3 4 \
      --rr-select 2000 --rr-tune 5000 --rr-eval 20000 \
      --output-dir "$root/$tag"
  done
done
python summarize_pipeline_kgrid.py "$root"
```

The retained aggregate outputs are under
`pipeline_im_results/ic10_pipeline_ratio020025030_kgrid_multiseed5_rr2000_5000_20000/`.

For Tables 2 and 16 filter the dataset summaries to selection_scope=setting
and train_ratio=0.05. Select using the sampled nodes only. Every tuned and
fixed score uses the same remaining nodes for evaluation. The *_heldout_*
columns replace the earlier *_all_* columns. Use the dataset means with
equal graph weights. The dataset selection scope is an additional diagnostic.
