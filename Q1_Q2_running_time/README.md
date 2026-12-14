# Running time analysis

## Overview

This folder contains the source code for evaluating the running time of different algorithms for distance-decaying core decomposition.

- Corresponding evaluations: Q1 (speed) and Q2 (component contribution)
- Source code files:
  - `../src/main_naive.cpp`: the naive peeling algorithm
    - Use `--runtime-breakdown` to print detailed runtime breakdown and analysis
  - `../src/main_ours.cpp`: BiFiPeel
    - Use `--no-gf` to disable global filters
    - Use `--no-lf` to disable local filters
    - Use `--no-fb` to disable fallback from-scratch updates
    - Use `--runtime-breakdown` to print detailed runtime breakdown and analysis
    - When `--runtime-breakdown` is enabled, machine-readable `BREAKDOWN_MS` and
      `BREAKDOWN_COUNT` lines are emitted for post-processing.
  - `Makefile`: the Makefile for compiling the code
  - `run_all.sh`: the script for running the algorithms
  - `postprocess_breakdown_results.py`: parses runtime-breakdown logs and writes
    `breakdown_raw.csv`, `breakdown_summary.csv`, and `breakdown_validation.csv`
  - `precomputed_coreness_results.tar.gz`: exact `main_ours` coreness outputs for
    reproducibility/reference without recomputation
  - `../build/Q1_Q2_running_time/`: compiled executables

## How to run

Run the following commands from `Q1_Q2_running_time/` after extracting the inputs as described in the [root README](../README.md).

### 1. Compile the code

```bash
make -C .. core
```

### 2. Run the algorithms with different configurations

```bash
bash run_all.sh poly 1
bash run_all.sh poly 5
bash run_all.sh poly 10
bash run_all.sh exp 2
bash run_all.sh exp 5
bash run_all.sh exp 10
```

### 3. Read the results

Check the log files in the `log` folder.

If you only need the exact `main_ours` coreness outputs, run
`make -C .. extract-precomputed` and check `precomputed_coreness_results/`. These files are named separately from the
generated `output/` directory so rerunning `run_all.sh` will not overwrite them.

The compact CSVs retained for the paper are under `results/`; they can be
inspected without extracting raw run logs. Approximate results are grouped by
DDF under `results/approx/<config>/`. Every retained Sampling-Approx run uses
the uncapped sample count `ceil(0.01 * active_nodes)`. Each directory contains
the manuscript rows (`paper_results.csv`), runtime and mechanism records,
recomputed quality values where source outputs were retained, and provenance.

Validate these invariants from the repository root with:

```bash
make validate-paper-artifact
```

### 4. Post-process runtime-breakdown results

For a result directory with `logs/<dataset>/<program>.repN.log`, run:

```bash
python3 postprocess_breakdown_results.py \
  --results-dir /path/to/a/runtime-run
```

The script supports both the current machine-readable `BREAKDOWN_*` lines and
older human-readable breakdown logs. It validates that:

- top-level runtime buckets sum to `Running time`
- detailed incremental buckets sum to incremental node-removal time
- runtime-share percentages sum to approximately 100%
- logs do not contain crash/error markers

The top-level buckets are initial centrality, incremental node removal,
fallback batch removal, fallback recomputation, and bookkeeping/other.
Local-filter timings are nested subcomponents of incremental node removal; do
not add them again when computing a top-level total.
