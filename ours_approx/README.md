# `ours_approx` Harness

## Overview

This folder provides an independent benchmark workflow for comparing:

- `../src/main_naive.cpp`
- `../src/main_ours.cpp`
- `../src/main_naive_approx.cpp`
- `../src/main_ours_approx.cpp`

It is self-contained at the workflow level:

- local build outputs go to `ours_approx/build/`
- standard benchmark results go to `ours_approx/results/`
- runtime-breakdown benchmark results go to `ours_approx/results_breakdown/`
- datasets are read from the repo's existing `data/` folder

This harness does not touch the existing `Q1_Q2_running_time/` scripts.

## Requirements

- GNU/Linux
- `bash`
- `g++` with OpenMP support
- `make`
- `python3`
- `scipy` for Pearson, Spearman, and Kendall output metrics
- the repo `data/` folder present on the target machine

## Files

- `Makefile`: builds the four canonical exact and approximate variants locally in this folder
- `datasets.txt`: the full current Q1/Q2 dataset list
- `run_benchmark.sh`: one-command benchmark entrypoint for runtime-only comparison
- `run_breakdown_benchmark.sh`: benchmark entrypoint that always enables `--runtime-breakdown`
- `run_approx_breakdown_benchmark.sh`: approximate-only breakdown entrypoint for `main_naive_approx` and `main_ours_approx`
- `bootstrap_and_run_breakdown.sh`: fresh-machine wrapper that can install dependencies, then launch the breakdown benchmark
- `summarize.py`: parses logs and writes CSV summaries

## Quick Start

From inside `ours_approx/`:

```bash
bash run_benchmark.sh --approx-sample-rate 0.01
```

That will:

1. compile all benchmark binaries into `build/`
2. run all programs on every dataset listed in `datasets.txt`
3. write outputs, logs, and CSV summaries under `results/<timestamp>/`

To run the same exact-vs-approx sweep with detailed runtime breakdown enabled for every binary:

```bash
bash run_breakdown_benchmark.sh --approx-sample-rate 0.01
```

That will:

1. compile all benchmark binaries into `build/`
2. run all programs on every dataset listed in `datasets.txt` with `--runtime-breakdown`
3. write outputs, logs, and CSV summaries under `results_breakdown/<timestamp>/`

To run only the two approximate binaries for a single discount configuration:

```bash
bash run_approx_breakdown_benchmark.sh \
  --discount-type poly \
  --discount-param 1 \
  --approx-sample-rate 0.01
```

The approximate binaries use uncapped rate-based sampling. At every rebuild
they select `ceil(r * |A|)` targets, where `r` is `--approx-sample-rate` and
`A` is the current active-node set.

The current implementation retains one length-`n` distance vector for each of
the `Theta(rn)` initial sampled targets. Its sampled-distance state therefore
uses `O(rn^2)` memory (plus the graph and linear working state), which explains
the recorded out-of-memory outcome on the larger Pokec subgraph.
Sampling-Approx is a preliminary proof of concept rather than a memory-scalable
implementation.

On a fresh Ubuntu/Debian machine, after cloning the repo you can use:

```bash
bash ours_approx/bootstrap_and_run_breakdown.sh --install-deps -- --approx-sample-rate 0.01
```

To install dependencies first and then launch the same breakdown benchmark.

## Configurable Options

```bash
bash run_benchmark.sh \
  --discount-type poly \
  --discount-param 1 \
  --k-global 2 \
  --k-local 2 \
  --threshold 0.01 \
  --approx-sample-rate 0.01 \
  --approx-seed 1 \
  --repeats 3
```

```bash
bash run_breakdown_benchmark.sh \
  --discount-type poly \
  --discount-param 1 \
  --k-global 2 \
  --k-local 2 \
  --threshold 0.01 \
  --approx-sample-rate 0.01 \
  --approx-seed 1 \
  --repeats 3
```

```bash
bash ours_approx/bootstrap_and_run_breakdown.sh --install-deps -- \
  --discount-type poly \
  --discount-param 1 \
  --approx-sample-rate 0.01 \
  --approx-seed 1 \
  --repeats 3
```

Supported options:

- `--discount-type`
- `--discount-param`
- `--k-global`
- `--k-local`
- `--threshold`
- `--approx-sample-rate` (required)
- `--approx-seed`
- `--approx-filter-radius` (`main_ours_approx` only)
- `--repeats`
- `--dataset-list`
- `--output-dir`

## Outputs

Each standard benchmark run creates:

- `logs/<dataset>/<program>.repN.log`
- `outs/<dataset>/<program>.repN.txt`
- `run_config.txt`
- `runtime_raw.csv`
- `runtime_summary.csv`
- `speedup_summary.csv`
- `error_raw.csv`
- `error_summary.csv`
- `breakdown_raw.csv`
- `breakdown_summary.csv`

The primary runtime metric is the program-reported `Running time:` line. If `/usr/bin/time` is available, wall-clock is also recorded.
Approximation errors are measured against `main_ours` by aligning node ids and computing Pearson, Spearman, and Kendall correlations.
Binaries emit machine-readable `BREAKDOWN_MS` and `BREAKDOWN_COUNT` lines when `--runtime-breakdown` is enabled; these are aggregated into the breakdown CSV files.

Each runtime-breakdown benchmark run creates the same file layout under `results_breakdown/<timestamp>/`.
The per-run log files there preserve both the top-level `Running time:` line and the full `--runtime-breakdown` report emitted by the program.
For exact `main_ours`, local-filter timings are nested subcomponents of incremental node-removal time, not additional top-level runtime buckets.

`speedup_summary.csv` includes:

- exact ours speedup versus exact naive
- naive approx speedup versus exact naive
- ours approx speedup versus exact ours
- ours approx speedup versus naive approx
