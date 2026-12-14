# DDF selection and sensitivity (Appendix I)

Run from the repository root with the [experiment dependencies](../README.md)
installed. Extract the graphs, shared scores and simulations first.

```bash
make extract-data extract-precomputed
make smoke-sensitivity
```

The smoke test runs one example per task in a temporary directory. It
compares the scores against saved results, including one held-out synthetic
graph. Its partial means are unsuitable for comparisons across methods.

## Reproduce Table 14

The sensitivity analysis evaluates each selected decay parameter at 95%,
100% and 105% of its value. For example, `poly_5` is compared with
`poly_4.75` and `poly_5.25`. Generate the 2,000-node graphs with the same
settings, order and seed as the [synthetic experiment](../Q3_E2_dense_subgraph/README.md).
Skip generation if step 5 there already created these graphs.

```bash
python3 Q3_E2_dense_subgraph/gen_pipeline_graphs.py --output-root Q3_E2_dense_subgraph/generated_graphs_scaled2000 \
  --n-total 2000 --planted-sizes 100 200 300 400 --p-within 0.03 \
  --p-backgrounds 0.001 0.003 0.005 --n-generate 20 --seed 4242
python3 Q3_DDF_sensitivity/ddf_sensitivity_eval.py --khcore-threads 8
```

The script uses the saved selections and baselines, including the normalized
influence grid for budgets 5, 10 and 20 at candidate ratio 0.30. It generates
missing scores for the planted graphs and recreates real training splits
and metrics from the graph inputs. No private run directories are required.

New summaries, details and intermediate files go to `reruns/sensitivity/`.
Use a fresh `--output-dir` when changing inputs because scores are cached.
For graphs generated elsewhere, pass their parent directory containing
`er_stress/` via `--graph-root`. Compare the resulting summaries with the
saved files below. Runtime measurements can vary.

Tracked outputs:

- `results/downstream_summary.csv`
- `results/downstream_detail.csv`
- `results/structural_summary.csv`
- `results/structural_detail.csv`
- `results/metric_manifest.csv`

Generated metric files, temporary binaries, and held-out train-edge graphs are
ignored because they are large and reproducible from the script.

## Table 8 and saved measurements

Run from the repository root. After extracting the precomputed scores, use
`python3 Q3_DDF_sensitivity/ensemble.py metric/web-polblogs` to print one
normalized ensemble score per node. Each of the six score vectors is divided
by its maximum before averaging. An all-zero vector contributes zero.

Run `python3 Q3_DDF_sensitivity/ensemble.py` without arguments to aggregate
the saved evaluation rows in `ensemble/`. These rows record the performance
of the ensemble by graph and budget or by synthetic setting. Spread and
density gains use ratios to the unrestricted and default baselines,
respectively, before averaging. This command does not rerun the simulations.

For the perturbation results we recomputed IC on the held-out 95% of nodes
and landmark error on the shared held-out pairs. We retained the other
three evaluations and structural measurements from the original runs.
