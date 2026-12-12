# Q3 DDF sensitivity analysis

This directory contains the local DDF-parameter perturbation analysis used for
Appendix `appx:ddf_sensitivity`.

The experiment starts from the semi-supervisedly selected `(k,f)` configuration
for each Q3 setting, then evaluates the selected DDF and the two local
perturbations obtained by multiplying the decay parameter by `0.95` and `1.05`.
For example, `poly_5` is compared with `poly_4.75` and `poly_5.25`.

Run:

```bash
python Q3_DDF_sensitivity/ddf_sensitivity_eval.py \
  --output-dir Q3_DDF_sensitivity/results \
  --khcore-threads 8
```

Tracked outputs:

- `results/downstream_summary.csv`
- `results/downstream_detail.csv`
- `results/structural_summary.csv`
- `results/structural_detail.csv`
- `results/metric_manifest.csv`

Generated metric files, temporary binaries, and held-out train-edge graphs are
ignored because they are large and reproducible from the script.

## Tables 8 and 14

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
