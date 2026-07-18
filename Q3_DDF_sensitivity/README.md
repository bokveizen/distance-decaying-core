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
