# From the paper to the experiments

Use the [12-page paper](paper/camera-ready.pdf) for numbering. The
[extended version](paper/full-paper.pdf) adds details from page 13.
Both PDFs come from manuscript revision 5519a5f. Run commands from the
repository root after installing the README dependencies.

## Quick checks

```bash
make validate
python3 scripts/paired_intervals.py
python3 Q3_DDF_sensitivity/ensemble.py
make extract-data extract-precomputed
python3 scripts/case_study.py
```

The first three commands use toy inputs and saved measurements. Extraction
is needed for the case study and for rerunning evaluation from scores.
For exact peeling and filters (Algorithms 1–5), start with `make core`,
`src/` and the [runtime guide](Q1_Q2_running_time/README.md).
Figures 1–2 illustrate the definitions and algorithm.

| Paper | How to inspect or reproduce it |
| --- | --- |
| Tables 1, 10 | [Runtime results](Q1_Q2_running_time/results/) include published seconds, ablation factors and peak memory. Filter on poly1 and average the available per-graph factors. |
| Tables 2, 16 | [Influence](Q3_E1_influence/README.md) uses the setting rows with 5% tuning. Average held-out correlations across parameters and seeds within graph. |
| Table 3 | Run the case study above. Among the 103 IDCN nodes tied at hop-4 coreness 2040, rank by mean IC influence at p = .08. The script checks the top and bottom ten averages and the Spearman correlation over all 103 nodes. |
| Table 12 | The same script reports the largest distinct score count per family at stored precision. See below for the counting conventions. |
| Table 4 | [RR experiments](Q3_E1_influence/pipeline_im_results/) use the multiseed grid with 2,000/5,000/20,000 RR sets and candidate ratio 0.30. |
| Tables 5–6 | [Dense subgraphs](Q3_E2_dense_subgraph/README.md) covers 12 synthetic settings and real held-out edges at three output sizes. |
| Tables 7, 17 | [Landmarks](Q3_E3_landmark/README.md) includes the shared evaluation-pair rule. See summary_by_dataset.csv and group selection_summary.csv by budget and family. |
| Tables 8, 14 | [Ensembles and perturbations](Q3_DDF_sensitivity/README.md) includes the six-score ranking, compact outcomes and ±5% sweep. |
| Table 9, H.4 | [Truncation](Q4_truncation/README.md) includes the solver, radius sweep and scale measurements. |
| Table 11, G.1, H.5 | [Mechanism counts](Q1_Q2_running_time/results/mechanisms/) and [Pokec timings](Q4_scalability/results/resources.csv) separate node counts and time shares. |
| Table 13 | Count selected functions in influence detail, real evaluation detail and landmark selection rows. See scripts/validate_camera_ready.py. |
| Table 15 | scripts/paired_intervals.py resamples paired graph means 10,000 times with seed 2027. For synthetic graphs, resample instances within each setting. Lower landmark error is better. |
| Figure 3 | [Scalability](Q4_scalability/README.md) plots saved Pokec runs. |
| Figure 4 | [Hyperparameter runner](Q5_hyperparam/README.md) supports new measurements. The original plot observations are unavailable. |

## Known differences

- Tables 12 and 44. All ten graphs use node IDs 1 through n. An earlier
  hop-core implementation allocated IDs 0 through n, adding an isolated
  node with score zero. The released score files contain only graph nodes.
  Counting them lowers all 60 reported hop-core counts by one.
  The older distance-decaying solver printed six significant digits.
  Formatting the archived 12-decimal scores with `format(score, ".6g")`
  reproduces 51 of the 60 counts in Table 44 and nine of the ten maxima
  in Table 12 (12,326 on EPNN versus 12,327 in print). The script reports
  full stored precision. Both conventions preserve the more-than-twofold
  difference on all ten graphs.
- Table 15. The original pooled real-density lower bound is
  −0.0011479391. At four decimals this gives −0.0011, while the paper
  reports −0.0012. The interval includes zero in either case.
- Historical runtime, memory and approximation values are observations
  from separate runs. The quick checks verify saved results. Full reruns
  can take days and depend on hardware. Coverage of the extended appendix
  is selective.
