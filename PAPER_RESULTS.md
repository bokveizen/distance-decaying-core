# From the paper to the experiments

Use the [12-page paper](paper/camera-ready.pdf) for numbering. The
[extended version](paper/full-paper.pdf) adds details from page 13.
Both PDFs come from manuscript revision 33991a8. Run commands from the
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
[Figure 1](tests/data/figure1.txt) can be run with the polynomial exponent set to 4 as shown in the [quick start](README.md#quick-start). Both exact solvers give a minimum path score of 1.08658 (1.09 rounded to two decimals). The paper labels the lower endpoint 1.10. The ranking of the three structures is unchanged. Figure 2 illustrates the filters.

| Paper | How to inspect or reproduce it |
| --- | --- |
| Tables 1, 10 | [Runtime results](Q1_Q2_running_time/results/) include published seconds, ablation factors and peak memory. Filter on poly1 and average the available per-graph factors. |
| Tables 2, 16 | [Influence](Q3_E1_influence/README.md) uses the setting rows with 5% tuning. Average held-out correlations across parameters and seeds within graph. |
| Table 3 | Run the case study above. Among the 103 IDCN nodes tied at hop-4 coreness 2040, rank by mean IC influence at p = .08. The script checks the top and bottom ten averages and the Spearman correlation over all 103 nodes. |
| Tables 12, 44 | The case study script checks node IDs against the graph, counts distinct integer hop-core scores and rounds distance-decaying scores to six significant digits for counting only. Table 44 gives each configuration and Table 12 takes the maximum within each family. |
| Table 4 | [RR experiments](Q3_E1_influence/pipeline_im_results/) use the multiseed grid with 2,000/5,000/20,000 RR sets and candidate ratio 0.30. |
| Tables 5–6 | [Dense subgraphs](Q3_E2_dense_subgraph/README.md) covers 12 synthetic settings and real held-out edges at three output sizes. |
| Tables 7, 17 | [Landmarks](Q3_E3_landmark/README.md) includes the shared evaluation-pair rule. See summary_by_dataset.csv and group selection_summary.csv by budget and family. |
| Tables 8, 14 | [Ensembles and perturbations](Q3_DDF_sensitivity/README.md) includes the six-score ranking, compact outcomes and ±5% sweep. |
| Table 9, H.4 | [Truncation](Q4_truncation/README.md) includes the solver, radius sweep and scale measurements. |
| Table 11, G.1, H.5 | [Mechanism counts](Q1_Q2_running_time/results/mechanisms/) and [Pokec timings](Q4_scalability/results/resources.csv) separate node counts and time shares. |
| Table 13 | Count selected functions in influence detail, real evaluation detail and landmark selection rows. See scripts/validate_camera_ready.py. |
| Table 15 | scripts/paired_intervals.py resamples paired graph means 10,000 times with seed 2027. For synthetic graphs, resample instances within each setting. Lower landmark error is better. |
| Figure 3 | [Scalability](Q4_scalability/README.md) plots saved Pokec runs. |
| Figure 4 | [Hyperparameter sensitivity](Q5_hyperparam/README.md) includes summaries recovered from the published plot, a redraw script and a runner for new measurements. Original per-graph timings are unavailable. |

## Measurement coverage

- Historical runtime, memory and approximation values are observations
  from separate runs. The quick checks verify saved results. Full reruns
  can take days and depend on hardware. Coverage of the extended appendix
  is selective.
