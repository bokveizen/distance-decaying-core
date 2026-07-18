# Paper Result Map

This file maps the manuscript evaluations to the compact sources in this
artifact. The manuscript itself is not duplicated in the anonymous repository.

| Evaluation | Retained source |
|---|---|
| Exact runtime and speedup | `Q1_Q2_running_time/results/exact/<config>/` |
| Runtime-component analysis | `Q1_Q2_running_time/results/overview/` |
| Removal-path attribution | `Q1_Q2_running_time/results/mechanisms/` |
| Sampling-Approx speed and quality | `Q1_Q2_running_time/results/approx/<config>/paper_results.csv` |
| Sampling-Approx raw runtime/breakdown | `Q1_Q2_running_time/results/approx/<config>/runtime_*.csv`, `breakdown_*.csv` |
| Influence indicator evaluation | `Q3_E1_influence/semi_supervised_results_q3e1_revision/` |
| Influence pipeline | `Q3_E1_influence/pipeline_im_results/ic10_pipeline_ratio020025030_kgrid_multiseed5_rr2000_5000_20000/` |
| Synthetic dense-subgraph AUROC | `Q3_E2_dense_subgraph/semi_supervised_synthetic_scaled2000_results/` |
| Held-out real dense-subgraph pipeline | `Q3_E2_dense_subgraph/heldout_tiebreak_ss_results/` |
| Landmark evaluation | `Q3_E3_landmark/semi_supervised_landmark_results/` |
| DDF sensitivity | `Q3_DDF_sensitivity/results/` |
| Pokec scalability | `Q4_scalability/results/pokec_scalability.csv` |
| Pokec approximate breakdown | `Q4_scalability/results/sampling_breakdown.csv` |

The approximate experiments use rate `r=0.01` without a fixed sample-count
cap. At every peeling state, the implementation selects
`ceil(r * active_nodes)` targets. Run `make validate-paper-artifact` to verify
the retained sample counts, configuration records, and key Pokec outcomes.

Each experiment README provides the final command and output location. Full
runs can require multiple days; the compact CSVs support result inspection
without rerunning the complete evaluation.
