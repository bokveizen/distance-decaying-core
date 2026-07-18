# Curated Results

This release keeps compact result files that directly support the reported tables and figures. Repeated logs, binaries, sampled graphs, and per-process intermediates are excluded.

- `Q1_Q2_running_time/results/exact/`: exact runtime, correctness, and runtime-breakdown CSVs.
- `Q1_Q2_running_time/results/approx/<config>/paper_results.csv`: the 23 manuscript rows for each of the six DDF configurations.
- `Q1_Q2_running_time/results/approx/<config>/runtime_*.csv` and `breakdown_*.csv`: uncapped 1% Sampling-Approx runtime and mechanism records.
- `Q1_Q2_running_time/results/approx/<config>/quality_recomputed.csv`: quality values recomputed from retained exact and approximate coreness outputs where both were available.
- `Q1_Q2_running_time/results/mechanisms/`: empirical attribution of removals to the global-filter, local-filter, and fallback/early-termination paths.
- `Q3_E1_influence/semi_supervised_results_q3e1_revision/`: semi-supervised influence-correlation summaries and selection details.
- `Q3_E1_influence/pipeline_im_results/.../grid_*.csv`: final influence-pipeline grid summaries and normalized evaluation detail.
- `Q3_E2_dense_subgraph/semi_supervised_synthetic_scaled2000_results/`: train/test AUROC detail and aggregates.
- `Q3_E2_dense_subgraph/heldout_tiebreak_ss_results/`: final held-out real-graph dense-subgraph summaries and detail CSVs.
- `Q3_E3_landmark/semi_supervised_landmark_results/`: landmark train/test detail and aggregates.
- `Q3_DDF_sensitivity/results/`: downstream and structural sensitivity detail and summaries.
- `Q4_scalability/results/pokec_scalability.csv`: exact and uncapped 1% approximate Pokec outcomes through 1.28M nodes.
- `Q4_scalability/results/sampling_breakdown.csv`: Sampling-Approx timing and count breakdowns for completed Pokec runs.
- `Q4_scalability/results/run_config.txt` and `source_manifest.txt`: the configuration and source provenance for the Pokec results.

See [PAPER_RESULTS.md](PAPER_RESULTS.md) for the manuscript-to-file map and reproduction commands.
