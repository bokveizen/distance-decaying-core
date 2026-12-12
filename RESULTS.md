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

## Camera-ready measurements

- In Q1_Q2_running_time/results, published_runtime.csv and published_peak_mb.csv transcribe the rounded paper tables. O.O.T. denotes a timeout. N/A denotes an unavailable ratio. The paired columns such as noLF_s and LF give disabled-component time and the factor relative to exact time.
- In mechanisms, removal_counts.csv compares reported counts with run logs. The historical fallback column includes early termination. one_hop_stages.csv records hits and attempts by removal phase. Of 37 configurations with early and late observations, 34 show lower late hit rates.
- In Q4_scalability/results/resources.csv, total_s is algorithm time. process_elapsed_s includes process overhead when available. nested_refresh_s overlaps updates. The exact filter check time is rounded to seconds and included in overall time. Subtract initialization, filter checks and batch rebuild from total time for the residual in Table 11. Missing measurements remain blank.
- Q4_truncation/results and Q3_DDF_sensitivity/ensemble contain the saved bounded-hop and label-free evaluations. See the [paper index](PAPER_RESULTS.md) for aggregation and limitations.
- Q5_hyperparam/figure4_summary.csv records rounded statistics extracted from the vector markers and error bars in Figure 4. Original per-graph timing logs are unavailable.
