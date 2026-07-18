#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/ddc-archives.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

cd "$repo_root"
sha256sum -c ARTIFACTS.sha256

tar -xzf data.tar.gz -C "$tmp_dir"
tar -xzf pokec_data.tar.gz -C "$tmp_dir"
(
    cd "$tmp_dir"
    sha256sum -c "$repo_root/data/DATASETS.sha256"
)

standard_count=$(find "$tmp_dir/data" -maxdepth 1 -type f -name '*.txt' | wc -l)
pokec_count=$(find "$tmp_dir/data/subgraphs_pokec" -maxdepth 1 -type f | wc -l)
[[ "$standard_count" -eq 23 ]]
[[ "$pokec_count" -eq 18 ]]

mkdir -p "$tmp_dir/precomputed/Q1_Q2_running_time" "$tmp_dir/precomputed/Q3_E1_influence"
tar -xzf metric.tar.gz -C "$tmp_dir/precomputed"
tar -xzf Q1_Q2_running_time/precomputed_coreness_results.tar.gz -C "$tmp_dir/precomputed/Q1_Q2_running_time"
tar -xzf Q3_E1_influence/precomputed_influence_simulation_results.tar.gz -C "$tmp_dir/precomputed/Q3_E1_influence"

test -d "$tmp_dir/precomputed/metric"
test -d "$tmp_dir/precomputed/Q1_Q2_running_time/precomputed_coreness_results"
test -d "$tmp_dir/precomputed/Q3_E1_influence/IC_simu"
test -d "$tmp_dir/precomputed/Q3_E1_influence/SIR_simu"

printf 'Archive validation passed: %s standard files and %s Pokec files.\n' "$standard_count" "$pokec_count"
