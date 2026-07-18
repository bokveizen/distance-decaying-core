#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/ddc-approx-smoke.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

cd "$repo_root"
for program in main_naive_approx main_ours_approx; do
    ./ours_approx/build/"$program" \
        -i tests/data/toy_graph.txt \
        -o "$tmp_dir/$program.out" \
        --approx-sample-rate 0.40 \
        --approx-seed 1 \
        --runtime-breakdown >"$tmp_dir/$program.log"
    grep -q 'approx_mode: uncapped sampled-target full recomputation' "$tmp_dir/$program.log"
    grep -Eq 'BREAKDOWN_COUNT initial_sampled_targets (count )?2($|\.0+$)' "$tmp_dir/$program.log"
done

diff -u "$tmp_dir/main_naive_approx.out" "$tmp_dir/main_ours_approx.out"
echo "Approximate smoke test passed with uncapped ceil(rate * nodes) sampling."
