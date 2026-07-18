#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/ddc-smoke.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT

graph="$repo_root/tests/data/toy_graph.txt"
naive="$repo_root/build/Q1_Q2_running_time/main_naive"
ours="$repo_root/build/Q1_Q2_running_time/main_ours"

"$naive" -i "$graph" -o "$tmp_dir/naive.txt" -d poly -p 1 > "$tmp_dir/naive.log"
"$ours" -i "$graph" -o "$tmp_dir/ours.txt" -d poly -p 1 > "$tmp_dir/ours.log"

sort -n "$tmp_dir/naive.txt" > "$tmp_dir/naive.sorted.txt"
sort -n "$tmp_dir/ours.txt" > "$tmp_dir/ours.sorted.txt"
diff -u "$tmp_dir/naive.sorted.txt" "$tmp_dir/ours.sorted.txt"

printf 'Smoke test passed: Naive and BiFiPeel produced identical exact coreness output.\n'
