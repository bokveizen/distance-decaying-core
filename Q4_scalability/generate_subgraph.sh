#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR="${REPO_ROOT}/build/Q4_scalability"
make -C "$REPO_ROOT" scalability

dataset=$1
start_node=$2
k=$3

network="${REPO_ROOT}/data/${dataset}.txt"
bfs_sequence="${SCRIPT_DIR}/bfs_seq/${dataset}/${start_node}.txt"
subgraph_output="${SCRIPT_DIR}/subgraphs/${dataset}/${start_node}_${k}.txt"

mkdir -p "${SCRIPT_DIR}/subgraphs/${dataset}"

"${BUILD_DIR}/bfs_subgraph" "$network" "$bfs_sequence" "$k" "$subgraph_output"
