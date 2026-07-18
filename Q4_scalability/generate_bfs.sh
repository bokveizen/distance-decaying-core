#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
dataset=$1
BUILD_DIR="${REPO_ROOT}/build/Q4_scalability"

make -C "$REPO_ROOT" scalability

# Set up paths
network="${REPO_ROOT}/data/${dataset}.txt"
p_output="${SCRIPT_DIR}/bfs_seq"
# Create output directories
mkdir -p "${p_output}/${dataset}"

# Get starting node from input argument
start_node=$2

echo "Generating BFS sequence from starting node: $start_node"

# Counter for progress
count=0

f_output="${p_output}/${dataset}/${start_node}.txt"

# Run BFS traversal
"${BUILD_DIR}/bfs_traversal" "$network" "$start_node" "$f_output"
