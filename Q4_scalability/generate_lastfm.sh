#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
init_node=$1

bash "${SCRIPT_DIR}/generate_bfs.sh" soc-lastfm "$init_node"

k_list=(10000 20000 40000 80000 160000 320000 640000)

for k in "${k_list[@]}"; do
    bash "${SCRIPT_DIR}/generate_subgraph.sh" soc-lastfm "$init_node" "$k"
done
