#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR="${REPO_ROOT}/build/Q4_scalability"
make -C "$REPO_ROOT" scalability

dataset="soc-lastfm"
p_output="${SCRIPT_DIR}/output/naive"
p_log="${SCRIPT_DIR}/log/naive"
mkdir -p $p_output
mkdir -p $p_log

type="poly"
param="1.0"
k_global=2
k_local=2

k_list=(10000 20000 40000 80000 160000 320000 640000)

p_input="${SCRIPT_DIR}/subgraphs/${dataset}"
init_node=$1

mkdir -p "${p_output}/${dataset}"
mkdir -p "${p_log}/${dataset}"

for k in "${k_list[@]}"; do
    network="${p_input}/${init_node}_${k}.txt"
    f_output="${p_output}/${dataset}/${k}.txt"
    f_log="${p_log}/${dataset}/${k}.log"

    "${BUILD_DIR}/main_naive" -i "$network" -o "${f_output}" -d "$type" -p "$param" -kg "$k_global" -kl "$k_local" > "${f_log}"
done
