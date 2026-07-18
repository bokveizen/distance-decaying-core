#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
p_data="${REPO_ROOT}/data"
BUILD_DIR="${REPO_ROOT}/build/Q3_E1_influence"

make -C "$REPO_ROOT" influence
cd "$SCRIPT_DIR"

dataset_list=(
    "web-polblogs"
    "web-google"
    "soc-wiki-Vote"
    "web-edu"
    "web-BerkStan"
    "web-webbase-2001"
    "web-spam"
    "web-indochina-2004"
    "ca-CondMat"
    "soc-epinions"
)

mkdir -p IC_simu
mkdir -p SIR_simu

for dataset in ${dataset_list[@]}; do
    mkdir -p IC_simu/${dataset}
    mkdir -p SIR_simu/${dataset}

    # IC
    p_list=(0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10)
    for p in ${p_list[@]}; do
        "${BUILD_DIR}/influence_IC_each_node" $p_data/${dataset}.txt 10000 $p IC_simu/${dataset}/${p}.txt
    done

    # SIR
    p_list=(0.01 0.03 0.05 0.08 0.12 0.17 0.25 0.35 0.50 0.75)
    for p in ${p_list[@]}; do
        "${BUILD_DIR}/influence_SIR_each_node" $p_data/${dataset}.txt 10000 $p 1.0 SIR_simu/${dataset}/${p}.txt
    done
done
