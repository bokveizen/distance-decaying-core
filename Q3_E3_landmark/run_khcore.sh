#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
GET_METRIC_SCRIPT="${SCRIPT_DIR}/../scripts/get_metric.py"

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

for dataset in "${dataset_list[@]}"; do
    network="${SCRIPT_DIR}/../data/${dataset}.txt"
    echo "${dataset} start"
    python3 "$GET_METRIC_SCRIPT" \
        --input "$network" \
        --dataset "$dataset" \
        --output-root "${REPO_ROOT}/metric" \
        --build-dir "${REPO_ROOT}/build/get_metric" \
        --bin-dir "${REPO_ROOT}/bin" \
        --metrics khcore_1 khcore_2 khcore_3 khcore_4 khcore_5 khcore_6 trussness cliqueness
    echo "${dataset} done"
done
