#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
BUILD_DIR="${REPO_ROOT}/build/Q5_hyperparam"
make -C "$REPO_ROOT" hyperparam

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
    "ca-HepPh"
    "ca-AstroPh"
    "soc-brightkite"
    "soc-douban"
    "web-sk-2005"
    "soc-slashdot"
    "soc-Slashdot0811"
    "ca-dblp-2010"
    "soc-gowalla"
    "soc-delicious"
    "soc-youtube"
    "soc-flickr"
    "soc-lastfm"
)

decay_type=$1
decay_param=$2
p_output="${SCRIPT_DIR}/output/${decay_type}_${decay_param}"
p_log="${SCRIPT_DIR}/log/${decay_type}_${decay_param}"
mkdir -p "$p_output"
mkdir -p "$p_log"
if (( $# > 2 )); then
    dataset_list=("${@:3}")
fi

config_list=(
    "2 2 0.01"
    "1 2 0.01"
    "3 2 0.01"
    "2 1 0.01"
    "2 3 0.01"
    "2 2 0.001"
    "2 2 0.1"
)


for dataset in "${dataset_list[@]}"; do
    network="${REPO_ROOT}/data/${dataset}.txt"

    mkdir -p "${p_output}/${dataset}"
    mkdir -p "${p_log}/${dataset}"

    for config in "${config_list[@]}"; do
        IFS=' ' read -r k_global k_local t <<< "$config"

        echo "Running $dataset with config $config"

        f_output="${p_output}/${dataset}/${k_global}_${k_local}_${t}.txt"
        f_log="${p_log}/${dataset}/${k_global}_${k_local}_${t}.log"

        "${BUILD_DIR}/main_ours" -i "$network" -o "${f_output}" -d "$decay_type" -p "$decay_param" -kg "$k_global" -kl "$k_local" -t "$t" > "${f_log}"

        echo "Done $dataset with config $config"
    done
done
