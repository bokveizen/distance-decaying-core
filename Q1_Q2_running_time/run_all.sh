#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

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
BUILD_DIR="${REPO_ROOT}/build/Q1_Q2_running_time"
p_output="${SCRIPT_DIR}/output/${decay_type}_${decay_param}"
p_log="${SCRIPT_DIR}/log/${decay_type}_${decay_param}"

make -C "$REPO_ROOT" core

mkdir -p $p_output
mkdir -p $p_log

for dataset in "${dataset_list[@]}"; do
    network="${REPO_ROOT}/data/${dataset}.txt"
    mkdir -p "${p_output}/${dataset}"
    mkdir -p "${p_log}/${dataset}"

    echo "$dataset start"

    "${BUILD_DIR}/main_naive" -i "$network" -o "${p_output}/${dataset}/naive.txt" -d $decay_type -p $decay_param > "${p_log}/${dataset}/naive.log"
    "${BUILD_DIR}/main_ours" -i "$network" -o "${p_output}/${dataset}/ours.txt" -d $decay_type -p $decay_param > "${p_log}/${dataset}/ours.log"
    "${BUILD_DIR}/main_ours" -i "$network" -o "${p_output}/${dataset}/noGF.txt" -d $decay_type -p $decay_param --no-gf > "${p_log}/${dataset}/noGF.log"
    "${BUILD_DIR}/main_ours" -i "$network" -o "${p_output}/${dataset}/noLF.txt" -d $decay_type -p $decay_param --no-lf > "${p_log}/${dataset}/noLF.log"
    "${BUILD_DIR}/main_ours" -i "$network" -o "${p_output}/${dataset}/noFB.txt" -d $decay_type -p $decay_param --no-fb > "${p_log}/${dataset}/noFB.log"
    "${BUILD_DIR}/main_noPR" -i "$network" -o "${p_output}/${dataset}/noPR.txt" -d $decay_type -p $decay_param > "${p_log}/${dataset}/noPR.log"

    # print the dataset name
    echo "$dataset done"
done
