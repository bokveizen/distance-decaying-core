#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
DEFAULT_DATASET_LIST="${SCRIPT_DIR}/datasets.txt"

discount_type="poly"
discount_param="1"
k_global="2"
k_local="2"
threshold="0.01"
approx_sample_rate="0.01"
approx_seed="1"
approx_filter_radius=""
repeats="1"
dataset_list="${DEFAULT_DATASET_LIST}"
output_dir=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Benchmark only the two approximate variants across a dataset list with runtime breakdown enabled:
  - main_naive_approx
  - main_ours_approx

Options:
  --discount-type <poly|exp>   Discount type passed to both binaries (default: ${discount_type})
  --discount-param <value>     Discount parameter passed to both binaries (default: ${discount_param})
  --k-global <value>           Global filter hop threshold (default: ${k_global})
  --k-local <value>            Local filter hop threshold (default: ${k_local})
  --threshold <value>          From-scratch threshold ratio (default: ${threshold})
  --approx-sample-rate <value> Required sampled target ratio in (0, 1] (default: ${approx_sample_rate})
  --approx-seed <value>        Deterministic seed for approximate sampling (default: ${approx_seed})
  --approx-filter-radius <val> Sample-source refresh radius for main_ours_approx (default: k-local)
  --repeats <value>            Number of repeated runs per dataset and program (default: ${repeats})
  --dataset-list <file>        Dataset list file, one dataset name per line (default: ${dataset_list})
  --output-dir <dir>           Output directory (default: ours_approx/results_breakdown/<timestamp>_approx)
  -h, --help                   Show this help message

Examples:
  $(basename "$0")
  $(basename "$0") --discount-type exp --discount-param 2
  $(basename "$0") --discount-type poly --discount-param 10 --approx-sample-rate 0.01
EOF
}

require_command() {
    local cmd="$1"
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "Error: required command not found: ${cmd}" >&2
        exit 1
    fi
}

resolve_path() {
    local path="$1"
    if [[ "${path}" = /* ]]; then
        printf '%s\n' "${path}"
    else
        printf '%s\n' "${PWD}/${path}"
    fi
}

validate_rate() {
    local value="$1"
    awk -v value="${value}" 'BEGIN {
        if (value !~ /^(([0-9]+)(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?$/) {
            exit 1
        }
        numeric_value = value + 0
        if (numeric_value <= 0 || numeric_value > 1) {
            exit 1
        }
    }'
}

write_runtime_summary() {
    local runtime_raw="$1"
    local runtime_summary="$2"
    {
        printf 'discount_type,discount_param,dataset,program,avg_running_time_ms,min_running_time_ms,max_running_time_ms,avg_elapsed_seconds\n'
        awk -F, '
NR == 1 { next }
{
    key = $1 "," $2 "," $3 "," $4
    sum[key] += $6
    count[key] += 1
    if (!(key in min) || $6 < min[key]) min[key] = $6
    if (!(key in max) || $6 > max[key]) max[key] = $6
    elapsed = $7
    if (elapsed != "") {
        elapsed_sum[key] += elapsed
        elapsed_count[key] += 1
    }
}
END {
    for (key in count) {
        avg_elapsed = elapsed_count[key] ? sprintf("%.3f", elapsed_sum[key] / elapsed_count[key]) : ""
        printf "%s,%.3f,%.3f,%.3f,%s\n", key, sum[key] / count[key], min[key], max[key], avg_elapsed
    }
}' "${runtime_raw}" | sort
    } > "${runtime_summary}"
}

write_breakdown_summary() {
    local breakdown_raw="$1"
    local breakdown_summary="$2"
    {
        printf 'discount_type,discount_param,dataset,program,metric,unit,avg,min,max\n'
        awk -F, '
NR == 1 { next }
{
    key = $1 "," $2 "," $3 "," $4 "," $6 "," $7
    value = $8
    sum[key] += value
    count[key] += 1
    if (!(key in min) || value < min[key]) min[key] = value
    if (!(key in max) || value > max[key]) max[key] = value
}
END {
    for (key in count) {
        printf "%s,%.6f,%.6f,%.6f\n", key, sum[key] / count[key], min[key], max[key]
    }
}' "${breakdown_raw}" | sort
    } > "${breakdown_summary}"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --discount-type)
            discount_type="$2"
            shift 2
            ;;
        --discount-param)
            discount_param="$2"
            shift 2
            ;;
        --k-global)
            k_global="$2"
            shift 2
            ;;
        --k-local)
            k_local="$2"
            shift 2
            ;;
        --threshold)
            threshold="$2"
            shift 2
            ;;
        --approx-sample-rate)
            approx_sample_rate="$2"
            shift 2
            ;;
        --approx-seed)
            approx_seed="$2"
            shift 2
            ;;
        --approx-filter-radius)
            approx_filter_radius="$2"
            shift 2
            ;;
        --repeats)
            repeats="$2"
            shift 2
            ;;
        --dataset-list)
            dataset_list="$(resolve_path "$2")"
            shift 2
            ;;
        --output-dir)
            output_dir="$(resolve_path "$2")"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

require_command g++
require_command make
require_command awk

if [[ ! -f "${dataset_list}" ]]; then
    echo "Error: dataset list file not found: ${dataset_list}" >&2
    exit 1
fi

if [[ ! "${discount_type}" =~ ^(poly|exp)$ ]]; then
    echo "Error: discount type must be 'poly' or 'exp'" >&2
    exit 1
fi

if ! [[ "${repeats}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: repeats must be a positive integer" >&2
    exit 1
fi

if ! validate_rate "${approx_sample_rate}"; then
    echo "Error: approx-sample-rate must be in (0, 1]" >&2
    exit 1
fi

if ! [[ "${approx_seed}" =~ ^[0-9]+$ ]]; then
    echo "Error: approx-seed must be a non-negative integer" >&2
    exit 1
fi

if [[ -n "${approx_filter_radius}" ]] && ! [[ "${approx_filter_radius}" =~ ^[0-9]+$ ]]; then
    echo "Error: approx-filter-radius must be a non-negative integer" >&2
    exit 1
fi

if [[ -z "${output_dir}" ]]; then
    run_id="$(date +%Y%m%d_%H%M%S)"
    output_dir="${SCRIPT_DIR}/results_breakdown/${run_id}_approx"
fi

mapfile -t datasets < <(grep -v '^[[:space:]]*#' "${dataset_list}" | sed '/^[[:space:]]*$/d')
if [[ ${#datasets[@]} -eq 0 ]]; then
    echo "Error: dataset list is empty: ${dataset_list}" >&2
    exit 1
fi

for dataset in "${datasets[@]}"; do
    if [[ ! -f "${REPO_ROOT}/data/${dataset}.txt" ]]; then
        echo "Error: dataset file missing: ${REPO_ROOT}/data/${dataset}.txt" >&2
        exit 1
    fi
done

mkdir -p "${output_dir}/logs" "${output_dir}/outs"

make -C "${SCRIPT_DIR}" \
    "${BUILD_DIR}/main_naive_approx" \
    "${BUILD_DIR}/main_ours_approx"

time_cmd=()
if [[ -x /usr/bin/time ]]; then
    time_cmd=(/usr/bin/time -f "elapsed_seconds=%e")
fi

cat > "${output_dir}/run_config.txt" <<EOF
start_time=$(date -Iseconds)
repo_root=${REPO_ROOT}
benchmark_dir=${SCRIPT_DIR}
dataset_list=${dataset_list}
discount_type=${discount_type}
discount_param=${discount_param}
k_global=${k_global}
k_local=${k_local}
threshold=${threshold}
approx_sample_rate=${approx_sample_rate}
approx_seed=${approx_seed}
approx_filter_radius=${approx_filter_radius:-k-local}
repeats=${repeats}
runtime_breakdown=true
programs=main_naive_approx,main_ours_approx
EOF

programs=(main_naive_approx main_ours_approx)
runtime_raw="${output_dir}/runtime_raw.csv"
breakdown_raw="${output_dir}/breakdown_raw.csv"
printf 'discount_type,discount_param,dataset,program,rep,running_time_ms,elapsed_seconds,log_path,output_path\n' > "${runtime_raw}"
printf 'discount_type,discount_param,dataset,program,rep,metric,unit,value\n' > "${breakdown_raw}"

for dataset in "${datasets[@]}"; do
    input_graph="${REPO_ROOT}/data/${dataset}.txt"
    mkdir -p "${output_dir}/logs/${dataset}" "${output_dir}/outs/${dataset}"
    for rep in $(seq 1 "${repeats}"); do
        for program in "${programs[@]}"; do
            binary="${BUILD_DIR}/${program}"
            log_file="${output_dir}/logs/${dataset}/${program}.rep${rep}.log"
            out_file="${output_dir}/outs/${dataset}/${program}.rep${rep}.txt"
            cmd=(
                "${binary}"
                -i "${input_graph}"
                -o "${out_file}"
                -d "${discount_type}"
                -p "${discount_param}"
                -kg "${k_global}"
                -kl "${k_local}"
                -t "${threshold}"
                --approx-sample-rate "${approx_sample_rate}"
                --approx-seed "${approx_seed}"
                --runtime-breakdown
            )
            if [[ "${program}" == "main_ours_approx" && -n "${approx_filter_radius}" ]]; then
                cmd+=(--approx-filter-radius "${approx_filter_radius}")
            fi

            {
                echo "start_time=$(date -Iseconds)"
                echo "discount_type=${discount_type}"
                echo "discount_param=${discount_param}"
                echo "dataset=${dataset}"
                echo "program=${program}"
                echo "rep=${rep}"
                echo "input=${input_graph}"
                echo "output=${out_file}"
                echo "runtime_breakdown=true"
                printf 'command='
                printf '%q ' "${cmd[@]}"
                printf '\n'
            } > "${log_file}"

            if [[ ${#time_cmd[@]} -gt 0 ]]; then
                "${time_cmd[@]}" "${cmd[@]}" >> "${log_file}" 2>&1
            else
                "${cmd[@]}" >> "${log_file}" 2>&1
            fi

            running_time_ms="$(
                awk '/^Running time: / { value=$(NF-1) } END { if (value != "") print value }' "${log_file}"
            )"
            elapsed_seconds="$(
                awk -F= '/^elapsed_seconds=/ { value=$2 } END { if (value != "") print value }' "${log_file}"
            )"
            if [[ -z "${running_time_ms}" ]]; then
                echo "Error: missing Running time line in ${log_file}" >&2
                exit 1
            fi

            printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
                "${discount_type}" \
                "${discount_param}" \
                "${dataset}" \
                "${program}" \
                "${rep}" \
                "${running_time_ms}" \
                "${elapsed_seconds}" \
                "${log_file#${output_dir}/}" \
                "${out_file#${output_dir}/}" >> "${runtime_raw}"

            awk -v dtype="${discount_type}" \
                -v dparam="${discount_param}" \
                -v dataset="${dataset}" \
                -v program="${program}" \
                -v rep="${rep}" \
                '($1 == "BREAKDOWN_MS" || $1 == "BREAKDOWN_COUNT") {
                    unit = ($1 == "BREAKDOWN_MS") ? "ms" : "count"
                    printf "%s,%s,%s,%s,%s,%s,%s,%s\n",
                        dtype, dparam, dataset, program, rep, $2, unit, $3
                }' "${log_file}" >> "${breakdown_raw}"
        done
    done
done

write_runtime_summary "${runtime_raw}" "${output_dir}/runtime_summary.csv"
write_breakdown_summary "${breakdown_raw}" "${output_dir}/breakdown_summary.csv"

echo "Approximate breakdown benchmark completed"
echo "Results directory: ${output_dir}"
