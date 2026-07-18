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
approx_sample_rate=""
approx_seed="1"
approx_filter_radius=""
repeats="1"
dataset_list="${DEFAULT_DATASET_LIST}"
output_dir=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Benchmark exact and approximate variants across a dataset list with runtime breakdown enabled:
  - main_naive
  - main_ours
  - main_naive_approx
  - main_ours_approx

Each run appends the program's full stdout/stderr to a per-dataset log file, so both:
  - the top-level "Running time:" line
  - the detailed runtime breakdown section
are preserved together in the saved logs.

Options:
  --discount-type <poly|exp>   Discount type passed to all binaries (default: ${discount_type})
  --discount-param <value>     Discount parameter passed to all binaries (default: ${discount_param})
  --k-global <value>           Global filter hop threshold (default: ${k_global})
  --k-local <value>            Local filter hop threshold (default: ${k_local})
  --threshold <value>          From-scratch threshold ratio (default: ${threshold})
  --approx-sample-rate <value> Required sampled target ratio for approximate binaries in (0, 1]
  --approx-seed <value>        Deterministic seed for the approximate binary (default: ${approx_seed})
  --approx-filter-radius <val> Sample-source refresh radius for approximate filters (default: k-local)
  --repeats <value>            Number of repeated runs per dataset and program (default: ${repeats})
  --dataset-list <file>        Dataset list file, one dataset name per line (default: ${dataset_list})
  --output-dir <dir>           Output directory (default: ours_approx/results_breakdown/<timestamp>)
  -h, --help                   Show this help message

Examples:
  $(basename "$0") --approx-sample-rate 0.01
  $(basename "$0") --approx-sample-rate 0.01 --repeats 3
  $(basename "$0") --discount-type exp --discount-param 2 --approx-sample-rate 0.01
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
require_command python3

python3 - <<'PY'
try:
    import scipy
except ImportError:
    raise SystemExit("Error: scipy is required for approximation error metrics")
PY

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

if [[ -z "${approx_sample_rate}" ]]; then
    echo "Error: --approx-sample-rate is required" >&2
    exit 1
fi

python3 - "${approx_sample_rate}" <<'PY'
import sys
value = float(sys.argv[1])
if not (0.0 < value <= 1.0):
    raise SystemExit("Error: approx-sample-rate must be in (0, 1]")
PY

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
    output_dir="${SCRIPT_DIR}/results_breakdown/${run_id}"
fi

mkdir -p "${output_dir}/logs" "${output_dir}/outs"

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

make -C "${SCRIPT_DIR}" all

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
EOF

programs=(
    main_naive
    main_ours
    main_naive_approx
    main_ours_approx
)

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
                --runtime-breakdown
            )
            if [[ "${program}" == "main_naive_approx" || "${program}" == "main_ours_approx" ]]; then
                cmd+=(--approx-seed "${approx_seed}")
                cmd+=(--approx-sample-rate "${approx_sample_rate}")
            fi
            if [[ "${program}" == "main_ours_approx" && -n "${approx_filter_radius}" ]]; then
                cmd+=(--approx-filter-radius "${approx_filter_radius}")
            fi
            {
                echo "start_time=$(date -Iseconds)"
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
        done
    done
done

python3 "${SCRIPT_DIR}/summarize.py" \
    --results-dir "${output_dir}" \
    --dataset-list "${dataset_list}" \
    --repeats "${repeats}"

echo "Breakdown benchmark completed"
echo "Results directory: ${output_dir}"
