#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/run_breakdown_benchmark.sh"

install_deps=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [bootstrap options] [-- benchmark options]

Convenience wrapper for a fresh machine:
  1. optionally installs standard benchmark dependencies on Ubuntu/Debian
  2. runs ours_approx/run_breakdown_benchmark.sh with your benchmark options

Bootstrap options:
  --install-deps     Run sudo apt-get update/install for the required packages
  -h, --help         Show this help message

Any remaining arguments are forwarded to run_breakdown_benchmark.sh.

Examples:
  $(basename "$0") --install-deps -- --approx-sample-rate 0.01
  $(basename "$0") --install-deps -- --discount-type exp --discount-param 2 --approx-sample-rate 0.01 --repeats 3
  $(basename "$0") -- --approx-sample-rate 0.01 --approx-seed 7 --repeats 5
EOF
}

install_dependencies() {
    if ! command -v apt-get >/dev/null 2>&1; then
        echo "Error: --install-deps currently supports Ubuntu/Debian systems with apt-get." >&2
        echo "Install these manually, then rerun: git build-essential g++ make python3 python3-scipy tmux" >&2
        exit 1
    fi

    if ! command -v sudo >/dev/null 2>&1; then
        echo "Error: sudo is required for --install-deps." >&2
        exit 1
    fi

    sudo apt-get update
    sudo apt-get install -y git build-essential g++ make python3 python3-scipy tmux
}

forwarded_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --install-deps)
            install_deps=1
            shift
            ;;
        --)
            shift
            forwarded_args+=("$@")
            break
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            forwarded_args+=("$1")
            shift
            ;;
    esac
done

if [[ ! -x "${RUNNER}" ]]; then
    echo "Error: benchmark runner not found or not executable: ${RUNNER}" >&2
    exit 1
fi

if [[ ${install_deps} -eq 1 ]]; then
    install_dependencies
fi

exec "${RUNNER}" "${forwarded_args[@]}"
