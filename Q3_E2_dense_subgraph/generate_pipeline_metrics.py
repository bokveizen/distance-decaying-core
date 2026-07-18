#!/usr/bin/env python3
"""Generate metric files for dense-subgraph pipeline graphs."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))

from metric_catalog import REAL_DATASET_METRICS

DEFAULT_PIPELINE_METRICS = [metric for metric in REAL_DATASET_METRICS if metric != "cliqueness"]


def parse_args():
    parser = argparse.ArgumentParser(description="Generate metrics consumed by pipeline_dense.py.")
    parser.add_argument("--graph-root", type=Path, default=SCRIPT_DIR / "generated_graphs")
    parser.add_argument("--metric-root", type=Path, default=SCRIPT_DIR / "metric")
    parser.add_argument("--graph-types", nargs="+", default=["er", "small_world", "er_stress"])
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--graph-indices", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--metrics", nargs="+", choices=REAL_DATASET_METRICS, default=DEFAULT_PIPELINE_METRICS)
    parser.add_argument("--jobs", type=int, default=1, help="Number of graph-level metric jobs to run in parallel.")
    parser.add_argument("--khcore-threads", type=int, default=None, help="Thread count passed to KHCore.")
    parser.add_argument("--omp-threads", type=int, default=None, help="OMP_NUM_THREADS value for each metric job.")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def discover_configs(graph_root, graph_type, requested_configs):
    if requested_configs:
        return requested_configs
    type_dir = graph_root / graph_type
    if not type_dir.exists():
        return []
    return sorted(path.name for path in type_dir.iterdir() if path.is_dir())


def run_command(command, cwd, env):
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main():
    args = parse_args()
    get_metric = ROOT / "scripts" / "get_metric.py"
    commands = []
    env = os.environ.copy()
    if args.omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(args.omp_threads)

    for graph_type in args.graph_types:
        for config in discover_configs(args.graph_root, graph_type, args.configs):
            for graph_index in args.graph_indices:
                graph_path = args.graph_root / graph_type / config / f"graph_{graph_index}.txt"
                if not graph_path.exists():
                    continue
                dataset_name = f"{graph_type}/{config}/{graph_index}"
                command = [
                    "python3",
                    str(get_metric),
                    "--input",
                    str(graph_path.resolve()),
                    "--dataset",
                    dataset_name,
                    "--output-root",
                    str(args.metric_root.resolve()),
                    "--metrics",
                    *args.metrics,
                ]
                if args.khcore_threads is not None:
                    command.extend(["--khcore-threads", str(args.khcore_threads)])
                if args.force:
                    command.append("--force")
                commands.append(command)

    if args.jobs <= 1:
        for command in commands:
            run_command(command, ROOT, env)
        return

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = [executor.submit(run_command, command, ROOT, env) for command in commands]
        for future in as_completed(futures):
            future.result()


if __name__ == "__main__":
    main()
