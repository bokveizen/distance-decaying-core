#!/usr/bin/env python3
"""Real-graph dense-subgraph discovery pipelines.

This script evaluates whether node metrics help actual dense-subgraph discovery
on real graphs. Unlike pipeline_dense.py, it does not use planted labels.
"""

import argparse
import csv
import heapq
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))

from metric_catalog import (  # noqa: E402
    COHESIVE_METRICS,
    DATASETS,
    FCORE_METRICS,
    KHCORE_METRICS,
    REAL_DATASET_METRICS,
)


METRIC_FAMILIES = {
    "degree": ["degree"],
    "khcore": KHCORE_METRICS,
    "fcore": FCORE_METRICS,
    "cohesive": COHESIVE_METRICS,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate metric-guided dense-subgraph discovery on real graphs."
    )
    parser.add_argument("--graph-root", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-root", type=Path, default=ROOT / "metric")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "real_pipeline_dense_results",
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--candidate-fractions", nargs="+", type=float, default=[0.01, 0.03, 0.05, 0.10])
    parser.add_argument("--pipelines", nargs="+", choices=["prune", "peel"], default=["prune", "peel"])
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--skip-missing-metrics", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_graph(path):
    nodes = set()
    edges = set()
    with path.open("r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            nodes.add(u)
            nodes.add(v)
            if u != v:
                edge = (u, v) if u < v else (v, u)
                edges.add(edge)

    adjacency = {node: set() for node in nodes}
    for u, v in edges:
        adjacency[u].add(v)
        adjacency[v].add(u)
    return sorted(nodes), adjacency


def graph_edges_in_subset(adjacency, subset):
    subset = set(subset)
    count = 0
    for node in subset:
        count += sum(1 for neighbor in adjacency[node] if neighbor in subset)
    return count // 2


def average_degree(adjacency, subset):
    if not subset:
        return 0.0
    return 2.0 * graph_edges_in_subset(adjacency, subset) / len(subset)


def edge_density(adjacency, subset):
    size = len(subset)
    if size < 2:
        return 0.0
    return graph_edges_in_subset(adjacency, subset) / (size * (size - 1) / 2.0)


def charikar(adjacency, candidate_nodes=None):
    active = set(candidate_nodes) if candidate_nodes is not None else set(adjacency)
    if not active:
        return set()

    degrees = {node: len(adjacency[node] & active) for node in active}
    heap = [(degree, node) for node, degree in degrees.items()]
    heapq.heapify(heap)

    current_edges = sum(degrees.values()) // 2
    best_subset = set(active)
    best_avg_degree = 2.0 * current_edges / len(active)

    while active:
        avg = 2.0 * current_edges / len(active)
        if avg > best_avg_degree:
            best_avg_degree = avg
            best_subset = set(active)

        while heap:
            degree, node = heapq.heappop(heap)
            if node in active and degrees[node] == degree:
                break
        else:
            break

        active.remove(node)
        current_edges -= degrees[node]
        for neighbor in list(adjacency[node] & active):
            degrees[neighbor] -= 1
            heapq.heappush(heap, (degrees[neighbor], neighbor))

    return best_subset


def compute_degree_scores(adjacency):
    return {node: float(len(neighbors)) for node, neighbors in adjacency.items()}


def load_metric_file(path):
    scores = {}
    with path.open("r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                scores[int(parts[0])] = float(parts[1])
            except ValueError:
                continue
    return scores


def load_scores(metric_name, metric_dir, nodes, adjacency, skip_missing):
    if metric_name == "degree":
        return compute_degree_scores(adjacency)
    metric_path = metric_dir / f"{metric_name}.txt"
    if not metric_path.exists():
        if skip_missing:
            return None
        raise FileNotFoundError(f"Missing metric file: {metric_path}")
    loaded = load_metric_file(metric_path)
    return {node: loaded.get(node, 0.0) for node in nodes}


def rank_nodes(nodes, scores):
    return sorted(nodes, key=lambda node: (-scores.get(node, 0.0), node))


def metric_family(metric_name):
    for family, metrics in METRIC_FAMILIES.items():
        if metric_name in metrics:
            return family
    if metric_name.startswith("random"):
        return "random"
    if metric_name == "full_graph":
        return "full_graph"
    return "other"


def all_metrics(args):
    if args.metrics:
        return args.metrics
    return ["degree", *REAL_DATASET_METRICS]


def evaluate_output(adjacency, output_nodes):
    output_nodes = set(output_nodes)
    return {
        "output_size": len(output_nodes),
        "avg_degree": average_degree(adjacency, output_nodes),
        "edge_density": edge_density(adjacency, output_nodes),
    }


def prune_pipeline(nodes, adjacency, scores, candidate_count):
    candidates = rank_nodes(nodes, scores)[: min(candidate_count, len(nodes))]
    return charikar(adjacency, candidates), len(candidates)


def ordered_peeling(nodes, adjacency, removal_order):
    active = set(nodes)
    if not active:
        return set()

    current_edges = graph_edges_in_subset(adjacency, active)
    best_subset = set(active)
    best_avg_degree = 2.0 * current_edges / len(active)

    for node in removal_order:
        if node not in active:
            continue
        current_edges -= sum(1 for neighbor in adjacency[node] if neighbor in active)
        active.remove(node)
        if not active:
            break
        avg = 2.0 * current_edges / len(active)
        if avg > best_avg_degree:
            best_avg_degree = avg
            best_subset = set(active)

    return best_subset


def metric_ordered_peeling(nodes, adjacency, scores):
    removal_order = sorted(nodes, key=lambda node: (scores.get(node, 0.0), node))
    return ordered_peeling(nodes, adjacency, removal_order), len(nodes)


def candidate_count_from_fraction(num_nodes, fraction):
    if fraction <= 0:
        raise ValueError(f"Candidate fraction must be positive: {fraction}")
    return min(num_nodes, max(1, int(math.ceil(fraction * num_nodes))))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "pipeline",
        "candidate_fraction",
        "family",
        "metric",
        "candidate_count",
        "output_size",
        "avg_degree",
        "edge_density",
        "runtime_sec",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    instance_grouped = defaultdict(list)
    for row in rows:
        key = (
            row["dataset"],
            row["pipeline"],
            row["candidate_fraction"],
            row["family"],
        )
        instance_grouped[key].append(row)

    selected_rows = []
    for values in instance_grouped.values():
        selected_rows.append(max(values, key=lambda row: float(row["avg_degree"])))

    grouped = defaultdict(list)
    for row in selected_rows:
        key = (
            row["pipeline"],
            row["candidate_fraction"],
            row["family"],
        )
        grouped[key].append(row)

    summary_rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        metric_counts = Counter(row["metric"] for row in values)
        selected_metric = metric_counts.most_common(1)[0][0]
        summary_rows.append(
            {
                "pipeline": key[0],
                "candidate_fraction": key[1],
                "family": key[2],
                "selected_metric": selected_metric,
                "num_datasets": len(values),
                "mean_candidate_count": sum(int(row["candidate_count"]) for row in values) / len(values),
                "mean_output_size": sum(int(row["output_size"]) for row in values) / len(values),
                "mean_avg_degree": sum(float(row["avg_degree"]) for row in values) / len(values),
                "mean_edge_density": sum(float(row["edge_density"]) for row in values) / len(values),
                "mean_runtime_sec": sum(float(row["runtime_sec"]) for row in values) / len(values),
            }
        )
    return summary_rows


def write_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "pipeline",
        "candidate_fraction",
        "family",
        "selected_metric",
        "num_datasets",
        "mean_candidate_count",
        "mean_output_size",
        "mean_avg_degree",
        "mean_edge_density",
        "mean_runtime_sec",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.smoke:
        args.datasets = args.datasets[:1]
        args.candidate_fractions = args.candidate_fractions[:1]
        args.random_repeats = min(args.random_repeats, 1)

    metrics = all_metrics(args)
    rows = []

    for dataset in args.datasets:
        graph_path = args.graph_root / f"{dataset}.txt"
        if not graph_path.exists():
            raise FileNotFoundError(f"Missing graph file: {graph_path}")

        nodes, adjacency = load_graph(graph_path)
        metric_dir = args.metric_root / dataset

        full_start = time.perf_counter()
        full_output = charikar(adjacency)
        full_eval = evaluate_output(adjacency, full_output)
        full_runtime = time.perf_counter() - full_start
        rows.append(
            {
                "dataset": dataset,
                "pipeline": "full_charikar",
                "candidate_fraction": "all",
                "family": "full_graph",
                "metric": "full_graph",
                "candidate_count": len(nodes),
                "runtime_sec": full_runtime,
                **full_eval,
            }
        )

        if "prune" in args.pipelines:
            for fraction in args.candidate_fractions:
                candidate_count = candidate_count_from_fraction(len(nodes), fraction)
                for repeat in range(args.random_repeats):
                    start = time.perf_counter()
                    rng = random.Random(args.base_seed + repeat)
                    candidates = rng.sample(nodes, candidate_count)
                    output = charikar(adjacency, candidates)
                    evaluation = evaluate_output(adjacency, output)
                    runtime = time.perf_counter() - start
                    rows.append(
                        {
                            "dataset": dataset,
                            "pipeline": "prune_charikar",
                            "candidate_fraction": fraction,
                            "family": "random",
                            "metric": f"random_{repeat}",
                            "candidate_count": candidate_count,
                            "runtime_sec": runtime,
                            **evaluation,
                        }
                    )

        if "peel" in args.pipelines:
            for repeat in range(args.random_repeats):
                start = time.perf_counter()
                rng = random.Random(args.base_seed + repeat)
                removal_order = rng.sample(nodes, len(nodes))
                output = ordered_peeling(nodes, adjacency, removal_order)
                evaluation = evaluate_output(adjacency, output)
                runtime = time.perf_counter() - start
                rows.append(
                    {
                        "dataset": dataset,
                        "pipeline": "metric_peel",
                        "candidate_fraction": "all",
                        "family": "random",
                        "metric": f"random_{repeat}",
                        "candidate_count": len(nodes),
                        "runtime_sec": runtime,
                        **evaluation,
                    }
                )

        for metric_name in metrics:
            scores = load_scores(metric_name, metric_dir, nodes, adjacency, args.skip_missing_metrics)
            if scores is None:
                continue
            if "peel" in args.pipelines:
                start = time.perf_counter()
                output, candidate_count = metric_ordered_peeling(nodes, adjacency, scores)
                evaluation = evaluate_output(adjacency, output)
                runtime = time.perf_counter() - start
                rows.append(
                    {
                        "dataset": dataset,
                        "pipeline": "metric_peel",
                        "candidate_fraction": "all",
                        "family": metric_family(metric_name),
                        "metric": metric_name,
                        "candidate_count": candidate_count,
                        "runtime_sec": runtime,
                        **evaluation,
                    }
                )

            if "prune" in args.pipelines:
                for fraction in args.candidate_fractions:
                    candidate_count = candidate_count_from_fraction(len(nodes), fraction)
                    start = time.perf_counter()
                    output, actual_candidate_count = prune_pipeline(nodes, adjacency, scores, candidate_count)
                    evaluation = evaluate_output(adjacency, output)
                    runtime = time.perf_counter() - start
                    rows.append(
                        {
                            "dataset": dataset,
                            "pipeline": "prune_charikar",
                            "candidate_fraction": fraction,
                            "family": metric_family(metric_name),
                            "metric": metric_name,
                            "candidate_count": actual_candidate_count,
                            "runtime_sec": runtime,
                            **evaluation,
                        }
                    )

        print(f"finished {dataset}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "detail.csv", rows)
    write_summary(args.output_dir / "summary_by_family.csv", summarize(rows))
    print(f"Wrote {args.output_dir / 'detail.csv'}")
    print(f"Wrote {args.output_dir / 'summary_by_family.csv'}")


if __name__ == "__main__":
    main()
