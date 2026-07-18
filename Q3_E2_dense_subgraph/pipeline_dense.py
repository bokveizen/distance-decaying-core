#!/usr/bin/env python3
"""Pipeline-level dense-subgraph evaluation.

This script tests whether node metrics are useful as pruning or thresholding
signals for an actual dense-subgraph extraction pipeline.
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

from metric_catalog import COHESIVE_METRICS, FCORE_METRICS, KHCORE_METRICS


METRIC_FAMILIES = {
    "degree": ["degree"],
    "khcore": KHCORE_METRICS,
    "fcore": FCORE_METRICS,
    "cohesive": COHESIVE_METRICS,
}

DEFAULT_PIPELINE_METRICS = KHCORE_METRICS + FCORE_METRICS + ["trussness"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate coreness metrics inside dense-subgraph extraction pipelines."
    )
    parser.add_argument("--graph-root", type=Path, default=SCRIPT_DIR / "generated_graphs")
    parser.add_argument("--metric-root", type=Path, default=SCRIPT_DIR / "metric")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "pipeline_dense_results")
    parser.add_argument("--graph-types", nargs="+", default=["er", "small_world"])
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--graph-indices", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--candidate-factors", nargs="+", type=float, default=[3.0])
    parser.add_argument("--pipelines", nargs="+", choices=["prune", "threshold", "peel"], default=["prune"])
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--min-threshold-size", type=int, default=5)
    parser.add_argument("--random-repeats", type=int, default=10)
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
            u, v = int(parts[0]), int(parts[1])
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


def load_planted_nodes(path):
    planted = set()
    with path.open("r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                planted.add(int(line))
    return planted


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
        avg = 2.0 * current_edges / len(active) if active else 0.0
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
    metrics = ["degree"]
    metrics.extend(DEFAULT_PIPELINE_METRICS)
    return metrics


def evaluate_output(adjacency, output_nodes, planted_nodes):
    output_nodes = set(output_nodes)
    true_positive = len(output_nodes & planted_nodes)
    precision = true_positive / len(output_nodes) if output_nodes else 0.0
    recall = true_positive / len(planted_nodes) if planted_nodes else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "output_size": len(output_nodes),
        "avg_degree": average_degree(adjacency, output_nodes),
        "edge_density": edge_density(adjacency, output_nodes),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def prune_pipeline(nodes, adjacency, scores, candidate_size):
    candidates = rank_nodes(nodes, scores)[: min(candidate_size, len(nodes))]
    return charikar(adjacency, candidates), len(candidates)


def threshold_pipeline(nodes, adjacency, scores, min_size):
    best_subset = set()
    best_score = -1.0
    ranked = rank_nodes(nodes, scores)
    values = sorted({scores.get(node, 0.0) for node in ranked}, reverse=True)
    for value in values:
        subset = {node for node in ranked if scores.get(node, 0.0) >= value}
        if len(subset) < min_size:
            continue
        avg = average_degree(adjacency, subset)
        if avg > best_score:
            best_score = avg
            best_subset = subset
    return best_subset, len(best_subset)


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


def discover_configs(graph_root, graph_type, requested_configs):
    if requested_configs:
        return requested_configs
    type_dir = graph_root / graph_type
    if not type_dir.exists():
        return []
    return sorted(path.name for path in type_dir.iterdir() if path.is_dir())


def planted_size_from_config(config):
    parts = config.split("_")
    if len(parts) < 2:
        raise ValueError(f"Cannot infer planted size from config: {config}")
    return int(parts[1])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "graph_type",
        "config",
        "graph_index",
        "pipeline",
        "candidate_factor",
        "family",
        "metric",
        "candidate_count",
        "output_size",
        "avg_degree",
        "edge_density",
        "precision",
        "recall",
        "f1",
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
            row["graph_type"],
            row["config"],
            row["graph_index"],
            row["pipeline"],
            row["candidate_factor"],
            row["family"],
        )
        instance_grouped[key].append(row)

    selected_rows = []
    for key, values in instance_grouped.items():
        selected_rows.append(max(values, key=lambda row: (float(row["avg_degree"]), float(row["f1"]))))

    grouped = defaultdict(list)
    for row in selected_rows:
        key = (
            row["graph_type"],
            row["config"],
            row["pipeline"],
            row["candidate_factor"],
            row["family"],
        )
        grouped[key].append(row)

    summary_rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        metric_counts = Counter(row["metric"] for row in values)
        selected_metric = metric_counts.most_common(1)[0][0]
        summary_rows.append(
            {
                "graph_type": key[0],
                "config": key[1],
                "pipeline": key[2],
                "candidate_factor": key[3],
                "family": key[4],
                "selected_metric": selected_metric,
                "num_instances": len(values),
                "mean_avg_degree": sum(float(row["avg_degree"]) for row in values) / len(values),
                "mean_edge_density": sum(float(row["edge_density"]) for row in values) / len(values),
                "mean_precision": sum(float(row["precision"]) for row in values) / len(values),
                "mean_recall": sum(float(row["recall"]) for row in values) / len(values),
                "mean_f1": sum(float(row["f1"]) for row in values) / len(values),
                "mean_runtime_sec": sum(float(row["runtime_sec"]) for row in values) / len(values),
            }
        )
    return summary_rows


def write_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "graph_type",
        "config",
        "pipeline",
        "candidate_factor",
        "family",
        "selected_metric",
        "num_instances",
        "mean_avg_degree",
        "mean_edge_density",
        "mean_precision",
        "mean_recall",
        "mean_f1",
        "mean_runtime_sec",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    if args.smoke:
        args.graph_indices = args.graph_indices[:1]
        args.candidate_factors = args.candidate_factors[:1]
        args.random_repeats = min(args.random_repeats, 1)

    metrics = all_metrics(args)
    rows = []

    for graph_type in args.graph_types:
        configs = discover_configs(args.graph_root, graph_type, args.configs)
        for config in configs:
            planted_size = planted_size_from_config(config)
            for graph_index in args.graph_indices:
                graph_path = args.graph_root / graph_type / config / f"graph_{graph_index}.txt"
                planted_path = args.graph_root / graph_type / config / f"planted_nodes_{graph_index}.txt"
                if not graph_path.exists() or not planted_path.exists():
                    if args.skip_missing_metrics:
                        continue
                    raise FileNotFoundError(f"Missing graph or planted file for {graph_type}/{config}/{graph_index}")

                nodes, adjacency = load_graph(graph_path)
                planted_nodes = load_planted_nodes(planted_path)
                metric_dir = args.metric_root / graph_type / config / str(graph_index)

                full_start = time.perf_counter()
                full_output = charikar(adjacency)
                full_eval = evaluate_output(adjacency, full_output, planted_nodes)
                full_runtime = time.perf_counter() - full_start
                rows.append(
                    {
                        "graph_type": graph_type,
                        "config": config,
                        "graph_index": graph_index,
                        "pipeline": "full_charikar",
                        "candidate_factor": "all",
                        "family": "full_graph",
                        "metric": "full_graph",
                        "candidate_count": len(nodes),
                        "runtime_sec": full_runtime,
                        **full_eval,
                    }
                )

                if "prune" in args.pipelines:
                    for factor in args.candidate_factors:
                        candidate_size = min(len(nodes), int(math.ceil(factor * planted_size)))
                        for repeat in range(args.random_repeats):
                            start = time.perf_counter()
                            rng = random.Random(args.base_seed + graph_index * 1000 + repeat)
                            candidates = rng.sample(nodes, candidate_size)
                            output = charikar(adjacency, candidates)
                            evaluation = evaluate_output(adjacency, output, planted_nodes)
                            runtime = time.perf_counter() - start
                            rows.append(
                                {
                                    "graph_type": graph_type,
                                    "config": config,
                                    "graph_index": graph_index,
                                    "pipeline": "prune_charikar",
                                    "candidate_factor": factor,
                                    "family": "random",
                                    "metric": f"random_{repeat}",
                                    "candidate_count": candidate_size,
                                    "runtime_sec": runtime,
                                    **evaluation,
                                }
                            )

                if "peel" in args.pipelines:
                    for repeat in range(args.random_repeats):
                        start = time.perf_counter()
                        rng = random.Random(args.base_seed + graph_index * 1000 + repeat)
                        removal_order = rng.sample(nodes, len(nodes))
                        output = ordered_peeling(nodes, adjacency, removal_order)
                        evaluation = evaluate_output(adjacency, output, planted_nodes)
                        runtime = time.perf_counter() - start
                        rows.append(
                            {
                                "graph_type": graph_type,
                                "config": config,
                                "graph_index": graph_index,
                                "pipeline": "metric_peel",
                                "candidate_factor": "all",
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
                        evaluation = evaluate_output(adjacency, output, planted_nodes)
                        runtime = time.perf_counter() - start
                        rows.append(
                            {
                                "graph_type": graph_type,
                                "config": config,
                                "graph_index": graph_index,
                                "pipeline": "metric_peel",
                                "candidate_factor": "all",
                                "family": metric_family(metric_name),
                                "metric": metric_name,
                                "candidate_count": candidate_count,
                                "runtime_sec": runtime,
                                **evaluation,
                            }
                        )
                    for factor in args.candidate_factors:
                        candidate_size = int(math.ceil(factor * planted_size))
                        if "prune" in args.pipelines:
                            start = time.perf_counter()
                            output, candidate_count = prune_pipeline(nodes, adjacency, scores, candidate_size)
                            evaluation = evaluate_output(adjacency, output, planted_nodes)
                            runtime = time.perf_counter() - start
                            rows.append(
                                {
                                    "graph_type": graph_type,
                                    "config": config,
                                    "graph_index": graph_index,
                                    "pipeline": "prune_charikar",
                                    "candidate_factor": factor,
                                    "family": metric_family(metric_name),
                                    "metric": metric_name,
                                    "candidate_count": candidate_count,
                                    "runtime_sec": runtime,
                                    **evaluation,
                                }
                            )
                        if "threshold" in args.pipelines:
                            start = time.perf_counter()
                            output, candidate_count = threshold_pipeline(
                                nodes, adjacency, scores, args.min_threshold_size
                            )
                            evaluation = evaluate_output(adjacency, output, planted_nodes)
                            runtime = time.perf_counter() - start
                            rows.append(
                                {
                                    "graph_type": graph_type,
                                    "config": config,
                                    "graph_index": graph_index,
                                    "pipeline": "threshold",
                                    "candidate_factor": factor,
                                    "family": metric_family(metric_name),
                                    "metric": metric_name,
                                    "candidate_count": candidate_count,
                                    "runtime_sec": runtime,
                                    **evaluation,
                                }
                            )

                print(f"finished {graph_type}/{config}/graph_{graph_index}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "detail.csv", rows)
    write_summary(args.output_dir / "summary_by_family.csv", summarize(rows))
    print(f"Wrote {args.output_dir / 'detail.csv'}")
    print(f"Wrote {args.output_dir / 'summary_by_family.csv'}")


if __name__ == "__main__":
    main()
