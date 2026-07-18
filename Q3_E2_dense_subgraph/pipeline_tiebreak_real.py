#!/usr/bin/env python3
"""Degree-primary tie-breaking protocols for real dense-subgraph discovery.

These experiments keep Charikar's current-degree peeling rule as the primary
signal and use node metrics only to resolve ties among nodes with the same
current degree. Unlike pipeline_dense.py, this script uses real graphs and does
not use planted labels.
"""

import argparse
import csv
import heapq
import hashlib
import importlib.util
import math
import random
import subprocess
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
    "baseline": ["default"],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate degree-primary metric tie-breaking for real DSD."
    )
    parser.add_argument("--graph-root", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-root", type=Path, default=ROOT / "metric")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "real_tiebreak_results",
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument(
        "--protocols",
        nargs="+",
        choices=["tie_stats", "observed", "fixed", "heldout"],
        default=["tie_stats", "observed", "fixed", "heldout"],
    )
    parser.add_argument(
        "--candidate-fractions",
        nargs="+",
        type=float,
        default=[0.01, 0.03, 0.05, 0.10, 0.15, 0.20],
    )
    parser.add_argument("--heldout-test-fraction", type=float, default=0.20)
    parser.add_argument("--heldout-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--random-repeats", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--khcore-threads", type=int, default=16)
    parser.add_argument("--force-heldout-metrics", action="store_true")
    parser.add_argument("--skip-missing-metrics", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def all_metrics(args):
    if args.metrics:
        return args.metrics
    return ["degree", *REAL_DATASET_METRICS]


def metric_family(metric_name):
    for family, metrics in METRIC_FAMILIES.items():
        if metric_name in metrics:
            return family
    if metric_name.startswith("random"):
        return "random"
    return "other"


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
    return sorted(nodes), sorted(edges)


def build_adjacency(nodes, edges):
    adjacency = {node: set() for node in nodes}
    for u, v in edges:
        if u == v:
            continue
        adjacency.setdefault(u, set()).add(v)
        adjacency.setdefault(v, set()).add(u)
    return adjacency


def write_edge_list(path, edges):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for u, v in edges:
            handle.write(f"{u} {v}\n")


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


def density_from_edges(edge_count, size):
    if size < 2:
        return 0.0
    return edge_count / (size * (size - 1) / 2.0)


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


def candidate_count_from_fraction(num_nodes, fraction):
    if fraction <= 0:
        raise ValueError(f"Candidate fraction must be positive: {fraction}")
    return min(num_nodes, max(1, int(math.ceil(fraction * num_nodes))))


def split_edges(edges, test_fraction, seed):
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"heldout-test-fraction must be in (0, 1): {test_fraction}")
    shuffled = list(edges)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    test_count = min(len(shuffled) - 1, max(1, int(round(test_fraction * len(shuffled)))))
    test_edges = sorted(shuffled[:test_count])
    train_edges = sorted(shuffled[test_count:])
    return train_edges, test_edges


def make_tie_scores(nodes, adjacency, metric_name, scores, seed):
    if metric_name == "default":
        return {node: float(node) for node in nodes}
    if metric_name.startswith("random"):
        rng = random.Random(seed)
        return {node: rng.random() for node in nodes}
    if scores is None:
        return {node: 0.0 for node in nodes}
    return {node: scores.get(node, 0.0) for node in nodes}


def stable_seed(*parts):
    digest = hashlib.md5("::".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


def degree_tiebreak_peeling(nodes, adjacency, tie_scores, collect_ties=False):
    active = set(nodes)
    if not active:
        return {
            "removal_order": [],
            "best_avg_degree": 0.0,
            "best_size": 0,
            "best_edges": 0,
            "tie_stats": empty_tie_stats(),
        }

    degrees = {node: len(adjacency[node] & active) for node in active}
    heap = [(degrees[node], tie_scores.get(node, 0.0), node) for node in active]
    heapq.heapify(heap)
    degree_counts = Counter(degrees.values()) if collect_ties else None

    current_edges = sum(degrees.values()) // 2
    best_size = len(active)
    best_edges = current_edges
    best_avg_degree = 2.0 * current_edges / len(active)
    removal_order = []

    tie_steps = 0
    tie_ge10_steps = 0
    tie_ge100_steps = 0
    tie_sum = 0
    max_tie = 0

    while active:
        avg_degree = 2.0 * current_edges / len(active)
        if avg_degree > best_avg_degree:
            best_avg_degree = avg_degree
            best_size = len(active)
            best_edges = current_edges

        while heap:
            degree, _, node = heapq.heappop(heap)
            if node in active and degrees[node] == degree:
                break
        else:
            break

        if collect_ties:
            tie_size = degree_counts[degree]
            tie_sum += tie_size
            max_tie = max(max_tie, tie_size)
            if tie_size > 1:
                tie_steps += 1
            if tie_size >= 10:
                tie_ge10_steps += 1
            if tie_size >= 100:
                tie_ge100_steps += 1

        removal_order.append(node)
        if collect_ties:
            degree_counts[degrees[node]] -= 1
            if degree_counts[degrees[node]] == 0:
                del degree_counts[degrees[node]]
        active.remove(node)
        current_edges -= degrees[node]

        for neighbor in list(adjacency[node] & active):
            old_degree = degrees[neighbor]
            if collect_ties:
                degree_counts[old_degree] -= 1
                if degree_counts[old_degree] == 0:
                    del degree_counts[old_degree]
            degrees[neighbor] = old_degree - 1
            if collect_ties:
                degree_counts[old_degree - 1] += 1
            heapq.heappush(heap, (degrees[neighbor], tie_scores.get(neighbor, 0.0), neighbor))

    return {
        "removal_order": removal_order,
        "best_avg_degree": best_avg_degree,
        "best_size": best_size,
        "best_edges": best_edges,
        "tie_stats": format_tie_stats(
            len(removal_order),
            tie_steps,
            tie_ge10_steps,
            tie_ge100_steps,
            tie_sum,
            max_tie,
        )
        if collect_ties
        else empty_tie_stats(),
    }


def empty_tie_stats():
    return {
        "num_steps": 0,
        "tie_gt1_frac": 0.0,
        "tie_ge10_frac": 0.0,
        "tie_ge100_frac": 0.0,
        "mean_min_degree_tie": 0.0,
        "max_min_degree_tie": 0,
    }


def format_tie_stats(num_steps, tie_steps, tie_ge10_steps, tie_ge100_steps, tie_sum, max_tie):
    if num_steps == 0:
        return empty_tie_stats()
    return {
        "num_steps": num_steps,
        "tie_gt1_frac": tie_steps / num_steps,
        "tie_ge10_frac": tie_ge10_steps / num_steps,
        "tie_ge100_frac": tie_ge100_steps / num_steps,
        "mean_min_degree_tie": tie_sum / num_steps,
        "max_min_degree_tie": max_tie,
    }


def survivors_at_size(removal_order, size):
    if size <= 0:
        return set()
    return set(removal_order[-size:])


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def has_networkit():
    return importlib.util.find_spec("networkit") is not None


def generatable_heldout_metrics(metrics, skipped_rows):
    available = []
    networkit_available = has_networkit()
    for metric in metrics:
        if metric == "degree":
            continue
        if metric == "cliqueness" and not networkit_available:
            skipped_rows.append(
                {
                    "protocol": "heldout",
                    "metric": metric,
                    "reason": "networkit is not installed; cannot recompute cliqueness on train splits",
                }
            )
            continue
        available.append(metric)
    return available


def ensure_heldout_metrics(args, dataset_key, train_path, metrics, skipped_rows):
    metrics_to_generate = generatable_heldout_metrics(metrics, skipped_rows)
    if not metrics_to_generate:
        return

    metric_root = args.output_dir / "heldout_metrics"
    metric_dir = metric_root / dataset_key
    pending = [
        metric
        for metric in metrics_to_generate
        if args.force_heldout_metrics or not (metric_dir / f"{metric}.txt").exists()
    ]
    if not pending:
        return

    command = [
        "python3",
        str(ROOT / "scripts" / "get_metric.py"),
        "--input",
        str(train_path),
        "--dataset",
        dataset_key,
        "--output-root",
        str(metric_root),
        "--bin-dir",
        str(args.output_dir / "heldout_bin"),
        "--khcore-threads",
        str(args.khcore_threads),
        "--metrics",
        *pending,
    ]
    if args.force_heldout_metrics:
        command.append("--force")
    subprocess.run(command, cwd=ROOT, check=True)


def evaluate_fixed_budget_rows(dataset, fraction, budget_size, adjacency, removal_order, row_base):
    output = survivors_at_size(removal_order, budget_size)
    return {
        **row_base,
        "dataset": dataset,
        "candidate_fraction": fraction,
        "output_size": len(output),
        "avg_degree": average_degree(adjacency, output),
        "edge_density": edge_density(adjacency, output),
    }


def normalize_rows(rows, score_key, group_keys, norm_key):
    baselines = {}
    for row in rows:
        if row["metric"] == "default":
            key = tuple(row[group_key] for group_key in group_keys)
            baselines[key] = float(row[score_key])
    for row in rows:
        key = tuple(row[group_key] for group_key in group_keys)
        baseline = baselines.get(key, 0.0)
        row[norm_key] = float(row[score_key]) / baseline if baseline > 0 else 0.0


def summarize_fixed_metrics(observed_rows, fixed_rows, heldout_rows):
    summary = []
    for protocol, rows, score_key, norm_key in [
        ("observed_charikar", observed_rows, "best_avg_degree", "norm_avg_degree"),
        ("fixed_budget", fixed_rows, "avg_degree", "norm_avg_degree"),
        ("heldout", heldout_rows, "test_avg_degree", "norm_test_avg_degree"),
    ]:
        grouped = defaultdict(list)
        for row in rows:
            if row["metric"].startswith("random"):
                continue
            key = (protocol, row.get("candidate_fraction", "all"), row["metric"], row["family"])
            grouped[key].append(row)
        for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
            summary.append(
                {
                    "protocol": key[0],
                    "candidate_fraction": key[1],
                    "metric": key[2],
                    "family": key[3],
                    "num_rows": len(values),
                    "mean_raw_score": sum(float(row[score_key]) for row in values) / len(values),
                    "mean_norm_score": sum(float(row[norm_key]) for row in values) / len(values),
                    "min_norm_score": min(float(row[norm_key]) for row in values),
                    "max_norm_score": max(float(row[norm_key]) for row in values),
                    "mean_runtime_sec": sum(float(row["runtime_sec"]) for row in values) / len(values),
                }
            )
    return summary


def summarize_family_oracle(observed_rows, fixed_rows, heldout_rows):
    summary = []
    configs = [
        (
            "observed_charikar",
            observed_rows,
            "best_avg_degree",
            "norm_avg_degree",
            ["dataset", "family"],
            ["candidate_fraction", "family"],
        ),
        (
            "fixed_budget",
            fixed_rows,
            "avg_degree",
            "norm_avg_degree",
            ["dataset", "candidate_fraction", "family"],
            ["candidate_fraction", "family"],
        ),
        (
            "heldout",
            heldout_rows,
            "test_avg_degree",
            "norm_test_avg_degree",
            ["dataset", "split_seed", "candidate_fraction", "family"],
            ["candidate_fraction", "family"],
        ),
    ]
    for protocol, rows, score_key, norm_key, select_keys, summary_keys in configs:
        selected = {}
        for row in rows:
            if row["family"] == "baseline":
                continue
            select_key = tuple(row[key] for key in select_keys)
            if select_key not in selected or float(row[score_key]) > float(selected[select_key][score_key]):
                selected[select_key] = row

        grouped = defaultdict(list)
        for row in selected.values():
            key = tuple([protocol, *[row[key] for key in summary_keys]])
            grouped[key].append(row)

        for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
            metric_counts = Counter(row["metric"] for row in values)
            summary.append(
                {
                    "protocol": key[0],
                    "candidate_fraction": key[1],
                    "family": key[2],
                    "selected_metric_mode": metric_counts.most_common(1)[0][0],
                    "num_instances": len(values),
                    "mean_raw_score": sum(float(row[score_key]) for row in values) / len(values),
                    "mean_norm_score": sum(float(row[norm_key]) for row in values) / len(values),
                    "min_norm_score": min(float(row[norm_key]) for row in values),
                    "max_norm_score": max(float(row[norm_key]) for row in values),
                }
            )
    return summary


def write_markdown_report(args, tie_rows, observed_rows, fixed_rows, heldout_rows, fixed_summary, oracle_summary, skipped_rows):
    report_path = args.output_dir / "TIEBREAK_DSD_RESULTS.md"

    def mean(values):
        return sum(values) / len(values) if values else 0.0

    tie_gt1 = mean([float(row["tie_gt1_frac"]) for row in tie_rows])
    tie_ge100 = mean([float(row["tie_ge100_frac"]) for row in tie_rows])
    mean_min_tie = mean([float(row["mean_min_degree_tie"]) for row in tie_rows])

    fixed_key_metrics = [
        row
        for row in fixed_summary
        if row["protocol"] == "fixed_budget"
        and row["candidate_fraction"] in {0.05, 0.1, 0.2}
        and row["metric"] in {"degree", "khcore_1", "poly_10", "trussness", "cliqueness"}
    ]
    heldout_key_metrics = [
        row
        for row in fixed_summary
        if row["protocol"] == "heldout"
        and row["candidate_fraction"] in {0.05, 0.1, 0.2}
        and row["metric"] in {"degree", "khcore_1", "poly_10", "trussness", "cliqueness"}
    ]

    def table(rows, columns):
        if not rows:
            return "_No rows._\n"
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join("---" for _ in columns) + " |",
        ]
        for row in rows:
            values = []
            for column in columns:
                value = row[column]
                if isinstance(value, float):
                    values.append(f"{value:.4f}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines) + "\n"

    fixed_key_metrics = sorted(
        fixed_key_metrics,
        key=lambda row: (float(row["candidate_fraction"]), row["metric"]),
    )
    heldout_key_metrics = sorted(
        heldout_key_metrics,
        key=lambda row: (float(row["candidate_fraction"]), row["metric"]),
    )

    with report_path.open("w") as handle:
        handle.write("# Degree-primary tie-breaking DSD results\n\n")
        handle.write("This note records the real-world dense-subgraph discovery tie-breaking experiment.\n\n")
        handle.write("## Protocol\n\n")
        handle.write(
            "At each peeling step, current degree is the primary Charikar signal. "
            "When multiple nodes have the same current degree, the tie-break metric "
            "chooses which node is removed first; high-score nodes survive longer.\n\n"
        )
        handle.write("We evaluate unconstrained Charikar density, fixed-budget remaining sets, and held-out edge density.\n\n")
        handle.write("## Tie frequency\n\n")
        handle.write(
            f"Across the evaluated datasets, the average fraction of peeling steps with a nontrivial "
            f"minimum-degree tie is `{tie_gt1:.4f}`. The average fraction with at least 100 tied "
            f"minimum-degree nodes is `{tie_ge100:.4f}`, and the mean minimum-degree tie size is "
            f"`{mean_min_tie:.2f}`.\n\n"
        )
        handle.write("## Fixed-budget observed density, selected fixed metrics\n\n")
        handle.write(table(fixed_key_metrics, ["candidate_fraction", "metric", "mean_norm_score", "min_norm_score"]))
        handle.write("\n## Held-out test density, selected fixed metrics\n\n")
        handle.write(table(heldout_key_metrics, ["candidate_fraction", "metric", "mean_norm_score", "min_norm_score"]))
        handle.write("\n## Caveats\n\n")
        if skipped_rows:
            skipped = sorted({f"{row['metric']}: {row['reason']}" for row in skipped_rows})
            for item in skipped:
                handle.write(f"- Skipped held-out metric generation for {item}.\n")
        handle.write("- Scores are normalized by the default node-id tie-break baseline for the same dataset/budget/split.\n")
        handle.write("- Family-oracle summaries are exploratory and should not be presented as fixed-configuration evidence.\n")
        handle.write("\n## Output files\n\n")
        handle.write("- `tie_stats.csv`\n")
        handle.write("- `observed_charikar_detail.csv`\n")
        handle.write("- `fixed_budget_detail.csv`\n")
        handle.write("- `heldout_detail.csv`\n")
        handle.write("- `summary_by_budget.csv`\n")
        handle.write("- `summary_fixed_metrics.csv`\n")
        handle.write("- `summary_family_oracle.csv`\n")


def run_observed_protocol(dataset, nodes, adjacency, metrics, scores_by_metric, args):
    rows = []
    metric_names = ["default", *metrics, *[f"random_{idx}" for idx in range(args.random_repeats)]]
    for metric_name in metric_names:
        seed = args.base_seed + stable_seed(dataset, metric_name)
        scores = scores_by_metric.get(metric_name)
        tie_scores = make_tie_scores(nodes, adjacency, metric_name, scores, seed)
        start = time.perf_counter()
        result = degree_tiebreak_peeling(nodes, adjacency, tie_scores)
        runtime = time.perf_counter() - start
        rows.append(
            {
                "dataset": dataset,
                "family": metric_family(metric_name),
                "metric": metric_name,
                "candidate_fraction": "all",
                "best_size": result["best_size"],
                "best_avg_degree": result["best_avg_degree"],
                "best_edge_density": density_from_edges(result["best_edges"], result["best_size"]),
                "runtime_sec": runtime,
            }
        )
    normalize_rows(rows, "best_avg_degree", ["dataset"], "norm_avg_degree")
    return rows


def run_fixed_budget_protocol(dataset, nodes, adjacency, metrics, scores_by_metric, args):
    rows = []
    metric_names = ["default", *metrics, *[f"random_{idx}" for idx in range(args.random_repeats)]]
    for metric_name in metric_names:
        seed = args.base_seed + stable_seed(dataset, metric_name)
        scores = scores_by_metric.get(metric_name)
        tie_scores = make_tie_scores(nodes, adjacency, metric_name, scores, seed)
        start = time.perf_counter()
        result = degree_tiebreak_peeling(nodes, adjacency, tie_scores)
        runtime = time.perf_counter() - start
        for fraction in args.candidate_fractions:
            budget_size = candidate_count_from_fraction(len(nodes), fraction)
            row = evaluate_fixed_budget_rows(
                dataset,
                fraction,
                budget_size,
                adjacency,
                result["removal_order"],
                {
                    "family": metric_family(metric_name),
                    "metric": metric_name,
                    "runtime_sec": runtime,
                },
            )
            rows.append(row)
    normalize_rows(rows, "avg_degree", ["dataset", "candidate_fraction"], "norm_avg_degree")
    return rows


def run_heldout_protocol(dataset, nodes, edges, metrics, args, skipped_rows):
    rows = []
    heldout_metric_root = args.output_dir / "heldout_metrics"

    for split_seed in args.heldout_seeds:
        train_edges, test_edges = split_edges(edges, args.heldout_test_fraction, split_seed)
        split_key = f"{dataset}__seed_{split_seed}"
        split_dir = args.output_dir / "heldout_splits" / split_key
        train_path = split_dir / "train_edges.txt"
        test_path = split_dir / "test_edges.txt"
        write_edge_list(train_path, train_edges)
        write_edge_list(test_path, test_edges)

        ensure_heldout_metrics(args, split_key, train_path, metrics, skipped_rows)

        train_adjacency = build_adjacency(nodes, train_edges)
        test_adjacency = build_adjacency(nodes, test_edges)
        metric_dir = heldout_metric_root / split_key

        scores_by_metric = {}
        for metric_name in metrics:
            scores = load_scores(metric_name, metric_dir, nodes, train_adjacency, True)
            if scores is not None:
                scores_by_metric[metric_name] = scores

        metric_names = [
            "default",
            *scores_by_metric.keys(),
            *[f"random_{idx}" for idx in range(args.random_repeats)],
        ]
        for metric_name in metric_names:
            seed = args.base_seed + stable_seed(dataset, split_seed, metric_name)
            scores = scores_by_metric.get(metric_name)
            tie_scores = make_tie_scores(nodes, train_adjacency, metric_name, scores, seed)
            start = time.perf_counter()
            result = degree_tiebreak_peeling(nodes, train_adjacency, tie_scores)
            runtime = time.perf_counter() - start

            for fraction in args.candidate_fractions:
                budget_size = candidate_count_from_fraction(len(nodes), fraction)
                output = survivors_at_size(result["removal_order"], budget_size)
                rows.append(
                    {
                        "dataset": dataset,
                        "split_seed": split_seed,
                        "candidate_fraction": fraction,
                        "test_fraction": args.heldout_test_fraction,
                        "family": metric_family(metric_name),
                        "metric": metric_name,
                        "train_edges": len(train_edges),
                        "test_edges": len(test_edges),
                        "output_size": len(output),
                        "train_avg_degree": average_degree(train_adjacency, output),
                        "test_avg_degree": average_degree(test_adjacency, output),
                        "train_edge_density": edge_density(train_adjacency, output),
                        "test_edge_density": edge_density(test_adjacency, output),
                        "runtime_sec": runtime,
                    }
                )
        print(f"finished heldout {dataset} seed={split_seed}", flush=True)

    normalize_rows(
        rows,
        "train_avg_degree",
        ["dataset", "split_seed", "candidate_fraction"],
        "norm_train_avg_degree",
    )
    normalize_rows(
        rows,
        "test_avg_degree",
        ["dataset", "split_seed", "candidate_fraction"],
        "norm_test_avg_degree",
    )
    return rows


def main():
    args = parse_args()
    if args.smoke:
        args.datasets = [dataset for dataset in ["web-polblogs", "soc-wiki-Vote"] if dataset in args.datasets]
        args.candidate_fractions = [fraction for fraction in args.candidate_fractions if fraction in {0.05, 0.10}]
        args.heldout_seeds = args.heldout_seeds[:2]
        args.random_repeats = min(args.random_repeats, 2)

    metrics = all_metrics(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tie_rows = []
    observed_rows = []
    fixed_rows = []
    heldout_rows = []
    skipped_rows = []

    for dataset in args.datasets:
        graph_path = args.graph_root / f"{dataset}.txt"
        if not graph_path.exists():
            raise FileNotFoundError(f"Missing graph file: {graph_path}")

        nodes, edges = load_graph(graph_path)
        adjacency = build_adjacency(nodes, edges)
        metric_dir = args.metric_root / dataset

        if "tie_stats" in args.protocols:
            default_scores = make_tie_scores(nodes, adjacency, "default", None, args.base_seed)
            result = degree_tiebreak_peeling(nodes, adjacency, default_scores, collect_ties=True)
            tie_rows.append(
                {
                    "dataset": dataset,
                    "num_nodes": len(nodes),
                    "num_edges": len(edges),
                    "default_best_avg_degree": result["best_avg_degree"],
                    "default_best_size": result["best_size"],
                    **result["tie_stats"],
                }
            )

        scores_by_metric = {}
        if "observed" in args.protocols or "fixed" in args.protocols:
            for metric_name in metrics:
                scores = load_scores(metric_name, metric_dir, nodes, adjacency, args.skip_missing_metrics)
                if scores is not None:
                    scores_by_metric[metric_name] = scores

        if "observed" in args.protocols:
            observed_rows.extend(run_observed_protocol(dataset, nodes, adjacency, list(scores_by_metric), scores_by_metric, args))

        if "fixed" in args.protocols:
            fixed_rows.extend(run_fixed_budget_protocol(dataset, nodes, adjacency, list(scores_by_metric), scores_by_metric, args))

        if "heldout" in args.protocols:
            heldout_rows.extend(run_heldout_protocol(dataset, nodes, edges, metrics, args, skipped_rows))

        print(f"finished {dataset}", flush=True)

    fixed_summary = summarize_fixed_metrics(observed_rows, fixed_rows, heldout_rows)
    oracle_summary = summarize_family_oracle(observed_rows, fixed_rows, heldout_rows)

    write_csv(
        args.output_dir / "tie_stats.csv",
        tie_rows,
        [
            "dataset",
            "num_nodes",
            "num_edges",
            "default_best_avg_degree",
            "default_best_size",
            "num_steps",
            "tie_gt1_frac",
            "tie_ge10_frac",
            "tie_ge100_frac",
            "mean_min_degree_tie",
            "max_min_degree_tie",
        ],
    )
    write_csv(
        args.output_dir / "observed_charikar_detail.csv",
        observed_rows,
        [
            "dataset",
            "family",
            "metric",
            "candidate_fraction",
            "best_size",
            "best_avg_degree",
            "best_edge_density",
            "runtime_sec",
            "norm_avg_degree",
        ],
    )
    write_csv(
        args.output_dir / "fixed_budget_detail.csv",
        fixed_rows,
        [
            "dataset",
            "candidate_fraction",
            "family",
            "metric",
            "output_size",
            "avg_degree",
            "edge_density",
            "runtime_sec",
            "norm_avg_degree",
        ],
    )
    write_csv(
        args.output_dir / "heldout_detail.csv",
        heldout_rows,
        [
            "dataset",
            "split_seed",
            "candidate_fraction",
            "test_fraction",
            "family",
            "metric",
            "train_edges",
            "test_edges",
            "output_size",
            "train_avg_degree",
            "test_avg_degree",
            "train_edge_density",
            "test_edge_density",
            "runtime_sec",
            "norm_train_avg_degree",
            "norm_test_avg_degree",
        ],
    )
    write_csv(
        args.output_dir / "summary_fixed_metrics.csv",
        fixed_summary,
        [
            "protocol",
            "candidate_fraction",
            "metric",
            "family",
            "num_rows",
            "mean_raw_score",
            "mean_norm_score",
            "min_norm_score",
            "max_norm_score",
            "mean_runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "summary_by_budget.csv",
        oracle_summary,
        [
            "protocol",
            "candidate_fraction",
            "family",
            "selected_metric_mode",
            "num_instances",
            "mean_raw_score",
            "mean_norm_score",
            "min_norm_score",
            "max_norm_score",
        ],
    )
    write_csv(
        args.output_dir / "summary_family_oracle.csv",
        oracle_summary,
        [
            "protocol",
            "candidate_fraction",
            "family",
            "selected_metric_mode",
            "num_instances",
            "mean_raw_score",
            "mean_norm_score",
            "min_norm_score",
            "max_norm_score",
        ],
    )
    write_csv(
        args.output_dir / "skipped_metrics.csv",
        skipped_rows,
        ["protocol", "metric", "reason"],
    )
    write_markdown_report(args, tie_rows, observed_rows, fixed_rows, heldout_rows, fixed_summary, oracle_summary, skipped_rows)

    print(f"Wrote outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
