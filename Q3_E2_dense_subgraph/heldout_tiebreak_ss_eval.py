#!/usr/bin/env python3
"""Validation-tuned held-out real-graph dense-subgraph discovery.

This experiment keeps Charikar's current-degree peeling rule as the primary
signal and uses node metrics only to break ties among equal-current-degree
nodes. Metrics are computed on train edges, configurations are selected on
validation edges, and final quality is reported on held-out test edges.
"""

import argparse
import csv
import hashlib
import heapq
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
from experiment_output import rerun_directory

from metric_catalog import COHESIVE_METRICS, FCORE_METRICS, KHCORE_METRICS  # noqa: E402


DEFAULT_DATASETS = [
    "soc-wiki-Vote",
    "web-BerkStan",
    "web-edu",
    "web-google",
    "web-indochina-2004",
    "web-polblogs",
    "web-spam",
    "web-webbase-2001",
]

FIXED_METRICS = ["default", "degree", "trussness", "cliqueness"]
PRIMARY_METHODS = ["default", "degree", "trussness", "cliqueness", "random_mean", "khcore_ss", "fcore_ss"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run validation-tuned held-out tie-break DSD on real graphs."
    )
    parser.add_argument("--graph-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reruns" / "heldout")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--candidate-fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--khcore-metrics", nargs="+", default=KHCORE_METRICS)
    parser.add_argument("--fcore-metrics", nargs="+", default=FCORE_METRICS)
    parser.add_argument("--cohesive-metrics", nargs="+", default=COHESIVE_METRICS)
    parser.add_argument("--random-repeats", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--khcore-threads", type=int, default=16)
    parser.add_argument("--force-metrics", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def validate_args(args):
    split_total = args.train_fraction + args.validation_fraction + args.test_fraction
    if not math.isclose(split_total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Split fractions must sum to 1.0, got {split_total}")
    for name in ["train_fraction", "validation_fraction", "test_fraction"]:
        if getattr(args, name) <= 0.0:
            raise ValueError(f"{name} must be positive")
    if "cliqueness" in args.cohesive_metrics and importlib.util.find_spec("networkit") is None:
        raise RuntimeError("cliqueness requires networkit; install it before running this experiment")


def stable_seed(*parts):
    digest = hashlib.md5("::".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16)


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
                edges.add((u, v) if u < v else (v, u))
    return sorted(nodes), sorted(edges)


def build_adjacency(nodes, edges):
    adjacency = {node: set() for node in nodes}
    for u, v in edges:
        if u == v:
            continue
        adjacency.setdefault(u, set()).add(v)
        adjacency.setdefault(v, set()).add(u)
    return adjacency


def split_edges(edges, train_fraction, validation_fraction, seed):
    shuffled = list(edges)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    train_count = max(1, int(round(train_fraction * len(shuffled))))
    validation_count = max(1, int(round(validation_fraction * len(shuffled))))
    if train_count + validation_count >= len(shuffled):
        validation_count = max(1, len(shuffled) - train_count - 1)
    train_edges = sorted(shuffled[:train_count])
    validation_edges = sorted(shuffled[train_count : train_count + validation_count])
    test_edges = sorted(shuffled[train_count + validation_count :])
    if not test_edges:
        raise ValueError("Empty test edge split")
    return train_edges, validation_edges, test_edges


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


def load_scores(metric_name, metric_dir, nodes, train_adjacency):
    if metric_name == "degree":
        return compute_degree_scores(train_adjacency)
    metric_path = metric_dir / f"{metric_name}.txt"
    if not metric_path.exists():
        raise FileNotFoundError(f"Missing metric file: {metric_path}")
    loaded = load_metric_file(metric_path)
    return {node: loaded.get(node, 0.0) for node in nodes}


def metric_family(metric_name):
    if metric_name == "default":
        return "baseline"
    if metric_name == "degree":
        return "degree"
    if metric_name in KHCORE_METRICS:
        return "khcore"
    if metric_name in FCORE_METRICS:
        return "fcore"
    if metric_name in COHESIVE_METRICS:
        return "cohesive"
    if metric_name.startswith("random"):
        return "random"
    return "other"


def make_tie_scores(nodes, metric_name, scores, seed):
    if metric_name == "default":
        return {node: float(node) for node in nodes}
    if metric_name.startswith("random"):
        rng = random.Random(seed)
        return {node: rng.random() for node in nodes}
    return {node: scores.get(node, 0.0) for node in nodes}


def degree_tiebreak_peeling(nodes, adjacency, tie_scores):
    active = set(nodes)
    if not active:
        return {"removal_order": [], "best_size": 0, "best_edges": 0, "best_avg_degree": 0.0}

    degrees = {node: len(adjacency[node] & active) for node in active}
    heap = [(degrees[node], tie_scores.get(node, 0.0), node) for node in active]
    heapq.heapify(heap)

    current_edges = sum(degrees.values()) // 2
    best_size = len(active)
    best_edges = current_edges
    best_avg_degree = 2.0 * current_edges / len(active)
    removal_order = []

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

        removal_order.append(node)
        active.remove(node)
        current_edges -= degrees[node]
        for neighbor in list(adjacency[node] & active):
            degrees[neighbor] -= 1
            heapq.heappush(heap, (degrees[neighbor], tie_scores.get(neighbor, 0.0), neighbor))

    return {
        "removal_order": removal_order,
        "best_size": best_size,
        "best_edges": best_edges,
        "best_avg_degree": best_avg_degree,
    }


def survivors_at_size(removal_order, size):
    if size <= 0:
        return set()
    return set(removal_order[-size:])


def candidate_count_from_fraction(num_nodes, fraction):
    if fraction <= 0:
        raise ValueError(f"Candidate fraction must be positive: {fraction}")
    return min(num_nodes, max(1, int(math.ceil(fraction * num_nodes))))


def ensure_train_metrics(args, split_key, train_path, metrics):
    metrics_to_generate = [metric for metric in metrics if metric != "degree"]
    metric_root = args.output_dir / "train_metrics"
    metric_dir = metric_root / split_key
    pending = [
        metric
        for metric in metrics_to_generate
        if args.force_metrics or not (metric_dir / f"{metric}.txt").exists()
    ]
    if not pending:
        return metric_dir

    command = [
        "python3",
        str(ROOT / "scripts" / "get_metric.py"),
        "--input",
        str(train_path),
        "--dataset",
        split_key,
        "--output-root",
        str(metric_root),
        "--bin-dir",
        str(args.output_dir / "train_bin"),
        "--khcore-threads",
        str(args.khcore_threads),
        "--metrics",
        *pending,
    ]
    if args.force_metrics:
        command.append("--force")
    subprocess.run(command, cwd=ROOT, check=True)
    return metric_dir


def evaluate_output(train_adjacency, validation_adjacency, test_adjacency, output):
    return {
        "train_avg_degree": average_degree(train_adjacency, output),
        "validation_avg_degree": average_degree(validation_adjacency, output),
        "test_avg_degree": average_degree(test_adjacency, output),
        "train_edge_density": edge_density(train_adjacency, output),
        "validation_edge_density": edge_density(validation_adjacency, output),
        "test_edge_density": edge_density(test_adjacency, output),
    }


def run_metric(dataset, split_seed, metric_name, nodes, train_adjacency, scores_by_metric, args):
    seed = args.base_seed + stable_seed(dataset, split_seed, metric_name)
    scores = scores_by_metric.get(metric_name, {})
    tie_scores = make_tie_scores(nodes, metric_name, scores, seed)
    start = time.perf_counter()
    result = degree_tiebreak_peeling(nodes, train_adjacency, tie_scores)
    runtime = time.perf_counter() - start
    return result, runtime


def normalize_metric_rows(rows):
    baselines = {}
    for row in rows:
        if row["metric"] == "default":
            key = (row["dataset"], row["split_seed"], row["candidate_fraction"])
            baselines[key] = row

    for row in rows:
        key = (row["dataset"], row["split_seed"], row["candidate_fraction"])
        baseline = baselines[key]
        validation_base = float(baseline["validation_avg_degree"])
        test_base = float(baseline["test_avg_degree"])
        row["norm_validation_avg_degree"] = (
            float(row["validation_avg_degree"]) / validation_base if validation_base > 0 else 0.0
        )
        row["norm_test_avg_degree"] = float(row["test_avg_degree"]) / test_base if test_base > 0 else 0.0


def select_best(metric_rows, family_metrics, score_key):
    selected = {}
    candidates = [row for row in metric_rows if row["metric"] in family_metrics]
    for row in candidates:
        key = (row["dataset"], row["split_seed"], row["candidate_fraction"])
        if key not in selected or (float(row[score_key]), row["metric"]) > (
            float(selected[key][score_key]),
            selected[key]["metric"],
        ):
            selected[key] = row
    return selected


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def make_eval_rows(metric_rows, args):
    by_instance_metric = {}
    for row in metric_rows:
        key = (row["dataset"], row["split_seed"], row["candidate_fraction"], row["metric"])
        by_instance_metric[key] = row

    kh_selected = select_best(metric_rows, args.khcore_metrics, "validation_avg_degree")
    f_selected = select_best(metric_rows, args.fcore_metrics, "validation_avg_degree")
    kh_oracle = select_best(metric_rows, args.khcore_metrics, "test_avg_degree")
    f_oracle = select_best(metric_rows, args.fcore_metrics, "test_avg_degree")

    instances = sorted({(row["dataset"], row["split_seed"], row["candidate_fraction"]) for row in metric_rows})
    eval_rows = []
    selection_rows = []
    oracle_rows = []

    for dataset, split_seed, fraction in instances:
        for method, metric_name in [
            ("default", "default"),
            ("degree", "degree"),
            ("trussness", "trussness"),
            ("cliqueness", "cliqueness"),
        ]:
            source = by_instance_metric[(dataset, split_seed, fraction, metric_name)]
            eval_rows.append(result_row(method, source["metric"], source))

        random_sources = [
            by_instance_metric[(dataset, split_seed, fraction, f"random_{idx}")]
            for idx in range(args.random_repeats)
            if (dataset, split_seed, fraction, f"random_{idx}") in by_instance_metric
        ]
        if random_sources:
            eval_rows.append(aggregate_random_row(random_sources))

        for family, method, selected in [
            ("khcore", "khcore_ss", kh_selected[(dataset, split_seed, fraction)]),
            ("fcore", "fcore_ss", f_selected[(dataset, split_seed, fraction)]),
        ]:
            eval_rows.append(result_row(method, selected["metric"], selected))
            selection_rows.append(
                {
                    "dataset": dataset,
                    "split_seed": split_seed,
                    "candidate_fraction": fraction,
                    "family": family,
                    "selected_metric": selected["metric"],
                    "validation_avg_degree": selected["validation_avg_degree"],
                    "test_avg_degree": selected["test_avg_degree"],
                    "norm_validation_avg_degree": selected["norm_validation_avg_degree"],
                    "norm_test_avg_degree": selected["norm_test_avg_degree"],
                }
            )

        for family, method, selected in [
            ("khcore", "khcore_oracle", kh_oracle[(dataset, split_seed, fraction)]),
            ("fcore", "fcore_oracle", f_oracle[(dataset, split_seed, fraction)]),
        ]:
            oracle_rows.append(result_row(method, selected["metric"], selected, family=family))

    return eval_rows, selection_rows, oracle_rows


def result_row(method, metric, source, family=None):
    return {
        "dataset": source["dataset"],
        "split_seed": source["split_seed"],
        "candidate_fraction": source["candidate_fraction"],
        "method": method,
        "family": family or metric_family(metric),
        "metric": metric,
        "output_size": source["output_size"],
        "runtime_sec": source["runtime_sec"],
        "train_avg_degree": source["train_avg_degree"],
        "validation_avg_degree": source["validation_avg_degree"],
        "test_avg_degree": source["test_avg_degree"],
        "train_edge_density": source["train_edge_density"],
        "validation_edge_density": source["validation_edge_density"],
        "test_edge_density": source["test_edge_density"],
        "norm_validation_avg_degree": source["norm_validation_avg_degree"],
        "norm_test_avg_degree": source["norm_test_avg_degree"],
    }


def aggregate_random_row(rows):
    first = rows[0]
    numeric_fields = [
        "runtime_sec",
        "train_avg_degree",
        "validation_avg_degree",
        "test_avg_degree",
        "train_edge_density",
        "validation_edge_density",
        "test_edge_density",
        "norm_validation_avg_degree",
        "norm_test_avg_degree",
    ]
    row = {
        "dataset": first["dataset"],
        "split_seed": first["split_seed"],
        "candidate_fraction": first["candidate_fraction"],
        "method": "random_mean",
        "family": "random",
        "metric": "random_mean",
        "output_size": mean(float(source["output_size"]) for source in rows),
    }
    for field in numeric_fields:
        row[field] = mean(float(source[field]) for source in rows)
    return row


def summarize(rows, group_fields, method_field="method"):
    grouped = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in group_fields + [method_field])
        grouped[key].append(row)

    summary_rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        row = {field: key[idx] for idx, field in enumerate(group_fields)}
        row[method_field] = key[-1]
        row.update(
            {
                "num_instances": len(values),
                "mean_norm_validation_avg_degree": mean(float(value["norm_validation_avg_degree"]) for value in values),
                "mean_norm_test_avg_degree": mean(float(value["norm_test_avg_degree"]) for value in values),
                "mean_test_avg_degree": mean(float(value["test_avg_degree"]) for value in values),
                "mean_runtime_sec": mean(float(value["runtime_sec"]) for value in values),
            }
        )
        summary_rows.append(row)
    return summary_rows


def selection_frequencies(selection_rows):
    grouped = defaultdict(Counter)
    for row in selection_rows:
        grouped[row["family"]][row["selected_metric"]] += 1

    rows = []
    for family, counter in sorted(grouped.items()):
        total = sum(counter.values())
        for metric_name, count in counter.most_common():
            rows.append(
                {
                    "family": family,
                    "selected_metric": metric_name,
                    "count": count,
                    "frequency": count / total if total else 0.0,
                }
            )
    return rows


def paired_comparisons(eval_rows):
    by_instance_method = {
        (row["dataset"], row["split_seed"], row["candidate_fraction"], row["method"]): row for row in eval_rows
    }
    instances = sorted({key[:3] for key in by_instance_method})
    fcore_values = [float(by_instance_method[(*instance, "fcore_ss")]["norm_test_avg_degree"]) for instance in instances]

    rows = []
    for method in [method for method in PRIMARY_METHODS if method != "fcore_ss"]:
        diffs = [
            fcore_values[idx] - float(by_instance_method[(*instance, method)]["norm_test_avg_degree"])
            for idx, instance in enumerate(instances)
            if (*instance, method) in by_instance_method
        ]
        if not diffs:
            continue
        ci_low, ci_high = bootstrap_ci(diffs)
        rows.append(
            {
                "comparison": f"fcore_ss_minus_{method}",
                "num_instances": len(diffs),
                "mean_margin": mean(diffs),
                "win_count": sum(1 for diff in diffs if diff > 0),
                "tie_count": sum(1 for diff in diffs if diff == 0),
                "loss_count": sum(1 for diff in diffs if diff < 0),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
            }
        )
    return rows


def bootstrap_ci(values, repeats=2000, seed=20260617):
    values = list(values)
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    estimates = []
    for _ in range(repeats):
        sample = [values[rng.randrange(len(values))] for _ in values]
        estimates.append(mean(sample))
    estimates.sort()
    low_idx = int(0.025 * (len(estimates) - 1))
    high_idx = int(0.975 * (len(estimates) - 1))
    return estimates[low_idx], estimates[high_idx]


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(args, eval_rows, oracle_rows, comparison_rows):
    overall = summarize(eval_rows, [])
    oracle = summarize(oracle_rows, [])
    report_path = args.output_dir / "HELDOUT_TIEBREAK_SS_RESULTS.md"

    def by_method(rows):
        return {row["method"]: row for row in rows}

    overall_by_method = by_method(overall)
    oracle_by_method = by_method(oracle)

    with report_path.open("w") as handle:
        handle.write("# Held-out tie-break DSD with validation-based semi-supervised tuning\n\n")
        handle.write(
            "Metrics are computed on train edges, `(k,h)` and `(k,f)` configurations are selected "
            "on validation-edge density, and final quality is reported on held-out test-edge density.\n\n"
        )
        handle.write("## Protocol\n\n")
        handle.write(f"- Datasets: {', '.join(args.datasets)}\n")
        handle.write(f"- Split: {args.train_fraction:.2f}/{args.validation_fraction:.2f}/{args.test_fraction:.2f}\n")
        handle.write(f"- Seeds: {', '.join(str(seed) for seed in args.seeds)}\n")
        handle.write(
            "- Budgets: "
            + ", ".join(f"{100 * fraction:.0f}%" for fraction in args.candidate_fractions)
            + "\n\n"
        )
        handle.write("## Main non-oracle results\n\n")
        handle.write("| method | mean normalized test score |\n")
        handle.write("|---|---:|\n")
        for method in PRIMARY_METHODS:
            if method in overall_by_method:
                handle.write(f"| {method} | {float(overall_by_method[method]['mean_norm_test_avg_degree']):.4f} |\n")
        handle.write("\n## Oracle diagnostics\n\n")
        handle.write("| method | mean normalized test score |\n")
        handle.write("|---|---:|\n")
        for method in ["khcore_oracle", "fcore_oracle"]:
            if method in oracle_by_method:
                handle.write(f"| {method} | {float(oracle_by_method[method]['mean_norm_test_avg_degree']):.4f} |\n")
        handle.write("\n## Paired margins\n\n")
        handle.write("| comparison | mean margin | wins | ties | losses | bootstrap 95% CI |\n")
        handle.write("|---|---:|---:|---:|---:|---|\n")
        for row in comparison_rows:
            handle.write(
                f"| {row['comparison']} | {float(row['mean_margin']):.4f} | "
                f"{row['win_count']} | {row['tie_count']} | {row['loss_count']} | "
                f"[{float(row['bootstrap_ci_low']):.4f}, {float(row['bootstrap_ci_high']):.4f}] |\n"
            )


def run_instance(dataset, split_seed, nodes, edges, args):
    split_key = f"{dataset}__seed_{split_seed}"
    split_seed_value = args.base_seed + stable_seed(dataset, split_seed, "edge_split")
    train_edges, validation_edges, test_edges = split_edges(
        edges,
        args.train_fraction,
        args.validation_fraction,
        split_seed_value,
    )

    split_dir = args.output_dir / "splits" / split_key
    write_edge_list(split_dir / "train_edges.txt", train_edges)
    write_edge_list(split_dir / "validation_edges.txt", validation_edges)
    write_edge_list(split_dir / "test_edges.txt", test_edges)

    train_adjacency = build_adjacency(nodes, train_edges)
    validation_adjacency = build_adjacency(nodes, validation_edges)
    test_adjacency = build_adjacency(nodes, test_edges)

    metric_names = list(dict.fromkeys(args.khcore_metrics + args.fcore_metrics + args.cohesive_metrics))
    metric_dir = ensure_train_metrics(args, split_key, split_dir / "train_edges.txt", metric_names)
    scores_by_metric = {"degree": compute_degree_scores(train_adjacency)}
    for metric_name in metric_names:
        scores_by_metric[metric_name] = load_scores(metric_name, metric_dir, nodes, train_adjacency)

    run_metrics = ["default", "degree", *metric_names, *[f"random_{idx}" for idx in range(args.random_repeats)]]
    metric_rows = []
    for metric_name in run_metrics:
        result, runtime = run_metric(dataset, split_seed, metric_name, nodes, train_adjacency, scores_by_metric, args)
        for fraction in args.candidate_fractions:
            budget_size = candidate_count_from_fraction(len(nodes), fraction)
            output = survivors_at_size(result["removal_order"], budget_size)
            metric_rows.append(
                {
                    "dataset": dataset,
                    "split_seed": split_seed,
                    "candidate_fraction": fraction,
                    "family": metric_family(metric_name),
                    "metric": metric_name,
                    "output_size": len(output),
                    "train_edges": len(train_edges),
                    "validation_edges": len(validation_edges),
                    "test_edges": len(test_edges),
                    "train_charikar_best_size": result["best_size"],
                    "train_charikar_best_avg_degree": result["best_avg_degree"],
                    "train_charikar_best_edge_density": density_from_edges(result["best_edges"], result["best_size"]),
                    "runtime_sec": runtime,
                    **evaluate_output(train_adjacency, validation_adjacency, test_adjacency, output),
                }
            )

    normalize_metric_rows(metric_rows)
    split_row = {
        "dataset": dataset,
        "split_seed": split_seed,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "train_edges": len(train_edges),
        "validation_edges": len(validation_edges),
        "test_edges": len(test_edges),
        "train_fraction": len(train_edges) / len(edges),
        "validation_fraction": len(validation_edges) / len(edges),
        "test_fraction": len(test_edges) / len(edges),
        "split_key": split_key,
    }
    return metric_rows, split_row


def main():
    args = parse_args()
    args.output_dir = rerun_directory(args.output_dir)
    validate_args(args)
    if args.smoke:
        args.datasets = [dataset for dataset in ["web-polblogs", "soc-wiki-Vote"] if dataset in args.datasets]
        args.seeds = args.seeds[:1]
        args.candidate_fractions = args.candidate_fractions[:1]
        args.random_repeats = min(args.random_repeats, 1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_metric_rows = []
    split_rows = []

    for dataset in args.datasets:
        graph_path = args.graph_root / f"{dataset}.txt"
        if not graph_path.exists():
            raise FileNotFoundError(f"Missing graph file: {graph_path}")
        nodes, edges = load_graph(graph_path)
        for split_seed in args.seeds:
            metric_rows, split_row = run_instance(dataset, split_seed, nodes, edges, args)
            all_metric_rows.extend(metric_rows)
            split_rows.append(split_row)
            print(f"finished {dataset} seed={split_seed}", flush=True)

    eval_rows, selection_rows, oracle_rows = make_eval_rows(all_metric_rows, args)
    comparison_rows = paired_comparisons(eval_rows)

    write_outputs(args, split_rows, all_metric_rows, eval_rows, selection_rows, oracle_rows, comparison_rows)
    write_report(args, eval_rows, oracle_rows, comparison_rows)
    print(f"Wrote outputs to {args.output_dir}")


def write_outputs(args, split_rows, metric_rows, eval_rows, selection_rows, oracle_rows, comparison_rows):
    write_csv(
        args.output_dir / "split_manifest.csv",
        split_rows,
        [
            "dataset",
            "split_seed",
            "num_nodes",
            "num_edges",
            "train_edges",
            "validation_edges",
            "test_edges",
            "train_fraction",
            "validation_fraction",
            "test_fraction",
            "split_key",
        ],
    )
    write_csv(
        args.output_dir / "metric_detail.csv",
        metric_rows,
        [
            "dataset",
            "split_seed",
            "candidate_fraction",
            "family",
            "metric",
            "output_size",
            "train_edges",
            "validation_edges",
            "test_edges",
            "train_charikar_best_size",
            "train_charikar_best_avg_degree",
            "train_charikar_best_edge_density",
            "runtime_sec",
            "train_avg_degree",
            "validation_avg_degree",
            "test_avg_degree",
            "train_edge_density",
            "validation_edge_density",
            "test_edge_density",
            "norm_validation_avg_degree",
            "norm_test_avg_degree",
        ],
    )
    eval_fields = [
        "dataset",
        "split_seed",
        "candidate_fraction",
        "method",
        "family",
        "metric",
        "output_size",
        "runtime_sec",
        "train_avg_degree",
        "validation_avg_degree",
        "test_avg_degree",
        "train_edge_density",
        "validation_edge_density",
        "test_edge_density",
        "norm_validation_avg_degree",
        "norm_test_avg_degree",
    ]
    write_csv(args.output_dir / "eval_detail.csv", eval_rows, eval_fields)
    write_csv(args.output_dir / "oracle_detail.csv", oracle_rows, eval_fields)
    write_csv(
        args.output_dir / "oracle_summary.csv",
        summarize(oracle_rows, []),
        [
            "method",
            "num_instances",
            "mean_norm_validation_avg_degree",
            "mean_norm_test_avg_degree",
            "mean_test_avg_degree",
            "mean_runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "selection_detail.csv",
        selection_rows,
        [
            "dataset",
            "split_seed",
            "candidate_fraction",
            "family",
            "selected_metric",
            "validation_avg_degree",
            "test_avg_degree",
            "norm_validation_avg_degree",
            "norm_test_avg_degree",
        ],
    )
    write_csv(
        args.output_dir / "summary_overall.csv",
        summarize(eval_rows, []),
        [
            "method",
            "num_instances",
            "mean_norm_validation_avg_degree",
            "mean_norm_test_avg_degree",
            "mean_test_avg_degree",
            "mean_runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "summary_by_budget.csv",
        summarize(eval_rows, ["candidate_fraction"]),
        [
            "candidate_fraction",
            "method",
            "num_instances",
            "mean_norm_validation_avg_degree",
            "mean_norm_test_avg_degree",
            "mean_test_avg_degree",
            "mean_runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "summary_by_dataset.csv",
        summarize(eval_rows, ["dataset"]),
        [
            "dataset",
            "method",
            "num_instances",
            "mean_norm_validation_avg_degree",
            "mean_norm_test_avg_degree",
            "mean_test_avg_degree",
            "mean_runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "selection_frequency.csv",
        selection_frequencies(selection_rows),
        ["family", "selected_metric", "count", "frequency"],
    )
    write_csv(
        args.output_dir / "comparison_summary.csv",
        comparison_rows,
        [
            "comparison",
            "num_instances",
            "mean_margin",
            "win_count",
            "tie_count",
            "loss_count",
            "bootstrap_ci_low",
            "bootstrap_ci_high",
        ],
    )


if __name__ == "__main__":
    main()
