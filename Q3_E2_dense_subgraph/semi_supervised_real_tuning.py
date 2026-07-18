#!/usr/bin/env python3
"""Semi-supervised f/h tuning for real dense-subgraph discovery.

The tuning signal is dense-subgraph quality on sampled training subgraphs.
Selected fcore/khcore metrics are then evaluated on the full graph.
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

from metric_catalog import DATASETS, FCORE_METRICS, KHCORE_METRICS  # noqa: E402


FIXED_BASELINES = ["degree", "trussness", "cliqueness"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Semi-supervised metric selection for real dense-subgraph discovery."
    )
    parser.add_argument("--graph-root", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-root", type=Path, default=ROOT / "metric")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR / "semi_supervised_real_tuning_results",
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--candidate-fractions", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--train-ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--fcore-metrics", nargs="+", default=FCORE_METRICS)
    parser.add_argument("--khcore-metrics", nargs="+", default=KHCORE_METRICS)
    parser.add_argument("--min-train-nodes", type=int, default=20)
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


def induced_adjacency(adjacency, selected_nodes):
    selected = set(selected_nodes)
    return {node: adjacency[node] & selected for node in selected}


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


def preload_scores(metric_dir, metric_names, nodes, adjacency):
    scores = {"degree": compute_degree_scores(adjacency)}
    for metric_name in metric_names:
        if metric_name == "degree":
            continue
        metric_path = metric_dir / f"{metric_name}.txt"
        if not metric_path.exists():
            raise FileNotFoundError(f"Missing metric file: {metric_path}")
        loaded = load_metric_file(metric_path)
        scores[metric_name] = {node: loaded.get(node, 0.0) for node in nodes}
    return scores


def restrict_scores(scores, nodes):
    nodes = set(nodes)
    return {metric_name: {node: values.get(node, 0.0) for node in nodes} for metric_name, values in scores.items()}


def rank_nodes(nodes, scores):
    return sorted(nodes, key=lambda node: (-scores.get(node, 0.0), node))


def candidate_count_from_fraction(num_nodes, fraction):
    if fraction <= 0:
        raise ValueError(f"Candidate fraction must be positive: {fraction}")
    return min(num_nodes, max(1, int(math.ceil(fraction * num_nodes))))


def evaluate_output(adjacency, output_nodes):
    output_nodes = set(output_nodes)
    return {
        "output_size": len(output_nodes),
        "avg_degree": average_degree(adjacency, output_nodes),
        "edge_density": edge_density(adjacency, output_nodes),
    }


def prune_pipeline(nodes, adjacency, scores, candidate_fraction):
    candidate_count = candidate_count_from_fraction(len(nodes), candidate_fraction)
    candidates = rank_nodes(nodes, scores)[:candidate_count]
    return charikar(adjacency, candidates), len(candidates)


def normalized_score(avg_degree, reference_avg_degree):
    if reference_avg_degree <= 0:
        return 0.0
    return avg_degree / reference_avg_degree


def score_metric_on_training(nodes, adjacency, scores, metric_name, candidate_fractions, full_avg_degree):
    scores_for_metric = scores[metric_name]
    values = []
    for fraction in candidate_fractions:
        output, _ = prune_pipeline(nodes, adjacency, scores_for_metric, fraction)
        evaluation = evaluate_output(adjacency, output)
        values.append(normalized_score(evaluation["avg_degree"], full_avg_degree))
    return sum(values) / len(values) if values else 0.0


def choose_best_metric(nodes, adjacency, scores, metric_names, candidate_fractions, full_avg_degree):
    candidates = []
    for metric_name in metric_names:
        train_score = score_metric_on_training(
            nodes,
            adjacency,
            scores,
            metric_name,
            candidate_fractions,
            full_avg_degree,
        )
        candidates.append((metric_name, train_score))
    return max(candidates, key=lambda item: (item[1], item[0]))


def sample_training_nodes(nodes, train_ratio, min_train_nodes, seed):
    train_size = min(len(nodes), max(min_train_nodes, int(math.ceil(train_ratio * len(nodes)))))
    rng = random.Random(seed)
    return rng.sample(nodes, train_size)


def precompute_full_results(nodes, adjacency, scores, metric_names, candidate_fractions):
    results = {}

    start = time.perf_counter()
    full_output = charikar(adjacency)
    full_eval = evaluate_output(adjacency, full_output)
    full_runtime = time.perf_counter() - start
    full_avg_degree = full_eval["avg_degree"]

    for fraction in candidate_fractions:
        results[("full_charikar", "full_graph", fraction)] = {
            "candidate_count": len(nodes),
            "runtime_sec": full_runtime,
            "norm_avg_degree": 1.0,
            **full_eval,
        }

    for metric_name in metric_names:
        for fraction in candidate_fractions:
            start = time.perf_counter()
            output, candidate_count = prune_pipeline(nodes, adjacency, scores[metric_name], fraction)
            evaluation = evaluate_output(adjacency, output)
            runtime = time.perf_counter() - start
            results[(metric_name, metric_name, fraction)] = {
                "candidate_count": candidate_count,
                "runtime_sec": runtime,
                "norm_avg_degree": normalized_score(evaluation["avg_degree"], full_avg_degree),
                **evaluation,
            }

    return results, full_avg_degree


def best_oracle_metric(full_results, family_metrics, fraction):
    candidates = []
    for metric_name in family_metrics:
        result = full_results[(metric_name, metric_name, fraction)]
        candidates.append((metric_name, result["norm_avg_degree"]))
    return max(candidates, key=lambda item: (item[1], item[0]))[0]


def result_row(dataset, train_ratio, seed, fraction, method, metric, result):
    return {
        "dataset": dataset,
        "train_ratio": train_ratio,
        "seed": seed,
        "candidate_fraction": fraction,
        "method": method,
        "metric": metric,
        "candidate_count": result["candidate_count"],
        "output_size": result["output_size"],
        "avg_degree": result["avg_degree"],
        "edge_density": result["edge_density"],
        "norm_avg_degree": result["norm_avg_degree"],
        "runtime_sec": result["runtime_sec"],
    }


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_eval_rows(eval_rows):
    grouped = defaultdict(list)
    for row in eval_rows:
        key = (row["train_ratio"], row["candidate_fraction"], row["method"])
        grouped[key].append(row)

    summary_rows = []
    for key, rows in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        summary_rows.append(
            {
                "train_ratio": key[0],
                "candidate_fraction": key[1],
                "method": key[2],
                "num_rows": len(rows),
                "mean_norm_avg_degree": sum(float(row["norm_avg_degree"]) for row in rows) / len(rows),
                "mean_avg_degree": sum(float(row["avg_degree"]) for row in rows) / len(rows),
                "mean_runtime_sec": sum(float(row["runtime_sec"]) for row in rows) / len(rows),
            }
        )
    return summary_rows


def selection_frequencies(selection_rows):
    grouped = defaultdict(Counter)
    for row in selection_rows:
        grouped[(row["train_ratio"], row["family"])][row["selected_metric"]] += 1

    frequency_rows = []
    for key, counter in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        total = sum(counter.values())
        for metric_name, count in counter.most_common():
            frequency_rows.append(
                {
                    "train_ratio": key[0],
                    "family": key[1],
                    "selected_metric": metric_name,
                    "count": count,
                    "frequency": count / total if total else 0.0,
                }
            )
    return frequency_rows


def main():
    args = parse_args()
    if args.smoke:
        args.datasets = args.datasets[:1]
        args.train_ratios = args.train_ratios[:1]
        args.seeds = args.seeds[:1]
        args.candidate_fractions = args.candidate_fractions[:1]

    tuning_metrics = list(dict.fromkeys(args.fcore_metrics + args.khcore_metrics))
    eval_metrics = list(dict.fromkeys(tuning_metrics + FIXED_BASELINES + ["degree"]))

    selection_rows = []
    eval_rows = []

    for dataset in args.datasets:
        graph_path = args.graph_root / f"{dataset}.txt"
        if not graph_path.exists():
            raise FileNotFoundError(f"Missing graph file: {graph_path}")

        nodes, adjacency = load_graph(graph_path)
        scores = preload_scores(args.metric_root / dataset, eval_metrics, nodes, adjacency)
        full_results, full_avg_degree = precompute_full_results(
            nodes,
            adjacency,
            scores,
            eval_metrics,
            args.candidate_fractions,
        )

        oracle_by_fraction = {
            ("fcore", fraction): best_oracle_metric(full_results, args.fcore_metrics, fraction)
            for fraction in args.candidate_fractions
        }
        oracle_by_fraction.update(
            {
                ("khcore", fraction): best_oracle_metric(full_results, args.khcore_metrics, fraction)
                for fraction in args.candidate_fractions
            }
        )

        for train_ratio in args.train_ratios:
            for seed in args.seeds:
                sampled_nodes = sample_training_nodes(nodes, train_ratio, args.min_train_nodes, seed)
                train_adjacency = induced_adjacency(adjacency, sampled_nodes)
                train_nodes = sorted(train_adjacency)
                train_scores = restrict_scores(scores, train_nodes)
                train_full_output = charikar(train_adjacency)
                train_full_eval = evaluate_output(train_adjacency, train_full_output)
                train_full_avg_degree = train_full_eval["avg_degree"]

                selected_fcore, fcore_train_score = choose_best_metric(
                    train_nodes,
                    train_adjacency,
                    train_scores,
                    args.fcore_metrics,
                    args.candidate_fractions,
                    train_full_avg_degree,
                )
                selected_khcore, khcore_train_score = choose_best_metric(
                    train_nodes,
                    train_adjacency,
                    train_scores,
                    args.khcore_metrics,
                    args.candidate_fractions,
                    train_full_avg_degree,
                )

                selection_rows.extend(
                    [
                        {
                            "dataset": dataset,
                            "train_ratio": train_ratio,
                            "seed": seed,
                            "family": "fcore",
                            "selected_metric": selected_fcore,
                            "train_score": fcore_train_score,
                            "train_nodes": len(train_nodes),
                            "train_full_avg_degree": train_full_avg_degree,
                            "full_avg_degree": full_avg_degree,
                        },
                        {
                            "dataset": dataset,
                            "train_ratio": train_ratio,
                            "seed": seed,
                            "family": "khcore",
                            "selected_metric": selected_khcore,
                            "train_score": khcore_train_score,
                            "train_nodes": len(train_nodes),
                            "train_full_avg_degree": train_full_avg_degree,
                            "full_avg_degree": full_avg_degree,
                        },
                    ]
                )

                for fraction in args.candidate_fractions:
                    rows_to_emit = [
                        ("full_charikar", "full_graph", ("full_charikar", "full_graph", fraction)),
                        ("degree", "degree", ("degree", "degree", fraction)),
                        ("trussness", "trussness", ("trussness", "trussness", fraction)),
                        ("cliqueness", "cliqueness", ("cliqueness", "cliqueness", fraction)),
                        ("fcore_semi", selected_fcore, (selected_fcore, selected_fcore, fraction)),
                        ("khcore_semi", selected_khcore, (selected_khcore, selected_khcore, fraction)),
                    ]

                    fcore_oracle = oracle_by_fraction[("fcore", fraction)]
                    khcore_oracle = oracle_by_fraction[("khcore", fraction)]
                    rows_to_emit.extend(
                        [
                            ("fcore_oracle", fcore_oracle, (fcore_oracle, fcore_oracle, fraction)),
                            ("khcore_oracle", khcore_oracle, (khcore_oracle, khcore_oracle, fraction)),
                        ]
                    )

                    for method, metric_name, result_key in rows_to_emit:
                        eval_rows.append(
                            result_row(
                                dataset,
                                train_ratio,
                                seed,
                                fraction,
                                method,
                                metric_name,
                                full_results[result_key],
                            )
                        )

        print(f"finished {dataset}", flush=True)

    write_csv(
        args.output_dir / "selection_detail.csv",
        selection_rows,
        [
            "dataset",
            "train_ratio",
            "seed",
            "family",
            "selected_metric",
            "train_score",
            "train_nodes",
            "train_full_avg_degree",
            "full_avg_degree",
        ],
    )
    write_csv(
        args.output_dir / "eval_detail.csv",
        eval_rows,
        [
            "dataset",
            "train_ratio",
            "seed",
            "candidate_fraction",
            "method",
            "metric",
            "candidate_count",
            "output_size",
            "avg_degree",
            "edge_density",
            "norm_avg_degree",
            "runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "summary.csv",
        summarize_eval_rows(eval_rows),
        [
            "train_ratio",
            "candidate_fraction",
            "method",
            "num_rows",
            "mean_norm_avg_degree",
            "mean_avg_degree",
            "mean_runtime_sec",
        ],
    )
    write_csv(
        args.output_dir / "selection_frequency.csv",
        selection_frequencies(selection_rows),
        ["train_ratio", "family", "selected_metric", "count", "frequency"],
    )

    print(f"Wrote {args.output_dir / 'selection_detail.csv'}")
    print(f"Wrote {args.output_dir / 'eval_detail.csv'}")
    print(f"Wrote {args.output_dir / 'summary.csv'}")
    print(f"Wrote {args.output_dir / 'selection_frequency.csv'}")


if __name__ == "__main__":
    main()
