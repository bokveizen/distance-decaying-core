#!/usr/bin/env python3
"""Pipeline-level influence maximization evaluation.

This script tests whether node metrics are useful as candidate generators for
influence maximization. For IC, it uses reverse-reachable (RR) sets and greedy
maximum coverage, which is the standard live-edge estimator for final spread.
For SIR, it uses a slower Monte Carlo CELF implementation intended for smaller
appendix runs.
"""

import argparse
import csv
import heapq
import math
import random
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))
from experiment_output import rerun_directory

from metric_catalog import COHESIVE_METRICS, DATASETS, FCORE_METRICS, KHCORE_METRICS


METRIC_FAMILIES = {
    "degree": ["degree"],
    "khcore": KHCORE_METRICS,
    "fcore": FCORE_METRICS,
    "cohesive": COHESIVE_METRICS,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate coreness metrics as candidate generators for influence maximization."
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-root", type=Path, default=ROOT / "metric")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reruns" / "influence-pipeline")
    parser.add_argument("--models", nargs="+", choices=["IC", "SIR"], default=["IC"])
    parser.add_argument("--ic-probs", nargs="+", type=float, default=[0.01, 0.05, 0.10])
    parser.add_argument("--sir-betas", nargs="+", type=float, default=[0.05, 0.17, 0.35])
    parser.add_argument("--seed-budgets", nargs="+", type=int, default=[5, 10, 20, 50])
    parser.add_argument("--candidate-ratios", nargs="+", type=float, default=[0.10])
    parser.add_argument("--min-candidates", type=int, default=50)
    parser.add_argument("--rr-select", type=int, default=500)
    parser.add_argument("--rr-eval", type=int, default=5000)
    parser.add_argument("--mc-select", type=int, default=200)
    parser.add_argument("--mc-eval", type=int, default=2000)
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--full-celf-max-n", type=int, default=5000)
    parser.add_argument(
        "--full-graph-baseline",
        choices=["always", "auto", "never"],
        default="always",
        help=(
            "Whether to include the no-filtering all-node baseline. "
            "'auto' uses --full-celf-max-n; 'always' includes it for every dataset."
        ),
    )
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--skip-missing-metrics", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use tiny budgets for a quick functional check.",
    )
    return parser.parse_args()


def load_graph(path):
    nodes = set()
    edges = []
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
                edges.append((u, v))

    ordered_nodes = sorted(nodes)
    node_to_idx = {node: idx for idx, node in enumerate(ordered_nodes)}
    adjacency = [[] for _ in ordered_nodes]
    for u, v in edges:
        ui, vi = node_to_idx[u], node_to_idx[v]
        adjacency[ui].append(vi)
        adjacency[vi].append(ui)
    return ordered_nodes, adjacency


def compute_degree_scores(nodes, adjacency):
    return {node: float(len(adjacency[idx])) for idx, node in enumerate(nodes)}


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


def load_scores(metric_name, dataset, nodes, adjacency, metric_root, skip_missing):
    if metric_name == "degree":
        return compute_degree_scores(nodes, adjacency)
    path = metric_root / dataset / f"{metric_name}.txt"
    if not path.exists():
        if skip_missing:
            return None
        raise FileNotFoundError(f"Missing metric file: {path}")
    loaded = load_metric_file(path)
    return {node: loaded.get(node, 0.0) for node in nodes}


def candidate_pool(nodes, scores, ratio, min_candidates):
    size = min(len(nodes), max(min_candidates, int(math.ceil(len(nodes) * ratio))))
    ranked = sorted(nodes, key=lambda node: (-scores.get(node, 0.0), node))
    return ranked[:size]


def sample_rr_sets(adjacency, probability, rr_count, rng):
    rr_sets = []
    n = len(adjacency)
    for _ in range(rr_count):
        target = rng.randrange(n)
        seen = {target}
        queue = deque([target])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor not in seen and rng.random() < probability:
                    seen.add(neighbor)
                    queue.append(neighbor)
        rr_sets.append(seen)
    return rr_sets


def rr_greedy(candidate_indices, rr_sets, seed_budget):
    candidate_set = set(candidate_indices)
    node_to_rr = defaultdict(list)
    for rr_idx, rr_set in enumerate(rr_sets):
        for node_idx in rr_set:
            if node_idx in candidate_set:
                node_to_rr[node_idx].append(rr_idx)

    counts = {node: len(node_to_rr.get(node, [])) for node in candidate_indices}
    heap = [(-count, node) for node, count in counts.items()]
    heapq.heapify(heap)
    covered = [False] * len(rr_sets)
    selected = []
    covered_count = 0

    while heap and len(selected) < seed_budget:
        neg_gain, node = heapq.heappop(heap)
        stale_gain = -neg_gain
        true_gain = sum(1 for rr_idx in node_to_rr.get(node, []) if not covered[rr_idx])
        if true_gain != stale_gain:
            heapq.heappush(heap, (-true_gain, node))
            continue
        selected.append(node)
        for rr_idx in node_to_rr.get(node, []):
            if not covered[rr_idx]:
                covered[rr_idx] = True
                covered_count += 1

    return selected, covered_count / len(rr_sets) if rr_sets else 0.0


def rr_coverage(seed_indices, rr_sets):
    seed_set = set(seed_indices)
    if not rr_sets:
        return 0.0
    hits = sum(1 for rr_set in rr_sets if rr_set & seed_set)
    return hits / len(rr_sets)


def simulate_sir_once(adjacency, seed_indices, beta, rng):
    seen = set(seed_indices)
    active = list(seed_indices)
    while active:
        next_active = []
        for node in active:
            for neighbor in adjacency[node]:
                if neighbor not in seen and rng.random() < beta:
                    seen.add(neighbor)
                    next_active.append(neighbor)
        active = next_active
    return len(seen)


def sir_spread(adjacency, seed_indices, beta, simulations, seed):
    rng = random.Random(seed)
    return sum(simulate_sir_once(adjacency, seed_indices, beta, rng) for _ in range(simulations)) / simulations


def sir_celf(candidate_indices, adjacency, beta, seed_budget, simulations, base_seed):
    selected = []
    selected_set = set()
    heap = []
    for node in candidate_indices:
        gain = sir_spread(adjacency, [node], beta, simulations, base_seed + node)
        heapq.heappush(heap, (-gain, node, 0))

    current_spread = 0.0
    while heap and len(selected) < seed_budget:
        neg_gain, node, last_updated = heapq.heappop(heap)
        if node in selected_set:
            continue
        if last_updated == len(selected):
            selected.append(node)
            selected_set.add(node)
            current_spread += -neg_gain
            continue
        combined = selected + [node]
        spread = sir_spread(adjacency, combined, beta, simulations, base_seed + 100000 + node)
        gain = spread - current_spread
        heapq.heappush(heap, (-gain, node, len(selected)))
    return selected, current_spread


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
    metrics.extend(KHCORE_METRICS)
    metrics.extend(FCORE_METRICS)
    metrics.extend(COHESIVE_METRICS)
    return metrics


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "model",
        "parameter",
        "seed_budget",
        "candidate_ratio",
        "family",
        "metric",
        "candidate_count",
        "selected_nodes",
        "select_spread",
        "eval_spread",
        "runtime_sec",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["dataset"],
            row["model"],
            row["parameter"],
            row["seed_budget"],
            row["candidate_ratio"],
            row["family"],
        )
        grouped[key].append(row)

    summary_rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        best = max(values, key=lambda row: (float(row["select_spread"]), float(row["eval_spread"])))
        summary_rows.append(
            {
                "dataset": key[0],
                "model": key[1],
                "parameter": key[2],
                "seed_budget": key[3],
                "candidate_ratio": key[4],
                "family": key[5],
                "selected_metric": best["metric"],
                "candidate_count": best["candidate_count"],
                "select_spread": best["select_spread"],
                "eval_spread": best["eval_spread"],
                "runtime_sec": best["runtime_sec"],
            }
        )
    return summary_rows


def write_summary(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "model",
        "parameter",
        "seed_budget",
        "candidate_ratio",
        "family",
        "selected_metric",
        "candidate_count",
        "select_spread",
        "eval_spread",
        "runtime_sec",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_ic_setting(args, dataset, nodes, adjacency, probability, seed_budget, candidate_ratio, metrics, include_full_graph):
    n = len(nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    rng_select = random.Random(args.base_seed)
    rng_eval = random.Random(args.base_seed + 9999)
    select_rr = sample_rr_sets(adjacency, probability, args.rr_select, rng_select)
    eval_rr = sample_rr_sets(adjacency, probability, args.rr_eval, rng_eval)
    rows = []

    for metric_name in metrics:
        scores = load_scores(metric_name, dataset, nodes, adjacency, args.metric_root, args.skip_missing_metrics)
        if scores is None:
            continue
        start = time.perf_counter()
        pool = candidate_pool(nodes, scores, candidate_ratio, args.min_candidates)
        selected_idx, select_fraction = rr_greedy([node_to_idx[node] for node in pool], select_rr, seed_budget)
        eval_fraction = rr_coverage(selected_idx, eval_rr)
        runtime = time.perf_counter() - start
        rows.append(
            {
                "dataset": dataset,
                "model": "IC",
                "parameter": probability,
                "seed_budget": seed_budget,
                "candidate_ratio": candidate_ratio,
                "family": metric_family(metric_name),
                "metric": metric_name,
                "candidate_count": len(pool),
                "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
                "select_spread": n * select_fraction,
                "eval_spread": n * eval_fraction,
                "runtime_sec": runtime,
            }
        )

    for repeat in range(args.random_repeats):
        start = time.perf_counter()
        pool_size = min(n, max(args.min_candidates, int(math.ceil(n * candidate_ratio))))
        pool_idx = random.Random(args.base_seed + repeat).sample(range(n), pool_size)
        selected_idx, select_fraction = rr_greedy(pool_idx, select_rr, seed_budget)
        eval_fraction = rr_coverage(selected_idx, eval_rr)
        runtime = time.perf_counter() - start
        rows.append(
            {
                "dataset": dataset,
                "model": "IC",
                "parameter": probability,
                "seed_budget": seed_budget,
                "candidate_ratio": candidate_ratio,
                "family": "random",
                "metric": f"random_{repeat}",
                "candidate_count": pool_size,
                "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
                "select_spread": n * select_fraction,
                "eval_spread": n * eval_fraction,
                "runtime_sec": runtime,
            }
        )

    if include_full_graph:
        start = time.perf_counter()
        selected_idx, select_fraction = rr_greedy(list(range(n)), select_rr, seed_budget)
        eval_fraction = rr_coverage(selected_idx, eval_rr)
        runtime = time.perf_counter() - start
        rows.append(
            {
                "dataset": dataset,
                "model": "IC",
                "parameter": probability,
                "seed_budget": seed_budget,
                "candidate_ratio": "all",
                "family": "full_graph",
                "metric": "full_graph",
                "candidate_count": n,
                "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
                "select_spread": n * select_fraction,
                "eval_spread": n * eval_fraction,
                "runtime_sec": runtime,
            }
        )
    return rows


def run_sir_setting(args, dataset, nodes, adjacency, beta, seed_budget, candidate_ratio, metrics, include_full_graph):
    n = len(nodes)
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    rows = []
    for metric_name in metrics:
        scores = load_scores(metric_name, dataset, nodes, adjacency, args.metric_root, args.skip_missing_metrics)
        if scores is None:
            continue
        start = time.perf_counter()
        pool = candidate_pool(nodes, scores, candidate_ratio, args.min_candidates)
        selected_idx, select_spread = sir_celf(
            [node_to_idx[node] for node in pool],
            adjacency,
            beta,
            seed_budget,
            args.mc_select,
            args.base_seed,
        )
        eval_spread = sir_spread(adjacency, selected_idx, beta, args.mc_eval, args.base_seed + 9999)
        runtime = time.perf_counter() - start
        rows.append(
            {
                "dataset": dataset,
                "model": "SIR",
                "parameter": beta,
                "seed_budget": seed_budget,
                "candidate_ratio": candidate_ratio,
                "family": metric_family(metric_name),
                "metric": metric_name,
                "candidate_count": len(pool),
                "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
                "select_spread": select_spread,
                "eval_spread": eval_spread,
                "runtime_sec": runtime,
            }
        )
    if include_full_graph:
        start = time.perf_counter()
        selected_idx, select_spread = sir_celf(
            list(range(n)),
            adjacency,
            beta,
            seed_budget,
            args.mc_select,
            args.base_seed,
        )
        eval_spread = sir_spread(adjacency, selected_idx, beta, args.mc_eval, args.base_seed + 9999)
        runtime = time.perf_counter() - start
        rows.append(
            {
                "dataset": dataset,
                "model": "SIR",
                "parameter": beta,
                "seed_budget": seed_budget,
                "candidate_ratio": "all",
                "family": "full_graph",
                "metric": "full_graph",
                "candidate_count": n,
                "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
                "select_spread": select_spread,
                "eval_spread": eval_spread,
                "runtime_sec": runtime,
            }
        )
    return rows


def main():
    args = parse_args()
    args.output_dir = rerun_directory(args.output_dir)
    if args.smoke:
        args.seed_budgets = args.seed_budgets[:1]
        args.candidate_ratios = args.candidate_ratios[:1]
        args.rr_select = min(args.rr_select, 25)
        args.rr_eval = min(args.rr_eval, 50)
        args.mc_select = min(args.mc_select, 20)
        args.mc_eval = min(args.mc_eval, 50)
        args.random_repeats = min(args.random_repeats, 1)

    metrics = all_metrics(args)
    detail_rows = []
    for dataset in args.datasets:
        graph_path = args.data_dir / f"{dataset}.txt"
        nodes, adjacency = load_graph(graph_path)
        for model in args.models:
            parameters = args.ic_probs if model == "IC" else args.sir_betas
            for parameter in parameters:
                for seed_budget in args.seed_budgets:
                    for ratio_index, candidate_ratio in enumerate(args.candidate_ratios):
                        include_full_graph = (
                            ratio_index == 0
                            and (
                                args.full_graph_baseline == "always"
                                or (args.full_graph_baseline == "auto" and len(nodes) <= args.full_celf_max_n)
                            )
                        )
                        if model == "IC":
                            rows = run_ic_setting(
                                args,
                                dataset,
                                nodes,
                                adjacency,
                                parameter,
                                seed_budget,
                                candidate_ratio,
                                metrics,
                                include_full_graph,
                            )
                        else:
                            rows = run_sir_setting(
                                args,
                                dataset,
                                nodes,
                                adjacency,
                                parameter,
                                seed_budget,
                                candidate_ratio,
                                metrics,
                                include_full_graph,
                            )
                        detail_rows.extend(rows)
                        print(
                            f"finished {dataset} {model}={parameter} b={seed_budget} ratio={candidate_ratio}",
                            flush=True,
                        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "detail.csv", detail_rows)
    write_summary(args.output_dir / "summary_by_family.csv", summarize(detail_rows))
    print(f"Wrote {args.output_dir / 'detail.csv'}")
    print(f"Wrote {args.output_dir / 'summary_by_family.csv'}")


if __name__ == "__main__":
    main()
