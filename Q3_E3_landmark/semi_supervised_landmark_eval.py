#!/usr/bin/env python3
"""Semi-supervised configuration selection for Q3_E3 shortest-path landmarks."""

import argparse
import math
import random
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))
from experiment_output import rerun_directory

from metric_catalog import COHESIVE_METRICS, DATASETS, FCORE_METRICS, KHCORE_METRICS

FAMILY_METRICS = {
    "khcore": KHCORE_METRICS,
    "fcore": FCORE_METRICS,
}
FIXED_METRICS = COHESIVE_METRICS
ALL_METRICS = KHCORE_METRICS + FCORE_METRICS + COHESIVE_METRICS
LANDMARK_BUDGETS = [5, 10, 20, 50, 100]
TIE_SEEDS = list(range(10))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select landmark metrics using sampled node-pair distances and evaluate on held-out pairs."
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-dir", type=Path, default=ROOT / "metric")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reruns" / "landmarks")
    parser.add_argument("--train-pairs", type=int, default=5000)
    parser.add_argument("--eval-pairs", type=int, default=50000)
    parser.add_argument("--pair-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--budgets", nargs="+", type=int, default=LANDMARK_BUDGETS)
    parser.add_argument("--tie-seeds", nargs="+", type=int, default=TIE_SEEDS)
    parser.add_argument("--landmark-distance-chunk", type=int, default=512)
    return parser.parse_args()


def read_graph(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing graph file: {path}")
    original_nodes = set()
    edges = []
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue
            original_nodes.add(u)
            original_nodes.add(v)
            edges.append((u, v))

    node_ids = sorted(original_nodes)
    node_to_idx = {node: idx for idx, node in enumerate(node_ids)}
    adj = [[] for _ in node_ids]
    row = []
    col = []
    seen_edges = set()
    for u_orig, v_orig in edges:
        u = node_to_idx[u_orig]
        v = node_to_idx[v_orig]
        if u > v:
            u, v = v, u
        if (u, v) in seen_edges:
            continue
        seen_edges.add((u, v))
        adj[u].append(v)
        adj[v].append(u)
        row.extend([u, v])
        col.extend([v, u])

    data = np.ones(len(row), dtype=np.int8)
    graph = csr_matrix((data, (row, col)), shape=(len(node_ids), len(node_ids)))
    return node_ids, node_to_idx, adj, graph


def connected_components(adj):
    seen = [False] * len(adj)
    components = []
    for start in range(len(adj)):
        if seen[start]:
            continue
        queue = deque([start])
        seen[start] = True
        component = []
        while queue:
            node = queue.popleft()
            component.append(node)
            for nbr in adj[node]:
                if not seen[nbr]:
                    seen[nbr] = True
                    queue.append(nbr)
        if len(component) >= 2:
            components.append(component)
    return components


def sample_reachable_pairs(components, n_pairs: int, seed: int):
    rng = random.Random(seed)
    weights = [len(component) * (len(component) - 1) // 2 for component in components]
    total_pairs = sum(weights)
    if total_pairs == 0:
        raise ValueError("Graph has no reachable node pairs")
    target = min(n_pairs, total_pairs)
    sampled = set()
    attempts = 0
    while len(sampled) < target:
        component = rng.choices(components, weights=weights, k=1)[0]
        u, v = rng.sample(component, 2)
        if u > v:
            u, v = v, u
        sampled.add((u, v))
        attempts += 1
        if attempts > target * 50 and len(sampled) < target:
            raise RuntimeError(f"Unable to sample {target} unique reachable pairs")
    pairs = np.array(sorted(sampled), dtype=np.int32)
    return pairs[:, 0], pairs[:, 1]


def bidirectional_distance(adj, source: int, target: int) -> int:
    if source == target:
        return 0
    front = {source}
    back = {target}
    dist_front = {source: 0}
    dist_back = {target: 0}

    while front and back:
        if len(front) > len(back):
            front, back = back, front
            dist_front, dist_back = dist_back, dist_front
        next_front = set()
        for node in front:
            next_dist = dist_front[node] + 1
            for nbr in adj[node]:
                if nbr in dist_front:
                    continue
                if nbr in dist_back:
                    return next_dist + dist_back[nbr]
                dist_front[nbr] = next_dist
                next_front.add(nbr)
        front = next_front
    return math.inf


def pair_distances(adj, pair_u, pair_v):
    distances = np.empty(len(pair_u), dtype=np.float32)
    for idx, (u, v) in enumerate(zip(pair_u, pair_v)):
        distances[idx] = bidirectional_distance(adj, int(u), int(v))
    return distances


def load_metric_scores(metric_dir: Path, dataset: str, metric: str, node_to_idx):
    path = metric_dir / dataset / f"{metric}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing metric file: {path}")
    scores = []
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            node_raw, score_raw = line.split()[:2]
            node = int(node_raw)
            if node in node_to_idx:
                scores.append((node_to_idx[node], float(score_raw)))
    if not scores:
        raise ValueError(f"Metric file has no graph nodes: {path}")
    return scores


def top_landmarks(metric_scores, budgets, tie_seed):
    shuffled = list(metric_scores)
    rng = random.Random(tie_seed)
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda item: item[1], reverse=True)
    return {budget: [node for node, _ in shuffled[:budget]] for budget in budgets}


def build_landmark_sets(metric_cache, budgets, tie_seeds):
    landmark_sets = {}
    unique_landmarks = set()
    for metric, scores in metric_cache.items():
        landmark_sets[metric] = {}
        for tie_seed in tie_seeds:
            by_budget = top_landmarks(scores, budgets, tie_seed)
            landmark_sets[metric][tie_seed] = by_budget
            for landmarks in by_budget.values():
                unique_landmarks.update(landmarks)
    return landmark_sets, sorted(unique_landmarks)


def landmark_distance_matrix(graph, unique_landmarks, chunk_size):
    landmark_to_row = {node: row for row, node in enumerate(unique_landmarks)}
    distances = np.empty((len(unique_landmarks), graph.shape[0]), dtype=np.float32)
    for start in range(0, len(unique_landmarks), chunk_size):
        chunk = unique_landmarks[start : start + chunk_size]
        chunk_dist = shortest_path(
            graph,
            directed=False,
            unweighted=True,
            indices=chunk,
        )
        distances[start : start + len(chunk)] = chunk_dist.astype(np.float32, copy=False)
    return distances, landmark_to_row


def landmark_error(landmark_distances, landmark_to_row, landmarks, pair_u, pair_v, true_dist):
    rows = np.array([landmark_to_row[node] for node in landmarks], dtype=np.int32)
    dist_u = landmark_distances[rows][:, pair_u]
    dist_v = landmark_distances[rows][:, pair_v]
    finite = np.isfinite(dist_u) & np.isfinite(dist_v)
    lower_candidates = np.where(finite, np.abs(dist_u - dist_v), -np.inf)
    upper_candidates = np.where(finite, dist_u + dist_v, np.inf)
    lower = lower_candidates.max(axis=0)
    upper = upper_candidates.min(axis=0)
    valid = np.isfinite(upper) & np.isfinite(true_dist) & (true_dist > 0)
    if not np.any(valid):
        return float("nan"), 0
    estimate = (lower[valid] + upper[valid]) / 2.0
    error = np.abs(estimate - true_dist[valid]) / true_dist[valid]
    return float(np.mean(error)), int(np.sum(valid))


def best_metric(metric_errors: dict[str, float], candidates: list[str]):
    values = [(metric, metric_errors[metric]) for metric in candidates]
    values = [(metric, value) for metric, value in values if not math.isnan(value)]
    if not values:
        return candidates[0], float("nan")
    return min(values, key=lambda item: (item[1], item[0]))


def heldout_pairs(components, n_eval, n_train, budgets, seeds):
    """Remove the union of all tuning pairs from the shared evaluation sample."""
    u, v = sample_reachable_pairs(components, n_eval, seed=1000003)
    tuning = set()
    for budget in budgets:
        for seed in seeds:
            a, b = sample_reachable_pairs(components, n_train, seed=seed * 1009 + budget * 9176 + 17)
            tuning.update(zip(a, b))
    keep = np.array([pair not in tuning for pair in zip(u, v)], dtype=bool)
    if not keep.any():
        raise ValueError("No disjoint evaluation pairs remain")
    return u[keep], v[keep]


def evaluate_dataset(dataset: str, args):
    node_ids, node_to_idx, adj, graph = read_graph(args.data_dir / f"{dataset}.txt")
    components = connected_components(adj)
    metric_cache = {
        metric: load_metric_scores(args.metric_dir, dataset, metric, node_to_idx)
        for metric in ALL_METRICS
    }
    landmark_sets, unique_landmarks = build_landmark_sets(metric_cache, args.budgets, args.tie_seeds)
    landmark_distances, landmark_to_row = landmark_distance_matrix(
        graph,
        unique_landmarks,
        args.landmark_distance_chunk,
    )

    eval_u, eval_v = heldout_pairs(components, args.eval_pairs, args.train_pairs, args.budgets, args.pair_seeds)
    eval_true = pair_distances(adj, eval_u, eval_v)

    test_detail_rows = []
    eval_mean_by_budget_metric = defaultdict(dict)
    for budget in args.budgets:
        for metric in ALL_METRICS:
            tie_errors = []
            for tie_seed in args.tie_seeds:
                error, valid_pairs = landmark_error(
                    landmark_distances,
                    landmark_to_row,
                    landmark_sets[metric][tie_seed][budget],
                    eval_u,
                    eval_v,
                    eval_true,
                )
                tie_errors.append(error)
                test_detail_rows.append(
                    {
                        "dataset": dataset,
                        "budget": budget,
                        "metric": metric,
                        "tie_seed": tie_seed,
                        "num_eval_pairs": len(eval_u),
                        "valid_eval_pairs": valid_pairs,
                        "error": error,
                    }
                )
            eval_mean_by_budget_metric[budget][metric] = float(np.nanmean(tie_errors))

    train_detail_rows = []
    selection_rows = []
    summary_acc = {
        "trussness": [],
        "cliqueness": [],
        "kh_ss": [],
        "kh_oracle": [],
        "kf_ss": [],
        "kf_oracle": [],
    }
    for budget in args.budgets:
        summary_acc["trussness"].append(eval_mean_by_budget_metric[budget]["trussness"])
        summary_acc["cliqueness"].append(eval_mean_by_budget_metric[budget]["cliqueness"])

        oracle = {
            family: best_metric(eval_mean_by_budget_metric[budget], candidates)
            for family, candidates in FAMILY_METRICS.items()
        }
        summary_acc["kh_oracle"].append(oracle["khcore"][1])
        summary_acc["kf_oracle"].append(oracle["fcore"][1])

        for pair_seed in args.pair_seeds:
            train_u, train_v = sample_reachable_pairs(
                components,
                args.train_pairs,
                seed=pair_seed * 1009 + budget * 9176 + 17,
            )
            train_true = pair_distances(adj, train_u, train_v)
            train_mean_by_metric = {}
            for metric in ALL_METRICS:
                tie_errors = []
                for tie_seed in args.tie_seeds:
                    error, valid_pairs = landmark_error(
                        landmark_distances,
                        landmark_to_row,
                        landmark_sets[metric][tie_seed][budget],
                        train_u,
                        train_v,
                        train_true,
                    )
                    tie_errors.append(error)
                    train_detail_rows.append(
                        {
                            "dataset": dataset,
                            "budget": budget,
                            "pair_seed": pair_seed,
                            "metric": metric,
                            "tie_seed": tie_seed,
                            "num_train_pairs": len(train_u),
                            "valid_train_pairs": valid_pairs,
                            "error": error,
                        }
                    )
                train_mean_by_metric[metric] = float(np.nanmean(tie_errors))

            for family, candidates in FAMILY_METRICS.items():
                selected_metric, selected_train_error = best_metric(train_mean_by_metric, candidates)
                selected_test_error = eval_mean_by_budget_metric[budget][selected_metric]
                oracle_metric, oracle_test_error = oracle[family]
                prefix = "kh" if family == "khcore" else "kf"
                summary_acc[f"{prefix}_ss"].append(selected_test_error)
                selection_rows.append(
                    {
                        "dataset": dataset,
                        "budget": budget,
                        "pair_seed": pair_seed,
                        "family": family,
                        "selected_metric": selected_metric,
                        "selected_train_error": selected_train_error,
                        "selected_test_error": selected_test_error,
                        "oracle_metric": oracle_metric,
                        "oracle_test_error": oracle_test_error,
                    }
                )

    summary_row = {
        "dataset": dataset,
        "num_nodes": len(node_ids),
        "num_train_pairs": args.train_pairs,
        "num_eval_pairs": len(eval_u),
        "num_pair_seeds": len(args.pair_seeds),
        "trussness_error": float(np.nanmean(summary_acc["trussness"])),
        "cliqueness_error": float(np.nanmean(summary_acc["cliqueness"])),
        "kh_ss_error": float(np.nanmean(summary_acc["kh_ss"])),
        "kh_oracle_error": float(np.nanmean(summary_acc["kh_oracle"])),
        "kf_ss_error": float(np.nanmean(summary_acc["kf_ss"])),
        "kf_oracle_error": float(np.nanmean(summary_acc["kf_oracle"])),
    }
    return train_detail_rows, test_detail_rows, selection_rows, summary_row


def main() -> int:
    args = parse_args()
    args.output_dir = rerun_directory(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    test_rows = []
    selection_rows = []
    summary_rows = []
    for dataset in args.datasets:
        print(f"{dataset} start", flush=True)
        train_detail, test_detail, selection_summary, summary = evaluate_dataset(dataset, args)
        train_rows.extend(train_detail)
        test_rows.extend(test_detail)
        selection_rows.extend(selection_summary)
        summary_rows.append(summary)
        print(f"{dataset} done", flush=True)

    summary_by_dataset = pd.DataFrame(summary_rows)
    overall_columns = [
        ("k-truss", "trussness_error"),
        ("k-clique", "cliqueness_error"),
        ("(k,h)-SS", "kh_ss_error"),
        ("(k,h)-Oracle", "kh_oracle_error"),
        ("(k,f)-SS", "kf_ss_error"),
        ("(k,f)-Oracle", "kf_oracle_error"),
    ]
    overall_rows = []
    for method, column in overall_columns:
        values = summary_by_dataset[column]
        overall_rows.append(
            {
                "method": method,
                "mean_error": float(values.mean()),
                "std_dataset_error": float(values.std(ddof=0)),
                "n_datasets": int(values.shape[0]),
            }
        )

    pd.DataFrame(train_rows).to_csv(args.output_dir / "train_detail.csv", index=False)
    pd.DataFrame(test_rows).to_csv(args.output_dir / "test_detail.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(args.output_dir / "selection_summary.csv", index=False)
    summary_by_dataset.to_csv(args.output_dir / "summary_by_dataset.csv", index=False)
    summary_overall = pd.DataFrame(overall_rows)
    summary_overall.to_csv(args.output_dir / "summary_overall.csv", index=False)
    print(summary_overall.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
