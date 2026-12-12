#!/usr/bin/env python3
"""Local DDF perturbation analysis for the Q3 semi-supervised results."""

from __future__ import annotations

import argparse
import csv
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))
sys.path.append(str(ROOT / "Q3_E1_influence"))
sys.path.append(str(ROOT / "Q3_E2_dense_subgraph"))
sys.path.append(str(ROOT / "Q3_E3_landmark"))

import pipeline_im as pim  # noqa: E402
import pipeline_im_autotune as pauto  # noqa: E402
import heldout_tiebreak_ss_eval as heldout  # noqa: E402
import semi_supervised_landmark_eval as landmark  # noqa: E402
from metric_catalog import DATASETS, FCORE_METRICS, is_fcore_metric  # noqa: E402


VARIANT_FACTORS = {
    "minus5": 0.95,
    "selected": 1.0,
    "plus5": 1.05,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate +/-5% DDF perturbations around selected Q3 f-core metrics.")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "results")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-root", type=Path, default=ROOT / "metric")
    parser.add_argument("--khcore-threads", type=int, default=16)
    parser.add_argument("--skip-e1-pipeline", action="store_true")
    parser.add_argument("--skip-e3-landmark", action="store_true")
    return parser.parse_args()


def metric_param(metric_name: str) -> tuple[str, float]:
    kind, raw = metric_name.split("_", 1)
    return kind, float(raw)


def fmt_param(value: float) -> str:
    text = f"{value:.6g}"
    if "e" in text or "E" in text:
        text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text


def metric_variant(metric_name: str, factor: float) -> str:
    if factor == 1.0:
        return metric_name
    kind, param = metric_param(metric_name)
    return f"{kind}_{fmt_param(param * factor)}"


def variants_for(metric_name: str) -> dict[str, str]:
    if not is_fcore_metric(metric_name):
        raise ValueError(f"Expected f-core metric, got {metric_name}")
    return {variant: metric_variant(metric_name, factor) for variant, factor in VARIANT_FACTORS.items()}


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_node_value_file(path: Path, delimiter=None, skip_header=False) -> dict[int, float]:
    rows = path.read_text().splitlines()
    if skip_header:
        rows = rows[1:]
    values = {}
    for raw in rows:
        line = raw.strip()
        if not line:
            continue
        parts = line.split(delimiter) if delimiter else line.split()
        if len(parts) < 2:
            continue
        try:
            values[int(parts[0])] = float(parts[1])
        except ValueError:
            continue
    return values


def load_metric_scores(path: Path) -> dict[int, float]:
    if not path.exists():
        raise FileNotFoundError(path)
    return read_node_value_file(path)


def run_get_metric(input_path: Path, dataset_key: str, output_root: Path, metric_name: str, args) -> Path:
    metric_path = output_root / dataset_key / f"{metric_name}.txt"
    if metric_path.exists():
        return metric_path
    output_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "get_metric.py"),
        "--input",
        str(input_path),
        "--dataset",
        dataset_key,
        "--output-root",
        str(output_root),
        "--bin-dir",
        str(args.output_dir / "generated_bin"),
        "--build-dir",
        str(args.output_dir / "build_get_metric"),
        "--khcore-threads",
        str(args.khcore_threads),
        "--metrics",
        metric_name,
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    return metric_path


def real_metric_path(dataset: str, metric_name: str, args) -> Path:
    generated = args.output_dir / "generated_metrics" / "real" / dataset / f"{metric_name}.txt"
    if generated.exists():
        return generated
    return args.metric_root / dataset / f"{metric_name}.txt"


def ensure_real_metric(dataset: str, metric_name: str, args) -> Path:
    if metric_name in FCORE_METRICS:
        return args.metric_root / dataset / f"{metric_name}.txt"
    return run_get_metric(
        args.data_dir / f"{dataset}.txt",
        dataset,
        args.output_dir / "generated_metrics" / "real",
        metric_name,
        args,
    )


def normalized(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    lo = float(np.min(values))
    hi = float(np.max(values))
    if math.isclose(lo, hi):
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def structural_metrics(base_scores: dict[int, float], variant_scores: dict[int, float]) -> dict[str, float]:
    nodes = sorted(set(base_scores) | set(variant_scores))
    if not nodes:
        return {
            "rank_spearman": float("nan"),
            "top1_jaccard": float("nan"),
            "top5_jaccard": float("nan"),
            "top10_jaccard": float("nan"),
            "ks_stat": float("nan"),
            "unique_rel_change": float("nan"),
        }
    base = np.array([base_scores.get(node, 0.0) for node in nodes], dtype=float)
    variant = np.array([variant_scores.get(node, 0.0) for node in nodes], dtype=float)
    rank = float(spearmanr(base, variant).correlation) if len(nodes) >= 2 else float("nan")
    if math.isnan(rank):
        rank = 1.0 if np.all(base == variant) else float("nan")

    def top_jaccard(frac: float) -> float:
        k = max(1, int(math.ceil(len(nodes) * frac)))
        base_top = set(sorted(nodes, key=lambda node: (-base_scores.get(node, 0.0), node))[:k])
        var_top = set(sorted(nodes, key=lambda node: (-variant_scores.get(node, 0.0), node))[:k])
        return len(base_top & var_top) / len(base_top | var_top)

    base_unique = len(set(base.tolist()))
    variant_unique = len(set(variant.tolist()))
    return {
        "rank_spearman": rank,
        "top1_jaccard": top_jaccard(0.01),
        "top5_jaccard": top_jaccard(0.05),
        "top10_jaccard": top_jaccard(0.10),
        "ks_stat": float(ks_2samp(normalized(base), normalized(variant)).statistic),
        "unique_rel_change": (variant_unique - base_unique) / base_unique if base_unique else 0.0,
    }


def add_structural_rows(rows: list[dict], table: str, instance: str, selected_metric: str, selected_path: Path, variants: dict[str, Path]) -> None:
    base_scores = load_metric_scores(selected_path)
    for variant_name, variant_path in variants.items():
        if variant_name == "selected":
            continue
        stats = structural_metrics(base_scores, load_metric_scores(variant_path))
        rows.append(
            {
                "table": table,
                "instance": instance,
                "selected_metric": selected_metric,
                "variant": variant_name,
                "variant_metric": variant_path.stem,
                **stats,
            }
        )


def simulation_file(sim_root: Path, model: str, dataset: str, p_value: str) -> Path:
    nested = sim_root / f"{model}_simu" / dataset / f"{p_value}.txt"
    if nested.exists():
        return nested
    return sim_root / f"{model}_simu" / f"{dataset}_{p_value}.txt"


def correlation_score(labels: dict[int, float], scores: dict[int, float]) -> float:
    nodes = sorted(labels)
    y = np.array([labels[node] for node in nodes], dtype=float)
    x = np.array([scores.get(node, 0.0) for node in nodes], dtype=float)
    if len(nodes) < 2 or np.all(y == y[0]) or np.all(x == x[0]):
        return float("nan")
    return float(spearmanr(y, x).correlation)


def run_e1_influence(args, downstream_rows: list[dict], structural_rows: list[dict]) -> None:
    detail = pd.read_csv(ROOT / "Q3_E1_influence" / "semi_supervised_results_q3e1_revision" / "detail.csv")
    detail = detail[
        (detail["model"] == "IC")
        & (detail["selection_scope"] == "setting")
        & (detail["train_ratio"].astype(float) == 0.05)
    ]
    for _, row in detail.iterrows():
        dataset = str(row["dataset"])
        selected_metric = str(row["fcore_metric"])
        variant_names = variants_for(selected_metric)
        variant_paths = {}
        for variant_metric in set(variant_names.values()):
            variant_paths[variant_metric] = ensure_real_metric(dataset, variant_metric, args)

        selected_path = real_metric_path(dataset, selected_metric, args)
        labels = read_node_value_file(
            simulation_file(ROOT / "Q3_E1_influence", "IC", dataset, f"{float(row['p']):.2f}"),
            delimiter=",",
            skip_header=True,
        )
        # Keep the simulation file order used by semi_supervised_eval.py.
        train = set(np.random.default_rng(int(row["seed"])).choice(
            len(labels), size=int(row["num_train"]), replace=False))
        labels = {u: score for i, (u, score) in enumerate(labels.items()) if i not in train}
        best_competitor = max(
            float(row["khcore_heldout_spearman"]),
            float(row["trussness_heldout_spearman"]),
            float(row["cliqueness_heldout_spearman"]),
        )
        instance = f"{dataset}|p={float(row['p']):.2f}|seed={int(row['seed'])}"
        for variant, metric_name in variant_names.items():
            score = correlation_score(labels, load_metric_scores(variant_paths[metric_name]))
            downstream_rows.append(
                {
                    "table": "influence_ic",
                    "instance": instance,
                    "row_group": dataset,
                    "variant": variant,
                    "selected_metric": selected_metric,
                    "variant_metric": metric_name,
                    "score": score,
                    "higher_is_better": True,
                    "best_competitor_score": best_competitor,
                }
            )
        add_structural_rows(
            structural_rows,
            "influence_ic",
            instance,
            selected_metric,
            selected_path,
            {variant: variant_paths[metric] for variant, metric in variant_names.items()},
        )


def load_scores_from_path(metric_path: Path, nodes: list[int]) -> dict[int, float]:
    loaded = load_metric_scores(metric_path)
    return {node: loaded.get(node, 0.0) for node in nodes}


def run_e1_pipeline(args, downstream_rows: list[dict], structural_rows: list[dict]) -> None:
    root = ROOT / "Q3_E1_influence" / "pipeline_im_results" / "ic10_pipeline_ratio020025030_kgrid_multiseed5_rr2000_5000_20000"
    for seed_budget in [5, 10, 20]:
        run_dir = root / f"k{seed_budget}_ratio030"
        selection = pd.read_csv(run_dir / "selection_detail.csv")
        selection = selection[selection["method"] == "fcore_auto"]
        eval_detail = pd.read_csv(run_dir / "eval_detail.csv")
        eval_by_key = {
            (r.dataset, float(r.parameter), int(r.base_seed), r.method): float(r.eval_spread)
            for r in eval_detail.itertuples(index=False)
        }
        graph_cache = {}
        rr_cache = {}
        for _, row in selection.iterrows():
            dataset = str(row["dataset"])
            probability = float(row["parameter"])
            base_seed = int(row["base_seed"])
            selected_metric = str(row["selected_metric"])
            variant_names = variants_for(selected_metric)
            for variant_metric in set(variant_names.values()):
                ensure_real_metric(dataset, variant_metric, args)

            if dataset not in graph_cache:
                nodes, adjacency = pim.load_graph(args.data_dir / f"{dataset}.txt")
                graph_cache[dataset] = (nodes, adjacency, {node: idx for idx, node in enumerate(nodes)})
            nodes, adjacency, node_to_idx = graph_cache[dataset]
            rr_key = (dataset, probability, base_seed)
            if rr_key not in rr_cache:
                rr_cache[rr_key] = (
                    pim.sample_rr_sets(adjacency, probability, 2000, random.Random(base_seed)),
                    pim.sample_rr_sets(adjacency, probability, 5000, random.Random(base_seed + 4242)),
                    pim.sample_rr_sets(adjacency, probability, 20000, random.Random(base_seed + 9999)),
                )
            select_rr, tune_rr, eval_rr = rr_cache[rr_key]
            full_spread = eval_by_key[(dataset, probability, base_seed, "full_graph")]
            competitor_methods = ["trussness", "cliqueness", "khcore_auto", "random"]
            best_competitor = max(
                eval_by_key[(dataset, probability, base_seed, method)] / full_spread
                for method in competitor_methods
            )
            instance = f"{dataset}|p={probability:.2f}|seed_budget={seed_budget}|seed={base_seed}"
            selected_path = real_metric_path(dataset, selected_metric, args)
            variant_paths = {}
            for variant, metric_name in variant_names.items():
                metric_path = real_metric_path(dataset, metric_name, args)
                variant_paths[variant] = metric_path
                scores = {metric_name: load_scores_from_path(metric_path, nodes)}
                result = pauto.evaluate_candidate_metric(
                    metric_name,
                    scores,
                    nodes,
                    node_to_idx,
                    select_rr,
                    tune_rr,
                    eval_rr,
                    seed_budget,
                    0.30,
                    50,
                )
                downstream_rows.append(
                    {
                        "table": "influence_pipeline",
                        "instance": instance,
                        "row_group": f"k={seed_budget}",
                        "variant": variant,
                        "selected_metric": selected_metric,
                        "variant_metric": metric_name,
                        "score": float(result["eval_spread"]) / full_spread,
                        "higher_is_better": True,
                        "best_competitor_score": best_competitor,
                    }
                )
            add_structural_rows(structural_rows, "influence_pipeline", instance, selected_metric, selected_path, variant_paths)


def load_planted_nodes(path: Path) -> set[int]:
    return {int(line.strip()) for line in path.read_text().splitlines() if line.strip()}


def synthetic_metric_path(metric_root: Path, graph_type: str, config: str, graph_index: int, metric: str) -> Path:
    return metric_root / graph_type / config / str(graph_index) / f"{metric}.txt"


def run_e2_planted(args, downstream_rows: list[dict], structural_rows: list[dict]) -> None:
    graph_root = ROOT / "Q3_E2_dense_subgraph" / "generated_graphs_scaled2000"
    metric_root = ROOT / "Q3_E2_dense_subgraph" / "metric_scaled2000"
    generated_root = args.output_dir / "generated_metrics" / "synthetic_scaled2000"
    selection = pd.read_csv(ROOT / "Q3_E2_dense_subgraph" / "semi_supervised_synthetic_scaled2000_results" / "selection_summary.csv")
    selection = selection[selection["family"] == "fcore"]
    setting_summary = pd.read_csv(ROOT / "Q3_E2_dense_subgraph" / "semi_supervised_synthetic_scaled2000_results" / "summary_by_setting.csv")
    setting_summary = {r.config: r for r in setting_summary.itertuples(index=False)}
    for _, row in selection.iterrows():
        graph_type = str(row["graph_type"])
        config = str(row["config"])
        n_total = int(row["n_total"])
        selected_metric = str(row["selected_metric"])
        variant_names = variants_for(selected_metric)
        best_competitor = max(
            float(getattr(setting_summary[config], "trussness_auroc")),
            float(getattr(setting_summary[config], "cliqueness_auroc")),
            float(getattr(setting_summary[config], "kh_ss_auroc")),
        )
        scores_by_variant = defaultdict(list)
        instance = f"{config}"
        for graph_index in range(10, 20):
            graph_path = graph_root / graph_type / config / f"graph_{graph_index}.txt"
            planted = load_planted_nodes(graph_root / graph_type / config / f"planted_nodes_{graph_index}.txt")
            y_true = np.array([1 if node in planted else 0 for node in range(n_total)], dtype=int)
            selected_path = synthetic_metric_path(metric_root, graph_type, config, graph_index, selected_metric)
            variant_paths = {}
            for variant, metric_name in variant_names.items():
                if metric_name == selected_metric:
                    metric_path = selected_path
                else:
                    metric_path = run_get_metric(
                        graph_path,
                        f"{graph_type}/{config}/{graph_index}",
                        generated_root,
                        metric_name,
                        args,
                    )
                variant_paths[variant] = metric_path
                metric_scores = load_metric_scores(metric_path)
                y_score = np.array([metric_scores.get(node, 0.0) for node in range(n_total)], dtype=float)
                scores_by_variant[variant].append(float(roc_auc_score(y_true, y_score)))
            add_structural_rows(
                structural_rows,
                "dense_subgraph_er",
                f"{instance}|graph={graph_index}",
                selected_metric,
                selected_path,
                variant_paths,
            )
        for variant, values in scores_by_variant.items():
            downstream_rows.append(
                {
                    "table": "dense_subgraph_er",
                    "instance": instance,
                    "row_group": config,
                    "variant": variant,
                    "selected_metric": selected_metric,
                    "variant_metric": variant_names[variant],
                    "score": float(np.mean(values)),
                    "higher_is_better": True,
                    "best_competitor_score": best_competitor,
                }
            )


def read_heldout_graph(path: Path) -> tuple[list[int], list[tuple[int, int]]]:
    nodes = set()
    edges = set()
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                nodes.add(u)
                continue
            if u > v:
                u, v = v, u
            nodes.add(u)
            nodes.add(v)
            edges.add((u, v))
    return sorted(nodes), sorted(edges)


def run_e2_heldout(args, downstream_rows: list[dict], structural_rows: list[dict]) -> None:
    selection = pd.read_csv(ROOT / "Q3_E2_dense_subgraph" / "heldout_tiebreak_ss_results" / "selection_detail.csv")
    selection = selection[selection["family"] == "fcore"]
    eval_detail = pd.read_csv(ROOT / "Q3_E2_dense_subgraph" / "heldout_tiebreak_ss_results" / "eval_detail.csv")
    eval_by_key = {
        (r.dataset, int(r.split_seed), float(r.candidate_fraction), r.method): float(r.norm_test_avg_degree)
        for r in eval_detail.itertuples(index=False)
    }
    graph_cache = {}
    split_cache = {}
    metric_cache = {}
    generated_root = args.output_dir / "generated_metrics" / "heldout_train"
    edge_root = args.output_dir / "heldout_train_edges"
    for _, row in selection.iterrows():
        dataset = str(row["dataset"])
        split_seed = int(row["split_seed"])
        fraction = float(row["candidate_fraction"])
        selected_metric = str(row["selected_metric"])
        split_key = f"{dataset}__seed_{split_seed}"
        if dataset not in graph_cache:
            graph_cache[dataset] = read_heldout_graph(args.data_dir / f"{dataset}.txt")
        nodes, edges = graph_cache[dataset]
        if split_key not in split_cache:
            split_seed_value = 42 + heldout.stable_seed(dataset, split_seed, "edge_split")
            train_edges, validation_edges, test_edges = heldout.split_edges(edges, 0.70, 0.10, split_seed_value)
            train_path = edge_root / split_key / "train_edges.txt"
            heldout.write_edge_list(train_path, train_edges)
            split_cache[split_key] = (
                train_path,
                heldout.build_adjacency(nodes, train_edges),
                heldout.build_adjacency(nodes, validation_edges),
                heldout.build_adjacency(nodes, test_edges),
            )
        train_path, train_adj, validation_adj, test_adj = split_cache[split_key]
        variant_names = variants_for(selected_metric)
        variant_paths = {}
        results = {}
        for variant, metric_name in variant_names.items():
            metric_key = (split_key, metric_name)
            if metric_key not in metric_cache:
                if metric_name == selected_metric:
                    metric_path = ROOT / "Q3_E2_dense_subgraph" / "heldout_tiebreak_ss_results" / "train_metrics" / split_key / f"{metric_name}.txt"
                    if not metric_path.exists():
                        metric_path = run_get_metric(train_path, split_key, generated_root, metric_name, args)
                else:
                    metric_path = run_get_metric(train_path, split_key, generated_root, metric_name, args)
                metric_cache[metric_key] = (metric_path, heldout.load_scores(metric_name, metric_path.parent, nodes, train_adj))
            metric_path, scores = metric_cache[metric_key]
            variant_paths[variant] = metric_path
            tie_scores = heldout.make_tie_scores(nodes, metric_name, scores, 42 + heldout.stable_seed(dataset, split_seed, metric_name))
            peel = heldout.degree_tiebreak_peeling(nodes, train_adj, tie_scores)
            output_size = heldout.candidate_count_from_fraction(len(nodes), fraction)
            output = heldout.survivors_at_size(peel["removal_order"], output_size)
            results[variant] = heldout.average_degree(test_adj, output)
        default_norm_base = float(row["test_avg_degree"]) / float(row["norm_test_avg_degree"])
        best_competitor = max(
            eval_by_key[(dataset, split_seed, fraction, method)]
            for method in ["trussness", "cliqueness", "random_mean", "khcore_ss"]
        )
        instance = f"{dataset}|split={split_seed}|ratio={fraction:.2f}"
        for variant, score in results.items():
            downstream_rows.append(
                {
                    "table": "dense_subgraph_pipeline",
                    "instance": instance,
                    "row_group": f"{fraction:.2f}",
                    "variant": variant,
                    "selected_metric": selected_metric,
                    "variant_metric": variant_names[variant],
                    "score": score / default_norm_base if default_norm_base > 0 else 0.0,
                    "higher_is_better": True,
                    "best_competitor_score": best_competitor,
                }
            )
        selected_path = ROOT / "Q3_E2_dense_subgraph" / "heldout_tiebreak_ss_results" / "train_metrics" / split_key / f"{selected_metric}.txt"
        add_structural_rows(structural_rows, "dense_subgraph_pipeline", instance, selected_metric, selected_path, variant_paths)


def run_e3_landmark(args, downstream_rows: list[dict], structural_rows: list[dict]) -> None:
    selection = pd.read_csv(ROOT / "Q3_E3_landmark" / "semi_supervised_landmark_results" / "selection_summary.csv")
    selection = selection[selection["family"] == "fcore"]
    for dataset, dataset_rows in selection.groupby("dataset", sort=True):
        selected_metrics = sorted(set(dataset_rows["selected_metric"]))
        metric_names = sorted({metric_variant(metric, factor) for metric in selected_metrics for factor in VARIANT_FACTORS.values()})
        for metric_name in metric_names:
            ensure_real_metric(dataset, metric_name, args)

        node_ids, node_to_idx, adj, graph = landmark.read_graph(args.data_dir / f"{dataset}.txt")
        components = landmark.connected_components(adj)
        metric_cache = {}
        for metric in metric_names:
            metric_path = real_metric_path(dataset, metric, args)
            metric_cache[metric] = landmark.load_metric_scores(metric_path.parent.parent, dataset, metric, node_to_idx)
        landmark_sets, unique_landmarks = landmark.build_landmark_sets(metric_cache, landmark.LANDMARK_BUDGETS, landmark.TIE_SEEDS)
        landmark_distances, landmark_to_row = landmark.landmark_distance_matrix(graph, unique_landmarks, 512)
        eval_u, eval_v = landmark.heldout_pairs(components, 50000, 5000, landmark.LANDMARK_BUDGETS, range(5))
        eval_true = landmark.pair_distances(adj, eval_u, eval_v)
        eval_error = defaultdict(dict)
        for budget in landmark.LANDMARK_BUDGETS:
            for metric_name in metric_names:
                errors = []
                for tie_seed in landmark.TIE_SEEDS:
                    error, _ = landmark.landmark_error(
                        landmark_distances,
                        landmark_to_row,
                        landmark_sets[metric_name][tie_seed][budget],
                        eval_u,
                        eval_v,
                        eval_true,
                    )
                    errors.append(error)
                eval_error[budget][metric_name] = float(np.nanmean(errors))

        for _, row in dataset_rows.iterrows():
            budget = int(row["budget"])
            pair_seed = int(row["pair_seed"])
            selected_metric = str(row["selected_metric"])
            variant_names = variants_for(selected_metric)
            best_competitor = float("nan")
            instance = f"{dataset}|budget={budget}|pair_seed={pair_seed}"
            for variant, metric_name in variant_names.items():
                downstream_rows.append(
                    {
                        "table": "landmark",
                        "instance": instance,
                        "row_group": dataset,
                        "variant": variant,
                        "selected_metric": selected_metric,
                        "variant_metric": metric_name,
                        "score": eval_error[budget][metric_name],
                        "higher_is_better": False,
                        "best_competitor_score": best_competitor,
                    }
                )
            add_structural_rows(
                structural_rows,
                "landmark",
                instance,
                selected_metric,
                real_metric_path(dataset, selected_metric, args),
                {variant: real_metric_path(dataset, metric, args) for variant, metric in variant_names.items()},
            )


def table_competitors() -> dict[str, float]:
    competitors = {}
    e1 = pd.read_csv(ROOT / "Q3_E1_influence" / "semi_supervised_results_q3e1_revision" / "summary_by_dataset.csv")
    e1 = e1[(e1["model"] == "IC") & (e1["selection_scope"] == "setting")]
    competitors["influence_ic"] = max(
        float(e1["khcore_heldout_spearman_mean"].mean()),
        float(e1["trussness_heldout_spearman_mean"].mean()),
        float(e1["cliqueness_heldout_spearman_mean"].mean()),
    )

    pipe = pd.read_csv(
        ROOT
        / "Q3_E1_influence"
        / "pipeline_im_results"
        / "ic10_pipeline_ratio020025030_kgrid_multiseed5_rr2000_5000_20000"
        / "grid_summary_wide.csv"
    )
    pipe = pipe[(pipe["candidate_ratio"].astype(float) == 0.30) & (pipe["seed_budget"].isin([5, 10, 20]))]
    competitors["influence_pipeline"] = max(
        float(pipe["trussness_mean"].mean()),
        float(pipe["cliqueness_mean"].mean()),
        float(pipe["khcore_auto_mean"].mean()),
    )

    er = pd.read_csv(ROOT / "Q3_E2_dense_subgraph" / "semi_supervised_synthetic_scaled2000_results" / "summary_overall.csv")
    er_comp = er[er["method"].isin(["k-truss", "k-clique", "(k,h)-SS"])]
    competitors["dense_subgraph_er"] = float(er_comp["mean_auroc"].max())

    dsd = pd.read_csv(ROOT / "Q3_E2_dense_subgraph" / "heldout_tiebreak_ss_results" / "eval_detail.csv")
    dsd = dsd[dsd["method"].isin(["trussness", "cliqueness", "khcore_ss"])]
    competitors["dense_subgraph_pipeline"] = float(dsd.groupby("method")["norm_test_avg_degree"].mean().max())

    lm = pd.read_csv(ROOT / "Q3_E3_landmark" / "semi_supervised_landmark_results" / "summary_overall.csv")
    lm_comp = lm[lm["method"].isin(["k-truss", "k-clique", "(k,h)-SS"])]
    competitors["landmark"] = float(lm_comp["mean_error"].min())
    return competitors


def summarize_downstream(rows: list[dict]) -> list[dict]:
    df = pd.DataFrame(rows)
    competitors = table_competitors()
    summary = []
    for table, table_df in df.groupby("table", sort=True):
        higher = bool(table_df["higher_is_better"].iloc[0])
        means = table_df.groupby("variant")["score"].mean().to_dict()
        minus = means.get("minus5", float("nan"))
        selected = means.get("selected", float("nan"))
        plus = means.get("plus5", float("nan"))
        worst = min(minus, selected, plus) if higher else max(minus, selected, plus)
        best_competitor = competitors[table]
        still_best = worst > best_competitor if higher else worst < best_competitor
        summary.append(
            {
                "table": table,
                "higher_is_better": higher,
                "selected_mean": selected,
                "minus5_mean": minus,
                "plus5_mean": plus,
                "worst_local_mean": worst,
                "best_non_fcore_competitor": best_competitor,
                "worst_margin": worst - best_competitor if higher else best_competitor - worst,
                "still_best_under_pm5": still_best,
                "n_instances": int(table_df["instance"].nunique()),
            }
        )
    return summary


def summarize_structural(rows: list[dict]) -> list[dict]:
    df = pd.DataFrame(rows)
    summary = []
    for (table, variant), group in df.groupby(["table", "variant"], sort=True):
        summary.append(
            {
                "table": table,
                "variant": variant,
                "rank_spearman_mean": float(group["rank_spearman"].mean()),
                "top1_jaccard_mean": float(group["top1_jaccard"].mean()),
                "top5_jaccard_mean": float(group["top5_jaccard"].mean()),
                "top10_jaccard_mean": float(group["top10_jaccard"].mean()),
                "ks_stat_mean": float(group["ks_stat"].mean()),
                "unique_rel_change_mean": float(group["unique_rel_change"].mean()),
                "n_instances": int(group["instance"].nunique()),
            }
        )
    return summary


def write_manifest(args, downstream_rows, structural_rows, elapsed):
    manifest = [
        {"key": "variant_factors", "value": "minus5=0.95,selected=1.0,plus5=1.05"},
        {"key": "num_downstream_rows", "value": str(len(downstream_rows))},
        {"key": "num_structural_rows", "value": str(len(structural_rows))},
        {"key": "elapsed_sec", "value": f"{elapsed:.3f}"},
    ]
    write_csv(args.output_dir / "metric_manifest.csv", manifest, ["key", "value"])


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    downstream_rows: list[dict] = []
    structural_rows: list[dict] = []

    run_e1_influence(args, downstream_rows, structural_rows)
    if not args.skip_e1_pipeline:
        run_e1_pipeline(args, downstream_rows, structural_rows)
    run_e2_planted(args, downstream_rows, structural_rows)
    run_e2_heldout(args, downstream_rows, structural_rows)
    if not args.skip_e3_landmark:
        run_e3_landmark(args, downstream_rows, structural_rows)

    downstream_fields = [
        "table",
        "instance",
        "row_group",
        "variant",
        "selected_metric",
        "variant_metric",
        "score",
        "higher_is_better",
        "best_competitor_score",
    ]
    structural_fields = [
        "table",
        "instance",
        "selected_metric",
        "variant",
        "variant_metric",
        "rank_spearman",
        "top1_jaccard",
        "top5_jaccard",
        "top10_jaccard",
        "ks_stat",
        "unique_rel_change",
    ]
    write_csv(args.output_dir / "downstream_detail.csv", downstream_rows, downstream_fields)
    write_csv(
        args.output_dir / "downstream_summary.csv",
        summarize_downstream(downstream_rows),
        [
            "table",
            "higher_is_better",
            "selected_mean",
            "minus5_mean",
            "plus5_mean",
            "worst_local_mean",
            "best_non_fcore_competitor",
            "worst_margin",
            "still_best_under_pm5",
            "n_instances",
        ],
    )
    write_csv(args.output_dir / "structural_detail.csv", structural_rows, structural_fields)
    write_csv(
        args.output_dir / "structural_summary.csv",
        summarize_structural(structural_rows),
        [
            "table",
            "variant",
            "rank_spearman_mean",
            "top1_jaccard_mean",
            "top5_jaccard_mean",
            "top10_jaccard_mean",
            "ks_stat_mean",
            "unique_rel_change_mean",
            "n_instances",
        ],
    )
    write_manifest(args, downstream_rows, structural_rows, time.perf_counter() - start)
    print(pd.read_csv(args.output_dir / "downstream_summary.csv").to_string(index=False))
    print(pd.read_csv(args.output_dir / "structural_summary.csv").to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
