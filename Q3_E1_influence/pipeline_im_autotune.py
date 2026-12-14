#!/usr/bin/env python3
"""Auto-tuned pipeline-level influence maximization evaluation.

This script fixes the influence-maximization pipeline knobs and tunes only the
metric-family hyperparameter with an independent RR validation split.
"""

import argparse
import csv
import math
import random
import shlex
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import stdev

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(SCRIPT_DIR))
sys.path.append(str(ROOT / "scripts"))
from experiment_output import rerun_directory

import pipeline_im as pim  # noqa: E402
from metric_catalog import COHESIVE_METRICS, DATASETS, FCORE_METRICS, KHCORE_METRICS  # noqa: E402


FIXED_BASELINES = ["degree"] + COHESIVE_METRICS
TUNED_FAMILIES = {
    "fcore_auto": FCORE_METRICS,
    "khcore_auto": KHCORE_METRICS,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Auto-tune fcore/khcore metric configurations for the IC influence pipeline."
    )
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--metric-root", type=Path, default=ROOT / "metric")
    parser.add_argument("--output-root", type=Path, default=ROOT / "reruns" / "influence-pipeline")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--ic-probs",
        nargs="+",
        type=float,
        default=[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10],
    )
    parser.add_argument("--seed-budget", type=int, default=3)
    parser.add_argument("--candidate-ratios", nargs="+", type=float, default=[0.20, 0.30, 0.40])
    parser.add_argument("--min-candidates", type=int, default=50)
    parser.add_argument("--rr-select", type=int, default=2000)
    parser.add_argument("--rr-tune", type=int, default=5000)
    parser.add_argument("--rr-eval", type=int, default=20000)
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--base-seeds",
        nargs="+",
        type=int,
        default=None,
        help="RR/random seeds to average over. Defaults to --base-seed.",
    )
    parser.add_argument("--skip-missing-metrics", action="store_true")
    parser.add_argument("--no-oracle", action="store_true", help="Do not emit fcore/khcore oracle rows.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use tiny RR counts and truncate the grid for a quick functional check.",
    )
    return parser.parse_args()


def format_ratio(value):
    return f"{float(value):.4f}".rstrip("0").rstrip(".")


def mean(values):
    return sum(values) / len(values) if values else 0.0


def sample_std(values):
    return stdev(values) if len(values) >= 2 else 0.0


def geometric_mean(values):
    positive = [value for value in values if value > 0]
    if not positive:
        return float("nan")
    return math.exp(mean([math.log(value) for value in positive]))


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else float("nan")


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def preload_scores(dataset, nodes, adjacency, metric_root, skip_missing):
    metric_names = list(dict.fromkeys(FIXED_BASELINES + FCORE_METRICS + KHCORE_METRICS))
    scores = {}
    for metric_name in metric_names:
        loaded = pim.load_scores(metric_name, dataset, nodes, adjacency, metric_root, skip_missing)
        if loaded is not None:
            scores[metric_name] = loaded
    return scores


def evaluate_candidate_metric(
    metric_name,
    scores,
    nodes,
    node_to_idx,
    select_rr,
    tune_rr,
    eval_rr,
    seed_budget,
    candidate_ratio,
    min_candidates,
):
    start = time.perf_counter()
    pool = pim.candidate_pool(nodes, scores[metric_name], candidate_ratio, min_candidates)
    selected_idx, select_fraction = pim.rr_greedy([node_to_idx[node] for node in pool], select_rr, seed_budget)
    tune_fraction = pim.rr_coverage(selected_idx, tune_rr)
    eval_fraction = pim.rr_coverage(selected_idx, eval_rr)
    runtime = time.perf_counter() - start
    n = len(nodes)
    return {
        "metric": metric_name,
        "candidate_count": len(pool),
        "selected_idx": selected_idx,
        "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
        "select_spread": n * select_fraction,
        "tune_spread": n * tune_fraction,
        "eval_spread": n * eval_fraction,
        "runtime_sec": runtime,
    }


def evaluate_random_repeat(
    repeat,
    nodes,
    select_rr,
    tune_rr,
    eval_rr,
    seed_budget,
    candidate_ratio,
    min_candidates,
    base_seed,
):
    start = time.perf_counter()
    n = len(nodes)
    pool_size = min(n, max(min_candidates, int(math.ceil(n * candidate_ratio))))
    pool_idx = random.Random(base_seed + repeat).sample(range(n), pool_size)
    selected_idx, select_fraction = pim.rr_greedy(pool_idx, select_rr, seed_budget)
    tune_fraction = pim.rr_coverage(selected_idx, tune_rr)
    eval_fraction = pim.rr_coverage(selected_idx, eval_rr)
    runtime = time.perf_counter() - start
    return {
        "metric": f"random_{repeat}",
        "candidate_count": pool_size,
        "selected_idx": selected_idx,
        "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
        "select_spread": n * select_fraction,
        "tune_spread": n * tune_fraction,
        "eval_spread": n * eval_fraction,
        "runtime_sec": runtime,
    }


def evaluate_full_graph(nodes, select_rr, tune_rr, eval_rr, seed_budget):
    start = time.perf_counter()
    n = len(nodes)
    selected_idx, select_fraction = pim.rr_greedy(list(range(n)), select_rr, seed_budget)
    tune_fraction = pim.rr_coverage(selected_idx, tune_rr)
    eval_fraction = pim.rr_coverage(selected_idx, eval_rr)
    runtime = time.perf_counter() - start
    return {
        "metric": "full_graph",
        "candidate_count": n,
        "selected_idx": selected_idx,
        "selected_nodes": ";".join(str(nodes[idx]) for idx in selected_idx),
        "select_spread": n * select_fraction,
        "tune_spread": n * tune_fraction,
        "eval_spread": n * eval_fraction,
        "runtime_sec": runtime,
    }


def choose_by_score(results_by_ratio, candidate_metrics, score_name):
    candidates = []
    for metric_name in candidate_metrics:
        per_ratio = [results_by_ratio[ratio][metric_name] for ratio in results_by_ratio]
        score = mean([row[score_name] for row in per_ratio])
        select_score = mean([row["select_spread"] for row in per_ratio])
        eval_score = mean([row["eval_spread"] for row in per_ratio])
        candidates.append((score, select_score, eval_score, metric_name))
    score, select_score, eval_score, metric_name = sorted(
        candidates,
        key=lambda item: (-item[0], -item[1], item[3]),
    )[0]
    return {
        "metric": metric_name,
        "tune_spread": score if score_name == "tune_spread" else mean(
            [results_by_ratio[ratio][metric_name]["tune_spread"] for ratio in results_by_ratio]
        ),
        "select_spread_mean": select_score,
        "eval_spread_mean": eval_score,
        "selection_score_name": score_name,
    }


def choose_random_repeat(random_results_by_ratio, score_name):
    repeats = sorted(next(iter(random_results_by_ratio.values())).keys())
    candidates = []
    for repeat in repeats:
        per_ratio = [random_results_by_ratio[ratio][repeat] for ratio in random_results_by_ratio]
        score = mean([row[score_name] for row in per_ratio])
        select_score = mean([row["select_spread"] for row in per_ratio])
        eval_score = mean([row["eval_spread"] for row in per_ratio])
        candidates.append((score, select_score, eval_score, repeat))
    score, select_score, eval_score, repeat = max(candidates, key=lambda item: (item[0], item[1], -item[3]))
    return {
        "repeat": repeat,
        "metric": f"random_{repeat}",
        "tune_spread": score if score_name == "tune_spread" else mean(
            [random_results_by_ratio[ratio][repeat]["tune_spread"] for ratio in random_results_by_ratio]
        ),
        "select_spread_mean": select_score,
        "eval_spread_mean": eval_score,
        "selection_score_name": score_name,
    }


def eval_row(dataset, probability, seed_budget, ratio, base_seed, method, metric, result):
    return {
        "dataset": dataset,
        "model": "IC",
        "parameter": probability,
        "seed_budget": seed_budget,
        "candidate_ratio": format_ratio(ratio),
        "base_seed": base_seed,
        "method": method,
        "metric": metric,
        "candidate_count": result["candidate_count"],
        "selected_nodes": result["selected_nodes"],
        "select_spread": result["select_spread"],
        "tune_spread": result["tune_spread"],
        "eval_spread": result["eval_spread"],
        "runtime_sec": result["runtime_sec"],
    }


def selection_row(dataset, probability, seed_budget, ratios, base_seed, family, method, selected):
    return {
        "dataset": dataset,
        "model": "IC",
        "parameter": probability,
        "seed_budget": seed_budget,
        "candidate_ratios": ";".join(format_ratio(ratio) for ratio in ratios),
        "base_seed": base_seed,
        "family": family,
        "method": method,
        "selected_metric": selected["metric"],
        "selection_score_name": selected["selection_score_name"],
        "tune_spread": selected["tune_spread"],
        "select_spread_mean": selected["select_spread_mean"],
        "eval_spread_mean": selected["eval_spread_mean"],
    }


def enrich_eval_rows(eval_rows):
    full_by_setting = {}
    for row in eval_rows:
        if row["method"] == "full_graph":
            key = (
                row["dataset"],
                row["parameter"],
                row["seed_budget"],
                row["candidate_ratio"],
                row.get("base_seed", "0"),
            )
            full_by_setting[key] = float(row["eval_spread"])

    enriched_rows = []
    for row in eval_rows:
        key = (
            row["dataset"],
            row["parameter"],
            row["seed_budget"],
            row["candidate_ratio"],
            row.get("base_seed", "0"),
        )
        full_eval = full_by_setting.get(key, 0.0)
        enriched = dict(row)
        enriched["base_seed"] = row.get("base_seed", "0")
        enriched["full_eval_spread"] = full_eval
        enriched["norm_eval_spread"] = safe_ratio(float(row["eval_spread"]), full_eval)
        enriched_rows.append(enriched)
    return enriched_rows


def summarize_rows(rows, group_fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields) + (row["method"],)].append(row)

    summary_rows = []
    for key, values in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        valid = [row["norm_eval_spread"] for row in values if not math.isnan(row["norm_eval_spread"])]
        out = {field: key[idx] for idx, field in enumerate(group_fields)}
        out.update(
            {
                "method": key[-1],
                "num_rows": len(values),
                "defined_norm_rows": len(valid),
                "mean_norm_eval_spread": mean(valid),
                "std_norm_eval_spread": sample_std(valid),
                "geomean_norm_eval_spread": geometric_mean(valid),
                "mean_eval_spread": mean([float(row["eval_spread"]) for row in values]),
                "std_eval_spread": sample_std([float(row["eval_spread"]) for row in values]),
                "beats_full_count": sum(
                    1
                    for row in values
                    if row["method"] == "full_graph" or float(row["eval_spread"]) > row["full_eval_spread"]
                ),
            }
        )
        summary_rows.append(out)
    return summary_rows


def summarize_by_method(enriched_rows):
    return summarize_rows(enriched_rows, [])


def summarize_grouped(enriched_rows, group_fields):
    return summarize_rows(enriched_rows, group_fields)


def winner_counts(enriched_rows):
    method_scopes = {
        "structured_nonoracle": ["degree", "trussness", "cliqueness", "khcore_auto", "fcore_auto"],
        "nonoracle_with_random": ["degree", "trussness", "cliqueness", "khcore_auto", "fcore_auto", "random"],
    }
    grouped = defaultdict(list)
    for row in enriched_rows:
        if math.isnan(row["norm_eval_spread"]):
            continue
        key = (
            row["dataset"],
            row["parameter"],
            row["seed_budget"],
            row["candidate_ratio"],
            row["base_seed"],
        )
        grouped[key].append(row)

    rows = []
    for scope, methods in method_scopes.items():
        win_weight = Counter()
        unique_counts = Counter()
        total = 0
        for values in grouped.values():
            candidates = [row for row in values if row["method"] in methods]
            if not candidates:
                continue
            best_score = max(row["norm_eval_spread"] for row in candidates)
            winners = [row for row in candidates if abs(row["norm_eval_spread"] - best_score) <= 1e-12]
            for winner in winners:
                win_weight[winner["method"]] += 1.0 / len(winners)
            if len(winners) == 1:
                unique_counts[winners[0]["method"]] += 1
            total += 1
        for method in methods:
            weight = win_weight[method]
            rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "win_weight": weight,
                    "unique_best_count": unique_counts[method],
                    "settings": total,
                    "win_fraction": weight / total if total else 0.0,
                }
            )
    return rows


def selection_frequencies(selection_rows):
    grouped = defaultdict(Counter)
    for row in selection_rows:
        if row["method"].endswith("_auto"):
            grouped[(row["family"], row["method"])][row["selected_metric"]] += 1

    frequency_rows = []
    for key, counter in sorted(grouped.items()):
        total = sum(counter.values())
        for metric_name, count in counter.most_common():
            frequency_rows.append(
                {
                    "family": key[0],
                    "method": key[1],
                    "selected_metric": metric_name,
                    "count": count,
                    "frequency": count / total if total else 0.0,
                }
            )
    return frequency_rows


def output_dir_for(args):
    if args.output_dir:
        return args.output_dir
    ratios = "".join(format_ratio(ratio).replace(".", "") for ratio in args.candidate_ratios)
    seed_part = f"multiseed{len(args.base_seeds)}" if len(args.base_seeds) > 1 else f"seed{args.base_seeds[0]}"
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return (
        args.output_root
        / f"ic10_k{args.seed_budget}_ratio{ratios}_{seed_part}_autotune_rr{args.rr_select}_{args.rr_tune}_{args.rr_eval}_{timestamp}"
    )


def main():
    args = parse_args()
    args.base_seeds = args.base_seeds if args.base_seeds is not None else [args.base_seed]
    if args.smoke:
        args.datasets = args.datasets[:1]
        args.ic_probs = args.ic_probs[:1]
        args.candidate_ratios = args.candidate_ratios[:2]
        args.rr_select = min(args.rr_select, 25)
        args.rr_tune = min(args.rr_tune, 50)
        args.rr_eval = min(args.rr_eval, 100)
        args.random_repeats = min(args.random_repeats, 2)
        args.base_seeds = args.base_seeds[:1]

    output_dir = rerun_directory(output_dir_for(args))
    eval_rows = []
    selection_rows = []

    for dataset in args.datasets:
        nodes, adjacency = pim.load_graph(args.data_dir / f"{dataset}.txt")
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        scores = preload_scores(dataset, nodes, adjacency, args.metric_root, args.skip_missing_metrics)

        for probability in args.ic_probs:
            for base_seed in args.base_seeds:
                select_rr = pim.sample_rr_sets(adjacency, probability, args.rr_select, random.Random(base_seed))
                tune_rr = pim.sample_rr_sets(adjacency, probability, args.rr_tune, random.Random(base_seed + 4242))
                eval_rr = pim.sample_rr_sets(adjacency, probability, args.rr_eval, random.Random(base_seed + 9999))

                metric_results_by_ratio = {}
                random_results_by_ratio = {}
                full_by_ratio = {}

                for ratio in args.candidate_ratios:
                    metric_results_by_ratio[ratio] = {}
                    for metric_name in FIXED_BASELINES + FCORE_METRICS + KHCORE_METRICS:
                        metric_results_by_ratio[ratio][metric_name] = evaluate_candidate_metric(
                            metric_name,
                            scores,
                            nodes,
                            node_to_idx,
                            select_rr,
                            tune_rr,
                            eval_rr,
                            args.seed_budget,
                            ratio,
                            args.min_candidates,
                        )

                    random_results_by_ratio[ratio] = {}
                    for repeat in range(args.random_repeats):
                        random_results_by_ratio[ratio][repeat] = evaluate_random_repeat(
                            repeat,
                            nodes,
                            select_rr,
                            tune_rr,
                            eval_rr,
                            args.seed_budget,
                            ratio,
                            args.min_candidates,
                            base_seed,
                        )

                    full_by_ratio[ratio] = evaluate_full_graph(nodes, select_rr, tune_rr, eval_rr, args.seed_budget)

                selected = {
                    method: choose_by_score(metric_results_by_ratio, metrics, "tune_spread")
                    for method, metrics in TUNED_FAMILIES.items()
                }
                selected["random"] = choose_random_repeat(random_results_by_ratio, "tune_spread")
                oracle = {}
                if not args.no_oracle:
                    oracle = {
                        method.replace("_auto", "_oracle"): choose_by_score(metric_results_by_ratio, metrics, "eval_spread")
                        for method, metrics in TUNED_FAMILIES.items()
                    }

                for method, chosen in selected.items():
                    family = method.replace("_auto", "") if method.endswith("_auto") else method
                    selection_rows.append(
                        selection_row(dataset, probability, args.seed_budget, args.candidate_ratios, base_seed, family, method, chosen)
                    )
                for method, chosen in oracle.items():
                    family = method.replace("_oracle", "")
                    selection_rows.append(
                        selection_row(dataset, probability, args.seed_budget, args.candidate_ratios, base_seed, family, method, chosen)
                    )

                for ratio in args.candidate_ratios:
                    for baseline in FIXED_BASELINES:
                        result = metric_results_by_ratio[ratio][baseline]
                        eval_rows.append(eval_row(dataset, probability, args.seed_budget, ratio, base_seed, baseline, baseline, result))

                    for method in ["fcore_auto", "khcore_auto"]:
                        metric_name = selected[method]["metric"]
                        result = metric_results_by_ratio[ratio][metric_name]
                        eval_rows.append(eval_row(dataset, probability, args.seed_budget, ratio, base_seed, method, metric_name, result))

                    random_repeat = selected["random"]["repeat"]
                    random_result = random_results_by_ratio[ratio][random_repeat]
                    eval_rows.append(
                        eval_row(dataset, probability, args.seed_budget, ratio, base_seed, "random", random_result["metric"], random_result)
                    )

                    if not args.no_oracle:
                        for method in ["fcore_oracle", "khcore_oracle"]:
                            metric_name = oracle[method]["metric"]
                            result = metric_results_by_ratio[ratio][metric_name]
                            eval_rows.append(eval_row(dataset, probability, args.seed_budget, ratio, base_seed, method, metric_name, result))

                    full_result = full_by_ratio[ratio]
                    eval_rows.append(eval_row(dataset, probability, args.seed_budget, ratio, base_seed, "full_graph", "full_graph", full_result))

                print(f"finished {dataset} IC={probability} base_seed={base_seed}", flush=True)

    enriched_rows = enrich_eval_rows(eval_rows)

    write_csv(
        output_dir / "selection_detail.csv",
        selection_rows,
        [
            "dataset",
            "model",
            "parameter",
            "seed_budget",
            "candidate_ratios",
            "base_seed",
            "family",
            "method",
            "selected_metric",
            "selection_score_name",
            "tune_spread",
            "select_spread_mean",
            "eval_spread_mean",
        ],
    )
    write_csv(
        output_dir / "eval_detail.csv",
        eval_rows,
        [
            "dataset",
            "model",
            "parameter",
            "seed_budget",
            "candidate_ratio",
            "base_seed",
            "method",
            "metric",
            "candidate_count",
            "selected_nodes",
            "select_spread",
            "tune_spread",
            "eval_spread",
            "runtime_sec",
        ],
    )
    write_csv(
        output_dir / "summary_by_method.csv",
        summarize_by_method(enriched_rows),
        [
            "method",
            "num_rows",
            "defined_norm_rows",
            "mean_norm_eval_spread",
            "std_norm_eval_spread",
            "geomean_norm_eval_spread",
            "mean_eval_spread",
            "std_eval_spread",
            "beats_full_count",
        ],
    )
    write_csv(
        output_dir / "summary_by_ratio.csv",
        summarize_grouped(enriched_rows, ["candidate_ratio"]),
        [
            "candidate_ratio",
            "method",
            "num_rows",
            "defined_norm_rows",
            "mean_norm_eval_spread",
            "std_norm_eval_spread",
            "geomean_norm_eval_spread",
            "mean_eval_spread",
            "std_eval_spread",
            "beats_full_count",
        ],
    )
    write_csv(
        output_dir / "summary_by_p.csv",
        summarize_grouped(enriched_rows, ["parameter"]),
        [
            "parameter",
            "method",
            "num_rows",
            "defined_norm_rows",
            "mean_norm_eval_spread",
            "std_norm_eval_spread",
            "geomean_norm_eval_spread",
            "mean_eval_spread",
            "std_eval_spread",
            "beats_full_count",
        ],
    )
    write_csv(
        output_dir / "summary_by_dataset.csv",
        summarize_grouped(enriched_rows, ["dataset"]),
        [
            "dataset",
            "method",
            "num_rows",
            "defined_norm_rows",
            "mean_norm_eval_spread",
            "std_norm_eval_spread",
            "geomean_norm_eval_spread",
            "mean_eval_spread",
            "std_eval_spread",
            "beats_full_count",
        ],
    )
    write_csv(
        output_dir / "selection_frequency.csv",
        selection_frequencies(selection_rows),
        ["family", "method", "selected_metric", "count", "frequency"],
    )
    write_csv(
        output_dir / "winner_counts.csv",
        winner_counts(enriched_rows),
        ["scope", "method", "win_weight", "unique_best_count", "settings", "win_fraction"],
    )

    (output_dir / "RUN_DIR").write_text(str(output_dir) + "\n")
    (output_dir / "RUN_COMMAND").write_text(" ".join(shlex.quote(arg) for arg in sys.argv) + "\n")
    (output_dir / "RUN_CONFIG").write_text(
        "\n".join(
            [
                f"datasets={' '.join(args.datasets)}",
                f"ic_probs={' '.join(format_ratio(prob) for prob in args.ic_probs)}",
                f"seed_budget={args.seed_budget}",
                f"candidate_ratios={' '.join(format_ratio(ratio) for ratio in args.candidate_ratios)}",
                f"rr_select={args.rr_select}",
                f"rr_tune={args.rr_tune}",
                f"rr_eval={args.rr_eval}",
                f"base_seeds={' '.join(str(seed) for seed in args.base_seeds)}",
                f"random_repeats={args.random_repeats}",
                f"min_candidates={args.min_candidates}",
            ]
        )
        + "\n"
    )
    print(f"Wrote {output_dir / 'selection_detail.csv'}")
    print(f"Wrote {output_dir / 'eval_detail.csv'}")
    print(f"Wrote {output_dir / 'summary_by_method.csv'}")
    print(f"Wrote {output_dir / 'summary_by_ratio.csv'}")
    print(f"Wrote {output_dir / 'summary_by_p.csv'}")
    print(f"Wrote {output_dir / 'summary_by_dataset.csv'}")
    print(f"Wrote {output_dir / 'selection_frequency.csv'}")
    print(f"Wrote {output_dir / 'winner_counts.csv'}")


if __name__ == "__main__":
    main()
