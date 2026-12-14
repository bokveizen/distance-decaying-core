#!/usr/bin/env python3
"""Semi-supervised evaluation for synthetic planted dense-subgraph detection."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "scripts"))
from experiment_output import rerun_directory

KHCORE_METRICS = [f"khcore_{depth}" for depth in range(1, 7)]
FCORE_METRICS = ["poly_1", "poly_5", "poly_10", "exp_2", "exp_5", "exp_10"]
COHESIVE_METRICS = ["trussness", "cliqueness"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select core parameters on train synthetic graphs and evaluate on held-out graphs."
    )
    parser.add_argument("--graph-root", type=Path, default=SCRIPT_DIR / "generated_graphs")
    parser.add_argument("--metric-root", type=Path, default=SCRIPT_DIR / "metric")
    parser.add_argument("--graph-type", default="er_stress")
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--train-indices", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--test-indices", nargs="+", type=int, default=list(range(10, 20)))
    parser.add_argument("--khcore-metrics", nargs="+", default=KHCORE_METRICS)
    parser.add_argument("--fcore-metrics", nargs="+", default=FCORE_METRICS)
    parser.add_argument("--cohesive-metrics", nargs="+", default=COHESIVE_METRICS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reruns" / "synthetic")
    return parser.parse_args()


def discover_configs(graph_root: Path, graph_type: str, requested_configs: list[str] | None) -> list[str]:
    if requested_configs:
        return requested_configs
    type_dir = graph_root / graph_type
    if not type_dir.exists():
        raise FileNotFoundError(f"Missing graph directory: {type_dir}")
    return sorted(path.name for path in type_dir.iterdir() if path.is_dir())


def parse_er_config(config: str) -> dict[str, int | float]:
    parts = config.split("_")
    if len(parts) != 5:
        raise ValueError(f"Expected config format n_total_planted_pwithin_pbg_pbg, got: {config}")
    n_total = int(parts[0])
    planted_size = int(parts[1])
    p_within = float(parts[2])
    p_background = float(parts[3])
    p_background_check = float(parts[4])
    if p_background != p_background_check:
        raise ValueError(f"Expected matching background probabilities in config: {config}")
    return {
        "n_total": n_total,
        "planted_size": planted_size,
        "p_within": p_within,
        "p_background": p_background,
    }


def load_planted_nodes(path: Path) -> set[int]:
    if not path.exists():
        raise FileNotFoundError(f"Missing planted-node file: {path}")
    with path.open() as handle:
        return {int(line.strip()) for line in handle if line.strip()}


def load_metric_scores(path: Path, n_total: int) -> list[float]:
    if not path.exists():
        raise FileNotFoundError(f"Missing metric file: {path}")
    scores = np.zeros(n_total, dtype=float)
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            node_raw, score_raw = line.split()[:2]
            node = int(node_raw)
            if 0 <= node < n_total:
                scores[node] = float(score_raw)
    return scores.tolist()


def auroc_for_metric(metric_root: Path, graph_type: str, config: str, graph_index: int, metric: str, n_total: int, planted_nodes: set[int]) -> float:
    y_true = [1 if node in planted_nodes else 0 for node in range(n_total)]
    y_score = load_metric_scores(metric_root / graph_type / config / str(graph_index) / f"{metric}.txt", n_total)
    return float(roc_auc_score(y_true, y_score))


def evaluate_split(args, configs: list[str], graph_indices: list[int], split: str, metrics_by_family: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for config in configs:
        info = parse_er_config(config)
        n_total = int(info["n_total"])
        for graph_index in graph_indices:
            planted_path = args.graph_root / args.graph_type / config / f"planted_nodes_{graph_index}.txt"
            planted_nodes = load_planted_nodes(planted_path)
            for family, metrics in metrics_by_family.items():
                for metric in metrics:
                    rows.append(
                        {
                            "graph_type": args.graph_type,
                            "config": config,
                            **info,
                            "split": split,
                            "graph_index": graph_index,
                            "family": family,
                            "metric": metric,
                            "auroc": auroc_for_metric(
                                args.metric_root,
                                args.graph_type,
                                config,
                                graph_index,
                                metric,
                                n_total,
                                planted_nodes,
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def best_metric(rows: pd.DataFrame) -> tuple[str, float]:
    means = rows.groupby("metric", as_index=False)["auroc"].mean().sort_values(
        ["auroc", "metric"], ascending=[False, True]
    )
    best = means.iloc[0]
    return str(best["metric"]), float(best["auroc"])


def summarize(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selection_rows = []
    summary_rows = []
    key_columns = ["graph_type", "config", "n_total", "planted_size", "p_within", "p_background"]

    for key, train_setting in train_df.groupby(key_columns, sort=True):
        setting = dict(zip(key_columns, key))
        test_setting = test_df
        for column, value in setting.items():
            test_setting = test_setting[test_setting[column] == value]

        row = dict(setting)
        for metric in COHESIVE_METRICS:
            metric_rows = test_setting[test_setting["metric"] == metric]
            row[f"{metric}_auroc"] = float(metric_rows["auroc"].mean())

        for family, prefix in [("khcore", "kh"), ("fcore", "kf")]:
            selected_metric, selected_train_auroc = best_metric(train_setting[train_setting["family"] == family])
            selected_test = test_setting[test_setting["metric"] == selected_metric]
            oracle_metric, oracle_test_auroc = best_metric(test_setting[test_setting["family"] == family])

            row[f"{prefix}_ss_metric"] = selected_metric
            row[f"{prefix}_ss_auroc"] = float(selected_test["auroc"].mean())
            row[f"{prefix}_oracle_metric"] = oracle_metric
            row[f"{prefix}_oracle_auroc"] = oracle_test_auroc

            selection_rows.append(
                {
                    **setting,
                    "family": family,
                    "selected_metric": selected_metric,
                    "selected_train_auroc": selected_train_auroc,
                    "selected_test_auroc": float(selected_test["auroc"].mean()),
                    "oracle_metric": oracle_metric,
                    "oracle_test_auroc": oracle_test_auroc,
                }
            )

        summary_rows.append(row)

    summary_by_setting = pd.DataFrame(summary_rows).sort_values(["planted_size", "p_background"])
    selection_summary = pd.DataFrame(selection_rows).sort_values(["planted_size", "p_background", "family"])

    overall_columns = [
        ("k-truss", "trussness_auroc"),
        ("k-clique", "cliqueness_auroc"),
        ("(k,h)-SS", "kh_ss_auroc"),
        ("(k,h)-Oracle", "kh_oracle_auroc"),
        ("(k,f)-SS", "kf_ss_auroc"),
        ("(k,f)-Oracle", "kf_oracle_auroc"),
    ]
    overall_rows = []
    for method, column in overall_columns:
        values = summary_by_setting[column]
        overall_rows.append(
            {
                "method": method,
                "mean_auroc": float(values.mean()),
                "std_setting_auroc": float(values.std(ddof=0)),
                "n_settings": int(values.shape[0]),
            }
        )
    summary_overall = pd.DataFrame(overall_rows)
    return selection_summary, summary_by_setting, summary_overall


def main() -> int:
    args = parse_args()
    args.output_dir = rerun_directory(args.output_dir)
    configs = discover_configs(args.graph_root, args.graph_type, args.configs)
    metrics_by_family = {
        "khcore": args.khcore_metrics,
        "fcore": args.fcore_metrics,
        "cohesive": args.cohesive_metrics,
    }

    train_df = evaluate_split(args, configs, args.train_indices, "train", metrics_by_family)
    test_df = evaluate_split(args, configs, args.test_indices, "test", metrics_by_family)
    selection_summary, summary_by_setting, summary_overall = summarize(train_df, test_df)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(args.output_dir / "train_detail.csv", index=False)
    selection_summary.to_csv(args.output_dir / "selection_summary.csv", index=False)
    test_df.to_csv(args.output_dir / "test_detail.csv", index=False)
    summary_by_setting.to_csv(args.output_dir / "summary_by_setting.csv", index=False)
    summary_overall.to_csv(args.output_dir / "summary_overall.csv", index=False)

    print(summary_overall.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
