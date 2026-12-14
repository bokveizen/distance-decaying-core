import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))
from experiment_output import rerun_directory

from metric_catalog import COHESIVE_METRICS, DATASETS, FCORE_METRICS, KHCORE_METRICS


MODEL2P_LIST = {
    "IC": ["0.01", "0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09", "0.10"],
    "SIR": ["0.01", "0.03", "0.05", "0.08", "0.12", "0.17", "0.25", "0.35", "0.50", "0.75"],
}

FAMILY_CANDIDATES = {
    "khcore": KHCORE_METRICS,
    "fcore": FCORE_METRICS,
}
FIXED_METRICS = COHESIVE_METRICS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Semi-supervised configuration selection for Q3_E1 influence indicators."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["IC", "SIR"],
        help="Diffusion models to evaluate.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        help="Datasets to evaluate.",
    )
    parser.add_argument(
        "--train-ratios",
        nargs="+",
        type=float,
        default=[0.05],
        help="Fractions of labeled nodes used for training.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2, 3, 4],
        help="Random seeds used to sample labeled training nodes.",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path("../metric"),
        help="Directory containing precomputed metric files.",
    )
    parser.add_argument(
        "--sim-root",
        type=Path,
        default=Path("."),
        help="Root directory containing IC_simu/ and SIR_simu/ folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reruns" / "influence",
        help="Directory where CSV outputs will be written.",
    )
    parser.add_argument(
        "--correlation",
        choices=["spearman", "pearson"],
        default="spearman",
        help="Correlation metric used for both selection and reporting.",
    )
    parser.add_argument(
        "--selection-scopes",
        "--selection-scope",
        nargs="+",
        choices=["dataset", "setting"],
        default=["dataset", "setting"],
        help=(
            "Selection granularities to evaluate. 'dataset' chooses one metric "
            "per dataset across all available p values; 'setting' chooses a "
            "metric separately for each p value."
        ),
    )
    parser.add_argument(
        "--min-train-size",
        type=int,
        default=2,
        help="Minimum number of labeled nodes used in each split.",
    )
    return parser.parse_args()


def load_node_value_file(file_path: Path, delimiter=None, skip_header=False):
    node2value = {}
    with open(file_path, "r") as handle:
        lines = handle.readlines()
    if skip_header:
        lines = lines[1:]

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(delimiter) if delimiter else line.split()
        if len(parts) < 2:
            continue
        try:
            node = int(parts[0])
            value = float(parts[1])
        except ValueError:
            continue
        node2value[node] = value
    return node2value


def simulation_file(sim_root: Path, model: str, dataset: str, p_value: str) -> Path:
    nested_path = sim_root / f"{model}_simu" / dataset / f"{p_value}.txt"
    if nested_path.exists():
        return nested_path
    return sim_root / f"{model}_simu" / f"{dataset}_{p_value}.txt"


def discover_available_p_values(sim_root: Path, model: str, dataset: str):
    dataset_dir = sim_root / f"{model}_simu" / dataset
    p_values = set()
    if dataset_dir.exists():
        p_values.update(path.stem for path in dataset_dir.glob("*.txt"))

    flat_prefix = f"{dataset}_"
    for path in (sim_root / f"{model}_simu").glob(f"{flat_prefix}*.txt"):
        p_values.add(path.stem[len(flat_prefix):])

    return sorted(p_values)


def correlation_score(values_a, values_b, correlation):
    if len(values_a) < 2:
        return float("nan")
    if np.all(values_a == values_a[0]) or np.all(values_b == values_b[0]):
        return float("nan")
    if correlation == "spearman":
        score, _ = spearmanr(values_a, values_b)
    else:
        score, _ = pearsonr(values_a, values_b)
    return float(score)


def format_ratio(ratio):
    return f"{ratio:.4f}".rstrip("0").rstrip(".")


def safe_mean(values):
    valid = [value for value in values if not math.isnan(value)]
    if not valid:
        return float("nan")
    return float(np.mean(valid))


def build_setting_arrays(sim_root: Path, dataset: str, model: str, p_value: str, metric_cache):
    sim_file = simulation_file(sim_root, model, dataset, p_value)
    if not sim_file.exists():
        raise FileNotFoundError(f"Missing simulation file: {sim_file}")

    labels = load_node_value_file(sim_file, delimiter=",", skip_header=True)
    all_nodes = list(labels.keys())
    if len(all_nodes) < 2:
        raise ValueError(
            f"Need at least two simulation nodes for {model} {dataset} {p_value}, got {len(all_nodes)}"
        )

    label_array = np.array([labels[node] for node in all_nodes], dtype=float)
    metric_arrays = {
        metric_name: np.array(
            [metric_cache[dataset][metric_name].get(node, 0.0) for node in all_nodes],
            dtype=float,
        )
        for metric_name in metric_cache[dataset]
    }

    return {
        "labels": label_array,
        "metrics": metric_arrays,
        "num_nodes": len(all_nodes),
    }


def choose_best_metric(labels_train, metric_arrays, family_metrics, correlation):
    scores = []
    for metric_name in family_metrics:
        score = correlation_score(labels_train, metric_arrays[metric_name], correlation)
        selection_score = -np.inf if math.isnan(score) else score
        scores.append((metric_name, score, selection_score))

    best_metric, best_train_score, _ = max(scores, key=lambda item: item[2])
    return best_metric, best_train_score


def choose_best_metric_across_settings(settings_by_p, train_indices_by_p, family_metrics, correlation):
    scores = []
    for metric_name in family_metrics:
        train_scores = []
        for p_value, setting in settings_by_p.items():
            train_indices = train_indices_by_p[p_value]
            labels_train = setting["labels"][train_indices]
            metric_train = setting["metrics"][metric_name][train_indices]
            train_scores.append(correlation_score(labels_train, metric_train, correlation))
        score = safe_mean(train_scores)
        selection_score = -np.inf if math.isnan(score) else score
        scores.append((metric_name, score, selection_score))

    best_metric, best_train_score, _ = max(scores, key=lambda item: item[2])
    return best_metric, best_train_score


def preload_metric_cache(datasets, metrics_dir: Path):
    metric_cache = {}
    for dataset in datasets:
        metric_cache[dataset] = {}
        metric_names = []
        for family_metrics in FAMILY_CANDIDATES.values():
            metric_names.extend(family_metrics)
        metric_names.extend(FIXED_METRICS)
        for metric_name in dict.fromkeys(metric_names):
            metric_file = metrics_dir / dataset / f"{metric_name}.txt"
            if not metric_file.exists():
                raise FileNotFoundError(f"Missing metric file: {metric_file}")
            metric_cache[dataset][metric_name] = load_node_value_file(metric_file)
    return metric_cache


def write_csv(file_path: Path, rows, fieldnames):
    with open(file_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    args.output_dir = rerun_directory(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    family_order = list(FAMILY_CANDIDATES.keys())
    fixed_metric_order = list(FIXED_METRICS)
    metric_cache = preload_metric_cache(args.datasets, args.metrics_dir)

    detail_rows = []
    summary_rows = []
    dataset_rows = []
    frequency_rows = []

    dataset_grouped_rows = defaultdict(list)
    frequency_counter = defaultdict(Counter)

    for model in args.models:
        if model not in MODEL2P_LIST:
            raise ValueError(f"Unsupported model: {model}")

        print(f"model: {model}")
        for dataset in args.datasets:
            p_values = discover_available_p_values(args.sim_root, model, dataset)
            if not p_values:
                raise FileNotFoundError(
                    f"No simulation files found for model={model}, dataset={dataset}"
                )

            missing_expected = sorted(set(MODEL2P_LIST[model]) - set(p_values))
            if missing_expected:
                print(
                    f"warning: model={model}, dataset={dataset} is missing expected p values: "
                    + ", ".join(missing_expected)
                )

            settings_by_p = {
                p_value: build_setting_arrays(args.sim_root, dataset, model, p_value, metric_cache)
                for p_value in p_values
            }

            for selection_scope in args.selection_scopes:
                for train_ratio in args.train_ratios:
                    ratio_key = format_ratio(train_ratio)
                    seed_rows_by_p = defaultdict(list)

                    for seed in args.seeds:
                        train_indices_by_p = {}
                        for p_value, setting in settings_by_p.items():
                            num_nodes = setting["num_nodes"]
                            train_size = max(args.min_train_size, int(math.floor(train_ratio * num_nodes)))
                            train_size = min(train_size, num_nodes)
                            rng = np.random.default_rng(seed)
                            train_indices_by_p[p_value] = np.sort(
                                rng.choice(num_nodes, size=train_size, replace=False)
                            )

                        selected_metric_by_family = {}
                        if selection_scope == "dataset":
                            for family_name, family_metrics in FAMILY_CANDIDATES.items():
                                best_metric, _ = choose_best_metric_across_settings(
                                    settings_by_p=settings_by_p,
                                    train_indices_by_p=train_indices_by_p,
                                    family_metrics=family_metrics,
                                    correlation=args.correlation,
                                )
                                selected_metric_by_family[family_name] = best_metric
                                frequency_key = (model, dataset, selection_scope, "all", ratio_key, family_name)
                                frequency_counter[frequency_key][best_metric] += 1

                        for p_value, setting in settings_by_p.items():
                            labels_all = setting["labels"]
                            metric_arrays_all = setting["metrics"]
                            train_indices = train_indices_by_p[p_value]
                            labels_train = labels_all[train_indices]
                            heldout = np.ones(len(labels_all), dtype=bool)
                            heldout[train_indices] = False
                            if heldout.sum() < 2:
                                raise ValueError("At least two held-out nodes are required")

                            row = {
                                "model": model,
                                "dataset": dataset,
                                "selection_scope": selection_scope,
                                "p": p_value,
                                "train_ratio": ratio_key,
                                "seed": seed,
                                "num_nodes": setting["num_nodes"],
                                "num_train": len(train_indices),
                            }

                            for family_name, family_metrics in FAMILY_CANDIDATES.items():
                                if selection_scope == "dataset":
                                    best_metric = selected_metric_by_family[family_name]
                                    train_score = correlation_score(
                                        labels_train,
                                        metric_arrays_all[best_metric][train_indices],
                                        args.correlation,
                                    )
                                else:
                                    family_metric_arrays_train = {
                                        metric_name: metric_arrays_all[metric_name][train_indices]
                                        for metric_name in family_metrics
                                    }
                                    best_metric, train_score = choose_best_metric(
                                        labels_train=labels_train,
                                        metric_arrays=family_metric_arrays_train,
                                        family_metrics=family_metrics,
                                        correlation=args.correlation,
                                    )
                                    frequency_key = (model, dataset, selection_scope, p_value, ratio_key, family_name)
                                    frequency_counter[frequency_key][best_metric] += 1

                                heldout_score = correlation_score(
                                    labels_all[heldout],
                                    metric_arrays_all[best_metric][heldout],
                                    args.correlation,
                                )

                                row[f"{family_name}_metric"] = best_metric
                                row[f"{family_name}_train_{args.correlation}"] = train_score
                                row[f"{family_name}_heldout_{args.correlation}"] = heldout_score

                            for metric_name in FIXED_METRICS:
                                row[f"{metric_name}_train_{args.correlation}"] = correlation_score(
                                    labels_train,
                                    metric_arrays_all[metric_name][train_indices],
                                    args.correlation,
                                )
                                row[f"{metric_name}_heldout_{args.correlation}"] = correlation_score(
                                    labels_all[heldout],
                                    metric_arrays_all[metric_name][heldout],
                                    args.correlation,
                                )

                            detail_rows.append(row)
                            seed_rows_by_p[p_value].append(row)

                    for p_value, setting_rows in sorted(seed_rows_by_p.items()):
                        summary_row = {
                            "model": model,
                            "dataset": dataset,
                            "selection_scope": selection_scope,
                            "p": p_value,
                            "train_ratio": ratio_key,
                            "num_nodes": settings_by_p[p_value]["num_nodes"],
                            "num_seeds": len(setting_rows),
                        }
                        for family_name in FAMILY_CANDIDATES:
                            summary_row[f"{family_name}_train_{args.correlation}_mean"] = safe_mean(
                                [row[f"{family_name}_train_{args.correlation}"] for row in setting_rows]
                            )
                            summary_row[f"{family_name}_heldout_{args.correlation}_mean"] = safe_mean(
                                [row[f"{family_name}_heldout_{args.correlation}"] for row in setting_rows]
                            )
                        for metric_name in FIXED_METRICS:
                            summary_row[f"{metric_name}_train_{args.correlation}_mean"] = safe_mean(
                                [row[f"{metric_name}_train_{args.correlation}"] for row in setting_rows]
                            )
                            summary_row[f"{metric_name}_heldout_{args.correlation}_mean"] = safe_mean(
                                [row[f"{metric_name}_heldout_{args.correlation}"] for row in setting_rows]
                            )
                        summary_rows.append(summary_row)
                        dataset_grouped_rows[(model, dataset, selection_scope, ratio_key)].append(summary_row)

    for (model, dataset, selection_scope, ratio_key), rows in sorted(dataset_grouped_rows.items()):
        dataset_row = {
            "model": model,
            "dataset": dataset,
            "selection_scope": selection_scope,
            "train_ratio": ratio_key,
            "num_settings": len(rows),
        }
        for family_name in FAMILY_CANDIDATES:
            dataset_row[f"{family_name}_train_{args.correlation}_mean"] = safe_mean(
                [row[f"{family_name}_train_{args.correlation}_mean"] for row in rows]
            )
            dataset_row[f"{family_name}_heldout_{args.correlation}_mean"] = safe_mean(
                [row[f"{family_name}_heldout_{args.correlation}_mean"] for row in rows]
            )
        for metric_name in FIXED_METRICS:
            dataset_row[f"{metric_name}_train_{args.correlation}_mean"] = safe_mean(
                [row[f"{metric_name}_train_{args.correlation}_mean"] for row in rows]
            )
            dataset_row[f"{metric_name}_heldout_{args.correlation}_mean"] = safe_mean(
                [row[f"{metric_name}_heldout_{args.correlation}_mean"] for row in rows]
            )
        dataset_rows.append(dataset_row)

    for (model, dataset, selection_scope, p_value, ratio_key, family_name), counts in sorted(frequency_counter.items()):
        total = sum(counts.values())
        for metric_name in FAMILY_CANDIDATES[family_name]:
            frequency_rows.append(
                {
                    "model": model,
                    "dataset": dataset,
                    "selection_scope": selection_scope,
                    "p": p_value,
                    "train_ratio": ratio_key,
                    "family": family_name,
                    "metric": metric_name,
                    "count": counts.get(metric_name, 0),
                    "fraction": counts.get(metric_name, 0) / total if total else float("nan"),
                }
            )

    write_csv(
        args.output_dir / "detail.csv",
        detail_rows,
        [
            "model",
            "dataset",
            "selection_scope",
            "p",
            "train_ratio",
            "seed",
            "num_nodes",
            "num_train",
        ]
        + [
            field
            for family_name in family_order
            for field in (
                f"{family_name}_metric",
                f"{family_name}_train_{args.correlation}",
                f"{family_name}_heldout_{args.correlation}",
            )
        ]
        + [
            field
            for metric_name in fixed_metric_order
            for field in (
                f"{metric_name}_train_{args.correlation}",
                f"{metric_name}_heldout_{args.correlation}",
            )
        ],
    )
    write_csv(
        args.output_dir / "summary_by_setting.csv",
        summary_rows,
        [
            "model",
            "dataset",
            "selection_scope",
            "p",
            "train_ratio",
            "num_nodes",
            "num_seeds",
        ]
        + [
            field
            for family_name in family_order
            for field in (
                f"{family_name}_train_{args.correlation}_mean",
                f"{family_name}_heldout_{args.correlation}_mean",
            )
        ]
        + [
            field
            for metric_name in fixed_metric_order
            for field in (
                f"{metric_name}_train_{args.correlation}_mean",
                f"{metric_name}_heldout_{args.correlation}_mean",
            )
        ],
    )
    write_csv(
        args.output_dir / "summary_by_dataset.csv",
        dataset_rows,
        ["model", "dataset", "selection_scope", "train_ratio", "num_settings"]
        + [
            field
            for family_name in family_order
            for field in (
                f"{family_name}_train_{args.correlation}_mean",
                f"{family_name}_heldout_{args.correlation}_mean",
            )
        ]
        + [
            field
            for metric_name in fixed_metric_order
            for field in (
                f"{metric_name}_train_{args.correlation}_mean",
                f"{metric_name}_heldout_{args.correlation}_mean",
            )
        ],
    )
    write_csv(
        args.output_dir / "selection_frequency.csv",
        frequency_rows,
        [
            "model",
            "dataset",
            "selection_scope",
            "p",
            "train_ratio",
            "family",
            "metric",
            "count",
            "fraction",
        ],
    )

    print(f"Wrote detailed results to {args.output_dir / 'detail.csv'}")
    print(f"Wrote per-setting summary to {args.output_dir / 'summary_by_setting.csv'}")
    print(f"Wrote dataset summary to {args.output_dir / 'summary_by_dataset.csv'}")
    print(f"Wrote selection frequencies to {args.output_dir / 'selection_frequency.csv'}")


if __name__ == "__main__":
    main()
