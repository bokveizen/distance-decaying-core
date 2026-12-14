#!/usr/bin/env python3
"""Aggregate fixed-ratio/fixed-budget pipeline influence sweep outputs."""

import argparse
import sys
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path


sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))
from experiment_output import rerun_directory

METHODS_NO_DEGREE = [
    "trussness",
    "cliqueness",
    "khcore_auto",
    "fcore_auto",
    "random",
    "full_graph",
    "khcore_oracle",
    "fcore_oracle",
]
STRUCTURED_NONORACLE = ["trussness", "cliqueness", "khcore_auto", "fcore_auto"]
NONORACLE_NO_DEGREE = STRUCTURED_NONORACLE + ["random"]


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_config(path):
    config = {}
    if not path.exists():
        return config
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            config[key] = value
    return config


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def format_float(value):
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    return f"{float(value):.12g}"


def collect_run_dirs(root):
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and (path / "summary_by_ratio.csv").exists() and (path / "eval_detail.csv").exists()
    )


def build_long_rows(run_dirs):
    rows = []
    for run_dir in run_dirs:
        config = parse_config(run_dir / "RUN_CONFIG")
        seed_budget = config.get("seed_budget", "")
        for row in read_csv(run_dir / "summary_by_ratio.csv"):
            if row["method"] == "degree":
                continue
            out = {
                "run_dir": run_dir.name,
                "seed_budget": seed_budget,
                "candidate_ratio": row["candidate_ratio"],
            }
            out.update(row)
            rows.append(out)
    return rows


def build_wide_rows(long_rows):
    grouped = defaultdict(dict)
    methods = sorted({row["method"] for row in long_rows}, key=lambda method: METHODS_NO_DEGREE.index(method))
    for row in long_rows:
        key = (row["seed_budget"], row["candidate_ratio"])
        grouped[key][row["method"]] = row

    rows = []
    for (seed_budget, ratio), by_method in sorted(grouped.items(), key=lambda item: (int(item[0][0]), float(item[0][1]))):
        out = {"seed_budget": seed_budget, "candidate_ratio": ratio}
        for method in methods:
            row = by_method.get(method)
            out[f"{method}_geomean"] = row["geomean_norm_eval_spread"] if row else ""
            out[f"{method}_mean"] = row["mean_norm_eval_spread"] if row else ""

        fcore = safe_float(by_method.get("fcore_auto", {}).get("geomean_norm_eval_spread"))
        khcore = safe_float(by_method.get("khcore_auto", {}).get("geomean_norm_eval_spread"))
        baseline_scores = [
            safe_float(by_method.get(method, {}).get("geomean_norm_eval_spread"))
            for method in NONORACLE_NO_DEGREE
            if method != "fcore_auto"
        ]
        valid_baselines = [score for score in baseline_scores if not math.isnan(score)]
        best_other = max(valid_baselines) if valid_baselines else float("nan")
        out["fcore_margin_over_khcore_geomean"] = format_float(fcore - khcore)
        out["fcore_margin_over_best_nondegree_nonoracle_geomean"] = format_float(fcore - best_other)
        rows.append(out)
    return rows


def normalized_eval_rows(run_dirs):
    rows = []
    full_by_setting = {}
    raw_rows = []
    for run_dir in run_dirs:
        config = parse_config(run_dir / "RUN_CONFIG")
        for row in read_csv(run_dir / "eval_detail.csv"):
            row = dict(row)
            row["run_dir"] = run_dir.name
            row["seed_budget"] = row.get("seed_budget") or config.get("seed_budget", "")
            raw_rows.append(row)
            if row["method"] == "full_graph":
                key = (
                    row["run_dir"],
                    row["dataset"],
                    row["parameter"],
                    row["seed_budget"],
                    row["candidate_ratio"],
                    row.get("base_seed", "0"),
                )
                full_by_setting[key] = safe_float(row["eval_spread"])

    for row in raw_rows:
        key = (
            row["run_dir"],
            row["dataset"],
            row["parameter"],
            row["seed_budget"],
            row["candidate_ratio"],
            row.get("base_seed", "0"),
        )
        full_eval = full_by_setting.get(key, float("nan"))
        eval_spread = safe_float(row["eval_spread"])
        row["full_eval_spread"] = format_float(full_eval)
        row["norm_eval_spread"] = format_float(eval_spread / full_eval) if full_eval > 0 else "nan"
        rows.append(row)
    return rows


def build_winner_rows(eval_rows):
    scopes = {
        "structured_no_degree": STRUCTURED_NONORACLE,
        "nonoracle_no_degree": NONORACLE_NO_DEGREE,
    }
    grouped = defaultdict(list)
    for row in eval_rows:
        score = safe_float(row["norm_eval_spread"])
        if math.isnan(score):
            continue
        key = (
            row["seed_budget"],
            row["candidate_ratio"],
            row["dataset"],
            row["parameter"],
            row.get("base_seed", "0"),
        )
        grouped[key].append((row["method"], score))

    rows = []
    for (seed_budget, ratio), keys in group_keys_by_setting(grouped).items():
        for scope, methods in scopes.items():
            win_weight = Counter()
            unique_best = Counter()
            total = 0
            for key in keys:
                candidates = [(method, score) for method, score in grouped[key] if method in methods]
                if not candidates:
                    continue
                best = max(score for _, score in candidates)
                winners = [method for method, score in candidates if abs(score - best) <= 1e-12]
                for method in winners:
                    win_weight[method] += 1.0 / len(winners)
                if len(winners) == 1:
                    unique_best[winners[0]] += 1
                total += 1
            for method in methods:
                rows.append(
                    {
                        "seed_budget": seed_budget,
                        "candidate_ratio": ratio,
                        "scope": scope,
                        "method": method,
                        "win_weight": format_float(win_weight[method]),
                        "unique_best_count": unique_best[method],
                        "settings": total,
                        "win_fraction": format_float(win_weight[method] / total if total else 0.0),
                    }
                )
    return rows


def group_keys_by_setting(grouped):
    by_setting = defaultdict(list)
    for key in grouped:
        seed_budget, ratio = key[0], key[1]
        by_setting[(seed_budget, ratio)].append(key)
    return by_setting


def build_selection_rows(run_dirs):
    rows = []
    for run_dir in run_dirs:
        config = parse_config(run_dir / "RUN_CONFIG")
        path = run_dir / "selection_frequency.csv"
        if not path.exists():
            continue
        for row in read_csv(path):
            out = {
                "run_dir": run_dir.name,
                "seed_budget": config.get("seed_budget", ""),
                "candidate_ratios": config.get("candidate_ratios", ""),
            }
            out.update(row)
            rows.append(out)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()

    args.root = rerun_directory(args.root)
    run_dirs = collect_run_dirs(args.root)
    if not run_dirs:
        raise SystemExit(f"No completed run dirs found under {args.root}")

    long_rows = build_long_rows(run_dirs)
    wide_rows = build_wide_rows(long_rows)
    eval_rows = normalized_eval_rows(run_dirs)
    winner_rows = build_winner_rows(eval_rows)
    selection_rows = build_selection_rows(run_dirs)

    long_fields = [
        "run_dir",
        "seed_budget",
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
    ]
    wide_fields = list(wide_rows[0].keys()) if wide_rows else []
    eval_fields = list(eval_rows[0].keys()) if eval_rows else []
    winner_fields = [
        "seed_budget",
        "candidate_ratio",
        "scope",
        "method",
        "win_weight",
        "unique_best_count",
        "settings",
        "win_fraction",
    ]
    selection_fields = list(selection_rows[0].keys()) if selection_rows else []

    write_csv(args.root / "grid_summary_long.csv", long_rows, long_fields)
    write_csv(args.root / "grid_summary_wide.csv", wide_rows, wide_fields)
    write_csv(args.root / "grid_eval_detail_normalized.csv", eval_rows, eval_fields)
    write_csv(args.root / "grid_winner_counts_no_degree.csv", winner_rows, winner_fields)
    if selection_rows:
        write_csv(args.root / "grid_selection_frequency.csv", selection_rows, selection_fields)

    print(f"Aggregated {len(run_dirs)} runs under {args.root}")
    print(f"Wrote {args.root / 'grid_summary_long.csv'}")
    print(f"Wrote {args.root / 'grid_summary_wide.csv'}")
    print(f"Wrote {args.root / 'grid_eval_detail_normalized.csv'}")
    print(f"Wrote {args.root / 'grid_winner_counts_no_degree.csv'}")
    if selection_rows:
        print(f"Wrote {args.root / 'grid_selection_frequency.csv'}")


if __name__ == "__main__":
    main()
