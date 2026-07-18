#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple
import warnings

try:
    from scipy import stats
except ImportError as exc:
    raise SystemExit(
        "Error: scipy is required to compute Pearson, Spearman, and Kendall metrics. "
        "Install scipy, then rerun the benchmark summarizer."
    ) from exc


PROGRAMS = (
    "main_naive",
    "main_ours",
    "main_naive_approx",
    "main_ours_approx",
)

PAIRINGS = (
    ("main_naive", "main_ours", "ours_speedup_vs_naive_exact"),
    ("main_naive", "main_naive_approx", "naive_approx_speedup_vs_naive_exact"),
    ("main_ours", "main_ours_approx", "ours_approx_speedup_vs_ours_exact"),
    ("main_naive_approx", "main_ours_approx", "ours_approx_speedup_vs_naive_approx"),
)

BASELINE_PROGRAM = "main_ours"
APPROX_PROGRAMS = ("main_naive_approx", "main_ours_approx")


def read_dataset_list(path: Path) -> List[str]:
    datasets: List[str] = []
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        datasets.append(line)
    return datasets


def parse_log_runtime(log_path: Path) -> Tuple[float, Optional[float]]:
    runtime_ms: Optional[float] = None
    elapsed_seconds: Optional[float] = None
    for line in log_path.read_text().splitlines():
        if line.startswith("Running time: "):
            runtime_ms = float(line.split()[-2])
        elif line.startswith("elapsed_seconds="):
            elapsed_seconds = float(line.split("=", 1)[1])
    if runtime_ms is None:
        raise ValueError(f"Missing 'Running time:' line in {log_path}")
    return runtime_ms, elapsed_seconds


def parse_breakdown_metrics(log_path: Path) -> List[Tuple[str, str, float]]:
    metrics: List[Tuple[str, str, float]] = []
    for raw_line in log_path.read_text().splitlines():
        parts = raw_line.split()
        if len(parts) != 3:
            continue
        if parts[0] == "BREAKDOWN_MS":
            metrics.append((parts[1], "ms", float(parts[2])))
        elif parts[0] == "BREAKDOWN_COUNT":
            metrics.append((parts[1], "count", float(parts[2])))
    return metrics


def write_csv(path: Path, header: List[str], rows: List[List[str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def read_output_values(path: Path) -> Dict[int, float]:
    values: Dict[int, float] = {}
    for line_no, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"Malformed output line in {path}:{line_no}: {raw_line!r}")
        node_id = int(parts[0])
        value = float(parts[1])
        if node_id in values:
            raise ValueError(f"Duplicate node id {node_id} in {path}")
        values[node_id] = value
    return values


def aligned_output_vectors(baseline_path: Path, candidate_path: Path) -> Tuple[List[float], List[float]]:
    baseline = read_output_values(baseline_path)
    candidate = read_output_values(candidate_path)
    if baseline.keys() != candidate.keys():
        missing = sorted(set(baseline) - set(candidate))[:5]
        extra = sorted(set(candidate) - set(baseline))[:5]
        raise ValueError(
            f"Output node ids differ for {baseline_path} and {candidate_path}; "
            f"missing={missing}, extra={extra}"
        )
    node_ids = sorted(baseline)
    return [baseline[node_id] for node_id in node_ids], [candidate[node_id] for node_id in node_ids]


def format_metric(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.12f}"


def format_breakdown_value(value: float, unit: str) -> str:
    if unit == "count" and value.is_integer():
        return str(int(value))
    return f"{value:.6f}"


def mean_metric(values: Iterable[float]) -> float:
    values = list(values)
    finite_values = [value for value in values if not math.isnan(value)]
    return mean(finite_values) if finite_values else float("nan")


def correlation_metrics(baseline_values: List[float], candidate_values: List[float]) -> Tuple[float, float, float]:
    if len(baseline_values) != len(candidate_values):
        raise ValueError("Correlation vectors must have equal length")
    if len(baseline_values) < 2:
        return float("nan"), float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pearson = stats.pearsonr(baseline_values, candidate_values)[0]
        spearman = stats.spearmanr(baseline_values, candidate_values).correlation
        kendall = stats.kendalltau(baseline_values, candidate_values).correlation
    return float(pearson), float(spearman), float(kendall)


def mean_runtime(per_dataset_program: Dict[Tuple[str, str], List[Tuple[float, Optional[float]]]],
                 dataset: str,
                 program: str) -> float:
    return mean(item[0] for item in per_dataset_program[(dataset, program)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--dataset-list", required=True)
    parser.add_argument("--repeats", required=True, type=int)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    dataset_list = Path(args.dataset_list)
    repeats = args.repeats
    datasets = read_dataset_list(dataset_list)

    raw_rows: List[List[str]] = []
    runtime_summary_rows: List[List[str]] = []
    speedup_rows: List[List[str]] = []
    error_raw_rows: List[List[str]] = []
    error_summary_rows: List[List[str]] = []
    breakdown_raw_rows: List[List[str]] = []
    breakdown_summary_rows: List[List[str]] = []
    per_dataset_program: Dict[Tuple[str, str], List[Tuple[float, Optional[float]]]] = {}
    per_dataset_program_error: Dict[Tuple[str, str], List[Tuple[float, float, float]]] = {}
    per_breakdown_metric: Dict[Tuple[str, str, str, str], List[float]] = {}

    for dataset in datasets:
        for program in PROGRAMS:
            runtimes = []
            for rep in range(1, repeats + 1):
                log_path = results_dir / "logs" / dataset / f"{program}.rep{rep}.log"
                out_path = results_dir / "outs" / dataset / f"{program}.rep{rep}.txt"
                runtime_ms, elapsed_seconds = parse_log_runtime(log_path)
                runtimes.append((runtime_ms, elapsed_seconds))
                for metric, unit, value in parse_breakdown_metrics(log_path):
                    breakdown_raw_rows.append([
                        dataset,
                        program,
                        str(rep),
                        metric,
                        unit,
                        format_breakdown_value(value, unit),
                    ])
                    per_breakdown_metric.setdefault((dataset, program, metric, unit), []).append(value)
                raw_rows.append([
                    dataset,
                    program,
                    str(rep),
                    f"{runtime_ms:.3f}",
                    "" if elapsed_seconds is None else f"{elapsed_seconds:.3f}",
                    str(log_path.relative_to(results_dir)),
                    str(out_path.relative_to(results_dir)),
                ])
            per_dataset_program[(dataset, program)] = runtimes

            runtime_values = [item[0] for item in runtimes]
            elapsed_values = [item[1] for item in runtimes if item[1] is not None]
            runtime_summary_rows.append([
                dataset,
                program,
                f"{mean(runtime_values):.3f}",
                f"{min(runtime_values):.3f}",
                f"{max(runtime_values):.3f}",
                "" if not elapsed_values else f"{mean(elapsed_values):.3f}",
            ])

        speedup_row = [dataset]
        for base_program, contender_program, label in PAIRINGS:
            base_avg = mean_runtime(per_dataset_program, dataset, base_program)
            contender_avg = mean_runtime(per_dataset_program, dataset, contender_program)
            speedup = base_avg / contender_avg if contender_avg != 0 else float("inf")
            speedup_row.extend([
                f"{base_avg:.3f}",
                f"{contender_avg:.3f}",
                f"{speedup:.6f}",
            ])
        speedup_rows.append(speedup_row)

        for program in APPROX_PROGRAMS:
            metric_values = []
            for rep in range(1, repeats + 1):
                baseline_path = results_dir / "outs" / dataset / f"{BASELINE_PROGRAM}.rep{rep}.txt"
                candidate_path = results_dir / "outs" / dataset / f"{program}.rep{rep}.txt"
                baseline_values, candidate_values = aligned_output_vectors(baseline_path, candidate_path)
                pearson, spearman, kendall = correlation_metrics(baseline_values, candidate_values)
                metric_values.append((pearson, spearman, kendall))
                error_raw_rows.append([
                    dataset,
                    program,
                    str(rep),
                    format_metric(pearson),
                    format_metric(spearman),
                    format_metric(kendall),
                    str(baseline_path.relative_to(results_dir)),
                    str(candidate_path.relative_to(results_dir)),
                ])
            per_dataset_program_error[(dataset, program)] = metric_values
            error_summary_rows.append([
                dataset,
                program,
                format_metric(mean_metric(item[0] for item in metric_values)),
                format_metric(mean_metric(item[1] for item in metric_values)),
                format_metric(mean_metric(item[2] for item in metric_values)),
            ])

    for (dataset, program, metric, unit), values in sorted(per_breakdown_metric.items()):
        breakdown_summary_rows.append([
            dataset,
            program,
            metric,
            unit,
            format_breakdown_value(mean(values), unit),
            format_breakdown_value(min(values), unit),
            format_breakdown_value(max(values), unit),
        ])

    write_csv(
        results_dir / "runtime_raw.csv",
        ["dataset", "program", "rep", "running_time_ms", "elapsed_seconds", "log_path", "output_path"],
        raw_rows,
    )
    write_csv(
        results_dir / "runtime_summary.csv",
        ["dataset", "program", "avg_running_time_ms", "min_running_time_ms", "max_running_time_ms", "avg_elapsed_seconds"],
        runtime_summary_rows,
    )
    write_csv(
        results_dir / "speedup_summary.csv",
        [
            "dataset",
            "main_naive_avg_ms_for_ours_exact",
            "main_ours_avg_ms_for_ours_exact",
            "ours_speedup_vs_naive_exact",
            "main_naive_avg_ms_for_naive_approx",
            "main_naive_approx_avg_ms_for_naive_approx",
            "naive_approx_speedup_vs_naive_exact",
            "main_ours_avg_ms_for_ours_approx",
            "main_ours_approx_avg_ms_for_ours_approx",
            "ours_approx_speedup_vs_ours_exact",
            "main_naive_approx_avg_ms_for_ours_approx",
            "main_ours_approx_avg_ms_for_ours_approx_vs_naive_approx",
            "ours_approx_speedup_vs_naive_approx",
        ],
        speedup_rows,
    )
    write_csv(
        results_dir / "error_raw.csv",
        [
            "dataset",
            "program",
            "rep",
            "pearson",
            "spearman",
            "kendall",
            "baseline_output_path",
            "candidate_output_path",
        ],
        error_raw_rows,
    )
    write_csv(
        results_dir / "error_summary.csv",
        ["dataset", "program", "avg_pearson", "avg_spearman", "avg_kendall"],
        error_summary_rows,
    )
    write_csv(
        results_dir / "breakdown_raw.csv",
        ["dataset", "program", "rep", "metric", "unit", "value"],
        breakdown_raw_rows,
    )
    write_csv(
        results_dir / "breakdown_summary.csv",
        ["dataset", "program", "metric", "unit", "avg", "min", "max"],
        breakdown_summary_rows,
    )


if __name__ == "__main__":
    main()
