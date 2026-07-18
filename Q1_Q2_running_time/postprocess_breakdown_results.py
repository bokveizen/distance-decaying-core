#!/usr/bin/env python3
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple


LOG_NAME_RE = re.compile(r"(?P<program>.+)\.rep(?P<rep>[0-9]+)\.log$")
NUMBER_RE = re.compile(r"([-+]?[0-9]+(?:\.[0-9]+)?)")
PERCENT_RE = re.compile(r"\(([-+]?[0-9]+(?:\.[0-9]+)?)% of ")
ERROR_RE = re.compile(
    r"(Command terminated|segmentation|segfault|failed|exception|traceback|error:)",
    re.IGNORECASE,
)

TOP_LEVEL_SETS = (
    (
        "initial_centrality",
        "incremental_node_removal",
        "fallback_batch_removal",
        "fallback_recomputation",
        "bookkeeping_other",
    ),
    (
        "initial_sampled_state_build",
        "approx_filter_updates",
        "batch_graph_removal",
        "sampled_state_rebuild",
        "selection_bookkeeping_other",
    ),
    (
        "initial_sampled_centrality",
        "batch_graph_removal",
        "sampled_apsp_rebuild",
        "selection_bookkeeping_other",
    ),
)

INCREMENTAL_DETAIL_SET = (
    "nr_source_bfs_levels",
    "nr_setup_copies",
    "nr_graph_clone_remove",
    "nr_graph_commit_move",
    "gf_1hop_checks",
    "gf_1hop_updates",
    "gf_multihop_checks",
    "gf_multihop_local_refresh",
    "gf_multihop_remaining_updates",
    "lf_setup",
    "lf_local_node_refresh",
    "lf_remaining_set_prepare",
    "lf_classification",
    "lf_fast_updates",
    "lf_slow_recomputation",
    "incremental_residual",
)

APPROX_FILTER_DETAIL_SET = (
    "approx_filter_scan_decisions",
    "approx_filter_graph_removal",
    "approx_filter_refresh_bfs",
    "approx_filter_sample_replacement",
    "approx_filter_cleanup",
    "approx_filter_residual",
)

MS_PREFIXES = (
    ("Running time:", "running_time"),
    ("Time used for initial centrality computation:", "initial_centrality"),
    ("Time used for incremental node removal updates:", "incremental_node_removal"),
    ("Time used for from-scratch fallback batch removal:", "fallback_batch_removal"),
    ("Time used for from-scratch fallback recomputation:", "fallback_recomputation"),
    ("Time used for bookkeeping/other:", "bookkeeping_other"),
    ("Nested local-filter neighborhood refresh:", "lf_local_node_refresh"),
    ("Nested local-filter fast updates:", "lf_fast_updates"),
    ("Nested local-filter slow recomputation:", "lf_slow_recomputation"),
    ("Time used for local-filter neighborhood refresh:", "lf_local_node_refresh"),
    ("Time used for local-filter fast updates:", "lf_fast_updates"),
    ("Time used for local-filter slow recomputation:", "lf_slow_recomputation"),
    ("Detailed incremental source BFS/levels:", "nr_source_bfs_levels"),
    ("Detailed incremental setup/copies:", "nr_setup_copies"),
    ("Detailed incremental graph clone/remove:", "nr_graph_clone_remove"),
    ("Detailed incremental graph commit/move:", "nr_graph_commit_move"),
    ("Detailed GF 1-hop checks:", "gf_1hop_checks"),
    ("Detailed GF 1-hop updates:", "gf_1hop_updates"),
    ("Round time GF 1-hop:", "gf_1hop_round"),
    ("Round time GF 2-hop:", "gf_2hop_round"),
    ("Round time GF multi-hop:", "gf_multihop_round"),
    ("Detailed GF multi-hop checks:", "gf_multihop_checks"),
    ("Detailed GF multi-hop local refresh:", "gf_multihop_local_refresh"),
    ("Detailed GF multi-hop remaining updates:", "gf_multihop_remaining_updates"),
    ("Detailed LF setup:", "lf_setup"),
    ("Detailed LF local-node refresh:", "lf_local_node_refresh"),
    ("Detailed LF remaining-set prepare:", "lf_remaining_set_prepare"),
    ("Detailed LF classification:", "lf_classification"),
    ("Detailed LF fast updates:", "lf_fast_updates"),
    ("Detailed LF slow recomputation:", "lf_slow_recomputation"),
    ("Round time LF path:", "lf_round"),
    ("Round time fallback batches:", "fallback_round"),
    ("Round time early stop:", "early_stop_round"),
    ("Round time fallback plus early stop:", "fallback_plus_early_round"),
    ("Detailed incremental residual:", "incremental_residual"),
    ("Time used for initial sampled state build:", "initial_sampled_state_build"),
    ("Time used for approximate filter updates:", "approx_filter_updates"),
    ("Time used for large-batch graph removal:", "batch_graph_removal"),
    ("Time used for sampled state rebuild after large batches:", "sampled_state_rebuild"),
    ("Time used for selection/bookkeeping/other:", "selection_bookkeeping_other"),
    ("Detailed approximate filter scan/decisions:", "approx_filter_scan_decisions"),
    ("Detailed approximate single-node graph removals:", "approx_filter_graph_removal"),
    ("Detailed approximate refreshed sampled-source BFS:", "approx_filter_refresh_bfs"),
    ("Detailed approximate removed/replacement samples:", "approx_filter_sample_replacement"),
    ("Detailed approximate distance cleanup:", "approx_filter_cleanup"),
    ("Detailed approximate filter residual:", "approx_filter_residual"),
    ("Time used for initial sampled APSP centrality:", "initial_sampled_centrality"),
    ("Time used for batch graph removal:", "batch_graph_removal"),
    ("Time used for sampled APSP recomputation:", "sampled_apsp_rebuild"),
)

COUNT_PREFIXES = (
    ("Incremental nodeRemoval invocations:", "incremental_node_removal_invocations"),
    ("Local-filter path invocations:", "local_filter_path_invocations"),
    ("Local filter local nodes refreshed:", "lf_local_nodes_refreshed"),
    ("Local filter candidate nodes classified:", "lf_candidate_nodes_classified"),
    ("Local filter slow nodes:", "lf_slow_nodes"),
    ("From-scratch fallback count:", "fallback_count"),
    ("From-scratch fallback removed nodes:", "fallback_removed_nodes"),
    ("From-scratch fallback recomputed nodes:", "fallback_recomputed_nodes"),
    ("Early stopping count:", "early_stop_count"),
    ("Early stopping skipped nodes:", "early_stopping_skipped_nodes"),
    ("Naive peeling rounds:", "naive_peeling_rounds"),
    ("Sampled recomputation count:", "sampled_recompute_count"),
    ("Batch removed nodes:", "batch_removed_nodes"),
    ("Recomputed active-node total:", "recomputed_active_node_total"),
    ("Approximate filter update invocations:", "approx_filter_update_invocations"),
    ("Large-batch rebuild count:", "large_batch_rebuild_count"),
    ("Large-batch removed nodes:", "large_batch_removed_nodes"),
    ("Rebuilt active-node total:", "rebuilt_active_node_total"),
    ("Approx fallback recomputation count:", "approx_fallback_recomputation_count"),
    ("Approx sampled targets total:", "approx_sampled_targets_total"),
    ("Approx filter nodeRemoval invocations:", "approx_filter_node_removal_invocations"),
    ("Approx filter refreshed sample BFS count:", "sampled_sources_refreshed"),
    ("Approx filter skipped sample count:", "samples_skipped_by_filter"),
    ("Approx filter removed sampled targets:", "removed_sampled_targets"),
    ("Approx filter sample replacements:", "sample_replacements"),
)


def parse_number(text: str) -> Optional[float]:
    match = NUMBER_RE.search(text)
    return float(match.group(1)) if match else None


def metric_rows_from_log(log_path: Path) -> Tuple[Dict[str, float], Dict[str, float], List[List[str]], str]:
    metrics: Dict[str, float] = {}
    shares: Dict[str, float] = {}
    raw_rows: List[List[str]] = []
    text = log_path.read_text(errors="replace")
    source = "legacy"

    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] in {"BREAKDOWN_MS", "BREAKDOWN_COUNT"}:
            source = "breakdown"
            metric = parts[1]
            unit = "ms" if parts[0] == "BREAKDOWN_MS" else "count"
            value = float(parts[2])
            metrics[metric] = value
            raw_rows.append([metric, unit, format_value(value, unit)])

    for line in text.splitlines():
        for prefix, metric in MS_PREFIXES:
            if line.startswith(prefix):
                value = parse_number(line[len(prefix):])
                if value is not None and metric not in metrics:
                    metrics[metric] = value
                    raw_rows.append([metric, "ms", format_value(value, "ms")])
                percent = PERCENT_RE.search(line)
                if percent:
                    shares[f"{metric}_share"] = float(percent.group(1))
                break

        for prefix, metric in COUNT_PREFIXES:
            if line.startswith(prefix):
                value = parse_number(line[len(prefix):])
                if value is not None and metric not in metrics:
                    metrics[metric] = value
                    raw_rows.append([metric, "count", format_value(value, "count")])
                break

        dynamic_count = parse_dynamic_count(line)
        if dynamic_count:
            metric, value = dynamic_count
            if metric not in metrics:
                metrics[metric] = value
                raw_rows.append([metric, "count", format_value(value, "count")])

        if line.startswith("Runtime share "):
            name, value = parse_runtime_share(line)
            if name is not None and value is not None:
                shares[name] = value

    return metrics, shares, raw_rows, source


def parse_dynamic_count(line: str) -> Optional[Tuple[str, float]]:
    patterns = (
        (r"Global filter layer nodes checked at ([0-9]+)-hop: ([0-9]+)", "gf_layer_nodes_checked_{}hop"),
        (r"Global filter affected nodes at ([0-9]+)-hop: ([0-9]+)", "gf_affected_nodes_{}hop"),
        (r"Global filter local nodes refreshed at ([0-9]+)-hop: ([0-9]+)", "gf_local_nodes_refreshed_{}hop"),
        (r"Global filter remaining nodes updated at ([0-9]+)-hop: ([0-9]+)", "gf_remaining_nodes_updated_{}hop"),
        (r"Global filter hit at ([0-9]+)-hop: ([0-9]+)", "gf_filter_hits_{}hop"),
        (r"Local filter fast nodes at ([0-9]+)-hop: ([0-9]+)", "lf_fast_nodes_{}hop"),
    )
    for pattern, template in patterns:
        match = re.match(pattern, line)
        if match:
            return template.format(match.group(1)), float(match.group(2))
    return None


def parse_runtime_share(line: str) -> Tuple[Optional[str], Optional[float]]:
    label = line.split(":", 1)[0]
    if label.startswith("Runtime share "):
        label = label[len("Runtime share "):]
    label = label.strip()
    value = parse_number(line.split(":", 1)[1])
    metric = {
        "initial centrality": "initial_centrality_share",
        "incremental node removal": "incremental_node_removal_share",
        "from-scratch fallback batch removal": "fallback_batch_removal_share",
        "from-scratch fallback recomputation": "fallback_recomputation_share",
        "bookkeeping/other": "bookkeeping_other_share",
        "approximate filter updates": "approx_filter_updates_share",
        "large-batch graph removal": "batch_graph_removal_share",
        "sampled state rebuild": "sampled_state_rebuild_share",
        "selection/bookkeeping/other": "selection_bookkeeping_other_share",
        "batch graph removal": "batch_graph_removal_share",
        "sampled APSP recomputation": "sampled_apsp_rebuild_share",
    }.get(label)
    return metric, value


def format_value(value: float, unit: str) -> str:
    if unit == "count" and float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}"


def write_csv(path: Path, header: List[str], rows: Iterable[List[str]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def discover_logs(results_dir: Path) -> List[Tuple[str, str, str, Path]]:
    logs_root = results_dir / "logs"
    if not logs_root.is_dir():
        raise SystemExit(f"Missing logs directory: {logs_root}")

    logs: List[Tuple[str, str, str, Path]] = []
    for log_path in sorted(logs_root.glob("*/*.log")):
        match = LOG_NAME_RE.match(log_path.name)
        if not match:
            continue
        logs.append((log_path.parent.name, match.group("program"), match.group("rep"), log_path))
    if not logs:
        raise SystemExit(f"No per-dataset log files found under {logs_root}")
    return logs


def validate_log(
    dataset: str,
    program: str,
    rep: str,
    log_path: Path,
    metrics: Dict[str, float],
    shares: Dict[str, float],
    time_tolerance_ms: float,
    share_tolerance_pct: float,
) -> List[List[str]]:
    rows: List[List[str]] = []
    text = log_path.read_text(errors="replace")

    def add(check: str, expected: Optional[float], actual: Optional[float], status: str, message: str) -> None:
        diff = ""
        if expected is not None and actual is not None:
            diff = f"{actual - expected:.6f}"
        rows.append([
            dataset,
            program,
            rep,
            check,
            "" if expected is None else f"{expected:.6f}",
            "" if actual is None else f"{actual:.6f}",
            diff,
            status,
            message,
        ])

    running_time = metrics.get("running_time")
    if running_time is None:
        add("running_time_present", None, None, "FAIL", "Missing Running time line")
    else:
        add("running_time_present", None, running_time, "PASS", "")

    if ERROR_RE.search(text):
        add("no_error_markers", None, None, "FAIL", "Log contains crash/error marker")
    else:
        add("no_error_markers", None, None, "PASS", "")

    top_set = first_complete_metric_set(metrics, TOP_LEVEL_SETS)
    if running_time is not None and top_set is not None:
        actual = sum(metrics[item] for item in top_set)
        status = "PASS" if abs(actual - running_time) <= time_tolerance_ms else "FAIL"
        add("top_level_sum", running_time, actual, status, ",".join(top_set))
    elif running_time is not None:
        add("top_level_sum", running_time, None, "FAIL", "Missing complete top-level breakdown")

    if all(item in metrics for item in INCREMENTAL_DETAIL_SET) and "incremental_node_removal" in metrics:
        expected = metrics["incremental_node_removal"]
        actual = sum(metrics[item] for item in INCREMENTAL_DETAIL_SET)
        status = "PASS" if abs(actual - expected) <= time_tolerance_ms else "FAIL"
        add("incremental_detail_sum", expected, actual, status, "")

    if all(item in metrics for item in APPROX_FILTER_DETAIL_SET) and "approx_filter_updates" in metrics:
        expected = metrics["approx_filter_updates"]
        actual = sum(metrics[item] for item in APPROX_FILTER_DETAIL_SET)
        status = "PASS" if abs(actual - expected) <= time_tolerance_ms else "FAIL"
        add("approx_filter_detail_sum", expected, actual, status, "")

    top_share_names = [f"{item}_share" for item in top_set] if top_set is not None else []
    if top_share_names and all(item in shares for item in top_share_names):
        actual = sum(shares[item] for item in top_share_names)
        status = "PASS" if abs(actual - 100.0) <= share_tolerance_pct else "FAIL"
        add("top_level_share_sum", 100.0, actual, status, "")

    return rows


def first_complete_metric_set(metrics: Dict[str, float], metric_sets: Iterable[Tuple[str, ...]]) -> Optional[Tuple[str, ...]]:
    for metric_set in metric_sets:
        if all(item in metrics for item in metric_set):
            return metric_set
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Post-process runtime-breakdown logs into machine-readable CSVs."
    )
    parser.add_argument("--results-dir", required=True, help="Directory containing logs/<dataset>/*.log")
    parser.add_argument("--time-tolerance-ms", type=float, default=0.05)
    parser.add_argument("--share-tolerance-pct", type=float, default=0.05)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    logs = discover_logs(results_dir)

    breakdown_raw_rows: List[List[str]] = []
    validation_rows: List[List[str]] = []
    grouped: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
    sources = defaultdict(int)

    for dataset, program, rep, log_path in logs:
        metrics, shares, rows, source = metric_rows_from_log(log_path)
        sources[source] += 1
        for metric, unit, value in rows:
            breakdown_raw_rows.append([dataset, program, rep, metric, unit, value])
            grouped[(dataset, program, metric, unit)].append(float(value))
        validation_rows.extend(
            validate_log(
                dataset,
                program,
                rep,
                log_path,
                metrics,
                shares,
                args.time_tolerance_ms,
                args.share_tolerance_pct,
            )
        )

    summary_rows = []
    for (dataset, program, metric, unit), values in sorted(grouped.items()):
        summary_rows.append([
            dataset,
            program,
            metric,
            unit,
            format_value(mean(values), unit),
            format_value(min(values), unit),
            format_value(max(values), unit),
        ])

    write_csv(
        results_dir / "breakdown_raw.csv",
        ["dataset", "program", "rep", "metric", "unit", "value"],
        breakdown_raw_rows,
    )
    write_csv(
        results_dir / "breakdown_summary.csv",
        ["dataset", "program", "metric", "unit", "avg", "min", "max"],
        summary_rows,
    )
    write_csv(
        results_dir / "breakdown_validation.csv",
        ["dataset", "program", "rep", "check", "expected", "actual", "diff", "status", "message"],
        validation_rows,
    )

    fail_count = sum(1 for row in validation_rows if row[7] == "FAIL")
    print(
        f"Processed {len(logs)} logs; wrote breakdown_raw.csv, "
        f"breakdown_summary.csv, breakdown_validation.csv"
    )
    print("Input formats: " + ", ".join(f"{key}={value}" for key, value in sorted(sources.items())))
    print(f"Validation failures: {fail_count}")
    return 1 if fail_count else 0


if __name__ == "__main__":
    sys.exit(main())
