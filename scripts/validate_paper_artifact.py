#!/usr/bin/env python3
"""Validate the compact Sampling-Approx results retained for the paper artifact."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ("poly1", "poly5", "poly10", "exp2", "exp5", "exp10")
FORBIDDEN_TOKENS = ("--approx-" + "max-samples", "approx_" + "max_samples")
TEXT_SUFFIXES = {".cpp", ".h", ".md", ".py", ".sh", ".txt"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def validate_approx_results() -> None:
    root = REPO_ROOT / "Q1_Q2_running_time" / "results" / "approx"
    for config in CONFIGS:
        result_dir = root / config
        runtime_rows = read_csv(result_dir / "runtime_raw.csv")
        require(runtime_rows, f"{config}: runtime_raw.csv is empty")
        status_rows = read_csv(result_dir / "status.csv")
        for row in status_rows:
            nodes = int(row["n_nodes"])
            samples = int(row["initial_sampled_targets"])
            require(
                samples == math.ceil(0.01 * nodes),
                f"{config}/{row['dataset']}: {samples} samples for {nodes} nodes",
            )
        paper_rows = read_csv(result_dir / "paper_results.csv")
        require(len(paper_rows) == 23, f"{config}: expected 23 paper-result rows")
        config_text = (result_dir / "run_config.txt").read_text()
        require("approx_sample_rate=0.01" in config_text, f"{config}: wrong sample rate")
        require("sampling=uncapped_ceil_rate_times_active_nodes" in config_text, f"{config}: capped configuration")


def validate_scalability_results() -> None:
    rows = read_csv(REPO_ROOT / "Q4_scalability" / "results" / "pokec_scalability.csv")
    sampling = {int(row["nodes"]): row for row in rows if row["method"] == "Sampling-Approx"}
    completed = sampling[640_000]
    require(completed["status"] == "completed", "640k Sampling-Approx run is not completed")
    require(int(completed["initial_sampled_targets"]) == 6_400, "640k run is not uncapped 1% sampling")
    require(math.isclose(float(completed["runtime_seconds"]), 200_131.688838), "640k runtime changed")
    larger = sampling[1_280_000]
    require(larger["status"] == "out_of_memory", "1.28m OOM status is missing")
    require(int(larger["initial_sampled_targets"]) == 12_800, "1.28m sample count is inconsistent")


def validate_sources() -> None:
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts or path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(errors="ignore")
        for token in FORBIDDEN_TOKENS:
            require(token not in text, f"obsolete capped option {token!r} in {path.relative_to(REPO_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    validate_approx_results()
    validate_scalability_results()
    validate_sources()
    print("Paper artifact validation passed.")


if __name__ == "__main__":
    main()
