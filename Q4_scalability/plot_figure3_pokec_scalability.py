#!/usr/bin/env python3
"""Generate Figure 3 for the Pokec scalability and approximation experiment.

Run this script from the repository root, or from any directory:

    python Q4_scalability/plot_figure3_pokec_scalability.py

Use --output to write the PDF somewhere else.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "Q4_scalability" / "results" / "scala_pokec_exact_approx.pdf"
DEFAULT_RESULTS = REPO_ROOT / "Q4_scalability" / "results" / "pokec_scalability.csv"
SECONDS_PER_DAY = 24 * 60 * 60
SEVEN_DAYS_SECONDS = 7 * 24 * 60 * 60
GREEN = "#4daf4a"
BLUE = "#377eb8"
ORANGE = "#ff7f00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the Figure 3 Pokec scalability PDF."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS,
        help=f"Canonical result CSV. Default: {DEFAULT_RESULTS}",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output PDF path. Default: {DEFAULT_OUTPUT}",
    )
    return parser.parse_args()


def load_results(path: Path) -> tuple[dict[str, list[tuple[int, int, float]]], dict[str, tuple[int, int, float]]]:
    completed: dict[str, list[tuple[int, int, float]]] = {}
    timeouts: dict[str, tuple[int, int, float]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            method = row["method"]
            nodes = int(row["nodes"])
            edges = int(row["edges"])
            if row["status"] == "completed":
                completed.setdefault(method, []).append(
                    (nodes, edges, float(row["runtime_seconds"]))
                )
            elif row["status"] == "out_of_time":
                timeouts[method] = (nodes, edges, SEVEN_DAYS_SECONDS)
    for rows in completed.values():
        rows.sort()
    return completed, timeouts


def add_series(ax: plt.Axes, data: list[tuple[int, int, float]], **kwargs: object) -> None:
    nodes = [row[0] for row in data]
    seconds = [row[2] for row in data]
    ax.plot(nodes, seconds, **kwargs)


def days_label(seconds: float) -> str:
    return f"{seconds / SECONDS_PER_DAY:.1f}d"


def main() -> None:
    args = parse_args()
    completed, timeouts = load_results(args.results.resolve())
    exact_ours = completed["BiFiPeel"]
    exact_naive = completed["Naive"]
    sampling_approx = completed["Sampling-Approx"]
    exact_ours_timeout = timeouts["BiFiPeel"]
    exact_naive_timeout = timeouts["Naive"]
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 22,
            "axes.labelsize": 28,
            "legend.fontsize": 17,
            "xtick.labelsize": 26,
            "ytick.labelsize": 26,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(9.9, 3.65))

    add_series(
        ax,
        sampling_approx,
        label="Sampling-Approx",
        color=GREEN,
        marker="o",
        linestyle="--",
        linewidth=3.2,
        markersize=9.5,
    )
    add_series(
        ax,
        exact_ours,
        label="Exact BiFiPeel",
        color=BLUE,
        marker="s",
        linestyle="--",
        linewidth=3.2,
        markersize=9.5,
    )
    add_series(
        ax,
        exact_naive,
        label="Exact Naive",
        color=ORANGE,
        marker="^",
        linestyle="-",
        linewidth=3.2,
        markersize=9.5,
    )
    ax.scatter(
        [exact_naive_timeout[0]],
        [exact_naive_timeout[2]],
        label="_nolegend_",
        marker="^",
        facecolors="none",
        edgecolors=ORANGE,
        linewidths=3.0,
        s=160,
        zorder=5,
    )
    ax.scatter(
        [exact_ours_timeout[0]],
        [exact_ours_timeout[2]],
        label="_nolegend_",
        marker="s",
        facecolors="none",
        edgecolors=BLUE,
        linewidths=3.0,
        s=160,
        zorder=5,
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(8_000, 1_000_000)
    ax.set_ylim(1, 20_000_000)
    ax.set_xlabel("Number of nodes")
    ax.set_ylabel("Running time\n(seconds)", fontsize=24, labelpad=10)
    ax.yaxis.set_label_coords(-0.125, 0.43)

    ax.set_xticks([10_000, 100_000, 1_000_000])
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_yticks([1, 1_000, 1_000_000])
    ax.yaxis.set_major_formatter(LogFormatterMathtext())

    ax.grid(True, which="major", linestyle="-", alpha=0.35)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.99, 0.02),
        ncol=1,
        frameon=True,
        framealpha=0.9,
        borderaxespad=0.2,
        borderpad=0.35,
        handlelength=1.5,
        labelspacing=0.30,
    )
    ax.text(
        exact_naive_timeout[0] * 1.06,
        exact_naive_timeout[2] * 1.12,
        ">7d",
        color=ORANGE,
        fontsize=20,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    ax.text(
        exact_ours_timeout[0] * 0.92,
        exact_ours_timeout[2] * 1.22,
        ">7d",
        color=BLUE,
        fontsize=20,
        fontweight="bold",
        ha="right",
        va="bottom",
    )
    sampling_last = sampling_approx[-1]
    ax.text(
        sampling_last[0] * 1.04,
        sampling_last[2] * 0.85,
        days_label(sampling_last[2]),
        color=GREEN,
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="top",
    )
    exact_last = exact_ours[-1]
    ax.text(
        exact_last[0] * 0.86,
        exact_last[2] * 1.55,
        days_label(exact_last[2]),
        color=BLUE,
        fontsize=18,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    fig.subplots_adjust(left=0.17, right=0.985, bottom=0.28, top=0.84)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
