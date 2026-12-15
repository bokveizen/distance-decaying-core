"""Plot the published summaries or normalize a new set of complete Q5 logs."""
import argparse
from pathlib import Path
import re

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT = "2_2_0.01"
SETTINGS = {
    "GF": ("1_2_0.01", "3_2_0.01"),
    "LF": ("2_1_0.01", "2_3_0.01"),
    "FB": ("2_2_0.001", "2_2_0.1"),
}
DIRECTIONS = ["decrease", "increase"]


def runtime(folder, config):
    path = folder / (config + ".log")
    matches = re.findall(r"^Running time: ([0-9.]+) milliseconds", path.read_text(), re.M)
    if len(matches) != 1 or float(matches[0]) <= 0:
        raise ValueError(f"Expected one positive runtime in {path}")
    return float(matches[0])


def summarize(logs):
    ratios = []
    for folder in sorted(p for p in logs.iterdir() if p.is_dir()):
        base = runtime(folder, DEFAULT)
        for parameter, configs in SETTINGS.items():
            for setting, config in zip(DIRECTIONS, configs):
                ratios.append((parameter, setting, runtime(folder, config)/base))
    if not ratios:
        raise ValueError(f"No graph directories in {logs}")
    data = pd.DataFrame(ratios, columns=["parameter", "setting", "ratio"])
    return data.groupby(["parameter", "setting"], sort=False).ratio.agg(
        ["min", "max", "mean", lambda x: x.std(ddof=0)]
    ).set_axis(["min", "max", "mean", "std"], axis=1).reset_index()


def plot(data, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.65), layout="constrained")
    for ax, parameter in zip(axes, SETTINGS):
        rows = data[data.parameter == parameter].set_index("setting").loc[DIRECTIONS]
        ax.set_title({"GF": r"$h_{\mathrm{GF}}$", "LF": r"$h_{\mathrm{LF}}$",
                      "FB": r"$p_{\mathrm{FB}}$"}[parameter])
        ax.axhline(1, color="0.45", ls="--", lw=1)
        for key, color in [("min", "#007663"), ("max", "#bb4621")]:
            ax.plot([0, 2], rows[key], "_", ms=14, mew=2, color=color, label=key.title())
        ax.errorbar([0, 1, 2], [rows["mean"].iloc[0], 1, rows["mean"].iloc[1]],
                    yerr=[rows["std"].iloc[0], 0, rows["std"].iloc[1]],
                    fmt="o", color="#164779", capsize=4, label="Mean ± SD")
        ax.set_xticks([0, 1, 2], ["Dec.", "Default", "Inc."])
        ax.set_xlim(-.5, 2.5)
        ax.margins(y=.1)
    axes[0].set_ylabel("Relative runtime")
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--logs", type=Path, help="Directory with one subdirectory per graph")
    args = parser.parse_args()
    if args.logs:
        data = summarize(args.logs)
        print(data.to_csv(index=False), end="")
    else:
        data = pd.read_csv(HERE / "figure4_summary.csv")
    plot(data, args.output)
