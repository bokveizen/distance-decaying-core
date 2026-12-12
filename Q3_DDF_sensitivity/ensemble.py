"""Generate six-DDF rankings or aggregate the five saved Table 8 experiments."""
from pathlib import Path
import argparse
import math

import pandas as pd

HERE = Path(__file__).resolve().parent
MEMBERS = ("poly_1", "poly_5", "poly_10", "exp_2", "exp_5", "exp_10")


def combine(scores):
    """Accept a mapping from configuration names to node-score mappings."""
    nodes = sorted(scores[MEMBERS[0]])
    if not nodes:
        raise ValueError("Empty graph")
    normalized = []
    for name in MEMBERS:
        col = scores[name]
        if col.keys() != scores[MEMBERS[0]].keys():
            raise ValueError(f"Inconsistent nodes in {name}")
        if not all(math.isfinite(x) and x >= 0 for x in col.values()):
            raise ValueError(f"Invalid coreness in {name}")
        maximum = max(col.values()) or 1.0
        normalized.append({u: v / maximum for u, v in col.items()})
    return {u: sum(col[u] for col in normalized) / len(MEMBERS) for u in nodes}


def aggregate():
    """Equal weights for each setting. Normalize gains before averaging."""
    def read(task, rows):
        df = pd.read_csv(HERE / "ensemble" / (task + ".csv"))
        if len(df) != rows or df.isna().any().any():
            raise ValueError(f"Incomplete {task} evaluation")
        return df
    real = read("real", 120)
    return {
        "IC Spearman": read("ic", 10).heldout_spearman.mean(),
        "Spread gain (%)": 100 * (read("spread", 30).normalized_eval_spread.mean()-1),
        "Planted AUROC (%)": 100 * read("planted", 12).heldout_auroc.mean(),
        "Test average degree gain (%)": 100 * ((real.norm6 / real.charikar_default).mean()-1),
        "Landmark relative error": read("landmarks", 50).mean_error.mean(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Graph directory containing the six metric files")
    args = parser.parse_args()
    if args.directory:
        scores = {}
        for name in MEMBERS:
            with (args.directory / (name + ".txt")).open() as file:
                scores[name] = {int(u): float(x) for u, x in (line.split() for line in file if line.strip())}
        for node, score in combine(scores).items():
            print(node, score)
    else:
        for metric, value in aggregate().items():
            print(metric, value)
