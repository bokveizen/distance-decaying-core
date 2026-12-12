"""Paired percentile intervals from saved evaluation rows (Tables 2, 4–7, 15–16)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INFLUENCE = ROOT / "Q3_E1_influence"
DENSE = ROOT / "Q3_E2_dense_subgraph"
LANDMARK = ROOT / "Q3_E3_landmark/semi_supervised_landmark_results"


def interval(label, differences):
    x = differences.sort_index().to_numpy()
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError(f"Incomplete pairs for {label}")
    rng = np.random.default_rng(2027)
    draws = x[rng.integers(len(x), size=(10000, len(x)))].mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(comparison=label, graphs=len(x), mean=x.mean(), low=lo, high=hi)


def compare():
    results = []
    scores = pd.read_csv(INFLUENCE / "semi_supervised_results_q3e1_revision/detail.csv")
    for model, df in scores.query("selection_scope == 'setting' and train_ratio == .05").groupby("model"):
        delta = df.fcore_heldout_spearman - df.khcore_heldout_spearman
        results.append(interval(model, delta.groupby(df.dataset).mean()))

    rr = pd.read_csv(next(INFLUENCE.glob("pipeline_im_results/ic10_pipeline_ratio020025030_kgrid_multiseed5_rr2000_5000_20000/grid_eval_detail_normalized.csv")))
    for budget, group in rr.query("candidate_ratio == .3 and seed_budget in [5, 10, 20]").groupby("seed_budget"):
        wide = group.pivot(index=["dataset", "parameter", "base_seed"], columns="method", values="norm_eval_spread")
        for baseline in ["khcore_auto", "full_graph"]:
            delta = wide.fcore_auto - wide[baseline]
            assert len(delta) == 500 and delta.notna().all()
            results.append(interval(f"spread {budget} vs {baseline}", delta.groupby(level=0).mean()))

    real = pd.read_csv(DENSE / "heldout_tiebreak_ss_results/eval_detail.csv")
    for size, group in [("pooled", real), *real.groupby("candidate_fraction")]:
        wide = group.pivot(index=["dataset", "split_seed", "candidate_fraction"], columns="method", values="norm_test_avg_degree")
        for baseline in ["khcore_ss", "default"]:
            delta = wide.fcore_ss - wide[baseline]
            assert delta.notna().all()
            results.append(interval(f"density {size} vs {baseline}", delta.groupby(level=0).mean()))

    errors = pd.read_csv(LANDMARK / "selection_summary.csv").pivot(
        index=["dataset", "budget", "pair_seed"], columns="family", values="selected_test_error")
    results.append(interval("landmark error", (errors.fcore-errors.khcore).groupby(level=0).mean()))

    path = DENSE / "semi_supervised_synthetic_scaled2000_results"
    test = pd.read_csv(path / "test_detail.csv")
    selected = pd.read_csv(path / "selection_summary.csv")
    chosen = test.merge(selected[["config", "family", "selected_metric"]],
                        left_on=["config", "family", "metric"], right_on=["config", "family", "selected_metric"])
    for config, group in chosen.groupby("config"):
        wide = group.pivot(index="graph_index", columns="family", values="auroc")
        assert len(wide) == 10
        results.append(interval(config, wide.fcore - wide.khcore))
    return pd.DataFrame(results)


if __name__ == "__main__":
    print(compare().to_csv(index=False), end="")
