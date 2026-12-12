"""Check proceedings results from compact inputs. Run from the repository root."""
import sys

import numpy as np
import pandas as pd

from paired_intervals import compare, INFLUENCE, LANDMARK, ROOT
sys.path.insert(0, str(ROOT))
from Q3_DDF_sensitivity.ensemble import aggregate, combine, MEMBERS
from Q3_E3_landmark.semi_supervised_landmark_eval import heldout_pairs, sample_reachable_pairs


def check_pair_split():
    components = [list(range(20)), list(range(20, 31))]
    budgets, seeds = [5, 10], [0, 1]
    sample = set(zip(*sample_reachable_pairs(components, 180, seed=1000003)))
    tuning = set()
    for budget in budgets:
        for seed in seeds:
            pairs = sample_reachable_pairs(components, 25, seed=seed * 1009 + budget * 9176 + 17)
            tuning.update(zip(*pairs))
    test = set(zip(*heldout_pairs(components, 180, 25, budgets, seeds)))
    assert test == sample - tuning and 0 < len(test) < len(sample)
    assert all(a < b for a, b in test)


def check():
    check_pair_split()
    fig4 = pd.read_csv(ROOT / "Q5_hyperparam/figure4_summary.csv").set_index(["parameter", "setting"])
    expected = pd.MultiIndex.from_product([["GF", "LF", "FB"], ["decrease", "increase"]])
    assert fig4.index.equals(expected)
    assert (fig4["min"] <= fig4["mean"]).all() and (fig4["mean"] <= fig4["max"]).all()
    np.testing.assert_allclose(fig4["mean"], [1.020, 1.249, 1.047, 1.125, 1.438, 1.704])
    np.testing.assert_allclose(fig4["std"], [.050, .405, .127, .181, .411, .634])
    runtime = ROOT / "Q1_Q2_running_time/results"
    t = pd.read_csv(runtime / "published_runtime.csv")
    assert len(t) == 138 and not t.duplicated(["graph", "ddf"]).any()
    t = t.query("ddf == 'poly1'")
    np.testing.assert_allclose([t.speedup.mean(), t.speedup.max(), t.LF.mean()],
                               [46.2, 261.8, 9.8], atol=.05)
    assert len(pd.read_csv(runtime / "published_peak_mb.csv")) == 23
    stages = pd.read_csv(runtime / "mechanisms/one_hop_stages.csv")
    p = stages.assign(rate=stages.hits/stages.attempts).pivot(
        index=["dataset", "ddf"], columns="phase", values="rate").dropna(subset=["early_0_20", "late_80_100"])
    assert len(p) == 37 and (p.early_0_20 > p.late_80_100).sum() == 34
    wall = pd.read_csv(ROOT / "Q4_scalability/results/resources.csv").query("mode == 'exact'").iloc[0]
    shares = 100*np.array([wall.initial_s, wall.filter_checks_s, wall.batch_rebuild_s])/wall.total_s
    np.testing.assert_allclose([*shares, 100-shares.sum()], [2.9, 1.6, 6.9, 88.6], atol=.05)
    scale = pd.read_csv(ROOT / "Q4_truncation/results/scale.csv").set_index("dataset")
    assert scale.at["soc-delicious", "spearman"] == .987 and round(scale.at["soc-delicious","algorithm_seconds"]) == 153
    s = pd.read_csv(INFLUENCE / "semi_supervised_results_q3e1_revision/detail.csv")
    for model, expected in [("IC", [.897, .850]), ("SIR", [.868, .834])]:
        df = s.query("selection_scope == 'setting' and model == @model and train_ratio == .05")
        assert len(df) == 500
        np.testing.assert_allclose([df.fcore_heldout_spearman.mean(), df.khcore_heldout_spearman.mean()],
                                   expected, atol=.0005)
    m = pd.read_csv(LANDMARK / "summary_by_dataset.csv")
    assert (m.num_eval_pairs.min(), m.num_eval_pairs.max()) == (27090, 49981)
    np.testing.assert_allclose([m.kf_ss_error.mean(), m.kh_ss_error.mean()], [.117086, .151665], atol=1e-6)
    trials = pd.read_csv(LANDMARK / "selection_summary.csv")
    assert trials.groupby(["budget", "family"]).size().tolist() == [50]*10
    np.testing.assert_allclose(list(aggregate().values()), [.81158, 4.84373, 84.91437, .17108, .22868], atol=1e-5)
    assert combine({k: {1: 0, 2: 2} for k in MEMBERS}) == {1: 0, 2: 1}
    real = pd.read_csv(ROOT / "Q3_E2_dense_subgraph/heldout_tiebreak_ss_results/eval_detail.csv")
    for values, percentages in [
        (s.query("selection_scope == 'setting' and model == 'IC'").fcore_metric, [50.6,29.8,18.8]),
        (s.query("selection_scope == 'setting' and model == 'SIR'").fcore_metric, [41.4,33.6,14.6]),
        (real.query("method == 'fcore_ss'").metric, [39.2,30.8,15]),
        (trials.query("family == 'fcore'").selected_metric, [76.4,13.6,10]),
    ]:
        np.testing.assert_allclose(values.value_counts(normalize=True).head(3)*100, percentages, atol=.05)
    summary = pd.read_csv(ROOT / "Q3_DDF_sensitivity/results/downstream_summary.csv").set_index("table")
    np.testing.assert_allclose(summary.loc[["influence_ic", "influence_pipeline", "dense_subgraph_er",
                                            "dense_subgraph_pipeline", "landmark"], "selected_mean"],
                               [.896997, 1.055051, .848745, 1.028191, .117086], atol=1e-6)
    ci = compare().set_index("comparison")
    np.testing.assert_allclose(ci.loc[["IC", "SIR"], ["low", "high"]],
                               [[.014,.083], [-.013,.073]], atol=.0005)
    comparisons = [f"spread {b} vs khcore_auto" for b in (5, 10, 20)]
    comparisons += ["density pooled vs khcore_ss", "landmark error"]
    np.testing.assert_allclose(ci.loc[comparisons, ["mean", "low", "high"]],
                               [[.0023,-.0090,.0135], [.0034,-.0004,.0079],
                                [.0037,-.0006,.0086], [.0131,-.0011,.0320],
                                [-.0346,-.0828,-.0024]], atol=.00005)
    planted = ci[ci.index.str.startswith("2000_")]
    assert len(planted) == 12 and (planted.low > 0).sum() == 9 and (planted.high < 0).sum() == 1
    print("Compact camera-ready checks passed. See PAPER_RESULTS.md for coverage and known differences.")


if __name__ == "__main__":
    check()
