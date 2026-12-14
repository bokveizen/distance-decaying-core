"""Exercise the published input paths after extracting graphs and metrics."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_output import REFERENCES, rerun_directory


def run(script, *args):
    subprocess.run([sys.executable, script, *args], cwd=ROOT, check=True)


def check(tmp):
    for ref in REFERENCES:
        try:
            rerun_directory(ROOT / ref / "subdir")
        except SystemExit:
            continue
        raise AssertionError(f"Unprotected reference directory: {ref}")

    graphs = tmp / "graphs"
    run("Q3_E2_dense_subgraph/gen_pipeline_graphs.py", "--output-root", graphs,
        "--n-total", "2000", "--planted-sizes", "100", "--p-within", "0.03",
        "--p-backgrounds", "0.001", "--n-generate", "11", "--seed", "4242")
    run("Q3_DDF_sensitivity/ddf_sensitivity_eval.py", "--graph-root", graphs,
        "--output-dir", tmp, "--smoke", "--khcore-threads", "2")

    keys = ["table", "instance", "variant"]
    result = pd.read_csv(tmp / "smoke/downstream_detail.csv")
    saved = pd.read_csv(ROOT / "Q3_DDF_sensitivity/results/downstream_detail.csv")
    assert len(result) == 15 and result.table.nunique() == 5
    # Published synthetic sensitivity is a mean over ten graphs. Compare
    # the selected score on the single smoke graph to its individual AUROC.
    mask = result.table == "dense_subgraph_er"
    row = result[mask & (result.variant == "selected")].iloc[0]
    scores = pd.read_csv(ROOT / "Q3_E2_dense_subgraph/semi_supervised_synthetic_scaled2000_results/test_detail.csv")
    gold = scores[(scores.config == row.instance) & (scores.metric == row.selected_metric)
                  & (scores.graph_index == 10)].auroc.item()
    np.testing.assert_allclose(row.score, gold)
    paired = result[~mask].merge(saved, on=keys, how="left", validate="one_to_one")
    assert paired.score_y.notna().all()
    np.testing.assert_allclose(paired.score_x, paired.score_y)
    print("Five sensitivity tasks passed, including 13 saved score comparisons.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check(Path(work))
