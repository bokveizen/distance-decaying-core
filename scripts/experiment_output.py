"""Keep evaluation outputs separate from the paper's reference files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = (
    "Q3_E1_influence/semi_supervised_results_q3e1_revision",
    "Q3_E1_influence/pipeline_im_results/ic10_pipeline_ratio020025030_kgrid_multiseed5_rr2000_5000_20000",
    "Q3_E2_dense_subgraph/heldout_tiebreak_ss_results",
    "Q3_E2_dense_subgraph/semi_supervised_synthetic_scaled2000_results",
    "Q3_E3_landmark/semi_supervised_landmark_results",
    "Q3_DDF_sensitivity/results",
    "Q3_DDF_sensitivity/ensemble",
)


def rerun_directory(path):
    target = path.resolve()
    if any(target.is_relative_to((ROOT / ref).resolve()) for ref in REFERENCES):
        raise SystemExit(f"Published results are read-only. Choose a different --output-dir than {target}")
    return target
