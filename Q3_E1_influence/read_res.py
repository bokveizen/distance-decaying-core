import numpy as np
import sys
from pathlib import Path
from collections import defaultdict
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

from metric_catalog import DATASETS, REAL_DATASET_METRICS

datasets = DATASETS

# 10 p values for each model
model2p_list = {
    "IC": ["0.01", "0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09", "0.10"],
    "SIR": ["0.01", "0.03", "0.05", "0.08", "0.12", "0.17", "0.25", "0.35", "0.50", "0.75"]
}

p_metric = Path(f"../metric")
metric_list = REAL_DATASET_METRICS

for model in ["IC", "SIR"]:
    print(f"model: {model}")
    p_list = model2p_list[model]
    p_simu_res = Path(f"{model}_simu")

    for ds in datasets:
        metric2rank_cor_list = defaultdict(list)
        for p in p_list:
            node2influence = defaultdict(float)
            # read the ground truth influences
            f_simu_res = p_simu_res / ds / f"{p}.txt"
            with open(f_simu_res, "r") as f:
                lines = f.readlines()[1:]  # skip the header
                for line in lines:
                    node, mean_influence = line.strip().split(",")[:2]
                    node = int(node)
                    mean_influence = float(mean_influence)
                    node2influence[node] = mean_influence

            all_nodes = list(node2influence.keys())
            all_influence = [node2influence[node] for node in all_nodes]

            for metric in metric_list:
                f_metric = p_metric / ds / f"{metric}.txt"
                node2metric = defaultdict(float)
                with open(f_metric, "r") as f:
                    lines = f.readlines()
                    for line in lines:
                        node, value = line.strip().split()[:2]
                        node = int(node)
                        value = float(value)
                        node2metric[node] = value

                all_metric = [node2metric[node] for node in all_nodes]

                cor, _ = spearmanr(all_influence, all_metric)
                metric2rank_cor_list[metric].append(cor)

        metric2rank_cor_list = {k: np.mean(v) for k, v in metric2rank_cor_list.items()}
        print_info = [ds] + [f"{metric2rank_cor_list[k]}" for k in metric_list]
        print(" ".join(print_info))
    print("-" * 100)
    print()
