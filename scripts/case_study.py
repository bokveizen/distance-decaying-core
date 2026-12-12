"""Tables 3 and 12. Run after make extract-data extract-precomputed."""
from pathlib import Path
from collections import Counter
import networkx as nx
import pandas as pd

from metric_catalog import DATASETS, FCORE_METRICS, KHCORE_METRICS

ROOT = Path(__file__).resolve().parents[1]


def scores(graph, metric):
    path = ROOT / "metric" / graph / (metric + ".txt")
    with path.open() as source:
        return {int(u): float(x) for u, x in (line.split() for line in source if line.strip())}


def counts():
    for graph in DATASETS:
        yield graph, {m: len(set(scores(graph, m).values())) for m in KHCORE_METRICS + FCORE_METRICS}


def case():
    graph = "web-indochina-2004"
    g = nx.read_edgelist(ROOT / "data" / (graph + ".txt"), nodetype=int, data=False)
    labels = pd.read_csv(ROOT / "Q3_E1_influence/IC_simu/web-indochina-2004_0.08.txt").set_index("node_id")
    f = scores(graph, "poly_5")
    rows = []
    for node, h in scores(graph, "khcore_4").items():
        if h == 2040:
            hist = Counter(nx.single_source_shortest_path_length(g, node, cutoff=6).values())
            rows.append((node, hist[1], hist[2], hist[3], sum(hist[i] for i in (4,5,6)),
                         f[node], labels.at[node, "mean_influence"]))
    return pd.DataFrame(rows, columns="node N1 N2 N3 N4_6 f influence".split()).set_index("node")


if __name__ == "__main__":
    print("Distinct archived scores, full precision (see PAPER_RESULTS.md for differences)")
    for graph, counts_by_metric in counts():
        print(graph, *(max(counts_by_metric[m] for m in family)
                        for family in (KHCORE_METRICS, FCORE_METRICS)))
    tied = case()
    print("Tied nodes", len(tied), "Spearman", tied.f.corr(tied.influence, method="spearman"))
    print(tied.loc[[5211, 6179]])
    print("At maximum score:", (tied.f == tied.f.max()).sum(), "nodes. Breaking ties by ascending ID.")
    ranked = tied.sort_index().sort_values("f", kind="stable", ascending=False)
    print(pd.DataFrame([ranked.head(10).mean(), ranked.tail(10).mean()], index=["top", "bottom"]))
