#!/usr/bin/env python3
"""Generate larger planted dense-subgraph instances for pipeline tests."""

import argparse
import random
from itertools import product
from pathlib import Path

import networkx as nx
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Generate stress graphs for pipeline_dense.py.")
    parser.add_argument("--output-root", type=Path, default=SCRIPT_DIR / "generated_graphs")
    parser.add_argument("--n-total", type=int, default=1000)
    parser.add_argument("--planted-sizes", nargs="+", type=int, default=[50, 100, 150])
    parser.add_argument("--p-within", type=float, default=0.2)
    parser.add_argument("--p-backgrounds", nargs="+", type=float, default=[0.005, 0.01, 0.03])
    parser.add_argument("--n-generate", type=int, default=10)
    parser.add_argument("--seed", type=int, default=4242)
    return parser.parse_args()


def generate_planted_er(n_total, planted_size, p_within, p_background, rng):
    planted_nodes = set(rng.sample(range(n_total), planted_size))
    graph = nx.Graph()
    graph.add_nodes_from(range(n_total))
    for u in range(n_total):
        for v in range(u + 1, n_total):
            if u in planted_nodes and v in planted_nodes:
                probability = p_within
            else:
                probability = p_background
            if rng.random() < probability:
                graph.add_edge(u, v)
    return graph, sorted(planted_nodes)


def main():
    args = parse_args()
    np.random.seed(args.seed)
    base_rng = random.Random(args.seed)
    graph_type = "er_stress"
    root = args.output_root / graph_type
    root.mkdir(parents=True, exist_ok=True)

    for planted_size, p_background in product(args.planted_sizes, args.p_backgrounds):
        config = f"{args.n_total}_{planted_size}_{args.p_within}_{p_background}_{p_background}"
        config_dir = root / config
        config_dir.mkdir(parents=True, exist_ok=True)
        for index in range(args.n_generate):
            rng = random.Random(base_rng.randrange(2**32))
            graph, planted_nodes = generate_planted_er(
                args.n_total,
                planted_size,
                args.p_within,
                p_background,
                rng,
            )
            nx.write_edgelist(graph, config_dir / f"graph_{index}.txt", data=False)
            with (config_dir / f"planted_nodes_{index}.txt").open("w") as handle:
                for node in planted_nodes:
                    handle.write(f"{node}\n")
            print(f"wrote {graph_type}/{config}/graph_{index}")


if __name__ == "__main__":
    main()
