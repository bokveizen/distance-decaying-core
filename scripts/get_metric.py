#!/usr/bin/env python3
import argparse
import heapq
import importlib.util
import struct
import subprocess
import sys
from pathlib import Path

import networkx as nx

from metric_catalog import (
    COHESIVE_METRICS,
    FCORE_METRICS,
    KHCORE_METRICS,
    REAL_DATASET_METRICS,
    is_fcore_metric,
    is_supported_metric,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate node metrics in metric/<dataset>/<metric_name>.txt format."
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input graph edge list.")
    parser.add_argument("--dataset", required=True, help="Dataset name used for output placement.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("metric"),
        help="Root metric directory. Outputs are written to <output-root>/<dataset>/.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=REAL_DATASET_METRICS,
        help=(
            "Subset of metrics to generate. In addition to catalog metrics, "
            "real-valued f-core names such as poly_4.75 and exp_5.25 are supported."
        ),
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing metric files.")
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path("build/get_metric"),
        help="Build directory for compiled helper binaries.",
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=Path("bin"),
        help="Directory for KHCore binary graph files.",
    )
    parser.add_argument(
        "--khcore-threads",
        type=int,
        default=16,
        help="Thread count passed to KHCore decompose.",
    )
    return parser.parse_args()


def validate_metrics(metrics: list[str]) -> None:
    unsupported = [metric for metric in metrics if not is_supported_metric(metric)]
    if unsupported:
        supported = ", ".join(REAL_DATASET_METRICS)
        extra = "arbitrary poly_<positive number> and exp_<positive number>"
        raise ValueError(f"Unsupported metric(s): {', '.join(unsupported)}. Supported: {supported}; {extra}.")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def output_path(output_root: Path, dataset: str, metric_name: str) -> Path:
    return output_root / dataset / f"{metric_name}.txt"


def pending_metrics(args) -> list[str]:
    metrics = []
    for metric_name in args.metrics:
        metric_path = output_path(args.output_root, args.dataset, metric_name)
        if args.force or not metric_path.exists():
            metrics.append(metric_name)
    return metrics


def run_checked(command: list[str], cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def ensure_main_ours_binary(root: Path, build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / "main_ours"
    if binary.exists():
        return binary
    run_checked(
        [
            "g++",
            "-O3",
            str(root / "src" / "main_ours.cpp"),
            "-std=c++17",
            "-o",
            str(binary),
            "-fopenmp",
            "-march=native",
        ]
    )
    return binary


def ensure_khcore_binary(root: Path, build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    binary = build_dir / "run_khcore"
    if binary.exists():
        return binary
    run_checked(
        [
            "g++",
            "-std=c++11",
            "-O3",
            str(root / "src" / "KHCore.cpp"),
            "-o",
            str(binary),
            "-fopenmp",
        ]
    )
    return binary


def khcore_binary_is_current(binary: Path) -> bool:
    if not binary.exists():
        return False
    with binary.open("rb") as handle:
        raw = handle.read(4)
    if len(raw) != 4:
        return False
    header = struct.unpack("<i", raw)[0]
    return header == -1


def load_graph(path: Path) -> nx.Graph:
    graph = nx.Graph()
    with path.open("r") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u = int(parts[0])
            v = int(parts[1])
            if u == v:
                graph.add_node(u)
            else:
                graph.add_edge(u, v)
    return graph


def normalized_edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def compute_node_trussness(graph: nx.Graph) -> dict[int, int]:
    adjacency = {node: set(graph.neighbors(node)) for node in graph.nodes()}
    supports: dict[tuple[int, int], int] = {}
    active_edges: set[tuple[int, int]] = set()

    for u, v in graph.edges():
        edge = normalized_edge(u, v)
        if edge in supports:
            continue
        active_edges.add(edge)
        supports[edge] = len(adjacency[u] & adjacency[v])

    heap = [(support, edge) for edge, support in supports.items()]
    heapq.heapify(heap)
    edge_trussness: dict[tuple[int, int], int] = {}

    while heap:
        support, edge = heapq.heappop(heap)
        if edge not in active_edges or supports[edge] != support:
            continue

        u, v = edge
        common_neighbors = adjacency[u] & adjacency[v]
        edge_trussness[edge] = support + 2

        for w in common_neighbors:
            edge_uw = normalized_edge(u, w)
            edge_vw = normalized_edge(v, w)
            if edge_uw in active_edges and supports[edge_uw] > support:
                supports[edge_uw] -= 1
                heapq.heappush(heap, (supports[edge_uw], edge_uw))
            if edge_vw in active_edges and supports[edge_vw] > support:
                supports[edge_vw] -= 1
                heapq.heappush(heap, (supports[edge_vw], edge_vw))

        active_edges.remove(edge)
        adjacency[u].discard(v)
        adjacency[v].discard(u)

    node_scores = {node: 1 for node in graph.nodes()}
    for node in graph.nodes():
        if graph.degree(node) > 0:
            node_scores[node] = 2
    for (u, v), trussness in edge_trussness.items():
        node_scores[u] = max(node_scores[u], trussness)
        node_scores[v] = max(node_scores[v], trussness)
    return node_scores


def import_networkit():
    if importlib.util.find_spec("networkit") is None:
        raise RuntimeError(
            "Metric 'cliqueness' requires the Python package 'networkit'. "
            "Install it in the active environment before running get_metric.py."
        )
    import networkit as nk

    return nk


def compute_node_cliqueness(graph: nx.Graph) -> dict[int, int]:
    nk = import_networkit()
    nodes = sorted(graph.nodes())
    index = {node: idx for idx, node in enumerate(nodes)}
    nk_graph = nk.Graph(len(nodes), weighted=False, directed=False)
    for u, v in graph.edges():
        nk_graph.addEdge(index[u], index[v])

    node_scores = [1] * len(nodes)

    def callback(clique):
        clique_size = len(clique)
        for idx in clique:
            if clique_size > node_scores[idx]:
                node_scores[idx] = clique_size

    nk.clique.MaximalCliques(nk_graph, callback=callback).run()
    return {node: node_scores[idx] for idx, node in enumerate(nodes)}


def write_scores(path: Path, scores: dict[int, int | float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for node in sorted(scores):
            handle.write(f"{node} {scores[node]}\n")


def generate_fcore(metrics: list[str], args, root: Path) -> None:
    if not metrics:
        return
    binary = ensure_main_ours_binary(root, root / args.build_dir)
    for metric_name in metrics:
        discount_type, param = metric_name.split("_", 1)
        metric_path = output_path(args.output_root, args.dataset, metric_name)
        metric_path.parent.mkdir(parents=True, exist_ok=True)
        run_checked(
            [
                str(binary),
                "-i",
                str(args.input),
                "-o",
                str(metric_path),
                "-d",
                discount_type,
                "-p",
                param,
            ],
            cwd=root,
        )


def generate_khcore(metrics: list[str], args, root: Path) -> None:
    if not metrics:
        return
    binary = ensure_khcore_binary(root, root / args.build_dir)
    bin_dir = root / args.bin_dir
    bin_dir.mkdir(parents=True, exist_ok=True)
    bin_path = bin_dir / f"{args.dataset}.bin"
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    if args.force and bin_path.exists():
        bin_path.unlink()
    if bin_path.exists() and not khcore_binary_is_current(bin_path):
        bin_path.unlink()
    if not bin_path.exists():
        run_checked([str(binary), "txt-to-bin", str(args.input), str(bin_path)], cwd=root)

    normalize_script = root / "scripts" / "normalize_khcore_output.py"
    tmp_dir = root / args.build_dir
    safe_dataset = args.dataset.replace("/", "__").replace("\\", "__")
    for metric_name in metrics:
        depth = metric_name.split("_", 1)[1]
        metric_path = output_path(args.output_root, args.dataset, metric_name)
        tmp_log = tmp_dir / f"khcore_{safe_dataset}_{depth}.log"
        with tmp_log.open("w") as handle:
            subprocess.run(
                [str(binary), "decompose", str(bin_path), depth, str(args.khcore_threads)],
                cwd=root,
                check=True,
                stdout=handle,
                stderr=subprocess.STDOUT,
            )
        run_checked(["python3", str(normalize_script), str(tmp_log), str(metric_path)], cwd=root)
        tmp_log.unlink(missing_ok=True)


def generate_cohesive(metrics: list[str], args) -> None:
    if not metrics:
        return
    graph = load_graph(args.input)
    if "trussness" in metrics:
        write_scores(output_path(args.output_root, args.dataset, "trussness"), compute_node_trussness(graph))
    if "cliqueness" in metrics:
        write_scores(
            output_path(args.output_root, args.dataset, "cliqueness"),
            compute_node_cliqueness(graph),
        )


def main() -> int:
    args = parse_args()
    try:
        validate_metrics(args.metrics)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    root = repo_root()
    args.output_root = (root / args.output_root).resolve()
    args.build_dir = Path(args.build_dir)
    args.bin_dir = Path(args.bin_dir)
    args.input = args.input.resolve()

    metrics = pending_metrics(args)
    if not metrics:
        return 0

    fcore_metrics = [metric for metric in metrics if is_fcore_metric(metric)]
    khcore_metrics = [metric for metric in metrics if metric in KHCORE_METRICS]
    cohesive_metrics = [metric for metric in metrics if metric in COHESIVE_METRICS]

    try:
        generate_fcore(fcore_metrics, args, root)
        generate_khcore(khcore_metrics, args, root)
        generate_cohesive(cohesive_metrics, args)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
