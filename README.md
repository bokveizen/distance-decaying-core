# Distance-Decaying Core Decomposition

**KDD 2027** · Fanchen Bu, Atsushi Miyauchi, Yeongho Kim, Jaewan Chun, Kijung Shin, and Francesco Bonchi

[![arXiv:2612.23693](https://img.shields.io/badge/arXiv-2612.23693-b31b1b.svg)](https://arxiv.org/abs/2612.23693) · [Paper (12 pages)](paper/camera-ready.pdf) · [Full paper with extended appendix](paper/full-paper.pdf) · [Reproduce the results](PAPER_RESULTS.md) · [Zenodo v1.0.0](https://doi.org/10.5281/zenodo.25184301) · [Citation](#citation)

How much should a node two hops away contribute to a node’s coreness? **Distance-decaying cores** let that contribution decrease with shortest-path distance. The model generalizes classical $k$-cores and distance-generalized $(k,h)$-cores.

This repository contains the official implementation of **BiFiPeel**, our exact peeling algorithm. Global and local filters identify distances that can be reused after a node is removed. On graphs where both algorithms finished, BiFiPeel was **46.2× faster on average** than naive peeling, with a maximum speedup of **261.8×** ([Table 1](paper/camera-ready.pdf#page=6)).

![Figure 1. Node 5 connects a four-node path, a four-node star and a four-node clique.](paper/figures/figure1.png)

In this example, classical coreness ties the path with the star. Two-hop coreness ties the star with the clique. Weighting nodes at distance $d$ by $1/d^4$ distinguishes all three, ranking the **clique above the star and the star above the path**. Try the [Figure 1 graph](tests/data/figure1.txt) below.

## Quick start

For exact decomposition on Linux, you need Git, GNU Make, and a C++17 compiler with OpenMP support. The following commands use `g++` and skip the large Pokec download. If you extracted the Zenodo archive, start in its top-level directory and skip the first two commands. Python is optional for these examples.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/bokveizen/distance-decaying-core.git
cd distance-decaying-core
make core
build/Q1_Q2_running_time/main_ours -i tests/data/toy_graph.txt -o build/coreness.txt -d poly -p 5
sort -n build/coreness.txt
```

The [toy graph](tests/data/toy_graph.txt) contains a triangle with a two-edge tail. Each output row gives the node ID and its coreness. The three triangle nodes share the highest score.

```text
0 2.000000000000
1 2.000000000000
2 2.000000000000
3 1.062500000000
4 1.039480452675
```

To run Figure 1, change the input and the polynomial exponent.

```bash
build/Q1_Q2_running_time/main_ours -i tests/data/figure1.txt -o build/figure1.txt -d poly -p 4
sort -n build/figure1.txt
```

For your own undirected graph, supply an edge list with one pair of integer node IDs per line. Run `make smoke` to compare BiFiPeel with naive peeling on the toy graph.

## Algorithms and options

| Method | Build | When to use it |
| --- | --- | --- |
| [BiFiPeel](src/main_ours.cpp) | `make core` | Exact scores for the chosen decay function |
| [Naive peeling](src/main_naive.cpp) | `make core` | Reference results on small graphs |
| [Sampling-Approx](ours_approx/README.md) | `make approx` | Approximate scores, especially for slow decay |
| [Bounded-hop truncation](Q4_truncation/README.md) | `make truncation` | Exact scores for a truncated function, useful for approximating steep decay |

Use `-i` for input and `-o` for output. Both exact solvers accept `-d poly -p a` for $f(d)=d^{-a}$ or `-d exp -p b` for $f(d)=b^{1-d}$. BiFiPeel defaults to global and local filter radii of 2 and a fallback threshold of 1% (`-kg 2 -kl 2 -t 0.01`). Run `build/Q1_Q2_running_time/main_ours --help` for all options.

The following examples use a 40% sample on the five-node graph and a two-hop cutoff, respectively. The paper’s sampling experiments use 1%.

```bash
make approx truncation
ours_approx/build/main_ours_approx -i tests/data/toy_graph.txt -o build/sample.txt --approx-sample-rate 0.40 --approx-seed 1
build/truncated tests/data/toy_graph.txt build/truncated.txt poly 10 2
```

## Reproduce the experiments

The [paper-to-code guide](PAPER_RESULTS.md) maps figures and tables to commands and explains which results can be checked from saved measurements. The [results inventory](RESULTS.md) describes the files. Full exact benchmarks on large graphs can take several days.

### Check the code and saved results

From the repository root on Linux x86-64, use Python 3.11 and the pinned dependencies. These checks run without extracting the graph archives.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make all
make validate
```

`make validate` runs the exact, sampling and truncation smoke tests, checks selected paper results, and verifies the PDFs. Use `make validate-paper-artifact` for just the saved results and PDFs.

### Download and extract the datasets

The Zenodo archive includes all five input archives. If you downloaded it, skip both `git lfs` commands and start with `make validate-archives`. For a Git clone, install Git LFS for the Pokec archive (about 285 MB). The [data guide](data/README.md) covers graph sources, preprocessing, and distribution terms.

```bash
git lfs install --local
git lfs pull
make validate-archives
make extract-data extract-precomputed
```

These targets verify the [archive checksums](ARTIFACTS.sha256) and extract 23 real-world graphs, Pokec and its subgraphs, precomputed core and baseline scores, and IC and SIR simulations. Run `python3 scripts/case_study.py` to reproduce Tables 3, 12, and 44.

### Local evaluation outputs

The Q3 paper evaluations write new CSVs under the ignored `reruns/` directory.
The [results inventory](RESULTS.md) lists the saved reference files.
For a short test covering all five downstream tasks after extraction, run
`make smoke-sensitivity`. See the [sensitivity guide](Q3_DDF_sensitivity/README.md)
for the full workflow.

### Find an experiment

| Paper section | Question | Code and instructions |
| --- | --- | --- |
| §§5.2–5.3 · Q1–Q2 | How fast is BiFiPeel, and which components help? | [Runtime, ablations, and filter statistics](Q1_Q2_running_time/README.md) |
| §5.4 · Q3 | Which nodes are influential? | [Influence identification and maximization](Q3_E1_influence/README.md) |
| §5.4 · Q3 | Which nodes belong to dense subgraphs? | [Synthetic and real graphs](Q3_E2_dense_subgraph/README.md) |
| §5.4 · Q3 | Which landmarks help estimate shortest paths? | [Landmark selection](Q3_E3_landmark/README.md) |
| §5.4 · Q3 | How does the decay function affect performance? | [Sensitivity and label-free ensembles](Q3_DDF_sensitivity/README.md) |
| §5.5 · Q4 | How does decomposition scale? | [Pokec benchmarks](Q4_scalability/README.md) · [Sampling](ours_approx/README.md) · [Truncation](Q4_truncation/README.md) |
| §5.6 · Q5 | How do filter radii and fallback affect runtime? | [Hyperparameter experiments and Figure 4](Q5_hyperparam/README.md) |

Shared implementations are in [src](src/), evaluation utilities in [scripts](scripts/), and smoke tests in [tests](tests/).

## Citation

If you use this code or the experimental results, please cite our [KDD 2027 paper](paper/camera-ready.pdf). To identify the exact code and data used, also cite the archived release below. [CITATION.cff](CITATION.cff) provides machine-readable metadata for both works.

> Fanchen Bu, Atsushi Miyauchi, Yeongho Kim, Jaewan Chun, Kijung Shin, and Francesco Bonchi. *Distance-Decaying Core Decomposition* (version 1.0.0) [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25184301](https://doi.org/10.5281/zenodo.25184301)

```bibtex
@inproceedings{bu2027distance,
  author    = {Fanchen Bu and Atsushi Miyauchi and Yeongho Kim and
               Jaewan Chun and Kijung Shin and Francesco Bonchi},
  title     = {Distance-Decaying Core Decomposition},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  series    = {KDD '27},
  year      = {2027},
  doi       = {10.1145/3862868.3871342}
}
```

## License and acknowledgments

The project’s original code is available under the [MIT License](LICENSE). We thank Dai et al. for the [KHCore implementation](THIRD_PARTY.md) used in our hop-based baseline. The derived KHCore files retain their [GPL-2.0 license](LICENSES/GPL-2.0-only.txt). See [license scope](LICENSE_SCOPE.md) and [dataset attribution](data/README.md) for details.
